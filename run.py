"""Pre-registered experiment driver + analysis (step 5).

FROZEN GRID (do not edit after the first real number exists):
    rho   in {0.5, 0.9, 0.99}
    seed  in {0, 1, 2}
    slice = top-confidence quartile on the DISCOVERY split
    fusion z-scores fit on HOLDOUT only.

Expected contracts from sibling files (see prototype_coding_plan.md):
    data.make_spurious_cifar(rho, seed) -> (X[N,3,32,32], y[N], groups[N])
        groups[i]=1 iff patch-color/label correlation is BROKEN (minority).
    data.discovery_holdout_split(n, seed) -> (idx_disc, idx_hold)  # fixed 50/50
    data.perturb(X) -> X'  # geometric on-manifold shift/rotate, patch re-stamped
    model.get_trained(rho, seed) -> nn.Module in eval mode
    model.predict_proba(model, X) -> probs[N,2]  (softmax)

`groups` is analysis-only: it is fetched here and NOWHERE upstream.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy import stats as sps
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score

import attrib
import usignal

RHOS = [0.5, 0.9, 0.99]
SEEDS = [0, 1, 2]
METHODS = ["saliency", "ixg", "ig"]
SLICE_QUANTILE = 0.75          # top quartile by confidence
ENRICH_FRAC = 0.10             # enrichment@10%
N_PERM = 1000
PRIMARY_COMPONENT = "disagree_sign"   # pre-named single component (frozen)
BATCH = 128


# --- attribution over a whole array -------------------------------------

def _attribute_all(model, X, targets, method, device):
    outs = []
    for i in range(0, len(X), BATCH):
        xb = X[i:i + BATCH].to(device)
        tb = targets[i:i + BATCH].to(device)
        outs.append(attribute_batch(model, xb, tb, method))
    return torch.cat(outs, 0)


def attribute_batch(model, xb, tb, method):
    return attrib.attribute(model, xb, tb, method).cpu()


def _all_method_maps(model, X, targets, device):
    """Returns [M,B,C,H,W] stacked over METHODS."""
    return torch.stack([_attribute_all(model, X, targets, m, device) for m in METHODS])


# --- U components for one slice -----------------------------------------

def compute_components(model, X, targets, device, perturb_fn):
    """All raw U components on the given (sliced) arrays. Returns dict name->[B]."""
    maps = _all_method_maps(model, X, targets, device)             # [M,B,C,H,W]
    maps_np = maps.numpy()

    comps = {
        "disagree_spearman": usignal.disagree_spearman(maps_np),
        "disagree_sign": usignal.disagree_sign(maps_np),
        "disagree_topk_iou": usignal.disagree_topk_iou(maps_np),
    }

    # deletion faithfulness (needs the model)
    dele = []
    for i in range(0, len(X), BATCH):
        xb, tb = X[i:i + BATCH].to(device), targets[i:i + BATCH].to(device)
        ab = maps[:, i:i + BATCH]  # [M,b,...]; deletion uses summed importance
        # average deletion over methods:
        per_method = [usignal.deletion_auc(model, xb, tb, ab[m]) for m in range(len(METHODS))]
        dele.append(np.mean(per_method, axis=0))
    comps["deletion_auc"] = np.concatenate(dele)

    # instability under on-manifold perturbation
    Xp = perturb_fn(X)
    maps_p = _all_method_maps(model, Xp, targets, device).numpy()
    comps["instability"] = usignal.instability(maps_np, maps_p)
    return comps


# --- analysis on one (rho, seed) run ------------------------------------

def analyze_run(rho, seed, model, data, device, rng):
    X, y, groups = data["X"], data["y"], data["groups"]
    idx_disc, idx_hold = data["idx_disc"], data["idx_hold"]
    perturb_fn = data["perturb"]

    probs = data["predict_proba"](model, X)                # [N,2]
    conf = probs.max(axis=1)
    pred = torch.as_tensor(probs.argmax(axis=1))

    # --- slice: top-confidence quartile WITHIN discovery ---
    conf_disc = conf[idx_disc]
    thresh = np.quantile(conf_disc, SLICE_QUANTILE)
    slice_local = np.where(conf_disc >= thresh)[0]
    slice_idx = idx_disc[slice_local]
    minority = groups[slice_idx].astype(int)               # analysis-only fetch

    if minority.sum() == 0 or minority.sum() == len(minority):
        # degenerate slice — cannot compute AUROC
        return None

    # --- raw components on the slice (attribute to predicted class) ---
    Xs = X[slice_idx]
    ts = pred[slice_idx]
    comps = compute_components(model, Xs, ts, device, perturb_fn)

    # entropy / margin from the slice probs
    ps = probs[slice_idx]
    ent = usignal.entropy(ps)
    mar = usignal.margin(ps)

    # --- fusion stats fit on HOLDOUT only ---
    Xh = X[idx_hold]
    th = pred[idx_hold]
    comps_hold = compute_components(model, Xh, th, device, perturb_fn)
    fuse_stats = usignal.fit_fusion_stats(comps_hold)
    fused = usignal.fuse(comps, fuse_stats)

    # --- AUROC per component + fused, raw and residualized ---
    scored = dict(comps)
    scored["fused_U"] = fused
    scored["entropy"] = ent
    scored["neg_margin"] = mar

    covars = np.column_stack([ent, mar])
    rows = []
    for name, u in scored.items():
        auroc = _safe_auroc(minority, u)
        resid = _residualize(u, covars)
        auroc_res = _safe_auroc(minority, resid)
        rows.append({
            "rho": rho, "seed": seed, "component": name,
            "auroc": auroc, "auroc_resid": auroc_res,
            "enrichment": _enrichment(minority, u),
            "enrichment_entropy": _enrichment(minority, ent),
            "perm_p": _perm_p(minority, u, rng),
            "corr_entropy": abs(_corr(u, ent)),
            "corr_margin": abs(_corr(u, mar)),
            "n_slice": len(minority), "n_minority": int(minority.sum()),
        })

    per_example = {
        "idx": slice_idx, "minority": minority, "conf": conf[slice_idx],
        "entropy": ent, "neg_margin": mar, **scored,
    }
    return rows, per_example


# --- analysis primitives -------------------------------------------------

def _safe_auroc(labels, scores):
    if len(np.unique(labels)) < 2:
        return float("nan")
    return roc_auc_score(labels, scores)


def _residualize(u, covars):
    """Regress u on [entropy, margin]; return residuals (u's unique signal)."""
    lr = LinearRegression().fit(covars, u)
    return u - lr.predict(covars)


def _enrichment(minority, scores):
    """minority rate in top-ENRICH_FRAC by score / minority rate in slice."""
    n = len(scores)
    k = max(1, int(round(ENRICH_FRAC * n)))
    top = np.argsort(-scores)[:k]
    base = minority.mean()
    if base == 0:
        return float("nan")
    return minority[top].mean() / base


def _perm_p(minority, scores, rng):
    """Permutation p on AUROC: shuffle minority flags within slice."""
    obs = _safe_auroc(minority, scores)
    if np.isnan(obs):
        return float("nan")
    m = minority.copy()
    count = 0
    for _ in range(N_PERM):
        rng.shuffle(m)
        if _safe_auroc(m, scores) >= obs:
            count += 1
    return (count + 1) / (N_PERM + 1)


def _corr(a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(sps.pearsonr(a, b)[0])


# --- pre-registered verdict ---------------------------------------------

def verdict(all_rows):
    """PROMISING / FAILED / AMBIGUOUS per the frozen reading."""
    def resid(rho, comp):
        return [r["auroc_resid"] for r in all_rows
                if r["rho"] == rho and r["component"] == comp]

    def enrich(rho, comp):
        return [r["enrichment"] for r in all_rows
                if r["rho"] == rho and r["component"] == comp]

    def enrich_ent(rho):
        return [r["enrichment_entropy"] for r in all_rows if r["rho"] == rho]

    signal_arms = [0.9, 0.99]
    for comp in ("fused_U", PRIMARY_COMPONENT):
        ok = all(all(a >= 0.60 for a in resid(rho, comp)) for rho in signal_arms)
        enr_ok = all(
            np.nanmean(enrich(rho, comp)) >= 2 * np.nanmean(enrich_ent(rho))
            for rho in signal_arms
        )
        null_auroc = resid(0.5, comp)
        null_ok = all(0.45 <= a <= 0.55 for a in null_auroc)
        if ok and enr_ok and null_ok:
            return f"PROMISING (via {comp})"

    failed = all(
        all(a <= 0.55 for a in resid(rho, comp))
        for rho in signal_arms for comp in ("fused_U", PRIMARY_COMPONENT)
    )
    null_clean = all(0.45 <= a <= 0.55 for a in resid(0.5, "fused_U"))
    if failed and null_clean:
        return "FAILED (clean null)"
    return "AMBIGUOUS"


# --- plots ---------------------------------------------------------------

def make_plots(all_rows, per_example_runs, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comps = sorted({r["component"] for r in all_rows})

    # 1. residualized AUROC bar per arm
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / len(comps)
    for ci, c in enumerate(comps):
        ys = [np.nanmean([r["auroc_resid"] for r in all_rows
                          if r["rho"] == rho and r["component"] == c]) for rho in RHOS]
        ax.bar(np.arange(len(RHOS)) + ci * width, ys, width, label=c)
    ax.axhline(0.5, ls="--", c="gray")
    ax.set_xticks(np.arange(len(RHOS)) + 0.4)
    ax.set_xticklabels([f"rho={r}" for r in RHOS])
    ax.set_ylabel("residualized AUROC")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(Path(outdir) / "auroc_per_arm.png", dpi=130)
    plt.close(fig)

    # 2. enrichment (fused_U vs entropy)
    fig, ax = plt.subplots(figsize=(6, 4))
    fu = [np.nanmean([r["enrichment"] for r in all_rows
                      if r["rho"] == rho and r["component"] == "fused_U"]) for rho in RHOS]
    en = [np.nanmean([r["enrichment_entropy"] for r in all_rows
                      if r["rho"] == rho]) for rho in RHOS]
    x = np.arange(len(RHOS))
    ax.bar(x - 0.2, fu, 0.4, label="fused U")
    ax.bar(x + 0.2, en, 0.4, label="entropy")
    ax.axhline(1.0, ls="--", c="gray")
    ax.set_xticks(x); ax.set_xticklabels([f"rho={r}" for r in RHOS])
    ax.set_ylabel("enrichment@10%"); ax.legend()
    fig.tight_layout(); fig.savefig(Path(outdir) / "enrichment.png", dpi=130)
    plt.close(fig)

    # 3. U-vs-entropy scatter colored by group (highest-rho run)
    if per_example_runs:
        pe = per_example_runs[-1]
        fig, ax = plt.subplots(figsize=(5, 5))
        col = np.where(pe["minority"] == 1, "crimson", "steelblue")
        ax.scatter(pe["entropy"], pe["fused_U"], c=col, s=8, alpha=0.6)
        ax.set_xlabel("entropy"); ax.set_ylabel("fused U")
        ax.set_title("red = minority (broken cue)")
        fig.tight_layout(); fig.savefig(Path(outdir) / "u_vs_entropy.png", dpi=130)
        plt.close(fig)


# --- CSV -----------------------------------------------------------------

def write_scores_csv(per_example, path):
    keys = ["idx", "minority", "conf", "entropy", "neg_margin"] + METHODS \
        + ["deletion_auc", "instability", "fused_U"]
    keys = [k for k in keys if k in per_example]
    n = len(per_example["idx"])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for i in range(n):
            w.writerow([per_example[k][i] for k in keys])


# --- main ----------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    import data
    import model as model_mod
    device = "cuda" if torch.cuda.is_available() else "cpu"

    all_rows, per_example_runs = [], []
    for rho in RHOS:
        for seed in SEEDS:
            rng = np.random.default_rng(1000 * seed + int(rho * 100))  # fixed
            X, y, groups = data.make_spurious_cifar(rho, seed)
            X = torch.as_tensor(X, dtype=torch.float32)
            idx_disc, idx_hold = data.discovery_holdout_split(len(X), seed)
            net = model_mod.get_trained(rho, seed).to(device).eval()
            bundle = {
                "X": X, "y": np.asarray(y), "groups": np.asarray(groups),
                "idx_disc": np.asarray(idx_disc), "idx_hold": np.asarray(idx_hold),
                "perturb": lambda a: torch.as_tensor(data.perturb(a.numpy()),
                                                     dtype=torch.float32),
                "predict_proba": model_mod.predict_proba,
            }
            res = analyze_run(rho, seed, net, bundle, device, rng)
            if res is None:
                print(f"[rho={rho} seed={seed}] degenerate slice — skipped")
                continue
            rows, per_example = res
            all_rows.extend(rows)
            per_example_runs.append(per_example)
            write_scores_csv(per_example, outdir / f"scores_rho{rho}_seed{seed}.csv")
            primary = next(r for r in rows if r["component"] == PRIMARY_COMPONENT)
            print(f"[rho={rho} seed={seed}] {PRIMARY_COMPONENT} "
                  f"resid-AUROC={primary['auroc_resid']:.3f} p={primary['perm_p']:.3f}")

    # results table
    with open(outdir / "results_table.csv", "w", newline="") as f:
        cols = ["rho", "seed", "component", "auroc", "auroc_resid", "enrichment",
                "enrichment_entropy", "perm_p", "corr_entropy", "corr_margin",
                "n_slice", "n_minority"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)

    make_plots(all_rows, per_example_runs, outdir)
    print("\nVERDICT:", verdict(all_rows))


if __name__ == "__main__":
    main()
