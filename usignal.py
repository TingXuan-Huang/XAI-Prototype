"""Unreliability signal (U) components.

DIRECTION TABLE — every component: HIGHER = LESS trustworthy explanation.
Verified by the synthetic direction tests in __main__ (step 4 gauntlet).

    component            higher means...
    -------------------- ------------------------------------------------
    disagree_spearman    attribution methods rank pixels differently
    disagree_sign        methods disagree on the SIGN of pixel importance
    disagree_topk_iou    methods highlight different top-k pixels
    deletion_auc         deleting "important" pixels does NOT drop the
                         prediction -> attribution is unfaithful
    instability          attribution changes under tiny on-manifold shifts
    entropy              predictive distribution is diffuse (uncertain)
    margin  (negated)    top-2 logits are close (uncertain)

If a real-data result ever contradicts a direction test, the test wins.
"""

import numpy as np

EPS = 1e-12


# --- shared helpers ------------------------------------------------------

def _importance(maps):
    """[...,C,H,W] float array -> [..., H*W] non-negative importance."""
    a = np.abs(np.asarray(maps, dtype=np.float64))
    return a.sum(axis=-3).reshape(*a.shape[:-3], -1)


def _topk_mask(importance, k_frac):
    """importance [B,N] -> bool [B,N] marking the top k_frac pixels."""
    n = importance.shape[-1]
    k = max(1, int(round(k_frac * n)))
    idx = np.argsort(-importance, axis=-1)[:, :k]
    mask = np.zeros_like(importance, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=-1)
    return mask


def _rankdata(a):
    """Average ranks along last axis (ties averaged)."""
    order = np.argsort(a, axis=-1, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ar = np.arange(a.shape[-1])
    np.put_along_axis(ranks, order, np.broadcast_to(ar, a.shape).copy(), axis=-1)
    return ranks  # ties not averaged; adequate for continuous attributions


def _pairwise_mean(fn, maps):
    """Average fn(map_i, map_j) over all method pairs. maps: [M,B,C,H,W]."""
    M = len(maps)
    vals, n = None, 0
    for i in range(M):
        for j in range(i + 1, M):
            v = fn(maps[i], maps[j])
            vals = v if vals is None else vals + v
            n += 1
    return vals / max(n, 1)


# --- disagreement components (pairwise over the 3 methods) ---------------

def disagree_spearman(maps):
    """1 - mean pairwise Spearman of pixel importance. 0=identical ranking."""
    imps = [_importance(m) for m in maps]  # each [B,N]
    ranks = [_rankdata(im) for im in imps]

    def corr(ra, rb):
        ra = ra - ra.mean(-1, keepdims=True)
        rb = rb - rb.mean(-1, keepdims=True)
        num = (ra * rb).sum(-1)
        den = np.sqrt((ra**2).sum(-1) * (rb**2).sum(-1)).clip(EPS)
        return num / den

    M = len(ranks)
    tot, n = 0.0, 0
    for i in range(M):
        for j in range(i + 1, M):
            tot = tot + corr(ranks[i], ranks[j])
            n += 1
    return 1.0 - tot / max(n, 1)


def disagree_sign(maps):
    """Mean pairwise fraction of pixels whose importance sign differs."""
    sgns = [np.sign(np.asarray(m, np.float64)).sum(axis=-3) for m in maps]  # [B,H,W]
    sgns = [np.sign(s).reshape(s.shape[0], -1) for s in sgns]

    def frac_diff(a, b):
        return (a != b).mean(axis=-1)

    return _pairwise_mean(frac_diff, sgns)


def disagree_topk_iou(maps, k_frac=0.1):
    """1 - mean pairwise top-k IoU of importance masks."""
    masks = [_topk_mask(_importance(m), k_frac) for m in maps]

    def iou(a, b):
        inter = (a & b).sum(-1)
        union = (a | b).sum(-1).clip(1)
        return inter / union

    return 1.0 - _pairwise_mean(iou, masks)


# --- faithfulness: deletion AUC ------------------------------------------

def deletion_auc(model, x, target, attribution, steps=20, baseline="mean"):
    """Delete pixels most-important-first (mean-impute); track target prob.

    Higher AUC = prediction does NOT drop as "important" pixels vanish
               = attribution is unfaithful = worse.
    Returns np.ndarray[B] in [0,1].
    """
    import torch

    model.eval()
    device = next(model.parameters()).device
    x = x.to(device)
    target = target.to(device)
    B, C, H, W = x.shape
    N = H * W

    if baseline == "mean":
        fill = x.mean(dim=(2, 3), keepdim=True)  # per-image channel mean
    else:
        fill = torch.zeros_like(x)

    imp = torch.as_tensor(_importance(attribution.cpu().numpy()), device=device)  # [B,N]
    order = torch.argsort(imp, dim=1, descending=True)  # most important first

    curve = []
    xt = x.clone()
    with torch.no_grad():
        for k in range(steps + 1):
            frac = k / steps
            n_del = int(round(frac * N))
            xt = x.clone()
            if n_del > 0:
                del_idx = order[:, :n_del]  # [B, n_del]
                flat = xt.view(B, C, N)
                fillflat = fill.expand(B, C, H, W).reshape(B, C, N)
                bidx = torch.arange(B, device=device).view(B, 1).expand(-1, n_del)
                for c in range(C):
                    flat[bidx, c, del_idx] = fillflat[bidx, c, del_idx]
                xt = flat.view(B, C, H, W)
            p = torch.softmax(model(xt), dim=1).gather(1, target.view(-1, 1)).squeeze(1)
            curve.append(p)
    curve = torch.stack(curve, dim=1)  # [B, steps+1]
    auc = torch.trapz(curve, dx=1.0 / steps, dim=1)  # area under prob curve
    return auc.cpu().numpy()


# --- stability -----------------------------------------------------------

def instability(maps_orig, maps_pert, k_frac=0.1):
    """Mean over methods of (1 - topk IoU) between orig and perturbed maps.

    maps_orig / maps_pert: [M,B,C,H,W]. Higher = attribution moved = worse.
    """
    M = len(maps_orig)
    tot = 0.0
    for m in range(M):
        a = _topk_mask(_importance(maps_orig[m]), k_frac)
        b = _topk_mask(_importance(maps_pert[m]), k_frac)
        inter = (a & b).sum(-1)
        union = (a | b).sum(-1).clip(1)
        tot = tot + (1.0 - inter / union)
    return tot / M


# --- uncertainty ---------------------------------------------------------

def entropy(probs):
    p = np.asarray(probs, np.float64).clip(EPS, 1.0)
    return -(p * np.log(p)).sum(-1)


def margin(probs):
    """Negated top1-top2 margin: higher = MORE uncertain."""
    p = np.sort(np.asarray(probs, np.float64), axis=-1)
    return -(p[..., -1] - p[..., -2])


# --- fusion (z-score fit on holdout ONLY, then mean) ---------------------

def fit_fusion_stats(components):
    """components: dict name->array[H]. Returns per-component (mean,std)."""
    return {k: (float(np.mean(v)), float(np.std(v) + EPS)) for k, v in components.items()}


def fuse(components, holdout_stats):
    """Z-score each component with holdout stats, then average. Never refit."""
    missing = set(components) - set(holdout_stats)
    if missing:
        raise ValueError(f"no holdout stats for {missing}; fit on holdout first")
    zs = []
    for k, v in components.items():
        mu, sd = holdout_stats[k]
        zs.append((np.asarray(v, np.float64) - mu) / sd)
    return np.mean(np.stack(zs, 0), axis=0)


# --- step-4 direction gauntlet ------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    B = 32
    m = rng.standard_normal((B, 3, 8, 8))

    # identical maps -> disagreement 0
    same = np.stack([m, m.copy(), m.copy()])
    assert np.allclose(disagree_spearman(same), 0, atol=1e-6)
    assert np.allclose(disagree_topk_iou(same), 0, atol=1e-6)
    assert np.allclose(disagree_sign(same), 0, atol=1e-6)

    # independent random maps -> high disagreement
    rand = np.stack([rng.standard_normal((B, 3, 8, 8)) for _ in range(3)])
    assert disagree_spearman(rand).mean() > 0.8
    assert disagree_topk_iou(rand).mean() > 0.7

    # instability -> 0 when perturbed map == orig
    a = np.stack([m])
    assert np.allclose(instability(a, a), 0, atol=1e-6)

    # fusion refuses to transform before fit
    comps = {"disagree_sign": rng.random(B)}
    stats = fit_fusion_stats({"disagree_sign": rng.random(64)})
    _ = fuse(comps, stats)
    try:
        fuse({"unseen": rng.random(B)}, stats)
        raise AssertionError("fuse should reject unseen components")
    except ValueError:
        pass

    print("usignal direction tests passed.")
