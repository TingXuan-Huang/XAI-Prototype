"""Attribution methods — raw autograd, no Captum.

Contract:
    attribute(model, x, target, method) -> A[B,3,32,32]
    Each map is normalized per-example to unit L1 (sum of |A| == 1).
    Methods:
        'saliency' : |d logit_target / d x|            (non-negative)
        'ixg'      : x * d logit_target / d x          (signed)
        'ig'       : integrated gradients, black baseline, 20 steps (signed)

Sign note: saliency is magnitude-only. ixg / ig are signed; downstream
disagreement metrics use their signs, so do NOT abs them here.
"""

import torch

EPS = 1e-12


def _target_logits(model, x, target):
    """logit[i, target[i]] summed — its grad wrt x gives per-example dlogit/dx."""
    logits = model(x)
    return logits.gather(1, target.view(-1, 1)).sum()


def _grad(model, x, target):
    x = x.clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    out = _target_logits(model, x, target)
    (grad,) = torch.autograd.grad(out, x)
    return grad


def _l1_normalize(a):
    """Per-example unit-L1 normalization, sign preserved."""
    denom = a.abs().flatten(1).sum(1).clamp_min(EPS).view(-1, 1, 1, 1)
    return a / denom


def saliency(model, x, target):
    return _grad(model, x, target).abs()


def input_x_gradient(model, x, target):
    return x * _grad(model, x, target)


def integrated_gradients(model, x, target, steps=20, baseline=None):
    if baseline is None:
        baseline = torch.zeros_like(x)  # black baseline
    delta = x - baseline
    total = torch.zeros_like(x)
    # Riemann midpoint sum keeps completeness tight.
    for i in range(steps):
        alpha = (i + 0.5) / steps
        interp = baseline + alpha * delta
        total = total + _grad(model, interp, target)
    return delta * total / steps


_METHODS = {
    "saliency": saliency,
    "ixg": input_x_gradient,
    "ig": integrated_gradients,
}


def attribute(model, x, target, method):
    """Dispatch + per-example unit-L1 normalization.

    Args:
        model: nn.Module in eval mode.
        x: [B,3,32,32] float tensor.
        target: [B] long tensor of class indices to attribute to.
        method: one of {'saliency', 'ixg', 'ig'}.
    Returns:
        A[B,3,32,32], unit-L1 per example.
    """
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; choose {list(_METHODS)}")
    was_training = model.training
    model.eval()
    a = _METHODS[method](model, x, target)
    if was_training:
        model.train()
    return _l1_normalize(a.detach())


# --- checkpoints (step 3) ------------------------------------------------

def ig_completeness(model, x, target, steps=20, baseline=None):
    """sum(IG) should ~= f(x) - f(baseline). Returns per-example rel error."""
    if baseline is None:
        baseline = torch.zeros_like(x)
    model.eval()
    with torch.no_grad():
        fx = model(x).gather(1, target.view(-1, 1)).squeeze(1)
        fb = model(baseline).gather(1, target.view(-1, 1)).squeeze(1)
    # Recompute unnormalized IG for the check.
    delta = x - baseline
    total = torch.zeros_like(x)
    for i in range(steps):
        alpha = (i + 0.5) / steps
        total = total + _grad(model, baseline + alpha * delta, target)
    ig_sum = (delta * total / steps).flatten(1).sum(1)
    gap = (fx - fb)
    return (ig_sum - gap).abs() / gap.abs().clamp_min(EPS)


if __name__ == "__main__":
    # Sanity check: on a linear model, saliency must equal |weights|.
    import torch.nn as nn

    torch.manual_seed(0)
    lin = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 2, bias=False))
    W = lin[1].weight.detach()  # [2, 3072]
    x = torch.randn(4, 3, 32, 32)
    tgt = torch.tensor([0, 1, 0, 1])
    raw = _grad(lin, x, tgt)  # d logit_target / d x == W[target]
    expected = W[tgt].view(4, 3, 32, 32)
    print("saliency==|W| grad err:", (raw - expected).abs().max().item())

    A = attribute(lin, x, tgt, "saliency")
    print("unit-L1 check:", A.abs().flatten(1).sum(1))
