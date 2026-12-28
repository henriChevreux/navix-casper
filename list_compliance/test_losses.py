"""python -m pytest -q list_compliance/test_losses.py   (CPU, ~10 s)"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from losses import casper, casper_l, hinge, rule_loss, semantic_loss, topk_semantic_loss  # noqa: E402

torch.set_default_dtype(torch.float64)


def cases(n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    for _ in range(n):
        V = int(torch.randint(5, 30, (1,), generator=g))
        k = int(torch.randint(1, 5, (1,), generator=g))
        banned = torch.rand(1, V, generator=g) < 0.4
        banned[0, :k] = False
        l = torch.randn(1, V, generator=g) * 3 + 4 * banned * torch.rand(1, V, generator=g)
        yield l, banned, k


def dirty(l, banned, k):
    return bool(banned.gather(-1, l.topk(k, -1).indices).any())


def test_zero_exactly_when_clean():
    for l, b, k in cases():
        d = dirty(l, b, k)
        assert (topk_semantic_loss(l, b, k).item() > 1e-12) == d
        if d:   # a dirty list always costs at least the certificate bound (theorem T3), for the projection and the hinge
            m = min(k, int((~b).sum()))
            assert casper_l(l, b, k, 2.0).item() >= 0.5 * 4 * m / (m + 1) - 1e-9
            assert hinge(l, b, k, 2.0).item() >= 0.5 * 4 - 1e-9


def test_casper_l_matches_qp():
    scipy = pytest.importorskip("scipy.optimize")
    for l, b, k in list(cases(60, 1)):
        a, B = l[0].numpy(), b[0].numpy()
        m = min(k, int((~B).sum()))
        mk = np.sort(a[~B])[::-1][m - 1]
        F = np.where(B)[0]
        if not len(F):
            continue
        f = lambda v: 0.5 * (m * v[0] ** 2 + ((v[1:] - a[F]) ** 2).sum())
        r = scipy.minimize(f, np.r_[1.0, a[F] - 5], method="SLSQP", constraints=[dict(type="ineq", fun=lambda v: mk + v[0] - v[1:] - 2.0)], options=dict(ftol=1e-14, maxiter=500))
        assert abs(r.fun - casper_l(l, b, k, 2.0).item()) < 1e-6


def test_semantic_loss_cannot_certify_a_list():
    """Theorem T2: SL as small as we like, forbidden item still in the top 2."""
    b = torch.tensor([[False, False, False, True]])
    for eps in (1e-2, 1e-6):
        p = torch.tensor([[1 - 1.5 * eps, eps / 4, eps / 4, eps]])
        assert semantic_loss(p.log(), b).item() < 2 * eps and dirty(p.log(), b, 2)
        assert casper_l(p.log(), b, 2).item() > 1


def test_casper_projection_is_feasible_and_gradients_flow():
    for l, b, k in cases(100, 2):
        if int((~b).sum()) < k:
            continue
        for name in ("sl", "slt", "slk", "casperL", "hinge", "casper"):
            x = l.clone().requires_grad_()
            v = rule_loss(name, x, b, k).sum()
            v.backward()
            assert torch.isfinite(v) and torch.isfinite(x.grad).all()
        if dirty(l, b, k):           # a dirty list always costs the probability-space projection something
            assert casper(l, b, k).item() > 0
