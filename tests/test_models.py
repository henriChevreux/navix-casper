"""The models (masking, CASPER-k), including a check against the project's PyTorch CASPER-k reference."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from models import apply_model, casper_k, masking, topk_mask, topk_sampler


def _batch(n=2048, a=7, p_allowed=0.5, seed=0, scale=2.0):
    """Random distributions over a actions and allowed sets with at least one allowed action."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, a)) * scale
    allowed = rng.random((n, a)) < p_allowed
    allowed[np.arange(n), rng.integers(a, size=n)] = True
    return jax.nn.softmax(jnp.asarray(logits, jnp.float32), -1), jnp.asarray(allowed)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("model", ["masking", "casper_k"])
def test_samples_only_allowed_actions(model, k):
    p, S = _batch()
    z, T = apply_model(model, p, S, k)
    q = topk_sampler(z, T)
    assert bool(jnp.all(jnp.where(q > 0, S, True)))
    np.testing.assert_allclose(np.asarray(q.sum(-1)), 1.0, atol=1e-5)
    np.testing.assert_array_equal(np.asarray(T.sum(-1)), np.minimum(k, np.asarray(S.sum(-1))))


def test_masking():
    z, T = masking(jnp.array([[0.5, 0.3, 0.2]]), jnp.array([[False, True, True]]), 2)
    np.testing.assert_allclose(np.asarray(z), [[0.0, 0.6, 0.4]], atol=1e-6)
    assert np.asarray(T).tolist() == [[False, True, True]]


@pytest.mark.parametrize("gamma", [0.0, 1.0])
@pytest.mark.parametrize("k", [1, 2, 3])
def test_casper_k_topk_is_T(k, gamma):
    p, S = _batch(seed=1)
    z, T = casper_k(p, S, k, eps=1e-3, gamma=gamma)
    big = np.asarray(S.sum(-1) >= k)
    z, T = np.asarray(z), np.asarray(T)
    assert (np.asarray(topk_mask(jnp.asarray(z), k))[big] == T[big]).all()
    np.testing.assert_allclose(z.sum(-1), 1.0, atol=1e-5)  # mass preserved
    gap = np.where(T, z, 9).min(-1) - np.where(T, -9, z).max(-1)
    assert (gap[big] >= -1e-6).all()


def test_casper_k_leaves_compliant_p_unchanged():
    p = jnp.array([[0.45, 0.45, 0.1]])
    z, _ = casper_k(p, jnp.array([[True, True, False]]), 2)
    np.testing.assert_array_equal(np.asarray(z), np.asarray(p))


def test_casper_k_matches_pytorch_reference():
    torch = pytest.importorskip("torch")
    from casper_k_reference import casper_k as ref  # copy of the project's torch code

    for k in (1, 2, 3):
        for gamma in (0.0, 1.0):
            p, S = _batch(seed=2 + k)
            z, T = casper_k(p, S, k, eps=1e-3, gamma=gamma)
            zr, Tr = ref(torch.tensor(np.asarray(p)), torch.tensor(np.asarray(S)), k=k, eps0=1e-3, gamma=gamma)
            np.testing.assert_allclose(np.asarray(z), zr.numpy(), atol=1e-6)
            assert (np.asarray(T) == Tr.numpy()).all()


def test_masking_stays_finite_when_all_mass_is_forbidden():
    # forward's logit is so large that the allowed probabilities underflow to exactly 0 in float32
    logits = jnp.array([[0.0, 0.0, 120.0]])
    S = jnp.array([[True, True, False]])

    def loss(lg):
        z, T = masking(jax.nn.softmax(lg, -1), S, 2)
        return jnp.log(topk_sampler(z, T)[0, 0])

    z, T = masking(jax.nn.softmax(logits, -1), S, 2)
    np.testing.assert_allclose(np.asarray(z), [[0.5, 0.5, 0.0]])
    assert bool(jnp.all(jnp.isfinite(jax.grad(loss)(logits))))
