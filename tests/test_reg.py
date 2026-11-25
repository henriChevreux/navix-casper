"""The regularizers (CASPER restoration, forbidden mass, semantic loss): values and gradient directions."""
import jax
import jax.numpy as jnp
import numpy as np

from models import casper_k
from models.reg import apply_reg, casper_restoration, forbidden_mass, semantic_loss

S = jnp.array([True, True, False])  # action 2 forbidden
LOGITS = jnp.array([1.0, 0.5, 3.0])  # ... and it is the raw argmax


def test_values():
    p = jnp.array([[0.2, 0.3, 0.5]])
    z, _ = casper_k(p, S[None], 2)
    np.testing.assert_allclose(float(forbidden_mass(p, z, S[None])), 0.5, atol=1e-6)
    np.testing.assert_allclose(float(casper_restoration(p, z, S[None])), 0.5 * float(((z - p) ** 2).sum()), atol=1e-7)
    np.testing.assert_allclose(float(semantic_loss(p, z, S[None])), -np.log(0.5), atol=1e-6)
    assert float(apply_reg("none", p, z, S[None])) == 0.0


def test_restoration_vanishes_once_the_rule_is_learned():
    p = jnp.array([[0.45, 0.45, 0.1]])
    z, _ = casper_k(p, S[None], 2)
    assert float(casper_restoration(p, z, S[None])) == 0.0
    assert float(forbidden_mass(p, z, S[None])) > 0.0  # the penalty never switches off
    assert float(semantic_loss(p, z, S[None])) > 0.0  # nor does the semantic loss


def _grad(reg):
    def loss(logits):
        p = jax.nn.softmax(logits)
        z, _ = casper_k(p, S, 2)
        return apply_reg(reg, p, z, S)
    return jax.grad(loss)(LOGITS)


def test_both_push_the_forbidden_logit_down():
    for reg in ("casper_restoration", "forbidden_mass", "semantic_loss"):
        assert _grad(reg)[2] > 0, reg  # gradient descent lowers the forbidden logit
    g = _grad("forbidden_mass")
    assert g[0] < 0 and g[1] < 0


def test_semantic_loss_is_the_penalty_reweighted_by_one_over_allowed_mass():
    p_allowed = float(jax.nn.softmax(LOGITS)[:2].sum())
    np.testing.assert_allclose(np.asarray(_grad("semantic_loss")), np.asarray(_grad("forbidden_mass")) / p_allowed,
                               rtol=1e-5)


def test_semantic_loss_is_zero_without_forbidden_actions_and_finite_when_all_mass_is_forbidden():
    p = jnp.array([[0.0, 0.0, 1.0], [0.2, 0.3, 0.5]])
    allowed = jnp.array([[True, True, False], [True, True, True]])
    assert float(semantic_loss(p[1:], p[1:], allowed[1:])) == 0.0
    assert np.isfinite(float(semantic_loss(p[:1], p[:1], allowed[:1])))
