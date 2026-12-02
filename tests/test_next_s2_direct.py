"""The analytic direct S2 light (lucid/next/s2_direct.py) against the ray trace, and its gradient."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.slow

X = jnp.array([0.15, 0.15, 0.7414 - 0.02413 - 0.6], jnp.float32)   # case B: 60 cm drift
E = 0.0415


@pytest.fixture(scope='module')
def setup():
    from lucid.next.event import NextEventSimulator, default_params
    from lucid.next.s2_direct import HybridS2
    ev = NextEventSimulator(n_rays=1_000_000, batch=100_000, K=4, seed=0)
    ev1 = NextEventSimulator(n_rays=1_000_000, batch=100_000, K=1, seed=0)
    sipm = np.flatnonzero(np.asarray(ev.detector.sensor_shape) == 'square')
    return ev1, sipm, HybridS2(ev, ev1, sipm), default_params()


def test_direct_matches_ray_trace(setup):
    ev1, sipm, model, p = setup
    traced = np.asarray(ev1.s2(X, E, p)[0], np.float64)[sipm]
    direct = np.asarray(model.direct(X, E, p), np.float64)
    assert abs(direct.sum() / traced.sum() - 1) < 0.01
    top = np.argsort(direct)[-40:]                       # ~1000 rays: MC noise ~3%
    assert abs(traced[top].sum() / direct[top].sum() - 1) < 0.05


def test_reflected_light(setup):
    ev1, sipm, model, p = setup
    refl = np.asarray(model.reflected(X, E, p), np.float64)
    direct = np.asarray(model.direct(X, E, p), np.float64)
    assert refl.min() > -1e-4 * direct.max()            # same first leg: full - K=1 >= 0
    assert 0 < refl.sum() < direct.sum()


def test_direct_gradient_matches_finite_differences(setup):
    _, sipm, model, p = setup
    v = jnp.asarray(np.random.default_rng(0).normal(size=sipm.size), jnp.float32)
    s = lambda x: jnp.dot(v, model.direct(x, E, p))
    g = np.asarray(jax.grad(s)(X), np.float64)
    h = 1e-3
    fd = np.array([(float(s(X + h * e)) - float(s(X - h * e))) / (2 * h)
                   for e in jnp.eye(3, dtype=jnp.float32)])
    np.testing.assert_allclose(g, fd, rtol=2e-2, atol=1e-3 * np.abs(fd).max())
