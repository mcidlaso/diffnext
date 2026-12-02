"""S2 light on the SiPMs as analytic direct light plus ray-traced reflected light.

Why: the ray-traced S2 light (``NextEventSimulator.s2``) is a fixed-seed Monte Carlo sum. Each ray
lands on a 1.3 mm pad or misses it, so the predicted light on a pad is a staircase in the deposit
position, and its autodiff gradient comes from the straight-through surrogate of the pad edge. A few
tens of rays reach each bright pad at 1M rays, so the position gradient is noisy and biased (about
1.35x too steep in x and y in the case-B scan), and the chi2 is jagged on the mm scale.

The direct light has a closed form: a macro-electron at the gap height ``z`` sees a pad spanning
[x1, x2] x [y1, y2] (relative to it) at height h = z_pad - z under the solid angle

    Omega = F(x2, y2) - F(x1, y2) - F(x2, y1) + F(x1, y1),   F(x, y) = atan(x y / (h sqrt(x^2 + y^2 + h^2)))

and emits isotropically, uniformly across the EL gap (Gauss-Legendre in depth). That is the
expectation of the K = 1 ray trace with the same macro-electrons, so it is smooth in the deposit
position and its gradient is exact. It matches the ray trace to 0.07% in total and within MC noise
pad by pad.

The reflected light (about 5% of the light on the bright pads, and broad) is ray-traced: the full
simulation minus a K = 1 one with the same seed. The first leg of every ray is identical in both, so
the difference is exactly the reflected light of the full simulation. It is held fixed at a reference
position, so it carries no gradient. In a fit, refresh it at the current estimate every few steps.

Valid for this detector model only: nothing absorbs or scatters between the gap and the SiPM plane,
QE = 1, and the pads do not reflect. ``HybridS2`` checks the physics config and refuses otherwise.
"""
import numpy as np
import jax
import jax.numpy as jnp

from lucid.next.charge import drift_to_gate, electron_arrivals
from lucid.next.event import el_yield


def make_direct_s2(ev, sensor_idx, n_depth=8):
    """Return ``direct(deposit_m, energy_MeV, params)``: expected direct S2 photons on the square
    pads ``sensor_idx`` of ``ev`` (a ``NextEventSimulator``), using its macro-electrons."""
    idx = np.asarray(sensor_idx)
    if not np.all(np.asarray(ev.detector.sensor_shape)[idx] == 'square'):
        raise ValueError('make_direct_s2 handles square pads (the SiPMs) only')
    pts = jnp.asarray(np.asarray(ev.sim.det_geom.sensor_points)[idx], jnp.float32)
    half = jnp.asarray(np.asarray(ev.detector.sensor_half_size)[idx], jnp.float32)[:, None]
    z0, z1 = ev.el_gap_z
    g, w = np.polynomial.legendre.leggauss(n_depth)
    zq = jnp.asarray(z0 + (z1 - z0) * (g + 1) / 2, jnp.float32)
    wq = jnp.asarray(w / 2, jnp.float32)
    F = lambda x, y, h: jnp.arctan(x * y / (h * jnp.sqrt(x * x + y * y + h * h)))

    def direct(deposit_m, energy_MeV, params):
        dep = jnp.asarray(deposit_m, jnp.float32)
        drift = drift_to_gate(dep, ev.gate_z, params.drift)
        n_ph = el_yield(energy_MeV * 1e6 / params.w_ion_eV * drift.survival, params)
        xy = electron_arrivals(dep, drift, ev.normals)                          # (M, 2)
        dx = pts[:, 0:1] - xy[None, :, 0]                                       # (n_pads, M)
        dy = pts[:, 1:2] - xy[None, :, 1]
        x1, x2, y1, y2 = dx - half, dx + half, dy - half, dy + half

        def depth(acc, zw):
            z, wz = zw
            h = pts[:, 2:3] - z
            om = F(x2, y2, h) - F(x1, y2, h) - F(x2, y1, h) + F(x1, y1, h)
            return acc + wz * om.sum(axis=1), None

        om, _ = jax.lax.scan(depth, jnp.zeros(pts.shape[0], jnp.float32), (zq, wq))
        return n_ph / xy.shape[0] * om / (4 * jnp.pi)

    return direct


def _check_optics(ev):
    d = ev.default_detector_params
    bad = []
    if float(d.absorption.absorption_length) < 1e6:
        bad.append('absorption')
    if min(float(d.scattering.scatter_length), float(d.scattering.mie_scatter_length)) < 1e6:
        bad.append('scattering')
    if float(d.reflection.sensor_reflection_rate) != 0:
        bad.append('reflecting pads')
    if float(d.response.qe) != 1 or not np.all(np.asarray(d.per_pmt.qe_corrections) == 1):
        bad.append('QE != 1')
    if bad:
        raise NotImplementedError('the analytic direct light assumes none of: ' + ', '.join(bad))


class HybridS2:
    """S2 light on the pads ``sensor_idx``: analytic direct light + reflected light held fixed.

    ``ev`` is the full simulator (any K); ``ev_k1`` must be the same detector, ``n_rays``, ``batch``
    and ``seed`` with K = 1. Usage::

        model = HybridS2(ev, ev_k1, sipm)
        refl = model.reflected(x_ref, E, params)        # ray-traced once, no gradient
        q = model(x, E, params, refl)                   # smooth in x, exact jax.grad / jvp
    """

    def __init__(self, ev, ev_k1, sensor_idx, n_depth=8):
        _check_optics(ev)
        same = (ev.n_rays == ev_k1.n_rays and ev.batch == ev_k1.batch
                and bool(jnp.all(ev.dirs == ev_k1.dirs)) and bool(jnp.all(ev.keys == ev_k1.keys)))
        if not same:
            raise ValueError('ev_k1 needs the same n_rays, batch and seed as ev')
        self.ev, self.ev_k1 = ev, ev_k1
        self.idx = jnp.asarray(np.asarray(sensor_idx))
        self.direct = make_direct_s2(ev, sensor_idx, n_depth)

    def reflected(self, deposit_m, energy_MeV, params):
        """Ray-traced reflected light on the pads for a deposit at ``deposit_m`` (no gradient)."""
        full = self.ev.s2(deposit_m, energy_MeV, params)[0]
        first = self.ev_k1.s2(deposit_m, energy_MeV, params)[0]
        return jax.lax.stop_gradient((full - first)[self.idx])

    def __call__(self, deposit_m, energy_MeV, params, reflected):
        return self.direct(deposit_m, energy_MeV, params) + reflected
