"""Gradient test: recover a point deposit position from its S2 (electroluminescence) light with LUCiD.

The S2 sibling of next/fit_point_source.py: same skeleton, but the light comes from the charge path
(NextEventSimulator.s2: electrons drifted to the gate, electroluminescence in the gap, propagation to
the sensors) instead of isotropic rays emitted at the deposit, and the sensors are the SiPMs, where the
S2 image lands.

loss is chi2 = mean((pred - obs)^2).

"""
import os
import jax
import time
import argparse

import numpy as np
import jax.numpy as jnp

from collections import namedtuple
from lucid.next.event import NextEventSimulator, default_params
from lucid.next.s2_direct import HybridS2
from lucid.gradient_analysis import SweepParam, sweep_1d, plot_sweep_1d, find_zero_crossing


DepositParams = namedtuple('DepositParams', 'position')

CFG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'config')
GEOM, PHYS = f'{CFG}/NEXT100_like_geom_config.json', f'{CFG}/NEXT100_like_physics_config.json'
H2, GATE = 0.7414, 0.02413                       # half height; gate 24.13 mm in front of the SiPMs
z_at = lambda drift: H2 - GATE - drift           # drift distance from the gate -> LUCiD z (m)
CASES = [
    dict(name='A', true=[0.15, -0.20, z_at(0.1)]),
    dict(name='B', true=[0.15, 0.15, z_at(0.6)]),
    dict(name='C', true=[0.05, 0.10, z_at(1.1)]),
]
FREE = dict(xy=(0, 1), z=(2,), xyz=(0, 1, 2))
CASE_SWEEP, NPTS, HALF = 'B', 50, 0.3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=200, help='macro-electrons per event')
    ap.add_argument('--n-rays', type=int, default=1_000_000)
    ap.add_argument('--batch', type=int, default=100_000)
    ap.add_argument('--energy-MeV', type=float, default=0.0415, help='deposit energy (Kr83m S2)')
    ap.add_argument('--gain', type=float, default=1, help='known flat gain applied to the S2 light')
    ap.add_argument('--free', choices=list(FREE), default='xy',
                    help='components the fit may move; the S2 light carries no depth, so z wants --free xy')
    ap.add_argument('--seed', type=int, default=0, help='simulator seed (ray lattice and electron draws)')
    ap.add_argument('--data-seed', type=int, default=1,
                    help='seed of the pseudo-data simulation, independent of the model (same seed = chi2 0 at the truth)')
    ap.add_argument('--model', choices=['hybrid', 'lucid'], default='hybrid',
                    help='hybrid: analytic direct light + ray-traced reflected light held fixed (smooth, exact gradient; '
                         'lucid/next/s2_direct.py); lucid: the full ray trace, NextEventSimulator.s2')
    ap.add_argument('--pos-grad-threshold', type=int, default=0,
                    help='LUCiD: steps whose landing positions keep their gradient (None = all K)')
    ap.add_argument('--n-grad-iters', type=int, default=None,
                    help='LUCiD: steps whose directions keep their gradient (None = all K)')
    ap.add_argument('--grad', choices=['ad', 'fd'], default='fd',
                    help='Jacobian by forward-mode autodiff, or central differences over --grad-step')
    ap.add_argument('--grad-step', type=float, default=6e-4, help='central-difference step (m)')
    ap.add_argument('--fd-step', type=float, nargs='+', default=[6e-4, 2e-3], metavar='H',
                    help='--mode check central-difference steps (m)')
    ap.add_argument('--iters', type=int, default=40)
    ap.add_argument('--lr', type=float, nargs=2, default=[5e-4, 1e-4], help='Adam step, start and end (m)')
    ap.add_argument('--out', default='fit_point_source_s2.npz')
    args = ap.parse_args()
    log = lambda *a: print(*a, flush=True)
    axes = list(FREE[args.free])
    for c in CASES:
        c['start'] = [c['true'][0] + 0.002, c['true'][1] + 0.002, c['true'][2]]
        c['true'] = np.array(c['true'], np.float64)

    t0 = time.time()
    ev = NextEventSimulator(n_rays=args.n_rays, batch=args.batch, K=args.K, seed=args.seed,
                             pos_grad_threshold=args.pos_grad_threshold, n_grad_iters=args.n_grad_iters)
    p = default_params() #constantes de carga 
    det = ev.detector
    geom = np.asarray(det.sensor_shape)
    sipm = np.flatnonzero(geom == 'square')
    sq = np.asarray(ev.detector.sensor_shape) == 'square'
    pts = np.asarray(ev.sim.det_geom.sensor_points)  #SiPMs positions in m
    xy = pts[sq, :2] * 1e3
    PT_MM = np.asarray(pts)[sq][:, :3] * 1e3     
    ids = np.asarray(ev.detector.pmt_id)[sq]
    #q   = np.asarray(ev.s2(pos, 0.0415, p)[0], np.float64)[sq] #charge per sipm

    log(f"simulator {time.time()-t0:.1f} s: {sipm.size} SiPMs of {geom.size} sensors, K={args.K}, "
        f"{args.n_rays} rays, E={args.energy_MeV*1e3:.1f} keV, gain {args.gain}, free {args.free}, "
        f"drift v = {p.drift.velocity_cm_us*10:.3f} mm/us")
    sel = jnp.asarray(sipm)
    ev_data = NextEventSimulator(n_rays=args.n_rays, batch=args.batch, K=args.K, seed=args.data_seed)
    if args.model == 'hybrid':
        # Reflected light ray-traced once at the sweep centre (the truth here) and held fixed: it is ~5% of
        # the light on the bright pads and varies slowly. In a fit, refresh it at the current estimate.
        model = HybridS2(ev, NextEventSimulator(n_rays=args.n_rays, batch=args.batch, K=1, seed=args.seed), sipm)
        refl = model.reflected({c['name']: c for c in CASES}[CASE_SWEEP]['true'], args.energy_MeV, p)
    TANG = np.eye(3)[:, axes].T #np.eye(3) creates a 3x3 identity matrix

    """
    Model
    """
    Tang = jnp.asarray(TANG)

    def xc_x(pos):
        q = light(pos) / args.gain                 # the model's light on the SiPMs
        return float(np.sum([(q[i] * xy[:, 0][i]) for i in range(len(q))])), q
    
    def light_b(pos):
        if args.model == 'hybrid':
            return args.gain * model(pos, args.energy_MeV, p, refl)
        return args.gain * jnp.asarray(ev.s2(pos, args.energy_MeV, p)[0])[sel] #flat gain x n_photons 
    
    light_b_jit = jax.jit(light_b)

    @jax.jit
    def light_and_jac_b(pos, tangents):
        f = lambda q: light_b(q)
        q, J = jax.vmap(lambda t: jax.jvp(f, (pos,), (t,)), out_axes=(None, 0))(tangents)
        return q, J.T

    def light(pos):
        return np.asarray(light_b_jit(jnp.asarray(pos, jnp.float32)), np.float64)

    def light_and_jac(pos):
        q, J = light_and_jac_b(jnp.asarray(pos, jnp.float32), Tang)
        return np.asarray(q, np.float64), np.asarray(J, np.float64)

    def chi2(q, obs):
        return float(np.mean((q - obs) ** 2))

    @jax.jit
    def chi2_b(pos, obs):
        return jnp.mean((light_b(pos) - obs) ** 2)

    def chi2_grad(q, J, obs):
        return 2.0 * np.mean(((q - obs))[:, None] * J, axis=0)

    def chi2_grad_fd(pos, obs, h):
        g = np.zeros(len(axes))
        for k, e in enumerate(TANG):
            g[k] = (chi2(light(pos + h * e), obs) - chi2(light(pos - h * e), obs)) / (2 * h)
        return g

    def make_loss_and_grad(obs):
        o = jnp.asarray(obs, jnp.float32)
        def loss_and_grad(pp):
            _p = np.asarray(pp.position, np.float64)
            _xc, _q = xc_x(_p)
            REC.append((float(_p[0]), _xc, _q))
            loss, g = jax.value_and_grad(chi2_b)(jnp.asarray(pp.position, jnp.float64), o)
            return float(loss), DepositParams(position=g)
        return loss_and_grad
    

    t0 = time.time(); _ = light(CASES[0]['true']); tf = time.time() - t0
    t0 = time.time(); _ = light(CASES[0]['true']); t1 = time.time() - t0
    t0 = time.time(); _ = light_and_jac(CASES[0]['true']); tjc = time.time() - t0
    t0 = time.time(); _ = light_and_jac(CASES[0]['true']); tst = time.time() - t0

    """
    LOSS & GRADIENTS
    """
    PT3 = jnp.asarray(np.asarray(pts)[sq], jnp.float32) * 1e3 
    cw = {c['name']: c for c in CASES}[CASE_SWEEP]
    REC = []

    obs_w = args.gain * np.asarray(ev_data.s2(cw['true'], args.energy_MeV, p)[0], np.float64)[sipm]
    base = DepositParams(position=jnp.asarray(np.asarray(cw['true'], np.float64), jnp.float32))

    SWEEPS = [SweepParam(n, 'position', half_width=HALF, index=i, num_points=NPTS, unit='m')
          for n, i in (('X', 0), ('Y', 1), ('Z', 2))]
    t0 = time.time()
    res_1d, sw = {}, dict(case=np.array(CASE_SWEEP), true=cw['true'], half_width=np.array(HALF))
    for sp in SWEEPS:
        REC.clear()
        r = next(iter(sweep_1d(make_loss_and_grad(obs_w), base, [sp]).items()))[1]
        k = r.param.name.lower()
        # central difference at each sweep point, same seed, h = 1 mm (sweep_1d's own differences
        # neighbouring grid points, 12 mm apart, wider than the chi2 bowl in x and y)
        o = jnp.asarray(obs_w, jnp.float32)
        def c2(v):
            q = np.array(cw['true']); q[r.param.index] = v
            return float(chi2_b(jnp.asarray(q, jnp.float32), o))
        r.numerical_grads = np.array([(c2(v + 1e-3) - c2(v - 1e-3)) / 2e-3 for v in r.values])
        res_1d[r.param.name] = r
        rec = np.asarray([(a, b) for a, b, _ in REC])
        Q   = np.stack([qq for *_, qq in REC])                                  
        sw[f'{k}_v'], sw[f'{k}_loss'] = r.values, r.losses
        sw[f'{k}_grad_ad'], sw[f'{k}_grad_num'] = r.gradients, r.numerical_grads
        sw[f'{k}_center'] = np.array(r.param.center)
        sw[f'{k}_x'], sw[f'{k}_xc'] = rec[:, 0], rec[:, 1]
        sw[f'{k}_Q'] = Q
        sw[f'{k}_Qtot'] = Q.sum(1)
        log(f"  {r.param.name}: starts in {r.param.center*1e3:8.2f} mm, "
            f"sweeps {(r.values[-1]-r.values[0])*1e3:+.2f} mm | xc {rec[:,1].min():.1f} .. {rec[:,1].max():.1f}"
            f" | Qtot {Q.sum(1).min():.0f} .. {Q.sum(1).max():.0f}")
    np.savez(f'sweep1d_{CASE_SWEEP}.npz', **sw) 

    for name, r in res_1d.items():
        i = r.param.index
        print(r.param)
        off = (r.values - r.param.center) * 1e3     #offset. Distance between the start or truth position that you give - 'HALF' (0.3 in this case)*1e3.
        j = int(np.nanargmin(r.losses))
        g_num = r.numerical_grads
        cos = float(np.dot(r.gradients, g_num) / (np.linalg.norm(r.gradients) * np.linalg.norm(g_num) + 1e-30))
        z = find_zero_crossing(r.values, r.gradients)
        z_err = np.nan if (z is None or i == 2) else (z - cw['true'][i]) * 1e3
        edge = 'EDGE (minimum out of the window)' if j in (0, len(off) - 1) else 'inside'
        log(f"  {name}: chi2 min {r.losses[j]:9.4f} in {off[j]:+6.2f} mm ({edge})  "
            f"range {np.nanmax(r.losses) - np.nanmin(r.losses):8.4f}  "
            f"cos(grad_AD, grad_num) {cos:+.3f}  zero_AD {z_err:+7.2f} mm from deposit  "
            f"|grad_AD|max {np.abs(r.gradients).max():.3g}  |grad_num|max {np.abs(g_num).max():.3g}")

    os.makedirs('figures/sweep1d', exist_ok=True)
    fig, axes = plot_sweep_1d(res_1d, title=f'case {CASE_SWEEP}: chi2 and gradient vs x, y, z',
                              show_numerical=True,
                              save_path=f'figures/sweep1d/sweep1d_{CASE_SWEEP}.png')

if __name__ == '__main__':
    main()
