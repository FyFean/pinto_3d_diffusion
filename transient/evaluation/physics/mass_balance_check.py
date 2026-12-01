r"""
Mass-balance decomposition for the transient PINTO model.

For the predicted field u_hat, integrating the PDE residual
    r = du/dt - D * lap(u)
over the domain and using the divergence theorem gives

    dM/dt = integral(r dx)  +  D * surface_integral(du/dn dS)
            \______________/     \___________________________/
             PDE violation        flux through the boundary
                                  (should be 0 for Neumann BC)

Integrating both terms over time tells you WHICH violation causes
the mass drift. Check: their sum should match M(t) - M(0)
computed directly from the predictions.

Assumption: each query point is predicted independently of the
other queries (true for PINTO: queries attend only to the IC
keys/values, not to each other). Then per-point derivatives can
be taken in batches with GradientTape.

ADAPT: the two places marked "ADAPT" to your model / data loading.
"""

# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

D = 0.1
N = 32                       # grid points per axis (spacing 1/31)
T_END = 0.6
N_T = 20                     # time samples (60 is fine too, just slower)
CHUNK = 4096                 # lower if you run out of GPU memory

xs = np.linspace(0.0, 1.0, N, dtype=np.float32)
ts = np.linspace(0.0, T_END, N_T, dtype=np.float32)


def make_u_fn(model, ic_coords, ic_values):
    """ADAPT: wrap your model so it maps queries (n, 4) -> u (n,).
    ic_coords: (N^3, 4), ic_values: (N^3, 1) for ONE test case."""
    ic_c = tf.convert_to_tensor(ic_coords[None], tf.float32)
    ic_v = tf.convert_to_tensor(ic_values[None], tf.float32)

    def u_fn(q):
        out = model([q[None], ic_c, ic_v], training=False)  # ADAPT input order
        return tf.reshape(out, [-1])
    return u_fn


def derivatives(u_fn, q):
    """Returns u, grad u (n, 4: x, y, z, t) and lap u for query points q."""
    u_all, g_all, lap_all = [], [], []
    for i in range(0, q.shape[0], CHUNK):
        qc = tf.convert_to_tensor(q[i:i + CHUNK], tf.float32)
        with tf.GradientTape(persistent=True) as t2:
            t2.watch(qc)
            with tf.GradientTape() as t1:
                t1.watch(qc)
                u = u_fn(qc)
            g = t1.gradient(u, qc)
            gx, gy, gz = g[:, 0], g[:, 1], g[:, 2]
        lap = (t2.gradient(gx, qc)[:, 0]
               + t2.gradient(gy, qc)[:, 1]
               + t2.gradient(gz, qc)[:, 2])
        del t2
        u_all.append(u.numpy()); g_all.append(g.numpy()); lap_all.append(lap.numpy())
    return np.concatenate(u_all), np.concatenate(g_all), np.concatenate(lap_all)


def trapz3(f):  # f shape (N, N, N)
    return np.trapz(np.trapz(np.trapz(f, xs, axis=2), xs, axis=1), xs, axis=0)


def trapz2(f):  # f shape (N, N)
    return np.trapz(np.trapz(f, xs, axis=1), xs, axis=0)


def mass_balance(u_fn, ic_values):
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    M0 = trapz3(ic_values.reshape(N, N, N))

    mass, pde_term, flux_term = [], [], []
    for t in ts:
        q = np.stack([X.ravel(), Y.ravel(), Z.ravel(),
                      np.full(X.size, t, np.float32)], axis=1)
        u, g, lap = derivatives(u_fn, q)
        r = g[:, 3] - D * lap

        u3 = u.reshape(N, N, N)
        r3 = r.reshape(N, N, N)
        gx = g[:, 0].reshape(N, N, N)
        gy = g[:, 1].reshape(N, N, N)
        gz = g[:, 2].reshape(N, N, N)

        # outward normal derivative on the 6 faces
        flux = (trapz2(gx[-1]) - trapz2(gx[0])
                + trapz2(gy[:, -1]) - trapz2(gy[:, 0])
                + trapz2(gz[:, :, -1]) - trapz2(gz[:, :, 0]))

        mass.append(trapz3(u3))
        pde_term.append(trapz3(r3))
        flux_term.append(D * flux)

    mass = np.array(mass); pde_term = np.array(pde_term); flux_term = np.array(flux_term)

    # cumulative contributions over time, relative to M0 (in %)
    def cum(f):
        return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(ts))])

    return {
        "t": ts,
        "dM_actual": 100 * (mass - mass[0]) / M0,
        "dM_from_pde": 100 * cum(pde_term) / M0,
        "dM_from_flux": 100 * cum(flux_term) / M0,
        "M_offset_t0": 100 * (mass[0] - M0) / M0,   # error already at t=0
    }


def plot(res, title, path):
    plt.figure(figsize=(6, 4))
    plt.plot(res["t"], res["dM_actual"], "k-", lw=2, label="Dejanska sprememba mase")
    plt.plot(res["t"], res["dM_from_pde"], "--", label="Prispevek ostanka PDE")
    plt.plot(res["t"], res["dM_from_flux"], "--", label="Prispevek toka skozi rob")
    plt.plot(res["t"], res["dM_from_pde"] + res["dM_from_flux"], ":",
             color="grey", label="Vsota (kontrola)")
    plt.axhline(0, color="grey", lw=0.5)
    plt.xlabel("Čas"); plt.ylabel("Sprememba mase glede na $M_0$ (%)")
    plt.title(title); plt.legend(); plt.tight_layout(); plt.savefig(path, dpi=200)
    plt.close()


if __name__ == "__main__":
    # ADAPT: load your trained model and the test set here
    # model = tf.keras.models.load_model(...)
    # for case_id, (ic_coords, ic_values) in test_cases.items():
    #     res = mass_balance(make_u_fn(model, ic_coords, ic_values), ic_values)
    #     print(case_id,
    #           f"actual {res['dM_actual'][-1]:.1f} %",
    #           f"pde {res['dM_from_pde'][-1]:.1f} %",
    #           f"flux {res['dM_from_flux'][-1]:.1f} %",
    #           f"offset@t0 {res['M_offset_t0']:.1f} %")
    #     plot(res, f"Primer {case_id}", f"mass_balance_{case_id}.png")
    pass
