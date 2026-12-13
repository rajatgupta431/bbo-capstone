"""
BBO Capstone - query generator (Module 12, first submission; reusable every week)

Folder layout expected (as in the capstone starter pack):
    data/function_1/initial_inputs.npy   data/function_1/initial_outputs.npy
    ...
    data/function_8/initial_inputs.npy   data/function_8/initial_outputs.npy

Optional weekly additions (append each week's portal feedback here):
    data/function_k/new_inputs.npy  (shape: n_new x d)
    data/function_k/new_outputs.npy (shape: n_new,)

Run:  python bbo_week1.py --data data
Output: one portal-ready line per function, e.g. 0.123456-0.654321
"""
import argparse
import os
import warnings
warnings.filterwarnings("ignore")  # GP length-scale bound warnings are expected with ~10 points
import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C

# ---------------- strategy per function ----------------
# acq: "ei" = expected improvement (xi controls exploration)
#      "ucb" = upper confidence bound (kappa controls exploration)
# local_frac: share of candidates sampled near the current best (exploitation)
STRATEGY = {
    # Week 2 settings (after Week 1 results). scale = std of local perturbation.
    1: dict(acq="ucb", kappa=3.0, local_frac=0.2, scale=0.08),  # handled by plume model below
    2: dict(acq="ei",  xi=0.02,  local_frac=0.6, scale=0.08),   # corner query failed (-0.02) -> back near best
    3: dict(acq="ei",  xi=0.01,  local_frac=0.6, scale=0.08),   # x3~0 failed -> refit, search near best
    4: dict(acq="ei",  xi=0.001, local_frac=0.8, scale=0.05),   # new best -0.66 -> exploit
    5: dict(acq="ei",  xi=0.001, local_frac=0.8, scale=0.05),   # new best 2980 -> exploit
    6: dict(acq="ei",  xi=0.001, local_frac=0.8, scale=0.05),   # new best -0.65 -> exploit
    7: dict(acq="ei",  xi=0.01,  local_frac=0.6, scale=0.06),   # 0.85, 2nd best -> balanced near top
    8: dict(acq="ei",  xi=0.001, local_frac=0.8, scale=0.05),   # new best 9.91 -> exploit
}
N_CANDIDATES = 50_000
LOCAL_SCALE = 0.08          # std-dev of Gaussian perturbation around the best point
UPPER = 0.999999            # every coordinate must start with "0."
SEED = 42


def load_function(folder):
    X = np.load(os.path.join(folder, "initial_inputs.npy"))
    y = np.load(os.path.join(folder, "initial_outputs.npy")).ravel()
    nx, ny = os.path.join(folder, "new_inputs.npy"), os.path.join(folder, "new_outputs.npy")
    if os.path.exists(nx) and os.path.exists(ny):
        X = np.vstack([X, np.load(nx).reshape(-1, X.shape[1])])
        y = np.concatenate([y, np.load(ny).ravel()])
    return X, y


def fit_gp(X, y):
    d = X.shape[1]
    kernel = (C(1.0, (1e-3, 1e3))
              * Matern(length_scale=np.full(d, 0.3), length_scale_bounds=(1e-2, 10.0), nu=2.5)
              + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e0)))
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                  n_restarts_optimizer=15, random_state=SEED)
    gp.fit(X, y)
    return gp


def candidates(X, y, rng, local_frac, scale=0.08):
    d = X.shape[1]
    n_local = int(N_CANDIDATES * local_frac)
    glob = rng.uniform(0, UPPER, size=(N_CANDIDATES - n_local, d))
    top = X[np.argsort(y)[-3:]]                     # perturb the 3 best points
    centres = top[rng.integers(0, len(top), n_local)]
    loc = np.clip(centres + rng.normal(0, scale, size=(n_local, d)), 0, UPPER)
    return np.vstack([glob, loc])


def acquisition(gp, Xc, y_best, cfg):
    mu, sd = gp.predict(Xc, return_std=True)
    sd = np.maximum(sd, 1e-12)
    if cfg["acq"] == "ucb":
        score = mu + cfg["kappa"] * sd
    else:
        imp = mu - y_best - cfg["xi"]
        z = imp / sd
        score = imp * norm.cdf(z) + sd * norm.pdf(z)
    return score, mu, sd


def fmt(x):
    return "-".join(f"{v:.6f}" for v in np.clip(x, 0, UPPER))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    print(f"{'F':<3}{'dim':<5}{'n':<4}{'best y':>14}{'pred mu':>12}{'pred sd':>10}  query")
    lines = []
    for k in range(1, 9):
        folder = os.path.join(args.data, f"function_{k}")
        X, y = load_function(folder)
        cfg = STRATEGY[k]
        gp = fit_gp(X, y)
        Xc = candidates(X, y, rng, cfg["local_frac"], cfg.get("scale", LOCAL_SCALE))
        # drop candidates that almost duplicate an existing sample
        dmin = np.min(np.linalg.norm(Xc[:, None, :] - X[None, :, :], axis=2), axis=1)
        Xc = Xc[dmin > 1e-3]
        score, mu, sd = acquisition(gp, Xc, y.max(), cfg)
        i = int(np.argmax(score))
        q = fmt(Xc[i])
        if k == 1:
            # F1: almost all readings ~0, so the GP is flat. Fit a log-quadratic
            # (Gaussian "plume") model to the positive readings and query its centre.
            m = y > 0
            Xp = X[m]
            A = np.c_[np.ones(m.sum()), Xp, Xp**2, Xp[:, 0] * Xp[:, 1]]
            c = np.linalg.lstsq(A, np.log(y[m]), rcond=None)[0]
            H = np.array([[2 * c[3], c[5]], [c[5], 2 * c[4]]])
            q = fmt(np.linalg.solve(H, -c[1:3]))
        lines.append(f"Function {k}: {q}")
        print(f"{k:<3}{X.shape[1]:<5}{len(y):<4}{y.max():>14.6g}{mu[i]:>12.4g}{sd[i]:>10.3g}  {q}")
        print(f"     best x so far: {fmt(X[np.argmax(y)])}   kernel: {gp.kernel_}")

    print("\n--- paste into portal ---")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
