#!/usr/bin/env python3
r"""
Paper XXII (Part III, Monograph 2) -- Ancillary Script 2:
Exact KO-6 Internal Factorization, Weighted Light-Fermion Proxy (multi-seed),
Exact Fuzzy S^2_N Dirac Spectrum, Transverse l=2,3 Instability, and
Multi-Seed Four-Axis Scaling for N = 4..10

Baseline (1, 0.25, 0.005), weighted mass proxies and two fixed N*c_F
scans at 1.5 and 12 with direct action/gradient rescaling checks.
Zero PyTorch; NumPy/SciPy only; every check is an explicit _check() raising
RuntimeError, so all checks stay active under `python -O -B -W error`.

  - Chirality-block reduction (used by every optimisation and Hessian):
      D_K = [[0, M], [M^+, 0]] in the gamma_5 eigenbasis with
      M = sum_mu Gamma^mu_{+-} (x) ad(h_mu) (2N^2 x 2N^2), so the spectrum of
      D_K is {+/- s_k} (singular values of M), S = 2 sum_k V(s_k^2).  Reduced
      energy and gradient are cross-checked against the full 4N^2
      eigendecomposition at N = 4 and N = 6, for the single-scale action and
      for a three-scale weighted proxy (errors < 1e-13 at random points and minima: energy
      normalised by max(1, |E|), gradient in the Euclidean 2-norm normalised
      by max(1, ||grad||_2)), and against a central finite difference (< 1e-6).
  - Theorem 3.1 (Exact KO-6 Pfaffian factorization): on a random
      96-dimensional KO-6-compatible block operator at N = 2
      (dim H_+ = 768): ||D_tot^2 - (D_mod^2 x 1_96 + 1_16 x D_F^2)||_F < 1e-11
      and |ln|Pf(M_+)| - (1/8) sum ln det(D_mod^2 + m_a^2)| < 1e-10.
  - Proposition 3.2 (qualitative weighted mass proxy at N = 6, sum w = 0.25):
      three weight sets (heavy only; heavy + light; three-scale) each run
      from the deterministic seeds 1..20
      (x0 = default_rng(seed).standard_normal(4N^2) * 0.25) with certified
      L-BFGS-B (ftol 1e-15, maxcor 30, gtol schedule 2e-7/5e-7/7e-7/9e-7
      over at most 4 stages, with a derivative-based polish and a final
      convergence test if required).  For every seed the JSON stores
      energy, res.success, ||grad||_inf, ker(Delta_mod) (threshold 1e-6),
      ker(D_K) (threshold 1e-4), gap(D_K), Yang-Mills commutator norm,
      Delta R^2 / R^2, Gram eigenvalues, Gram degeneracy pattern (relative
      tolerance 1e-4) and a phase label; per case it stores the best energy,
      basin counts (energies grouped within 1e-6) and the fraction of seeds
      in the best basin.  Checked: every seed is certified
      (res.success and ||grad||_inf < 1e-6).  Phase outcomes are recorded,
      not asserted.
  - Theorem 3.3 (Exact SU(2) fuzzy-S^2_N spectrum): closed-form spectrum of
      D_K[S^2_N] (ker = 4; +/- l with multiplicity 2l+2 and +/- (l+1) with
      multiplicity 2l, l = 1..N-1) verified for N = 2..8 to < 1e-12.
  - Proposition 3.4(1) (transverse H_4 on radially stationary S^2_N, N = 3..7):
      radial optimum with ||grad||_inf < 1e-6 (full stationarity, as implied
      by SO(3) equivariance); central-FD Frobenius Hessian in the h_4 block
      (step 1e-5, zero tolerance 1e-2) with exactly 4 zero modes (l = 0, 1);
      0 negative modes at N = 3, 4; 5 at N = 5, 6 (l = 2); 12 at N = 7
      (l = 2, 3); the h_{1..3}-h_4 mixed Hessian block vanishes (< 1e-6, the
      h_4 -> -h_4 reflection).
  - Proposition 3.4(2) (multi-seed four-axis scaling, N = 4, 5, 6, 7, 8, 9, 10):
      seeds 1..20 through N=6, 1..10 above, protocol as in Proposition 3.2; per-seed
      records as above plus E_best - E(S^2_N) with E(S^2_N) from an exact
      radial minimisation.  Checked: winner certified for every N, and
      E_best < E(S^2_N) for N >= 5.  Monotonic trends are recorded, not
      asserted.

Outputs: `ko6_hierarchy_and_s2_dimensional_inflation_results.json` (LF, sorted keys).
Wall-clock time is printed to stdout only.
"""

import json
import math
import os
import pathlib
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import scipy.linalg as la
import scipy.optimize as spo

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
g1 = np.kron(sx, I2)
g2 = np.kron(sy, I2)
g3 = np.kron(sz, sx)
g4 = np.kron(sz, sy)
g5 = np.kron(sz, sz)
GAMMAS = [g1, g2, g3, g4]
AXIALS = [1j * g @ g5 for g in GAMMAS]
C_REG = g2 @ g4
P_IDX = [0, 3]
M_IDX = [1, 2]
ALPHA, CF, D2 = 1.0, 0.25, 0.005
SEEDS = list(range(1, 21))


CHECKS = {"passed": 0, "failed": 0}


def _check(cond, msg):
    CHECKS["passed" if cond else "failed"] += 1
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def J_swap(N):
    P = np.zeros((N * N, N * N), dtype=complex)
    for i in range(N):
        for j in range(N):
            P[j * N + i, i * N + j] = 1.0
    return P


def pfaffian_skew(A):
    n = A.shape[0]
    _check(n % 2 == 0 and la.norm(A + A.T) < 1e-9 * max(1.0, la.norm(A)), "Invalid skew matrix for Pfaffian")
    M = A.astype(complex).copy()
    log_abs = 0.0
    phase = 1.0 + 0j
    for k in range(0, n - 1, 2):
        kp = k + 1 + int(np.argmax(np.abs(M[k + 1 :, k])))
        if np.abs(M[kp, k]) < 1e-15:
            return -np.inf, 0.0 + 0j
        if kp != k + 1:
            M[[k + 1, kp], :] = M[[kp, k + 1], :]
            M[:, [k + 1, kp]] = M[:, [kp, k + 1]]
            phase = -phase
        piv = M[k, k + 1]
        log_abs += float(np.log(np.abs(piv)))
        phase *= piv / np.abs(piv)
        if k + 2 < n:
            v = M[k, k + 2 :] / piv
            w = M[k + 1, k + 2 :]
            M[k + 2 :, k + 2 :] += np.outer(w, v) - np.outer(v, w)
    return log_abs, phase


def build_KO6_internal_96(rng):
    nb = 24
    Ib = np.eye(nb, dtype=complex)
    Zb = np.zeros((nb, nb), dtype=complex)
    gamma_F = la.block_diag(Ib, -Ib, -Ib, Ib)
    J_F = np.block([[np.zeros((2 * nb, 2 * nb)), np.eye(2 * nb)],
                    [np.eye(2 * nb), np.zeros((2 * nb, 2 * nb))]]).astype(complex)
    Y = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    M_raw = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
    M = 0.5 * (M_raw + M_raw.T)
    D_F = np.block([
        [Zb, Y, Zb, Zb],
        [Y.conj().T, Zb, Zb, M],
        [Zb, Zb, Zb, Y.conj()],
        [Zb, M.conj().T, Y.T, Zb],
    ])
    return D_F, gamma_F, J_F


def chirality_blocks():
    _check(np.array_equal(g5, np.diag(np.array([1.0, -1.0, -1.0, 1.0], dtype=complex))), "gamma_5 is not diag(1,-1,-1,1)")
    blocks = []
    for G in AXIALS:
        pp = float(np.max(np.abs(G[np.ix_(P_IDX, P_IDX)])))
        mm = float(np.max(np.abs(G[np.ix_(M_IDX, M_IDX)])))
        _check(pp == 0.0 and mm == 0.0, "Axial Gamma^mu is not chirality-odd")
        blocks.append(G[np.ix_(P_IDX, M_IDX)])
    return np.array(blocks)


BLK = chirality_blocks()


class SpectralModel:
    """S = (1/(4N)) Tr F(D_K^2) - sum_r (w_r/4) ln det(D_K^2 + m_r^2), F(x) = x e^{alpha x},
    evaluated on the 2N^2 chirality block M of D_K (coordinates: per h_mu, N real
    diagonal entries followed by (Re, Im) of the upper triangle in row-major order).
    Guard: alpha*max(e^2) > 200 (or non-finite / |x| > 1e6) returns a large finite
    energy with zero gradient so that line searches backtrack."""

    def __init__(self, N, alpha, weights, guard_energy=1e100):
        self.N = int(N)
        self.alpha = float(alpha)
        self.wts = np.array([float(w) for w, _ in weights])
        self.m2 = np.array([float(m) for _, m in weights])
        self.guard_energy = guard_energy
        self.di = np.arange(self.N)
        self.iu, self.ju = np.triu_indices(self.N, 1)
        self.eye = np.eye(self.N)
        self.ncoord = 4 * self.N * self.N

    def unpack(self, x):
        N = self.N
        X = np.asarray(x, dtype=float).reshape(4, N * N)
        H = np.zeros((4, N, N), dtype=complex)
        H[:, self.di, self.di] = X[:, :N]
        off = X[:, N::2] + 1j * X[:, N + 1::2]
        H[:, self.iu, self.ju] = off
        H[:, self.ju, self.iu] = np.conj(off)
        return H

    def pack(self, H):
        N = self.N
        H = np.asarray(H, dtype=complex)
        out = np.empty((4, N * N))
        out[:, :N] = H[:, self.di, self.di].real
        off = H[:, self.iu, self.ju]
        out[:, N::2] = off.real
        out[:, N + 1::2] = off.imag
        return out.ravel()

    def build_M(self, H):
        N = self.N
        I = self.eye
        HT = np.transpose(H, (0, 2, 1))
        K = (H[:, :, None, :, None] * I[None, None, :, None, :]
             - I[None, :, None, :, None] * HT[:, None, :, None, :]).reshape(4, N * N, N * N)
        return np.einsum("mst,mab->satb", BLK, K).reshape(2 * N * N, 2 * N * N)

    def potential(self, w):
        ex = np.exp(self.alpha * w)
        V = w * ex / (4.0 * self.N) - np.sum((self.wts[:, None] / 4.0) * np.log(w[None, :] + self.m2[:, None]), axis=0)
        Vp = (1.0 + self.alpha * w) * ex / (4.0 * self.N) - np.sum((self.wts[:, None] / 4.0) / (w[None, :] + self.m2[:, None]), axis=0)
        return V, Vp

    def eval(self, x):
        N = self.N
        x = np.asarray(x, dtype=float)
        if (not bool(np.all(np.isfinite(x)))) or float(np.max(np.abs(x))) > 1e6:
            return self.guard_energy, np.zeros(self.ncoord), None
        M = self.build_M(self.unpack(x))
        U, s, Vh = np.linalg.svd(M)
        w = s * s
        if self.alpha * float(w[0]) > 200.0:
            return self.guard_energy, np.zeros(self.ncoord), None
        V, Vp = self.potential(w)
        E = 2.0 * float(np.sum(V))
        Y = (Vh.conj().T * (Vp * s)) @ U.conj().T
        Y4 = Y.reshape(2, N, N, 2, N, N)
        Ptr = np.einsum("tcbsab->tcsa", Y4)
        Qtr = np.einsum("tadsab->tdsb", Y4)
        Gh = np.einsum("mst,tcsa->mac", BLK, Ptr) - np.einsum("mst,tdsb->mdb", BLK, Qtr)
        g = np.empty((4, N * N))
        g[:, :N] = Gh[:, self.di, self.di].real
        g[:, N::2] = (Gh[:, self.iu, self.ju] + Gh[:, self.ju, self.iu]).real
        g[:, N + 1::2] = (Gh[:, self.ju, self.iu] - Gh[:, self.iu, self.ju]).imag
        return E, 4.0 * g.ravel(), s[::-1].copy()

    def eg(self, x):
        E, g, _ = self.eval(x)
        return E, g


def full_reference_eg(model, x):
    """Legacy full 4N^2 evaluation (eigendecomposition of D_K) used only for cross-checks."""
    N = model.N
    H = model.unpack(x)
    IN = np.eye(N, dtype=complex)
    Ks = [np.kron(H[m], IN) - np.kron(IN, H[m].T) for m in range(4)]
    D = sum(np.kron(AXIALS[m], Ks[m]) for m in range(4))
    D = 0.5 * (D + D.conj().T)
    ev, U = la.eigh(D)
    e2 = ev * ev
    V, Vp = model.potential(e2)
    E = float(np.sum(V))
    G_D = (U * (2.0 * ev * Vp)) @ U.conj().T
    G4 = G_D.reshape(4, N, N, 4, N, N)
    blocks = []
    for mu in range(4):
        M_mu = np.einsum("sabtcd,ts->abcd", G4, AXIALS[mu])
        G_h = np.einsum("abcb->ac", M_mu) - np.einsum("abad->bd", M_mu).T
        G_h = 0.5 * (G_h + G_h.conj().T)
        b = np.empty(N * N)
        b[:N] = G_h[model.di, model.di].real
        off = G_h[model.iu, model.ju]
        b[N::2] = 2.0 * off.real
        b[N + 1::2] = 2.0 * off.imag
        blocks.append(b)
    return E, np.concatenate(blocks), np.sort(np.abs(ev))


def crosscheck_reduced_vs_full(model, x, label):
    E_r, g_r, s_r = model.eval(x)
    E_f, g_f, absev = full_reference_eg(model, x)
    err_E = abs(E_r - E_f) / max(1.0, abs(E_f))
    err_g = float(la.norm(g_r - g_f)) / max(1.0, float(la.norm(g_f)))
    spec_err = float(np.max(np.abs(np.sort(np.repeat(s_r, 2)) - absev))) / max(1.0, float(absev[-1]))
    _check(err_E < 1e-13 and err_g < 1e-13, f"Reduced 2N^2 vs full 4N^2 mismatch at {label}: E {err_E:.3e}, grad {err_g:.3e}")
    _check(spec_err < 1e-12, f"Reduced singular values vs full spectrum mismatch at {label}: {spec_err:.3e}")
    rng = np.random.default_rng(5252 + model.N)
    v = rng.standard_normal(x.size)
    v /= la.norm(v)
    hstep = 1e-6
    dfd = (model.eval(x + hstep * v)[0] - model.eval(x - hstep * v)[0]) / (2.0 * hstep)
    dan = float(np.dot(g_r, v))
    fd_rel = abs(dfd - dan) / max(1.0, abs(dan))
    _check(fd_rel < 1e-6, f"Reduced gradient finite-difference mismatch at {label}: {fd_rel:.3e}")
    return {"label": label, "E_full": E_f, "N": model.N, "rel_err_energy": err_E, "rel_err_gradient_2norm": err_g,
            "rel_err_doubled_singular_values_vs_abs_spectrum": spec_err, "fd_directional_rel_err": fd_rel}


def su2_gens(N):
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1, -1)
    Jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1).astype(complex)
    return np.array([0.5 * (Jp + Jp.T), -0.5j * (Jp - Jp.T), np.diag(m).astype(complex), np.zeros((N, N), dtype=complex)])


def certified_lbfgs(model, x0):
    """L-BFGS-B (ftol 1e-15, maxcor 30, maxls 40) restarted from its own endpoint with
    fresh curvature memory (at most 4 stages, gtol schedule 2e-7, 5e-7, 7e-7, 9e-7;
    maxiter 1500 and maxfun 2500 per stage) until res.success and ||grad||_inf < 1e-6.
    Same L-BFGS-B stages in Scripts 2 and 3. Script 2 may then polish."""
    x = np.array(x0, dtype=float)
    stages = []
    res = None
    E = np.inf
    ginf = np.inf
    for gtol in [2e-7, 5e-7, 7e-7, 9e-7]:
        res = spo.minimize(
            model.eg,
            x,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 1500, "maxfun": 2500, "ftol": 1e-15, "gtol": gtol, "maxcor": 30, "maxls": 40},
        )
        x = np.array(res.x, dtype=float)
        E, g = model.eg(x)
        ginf = float(np.max(np.abs(g)))
        stages.append({"gtol": gtol, "success": bool(res.success), "nit": int(res.nit), "nfev": int(res.nfev), "grad_inf_norm": ginf, "message": str(res.message)})
        if bool(res.success) and ginf < 1e-6:
            break
    return x, float(E), ginf, bool(res.success), stages


def degeneracy_pattern(vals_desc, rel_tol=1e-4):
    scale = max(float(vals_desc[0]), 1e-12)
    groups = [1]
    for i in range(1, len(vals_desc)):
        if abs(float(vals_desc[i - 1]) - float(vals_desc[i])) <= rel_tol * scale:
            groups[-1] += 1
        else:
            groups.append(1)
    return "+".join(str(k) for k in groups)


def classify(model, x):
    N = model.N
    H = model.unpack(x)
    tr = np.einsum("mii->m", H) / N
    H = H - tr[:, None, None] * np.eye(N)[None, :, :]
    xc = model.pack(H)
    _, _, s = model.eval(xc)
    IN = np.eye(N, dtype=complex)
    Ks = [np.kron(H[m], IN) - np.kron(IN, H[m].T) for m in range(4)]
    evDel = np.sort(la.eigvalsh(sum(K @ K for K in Ks)))
    kd = int(np.sum(evDel < 1e-6))
    kz = int(np.sum(s < 1e-4))
    gap = float(s[kz]) if kz < s.size else 0.0
    ym = float(sum(la.norm(H[m] @ H[n] - H[n] @ H[m]) ** 2 for m in range(4) for n in range(m + 1, 4)))
    R2 = la.eigvalsh(np.einsum("mij,mjk->ik", H, H))
    G = np.einsum("mij,nji->mn", H, H).real
    lam = np.sort(la.eigvalsh(G))[::-1]
    if kd == N:
        phase = "PhaseI_commuting_dust" if ym < 1e-6 else "commutant_dim_N_noncommuting"
    elif kd == 1 and 2 * kz == 4:
        phase = "PhaseIII_connected_minimal_nullity"
    else:
        phase = f"other_kerDelta{kd}_kerDK{2 * kz}"
    return {
        "ker_Delta": kd,
        "ker_DK": 2 * kz,
        "gap_DK": gap,
        "ym": ym,
        "R2_spread": float((R2.max() - R2.min()) / R2.mean()),
        "gram4_eigs": [float(v) for v in lam],
        "gram4_ratio_lam4_over_lam1": float(lam[3] / lam[0]),
        "gram_degeneracy_pattern": degeneracy_pattern(lam),
        "phase": phase,
    }


def multiseed_suite(model, label, start_scale=0.25):
    seeds = SEEDS if model.N <= 6 else SEEDS[:10]
    per_seed = []
    best_x = None
    for seed in seeds:
        x0 = np.random.default_rng(seed).standard_normal(model.ncoord) * start_scale
        xs, Es, gi, succ, stages = certified_lbfgs(model, x0)
        # Below the resolution of differences in E, minimise along -g using
        # directional derivatives. Keep the same absolute gradient criterion.
        polish = 0
        needs_polish = not succ or gi >= 1e-6
        while needs_polish and 8e-7 <= gi < 1e-4 and polish < 200:
            _, g = model.eg(xs)
            curvature = float(g @ (g - model.eg(xs - 0.001*g)[1])) / 0.001
            _check(curvature > 0, "nonpositive directional curvature in polish")
            xs = xs - (float(g @ g) / curvature)*g
            Es, g = model.eg(xs)
            gi = float(la.norm(g, np.inf))
            polish += 1
        if needs_polish:
            final = spo.minimize(model.eg, xs, method="L-BFGS-B", jac=True,
                                 options={"gtol": 9e-7, "ftol": 1e-15, "maxcor": 30, "maxls": 40})
            xs, Es, succ = final.x, float(final.fun), bool(final.success)
            gi = float(la.norm(final.jac, np.inf))
            stages.append(dict(nit=final.nit, nfev=final.nfev, message=str(final.message)))
        _check(succ and gi < 1e-6 and Es < model.guard_energy,
               f"{label} seed {seed} did not converge: {gi}, {Es}")
        if not per_seed or Es < min(r["E"] for r in per_seed):
            best_x = xs.copy()
        rec = {"seed": seed, "polish_steps": polish, "E": Es, "success": succ, "grad_inf_norm": gi, "n_stages": len(stages),
               "nit_total": int(sum(st["nit"] for st in stages)), "nfev_total": int(sum(st["nfev"] for st in stages)),
               "stage_messages": [st["message"] for st in stages]}
        rec.update(classify(model, xs))
        per_seed.append(rec)
    best = min(per_seed, key=lambda r: r["E"])
    _check(best["success"] and best["grad_inf_norm"] < 1e-6, f"{label}: best seed {best['seed']} not certified (success={best['success']}, |g|={best['grad_inf_norm']:.2e})")
    energies = sorted(r["E"] for r in per_seed)
    basins = []
    for e in energies:
        if basins and abs(e - basins[-1][0]) < 1e-6:
            basins[-1][1] += 1
        else:
            basins.append([e, 1])
    n_best = int(sum(1 for r in per_seed if abs(r["E"] - best["E"]) < 1e-6))
    return {
        "seeds": seeds,
        "start_scale": start_scale,
        "per_seed": per_seed,
        "best_seed": best["seed"],
        "E_best": best["E"],
        "basin_counts": [{"E": float(e), "count": int(c)} for e, c in basins],
        "n_distinct_basins": len(basins),
        "n_seeds_in_best_basin": n_best,
        "fraction_best_basin": n_best / len(seeds),
        "all_seeds_certified": bool(all(r["success"] and r["grad_inf_norm"] < 1e-6 for r in per_seed)),
        "winner": {k: v for k, v in best.items() if k != "stage_messages"},
    }, best_x


def s2_radial(model, xatol=1e-12):
    """Radial minimum of E(r J_a): bounded Brent, then up to 3 Newton steps on dE/dr
    (Brent alone resolves r only to ~sqrt(machine eps) * r)."""
    mats = su2_gens(model.N)
    opt = spo.minimize_scalar(lambda r: model.eval(model.pack(r * mats))[0], bounds=(1e-3, 2.0), method="bounded", options={"xatol": xatol})
    r_s = float(opt.x)
    u = model.pack(mats)

    def fprime(rr):
        return float(np.dot(model.eg(model.pack(rr * mats))[1], u))

    for _ in range(3):
        hh = 1e-6 * max(r_s, 1e-3)
        f2 = (fprime(r_s + hh) - fprime(r_s - hh)) / (2.0 * hh)
        if not f2 > 0.0:
            break
        step = fprime(r_s) / f2
        r_s -= step
        if abs(step) < 1e-15:
            break
    x_s = model.pack(r_s * mats)
    return r_s, x_s, float(model.eval(x_s)[0])


def fixed_product_scan():
    """Optimise in original units. Check S[s*x] and its gradient in master units."""
    rows = []
    for nc in (1.5, 12.0):
        q = nc / 12.0
        for N in range(4, 11):
            cf = nc / N
            m = SpectralModel(N, ALPHA, [(cf, D2)])
            master = SpectralModel(N, ALPHA * q, [(12.0 / N, D2 / q)])
            r, x, sphere = s2_radial(m)
            J3 = su2_gens(N)[2]
            Y = J3 @ J3 - (N*N - 1) / 12 * np.eye(N)
            d = np.zeros_like(m.unpack(x))
            d[3] = Y / la.norm(Y)
            v = m.pack(d)
            h = 1e-5
            l2 = float(v @ (m.eg(x+h*v)[1] - m.eg(x-h*v)[1]) / (2*h))
            _check(la.norm(m.eg(x)[1]) < 1e-8 and l2 < 0, f"stationarity or l2 at {N}, {nc}")
            # Smaller starts avoid the exponentially steep high-energy tail.
            suite, best = multiseed_suite(m, f"N*cF={nc}, N={N}", 0.1)
            _check(suite["E_best"] < sphere, f"fixed-product competitor N={N}, NcF={nc}")
            constant = -cf*N*N*math.log(q)
            errors = []
            for point in (best, best + 0.01*np.cos(np.arange(m.ncoord))):
                E, g = m.eg(point)
                Em, gm = master.eg(point / math.sqrt(q))
                errs = [abs(E - (q*Em + constant)), float(la.norm(g - math.sqrt(q)*gm))]
                _check(max(errs) < 1e-10, f"scaling identity: {errs}")
                errors.append(errs)
            Em = master.eg(best / math.sqrt(q))[0]
            restored = q*Em + constant
            if nc == 1.5 and N == 6:
                _check(round(restored, 6) == 15.363204, "N=6 scaled optimum")
            _check(suite["winner"]["ker_Delta"] == 1 and suite["winner"]["ker_DK"] == 4,
                   "fixed-product winner nullities")
            suite.update(N=N, N_cF=nc, c_F=cf, alpha_m=master.alpha, delta_m2=D2/q,
                         c_F_master=12/N, r_star=r, E_S2=sphere, lambda_l2=l2,
                         E_diff_best_minus_S2=suite["E_best"]-sphere, E_master=Em,
                         additive_constant=constant, E_restored=restored,
                         scaling_abs_E_and_gradient_errors=errors)
            rows.append(suite)
            print(f"  NcF={nc} N={N}: E={restored:.6f} l2={l2:.6f} ratio={suite['winner']['gram4_ratio_lam4_over_lam1']:.5f}", flush=True)
    return rows


def main():
    t_start = time.perf_counter()
    rng = np.random.default_rng(2026121322)
    results = {"script": "verify_ko6_hierarchy_and_s2_dimensional_inflation.py",
               "parameter_point": {"alpha": ALPHA, "c_F": CF, "delta2": D2}}

    # =====================================================================
    # THEOREM 3.1: Exact 96-dim KO-6 Factorization
    # =====================================================================
    print("=== Theorem 3.1: Exact 96-dim KO-6 Pfaffian Factorization ===")
    D_F96, gamma_F96, J_F96 = build_KO6_internal_96(rng)
    N_pf = 2
    hs_pf = []
    for _ in range(4):
        Mr = rng.standard_normal((N_pf, N_pf)) + 1j * rng.standard_normal((N_pf, N_pf))
        hs_pf.append(0.5 * (Mr + Mr.conj().T))
    D_M = sum(np.kron(AXIALS[mu], left_op(hs_pf[mu]) - right_op(hs_pf[mu])) for mu in range(4))
    D_M = 0.5 * (D_M + D_M.conj().T)
    g_M = np.kron(g5, np.eye(N_pf * N_pf, dtype=complex))
    J_M = np.kron(C_REG, J_swap(N_pf))
    D_tot = np.kron(D_M, np.eye(96)) + np.kron(g_M, D_F96)
    g_tot = np.kron(g_M, gamma_F96)
    J_tot = np.kron(J_M, J_F96)
    err_sq = float(la.norm(D_tot @ D_tot - (np.kron(D_M @ D_M, np.eye(96)) + np.kron(np.eye(16), D_F96 @ D_F96))))
    idx_p = np.where(np.diag(g_tot).real > 0.5)[0]
    la_pf, _ = pfaffian_skew((J_tot.conj().T @ D_tot)[np.ix_(idx_p, idx_p)])
    e2_M = la.eigvalsh(D_M) ** 2
    m2_F = la.eigvalsh(D_F96) ** 2
    la_sum = 0.125 * float(np.sum(np.log(e2_M[:, None] + m2_F[None, :])))
    err_pf_fact = abs(la_pf - la_sum)
    _check(err_sq < 1e-11 and err_pf_fact < 1e-10, f"KO-6 factorization failed: sq={err_sq}, pf={err_pf_fact}")
    print(f"  96-dim KO-6 factorization (dim H_+={len(idx_p)}): |D_tot^2 - sum|_F={err_sq:.2e}, |ln|Pf|-sum/8|={err_pf_fact:.2e}")

    # =====================================================================
    # Chirality-block reduction cross-checks
    # =====================================================================
    print("=== Chirality-block reduction: reduced 2N^2 vs full 4N^2 ===")
    xchk = []
    three_scale = [(0.05, 0.50), (0.05, 0.05), (0.15, 0.001)]
    for N_c, wts, seed, lab in [(4, [(CF, D2)], 41, "single-scale"), (6, [(CF, D2)], 42, "single-scale"), (6, three_scale, 43, "three-scale")]:
        mdl = SpectralModel(N_c, ALPHA, wts)
        x_t = np.random.default_rng(seed).standard_normal(mdl.ncoord) * 0.25
        row = crosscheck_reduced_vs_full(mdl, x_t, f"N={N_c} {lab}")
        xchk.append(row)
        print(f"  N={N_c} {lab}: rel dE={row['rel_err_energy']:.2e}, rel dgrad={row['rel_err_gradient_2norm']:.2e}, FD={row['fd_directional_rel_err']:.2e}")
    results["chirality_block_reduction_crosscheck"] = xchk

    # =====================================================================
    # PROPOSITION 3.2: Qualitative weighted mass proxy at N = 6 (multi-seed)
    # =====================================================================
    print("=== Proposition 3.2: Weighted mass proxy at N = 6 (seeds 1..20) ===")
    hier_out = {}
    for label, mw in [
        ("Heavy_Majorana_only", [(0.25, 0.25)]),
        ("Heavy_plus_Light_SM", [(0.15, 0.25), (0.10, 0.002)]),
        ("Three_scale_hierarchy", three_scale),
    ]:
        suite, best_x = multiseed_suite(SpectralModel(6, ALPHA, mw), f"Prop 3.2 {label}")
        if mw == three_scale:
            xchk.append(crosscheck_reduced_vs_full(SpectralModel(6, ALPHA, mw), best_x, "N=6 three-scale minimum"))
        suite["mass_weights"] = [[float(w), float(m)] for w, m in mw]
        suite["sum_w"] = float(sum(w for w, _ in mw))
        hier_out[label] = suite
        w = suite["winner"]
        phases = [r["phase"] for r in suite["per_seed"]]
        print(f"  {label:22s}: E_best={suite['E_best']:.6f} (seed {suite['best_seed']}, {suite['n_seeds_in_best_basin']}/{len(suite['seeds'])} in best basin), "
              f"winner ker={w['ker_Delta']}/{w['ker_DK']}, gap={w['gap_DK']:.4f}, YM={w['ym']:.2e}, phases={sorted(set(phases))}")
    results["theorem_3_1_ko6_factorization_and_prop_3_2_proxy"] = {
        "direct_96dim_ko6_N2": {
            "dim_H_plus": int(len(idx_p)),
            "err_D_tot_sq_decomposition_frobenius": err_sq,
            "err_log_abs_pf_vs_mass_sum": err_pf_fact,
        },
        "proxy_note": "sum_r w_r = 0.25 in the proxy versus d_F/2 = 48 for the exact 96-dim Pfaffian weight; qualitative only",
        "N6_weighted_proxy_multiseed": hier_out,
    }

    # =====================================================================
    # THEOREM 3.3: Exact Fuzzy S^2_N Spectrum
    # =====================================================================
    print("=== Theorem 3.3: Exact Fuzzy S^2_N Dirac spectrum ===")
    s2_spec_checks = {}
    for N_s in range(2, 9):
        mats = su2_gens(N_s)
        Ks = [left_op(h) - right_op(h) for h in mats]
        DK = sum(np.kron(AXIALS[m], Ks[m]) for m in range(4))
        ev_num = np.sort(la.eigvalsh(0.5 * (DK + DK.conj().T)))
        ev_th = [0.0] * 4
        for l_val in range(1, N_s):
            ev_th.extend([float(l_val)] * (2 * l_val + 2))
            ev_th.extend([-float(l_val)] * (2 * l_val + 2))
            ev_th.extend([float(l_val + 1)] * (2 * l_val))
            ev_th.extend([-float(l_val + 1)] * (2 * l_val))
        ev_th = np.sort(np.array(ev_th, dtype=float))
        _check(len(ev_th) == 4 * N_s * N_s, "Analytic eigenvalue count mismatch")
        max_err = float(np.max(np.abs(ev_num - ev_th)))
        ker_num = int(np.sum(np.abs(ev_num) < 1e-10))
        _check(max_err < 1e-12 and ker_num == 4, f"Exact S^2_{N_s} spectrum failed: err={max_err}, ker={ker_num}")
        s2_spec_checks[f"N={N_s}"] = {"ker_DK": ker_num, "max_abs_eig_err": max_err}
    print("  Verified exact closed-form D_K[S^2_N] spectrum (ker=4) for all N = 2..8 to < 1e-12.")

    # =====================================================================
    # PROPOSITION 3.4(1): Transverse H_4 on stationary S^2_N, N = 3..7
    # =====================================================================
    print("=== Proposition 3.4(1): Transverse H_4 multiplets on S^2_N ===")
    h4_table = {}
    for N_h in [3, 4, 5, 6, 7]:
        mdl = SpectralModel(N_h, ALPHA, [(CF, D2)])
        r_s, x_s2, E_s2 = s2_radial(mdl)
        _, g0 = mdl.eg(x_s2)
        ginf0 = float(np.max(np.abs(g0)))
        _check(ginf0 < 1e-6, f"S^2_{N_h} not fully stationary after radial optimisation: {ginf0}")
        n_blk = N_h * N_h
        Hcol = np.zeros((4 * n_blk, n_blk))
        h_eps = 1e-5
        for i in range(n_blk):
            xp = x_s2.copy()
            xp[3 * n_blk + i] += h_eps
            xm = x_s2.copy()
            xm[3 * n_blk + i] -= h_eps
            Hcol[:, i] = (mdl.eg(xp)[1] - mdl.eg(xm)[1]) / (2.0 * h_eps)
        H4 = Hcol[3 * n_blk :, :]
        mixed = float(np.max(np.abs(Hcol[: 3 * n_blk, :])))
        w = np.array([1.0] * N_h + [2.0] * (n_blk - N_h))
        inv_sw = 1.0 / np.sqrt(w)
        H4_frob = 0.5 * (H4 + H4.T) * np.outer(inv_sw, inv_sw)
        _check(mixed < 1e-6 * max(1.0, float(np.max(np.abs(H4)))), f"h_(1..3)-h_4 mixed Hessian block not zero at N={N_h}: {mixed}")
        ev4 = np.sort(la.eigvalsh(H4_frob))
        u4, c4 = np.unique(np.round(ev4, 3), return_counts=True)
        mults = [{"eig": float(uv), "mult": int(cv)} for uv, cv in zip(u4, c4)]
        n_neg = int(np.sum(ev4 < -1e-2))
        n_zero = int(np.sum(np.abs(ev4) < 1e-2))
        _check(n_zero == 4, f"Expected 4 zero modes (l=0,1) in H4 at N={N_h}, got {n_zero}")
        if N_h <= 4:
            _check(n_neg == 0, f"Expected 0 tachyons at N={N_h}, got {n_neg}")
        elif N_h in (5, 6):
            _check(n_neg == 5, f"Expected 5 tachyons (l=2) at N={N_h}, got {n_neg}")
        else:
            _check(n_neg == 12, f"Expected 12 tachyons (l=2,3) at N=7, got {n_neg}")
        h4_table[f"N={N_h}"] = {
            "r_star": r_s,
            "E_S2": E_s2,
            "grad_inf_norm": ginf0,
            "mixed_block_max_abs": mixed,
            "n_neg_tachyons": n_neg,
            "n_zero_modes": n_zero,
            "frobenius_multiplets": mults,
        }
        print(f"  H4 on S^2_{N_h}: r*={r_s:.5f}, |g|={ginf0:.1e}, mixed={mixed:.1e}, neg={n_neg:2d}, multiplets={[(m['eig'], m['mult']) for m in mults]}")

    # =====================================================================
    # PROPOSITION 3.4(2): Multi-seed four-axis scaling, N = 4..10 (incl. 9)
    # =====================================================================
    print("=== Proposition 3.4(2): Multi-seed scaling N = 4..10 (20 or 10 seeds) ===")
    scaling_rows = []
    for N_sc in [4, 5, 6, 7, 8, 9, 10]:
        t_n = time.perf_counter()
        mdl = SpectralModel(N_sc, ALPHA, [(CF, D2)])
        r_s, _, E_s2 = s2_radial(mdl)
        suite, best_x = multiseed_suite(mdl, f"Prop 3.4 N={N_sc}")
        if N_sc in (4, 6):
            xchk.append(crosscheck_reduced_vs_full(mdl, best_x, f"N={N_sc} minimum"))
        suite["N"] = N_sc
        suite["E_S2_N"] = E_s2
        suite["r_star_S2_N"] = r_s
        suite["E_diff_best_minus_S2"] = suite["E_best"] - E_s2
        _check(suite["winner"]["ker_Delta"] == 1 and suite["winner"]["ker_DK"] == 4,
               "baseline winner nullities")
        if N_sc >= 5:
            _check(suite["E_best"] < E_s2, f"N={N_sc}: best four-axis energy {suite['E_best']} not below S^2_N {E_s2}")
        scaling_rows.append(suite)
        w = suite["winner"]
        print(f"  N={N_sc:2d}: E_best-E_S2={suite['E_diff_best_minus_S2']:+.4f} (seed {suite['best_seed']}, {suite['n_seeds_in_best_basin']}/{len(suite['seeds'])}, "
              f"{suite['n_distinct_basins']} basins), ker={w['ker_Delta']}/{w['ker_DK']}, l4/l1={w['gram4_ratio_lam4_over_lam1']:.4f}, "
              f"pattern={w['gram_degeneracy_pattern']}, R2spr={w['R2_spread']:.4f}  [{time.perf_counter() - t_n:.1f} s]")

    results["theorem_3_3_prop_3_4_s2_spectrum_and_dimensional_inflation"] = {
        "exact_S2_dirac_spectrum_N2_to_N8": s2_spec_checks,
        "transverse_H4_tachyons_N3_to_N7": h4_table,
        "multiseed_scaling_N4_to_N10": scaling_rows,
    }
    results["fixed_N_cF_scan"] = fixed_product_scan()
    results["checks"] = CHECKS.copy()
    print(f"Checks: {CHECKS}")
    results["all_checks_passed"] = CHECKS["failed"] == 0

    out_path = pathlib.Path(__file__).resolve().parent / "ko6_hierarchy_and_s2_dimensional_inflation_results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"ALL CHECKS PASSED -> {out_path.name}  (wall clock {time.perf_counter() - t_start:.2f} s)")


if __name__ == "__main__":
    main()
