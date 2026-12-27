#!/usr/bin/env python3
r"""
Paper XXI (Part III, Monograph 1) -- Ancillary Script 3:
Flat-Spectrum Obstruction, the 4D Biharmonic Empty-Interior Law and
Three-Sphere Stationarity (commuting slice), and Numerical Observation 4.3
(multi-seed non-commuting minimization of the regulated chiral entire action)

Dependencies: NumPy, SciPy, mpmath and the standard library only (no SymPy,
no PyTorch). Every check uses the always-on helper _check(), which raises
RuntimeError and therefore remains active under `python -O`.

Theorem 4.1 (flat-spectrum obstruction and self-modular trace identities):
  (a) V(x) = kappa x e^x - c_F ln x (kappa = 0.30, c_F = 12) has the unique
      minimizer x_* = 1.944196 with V''(x_*) > 0; D^2 = x_* 1 gives the
      linear spectral dimension d_s(sigma) = 2 sigma x_*.
  (b) Tr(D_K^2) = 8N sum_mu ||h_mu - Tr(h_mu)/N||_F^2 and
      Tr(D_K^4) = 4 Tr(Delta_mod^2) + 8N sum_{mu<nu} ||[h_mu, h_nu]||_F^2
      at N = 4, 5 for random traceless Hermitian h_mu.
  Supplementary near-commuting N = 16 scan: ker(Delta_mod) drops from 16 to
      1 for every sampled eta_nc > 0 while the sampled max d_s varies smoothly.

Theorem 4.2 (commuting slice only):
  (a) mpmath (50 working digits, nested numerical differentiation of the
      radial operator Delta_4 f = f'' + 3 f'/r) checks
        Delta_4(r^{2m}) = 2m(2m+2) r^{2m-2},
        Delta_4^2(r^{2m}) = 16 m^2 (m-1)(m+1) r^{2m-4},
        Delta_4(-ln r^2) = -4/r^2,
        Delta_4^2(-ln(r^2 + delta^2)) = 96 delta^4 / (r^2 + delta^2)^4 (> 0),
      and int_{R^4} 96 delta^4 / (r^2 + delta^2)^4 d^4x = 16 pi^2.
  (b) N = 200 commuting L-BFGS-B runs from ONE common Gaussian start for
      F(u) = u, u + 0.5u^2, u + 5u^2, u e^{0.3u}, u e^{u} (c_F = 0.05,
      delta^2 = 1e-7, at most 2500 iterations per attempt), compared with the continuum
      virial radius; recorded L-BFGS-B success flag, iteration count and
      final ||grad||_inf. The
      reported d_s of the pairwise-distance heat trace is a correlation
      dimension of the point cloud, not the spectrum of D_K. Control: external
      confinement sum |x_i|^2 plus regularized 4D Coulomb repulsion
      1e-3 sum (r_ij^2 + 1e-3)^{-1}.
Remark after Theorem 4.2 (two distinct second variations at the virial S^3_R,
W(u) = F(u) - c' ln u, c' fixed by the virial condition <u F'(u)> = c'):
  - Radial-displacement modes Q_l (points moved to R(1 + eps Y_l(w)) w at
    fixed angular density), validated against the closed form
    Q_l = 4/(l+1) (l >= 2) for F(u) = u, recorded (no assertion) for the five
    benchmark kernels and for F(u) = u^24.
  - Density modes mu_l (mass redistribution rho = sigma (1 + eps Y_l) on S^3_R
    at fixed radius): by Funk-Hecke, mu_l = lam_l(F) + c' lam_l(-ln u) with
    lam_l(-ln u) = 2/(l(l+1)(l+2)) (checked by quadrature). For F(u) = u^p,
    lam_l(u^p)/c' = (-1)^l [C(2p,p-l) - C(2p,p-l-2)] / ((l+1) p [C(2p,p) - C(2p,p-2)])
    exactly; for p = 24 the script asserts
    mu_5/c' = 1/105 - 253/24273 < 0 (exact rational arithmetic, and the
    quadrature agrees to < 1e-12): the round S^3_R is a stationary point but
    NOT a local minimizer of the u^24 energy against l = 5 density modes.
    mu_l/c' (l = 1..12) is recorded for the five benchmark kernels.

Numerical Observation 4.3 (non-commuting, regulated chiral entire action
S_pure = Tr(D_K^2 e^{alpha D_K^2})/(4N) - (c_F/4) ln det(D_K^2 + delta^2)):
  - Fast chirality-block evaluation: D_K is block off-diagonal in gamma_5
    (gamma_5 = diag(+1,-1,-1,+1)), D_K = [[0, B], [B^dag, 0]] with
    B = sum_mu b_mu x K_mu of size 2N^2, so spec(D_K^2) = spec(B^dag B) with
    multiplicity 2 and dim ker D_K = 2 dim ker B. Energy and gradient are
    cross-checked against the full 4N^2 construction, and the gradient is
    checked against central finite differences on all four matrices
    (including h_4).
  - Seeds 11 through 30 for each of eight regimes, including two with
    N*c_F = 12. Warm-restart L-BFGS-B until the independently evaluated
    infinity norm of the gradient is below 1e-6, or fail. Check the basin
    assignment for every run against nullities, blocks and commutator energy.
    These are stationary candidates. No Hessian or global minimum is certified.
    Counts and ranges use only the uniform seeds.
  - Disclosed extra start for PhaseII_N8_d2_0p020: seed 2026121306 (the
    round-1 start). It is recorded separately under "extra_start_runs";
    the representative is the lowest-energy run over the uniform seeds AND
    the extra start, and the uniform-seed-only best run is also recorded.
  - Competing commuting ansatz at identical (N, alpha, c_F, delta^2):
    best of twenty commuting point-cloud minimizations, cross-checked by
    evaluating S_pure on the diagonal embedding.
  - N = 2 counterexample h = (sigma_x, sigma_z, 0, 0): ker(Delta_mod) = 1
    but ker(D_K) = 8.

Outputs: `biharmonic_s3_and_chiral_fuzzy_condensation_results.json` (LF, sorted keys).
"""

import json
import math
import os
import pathlib
from fractions import Fraction
from functools import lru_cache

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import mpmath as mp
import numpy as np
import scipy.integrate as spi
import scipy.linalg as la
import scipy.optimize as spo
import scipy.special as sps
from scipy.spatial.distance import cdist

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)
g1 = np.kron(sx, I2)
g2 = np.kron(sy, I2)
g3 = np.kron(sz, sx)
g4 = np.kron(sz, sy)
g5 = np.kron(sz, sz)
AXIALS = [1j * g @ g5 for g in [g1, g2, g3, g4]]

# gamma_5 = diag(+1, -1, -1, +1): chirality-plus indices [0, 3], chirality-minus indices [1, 2].
IDX_P = np.array([0, 3])
IDX_M = np.array([1, 2])
BB = np.array([A[np.ix_(IDX_P, IDX_M)] for A in AXIALS])  # (4, 2, 2) chirality blocks b_mu
EXP_CAP = 600.0  # caps alpha * lambda inside exp (inactive at all reported points; avoids overflow in line searches)
SEEDS = list(range(11, 31))
GRAD_TOL = 1e-6
MAX_RESTARTS = 12
# Disclosed extra start (round-1 seed) for one regime; kept out of basin counts and ranges.
EXTRA_SEEDS = {"PhaseII_N8_d2_0p020": [2026121306]}
N200_MAXITER = 2500


CHECK_COUNT = 0


def _check(cond, msg):
    global CHECK_COUNT
    CHECK_COUNT += 1
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def spectral_dim(e2, sigmas):
    out = []
    for s in sigmas:
        w = np.exp(-s * e2)
        out.append(float(-2.0 * s * (-np.sum(e2 * w)) / np.sum(w)))
    return out


def unpack_herm4(x, N):
    """x -> (h_1..h_4): per matrix N real diagonal entries, then (Re, Im) pairs of the strict upper triangle (row-major)."""
    iu = np.triu_indices(N, 1)
    per = N * N
    hs = []
    for mu in range(4):
        blk = x[mu * per:(mu + 1) * per]
        A = np.zeros((N, N), dtype=complex)
        A[np.diag_indices(N)] = blk[:N]
        z = blk[N::2] + 1j * blk[N + 1::2]
        A[iu] = z
        A[(iu[1], iu[0])] = np.conj(z)
        hs.append(A)
    return hs


def pack_herm4(hs):
    N = hs[0].shape[0]
    iu = np.triu_indices(N, 1)
    out = []
    for h in hs:
        off = h[iu]
        inter = np.empty(2 * off.size)
        inter[0::2] = off.real
        inter[1::2] = off.imag
        out.append(np.concatenate([np.real(np.diag(h)), inter]))
    return np.concatenate(out)


def pack_grad(Gh, N):
    """Real gradient from Hermitian G_h with dE = sum_mu Tr(G_h[mu] dh_mu)."""
    iu = np.triu_indices(N, 1)
    out = []
    for mu in range(4):
        G = Gh[mu]
        off = G[iu]
        inter = np.empty(2 * off.size)
        inter[0::2] = 2.0 * off.real
        inter[1::2] = 2.0 * off.imag
        out.append(np.concatenate([np.real(np.diag(G)), inter]))
    return np.concatenate(out)


@lru_cache(maxsize=None)
def indices(N):
    return np.diag_indices(N), np.triu_indices(N, 1)


def chiral_block(hs):
    N = hs[0].shape[0]
    # Contract the four spin blocks first, then form each commutator.
    h = np.einsum("mst,mij->stij", BB, hs)
    eye = np.eye(N)
    B = h[:, :, :, None, :, None] * eye[None, None, None, :, None, :]
    B -= h.transpose(0, 1, 3, 2)[:, :, None, :, None, :] * eye[None, None, :, None, :, None]
    return B.transpose(0, 2, 3, 1, 4, 5).reshape(2*N*N, 2*N*N)


def master_parameters(N, alpha, cF, d2):
    scale2 = N * cF / 12.0
    return {"alpha_m": alpha * scale2, "delta_m2": d2 / scale2}


def stationary_minimum(eg, x0, args=(), maxiter=500):
    """Warm restart after an iteration, line-search or precision stop."""
    x = x0
    nit = nfev = 0
    for restart in range(MAX_RESTARTS + 1):
        objective = eg
        if restart:
            # A tiny decrease can be lost in the roundoff of two log determinants.
            # On short restart steps compute S(y)-S(x) by integrating the
            # directional derivative (Simpson rule, error O(||y-x||^5)).
            base = x.copy()
            e0, g0 = eg(base, *args)

            def objective(y, *params):
                e, g = eg(y, *params)
                d = y - base
                if np.linalg.norm(d) < 1e-4:
                    gm = eg(base + 0.5 * d, *params)[1]
                    return float(d @ (g0 + 4.0 * gm + g) / 6.0), g
                return e - e0, g

        res = spo.minimize(objective, x, args=args, method="L-BFGS-B", jac=True,
                           options={"maxiter": maxiter, "ftol": 0.0, "gtol": 8e-7, "maxls": 30})
        nit += res.nit
        nfev += res.nfev
        x = res.x
        energy, grad = eg(x, *args)
        norm = float(np.max(np.abs(grad)))
        if norm < GRAD_TOL:
            break
    _check(np.isfinite(energy) and norm < GRAD_TOL,
           f"{eg.__name__} {args} final gradient {norm} after {restart} restarts")
    res.nit, res.nfev, res.restarts = nit, nfev, restart
    res.fun, res.jac = energy, grad
    return res


def pure_chiral_entire_eg_full(x, N, alpha, cF, d2):
    """Reference implementation on the full 4N^2-dimensional space (used only for cross-checks)."""
    hs = unpack_herm4(x, N)
    Ks = [left_op(h) - right_op(h) for h in hs]
    D = sum(np.kron(AXIALS[mu], Ks[mu]) for mu in range(4))
    D = 0.5 * (D + D.conj().T)
    ev, U = la.eigh(D)
    e2 = ev * ev
    ex = np.exp(alpha * e2)
    E = float(np.sum(e2 * ex) / (4.0 * N) - (cF / 4.0) * np.sum(np.log(e2 + d2)))
    Vp = (1.0 + alpha * e2) * ex / (4.0 * N) - (cF / 4.0) / (e2 + d2)
    G_D = (U * (2.0 * ev * Vp)) @ U.conj().T
    G4 = G_D.reshape(4, N, N, 4, N, N)
    Gh = []
    for mu in range(4):
        M_mu = np.einsum("sabtcd,ts->abcd", G4, AXIALS[mu])
        G_h = np.einsum("abcb->ac", M_mu) - np.einsum("abad->bd", M_mu).T
        Gh.append(0.5 * (G_h + G_h.conj().T))
    return E, pack_grad(np.array(Gh), N)


def pure_chiral_entire_eg(x, N, alpha, cF, d2):
    """Fast chirality-block implementation: spec(D_K^2) = spec(B^dag B) twice.

    E = sum_i phi(lambda_i), phi(l) = l e^{alpha l}/(2N) - (c_F/2) ln(l + delta^2), lambda = spec(B^dag B);
    dE = 2 Re Tr(G B^dag dB) with G = phi'(B^dag B).
    """
    diag, (i, j) = indices(N)
    y = x.reshape(4, N*N)
    hs = np.empty((4, N, N), dtype=complex)
    hs[:, diag[0], diag[1]] = y[:, :N]
    hs[:, i, j] = y[:, N::2] + 1j * y[:, N+1::2]
    hs[:, j, i] = hs[:, i, j].conj()
    B = chiral_block(hs)
    H = B.conj().T @ B
    lam, V = la.eigh(H, driver="evd", check_finite=False, overwrite_a=True)
    ex = np.exp(np.minimum(alpha * lam, EXP_CAP))
    E = float(np.sum(lam * ex) / (2.0 * N) - 0.5 * cF * np.sum(np.log(lam + d2)))
    dphi = (1.0 + alpha * lam) * ex / (2.0 * N) - 0.5 * cF / (lam + d2)
    Y = B @ V
    X = (V * dphi) @ Y.conj().T  # X = G B^dag
    X6 = X.reshape(2, N, N, 2, N, N)
    # Partial traces before spin contraction avoid an intermediate of size 4N^4.
    T = np.einsum("tabscb->tsac", X6) - np.einsum("tabsad->tsdb", X6)
    Gm = np.einsum("tsac,mst->mac", T, BB)
    Gh = Gm + Gm.conj().transpose(0, 2, 1)
    grad = np.empty_like(y)
    grad[:, :N] = Gh[:, diag[0], diag[1]].real
    off = 2.0 * Gh[:, i, j]
    grad[:, N::2], grad[:, N+1::2] = off.real, off.imag
    return E, grad.ravel()


def commuting_points_eg(xf, N, alpha, cF, d2):
    """Commuting slice: E_N[X] = (1/N) sum_{i,j} F(r_ij^2) - c_F sum_{i,j} ln(r_ij^2 + delta^2), F(u) = u e^{alpha u}."""
    X = xf.reshape(N, 4)
    diff = X[:, None, :] - X[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    ex = np.exp(np.minimum(alpha * r2, EXP_CAP))
    E = float(np.sum(r2 * ex) / N - cF * np.sum(np.log(r2 + d2)))
    fp = (1.0 + alpha * r2) * ex / N - cF / (r2 + d2)
    g = 4.0 * np.sum(fp[:, :, None] * diff, axis=1)
    return E, g.ravel()


def diagnose(x, N, rng_blocks):
    """Geometric diagnostics of a (centered) solution."""
    hs = [h - np.trace(h) * np.eye(N) / N for h in unpack_herm4(x, N)]
    Ks = [left_op(h) - right_op(h) for h in hs]
    Delta = sum(K @ K for K in Ks)
    Delta = 0.5 * (Delta + Delta.conj().T)
    evd, Ud = la.eigh(Delta)
    sv = np.sort(la.svdvals(chiral_block(hs)))
    n_z = int(np.sum(evd < 1e-6))
    n_sv0 = int(np.sum(sv < 1e-4))
    n_dk = 2 * n_sv0  # |D_K| spectrum = singular values of B, each twice
    gap_del = float(evd[n_z]) if n_z < evd.size else 0.0
    gap_dk = float(sv[n_sv0]) if n_sv0 < sv.size else 0.0
    comm_mat = sum(rng_blocks.standard_normal() * Ud[:, k].reshape(N, N) for k in range(n_z))
    comm_mat = 0.5 * (comm_mat + comm_mat.conj().T)
    # Use the largest n_z-1 gaps of a generic commutant element. Independently
    # test that the clusters are tight and the corresponding spaces invariant.
    w, U = la.eigh(comm_mat)
    cuts = np.sort(np.argsort(np.diff(w))[N - n_z:] + 1)
    parts = np.split(np.arange(N), cuts)
    blocks = sorted([len(part) for part in parts], reverse=True)
    projected = U.conj().T @ np.asarray(hs) @ U
    mask = np.ones((N, N), dtype=bool)
    for part in parts:
        mask[np.ix_(part, part)] = False
    block_error = float(la.norm(projected[:, mask]))
    _check(max(np.ptp(w[part]) for part in parts) < 1e-5 and block_error < 1e-4,
           f"Commutant clustering failed: {blocks}, residual {block_error}")
    gram4 = np.sort(la.eigvalsh(np.array([[np.trace(hs[m] @ hs[n]).real for n in range(4)] for m in range(4)])))[::-1]
    ym = float(sum(la.norm(hs[m] @ hs[n] - hs[n] @ hs[m]) ** 2 for m in range(4) for n in range(m + 1, 4)))
    norm2 = float(sum(la.norm(h) ** 2 for h in hs))
    ym_ratio = ym / (norm2 * norm2) if norm2 > 0.0 else 0.0
    R2_eigs = la.eigvalsh(sum(h @ h for h in hs))
    r2_spread = float((R2_eigs.max() - R2_eigs.min()) / R2_eigs.mean()) if R2_eigs.mean() > 0.0 else 0.0
    if n_z == N and blocks == [1] * N:
        cls = "commuting_spherical" if r2_spread < 1e-3 else "commuting_nonspherical"
    elif n_z == 1:
        cls = "irreducible"
    else:
        cls = "reducible_blocks_" + "-".join(str(b) for b in blocks)
    return {
        "ker_dim_Delta_tol1e6": n_z, "gap_Delta": gap_del,
        "ker_dim_DK_tol1e4": n_dk, "gap_DK": gap_dk,
        "nullity_relation_kerDK_eq_4_kerDelta": bool(n_dk == 4 * n_z),
        "blocks": blocks, "class": cls, "off_block_norm": block_error,
        "ym_commutator_sum": ym, "ym_normalized_by_sum_norm2_squared": ym_ratio,
        "gram4_eigs": [round(float(v), 5) for v in gram4],
        "casimir_R2_min": float(R2_eigs.min()), "casimir_R2_max": float(R2_eigs.max()),
        "casimir_R2_mean": float(R2_eigs.mean()),
        "casimir_R2_rel_spread": r2_spread,
        "low_Delta_eigs_first10": [round(float(v), 4) for v in evd[:10]],
        "_evd": evd,
    }


def check_basin(dg, N, where):
    """Regression checks for these samples, not generic implications of irreducibility."""
    blocks = dg["blocks"]
    nz = dg["ker_dim_Delta_tol1e6"]
    _check(sum(blocks) == N and len(blocks) == nz and dg["ker_dim_DK_tol1e4"] == 4*nz
           and dg["gap_Delta"] > 1e-4 and dg["gap_DK"] > 1e-3,
           f"Nullity or gap inconsistent with blocks at {where}")
    ym = dg["ym_commutator_sum"]
    if ym < 1e-9:
        spread = dg["casimir_R2_rel_spread"]
        expected = "commuting_spherical" if spread < 1e-4 else "commuting_nonspherical"
        _check(nz == N and (spread < 1e-4 or spread > 1e-2) and dg["class"] == expected,
               f"Ambiguous commuting basin at {where}")
    elif blocks == [N]:
        _check(ym > 1e-5 and dg["class"] == "irreducible" and min(dg["gram4_eigs"]) > 0,
               f"Expected four-axis irreducible basin at {where}")
    else:
        expected = "reducible_blocks_" + "-".join(map(str, blocks))
        _check(ym > 1e-5 and 1 < nz < N and dg["class"] == expected,
               f"Expected noncommuting hybrid at {where}")


def su2_level_fit(evd, n_block):
    """l(l+1) fit for an irreducible block of size n: the scale c0 is FIXED by the smallest nonzero level (l = 1)."""
    u_del, c_del = np.unique(np.round(evd, 4), return_counts=True)
    nz = u_del[u_del > 1e-6]
    if nz.size == 0:
        return []
    c0 = float(nz[0]) / 2.0
    fit = []
    for l_idx in range(1, n_block):
        target = c0 * l_idx * (l_idx + 1)
        j_best = int(np.argmin(np.abs(u_del - target)))
        fit.append({
            "l": l_idx, "eig": float(u_del[j_best]), "mult": int(c_del[j_best]),
            "expected_mult": 2 * l_idx + 1,
            "rel_err_vs_c0_l_lp1": abs(float(u_del[j_best]) - target) / target,
        })
    return fit


def s3_radial_second_variation(Fp, Fpp, l_list):
    """Radial second variation of E[rho] = iint W(|x-y|^2), W = F - c ln, at the virial S^3_{R=1}.

    Perturbation x = (1 + eps Y_l(w)) w, ||Y_l||_{L^2(S^3, prob)} = 1. With u0 = 2(1 - t), t = w.w',
    Q_l = lam_l(W' u0) + 2(<W'> - lam_l(W')) + <W'' u0^2> + lam_l(W'' u0^2), where
    lam_l(g) = <g(t) U_l(t)/(l+1)> (Funk-Hecke on S^3) and the measure of t = cos(theta) is (2/pi) sin^2.
    c = <u0 F'(u0)> (virial). The log part reduces to c [1 + 2(lam_l(1/u0) - <1/u0>)].
    All integrals over theta in [0, pi] use a fixed 256-point Gauss-Legendre rule (the integrands
    are entire functions of theta, so the rule is accurate to machine precision; no adaptive
    quadrature, hence no IntegrationWarning when an integral vanishes exactly).
    """
    xg, wg = np.polynomial.legendre.leggauss(256)
    th = 0.5 * np.pi * (xg + 1.0)          # nodes mapped to [0, pi]
    wq = 0.5 * np.pi * wg                  # weights for d(theta)
    wt = (2.0 / np.pi) * np.sin(th) ** 2   # S^3 measure of t = cos(theta)
    inv_w = (2.0 / np.pi) * np.cos(0.5 * th) ** 2  # (2/pi) sin^2(th) / u0(th), written without division
    u0 = 4.0 * np.sin(0.5 * th) ** 2       # u0 = 2(1 - cos th), cancellation-free

    Fp_u = np.asarray(Fp(u0), dtype=float) * np.ones_like(u0)
    Fpp_u = np.asarray(Fpp(u0), dtype=float) * np.ones_like(u0)

    def avg(vals):
        return float(np.sum(wq * wt * vals))

    def lam(vals, l):
        return float(np.sum(wq * wt * vals * sps.eval_chebyu(l, np.cos(th)) / (l + 1.0)))

    c = avg(u0 * Fp_u)
    avg_inv = float(np.sum(wq * inv_w))
    Q = []
    for l in l_list:
        qF = (lam(u0 * Fp_u, l)
              + 2.0 * (avg(Fp_u) - lam(Fp_u, l))
              + avg(u0 ** 2 * Fpp_u)
              + lam(u0 ** 2 * Fpp_u, l))
        lam_inv = float(np.sum(wq * inv_w * sps.eval_chebyu(l, np.cos(th)) / (l + 1.0)))
        Q.append(float(qF + c * (1.0 + 2.0 * (lam_inv - avg_inv))))
    return float(c), Q


def s3_density_mode_eigenvalues(F, Fp, l_list):
    """Density-mode second variation at the virial S^3_{R=1} (fixed radius).

    rho = sigma (1 + eps Y_l), l >= 1 (mass preserving). With W = F - c ln u and
    c = <u0 F'(u0)> (virial), the eps^2 coefficient of E[rho] = iint W dRho dRho is
    mu_l = lam_l(F) + c lam_l(-ln u0), lam_l(-ln u0) = 2/(l(l+1)(l+2)).
    Returns c, [mu_l / c], and the max quadrature error of lam_l(-ln u0) against
    the closed form. Same fixed 256-point Gauss-Legendre rule as above.
    """
    xg, wg = np.polynomial.legendre.leggauss(256)
    th = 0.5 * np.pi * (xg + 1.0)
    wq = 0.5 * np.pi * wg
    wt = (2.0 / np.pi) * np.sin(th) ** 2
    u0 = 4.0 * np.sin(0.5 * th) ** 2
    F_u = np.asarray(F(u0), dtype=float) * np.ones_like(u0)
    Fp_u = np.asarray(Fp(u0), dtype=float) * np.ones_like(u0)
    neg_log = -np.log(u0)
    c = float(np.sum(wq * wt * u0 * Fp_u))
    mu_over_c = []
    log_err = 0.0
    for l in l_list:
        U = sps.eval_chebyu(l, np.cos(th)) / (l + 1.0)
        lam_F = float(np.sum(wq * wt * F_u * U))
        lam_log_closed = 2.0 / (l * (l + 1.0) * (l + 2.0))
        lam_log_quad = float(np.sum(wq * wt * neg_log * U))
        log_err = max(log_err, abs(lam_log_quad - lam_log_closed))
        mu_over_c.append(float(lam_F / c + lam_log_closed))
    return c, mu_over_c, log_err


def _comb0(n, k):
    return math.comb(n, k) if 0 <= k <= n else 0


def density_mode_monomial_exact(p, l):
    """Exact mu_l / c' for F(u) = u^p on S^3 (l >= 1), as a Fraction."""
    num = (-1) ** l * (_comb0(2 * p, p - l) - _comb0(2 * p, p - l - 2))
    den = (l + 1) * p * (_comb0(2 * p, p) - _comb0(2 * p, p - 2))
    return Fraction(num, den) + Fraction(2, l * (l + 1) * (l + 2))


def main():
    global CHECK_COUNT
    CHECK_COUNT = 0
    rng = np.random.default_rng(2026121303)
    results = {"script": "verify_biharmonic_s3_and_chiral_fuzzy_condensation.py"}

    # =====================================================================
    # THEOREM 4.1: Flat-Spectrum Obstruction & Exact Tr(D_K^2), Tr(D_K^4)
    # =====================================================================
    print("=== Theorem 4.1: Flat-spectrum obstruction and self-modular trace identities ===")
    kappa, cF_flat = 0.30, 12.0
    x_star = float(spo.brentq(lambda x: kappa * (1.0 + x) * np.exp(x) - cF_flat / x, 1e-4, 10.0, xtol=1e-14))
    Vpp = float(kappa * (2.0 + x_star) * np.exp(x_star) + cF_flat / (x_star * x_star))
    sig_flat = [0.05, 0.2, 0.5, 1.0, 2.0]
    ds_flat = spectral_dim(np.full(400, x_star), sig_flat)
    _check(Vpp > 0.0 and max(abs(ds_flat[i] - 2 * sig_flat[i] * x_star) for i in range(len(sig_flat))) < 1e-13,
           "Flat spectrum identity failed")

    tr_id_checks = {}
    for N_id in [4, 5]:
        hs = []
        for _ in range(4):
            M = rng.standard_normal((N_id, N_id)) + 1j * rng.standard_normal((N_id, N_id))
            M = 0.5 * (M + M.conj().T)
            M -= np.trace(M) * np.eye(N_id) / N_id
            hs.append(M)
        Ks = [left_op(h) - right_op(h) for h in hs]
        D_K = sum(np.kron(AXIALS[mu], Ks[mu]) for mu in range(4))
        Delta = sum(K @ K for K in Ks)
        tr2_lhs = float(np.trace(D_K @ D_K).real)
        tr2_rhs = float(8.0 * N_id * sum(np.trace(h @ h).real for h in hs))
        tr4_lhs = float(np.trace(D_K @ D_K @ D_K @ D_K).real)
        ym = float(sum(la.norm(hs[m] @ hs[n] - hs[n] @ hs[m]) ** 2 for m in range(4) for n in range(m + 1, 4)))
        tr4_rhs = float(4.0 * np.trace(Delta @ Delta).real + 8.0 * N_id * ym)
        err2 = abs(tr2_lhs - tr2_rhs) / tr2_lhs
        err4 = abs(tr4_lhs - tr4_rhs) / tr4_lhs
        _check(err2 < 1e-13 and err4 < 1e-13, f"Tr(D_K^2/4) identity failed at N={N_id}")
        tr_id_checks[f"N={N_id}"] = {"rel_err_TrD2": err2, "rel_err_TrD4": err4}
        print(f"  N={N_id}: Tr(D_K^2) err={err2:.2e}, Tr(D_K^4)=4Tr(Del^2)+8N*YM err={err4:.2e}")

    # Near-commuting transition at N = 16
    N_nc = 16
    pts16 = rng.uniform(-1.0, 1.0, size=(N_nc, 4))
    pts16 -= pts16.mean(axis=0)
    G_p = []
    for _ in range(4):
        M = rng.standard_normal((N_nc, N_nc)) + 1j * rng.standard_normal((N_nc, N_nc))
        G_p.append(0.5 * (M + M.conj().T) / np.sqrt(N_nc))
    nc_scan = []
    for eta_nc in [0.0, 0.02, 0.08, 0.25, 1.0]:
        hs_e = [np.diag(pts16[:, mu]).astype(complex) + eta_nc * G_p[mu] for mu in range(4)]
        Ks_e = [left_op(h) - right_op(h) for h in hs_e]
        Delta_e = sum(K @ K for K in Ks_e)
        ev_del = la.eigvalsh(Delta_e)
        ker = int(np.sum(ev_del < 1e-10))
        gap = float(ev_del[1])
        # spec(D_K^2) = spec(B^dag B) with multiplicity 2 (chirality-block form, 2N^2 = 512)
        e2_e = np.repeat(la.svdvals(chiral_block(hs_e)) ** 2, 2)
        ds_e = spectral_dim(e2_e, [0.5, 1.0, 2.0, 4.0, 8.0])
        ym_r = float(sum(la.norm(hs_e[m] @ hs_e[n] - hs_e[n] @ hs_e[m]) ** 2 for m in range(4) for n in range(m + 1, 4))
                     / (sum(la.norm(h) ** 2 for h in hs_e) ** 2))
        if eta_nc == 0.0:
            _check(ker == N_nc, f"Expected ker=16 at eta=0, got {ker}")
        else:
            _check(ker == 1 and gap > 0.0, f"Expected ker=1 at eta={eta_nc}, got {ker}")
        nc_scan.append({"eta_nc": eta_nc, "ym_ratio": round(ym_r, 6), "ker_dim": ker,
                        "gap": gap, "max_ds": round(max(ds_e), 4)})
    results["theorem_4_1_flatness_and_trD4"] = {
        "chiral_entire_flat_min_x_star": x_star,
        "V_double_prime_x_star": Vpp,
        "exact_tr_identities": tr_id_checks,
        "near_commuting_N16_scan": nc_scan,
    }

    # =====================================================================
    # THEOREM 4.2(a): radial bi-Laplacian identities (mpmath, 50 digits)
    # =====================================================================
    print("=== Theorem 4.2(a): radial (bi-)Laplacian identities via mpmath ===")
    mp.mp.dps = 50

    def lap_r(f):
        return lambda r: mp.diff(f, r, 2) + 3 * mp.diff(f, r, 1) / r

    radial_errs = []
    for m in [1, 2, 3, 5]:
        f_m = (lambda mm: (lambda r: r ** (2 * mm)))(m)
        for r0 in [mp.mpf("0.7"), mp.mpf("1.3")]:
            l1 = lap_r(f_m)(r0)
            l2 = lap_r(lap_r(f_m))(r0)
            ex1 = 2 * m * (2 * m + 2) * r0 ** (2 * m - 2)
            ex2 = 16 * m ** 2 * (m - 1) * (m + 1) * r0 ** (2 * m - 4)
            radial_errs.append(float(abs(l1 - ex1) / max(1, abs(ex1))))
            radial_errs.append(float(abs(l2 - ex2) / max(1, abs(ex2))))
    log_errs = []
    for r0 in [mp.mpf("0.4"), mp.mpf("1.7")]:
        l1 = lap_r(lambda r: -mp.log(r ** 2))(r0)
        log_errs.append(float(abs(l1 + 4 / r0 ** 2) / (4 / r0 ** 2)))
    reg_errs = []
    for d0 in [mp.mpf("0.3"), mp.mpf("1.0")]:
        for r0 in [mp.mpf("0.2"), mp.mpf("0.9"), mp.mpf("2.5")]:
            f_reg = (lambda dd: (lambda r: -mp.log(r ** 2 + dd ** 2)))(d0)
            l2 = lap_r(lap_r(f_reg))(r0)
            ex2 = 96 * d0 ** 4 / (r0 ** 2 + d0 ** 2) ** 4
            reg_errs.append(float(abs(l2 - ex2) / ex2))
    int_errs = []
    for d0 in [mp.mpf("0.3"), mp.mpf("1.0")]:
        val = mp.quad(lambda r: 2 * mp.pi ** 2 * r ** 3 * 96 * d0 ** 4 / (r ** 2 + d0 ** 2) ** 4, [0, d0, mp.inf])
        int_errs.append(float(abs(val - 16 * mp.pi ** 2) / (16 * mp.pi ** 2)))
    mp.mp.dps = 15
    _check(max(radial_errs) < 1e-20 and max(log_errs) < 1e-20, f"Radial identities failed: {max(radial_errs)}, {max(log_errs)}")
    _check(max(reg_errs) < 1e-20, f"Finite-delta bi-Laplacian identity failed: {max(reg_errs)}")
    _check(max(int_errs) < 1e-25, f"16 pi^2 integral failed: {max(int_errs)}")
    print(f"  mpmath: r^(2m) max rel err={max(radial_errs):.1e}; -ln r^2: {max(log_errs):.1e}; "
          f"96 d^4/(r^2+d^2)^4: {max(reg_errs):.1e}; 16 pi^2 integral: {max(int_errs):.1e}")
    radial_out = {
        "method": "mpmath 50 digits, nested numerical differentiation of f'' + 3 f'/r",
        "r2m_lap_and_bilap_max_rel_err_m_1_2_3_5": max(radial_errs),
        "lap_minus_ln_r2_max_rel_err": max(log_errs),
        "bilap_regulated_log_96delta4_max_rel_err": max(reg_errs),
        "integral_16pi2_max_rel_err": max(int_errs),
    }

    # =====================================================================
    # THEOREM 4.2(b): N = 200 commuting benchmarks (one common Gaussian start)
    # =====================================================================
    print("=== Theorem 4.2(b): N = 200 commuting benchmarks ===")
    N_c = 200
    cF_c = 0.05
    cF_eff = cF_c * (N_c - 1)  # finite-N S^3 virial RHS for E = (1/N) sum F(r2) - cF sum ln(r2+d2)
    x_c0 = rng.standard_normal((N_c, 4)) * 0.5  # ONE common start shared by all five kernels
    s3_bench = {}
    R_virial = {}

    # Polynomial cases: alpha = 0.0, 0.5, 5.0
    for alpha in [0.0, 0.5, 5.0]:
        def eg_poly(xf, a=alpha):
            X = xf.reshape(N_c, 4)
            r2 = cdist(X, X, "sqeuclidean")
            E = (1.0 / N_c) * np.sum(r2 + a * (r2 * r2)) - cF_c * np.sum(np.log(r2 + 1e-7))
            fp = (1.0 / N_c) * (1.0 + 2.0 * a * r2) - cF_c / (r2 + 1e-7)
            np.fill_diagonal(fp, 0.0)
            g = 4.0 * (fp.sum(axis=1)[:, None] * X - fp @ X)
            return float(E), g.ravel()

        res = stationary_minimum(eg_poly, x_c0.ravel(), maxiter=N200_MAXITER)
        grad_inf = float(np.max(np.abs(eg_poly(res.x)[1])))
        X = res.x.reshape(N_c, 4)
        X -= X.mean(axis=0)
        rad = la.norm(X, axis=1)
        # S^3 virial radius: 2 R^2 + 10 alpha R^4 = cF_eff
        if alpha == 0.0:
            R_th = float(np.sqrt(cF_eff / 2.0))
        else:
            R2_th = (-2.0 + np.sqrt(4.0 + 40.0 * alpha * cF_eff)) / (20.0 * alpha)
            R_th = float(np.sqrt(R2_th))
        d2_pair = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1).ravel()
        ds_s3 = spectral_dim(d2_pair, [0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
        rel_R_err = abs(float(rad.mean()) - R_th) / R_th
        ratio_mm = float(rad.min() / rad.max())
        _check(rel_R_err < 1e-4 and ratio_mm > 0.9995, f"S^3 poly alpha={alpha} failed: err={rel_R_err}, ratio={ratio_mm}")
        s3_bench[f"poly_alpha_{alpha}"] = {
            **master_parameters(N_c, alpha, cF_c, 1e-7), "restarts": res.restarts,
            "R_mean": float(rad.mean()), "R_std": float(rad.std()),
            "R_min_over_R_max": ratio_mm, "R_analytic_virial": R_th,
            "R_rel_err": rel_R_err, "max_pairwise_correlation_ds_N200": round(max(ds_s3), 4),
            "lbfgsb_success": bool(res.success), "nit": int(res.nit), "final_grad_inf_norm": grad_inf,
        }
        R_virial[f"poly_alpha_{alpha}"] = (alpha, R_th)
        print(f"  Poly alpha={alpha}: R={rad.mean():.5f} (virial={R_th:.5f}, err={rel_R_err:.2e}), Rmin/Rmax={ratio_mm:.5f}, "
              f"success={res.success}, nit={res.nit}, |g|_inf={grad_inf:.1e}")

    # Entire kernels u * exp(alpha * u): alpha = 0.3, 1.0
    for alpha in [0.3, 1.0]:
        def eg_ent(xf, a=alpha):
            X = xf.reshape(N_c, 4)
            r2 = cdist(X, X, "sqeuclidean")
            ex = np.exp(a * r2)
            E = (1.0 / N_c) * np.sum(r2 * ex) - cF_c * np.sum(np.log(r2 + 1e-7))
            fp = (1.0 / N_c) * (1.0 + a * r2) * ex - cF_c / (r2 + 1e-7)
            np.fill_diagonal(fp, 0.0)
            g = 4.0 * (fp.sum(axis=1)[:, None] * X - fp @ X)
            return float(E), g.ravel()

        res = stationary_minimum(eg_ent, x_c0.ravel(), maxiter=N200_MAXITER)
        grad_inf = float(np.max(np.abs(eg_ent(res.x)[1])))
        X = res.x.reshape(N_c, 4)
        X -= X.mean(axis=0)
        rad = la.norm(X, axis=1)

        # S^3 virial integral: (2/pi) int_0^pi (u + a u^2) e^{a u} sin^2(th) dth = cF_eff, u = 2 R^2 (1 - cos th)
        def virial_ent(R, a=alpha):
            val, _ = spi.quad(
                lambda th: (2.0 / np.pi) * (np.sin(th) ** 2)
                * (2 * R * R * (1 - np.cos(th)) + a * (2 * R * R * (1 - np.cos(th))) ** 2)
                * np.exp(a * 2 * R * R * (1 - np.cos(th))),
                0.0, np.pi, epsabs=1e-12, epsrel=1e-12
            )
            return val - cF_eff

        R_th = float(spo.brentq(virial_ent, 0.1, 3.0, xtol=1e-13))
        d2_pair = np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=-1).ravel()
        ds_s3 = spectral_dim(d2_pair, [0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
        rel_R_err = abs(float(rad.mean()) - R_th) / R_th
        ratio_mm = float(rad.min() / rad.max())
        _check(rel_R_err < 2e-4 and ratio_mm > 0.9995, f"S^3 entire alpha={alpha} failed: err={rel_R_err}, ratio={ratio_mm}")
        s3_bench[f"entire_alpha_{alpha}"] = {
            **master_parameters(N_c, alpha, cF_c, 1e-7), "restarts": res.restarts,
            "R_mean": float(rad.mean()), "R_std": float(rad.std()),
            "R_min_over_R_max": ratio_mm, "R_analytic_virial": R_th,
            "R_rel_err": rel_R_err, "max_pairwise_correlation_ds_N200": round(max(ds_s3), 4),
            "lbfgsb_success": bool(res.success), "nit": int(res.nit), "final_grad_inf_norm": grad_inf,
        }
        R_virial[f"entire_alpha_{alpha}"] = (alpha, R_th)
        print(f"  Entire alpha={alpha}: R={rad.mean():.5f} (virial={R_th:.5f}, err={rel_R_err:.2e}), Rmin/Rmax={ratio_mm:.5f}, "
              f"success={res.success}, nit={res.nit}, |g|_inf={grad_inf:.1e}")

    # Control (not the spectral-action pair kernel): external confinement sum |x_i|^2 plus
    # regularized 4D Coulomb repulsion 1e-3 * sum_{i,j} (r_ij^2 + 1e-3)^{-1} -> fills a 4D ball.
    def eg_coul4(xf):
        X = xf.reshape(N_c, 4)
        r2 = cdist(X, X, "sqeuclidean") + 1e-3
        E = np.sum(X * X) + 0.001 * np.sum(1.0 / r2)
        fp = 0.004 / (r2*r2)
        np.fill_diagonal(fp, 0.0)
        g = 2.0 * X - (fp.sum(axis=1)[:, None] * X - fp @ X)
        return float(E), g.ravel()

    r_c4 = stationary_minimum(eg_coul4, x_c0.ravel(), maxiter=N200_MAXITER)
    Xc4 = r_c4.x.reshape(N_c, 4)
    Xc4 -= Xc4.mean(axis=0)
    rad_c4 = la.norm(Xc4, axis=1)
    d2_c4 = np.sum((Xc4[:, None, :] - Xc4[None, :, :]) ** 2, axis=-1).ravel()
    ds_c4 = spectral_dim(d2_c4, [0.5, 1.0, 2.0, 4.0, 8.0, 16.0])
    _check(rad_c4.min() / rad_c4.max() < 0.1 and max(ds_c4) > 3.1, "4D Coulomb ball control failed")
    s3_bench["control_confined_regularized_4d_coulomb"] = {
        "energy": "sum_i |x_i|^2 + 1e-3 * sum_{i,j} (r_ij^2 + 1e-3)^{-1}",
        "R_min_over_R_max": float(rad_c4.min() / rad_c4.max()),
        "R_std_over_R_max": float(rad_c4.std() / rad_c4.max()),
        "uniform_ball_R_std_over_R_max_sqrt_2_over_75": float(np.sqrt(2.0 / 75.0)),
        "max_pairwise_correlation_ds_N200": round(max(ds_c4), 4),
        "final_grad_inf_norm": float(np.max(np.abs(r_c4.jac))), "restarts": r_c4.restarts,
        "lbfgsb_success": bool(r_c4.success), "nit": int(r_c4.nit),
    }
    print(f"  Control (confined regularized 4D Coulomb): Rmin/Rmax={rad_c4.min()/rad_c4.max():.4f}, "
          f"std/Rmax={rad_c4.std()/rad_c4.max():.4f} (ball=0.1633), max_ds={max(ds_c4):.3f}")
    ratios = [v["R_min_over_R_max"] for k_, v in s3_bench.items() if not k_.startswith("control")]
    s3_bench["min_R_min_over_R_max_over_five_kernels"] = float(min(ratios))
    s3_bench["maxiter_spectral_action_runs"] = N200_MAXITER

    # =====================================================================
    # REMARK after Theorem 4.2: radial second variation at the virial S^3_R
    # =====================================================================
    print("=== Remark (Thm 4.2): radial-displacement second variation Q_l at the virial S^3_R ===")
    l_list = list(range(0, 13))
    c_lin, Q_lin = s3_radial_second_variation(lambda u: 1.0 + 0.0 * u, lambda u: 0.0 * u, l_list)
    Q_lin_exact = [4.0, 1.5] + [4.0 / (l + 1.0) for l in l_list[2:]]
    err_Q_lin = max(abs(a - b) for a, b in zip(Q_lin, Q_lin_exact))
    _check(abs(c_lin - 2.0) < 1e-10 and err_Q_lin < 1e-9, f"Radial second-variation validation failed: c={c_lin}, err={err_Q_lin}")
    q_out = {"validation_F_u_closed_form_max_err": err_Q_lin, "l_values": l_list}
    for key, (a_k, R_k) in R_virial.items():
        s = R_k * R_k  # rescaled kernel F~(u) = F(R^2 u) on the unit sphere
        if key.startswith("poly"):
            Fp_k = (lambda ss, aa: (lambda u: ss * (1.0 + 2.0 * aa * ss * u)))(s, a_k)
            Fpp_k = (lambda ss, aa: (lambda u: 2.0 * aa * ss * ss + 0.0 * u))(s, a_k)
        else:
            Fp_k = (lambda ss, aa: (lambda u: ss * (1.0 + aa * ss * u) * np.exp(aa * ss * u)))(s, a_k)
            Fpp_k = (lambda ss, aa: (lambda u: ss * ss * (2.0 * aa + aa * aa * ss * u) * np.exp(aa * ss * u)))(s, a_k)
        c_k, Q_k = s3_radial_second_variation(Fp_k, Fpp_k, l_list)
        q_out[key] = {"Q_l_over_c": [float(q / c_k) for q in Q_k], "min_over_l_ge_1": float(min(Q_k[1:]) / c_k)}
    p_st = 24
    c_24, Q_24 = s3_radial_second_variation(lambda u: (p_st / 4.0) * (u / 4.0) ** (p_st - 1),
                                            lambda u: (p_st * (p_st - 1) / 16.0) * (u / 4.0) ** (p_st - 2), l_list)
    Q_24n = [float(q / c_24) for q in Q_24]
    l_min_24 = int(np.argmin(Q_24n[1:])) + 1
    q_out["monomial_u24"] = {"Q_l_over_c": Q_24n, "argmin_l_ge_1": l_min_24, "min_over_l_ge_1": float(min(Q_24n[1:])),
                             "negative_l_values": [l for l, q in zip(l_list, Q_24n) if q < 0.0]}
    print(f"  Validation F=u: max err {err_Q_lin:.1e}; u^24: min_l Q_l/c = {min(Q_24n[1:]):.4e} at l={l_min_24}; "
          f"negative l: {q_out['monomial_u24']['negative_l_values']}")

    # Density modes (mass redistribution on S^3_R at fixed radius), l = 1..12.
    print("=== Remark (Thm 4.2): density-mode second variation mu_l at the virial S^3_R ===")
    l_dens = list(range(1, 13))
    dens_out = {"l_values": l_dens,
                "formula": "mu_l/c' = lam_l(F)/c' + 2/(l(l+1)(l+2)), c' = <u F'(u)> (virial), unit S^3 after F(u) -> F(R^2 u)"}
    # Validation on F(u) = u: mu_1/c' = 1/3 - 1/4 = 1/12, mu_l/c' = 2/(l(l+1)(l+2)) for l >= 2.
    c_d1, mu_d1, log_err_1 = s3_density_mode_eigenvalues(lambda u: u, lambda u: 1.0 + 0.0 * u, l_dens)
    err_d1 = max(abs(mu_d1[i] - float(density_mode_monomial_exact(1, l))) for i, l in enumerate(l_dens))
    _check(abs(c_d1 - 2.0) < 1e-12 and err_d1 < 1e-12 and log_err_1 < 1e-9,
           f"Density-mode validation F=u failed: c={c_d1}, err={err_d1}, log err={log_err_1}")
    dens_out["validation_F_u_exact_max_err"] = err_d1
    dens_out["log_kernel_closed_form_quadrature_max_err"] = log_err_1
    for key, (a_k, R_k) in R_virial.items():
        s = R_k * R_k
        if key.startswith("poly"):
            F_k = (lambda ss, aa: (lambda u: ss * u + aa * ss * ss * u * u))(s, a_k)
            Fp_k = (lambda ss, aa: (lambda u: ss * (1.0 + 2.0 * aa * ss * u)))(s, a_k)
        else:
            F_k = (lambda ss, aa: (lambda u: ss * u * np.exp(aa * ss * u)))(s, a_k)
            Fp_k = (lambda ss, aa: (lambda u: ss * (1.0 + aa * ss * u) * np.exp(aa * ss * u)))(s, a_k)
        _, mu_k, _ = s3_density_mode_eigenvalues(F_k, Fp_k, l_dens)
        i_min = int(np.argmin(mu_k))
        dens_out[key] = {"mu_l_over_c": mu_k, "min_over_l": float(mu_k[i_min]), "argmin_l": l_dens[i_min],
                         "negative_l_values": [l for l, m in zip(l_dens, mu_k) if m < 0.0]}
        print(f"  {key}: min_l mu_l/c' = {mu_k[i_min]:.4e} at l={l_dens[i_min]}")
    _, mu_24, _ = s3_density_mode_eigenvalues(lambda u: (u / 4.0) ** p_st,
                                              lambda u: (p_st / 4.0) * (u / 4.0) ** (p_st - 1), l_dens)
    mu_24_exact = [density_mode_monomial_exact(p_st, l) for l in l_dens]
    err_24 = max(abs(mu_24[i] - float(mu_24_exact[i])) for i in range(len(l_dens)))
    mu5_exact = Fraction(1, 105) - Fraction(253, 24273)
    _check(mu_24_exact[4] == mu5_exact and mu5_exact < 0, f"u^24 exact l=5 density mode mismatch: {mu_24_exact[4]}")
    _check(err_24 < 1e-12 and abs(mu_24[4] - float(mu5_exact)) < 1e-12,
           f"u^24 density-mode quadrature vs exact failed: {err_24}")
    i_min24 = int(np.argmin(mu_24))
    dens_out["monomial_u24"] = {
        "mu_l_over_c": mu_24, "min_over_l": float(mu_24[i_min24]), "argmin_l": l_dens[i_min24],
        "negative_l_values": [l for l, m in zip(l_dens, mu_24) if m < 0.0],
        "l5_exact_fraction": f"{mu5_exact.numerator}/{mu5_exact.denominator}",
        "l5_exact_as_1_over_105_minus_253_over_24273": float(mu5_exact),
        "quadrature_vs_exact_max_err": err_24,
    }
    print(f"  u^24: mu_5/c' = 1/105 - 253/24273 = {float(mu5_exact):.6e} (quadrature err {err_24:.1e}); "
          f"negative l: {dens_out['monomial_u24']['negative_l_values']}")

    results["theorem_4_2_biharmonic_empty_interior_and_s3_stationarity"] = {
        "radial_identities_mpmath": radial_out,
        "N200_commuting_benchmarks": s3_bench,
        "radial_second_variation_unit_S3": q_out,
        "density_mode_second_variation_unit_S3": dens_out,
    }

    # =====================================================================
    # NUMERICAL OBSERVATION 4.3: non-commuting regulated chiral entire action
    # =====================================================================
    print("=== Numerical Observation 4.3: multi-seed non-commuting minimization ===")
    # Gradient finite-difference check at N = 6 on all four matrices (h_4 occupies indices 108..143).
    x_fd = rng.standard_normal(4 * 6 * 6) * 0.25
    E_fd, g_fd_an = pure_chiral_entire_eg(x_fd, 6, 1.0, 0.25, 0.02)
    fd_max = 0.0
    fd_idx = [0, 9, 41, 100, 110, 130, 140]
    for idx in fd_idx:
        xp = x_fd.copy()
        xp[idx] += 1e-6
        xm = x_fd.copy()
        xm[idx] -= 1e-6
        g_num = (pure_chiral_entire_eg(xp, 6, 1.0, 0.25, 0.02)[0] - pure_chiral_entire_eg(xm, 6, 1.0, 0.25, 0.02)[0]) / 2e-6
        fd_max = max(fd_max, abs(g_fd_an[idx] - g_num) / max(1.0, abs(g_num)))
    _check(fd_max < 1e-6, f"Pure chiral gradient mismatch: {fd_max}")

    # Fast 2N^2 chirality-block vs full 4N^2 construction (energy and gradient).
    rng_x = np.random.default_rng(2026121313)
    x8 = rng_x.standard_normal(4 * 8 * 8) * 0.25
    xc_list = [(x_fd, 6, 1.0, 0.25, 0.02), (x8, 8, 2.0, 0.15, 0.02)]
    xc_E_err = 0.0
    xc_g_err = 0.0
    for xv, Nv, av, cv, dv in xc_list:
        Ef, gf = pure_chiral_entire_eg(xv, Nv, av, cv, dv)
        Er, gr = pure_chiral_entire_eg_full(xv, Nv, av, cv, dv)
        xc_E_err = max(xc_E_err, abs(Ef - Er) / max(1.0, abs(Er)))
        xc_g_err = max(xc_g_err, float(np.max(np.abs(gf - gr))) / max(1.0, float(np.max(np.abs(gr)))))
    _check(xc_E_err < 1e-12 and xc_g_err < 1e-12, f"Fast vs full mismatch: E {xc_E_err}, grad {xc_g_err}")
    print(f"  FD gradient (N=6, incl. h_4) max rel err = {fd_max:.2e}; fast vs full: E {xc_E_err:.1e}, grad {xc_g_err:.1e}")

    # N = 2 counterexample: ker(Delta_mod) = 1 does NOT imply ker(D_K) = 4.
    hs_ce = [sx, sz, np.zeros((2, 2), dtype=complex), np.zeros((2, 2), dtype=complex)]
    Ks_ce = [left_op(h) - right_op(h) for h in hs_ce]
    DK_ce = sum(np.kron(AXIALS[mu], Ks_ce[mu]) for mu in range(4))
    DK_ce = 0.5 * (DK_ce + DK_ce.conj().T)
    ker_del_ce = int(np.sum(la.eigvalsh(sum(K @ K for K in Ks_ce)) < 1e-10))
    ker_dk_ce = int(np.sum(np.abs(la.eigvalsh(DK_ce)) < 1e-10))
    ker_dk_ce_fast = 2 * int(np.sum(la.svdvals(chiral_block(hs_ce)) < 1e-10))
    _check(ker_del_ce == 1 and ker_dk_ce == 8 and ker_dk_ce_fast == 8,
           f"Dirac nullity counterexample failed: {ker_del_ce}, {ker_dk_ce}, {ker_dk_ce_fast}")
    print(f"  N=2 counterexample h=(sx,sz,0,0): ker(Delta_mod)={ker_del_ce}, ker(D_K)={ker_dk_ce} (> 4)")

    regimes = [
        ("PhaseI_N6_d2_0p200", 6, 1.0, 0.25, 0.200),
        ("PhaseII_N6_d2_0p050", 6, 1.0, 0.25, 0.050),
        ("PhaseII_N8_d2_0p020", 8, 2.0, 0.15, 0.020),
        ("PhaseIII_N6_d2_0p005", 6, 1.0, 0.25, 0.005),
        ("PhaseIII_N8a_d2_0p005", 8, 1.0, 0.25, 0.005),
        ("PhaseIII_N8b_d2_0p002", 8, 2.0, 0.15, 0.002),
        ("Master_N6", 6, 1.0, 2.0, 0.005),
        ("Master_N8", 8, 1.0, 1.5, 0.005),
    ]
    regime_out = {}
    for label, N_p, a_p, cF_p, d2_p in regimes:
        runs = []
        extra_runs = []
        best = None
        best_uniform = None
        extras = EXTRA_SEEDS.get(label, [])
        for seed in SEEDS + extras:
            is_extra = seed in extras
            rng_p = np.random.default_rng(seed)
            x0_p = rng_p.standard_normal(4 * N_p * N_p) * 0.25
            args = (N_p, a_p, cF_p, d2_p)
            res_p = stationary_minimum(pure_chiral_entire_eg, x0_p, args)
            E_p, g_p = res_p.fun, res_p.jac
            _check(np.isfinite(E_p) and bool(np.all(np.isfinite(g_p))), f"Non-finite result for {label}, seed {seed}")
            dg = diagnose(res_p.x, N_p, rng_p)
            check_basin(dg, N_p, f"{label}, seed {seed}")
            # Check the master rescaling on each stationary configuration,
            # retaining the additive log-determinant constant in the comparison.
            scale2 = N_p * cF_p / 12.0
            mpair = master_parameters(*args)
            Em, gm = pure_chiral_entire_eg(res_p.x / math.sqrt(scale2), N_p,
                                           mpair["alpha_m"], 12.0 / N_p, mpair["delta_m2"])
            shift = -cF_p * N_p**2 * math.log(scale2)
            _check(abs(E_p - scale2 * Em - shift) < 1e-9 and
                   np.max(np.abs(g_p - math.sqrt(scale2) * gm)) < 1e-9,
                   f"Master rescaling failed for {label}, seed {seed}")
            run = {
                "restarts": res_p.restarts,
                "seed": seed, "lbfgsb_success": bool(res_p.success), "nit": int(res_p.nit), "nfev": int(res_p.nfev),
                "E_min": float(E_p), "final_grad_inf_norm": float(np.max(np.abs(g_p))),
            }
            for kk in ["off_block_norm", "gap_Delta", "ker_dim_Delta_tol1e6", "ker_dim_DK_tol1e4", "gap_DK", "blocks", "class",
                       "nullity_relation_kerDK_eq_4_kerDelta", "ym_commutator_sum",
                       "ym_normalized_by_sum_norm2_squared", "casimir_R2_rel_spread"]:
                run[kk] = dg[kk]
            if is_extra:
                run["extra_start"] = True
                extra_runs.append(run)
            else:
                runs.append(run)
                if best_uniform is None or E_p < best_uniform[0]:
                    best_uniform = (E_p, seed, dg)
            if best is None or E_p < best[0]:
                best = (E_p, seed, dg)
        counts = {}
        for rr in runs:
            counts[rr["class"]] = counts.get(rr["class"], 0) + 1
        # Separate energy-distinct stationary points even for identical block sizes.
        basin_hits = {}
        for rr in runs + extra_runs:
            key = f"{rr['class']} @ {rr['E_min']:.6f}"
            hit = basin_hits.setdefault(key, {"uniform": 0, "extra": 0})
            hit["extra" if rr.get("extra_start") else "uniform"] += 1
        E_list = [rr["E_min"] for rr in runs]
        sp_list = [rr["casimir_R2_rel_spread"] for rr in runs]
        def _rep_summary(dg_in):
            out = dict(dg_in)
            evd_out = out.pop("_evd")
            big = [b for b in out["blocks"] if b >= 3]
            if len(big) == 1 and all(b in (1, big[0]) for b in out["blocks"]) and out["blocks"].count(big[0]) == 1:
                out["su2_level_fit_scale_fixed_by_l1"] = su2_level_fit(evd_out, big[0])
            return out

        rep_dg = _rep_summary(best[2])
        uni_dg = _rep_summary(best_uniform[2]) if best_uniform[1] != best[1] else None

        # Competing commuting ansatz at identical (N, alpha, c_F, delta^2): best of twenty point clouds.
        comm_E = []
        comm_spreads = []
        comm_grad = []
        comm_restarts = []
        best_comm = None
        for seed in SEEDS:
            rng_c = np.random.default_rng(1000 + seed)
            xc0 = rng_c.standard_normal(N_p * 4) * 0.5
            rc = stationary_minimum(commuting_points_eg, xc0, args)
            comm_grad.append(float(np.max(np.abs(rc.jac))))
            comm_restarts.append(rc.restarts)
            Ec = float(rc.fun)
            Xc = rc.x.reshape(N_p, 4)
            Xc = Xc - Xc.mean(axis=0)
            rr2 = np.sum(Xc * Xc, axis=1)
            distances = cdist(Xc, Xc, "sqeuclidean")
            _check(np.min(distances[np.triu_indices(N_p, 1)]) > 1e-6,
                   f"Coincident commuting tuples at {label}, seed {seed}")
            comm_E.append(Ec)
            comm_spreads.append(float((rr2.max() - rr2.min()) / rr2.mean()))
            if best_comm is None or Ec < best_comm[0]:
                best_comm = (Ec, Xc)
        x_emb = pack_herm4([np.diag(best_comm[1][:, mu]).astype(complex) for mu in range(4)])
        E_emb = pure_chiral_entire_eg(x_emb, N_p, a_p, cF_p, d2_p)[0]
        emb_err = abs(E_emb - best_comm[0]) / max(1.0, abs(best_comm[0]))
        _check(emb_err < 1e-10, f"Commuting embedding mismatch for {label}: {emb_err}")

        regime_out[label] = {
            "N": N_p, "alpha": a_p, "cF": cF_p, "delta2": d2_p, "seeds": SEEDS,
            **master_parameters(*args),
            "runs": runs,
            "n_success": int(sum(1 for rr in runs if rr["lbfgsb_success"])),
            "basin_counts": counts, "basin_hits_by_class_and_energy": basin_hits,
            "E_min_range": [float(min(E_list)), float(max(E_list))],
            "casimir_R2_rel_spread_range": [float(min(sp_list)), float(max(sp_list))],
            "representative_lowest_energy_seed": int(best[1]),
            "representative_E_min": float(best[0]),
            "representative_from_extra_start": bool(best[1] in extras),
            "lowest_energy_uniform_seed": int(best_uniform[1]),
            "lowest_energy_uniform_E_min": float(best_uniform[0]),
            "extra_start_seeds": extras,
            "extra_start_runs": extra_runs,
            "representative": rep_dg,
            "lowest_energy_uniform_representative_if_different": uni_dg,
            "commuting_competitor": {
                "E_best": float(best_comm[0]),
                "grad_inf_all": comm_grad, "restarts": comm_restarts,
                "E_all": comm_E,
                "R2_rel_spread_all": comm_spreads,
                "embedding_check_rel_err": emb_err,
                "E_commuting_best_minus_E_noncommuting_best": float(best_comm[0] - best[0]),
                "E_commuting_best_minus_E_noncommuting_best_uniform_seeds": float(best_comm[0] - best_uniform[0]),
            },
        }
        print(f"  {label}: success {regime_out[label]['n_success']}/{len(SEEDS)}, basins {counts}, "
              f"E in [{min(E_list):.6f}, {max(E_list):.6f}], spread in [{min(sp_list):.2e}, {max(sp_list):.2e}], "
              f"rep seed {best[1]}{' (extra start)' if best[1] in extras else ''} ker={rep_dg['ker_dim_Delta_tol1e6']}/{rep_dg['ker_dim_DK_tol1e4']} "
              f"blocks={rep_dg['blocks']}; E_comm-E_nc={best_comm[0] - best[0]:+.4f}")

    results["observation_4_3_noncommuting_fuzzy_phases"] = {
        "gradient_fd_max_rel_err_incl_h4": fd_max,
        "gradient_fd_indices": fd_idx,
        "fast_vs_full_rel_err_energy": xc_E_err,
        "fast_vs_full_rel_err_gradient": xc_g_err,
        "dirac_nullity_counterexample_N2": {"ker_Delta": ker_del_ce, "ker_DK": ker_dk_ce},
        "seeds": SEEDS,
        "extra_start_seeds_disclosed": EXTRA_SEEDS,
        "maxiter_per_attempt": 500, "max_restarts": MAX_RESTARTS, "grad_tol": GRAD_TOL,
        "regimes": regime_out,
    }
    results["check_count"] = CHECK_COUNT
    results["all_checks_passed"] = True

    out_path = pathlib.Path(__file__).resolve().parent / "biharmonic_s3_and_chiral_fuzzy_condensation_results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"ALL {CHECK_COUNT} CHECKS PASSED -> {out_path.name}")


if __name__ == "__main__":
    main()
