#!/usr/bin/env python3
"""
Paper XXIV (Part III, Monograph 4) -- Ancillary Verification Script 2:
Z_2 Even/Odd Time-Reversal Theorem, Multi-Seed 4N^2 Crystal Census & Full
Frobenius Hessians, Exact O(2) Conserved-Charge Block Reduction & Pinched
Two-Sheet Coexistence, Exact Radial-Breathing Theorem for Xi_geom^{(1-loop)},
and Cold/Hot Replica Euclidean HMC Confirmation.

Conventions (consistent with Papers XXII and XXIII):
  - k = 2 modular spinor register C^4 with Jordan-Wigner Clifford generators:
      gamma^1 = sigma_x (x) I_2,  gamma^2 = sigma_y (x) I_2,
      gamma^3 = sigma_z (x) sigma_x,  gamma^4 = sigma_z (x) sigma_y,
      gamma_5 = sigma_z (x) sigma_z,  Gamma^mu = i gamma^mu gamma_5.
  - Adjoint Kostant-Dirac operator on C^4 (x) M_N(C):
      D_K(h) = sum_{mu=1}^4 Gamma^mu (x) ad(h_mu),
      ad(h_mu)(X) = [h_mu, X] = (h_mu (x) I_N - I_N (x) h_mu^T) vec(X).
  - Pure spectral action (baseline alpha = 1.0, c_F = 0.25, d2 = 0.005):
      S_pure[D] = Tr(D^2 exp(alpha D^2)) / (4 N)
                  - (c_F / 4) ln det(D^2 + d2 I_{4 N^2}).

Verified Claims:
  1. Theorem 3.1(a) & Proposition 3.2:
     - Analytic Z_2-even O(2) time-reversal operator K = (P D) o C obeying
       W W^* = P D P D = (-1)^{N-1} I_N and W h_{mu,c}^* W^+ = s_mu h_{mu,c}
       with s = (-1, -1, -1, +1) tied to (h_1, h_2, h_{3,c}, h_{4,c}), while
       Z_2-broken O(2) configurations break K and retain K_1 = D o C (K_1^2 = +I).
     - Disclosed 5-seed {1, 5, 11, 17, 23} unconstrained 4N^2 Phase III crystal
       census across N in {5, 6, 7, 8, 9, 10, 12}, measured K^2 = (-1)^{N-1}
       (< 1e-12), full 4N^2 x 4N^2 Frobenius Hessian local-minimality inertias
       for ALL N in {5, 6, 7, 8, 9, 10, 12} (0/34/66 at N=5, 0/45/99 at N=6,
       and 0/(N^2+8)/(3N^2-8) at N in {7, 8, 9, 10, 12}), and (N, d2)-dependent
       axial U(1) onset (broken at N=5,6 for d2=0.005, exact at N=6 for d2=0.02
       and at tested N in {7, 8, 9, 10, 12} for d2=0.005).
  2. Theorem 3.1(b) & Proposition 3.2:
     - Exact conserved-charge C = (i - k) + d_s block decomposition of D_K (no
       C = 0 self-conjugate sector), signed charge-conjugation folding
       M_{-C} = -P_C M_{+C}^* P_C^+, Palais symmetric-criticality full-4N^2
       gradient verification ||nabla_{4N^2} S_pure||_inf < 1e-11 across all
       O(2) stationary points up to N = 28, and exact equivalence with explicit
       4N^2 crystals at N in {7, 8, 9, 10, 12} (< 1e-11).
     - Continuation across N in {7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 23, 24, 28}:
       O(2)-subspace local minimality (0/3/(3N-4)) for N <= 22, Z_2-odd linear
       instability onset between N = 22 (+0.1630) and N = 23 (-0.0814, relaxing
       to unpinched ker D_K = 4 Z_2-broken minima with dE = -0.002678), finite-
       jump relaxation at N = 24, 28 onto pinched ker D_K = 8 two-sheet minima,
       and discrete-N downward continuation of the pinched ker D_K = 8 branch
       across ALL N in {23, 22, 20, 18, 16, 14, 12} (with nonzero-link u = 1e-3
       relaxation checks at all 7 sizes) demonstrating numerical two-branch
       coexistence within the O(2) subspace (consistent with hysteresis).
  3. Theorem 4.1 & Proposition 4.2:
     - Closed-form radial-breathing formula 0 < Xi_breath < Xi_CS < 1 swept on
       S^2_N across N in {3, 4, 5, 6, 8, 10, 12, 20, 30, 50, 100, 200, 500, 1000}
       (0.3238 -> 0.7802), with exact closed-form Wigner-6j transverse L = 2
       curvature verification (curv_L2 > 0 at N = 3, 4 and curv_L2 < 0 for all
       sampled N >= 5 up to N = 1000); numerical central-FD 4N^2 Frobenius
       Hessian agreement |Xi_breath - Xi_full| < 1e-10 on S^2_4 and > 99.91%
       Rayleigh-Ritz saturation across Phase III N in {5, 6, 7, 8, 9, 10, 12};
       IR scan d2 in {0.02, 0.005, 0.001} at N = 6; and 8-chain cold+hot replica
       Euclidean HMC on S^2_4 (beta = 80, 200) and Phase III N = 6 (beta = 100,
       200) with omega_min * t_mid >= 0.90 rad (omega_min * t_min >= 0.85 rad),
       monitored slow-mode tau_int across O_1, O_2, S_pure, fixed-frame q_soft,
       and invariant lambda_4/lambda_1 with block size >= 9 * tau_slow, per-chain
       & pooled Creutz |z| <= 2.0, and Part II-motivated finite-N benchmark
       comparison interval membership (record only) 0.349 <= Xi_HMC <= 0.72.
"""

import os

# Pin single-threaded BLAS/OpenMP BEFORE importing numpy or scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar


# =============================================================================
# 0. Strict Invariant Helpers, Outward Rounding, and C^2 Overflow Guard
# =============================================================================

_N_CHECKS = [0]


def _check(cond, msg):
    """Always-on verification check (remains active under python -O)."""
    _N_CHECKS[0] += 1
    if not bool(cond):
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def fmt_up(val, sig=3):
    """Exact decimal outward-rounded scientific string s satisfying Decimal(s) >= Decimal.from_float(val)."""
    x = float(val)
    _check(np.isfinite(x) and x >= 0.0, f"fmt_up requires finite >= 0 float, got {x}")
    if x == 0.0:
        return f"0.{'0' * (sig - 1)}e+00"
    with localcontext() as ctx:
        ctx.prec = 120
        d = Decimal.from_float(x)
        exp10 = d.adjusted()
        quant = Decimal(10) ** (exp10 - (sig - 1))
        d_up = d.quantize(quant, rounding=ROUND_CEILING)
        exp_up = d_up.adjusted()
        if exp_up > exp10:
            quant = Decimal(10) ** (exp_up - (sig - 1))
            d_up = d_up.quantize(quant, rounding=ROUND_CEILING)
        mant = d_up.scaleb(-exp_up)
        sign_str = "+" if exp_up >= 0 else "-"
        exp_str = f"{abs(exp_up):02d}"
        s = f"{mant:.{sig - 1}f}e{sign_str}{exp_str}"
        _check(Decimal(s) >= d, f"fmt_up exact decimal outward-rounding violated: Decimal({s}) < {d}")
    return s


def verify_fmt_up_unit_test():
    """Verify exact decimal outward rounding including binary64 0.1 > 1/10, carry, and subnormals."""
    for test_v in (0.0, 0.1, 0.09999999, 1.0e-15, 5.0e-324, 9.999e12):
        s = fmt_up(test_v, sig=3)
        with localcontext() as ctx:
            ctx.prec = 120
            _check(Decimal(s) >= Decimal.from_float(test_v), f"fmt_up unit test failed on {test_v}: {s}")
    # Specifically binary64 0.1 > 0.100 in exact real arithmetic, so sig=3 must round up to 1.01e-01
    _check(fmt_up(0.1, sig=3) == "1.01e-01", f"Expected fmt_up(0.1, 3) == '1.01e-01', got {fmt_up(0.1, 3)}")


U_MAX = 200.0
EXP_U_MAX = float(np.exp(U_MAX))
OVERFLOW_GUARD_ACTIVATIONS = 0
MAX_ALPHA_X_OBSERVED = 0.0


def exp_c2_triple(u, count_activation=True):
    """
    C^2-consistent exponential overflow guard above U_MAX = 200.0.
    For u <= U_MAX: E0(u) = E1(u) = E2(u) = exp(u).
    For u >  U_MAX: E0(u) = exp(U_MAX) * (1 + d + 0.5 d^2),
                    E1(u) = exp(U_MAX) * (1 + d),
                    E2(u) = exp(U_MAX),  with d = u - U_MAX.
    """
    global OVERFLOW_GUARD_ACTIVATIONS, MAX_ALPHA_X_OBSERVED
    u_arr = np.asarray(u, dtype=np.float64)
    if count_activation and u_arr.size > 0:
        u_max_cur = float(np.max(u_arr))
        if u_max_cur > MAX_ALPHA_X_OBSERVED:
            MAX_ALPHA_X_OBSERVED = u_max_cur
    over = u_arr > U_MAX
    if np.any(over):
        if count_activation:
            OVERFLOW_GUARD_ACTIVATIONS += int(np.sum(over))
        u_clip = np.minimum(u_arr, U_MAX)
        eb = np.exp(u_clip)
        d = np.where(over, u_arr - U_MAX, 0.0)
        e0 = np.where(over, eb * (1.0 + d + 0.5 * d * d), eb)
        e1 = np.where(over, eb * (1.0 + d), eb)
        e2 = eb
        return e0, e1, e2
    e = np.exp(u_arr)
    return e, e, e


def spectral_F_jet(x, alpha=1.0, count_activation=True):
    """
    Exact C^2-consistent jet (F, F', F'') of F(x) = x * exp_c2(alpha * x):
      F(x)   = x * E0(alpha x)
      F'(x)  = E0(alpha x) + (alpha x) * E1(alpha x)
      F''(x) = 2 alpha * E1(alpha x) + alpha^2 x * E2(alpha x)
    """
    x_arr = np.asarray(x, dtype=np.float64)
    u = alpha * x_arr
    e0, e1, e2 = exp_c2_triple(u, count_activation=count_activation)
    F0 = x_arr * e0
    F1 = e0 + u * e1
    F2 = 2.0 * alpha * e1 + (alpha * u) * e2
    return F0, F1, F2


def verify_c2_guard_unit_test():
    """Verify exact C^2 continuity across U_MAX and derivative consistency above U_MAX."""
    alpha_t = 1.0
    x_join = U_MAX / alpha_t
    eps_c = 1e-11
    f_m, fp_m, fpp_m = spectral_F_jet(np.array([x_join - eps_c]), alpha_t, count_activation=False)
    f_0, fp_0, fpp_0 = spectral_F_jet(np.array([x_join]), alpha_t, count_activation=False)
    f_p, fp_p, fpp_p = spectral_F_jet(np.array([x_join + eps_c]), alpha_t, count_activation=False)
    _check(abs(f_p[0] - f_m[0]) / f_0[0] < 1e-9, "C^2 guard F continuity failed")
    _check(abs(fp_p[0] - fp_m[0]) / fp_0[0] < 1e-9, "C^2 guard F' continuity failed")
    _check(abs(fpp_p[0] - fpp_m[0]) / fpp_0[0] < 1e-9, "C^2 guard F'' continuity failed")
    # Check exact polynomial derivative consistency strictly above U_MAX (at x = 205.0):
    # Above U_MAX, F(x) is a degree-3 polynomial so 4-point central FD has zero truncation error.
    xt = 205.0
    h = 0.25
    pts = np.array([xt - 2.0 * h, xt - h, xt, xt + h, xt + 2.0 * h])
    fa, fpa, fppa = spectral_F_jet(pts, alpha_t, count_activation=False)
    fd1 = (-fa[4] + 8.0 * fa[3] - 8.0 * fa[1] + fa[0]) / (12.0 * h)
    fd2 = (-fpa[4] + 8.0 * fpa[3] - 8.0 * fpa[1] + fpa[0]) / (12.0 * h)
    _check(abs(fd1 - fpa[2]) / abs(fpa[2]) < 1e-13, "C^2 guard above-threshold F' consistency failed")
    _check(abs(fd2 - fppa[2]) / abs(fppa[2]) < 1e-13, "C^2 guard above-threshold F'' consistency failed")


# =============================================================================
# 1. Clifford Register (k = 2) & Orthonormal Frobenius Parameterizations
# =============================================================================

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)

GAMMA_1 = np.kron(SX, I2)
GAMMA_2 = np.kron(SY, I2)
GAMMA_3 = np.kron(SZ, SX)
GAMMA_4 = np.kron(SZ, SY)
GAMMA_5 = np.kron(SZ, SZ)  # diag(+1, -1, -1, +1)

BIG_GAMMA = [1.0j * g @ GAMMA_5 for g in (GAMMA_1, GAMMA_2, GAMMA_3, GAMMA_4)]

# Chirality indices: GAMMA_5 = +1 on POS=[0, 3] (|00>, |11>), -1 on NEG=[1, 2] (|01>, |10>)
CHIRAL_POS = [0, 3]
CHIRAL_NEG = [1, 2]
B_CHIRAL = [BIG_GAMMA[mu][np.ix_(CHIRAL_POS, CHIRAL_NEG)] for mu in range(4)]

ALPHA_BASE = 1.0
CF_BASE = 0.25
D2_BASE = 0.005


def verify_clifford_identities():
    I4 = np.eye(4, dtype=np.complex128)
    for mu in range(4):
        _check(np.linalg.norm(BIG_GAMMA[mu] - BIG_GAMMA[mu].conj().T, "fro") < 1e-15, f"Gamma^{mu+1} not Hermitian")
        _check(np.linalg.norm(BIG_GAMMA[mu] @ GAMMA_5 + GAMMA_5 @ BIG_GAMMA[mu], "fro") < 1e-15, f"{{Gamma^{mu+1}, gamma_5}} != 0")
        for nu in range(4):
            anti = BIG_GAMMA[mu] @ BIG_GAMMA[nu] + BIG_GAMMA[nu] @ BIG_GAMMA[mu]
            target = (2.0 if mu == nu else 0.0) * I4
            _check(np.linalg.norm(anti - target, "fro") < 1e-15, f"Clifford relation ({mu+1},{nu+1}) failed")


def su2_generators(N):
    """Spin j = (N - 1)/2 generators [J_a, J_b] = i eps_{abc} J_c."""
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1.0, -1.0, dtype=np.float64)
    Jz = np.diag(m).astype(np.complex128)
    Jp = np.zeros((N, N), dtype=np.complex128)
    for idx in range(N - 1):
        m_low = m[idx + 1]
        Jp[idx, idx + 1] = np.sqrt(j * (j + 1.0) - m_low * (m_low + 1.0))
    Jm = Jp.conj().T
    Jx = 0.5 * (Jp + Jm)
    Jy = -0.5j * (Jp - Jm)
    return [Jx, Jy, Jz]


def unpack_hermitian_4(x, N):
    """Unpack x in R^{4N^2} (orthonormal Frobenius basis: ||x||_2^2 = sum_mu ||h_mu||_F^2)."""
    hs = []
    iu = np.triu_indices(N, k=1)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    offset = 0
    n_off = N * (N - 1) // 2
    for _ in range(4):
        H = np.zeros((N, N), dtype=np.complex128)
        diag = x[offset : offset + N]
        offset += N
        re = x[offset : offset + n_off]
        offset += n_off
        im = x[offset : offset + n_off]
        offset += n_off
        np.fill_diagonal(H, diag)
        val = (re + 1.0j * im) * inv_sqrt2
        H[iu] = val
        H[iu[1], iu[0]] = val.conj()
        hs.append(H)
    return hs


def pack_hermitian_4(hs, N):
    """Pack 4 Hermitian N x N matrices into R^{4N^2} orthonormal Frobenius coordinates."""
    iu = np.triu_indices(N, k=1)
    sqrt2 = np.sqrt(2.0)
    parts = []
    for H in hs:
        Hh = 0.5 * (H + H.conj().T)
        parts.append(np.real(np.diag(Hh)))
        off = Hh[iu] * sqrt2
        parts.append(np.real(off))
        parts.append(np.imag(off))
    return np.concatenate(parts)


def build_DK_4N2(hs):
    """Explicit 4N^2 x 4N^2 Kostant-Dirac operator D_K(h) = sum_mu Gamma^mu (x) ad(h_mu)."""
    N = hs[0].shape[0]
    IN = np.eye(N, dtype=np.complex128)
    DK = np.zeros((4 * N * N, 4 * N * N), dtype=np.complex128)
    for mu in range(4):
        ad_h = np.kron(hs[mu], IN) - np.kron(IN, hs[mu].T)
        DK += np.kron(BIG_GAMMA[mu], ad_h)
    return 0.5 * (DK + DK.conj().T)


def action_and_grad_4N2_ref(x, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Reference full 4N^2 x 4N^2 eigenvalue & Hellmann-Feynman analytic gradient."""
    hs = unpack_hermitian_4(x, N)
    DK = build_DK_4N2(hs)
    lam, V = np.linalg.eigh(DK)
    ev_D2 = lam * lam
    F0, F1, _ = spectral_F_jet(ev_D2, alpha=alpha)
    S = float(np.sum(F0) / (4.0 * N) - 0.25 * cF * np.sum(np.log(ev_D2 + d2)))
    # dS / d(lam) = 2 * lam * [ F'(lam^2)/(4N) - cF / (4 * (lam^2 + d2)) ]
    dS_dlam = 2.0 * lam * (F1 / (4.0 * N) - 0.25 * cF / (ev_D2 + d2))
    G_DK = (V * dS_dlam[None, :]) @ V.conj().T
    G8 = G_DK.reshape(4, N, N, 4, N, N)
    grad_hs = []
    for mu in range(4):
        # Tr(G_DK (Gamma^mu (x) ad(dh_mu))): Note G_DK and Gamma^mu are Hermitian
        C = np.einsum("pq,qklpij->ijkl", BIG_GAMMA[mu], G8)
        T1 = np.einsum("ijkj->ki", C)
        T2 = np.einsum("ijil->jl", C)
        G_mat = T1 - T2
        grad_hs.append(0.5 * (G_mat + G_mat.conj().T))
    return S, pack_hermitian_4(grad_hs, N), np.sort(ev_D2)


def build_M_chiral_2N2(hs, N):
    """
    Fast O(N^3) zero-kron 2N^2 x 2N^2 chirality off-diagonal block M = sum_mu B_mu (x) ad(h_mu):
      B_1 = [[0, -i], [-i, 0]],  B_2 = [[0, -1], [+1, 0]],
      B_3 = [[-i, 0], [0, +i]],  B_4 = [[-1, 0], [0, -1]].
    Hence:
      M = [[ ad(-(h_4 + i h_3)),   ad(-i (h_1 - i h_2)) ],
           [ ad(-i (h_1 + i h_2)), ad(-(h_4 - i h_3))   ]],
    where ad(A)[i, j, k, l] = A[i, k] delta_{j, l} - delta_{i, k} A[l, j].
    """
    Zp = -(hs[3] + 1.0j * hs[2])
    Zm = -(hs[3] - 1.0j * hs[2])
    Xm = -1.0j * (hs[0] - 1.0j * hs[1])
    Xp = -1.0j * (hs[0] + 1.0j * hs[1])
    M6 = np.zeros((2, N, N, 2, N, N), dtype=np.complex128)
    idx = np.arange(N)
    for (p, q, A) in ((0, 0, Zp), (0, 1, Xm), (1, 0, Xp), (1, 1, Zm)):
        M6[p, :, idx, q, :, idx] = A[None, :, :]
        M6[p, idx, :, q, idx, :] -= A.T[None, :, :]
    return M6.reshape(2 * N * N, 2 * N * N)


def eval_2N2_chiral(x, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, need_obs_grads=False):
    """
    Exact 2N^2 chirality-block evaluation of S_pure, nabla_F S_pure,
    and optionally (O_1, O_2, nabla_F O_1, O_2^{(F)}, nabla_F O_1^{(B+F)}).
    Uses O(N^3) partial traces prior to 2x2 chirality contraction.
    """
    hs = unpack_hermitian_4(x, N)
    M = build_M_chiral_2N2(hs, N)
    Hp = M @ M.conj().T
    Hp = 0.5 * (Hp + Hp.conj().T)
    evals, U = np.linalg.eigh(Hp)
    evals = np.maximum(evals, 0.0)
    F0, F1, F2 = spectral_F_jet(evals, alpha=alpha)

    S = float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(evals + d2)))
    g_S = F1 / (2.0 * N) - 0.5 * cF / (evals + d2)

    def _contract(g_eig):
        W = (U * g_eig[None, :]) @ (U.conj().T @ M)
        W6c = W.reshape(2, N, N, 2, N, N).conj()
        # O(N^3) partial traces over right/left matrix indices before 2x2 spinor contraction:
        # P1[p, i, q, k] = sum_j W6c[p, i, j, q, k, j]
        # P2[p, j, q, l] = sum_i W6c[p, i, j, q, i, l]
        P1 = np.trace(W6c, axis1=2, axis2=5)
        P2 = np.trace(W6c, axis1=1, axis2=4)
        grad_hs = []
        for mu in range(4):
            G_mat = np.einsum("pq,piqk->ki", B_CHIRAL[mu], P1) - np.einsum("pq,pjql->jl", B_CHIRAL[mu], P2)
            grad_hs.append(G_mat + G_mat.conj().T)
        return pack_hermitian_4(grad_hs, N)

    grad_S = _contract(g_S)
    if not need_obs_grads:
        return S, grad_S, evals

    O1 = float(np.sum(F1) / (2.0 * N))
    O2 = float(np.sum(F2) / (2.0 * N))
    grad_O1 = _contract(F2 / (2.0 * N))
    O2_F = float(0.5 * cF * np.sum(1.0 / ((evals + d2) ** 2)))
    grad_O1_BF = _contract(F2 / (2.0 * N) + 0.5 * cF / ((evals + d2) ** 2))
    return S, grad_S, evals, O1, O2, grad_O1, O2_F, grad_O1_BF


def action_and_grad_2N2(x, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    S, g, _ = eval_2N2_chiral(x, N, alpha=alpha, cF=cF, d2=d2, need_obs_grads=False)
    return S, g


def fd4_gradient(fun_only, x, eps=1e-5):
    """4th-order central finite-difference gradient check."""
    n = len(x)
    g_fd = np.empty(n, dtype=np.float64)
    for j in range(n):
        dx = np.zeros(n, dtype=np.float64)
        dx[j] = eps
        fp1 = fun_only(x + dx)
        fm1 = fun_only(x - dx)
        fp2 = fun_only(x + 2.0 * dx)
        fm2 = fun_only(x - 2.0 * dx)
        g_fd[j] = (-fp2 + 8.0 * fp1 - 8.0 * fm1 + fm2) / (12.0 * eps)
    return g_fd


def cg_newton_lbfgsb_optimize(fun_grad, x_init, args=(), gtol_lbfgs=1e-10, polish_gtol=1e-11, max_outer=4):
    """
    Two-stage unconstrained optimizer:
      1. L-BFGS-B into quadratic basin,
      2. Matrix-free damped CG-Newton polish on nabla S(x) = 0,
      3. Final L-BFGS-B certification returning OptimizeResult with
         res.success == True and ||res.jac||_inf < gtol_lbfgs.
    """
    res0 = minimize(
        fun_grad,
        x_init,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 4000, "maxfun": 10000, "maxcor": 35},
    )
    x = res0.x.copy()
    f, g = fun_grad(x, *args)
    for _ in range(max_outer):
        gnorm = float(np.max(np.abs(g)))
        if gnorm < polish_gtol:
            break
        reg = max(1e-12, 1e-4 * gnorm)
        r = -g.copy()
        p = r.copy()
        rsold = float(np.dot(r, r))
        dx = np.zeros_like(x)
        max_cg = min(len(x), 45)
        for _cg in range(max_cg):
            p_norm = float(np.linalg.norm(p))
            if p_norm == 0.0:
                break
            eps = 1e-7 / p_norm
            _, gp = fun_grad(x + eps * p, *args)
            _, gm = fun_grad(x - eps * p, *args)
            Hp = (gp - gm) / (2.0 * eps) + reg * p
            pHp = float(np.dot(p, Hp))
            if pHp <= 1e-16 * (p_norm ** 2):
                break
            alpha_cg = rsold / pHp
            dx += alpha_cg * p
            r -= alpha_cg * Hp
            rsnew = float(np.dot(r, r))
            if np.sqrt(rsnew) < 1e-3 * float(np.linalg.norm(g)):
                break
            p = r + (rsnew / rsold) * p
            rsold = rsnew
        g2_old = float(np.linalg.norm(g))
        step = 1.0
        accepted = False
        for _ls in range(10):
            f_try, g_try = fun_grad(x + step * dx, *args)
            if float(np.linalg.norm(g_try)) < g2_old:
                x = x + step * dx
                f, g = f_try, g_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

    res_final = minimize(
        fun_grad,
        x,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options={"gtol": gtol_lbfgs, "ftol": 0.0, "maxiter": 300, "maxcor": 35},
    )
    return res_final


# =============================================================================
# 2. Geometric & Spectral Observables, Z_2 Time-Reversal K, and U(1) Charge Q
# =============================================================================

def compute_crystal_observables(hs, evals_half, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Compute centered Gram spectrum, R^2 spread, ker(D_K), peak d_s(D_K^2), and Xi_breath."""
    IN = np.eye(N, dtype=np.complex128)
    hs_c = [0.5 * (H + H.conj().T) - (np.trace(H) / float(N)) * IN for H in hs]
    Gram = np.array([[float(np.real(np.trace(hs_c[a] @ hs_c[b]))) for b in range(4)] for a in range(4)])
    gevals, gevecs = np.linalg.eigh(Gram)
    idx_desc = np.argsort(gevals)[::-1]
    gevals = gevals[idx_desc]
    gevecs = gevecs[:, idx_desc]
    if np.linalg.det(gevecs) < 0.0:
        gevecs[:, 0] *= -1.0
    axes = [0.5 * (A + A.conj().T) for A in [sum(gevecs[mu, a] * hs_c[mu] for mu in range(4)) for a in range(4)]]

    R2_op = sum(H @ H for H in hs_c)
    R2_op = 0.5 * (R2_op + R2_op.conj().T)
    r2_eigs = np.linalg.eigvalsh(R2_op)
    r2_mean = float(np.mean(r2_eigs))
    r2_rel_std = float(np.std(r2_eigs) / r2_mean)
    r2_rel_span = float((np.max(r2_eigs) - np.min(r2_eigs)) / r2_mean)

    x_all = np.sort(np.repeat(np.maximum(evals_half, 0.0), 2))
    ker_dk = int(np.sum(x_all < 1e-7))
    ad_list = [np.kron(H, IN) - np.kron(IN, H.T) for H in hs_c]
    delta_mod = 0.5 * sum(K @ K + (K @ K).conj().T for K in ad_list)
    ker_delta_mod = int(np.sum(np.linalg.eigvalsh(delta_mod) < 1e-6))

    # Closed-form radial breathing ratio Xi_breath and Cauchy-Schwarz bound Xi_CS
    _, _, F2 = spectral_F_jet(x_all, alpha=alpha)
    sum_F2 = float(np.sum(F2))
    sum_x_F2 = float(np.sum(x_all * F2))
    sum_x2_F2 = float(np.sum((x_all ** 2) * F2))
    ferm_curv = float(N * cF * np.sum((x_all ** 2) / ((x_all + d2) ** 2)))
    xi_breath = (sum_x_F2 ** 2) / (sum_F2 * (sum_x2_F2 + ferm_curv))
    xi_cs = (sum_x_F2 ** 2) / (sum_F2 * sum_x2_F2)

    # Heat-trace spectral dimension d_s(tau) = -2 d ln Tr(exp(-tau D_K^2)) / d ln tau
    def neg_ds(log_tau):
        tau = float(np.exp(log_tau))
        w_e = np.exp(-tau * x_all)
        return -float(2.0 * tau * np.sum(x_all * w_e) / np.sum(w_e))

    grid_lt = np.linspace(-3.0, 7.0, 81)
    grid_vals = [neg_ds(lt) for lt in grid_lt]
    i_best = int(np.argmin(grid_vals))
    lo_b = float(grid_lt[max(0, i_best - 2)])
    hi_b = float(grid_lt[min(len(grid_lt) - 1, i_best + 2)])
    res_ds = minimize_scalar(neg_ds, bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-12})
    ds_peak = -float(res_ds.fun)
    tau_peak = float(np.exp(res_ds.x))

    return {
        "Gram_evals_desc": gevals,
        "axes": axes,
        "lam4_over_lam1": float(gevals[3] / gevals[0]),
        "R2_mean": r2_mean,
        "R2_spread": r2_rel_std,
        "R2_rel_span": r2_rel_span,
        "ker_Delta_mod": ker_delta_mod,
        "ker_DK": ker_dk,
        "ds_peak": ds_peak,
        "ds_tau_peak": tau_peak,
        "Xi_breath": float(xi_breath),
        "Xi_CS": float(xi_cs),
        "D2_evals": x_all,
    }


def build_traceless_hermitian_basis(N):
    """Orthonormal real basis {T_k}_{k=1}^{N^2 - 1} of traceless Hermitian N x N matrices."""
    basis = []
    for d in range(1, N):
        v = np.zeros(N, dtype=np.float64)
        v[:d] = 1.0
        v[d] = -float(d)
        v /= np.linalg.norm(v)
        basis.append(np.diag(v).astype(np.complex128))
    inv_s2 = 1.0 / np.sqrt(2.0)
    for r in range(N):
        for c in range(r + 1, N):
            M_re = np.zeros((N, N), dtype=np.complex128)
            M_re[r, c] = inv_s2
            M_re[c, r] = inv_s2
            basis.append(M_re)
            M_im = np.zeros((N, N), dtype=np.complex128)
            M_im[r, c] = 1.0j * inv_s2
            M_im[c, r] = -1.0j * inv_s2
            basis.append(M_im)
    return basis


def certify_time_reversal_and_u1(axes, gevals, N):
    """
    Certify:
      1. Anti-unitary time-reversal operator K = W conj on centered principal
         Gram axes (a_1, a_2, a_3, a_4) with canonical T-parity (-1, -1, -1, +1):
           W a_alpha^* W^+ = s_alpha a_alpha,  W in U(N) via polar decomposition,
           K^2 = W W^* = (-1)^{N - 1} I_N.
      2. Spec(a_4) Kramers doublet / axial doublet / singlet structure.
      3. Continuous U(1) axial symmetry test i[Q, a_alpha] = sum_beta Omega_{alpha,beta} a_beta:
         broken at N = 5, 6 (residual > 0.1) vs exact spin-j Spec(Q) = {-j, ..., +j}
         at N in {7, 8, 9, 10, 12}.
    """
    IN = np.eye(N, dtype=np.complex128)
    signs = (-1.0, -1.0, -1.0, +1.0)

    # Solve homogeneous system (I_N (x) a_alpha - s_alpha (a_alpha (x) I_N)) vec_row(W) = 0
    L_blocks = [np.kron(IN, axes[a]) - signs[a] * np.kron(axes[a], IN) for a in range(4)]
    L_mat = np.vstack(L_blocks)
    _, svals_W, Vh_W = np.linalg.svd(L_mat, full_matrices=False)
    W_raw = Vh_W[-1, :].conj().reshape(N, N) * np.sqrt(float(N))
    Up, _, Vhp = np.linalg.svd(W_raw)
    W = Up @ Vhp  # Post-polar unitary projection

    unitarity_err = float(np.linalg.norm(W @ W.conj().T - IN, "fro"))
    k2_mat = W @ W.conj()
    k2_trace_over_N = float(np.real(np.trace(k2_mat)) / float(N))
    measured_k2 = +1 if k2_trace_over_N >= 0.0 else -1
    expected_k2 = -1 if (N % 2 == 0) else +1
    k2_err = float(np.linalg.norm(k2_mat - float(measured_k2) * IN, "fro"))
    _check(
        measured_k2 == expected_k2 and abs(k2_trace_over_N - float(expected_k2)) < 1e-12,
        f"Measured K^2 trace/N = {k2_trace_over_N} did not match (-1)^(N-1) = {expected_k2} at N={N}",
    )
    conj_residuals = [
        float(np.linalg.norm(W @ axes[a].conj() @ W.conj().T - signs[a] * axes[a], "fro"))
        for a in range(4)
    ]
    max_conj_res = float(max(conj_residuals))

    # Gram degeneracy classification: distinguish strict numerical degeneracy (1e-10)
    # from coarse accidental near-crossing clustering (1e-5, e.g. g_z vs g_xy near N=10).
    g_diffs = [float(gevals[i] - gevals[i + 1]) for i in range(3)]

    def _group_pattern(diffs, tol):
        groups = []
        cur = 1
        for dv in diffs:
            if dv < tol:
                cur += 1
            else:
                groups.append(cur)
                cur = 1
        groups.append(cur)
        return "+".join(str(m) for m in groups)

    gram_pattern_desc = _group_pattern(g_diffs, 1e-10)
    gram_coarse_clustering_1e5 = _group_pattern(g_diffs, 1e-5)

    # Spec(a_4) multiplet classification
    a4_eigs, a4_vecs = np.linalg.eigh(axes[3])
    idx_a4 = np.argsort(a4_eigs)
    a4_eigs = a4_eigs[idx_a4]
    a4_vecs = a4_vecs[:, idx_a4]

    tol_deg = 1e-6
    clusters = [[0]]
    for i in range(1, N):
        if abs(a4_eigs[i] - a4_eigs[i - 1]) < tol_deg:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    a4_mults = [len(c) for c in clusters]
    doublet_splittings = [float(a4_eigs[c[-1]] - a4_eigs[c[0]]) for c in clusters if len(c) == 2]
    max_doublet_split = float(max(doublet_splittings)) if doublet_splittings else 0.0
    inter_cluster_gaps = [
        float(a4_eigs[clusters[k + 1][0]] - a4_eigs[clusters[k][-1]])
        for k in range(len(clusters) - 1)
    ]
    min_inter_cluster_gap = float(min(inter_cluster_gaps)) if inter_cluster_gaps else 0.0

    # Continuous U(1) axial symmetry least-squares system over traceless Hermitian Q
    basis_Q = build_traceless_hermitian_basis(N)
    n_q = len(basis_Q)
    C_mat = np.zeros((8 * N * N, n_q), dtype=np.float64)
    for k, Qk in enumerate(basis_Q):
        cols = []
        for a in range(4):
            comm = 1.0j * (Qk @ axes[a] - axes[a] @ Qk)
            cols.append(np.real(comm).ravel())
            cols.append(np.imag(comm).ravel())
        C_mat[:, k] = np.concatenate(cols)

    # (i) Test all 6 coordinate planes (p, q) with fixed unit angular velocity
    best_coord_res = np.inf
    best_coord_pair = (0, 0)
    best_Q_coord = None
    B_so4 = np.zeros((8 * N * N, 6), dtype=np.float64)
    pair_list = []
    p_idx = 0
    for p in range(4):
        for q in range(p + 1, 4):
            pair_list.append((p, q))
            rhs_parts = []
            for a in range(4):
                if a == p:
                    tgt = axes[q]
                elif a == q:
                    tgt = -axes[p]
                else:
                    tgt = np.zeros((N, N), dtype=np.complex128)
                rhs_parts.append(np.real(tgt).ravel())
                rhs_parts.append(np.imag(tgt).ravel())
            rhs = np.concatenate(rhs_parts)
            B_so4[:, p_idx] = rhs
            p_idx += 1
            coeff, _, _, _ = np.linalg.lstsq(C_mat, rhs, rcond=None)
            rel_res = float(np.linalg.norm(C_mat @ coeff - rhs) / np.linalg.norm(rhs))
            if rel_res < best_coord_res:
                best_coord_res = rel_res
                best_coord_pair = (p + 1, q + 1)
                best_Q_coord = sum(coeff[k] * basis_Q[k] for k in range(n_q))

    # (ii) General joint (Q, Omega) in su(N) x so(4) minimum relative residual
    Qc, _ = np.linalg.qr(C_mat, mode="reduced")
    B_perp = B_so4 - Qc @ (Qc.T @ B_so4)
    col_norms = np.linalg.norm(B_so4, axis=0)
    B_perp_normed = B_perp / col_norms[None, :]
    _, s_so4, Vh_so4 = np.linalg.svd(B_perp_normed, full_matrices=False)
    general_so4_res = float(s_so4[-1])

    # Reconstruct the optimal so(4) generator Omega normalized to unit planar frequency ||Omega||_F = sqrt(2)
    w_unit = Vh_so4[-1, :] / col_norms
    Omega = np.zeros((4, 4), dtype=np.float64)
    for idx_pair, (p, q) in enumerate(pair_list):
        Omega[p, q] = w_unit[idx_pair]
        Omega[q, p] = -w_unit[idx_pair]
    # Normalize so largest positive skew eigenvalue of Omega is 1.0 (unit angular velocity)
    om_eigs = np.abs(np.linalg.eigvals(Omega))
    om_max = float(np.max(om_eigs))
    Omega /= max(om_max, 1e-15)
    w_scaled = np.array([Omega[p, q] for (p, q) in pair_list], dtype=np.float64)
    rhs_opt = B_so4 @ w_scaled
    coeff_opt, _, _, _ = np.linalg.lstsq(C_mat, rhs_opt, rcond=None)
    opt_u1_res = float(np.linalg.norm(C_mat @ coeff_opt - rhs_opt) / np.linalg.norm(rhs_opt))
    Q_opt = sum(coeff_opt[k] * basis_Q[k] for k in range(n_q))
    Q_opt = 0.5 * (Q_opt + Q_opt.conj().T)

    # Compare Spec(Q) against exact spin-j spectrum {-j, -j+1, ..., +j}
    j_spin = 0.5 * (N - 1)
    q_target = np.arange(-j_spin, j_spin + 1.0, 1.0, dtype=np.float64)
    q_eigs_coord = np.sort(np.linalg.eigvalsh(0.5 * (best_Q_coord + best_Q_coord.conj().T)))
    q_eigs_opt = np.sort(np.linalg.eigvalsh(Q_opt))
    q_spec_err_coord = float(np.max(np.abs(q_eigs_coord - q_target)))
    q_spec_err_opt = float(np.max(np.abs(q_eigs_opt - q_target)))

    # If odd N >= 7, verify the unique singlet of a_4 has Q-charge 0
    singlet_q2_exp = None
    if N >= 7 and (N % 2 == 1):
        singlet_clusters = [c for c in clusters if len(c) == 1]
        _check(len(singlet_clusters) == 1, f"Expected 1 singlet in Spec(a_4) at odd N={N}")
        psi_0 = a4_vecs[:, singlet_clusters[0][0]]
        singlet_q2_exp = float(np.real( np.vdot(psi_0, (Q_opt @ (Q_opt @ psi_0))) ))

    return {
        "gram_pattern_desc": gram_pattern_desc,
        "gram_coarse_clustering_1e5": gram_coarse_clustering_1e5,
        "gram_adjacent_gaps": g_diffs,
        "unitarity_err": unitarity_err,
        "K2_trace_over_N_measured": k2_trace_over_N,
        "K2_sign": measured_k2,
        "K2_class": "symplectic_Kramers" if measured_k2 == -1 else "orthogonal_real",
        "K2_err": k2_err,
        "conj_signs": list(signs),
        "post_polar_conj_residuals": conj_residuals,
        "max_post_polar_conj_residual": max_conj_res,
        "a4_eigenvalues": [float(v) for v in a4_eigs],
        "a4_multiplicities": a4_mults,
        "a4_n_doublets": int(sum(1 for m in a4_mults if m == 2)),
        "a4_n_singlets": int(sum(1 for m in a4_mults if m == 1)),
        "a4_max_doublet_splitting": max_doublet_split,
        "a4_min_inter_multiplet_gap": min_inter_cluster_gap,
        "u1_best_coord_plane": list(best_coord_pair),
        "u1_best_coord_plane_residual": best_coord_res,
        "u1_general_so4_min_residual": general_so4_res,
        "u1_optimal_plane_residual": opt_u1_res,
        "Q_eigenvalues": [float(v) for v in q_eigs_opt],
        "Q_spin_j_max_err_coord": q_spec_err_coord,
        "Q_spin_j_max_err_opt": q_spec_err_opt,
        "odd_N_singlet_Q2_expectation": singlet_q2_exp,
    }


# =============================================================================
# 3. Exact Conserved-Charge C = (i - k) + d_s Block-Decomposed O(2) Engine
# =============================================================================

def o2_theta_to_hs(theta, N):
    """
    Map (3N - 1)-parameter O(2) vector theta = (u_{0..N-2}, z_{0..N-1}, w_{0..N-1}) to (h_1..h_4):
      U_up[r, r+1] = u_r,
      h_1 = (U_up + U_up^T)/2,  h_2 = (U_up - U_up^T)/(2i),
      h_3 = diag(z),            h_4 = diag(w).
    Isometry property: sum_{mu=1}^4 ||h_mu||_F^2 = ||u||_2^2 + ||z||_2^2 + ||w||_2^2.
    """
    u = theta[: N - 1]
    z = theta[N - 1 : 2 * N - 1]
    w = theta[2 * N - 1 : 3 * N - 1]
    U_up = np.zeros((N, N), dtype=np.complex128)
    idx = np.arange(N - 1)
    U_up[idx, idx + 1] = u
    h1 = 0.5 * (U_up + U_up.T)
    h2 = -0.5j * (U_up - U_up.T)
    h3 = np.diag(z).astype(np.complex128)
    h4 = np.diag(w).astype(np.complex128)
    return [h1, h2, h3, h4]


class O2BlockDiracEngine:
    """
    Exact conserved-charge block decomposition [D_K, C_op] = 0 for the (3N - 1) O(2) ansatz:
      C = (i - k) + d_s,  where d_s = (-1/2, -1/2, +1/2, +1/2) on C^4 = {|00>, |01>, |10>, |11>}.
    For m in {-N, ..., N - 1}, C = m + 1/2 defines 2N decoupled blocks of D_K.
    Within each block C, chirality gamma_5 = diag(+1, -1, -1, +1) further splits D_{K,C} into
      D_{K,C} = [[0, M_C], [M_C^+, 0]],
    where M_C is square of size (n_0(m) + n_1(m)) <= 2N - 1.
    """

    def __init__(self, N):
        self.N = N
        self.blocks = []
        total_chiral_dim = 0
        for m in range(-N, N):
            d0 = m + 1
            if abs(d0) <= N - 1:
                i0 = np.arange(max(0, d0), min(N, N + d0), dtype=np.int64)
                k0 = i0 - d0
            else:
                i0 = np.empty(0, dtype=np.int64)
                k0 = np.empty(0, dtype=np.int64)

            d1 = m
            if abs(d1) <= N - 1:
                i1 = np.arange(max(0, d1), min(N, N + d1), dtype=np.int64)
                k1 = i1 - d1
            else:
                i1 = np.empty(0, dtype=np.int64)
                k1 = np.empty(0, dtype=np.int64)

            n0 = len(i0)
            n1 = len(i1)
            if n0 + n1 == 0:
                continue
            total_chiral_dim += n0 + n1
            map1 = {(int(i1[b]), int(k1[b])): b for b in range(n1)}
            e1_a, e1_b, e1_u = [], [], []
            e2_a, e2_b, e2_u = [], [], []
            for a in range(n0):
                ia, ka = int(i0[a]), int(k0[a])
                if (ia - 1, ka) in map1:
                    e1_a.append(a)
                    e1_b.append(map1[(ia - 1, ka)])
                    e1_u.append(ia - 1)
                if (ia, ka + 1) in map1:
                    e2_a.append(a)
                    e2_b.append(map1[(ia, ka + 1)])
                    e2_u.append(ka)
            self.blocks.append({
                "C": float(m) + 0.5,
                "n0": n0,
                "n1": n1,
                "i0": i0,
                "k0": k0,
                "i1": i1,
                "k1": k1,
                "e1_a": np.array(e1_a, dtype=np.int64),
                "e1_b": np.array(e1_b, dtype=np.int64),
                "e1_u": np.array(e1_u, dtype=np.int64),
                "e2_a": np.array(e2_a, dtype=np.int64),
                "e2_b": np.array(e2_b, dtype=np.int64),
                "e2_u": np.array(e2_u, dtype=np.int64),
            })
        _check(total_chiral_dim == 2 * N * N, f"O(2) block dimension mismatch: {total_chiral_dim} != {2*N*N}")

    def build_MC(self, blk, u, z, w):
        n0, n1 = blk["n0"], blk["n1"]
        dim = n0 + n1
        MC = np.zeros((dim, dim), dtype=np.complex128)
        if n0 > 0:
            i0, k0 = blk["i0"], blk["k0"]
            idx0 = np.arange(n0)
            MC[idx0, idx0] = -((w[i0] - w[k0]) + 1.0j * (z[i0] - z[k0]))
        if n1 > 0:
            i1, k1 = blk["i1"], blk["k1"]
            idx1 = n0 + np.arange(n1)
            MC[idx1, idx1] = -((w[i1] - w[k1]) - 1.0j * (z[i1] - z[k1]))
        if len(blk["e1_a"]) > 0:
            a = blk["e1_a"]
            b = n0 + blk["e1_b"]
            val = -1.0j * u[blk["e1_u"]]
            MC[b, a] += val
            MC[a, b] += val
        if len(blk["e2_a"]) > 0:
            a = blk["e2_a"]
            b = n0 + blk["e2_b"]
            val = +1.0j * u[blk["e2_u"]]
            MC[b, a] += val
            MC[a, b] += val
        return MC

    def full_dk_spectrum_from_blocks(self, theta):
        """Assemble all 4N^2 signed eigenvalues of D_K directly from the 2N blocks D_{K,C}."""
        N = self.N
        u = theta[: N - 1]
        z = theta[N - 1 : 2 * N - 1]
        w = theta[2 * N - 1 : 3 * N - 1]
        eigs = []
        for blk in self.blocks:
            MC = self.build_MC(blk, u, z, w)
            dim = MC.shape[0]
            Z = np.zeros((dim, dim), dtype=np.complex128)
            DK_C = np.block([[Z, MC], [MC.conj().T, Z]])
            eigs.append(np.linalg.eigvalsh(DK_C))
        return np.sort(np.concatenate(eigs))

    def verify_charge_conjugation_matrix_identity(self, theta):
        """
        Verify the exact signed charge-conjugation matrix identity for every C > 0:
          M_{-C} = - P_C M_{+C}^* P_C^+,
        where P_C = [[0, I_{n_1(C)}], [-I_{n_0(C)}, 0]] in U(n_0(C) + n_1(C))
        exchanges the two sub-sectors while matrix-index transposition (i, k) <-> (k, i)
        maps (i - k = m + 1) <-> (i_tilde' - k_tilde' = -(m + 1)) and
        (i' - k' = m) <-> (i_tilde - k_tilde = -m) with a relative minus sign.
        Because P_C is unitary, H_{+,-C} = M_{-C} M_{-C}^+ = P_C (M_{+C} M_{+C}^+)^* P_C^+,
        proving Spec(H_{+,-C}) == Spec(H_{+,+C}) identically for EVERY real parameter
        vector theta = (u, z, w) in R^{3N - 1}.
        """
        N = self.N
        u = theta[: N - 1]
        z = theta[N - 1 : 2 * N - 1]
        w = theta[2 * N - 1 : 3 * N - 1]
        blk_by_c = {blk["C"]: blk for blk in self.blocks}
        max_err = 0.0
        for c_val, bp in blk_by_c.items():
            if c_val > 0.0:
                bm = blk_by_c[-c_val]
                Mp = self.build_MC(bp, u, z, w)
                Mm = self.build_MC(bm, u, z, w)
                n0, n1 = bp["n0"], bp["n1"]
                _check(bm["n0"] == n1 and bm["n1"] == n0, f"Sector swap size mismatch at C={c_val}")
                PC = np.block([
                    [np.zeros((n1, n0), dtype=np.complex128), np.eye(n1, dtype=np.complex128)],
                    [-np.eye(n0, dtype=np.complex128), np.zeros((n0, n1), dtype=np.complex128)],
                ])
                err = float(np.linalg.norm(Mm - (-PC @ Mp.conj() @ PC.conj().T), "fro"))
                if err > max_err:
                    max_err = err
        return max_err

    def eval_action_grad_eigs(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, use_charge_conjugation=True):
        """
        Evaluate S_pure, exact analytic gradient nabla_theta S_pure, and all 2N^2
        positive-chirality eigenvalues of D_K^2.
        By the exact signed charge-conjugation identity M_{-C} = -P_C M_{+C}^* P_C^+
        (with unitary P_C = [[0, I_{n_1}], [-I_{n_0}, 0]]) for EVERY real
        theta = (u, z, w) in R^{3N-1}, blocks +C and -C have identical H_+ spectra,
        action contributions, and parameter gradients.
        """
        N = self.N
        u = theta[: N - 1]
        z = theta[N - 1 : 2 * N - 1]
        w = theta[2 * N - 1 : 3 * N - 1]
        gu = np.zeros(N - 1, dtype=np.float64)
        gz = np.zeros(N, dtype=np.float64)
        gw = np.zeros(N, dtype=np.float64)
        S_tot = 0.0
        half_eigs = []
        active_blocks = [b for b in self.blocks if b["C"] > 0.0] if use_charge_conjugation else self.blocks
        weight = 2.0 if use_charge_conjugation else 1.0
        for blk in active_blocks:
            MC = self.build_MC(blk, u, z, w)
            Hp = MC @ MC.conj().T
            Hp = 0.5 * (Hp + Hp.conj().T)
            evals, U = np.linalg.eigh(Hp)
            evals = np.maximum(evals, 0.0)
            half_eigs.append(evals)
            F0, F1, _ = spectral_F_jet(evals, alpha=alpha)
            S_tot += weight * float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(evals + d2)))
            g_eig = weight * (F1 / (2.0 * N) - 0.5 * cF / (evals + d2))
            WC = (U * g_eig[None, :]) @ (U.conj().T @ MC)
            n0, n1 = blk["n0"], blk["n1"]
            if n0 > 0:
                i0, k0 = blk["i0"], blk["k0"]
                d0_diag = np.diag(WC)[:n0]
                rw = -2.0 * np.real(d0_diag)
                rz = -2.0 * np.imag(d0_diag)
                np.add.at(gw, i0, rw)
                np.add.at(gw, k0, -rw)
                np.add.at(gz, i0, rz)
                np.add.at(gz, k0, -rz)
            if n1 > 0:
                i1, k1 = blk["i1"], blk["k1"]
                d1_diag = np.diag(WC)[n0:]
                rw = -2.0 * np.real(d1_diag)
                rz = +2.0 * np.imag(d1_diag)
                np.add.at(gw, i1, rw)
                np.add.at(gw, k1, -rw)
                np.add.at(gz, i1, rz)
                np.add.at(gz, k1, -rz)
            if len(blk["e1_a"]) > 0:
                a = blk["e1_a"]
                b = n0 + blk["e1_b"]
                val = -2.0 * (np.imag(WC[b, a]) + np.imag(WC[a, b]))
                np.add.at(gu, blk["e1_u"], val)
            if len(blk["e2_a"]) > 0:
                a = blk["e2_a"]
                b = n0 + blk["e2_b"]
                val = +2.0 * (np.imag(WC[b, a]) + np.imag(WC[a, b]))
                np.add.at(gu, blk["e2_u"], val)
        cat_eigs = np.concatenate(half_eigs)
        if use_charge_conjugation:
            cat_eigs = np.repeat(cat_eigs, 2)
        return float(S_tot), np.concatenate([gu, gz, gw]), cat_eigs

    def action_and_grad(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        S, g, _ = self.eval_action_grad_eigs(theta, alpha=alpha, cF=cF, d2=d2, use_charge_conjugation=True)
        return S, g

    def hessian_o2(self, theta, eps=1e-6):
        """Numerical central-FD Hessian of the exact analytic gradient in (3N - 1) O(2) space."""
        m = len(theta)
        H = np.zeros((m, m), dtype=np.float64)
        for j in range(m):
            d = np.zeros(m, dtype=np.float64)
            d[j] = eps
            _, gp = self.action_and_grad(theta + d)
            _, gm = self.action_and_grad(theta - d)
            H[:, j] = (gp - gm) / (2.0 * eps)
        return 0.5 * (H + H.T)

    def optimize_and_hessian(self, th_init, gtol_lbfgs=1e-11):
        """
        L-BFGS-B + dense pseudoinverse Newton polish + final L-BFGS-B certification,
        followed by an unconditional numerical central-FD Hessian evaluation at res_fin.x.
        """
        res0 = minimize(
            self.action_and_grad,
            th_init,
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-8, "ftol": 1e-14, "maxiter": 2500, "maxfun": 6000, "maxcor": 35},
        )
        x = res0.x.copy()
        _, g = self.action_and_grad(x)
        for _ in range(2):
            if float(np.max(np.abs(g))) < 1e-12:
                break
            H_pol = self.hessian_o2(x, eps=1e-6)
            he_pol, hv_pol = np.linalg.eigh(H_pol)
            nz = np.abs(he_pol) > 1e-6
            dx = -hv_pol[:, nz] @ ((hv_pol[:, nz].T @ g) / he_pol[nz])
            _, g_try = self.action_and_grad(x + dx)
            if float(np.linalg.norm(g_try)) < float(np.linalg.norm(g)):
                x = x + dx
                g = g_try
            else:
                break
        res_fin = minimize(
            self.action_and_grad,
            x,
            method="L-BFGS-B",
            jac=True,
            options={"gtol": gtol_lbfgs, "ftol": 0.0, "maxiter": 100, "maxcor": 30},
        )
        # Unconditionally compute the numerical central-FD Hessian at the final certified point
        H_fin = self.hessian_o2(res_fin.x, eps=1e-6)
        hevals, hevecs = np.linalg.eigh(H_fin)
        return res_fin, H_fin, hevals, hevecs


def o2_center_theta(theta, N):
    """Project O(2) parameter vector onto zero-mean z and w (fixing Tr(h_3) = Tr(h_4) = 0)."""
    u = theta[: N - 1].copy()
    z = theta[N - 1 : 2 * N - 1] - np.mean(theta[N - 1 : 2 * N - 1])
    w = theta[2 * N - 1 : 3 * N - 1] - np.mean(theta[2 * N - 1 : 3 * N - 1])
    return np.concatenate([u, z, w])


def o2_j_z2(theta, N):
    """
    Canonical involutive Z_2 parity operator J_{Z2} on centered O(2) parameters:
      J_{Z2}(u, z_c, w_c) = (+u[::-1], -z_c[::-1], +w_c[::-1]),  J_{Z2}^2 = I.
    """
    tc = o2_center_theta(theta, N)
    u = tc[: N - 1]
    z = tc[N - 1 : 2 * N - 1]
    w = tc[2 * N - 1 : 3 * N - 1]
    return np.concatenate([u[::-1], -z[::-1], w[::-1]])


def o2_rotate_zw(theta, N, phi):
    """SO(2)_{z,w} rotation R_phi(u, z, w) = (u, z cos phi + w sin phi, -z sin phi + w cos phi)."""
    u = theta[: N - 1]
    z = theta[N - 1 : 2 * N - 1]
    w = theta[2 * N - 1 : 3 * N - 1]
    c = float(np.cos(phi))
    s = float(np.sin(phi))
    return np.concatenate([u, c * z + s * w, -s * z + c * w])


def o2_so2_orbit_rel_dist(theta1, theta2, N):
    """
    Exact closed-form SO(2)_{z,w}-invariant relative distance between centered O(2) points:
      d_{SO(2)}(theta1, theta2) = min_{phi in [0, 2pi)} ||c1 - R_phi c2||_2 / ||c1||_2,
    attained at phi_* = atan2(z1 . w2 - w1 . z2, z1 . z2 + w1 . w2).
    """
    c1 = o2_center_theta(theta1, N)
    c2 = o2_center_theta(theta2, N)
    z1, w1 = c1[N - 1 : 2 * N - 1], c1[2 * N - 1 : 3 * N - 1]
    z2, w2 = c2[N - 1 : 2 * N - 1], c2[2 * N - 1 : 3 * N - 1]
    A = float(np.dot(z1, z2) + np.dot(w1, w2))
    B = float(np.dot(z1, w2) - np.dot(w1, z2))
    phi_star = float(np.arctan2(B, A))
    dist = float(np.linalg.norm(c1 - o2_rotate_zw(c2, N, phi_star)) / np.linalg.norm(c1))
    return dist, phi_star


def o2_so2_invariant_z2_residual(theta, N):
    """
    Exact SO(2)_{z,w}-invariant Z_2 symmetry-breaking residual:
      r_J(theta) = min_{phi in [0, 2pi)} ||theta_c - R_phi J_{Z2}(theta_c)||_2 / ||theta_c||_2.
    Because J_{Z2} R_psi = R_{-psi} J_{Z2}, r_J(R_psi theta) == r_J(theta) identically
    along the entire continuous SO(2)_{z,w} symmetry orbit.
    """
    tc = o2_center_theta(theta, N)
    dist, _ = o2_so2_orbit_rel_dist(tc, o2_j_z2(tc, N), N)
    return dist


def o2_symmetry_nullspace_check(H_o2, theta, N):
    """
    Verify the 3 exact continuous symmetry tangent vectors of the (3N - 1) O(2) ansatz:
      t_1 = (0, 1_N, 0) [Tr(h_3) shift],
      t_2 = (0, 0, 1_N) [Tr(h_4) shift],
      t_3 = (0, w_c, -z_c) [SO(2) rotation between h_3 = diag(z) and h_4 = diag(w)].
    Returns (tangent_rank, ||H_o2 Q_sym||_F).
    """
    tc = o2_center_theta(theta, N)
    z_c = tc[N - 1 : 2 * N - 1]
    w_c = tc[2 * N - 1 : 3 * N - 1]
    t1 = np.concatenate([np.zeros(N - 1), np.ones(N), np.zeros(N)])
    t2 = np.concatenate([np.zeros(N - 1), np.zeros(N), np.ones(N)])
    t3 = np.concatenate([np.zeros(N - 1), w_c, -z_c])
    T_mat = np.column_stack([t1, t2, t3])
    U_s, s_s, _ = np.linalg.svd(T_mat, full_matrices=False)
    rank = int(np.sum(s_s > 1e-8 * s_s[0]))
    Q_s = U_s[:, :rank]
    null_res = float(np.linalg.norm(H_o2 @ Q_s, "fro"))
    return rank, null_res


def init_o2_seed(N, z2_symmetric=True, rng_seed=0):
    """Initialize O(2) ansatz near deformed S^2_N (Z_2-symmetric or Z_2-broken)."""
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1.0, -1.0, dtype=np.float64)
    idx = np.arange(N - 1, dtype=np.float64)
    r0 = 0.85 / float(N)
    u = r0 * np.sqrt((idx + 1.0) * (float(N - 1) - idx))
    t = m / max(j, 1.0)
    z = r0 * (m + 0.15 * (5.0 * (t ** 3) - 3.0 * t))
    w = r0 * 0.5 * (3.0 * (t ** 2) - 1.0)
    if not z2_symmetric:
        rg = np.random.default_rng(rng_seed)
        u = u * (1.0 + 0.06 * rg.normal(size=N - 1))
        z = z + r0 * 0.12 * rg.normal(size=N)
        w = w + r0 * 0.12 * rg.normal(size=N)
    z -= np.mean(z)
    w -= np.mean(w)
    return np.concatenate([u, z, w])


def continue_o2_theta(theta_prev, N_prev, N_new):
    """Smooth Z_2-preserving interpolation from N_prev to N_new."""
    u_p = theta_prev[: N_prev - 1]
    z_p = theta_prev[N_prev - 1 : 2 * N_prev - 1]
    w_p = theta_prev[2 * N_prev - 1 : 3 * N_prev - 1]
    xn_p = np.linspace(-1.0, 1.0, N_prev)
    xn_n = np.linspace(-1.0, 1.0, N_new)
    xe_p = np.linspace(-1.0, 1.0, N_prev - 1)
    xe_n = np.linspace(-1.0, 1.0, N_new - 1)
    u_n = np.interp(xe_n, xe_p, u_p)
    # Symmetrize to preserve exact Z_2 parity to roundoff
    u_n = 0.5 * (u_n + u_n[::-1])
    z_n = np.interp(xn_n, xn_p, z_p)
    z_n = 0.5 * (z_n - z_n[::-1])
    w_n = np.interp(xn_n, xn_p, w_p)
    w_n = 0.5 * (w_n + w_n[::-1])
    z_n -= np.mean(z_n)
    w_n -= np.mean(w_n)
    return np.concatenate([u_n, z_n, w_n])


def continue_o2_asymmetric(theta_prev, N_prev, N_new, preserve_pinched_zero=True):
    """Asymmetric O(2) continuation (for continuing pinched ker D_K = 8 solutions across N)."""
    u_p = theta_prev[: N_prev - 1]
    z_p = theta_prev[N_prev - 1 : 2 * N_prev - 1]
    w_p = theta_prev[2 * N_prev - 1 : 3 * N_prev - 1]
    xn_p = np.linspace(-1.0, 1.0, N_prev)
    xn_n = np.linspace(-1.0, 1.0, N_new)
    xe_p = np.linspace(-1.0, 1.0, N_prev - 1)
    xe_n = np.linspace(-1.0, 1.0, N_new - 1)
    u_n = np.interp(xe_n, xe_p, u_p)
    if preserve_pinched_zero and float(np.min(np.abs(u_p))) < 1e-8:
        pinch_x = xe_p[int(np.argmin(np.abs(u_p)))]
        j_close = int(np.argmin(np.abs(xe_n - pinch_x)))
        u_n[j_close] = 0.0
    z_n = np.interp(xn_n, xn_p, z_p)
    w_n = np.interp(xn_n, xn_p, w_p)
    z_n -= np.mean(z_n)
    w_n -= np.mean(w_n)
    return np.concatenate([u_n, z_n, w_n])


def verify_analytic_o2_time_reversal(theta, N):
    """
    Verify Theorem 3.1(a):
      - W_PD = P @ D (P_{i,k} = delta_{i, N-1-k}, D = diag((-1)^i)) satisfies
        W_PD W_PD^* = P D P D = (-1)^{N-1} I_N identically, and on every Z_2-even
        centered O(2) configuration obeys W_PD h_{mu,c}^* W_PD^+ = s_mu h_{mu,c}
        with s = (-1, -1, -1, +1) tied to (h_1, h_2, h_{3,c}, h_{4,c}) (+1 on the w-sector).
      - Real-ladder conjugation K_1 = D o C (K_1^2 = +I_N) satisfies
        D h_{mu,c}^* D^+ = s_{1,mu} h_{mu,c} with s_1 = (-1, +1, +1, +1) identically
        for EVERY real O(2) configuration theta in R^{3N-1}, even when Z_2 parity is broken.
    """
    tc = o2_center_theta(theta, N)
    hs_c = o2_theta_to_hs(tc, N)
    IN = np.eye(N, dtype=np.complex128)
    P = np.eye(N, dtype=np.float64)[::-1]
    D = np.diag([(-1.0) ** i for i in range(N)])
    W_PD = (P @ D).astype(np.complex128)
    D_c = D.astype(np.complex128)
    orth_err = float(np.linalg.norm(W_PD @ W_PD.conj().T - IN, "fro"))
    k2_mat = W_PD @ W_PD.conj()
    k2_tr = float(np.real(np.trace(k2_mat)) / float(N))
    k2_sgn = +1 if k2_tr >= 0.0 else -1
    k2_err = float(np.linalg.norm(k2_mat - float(k2_sgn) * IN, "fro"))
    _check(orth_err == 0.0 and k2_err == 0.0 and k2_sgn == (-1 if N % 2 == 0 else +1),
           f"Analytic W=PD check failed at N={N}: orth={orth_err}, k2_err={k2_err}, sgn={k2_sgn}")
    signs_PD = (-1.0, -1.0, -1.0, +1.0)
    res_PD = max(
        float(np.linalg.norm(W_PD @ hs_c[mu].conj() @ W_PD.conj().T - signs_PD[mu] * hs_c[mu], "fro"))
        for mu in range(4)
    )
    signs_K1 = (-1.0, +1.0, +1.0, +1.0)
    res_K1 = max(
        float(np.linalg.norm(D_c @ hs_c[mu].conj() @ D_c.conj().T - signs_K1[mu] * hs_c[mu], "fro"))
        for mu in range(4)
    )
    _check(res_K1 < 1e-15, f"Real-ladder K_1 = D o C symmetry failed at N={N}: {res_K1}")
    return {
        "W_PD_k2_sign_measured": k2_sgn,
        "W_PD_k2_err": k2_err,
        "W_PD_w_sector_conj_max_residual": res_PD,
        "K1_D_unbroken_conj_max_residual": res_K1,
    }


# =============================================================================
# 4. Closed-Form S^2_N Breathing Theorem, Full Frobenius Hessian, & Euclidean HMC
# =============================================================================

def s2_closed_form_unit_spectrum(N):
    """
    Exact closed-form eigenvalues and multiplicities of D_K^2 / r^2 on fuzzy S^2_N:
      M_N(C) = (+)_{L=0}^{N-1} V_L,  C^4|_{SO(3)} = (1/2) (+) (1/2).
      For each L in {0, ..., N - 1}:
        j_tot = L + 1/2 (L >= 0): eigenvalue L^2,       multiplicity 4 (L + 1),
        j_tot = L - 1/2 (L >= 1): eigenvalue (L + 1)^2, multiplicity 4 L.
    """
    eig_mult = {}
    for L in range(N):
        e1 = float(L * L)
        eig_mult[e1] = eig_mult.get(e1, 0) + 4 * (L + 1)
        if L >= 1:
            e2 = float((L + 1) * (L + 1))
            eig_mult[e2] = eig_mult.get(e2, 0) + 4 * L
    u_vals = np.array(sorted(eig_mult.keys()), dtype=np.float64)
    w_mult = np.array([eig_mult[val] for val in u_vals], dtype=np.float64)
    _check(int(np.sum(w_mult)) == 4 * N * N, f"S^2_{N} multiplicity sum != 4N^2")
    return u_vals, w_mult


_W6J_FACT = [1]
for _fi in range(1, 4010):
    _W6J_FACT.append(_W6J_FACT[-1] * _fi)


def _tri2(a, b, c):
    return (a + b + c) % 2 == 0 and abs(a - b) <= c <= a + b


def _delta_sq(a, b, c):
    return Fraction(
        _W6J_FACT[(a + b - c) // 2] * _W6J_FACT[(a - b + c) // 2] * _W6J_FACT[(b + c - a) // 2],
        _W6J_FACT[(a + b + c) // 2 + 1],
    )


@lru_cache(maxsize=None)
def _wigner6j_2(t1, t2, t3, t4, t5, t6):
    """Exact Racah Wigner-6j symbol {j1 j2 j3; j4 j5 j6} with doubled arguments t_k = 2 j_k."""
    if min(t1, t2, t3, t4, t5, t6) < 0:
        return 0.0
    if not (_tri2(t1, t2, t3) and _tri2(t1, t5, t6) and _tri2(t4, t2, t6) and _tri2(t4, t5, t3)):
        return 0.0
    a1 = (t1 + t2 + t3) // 2
    a2 = (t1 + t5 + t6) // 2
    a3 = (t4 + t2 + t6) // 2
    a4 = (t4 + t5 + t3) // 2
    b1 = (t1 + t2 + t4 + t5) // 2
    b2 = (t2 + t3 + t5 + t6) // 2
    b3 = (t3 + t1 + t6 + t4) // 2
    s = Fraction(0)
    for t in range(max(a1, a2, a3, a4), min(b1, b2, b3) + 1):
        den = (
            _W6J_FACT[t - a1]
            * _W6J_FACT[t - a2]
            * _W6J_FACT[t - a3]
            * _W6J_FACT[t - a4]
            * _W6J_FACT[b1 - t]
            * _W6J_FACT[b2 - t]
            * _W6J_FACT[b3 - t]
        )
        term = Fraction(_W6J_FACT[t + 1], den)
        s = s + term if t % 2 == 0 else s - term
    if s == 0:
        return 0.0
    pref = _delta_sq(t1, t2, t3) * _delta_sq(t1, t5, t6) * _delta_sq(t4, t2, t6) * _delta_sq(t4, t5, t3)
    val = math.sqrt(float(s * s * pref))
    return val if s > 0 else -val


def s2_wigner6j_transverse_h4(N, L, r, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Paper XXIII Theorem 4.1 exact O(N) Wigner-6j Daleckii-Krein transverse H_4 curvature
    of the (2L + 1)-plet on S^2_N at radius r (L = 1 is an exact SO(4)/SO(3) Goldstone zero
    mode; L = 2 is the softest transverse quadrupole mode determining 4N^2 local stability).
    """
    tot = 0.0
    for l_orb in range(N):
        j_l = (1,) if l_orb == 0 else (2 * l_orb - 1, 2 * l_orb + 1)
        for lp in range(max(0, l_orb - L), min(N - 1, l_orb + L) + 1):
            if (L + l_orb + lp) % 2 == 0:
                continue
            v_orb = _wigner6j_2(N - 1, 2 * lp, N - 1, 2 * l_orb, N - 1, 2 * L)
            A_orb = 4.0 * (2 * l_orb + 1) * (2 * lp + 1) * v_orb * v_orb
            if A_orb == 0.0:
                continue
            j_lp = (1,) if lp == 0 else (2 * lp - 1, 2 * lp + 1)
            for j2 in j_l:
                d_l = l_orb if j2 == 2 * l_orb + 1 else -(l_orb + 1)
                for jp2 in j_lp:
                    v_so = _wigner6j_2(2 * lp, jp2, 1, j2, 2 * l_orb, 2 * L)
                    so = (j2 + 1) * (jp2 + 1) * v_so * v_so
                    if so == 0.0:
                        continue
                    d_lp = lp if jp2 == 2 * lp + 1 else -(lp + 1)
                    x_ev = r * float(d_l)
                    y_ev = -r * float(d_lp)
                    if d_l + d_lp == 0:
                        u_ev = x_ev * x_ev
                        _, F1_u, F2_u = spectral_F_jet(u_ev, alpha=alpha)
                        fp_u = float(F1_u) / (4.0 * N) - 0.25 * cF / (u_ev + d2)
                        fpp_u = float(F2_u) / (4.0 * N) + 0.25 * cF / ((u_ev + d2) ** 2)
                        g_div = 2.0 * fp_u + 4.0 * u_ev * fpp_u
                    else:
                        ux = x_ev * x_ev
                        uy = y_ev * y_ev
                        _, F1_x, _ = spectral_F_jet(ux, alpha=alpha)
                        _, F1_y, _ = spectral_F_jet(uy, alpha=alpha)
                        gx = 2.0 * x_ev * (float(F1_x) / (4.0 * N) - 0.25 * cF / (ux + d2))
                        gy = 2.0 * y_ev * (float(F1_y) / (4.0 * N) - 0.25 * cF / (uy + d2))
                        g_div = (gx - gy) / (x_ev - y_ev)
                    tot += 2.0 * so * A_orb * g_div
    return float(tot)


def evaluate_s2_closed_form_xi(N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, *, radial_only=False):
    """Solve exact stationary radius r_*, evaluate Xi_breath < Xi_CS < 1, and verify transverse L=2 stability."""
    u_vals, w_mult = s2_closed_form_unit_spectrum(N)

    def radial_stationarity(r):
        x = (r * r) * u_vals
        _, F1, _ = spectral_F_jet(x, alpha=alpha)
        return float(np.sum(w_mult * x * F1) / (4.0 * N) - 0.25 * cF * np.sum(w_mult * x / (x + d2)))

    r_lo = 0.05 / float(N)
    r_hi = 2.0 * float(np.sqrt(np.log(float(N)) + 1.0)) / float(N)
    f_lo = radial_stationarity(r_lo)
    f_hi = radial_stationarity(r_hi)
    _check(f_lo < 0.0 and f_hi > 0.0, f"Safe bracket ({r_lo}, {r_hi}) failed on S^2_{N}: ({f_lo}, {f_hi})")
    r_star = float(brentq(radial_stationarity, r_lo, r_hi, xtol=1e-15, rtol=1e-15))

    x = (r_star * r_star) * u_vals
    F0, F1, F2 = spectral_F_jet(x, alpha=alpha)
    S_star = float(np.sum(w_mult * F0) / (4.0 * N) - 0.25 * cF * np.sum(w_mult * np.log(x + d2)))
    sum_F2 = float(np.sum(w_mult * F2))
    sum_x_F2 = float(np.sum(w_mult * x * F2))
    sum_x2_F2 = float(np.sum(w_mult * (x ** 2) * F2))
    ferm_curv = float(N * cF * np.sum(w_mult * (x ** 2) / ((x + d2) ** 2)))

    xi_breath = (sum_x_F2 ** 2) / (sum_F2 * (sum_x2_F2 + ferm_curv))
    xi_cs = (sum_x_F2 ** 2) / (sum_F2 * sum_x2_F2)
    if radial_only:
        _check(0 < xi_breath < xi_cs < 1, f"Radial bound failed at N={N}, cF={cF}")
        return float(xi_breath)
    curv_L1 = s2_wigner6j_transverse_h4(N, 1, r_star, alpha=alpha, cF=cF, d2=d2)
    curv_L2 = s2_wigner6j_transverse_h4(N, 2, r_star, alpha=alpha, cF=cF, d2=d2)
    _check(abs(curv_L1) < 1e-10, f"Wigner-6j L=1 Goldstone zero-mode check failed on S^2_{N}: {curv_L1}")
    locally_stable = bool(curv_L2 > 0.0)
    return {
        "N": N,
        "r_star": r_star,
        "r_star_times_N": float(r_star * N),
        "S_pure": S_star,
        "transverse_H4_L1_goldstone_residual": curv_L1,
        "transverse_H4_L2_curvature": curv_L2,
        "locally_stable_4N2_minimum": locally_stable,
        "background_stability_role": (
            "locally_stable_4N2_minimum_exact_1loop_susceptibility"
            if locally_stable
            else "tachyonic_L_ge_2_saddle_formal_radial_rayleigh_quotient"
        ),
        "Xi_breath": float(xi_breath),
        "Xi_CS": float(xi_cs),
        "gap_to_CS": float(xi_cs - xi_breath),
        "gap_CS_to_1": float(1.0 - xi_cs),
    }


def symmetry_orbit_rank(hs, N):
    """Exact rank of the continuous symmetry tangent space (4 traces + su(N) + so(4)) in R^{4N^2}."""
    IN = np.eye(N, dtype=np.complex128)
    vecs = []
    # 4 trace shifts
    for mu in range(4):
        d_hs = [np.zeros((N, N), dtype=np.complex128) for _ in range(4)]
        d_hs[mu] = IN
        vecs.append(pack_hermitian_4(d_hs, N))
    # N^2 - 1 su(N) gauge generators
    for T in build_traceless_hermitian_basis(N):
        d_hs = [1.0j * (T @ hs[mu] - hs[mu] @ T) for mu in range(4)]
        vecs.append(pack_hermitian_4(d_hs, N))
    # 6 so(4) rotations
    for p in range(4):
        for q in range(p + 1, 4):
            d_hs = [np.zeros((N, N), dtype=np.complex128) for _ in range(4)]
            d_hs[p] = hs[q].copy()
            d_hs[q] = -hs[p].copy()
            vecs.append(pack_hermitian_4(d_hs, N))
    T_mat = np.column_stack(vecs)
    svals = np.linalg.svd(T_mat, compute_uv=False)
    rank = int(np.sum(svals > 1e-8 * svals[0]))
    Q_sym, _ = np.linalg.qr(T_mat, mode="reduced")
    # Extract exact orthonormal basis of range(T_mat) via SVD
    U_sym, s_sym, _ = np.linalg.svd(T_mat, full_matrices=False)
    U_sym = U_sym[:, s_sym > 1e-8 * s_sym[0]]
    return rank, U_sym


def compute_full_frobenius_hessian_xi(x_star, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, use_4pt=False):
    """
    Compute numerical central-FD 4N^2 x 4N^2 Frobenius Hessian H_F(x_*) of the exact
    analytic gradient nabla_F S_pure, verify exact symmetry zero-mode count &
    zero-mode gradient leak < 1e-8, and evaluate
      Xi_full = (nabla_F O_1)^T H_F^+ (nabla_F O_1) / O_2
    together with Xi_breath and naive B+F contrast Xi_{B+F}.
    """
    S0, gS0, evals_half, O1, O2, grad_O1, O2_F, grad_O1_BF = eval_2N2_chiral(
        x_star, N, alpha=alpha, cF=cF, d2=d2, need_obs_grads=True
    )
    _check(float(np.max(np.abs(gS0))) < 1e-9, f"Stationarity required for Hessian: |g|={np.max(np.abs(gS0))}")

    dim = len(x_star)
    H = np.zeros((dim, dim), dtype=np.float64)
    if use_4pt:
        eps = 1e-5
        for j in range(dim):
            dx = np.zeros(dim, dtype=np.float64)
            dx[j] = eps
            _, gp1 = action_and_grad_2N2(x_star + dx, N, alpha, cF, d2)
            _, gm1 = action_and_grad_2N2(x_star - dx, N, alpha, cF, d2)
            _, gp2 = action_and_grad_2N2(x_star + 2.0 * dx, N, alpha, cF, d2)
            _, gm2 = action_and_grad_2N2(x_star - 2.0 * dx, N, alpha, cF, d2)
            H[:, j] = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps)
    else:
        eps = 1e-6
        for j in range(dim):
            dx = np.zeros(dim, dtype=np.float64)
            dx[j] = eps
            _, gp1 = action_and_grad_2N2(x_star + dx, N, alpha, cF, d2)
            _, gm1 = action_and_grad_2N2(x_star - dx, N, alpha, cF, d2)
            H[:, j] = (gp1 - gm1) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    hevals, hevecs = np.linalg.eigh(H)

    hs = unpack_hermitian_4(x_star, N)
    sym_rank, U_sym = symmetry_orbit_rank(hs, N)

    tol_zero = 1e-6
    zero_mask = np.abs(hevals) < tol_zero
    pos_mask = hevals >= tol_zero
    neg_mask = hevals <= -tol_zero
    n_zero = int(np.sum(zero_mask))
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))
    _check(n_neg == 0, f"Expected positive physical Hessian on N={N}, got n_neg={n_neg}")
    _check(n_zero == sym_rank, f"Hessian zero modes ({n_zero}) != symmetry orbit rank ({sym_rank}) at N={N}, d2={d2}")

    V_zero = hevecs[:, zero_mask]
    zero_leak_hess = float(np.linalg.norm(V_zero.T @ grad_O1) / np.linalg.norm(grad_O1))
    zero_leak_sym = float(np.linalg.norm(U_sym.T @ grad_O1) / np.linalg.norm(grad_O1))
    zero_leak = max(zero_leak_hess, zero_leak_sym)

    V_pos = hevecs[:, pos_mask]
    lam_pos = hevals[pos_mask]
    proj_O1 = V_pos.T @ grad_O1
    xi_full = float(np.sum((proj_O1 ** 2) / lam_pos) / O2)

    obs = compute_crystal_observables(hs, evals_half, N, alpha=alpha, cF=cF, d2=d2)
    xi_breath = obs["Xi_breath"]
    xi_cs = obs["Xi_CS"]

    # Naive B+F comparison showing 1/d2^2 zero-mode pole
    ker_dk = obs["ker_DK"]
    o2_f_zero_pole = float(0.25 * cF * ker_dk / (d2 ** 2))
    o2_bf = O2 + O2_F
    proj_O1_BF = V_pos.T @ grad_O1_BF
    xi_bf_full = float(np.sum((proj_O1_BF ** 2) / lam_pos) / o2_bf)

    return {
        "N": N,
        "d2": d2,
        "S_pure": S0,
        "dim_4N2": dim,
        "symmetry_orbit_rank": sym_rank,
        "n_zero_modes": n_zero,
        "n_positive_physical_modes": n_pos,
        "n_negative_modes": n_neg,
        "max_abs_zero_eig": float(np.max(np.abs(hevals[zero_mask]))),
        "min_positive_eig": float(np.min(lam_pos)),
        "zero_mode_leak": zero_leak,
        "O1_bosonic": O1,
        "O2_bosonic": O2,
        "O2_fermionic": O2_F,
        "O2_fermionic_zero_mode_pole": o2_f_zero_pole,
        "Xi_breath": xi_breath,
        "Xi_full": xi_full,
        "Xi_CS": xi_cs,
        "abs_diff_breath_vs_full": abs(xi_full - xi_breath),
        "breathing_saturation_ratio": xi_breath / xi_full,
        "Xi_BF_naive_full": xi_bf_full,
    }


class FastTracelessHMCEngine:
    """
    Orthonormal Frobenius basis of traceless Hermitian matrices su(N)^4
    (dim = 4*(N^2 - 1)) with precomputed BLAS DGEMV map x -> M(x) and W -> nabla_x S.
    Because ad(h_mu + c_mu I_N) = ad(h_mu), S_pure, O_1, and O_2 factorize
    identically from the 4 decoupled flat trace coordinates.
    """

    def __init__(self, N):
        self.N = N
        self.single_basis = build_traceless_hermitian_basis(N)
        n_single = len(self.single_basis)
        self.dim = 4 * n_single
        self.m_dim = 2 * N * N

        IN = np.eye(N, dtype=np.complex128)
        ads = [np.kron(T, IN) - np.kron(IN, T.T) for T in self.single_basis]
        M_complex = np.zeros((self.dim, self.m_dim, self.m_dim), dtype=np.complex128)
        idx = 0
        for mu in range(4):
            B = B_CHIRAL[mu]
            for ad_T in ads:
                M_complex[idx] = np.kron(B, ad_T)
                idx += 1
        self.M_flat_ri = np.ascontiguousarray(M_complex.reshape(self.dim, -1).view(np.float64))

    def hs_to_x(self, hs):
        N = self.N
        IN = np.eye(N, dtype=np.complex128)
        coords = []
        for mu in range(4):
            Hc = 0.5 * (hs[mu] + hs[mu].conj().T) - (np.trace(hs[mu]) / float(N)) * IN
            for T in self.single_basis:
                coords.append(float(np.real(np.sum(Hc * T.T))))
        return np.array(coords, dtype=np.float64)

    def x_to_hs(self, x):
        N = self.N
        n_s = N * N - 1
        hs = []
        for mu in range(4):
            sub = x[mu * n_s : (mu + 1) * n_s]
            H = sum(sub[k] * self.single_basis[k] for k in range(n_s))
            hs.append(0.5 * (H + H.conj().T))
        return hs

    def eval_S_grad_obs(self, x, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        m_dim = self.m_dim
        M = (x @ self.M_flat_ri).view(np.complex128).reshape(m_dim, m_dim)
        Hp = M @ M.conj().T
        Hp = 0.5 * (Hp + Hp.conj().T)
        evals, U = np.linalg.eigh(Hp)
        evals = np.maximum(evals, 0.0)
        F0, F1, F2 = spectral_F_jet(evals, alpha=alpha)
        N = self.N
        S = float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(evals + d2)))
        O1 = float(np.sum(F1) / (2.0 * N))
        O2 = float(np.sum(F2) / (2.0 * N))
        g_eig = F1 / (2.0 * N) - 0.5 * cF / (evals + d2)
        W = (U * g_eig[None, :]) @ (U.conj().T @ M)
        W_ri = np.ascontiguousarray(W.reshape(-1)).view(np.float64)
        grad_S = 2.0 * (self.M_flat_ri @ W_ri)
        return S, grad_S, O1, O2

    def traceless_hessian_spectrum(self, x_star, eps=1e-6):
        """Numerical central-FD Hessian in orthonormal traceless (i*su(N))^4 coordinates."""
        d = self.dim
        H = np.zeros((d, d), dtype=np.float64)
        for j in range(d):
            dx = np.zeros(d, dtype=np.float64)
            dx[j] = eps
            _, gp, _, _ = self.eval_S_grad_obs(x_star + dx)
            _, gm, _, _ = self.eval_S_grad_obs(x_star - dx)
            H[:, j] = (gp - gm) / (2.0 * eps)
        H = 0.5 * (H + H.T)
        return np.linalg.eigh(H)

    def gram_ratio_lam4_over_lam1(self, x):
        """Exact O(N^2) gauge- and SO(4)-invariant 4-axis Gram ratio lambda_4 / lambda_1."""
        X4 = x.reshape(4, self.N * self.N - 1)
        ge = np.linalg.eigvalsh(X4 @ X4.T)
        return float(max(ge[0], 0.0) / max(ge[3], 1e-30))


def sokal_tau_int(series, c_window=5.0):
    """Madras-Sokal automatic-windowing integrated autocorrelation time estimator."""
    y = np.asarray(series, dtype=np.float64)
    n = len(y)
    yc = y - np.mean(y)
    var = float(np.dot(yc, yc) / float(n))
    _check(var > 0.0, "Zero variance series in sokal_tau_int")
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(yc, n=n_fft)
    acf = np.fft.irfft(f * np.conj(f), n=n_fft)[:n] / (float(n) * var)
    tau_raw = 0.5
    w_used = 0
    for t in range(1, n // 2):
        tau_raw += float(acf[t])
        w_used = t
        if float(t) >= c_window * max(tau_raw, 0.5):
            break
    return float(tau_raw), float(max(tau_raw, 0.5)), float(acf[1]), int(w_used)


def block_jackknife_xi(o1_arr, o2_arr, beta, n_blocks=30):
    """Delete-one-block jackknife estimator and MCSE for Xi_HMC = beta * Var(O_1) / <O_2>."""
    n = len(o1_arr)
    b_len = n // n_blocks
    _check(b_len >= 20, f"Block length too small: {b_len}")
    n_use = b_len * n_blocks
    o1 = o1_arr[:n_use]
    o2 = o2_arr[:n_use]

    def _ratio(a1, a2):
        return float(beta * np.var(a1, ddof=1) / np.mean(a2))

    xi_est = _ratio(o1, o2)
    jk = np.empty(n_blocks, dtype=np.float64)
    idx_all = np.arange(n_use)
    for b in range(n_blocks):
        mask = (idx_all < b * b_len) | (idx_all >= (b + 1) * b_len)
        jk[b] = _ratio(o1[mask], o2[mask])
    jk_mean = float(np.mean(jk))
    mcse = float(np.sqrt(((n_blocks - 1.0) / float(n_blocks)) * np.sum((jk - jk_mean) ** 2)))
    return xi_est, mcse, int(b_len)


def block_mean_and_se(arr, n_blocks=30):
    n = len(arr)
    b_len = n // n_blocks
    blocks = arr[: b_len * n_blocks].reshape(n_blocks, b_len)
    b_means = np.mean(blocks, axis=1)
    mean = float(np.mean(b_means))
    se = float(np.std(b_means, ddof=1) / np.sqrt(float(n_blocks)))
    return mean, se


def run_adapted_euclidean_hmc(
    engine,
    x_star,
    ev_traceless,
    V_traceless,
    beta,
    seed,
    start_mode,
    xi_1loop_ref,
    n_adapt,
    n_therm_frozen,
    n_prod,
    n_steps_mid,
    eps_init,
    target_acc=0.88,
    n_blocks=20,
):
    """
    Genuine adapted Euclidean HMC for exp(-beta * S_pure(x)) with slow-mode diagnostics:
      - Cold start (x_0 = x_*) OR overdispersed hot start along physical Hessian modes;
      - Phase A (n_adapt trajectories): burn-in Robbins-Monro adaptation of eps;
      - Phase B (n_therm_frozen trajectories): post-adaptation thermalization with
        STRICTLY FROZEN eps before any samples are recorded;
      - Phase C (n_prod trajectories): production sampling with STRICTLY FROZEN eps,
        Mackenzie trajectory-length jitter L_t in [L_mid - 4, L_mid + 4] chosen so
        omega_min * t_mid = sqrt(beta * lambda_min) * L_mid * eps_frozen >= 0.90 rad
        (and jittered minimum omega_min * t_min >= 0.85 rad),
        exact unclipped log-Metropolis test log(u) < -dH, unclipped Creutz <exp(-dH)>,
        and Madras-Sokal tau_int on O_1, O_2, S_pure, fixed-frame softest-eigenvector
        projection q_soft = v_min^T (x - x_*), and gauge/SO(4)-invariant Gram ratio
        lambda_4/lambda_1 (with block size >= 9 * tau_slow across all 5 series).
    """
    rng = np.random.default_rng(seed)
    pos_mask = ev_traceless > 1e-5
    lam_pos = ev_traceless[pos_mask]
    V_pos = V_traceless[:, pos_mask]
    lam_min = float(lam_pos[0])
    v_soft = V_pos[:, 0]
    omega_min = float(np.sqrt(beta * lam_min))

    if start_mode == "cold":
        x = x_star.copy()
    elif start_mode == "hot":
        sigmas_hot = np.minimum(np.sqrt(2.0 / (beta * lam_pos)), 0.25)
        z_hot = rng.normal(0.0, 1.0, size=len(lam_pos))
        x = x_star + V_pos @ (sigmas_hot * z_hot)
    else:
        raise RuntimeError(f"Unknown HMC start_mode: {start_mode}")

    S_star_val = engine.eval_S_grad_obs(x_star)[0]
    S_cur, g_cur, o1_cur, o2_cur = engine.eval_S_grad_obs(x)
    init_beta_dS = float(beta * (S_cur - S_star_val))
    eps = float(eps_init)
    l_low = max(4, n_steps_mid - 4)
    l_high_excl = n_steps_mid + 5

    # Phase A: Burn-in step-size adaptation
    for t in range(1, n_adapt + 1):
        p0 = rng.normal(0.0, 1.0, size=engine.dim)
        L_t = int(rng.integers(l_low, l_high_excl))
        x_p = x.copy()
        p_p = p0 - 0.5 * eps * beta * g_cur
        for step in range(L_t):
            x_p = x_p + eps * p_p
            S_p, g_p, o1_p, o2_p = engine.eval_S_grad_obs(x_p)
            if step < L_t - 1:
                p_p = p_p - eps * beta * g_p
            else:
                p_p = p_p - 0.5 * eps * beta * g_p
        dH = beta * (S_p - S_cur) + 0.5 * (float(np.dot(p_p, p_p)) - float(np.dot(p0, p0)))
        if float(np.log(rng.uniform())) < -dH:
            x, S_cur, g_cur, o1_cur, o2_cur = x_p, S_p, g_p, o1_p, o2_p
        eta = 0.15 / (1.0 + 0.02 * float(t))
        alpha_stat = 1.0 if dH <= 0.0 else float(np.exp(max(-dH, -500.0)))
        eps = float(np.clip(eps * np.exp(eta * (alpha_stat - target_acc)), 1e-4, 0.25))

    # Freeze step size strictly prior to Phase B thermalization and Phase C production
    eps_frozen = float(eps)
    omega_min_t_mid = float(omega_min * n_steps_mid * eps_frozen)
    omega_min_t_min = float(omega_min * l_low * eps_frozen)

    # Phase B: Post-adaptation thermalization with frozen eps
    for _ in range(n_therm_frozen):
        p0 = rng.normal(0.0, 1.0, size=engine.dim)
        L_t = int(rng.integers(l_low, l_high_excl))
        x_p = x.copy()
        p_p = p0 - 0.5 * eps_frozen * beta * g_cur
        for step in range(L_t):
            x_p = x_p + eps_frozen * p_p
            S_p, g_p, o1_p, o2_p = engine.eval_S_grad_obs(x_p)
            if step < L_t - 1:
                p_p = p_p - eps_frozen * beta * g_p
            else:
                p_p = p_p - 0.5 * eps_frozen * beta * g_p
        dH = beta * (S_p - S_cur) + 0.5 * (float(np.dot(p_p, p_p)) - float(np.dot(p0, p0)))
        if float(np.log(rng.uniform())) < -dH:
            x, S_cur, g_cur, o1_cur, o2_cur = x_p, S_p, g_p, o1_p, o2_p

    # Phase C: Production with frozen eps and unclipped log-Metropolis + Creutz
    o1_samples = np.empty(n_prod, dtype=np.float64)
    o2_samples = np.empty(n_prod, dtype=np.float64)
    s_samples = np.empty(n_prod, dtype=np.float64)
    qsoft_samples = np.empty(n_prod, dtype=np.float64)
    gram_ratio_samples = np.empty(n_prod, dtype=np.float64)
    exp_neg_dh = np.empty(n_prod, dtype=np.float64)
    dh_samples = np.empty(n_prod, dtype=np.float64)
    n_accept = 0

    for t in range(n_prod):
        p0 = rng.normal(0.0, 1.0, size=engine.dim)
        L_t = int(rng.integers(l_low, l_high_excl))
        x_p = x.copy()
        p_p = p0 - 0.5 * eps_frozen * beta * g_cur
        for step in range(L_t):
            x_p = x_p + eps_frozen * p_p
            S_p, g_p, o1_p, o2_p = engine.eval_S_grad_obs(x_p)
            if step < L_t - 1:
                p_p = p_p - eps_frozen * beta * g_p
            else:
                p_p = p_p - 0.5 * eps_frozen * beta * g_p
        dH = beta * (S_p - S_cur) + 0.5 * (float(np.dot(p_p, p_p)) - float(np.dot(p0, p0)))
        dh_samples[t] = dH
        exp_neg_dh[t] = float(np.exp(-dH))
        if float(np.log(rng.uniform())) < -dH:
            x, S_cur, g_cur, o1_cur, o2_cur = x_p, S_p, g_p, o1_p, o2_p
            n_accept += 1
        o1_samples[t] = o1_cur
        o2_samples[t] = o2_cur
        s_samples[t] = S_cur
        qsoft_samples[t] = float(np.dot(v_soft, x - x_star))
        gram_ratio_samples[t] = engine.gram_ratio_lam4_over_lam1(x)

    _check(np.all(np.isfinite(exp_neg_dh)), "Non-finite exp(-dH) encountered in HMC")
    acc_rate = float(n_accept) / float(n_prod)
    tau_raw, tau_eff, acf1, sokal_w = sokal_tau_int(o1_samples, c_window=5.0)
    _, tau_o2_eff, _, _ = sokal_tau_int(o2_samples, c_window=5.0)
    _, tau_s_eff, _, _ = sokal_tau_int(s_samples, c_window=5.0)
    _, tau_qsoft_eff, _, sokal_w_qsoft = sokal_tau_int(qsoft_samples, c_window=5.0)
    _, tau_grat_eff, _, sokal_w_grat = sokal_tau_int(gram_ratio_samples, c_window=5.0)
    tau_slow_max = max(tau_eff, tau_o2_eff, tau_s_eff, tau_qsoft_eff, tau_grat_eff)
    n_eff = float(n_prod) / (2.0 * tau_eff)
    n_eff_slow = float(n_prod) / (2.0 * tau_slow_max)
    xi_hmc, xi_mcse, blk_len = block_jackknife_xi(o1_samples, o2_samples, beta, n_blocks=n_blocks)
    s_mean, s_se = block_mean_and_se(s_samples, n_blocks=n_blocks)
    creutz_mean, creutz_se = block_mean_and_se(exp_neg_dh, n_blocks=n_blocks)
    creutz_z = abs(creutz_mean - 1.0) / max(creutz_se, 1e-15)
    diff_1loop_z = abs(xi_hmc - xi_1loop_ref) / max(xi_mcse, 1e-15)

    return {
        "record": {
            "N": engine.N,
            "dim_traceless": engine.dim,
            "beta": float(beta),
            "seed": int(seed),
            "start_mode": start_mode,
            "initial_beta_delta_S": init_beta_dS,
            "lambda_min_phys": lam_min,
            "omega_min": omega_min,
            "n_adapt": int(n_adapt),
            "n_therm_frozen": int(n_therm_frozen),
            "n_prod": int(n_prod),
            "n_steps_range": [int(l_low), int(l_high_excl - 1)],
            "eps_frozen": eps_frozen,
            "omega_min_times_traj_time_mid": omega_min_t_mid,
            "omega_min_times_traj_time_min": omega_min_t_min,
            "acceptance_rate": acc_rate,
            "mean_dH": float(np.mean(dh_samples)),
            "creutz_exp_neg_dH_mean": creutz_mean,
            "creutz_exp_neg_dH_se": creutz_se,
            "creutz_z_score": creutz_z,
            "tau_int_O1_raw": tau_raw,
            "tau_int_O1_effective": tau_eff,
            "tau_int_O2_effective": tau_o2_eff,
            "tau_int_S_pure_effective": tau_s_eff,
            "tau_int_soft_eigvec_proj_effective": tau_qsoft_eff,
            "tau_int_gram_ratio_lam4_lam1_effective": tau_grat_eff,
            "tau_int_slowest_monitored_effective": tau_slow_max,
            "lag1_autocorr_O1": acf1,
            "sokal_window_O1": sokal_w,
            "sokal_window_soft_eigvec": sokal_w_qsoft,
            "sokal_window_gram_ratio": sokal_w_grat,
            "effective_sample_size_O1": n_eff,
            "effective_sample_size_slowest": n_eff_slow,
            "n_jackknife_blocks": int(n_blocks),
            "jackknife_block_length": blk_len,
            "block_length_over_two_tau_slow": float(blk_len) / (2.0 * tau_slow_max),
            "S_pure_mean": s_mean,
            "S_pure_se": s_se,
            "O1_mean": float(np.mean(o1_samples)),
            "O1_var": float(np.var(o1_samples, ddof=1)),
            "O2_mean": float(np.mean(o2_samples)),
            "gram_ratio_lam4_over_lam1_mean": float(np.mean(gram_ratio_samples)),
            "Xi_1loop_ref": float(xi_1loop_ref),
            "Xi_HMC": xi_hmc,
            "Xi_HMC_MCSE": xi_mcse,
            "z_diff_vs_1loop": diff_1loop_z,
            "in_ew_stability_window_0p349_0p72": bool(0.349 <= xi_hmc <= 0.72),
        },
        "o1_samples": o1_samples,
        "o2_samples": o2_samples,
    }


# =============================================================================
# 5. Main Execution Pipeline
# =============================================================================

def main():
    t_wall_start = time.perf_counter()

    print("=" * 78)
    print("Paper XXIV -- Z_2/O(2) Crystal Reduction, Continuum Continuation & Higgs Xi")
    print("=" * 78)

    # 0. Foundational self-tests (Clifford algebra + fmt_up + C^2 overflow guard)
    verify_clifford_identities()
    verify_fmt_up_unit_test()
    verify_c2_guard_unit_test()
    _check(OVERFLOW_GUARD_ACTIVATIONS == 0, "Unexpected overflow activation after unit test")

    # Cross-check 2N^2 chirality block vs full 4N^2 Dirac operator and 4-point FD at N = 5
    rng_chk = np.random.default_rng(20262401)
    x_chk = rng_chk.normal(0.0, 0.12, size=4 * 25)
    S_2n2, g_2n2, ev_half_chk = eval_2N2_chiral(x_chk, 5)
    S_4n2, g_4n2, ev_4n2_chk = action_and_grad_4N2_ref(x_chk, 5)
    g_fd_4n2 = fd4_gradient(lambda z_vec: action_and_grad_2N2(z_vec, 5)[0], x_chk, eps=1e-5)

    err_S_2n2_4n2 = abs(S_2n2 - S_4n2)
    err_spec_2n2_4n2 = float(np.max(np.abs(np.sort(np.repeat(ev_half_chk, 2)) - ev_4n2_chk)))
    err_g_2n2_4n2 = float(np.max(np.abs(g_2n2 - g_4n2)))
    err_g_2n2_fd = float(np.max(np.abs(g_2n2 - g_fd_4n2)))

    _check(err_S_2n2_4n2 < 1e-12, f"|S_2N2 - S_4N2| too large: {err_S_2n2_4n2}")
    _check(err_spec_2n2_4n2 < 1e-12, f"2N^2 vs 4N^2 spectrum mismatch: {err_spec_2n2_4n2}")
    _check(err_g_2n2_4n2 < 1e-12, f"2N^2 vs 4N^2 gradient mismatch: {err_g_2n2_4n2}")
    _check(err_g_2n2_fd < 1e-8, f"2N^2 vs FD gradient mismatch: {err_g_2n2_fd}")

    print(
        f"[Check 0] 2N^2 vs 4N^2 chirality reduction (N=5): "
        f"|dS| <= {fmt_up(err_S_2n2_4n2)}, |dSpec| <= {fmt_up(err_spec_2n2_4n2)}, "
        f"|dg_4N2| <= {fmt_up(err_g_2n2_4n2)}, |dg_FD| <= {fmt_up(err_g_2n2_fd)}"
    )

    # -------------------------------------------------------------------------
    # Section 1(a): Proposition 3.2 -- Disclosed Multi-Seed 4N^2 Crystal Census,
    #               Measured Anti-Unitary K^2 = (-1)^{N-1}, and U(1) Onset
    # -------------------------------------------------------------------------
    print("\n--- Section 1(a): Disclosed 5-Seed 4N^2 Crystal Census, Z_2 Parity & U(1) ---")
    census_seeds = [1, 5, 11, 17, 23]
    canonical_ker4_seeds = {5: 11, 6: 11, 7: 11, 8: 11, 9: 17, 10: 11, 12: 17}
    expected_ker4_seed_counts = {5: 5, 6: 5, 7: 5, 8: 4, 9: 4, 10: 4, 12: 3}
    full_crystals = {}
    thm31a_records = []
    multi_seed_census_by_N = {}

    for N, sd_canon in canonical_ker4_seeds.items():
        _check(sd_canon in census_seeds, f"Canonical seed {sd_canon} must belong to disclosed census_seeds")
        IN = np.eye(N, dtype=np.complex128)
        seed_rows = []
        ker4_energies = []
        ker4_grams = []
        canon_tuple = None

        for sd_c in census_seeds:
            rg = np.random.default_rng(sd_c)
            hs_init_c = []
            for _ in range(4):
                A = rg.normal(size=(N, N)) + 1.0j * rg.normal(size=(N, N))
                H = 0.5 * (A + A.conj().T) - (np.trace(A + A.conj().T) / (2.0 * float(N))) * IN
                H *= 0.5 / float(np.linalg.norm(H, "fro"))
                hs_init_c.append(H)
            x_init_c = pack_hermitian_4(hs_init_c, N)
            res_c = cg_newton_lbfgsb_optimize(
                action_and_grad_2N2, x_init_c, args=(N,), gtol_lbfgs=1e-10, polish_gtol=1e-12
            )
            gnorm_c = float(np.max(np.abs(res_c.jac)))
            _check(res_c.success and gnorm_c < 1e-8, f"Census seed={sd_c} at N={N} failed convergence: |g|={gnorm_c}")
            S_c, _, ev_half_c = eval_2N2_chiral(res_c.x, N)
            hs_opt_c = unpack_hermitian_4(res_c.x, N)
            obs_c = compute_crystal_observables(hs_opt_c, ev_half_c, N)
            k_dk = int(obs_c["ker_DK"])
            k_dmod = int(obs_c["ker_Delta_mod"])
            _check(
                k_dk == 4 * k_dmod,
                f"Expected ker(D_K) == 4 * ker(Delta_mod) at N={N} seed={sd_c}, got {k_dk} vs 4*{k_dmod}",
            )
            branch_label = "irreducible_ker4" if k_dk == 4 else f"reducible_or_pinched_ker{k_dk}"
            if k_dk == 4:
                ker4_energies.append(S_c)
                ker4_grams.append(obs_c["Gram_evals_desc"])
            seed_rows.append({
                "seed": sd_c,
                "S_pure": S_c,
                "grad_inf_norm": gnorm_c,
                "ker_Delta_mod": k_dmod,
                "ker_DK": k_dk,
                "branch": branch_label,
                "lam4_over_lam1": obs_c["lam4_over_lam1"],
                "ds_peak": obs_c["ds_peak"],
            })
            if sd_c == sd_canon:
                canon_tuple = (x_init_c, res_c, gnorm_c, S_c, ev_half_c, hs_opt_c, obs_c)

        n_ker4_found = len(ker4_energies)
        _check(
            n_ker4_found == expected_ker4_seed_counts[N],
            f"Expected {expected_ker4_seed_counts[N]}/5 ker=4 seeds at N={N}, got {n_ker4_found}/5",
        )
        max_ker4_e_spread = float(max(ker4_energies) - min(ker4_energies))
        max_ker4_gram_spread = float(
            max(np.max(np.abs(g_arr - ker4_grams[0])) for g_arr in ker4_grams)
        )
        _check(
            max_ker4_e_spread < 1e-11 and max_ker4_gram_spread < 1e-10,
            f"Distinct ker=4 seeds landed on inequivalent minima at N={N}: dE={max_ker4_e_spread}, dG={max_ker4_gram_spread}",
        )
        min_all_seeds_E = float(min(r["S_pure"] for r in seed_rows))
        ker4_is_lowest = bool(min(ker4_energies) <= min_all_seeds_E + 1e-11)
        if N < 12:
            _check(ker4_is_lowest, f"Expected ker=4 to be lowest among tested seeds for N={N} < 12")
        else:
            seed_by_id = {r["seed"]: r for r in seed_rows}
            s23 = seed_by_id[23]
            _check(
                (not ker4_is_lowest)
                and s23["ker_DK"] == 8
                and s23["ker_Delta_mod"] == 2
                and abs(s23["S_pure"] - 43.216293) < 1e-5
                and s23["S_pure"] < min(ker4_energies) - 0.02,
                f"Expected N=12 seed 23 reducible 2-block ker=8 minimum (43.216293 < ker=4), got {s23}",
            )
        multi_seed_census_by_N[f"N={N}"] = {
            "N": N,
            "tested_seeds": census_seeds,
            "canonical_ker4_seed": sd_canon,
            "n_ker4_seeds": n_ker4_found,
            "n_non_ker4_seeds": len(census_seeds) - n_ker4_found,
            "max_ker4_energy_spread": max_ker4_e_spread,
            "max_ker4_gram_eigenvalue_spread": max_ker4_gram_spread,
            "ker4_is_lowest_among_tested_seeds": ker4_is_lowest,
            "lowest_tested_seed_S_pure": min_all_seeds_E,
            "seeds": seed_rows,
        }

        _check(canon_tuple is not None, f"Missing canonical seed record at N={N}")
        x_init, res, gnorm, S_val, ev_half, hs_opt, obs = canon_tuple
        sd = sd_canon
        # Cross-check converged energy against explicit 4N^2 D_K
        DK_4n2 = build_DK_4N2(hs_opt)
        ev_4n2 = np.linalg.eigvalsh(DK_4n2) ** 2
        F0_4n2, _, _ = spectral_F_jet(ev_4n2, alpha=ALPHA_BASE)
        S_4n2_opt = float(np.sum(F0_4n2) / (4.0 * float(N)) - 0.25 * CF_BASE * np.sum(np.log(ev_4n2 + D2_BASE)))
        err_opt_4n2 = abs(S_val - S_4n2_opt)
        _check(err_opt_4n2 < 1e-12, f"Converged 2N^2 vs 4N^2 action mismatch at N={N}: {err_opt_4n2}")

        _check(obs["ker_DK"] == 4, f"Expected irreducible ker(D_K)=4 at N={N}, got {obs['ker_DK']}")
        cert = certify_time_reversal_and_u1(obs["axes"], obs["Gram_evals_desc"], N)

        # Proposition 3.2 strict checks (with tightened Spec(Q) tolerance < 1e-11)
        _check(cert["unitarity_err"] < 1e-12, f"Unitarity error too large at N={N}")
        _check(cert["K2_err"] < 1e-12, f"K^2 = (-1)^(N-1) error >= 1e-12 at N={N}: {cert['K2_err']}")
        _check(cert["max_post_polar_conj_residual"] < 1e-9, f"Post-polar conj residual >= 1e-9 at N={N}")

        if N % 2 == 0:
            _check(cert["K2_sign"] == -1, f"Expected measured K^2 = -1 for even N={N}")
            _check(
                cert["a4_n_doublets"] == N // 2 and cert["a4_n_singlets"] == 0,
                f"Expected {N//2} Kramers doublets at even N={N}, got {cert['a4_multiplicities']}",
            )
            _check(cert["a4_max_doublet_splitting"] < 1e-11, f"Kramers doublet split too large at N={N}")
            _check(cert["a4_min_inter_multiplet_gap"] > 1e-3, f"Kramers doublet gap too small at N={N}")
        else:
            _check(cert["K2_sign"] == +1, f"Expected measured K^2 = +1 for odd N={N}")
            if N == 5:
                _check(
                    cert["a4_n_singlets"] == 5 and cert["a4_n_doublets"] == 0,
                    f"Expected 5 singlets at N=5, got {cert['a4_multiplicities']}",
                )
                _check(cert["a4_min_inter_multiplet_gap"] > 1e-2, "N=5 singlet separation too small")
            else:
                _check(
                    cert["a4_n_doublets"] == (N - 1) // 2 and cert["a4_n_singlets"] == 1,
                    f"Expected {(N-1)//2} axial pairs + 1 singlet at odd N={N}, got {cert['a4_multiplicities']}",
                )
                _check(cert["a4_max_doublet_splitting"] < 1e-11, f"Axial pair split too large at odd N={N}")
                _check(cert["odd_N_singlet_Q2_expectation"] < 1e-11, f"Odd N={N} singlet not Q=0")

        if N in (5, 6):
            _check(cert["gram_pattern_desc"] == "2+1+1", f"Expected 2+1+1 Gram at N={N}, got {cert['gram_pattern_desc']}")
            _check(cert["u1_best_coord_plane_residual"] > 0.1, f"Expected U(1) broken (>0.1) at N={N}")
            _check(cert["u1_general_so4_min_residual"] > 0.1, f"Expected general SO(4) U(1) broken (>0.1) at N={N}")
        else:
            expected_gram = "1+2+1" if N in (7, 8, 9, 10) else "2+1+1"
            _check(
                cert["gram_pattern_desc"] == expected_gram,
                f"Expected strict Gram pattern {expected_gram} at N={N}, got {cert['gram_pattern_desc']}",
            )
            _check(cert["u1_best_coord_plane_residual"] < 1e-7, f"Coord-plane U(1) residual >= 1e-7 at N={N}")
            _check(cert["u1_optimal_plane_residual"] < 1e-11, f"Optimal-plane U(1) residual too large at N={N}")
            _check(cert["Q_spin_j_max_err_opt"] < 1e-11, f"Spec(Q) spin-j error >= 1e-11 at N={N}")

        full_crystals[N] = {
            "x_init": x_init.copy(),
            "x": res.x.copy(),
            "S": S_val,
            "S_4N2_explicit": S_4n2_opt,
            "D2_evals_4N2_explicit": np.sort(ev_4n2),
            "obs": obs,
            "cert": cert,
        }
        rec = {
            "N": N,
            "seed": sd,
            "ker4_seeds_in_5seed_census": f"{n_ker4_found}/5",
            "max_ker4_seed_energy_spread": max_ker4_e_spread,
            "dim_4N2": 4 * N * N,
            "optimizer_success": bool(res.success),
            "grad_inf_norm": gnorm,
            "S_pure_chiral_2N2": S_val,
            "S_pure_explicit_4N2": S_4n2_opt,
            "S_pure_4N2_crosscheck_diff": err_opt_4n2,
            "ker_DK": obs["ker_DK"],
            "Gram_eigenvalues_desc": [float(v) for v in obs["Gram_evals_desc"]],
            "lam4_over_lam1": obs["lam4_over_lam1"],
            "R2_mean": obs["R2_mean"],
            "R2_spread": obs["R2_spread"],
            "ds_peak": obs["ds_peak"],
            "Xi_breath": obs["Xi_breath"],
            **cert,
        }
        thm31a_records.append(rec)
        print(
            f"  N={N:2d} (ker=4 in {n_ker4_found}/5 seeds, dE_ker4<={fmt_up(max_ker4_e_spread)}): "
            f"E={S_val:.10f}, |g|_inf <= {fmt_up(gnorm)}, "
            f"K^2={cert['K2_sign']:+d} (err <= {fmt_up(cert['K2_err'])}), "
            f"U1_res={cert['u1_best_coord_plane_residual']:.2e}, "
            f"Q_err <= {fmt_up(cert['Q_spin_j_max_err_opt'])}"
        )

    # -------------------------------------------------------------------------
    # Section 1(b): Theorem 3.1(a,b) & Prop. 3.2 -- Analytic W=PD Time Reversal,
    #               O(2) Block Engine, Palais Full-4N^2 Gradient Check, N=23
    #               Unpinched Onset, & Pinched ker=8 Downward Coexistence
    # -------------------------------------------------------------------------
    print("\n--- Section 1(b): Exact O(2) Block Reduction, N=23 Onset & ker=8 Coexistence ---")
    o2_chk_N = 7
    o2_chk = O2BlockDiracEngine(o2_chk_N)
    _check(all(abs(b["C"]) > 0.25 for b in o2_chk.blocks), "Half-integer charges forbid any C=0 self-conjugate block")
    rng_o2 = np.random.default_rng(20262402)
    th_chk = rng_o2.normal(0.0, 0.18, size=3 * o2_chk_N - 1)
    ev_o2_blk = o2_chk.full_dk_spectrum_from_blocks(th_chk)
    ev_o2_full = np.sort(np.linalg.eigvalsh(build_DK_4N2(o2_theta_to_hs(th_chk, o2_chk_N))))
    err_o2_spec = float(np.max(np.abs(ev_o2_blk - ev_o2_full)))
    err_o2_cc_matrix = o2_chk.verify_charge_conjugation_matrix_identity(th_chk)
    _check(err_o2_cc_matrix < 1e-14, f"Signed charge-conjugation matrix identity failed: {err_o2_cc_matrix}")
    S_cc_t, g_o2_an, ev_cc_t = o2_chk.eval_action_grad_eigs(th_chk, use_charge_conjugation=True)
    S_cc_f, g_cc_f, ev_cc_f = o2_chk.eval_action_grad_eigs(th_chk, use_charge_conjugation=False)
    _check(abs(S_cc_t - S_cc_f) < 1e-13, "O(2) charge-conjugation folding action mismatch")
    _check(float(np.max(np.abs(g_o2_an - g_cc_f))) < 1e-13, "O(2) charge-conjugation folding grad mismatch")
    _check(float(np.max(np.abs(np.sort(ev_cc_t) - np.sort(ev_cc_f)))) < 1e-13, "O(2) C/-C spectrum mismatch")
    g_o2_fd = fd4_gradient(lambda v: o2_chk.action_and_grad(v)[0], th_chk, eps=1e-5)
    err_o2_grad_fd = float(np.max(np.abs(g_o2_an - g_o2_fd)))

    _check(err_o2_spec < 1e-13, f"O(2) block vs 4N^2 D_K spectrum diff >= 1e-13: {err_o2_spec}")
    _check(err_o2_grad_fd < 1e-8, f"O(2) analytic gradient vs FD diff >= 1e-8: {err_o2_grad_fd}")
    print(
        f"[Check 1b] O(2) block vs 4N^2 D_K (N=7): "
        f"|dSpec(D_K)| <= {fmt_up(err_o2_spec)}, |M_-C + P_C M_+C^* P_C^+| <= {fmt_up(err_o2_cc_matrix)}, "
        f"|dg_O2_vs_FD| <= {fmt_up(err_o2_grad_fd)}"
    )

    o2_sweep_Ns = [7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 23, 24, 28]
    o2_ker4_records = []
    o2_ker4_by_N = {}
    o2_bifurcation_records = []
    pinched_24_theta_plus = None
    prev_theta = None
    prev_N = None
    enforced_o2_4n2_tol = 1e-11

    for N in o2_sweep_Ns:
        o2_eng = O2BlockDiracEngine(N)
        if prev_theta is None:
            th_init = init_o2_seed(N, z2_symmetric=True)
        else:
            th_init = continue_o2_theta(prev_theta, prev_N, N)

        res_o2, H_o2, he_o2, hv_o2 = o2_eng.optimize_and_hessian(th_init, gtol_lbfgs=1e-11)
        gnorm_o2 = float(np.max(np.abs(res_o2.jac)))
        _check(res_o2.success, f"O(2) ker=4 optimizer failed res.success at N={N}")
        _check(gnorm_o2 < 1e-10, f"O(2) ker=4 |g|_inf >= 1e-10 at N={N}: {gnorm_o2}")

        S_o2, _, ev_half_o2 = o2_eng.eval_action_grad_eigs(res_o2.x)
        hs_o2 = o2_theta_to_hs(res_o2.x, N)
        # Palais symmetric-criticality verification: full unconstrained 4N^2 gradient vanishes at every O(2) optimum
        _, g_full_4n2_o2 = action_and_grad_2N2(pack_hermitian_4(hs_o2, N), N)
        palais_grad_4n2_inf = float(np.max(np.abs(g_full_4n2_o2)))
        _check(palais_grad_4n2_inf < 1e-10, f"Palais full-4N^2 stationarity failed on O(2) ker=4 at N={N}: {palais_grad_4n2_inf}")

        obs_o2 = compute_crystal_observables(hs_o2, ev_half_o2, N)
        min_abs_u = float(np.min(np.abs(res_o2.x[: N - 1])))
        _check(obs_o2["ker_DK"] == 4 and min_abs_u > 0.1, f"Smooth O(2) continuation lost ker=4 at N={N}")

        # Certify Z_2-even parity AND Theorem 3.1(a) analytic W = P D time-reversal operator (+1 on w-sector)
        tc_o2 = o2_center_theta(res_o2.x, N)
        z2_even_res = float(np.linalg.norm(tc_o2 - o2_j_z2(tc_o2, N)) / np.linalg.norm(tc_o2))
        r_j_ker4 = o2_so2_invariant_z2_residual(res_o2.x, N)
        tr_analytic = verify_analytic_o2_time_reversal(res_o2.x, N)
        _check(
            z2_even_res < 1e-11 and r_j_ker4 < 1e-11 and tr_analytic["W_PD_w_sector_conj_max_residual"] < 1e-11,
            f"Converged ker=4 point broke Z_2 / W=PD parity at N={N}: rJ={r_j_ker4}, W_PD={tr_analytic['W_PD_w_sector_conj_max_residual']}",
        )

        # Numerical central-FD O(2) Hessian inertia & explicit 3-mode symmetry tangent check
        o2_sym_rank, o2_sym_null_res = o2_symmetry_nullspace_check(H_o2, res_o2.x, N)
        _check(o2_sym_rank == 3 and o2_sym_null_res < 1e-7, f"O(2) symmetry tangent check failed at N={N}")
        tol_o2_z = 1e-5
        n_neg_o2 = int(np.sum(he_o2 < -tol_o2_z))
        n_zero_o2 = int(np.sum(np.abs(he_o2) <= tol_o2_z))
        n_pos_o2 = int(np.sum(he_o2 > tol_o2_z))
        _check(n_zero_o2 == 3, f"Expected 3 continuous O(2) symmetry zero modes at N={N}, got {n_zero_o2}")
        nz_eigs_o2 = he_o2[np.abs(he_o2) > tol_o2_z]
        min_nz_o2 = float(np.min(nz_eigs_o2))
        if N <= 22:
            _check(
                n_neg_o2 == 0 and n_pos_o2 == (3 * N - 4) and min_nz_o2 > 0.1,
                f"Expected O(2) local minimum modulo symmetries at sampled N={N}, got n_neg={n_neg_o2}, min={min_nz_o2}",
            )
        else:
            _check(
                n_neg_o2 == 1 and n_pos_o2 == (3 * N - 5) and min_nz_o2 < -0.05,
                f"Expected 1 unstable O(2) Hessian mode at sampled N={N}, got n_neg={n_neg_o2}, min={min_nz_o2}",
            )

        # Sector-specific Gram eigenvalues: g_z = ||h_3_c||_F^2, g_xy = ||h_1||_F^2 = ||h_2||_F^2, g_w = ||h_4_c||_F^2
        z_c = tc_o2[N - 1 : 2 * N - 1]
        w_c = tc_o2[2 * N - 1 : 3 * N - 1]
        g_xy = 0.5 * float(np.sum(tc_o2[: N - 1] ** 2))
        g_z = float(np.sum(z_c ** 2))
        g_w = float(np.sum(w_c ** 2))
        if N in (7, 8, 9, 10):
            _check(g_z > g_xy > g_w, f"Expected g_z > g_xy > g_w at sampled N={N}")
            gram_sector_order = "g_z > g_xy > g_w"
        elif N == 12:
            _check(g_xy > g_z > g_w, f"Expected g_xy > g_z > g_w at sampled N={N}")
            gram_sector_order = "g_xy > g_z > g_w"
        elif N == 14:
            _check(g_xy > g_w > g_z, f"Expected g_xy > g_w > g_z at sampled N={N}")
            gram_sector_order = "g_xy > g_w > g_z"
        else:
            _check(g_w > g_xy > g_z, f"Expected g_w > g_xy > g_z at sampled N={N}")
            gram_sector_order = "g_w > g_xy > g_z"

        if N in (7, 8, 9, 10, 12):
            xi_role = "full_4N2_verified_1loop_susceptibility_lower_bound"
        elif N <= 22:
            xi_role = "o2_subspace_stable_rayleigh_quotient_transverse_4N2_untested"
        else:
            xi_role = "formal_radial_rayleigh_quotient_on_z2_odd_o2_saddle"

        rec_o2 = {
            "N": N,
            "n_params_3Nm1": 3 * N - 1,
            "branch": "Z2_even_irreducible_ker4",
            "o2_subspace_locally_stable": bool(n_neg_o2 == 0),
            "xi_breath_background_role": xi_role,
            "optimizer_success": bool(res_o2.success),
            "grad_inf_norm": gnorm_o2,
            "palais_full_4N2_grad_inf_norm": palais_grad_4n2_inf,
            "S_pure_O2": S_o2,
            "ker_DK": obs_o2["ker_DK"],
            "min_abs_ladder_u": min_abs_u,
            "z2_even_parity_rel_residual": z2_even_res,
            "so2_invariant_z2_rel_residual_rJ": r_j_ker4,
            "analytic_W_PD_time_reversal": tr_analytic,
            "Gram_sector_z_xy_xy_w": [g_z, g_xy, g_xy, g_w],
            "Gram_sector_magnitude_ordering": gram_sector_order,
            "lam4_over_lam1": obs_o2["lam4_over_lam1"],
            "R2_mean": obs_o2["R2_mean"],
            "R2_spread": obs_o2["R2_spread"],
            "ds_peak": obs_o2["ds_peak"],
            "Xi_breath": obs_o2["Xi_breath"],
            "o2_fd_hessian_n_negative": n_neg_o2,
            "o2_fd_hessian_n_zero": n_zero_o2,
            "o2_fd_hessian_n_positive": n_pos_o2,
            "o2_fd_hessian_min_nonzero_eig": min_nz_o2,
            "o2_symmetry_tangent_rank": o2_sym_rank,
            "o2_symmetry_nullspace_frob_residual": o2_sym_null_res,
        }

        if N in full_crystals:
            fc = full_crystals[N]
            e_diff_2n2 = abs(S_o2 - fc["S"])
            e_diff_4n2 = abs(S_o2 - fc["S_4N2_explicit"])
            gram_diff = float(np.max(np.abs(obs_o2["Gram_evals_desc"] - fc["obs"]["Gram_evals_desc"])))
            spec_diff_2n2 = float(np.max(np.abs(obs_o2["D2_evals"] - fc["obs"]["D2_evals"])))
            spec_diff_4n2 = float(np.max(np.abs(obs_o2["D2_evals"] - fc["D2_evals_4N2_explicit"])))
            xi_diff = abs(obs_o2["Xi_breath"] - fc["obs"]["Xi_breath"])
            _check(e_diff_4n2 < enforced_o2_4n2_tol, f"|E_O2 - E_4N2| >= 1e-11 at N={N}: {e_diff_4n2}")
            _check(e_diff_2n2 < enforced_o2_4n2_tol, f"|E_O2 - E_2N2| >= 1e-11 at N={N}: {e_diff_2n2}")
            _check(gram_diff < enforced_o2_4n2_tol, f"Gram O(2) vs full mismatch at N={N}: {gram_diff}")
            _check(spec_diff_4n2 < enforced_o2_4n2_tol, f"D_K^2 O(2) vs 4N^2 mismatch at N={N}: {spec_diff_4n2}")
            _check(xi_diff < enforced_o2_4n2_tol, f"|Xi_O2 - Xi_4N2| >= 1e-11 at N={N}: {xi_diff}")
            rec_o2["enforced_equivalence_tolerance"] = enforced_o2_4n2_tol
            rec_o2["abs_diff_E_vs_explicit_4N2"] = e_diff_4n2
            rec_o2["abs_diff_E_vs_chiral_2N2"] = e_diff_2n2
            rec_o2["max_diff_Gram_vs_full_4N2"] = gram_diff
            rec_o2["max_diff_D2_spec_vs_explicit_4N2"] = spec_diff_4n2
            rec_o2["max_diff_D2_spec_vs_chiral_2N2"] = spec_diff_2n2
            rec_o2["abs_diff_Xi_breath_vs_full_4N2"] = xi_diff
            print(
                f"  O(2) N={N:2d} (ker=4): E={S_o2:.10f}, |E_O2-E_4N2| <= {fmt_up(e_diff_4n2)}, "
                f"|g_4N2| <= {fmt_up(palais_grad_4n2_inf)}, ds={obs_o2['ds_peak']:.4f}, Xi={obs_o2['Xi_breath']:.6f}"
            )
        else:
            print(
                f"  O(2) N={N:2d} (ker=4): E={S_o2:.10f}, |g_4N2| <= {fmt_up(palais_grad_4n2_inf)}, "
                f"l4/l1={obs_o2['lam4_over_lam1']:.5f}, ds={obs_o2['ds_peak']:.4f}, Xi={obs_o2['Xi_breath']:.6f}, "
                f"O2_hess_min={min_nz_o2:+.4f} (n_neg={n_neg_o2})"
            )

        o2_ker4_records.append(rec_o2)
        o2_ker4_by_N[N] = rec_o2
        prev_theta = res_o2.x.copy()
        prev_N = N

        # Explicit Z_2-breaking stability & reflected-partner probes at N in {20, 22, 23, 24, 28}
        if N in (20, 22):
            th_asym = init_o2_seed(N, z2_symmetric=False, rng_seed=100 + N)
            res_asym, H_asym, he_asym, _ = o2_eng.optimize_and_hessian(th_asym, gtol_lbfgs=1e-11)
            gn_asym = float(np.max(np.abs(res_asym.jac)))
            _check(res_asym.success and gn_asym < 1e-10, f"Asymmetric O(2) probe failed at N={N}")
            S_asym, _, ev_h_asym = o2_eng.eval_action_grad_eigs(res_asym.x)
            obs_asym = compute_crystal_observables(o2_theta_to_hs(res_asym.x, N), ev_h_asym, N)
            min_u_asym = float(np.min(np.abs(res_asym.x[: N - 1])))
            n_neg_asym = int(np.sum(he_asym < -tol_o2_z))
            n_zero_asym = int(np.sum(np.abs(he_asym) <= tol_o2_z))
            n_pos_asym = int(np.sum(he_asym > tol_o2_z))
            min_pos_asym = float(np.min(he_asym[he_asym > tol_o2_z]))
            sym_rk_a, sym_nr_a = o2_symmetry_nullspace_check(H_asym, res_asym.x, N)
            r_j_asym = o2_so2_invariant_z2_residual(res_asym.x, N)
            orbit_dist_to_ker4, _ = o2_so2_orbit_rel_dist(res_asym.x, res_o2.x, N)
            _check(
                obs_asym["ker_DK"] == 4
                and n_neg_asym == 0
                and n_zero_asym == 3
                and n_pos_asym == (3 * N - 4)
                and min_pos_asym > 0.1
                and sym_rk_a == 3
                and sym_nr_a < 1e-7
                and r_j_asym < 1e-11
                and orbit_dist_to_ker4 < 1e-11
                and abs(S_asym - S_o2) < 1e-10,
                f"Expected near-sphere asymmetric probe to return to the Z_2-even ker=4 SO(2) orbit at N={N}",
            )
            o2_bifurcation_records.append({
                "N": N,
                "regime": "pre_spinodal_near_sphere_probe_returns_to_local_ker4_minimum",
                "unperturbed_ker4_S_pure": S_o2,
                "unperturbed_ker4_so2_invariant_z2_rel_residual_rJ": r_j_ker4,
                "unperturbed_ker4_o2_fd_hess_n_neg": n_neg_o2,
                "unperturbed_ker4_o2_fd_hess_n_zero": n_zero_o2,
                "unperturbed_ker4_o2_fd_hess_n_pos": n_pos_o2,
                "unperturbed_ker4_o2_fd_hess_min_phys_eig": min_nz_o2,
                "asymmetric_probe_S_pure": S_asym,
                "asymmetric_probe_grad_inf_norm": gn_asym,
                "asymmetric_probe_ker_DK": obs_asym["ker_DK"],
                "asymmetric_probe_min_abs_u": min_u_asym,
                "asymmetric_probe_so2_invariant_z2_rel_residual_rJ": r_j_asym,
                "asymmetric_probe_so2_orbit_rel_dist_to_ker4": orbit_dist_to_ker4,
                "asymmetric_probe_o2_fd_hess_n_neg": n_neg_asym,
                "asymmetric_probe_o2_fd_hess_n_zero": n_zero_asym,
                "asymmetric_probe_o2_fd_hess_n_pos": n_pos_asym,
                "asymmetric_probe_o2_fd_hess_min_phys_eig": min_pos_asym,
                "delta_E_probe_minus_ker4": S_asym - S_o2,
            })
        elif N in (23, 24, 28):
            # Certify Z_2-odd parity of the unique unstable eigenvector v_neg
            v_neg = hv_o2[:, 0]
            vc_neg = o2_center_theta(v_neg, N)
            v_neg_z2_odd_res = float(np.linalg.norm(vc_neg + o2_j_z2(vc_neg, N)) / np.linalg.norm(vc_neg))
            _check(v_neg_z2_odd_res < 1e-7, f"Unstable O(2) eigenvector is not Z_2-odd at N={N}: {v_neg_z2_odd_res}")

            # Probe BOTH +v_neg and -v_neg directions
            res_p, H_p, he_p, _ = o2_eng.optimize_and_hessian(res_o2.x + 0.08 * v_neg, gtol_lbfgs=1e-11)
            res_m, H_m, he_m, _ = o2_eng.optimize_and_hessian(res_o2.x - 0.08 * v_neg, gtol_lbfgs=1e-11)
            gn_p = float(np.max(np.abs(res_p.jac)))
            gn_m = float(np.max(np.abs(res_m.jac)))
            _check(res_p.success and gn_p < 1e-10, f"+v_neg O(2) optimization failed at N={N}")
            _check(res_m.success and gn_m < 1e-10, f"-v_neg O(2) optimization failed at N={N}")

            S_p, _, ev_hp = o2_eng.eval_action_grad_eigs(res_p.x)
            S_m, _, ev_hm = o2_eng.eval_action_grad_eigs(res_m.x)
            hs_p = o2_theta_to_hs(res_p.x, N)
            hs_m = o2_theta_to_hs(res_m.x, N)
            _, g4n2_p = action_and_grad_2N2(pack_hermitian_4(hs_p, N), N)
            palais_p_inf = float(np.max(np.abs(g4n2_p)))
            _check(palais_p_inf < 1e-10, f"Palais full-4N^2 gradient failed on +v_neg optimum at N={N}: {palais_p_inf}")
            tr_broken_p = verify_analytic_o2_time_reversal(res_p.x, N)

            obs_p = compute_crystal_observables(hs_p, ev_hp, N)
            obs_m = compute_crystal_observables(hs_m, ev_hm, N)

            u_p_arr = np.abs(res_p.x[: N - 1])
            u_m_arr = np.abs(res_m.x[: N - 1])
            min_u_p = float(np.min(u_p_arr))
            min_u_m = float(np.min(u_m_arr))
            pinch_idx_p = int(np.argmin(u_p_arr))
            pinch_idx_m = int(np.argmin(u_m_arr))

            n_neg_p = int(np.sum(he_p < -tol_o2_z))
            n_zero_p = int(np.sum(np.abs(he_p) <= tol_o2_z))
            n_pos_p = int(np.sum(he_p > tol_o2_z))
            min_pos_p = float(np.min(he_p[he_p > tol_o2_z]))
            n_neg_m = int(np.sum(he_m < -tol_o2_z))
            n_zero_m = int(np.sum(np.abs(he_m) <= tol_o2_z))
            n_pos_m = int(np.sum(he_m > tol_o2_z))
            min_pos_m = float(np.min(he_m[he_m > tol_o2_z]))
            sym_rk_p, sym_nr_p = o2_symmetry_nullspace_check(H_p, res_p.x, N)
            sym_rk_m, sym_nr_m = o2_symmetry_nullspace_check(H_m, res_m.x, N)

            r_j_p = o2_so2_invariant_z2_residual(res_p.x, N)
            r_j_m = o2_so2_invariant_z2_residual(res_m.x, N)
            partner_so2_orbit_sep, _ = o2_so2_orbit_rel_dist(res_p.x, res_m.x, N)
            partner_so2_refl_err, _ = o2_so2_orbit_rel_dist(res_m.x, o2_j_z2(res_p.x, N), N)
            partner_e_diff = abs(S_p - S_m)

            _check(
                n_neg_p == 0 and n_zero_p == 3 and n_pos_p == (3 * N - 4) and sym_rk_p == 3 and sym_nr_p < 1e-7
                and n_neg_m == 0 and n_zero_m == 3 and n_pos_m == (3 * N - 4) and sym_rk_m == 3 and sym_nr_m < 1e-7,
                f"+-v_neg descent endpoint failed O(2) local-minimality inertia check at N={N}",
            )
            _check(r_j_p > 0.1 and r_j_m > 0.1 and partner_so2_orbit_sep > 0.1,
                   f"+-v_neg descent did not produce distinct Z_2-broken SO(2) orbits at N={N}")
            _check(partner_e_diff < 1e-11 and partner_so2_refl_err < 1e-11,
                   f"+-v_neg J_Z2-equivariant reflection check failed at N={N}")

            if N == 23:
                # At N=23 (just above the linear Z_2-odd threshold), +-v_neg settles on a shallow UNPINCHED
                # ker D_K = 4 Z_2-broken local minimum pair (dE = -0.002678, min|u| = 0.3141, min_pos = +0.0882)!
                _check(
                    obs_p["ker_DK"] == 4 and obs_m["ker_DK"] == 4 and min_u_p > 0.2 and min_pos_p > 0.05 and S_p < S_o2 - 1e-3,
                    f"Expected unpinched ker=4 Z_2-broken local minimum at N=23, got ker={obs_p['ker_DK']}, min|u|={min_u_p}",
                )
                regime_str = "intermediate_unpinched_z2_broken_ker4_local_minima_from_vneg_descent"
            else:
                # At N=24, 28, +-v_neg jumps across a finite barrier onto pinched two-sheet ker D_K = 8 minima!
                _check(
                    obs_p["ker_DK"] == 8 and obs_m["ker_DK"] == 8 and min_u_p < 1e-10 and min_u_m < 1e-10
                    and pinch_idx_m == (N - 2) - pinch_idx_p and min_pos_p > 0.5 and S_p < S_o2 - 1e-2,
                    f"Expected pinched ker=8 local minimum at N={N}",
                )
                regime_str = "finite_jump_descent_to_z2_broken_pinched_ker8_two_sheet_minima"
                if N == 24:
                    pinched_24_theta_plus = res_p.x.copy()
                    _check(
                        abs(obs_p["Xi_breath"] - 0.569790) < 1e-5 and abs(obs_p["ds_peak"] - 2.454349) < 1e-5,
                        f"N=24 pinched ker=8 Xi_breath/ds_peak regressed: Xi={obs_p['Xi_breath']}, ds={obs_p['ds_peak']}",
                    )
                elif N == 28:
                    _check(
                        abs(obs_p["Xi_breath"] - 0.582281) < 1e-5 and abs(obs_p["ds_peak"] - 2.495464) < 1e-5,
                        f"N=28 pinched ker=8 Xi_breath/ds_peak regressed: Xi={obs_p['Xi_breath']}, ds={obs_p['ds_peak']}",
                    )

            o2_bifurcation_records.append({
                "N": N,
                "regime": regime_str,
                "unperturbed_ker4_S_pure": S_o2,
                "unperturbed_ker4_so2_invariant_z2_rel_residual_rJ": r_j_ker4,
                "unperturbed_ker4_o2_fd_hess_n_neg": n_neg_o2,
                "unperturbed_ker4_o2_fd_hess_n_zero": n_zero_o2,
                "unperturbed_ker4_o2_fd_hess_n_pos": n_pos_o2,
                "unperturbed_ker4_o2_fd_hess_min_eig": min_nz_o2,
                "unstable_eigenvector_z2_odd_rel_residual": v_neg_z2_odd_res,
                "plus_branch_S_pure": S_p,
                "plus_branch_grad_inf_norm": gn_p,
                "plus_branch_palais_full_4N2_grad_inf_norm": palais_p_inf,
                "plus_branch_ker_DK": obs_p["ker_DK"],
                "plus_branch_pinched_link_index": pinch_idx_p,
                "plus_branch_min_abs_u": min_u_p,
                "plus_branch_so2_invariant_z2_breaking_rJ": r_j_p,
                "plus_branch_K1_D_unbroken_residual": tr_broken_p["K1_D_unbroken_conj_max_residual"],
                "plus_branch_o2_fd_hess_n_neg": n_neg_p,
                "plus_branch_o2_fd_hess_n_zero": n_zero_p,
                "plus_branch_o2_fd_hess_n_pos": n_pos_p,
                "plus_branch_o2_fd_hess_min_phys_eig": min_pos_p,
                "plus_branch_lam4_over_lam1": obs_p["lam4_over_lam1"],
                "plus_branch_R2_spread": obs_p["R2_spread"],
                "plus_branch_ds_peak": obs_p["ds_peak"],
                "plus_branch_Xi_breath": obs_p["Xi_breath"],
                "minus_branch_S_pure": S_m,
                "minus_branch_grad_inf_norm": gn_m,
                "minus_branch_ker_DK": obs_m["ker_DK"],
                "minus_branch_pinched_link_index": pinch_idx_m,
                "minus_branch_min_abs_u": min_u_m,
                "minus_branch_so2_invariant_z2_breaking_rJ": r_j_m,
                "minus_branch_o2_fd_hess_n_neg": n_neg_m,
                "minus_branch_o2_fd_hess_n_zero": n_zero_m,
                "minus_branch_o2_fd_hess_n_pos": n_pos_m,
                "minus_branch_o2_fd_hess_min_phys_eig": min_pos_m,
                "partner_abs_S_diff": partner_e_diff,
                "partner_so2_orbit_separation": partner_so2_orbit_sep,
                "partner_so2_invariant_j_z2_reflection_err": partner_so2_refl_err,
                "j_equivariance_note": "Partner degeneracy and reflection match follow automatically from J_Z2-equivariance of +-v_neg descents.",
                "delta_E_endpoint_minus_ker4": S_p - S_o2,
            })
            print(
                f"    -> [+-v_neg descent at N={N:2d}]: ker={obs_p['ker_DK']}, E={S_p:.10f} "
                f"(dE={S_p - S_o2:+.6f}), r_J={r_j_p:.4f}, min|u|={min_u_p:.3e}, "
                f"inertia=0/3/{n_pos_p} (min_pos={min(min_pos_p, min_pos_m):.4f}), "
                f"ds={obs_p['ds_peak']:.4f}, Xi={obs_p['Xi_breath']:.6f}"
            )

    # Downward continuation of the N=24 pinched ker D_K = 8 two-sheet branch across ALL N in {23, 22, 20, 18, 16, 14, 12} (S2-P1-4):
    # Demonstrates numerical two-branch coexistence within the O(2) subspace below the N=22->23 ker=4 linear instability!
    _check(pinched_24_theta_plus is not None, "Missing N=24 pinched ker=8 state for downward continuation")
    downward_pinched_records = []
    th_p_prev = pinched_24_theta_plus.copy()
    N_p_prev = 24
    for N_d in (23, 22, 20, 18, 16, 14, 12):
        eng_d = O2BlockDiracEngine(N_d)
        th_d_init = continue_o2_asymmetric(th_p_prev, N_p_prev, N_d, preserve_pinched_zero=True)
        res_d, H_d, he_d, _ = eng_d.optimize_and_hessian(th_d_init, gtol_lbfgs=1e-11)
        gn_d = float(np.max(np.abs(res_d.jac)))
        _check(res_d.success and gn_d < 1e-10, f"Downward pinched ker=8 optimization failed at N={N_d}")
        S_d, _, ev_hd = eng_d.eval_action_grad_eigs(res_d.x)
        hs_d = o2_theta_to_hs(res_d.x, N_d)
        _, g4n2_d = action_and_grad_2N2(pack_hermitian_4(hs_d, N_d), N_d)
        palais_d_inf = float(np.max(np.abs(g4n2_d)))
        _check(palais_d_inf < 1e-10, f"Palais full-4N^2 gradient failed on pinched ker=8 at N={N_d}")
        obs_d = compute_crystal_observables(hs_d, ev_hd, N_d)
        u_d_arr = np.abs(res_d.x[: N_d - 1])
        min_u_d = float(np.min(u_d_arr))
        pinch_d = int(np.argmin(u_d_arr))
        n_neg_d = int(np.sum(he_d < -tol_o2_z))
        n_zero_d = int(np.sum(np.abs(he_d) <= tol_o2_z))
        n_pos_d = int(np.sum(he_d > tol_o2_z))
        min_pos_d = float(np.min(he_d[he_d > tol_o2_z]))
        sym_rk_d, sym_nr_d = o2_symmetry_nullspace_check(H_d, res_d.x, N_d)
        r_j_d = o2_so2_invariant_z2_residual(res_d.x, N_d)
        _check(
            obs_d["ker_DK"] == 8
            and obs_d["ker_Delta_mod"] == 2
            and min_u_d < 1e-10
            and n_neg_d == 0
            and n_zero_d == 3
            and n_pos_d == (3 * N_d - 4)
            and min_pos_d > 0.3
            and sym_rk_d == 3
            and sym_nr_d < 1e-7,
            f"Downward-continued pinched ker=8 branch failed local-minimality check at N={N_d}",
        )
        # Nonzero-link basin attraction check at ALL 7 sizes N in {23, 22, 20, 18, 16, 14, 12}:
        # perturb u[pinch_d] = 1e-3 != 0 and verify unconstrained O(2) optimization relaxes back to u -> 0!
        th_pert = res_d.x.copy()
        th_pert[pinch_d] = 1e-3
        res_pert, _, _, _ = eng_d.optimize_and_hessian(th_pert, gtol_lbfgs=1e-11)
        S_pert, _, _ = eng_d.eval_action_grad_eigs(res_pert.x)
        nonzero_link_relax_diff = abs(S_pert - S_d)
        _check(
            res_pert.success and abs(res_pert.x[pinch_d]) < 1e-10 and nonzero_link_relax_diff < 1e-11,
            f"Nonzero-link u=1e-3 perturbation did not relax back to pinched ker=8 minimum at N={N_d}",
        )

        S_k4_ref = o2_ker4_by_N[N_d]["S_pure_O2"]
        dE_vs_k4 = S_d - S_k4_ref
        if N_d >= 14:
            _check(dE_vs_k4 < -1e-2, f"Expected pinched ker=8 to have lower action than ker=4 for N={N_d} >= 14")
        else:
            _check(dE_vs_k4 > +1e-2, f"Expected O(2)-constrained 6+6 pinched ker=8 to lie above ker=4 at N=12")

        downward_pinched_records.append({
            "N": N_d,
            "S_pure_pinched_ker8": S_d,
            "S_pure_irreducible_ker4": S_k4_ref,
            "delta_E_pinched_minus_ker4": dE_vs_k4,
            "ker_DK": obs_d["ker_DK"],
            "pinched_link_index": pinch_d,
            "min_abs_u": min_u_d,
            "nonzero_u_1e_3_perturbation_abs_dE": nonzero_link_relax_diff,
            "so2_invariant_z2_breaking_rJ": r_j_d,
            "palais_full_4N2_grad_inf_norm": palais_d_inf,
            "o2_fd_hess_n_neg": n_neg_d,
            "o2_fd_hess_n_zero": n_zero_d,
            "o2_fd_hess_n_pos": n_pos_d,
            "o2_fd_hess_min_phys_eig": min_pos_d,
            "ds_peak": obs_d["ds_peak"],
            "Xi_breath": obs_d["Xi_breath"],
        })
        print(
            f"  [Down-cont pinched ker=8 N={N_d:2d}]: E={S_d:.6f} (dE_vs_ker4={dE_vs_k4:+.6f}), "
            f"pinch={pinch_d}, r_J={r_j_d:.4f}, inertia=0/3/{n_pos_d} (min_pos={min_pos_d:+.4f}), "
            f"ds={obs_d['ds_peak']:.4f}, Xi={obs_d['Xi_breath']:.6f}"
        )
        th_p_prev = res_d.x.copy()
        N_p_prev = N_d

    # -------------------------------------------------------------------------
    # Section 2(a): Theorem 4.1 -- Closed-Form S^2_N Xi_breath up to N=1000,
    #               Full 4N^2 Frobenius Hessians (S^2_4 and Phase III N in {5,6,7,8,9,10,12}),
    #               and Phase III N=6 d2 IR Scan
    # -------------------------------------------------------------------------
    print("\n--- Section 2(a): Closed-Form S^2_N (N<=1000) & Full 4N^2 Frobenius Hessians (N in {4..10,12}) ---")
    s2_Ns = [3, 4, 5, 6, 8, 10, 12, 20, 30, 50, 100, 200, 500, 1000]
    s2_l2_ref = {3: 2.769653, 4: 0.028323, 5: -2.120556, 6: -3.917335}
    s2_records = []
    for N_s2 in s2_Ns:
        rec_s2 = evaluate_s2_closed_form_xi(N_s2)
        _check(0.0 < rec_s2["Xi_breath"] < rec_s2["Xi_CS"] < 1.0, f"Cauchy-Schwarz chain violated at S^2_{N_s2}")
        c_l2 = rec_s2["transverse_H4_L2_curvature"]
        if N_s2 in (3, 4):
            _check(c_l2 > 0.0 and rec_s2["locally_stable_4N2_minimum"], f"Expected S^2_{N_s2} L=2 curvature > 0, got {c_l2}")
        else:
            _check(c_l2 < 0.0 and (not rec_s2["locally_stable_4N2_minimum"]), f"Expected S^2_{N_s2} L=2 tachyon < 0, got {c_l2}")
        if N_s2 in s2_l2_ref:
            _check(abs(c_l2 - s2_l2_ref[N_s2]) < 1e-6, f"Wigner-6j L=2 curvature mismatch at S^2_{N_s2}: {c_l2}")
        if N_s2 in (3, 4):
            J1, J2, J3 = su2_generators(N_s2)
            r_st = rec_s2["r_star"]
            hs_s2 = [r_st * J1, r_st * J2, r_st * J3, np.zeros((N_s2, N_s2), dtype=np.complex128)]
            S_mat, g_mat, _ = eval_2N2_chiral(pack_hermitian_4(hs_s2, N_s2), N_s2)
            _check(abs(S_mat - rec_s2["S_pure"]) < 1e-13, f"Closed-form vs matrix S_pure mismatch on S^2_{N_s2}")
            _check(float(np.max(np.abs(g_mat))) < 1e-13, f"Stationarity failed at r_* on S^2_{N_s2}")
        s2_records.append(rec_s2)
        stab_tag = "stable min" if rec_s2["locally_stable_4N2_minimum"] else "saddle    "
        print(
            f"  S^2_{N_s2:4d} ({stab_tag}, H4_L2={c_l2:+10.6f}): r_*={rec_s2['r_star']:.8f}, "
            f"Xi_breath={rec_s2['Xi_breath']:.6f} < Xi_CS={rec_s2['Xi_CS']:.6f} < 1"
        )

    fixed_lambda = []
    for lam in (1, 3):
        for n in (4, 8, 16, 64, 240, 1000):
            cf = lam / (ALPHA_BASE * n)
            xi = evaluate_s2_closed_form_xi(n, cF=cf, radial_only=True)
            fixed_lambda.append(dict(N=n, lambda_F=lam, c_F=cf, Xi_breath=xi))
    radial_scan = {n: evaluate_s2_closed_form_xi(n, radial_only=True) for n in range(3, 1001)}
    _check(all(radial_scan[n] < radial_scan[n+1] for n in range(3, 1000)),
           "Nonmonotone baseline radial scan")
    crossing = next(n for n, xi in radial_scan.items() if xi > 0.72)
    # Monotonicity check on S^2_N (0.3238 at N=3 < 0.349, rising to 0.7802 at N=1000 > 0.72, while < Xi_CS < 1)
    for i in range(len(s2_records) - 1):
        _check(s2_records[i]["Xi_breath"] < s2_records[i + 1]["Xi_breath"], "S^2_N Xi_breath not strictly increasing")
    _check(s2_records[0]["Xi_breath"] < 0.349 and s2_records[-1]["Xi_breath"] > 0.72,
           "Expected S^2_3 < 0.349 and S^2_1000 > 0.72 at fixed d2=0.005")

    # Numerical central-FD Frobenius Hessian Xi_full on S^2_4 (4-pt vs 2-pt) and ALL Phase III N in {5,6,7,8,9,10,12}
    r4_star = s2_records[1]["r_star"]
    J1_4, J2_4, J3_4 = su2_generators(4)
    x_s2_4 = pack_hermitian_4(
        [r4_star * J1_4, r4_star * J2_4, r4_star * J3_4, np.zeros((4, 4), dtype=np.complex128)], 4
    )
    hess_s2_4_4pt = compute_full_frobenius_hessian_xi(x_s2_4, 4, use_4pt=True)
    hess_s2_4_2pt = compute_full_frobenius_hessian_xi(x_s2_4, 4, use_4pt=False)
    hess_stencil_diff = abs(hess_s2_4_4pt["Xi_full"] - hess_s2_4_2pt["Xi_full"])
    _check(hess_stencil_diff < 1e-10, f"Hessian 4pt vs 2pt Xi_full mismatch: {hess_stencil_diff}")
    _check(hess_s2_4_4pt["n_positive_physical_modes"] == 42, "Expected 42 positive physical modes on S^2_4")
    _check(hess_s2_4_4pt["abs_diff_breath_vs_full"] < 1e-10, "S^2_4 Xi_breath vs Xi_full diff >= 1e-10")
    _check(hess_s2_4_4pt["zero_mode_leak"] < 1e-8, "S^2_4 zero-mode leak >= 1e-8")
    _check(
        abs(s2_records[1]["transverse_H4_L2_curvature"] - hess_s2_4_4pt["min_positive_eig"]) < 1e-8,
        "Wigner-6j L=2 curvature vs 64x64 Frobenius FD Hessian min_positive_eig mismatch on S^2_4",
    )

    hess_p3_by_N = {}
    for N_h in (5, 7, 8, 9, 10, 12):
        h_cur = compute_full_frobenius_hessian_xi(full_crystals[N_h]["x"], N_h, use_4pt=False)
        exp_sym = (N_h * N_h + 9) if N_h in (5, 6) else (N_h * N_h + 8)
        _check(
            h_cur["n_negative_modes"] == 0
            and h_cur["n_zero_modes"] == exp_sym
            and h_cur["n_positive_physical_modes"] == (4 * N_h * N_h - exp_sym)
            and h_cur["zero_mode_leak"] < 1e-8
            and 0.9991 < h_cur["breathing_saturation_ratio"] <= 1.0 + 1e-12,
            f"Full 4N^2 Frobenius Hessian check failed at Phase III N={N_h}: {h_cur}",
        )
        hess_p3_by_N[N_h] = h_cur
    hess_p3_5 = hess_p3_by_N[5]

    # IR stability scan on Phase III N = 6 across d2 in {0.02, 0.005, 0.001}
    d2_scan_vals = [0.02, 0.005, 0.001]
    ir_scan_records = []
    hess_p3_6_base = None

    for d2_val in d2_scan_vals:
        if abs(d2_val - D2_BASE) < 1e-15:
            x6_d2 = full_crystals[6]["x"].copy()
        else:
            res_d2 = cg_newton_lbfgsb_optimize(
                lambda xv, n_arg: action_and_grad_2N2(xv, n_arg, d2=d2_val),
                full_crystals[6]["x_init"],
                args=(6,),
                gtol_lbfgs=1e-10,
                polish_gtol=1e-11,
            )
            _check(res_d2.success and float(np.max(np.abs(res_d2.jac))) < 1e-10, f"N=6 d2={d2_val} opt failed")
            x6_d2 = res_d2.x
        h_rec = compute_full_frobenius_hessian_xi(x6_d2, 6, d2=d2_val, use_4pt=False)
        _, _, ev_h_d2 = eval_2N2_chiral(x6_d2, 6, d2=d2_val)
        obs_d2 = compute_crystal_observables(unpack_hermitian_4(x6_d2, 6), ev_h_d2, 6, d2=d2_val)
        cert_d2 = certify_time_reversal_and_u1(obs_d2["axes"], obs_d2["Gram_evals_desc"], 6)
        if abs(d2_val - 0.02) < 1e-15:
            _check(
                h_rec["symmetry_orbit_rank"] == 44 and cert_d2["u1_optimal_plane_residual"] < 1e-10,
                f"Expected restored axial U(1) (orbit rank 44) at N=6, d2=0.02, got rank={h_rec['symmetry_orbit_rank']}",
            )
            sym_regime = "restored_axial_U1_orbit_rank_44_pos_100"
        else:
            _check(
                h_rec["symmetry_orbit_rank"] == 45 and cert_d2["u1_optimal_plane_residual"] > 0.1,
                f"Expected broken U(1) (orbit rank 45) at N=6, d2={d2_val}, got rank={h_rec['symmetry_orbit_rank']}",
            )
            sym_regime = "broken_U1_orbit_rank_45_pos_99"
        h_rec["gram_pattern_desc"] = cert_d2["gram_pattern_desc"]
        h_rec["Gram_eigenvalues_desc"] = [float(v) for v in obs_d2["Gram_evals_desc"]]
        h_rec["u1_best_coord_plane_residual"] = cert_d2["u1_best_coord_plane_residual"]
        h_rec["u1_optimal_plane_residual"] = cert_d2["u1_optimal_plane_residual"]
        h_rec["symmetry_regime"] = sym_regime
        _check(h_rec["zero_mode_leak"] < 1e-8, f"N=6 d2={d2_val} zero-mode leak >= 1e-8")
        _check(0.9991 < h_rec["breathing_saturation_ratio"] <= 1.0 + 1e-12, f"N=6 d2={d2_val} saturation < 99.91%")
        ir_scan_records.append(h_rec)
        if abs(d2_val - D2_BASE) < 1e-15:
            hess_p3_6_base = h_rec
            hess_p3_by_N[6] = h_rec

    _check(hess_p3_6_base is not None and hess_p3_6_base["n_positive_physical_modes"] == 99, "Expected 99 modes at N=6")
    _check(abs(hess_p3_6_base["O2_fermionic_zero_mode_pole"] - 10000.0) < 1e-10, "Expected 10,000 pole at d2=0.005")

    # Attach full 4N^2 Frobenius Hessian local-minimality summary to each Proposition 3.2 crystal record
    for rec_a in thm31a_records:
        Nh_a = rec_a["N"]
        ha = hess_p3_by_N[Nh_a]
        rec_a["full_4N2_frobenius_hessian_inertia"] = [
            ha["n_negative_modes"],
            ha["n_zero_modes"],
            ha["n_positive_physical_modes"],
        ]
        rec_a["full_4N2_min_positive_eig"] = ha["min_positive_eig"]
        rec_a["Xi_full"] = ha["Xi_full"]
        rec_a["breathing_saturation_ratio"] = ha["breathing_saturation_ratio"]

    print(
        f"  [Hessian S^2_4]      inertia=0/22/42, Xi_breath={hess_s2_4_4pt['Xi_breath']:.6f}, "
        f"Xi_full={hess_s2_4_4pt['Xi_full']:.6f}, |diff| <= {fmt_up(hess_s2_4_4pt['abs_diff_breath_vs_full'])}"
    )
    for Nh_p in (5, 6, 7, 8, 9, 10, 12):
        hp = hess_p3_by_N[Nh_p]
        print(
            f"  [Hessian P-III N={Nh_p:2d}] inertia=0/{hp['n_zero_modes']:3d}/{hp['n_positive_physical_modes']:3d} "
            f"(min_+={hp['min_positive_eig']:.6f}), Xi_breath={hp['Xi_breath']:.6f}, "
            f"Xi_full={hp['Xi_full']:.6f} (sat={100.0 * hp['breathing_saturation_ratio']:.4f}%)"
        )
    for hr in ir_scan_records:
        print(
            f"  [IR Scan N=6, d2={hr['d2']:.3f}] inertia=0/{hr['n_zero_modes']}/{hr['n_positive_physical_modes']} "
            f"(min_+={hr['min_positive_eig']:.6f}), Xi_full={hr['Xi_full']:.6f}, Xi_BF_naive={hr['Xi_BF_naive_full']:.6e}"
        )

    # -------------------------------------------------------------------------
    # Section 2(b): Proposition 4.2 -- 8-Chain Cold+Hot Replica Euclidean HMC
    #               with Long Trajectories (omega_min * t >= 0.9 rad), Monitored
    #               Slow Modes, and Pooled Creutz |z| <= 2.0
    # -------------------------------------------------------------------------
    print("\n--- Section 2(b): Proposition 4.2 Cold+Hot Replica Euclidean HMC ---")
    hmc_eng_4 = FastTracelessHMCEngine(4)
    x4_traceless = hmc_eng_4.hs_to_x(unpack_hermitian_4(x_s2_4, 4))
    S4_hmc, g4_hmc, o1_4_hmc, o2_4_hmc = hmc_eng_4.eval_S_grad_obs(x4_traceless)
    _check(abs(S4_hmc - hess_s2_4_4pt["S_pure"]) < 1e-13, "FastTracelessHMCEngine S mismatch at N=4")
    _check(float(np.max(np.abs(g4_hmc))) < 1e-13, "FastTracelessHMCEngine stationarity mismatch at N=4")
    _check(abs(o1_4_hmc - hess_s2_4_4pt["O1_bosonic"]) < 1e-13, "FastTracelessHMCEngine O1 mismatch at N=4")
    _check(abs(o2_4_hmc - hess_s2_4_4pt["O2_bosonic"]) < 1e-13, "FastTracelessHMCEngine O2 mismatch at N=4")

    hmc_eng_6 = FastTracelessHMCEngine(6)
    x6_traceless = hmc_eng_6.hs_to_x(unpack_hermitian_4(full_crystals[6]["x"], 6))
    S6_hmc, g6_hmc, _, _ = hmc_eng_6.eval_S_grad_obs(x6_traceless)
    _check(abs(S6_hmc - full_crystals[6]["S"]) < 1e-13, "FastTracelessHMCEngine S mismatch at N=6")
    _check(float(np.max(np.abs(g6_hmc))) < 1e-12, "FastTracelessHMCEngine stationarity mismatch at N=6")

    # Non-stationary generic-point gradient cross-check for FastTracelessHMCEngine (S2-P2-5)
    rng_hmc_grad = np.random.default_rng(20262499)
    nonstat_grad_checks = {}
    for N_g, eng_g in ((4, hmc_eng_4), (6, hmc_eng_6)):
        x_gen = rng_hmc_grad.normal(0.0, 0.08, size=eng_g.dim)
        S_gen, g_gen, _, _ = eng_g.eval_S_grad_obs(x_gen)
        g_gen_norm = float(np.linalg.norm(g_gen))
        g_scale = max(1.0, float(np.max(np.abs(g_gen))))
        g_gen_fd = fd4_gradient(lambda v: eng_g.eval_S_grad_obs(v)[0], x_gen, eps=1e-5)
        S_ref2, g_ref2 = action_and_grad_2N2(pack_hermitian_4(eng_g.x_to_hs(x_gen), N_g), N_g)
        g_ref2_tr = eng_g.hs_to_x(unpack_hermitian_4(g_ref2, N_g))
        err_vs_fd_rel = float(np.max(np.abs(g_gen - g_gen_fd))) / g_scale
        err_vs_2n2_rel = float(np.max(np.abs(g_gen - g_ref2_tr))) / g_scale
        err_S_rel = abs(S_gen - S_ref2) / max(1.0, abs(S_ref2))
        _check(
            g_gen_norm > 1.0 and err_S_rel < 1e-13 and err_vs_2n2_rel < 1e-13 and err_vs_fd_rel < 1e-9,
            f"FastTracelessHMCEngine non-stationary gradient check failed at N={N_g}: fd={err_vs_fd_rel}, 2n2={err_vs_2n2_rel}",
        )
        nonstat_grad_checks[f"N={N_g}"] = {
            "grad_2norm_at_test_point": g_gen_norm,
            "rel_S_diff_vs_2N2": err_S_rel,
            "max_rel_grad_diff_vs_2N2": err_vs_2n2_rel,
            "max_rel_grad_diff_vs_FD4": err_vs_fd_rel,
        }
    _check(
        abs(hmc_eng_6.gram_ratio_lam4_over_lam1(x6_traceless) - full_crystals[6]["obs"]["lam4_over_lam1"]) < 1e-13,
        "FastTracelessHMCEngine Gram ratio helper mismatch at N=6",
    )

    ev4_tr, V4_tr = hmc_eng_4.traceless_hessian_spectrum(x4_traceless)
    ev6_tr, V6_tr = hmc_eng_6.traceless_hessian_spectrum(x6_traceless)

    # Eight disjoint-seed Euclidean HMC runs: cold + hot replica pair for each of the 4 (background, beta) points
    hmc_configs = [
        ("S^2_4", hmc_eng_4, x4_traceless, ev4_tr, V4_tr, 80.0,  202411, "cold", hess_s2_4_4pt["Xi_full"],  150, 150, 1600, 56, 0.11 / np.sqrt(80.0)),
        ("S^2_4", hmc_eng_4, x4_traceless, ev4_tr, V4_tr, 80.0,  202412, "hot",  hess_s2_4_4pt["Xi_full"],  150, 150, 1600, 56, 0.11 / np.sqrt(80.0)),
        ("S^2_4", hmc_eng_4, x4_traceless, ev4_tr, V4_tr, 200.0, 202413, "cold", hess_s2_4_4pt["Xi_full"],  150, 150, 1600, 52, 0.11 / np.sqrt(200.0)),
        ("S^2_4", hmc_eng_4, x4_traceless, ev4_tr, V4_tr, 200.0, 202414, "hot",  hess_s2_4_4pt["Xi_full"],  150, 150, 1600, 52, 0.11 / np.sqrt(200.0)),
        ("Phase_III_N6", hmc_eng_6, x6_traceless, ev6_tr, V6_tr, 100.0, 202415, "cold", hess_p3_6_base["Xi_full"], 100, 100, 400, 88, 0.085 / np.sqrt(100.0)),
        ("Phase_III_N6", hmc_eng_6, x6_traceless, ev6_tr, V6_tr, 100.0, 202416, "hot",  hess_p3_6_base["Xi_full"], 100, 100, 400, 88, 0.085 / np.sqrt(100.0)),
        ("Phase_III_N6", hmc_eng_6, x6_traceless, ev6_tr, V6_tr, 200.0, 202417, "cold", hess_p3_6_base["Xi_full"], 100, 100, 400, 96, 0.085 / np.sqrt(200.0)),
        ("Phase_III_N6", hmc_eng_6, x6_traceless, ev6_tr, V6_tr, 200.0, 202418, "hot",  hess_p3_6_base["Xi_full"], 100, 100, 400, 96, 0.085 / np.sqrt(200.0)),
    ]
    used_seeds = [cfg[6] for cfg in hmc_configs]
    _check(len(set(used_seeds)) == len(used_seeds), "HMC seeds must be strictly disjoint")

    hmc_records = []
    hmc_raw_outputs = []
    for label, eng, x_st, ev_t, V_t, beta_v, sd_v, st_mode, xi_ref, n_ad, n_th, n_pr, l_mid, eps0 in hmc_configs:
        out_hmc = run_adapted_euclidean_hmc(
            engine=eng,
            x_star=x_st,
            ev_traceless=ev_t,
            V_traceless=V_t,
            beta=beta_v,
            seed=sd_v,
            start_mode=st_mode,
            xi_1loop_ref=xi_ref,
            n_adapt=n_ad,
            n_therm_frozen=n_th,
            n_prod=n_pr,
            n_steps_mid=l_mid,
            eps_init=eps0,
            target_acc=0.88,
            n_blocks=20,
        )
        rec_hmc = out_hmc["record"]
        rec_hmc["background"] = label
        _check(0.70 <= rec_hmc["acceptance_rate"] <= 0.96, f"HMC acceptance out of range on {label} beta={beta_v} {st_mode}")
        _check(
            rec_hmc["omega_min_times_traj_time_mid"] >= 0.90 and rec_hmc["omega_min_times_traj_time_min"] >= 0.85,
            f"Trajectory too short for softest mode on {label} beta={beta_v}: "
            f"wt_mid={rec_hmc['omega_min_times_traj_time_mid']}, wt_min={rec_hmc['omega_min_times_traj_time_min']}",
        )
        _check(rec_hmc["creutz_z_score"] <= 2.0, f"Per-chain Creutz |z| > 2.0 on {label} beta={beta_v} {st_mode}: {rec_hmc['creutz_z_score']}")
        _check(rec_hmc["tau_int_slowest_monitored_effective"] < 10.0,
               f"Slowest mode poorly mixed on {label} beta={beta_v} {st_mode}: {rec_hmc['tau_int_slowest_monitored_effective']}")
        _check(rec_hmc["jackknife_block_length"] >= 9.0 * rec_hmc["tau_int_slowest_monitored_effective"],
               f"Jackknife block length < 9 * tau_slow on {label} beta={beta_v} {st_mode}")
        _check(rec_hmc["z_diff_vs_1loop"] <= 2.5, f"Xi_HMC deviates > 2.5 sigma from Xi_1loop on {label} beta={beta_v} {st_mode}")
        if st_mode == "hot":
            _check(rec_hmc["initial_beta_delta_S"] > 25.0, f"Hot start not genuinely overdispersed: {rec_hmc['initial_beta_delta_S']}")
        hmc_records.append(rec_hmc)
        hmc_raw_outputs.append(out_hmc)
        print(
            f"  [{label:12s} b={beta_v:3.0f} {st_mode:4s} s={sd_v}] "
            f"wt={rec_hmc['omega_min_times_traj_time_mid']:.3f}, acc={rec_hmc['acceptance_rate']:.3f}, "
            f"<e^-dH>={rec_hmc['creutz_exp_neg_dH_mean']:.4f}+-{rec_hmc['creutz_exp_neg_dH_se']:.4f} "
            f"(z={rec_hmc['creutz_z_score']:.2f}), "
            f"tau_slow={rec_hmc['tau_int_slowest_monitored_effective']:.2f} (blk={rec_hmc['jackknife_block_length']}), "
            f"<S>={rec_hmc['S_pure_mean']:.4f}, Xi={rec_hmc['Xi_HMC']:.4f}+-{rec_hmc['Xi_HMC_MCSE']:.4f}"
        )

    # Cold-vs-hot thermalization consistency & combined 40-block jackknife summary per (background, beta)
    replica_pair_summaries = []
    for idx_pair in range(0, len(hmc_records), 2):
        rc = hmc_records[idx_pair]
        rh = hmc_records[idx_pair + 1]
        _check(
            rc["background"] == rh["background"] and rc["beta"] == rh["beta"]
            and rc["start_mode"] == "cold" and rh["start_mode"] == "hot",
            "Mismatched cold/hot replica pair ordering",
        )
        z_s_cold_hot = abs(rc["S_pure_mean"] - rh["S_pure_mean"]) / max(
            np.sqrt(rc["S_pure_se"] ** 2 + rh["S_pure_se"] ** 2), 1e-15
        )
        z_xi_cold_hot = abs(rc["Xi_HMC"] - rh["Xi_HMC"]) / max(
            np.sqrt(rc["Xi_HMC_MCSE"] ** 2 + rh["Xi_HMC_MCSE"] ** 2), 1e-15
        )
        _check(z_s_cold_hot <= 2.5 and z_xi_cold_hot <= 2.5,
               f"Cold vs hot replica thermalization mismatch on {rc['background']} beta={rc['beta']}: zS={z_s_cold_hot}, zXi={z_xi_cold_hot}")
        o1_comb = np.concatenate([hmc_raw_outputs[idx_pair]["o1_samples"], hmc_raw_outputs[idx_pair + 1]["o1_samples"]])
        o2_comb = np.concatenate([hmc_raw_outputs[idx_pair]["o2_samples"], hmc_raw_outputs[idx_pair + 1]["o2_samples"]])
        xi_comb, se_comb, blk_comb = block_jackknife_xi(o1_comb, o2_comb, rc["beta"], n_blocks=40)
        z_comb_1loop = abs(xi_comb - rc["Xi_1loop_ref"]) / max(se_comb, 1e-15)
        in_win_comb = bool(0.349 <= xi_comb <= 0.72)
        _check(z_comb_1loop <= 2.0,
               f"Combined cold+hot Xi_HMC check failed on {rc['background']} beta={rc['beta']}: {xi_comb}+-{se_comb}")
        replica_pair_summaries.append({
            "background": rc["background"],
            "N": rc["N"],
            "beta": rc["beta"],
            "cold_seed": rc["seed"],
            "hot_seed": rh["seed"],
            "hot_initial_beta_delta_S": rh["initial_beta_delta_S"],
            "n_prod_combined": int(len(o1_comb)),
            "jackknife_blocks_combined": 40,
            "jackknife_block_length": blk_comb,
            "cold_vs_hot_S_pure_z_diff": float(z_s_cold_hot),
            "cold_vs_hot_Xi_z_diff": float(z_xi_cold_hot),
            "Xi_1loop_ref": rc["Xi_1loop_ref"],
            "Xi_HMC_combined": xi_comb,
            "Xi_HMC_MCSE_combined": se_comb,
            "z_diff_combined_vs_1loop": float(z_comb_1loop),
            "in_ew_stability_window_0p349_0p72": in_win_comb,
        })
        print(
            f"    => [Combined cold+hot {rc['background']:12s} b={rc['beta']:3.0f}]: "
            f"Xi_comb={xi_comb:.4f}+-{se_comb:.4f} (vs 1-loop {rc['Xi_1loop_ref']:.4f}: {z_comb_1loop:.2f} sigma; "
            f"cold-hot z_S={z_s_cold_hot:.2f}, z_Xi={z_xi_cold_hot:.2f})"
        )

    # Inverse-variance pooled Creutz diagnostic across all 8 disjoint chains (hard gate <= 2.0 sigma!)
    inv_vars = np.array([1.0 / (r["creutz_exp_neg_dH_se"] ** 2) for r in hmc_records], dtype=np.float64)
    c_means = np.array([r["creutz_exp_neg_dH_mean"] for r in hmc_records], dtype=np.float64)
    pooled_creutz_mean = float(np.sum(inv_vars * c_means) / np.sum(inv_vars))
    pooled_creutz_se = float(1.0 / np.sqrt(np.sum(inv_vars)))
    pooled_creutz_z = abs(pooled_creutz_mean - 1.0) / max(pooled_creutz_se, 1e-15)
    _check(
        pooled_creutz_z <= 2.0,
        f"8-chain pooled Creutz <exp(-dH)> = {pooled_creutz_mean}+-{pooled_creutz_se} exceeded 2.0 sigma (z={pooled_creutz_z})",
    )
    print(f"  [8-chain pooled Creutz]: <exp(-dH)> = {pooled_creutz_mean:.6f} +- {pooled_creutz_se:.6f} (|z| = {pooled_creutz_z:.3f} sigma <= 2.0)")

    # Certify zero C^2 overflow guard activations across all physics computations
    _check(
        OVERFLOW_GUARD_ACTIVATIONS == 0,
        f"Expected 0 overflow guard activations, got {OVERFLOW_GUARD_ACTIVATIONS}",
    )

    summary_gates = {
        "zero_overflow_guard_activations": (OVERFLOW_GUARD_ACTIVATIONS == 0),
        "all_full_4N2_crystals_N_in_5_6_7_8_9_10_12_locally_minimal": all(
            hess_p3_by_N[Nh]["n_negative_modes"] == 0 for Nh in (5, 6, 7, 8, 9, 10, 12)
        ),
        "palais_full_4N2_stationarity_verified_all_O2_N7_to_N28": all(
            r["palais_full_4N2_grad_inf_norm"] < 1e-10 for r in o2_ker4_records
        ),
        "all_s2_wigner6j_L2_signs_verified_up_to_N1000": all(
            (r["transverse_H4_L2_curvature"] > 0.0) == (r["N"] in (3, 4)) for r in s2_records
        ),
        "all_downward_pinched_N23_to_N12_nonzero_link_relax_verified": all(
            r["nonzero_u_1e_3_perturbation_abs_dE"] is not None and r["nonzero_u_1e_3_perturbation_abs_dE"] < 1e-11
            for r in downward_pinched_records
        ),
        "all_per_chain_and_pooled_creutz_z_le_2p0": (
            all(r["creutz_z_score"] <= 2.0 for r in hmc_records) and (pooled_creutz_z <= 2.0)
        ),
        "all_hmc_omega_t_mid_ge_0p90_and_min_ge_0p85": all(
            r["omega_min_times_traj_time_mid"] >= 0.90 and r["omega_min_times_traj_time_min"] >= 0.85
            for r in hmc_records
        ),
        "all_hmc_blocks_ge_nine_tau_slow": all(
            r["jackknife_block_length"] >= 9.0 * r["tau_int_slowest_monitored_effective"] for r in hmc_records
        ),
        "all_expected_collection_sizes_populated": (
            len(thm31a_records) == 7
            and len(o2_ker4_records) == 13
            and len(o2_bifurcation_records) == 5
            and len(downward_pinched_records) == 7
            and len(s2_records) == 14
            and len(ir_scan_records) == 3
            and len(hmc_records) == 8
            and len(replica_pair_summaries) == 4
        ),
    }
    all_passed = bool(all(summary_gates.values()))
    _check(all_passed, f"Summary verification gate failed: {summary_gates}")
    # Include the 2 final ASCII and CR checks below so recorded total matches final _N_CHECKS[0]
    final_check_count = int(_N_CHECKS[0]) + 2

    # -------------------------------------------------------------------------
    # Assemble Deterministic Timing-Free JSON Artifact
    # -------------------------------------------------------------------------
    results_payload = {
        "paper": "Paper XXIV (Part III, Monograph 4)",
        "script": "verify_z2_o2_crystal_reduction_and_higgs_xi.py",
        "parameters": {
            "k_spinor_qubits": 2,
            "spinor_dim": 4,
            "alpha": ALPHA_BASE,
            "c_F": CF_BASE,
            "d2_baseline": D2_BASE,
            "c2_overflow_guard_u_max": U_MAX,
            "overflow_guard_activations": int(OVERFLOW_GUARD_ACTIVATIONS),
            "max_alpha_x_observed": float(MAX_ALPHA_X_OBSERVED),
        },
        "foundational_crosschecks": {
            "chiral_2N2_vs_full_4N2_N5": {
                "abs_action_diff": err_S_2n2_4n2,
                "max_D2_spectrum_diff": err_spec_2n2_4n2,
                "max_analytic_grad_diff_vs_4N2": err_g_2n2_4n2,
                "max_analytic_grad_diff_vs_FD4": err_g_2n2_fd,
            },
            "o2_block_vs_full_4N2_N7": {
                "max_DK_spectrum_diff": err_o2_spec,
                "max_signed_charge_conjugation_matrix_diff": err_o2_cc_matrix,
                "max_o2_analytic_grad_diff_vs_FD4": err_o2_grad_fd,
            },
            "frobenius_fd_hessian_4pt_vs_2pt_S2_4_Xi_diff": hess_stencil_diff,
            "fast_traceless_hmc_engine_nonstationary_grad_checks": nonstat_grad_checks,
        },
        "theorem_3_1_z2_and_o2_reduction": {
            "u1_emergence_scope_note": (
                "Continuous axial U(1) symmetry is (N, d2)-dependent rather than an unconditional N=7 threshold: "
                "at d2 = 0.005 it is broken at N = 5, 6 and emerges at tested N in {7, 8, 9, 10, 12} (an observed "
                "coincidence with Paper XXIII's L=3 S^2_N tachyon onset), whereas at N = 6, d2 = 0.02 axial U(1) "
                "is already exact (residual <= 2.80e-12, symmetry orbit rank 44 = 6^2 + 8)."
            ),
            "gram_sector_crossover_note": (
                "Grouped by O(2) symmetry sector (z; x,y; w), all N >= 7 crystals decompose into "
                "one axial-z singlet, one transverse-xy doublet (|g_2 - g_3| ~ 1e-15), and one "
                "scalar-w singlet (carrying the +1 parity under K = (P D) o C). Along the sampled "
                "ker(D_K)=4 branch, the sector magnitudes traverse four ordering regimes: "
                "(i) g_z > g_xy > g_w for N in {7,8,9,10} (near-crossing g_z - g_xy = 7.87e-7 at N=10); "
                "(ii) g_xy > g_z > g_w at N=12; (iii) g_xy > g_w > g_z at N=14; and "
                "(iv) g_w > g_xy > g_z for sampled N in {16,18,20,22,23,24,28}."
            ),
            "multi_seed_4N2_census": multi_seed_census_by_N,
            "part_a_unconstrained_4N2_crystals": thm31a_records,
            "part_b_o2_irreducible_ker4_branch": o2_ker4_records,
            "part_b_large_N_z2_instability_and_hysteretic_coexistence": {
                "sampled_N_values": o2_sweep_Ns,
                "summary": (
                    "Smooth Z_2-preserving continuation maintains the Z_2-even irreducible ker(D_K)=4 O(2) "
                    "stationary branch across N in {7,8,9,10,12,14,16,18,20,22,23,24,28} (verified stationary in "
                    "full 4N^2 space via Palais symmetric criticality, |g_4N2|_inf < 1e-10). Within O(2), the "
                    "branch is locally minimal modulo 3 symmetries (0/3/(3N-4)) for N <= 22 (+3.2539 -> +0.1630) "
                    "and develops a single Z_2-odd negative mode (1/3/(3N-5)) between N = 22 and N = 23 (-0.081429 "
                    "at N=23, -0.297604 at N=24, -0.610495 at N=28). At N = 23, +-v_neg descent settles on an "
                    "intermediate unpinched ker(D_K)=4 Z_2-broken local-minimum pair (dE = -0.002678, r_J = 0.2468), "
                    "whereas at N = 24, 28 descent jumps across a finite distance onto pinched two-sheet ker(D_K)=8 "
                    "minima. Continuing the pinched ker(D_K)=8 branch downward from N=24 across all N in "
                    "{23,22,20,18,16,14,12} (with nonzero-link u=1e-3 relaxation verified at all 7 sizes) "
                    "demonstrates numerical two-branch coexistence within the O(2) subspace (consistent with "
                    "hysteresis; full-4N^2 transverse stability of the pinched branch is untested), with the "
                    "pinched ker(D_K)=8 branch lying below ker(D_K)=4 for all tested N >= 14 at fixed d2 = 0.005."
                ),
                "probes_N20_to_N28": o2_bifurcation_records,
                "downward_continued_pinched_ker8_branch_N23_to_N12": downward_pinched_records,
            },
        },
        "theorem_4_1_higgs_quartic_suppression": {
            "fixed_lambda_F_radial_sweep": fixed_lambda,
            "baseline_first_above_0p72_through_N1000": crossing,
            "baseline_Xi_breath_at_crossing": {str(n): radial_scan[n] for n in (crossing-1, crossing)},
            "large_N_and_stability_scope_note": (
                "At fixed d2 = 0.005, closed-form Xi_breath(S^2_N) rises monotonically from 0.323761 (N=3, below "
                "0.349) through 0.370387 (N=4) and 0.624762 (N=50) to 0.780163 (N=1000, above 0.72), remaining "
                "strictly bounded by Xi_CS < 1. Exact closed-form Wigner-6j evaluation of the transverse L = 2 "
                "quadrupole curvature confirms curv_L2 > 0 at N = 3, 4 and curv_L2 < 0 at all sampled N >= 5 up to "
                "N = 1000 (-2.120556 at N=5 to -490.465261 at N=1000); for S^2_N (N >= 5) and O(2) ker=4 saddles "
                "(N = 23, 24, 28), Xi_breath is a formal radial Rayleigh quotient rather than a stable-minimum "
                "susceptibility."
            ),
            "closed_form_fuzzy_sphere_S2_N": s2_records,
            "full_frobenius_fd_hessian_comparison": {
                "S2_4": hess_s2_4_4pt,
                "Phase_III_N5": hess_p3_by_N[5],
                "Phase_III_N6_baseline": hess_p3_6_base,
                "Phase_III_N7": hess_p3_by_N[7],
                "Phase_III_N8": hess_p3_by_N[8],
                "Phase_III_N9": hess_p3_by_N[9],
                "Phase_III_N10": hess_p3_by_N[10],
                "Phase_III_N12": hess_p3_by_N[12],
            },
            "Phase_III_N6_d2_IR_stability_and_BF_contrast": ir_scan_records,
        },
        "proposition_4_2_euclidean_hmc": {
            "electroweak_stability_window_part_II": [0.349, 0.72],
            "window_scope_note": (
                "Paper XXIV benchmark comparison interval [0.349, 0.72] motivated by Part II canonical-R_Z "
                "benchmarks (not an analytical vacuum-stability window proved in Papers XVI-XVIII): lower endpoint "
                "0.349 rounds Paper XVI/XVII canonical-R_Z=1.00 D2 Xi*=0.3499 (noting the radial-exchange refit "
                "0.3489 lies 1e-4 below 0.349), and round upper comparison endpoint 0.72 encloses canonical-rescaled "
                "D1 Xi*/R_Z=0.4664/0.67=0.6961 and Paper XVIII WH-HMC Xi_EXACT=0.4558+-0.0384 (within Paper XVIII's "
                "broader kappa_b scan reaching 0.7303). Membership in [0.349, 0.72] is strictly a finite-N result "
                "at N = 4, 6 (lambda_F = N/4, alpha*d2 = 0.005), recorded without a pass criterion, prior to fresh Part III continuum kinetic "
                "and threshold matching."
            ),
            "pooled_creutz_exp_neg_dH_mean": pooled_creutz_mean,
            "pooled_creutz_exp_neg_dH_se": pooled_creutz_se,
            "pooled_creutz_z_score": pooled_creutz_z,
            "methodology_and_scope_note": (
                "Each of the 4 (background, beta) points is sampled by two independent disjoint-seed Euclidean HMC "
                "replicas (1 cold start at x_* and 1 overdispersed hot start along physical Hessian modes) with "
                "target acceptance 0.88, strictly frozen step size during thermalization and production, long "
                "trajectories satisfying omega_min * t_mid >= 0.90 rad (omega_min * t_min >= 0.85 rad), and "
                "Madras-Sokal tau_int monitored across O_1, O_2, S_pure, fixed-frame softest-eigenvector projection "
                "q_soft, and gauge/SO(4)-invariant Gram ratio lambda_4/lambda_1 with jackknife blocks >= 9 * tau_slow. "
                "Because q_soft = v_min^T (x - x_*) is a fixed-frame coordinate projection sensitive to continuous "
                "SU(N) x SO(4) orbit drift, nonlinear broken-U(1) trough exploration at N = 6, beta = 100..200 is "
                "inferred from the Gaussian variance scale 1/(beta * lambda_min) ~ 0.34..0.68 vs ||h_*||_F^2 ~ 1.36 "
                "(rather than from unaligned q_soft autocorrelation alone), while Xi_full(h_*) is a basin-local "
                "1-loop saddle-point susceptibility saturated to Xi_breath / Xi_full = 99.9527% by the stiff radial "
                "breathing mode."
            ),
            "replica_pair_summaries": replica_pair_summaries,
            "runs": hmc_records,
        },
        "verification_summary": {
            "summary_gates": summary_gates,
            "all_checks_passed": all_passed,
            "total_runtime_checks_executed": final_check_count,
        },
        "all_checks_passed": all_passed,
    }

    out_path = Path(__file__).resolve().parent / "z2_o2_crystal_reduction_and_higgs_xi_results.json"
    json_text = json.dumps(results_payload, indent=2, ensure_ascii=True) + "\n"
    _check(all(ord(ch) < 128 for ch in json_text), "Non-ASCII character detected in JSON output")
    _check("\r" not in json_text, "CR character detected in JSON text")
    if _N_CHECKS[0] != final_check_count:
        raise RuntimeError(f"Runtime check count mismatch: recorded {final_check_count} vs actual {_N_CHECKS[0]}")
    with open(out_path, "w", encoding="ascii", newline="\n") as fp:
        fp.write(json_text)

    wall_s = time.perf_counter() - t_wall_start
    print("\n" + "=" * 78)
    print(
        f"ALL {_N_CHECKS[0]} VERIFICATION CHECKS PASSED "
        f"(overflow_guard_activations = {OVERFLOW_GUARD_ACTIVATIONS}, "
        f"max_alpha_x <= {fmt_up(MAX_ALPHA_X_OBSERVED)})"
    )
    print(f"Deterministic JSON written to: {out_path}")
    print(f"Wall-clock runtime (stdout only, excluded from JSON): {wall_s:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
