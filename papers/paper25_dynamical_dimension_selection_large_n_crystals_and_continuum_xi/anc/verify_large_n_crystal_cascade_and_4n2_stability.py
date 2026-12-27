#!/usr/bin/env python3
"""
Paper XXV (Part III, Monograph 5) -- Ancillary Verification Script 2:
Full-4N^2 Transverse Stability & Azimuthal Quadrupole Buckling,
One- and Two-Sided Inter-Brane-Stabilized Round Fuzzy 2-Sphere Stacks,
Large-N Equal-Split & Parabolic Dome-Profile Multi-Sheet Cascades (N = 7 -> 112),
and Asymptotic Spectral Dimension d_s(N), Xi_breath(N), & delta^2 Scaling.

Conventions (consistent with Papers XXII, XXIII, and XXIV):
  - k = 2 modular spinor register C^4 with Jordan-Wigner Clifford generators:
      gamma^1 = sigma_x (x) I_2,   gamma^2 = sigma_y (x) I_2,
      gamma^3 = sigma_z (x) sigma_x, gamma^4 = sigma_z (x) sigma_y,
      gamma_5 = sigma_z (x) sigma_z, Gamma^mu = i gamma^mu gamma_5.
  - Adjoint Kostant-Dirac operator on C^4 (x) M_N(C):
      D_K(h) = sum_{mu=1}^4 Gamma^mu (x) ad(h_mu),
      ad(h_mu)(X) = [h_mu, X] = (h_mu (x) I_N - I_N (x) h_mu^T) vec(X).
  - Pure spectral action (baseline alpha = 1.0, c_F = 0.25, d2 = 0.005):
      S_pure[D] = Tr(D^2 exp(alpha D^2)) / (4 N)
                  - (c_F / 4) ln det(D^2 + d2 I_{4 N^2}).

Verified Claims (Section 3, strictly scoped to tested N grids and partition families):
  1. Analytic Loewner-Daleckii-Krein & U(1)_axial Charge-Sector Hessian Cross-Checks:
     - Rank-truncated 4N^2 x 4N^2 Frobenius Hessian (|kappa| > 1e-15 max|kappa|, 3-node
       Gauss-Legendre quadrature for |Delta lam| <= 1e-3) vs 4-pt central FD at generic
       non-stationary N = 5 (< 1e-8) and 6-column 4-pt central FD spot check at N = 12 (< 1e-8).
     - U(1)_axial azimuthal charge-sector 4N^2 Frobenius Hessian (O(N^3) peak working
       storage via reusable sector buffers vs O(N^4) dense 4N^2 x 4N^2 storage, with
       Theta(N^6) dense GEMM sector-assembly arithmetic and O(N^4) sector eigensolves)
       R^{4N^2} = V_0 (+) (+)_{q=1}^N V_q (dim = (4N-2) + sum_{q=1}^N 2 M_q = 4N^2)
       cross-checked across all 196 eigenvalues at generic non-stationary N = 7
       (< 1e-11) and all 576 eigenvalues at stationary N = 12 (< 1e-11) against
       dense 4N^2 Loewner-DK, plus unit real charge-q eigenvector extraction vs
       4-pt central FD in R^{4N^2} (< 1e-8).
     - Chiral-(d x d) (3N - 1) x (3N - 1) O(2) Loewner Hessian (|kappa| > 1e-14 max|kappa|,
       3-node Gauss-Legendre quadrature for |Delta mu| <= 1e-4) vs 4-pt central FD (< 1e-8)
       and vs (2d x 2d) D_{K,C} Loewner Hessian (< 1e-10) at N = 9.
  2. Full-4N^2 Transverse Quotient Stability, Quadrupole Buckling & Two-Sided Dome Stacks:
     - Palais symmetric criticality (||grad_{4N^2}||_inf < 1e-11), continuous symmetry
       orbit nullity saturation n_0(H_{4N^2}) == dim O(h_*) (zero-mode threshold
       |lambda| <= 1e-5), and numerically verified strict local minimality modulo the
       continuous symmetry orbit (n_- == 0, transverse spectral gap lambda_{min,+} >= 0.07570)
       certified explicitly across 31 crystals (27 quotient local minima and 4 transverse
       saddles) from N = 12 (dim = 576) through N = 36 (dim = 5184):
         (a) Irreducible Z_2-even ker(D_K) = 4 crystals: full-4N^2 quotient local minima
             (n_0 = N^2 + 8) at N = 12, 14, 16; develops an azimuthal charge-q = 2
             transverse doublet tachyon (-0.172737) at N = 18 (and q = 1, 2 at N = 20)
             while remaining an O(2)-subspace quotient local minimum through N = 22.
         (b) Equal-split 2-sheet stacks (parallel S^2_{N/2,+} (+) S^2_{N/2,+} and
             opposite S^2_{N/2,+} (+) S^2_{N/2,-}): unbuckled coaxial round fuzzy
             2-sphere pairs (R^2_spread < 1e-12, Gram [g,g,g,0], n_0 = N^2 + 5) and
             numerically verified strict full-4N^2 local minima modulo continuous
             symmetries across N = 12, 14, 16, 18 (plus unequal 5+7 / Seed 23 at N = 12
             with S_pure = 43.2162933933). At N = 20 (10+10), intra-brane SO(3) -> O(2)
             cup buckling (sheet R^2_spread > 0.10, opposite r_J > 0.15) coincides with
             a full-4N^2 charge-q = 2 quadrupole tachyon (-0.063115 on parallel,
             -0.012120 on opposite; n_0 = 407 = 20^2 + 7), whereas asymmetric 2-sheet
             splits [9, 10] (N=19), [9, 11] (N=20), [10, 11] (N=21), and [10, 12] (N=22)
             are strict full-4N^2 local minima modulo the continuous symmetry orbit.
         (c) Tapered 3-sheet & 4-sheet coaxial round-S^2 dome stacks: two-sided
             inter-brane repulsion extends unbuckled round fuzzy 2-sphere stability
             (sheet R^2_spread < 1e-12, n_0 = N^2 + 7 - m) to inner spheres up to
             S^2_{17}, keeping 3-sheet domes [4,11,4] (N=19), [4,11,5] (N=20), [5,11,5]
             (N=21), [5,12,5] (N=22), [6,12,6] (N=24), [7,14,7] (N=28), [8,16,8] (N=32),
             [9,17,10] (N=36) and 4-sheet domes [3,9,9,3] (N=24), [3,11,11,3] (N=28),
             [3,13,13,3] (N=32) strictly locally minimal modulo continuous symmetries
             in full R^{4N^2} (n_- == 0).
     - Exact integer thresholds at d2 = 0.005: 1 -> 2 sheets at N = 12 (N=11 ker=4 < 5+6
       vs N=12 6+6 < ker=4); 2 -> 3 sheets over tested dome partitions at N = 22
       (N=21 [10,11] < [5,11,5] vs N=22 [5,12,5] < [10,12] < [11,11]).
  3. Large-N O(2) Phase Diagram, Equal-Split Cascade & Parabolic Dome Cascade (N = 7 -> 112):
     - Unpinched Z_2-even ker = 4 branch: O(2)-subspace quotient local minimum (0/3/(3N-4))
       for 7 <= N <= 22; 1st Z_2-odd spinodal at N = 23 (-0.081429) with n_- = 1 across
       23 <= N <= 32; S-shaped multistability across N = 32..34 (coexisting n_- = 1 lower
       and n_- = 2 upper unpinched roots at N = 32; genuine unpinched n_- = 2 saddle root
       at N = 33 with S_pure = 183.149464 reached past a continuation-dependent local TRF
       merit trap alongside continuation-relaxed [12, 9, 12] and true equal-split
       [11, 11, 11] 3-sheet O(2) quotient local minima; and n_- = 2 saddle at N = 34
       with min_Qeven = -0.488286), reaching n_- = 3 at N = 42..46.
     - Equal-split cascade ([N/m, ..., N/m], tested m in {1, 2, 3, 4}): inter-brane
       O(2) spinodal suppression keeps equal-split m = 2 an O(2) quotient local minimum
       (0/3/(3N-4)) through N = 88 before it becomes an O(2) saddle (1/3/(3N-5)) at
       N = 96 (-0.253071) and N = 104 (-0.321333); equal-split m = 3 (0/3/(3N-4) through
       N = 112) overtakes equal-split m = 2 in an O(2)-minimum-to-O(2)-minimum transition
       between N = 76 and N = 78..88 (and remains below the m = 2 saddle across jointly
       tested N <= 104), while equal-split m = 4 (0/3/(3N-4)) crosses below the m = 2
       stationary saddle energy at N = 104.
     - Tapered dome-profile cascade ([n_1, ..., n_m], tested m in {1..6}): 4D-ball
       cross-section tapering n(x_4) ~ R^2 - x_4^2 yields a 5-stage cascade over tested
       O(2) partitions: m* = 1 (7 <= N <= 11) -> m* = 2 (12 <= N <= 21) -> m* = 3
       (22 <= N <= 40) -> m* = 4 (48 <= N <= 88, breaking axial Z_2 link-reflection
       symmetry ||u - u[::-1]||/||u|| > 0.10 beyond N = 80 to remain an O(2) quotient
       local minimum) -> m* = 5 (96 <= N <= 112, [10,24,28,24,10] -> [12,28,32,28,12],
       O(2) quotient local minima 0/3/(3N-4) through N = 112). Every non-4N^2-tested
       point carries stability_scope = "O2_subspace_3Nm1_only_full_4N2_untested".
  4. Asymptotic Scaling, Spectral Dimension d_s(N), Xi(N), and delta^2 Scan:
     - R^2_mean(N) vs X_max(N)/(4 alpha) (< 0.15% relative error at N = 80), spectral
       gap lambda_{min,+}^2(N), S_pure(N)/N^2, inclusive d_s^{peak,inc}(N) (1.854 -> 2.801
       on equal-split; 1.854 -> 2.852 on 5-sheet dome and 2.858 on 6-sheet dome at N=112),
       zero-mode-excluded d_s^{noz}, IR-finite variance estimator d_s^{var,noz}(tau)
       (2.274 -> 3.110..3.155 on equal-split; 2.274 -> 3.361..3.401 on 5/6-sheet 4D-ball
       domes), and branch- & partition-insensitive Xi_breath(N) across equal-split AND
       dome branches (|Xi(eq_m=2) - Xi(eq_m=3)| < 2.0e-4 and max spread < 5.0e-4 across
       all 5 tested equal-split & dome branches m = 2..5 at N = 80).
     - delta^2 in {0.02, 0.01, 0.005, 0.002, 0.001}: spinodal near-invariance
       N_spinodal = [23, 23, 23, 23, 24] vs 1->2 coexistence shift
       N_coex^{(1->2)} = [9, 10, 12, 14, 18] over all integers ([10, 10, 12, 14, 18]
       over equal-split even N).
"""

import sys

sys.dont_write_bytecode = True

import os

# Pin single-threaded BLAS/OpenMP BEFORE importing numpy or scipy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import copy
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.linalg import eig_banded
from scipy.linalg.lapack import zhbevd
from scipy.optimize import brentq, least_squares, minimize, minimize_scalar, root


# =============================================================================
# 0. Strict -O-Safe Verification Helpers, Outward Rounding & C^2 Overflow Guard
# =============================================================================

_N_CHECKS = [0]


def _check(cond, msg):
    """Always-on verification gate (remains active under python -O)."""
    _N_CHECKS[0] += 1
    if not bool(cond):
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def log(msg):
    print(msg, flush=True)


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
        _check(Decimal(s) >= d, f"fmt_up outward-rounding violated: Decimal({s}) < {d}")
    return s


def verify_fmt_up_unit_test():
    for test_v in (0.0, 0.1, 0.09999999, 1.0e-15, 5.0e-324, 9.999e12):
        s = fmt_up(test_v, sig=3)
        with localcontext() as ctx:
            ctx.prec = 120
            _check(Decimal(s) >= Decimal.from_float(test_v), f"fmt_up unit test failed on {test_v}: {s}")
    _check(fmt_up(0.1, sig=3) == "1.01e-01", f"Expected fmt_up(0.1, 3) == '1.01e-01', got {fmt_up(0.1, 3)}")


U_MAX = 200.0
OVERFLOW_GUARD_ACTIVATIONS = 0
MAX_ALPHA_X_OBSERVED = 0.0


def exp_c2_triple(u, count_activation=True):
    """C^2-consistent exponential overflow guard above U_MAX = 200.0."""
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
    """Exact C^2-consistent jet (F, F', F'') of F(x) = x * exp_c2(alpha * x)."""
    x_arr = np.asarray(x, dtype=np.float64)
    u = alpha * x_arr
    e0, e1, e2 = exp_c2_triple(u, count_activation=count_activation)
    F0 = x_arr * e0
    F1 = e0 + u * e1
    F2 = 2.0 * alpha * e1 + (alpha * u) * e2
    return F0, F1, F2


def verify_c2_guard_unit_test():
    alpha_t = 1.0
    x_join = U_MAX / alpha_t
    eps_c = 1e-11
    f_m, fp_m, fpp_m = spectral_F_jet(np.array([x_join - eps_c]), alpha_t, count_activation=False)
    f_0, fp_0, fpp_0 = spectral_F_jet(np.array([x_join]), alpha_t, count_activation=False)
    f_p, fp_p, fpp_p = spectral_F_jet(np.array([x_join + eps_c]), alpha_t, count_activation=False)
    _check(abs(f_p[0] - f_m[0]) / f_0[0] < 1e-9, "C^2 guard F continuity failed")
    _check(abs(fp_p[0] - fp_m[0]) / fp_0[0] < 1e-9, "C^2 guard F' continuity failed")
    _check(abs(fpp_p[0] - fpp_m[0]) / fpp_0[0] < 1e-9, "C^2 guard F'' continuity failed")
    xt = 205.0
    h = 0.25
    pts = np.array([xt - 2.0 * h, xt - h, xt, xt + h, xt + 2.0 * h])
    fa, fpa, fppa = spectral_F_jet(pts, alpha_t, count_activation=False)
    fd1 = (-fa[4] + 8.0 * fa[3] - 8.0 * fa[1] + fa[0]) / (12.0 * h)
    fd2 = (-fpa[4] + 8.0 * fpa[3] - 8.0 * fpa[1] + fpa[0]) / (12.0 * h)
    _check(abs(fd1 - fpa[2]) / abs(fpa[2]) < 1e-13, "C^2 guard above-threshold F' consistency failed")
    _check(abs(fd2 - fppa[2]) / abs(fppa[2]) < 1e-13, "C^2 guard above-threshold F'' consistency failed")


# =============================================================================
# 1. Clifford Register (k = 2), 4N^2 / 2N^2 Engines & Wigner-6j S^2_m Curvature
# =============================================================================

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
I2 = np.eye(2, dtype=np.complex128)

GAMMA_1 = np.kron(SX, I2)
GAMMA_2 = np.kron(SY, I2)
GAMMA_3 = np.kron(SZ, SX)
GAMMA_4 = np.kron(SZ, SY)
GAMMA_5 = np.kron(SZ, SZ)

BIG_GAMMA = [1.0j * g @ GAMMA_5 for g in (GAMMA_1, GAMMA_2, GAMMA_3, GAMMA_4)]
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
    dS_dlam = 2.0 * lam * (F1 / (4.0 * N) - 0.25 * cF / (ev_D2 + d2))
    G_DK = (V * dS_dlam[None, :]) @ V.conj().T
    G8 = G_DK.reshape(4, N, N, 4, N, N)
    grad_hs = []
    for mu in range(4):
        C = np.einsum("pq,qklpij->ijkl", BIG_GAMMA[mu], G8)
        T1 = np.einsum("ijkj->ki", C)
        T2 = np.einsum("ijil->jl", C)
        G_mat = T1 - T2
        grad_hs.append(0.5 * (G_mat + G_mat.conj().T))
    return S, pack_hermitian_4(grad_hs, N), np.sort(ev_D2)


def build_M_chiral_2N2(hs, N):
    """Fast O(N^3) zero-kron 2N^2 x 2N^2 chirality off-diagonal block M = sum_mu B_mu (x) ad(h_mu)."""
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


def eval_2N2_chiral(x, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Exact 2N^2 chirality-block evaluation of S_pure, nabla_F S_pure, and half-spectrum of D_K^2."""
    hs = unpack_hermitian_4(x, N)
    M = build_M_chiral_2N2(hs, N)
    Hp = M @ M.conj().T
    Hp = 0.5 * (Hp + Hp.conj().T)
    evals, U = np.linalg.eigh(Hp)
    evals = np.maximum(evals, 0.0)
    F0, F1, _ = spectral_F_jet(evals, alpha=alpha)
    S = float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(evals + d2)))
    g_S = F1 / (2.0 * N) - 0.5 * cF / (evals + d2)

    W = (U * g_S[None, :]) @ (U.conj().T @ M)
    W6c = W.reshape(2, N, N, 2, N, N).conj()
    P1 = np.trace(W6c, axis1=2, axis2=5)
    P2 = np.trace(W6c, axis1=1, axis2=4)
    grad_hs = []
    for mu in range(4):
        G_mat = np.einsum("pq,piqk->ki", B_CHIRAL[mu], P1) - np.einsum("pq,pjql->jl", B_CHIRAL[mu], P2)
        grad_hs.append(G_mat + G_mat.conj().T)
    return S, pack_hermitian_4(grad_hs, N), evals


def action_and_grad_2N2(x, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    S, g, _ = eval_2N2_chiral(x, N, alpha=alpha, cF=cF, d2=d2)
    return S, g


def cg_newton_lbfgsb_optimize(fun_grad, x_init, args=(), gtol_lbfgs=1e-11, polish_gtol=1e-12, max_outer=4):
    """Two-stage L-BFGS-B + matrix-free damped CG-Newton polish + L-BFGS-B certification."""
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

    return minimize(
        fun_grad,
        x,
        args=args,
        method="L-BFGS-B",
        jac=True,
        options={"gtol": gtol_lbfgs, "ftol": 0.0, "maxiter": 300, "maxcor": 35},
    )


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


def symmetry_orbit_rank(hs, N, return_basis=True):
    """Exact rank (and optional orthonormal basis) of the continuous symmetry tangent space in R^{4N^2}."""
    IN = np.eye(N, dtype=np.complex128)
    vecs = []
    for mu in range(4):
        d_hs = [np.zeros((N, N), dtype=np.complex128) for _ in range(4)]
        d_hs[mu] = IN
        vecs.append(pack_hermitian_4(d_hs, N))
    for T in build_traceless_hermitian_basis(N):
        d_hs = [1.0j * (T @ hs[mu] - hs[mu] @ T) for mu in range(4)]
        vecs.append(pack_hermitian_4(d_hs, N))
    for p in range(4):
        for q in range(p + 1, 4):
            d_hs = [np.zeros((N, N), dtype=np.complex128) for _ in range(4)]
            d_hs[p] = hs[q].copy()
            d_hs[q] = -hs[p].copy()
            vecs.append(pack_hermitian_4(d_hs, N))
    T_mat = np.column_stack(vecs)
    if return_basis:
        U_sym, s_sym, _ = np.linalg.svd(T_mat, full_matrices=False)
        keep = s_sym > 1e-8 * s_sym[0]
        return int(np.sum(keep)), U_sym[:, keep]
    ev_gram = np.linalg.eigvalsh(T_mat.T @ T_mat)
    return int(np.sum(ev_gram > 1e-14 * max(float(ev_gram[-1]), 1e-30))), None


_W6J_FACT = [1]
for _fi in range(1, 256):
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
            _W6J_FACT[t - a1] * _W6J_FACT[t - a2] * _W6J_FACT[t - a3]
            * _W6J_FACT[t - a4] * _W6J_FACT[b1 - t] * _W6J_FACT[b2 - t] * _W6J_FACT[b3 - t]
        )
        term = Fraction(_W6J_FACT[t + 1], den)
        s = s + term if t % 2 == 0 else s - term
    if s == 0:
        return 0.0
    pref = _delta_sq(t1, t2, t3) * _delta_sq(t1, t5, t6) * _delta_sq(t4, t2, t6) * _delta_sq(t4, t5, t3)
    val = math.sqrt(float(s * s * pref))
    return val if s > 0 else -val


def s2_isolated_stationary_and_L2_curvature(m_sheet, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Exact isolated fuzzy 2-sphere S^2_m stationary radius r_* and transverse L = 2 Wigner-6j curvature."""
    eig_mult = {}
    for L in range(m_sheet):
        e1 = float(L * L)
        eig_mult[e1] = eig_mult.get(e1, 0) + 4 * (L + 1)
        if L >= 1:
            e2 = float((L + 1) * (L + 1))
            eig_mult[e2] = eig_mult.get(e2, 0) + 4 * L
    u_vals = np.array(sorted(eig_mult.keys()), dtype=np.float64)
    w_mult = np.array([eig_mult[v] for v in u_vals], dtype=np.float64)

    def rad_stat(r):
        x = (r * r) * u_vals
        _, F1, _ = spectral_F_jet(x, alpha=alpha, count_activation=False)
        return float(np.sum(w_mult * x * F1) / (4.0 * m_sheet) - 0.25 * cF * np.sum(w_mult * x / (x + d2)))

    r_lo = 0.05 / float(m_sheet)
    r_hi = 2.0 * float(np.sqrt(np.log(float(m_sheet)) + 1.0)) / float(m_sheet)
    r_star = float(brentq(rad_stat, r_lo, r_hi, xtol=1e-15, rtol=1e-15))
    x = (r_star * r_star) * u_vals
    F0, _, _ = spectral_F_jet(x, alpha=alpha, count_activation=False)
    S_iso = float(np.sum(w_mult * F0) / (4.0 * m_sheet) - 0.25 * cF * np.sum(w_mult * np.log(x + d2)))

    tot_L2 = 0.0
    L = 2
    for l_orb in range(m_sheet):
        j_l = (1,) if l_orb == 0 else (2 * l_orb - 1, 2 * l_orb + 1)
        for lp in range(max(0, l_orb - L), min(m_sheet - 1, l_orb + L) + 1):
            if (L + l_orb + lp) % 2 == 0:
                continue
            v_orb = _wigner6j_2(m_sheet - 1, 2 * lp, m_sheet - 1, 2 * l_orb, m_sheet - 1, 2 * L)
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
                    x_ev = r_star * float(d_l)
                    y_ev = -r_star * float(d_lp)
                    if d_l + d_lp == 0:
                        u_ev = x_ev * x_ev
                        _, F1_u, F2_u = spectral_F_jet(u_ev, alpha=alpha, count_activation=False)
                        fp_u = float(F1_u) / (4.0 * m_sheet) - 0.25 * cF / (u_ev + d2)
                        fpp_u = float(F2_u) / (4.0 * m_sheet) + 0.25 * cF / ((u_ev + d2) ** 2)
                        g_div = 2.0 * fp_u + 4.0 * u_ev * fpp_u
                    else:
                        ux, uy = x_ev * x_ev, y_ev * y_ev
                        _, F1_x, _ = spectral_F_jet(ux, alpha=alpha, count_activation=False)
                        _, F1_y, _ = spectral_F_jet(uy, alpha=alpha, count_activation=False)
                        gx = 2.0 * x_ev * (float(F1_x) / (4.0 * m_sheet) - 0.25 * cF / (ux + d2))
                        gy = 2.0 * y_ev * (float(F1_y) / (4.0 * m_sheet) - 0.25 * cF / (uy + d2))
                        g_div = (gx - gy) / (x_ev - y_ev)
                    tot_L2 += 2.0 * so * A_orb * g_div
    return r_star, S_iso, float(tot_L2)


# =============================================================================
# 2. Exact Block & Pentadiagonal Banded O(2) Engines + Analytic Loewner Hessians
# =============================================================================

def o2_theta_to_hs(theta, N):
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


def o2_center_theta(theta, N):
    u = theta[: N - 1].copy()
    z = theta[N - 1 : 2 * N - 1] - np.mean(theta[N - 1 : 2 * N - 1])
    w = theta[2 * N - 1 : 3 * N - 1] - np.mean(theta[2 * N - 1 : 3 * N - 1])
    return np.concatenate([u, z, w])


def o2_j_z2(theta, N):
    tc = o2_center_theta(theta, N)
    u = tc[: N - 1]
    z = tc[N - 1 : 2 * N - 1]
    w = tc[2 * N - 1 : 3 * N - 1]
    return np.concatenate([u[::-1], -z[::-1], w[::-1]])


def o2_rotate_zw(theta, N, phi):
    u = theta[: N - 1]
    z = theta[N - 1 : 2 * N - 1]
    w = theta[2 * N - 1 : 3 * N - 1]
    c = float(np.cos(phi))
    s = float(np.sin(phi))
    return np.concatenate([u, c * z + s * w, -s * z + c * w])


def o2_so2_invariant_z2_residual(theta, N):
    tc = o2_center_theta(theta, N)
    c2 = o2_j_z2(tc, N)
    z1, w1 = tc[N - 1 : 2 * N - 1], tc[2 * N - 1 : 3 * N - 1]
    z2, w2 = c2[N - 1 : 2 * N - 1], c2[2 * N - 1 : 3 * N - 1]
    A = float(np.dot(z1, z2) + np.dot(w1, w2))
    B = float(np.dot(z1, w2) - np.dot(w1, z2))
    phi_star = float(np.arctan2(B, A))
    return float(np.linalg.norm(tc - o2_rotate_zw(c2, N, phi_star)) / max(float(np.linalg.norm(tc)), 1e-30))


def o2_symmetry_nullspace_check(H_o2, theta, N):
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
    return rank, float(np.linalg.norm(H_o2 @ Q_s, "fro"))


def z2_even_orthonormal_basis(N):
    m = 3 * N - 1
    B = np.zeros((m, m), dtype=np.float64)
    for j in range(m):
        e = np.zeros(m, dtype=np.float64)
        e[j] = 1.0
        ec = o2_center_theta(e, N)
        B[:, j] = 0.5 * (ec + o2_j_z2(ec, N))
    U, s, _ = np.linalg.svd(B, full_matrices=False)
    return U[:, s > 1e-10]


def init_o2_seed(N, z2_symmetric=True, rng_seed=0):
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
    u_p = theta_prev[: N_prev - 1]
    z_p = theta_prev[N_prev - 1 : 2 * N_prev - 1]
    w_p = theta_prev[2 * N_prev - 1 : 3 * N_prev - 1]
    xn_p = np.linspace(-1.0, 1.0, N_prev)
    xn_n = np.linspace(-1.0, 1.0, N_new)
    xe_p = np.linspace(-1.0, 1.0, N_prev - 1)
    xe_n = np.linspace(-1.0, 1.0, N_new - 1)
    u_n = np.interp(xe_n, xe_p, u_p)
    u_n = 0.5 * (u_n + u_n[::-1])
    z_n = np.interp(xn_n, xn_p, z_p)
    z_n = 0.5 * (z_n - z_n[::-1])
    w_n = np.interp(xn_n, xn_p, w_p)
    w_n = 0.5 * (w_n + w_n[::-1])
    z_n -= np.mean(z_n)
    w_n -= np.mean(w_n)
    return np.concatenate([u_n, z_n, w_n])


def continue_o2_asymmetric(theta_prev, N_prev, N_new, preserve_pinched_zero=True):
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


class O2BlockDiracEngine:
    """
    Exact conserved-charge C = (i - k) + d_s block decomposition of D_K for O(2).
    Also provides an (i + k)-interleaved pentadiagonal H_+ = M_C M_C^H solver
    using LAPACK eig_banded in O(N^2) per block for fast large-N optimization.
    """

    def __init__(self, N):
        self.N = N
        self.blocks = []
        self.banded_pos_blocks = []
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

            n0, n1 = len(i0), len(i1)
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
            blk_dict = {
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
            }
            self.blocks.append(blk_dict)

            if m >= 0:
                keys0 = 2 * i0 - (m + 1)
                keys1 = 2 * i1 - m
                perm = np.argsort(np.concatenate([keys0, keys1]))
                d = n0 + n1
                sec = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])[perm]
                ii = np.concatenate([i0, i1])[perm]
                kk = np.concatenate([k0, k1])[perm]
                z_sgn = np.where(sec == 0, -1.0, +1.0)
                u_idx = np.empty(max(0, d - 1), dtype=np.int64)
                u_coeff = np.empty(max(0, d - 1), dtype=np.complex128)
                for t in range(d - 1):
                    if sec[t] == 1 and sec[t + 1] == 0:
                        _check(ii[t + 1] - 1 == ii[t] and kk[t + 1] == kk[t], "Interleaved e1 index mismatch")
                        u_idx[t] = ii[t]
                        u_coeff[t] = -1.0j
                    else:
                        _check(
                            sec[t] == 0 and sec[t + 1] == 1 and ii[t] == ii[t + 1] and kk[t] + 1 == kk[t + 1],
                            "Interleaved e2 index mismatch",
                        )
                        u_idx[t] = kk[t]
                        u_coeff[t] = +1.0j
                self.banded_pos_blocks.append({
                    "C": float(m) + 0.5,
                    "d": d,
                    "ii": ii,
                    "kk": kk,
                    "z_sgn": z_sgn,
                    "u_idx": u_idx,
                    "u_coeff": u_coeff,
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

    def verify_charge_conjugation_matrix_identity(self, theta):
        N = self.N
        u, z, w = theta[: N - 1], theta[N - 1 : 2 * N - 1], theta[2 * N - 1 : 3 * N - 1]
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

    def eval_action_grad_eigs_dense_ref(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        """Reference dense C > 0 block evaluation (used to cross-check pentadiagonal eig_banded)."""
        N = self.N
        u, z, w = theta[: N - 1], theta[N - 1 : 2 * N - 1], theta[2 * N - 1 : 3 * N - 1]
        gu = np.zeros(N - 1, dtype=np.float64)
        gz = np.zeros(N, dtype=np.float64)
        gw = np.zeros(N, dtype=np.float64)
        S_tot = 0.0
        half_eigs = []
        for blk in self.blocks:
            if blk["C"] <= 0.0:
                continue
            MC = self.build_MC(blk, u, z, w)
            Hp = MC @ MC.conj().T
            Hp = 0.5 * (Hp + Hp.conj().T)
            evals, U = np.linalg.eigh(Hp)
            evals = np.maximum(evals, 0.0)
            half_eigs.append(evals)
            F0, F1, _ = spectral_F_jet(evals, alpha=alpha)
            S_tot += 2.0 * float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(evals + d2)))
            g_eig = 2.0 * (F1 / (2.0 * N) - 0.5 * cF / (evals + d2))
            WC = (U * g_eig[None, :]) @ (U.conj().T @ MC)
            n0, n1 = blk["n0"], blk["n1"]
            if n0 > 0:
                i0, k0 = blk["i0"], blk["k0"]
                d0_diag = np.diag(WC)[:n0]
                rw, rz = -2.0 * np.real(d0_diag), -2.0 * np.imag(d0_diag)
                np.add.at(gw, i0, rw); np.add.at(gw, k0, -rw)
                np.add.at(gz, i0, rz); np.add.at(gz, k0, -rz)
            if n1 > 0:
                i1, k1 = blk["i1"], blk["k1"]
                d1_diag = np.diag(WC)[n0:]
                rw, rz = -2.0 * np.real(d1_diag), +2.0 * np.imag(d1_diag)
                np.add.at(gw, i1, rw); np.add.at(gw, k1, -rw)
                np.add.at(gz, i1, rz); np.add.at(gz, k1, -rz)
            if len(blk["e1_a"]) > 0:
                a, b = blk["e1_a"], n0 + blk["e1_b"]
                np.add.at(gu, blk["e1_u"], -2.0 * (np.imag(WC[b, a]) + np.imag(WC[a, b])))
            if len(blk["e2_a"]) > 0:
                a, b = blk["e2_a"], n0 + blk["e2_b"]
                np.add.at(gu, blk["e2_u"], +2.0 * (np.imag(WC[b, a]) + np.imag(WC[a, b])))
        return float(S_tot), np.concatenate([gu, gz, gw]), np.repeat(np.concatenate(half_eigs), 2)

    def eval_action_grad_eigs(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        """
        Exact pentadiagonal banded evaluation of S_pure, nabla_theta S_pure, and 2N^2 half-spectrum,
        with exact connected-component splitting across pinched zero links u_p == 0 (closed-form
        1x1 and 2x2 sub-chains + divide-and-conquer LAPACK zhbevd on sub-chains of size >= 3).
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
        ab_buf = np.empty((3, max(2, 2 * N)), dtype=np.complex128, order="F")
        G0_buf = np.empty(max(2, 2 * N), dtype=np.float64)
        G1_buf = np.empty(max(2, 2 * N), dtype=np.complex128)
        G2_buf = np.empty(max(2, 2 * N), dtype=np.complex128)
        ev_blk_buf = np.empty(max(2, 2 * N), dtype=np.float64)

        for blk in self.banded_pos_blocks:
            d = blk["d"]
            ii, kk = blk["ii"], blk["kk"]
            z_sgn = blk["z_sgn"]
            diag_m = -(w[ii] - w[kk]) + 1.0j * z_sgn * (z[ii] - z[kk])
            if d == 1:
                ev0 = float(np.real(diag_m[0] * np.conj(diag_m[0])))
                ev = np.array([ev0], dtype=np.float64)
                half_eigs.append(ev)
                F0, F1, _ = spectral_F_jet(ev, alpha=alpha)
                S_tot += 2.0 * float(F0[0] / (2.0 * N) - 0.5 * cF * np.log(ev0 + d2))
                ge = 2.0 * float(F1[0] / (2.0 * N) - 0.5 * cF / (ev0 + d2))
                wc0 = ge * diag_m[0]
                rw0 = -2.0 * float(np.real(wc0))
                rz0 = 2.0 * float(z_sgn[0] * np.imag(wc0))
                gw[ii[0]] += rw0
                gw[kk[0]] -= rw0
                gz[ii[0]] += rz0
                gz[kk[0]] -= rz0
                continue

            sub_m = blk["u_coeff"] * u[blk["u_idx"]]
            sub_abs2 = np.real(sub_m * np.conj(sub_m))
            hp_diag = np.real(diag_m * np.conj(diag_m))
            hp_diag[:-1] += sub_abs2
            hp_diag[1:] += sub_abs2
            hp_sup1 = diag_m[:-1] * np.conj(sub_m) + sub_m * np.conj(diag_m[1:])
            hp_sup2 = (sub_m[:-1] * np.conj(sub_m[1:])) if d >= 3 else None

            zpos = np.flatnonzero(sub_m == 0.0)
            cuts = (0, d) if len(zpos) == 0 else ([0] + (zpos + 1).tolist() + [d])

            G0 = G0_buf[:d]
            G1 = G1_buf[: d - 1]
            G1.fill(0.0)
            G2 = G2_buf[: max(0, d - 2)]
            G2.fill(0.0)
            ev_blk = ev_blk_buf[:d]
            chunk_Us = []

            for idx_c in range(len(cuts) - 1):
                s0, s1 = cuts[idx_c], cuts[idx_c + 1]
                dc = s1 - s0
                if dc == 1:
                    ev_blk[s0] = max(0.0, float(hp_diag[s0]))
                    chunk_Us.append((s0, s1, None))
                elif dc == 2:
                    a0, a1 = float(hp_diag[s0]), float(hp_diag[s0 + 1])
                    b0 = complex(hp_sup1[s0])
                    b2 = float(np.real(b0 * np.conj(b0)))
                    tr = 0.5 * (a0 + a1)
                    rt = math.sqrt(max(0.0, 0.25 * ((a0 - a1) ** 2) + b2))
                    l0, l1 = max(0.0, tr - rt), max(0.0, tr + rt)
                    ev_blk[s0], ev_blk[s0 + 1] = l0, l1
                    if b2 < 1e-30:
                        U2 = (
                            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
                            if a0 <= a1
                            else np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
                        )
                    else:
                        if a0 >= a1:
                            v0, v1 = -b0, complex(a0 - l0)
                        else:
                            v0, v1 = complex(l0 - a1), np.conj(b0)
                        nrm = math.sqrt(float(np.real(v0 * np.conj(v0) + v1 * np.conj(v1))))
                        v0 /= nrm
                        v1 /= nrm
                        U2 = np.array([[v0, -np.conj(v1)], [v1, np.conj(v0)]], dtype=np.complex128)
                    chunk_Us.append((s0, s1, U2))
                else:
                    ab = ab_buf[:, :dc]
                    ab[0, :2] = 0.0
                    ab[0, 2:] = hp_sup2[s0 : s1 - 2]
                    ab[1, 0] = 0.0
                    ab[1, 1:] = hp_sup1[s0 : s1 - 1]
                    ab[2, :] = hp_diag[s0:s1]
                    ev_c, U_c, info = zhbevd(ab, compute_v=1, lower=0, overwrite_ab=1)
                    if info != 0:
                        raise RuntimeError(f"VERIFICATION FAILED: LAPACK zhbevd failed with info={info}")
                    ev_blk[s0:s1] = np.maximum(ev_c, 0.0)
                    chunk_Us.append((s0, s1, U_c))

            ev_copy = ev_blk.copy()
            half_eigs.append(ev_copy)
            F0, F1, _ = spectral_F_jet(ev_copy, alpha=alpha)
            S_tot += 2.0 * float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(ev_copy + d2)))
            g_eig_all = 2.0 * (F1 / (2.0 * N) - 0.5 * cF / (ev_copy + d2))

            for s0, s1, U_c in chunk_Us:
                dc = s1 - s0
                if dc == 1:
                    G0[s0] = g_eig_all[s0]
                else:
                    Uw = U_c * g_eig_all[None, s0:s1]
                    G0[s0:s1] = np.real(np.sum(Uw * np.conj(U_c), axis=1))
                    G1[s0 : s1 - 1] = np.sum(Uw[:-1, :] * np.conj(U_c[1:, :]), axis=1)
                    if dc >= 3:
                        G2[s0 : s1 - 2] = np.sum(Uw[:-2, :] * np.conj(U_c[2:, :]), axis=1)

            wc_diag = G0 * diag_m
            wc_diag[:-1] += G1 * sub_m
            wc_diag[1:] += np.conj(G1) * sub_m

            wc_edge = (G0[:-1] + G0[1:]) * sub_m + G1 * diag_m[1:] + np.conj(G1) * diag_m[:-1]
            if d >= 3:
                wc_edge[:-1] += G2 * sub_m[1:]
                wc_edge[1:] += np.conj(G2) * sub_m[:-1]

            rw = -2.0 * np.real(wc_diag)
            rz = 2.0 * z_sgn * np.imag(wc_diag)
            gw += np.bincount(ii, weights=rw, minlength=N) - np.bincount(kk, weights=rw, minlength=N)
            gz += np.bincount(ii, weights=rz, minlength=N) - np.bincount(kk, weights=rz, minlength=N)
            gu += np.bincount(
                blk["u_idx"],
                weights=(2.0 * np.imag(blk["u_coeff"]) * np.imag(wc_edge)),
                minlength=N - 1,
            )

        return float(S_tot), np.concatenate([gu, gz, gw]), np.repeat(np.concatenate(half_eigs), 2)

    def action_and_grad(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        S, g, _ = self.eval_action_grad_eigs(theta, alpha=alpha, cF=cF, d2=d2)
        return S, g


def exact_loewner_dk_hessian_4N2(x, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Analytic 4N^2 x 4N^2 Frobenius Hessian of S_pure[D_K(x)] using rank-truncated
    Loewner eigendecomposition of Phi^{[1]}(lam_a, lam_b) (|kappa| > 1e-15 * max|kappa|,
    with 3-node Gauss-Legendre quadrature for |lam_a - lam_b| <= 1e-3) and GEMM contractions.
    """
    hs = unpack_hermitian_4(x, N)
    DK = build_DK_4N2(hs)
    lam, V = np.linalg.eigh(DK)

    def phi_p(l_arr):
        u = l_arr * l_arr
        _, F1, _ = spectral_F_jet(u, alpha=alpha, count_activation=False)
        return 2.0 * l_arr * (F1 / (4.0 * N) - 0.25 * cF / (u + d2))

    def phi_pp(l_arr):
        u = l_arr * l_arr
        _, F1, F2 = spectral_F_jet(u, alpha=alpha, count_activation=False)
        g = F1 / (4.0 * N) - 0.25 * cF / (u + d2)
        gp = F2 / (4.0 * N) + 0.25 * cF / ((u + d2) ** 2)
        return 2.0 * g + 4.0 * u * gp

    diff = lam[:, None] - lam[None, :]
    mid = 0.5 * (lam[:, None] + lam[None, :])
    mask = np.abs(diff) > 1e-3
    s_gl = 0.5 * np.sqrt(3.0 / 5.0)
    gl3 = (5.0 * phi_pp(mid - s_gl * diff) + 8.0 * phi_pp(mid) + 5.0 * phi_pp(mid + s_gl * diff)) / 18.0
    Phi = np.where(mask, (phi_p(lam[:, None]) - phi_p(lam[None, :])) / np.where(mask, diff, 1.0), gl3)
    Phi = 0.5 * (Phi + Phi.T)
    kap, Uphi = np.linalg.eigh(Phi)
    keep = np.abs(kap) > 1e-15 * np.max(np.abs(kap))
    kap = kap[keep]
    Uphi = Uphi[:, keep]

    dim1 = N * N
    dim_mid = 16 * dim1
    B_mat = np.zeros((dim1, N, N), dtype=np.complex128)
    for k in range(dim1):
        v = np.zeros(4 * dim1, dtype=np.float64)
        v[k] = 1.0
        B_mat[k] = unpack_hermitian_4(v, N)[0]
    B_flat = B_mat.reshape(dim1, dim1)

    H_blocks = [[np.zeros((dim1, dim1), dtype=np.complex128) for _ in range(4)] for _ in range(4)]
    for s in range(len(kap)):
        ks = float(kap[s])
        q = Uphi[:, s]
        Qs = (V * q[None, :]) @ V.conj().T
        Q6 = Qs.reshape(4, N, N, 4, N, N)
        Gs = [np.einsum("pr,rijqkl->pijqkl", BIG_GAMMA[mu], Q6) for mu in range(4)]

        R_LL = [np.ascontiguousarray(G.transpose(1, 4, 0, 3, 2, 5).reshape(dim1, dim_mid)) for G in Gs]
        L_LL = [np.ascontiguousarray(G.transpose(4, 1, 3, 0, 5, 2).reshape(dim1, dim_mid)) for G in Gs]
        L_RR = [np.ascontiguousarray(G.transpose(2, 5, 0, 3, 1, 4).reshape(dim1, dim_mid)) for G in Gs]
        R_RR = [np.ascontiguousarray(G.transpose(2, 5, 3, 0, 4, 1).reshape(dim1, dim_mid)) for G in Gs]
        R_LR = [np.ascontiguousarray(G.transpose(1, 5, 0, 3, 2, 4).reshape(dim1, dim_mid)) for G in Gs]
        L_LR = [np.ascontiguousarray(G.transpose(4, 2, 3, 0, 5, 1).reshape(dim1, dim_mid)) for G in Gs]
        L_RL = [np.ascontiguousarray(G.transpose(2, 4, 0, 3, 1, 5).reshape(dim1, dim_mid)) for G in Gs]
        R_RL = [np.ascontiguousarray(G.transpose(5, 1, 3, 0, 4, 2).reshape(dim1, dim_mid)) for G in Gs]

        for mu in range(4):
            for nu in range(mu, 4):
                m_ll = (L_LL[nu] @ R_LL[mu].T).reshape(N, N, N, N).transpose(0, 2, 3, 1)
                m_rr = (L_RR[mu] @ R_RR[nu].T).reshape(N, N, N, N).transpose(0, 3, 2, 1)
                m_lr = (L_LR[nu] @ R_LR[mu].T).reshape(N, N, N, N).transpose(0, 2, 1, 3)
                m_rl = (L_RL[mu] @ R_RL[nu].T).reshape(N, N, N, N).transpose(0, 2, 1, 3)
                H_blocks[mu][nu] += ks * (m_ll + m_rr - m_lr - m_rl).reshape(dim1, dim1)

    H_full = np.zeros((4 * dim1, 4 * dim1), dtype=np.float64)
    for mu in range(4):
        for nu in range(mu, 4):
            blk = np.real(B_flat @ H_blocks[mu][nu] @ B_flat.T)
            H_full[mu * dim1 : (mu + 1) * dim1, nu * dim1 : (nu + 1) * dim1] = blk
            if mu != nu:
                H_full[nu * dim1 : (nu + 1) * dim1, mu * dim1 : (mu + 1) * dim1] = blk.T
    return 0.5 * (H_full + H_full.T), int(len(kap))


def directional_fd4_curvature_4N2(x, v_unit, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, eps=1e-4):
    """4-pt central finite-difference directional second derivative v^T H_{4N^2} v in R^{4N^2}."""
    v_n = float(np.linalg.norm(v_unit))
    _check(abs(v_n - 1.0) < 1e-13, f"directional_fd4_curvature_4N2 requires unit vector, got norm {v_n}")
    _, gp1 = action_and_grad_2N2(x + eps * v_unit, N, alpha=alpha, cF=cF, d2=d2)
    _, gm1 = action_and_grad_2N2(x - eps * v_unit, N, alpha=alpha, cF=cF, d2=d2)
    _, gp2 = action_and_grad_2N2(x + 2.0 * eps * v_unit, N, alpha=alpha, cF=cF, d2=d2)
    _, gm2 = action_and_grad_2N2(x - 2.0 * eps * v_unit, N, alpha=alpha, cF=cF, d2=d2)
    hv_fd4 = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps)
    return float(np.dot(v_unit, hv_fd4))


_CHARGE_SECTOR_PLAN_CACHE = {}
_O2_BHESS_INC_CACHE = {}


def _get_charge_sector_plan(N_int, eng):
    if N_int in _CHARGE_SECTOR_PLAN_CACHE:
        return _CHARGE_SECTOR_PLAN_CACHE[N_int]

    spin_order = [0, 3, 1, 2]
    Gp_ord = (0.5 * (BIG_GAMMA[0] + 1.0j * BIG_GAMMA[1]))[np.ix_(spin_order, spin_order)]
    Gm_ord = (0.5 * (BIG_GAMMA[0] - 1.0j * BIG_GAMMA[1]))[np.ix_(spin_order, spin_order)]
    G3_ord = BIG_GAMMA[2][np.ix_(spin_order, spin_order)]
    G4_ord = BIG_GAMMA[3][np.ix_(spin_order, spin_order)]

    def nz_spin(G_m):
        by_in = [[] for _ in range(4)]
        for sp_in in range(4):
            for sp_out in range(4):
                gv = G_m[sp_out, sp_in]
                if gv != 0.0:
                    by_in[sp_in].append((sp_out, complex(gv)))
        return by_in

    sp_Gp = nz_spin(Gp_ord)
    sp_Gm = nz_spin(Gm_ord)
    sp_G3 = nz_spin(G3_ord)
    sp_G4 = nz_spin(G4_ord)

    bmeta = {}
    max_D = 0
    for idx_b, blk in enumerate(eng.blocks):
        m_idx = int(round(blk["C"] - 0.5))
        n0, n1 = blk["n0"], blk["n1"]
        d = n0 + n1
        smap, by_ii, by_kk = {}, {}, {}
        i0_arr, k0_arr = blk["i0"], blk["k0"]
        i1_arr, k1_arr = blk["i1"], blk["k1"]
        for sp_l, arr_i, arr_k, off in (
            (0, i0_arr, k0_arr, 0),
            (1, i1_arr, k1_arr, n0),
            (2, i0_arr, k0_arr, d),
            (3, i1_arr, k1_arr, d + n0),
        ):
            for idx_s in range(len(arr_i)):
                ii, kk = int(arr_i[idx_s]), int(arr_k[idx_s])
                row_idx = off + idx_s
                smap[(sp_l, ii, kk)] = row_idx
                by_ii.setdefault(ii, []).append((row_idx, sp_l, ii, kk))
                by_kk.setdefault(kk, []).append((row_idx, sp_l, ii, kk))
        max_D = max(max_D, 2 * d)
        bmeta[m_idx] = (idx_b, d, smap, by_ii, by_kk)

    basis_ops = []
    for j in range(N_int):
        basis_ops.append(("h3_diag", j, j, 1.0))
    for j in range(N_int):
        basis_ops.append(("h4_diag", j, j, 1.0))
    for j in range(N_int - 1):
        basis_ops.append(("Hp_re", j, j + 1, 1.0))
        basis_ops.append(("Hp_im", j, j + 1, 1.0j))
    q0_plans = []
    for m_idx, (_ib, _db, smap, by_ii, by_kk) in bmeta.items():
        act_idx, ops_c = [], []
        for alpha_i, (kind, r0, c0, coeff) in enumerate(basis_ops):
            ro_l, ri_l, val_l = [], [], []
            if kind in ("h3_diag", "h4_diag"):
                sp_tr = sp_G3 if kind == "h3_diag" else sp_G4
                for row_in, sp_in, ii, kk in by_ii.get(r0, ()):
                    if kk == r0:
                        continue
                    for sp_out, gv in sp_tr[sp_in]:
                        ro_l.append(smap[(sp_out, ii, kk)]); ri_l.append(row_in); val_l.append(gv)
                for row_in, sp_in, ii, kk in by_kk.get(r0, ()):
                    if ii == r0:
                        continue
                    for sp_out, gv in sp_tr[sp_in]:
                        ro_l.append(smap[(sp_out, ii, kk)]); ri_l.append(row_in); val_l.append(-gv)
            else:
                for sp_tr, rr, cc, cf in ((sp_Gm, r0, c0, coeff), (sp_Gp, c0, r0, np.conj(coeff))):
                    for row_in, sp_in, ii, kk in by_ii.get(cc, ()):
                        for sp_out, gv in sp_tr[sp_in]:
                            key = (sp_out, rr, kk)
                            if key in smap:
                                ro_l.append(smap[key]); ri_l.append(row_in); val_l.append(gv * cf)
                    for row_in, sp_in, ii, kk in by_kk.get(rr, ()):
                        for sp_out, gv in sp_tr[sp_in]:
                            key = (sp_out, ii, cc)
                            if key in smap:
                                ro_l.append(smap[key]); ri_l.append(row_in); val_l.append(-gv * cf)
            if ro_l:
                act_idx.append(alpha_i)
                ops_c.append((
                    np.array(ro_l, dtype=np.int64),
                    np.array(ri_l, dtype=np.int64),
                    np.array(val_l, dtype=np.complex128)[None, :],
                ))
        if act_idx:
            q0_plans.append((m_idx, np.ix_(act_idx, act_idx), ops_c))

    sqrt2 = np.sqrt(2.0)
    q_plans = {}
    for q in range(1, N_int + 1):
        z_ops = []
        if q <= N_int - 1:
            for c0 in range(N_int - q):
                z_ops.append(("h3", sp_G3, c0 + q, c0, 1.0))
            for c0 in range(N_int - q):
                z_ops.append(("h4", sp_G4, c0 + q, c0, 1.0))
        dm_p = q - 1
        if dm_p <= N_int - 1:
            for c0 in range(N_int - dm_p):
                z_ops.append(("Hp", sp_Gm, c0 + dm_p, c0, sqrt2))
        dm_m = q + 1
        if dm_m <= N_int - 1:
            for c0 in range(N_int - dm_m):
                z_ops.append(("Hm", sp_Gp, c0 + dm_m, c0, sqrt2))
        m_list = []
        for m_in, (_ib, _db, _sm, by_ii_in, by_kk_in) in bmeta.items():
            m_out = m_in + q
            if m_out not in bmeta:
                continue
            smap_out = bmeta[m_out][2]
            act_idx, ops_c = [], []
            for alpha_i, (_kind, sp_tr, rr, cc, cf) in enumerate(z_ops):
                ro_l, ri_l, val_l = [], [], []
                for row_in, sp_in, ii, kk in by_ii_in.get(cc, ()):
                    for sp_out, gv in sp_tr[sp_in]:
                        key = (sp_out, rr, kk)
                        if key in smap_out:
                            ro_l.append(smap_out[key]); ri_l.append(row_in); val_l.append(gv * cf)
                for row_in, sp_in, ii, kk in by_kk_in.get(rr, ()):
                    for sp_out, gv in sp_tr[sp_in]:
                        key = (sp_out, ii, cc)
                        if key in smap_out:
                            ro_l.append(smap_out[key]); ri_l.append(row_in); val_l.append(-gv * cf)
                if ro_l:
                    act_idx.append(alpha_i)
                    ops_c.append((
                        np.array(ro_l, dtype=np.int64),
                        np.array(ri_l, dtype=np.int64),
                        np.array(val_l, dtype=np.complex128)[None, :],
                    ))
            if act_idx:
                m_list.append((m_in, m_out, np.ix_(act_idx, act_idx), ops_c))
        q_plans[q] = (z_ops, m_list)

    plan = ([(m_idx, bmeta[m_idx][0], bmeta[m_idx][1]) for m_idx in bmeta], max_D, len(basis_ops), q0_plans, q_plans)
    _CHARGE_SECTOR_PLAN_CACHE[N_int] = plan
    return plan


def exact_charge_sector_4N2_hessian(theta, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, extract_eigvec_q=None):
    """
    Full-4N^2 Frobenius Hessian around any O(2) configuration theta decomposed into
    decoupled U(1)_axial azimuthal charge sectors:
        R^{4N^2} = V_0 (+) (+)_{q=1}^N V_q,   dim = (4N - 2) + sum_{q=1}^N 2 M_q = 4N^2.
    Uses O(N^3) peak working storage via reusable O(N) x O(N^2) sector work buffers
    (avoiding O(N^4) dense 4N^2 x 4N^2 matrix allocation), with Theta(N^6) conventional
    dense GEMM assembly arithmetic across (q, m_in) and O(N^4) total sector eigensolves,
    and 3-node Gauss-Legendre quadrature for near-degenerate |lam_out - lam_in| <= 1e-3.
    For q >= 1, each eigenvalue of the M_q x M_q complex Hermitian raising sector H_cq
    appears with exact real doublet multiplicity 2 (cos(q phi), sin(q phi)).
    When extract_eigvec_q is an integer q >= 1, also reconstructs the unit real
    lowest-eigenvalue perturbation vector v_real in R^{4N^2}.
    """
    N_int = int(N)
    eng = O2BlockDiracEngine(N_int)
    blk_specs, max_D, n_ops0, q0_plans, q_plans = _get_charge_sector_plan(N_int, eng)
    u = theta[: N_int - 1]
    z = theta[N_int - 1 : 2 * N_int - 1]
    w = theta[2 * N_int - 1 : 3 * N_int - 1]

    def phi_p(l_arr):
        sq = l_arr * l_arr
        _, F1, _ = spectral_F_jet(sq, alpha=alpha, count_activation=False)
        return 2.0 * l_arr * (F1 / (4.0 * N_int) - 0.25 * cF / (sq + d2))

    def phi_pp(l_arr):
        sq = l_arr * l_arr
        _, F1, F2 = spectral_F_jet(sq, alpha=alpha, count_activation=False)
        g = F1 / (4.0 * N_int) - 0.25 * cF / (sq + d2)
        gp = F2 / (4.0 * N_int) + 0.25 * cF / ((sq + d2) ** 2)
        return 2.0 * g + 4.0 * sq * gp

    s_gl = 0.5 * np.sqrt(3.0 / 5.0)

    eig_by_m = {}
    for m_idx, idx_b, d in blk_specs:
        MC = eng.build_MC(eng.blocks[idx_b], u, z, w)
        Z = np.zeros((d, d), dtype=np.complex128)
        DK_C = np.block([[Z, MC], [MC.conj().T, Z]])
        lam, V = np.linalg.eigh(DK_C)
        eig_by_m[m_idx] = (lam, phi_p(lam), V, np.ascontiguousarray(V.conj().T), 2 * d)

    def divided_diff_flat(b_out, b_in):
        lam_out, pp_out = b_out[0], b_out[1]
        lam_in, pp_in = b_in[0], b_in[1]
        diff = lam_out[:, None] - lam_in[None, :]
        mask = np.abs(diff) > 1e-3
        if np.all(mask):
            return ((pp_out[:, None] - pp_in[None, :]) / diff).ravel()
        out = np.empty_like(diff)
        out[mask] = (pp_out[:, None] - pp_in[None, :])[mask] / diff[mask]
        near = ~mask
        dn = diff[near]
        mn = (0.5 * (lam_out[:, None] + lam_in[None, :]))[near]
        out[near] = (5.0 * phi_pp(mn - s_gl * dn) + 8.0 * phi_pp(mn) + 5.0 * phi_pp(mn + s_gl * dn)) / 18.0
        return out.ravel()

    # Preallocate reusable work buffers across (q, m_in) to avoid OS page-fault churn
    max_ops = 4 * N_int
    buf_W = np.empty((max_ops, max_D * max_D), dtype=np.complex128)
    buf_Wp = np.empty((max_ops, max_D * max_D), dtype=np.complex128)

    all_eigs = []
    q_min_eigs = {}
    q_real_dims = {}
    extracted_vec_info = None

    # Sector q = 0 (real dimension 4N - 2)
    H_q0 = np.zeros((n_ops0, n_ops0), dtype=np.float64)
    for m_idx, ix_act, ops_c in q0_plans:
        binfo = eig_by_m[m_idx]
        V, VcT, D_b = binfo[2], binfo[3], binfo[4]
        DD = D_b * D_b
        phi_flat = divided_diff_flat(binfo, binfo)
        for k_act, (ro_a, ri_a, val_a) in enumerate(ops_c):
            buf_W[k_act, :DD] = ((VcT[:, ro_a] * val_a) @ V[ri_a, :]).ravel()
        k_tot = len(ops_c)
        W_sub = buf_W[:k_tot, :DD]
        Wp_sub = buf_Wp[:k_tot, :DD]
        np.multiply(W_sub, phi_flat[None, :], out=Wp_sub)
        H_q0[ix_act] += np.real(Wp_sub @ W_sub.conj().T)
    H_q0 = 0.5 * (H_q0 + H_q0.T)
    ev_q0 = np.linalg.eigvalsh(H_q0)
    all_eigs.append(ev_q0)
    q_min_eigs[0] = float(ev_q0[0])
    q_real_dims[0] = int(n_ops0)

    # Sectors q = 1 .. N
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for q in range(1, N_int + 1):
        z_ops, m_list = q_plans[q]
        M_q = len(z_ops)
        H_cq = np.zeros((M_q, M_q), dtype=np.complex128)
        for m_in, m_out, ix_act, ops_c in m_list:
            b_in, b_out = eig_by_m[m_in], eig_by_m[m_out]
            V_in, VcT_out = b_in[2], b_out[3]
            DD = b_out[4] * b_in[4]
            phi_flat = divided_diff_flat(b_out, b_in)
            for k_act, (ro_a, ri_a, val_a) in enumerate(ops_c):
                buf_W[k_act, :DD] = ((VcT_out[:, ro_a] * val_a) @ V_in[ri_a, :]).ravel()
            k_tot = len(ops_c)
            W_sub = buf_W[:k_tot, :DD]
            Wp_sub = buf_Wp[:k_tot, :DD]
            np.multiply(W_sub, phi_flat[None, :], out=Wp_sub)
            H_cq[ix_act] += Wp_sub @ W_sub.conj().T

        H_cq = 0.5 * (H_cq + H_cq.conj().T)
        if extract_eigvec_q == q:
            ev_cq, vec_cq = np.linalg.eigh(H_cq)
            c_min = vec_cq[:, 0].copy()
            # Canonicalize U(1) complex phase of c_min deterministically for reproducibility
            k_dom = int(np.argmax(np.abs(c_min)))
            if abs(c_min[k_dom]) > 0.0:
                c_min *= np.conj(c_min[k_dom]) / abs(c_min[k_dom])
            dh = [np.zeros((N_int, N_int), dtype=np.complex128) for _ in range(4)]
            for alpha_i, (kind, _sp_tr, rr, cc, _cf) in enumerate(z_ops):
                ca = complex(c_min[alpha_i])
                if kind == "h3":
                    dh[2][rr, cc] += ca * inv_sqrt2
                    dh[2][cc, rr] += np.conj(ca) * inv_sqrt2
                elif kind == "h4":
                    dh[3][rr, cc] += ca * inv_sqrt2
                    dh[3][cc, rr] += np.conj(ca) * inv_sqrt2
                elif kind == "Hp":
                    dh[0][rr, cc] += 0.5 * ca
                    dh[0][cc, rr] += 0.5 * np.conj(ca)
                    dh[1][rr, cc] += -0.5j * ca
                    dh[1][cc, rr] += +0.5j * np.conj(ca)
                else:
                    dh[0][rr, cc] += 0.5 * ca
                    dh[0][cc, rr] += 0.5 * np.conj(ca)
                    dh[1][rr, cc] += +0.5j * ca
                    dh[1][cc, rr] += -0.5j * np.conj(ca)
            v_real = pack_hermitian_4(dh, N_int)
            _check(abs(float(np.linalg.norm(v_real)) - 1.0) < 1e-13, "Charge-q real eigenvector isometry failed")
            extracted_vec_info = {"q": q, "eig": float(ev_cq[0]), "v_real": v_real}
        else:
            ev_cq = np.linalg.eigvalsh(H_cq)
        all_eigs.append(np.repeat(ev_cq, 2))
        q_min_eigs[q] = float(ev_cq[0])
        q_real_dims[q] = int(2 * M_q)

    full_sorted = np.sort(np.concatenate(all_eigs))
    _check(
        sum(q_real_dims.values()) == 4 * N_int * N_int and len(full_sorted) == 4 * N_int * N_int,
        f"Charge-sector dimension identity failed at N={N_int}: {sum(q_real_dims.values())} != {4*N_int*N_int}",
    )
    meta = {
        "q_min_eigs": q_min_eigs,
        "q_real_dims": q_real_dims,
        "q0_eigs": ev_q0,
        "extracted_vec_info": extracted_vec_info,
    }
    return full_sorted, meta


def eval_4N2_palais_via_c_blocks(theta, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Exact O(N^3) assembly of the full 4N^2-dimensional Frobenius gradient nabla_{R^{4N^2}} S_pure
    and 2N^2 half-spectrum at an O(2) configuration hs = o2_theta_to_hs(theta, N) by scattering
    each conserved-charge C = m + 1/2 chiral block WC = g_S(MC MC^H) MC into P1, P2 -> grad_hs.
    Identical to dense eval_2N2_chiral(pack_hermitian_4(hs, N), N) up to machine precision (~1e-14).
    """
    eng = O2BlockDiracEngine(N)
    u = theta[: N - 1]
    z = theta[N - 1 : 2 * N - 1]
    w = theta[2 * N - 1 : 3 * N - 1]
    P1 = np.zeros((2, N, 2, N), dtype=np.complex128)
    P2 = np.zeros((2, N, 2, N), dtype=np.complex128)
    S_tot = 0.0
    all_ev = []
    for blk in eng.blocks:
        MC = eng.build_MC(blk, u, z, w)
        Hp = MC @ MC.conj().T
        Hp = 0.5 * (Hp + Hp.conj().T)
        evals, U = np.linalg.eigh(Hp)
        evals = np.maximum(evals, 0.0)
        all_ev.append(evals)
        F0, F1, _ = spectral_F_jet(evals, alpha=alpha)
        S_tot += float(np.sum(F0) / (2.0 * N) - 0.5 * cF * np.sum(np.log(evals + d2)))
        g_S = F1 / (2.0 * N) - 0.5 * cF / (evals + d2)
        WCc = ((U * g_S[None, :]) @ (U.conj().T @ MC)).conj()
        n0, n1 = blk["n0"], blk["n1"]
        p_arr = np.concatenate([np.zeros(n0, dtype=np.int64), np.ones(n1, dtype=np.int64)])
        i_arr = np.concatenate([blk["i0"], blk["i1"]])
        k_arr = np.concatenate([blk["k0"], blk["k1"]])
        r_k, c_k = np.where(k_arr[:, None] == k_arr[None, :])
        np.add.at(P1, (p_arr[r_k], i_arr[r_k], p_arr[c_k], i_arr[c_k]), WCc[r_k, c_k])
        r_i, c_i = np.where(i_arr[:, None] == i_arr[None, :])
        np.add.at(P2, (p_arr[r_i], k_arr[r_i], p_arr[c_i], k_arr[c_i]), WCc[r_i, c_i])
    grad_hs = []
    for mu in range(4):
        G_mat = np.einsum("pq,piqk->ki", B_CHIRAL[mu], P1) - np.einsum("pq,pjql->jl", B_CHIRAL[mu], P2)
        grad_hs.append(G_mat + G_mat.conj().T)
    return float(S_tot), pack_hermitian_4(grad_hs, N), np.sort(np.concatenate(all_ev))


def exact_chiral_loewner_hessian_o2(eng, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Analytic (3N - 1) x (3N - 1) O(2) Hessian using positive-chirality d x d
    pentadiagonal banded H_+ = M_C M_C^H Loewner-Daleckii-Krein factorization on
    C > 0 conserved-charge blocks in the interleaved tridiagonal basis (2d - 1 coords),
    with 3-node Gauss-Legendre quadrature for |mu_a - mu_b| <= 1e-4 and relative rank
    truncation |kappa| > 1e-14 * max|kappa|.
    """
    N = eng.N
    dim_m = 3 * N - 1
    u = theta[: N - 1]
    z = theta[N - 1 : 2 * N - 1]
    w = theta[2 * N - 1 : 3 * N - 1]

    def psi_p(mu_arr):
        _, F1, _ = spectral_F_jet(mu_arr, alpha=alpha, count_activation=False)
        return F1 / (2.0 * N) - 0.5 * cF / (mu_arr + d2)

    def psi_pp(mu_arr):
        _, _, F2 = spectral_F_jet(mu_arr, alpha=alpha, count_activation=False)
        return F2 / (2.0 * N) + 0.5 * cF / ((mu_arr + d2) ** 2)

    s_gl = 0.5 * np.sqrt(3.0 / 5.0)
    H = np.zeros((dim_m, dim_m), dtype=np.float64)
    max_d = max(2, 2 * N)
    max_T2 = max(1, 4 * N - 3)
    buf_Ksame = np.empty((max_T2, max_T2), dtype=np.complex128)
    buf_Kherm = np.empty((max_T2, max_T2), dtype=np.complex128)
    buf_QsT = np.empty((max_d, max_d), dtype=np.complex128)
    buf_Ns = np.empty((max_d, max_d), dtype=np.complex128)
    buf_Ps = np.empty((max_d, max_d), dtype=np.complex128)
    ab_buf = np.empty((3, max_d), dtype=np.complex128, order="F")

    for blk in eng.banded_pos_blocks:
        d = blk["d"]
        ii, kk = blk["ii"], blk["kk"]
        diag_m = -(w[ii] - w[kk]) + 1.0j * blk["z_sgn"] * (z[ii] - z[kk])
        if "_bhess_cache" not in blk:
            bkey = (N, float(blk["C"]))
            if bkey not in _O2_BHESS_INC_CACHE:
                T2_c = 2 * d - 1
                entries = []
                for a in range(d):
                    ia, ka = int(ii[a]), int(kk[a])
                    zs = float(blk["z_sgn"][a])
                    entries.extend([
                        (2 * N - 1 + ia, a, -1.0),
                        (2 * N - 1 + ka, a, +1.0),
                        (N - 1 + ia, a, 1.0j * zs),
                        (N - 1 + ka, a, -1.0j * zs),
                    ])
                for e in range(d - 1):
                    entries.append((int(blk["u_idx"][e]), d + e, complex(blk["u_coeff"][e])))
                idxs_c = sorted({x[0] for x in entries})
                p_map = {p: k for k, p in enumerate(idxs_c)}
                S_inc_c = np.zeros((len(idxs_c), T2_c), dtype=np.complex128)
                for p, t, val in entries:
                    S_inc_c[p_map[p], t] += val
                _O2_BHESS_INC_CACHE[bkey] = (np.array(idxs_c, dtype=np.int64), S_inc_c)
            blk["_bhess_cache"] = _O2_BHESS_INC_CACHE[bkey]

        idxs, S_inc = blk["_bhess_cache"]
        if d == 1:
            mu0 = float(np.real(diag_m[0] * np.conj(diag_m[0])))
            p1 = float(psi_p(np.array([mu0]))[0])
            p2 = float(psi_pp(np.array([mu0]))[0])
            ksame = np.array([[p2 * (np.conj(diag_m[0]) ** 2)]], dtype=np.complex128)
            kherm = np.array([[p1 + p2 * mu0]], dtype=np.complex128)
            H[np.ix_(idxs, idxs)] += 4.0 * np.real(S_inc @ ksame @ S_inc.T + S_inc @ kherm @ S_inc.conj().T)
            continue

        sub_m = blk["u_coeff"] * u[blk["u_idx"]]
        sub_abs2 = np.real(sub_m * np.conj(sub_m))
        hp_diag = np.real(diag_m * np.conj(diag_m))
        hp_diag[:-1] += sub_abs2
        hp_diag[1:] += sub_abs2
        hp_sup1 = diag_m[:-1] * np.conj(sub_m) + sub_m * np.conj(diag_m[1:])
        hp_sup2 = (sub_m[:-1] * np.conj(sub_m[1:])) if d >= 3 else None

        zpos = np.flatnonzero(sub_m == 0.0)
        if len(zpos) == 0:
            ab = ab_buf[:, :d]
            ab.fill(0.0)
            ab[2, :] = hp_diag
            ab[1, 1:] = hp_sup1
            if d >= 3:
                ab[0, 2:] = hp_sup2
            mu, U, info = zhbevd(ab, compute_v=1, lower=0, overwrite_ab=1)
            if info != 0:
                raise RuntimeError(f"VERIFICATION FAILED: LAPACK zhbevd failed in O(2) Hessian with info={info}")
            mu = np.maximum(mu, 0.0)
            MdagU = np.conj(diag_m)[:, None] * U
            MdagU[:-1, :] += np.conj(sub_m)[:, None] * U[1:, :]
            MdagU[1:, :] += np.conj(sub_m)[:, None] * U[:-1, :]
            chunks = [(0, d, U, np.ascontiguousarray(U.conj().T), MdagU, np.ascontiguousarray(MdagU.conj().T))]
        else:
            cuts = [0] + (zpos + 1).tolist() + [d]
            mu = np.empty(d, dtype=np.float64)
            chunks = []
            for ic in range(len(cuts) - 1):
                s0, s1 = cuts[ic], cuts[ic + 1]
                dc = s1 - s0
                if dc == 1:
                    mu[s0] = max(0.0, float(hp_diag[s0]))
                    U_c = np.ones((1, 1), dtype=np.complex128)
                    MdU_c = np.array([[np.conj(diag_m[s0])]], dtype=np.complex128)
                else:
                    ab = ab_buf[:, :dc]
                    ab.fill(0.0)
                    ab[2, :] = hp_diag[s0:s1]
                    ab[1, 1:] = hp_sup1[s0 : s1 - 1]
                    if dc >= 3:
                        ab[0, 2:] = hp_sup2[s0 : s1 - 2]
                    ev_c, U_c, info = zhbevd(ab, compute_v=1, lower=0, overwrite_ab=1)
                    if info != 0:
                        raise RuntimeError(f"VERIFICATION FAILED: LAPACK zhbevd failed in O(2) Hessian with info={info}")
                    mu[s0:s1] = np.maximum(ev_c, 0.0)
                    dm_c = diag_m[s0:s1]
                    sm_c = sub_m[s0 : s1 - 1]
                    MdU_c = np.conj(dm_c)[:, None] * U_c
                    MdU_c[:-1, :] += np.conj(sm_c)[:, None] * U_c[1:, :]
                    MdU_c[1:, :] += np.conj(sm_c)[:, None] * U_c[:-1, :]
                chunks.append((
                    s0, s1, U_c, np.ascontiguousarray(U_c.conj().T),
                    MdU_c, np.ascontiguousarray(MdU_c.conj().T),
                ))

        ps1 = psi_p(mu)
        diff = mu[:, None] - mu[None, :]
        mask = np.abs(diff) > 1e-4
        if np.all(mask):
            Psi1 = (ps1[:, None] - ps1[None, :]) / diff
        else:
            Psi1 = np.empty_like(diff)
            Psi1[mask] = (ps1[:, None] - ps1[None, :])[mask] / diff[mask]
            near = ~mask
            dn = diff[near]
            mn = (0.5 * (mu[:, None] + mu[None, :]))[near]
            Psi1[near] = (5.0 * psi_pp(mn - s_gl * dn) + 8.0 * psi_pp(mn) + 5.0 * psi_pp(mn + s_gl * dn)) / 18.0
        Psi1 = 0.5 * (Psi1 + Psi1.T)
        kap, Upsi = np.linalg.eigh(Psi1)
        keep = np.abs(kap) > 1e-14 * np.max(np.abs(kap))
        kap = kap[keep]
        Upsi = Upsi[:, keep]

        T2 = 2 * d - 1
        K_same = buf_Ksame[:T2, :T2]
        K_herm = buf_Kherm[:T2, :T2]
        K_same.fill(0.0)
        K_herm.fill(0.0)

        if len(chunks) == 1:
            _, _, U_c0, UH_c0, _, _ = chunks[0]
            W_T = ((U_c0 * ps1[None, :]) @ UH_c0).T
        else:
            W_T = np.zeros((d, d), dtype=np.complex128)
            for s0, s1, U_c, UH_c, _Md, _UM in chunks:
                W_T[s0:s1, s0:s1] = ((U_c * ps1[None, s0:s1]) @ UH_c).T
        ar_e = np.arange(d - 1)
        w_diag = np.diag(W_T)
        w_sup1 = np.diag(W_T, 1)
        w_sub1 = np.diag(W_T, -1)
        K_herm[ar_e, d + ar_e] += w_sup1
        K_herm[ar_e + 1, d + ar_e] += w_sub1
        K_herm[d + ar_e, ar_e] += w_sub1
        K_herm[d + ar_e, ar_e + 1] += w_sup1
        K_herm[np.arange(d), np.arange(d)] = w_diag
        K_herm[d + ar_e, d + ar_e] += w_diag[:-1] + w_diag[1:]
        if d >= 3:
            ar_e2 = np.arange(d - 2)
            K_herm[d + ar_e2, d + ar_e2 + 1] += np.diag(W_T, 2)
            K_herm[d + ar_e2 + 1, d + ar_e2] += np.diag(W_T, -2)

        K_s_dd, K_s_de, K_s_ed, K_s_ee = K_same[:d, :d], K_same[:d, d:], K_same[d:, :d], K_same[d:, d:]
        K_h_dd, K_h_de, K_h_ed, K_h_ee = K_herm[:d, :d], K_herm[:d, d:], K_herm[d:, :d], K_herm[d:, d:]

        if len(chunks) == 1:
            _, _, U, U_H, MdagU, UM_c = chunks[0]
            for s in range(len(kap)):
                ks = float(kap[s])
                q = Upsi[:, s]
                Qs_T = ((U * q[None, :]) @ U_H).T
                Ns = MdagU @ (q[:, None] * U_H)
                Ns_T = Ns.T
                Ps = MdagU @ (q[:, None] * UM_c)

                K_s_dd += ks * (Ns * Ns_T)
                de_s = ks * (Ns[:, :-1] * Ns_T[:, 1:] + Ns[:, 1:] * Ns_T[:, :-1])
                K_s_de += de_s
                K_s_ed += de_s.T
                K_s_ee += ks * (
                    Ns[1:, :-1] * Ns_T[:-1, 1:]
                    + Ns[1:, 1:] * Ns_T[:-1, :-1]
                    + Ns[:-1, :-1] * Ns_T[1:, 1:]
                    + Ns[:-1, 1:] * Ns_T[1:, :-1]
                )

                K_h_dd += ks * (Qs_T * Ps)
                K_h_de += ks * (Qs_T[:, :-1] * Ps[:, 1:] + Qs_T[:, 1:] * Ps[:, :-1])
                K_h_ed += ks * (Qs_T[:-1, :] * Ps[1:, :] + Qs_T[1:, :] * Ps[:-1, :])
                K_h_ee += ks * (
                    Qs_T[:-1, :-1] * Ps[1:, 1:]
                    + Qs_T[:-1, 1:] * Ps[1:, :-1]
                    + Qs_T[1:, :-1] * Ps[:-1, 1:]
                    + Qs_T[1:, 1:] * Ps[:-1, :-1]
                )
        else:
            Qs_T = buf_QsT[:d, :d]
            Ns = buf_Ns[:d, :d]
            Ps = buf_Ps[:d, :d]
            Qs_T.fill(0.0)
            Ns.fill(0.0)
            Ps.fill(0.0)
            for s in range(len(kap)):
                ks = float(kap[s])
                q = Upsi[:, s]
                for s0, s1, U_c, UH_c, MdU_c, UM_c in chunks:
                    qc = q[s0:s1]
                    Qs_T[s0:s1, s0:s1] = ((U_c * qc[None, :]) @ UH_c).T
                    Ns[s0:s1, s0:s1] = MdU_c @ (qc[:, None] * UH_c)
                    Ps[s0:s1, s0:s1] = MdU_c @ (qc[:, None] * UM_c)
                Ns_T = Ns.T

                K_s_dd += ks * (Ns * Ns_T)
                de_s = ks * (Ns[:, :-1] * Ns_T[:, 1:] + Ns[:, 1:] * Ns_T[:, :-1])
                K_s_de += de_s
                K_s_ed += de_s.T
                K_s_ee += ks * (
                    Ns[1:, :-1] * Ns_T[:-1, 1:]
                    + Ns[1:, 1:] * Ns_T[:-1, :-1]
                    + Ns[:-1, :-1] * Ns_T[1:, 1:]
                    + Ns[:-1, 1:] * Ns_T[1:, :-1]
                )

                K_h_dd += ks * (Qs_T * Ps)
                K_h_de += ks * (Qs_T[:, :-1] * Ps[:, 1:] + Qs_T[:, 1:] * Ps[:, :-1])
                K_h_ed += ks * (Qs_T[:-1, :] * Ps[1:, :] + Qs_T[1:, :] * Ps[:-1, :])
                K_h_ee += ks * (
                    Qs_T[:-1, :-1] * Ps[1:, 1:]
                    + Qs_T[:-1, 1:] * Ps[1:, :-1]
                    + Qs_T[1:, :-1] * Ps[:-1, 1:]
                    + Qs_T[1:, 1:] * Ps[:-1, :-1]
                )

        H_sub = 4.0 * np.real(S_inc @ K_same @ S_inc.T + S_inc @ K_herm @ S_inc.conj().T)
        H[np.ix_(idxs, idxs)] += H_sub

    return 0.5 * (H + H.T)


def exact_dk2d_loewner_hessian_o2_ref(eng, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Reference 2d x 2d D_{K,C} Loewner O(2) Hessian (3-node GL for |Delta lam|<=1e-3, |kap|>1e-14 max|kap|)."""
    N = eng.N
    m = 3 * N - 1
    u, z, w = theta[: N - 1], theta[N - 1 : 2 * N - 1], theta[2 * N - 1 : 3 * N - 1]

    def phi_p(l_arr):
        sq = l_arr * l_arr
        _, F1, _ = spectral_F_jet(sq, alpha=alpha, count_activation=False)
        return 2.0 * l_arr * (F1 / (4.0 * N) - 0.25 * cF / (sq + d2))

    def phi_pp(l_arr):
        sq = l_arr * l_arr
        _, F1, F2 = spectral_F_jet(sq, alpha=alpha, count_activation=False)
        g = F1 / (4.0 * N) - 0.25 * cF / (sq + d2)
        gp = F2 / (4.0 * N) + 0.25 * cF / ((sq + d2) ** 2)
        return 2.0 * g + 4.0 * sq * gp

    s_gl = 0.5 * np.sqrt(3.0 / 5.0)
    H = np.zeros((m, m), dtype=np.float64)
    for blk in eng.blocks:
        if blk["C"] <= 0.0:
            continue
        MC = eng.build_MC(blk, u, z, w)
        n0, n1 = blk["n0"], blk["n1"]
        d = n0 + n1
        if "_hess_cache" not in blk:
            r_list = list(range(d))
            c_list = list(range(d))
            pos_map = {(a, a): a for a in range(d)}
            for ke in range(len(blk["e1_u"])):
                a, b = int(blk["e1_a"][ke]), n0 + int(blk["e1_b"][ke])
                for rr, cc in ((a, b), (b, a)):
                    if (rr, cc) not in pos_map:
                        pos_map[(rr, cc)] = len(r_list)
                        r_list.append(rr)
                        c_list.append(cc)
            for ke in range(len(blk["e2_u"])):
                a, b = int(blk["e2_a"][ke]), n0 + int(blk["e2_b"][ke])
                for rr, cc in ((a, b), (b, a)):
                    if (rr, cc) not in pos_map:
                        pos_map[(rr, cc)] = len(r_list)
                        r_list.append(rr)
                        c_list.append(cc)
            r_arr_c = np.array(r_list, dtype=np.int64)
            c_arr_c = np.array(c_list, dtype=np.int64)
            T_c = len(r_list)
            entries = []
            for a in range(n0):
                ia, ka = int(blk["i0"][a]), int(blk["k0"][a])
                entries.extend([
                    (2 * N - 1 + ia, a, -1.0), (2 * N - 1 + ka, a, +1.0),
                    (N - 1 + ia, a, -1.0j), (N - 1 + ka, a, +1.0j),
                ])
            for b in range(n1):
                ib, kb = int(blk["i1"][b]), int(blk["k1"][b])
                t = n0 + b
                entries.extend([
                    (2 * N - 1 + ib, t, -1.0), (2 * N - 1 + kb, t, +1.0),
                    (N - 1 + ib, t, +1.0j), (N - 1 + kb, t, -1.0j),
                ])
            for ke in range(len(blk["e1_u"])):
                ur = int(blk["e1_u"][ke])
                a, b = int(blk["e1_a"][ke]), n0 + int(blk["e1_b"][ke])
                entries.extend([(ur, pos_map[(a, b)], -1.0j), (ur, pos_map[(b, a)], -1.0j)])
            for ke in range(len(blk["e2_u"])):
                ur = int(blk["e2_u"][ke])
                a, b = int(blk["e2_a"][ke]), n0 + int(blk["e2_b"][ke])
                entries.extend([(ur, pos_map[(a, b)], +1.0j), (ur, pos_map[(b, a)], +1.0j)])
            idxs_c = sorted({e[0] for e in entries})
            p_to_k = {p: k for k, p in enumerate(idxs_c)}
            S_inc_c = np.zeros((len(idxs_c), T_c), dtype=np.complex128)
            for p, t, val in entries:
                S_inc_c[p_to_k[p], t] += val
            blk["_hess_cache"] = (r_arr_c, c_arr_c, np.array(idxs_c, dtype=np.int64), S_inc_c)

        Z = np.zeros((d, d), dtype=np.complex128)
        DK_C = np.block([[Z, MC], [MC.conj().T, Z]])
        lam, V = np.linalg.eigh(DK_C)
        diff = lam[:, None] - lam[None, :]
        mid = 0.5 * (lam[:, None] + lam[None, :])
        mask = np.abs(diff) > 1e-3
        gl3 = (5.0 * phi_pp(mid - s_gl * diff) + 8.0 * phi_pp(mid) + 5.0 * phi_pp(mid + s_gl * diff)) / 18.0
        Phi = np.where(mask, (phi_p(lam[:, None]) - phi_p(lam[None, :])) / np.where(mask, diff, 1.0), gl3)
        Phi = 0.5 * (Phi + Phi.T)
        kap, Uphi = np.linalg.eigh(Phi)
        keep = np.abs(kap) > 1e-14 * np.max(np.abs(kap))
        kap, Uphi = kap[keep], Uphi[:, keep]

        r_arr, c_arr, idxs, S_inc = blk["_hess_cache"]
        T = len(r_arr)
        K1 = np.zeros((T, T), dtype=np.complex128)
        K2 = np.zeros((T, T), dtype=np.complex128)
        V0, V1 = V[:d, :], V[d:, :]
        for s in range(len(kap)):
            ks = float(kap[s])
            q = Uphi[:, s]
            As = (V0 * q[None, :]) @ V0.conj().T
            Bsh = (V1 * q[None, :]) @ V0.conj().T
            Cs = (V1 * q[None, :]) @ V1.conj().T
            B_cr = Bsh[np.ix_(c_arr, r_arr)]
            K1 += ks * (B_cr * B_cr.T)
            K2 += ks * (Cs[np.ix_(c_arr, c_arr)] * As[np.ix_(r_arr, r_arr)].T)
        H[np.ix_(idxs, idxs)] += 4.0 * np.real(S_inc @ K1 @ S_inc.T + S_inc @ K2 @ S_inc.conj().T)
    return 0.5 * (H + H.T)


def run_foundational_and_hessian_crosschecks():
    log("=" * 80)
    log("SECTION 1: Foundational Algebra & Analytic Loewner-DK Hessian Cross-Checks")
    log("=" * 80)
    verify_fmt_up_unit_test()
    verify_c2_guard_unit_test()
    verify_clifford_identities()

    # 1A. 2N^2 chiral vs 4N^2 explicit reference at generic N = 5
    rng5 = np.random.default_rng(20262501)
    N5 = 5
    x5 = rng5.normal(0.0, 0.14, size=4 * N5 * N5)
    S_4n2, g_4n2, ev_4n2 = action_and_grad_4N2_ref(x5, N5)
    S_2n2, g_2n2, ev_half = eval_2N2_chiral(x5, N5)
    ev_2n2 = np.sort(np.repeat(ev_half, 2))
    err_S_5 = abs(S_4n2 - S_2n2)
    err_g_5 = float(np.max(np.abs(g_4n2 - g_2n2)))
    err_ev_5 = float(np.max(np.abs(ev_4n2 - ev_2n2)))
    _check(err_S_5 < 1e-12 and err_g_5 < 1e-12 and err_ev_5 < 1e-12,
           f"2N^2 vs 4N^2 cross-check failed: dS={err_S_5}, dg={err_g_5}, dev={err_ev_5}")

    # 1B. Full 4N^2 x 4N^2 analytic Loewner-DK Hessian vs 4-pt central FD at generic N = 5 (dim = 100)
    H_an_4n2, rk_4n2 = exact_loewner_dk_hessian_4N2(x5, N5)
    dim5 = 4 * N5 * N5
    H_fd4_4n2 = np.zeros((dim5, dim5), dtype=np.float64)
    eps4 = 1e-4
    for j in range(dim5):
        d = np.zeros(dim5, dtype=np.float64)
        d[j] = eps4
        _, gp1 = action_and_grad_2N2(x5 + d, N5)
        _, gm1 = action_and_grad_2N2(x5 - d, N5)
        _, gp2 = action_and_grad_2N2(x5 + 2.0 * d, N5)
        _, gm2 = action_and_grad_2N2(x5 - 2.0 * d, N5)
        H_fd4_4n2[:, j] = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps4)
    H_fd4_4n2 = 0.5 * (H_fd4_4n2 + H_fd4_4n2.T)
    err_h4n2_abs = float(np.max(np.abs(H_an_4n2 - H_fd4_4n2)))
    err_h4n2_rel = err_h4n2_abs / max(1.0, float(np.max(np.abs(H_fd4_4n2))))
    _check(err_h4n2_abs < 1e-8 and err_h4n2_rel < 1e-9,
           f"4N^2 Loewner Hessian vs FD4 failed: abs={err_h4n2_abs}, rel={err_h4n2_rel}")

    # 1C. Banded O(2) vs Dense O(2) vs Full 4N^2 + Charge Conjugation + (3N-1)x(3N-1) O(2) Hessian vs FD4 at generic N = 9
    rng9 = np.random.default_rng(20262502)
    N9 = 9
    th9 = init_o2_seed(N9, z2_symmetric=False, rng_seed=91) + 0.04 * rng9.normal(size=3 * N9 - 1)
    eng9 = O2BlockDiracEngine(N9)
    cc_err_9 = eng9.verify_charge_conjugation_matrix_identity(th9)
    _check(cc_err_9 < 1e-14, f"Signed charge-conjugation identity failed at N=9: {cc_err_9}")

    S_b9, g_b9, ev_b9 = eng9.eval_action_grad_eigs(th9)
    S_d9, g_d9, ev_d9 = eng9.eval_action_grad_eigs_dense_ref(th9)
    x9_full = pack_hermitian_4(o2_theta_to_hs(th9, N9), N9)
    S_f9, g_f9_dense, ev_f9 = eval_2N2_chiral(x9_full, N9)
    S_p9, g_f9_cblk, ev_p9 = eval_4N2_palais_via_c_blocks(th9, N9)
    err_b_vs_d_S = abs(S_b9 - S_d9)
    err_b_vs_d_g = float(np.max(np.abs(g_b9 - g_d9)))
    err_b_vs_f_ev = float(np.max(np.abs(np.sort(ev_b9) - np.sort(ev_f9))))
    err_cblk_palais_g = float(np.max(np.abs(g_f9_cblk - g_f9_dense)))
    _check(
        err_b_vs_d_S < 1e-12
        and err_b_vs_d_g < 1e-12
        and abs(S_b9 - S_f9) < 1e-12
        and err_b_vs_f_ev < 1e-12
        and abs(S_p9 - S_f9) < 1e-12
        and err_cblk_palais_g < 1e-12
        and float(np.max(np.abs(ev_p9 - np.sort(ev_f9)))) < 1e-12,
        f"Banded / C-sector Palais parity check failed: dS={err_b_vs_d_S}, dg={err_b_vs_d_g}, dPalais={err_cblk_palais_g}",
    )

    th9_pinch = th9.copy()
    th9_pinch[3] = 0.0
    _check(
        float(np.max(np.abs(exact_chiral_loewner_hessian_o2(eng9, th9_pinch) - exact_dk2d_loewner_hessian_o2_ref(eng9, th9_pinch)))) < 1e-10,
        "Pinched-subchain O(2) Loewner Hessian vs 2d-DK reference failed at N=9",
    )

    H_o2_chiral = exact_chiral_loewner_hessian_o2(eng9, th9)
    H_o2_dk2d = exact_dk2d_loewner_hessian_o2_ref(eng9, th9)
    dim9 = 3 * N9 - 1
    H_o2_fd4 = np.zeros((dim9, dim9), dtype=np.float64)
    for j in range(dim9):
        d = np.zeros(dim9, dtype=np.float64)
        d[j] = eps4
        _, gp1 = eng9.action_and_grad(th9 + d)
        _, gm1 = eng9.action_and_grad(th9 - d)
        _, gp2 = eng9.action_and_grad(th9 + 2.0 * d)
        _, gm2 = eng9.action_and_grad(th9 - 2.0 * d)
        H_o2_fd4[:, j] = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps4)
    H_o2_fd4 = 0.5 * (H_o2_fd4 + H_o2_fd4.T)
    err_ho2_vs_fd4 = float(np.max(np.abs(H_o2_chiral - H_o2_fd4)))
    err_ho2_vs_dk2d = float(np.max(np.abs(H_o2_chiral - H_o2_dk2d)))
    _check(err_ho2_vs_fd4 < 1e-8 and err_ho2_vs_dk2d < 1e-10,
           f"O(2) Loewner Hessian check failed: vs_fd4={err_ho2_vs_fd4}, vs_dk2d={err_ho2_vs_dk2d}")

    # 1D. U(1)_axial charge-sector 4N^2 Hessian (O(N^3) storage, Theta(N^6) GEMM) vs dense 4N^2 Loewner-DK + q=2 FD4 at generic N = 7
    rng7 = np.random.default_rng(20262507)
    N7 = 7
    th7 = init_o2_seed(N7, z2_symmetric=False, rng_seed=73) + 0.05 * rng7.normal(size=3 * N7 - 1)
    ev7_charge, meta7 = exact_charge_sector_4N2_hessian(th7, N7, extract_eigvec_q=2)
    x7_full = pack_hermitian_4(o2_theta_to_hs(th7, N7), N7)
    H7_dense, rk_7 = exact_loewner_dk_hessian_4N2(x7_full, N7)
    ev7_dense = np.linalg.eigvalsh(H7_dense)
    err_charge_vs_dense_7 = float(np.max(np.abs(ev7_charge - ev7_dense)))
    v7_q2 = meta7["extracted_vec_info"]["v_real"]
    lam7_q2 = meta7["extracted_vec_info"]["eig"]
    fd4_q2_7 = directional_fd4_curvature_4N2(x7_full, v7_q2, N7)
    rayleigh_dense_q2_7 = float(v7_q2 @ (H7_dense @ v7_q2))
    err_v7_fd4 = abs(fd4_q2_7 - lam7_q2)
    err_v7_dense = abs(rayleigh_dense_q2_7 - lam7_q2)
    _check(
        err_charge_vs_dense_7 < 1e-11 and err_v7_dense < 1e-11 and err_v7_fd4 < 1e-8,
        f"Charge-sector 4N^2 Hessian check failed at N=7: eig_diff={err_charge_vs_dense_7}, fd4={err_v7_fd4}",
    )

    log(f"  [4N^2 Loewner vs FD4 (N=5, 100x100)]: max|diff| = {err_h4n2_abs:.2e} (rel={err_h4n2_rel:.2e}, rank={rk_4n2})")
    log(f"  [O(2) Chiral Loewner vs FD4 (N=9, 26x26)]: max|diff| = {err_ho2_vs_fd4:.2e} (vs 2d-DK={err_ho2_vs_dk2d:.2e})")
    log(f"  [Charge-Sector 4N^2 vs Dense (N=7, 196 eigs)]: max|eig_diff| = {err_charge_vs_dense_7:.2e}, "
        f"q=2 vec vs FD4 = {err_v7_fd4:.2e}")
    return {
        "chiral_2N2_vs_full_4N2_N5": {
            "abs_action_diff": err_S_5,
            "max_grad_diff": err_g_5,
            "max_D2_spectrum_diff": err_ev_5,
        },
        "loewner_4N2_hessian_vs_fd4_N5": {
            "N": N5,
            "dim_4N2": dim5,
            "loewner_rank": rk_4n2,
            "max_abs_diff_vs_fd4": err_h4n2_abs,
            "rel_max_diff_vs_fd4": err_h4n2_rel,
        },
        "loewner_o2_chiral_hessian_vs_fd4_N9": {
            "N": N9,
            "dim_3Nm1": dim9,
            "signed_charge_conj_max_err": cc_err_9,
            "banded_vs_dense_grad_max_diff": err_b_vs_d_g,
            "banded_vs_4N2_D2_spec_max_diff": err_b_vs_f_ev,
            "max_abs_diff_vs_fd4": err_ho2_vs_fd4,
            "max_abs_diff_vs_dk2d_loewner": err_ho2_vs_dk2d,
        },
        "charge_sector_4N2_vs_dense_and_fd4_N7": {
            "N": N7,
            "dim_4N2": 4 * N7 * N7,
            "loewner_rank_dense": rk_7,
            "sum_sector_real_dims": int(sum(meta7["q_real_dims"].values())),
            "max_all_196_eig_diff_vs_dense": err_charge_vs_dense_7,
            "q2_lowest_eig": lam7_q2,
            "q2_vec_rayleigh_diff_vs_dense": err_v7_dense,
            "q2_vec_diff_vs_fd4": err_v7_fd4,
        },
    }


# =============================================================================
# 3. Spectral Dimension d_s(tau), Xi Observables & Commutant Block Diagnostics
# =============================================================================

def compute_extended_observables(hs, evals_half, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, compute_delta_mod=False):
    """
    Compute full geometric & spectral diagnostics:
      - Centered Frobenius norm ||h_c||_F^2, Gram spectrum, R^2_mean, R^2_spread,
      - ker(D_K), spectral gap lambda_{min,+}^2, UV spectral edge X_max = alpha * lambda_max^2,
      - Inclusive heat-kernel spectral dimension peak d_s^{peak,inc} (Paper XXIV convention),
      - Zero-mode-excluded d_s^{noz}(tau_peak_inc) and interior local peak / plateau d_s^{noz,loc},
      - IR-finite zero-mode-excluded variance (heat-capacity) estimator d_s^{var,noz} = 2 tau^2 Var_{x>0}(x)_tau,
      - Closed-form radial breathing ratio Xi_breath and Cauchy-Schwarz bound Xi_CS.
    """
    IN = np.eye(N, dtype=np.complex128)
    hs_c = [0.5 * (H + H.conj().T) - (np.trace(H) / float(N)) * IN for H in hs]
    Gram = np.array([[float(np.real(np.trace(hs_c[a] @ hs_c[b]))) for b in range(4)] for a in range(4)])
    gevals = np.sort(np.linalg.eigvalsh(Gram))[::-1]
    h_frob2 = float(np.sum(gevals))

    R2_op = sum(H @ H for H in hs_c)
    R2_op = 0.5 * (R2_op + R2_op.conj().T)
    r2_eigs = np.linalg.eigvalsh(R2_op)
    r2_mean = float(np.mean(r2_eigs))
    r2_spread = float(np.std(r2_eigs) / max(r2_mean, 1e-30))

    x_all = np.sort(np.repeat(np.maximum(evals_half, 0.0), 2))
    zero_mask = x_all < 1e-7
    ker_dk = int(np.sum(zero_mask))
    x_pos = x_all[~zero_mask]
    _check(len(x_pos) > 0, f"Expected positive D_K^2 modes at N={N}")
    spec_gap_d2 = float(x_pos[0])
    spec_max_d2 = float(x_all[-1])
    x_max_alpha = float(alpha * spec_max_d2)

    ker_delta_mod = None
    if compute_delta_mod and N <= 20:
        ad_list = [np.kron(H, IN) - np.kron(IN, H.T) for H in hs_c]
        delta_mod = 0.5 * sum(K @ K + (K @ K).conj().T for K in ad_list)
        ker_delta_mod = int(np.sum(np.linalg.eigvalsh(delta_mod) < 1e-6))

    _, _, F2 = spectral_F_jet(x_all, alpha=alpha, count_activation=False)
    sum_F2 = float(np.sum(F2))
    sum_x_F2 = float(np.sum(x_all * F2))
    sum_x2_F2 = float(np.sum((x_all ** 2) * F2))
    ferm_curv = float(N * cF * np.sum((x_all ** 2) / ((x_all + d2) ** 2)))
    xi_breath = float((sum_x_F2 ** 2) / (sum_F2 * (sum_x2_F2 + ferm_curv)))
    xi_cs = float((sum_x_F2 ** 2) / (sum_F2 * sum_x2_F2))
    _check(0.0 < xi_breath < xi_cs < 1.0, f"Xi inequality violated at N={N}: {xi_breath}, {xi_cs}")

    def ds_inc(log_tau):
        tau = float(np.exp(log_tau))
        w = np.exp(-np.minimum(tau * x_all, 700.0))
        return float(2.0 * tau * np.sum(x_all * w) / np.sum(w))

    lt_min, lt_max = -4.0, 8.0
    grid_lt = np.linspace(lt_min, lt_max, 201)
    vals_inc = [ds_inc(lt) for lt in grid_lt]
    i_inc = int(np.argmax(vals_inc))
    res_inc = minimize_scalar(
        lambda lt: -ds_inc(lt),
        bounds=(float(grid_lt[max(0, i_inc - 2)]), float(grid_lt[min(len(grid_lt) - 1, i_inc + 2)])),
        method="bounded",
        options={"xatol": 1e-12},
    )
    ds_peak_inc = -float(res_inc.fun)
    lt_peak_inc = float(res_inc.x)
    tau_peak_inc = float(np.exp(lt_peak_inc))
    ds_inc_endpoints = [float(vals_inc[0]), float(vals_inc[-1])]
    ds_inc_interior = bool(
        0 < i_inc < len(grid_lt) - 1
        and (lt_min + 0.5) < lt_peak_inc < (lt_max - 0.5)
        and ds_peak_inc > max(ds_inc_endpoints) + 1e-3
    )
    _check(ds_inc_interior, f"ds_inc peak not strictly interior to [{lt_min}, {lt_max}] at N={N}: lt={lt_peak_inc}")

    def ds_noz(log_tau):
        tau = float(np.exp(log_tau))
        u = tau * (x_pos - x_pos[0])
        w = np.exp(-np.minimum(u, 700.0))
        return float(2.0 * tau * np.sum(x_pos * w) / np.sum(w))

    def ds_var_noz(log_tau):
        tau = float(np.exp(log_tau))
        u = tau * (x_pos - x_pos[0])
        w = np.exp(-np.minimum(u, 700.0))
        w /= np.sum(w)
        xm = float(np.sum(w * x_pos))
        xv = float(np.sum(w * ((x_pos - xm) ** 2)))
        return float(2.0 * (tau ** 2) * xv)

    vals_vnoz = [ds_var_noz(lt) for lt in grid_lt]
    i_vn = int(np.argmax(vals_vnoz))
    res_vn = minimize_scalar(
        lambda lt: -ds_var_noz(lt),
        bounds=(float(grid_lt[max(0, i_vn - 2)]), float(grid_lt[min(len(grid_lt) - 1, i_vn + 2)])),
        method="bounded",
        options={"xatol": 1e-12},
    )
    ds_peak_var_noz = -float(res_vn.fun)
    lt_peak_var_noz = float(res_vn.x)
    tau_peak_var_noz = float(np.exp(lt_peak_var_noz))
    ds_var_noz_endpoints = [float(vals_vnoz[0]), float(vals_vnoz[-1])]
    ds_var_noz_interior = bool(
        0 < i_vn < len(grid_lt) - 1
        and (lt_min + 0.5) < lt_peak_var_noz < (lt_max - 0.5)
        and ds_peak_var_noz > max(ds_var_noz_endpoints) + 1e-3
    )
    _check(ds_var_noz_interior, f"ds_var_noz peak not strictly interior to [{lt_min}, {lt_max}] at N={N}: lt={lt_peak_var_noz}")
    ds_noz_at_tau_inc = ds_noz(lt_peak_inc)

    lt_uv = float(np.log(0.05 / max(spec_max_d2, 1e-12)))
    lt_ir = float(np.log(1.5 / max(spec_gap_d2, 1e-12)))
    grid_noz = np.linspace(lt_uv, max(lt_uv + 1.0, lt_ir), 240)
    vals_noz = np.array([ds_noz(lt) for lt in grid_noz], dtype=np.float64)
    local_max_indices = [
        k for k in range(1, len(vals_noz) - 1) if vals_noz[k] > vals_noz[k - 1] and vals_noz[k] > vals_noz[k + 1]
    ]
    has_strict_lmax = bool(len(local_max_indices) > 0)
    if has_strict_lmax:
        k_best = max(local_max_indices, key=lambda k: vals_noz[k])
        res_noz = minimize_scalar(
            lambda lt: -ds_noz(lt),
            bounds=(float(grid_noz[max(0, k_best - 2)]), float(grid_noz[min(len(grid_noz) - 1, k_best + 2)])),
            method="bounded",
            options={"xatol": 1e-12},
        )
        ds_noz_interior = -float(res_noz.fun)
    else:
        d_vals = np.gradient(vals_noz, grid_noz[1] - grid_noz[0])
        cand = np.where((vals_noz > 1.0) & (grid_noz < np.log(0.8 / max(spec_gap_d2, 1e-12))))[0]
        k_inf = int(cand[np.argmin(np.abs(d_vals[cand]))]) if len(cand) > 0 else int(np.argmin(np.abs(d_vals)))
        ds_noz_interior = float(vals_noz[k_inf])

    return {
        "h_frob2_centered": h_frob2,
        "Gram_evals_desc": [float(v) for v in gevals],
        "lam4_over_lam1": float(gevals[3] / max(gevals[0], 1e-30)),
        "R2_mean": r2_mean,
        "R2_spread": r2_spread,
        "X_max_over_4alpha": float(x_max_alpha / (4.0 * alpha)),
        "R2_vs_Xmax_over_4alpha_rel_err": float(abs(r2_mean - x_max_alpha / (4.0 * alpha)) / max(r2_mean, 1e-30)),
        "ker_DK": ker_dk,
        "ker_Delta_mod": ker_delta_mod,
        "spec_gap_D2": spec_gap_d2,
        "spec_max_D2": spec_max_d2,
        "X_max_alpha_D2": x_max_alpha,
        "ds_search_log_tau_window": [lt_min, lt_max],
        "ds_peak_inc": ds_peak_inc,
        "tau_peak_inc": tau_peak_inc,
        "ds_inc_window_endpoints": ds_inc_endpoints,
        "ds_inc_peak_strictly_interior": ds_inc_interior,
        "ds_noz_at_tau_inc": ds_noz_at_tau_inc,
        "ds_noz_plateau_or_local_peak": ds_noz_interior,
        "ds_noz_has_strict_local_max": has_strict_lmax,
        "ds_peak_var_noz": ds_peak_var_noz,
        "tau_peak_var_noz": tau_peak_var_noz,
        "ds_var_noz_window_endpoints": ds_var_noz_endpoints,
        "ds_var_noz_peak_strictly_interior": ds_var_noz_interior,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
    }


def compute_u1_optimal_residual(axes, N):
    if N < 2:
        return 0.0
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
    B_so4 = np.zeros((8 * N * N, 6), dtype=np.float64)
    p_idx = 0
    for p in range(4):
        for q in range(p + 1, 4):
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
            B_so4[:, p_idx] = np.concatenate(rhs_parts)
            p_idx += 1
    Qc, _ = np.linalg.qr(C_mat, mode="reduced")
    B_perp = B_so4 - Qc @ (Qc.T @ B_so4)
    col_norms = np.maximum(np.linalg.norm(B_so4, axis=0), 1e-30)
    _, s_so4, _ = np.linalg.svd(B_perp / col_norms[None, :], full_matrices=False)
    return float(s_so4[-1])


def analyze_reducible_blocks_4N2(hs, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Simultaneous commutant block-diagonalization via ker(Delta_mod) with deterministic
    center-of-mass ordering, per-block R^2_spread & Gram [g,g,g,0] diagnostics, and
    gauge/SO(4)-invariant relative SU(2) chirality sign chi_A * chi_B in {+1, -1}.
    """
    IN = np.eye(N, dtype=np.complex128)
    hs_c = [0.5 * (H + H.conj().T) - (np.trace(H) / float(N)) * IN for H in hs]
    ad_list = [np.kron(H, IN) - np.kron(IN, H.T) for H in hs_c]
    delta_mod = 0.5 * sum(K @ K + (K @ K).conj().T for K in ad_list)
    evals_dm, evecs_dm = np.linalg.eigh(delta_mod)
    comm_idx = np.where(evals_dm < 1e-6)[0]
    k_comm = len(comm_idx)
    if k_comm <= 1:
        return {"n_blocks": 1, "commutant_dim": 1, "block_sizes": [N]}

    # Deterministic Hermitian linear combination of commutant projectors (fixed weights, no RNG needed)
    C_herm = np.zeros((N, N), dtype=np.complex128)
    for p_i, idx in enumerate(comm_idx):
        X = evecs_dm[:, idx].reshape(N, N)
        H1 = 0.5 * (X + X.conj().T)
        H2 = -0.5j * (X - X.conj().T)
        C_herm += (1.713 * (p_i + 1)) * H1 + (2.419 * (p_i + 1) + 0.37) * H2
    C_herm = 0.5 * (C_herm + C_herm.conj().T)
    ce, U_blk = np.linalg.eigh(C_herm)

    blocks_idx = [[0]]
    for i in range(1, N):
        if abs(ce[i] - ce[i - 1]) < 1e-5:
            blocks_idx[-1].append(i)
        else:
            blocks_idx.append([i])

    # Sort blocks deterministically by size descending, then by COM projection
    hs_rot = [0.5 * (U_blk.conj().T @ H @ U_blk + (U_blk.conj().T @ H @ U_blk).conj().T) for H in hs_c]
    raw_coms = [np.array([float(np.real(np.trace(H[np.ix_(b, b)])) / len(b)) for H in hs_rot]) for b in blocks_idx]
    ref_dir = raw_coms[0] - raw_coms[-1]
    if np.linalg.norm(ref_dir) > 1e-12:
        # Canonicalize sign of ref_dir by largest-magnitude coordinate positive
        k_dom = int(np.argmax(np.abs(ref_dir)))
        if ref_dir[k_dom] < 0.0:
            ref_dir = -ref_dir
    order_blk = sorted(range(len(blocks_idx)), key=lambda bi: (-len(blocks_idx[bi]), float(np.dot(raw_coms[bi], ref_dir))))
    blocks_idx = [blocks_idx[bi] for bi in order_blk]

    max_off_leak = 0.0
    block_infos = []
    coms = []
    sub_centered_list = []
    for b_i, idxs in enumerate(blocks_idx):
        nb = len(idxs)
        sub_hs = [H[np.ix_(idxs, idxs)] for H in hs_rot]
        other = [j for j in range(N) if j not in idxs]
        if other:
            off_n = max(float(np.linalg.norm(H[np.ix_(idxs, other)], "fro")) for H in hs_rot)
            max_off_leak = max(max_off_leak, off_n)
        com = np.array([float(np.real(np.trace(H)) / float(nb)) for H in sub_hs], dtype=np.float64)
        coms.append(com)
        Ib = np.eye(nb, dtype=np.complex128)
        sub_c = [H - com[mu] * Ib for mu, H in enumerate(sub_hs)]
        sub_centered_list.append(sub_c)

        R2_b = sum(H @ H for H in sub_c)
        R2_b = 0.5 * (R2_b + R2_b.conj().T)
        r2_eb = np.linalg.eigvalsh(R2_b)
        r2_mean_b = float(np.mean(r2_eb))
        r2_spread_b = float(np.std(r2_eb) / max(r2_mean_b, 1e-30))

        Gram_b = np.array([[float(np.real(np.trace(sub_c[a] @ sub_c[b]))) for b in range(4)] for a in range(4)])
        ge_b, gv_b = np.linalg.eigh(Gram_b)
        ord_b = np.argsort(ge_b)[::-1]
        ge_b = ge_b[ord_b]
        gv_b = gv_b[:, ord_b]
        if np.linalg.det(gv_b) < 0.0:
            gv_b[:, 0] *= -1.0
        axes_b = [0.5 * (A + A.conj().T) for A in [sum(gv_b[mu, a] * sub_c[mu] for mu in range(4)) for a in range(4)]]
        u1_res_b = compute_u1_optimal_residual(axes_b, nb) if nb >= 3 else 0.0
        S_sub, _, _ = eval_2N2_chiral(pack_hermitian_4(sub_c, nb), nb, alpha=alpha, cF=cF, d2=d2)
        _, S_iso, curv_L2_iso = s2_isolated_stationary_and_L2_curvature(nb, alpha=alpha, cF=cF, d2=d2)

        block_infos.append({
            "block_id": b_i,
            "size": nb,
            "com_norm": float(np.linalg.norm(com)),
            "R2_mean": r2_mean_b,
            "R2_spread": r2_spread_b,
            "Gram_evals_desc": [float(v) for v in ge_b],
            "gram_triplet_rel_split": float((ge_b[0] - ge_b[2]) / max(ge_b[0], 1e-30)),
            "gram_4th_over_1st": float(abs(ge_b[3]) / max(ge_b[0], 1e-30)),
            "u1_general_so4_min_residual": u1_res_b,
            "standalone_S_pure": S_sub,
            "isolated_S2_stationary_S_pure": S_iso,
            "isolated_S2_L2_curvature": curv_L2_iso,
            "_gv": gv_b,
        })

    rel_info = {}
    if len(blocks_idx) == 2:
        dc = coms[1] - coms[0]
        dc_norm = float(np.linalg.norm(dc))
        n_hat = dc / max(dc_norm, 1e-30)
        F_A = block_infos[0]["_gv"].copy()
        F_B = block_infos[1]["_gv"].copy()
        proj_A = F_A.T @ dc
        proj_B = F_B.T @ dc
        trans_leak_A = float(np.linalg.norm(proj_A[:3]) / max(dc_norm, 1e-30))
        trans_leak_B = float(np.linalg.norm(proj_B[:3]) / max(dc_norm, 1e-30))

        # Gauge & SO(4)-invariant relative SU(2) chirality sign chi_A * chi_B:
        # Orient each block's 3D tangent frame (e_1, e_2, e_3) so det([e_1, e_2, e_3, n_hat]) > 0!
        chiralities = []
        for bi in (0, 1):
            F_3 = block_infos[bi]["_gv"][:, :3].copy()
            det4 = float(np.linalg.det(np.column_stack([F_3, n_hat])))
            if det4 < 0.0:
                F_3[:, 0] *= -1.0
            ax3 = [sum(F_3[mu, a] * sub_centered_list[bi][mu] for mu in range(4)) for a in range(3)]
            chi_raw = float(np.real(np.trace(-1.0j * (ax3[0] @ ax3[1] - ax3[1] @ ax3[0]) @ ax3[2])))
            chiralities.append(chi_raw)
        chi_prod = float(np.sign(chiralities[0] * chiralities[1])) if abs(chiralities[0] * chiralities[1]) > 1e-12 else 0.0

        rel_info = {
            "delta_com_norm": dc_norm,
            "transverse_3plane_leak_block0": trans_leak_A,
            "transverse_3plane_leak_block1": trans_leak_B,
            "normal_axis4_alignment": float(abs(np.dot(F_A[:, 3], F_B[:, 3]))),
            "oriented_su2_chirality_traces": chiralities,
            "relative_chirality_product_sign": int(round(chi_prod)),
        }

    for bi in block_infos:
        del bi["_gv"]

    return {
        "n_blocks": len(blocks_idx),
        "commutant_dim": k_comm,
        "block_sizes": [len(b) for b in blocks_idx],
        "max_off_diagonal_block_leak": max_off_leak,
        "blocks": block_infos,
        "two_block_relative_geometry": rel_info,
    }


def analyze_o2_pinched_blocks_fast(theta, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Exact per-block round-S^2 and coaxial 4th-axis diagnostics for m-sheet pinched
    O(2) configurations (verifying whether each sub-block is an unbuckled round fuzzy
    2-sphere S^2_{n_b} or an O(2)-buckled cup, plus isolated S^2_{n_b} L=2 tachyon).
    """
    u = theta[: N - 1]
    pinches = [int(i) for i in np.where(np.abs(u) < 1e-6)[0]]
    cuts = [0] + [p + 1 for p in pinches] + [N]
    hs = o2_theta_to_hs(theta, N)
    max_pinch_u = float(np.max(np.abs(u[pinches]))) if pinches else 0.0
    blocks = []
    coms_zw = []
    for bi in range(len(cuts) - 1):
        s0, s1 = cuts[bi], cuts[bi + 1]
        nb = s1 - s0
        sub_hs = [H[s0:s1, s0:s1] for H in hs]
        com = np.array([float(np.real(np.trace(H)) / float(nb)) for H in sub_hs], dtype=np.float64)
        coms_zw.append(com)
        Ib = np.eye(nb, dtype=np.complex128)
        sub_c = [H - com[mu] * Ib for mu, H in enumerate(sub_hs)]
        R2_b = 0.5 * sum(H @ H + (H @ H).conj().T for H in sub_c)
        r2_eb = np.linalg.eigvalsh(R2_b)
        r2_mean_b = float(np.mean(r2_eb))
        r2_spread_b = float(np.std(r2_eb) / max(r2_mean_b, 1e-30))
        Gram_b = np.array([[float(np.real(np.trace(sub_c[a] @ sub_c[b]))) for b in range(4)] for a in range(4)])
        ge_b = np.sort(np.linalg.eigvalsh(Gram_b))[::-1]
        _, S_iso, curv_L2_iso = s2_isolated_stationary_and_L2_curvature(nb, alpha=alpha, cF=cF, d2=d2)
        blocks.append({
            "block_id": bi,
            "size": nb,
            "com_axis3": float(com[2]),
            "com_axis4": float(com[3]),
            "R2_mean": r2_mean_b,
            "R2_spread": r2_spread_b,
            "Gram_evals_desc": [float(v) for v in ge_b],
            "gram_triplet_rel_split": float((ge_b[0] - ge_b[2]) / max(ge_b[0], 1e-30)),
            "gram_4th_over_1st": float(abs(ge_b[3]) / max(ge_b[0], 1e-30)),
            "isolated_S2_stationary_S_pure": S_iso,
            "isolated_S2_L2_curvature": curv_L2_iso,
        })
    adj_spacings = [
        float(np.linalg.norm(coms_zw[k + 1] - coms_zw[k])) for k in range(len(coms_zw) - 1)
    ]
    return {
        "n_blocks": len(blocks),
        "sheet_sizes_ordered": [b["size"] for b in blocks],
        "max_pinched_link_abs_u": max_pinch_u,
        "adjacent_com_spacings": adj_spacings,
        "max_sheet_R2_spread": float(max(b["R2_spread"] for b in blocks)),
        "max_sheet_gram_triplet_rel_split": float(max(b["gram_triplet_rel_split"] for b in blocks)),
        "max_sheet_gram_4th_over_1st": float(max(b["gram_4th_over_1st"] for b in blocks)),
        "min_isolated_S2_L2_curvature": float(min(b["isolated_S2_L2_curvature"] for b in blocks)),
        "blocks": blocks,
    }


# =============================================================================
# 4. Multi-Sheet Seed Builders & Fast Exact Analytic-Newton O(2) Solvers
# =============================================================================

def balanced_partition(N, m):
    q, r = divmod(N, m)
    return [q + (1 if i < r else 0) for i in range(m)]


def build_multisheet_o2_seed(sheet_sizes, base_thetas, mode="s2_parallel_w", sep=0.56):
    N_tot = sum(sheet_sizes)
    u_parts, z_parts, w_parts = [], [], []
    m = len(sheet_sizes)
    for idx, ns in enumerate(sheet_sizes):
        shift = (idx - 0.5 * (m - 1)) * sep
        if mode in ("s2_parallel_w", "s2_alternating_w", "s2_polygon_zw"):
            j_s = 0.5 * (ns - 1)
            m_arr = np.arange(j_s, -j_s - 1.0, -1.0, dtype=np.float64)
            r_idx = np.arange(ns - 1, dtype=np.float64)
            r0 = 0.95 / max(float(ns), 1.0)
            us = r0 * np.sqrt((r_idx + 1.0) * (float(ns - 1) - r_idx))
            zs = r0 * m_arr
            t_arr = m_arr / max(j_s, 1.0)
            ws = 0.015 * r0 * (3.0 * (t_arr ** 2) - 1.0)
            if mode == "s2_parallel_w":
                ws = ws + shift
            elif mode == "s2_alternating_w":
                if idx % 2 == 1:
                    zs = -zs
                    ws = -ws
                ws = ws + shift
            elif mode == "s2_polygon_zw":
                ang = 2.0 * np.pi * idx / max(m, 1)
                rad = 0.36 * np.sqrt(float(m))
                zs = zs + rad * np.cos(ang)
                ws = ws + rad * np.sin(ang)
        else:
            th_s = o2_center_theta(base_thetas[ns], ns)
            us = th_s[: ns - 1].copy()
            zs = th_s[ns - 1 : 2 * ns - 1].copy()
            ws = th_s[2 * ns - 1 : 3 * ns - 1].copy()
            if mode in ("antiparallel_w", "cup_antiparallel_w"):
                if idx % 2 == 1:
                    ws = -ws
                    zs = -zs[::-1]
                    us = us[::-1]
                ws = ws + shift
            elif mode == "coincident_antiparallel":
                if idx % 2 == 1:
                    ws = -ws
                    zs = -zs
            elif mode == "staggered_z_same_w":
                if idx % 2 == 1:
                    zs = -zs[::-1]
                    ws = +ws[::-1]
                    us = us[::-1]
                zs = zs + shift
        u_parts.append(us)
        if idx < m - 1:
            u_parts.append(np.array([0.0], dtype=np.float64))
        z_parts.append(zs)
        w_parts.append(ws)
    th_all = np.concatenate([np.concatenate(u_parts), np.concatenate(z_parts), np.concatenate(w_parts)])
    return o2_center_theta(th_all, N_tot)


def continue_multisheet_theta(th_old, N_old, part_new):
    """Smooth sub-block interpolation preserving exact m - 1 pinched zero links."""
    m_e = len(part_new)
    N_new = sum(part_new)
    u_old = th_old[: N_old - 1]
    p_old = sorted(np.argsort(np.abs(u_old))[: m_e - 1].tolist())
    cuts_old = [0] + [p + 1 for p in p_old] + [N_old]
    u_ps, z_ps, w_ps = [], [], []
    for bi in range(m_e):
        s0, s1 = cuts_old[bi], cuts_old[bi + 1]
        no_b = s1 - s0
        nn_b = part_new[bi]
        ub = np.interp(np.linspace(-1.0, 1.0, nn_b - 1), np.linspace(-1.0, 1.0, no_b - 1), th_old[s0 : s1 - 1])
        zb = np.interp(
            np.linspace(-1.0, 1.0, nn_b),
            np.linspace(-1.0, 1.0, no_b),
            th_old[N_old - 1 + s0 : N_old - 1 + s1],
        )
        wb = np.interp(
            np.linspace(-1.0, 1.0, nn_b),
            np.linspace(-1.0, 1.0, no_b),
            th_old[2 * N_old - 1 + s0 : 2 * N_old - 1 + s1],
        )
        u_ps.append(ub)
        if bi < m_e - 1:
            u_ps.append(np.array([0.0], dtype=np.float64))
        z_ps.append(zb)
        w_ps.append(wb)
    return o2_center_theta(
        np.concatenate([np.concatenate(u_ps), np.concatenate(z_ps), np.concatenate(w_ps)]), N_new
    )


def optimize_o2_stationary(
    eng, th_init, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE,
    lbfgs_gtol=1e-7, lbfgs_maxiter=220, gtol_final=1e-11, compute_hess=True
):
    """
    Fast two-stage O(2) optimizer:
      1. Banded L-BFGS-B into quadratic basin (lbfgs_gtol ~ 1e-7 in 30-150 steps),
      2. Up to 3 exact analytic chiral-Loewner Newton steps to ||grad||_inf < 1e-12!
    """
    fun = lambda th: eng.action_and_grad(th, alpha=alpha, cF=cF, d2=d2)
    res0 = minimize(
        fun,
        th_init,
        method="L-BFGS-B",
        jac=True,
        options={"gtol": lbfgs_gtol, "ftol": 1e-13, "maxiter": lbfgs_maxiter, "maxfun": lbfgs_maxiter * 2, "maxcor": 30},
    )
    x = res0.x.copy()
    S, g = fun(x)
    H_last = None
    for _rehess in range(2):
        if float(np.max(np.abs(g))) < gtol_final:
            break
        H_last = exact_chiral_loewner_hessian_o2(eng, x, alpha=alpha, cF=cF, d2=d2)
        he, hv = np.linalg.eigh(H_last)
        nz = np.abs(he) > 1e-6
        progressed = False
        for _ch in range(5):
            if float(np.max(np.abs(g))) < gtol_final:
                break
            g2_old = float(np.dot(g, g))
            acc = False
            for damp in (0.0, 1e-2, 1e-1):
                if damp == 0.0:
                    dx = -hv[:, nz] @ ((hv[:, nz].T @ g) / he[nz])
                else:
                    mu_d = max(1e-10, damp * np.sqrt(g2_old))
                    dx = -hv[:, nz] @ ((he[nz] / (he[nz] * he[nz] + mu_d * mu_d)) * (hv[:, nz].T @ g))
                dx_n = float(np.linalg.norm(dx))
                if dx_n > 0.25:
                    dx = dx * (0.25 / dx_n)
                step = 1.0
                for _ls in range(3):
                    S_try, g_try = fun(x + step * dx)
                    if float(np.dot(g_try, g_try)) < (1.0 - 1e-4 * step) * g2_old:
                        x = x + step * dx
                        S, g = S_try, g_try
                        H_last = None
                        acc = True
                        progressed = True
                        break
                    step *= 0.5
                if acc:
                    break
            if not acc:
                break
        if not progressed:
            break

    if float(np.max(np.abs(g))) >= gtol_final:
        res_p = minimize(fun, x, method="L-BFGS-B", jac=True, options={"gtol": gtol_final, "ftol": 1e-15, "maxiter": 90})
        x = res_p.x.copy()
        S, g = fun(x)
        H_last = None

    if not compute_hess:
        return x, S, g, None, None
    if H_last is None:
        H_last = exact_chiral_loewner_hessian_o2(eng, x, alpha=alpha, cF=cF, d2=d2)
    he_fin = np.linalg.eigvalsh(H_last)
    return x, S, g, H_last, he_fin


def build_1sheet_z2_even_library(max_N=32, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Build exact Z_2-even unpinched ker = 4 O(2) stationary library for N = 2..max_N (max_N <= 32)
    using L-BFGS-B on Q_even for N <= 20 and Powell dogleg root-finding with exact analytic
    chiral-Loewner Jacobian on Q_even for N >= 21.
    """
    lib = {}
    for N in range(2, 7):
        eng = O2BlockDiracEngine(N)
        Q = z2_even_orthonormal_basis(N)
        y0 = Q.T @ init_o2_seed(N, z2_symmetric=True)
        res = minimize(
            lambda y: (lambda sg: (sg[0], Q.T @ sg[1]))(eng.action_and_grad(Q @ y, alpha=alpha, cF=cF, d2=d2)),
            y0,
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 400},
        )
        lib[N] = Q @ res.x

    th_prev = init_o2_seed(7, z2_symmetric=True)
    for N in range(7, max_N + 1):
        eng = O2BlockDiracEngine(N)
        Q = z2_even_orthonormal_basis(N)
        th0 = th_prev if N == 7 else continue_o2_theta(th_prev, N - 1, N)
        y0 = Q.T @ th0
        if N <= 20:
            res = minimize(
                lambda y: (lambda sg: (sg[0], Q.T @ sg[1]))(eng.action_and_grad(Q @ y, alpha=alpha, cF=cF, d2=d2)),
                y0,
                method="L-BFGS-B",
                jac=True,
                options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 500},
            )
            y = res.x.copy()
            _, gf = eng.action_and_grad(Q @ y, alpha=alpha, cF=cF, d2=d2)
            if float(np.max(np.abs(gf))) >= 1e-12:
                sol = root(
                    lambda yv: Q.T @ eng.action_and_grad(Q @ yv, alpha=alpha, cF=cF, d2=d2)[1],
                    y,
                    jac=lambda yv: Q.T @ exact_chiral_loewner_hessian_o2(eng, Q @ yv, alpha=alpha, cF=cF, d2=d2) @ Q,
                    method="hybr",
                    tol=1e-13,
                )
                y = sol.x.copy()
        else:
            sol = root(
                lambda yv: Q.T @ eng.action_and_grad(Q @ yv, alpha=alpha, cF=cF, d2=d2)[1],
                y0,
                jac=lambda yv: Q.T @ exact_chiral_loewner_hessian_o2(eng, Q @ yv, alpha=alpha, cF=cF, d2=d2) @ Q,
                method="hybr",
                tol=1e-13,
            )
            y = sol.x.copy()
        th_fin = Q @ y
        _, g_chk = eng.action_and_grad(th_fin, alpha=alpha, cF=cF, d2=d2)
        _check(float(np.max(np.abs(g_chk))) < 1e-11, f"1-sheet Z2-even stationarity failed at N={N}, d2={d2}: {np.max(np.abs(g_chk))}")
        lib[N] = th_fin
        th_prev = th_fin
    return lib


# =============================================================================
# 5. Section 2: Full-4N^2 Transverse Stability, Buckling & Two-Sided Dome Stacks
# =============================================================================

EXPECTED_31_FULL_4N2_CASES = (
    ("irreducible_ker4", 12, (12,), "single", 0, 12 * 12 + 8, 4, ()),
    ("parallel_brane_brane_6+6", 12, (6, 6), "parallel", 0, 12 * 12 + 5, 8, ()),
    ("opposite_brane_antibrane_6+6", 12, (6, 6), "opposite", 0, 12 * 12 + 5, 8, ()),
    ("unequal_parallel_5+7", 12, (5, 7), "parallel", 0, 12 * 12 + 5, 8, ()),
    ("irreducible_ker4", 14, (14,), "single", 0, 14 * 14 + 8, 4, ()),
    ("parallel_brane_brane_7+7", 14, (7, 7), "parallel", 0, 14 * 14 + 5, 8, ()),
    ("opposite_brane_antibrane_7+7", 14, (7, 7), "opposite", 0, 14 * 14 + 5, 8, ()),
    ("irreducible_ker4", 16, (16,), "single", 0, 16 * 16 + 8, 4, ()),
    ("parallel_brane_brane_8+8", 16, (8, 8), "parallel", 0, 16 * 16 + 5, 8, ()),
    ("opposite_brane_antibrane_8+8", 16, (8, 8), "opposite", 0, 16 * 16 + 5, 8, ()),
    ("irreducible_ker4_q2_saddle", 18, (18,), "single", 2, 18 * 18 + 8, 4, ("q=2",)),
    ("parallel_brane_brane_9+9", 18, (9, 9), "parallel", 0, 18 * 18 + 5, 8, ()),
    ("opposite_brane_antibrane_9+9", 18, (9, 9), "opposite", 0, 18 * 18 + 5, 8, ()),
    ("unequal_2sheet_9+10", 19, (9, 10), "parallel", 0, 19 * 19 + 7, 8, ()),
    ("dome_3sheet_4+11+4", 19, (4, 11, 4), "parallel", 0, 19 * 19 + 4, 12, ()),
    ("irreducible_ker4_q1_q2_saddle", 20, (20,), "single", 4, 20 * 20 + 8, 4, ("q=1", "q=2")),
    ("parallel_buckled_10+10_q2_saddle", 20, (10, 10), "parallel", 2, 20 * 20 + 7, 8, ("q=2",)),
    ("opposite_buckled_10+10_q2_saddle", 20, (10, 10), "opposite", 2, 20 * 20 + 7, 8, ("q=2",)),
    ("unequal_2sheet_9+11", 20, (9, 11), "parallel", 0, 20 * 20 + 7, 8, ()),
    ("dome_3sheet_4+11+5", 20, (4, 11, 5), "parallel", 0, 20 * 20 + 4, 12, ()),
    ("unequal_2sheet_10+11", 21, (10, 11), "parallel", 0, 21 * 21 + 7, 8, ()),
    ("dome_3sheet_5+11+5", 21, (5, 11, 5), "parallel", 0, 21 * 21 + 4, 12, ()),
    ("dome_3sheet_5+12+5", 22, (5, 12, 5), "parallel", 0, 22 * 22 + 4, 12, ()),
    ("unequal_2sheet_10+12", 22, (10, 12), "parallel", 0, 22 * 22 + 7, 8, ()),
    ("dome_3sheet_6+12+6", 24, (6, 12, 6), "parallel", 0, 24 * 24 + 4, 12, ()),
    ("dome_4sheet_3+9+9+3", 24, (3, 9, 9, 3), "parallel", 0, 24 * 24 + 3, 16, ()),
    ("dome_3sheet_7+14+7", 28, (7, 14, 7), "parallel", 0, 28 * 28 + 4, 12, ()),
    ("dome_4sheet_3+11+11+3", 28, (3, 11, 11, 3), "parallel", 0, 28 * 28 + 3, 16, ()),
    ("dome_3sheet_8+16+8", 32, (8, 16, 8), "parallel", 0, 32 * 32 + 4, 12, ()),
    ("dome_4sheet_3+13+13+3", 32, (3, 13, 13, 3), "parallel", 0, 32 * 32 + 3, 16, ()),
    ("dome_3sheet_9+17+10", 36, (9, 17, 10), "parallel", 0, 36 * 36 + 4, 12, ()),
)

CERTIFIED_4N2_BASELINE_MAP = {
    (c[1], c[2], c[3]): c[4] for c in EXPECTED_31_FULL_4N2_CASES
}


def make_stability_provenance(N, sheet_sizes, grad_o2_inf, o2_inertia, d2=D2_BASE, sector_key=None):
    """
    Registry-backed 4-field stability provenance ensuring every non-full-4N^2-tested
    configuration literally carries stability_scope = 'O2_subspace_3Nm1_only_full_4N2_untested',
    while separately encoding full_4N2_tested, o2_stationary_verified, and O(2) quotient
    local-minimum vs saddle classification.
    """
    sz_t = tuple(int(s) for s in sheet_sizes)
    sec_k = sector_key if sector_key is not None else ("single" if len(sz_t) == 1 else "parallel")
    key = (int(N), sz_t, sec_k)
    if abs(float(d2) - D2_BASE) < 1e-12 and key in CERTIFIED_4N2_BASELINE_MAP:
        full_tested = bool(1)
        scope = (
            "full_4N2_and_O2_subspace_verified_quotient_local_min"
            if CERTIFIED_4N2_BASELINE_MAP[key] == 0
            else "O2_subspace_min_full_4N2_transverse_saddle_verified"
        )
    else:
        full_tested = bool(0)
        scope = "O2_subspace_3Nm1_only_full_4N2_untested"
    o2_stat = bool(float(grad_o2_inf) < 1e-11)
    o2_cls = "O2_quotient_local_min" if int(o2_inertia[0]) == 0 else "O2_saddle"
    return {
        "sector_key": sec_k,
        "stability_scope": scope,
        "full_4N2_tested": full_tested,
        "o2_stationary_verified": o2_stat,
        "o2_subspace_classification": o2_cls,
    }


def z2_link_reflection_asymmetry(theta, N):
    """Relative axial Z_2 link-reflection asymmetry ||u - u[::-1]||_2 / ||u||_2."""
    u = theta[: N - 1]
    return float(np.linalg.norm(u - u[::-1]) / max(float(np.linalg.norm(u)), 1e-30))


def solve_unpinched_ker4_beyond_trf_trap(eng, Q, y_init, c_step, d2=D2_BASE):
    """
    Locate a genuine unpinched Z_2-even ker(D_K) = 4 stationary saddle when naive
    continuation encounters a nonzero-residual local TRF merit minimum yg:
      1. Characterize the local TRF merit trap yg of 0.5 * ||Q^T grad(Q y)||_2^2,
      2. Step across the fold ridge along y_seed = yg + c_step * fg / ||fg||_2,
      3. Converge Powell dogleg root-finding with analytic chiral-Loewner Jacobian to < 1e-13.
    """
    ls = least_squares(
        lambda yv: Q.T @ eng.action_and_grad(Q @ yv, d2=d2)[1],
        y_init,
        jac=lambda yv: Q.T @ exact_chiral_loewner_hessian_o2(eng, Q @ yv, d2=d2) @ Q,
        method="trf",
        ftol=1e-15,
        xtol=1e-15,
        gtol=1e-15,
        max_nfev=100,
    )
    yg = ls.x.copy()
    th_trap = Q @ yg
    S_trap, g_trap, _ = eng.eval_action_grad_eigs(th_trap, d2=d2)
    fg = Q.T @ g_trap
    fg_norm = float(np.linalg.norm(fg))
    H_trap = exact_chiral_loewner_hessian_o2(eng, th_trap, d2=d2)
    Hy_trap = 0.5 * (Q.T @ H_trap @ Q + (Q.T @ H_trap @ Q).T)
    hey_trap = np.linalg.eigvalsh(Hy_trap)
    trap_info = {
        "S_pure_trap": S_trap,
        "grad_Qeven_l2_norm": fg_norm,
        "merit_stationarity_Hy_gy_l2": float(np.linalg.norm(Hy_trap @ fg)),
        "min_abs_Qeven_hess_eig": float(np.min(np.abs(hey_trap))),
    }
    y_seed = yg + float(c_step) * (fg / max(fg_norm, 1e-30))
    sol = root(
        lambda yv: Q.T @ eng.action_and_grad(Q @ yv, d2=d2)[1],
        y_seed,
        jac=lambda yv: Q.T @ exact_chiral_loewner_hessian_o2(eng, Q @ yv, d2=d2) @ Q,
        method="hybr",
        tol=1e-13,
    )
    th_root = Q @ sol.x
    _, g_root = eng.action_and_grad(th_root, d2=d2)
    _check(
        float(np.max(np.abs(g_root))) < 1e-11 and float(np.min(np.abs(th_root[: eng.N - 1]))) > 0.20,
        f"Unpinched ker=4 ridge-step root failed at N={eng.N}, d2={d2}: |g|={np.max(np.abs(g_root))}, "
        f"min|u|={np.min(np.abs(th_root[: eng.N - 1]))}",
    )
    return th_root, trap_info


def run_section2_full_4n2_and_round_s2_stacks(lib1_base):
    log("\n" + "=" * 80)
    log("SECTION 2: Full-4N^2 Stability (N=12..36), q=2 Buckling & Round-S^2 Dome Stacks")
    log("=" * 80)

    tol_z = 1e-5
    ker4_energies = {}
    for N in range(7, 25):
        S_k4, _, _ = O2BlockDiracEngine(N).eval_action_grad_eigs(lib1_base[N])
        ker4_energies[N] = S_k4

    # 2A. Reconstruct Paper XXIV's opposite-chirality Brane-Antibrane branch (downward from N = 24 -> 10)
    eng24 = O2BlockDiracEngine(24)
    H24_k4 = exact_chiral_loewner_hessian_o2(eng24, lib1_base[24])
    _, hv24 = np.linalg.eigh(H24_k4)
    th_p24_24, _, _, _, _ = optimize_o2_stationary(
        eng24, lib1_base[24] + 0.08 * hv24[:, 0], lbfgs_gtol=1e-9, lbfgs_maxiter=400, gtol_final=1e-12
    )
    opposite_thetas = {24: th_p24_24}
    th_p, N_p = th_p24_24, 24
    for N_d in (23, 22, 20, 18, 16, 14, 12, 10):
        eng_d = O2BlockDiracEngine(N_d)
        th_init = continue_o2_asymmetric(th_p, N_p, N_d, preserve_pinched_zero=True)
        th_d, _, g_d, _, _ = optimize_o2_stationary(
            eng_d, th_init, lbfgs_gtol=1e-9, lbfgs_maxiter=350, gtol_final=1e-12, compute_hess=False
        )
        _check(float(np.max(np.abs(g_d))) < 1e-11, f"Downward opposite-chirality stationarity failed at N={N_d}")
        opposite_thetas[N_d] = th_d
        th_p, N_p = th_d, N_d

    # 2B. Construct parallel-chirality Brane-Brane equal-split stacks (N = 10..22)
    #     and unequal 2-sheet splits + tapered 3/4-sheet dome stacks (N = 11..36)
    parallel_thetas = {}
    for N_eq in (10, 12, 14, 16, 18, 20, 22):
        ms = N_eq // 2
        eng_eq = O2BlockDiracEngine(N_eq)
        th0 = build_multisheet_o2_seed([ms, ms], {}, mode="s2_parallel_w", sep=0.56)
        th_c, _S_c, g_c, _, _ = optimize_o2_stationary(
            eng_eq, th0, lbfgs_gtol=1e-8, lbfgs_maxiter=300, gtol_final=1e-12, compute_hess=False
        )
        _check(
            abs(th_c[ms - 1]) < 1e-8 and float(np.max(np.abs(g_c))) < 1e-11,
            f"Failed to converge parallel {ms}+{ms} stack at N={N_eq}",
        )
        parallel_thetas[N_eq] = th_c

    unequal_split_records = []
    unequal_thetas = {}
    for N_u, nA, nB in ((11, 5, 6), (12, 5, 7), (14, 6, 8), (16, 7, 9)):
        eng_u = O2BlockDiracEngine(N_u)
        th0 = build_multisheet_o2_seed([nA, nB], {}, mode="s2_parallel_w", sep=0.56)
        th_c, S_c, g_c, _, he_c = optimize_o2_stationary(
            eng_u, th0, lbfgs_gtol=1e-8, lbfgs_maxiter=300, gtol_final=1e-12, compute_hess=True
        )
        nn_u = int(np.sum(he_c < -tol_z))
        nz_u = int(np.sum(np.abs(he_c) <= tol_z))
        np_u = int(np.sum(he_c > tol_z))
        _check(
            abs(th_c[nA - 1]) < 1e-8 and float(np.max(np.abs(g_c))) < 1e-11 and nn_u == 0 and nz_u == 3,
            f"Unequal split {nA}+{nB} at N={N_u} O(2) check failed",
        )
        gn_u = float(np.max(np.abs(g_c)))
        best_u = {
            "N": N_u,
            "split": [nA, nB],
            "sheet_sizes": [nA, nB],
            **make_stability_provenance(N_u, [nA, nB], gn_u, [nn_u, nz_u, np_u], sector_key="parallel"),
            "S_pure": S_c,
            "S_pure_ker4": ker4_energies[N_u],
            "delta_E_minus_ker4": S_c - ker4_energies[N_u],
            "grad_o2_inf": gn_u,
            "o2_inertia": [nn_u, nz_u, np_u],
            "min_positive_o2_eig": float(np.min(he_c[he_c > tol_z])),
            "u_pinch_abs": float(abs(th_c[nA - 1])),
        }
        unequal_thetas[(N_u, nA, nB)] = th_c
        unequal_split_records.append(best_u)
        log(f"  [Unequal split N={N_u:2d} ({nA}+{nB})]: S={best_u['S_pure']:.10f} "
            f"(dE_vs_ker4={best_u['delta_E_minus_ker4']:+.6f}), O(2)_inertia={best_u['o2_inertia']}")

    # Optimize unequal 2-sheet & tapered 3/4-sheet dome configurations for full-4N^2 certifications (N = 19..36)
    dome_4n2_specs = [
        (19, (9, 10)),
        (19, (4, 11, 4)),
        (20, (9, 11)),
        (20, (4, 11, 5)),
        (21, (10, 11)),
        (21, (5, 11, 5)),
        (22, (5, 12, 5)),
        (22, (10, 12)),
        (24, (6, 12, 6)),
        (24, (3, 9, 9, 3)),
        (28, (7, 14, 7)),
        (28, (3, 11, 11, 3)),
        (32, (8, 16, 8)),
        (32, (3, 13, 13, 3)),
        (36, (9, 17, 10)),
    ]
    dome_small_thetas = {}
    dome_small_hess_cache = {}
    for N_ds, part_t in dome_4n2_specs:
        eng_ds = O2BlockDiracEngine(N_ds)
        th0_ds = build_multisheet_o2_seed(list(part_t), {}, mode="s2_parallel_w", sep=0.55)
        th_ds, _S_ds, g_ds, H_ds, he_ds = optimize_o2_stationary(
            eng_ds, th0_ds, lbfgs_gtol=1e-8, lbfgs_maxiter=300, gtol_final=1e-12, compute_hess=True
        )
        p_ds = [int(i) for i in np.where(np.abs(th_ds[: N_ds - 1]) < 1e-6)[0]]
        sz_ds = tuple(np.diff([0] + [p + 1 for p in p_ds] + [N_ds]).tolist())
        _check(
            float(np.max(np.abs(g_ds))) < 1e-11 and sz_ds == part_t and int(np.sum(he_ds < -tol_z)) == 0,
            f"Dome O(2) preparation failed on N={N_ds}, part={part_t}: got {sz_ds}",
        )
        dome_small_thetas[(N_ds, part_t)] = th_ds
        dome_small_hess_cache[(N_ds, part_t)] = (th_ds, H_ds, he_ds)

    # Verify exact integer thresholds at d2 = 0.005:
    #   (i)  1 -> 2 sheets at N = 12 (N=11 ker=4 < 5+6 vs N=12 6+6 < ker=4)
    #   (ii) 2 -> 3 sheets over tested dome partitions at N = 22 (N=21 [10,11] < [5,11,5] vs N=22 [5,12,5] < [10,12] < [11,11])
    rec_11 = next(r for r in unequal_split_records if r["N"] == 11)
    S12_par, _, _ = O2BlockDiracEngine(12).eval_action_grad_eigs(parallel_thetas[12])
    S10_par, _, _ = O2BlockDiracEngine(10).eval_action_grad_eigs(parallel_thetas[10])
    S21_2s, _, _ = O2BlockDiracEngine(21).eval_action_grad_eigs(dome_small_thetas[(21, (10, 11))])
    S21_3s, _, _ = O2BlockDiracEngine(21).eval_action_grad_eigs(dome_small_thetas[(21, (5, 11, 5))])
    S22_3s, _, _ = O2BlockDiracEngine(22).eval_action_grad_eigs(dome_small_thetas[(22, (5, 12, 5))])
    S22_2s_asym, _, _ = O2BlockDiracEngine(22).eval_action_grad_eigs(dome_small_thetas[(22, (10, 12))])
    S22_2s_eq, _, _ = O2BlockDiracEngine(22).eval_action_grad_eigs(parallel_thetas[22])

    _check(S10_par > ker4_energies[10] + 1e-3, f"Expected N=10 ker=4 < 5+5, got {ker4_energies[10]} vs {S10_par}")
    _check(rec_11["S_pure"] > ker4_energies[11] + 1e-4, f"Expected N=11 ker=4 < 5+6, got {rec_11}")
    _check(S12_par < ker4_energies[12] - 1e-2, f"Expected N=12 6+6 < ker=4, got {S12_par} vs {ker4_energies[12]}")
    _check(S21_2s < S21_3s - 1e-2, f"Expected N=21 [10,11] < [5,11,5], got {S21_2s} vs {S21_3s}")
    _check(S22_3s < S22_2s_asym - 1e-2 and S22_2s_asym < S22_2s_eq - 1e-3,
           f"Expected N=22 [5,12,5] < [10,12] < [11,11], got {S22_3s}, {S22_2s_asym}, {S22_2s_eq}")

    coexistence_threshold_d2_base = {
        "d2": D2_BASE,
        "N_coex_1_to_2_integer": 12,
        "N10_S_ker4": ker4_energies[10],
        "N10_S_5plus5_parallel": S10_par,
        "N10_delta_E_2_minus_1": S10_par - ker4_energies[10],
        "N11_S_ker4": ker4_energies[11],
        "N11_S_5plus6_parallel": rec_11["S_pure"],
        "N11_delta_E_2_minus_1": rec_11["delta_E_minus_ker4"],
        "N12_S_ker4": ker4_energies[12],
        "N12_S_6plus6_parallel": S12_par,
        "N12_delta_E_2_minus_1": S12_par - ker4_energies[12],
        "N_coex_2_to_3_dome_integer": 22,
        "N21_S_2sheet_10plus11": S21_2s,
        "N21_S_3sheet_5plus11plus5": S21_3s,
        "N21_delta_E_3dome_minus_2sheet": S21_3s - S21_2s,
        "N22_S_3sheet_5plus12plus5": S22_3s,
        "N22_S_2sheet_10plus12": S22_2s_asym,
        "N22_S_2sheet_11plus11_equal": S22_2s_eq,
        "N22_delta_E_3dome_minus_best_2sheet": S22_3s - S22_2s_asym,
    }

    # 2C. Reconstruct Paper XXIV's unconstrained 4N^2 N = 12 Seed 23 & match against O(2) 5+7
    log("\n--- Reconstructing Unconstrained 4N^2 N = 12 Seed 23 & 6-Col FD4 Hessian Check ---")
    N12 = 12
    IN12 = np.eye(N12, dtype=np.complex128)
    rg23 = np.random.default_rng(23)
    hs_init_23 = []
    for _ in range(4):
        A = rg23.normal(size=(N12, N12)) + 1.0j * rg23.normal(size=(N12, N12))
        H = 0.5 * (A + A.conj().T) - (np.trace(A + A.conj().T) / (2.0 * float(N12))) * IN12
        H *= 0.5 / float(np.linalg.norm(H, "fro"))
        hs_init_23.append(H)
    res_s23 = cg_newton_lbfgsb_optimize(
        action_and_grad_2N2, pack_hermitian_4(hs_init_23, N12), args=(N12,), gtol_lbfgs=1e-11, polish_gtol=1e-12
    )
    S_s23, g_s23, ev_s23 = eval_2N2_chiral(res_s23.x, N12)
    gn_s23 = float(np.max(np.abs(g_s23)))
    _check(gn_s23 < 1e-11, f"Seed 23 stationarity failed: {gn_s23}")
    hs_s23 = unpack_hermitian_4(res_s23.x, N12)
    obs_s23 = compute_extended_observables(hs_s23, ev_s23, N12, compute_delta_mod=True)
    blk_s23 = analyze_reducible_blocks_4N2(hs_s23, N12)
    H_s23, rk_s23 = exact_loewner_dk_hessian_4N2(res_s23.x, N12)
    he_s23 = np.linalg.eigvalsh(H_s23)
    sym_rk_s23, U_sym_s23 = symmetry_orbit_rank(hs_s23, N12)
    null_res_s23 = float(np.linalg.norm(H_s23 @ U_sym_s23, "fro"))

    # 4-pt central FD spot-check on 6 spread columns of 576 x 576 H_s23 (< 1e-8)
    eps_fd4 = 1e-4
    col_diffs = []
    for col_j in (0, 73, 145, 289, 411, 575):
        d = np.zeros_like(res_s23.x)
        d[col_j] = eps_fd4
        _, gp1 = action_and_grad_2N2(res_s23.x + d, N12)
        _, gm1 = action_and_grad_2N2(res_s23.x - d, N12)
        _, gp2 = action_and_grad_2N2(res_s23.x + 2.0 * d, N12)
        _, gm2 = action_and_grad_2N2(res_s23.x - 2.0 * d, N12)
        col_fd4 = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps_fd4)
        col_diffs.append(float(np.max(np.abs(H_s23[:, col_j] - col_fd4))))
    fd4_6col_diff = max(col_diffs)
    _check(fd4_6col_diff < 1e-8, f"N=12 6-col FD4 Hessian check failed: {fd4_6col_diff}")

    nn_s23 = int(np.sum(he_s23 < -tol_z))
    nz_s23 = int(np.sum(np.abs(he_s23) <= tol_z))
    np_s23 = int(np.sum(he_s23 > tol_z))
    min_pos_s23 = float(np.min(he_s23[he_s23 > tol_z]))
    _check(nn_s23 == 0 and nz_s23 == 149 and sym_rk_s23 == 149 and null_res_s23 < 1e-10,
           f"Seed 23 4N^2 inertia/orbit check failed: ({nn_s23},{nz_s23},{np_s23}), rk={sym_rk_s23}")
    _check(blk_s23["block_sizes"] == [7, 5] and blk_s23["two_block_relative_geometry"]["relative_chirality_product_sign"] == 1,
           f"Seed 23 block structure mismatch: {blk_s23['block_sizes']}")

    # 2D. Full-4N^2 Frobenius Hessian Certifications Across N = 12 -> 36 (31 Crystals, up to dim = 5184!)
    #     Using exact_charge_sector_4N2_hessian (plus dense 576x576 parity & nullspace check at N = 12)
    log("\n--- Certifying 31 Full-4N^2 Frobenius Hessians Across N = 12 -> 36 (up to 5184 x 5184) ---")
    # Tuple layout: (label, N_c, th_c, exp_n_neg, exp_n0, exp_ker, exp_chi_2blk, expect_unbuckled_round_s2)
    full_4n2_cases = [
        ("irreducible_ker4", 12, lib1_base[12], 0, 12 * 12 + 8, 4, None, False),
        ("parallel_brane_brane_6+6", 12, parallel_thetas[12], 0, 12 * 12 + 5, 8, +1, True),
        ("opposite_brane_antibrane_6+6", 12, opposite_thetas[12], 0, 12 * 12 + 5, 8, -1, True),
        ("unequal_parallel_5+7", 12, unequal_thetas[(12, 5, 7)], 0, 12 * 12 + 5, 8, +1, True),
        ("irreducible_ker4", 14, lib1_base[14], 0, 14 * 14 + 8, 4, None, False),
        ("parallel_brane_brane_7+7", 14, parallel_thetas[14], 0, 14 * 14 + 5, 8, +1, True),
        ("opposite_brane_antibrane_7+7", 14, opposite_thetas[14], 0, 14 * 14 + 5, 8, -1, True),
        ("irreducible_ker4", 16, lib1_base[16], 0, 16 * 16 + 8, 4, None, False),
        ("parallel_brane_brane_8+8", 16, parallel_thetas[16], 0, 16 * 16 + 5, 8, +1, True),
        ("opposite_brane_antibrane_8+8", 16, opposite_thetas[16], 0, 16 * 16 + 5, 8, -1, True),
        ("irreducible_ker4_q2_saddle", 18, lib1_base[18], 2, 18 * 18 + 8, 4, None, False),
        ("parallel_brane_brane_9+9", 18, parallel_thetas[18], 0, 18 * 18 + 5, 8, +1, True),
        ("opposite_brane_antibrane_9+9", 18, opposite_thetas[18], 0, 18 * 18 + 5, 8, -1, True),
        ("unequal_2sheet_9+10", 19, dome_small_thetas[(19, (9, 10))], 0, 19 * 19 + 7, 8, None, False),
        ("dome_3sheet_4+11+4", 19, dome_small_thetas[(19, (4, 11, 4))], 0, 19 * 19 + 4, 12, None, True),
        ("irreducible_ker4_q1_q2_saddle", 20, lib1_base[20], 4, 20 * 20 + 8, 4, None, False),
        ("parallel_buckled_10+10_q2_saddle", 20, parallel_thetas[20], 2, 20 * 20 + 7, 8, None, False),
        ("opposite_buckled_10+10_q2_saddle", 20, opposite_thetas[20], 2, 20 * 20 + 7, 8, None, False),
        ("unequal_2sheet_9+11", 20, dome_small_thetas[(20, (9, 11))], 0, 20 * 20 + 7, 8, None, False),
        ("dome_3sheet_4+11+5", 20, dome_small_thetas[(20, (4, 11, 5))], 0, 20 * 20 + 4, 12, None, True),
        ("unequal_2sheet_10+11", 21, dome_small_thetas[(21, (10, 11))], 0, 21 * 21 + 7, 8, None, False),
        ("dome_3sheet_5+11+5", 21, dome_small_thetas[(21, (5, 11, 5))], 0, 21 * 21 + 4, 12, None, True),
        ("dome_3sheet_5+12+5", 22, dome_small_thetas[(22, (5, 12, 5))], 0, 22 * 22 + 4, 12, None, True),
        ("unequal_2sheet_10+12", 22, dome_small_thetas[(22, (10, 12))], 0, 22 * 22 + 7, 8, None, False),
        ("dome_3sheet_6+12+6", 24, dome_small_thetas[(24, (6, 12, 6))], 0, 24 * 24 + 4, 12, None, True),
        ("dome_4sheet_3+9+9+3", 24, dome_small_thetas[(24, (3, 9, 9, 3))], 0, 24 * 24 + 3, 16, None, True),
        ("dome_3sheet_7+14+7", 28, dome_small_thetas[(28, (7, 14, 7))], 0, 28 * 28 + 4, 12, None, True),
        ("dome_4sheet_3+11+11+3", 28, dome_small_thetas[(28, (3, 11, 11, 3))], 0, 28 * 28 + 3, 16, None, True),
        ("dome_3sheet_8+16+8", 32, dome_small_thetas[(32, (8, 16, 8))], 0, 32 * 32 + 4, 12, None, True),
        ("dome_4sheet_3+13+13+3", 32, dome_small_thetas[(32, (3, 13, 13, 3))], 0, 32 * 32 + 3, 16, None, True),
        ("dome_3sheet_9+17+10", 36, dome_small_thetas[(36, (9, 17, 10))], 0, 36 * 36 + 4, 12, None, True),
    ]

    full_4n2_records = []
    he_5plus7_12 = None
    ev_5plus7_12 = None
    S_5plus7_12 = None
    charge_vs_dense_12_err = None
    q2_buckling_witnesses = []

    for label, N_c, th_c, exp_n_neg, exp_n0, exp_ker, exp_chi, exp_round_s2 in full_4n2_cases:
        t_c = time.perf_counter()
        hs_c = o2_theta_to_hs(th_c, N_c)
        x_c = pack_hermitian_4(hs_c, N_c)
        if N_c <= 20:
            S_c, g_4n2, ev_half = eval_2N2_chiral(x_c, N_c)
            if N_c == 20 and label == "dome_3sheet_4+11+5":
                S_cb, g_4n2_cb, ev_cb = eval_4N2_palais_via_c_blocks(th_c, N_c)
                _check(
                    abs(S_cb - S_c) < 1e-12
                    and float(np.max(np.abs(g_4n2_cb - g_4n2))) < 1e-12
                    and float(np.max(np.abs(ev_cb - np.sort(ev_half)))) < 1e-12,
                    "N=20 C-sector full-4N^2 Palais gradient parity vs dense eval_2N2_chiral failed",
                )
        else:
            S_c, g_4n2, ev_half = eval_4N2_palais_via_c_blocks(th_c, N_c)
        palais_inf = float(np.max(np.abs(g_4n2)))
        _check(palais_inf < 1e-11, f"Palais symmetric criticality failed on {label} N={N_c}: {palais_inf}")

        want_q2_vec = label in ("irreducible_ker4_q2_saddle", "parallel_buckled_10+10_q2_saddle")
        hevals, c_meta = exact_charge_sector_4N2_hessian(
            th_c, N_c, extract_eigvec_q=(2 if want_q2_vec else None)
        )
        sym_rk, U_sym = symmetry_orbit_rank(hs_c, N_c, return_basis=(N_c == 12))
        if N_c == 14 and label == "irreducible_ker4":
            sym_rk_svd14, _ = symmetry_orbit_rank(hs_c, N_c, return_basis=True)
            _check(sym_rk == sym_rk_svd14, f"Gram vs SVD symmetry orbit rank mismatch at N=14: {sym_rk} vs {sym_rk_svd14}")
        sym_null_res = None

        if label in ("parallel_brane_brane_6+6", "unequal_parallel_5+7") and N_c == 12:
            H_dense_12, _ = exact_loewner_dk_hessian_4N2(x_c, N_c)
            ev_dense_12 = np.linalg.eigvalsh(H_dense_12)
            diff_12 = float(np.max(np.abs(hevals - ev_dense_12)))
            _check(diff_12 < 1e-11, f"N=12 charge-sector vs dense 4N^2 eig parity failed on {label}: {diff_12}")
            sym_null_res = float(np.linalg.norm(H_dense_12 @ U_sym, "fro"))
            _check(sym_null_res < 1e-10, f"Symmetry nullspace residual too large on {label} N=12: {sym_null_res}")
            if label == "unequal_parallel_5+7":
                charge_vs_dense_12_err = diff_12

        n_neg = int(np.sum(hevals < -tol_z))
        n_zero = int(np.sum(np.abs(hevals) <= tol_z))
        n_pos = int(np.sum(hevals > tol_z))
        min_pos = float(np.min(hevals[hevals > tol_z]))
        min_eig = float(hevals[0])
        neg_q_sectors = {f"q={qk}": float(qv) for qk, qv in c_meta["q_min_eigs"].items() if qv < -tol_z}

        obs_c = compute_extended_observables(hs_c, ev_half, N_c, compute_delta_mod=(N_c <= 20))
        blk_c = analyze_reducible_blocks_4N2(hs_c, N_c) if (exp_chi is not None and N_c <= 20) else None
        pinch_blk_c = analyze_o2_pinched_blocks_fast(th_c, N_c) if exp_ker >= 8 else None

        _check(n_neg == exp_n_neg, f"Expected n_- == {exp_n_neg} in full 4N^2 on {label} N={N_c}, got {n_neg} ({neg_q_sectors})")
        # Continuous symmetry orbit rank provides an exact lower bound n_0 >= sym_rk, saturated here
        _check(n_zero >= sym_rk and n_zero == exp_n0 and sym_rk == exp_n0,
               f"Zero-mode/orbit rank mismatch on {label} N={N_c}: n_0={n_zero}, sym_rk={sym_rk}, exp={exp_n0}")
        _check(obs_c["ker_DK"] == exp_ker, f"ker_DK mismatch on {label} N={N_c}: {obs_c['ker_DK']} != {exp_ker}")
        if blk_c is not None:
            _check(blk_c["commutant_dim"] == 2 and blk_c["max_off_diagonal_block_leak"] < 1e-12,
                   f"Commutant block leak too large on {label} N={N_c}")
            _check(blk_c["two_block_relative_geometry"]["relative_chirality_product_sign"] == exp_chi,
                   f"Relative chirality sign mismatch on {label} N={N_c}")
        if exp_round_s2:
            _check(
                pinch_blk_c is not None
                and pinch_blk_c["max_sheet_R2_spread"] < 1e-11
                and pinch_blk_c["max_sheet_gram_4th_over_1st"] < 1e-13
                and pinch_blk_c["max_sheet_gram_triplet_rel_split"] < 1e-11
                and pinch_blk_c["min_isolated_S2_L2_curvature"] < -1.0,
                f"Expected unbuckled round fuzzy 2-sphere sub-blocks on {label} N={N_c}: {pinch_blk_c}",
            )

        # Direct R^{4N^2} FD4 curvature & energy-drop verification + omitted-transverse-sector negative control!
        if want_q2_vec:
            v_q2 = c_meta["extracted_vec_info"]["v_real"]
            lam_q2 = c_meta["extracted_vec_info"]["eig"]
            fd4_q2 = directional_fd4_curvature_4N2(x_c, v_q2, N_c)
            grad_proj_q2 = abs(float(np.dot(v_q2, g_4n2)))
            S_step, _ = action_and_grad_2N2(x_c + 0.05 * v_q2, N_c)
            dS_step = float(S_step - S_c)
            # Negative control: restricting to the q = 0 azimuthal-invariant sector (or (3N-1) O(2) subspace)
            # gives ZERO negative modes (n_-(q=0) == 0), proving that omitting q >= 1 misses the tachyon!
            q0_eigs = c_meta["q0_eigs"]
            n_neg_q0_only = int(np.sum(q0_eigs < -tol_z))
            min_pos_q0_only = float(np.min(q0_eigs[q0_eigs > tol_z]))
            _check(
                lam_q2 < -0.05
                and abs(fd4_q2 - lam_q2) < 1e-8
                and grad_proj_q2 < 1e-12
                and dS_step < -1e-5
                and n_neg_q0_only == 0
                and min_pos_q0_only > 0.30,
                f"q=2 transverse tachyon FD4 / negative-control check failed on {label} N={N_c}: "
                f"lam={lam_q2}, fd4={fd4_q2}, dS={dS_step}, q0_neg={n_neg_q0_only}",
            )
            q2_buckling_witnesses.append({
                "family_label": label,
                "N": N_c,
                "S_pure_stationary": S_c,
                "q2_eigenvalue_analytic": lam_q2,
                "q2_directional_fd4_4N2": fd4_q2,
                "abs_diff_analytic_vs_fd4": abs(fd4_q2 - lam_q2),
                "stationary_grad_projection": grad_proj_q2,
                "delta_S_at_eps_0p05_along_q2": dS_step,
                "omitted_transverse_q0_only_n_neg": n_neg_q0_only,
                "omitted_transverse_q0_only_min_pos": min_pos_q0_only,
            })

        if label == "unequal_parallel_5+7" and N_c == 12:
            he_5plus7_12 = hevals
            ev_5plus7_12 = np.sort(ev_half)
            S_5plus7_12 = S_c

        dt_c = time.perf_counter() - t_c
        dE_k4 = (S_c - ker4_energies[N_c]) if N_c in ker4_energies else None
        dE_str = f"dE_vs_ker4={dE_k4:+.5f}, " if dE_k4 is not None else ""
        eig_tag = f"min_eig={min_eig:+.5f}" if n_neg > 0 else f"min_+={min_pos:.5f}"
        log(f"  [{label:33s} N={N_c:2d} ({dt_c:4.1f}s)]: S={S_c:10.6f} ({dE_str}"
            f"|g_4N2|={palais_inf:.1e}, 4N^2=({n_neg},{n_zero},{n_pos}), {eig_tag})")

        sz_4n2 = pinch_blk_c["sheet_sizes_ordered"] if pinch_blk_c is not None else [N_c]
        sec_k_4n2 = "single" if len(sz_4n2) == 1 else ("opposite" if exp_chi == -1 or "opposite" in label else "parallel")
        full_4n2_records.append({
            "family_label": label,
            "N": N_c,
            "dim_4N2": 4 * N_c * N_c,
            "sheet_sizes": sz_4n2,
            "sector_key": sec_k_4n2,
            "stability_scope": (
                "full_4N2_and_O2_subspace_verified_quotient_local_min"
                if n_neg == 0
                else "O2_subspace_min_full_4N2_transverse_saddle_verified"
            ),
            "full_4N2_tested": bool(1),
            "o2_stationary_verified": bool(palais_inf < 1e-11),
            "o2_subspace_classification": "O2_quotient_local_min",
            "S_pure": S_c,
            "S_pure_irreducible_ker4": ker4_energies.get(N_c),
            "delta_E_minus_ker4": dE_k4,
            "palais_grad_4N2_inf_norm": palais_inf,
            "symmetry_orbit_rank": sym_rk,
            "symmetry_nullspace_frob_residual_dense_N12": sym_null_res,
            "hessian_4N2_inertia": [n_neg, n_zero, n_pos],
            "min_4N2_eig": min_eig,
            "min_positive_4N2_eig": min_pos,
            "negative_charge_sector_min_eigs": neg_q_sectors,
            "unbuckled_round_s2_subblocks_verified": bool(exp_round_s2),
            "max_sheet_R2_spread": (pinch_blk_c["max_sheet_R2_spread"] if pinch_blk_c is not None else obs_c["R2_spread"]),
            "observables": obs_c,
            "pinched_block_summary": pinch_blk_c,
            "commutant_two_block_decomposition": blk_c,
        })

    # Verify numerical action, D_K^2-spectrum, block-invariant, and full-4N^2 Hessian-spectrum
    # agreement between unconstrained Seed 23 (7+5) and O(2) 5+7 at N = 12!
    rec_5plus7_4n2 = next(r for r in full_4n2_records if r["family_label"] == "unequal_parallel_5+7" and r["N"] == 12)
    seed23_vs_o2_5plus7_dS = abs(S_s23 - S_5plus7_12)
    seed23_vs_o2_5plus7_dspec = float(np.max(np.abs(np.sort(ev_s23) - ev_5plus7_12)))
    seed23_vs_o2_5plus7_dhess = float(np.max(np.abs(he_s23 - he_5plus7_12)))
    seed23_vs_o2_5plus7_dcom = abs(
        blk_s23["two_block_relative_geometry"]["delta_com_norm"]
        - rec_5plus7_4n2["pinched_block_summary"]["adjacent_com_spacings"][0]
    )
    _check(
        seed23_vs_o2_5plus7_dS < 1e-11
        and seed23_vs_o2_5plus7_dspec < 1e-11
        and seed23_vs_o2_5plus7_dhess < 1e-8
        and seed23_vs_o2_5plus7_dcom < 1e-10,
        f"Seed 23 vs O(2) 5+7 invariant agreement failed: dS={seed23_vs_o2_5plus7_dS}, "
        f"dspec={seed23_vs_o2_5plus7_dspec}, dhess={seed23_vs_o2_5plus7_dhess}, dcom={seed23_vs_o2_5plus7_dcom}",
    )
    log(f"  [Seed 23 (7+5) vs O(2) 5+7 spectral/invariant agreement]: |dS|={seed23_vs_o2_5plus7_dS:.2e}, "
        f"max|d_D2|={seed23_vs_o2_5plus7_dspec:.2e}, max|d_eig(H_4N2)|={seed23_vs_o2_5plus7_dhess:.2e}, "
        f"|d_COM|={seed23_vs_o2_5plus7_dcom:.2e}, charge_vs_dense_12={charge_vs_dense_12_err:.2e}")

    seed23_record = {
        "N": 12,
        "seed": 23,
        "sheet_sizes": [7, 5],
        "stability_scope": "full_4N2_and_O2_subspace_verified_quotient_local_min",
        "full_4N2_tested": bool(1),
        "o2_stationary_verified": bool(gn_s23 < 1e-11),
        "o2_subspace_classification": "O2_quotient_local_min",
        "S_pure": S_s23,
        "grad_4N2_inf_norm": gn_s23,
        "loewner_rank": rk_s23,
        "loewner_vs_fd4_6col_max_diff": fd4_6col_diff,
        "charge_sector_vs_dense_all_576_eigs_max_diff": charge_vs_dense_12_err,
        "symmetry_orbit_rank": sym_rk_s23,
        "symmetry_nullspace_frob_residual": null_res_s23,
        "hessian_4N2_inertia": [nn_s23, nz_s23, np_s23],
        "min_positive_4N2_eig": min_pos_s23,
        "abs_action_diff_vs_o2_5plus7": seed23_vs_o2_5plus7_dS,
        "max_D2_spec_diff_vs_o2_5plus7": seed23_vs_o2_5plus7_dspec,
        "max_hess_4N2_eig_diff_vs_o2_5plus7": seed23_vs_o2_5plus7_dhess,
        "abs_delta_com_diff_vs_o2_5plus7": seed23_vs_o2_5plus7_dcom,
        "observables": obs_s23,
        "block_decomposition": blk_s23,
    }

    # 2E. Commutant Round-S^2 Stack Sweep (N = 10..18) & Intra-Brane SO(3) -> O(2) Buckling at N = 18 -> 20
    log("\n--- Commutant Round-S^2 Stack Sweep (10 <= N <= 18) & N = 18 -> 20 Buckling ---")
    stack_buckling_records = []
    for N_b in (10, 12, 14, 16, 18, 20):
        ms = N_b // 2
        eng_b = O2BlockDiracEngine(N_b)
        for sector_name, th_b, exp_chi in (
            ("parallel_brane_brane", parallel_thetas[N_b], +1),
            ("opposite_brane_antibrane", opposite_thetas[N_b], -1),
        ):
            S_b, _g_b, _ev_b = eng_b.eval_action_grad_eigs(th_b)
            H_o2_b = exact_chiral_loewner_hessian_o2(eng_b, th_b)
            he_o2_b = np.linalg.eigvalsh(H_o2_b)
            nn_b = int(np.sum(he_o2_b < -tol_z))
            nz_b = int(np.sum(np.abs(he_o2_b) <= tol_z))
            min_pos_o2 = float(np.min(he_o2_b[he_o2_b > tol_z]))
            _check(nn_b == 0 and nz_b == 3, f"Stack O(2) stability failed on {sector_name} N={N_b}")

            hs_b = o2_theta_to_hs(th_b, N_b)
            blk_b = analyze_reducible_blocks_4N2(hs_b, N_b)
            rJ_global = o2_so2_invariant_z2_residual(th_b, N_b)
            w_A = th_b[2 * N_b - 1 : 2 * N_b - 1 + ms]
            w_span_sheet0 = float(np.max(w_A) - np.min(w_A))

            b0, b1 = blk_b["blocks"][0], blk_b["blocks"][1]
            max_sheet_r2_spread = max(b0["R2_spread"], b1["R2_spread"])
            max_sheet_g4_ratio = max(b0["gram_4th_over_1st"], b1["gram_4th_over_1st"])
            max_sheet_trip_split = max(b0["gram_triplet_rel_split"], b1["gram_triplet_rel_split"])
            rg = blk_b["two_block_relative_geometry"]

            _check(blk_b["block_sizes"] == [ms, ms] and blk_b["max_off_diagonal_block_leak"] < 1e-12,
                   f"Block sizes/leak failed on {sector_name} N={N_b}")
            _check(rg["transverse_3plane_leak_block0"] < 1e-12 and rg["transverse_3plane_leak_block1"] < 1e-12,
                   f"4th-axis alignment failed on {sector_name} N={N_b}")
            _check(0.54 < rg["delta_com_norm"] < 0.61, f"|Delta c_4| out of range on {sector_name} N={N_b}: {rg['delta_com_norm']}")
            _check(b0["isolated_S2_L2_curvature"] < -1.0, f"Expected isolated S^2_{ms} L=2 tachyon (<0)")

            if N_b <= 18:
                _check(max_sheet_r2_spread < 1e-12 and max_sheet_g4_ratio < 1e-14 and max_sheet_trip_split < 1e-12,
                       f"Expected exact round S^2_{ms} blocks at N={N_b} ({sector_name}), got R2_sp={max_sheet_r2_spread}")
                _check(rg["relative_chirality_product_sign"] == exp_chi,
                       f"Chirality sign mismatch at N={N_b} ({sector_name})")
                if sector_name == "opposite_brane_antibrane":
                    _check(rJ_global < 1e-10, f"Expected r_J < 1e-10 on opposite stack at N={N_b}, got {rJ_global}")
            else:
                _check(max_sheet_r2_spread > 0.10 and max_sheet_g4_ratio > 0.015,
                       f"Expected buckled 4D O(2) cup blocks at N=20 ({sector_name}), got R2_sp={max_sheet_r2_spread}, g4/g1={max_sheet_g4_ratio}")
                if sector_name == "parallel_brane_brane":
                    _check(w_span_sheet0 > 0.15, f"Expected w_span > 0.15 on parallel buckled stack at N=20, got {w_span_sheet0}")
                if sector_name == "opposite_brane_antibrane":
                    _check(rJ_global > 0.15, f"Expected r_J > 0.15 on opposite buckled stack at N=20, got {rJ_global}")

            if sector_name == "opposite_brane_antibrane" or N_b in (10, 18, 20):
                log(f"  [{sector_name:24s} N={N_b:2d} ({ms:2d}+{ms:2d})]: S={S_b:.8f}, "
                    f"|dc4|={rg['delta_com_norm']:.5f}, sheet_R2_sp={max_sheet_r2_spread:.2e}, "
                    f"sheet_g4/g1={max_sheet_g4_ratio:.2e}, r_J={rJ_global:.3e}, min+_O2={min_pos_o2:.4f}")

            gn_b = float(np.max(np.abs(_g_b)))
            np_b = int(np.sum(he_o2_b > tol_z))
            in_b = [nn_b, nz_b, np_b]
            sec_k_b = "parallel" if sector_name == "parallel_brane_brane" else "opposite"
            stack_buckling_records.append({
                "N": N_b,
                "m_sheet": ms,
                "sheet_sizes": [ms, ms],
                "sector": sector_name,
                **make_stability_provenance(N_b, [ms, ms], gn_b, in_b, sector_key=sec_k_b),
                "S_pure": S_b,
                "delta_E_minus_ker4": S_b - ker4_energies[N_b],
                "grad_o2_inf": gn_b,
                "o2_inertia": in_b,
                "min_positive_o2_eig": min_pos_o2,
                "so2_invariant_z2_rJ": rJ_global,
                "sheet0_w_span": w_span_sheet0,
                "max_sheet_R2_spread": max_sheet_r2_spread,
                "max_sheet_gram_4th_over_1st": max_sheet_g4_ratio,
                "max_sheet_gram_triplet_rel_split": max_sheet_trip_split,
                "isolated_S2_L2_curvature": b0["isolated_S2_L2_curvature"],
                "delta_com_norm_axis4": rg["delta_com_norm"],
                "max_transverse_3plane_com_leak": max(rg["transverse_3plane_leak_block0"], rg["transverse_3plane_leak_block1"]),
                "relative_chirality_product_sign": rg["relative_chirality_product_sign"],
            })

    return {
        "coexistence_threshold_d2_0p005": coexistence_threshold_d2_base,
        "unequal_o2_two_sheet_splits": unequal_split_records,
        "N12_seed23_resolution": seed23_record,
        "full_4N2_frobenius_hessian_certifications": full_4n2_records,
        "q2_transverse_buckling_fd4_and_negative_controls": q2_buckling_witnesses,
        "commutant_round_s2_stacks_and_N18_to_N20_buckling": stack_buckling_records,
        "_parallel_thetas": parallel_thetas,
        "_opposite_thetas": opposite_thetas,
        "_dome_small_hess_cache": dome_small_hess_cache,
    }


# =============================================================================
# 6. Section 3: Large-N O(2) Phase Diagram, Equal-Split & Parabolic Dome Cascades
# =============================================================================

CANONICAL_EQUAL_SPLIT_M_SCHEDULE = {
    10: (2,),
    12: (2, 3),
    14: (2,),
    16: (2,),
    18: (2, 3),
    20: (2,),
    22: (2,),
    24: (2, 3, 4),
    28: (2, 3),
    32: (2, 3, 4),
    40: (2, 3, 4),
    48: (2, 3),
    56: (2, 3),
    64: (2, 3),
    72: (2, 3),
    76: (2, 3),
    78: (2, 3),
    80: (2, 3, 4),
    88: (2, 3),
    96: (2, 3, 4),
    104: (2, 3, 4),
    112: (3,),
}

CANONICAL_DOME_SCHEDULE = (
    (19, ((9, 10), (4, 11, 4))),
    (20, ((10, 10), (9, 11), (4, 11, 5))),
    (21, ((10, 11), (5, 11, 5))),
    (22, ((5, 12, 5), (10, 12))),
    (24, ((6, 12, 6), (11, 13), (3, 9, 9, 3))),
    (28, ((7, 14, 7), (12, 16), (3, 11, 11, 3))),
    (32, ((8, 16, 8), (14, 18), (3, 13, 13, 3))),
    (36, ((9, 17, 10), (3, 15, 15, 3))),
    (40, ((10, 19, 11), (11, 18, 11), (4, 16, 16, 4))),
    (48, ((6, 18, 18, 6), (13, 22, 13))),
    (56, ((8, 20, 20, 8), (16, 24, 16))),
    (64, ((10, 22, 22, 10),)),
    (72, ((11, 25, 25, 11), (8, 18, 20, 18, 8))),
    (80, ((13, 27, 27, 13), (8, 21, 22, 21, 8))),
    (88, ((9, 22, 26, 22, 9), (14, 30, 30, 14))),
    (96, ((10, 24, 28, 24, 10), (16, 32, 32, 16))),
    (104, ((11, 26, 30, 26, 11),)),
    (112, ((12, 28, 32, 28, 12), (8, 21, 27, 27, 21, 8))),
)

CANONICAL_DOME_DICT = {n_d: set(parts) for n_d, parts in CANONICAL_DOME_SCHEDULE}


def run_section3_large_n_phase_diagram_and_cascade(
    lib1_24, parallel_thetas_small, opposite_thetas_small, dome_small_hess_cache
):
    log("\n" + "=" * 80)
    log("SECTION 3: Large-N O(2) Phase Diagram, Equal-Split & Dome Cascades (N=7..112)")
    log("=" * 80)

    tol_o2 = 1e-5

    # 3A. Extend Z_2-even unpinched ker = 4 branch from N = 24 -> 32 (lower n_- = 1 branch),
    #     certify N = 32 upper fold branch (n_- = 2), locate the genuine N = 33 unpinched ker = 4
    #     stationary saddle (n_- = 2) beyond the upward-continuation TRF merit trap alongside
    #     continuation-relaxed [12, 9, 12] and true equal-split [11, 11, 11] 3-sheet minima,
    #     and continue the Z_2-even ker = 4 saddle branch across N = 34 -> 46!
    lib1 = dict(lib1_24)
    th_prev = lib1[24].copy()
    for N in range(25, 33):
        eng = O2BlockDiracEngine(N)
        Q = z2_even_orthonormal_basis(N)
        y0 = Q.T @ continue_o2_theta(th_prev, N - 1, N)
        sol = root(
            lambda yv: Q.T @ eng.action_and_grad(Q @ yv)[1],
            y0,
            jac=lambda yv: Q.T @ exact_chiral_loewner_hessian_o2(eng, Q @ yv) @ Q,
            method="hybr",
            tol=1e-13,
        )
        th_prev = Q @ sol.x
        lib1[N] = th_prev

    # Unclipped full-Newton step from N = 31 -> 32 lands on the upper N = 32 fold branch (n_- = 2)
    eng32 = O2BlockDiracEngine(32)
    Q32 = z2_even_orthonormal_basis(32)
    y32_up = Q32.T @ continue_o2_theta(lib1[31], 31, 32)
    for _ in range(10):
        _, gf32 = eng32.action_and_grad(Q32 @ y32_up)
        if float(np.max(np.abs(gf32))) < 1e-12:
            break
        gy32 = Q32.T @ gf32
        H32 = exact_chiral_loewner_hessian_o2(eng32, Q32 @ y32_up)
        Hy32 = 0.5 * (Q32.T @ H32 @ Q32 + (Q32.T @ H32 @ Q32).T)
        he32, hv32 = np.linalg.eigh(Hy32)
        nz32 = np.abs(he32) > 1e-7
        dy32 = -hv32[:, nz32] @ ((hv32[:, nz32].T @ gy32) / he32[nz32])
        step = 1.0
        g_old = float(np.linalg.norm(gy32))
        for _ls in range(10):
            _, gt32 = eng32.action_and_grad(Q32 @ (y32_up + step * dy32))
            if float(np.linalg.norm(Q32.T @ gt32)) < g_old:
                y32_up = y32_up + step * dy32
                break
            step *= 0.5
    th32_upper = Q32 @ y32_up
    S32_up, g32_up, _ = eng32.eval_action_grad_eigs(th32_upper)
    H32_up = exact_chiral_loewner_hessian_o2(eng32, th32_upper)
    he32_up = np.linalg.eigvalsh(H32_up)
    Hy32_up = 0.5 * (Q32.T @ H32_up @ Q32 + (Q32.T @ H32_up @ Q32).T)
    min_qev_32_up = float(np.min(np.linalg.eigvalsh(Hy32_up)))
    in32_up = [
        int(np.sum(he32_up < -tol_o2)),
        int(np.sum(np.abs(he32_up) <= tol_o2)),
        int(np.sum(he32_up > tol_o2)),
    ]
    _check(float(np.max(np.abs(g32_up))) < 1e-11 and in32_up == [2, 3, 90] and min_qev_32_up < -1e-2,
           f"N=32 upper fold branch certification failed: |g|={np.max(np.abs(g32_up))}, in={in32_up}")

    # Locate genuine unpinched N = 33 ker = 4 stationary saddle (n_- = 2, S_pure = 183.149464)
    # by stepping across the upward-continuation local TRF merit trap!
    eng33 = O2BlockDiracEngine(33)
    Q33 = z2_even_orthonormal_basis(33)
    th33_ker4, trf33_trap = solve_unpinched_ker4_beyond_trf_trap(
        eng33, Q33, Q33.T @ continue_o2_theta(lib1[32], 32, 33), c_step=0.5, d2=D2_BASE
    )
    _check(
        0.04 < trf33_trap["grad_Qeven_l2_norm"] < 0.06
        and trf33_trap["merit_stationarity_Hy_gy_l2"] < 1e-6
        and trf33_trap["min_abs_Qeven_hess_eig"] < 1e-5,
        f"N=33 upward continuation TRF merit trap diagnostic unexpected: {trf33_trap}",
    )
    lib1[33] = th33_ker4

    # Continue Z_2-even ker = 4 3-sheet-necking saddle branch from N = 34 -> 46
    # with min|u| > 0.08 unpinched guard so damped Newton never jumps across basins onto ker = 12!
    eng34 = O2BlockDiracEngine(34)
    Q34 = z2_even_orthonormal_basis(34)
    sol34 = root(
        lambda yv: Q34.T @ eng34.action_and_grad(Q34 @ yv)[1],
        Q34.T @ continue_o2_theta(lib1[32], 32, 34),
        jac=lambda yv: Q34.T @ exact_chiral_loewner_hessian_o2(eng34, Q34 @ yv) @ Q34,
        method="hybr",
        tol=1e-13,
    )
    lib1[34] = Q34 @ sol34.x

    th_hi = lib1[34].copy()
    N_hi_prev = 34
    for N_hi in (35, 36, 38, 40, 42, 44, 46):
        eng_h = O2BlockDiracEngine(N_hi)
        Q_h = z2_even_orthonormal_basis(N_hi)
        yh = Q_h.T @ continue_o2_theta(th_hi, N_hi_prev, N_hi)
        for _it in range(25):
            _, gfh = eng_h.action_and_grad(Q_h @ yh)
            if float(np.max(np.abs(gfh))) < 1e-12:
                break
            gyh = Q_h.T @ gfh
            g2h = float(np.dot(gyh, gyh))
            Hfh = exact_chiral_loewner_hessian_o2(eng_h, Q_h @ yh)
            Hyh = 0.5 * (Q_h.T @ Hfh @ Q_h + (Q_h.T @ Hfh @ Q_h).T)
            heh, hvh = np.linalg.eigh(Hyh)
            acc = False
            for damp in (0.0, 1e-4, 1e-2, 1e-1, 1.0, 10.0):
                if damp == 0.0:
                    nzh = np.abs(heh) > 1e-8
                    dyh = -hvh[:, nzh] @ ((hvh[:, nzh].T @ gyh) / heh[nzh])
                else:
                    mu_d = max(1e-12, damp * np.sqrt(g2h))
                    dyh = -hvh @ ((heh / (heh * heh + mu_d * mu_d)) * (hvh.T @ gyh))
                step = 1.0
                for _ls in range(8):
                    th_try = Q_h @ (yh + step * dyh)
                    if float(np.min(np.abs(th_try[: N_hi - 1]))) > 0.08:
                        _, gft = eng_h.action_and_grad(th_try)
                        gyt = Q_h.T @ gft
                        if float(np.dot(gyt, gyt)) < (1.0 - 1e-4 * step) * g2h:
                            yh = yh + step * dyh
                            acc = True
                            break
                    step *= 0.5
                if acc:
                    break
            if not acc:
                break
        th_hi = Q_h @ yh
        N_hi_prev = N_hi
        lib1[N_hi] = th_hi

    # Unconstrained Z_2-even minimization at N = 33 from upward N = 32 continuation relaxes
    # onto the symmetric unequal 3-sheet [12, 9, 12] O(2) quotient local minimum (S = 182.631535),
    # distinct from the lower-energy true equal-split [11, 11, 11] O(2) quotient local minimum (S = 182.488318)!
    res33_min = minimize(
        lambda yv: (lambda sg: (sg[0], Q33.T @ sg[1]))(eng33.action_and_grad(Q33 @ yv)),
        Q33.T @ continue_o2_theta(lib1[32], 32, 33),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-10, "ftol": 1e-15, "maxiter": 800},
    )
    th33_rel, S33_rel, g33_rel, _, he33_rel = optimize_o2_stationary(
        eng33, Q33 @ res33_min.x, lbfgs_gtol=1e-10, lbfgs_maxiter=200
    )
    _, _, ev33_rel = eng33.eval_action_grad_eigs(th33_rel)
    obs33_rel = compute_extended_observables(o2_theta_to_hs(th33_rel, 33), ev33_rel, 33)
    p33_rel = [int(i) for i in np.where(np.abs(th33_rel[:32]) < 1e-6)[0]]
    sz33_rel = np.diff([0] + [p + 1 for p in p33_rel] + [33]).tolist()
    in33_rel = [
        int(np.sum(he33_rel < -tol_o2)),
        int(np.sum(np.abs(he33_rel) <= tol_o2)),
        int(np.sum(he33_rel > tol_o2)),
    ]
    _check(
        float(np.max(np.abs(g33_rel))) < 1e-11
        and sz33_rel == [12, 9, 12]
        and obs33_rel["ker_DK"] == 12
        and in33_rel == [0, 3, 95],
        f"N=33 Q_even continuation relaxation [12,9,12] check failed: sz={sz33_rel}, ker={obs33_rel['ker_DK']}, in={in33_rel}",
    )

    th33_eq, S33_eq, g33_eq, _, he33_eq = optimize_o2_stationary(
        eng33, build_multisheet_o2_seed([11, 11, 11], {}, mode="s2_parallel_w", sep=0.56),
        lbfgs_gtol=1e-10, lbfgs_maxiter=240,
    )
    _, _, ev33_eq = eng33.eval_action_grad_eigs(th33_eq)
    obs33_eq = compute_extended_observables(o2_theta_to_hs(th33_eq, 33), ev33_eq, 33)
    p33_eq = [int(i) for i in np.where(np.abs(th33_eq[:32]) < 1e-6)[0]]
    sz33_eq = np.diff([0] + [p + 1 for p in p33_eq] + [33]).tolist()
    in33_eq = [
        int(np.sum(he33_eq < -tol_o2)),
        int(np.sum(np.abs(he33_eq) <= tol_o2)),
        int(np.sum(he33_eq > tol_o2)),
    ]
    _check(
        float(np.max(np.abs(g33_eq))) < 1e-11
        and sz33_eq == [11, 11, 11]
        and obs33_eq["ker_DK"] == 12
        and in33_eq == [0, 3, 95]
        and S33_eq < S33_rel - 0.10,
        f"N=33 equal-split [11,11,11] check failed: sz={sz33_eq}, S_eq={S33_eq} vs S_rel={S33_rel}",
    )

    # Assemble sampled unpinched ker = 4 trajectory (all 24 points strictly stationary ||grad||_inf < 1e-11!)
    ker4_sampled_Ns = [7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 23, 24, 28, 30, 32, 33, 34, 35, 36, 40, 42, 44, 46]
    ker4_records = []
    ker4_by_N = {}
    for N in ker4_sampled_Ns:
        eng = O2BlockDiracEngine(N)
        th = lib1[N]
        S, g, ev_half = eng.eval_action_grad_eigs(th)
        gnorm = float(np.max(np.abs(g)))
        _check(gnorm < 1e-11, f"Unpinched ker=4 stationarity failed at N={N}: {gnorm}")
        H_o2 = exact_chiral_loewner_hessian_o2(eng, th)
        he_o2 = np.linalg.eigvalsh(H_o2)
        sym_rk_o2, sym_res_o2 = o2_symmetry_nullspace_check(H_o2, th, N)
        n_neg = int(np.sum(he_o2 < -tol_o2))
        n_zero = int(np.sum(np.abs(he_o2) <= tol_o2))
        n_pos = int(np.sum(he_o2 > tol_o2))
        _check(sym_rk_o2 == 3 and n_zero == 3 and sym_res_o2 < 1e-10,
               f"O(2) symmetry nullspace failed on ker=4 N={N}: n_0={n_zero}, res={sym_res_o2}")

        Q_ev = z2_even_orthonormal_basis(N)
        Hy_ev = 0.5 * (Q_ev.T @ H_o2 @ Q_ev + (Q_ev.T @ H_o2 @ Q_ev).T)
        min_qeven_eig = float(np.min(np.linalg.eigvalsh(Hy_ev)))

        neg_eigs = [float(v) for v in he_o2[he_o2 < -tol_o2]]
        min_pos = float(np.min(he_o2[he_o2 > tol_o2]))
        hs = o2_theta_to_hs(th, N)
        palais_inf = None
        if N <= 28:
            _, g4 = action_and_grad_2N2(pack_hermitian_4(hs, N), N)
            palais_inf = float(np.max(np.abs(g4)))
            _check(palais_inf < 1e-11, f"Palais 4N^2 stationarity failed on ker=4 N={N}: {palais_inf}")
        obs = compute_extended_observables(hs, ev_half, N)
        _check(obs["ker_DK"] == 4, f"Expected ker_DK == 4 on unpinched branch at N={N}, got {obs['ker_DK']}")

        if N <= 22:
            _check(n_neg == 0 and min_qeven_eig > 0.10, f"Expected ker=4 O(2)-stable for N<=22, got n_-={n_neg} at N={N}")
        elif N <= 32:
            _check(n_neg == 1 and min_qeven_eig > 0.10, f"Expected n_-=1 (Z2-odd) for 23<=N<=32, got n_-={n_neg} at N={N}")
        elif N <= 40:
            _check(n_neg == 2 and min_qeven_eig < -0.10, f"Expected n_-=2 (Z2-odd + Z2-even) for 33<=N<=40, got n_-={n_neg} at N={N}")
        else:
            _check(n_neg == 3 and min_qeven_eig < -0.10, f"Expected n_-=3 for 42<=N<=46, got n_-={n_neg} at N={N}")

        in_k4 = [n_neg, n_zero, n_pos]
        rec = {
            "N": N,
            "m_sheets": 1,
            "partition_family": "equal_split",
            "sheet_sizes": [N],
            **make_stability_provenance(N, [N], gnorm, in_k4, sector_key="single"),
            "min_abs_u": float(np.min(np.abs(th[: N - 1]))),
            "z2_link_reflection_asymmetry": z2_link_reflection_asymmetry(th, N),
            "S_pure": S,
            "S_over_N2": S / float(N * N),
            "grad_o2_inf": gnorm,
            "palais_4N2_grad_inf": palais_inf,
            "o2_inertia": in_k4,
            "min_z2_even_subspace_eig": min_qeven_eig,
            "negative_eigenvalues": neg_eigs,
            "min_positive_eig": min_pos,
            **obs,
        }
        ker4_records.append(rec)
        ker4_by_N[N] = rec
        if N in (7, 12, 18, 22, 23, 24, 32, 33, 34, 40, 42, 46):
            log(f"  [ker=4 N={N:2d}]: S={S:10.5f}, |g|={gnorm:.1e}, min|u|={rec['min_abs_u']:.4f}, "
                f"O(2)_inertia=({n_neg},{n_zero},{n_pos:3d}), min_Qeven={min_qeven_eig:+.4f}, "
                f"ds_inc={obs['ds_peak_inc']:.4f}, Xi={obs['Xi_breath']:.6f}")

    log(f"  [N=32..34 S-fold multistability]: N=32 lower(n_-=1)={ker4_by_N[32]['S_pure']:.8f} vs "
        f"upper(n_-=2)={S32_up:.8f}; N=33 unpinched ker=4(n_-=2)={ker4_by_N[33]['S_pure']:.8f}, "
        f"relaxed [12,9,12]={S33_rel:.6f}, equal [11,11,11]={S33_eq:.6f}")

    gn32_up = float(np.max(np.abs(g32_up)))
    gn33_rel = float(np.max(np.abs(g33_rel)))
    gn33_eq = float(np.max(np.abs(g33_eq)))
    s_fold_32_34_summary = {
        "N32_lower_branch_n_neg_1": {
            "N": 32,
            "sheet_sizes": [32],
            **make_stability_provenance(32, [32], ker4_by_N[32]["grad_o2_inf"], ker4_by_N[32]["o2_inertia"], sector_key="single"),
            "S_pure": ker4_by_N[32]["S_pure"],
            "grad_o2_inf": ker4_by_N[32]["grad_o2_inf"],
            "o2_inertia": ker4_by_N[32]["o2_inertia"],
            "min_z2_even_subspace_eig": ker4_by_N[32]["min_z2_even_subspace_eig"],
            "negative_eigenvalues": ker4_by_N[32]["negative_eigenvalues"],
        },
        "N32_upper_branch_n_neg_2": {
            "N": 32,
            "sheet_sizes": [32],
            **make_stability_provenance(32, [32], gn32_up, in32_up, sector_key="single"),
            "S_pure": S32_up,
            "grad_o2_inf": gn32_up,
            "o2_inertia": in32_up,
            "min_z2_even_subspace_eig": min_qev_32_up,
            "negative_eigenvalues": [float(v) for v in he32_up[he32_up < -tol_o2]],
        },
        "N33_unpinched_ker4_branch_n_neg_2": {
            "N": 33,
            "sheet_sizes": [33],
            **make_stability_provenance(33, [33], ker4_by_N[33]["grad_o2_inf"], ker4_by_N[33]["o2_inertia"], sector_key="single"),
            "min_abs_u": ker4_by_N[33]["min_abs_u"],
            "S_pure": ker4_by_N[33]["S_pure"],
            "grad_o2_inf": ker4_by_N[33]["grad_o2_inf"],
            "o2_inertia": ker4_by_N[33]["o2_inertia"],
            "min_z2_even_subspace_eig": ker4_by_N[33]["min_z2_even_subspace_eig"],
            "negative_eigenvalues": ker4_by_N[33]["negative_eigenvalues"],
        },
        "N33_upward_continuation_local_trf_merit_trap": {
            "N": 33,
            "stability_scope": "O2_subspace_3Nm1_only_full_4N2_untested",
            "full_4N2_tested": bool(0),
            "o2_stationary_verified": bool(0),
            "o2_subspace_classification": "non_stationary_continuation_merit_trap",
            "diagnostic_note": (
                "Continuation-dependent nonzero-residual local merit minimum of 0.5*||Q_even^T grad||_2^2 "
                "along naive upward interpolation from N=32; stepping across this ridge reaches the genuine "
                "unpinched N=33 ker=4 stationary saddle."
            ),
            **trf33_trap,
        },
        "N33_z2_even_continuation_relaxation_3sheet_12_9_12": {
            "N": 33,
            "sheet_sizes": sz33_rel,
            **make_stability_provenance(33, sz33_rel, gn33_rel, in33_rel, sector_key="parallel"),
            "S_pure": S33_rel,
            "grad_o2_inf": gn33_rel,
            "ker_DK": obs33_rel["ker_DK"],
            "o2_inertia": in33_rel,
            "min_positive_eig": float(np.min(he33_rel[he33_rel > tol_o2])),
        },
        "N33_true_equal_split_3sheet_11_11_11": {
            "N": 33,
            "sheet_sizes": sz33_eq,
            **make_stability_provenance(33, sz33_eq, gn33_eq, in33_eq, sector_key="parallel"),
            "S_pure": S33_eq,
            "grad_o2_inf": gn33_eq,
            "ker_DK": obs33_eq["ker_DK"],
            "o2_inertia": in33_eq,
            "min_positive_eig": float(np.min(he33_eq[he33_eq > tol_o2])),
        },
        "N34_unpinched_ker4_branch_n_neg_2": {
            "N": 34,
            "sheet_sizes": [34],
            **make_stability_provenance(34, [34], ker4_by_N[34]["grad_o2_inf"], ker4_by_N[34]["o2_inertia"], sector_key="single"),
            "S_pure": ker4_by_N[34]["S_pure"],
            "grad_o2_inf": ker4_by_N[34]["grad_o2_inf"],
            "o2_inertia": ker4_by_N[34]["o2_inertia"],
            "min_z2_even_subspace_eig": ker4_by_N[34]["min_z2_even_subspace_eig"],
            "negative_eigenvalues": ker4_by_N[34]["negative_eigenvalues"],
        },
    }

    # 3B. Equal-Split Cascade ([N/m, ..., N/m], tested m in {1, 2, 3, 4}) across N = 10 -> 112
    log("\n--- Equal-Split Multi-Sheet Cascade ([N/m, ..., N/m], m = 2, 3, 4) Across N = 10 -> 112 ---")
    cascade_grid_Ns = [10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 40, 48, 56, 64, 72, 76, 78, 80, 88, 96, 104, 112]
    m_schedule = CANONICAL_EQUAL_SPLIT_M_SCHEDULE
    prev_m_theta = {}
    prev_m_N = {}
    eq_thetas_24_32_40 = {}
    branches_by_N = {N: {} for N in cascade_grid_Ns}
    for N, r1 in ker4_by_N.items():
        if N in branches_by_N:
            branches_by_N[N][1] = r1

    for N in cascade_grid_Ns:
        eng = O2BlockDiracEngine(N)
        for m_s in m_schedule[N]:
            part = balanced_partition(N, m_s)
            if m_s == 2 and N in parallel_thetas_small:
                th_fin = parallel_thetas_small[N].copy()
                S_m, g_m, ev_m = eng.eval_action_grad_eigs(th_fin)
                H_m = exact_chiral_loewner_hessian_o2(eng, th_fin)
                he_m = np.linalg.eigvalsh(H_m)
            else:
                cands = []
                if m_s == 4 and N == 96:
                    # Above the single-sheet spinodal (N/4 = 24 > 23), coaxial 4-cup stack + saddle escape
                    # yields the lower-energy equal-split [24,24,24,24] quotient local minimum (572.3520, [0,3,284])!
                    cands.append(("s2_parallel_w", build_multisheet_o2_seed(part, {}, mode="s2_parallel_w", sep=0.56)))
                elif m_s in prev_m_theta and (N >= 24 or m_s >= 3):
                    cands.append(("continued", continue_multisheet_theta(prev_m_theta[m_s], prev_m_N[m_s], part)))
                elif m_s == 4:
                    cands.append(("s2_polygon_zw", build_multisheet_o2_seed(part, {}, mode="s2_polygon_zw", sep=0.45)))
                else:
                    cands.append(("s2_parallel_w", build_multisheet_o2_seed(part, {}, mode="s2_parallel_w", sep=0.56)))

                best_cand = None
                for c_lbl, th0 in cands:
                    max_it = (180 if N <= 40 else 130) if c_lbl != "continued" else (140 if N <= 40 else 85)
                    th_c, S_c, g_c, H_c, he_c = optimize_o2_stationary(
                        eng, th0, lbfgs_gtol=1e-5, lbfgs_maxiter=max_it, gtol_final=1e-11,
                        compute_hess=(len(cands) == 1),
                    )
                    n_pinch = int(np.sum(np.abs(th_c[: N - 1]) < 1e-6))
                    if n_pinch != m_s - 1:
                        continue
                    if best_cand is None or S_c < best_cand[1] - 1e-9:
                        best_cand = (th_c, S_c, g_c, H_c, he_c, c_lbl)
                _check(best_cand is not None, f"Failed to converge equal-split m={m_s} branch at N={N}")
                th_fin, S_m, g_m, H_m, he_m, _ = best_cand
                if he_m is None:
                    H_m = exact_chiral_loewner_hessian_o2(eng, th_fin)
                    he_m = np.linalg.eigvalsh(H_m)
                # For m_s == 4, escape axial-reflection-symmetric O(2) saddle while preserving [N/4]*4;
                # for m_s == 2 at N in (96, 104), [N/2, N/2] is itself a genuine O(2) saddle (n_- == 1)!
                if m_s == 4 and int(np.sum(he_m < -tol_o2)) > 0:
                    p_esc = [int(i) for i in np.where(np.abs(th_fin[: N - 1]) < 1e-6)[0]]
                    sz_pre = np.diff([0] + [p + 1 for p in p_esc] + [N]).tolist()
                    _, hv_m = np.linalg.eigh(H_m)
                    th_esc = th_fin + 0.08 * hv_m[:, 0]
                    th_esc[p_esc] = 0.0
                    th_e2, S_e2, g_e2, H_e2, he_e2 = optimize_o2_stationary(
                        eng, th_esc, lbfgs_gtol=1e-7, lbfgs_maxiter=180, gtol_final=1e-11, compute_hess=True
                    )
                    p_e2 = [int(i) for i in np.where(np.abs(th_e2[: N - 1]) < 1e-6)[0]]
                    sz_e2 = np.diff([0] + [p + 1 for p in p_e2] + [N]).tolist()
                    _check(sz_e2 == sz_pre and S_e2 < S_m - 1e-6,
                           f"Equal-split m=4 saddle escape failed to preserve partition at N={N}: {sz_e2} vs {sz_pre}")
                    th_fin, S_m, g_m, H_m, he_m = th_e2, S_e2, g_e2, H_e2, he_e2
                _, _, ev_m = eng.eval_action_grad_eigs(th_fin)

            gn_m = float(np.max(np.abs(g_m)))
            _check(gn_m < 1e-11, f"Equal-split cascade stationarity failed on N={N}, m={m_s}: {gn_m}")
            p_locs = [int(i) for i in np.where(np.abs(th_fin[: N - 1]) < 1e-6)[0]]
            sz_fin = np.diff([0] + [p + 1 for p in p_locs] + [N]).tolist()
            _check(sz_fin == part, f"Equal-split balanced partition mismatch on N={N}, m={m_s}: {sz_fin} != {part}")

            obs_m = compute_extended_observables(o2_theta_to_hs(th_fin, N), ev_m, N)
            _check(obs_m["ker_DK"] == 4 * m_s, f"Expected ker_DK == {4*m_s} at N={N}, m={m_s}, got {obs_m['ker_DK']}")

            sym_rk_m, sym_res_m = o2_symmetry_nullspace_check(H_m, th_fin, N)
            nn_m = int(np.sum(he_m < -tol_o2))
            nz_m = int(np.sum(np.abs(he_m) <= tol_o2))
            np_m = int(np.sum(he_m > tol_o2))
            min_pos_m = float(np.min(he_m[he_m > tol_o2]))
            neg_eigs_m = [float(v) for v in he_m[he_m < -tol_o2]]
            in_m = [nn_m, nz_m, np_m]
            _check(sym_rk_m == 3 and nz_m == 3 and sym_res_m < 1e-9,
                   f"O(2) symmetry nullspace failed on N={N}, m={m_s}: {in_m}, res={sym_res_m}")
            exp_nn_eq = 1 if (m_s == 2 and N in (96, 104)) else 0
            _check(nn_m == exp_nn_eq, f"Expected equal-split O(2) n_-={exp_nn_eq} on N={N}, m={m_s}, got {in_m}")

            prev_m_theta[m_s] = th_fin.copy()
            prev_m_N[m_s] = N

            if N in (24, 32, 40):
                eq_thetas_24_32_40[(N, m_s)] = th_fin.copy()
            branches_by_N[N][m_s] = {
                "N": N,
                "m_sheets": m_s,
                "partition_family": "equal_split",
                "sheet_sizes": sz_fin,
                **make_stability_provenance(N, sz_fin, gn_m, in_m, sector_key="parallel"),
                "z2_link_reflection_asymmetry": z2_link_reflection_asymmetry(th_fin, N),
                "S_pure": S_m,
                "S_over_N2": S_m / float(N * N),
                "grad_o2_inf": gn_m,
                "o2_inertia": in_m,
                "negative_eigenvalues": neg_eigs_m,
                "min_positive_eig": min_pos_m,
                **obs_m,
            }

    # Verify Paper XXIV's upward-continued opposite-chirality 2-sheet branch at N = 24 -> 40 -> 64 -> 80 ([40, 40])
    asym2_records = []
    th_a = opposite_thetas_small[24].copy()
    N_a_prev = 24
    for N_a in (24, 40, 64, 80):
        eng_a = O2BlockDiracEngine(N_a)
        if N_a > 24:
            p_old = int(np.argmin(np.abs(th_a[: N_a_prev - 1])))
            nA_new = int(round(N_a * ((p_old + 1) / float(N_a_prev))))
            th0_a = continue_multisheet_theta(th_a, N_a_prev, [nA_new, N_a - nA_new])
            th_a, S_a, g_a, H_a, he_a = optimize_o2_stationary(eng_a, th0_a, lbfgs_gtol=1e-7, lbfgs_maxiter=220, compute_hess=True)
            N_a_prev = N_a
        else:
            S_a, g_a, _ = eng_a.eval_action_grad_eigs(th_a)
            H_a = exact_chiral_loewner_hessian_o2(eng_a, th_a)
            he_a = np.linalg.eigvalsh(H_a)
        p_cur = [int(i) for i in np.where(np.abs(th_a[: N_a - 1]) < 1e-6)[0]]
        sz_a = np.diff([0] + [p + 1 for p in p_cur] + [N_a]).tolist()
        nn_a = int(np.sum(he_a < -tol_o2))
        nz_a = int(np.sum(np.abs(he_a) <= tol_o2))
        np_a = int(np.sum(he_a > tol_o2))
        min_p_a = float(np.min(he_a[he_a > tol_o2]))
        gn_a = float(np.max(np.abs(g_a)))
        in_a = [nn_a, nz_a, np_a]
        _check(gn_a < 1e-11 and len(sz_a) == 2 and nn_a == 0 and nz_a == 3,
               f"Asymmetric 2-sheet spinodal suppression check failed at N={N_a}")
        asym2_records.append({
            "N": N_a,
            "sheet_sizes": sz_a,
            **make_stability_provenance(N_a, sz_a, gn_a, in_a, sector_key="opposite"),
            "S_pure": S_a,
            "grad_o2_inf": gn_a,
            "o2_inertia": in_a,
            "min_positive_eig": min_p_a,
        })
    log(f"  [Asymmetric P24 2-sheet N=80 {asym2_records[-1]['sheet_sizes']}]: S={asym2_records[-1]['S_pure']:.6f}, "
        f"O(2)_inertia={asym2_records[-1]['o2_inertia']}, min_+={asym2_records[-1]['min_positive_eig']:.4f}")

    # Assemble equal-split cascade table & lowest-tested-equal-split trajectory across N = 7 -> 112
    all_traj_Ns = sorted(set([7, 8, 9, 11] + cascade_grid_Ns))
    equal_split_cascade_table = []
    lowest_equal_split_trajectory = []
    for N in all_traj_Ns:
        b_list = sorted(
            (branches_by_N[N].values() if N in branches_by_N else [ker4_by_N[N]]),
            key=lambda r: r["S_pure"],
        )
        min_b_list = [r for r in b_list if r["o2_inertia"][0] == 0]
        _check(len(min_b_list) >= 1, f"Expected at least one O(2) quotient local minimum at N={N}")
        win = b_list[0]
        win_min = min_b_list[0]
        _check(win["m_sheets"] == win_min["m_sheets"] and win["o2_inertia"] == [0, 3, 3 * N - 4],
               f"Expected lowest equal-split branch at N={N} to be an O(2) quotient local minimum, got {win['o2_inertia']}")
        if N <= 11:
            _check(win["m_sheets"] == 1, f"Expected equal-split m*=1 for N={N}<=11, got {win['m_sheets']}")
        elif N <= 76:
            _check(win["m_sheets"] == 2, f"Expected equal-split m*=2 for 12<=N={N}<=76, got {win['m_sheets']}")
        else:
            _check(win["m_sheets"] == 3, f"Expected equal-split m*=3 for 78<=N={N}<=112, got {win['m_sheets']}")

        if N in (12, 24, 40, 64, 76, 78, 80, 88, 96, 104, 112):
            b_str = ", ".join(
                f"m={r['m_sheets']}:{r['S_pure']:.4f}"
                + (
                    f"(n_-={r['o2_inertia'][0]},min={r['negative_eigenvalues'][0]:+.3f})"
                    if r["o2_inertia"][0] > 0
                    else f"(min+={r['min_positive_eig']:.3f})"
                )
                for r in b_list
            )
            log(f"  [Equal-Split N={N:3d}] m*={win['m_sheets']} (ker={win['ker_DK']:2d}, S*={win['S_pure']:10.4f}, "
                f"ds_inc={win['ds_peak_inc']:.4f}, ds_vnoz={win['ds_peak_var_noz']:.4f}, Xi={win['Xi_breath']:.6f}) | {b_str}")

        tested_ms = sorted(r["m_sheets"] for r in b_list)
        equal_split_cascade_table.append({
            "N": N,
            "tested_m_sheets": tested_ms,
            "jointly_tests_m2_and_m3": bool(2 in tested_ms and 3 in tested_ms),
            "lowest_tested_equal_split_m_sheets": win["m_sheets"],
            "lowest_tested_equal_split_ker_DK": win["ker_DK"],
            "lowest_tested_equal_split_S_pure": win["S_pure"],
            "lowest_tested_O2_minimal_equal_split_m_sheets": win_min["m_sheets"],
            "lowest_tested_O2_minimal_equal_split_S_pure": win_min["S_pure"],
            "branches_sorted_by_energy": b_list,
        })
        lowest_equal_split_trajectory.append({
            "N": N,
            "selection_scope": "lowest_tested_O2_minimal_equal_split_branch",
            "m_sheets": win["m_sheets"],
            "ker_DK": win["ker_DK"],
            "sheet_sizes": win.get("sheet_sizes", [N]),
            "sector_key": win["sector_key"],
            "stability_scope": win["stability_scope"],
            "full_4N2_tested": win["full_4N2_tested"],
            "o2_stationary_verified": win["o2_stationary_verified"],
            "o2_subspace_classification": win["o2_subspace_classification"],
            "o2_inertia": win["o2_inertia"],
            "S_pure": win["S_pure"],
            "S_over_N2": win["S_over_N2"],
            "h_frob2_centered": win["h_frob2_centered"],
            "R2_mean": win["R2_mean"],
            "X_max_alpha_D2": win["X_max_alpha_D2"],
            "X_max_over_4alpha": win["X_max_over_4alpha"],
            "R2_vs_Xmax_over_4alpha_rel_err": win["R2_vs_Xmax_over_4alpha_rel_err"],
            "spec_gap_D2": win["spec_gap_D2"],
            "ds_peak_inc": win["ds_peak_inc"],
            "ds_noz_at_tau_inc": win["ds_noz_at_tau_inc"],
            "ds_noz_plateau_or_local_peak": win["ds_noz_plateau_or_local_peak"],
            "ds_peak_var_noz": win["ds_peak_var_noz"],
            "Xi_breath": win["Xi_breath"],
            "Xi_CS": win["Xi_CS"],
        })

    # Verify O(2)-minimum-to-O(2)-minimum m=2 -> m=3 transition across N=76 -> 78..88,
    # m=2 O(2) saddle onset at N=96, 104, and m=3 < m=2 across all jointly tested 78 <= N <= 104!
    joint_m2_m3_Ns = [n for n in cascade_grid_Ns if 2 in branches_by_N[n] and 3 in branches_by_N[n]]
    _check(
        joint_m2_m3_Ns == [12, 18, 24, 28, 32, 40, 48, 56, 64, 72, 76, 78, 80, 88, 96, 104],
        f"Unexpected jointly tested (m=2, m=3) N grid: {joint_m2_m3_Ns}",
    )
    _check(
        all(branches_by_N[n][2]["S_pure"] < branches_by_N[n][3]["S_pure"] for n in joint_m2_m3_Ns if n <= 76)
        and all(branches_by_N[n][3]["S_pure"] < branches_by_N[n][2]["S_pure"] for n in joint_m2_m3_Ns if n >= 78),
        "Equal-split m=2 vs m=3 crossover check across jointly tested N <= 104 failed",
    )
    _check(
        branches_by_N[88][2]["o2_inertia"] == [0, 3, 260]
        and branches_by_N[96][2]["o2_inertia"] == [1, 3, 283]
        and branches_by_N[104][2]["o2_inertia"] == [1, 3, 307],
        "Equal-split m=2 O(2) minimum (N<=88) -> O(2) saddle (N=96, 104) transition check failed",
    )
    _check(
        branches_by_N[96][3]["S_pure"] < branches_by_N[96][2]["S_pure"] < branches_by_N[96][4]["S_pure"],
        "Expected equal-split m=3(min) < m=2(saddle) < m=4(min) stationary energy ordering at N=96",
    )
    _check(
        branches_by_N[104][3]["S_pure"] < branches_by_N[104][4]["S_pure"] < branches_by_N[104][2]["S_pure"],
        "Expected equal-split m=3(min) < m=4(min) < m=2(saddle) stationary energy ordering at N=104",
    )

    # 3C. Tapered Parabolic Dome-Profile Multi-Sheet Cascade ([n_1, ..., n_m], m in {2..6}) Across N = 19 -> 112
    log("\n--- Tapered Dome-Profile Multi-Sheet Cascade (n(x_4) ~ R^2 - x_4^2, m = 2..6) Across N = 19 -> 112 ---")
    dome_schedule = [(n_d, list(parts)) for n_d, parts in CANONICAL_DOME_SCHEDULE]
    prev_dome_th = {}
    prev_dome_N = {}
    dome_by_N = {}
    dome_cascade_table = []
    lowest_dome_trajectory = []

    # Seed dome trajectory for N <= 18 from tested m = 1 (N <= 11) and m = 2 (12 <= N <= 18) winners
    for N_lo in (7, 8, 9, 10, 11, 12, 14, 16, 18):
        base_win = branches_by_N[N_lo][2] if N_lo >= 12 else (
            branches_by_N[N_lo][1] if N_lo in branches_by_N else ker4_by_N[N_lo]
        )
        lowest_dome_trajectory.append({
            "N": N_lo,
            "selection_scope": "lowest_tested_O2_dome_partition",
            "m_sheets": base_win["m_sheets"],
            "ker_DK": base_win["ker_DK"],
            "sheet_sizes": base_win.get("sheet_sizes", [N_lo]),
            "sector_key": base_win["sector_key"],
            "stability_scope": base_win["stability_scope"],
            "full_4N2_tested": base_win["full_4N2_tested"],
            "o2_stationary_verified": base_win["o2_stationary_verified"],
            "o2_subspace_classification": base_win["o2_subspace_classification"],
            "o2_inertia": base_win["o2_inertia"],
            "z2_link_reflection_asymmetry": base_win["z2_link_reflection_asymmetry"],
            "S_pure": base_win["S_pure"],
            "delta_E_vs_equal_split_same_m": 0.0,
            "S_over_N2": base_win["S_over_N2"],
            "R2_mean": base_win["R2_mean"],
            "X_max_over_4alpha": base_win["X_max_over_4alpha"],
            "spec_gap_D2": base_win["spec_gap_D2"],
            "ds_peak_inc": base_win["ds_peak_inc"],
            "ds_peak_var_noz": base_win["ds_peak_var_noz"],
            "Xi_breath": base_win["Xi_breath"],
            "Xi_CS": base_win["Xi_CS"],
        })

    for N_d, part_list in dome_schedule:
        eng_d = O2BlockDiracEngine(N_d)
        dome_rows = []
        # Include O(2)-minimal equal-split competitors (o2_inertia[0] == 0) at N_d if already computed in branches_by_N
        eq_map = branches_by_N.get(N_d, {})
        for m_eq, r_eq in eq_map.items():
            if m_eq >= 2 and r_eq["o2_inertia"][0] == 0 and tuple(r_eq["sheet_sizes"]) not in part_list:
                dome_rows.append(dict(r_eq, delta_E_vs_equal_split_same_m=0.0))

        for part_t in part_list:
            m_d = len(part_t)
            if (N_d, part_t) in dome_small_hess_cache:
                th_d, H_d, he_d = dome_small_hess_cache[(N_d, part_t)]
                th_d = th_d.copy()
                S_d, g_d, ev_d = eng_d.eval_action_grad_eigs(th_d)
            elif N_d == 20 and part_t == (10, 10):
                th_d = parallel_thetas_small[20].copy()
                S_d, g_d, ev_d = eng_d.eval_action_grad_eigs(th_d)
                H_d = exact_chiral_loewner_hessian_o2(eng_d, th_d)
                he_d = np.linalg.eigvalsh(H_d)
            else:
                is_warm_d = m_d in prev_dome_th
                th0_d = (
                    continue_multisheet_theta(prev_dome_th[m_d], prev_dome_N[m_d], list(part_t))
                    if is_warm_d
                    else build_multisheet_o2_seed(list(part_t), {}, mode="s2_parallel_w", sep=0.55)
                )
                th_d, S_d, g_d, H_d, he_d = optimize_o2_stationary(
                    eng_d,
                    th0_d,
                    lbfgs_gtol=1e-5,
                    lbfgs_maxiter=((120 if N_d <= 40 else 85) if is_warm_d else (180 if N_d <= 40 else 130)),
                    gtol_final=1e-11,
                    compute_hess=True,
                )
                p_chk = [int(i) for i in np.where(np.abs(th_d[: N_d - 1]) < 1e-6)[0]]
                sz_chk = tuple(np.diff([0] + [p + 1 for p in p_chk] + [N_d]).tolist())
                if sz_chk != part_t:
                    th0_cold = build_multisheet_o2_seed(list(part_t), {}, mode="s2_parallel_w", sep=0.55)
                    th_d, S_d, g_d, H_d, he_d = optimize_o2_stationary(
                        eng_d, th0_cold, lbfgs_gtol=1e-7, lbfgs_maxiter=200, gtol_final=1e-11, compute_hess=True
                    )
                if int(np.sum(he_d < -tol_o2)) > 0:
                    p_ed = [int(i) for i in np.where(np.abs(th_d[: N_d - 1]) < 1e-6)[0]]
                    _, hv_d = np.linalg.eigh(H_d)
                    th_ed = th_d + 0.08 * hv_d[:, 0]
                    th_ed[p_ed] = 0.0
                    th_d, S_d, g_d, H_d, he_d = optimize_o2_stationary(
                        eng_d, th_ed, lbfgs_gtol=1e-7, lbfgs_maxiter=180, gtol_final=1e-11, compute_hess=True
                    )
                _, _, ev_d = eng_d.eval_action_grad_eigs(th_d)

            gn_d = float(np.max(np.abs(g_d)))
            p_locs = [int(i) for i in np.where(np.abs(th_d[: N_d - 1]) < 1e-6)[0]]
            sz_act = tuple(np.diff([0] + [p + 1 for p in p_locs] + [N_d]).tolist())
            _check(gn_d < 1e-11 and sz_act == part_t,
                   f"Dome stationarity/partition check failed on N={N_d}, part={part_t}: |g|={gn_d}, got {sz_act}")

            sym_rk_d, sym_res_d = o2_symmetry_nullspace_check(H_d, th_d, N_d)
            nn_d = int(np.sum(he_d < -tol_o2))
            nz_d = int(np.sum(np.abs(he_d) <= tol_o2))
            np_d = int(np.sum(he_d > tol_o2))
            min_pos_d = float(np.min(he_d[he_d > tol_o2]))
            in_d = [nn_d, nz_d, np_d]
            _check(sym_rk_d == 3 and nz_d == 3 and sym_res_d < 1e-9,
                   f"O(2) symmetry nullspace failed on dome N={N_d}, part={part_t}")
            _check(nn_d == 0, f"Expected O(2) quotient local minimum dome (n_-=0) on N={N_d}, part={part_t}, got {nn_d}")

            u_asym_d = z2_link_reflection_asymmetry(th_d, N_d)
            if m_d == 4 and part_t == part_t[::-1] and N_d >= 48:
                if N_d <= 80:
                    _check(u_asym_d < 1e-10, f"Expected Z_2-reflection-symmetric 4-sheet dome for N={N_d}<=80, got {u_asym_d}")
                else:
                    _check(u_asym_d > 0.10, f"Expected broken Z_2 link reflection on 4-sheet dome at N={N_d}>80, got {u_asym_d}")

            prev_dome_th[m_d] = th_d.copy()
            prev_dome_N[m_d] = N_d

            obs_d = compute_extended_observables(o2_theta_to_hs(th_d, N_d), ev_d, N_d)
            _check(obs_d["ker_DK"] == 4 * m_d, f"Dome ker_DK mismatch at N={N_d}, part={part_t}")

            eq_same_m = eq_map.get(m_d)
            dE_eq = (S_d - eq_same_m["S_pure"]) if eq_same_m is not None else None

            dome_rows.append({
                "N": N_d,
                "m_sheets": m_d,
                "partition_family": "tapered_dome_or_asymmetric",
                "sheet_sizes": list(part_t),
                **make_stability_provenance(N_d, list(part_t), gn_d, in_d, sector_key="parallel"),
                "z2_link_reflection_asymmetry": u_asym_d,
                "S_pure": S_d,
                "delta_E_vs_equal_split_same_m": dE_eq,
                "S_over_N2": S_d / float(N_d * N_d),
                "grad_o2_inf": gn_d,
                "o2_inertia": in_d,
                "negative_eigenvalues": [],
                "min_positive_eig": min_pos_d,
                **obs_d,
            })

        dome_rows.sort(key=lambda r: r["S_pure"])
        dome_by_N[N_d] = dome_rows
        win_d = dome_rows[0]
        # Verify 5-stage dome cascade progression over tested O(2) partitions!
        if N_d <= 21:
            _check(win_d["m_sheets"] == 2, f"Expected dome m*=2 at N={N_d}, got {win_d['m_sheets']}")
        elif N_d <= 40:
            _check(win_d["m_sheets"] == 3, f"Expected dome m*=3 at N={N_d}, got {win_d['m_sheets']}")
        elif N_d <= 88:
            _check(win_d["m_sheets"] == 4, f"Expected dome m*=4 at N={N_d}, got {win_d['m_sheets']}")
        else:
            _check(win_d["m_sheets"] == 5, f"Expected dome m*=5 at N={N_d}, got {win_d['m_sheets']}")

        if N_d in (19, 20, 21, 22, 24, 32, 40, 48, 56, 80, 88, 96, 112):
            d_str = ", ".join(f"m={r['m_sheets']}{r['sheet_sizes']}:{r['S_pure']:.4f}" for r in dome_rows[:3])
            log(f"  [Dome N={N_d:3d}] m*={win_d['m_sheets']} {win_d['sheet_sizes']} (S*={win_d['S_pure']:10.4f}, "
                f"ds_inc={win_d['ds_peak_inc']:.4f}, ds_vnoz={win_d['ds_peak_var_noz']:.4f}, Xi={win_d['Xi_breath']:.6f}) | {d_str}")

        dome_cascade_table.append({
            "N": N_d,
            "lowest_tested_O2_dome_m_sheets": win_d["m_sheets"],
            "lowest_tested_O2_dome_sheet_sizes": win_d["sheet_sizes"],
            "lowest_tested_O2_dome_ker_DK": win_d["ker_DK"],
            "lowest_tested_O2_dome_S_pure": win_d["S_pure"],
            "tested_partitions_sorted_by_energy": dome_rows,
        })
        lowest_dome_trajectory.append({
            "N": N_d,
            "selection_scope": "lowest_tested_O2_dome_partition",
            "m_sheets": win_d["m_sheets"],
            "ker_DK": win_d["ker_DK"],
            "sheet_sizes": win_d["sheet_sizes"],
            "sector_key": win_d["sector_key"],
            "stability_scope": win_d["stability_scope"],
            "full_4N2_tested": win_d["full_4N2_tested"],
            "o2_stationary_verified": win_d["o2_stationary_verified"],
            "o2_subspace_classification": win_d["o2_subspace_classification"],
            "o2_inertia": win_d["o2_inertia"],
            "z2_link_reflection_asymmetry": win_d["z2_link_reflection_asymmetry"],
            "S_pure": win_d["S_pure"],
            "delta_E_vs_equal_split_same_m": win_d["delta_E_vs_equal_split_same_m"],
            "S_over_N2": win_d["S_over_N2"],
            "R2_mean": win_d["R2_mean"],
            "X_max_over_4alpha": win_d["X_max_over_4alpha"],
            "spec_gap_D2": win_d["spec_gap_D2"],
            "ds_peak_inc": win_d["ds_peak_inc"],
            "ds_peak_var_noz": win_d["ds_peak_var_noz"],
            "Xi_breath": win_d["Xi_breath"],
            "Xi_CS": win_d["Xi_CS"],
        })

    # Local integer sheet-rank transfer optimality & equal-split omission negative control at N = 24 and N = 96
    eng24_nb = O2BlockDiracEngine(24)
    S24_6126 = dome_by_N[24][0]["S_pure"]
    nb24_records = []
    for nb_p in ([5, 14, 5], [7, 10, 7], [8, 8, 8]):
        th_nb, S_nb, g_nb, _, he_nb = optimize_o2_stationary(
            eng24_nb, build_multisheet_o2_seed(nb_p, {}, mode="s2_parallel_w", sep=0.55),
            lbfgs_gtol=1e-8, lbfgs_maxiter=240, compute_hess=True,
        )
        gn_nb = float(np.max(np.abs(g_nb)))
        p_nb = [int(i) for i in np.where(np.abs(th_nb[:23]) < 1e-6)[0]]
        sz_nb = np.diff([0] + [p + 1 for p in p_nb] + [24]).tolist()
        in_nb = [
            int(np.sum(he_nb < -tol_o2)),
            int(np.sum(np.abs(he_nb) <= tol_o2)),
            int(np.sum(he_nb > tol_o2)),
        ]
        _check(gn_nb < 1e-11 and sz_nb == nb_p and in_nb == [0, 3, 68] and S24_6126 < S_nb - 1e-2,
               f"N=24 local dome optimality check failed against {nb_p}: {S24_6126} vs {S_nb}, in={in_nb}")
        nb24_records.append({
            "N": 24,
            "sheet_sizes": nb_p,
            **make_stability_provenance(24, nb_p, gn_nb, in_nb, sector_key="parallel"),
            "S_pure": S_nb,
            "grad_o2_inf": gn_nb,
            "o2_inertia": in_nb,
            "min_positive_eig": float(np.min(he_nb[he_nb > tol_o2])),
            "excess_over_6_12_6": S_nb - S24_6126,
        })

    S96_dome5 = dome_by_N[96][0]["S_pure"]
    S96_eq3 = branches_by_N[96][3]["S_pure"]
    _check(S96_eq3 - S96_dome5 > 2.0, f"Expected N=96 5-sheet dome to beat equal-split m=3 by > 2.0, got {S96_eq3 - S96_dome5}")

    return {
        "unpinched_z2_even_ker4_branch_N7_to_N46": ker4_records,
        "s_fold_multistability_and_continuation_N32_to_N34": s_fold_32_34_summary,
        "asymmetric_p24_2sheet_spinodal_suppression_N24_to_N80": asym2_records,
        "equal_split_multi_sheet_cascade_N7_to_N112": equal_split_cascade_table,
        "lowest_tested_equal_split_trajectory": lowest_equal_split_trajectory,
        "tapered_dome_multi_sheet_cascade_N19_to_N112": dome_cascade_table,
        "lowest_tested_dome_partition_trajectory": lowest_dome_trajectory,
        "N24_dome_neighbor_partition_optimality": nb24_records,
        "_branches_by_N": branches_by_N,
        "_dome_by_N": dome_by_N,
        "_eq_thetas_24_32_40": eq_thetas_24_32_40,
        "_lib1": lib1,
    }


# =============================================================================
# 7. Section 4: Asymptotic Scaling, d_s(N), Xi(N) & delta^2 Sensitivity Scan
# =============================================================================

def lambert_w0_real(x):
    """Exact principal branch W_0(x) for x >= 0 via Halley iteration to 1e-15."""
    _check(x >= 0.0, f"lambert_w0_real requires x >= 0, got {x}")
    if x == 0.0:
        return 0.0
    w = math.log(1.0 + x)
    for _ in range(20):
        ew = math.exp(w)
        f = w * ew - x
        dw = f / (ew * (w + 1.0) - 0.5 * (w + 2.0) * f / (w + 1.0))
        w -= dw
        if abs(dw) <= 1e-15 * max(1.0, abs(w)):
            break
    return float(w)


def run_section4_asymptotics_and_d2_scan(
    branches_by_N, dome_by_N, eq_thetas_24_32_40, lowest_equal_split_trajectory, lowest_dome_trajectory, lib1_base
):
    log("\n" + "=" * 80)
    log("SECTION 4: Asymptotic Scaling, Spectral Dimension d_s(N), Xi(N) & delta^2 Scan")
    log("=" * 80)

    # 4A. Scaling fits & branch/partition-insensitivity cross-checks across equal-split & dome branches
    m2_Ns_20_80 = [20, 22, 24, 28, 32, 40, 48, 56, 64, 72, 76, 78, 80]
    N_arr = np.array(m2_Ns_20_80, dtype=np.float64)
    r2_m2 = np.array([branches_by_N[n][2]["R2_mean"] for n in m2_Ns_20_80], dtype=np.float64)
    hf_m2 = np.array([branches_by_N[n][2]["h_frob2_centered"] for n in m2_Ns_20_80], dtype=np.float64)
    gap_m2 = np.array([branches_by_N[n][2]["spec_gap_D2"] for n in m2_Ns_20_80], dtype=np.float64)
    ds_inc_m2 = np.array([branches_by_N[n][2]["ds_peak_inc"] for n in m2_Ns_20_80], dtype=np.float64)
    ds_vnoz_m2 = np.array([branches_by_N[n][2]["ds_peak_var_noz"] for n in m2_Ns_20_80], dtype=np.float64)
    xm_m2 = np.array([branches_by_N[n][2]["X_max_alpha_D2"] for n in m2_Ns_20_80], dtype=np.float64)
    xi_m2 = np.array([branches_by_N[n][2]["Xi_breath"] for n in m2_Ns_20_80], dtype=np.float64)

    gap_slope_m2 = float(np.polyfit(np.log(N_arr), np.log(gap_m2), 1)[0])
    hf_slope_m2 = float(np.polyfit(np.log(N_arr), np.log(hf_m2), 1)[0])
    r2_slope_m2 = float(np.polyfit(np.log(N_arr), np.log(r2_m2), 1)[0])

    c_ds_inc_ln = np.polyfit(1.0 / np.log(N_arr), ds_inc_m2, 1)
    c_ds_inc_sq = np.polyfit(1.0 / np.sqrt(N_arr), ds_inc_m2, 1)
    c_ds_vnoz_ln = np.polyfit(1.0 / np.log(N_arr), ds_vnoz_m2, 1)
    c_ds_vnoz_sq = np.polyfit(1.0 / np.sqrt(N_arr), ds_vnoz_m2, 1)

    r80_m2 = branches_by_N[80][2]
    r80_m3 = branches_by_N[80][3]
    r80_dome4 = dome_by_N[80][0]
    r112_dome5 = dome_by_N[112][0]
    r112_dome6 = next(r for r in dome_by_N[112] if r["m_sheets"] == 6)
    r2_vs_xmax4_rel_80_m2 = r80_m2["R2_vs_Xmax_over_4alpha_rel_err"]
    _check(r2_vs_xmax4_rel_80_m2 < 0.0015, f"Expected <0.15% R^2 vs X_max/4 match at N=80, got {r2_vs_xmax4_rel_80_m2}")

    # Multi-sheet pinching & 4D-ball dome tapering both increase 4D heat-kernel spectral dimension!
    _check(branches_by_N[12][2]["ds_peak_inc"] > branches_by_N[12][1]["ds_peak_inc"], "Expected ds_inc(m=2)>ds_inc(m=1) at N=12")
    _check(branches_by_N[24][2]["ds_peak_inc"] > branches_by_N[24][1]["ds_peak_inc"], "Expected ds_inc(m=2)>ds_inc(m=1) at N=24")
    _check(branches_by_N[80][3]["ds_peak_inc"] > branches_by_N[80][2]["ds_peak_inc"], "Expected ds_inc(m=3)>ds_inc(m=2) at N=80")
    _check(r112_dome5["ds_peak_inc"] > lowest_equal_split_trajectory[-1]["ds_peak_inc"],
           "Expected N=112 5-sheet dome ds_peak_inc > equal-split m=3 ds_peak_inc")
    _check(r112_dome5["ds_peak_var_noz"] > 3.35 and r112_dome6["ds_peak_var_noz"] > 3.39,
           f"Expected 5/6-sheet 4D-ball domes at N=112 to reach ds_var_noz > 3.35..3.39, got {r112_dome5['ds_peak_var_noz']}, {r112_dome6['ds_peak_var_noz']}")
    _check(lowest_equal_split_trajectory[0]["ds_peak_inc"] < 1.86 and lowest_equal_split_trajectory[-1]["ds_peak_inc"] > 2.79,
           "Expected equal-split ds_peak_inc climb 1.854 -> 2.801 across N = 7 -> 112")
    _check(lowest_equal_split_trajectory[0]["ds_peak_var_noz"] < 2.28 and r80_m2["ds_peak_var_noz"] > 3.10,
           "Expected equal-split ds_peak_var_noz climb 2.274 -> 3.110+")

    # Branch- AND partition-insensitivity of Xi_breath across equal-split (m=1..4) AND tapered dome (m=3..6) branches
    xi_branch_comparisons = []
    for N_x in (12, 18, 24, 32, 40, 64, 80, 96, 104, 112):
        b_map = branches_by_N[N_x]
        xis = {f"eq_m={m_k}": b_map[m_k]["Xi_breath"] for m_k in sorted(b_map.keys())}
        cs_vals = {f"eq_m={m_k}": b_map[m_k]["Xi_CS"] for m_k in sorted(b_map.keys())}
        if N_x in dome_by_N:
            for dr in dome_by_N[N_x]:
                if dr["partition_family"] == "tapered_dome_or_asymmetric":
                    tag = f"dome_m={dr['m_sheets']}_{'x'.join(str(s) for s in dr['sheet_sizes'])}"
                    xis[tag] = dr["Xi_breath"]
                    cs_vals[tag] = dr["Xi_CS"]
        spread = max(xis.values()) - min(xis.values())
        w0_val = lambert_w0_real(ALPHA_BASE * CF_BASE * N_x)
        _check(abs(w0_val * math.exp(w0_val) - ALPHA_BASE * CF_BASE * N_x) < 1e-13, f"Lambert W0 residual failed at N={N_x}")
        xi_branch_comparisons.append({
            "N": N_x,
            "Xi_breath_by_branch_and_dome": xis,
            "Xi_CS_by_branch_and_dome": cs_vals,
            "max_all_tested_Xi_breath_spread": spread,
            "lambert_W0_alpha_cF_N": w0_val,
        })
    delta_xi_80_m2_m3 = abs(r80_m2["Xi_breath"] - r80_m3["Xi_breath"])
    spread_xi_80_all = next(r["max_all_tested_Xi_breath_spread"] for r in xi_branch_comparisons if r["N"] == 80)
    _check(delta_xi_80_m2_m3 < 2.0e-4 and spread_xi_80_all < 5.0e-4,
           f"Expected Xi_breath spread < 5.0e-4 across equal-split & dome m=2..5 at N=80, got {spread_xi_80_all}")

    asymptotic_summary = {
        "N80_m2_R2_mean": r80_m2["R2_mean"],
        "N80_m2_X_max_over_4alpha": r80_m2["X_max_over_4alpha"],
        "N80_m2_R2_vs_Xmax4_rel_err": r2_vs_xmax4_rel_80_m2,
        "N80_abs_diff_Xi_breath_equal_m2_vs_m3": delta_xi_80_m2_m3,
        "N80_max_Xi_breath_spread_including_domes_m2_to_m5": spread_xi_80_all,
        "N80_dome_m4_13_27_27_13_Xi_breath": r80_dome4["Xi_breath"],
        "N112_dome_m5_12_28_32_28_12_ds_peak_inc": r112_dome5["ds_peak_inc"],
        "N112_dome_m5_12_28_32_28_12_ds_peak_var_noz": r112_dome5["ds_peak_var_noz"],
        "N112_dome_m6_8_21_27_27_21_8_ds_peak_inc": r112_dome6["ds_peak_inc"],
        "N112_dome_m6_8_21_27_27_21_8_ds_peak_var_noz": r112_dome6["ds_peak_var_noz"],
        "m2_N20_to_N80_power_law_slopes": {
            "h_frob2_log_slope": hf_slope_m2,
            "R2_mean_log_slope": r2_slope_m2,
            "spec_gap_D2_log_slope": gap_slope_m2,
        },
        "ds_extrapolations_m2_N20_to_N80": {
            "ds_peak_inc_linear_1_over_lnN_d_inf": float(c_ds_inc_ln[1]),
            "ds_peak_inc_linear_1_over_sqrtN_d_inf": float(c_ds_inc_sq[1]),
            "ds_peak_var_noz_linear_1_over_lnN_d_inf": float(c_ds_vnoz_ln[1]),
            "ds_peak_var_noz_linear_1_over_sqrtN_d_inf": float(c_ds_vnoz_sq[1]),
        },
        "one_minus_Xi_breath_times_X_max_m2_N20_to_N80": ((1.0 - xi_m2) * xm_m2).tolist(),
        "lowest_dome_trajectory_N112_summary": lowest_dome_trajectory[-1],
        "branch_and_dome_Xi_comparisons": xi_branch_comparisons,
    }
    log(f"  [N=80 Scaling]: R^2_mean={r80_m2['R2_mean']:.6f} vs X_max/4={r80_m2['X_max_over_4alpha']:.6f} "
        f"(rel={100.0*r2_vs_xmax4_rel_80_m2:.3f}%), |Xi(eq2)-Xi(eq3)|={delta_xi_80_m2_m3:.2e}, "
        f"all-dome Xi spread={spread_xi_80_all:.2e}")
    log(f"  [N=112 4D-Ball Domes]: m=5 [12,28,32,28,12] ds_inc={r112_dome5['ds_peak_inc']:.4f}, "
        f"ds_vnoz={r112_dome5['ds_peak_var_noz']:.4f}; m=6 [8,21,27,27,21,8] ds_inc={r112_dome6['ds_peak_inc']:.4f}, "
        f"ds_vnoz={r112_dome6['ds_peak_var_noz']:.4f}")

    # 4B. delta^2 in {0.02, 0.01, 0.005, 0.002, 0.001} Spinodal Invariance vs Coexistence Shift
    #     Evaluated on fixed threshold-independent scan grids COEX_SCAN_NS = 7..20 and SPINODAL_SCAN_NS = 20..25!
    log("\n--- Scanning delta^2 in {0.02, 0.01, 0.005, 0.002, 0.001}: N_spinodal vs N_coex^{(1->2)} ---")
    d2_list = [0.02, 0.01, 0.005, 0.002, 0.001]
    expected_spinodals = {0.02: 23, 0.01: 23, 0.005: 23, 0.002: 23, 0.001: 24}
    expected_coex_all = {0.02: 9, 0.01: 10, 0.005: 12, 0.002: 14, 0.001: 18}
    expected_coex_even = {0.02: 10, 0.01: 10, 0.005: 12, 0.002: 14, 0.001: 18}
    coex_scan_Ns = list(range(7, 21))
    spinodal_scan_Ns = list(range(20, 26))

    tol_o2 = 1e-5
    d2_threshold_records = []
    phase_at_24_32_40 = {}

    for d2_val in d2_list:
        if d2_val == D2_BASE:
            lib_d2 = dict(lib1_base)
        else:
            needed_Ns = sorted(set(coex_scan_Ns) | set(spinodal_scan_Ns))
            lib_d2 = {}
            for N_w in needed_Ns:
                eng_w = O2BlockDiracEngine(N_w)
                Q_w = z2_even_orthonormal_basis(N_w)
                yw = Q_w.T @ lib1_base[N_w]
                for _ in range(8):
                    _, gfw = eng_w.action_and_grad(Q_w @ yw, d2=d2_val)
                    if float(np.max(np.abs(gfw))) < 1e-12:
                        break
                    gyw = Q_w.T @ gfw
                    Hfw = exact_chiral_loewner_hessian_o2(eng_w, Q_w @ yw, d2=d2_val)
                    Hyw = 0.5 * (Q_w.T @ Hfw @ Q_w + (Q_w.T @ Hfw @ Q_w).T)
                    hew, hvw = np.linalg.eigh(Hyw)
                    nzw = np.abs(hew) > 1e-7
                    yw = yw - hvw[:, nzw] @ ((hvw[:, nzw].T @ gyw) / hew[nzw])
                th_w = Q_w @ yw
                _, gw_chk = eng_w.action_and_grad(th_w, d2=d2_val)
                _check(float(np.max(np.abs(gw_chk))) < 1e-11, f"Warm-started ker=4 polish failed at N={N_w}, d2={d2_val}")
                lib_d2[N_w] = th_w

        spin_eigs_by_N = {}
        for N_s in spinodal_scan_Ns:
            eng_s = O2BlockDiracEngine(N_s)
            H_s = exact_chiral_loewner_hessian_o2(eng_s, lib_d2[N_s], d2=d2_val)
            he_s = np.linalg.eigvalsh(H_s)
            nz_s = he_s[np.abs(he_s) > tol_o2]
            spin_eigs_by_N[N_s] = float(np.min(nz_s))
        neg_spin_Ns = [ns for ns in spinodal_scan_Ns if spin_eigs_by_N[ns] < 0.0]
        _check(len(neg_spin_Ns) >= 1, f"No 1-sheet spinodal detected on {spinodal_scan_Ns} at d2={d2_val}")
        n_spin = int(min(neg_spin_Ns))
        _check(
            n_spin == expected_spinodals[d2_val]
            and all(spin_eigs_by_N[ns] > 0.0 for ns in spinodal_scan_Ns if ns < n_spin)
            and all(spin_eigs_by_N[ns] < 0.0 for ns in spinodal_scan_Ns if ns >= n_spin),
            f"Spinodal mismatch or non-monotonicity at d2={d2_val}: n_spin={n_spin}, map={spin_eigs_by_N}",
        )
        prev_spin_eig = (n_spin - 1, spin_eigs_by_N[n_spin - 1])
        onset_spin_eig = spin_eigs_by_N[n_spin]

        dE_by_N = {}
        for N_c in coex_scan_Ns:
            eng_c = O2BlockDiracEngine(N_c)
            S1_c, _, _ = eng_c.eval_action_grad_eigs(lib_d2[N_c], d2=d2_val)
            part2 = balanced_partition(N_c, 2)
            th2_0 = build_multisheet_o2_seed(part2, {}, mode="s2_parallel_w", sep=0.56)
            th2_f, S2_f, g2_f, _, _ = optimize_o2_stationary(
                eng_c, th2_0, d2=d2_val, lbfgs_gtol=1e-8, lbfgs_maxiter=240, compute_hess=False
            )
            _check(abs(th2_f[part2[0] - 1]) < 1e-6 and float(np.max(np.abs(g2_f))) < 1e-11,
                   f"2-sheet parallel polish failed at N={N_c}, d2={d2_val}")
            dE_by_N[N_c] = float(S2_f - S1_c)

        neg_all_Ns = [nc for nc in coex_scan_Ns if dE_by_N[nc] < -1e-7]
        neg_even_Ns = [nc for nc in coex_scan_Ns if (nc % 2 == 0) and dE_by_N[nc] < -1e-7]
        _check(len(neg_all_Ns) >= 1 and len(neg_even_Ns) >= 1, f"No 1->2 coexistence crossing on {coex_scan_Ns} at d2={d2_val}")
        coex_all_N = int(min(neg_all_Ns))
        coex_even_N = int(min(neg_even_Ns))
        _check(
            coex_all_N == expected_coex_all[d2_val]
            and all(dE_by_N[nc] > 1e-5 for nc in coex_scan_Ns if nc < coex_all_N)
            and dE_by_N[coex_all_N] < -1e-5,
            f"All-integer N_coex mismatch at d2={d2_val}: got {coex_all_N}, map={dE_by_N}",
        )
        _check(
            coex_even_N == expected_coex_even[d2_val]
            and all(dE_by_N[nc] > 1e-5 for nc in coex_scan_Ns if (nc % 2 == 0) and nc < coex_even_N)
            and all(dE_by_N[nc] < -1e-5 for nc in coex_scan_Ns if (nc % 2 == 0) and nc >= coex_even_N),
            f"Even-N N_coex mismatch at d2={d2_val}: got {coex_even_N}, map={dE_by_N}",
        )

        log(f"  [d2={d2_val:6.4f}]: N_coex(all_N)={coex_all_N:2d} (even_N={coex_even_N:2d}, "
            f"dE[{coex_all_N-1}]={dE_by_N[coex_all_N-1]:+.6f} -> dE[{coex_all_N}]={dE_by_N[coex_all_N]:+.6f}), "
            f"N_spinodal={n_spin} (prev={prev_spin_eig[1]:+.4f} -> {onset_spin_eig:+.4f})")

        d2_threshold_records.append({
            "d2": d2_val,
            "coexistence_scan_N_grid": coex_scan_Ns,
            "spinodal_scan_N_grid": spinodal_scan_Ns,
            "N_coex_1_to_2_all_integers": coex_all_N,
            "N_coex_1_to_2_even_equal_split": coex_even_N,
            "delta_E_at_N_coex_minus_1": dE_by_N[coex_all_N - 1],
            "delta_E_at_N_coex": dE_by_N[coex_all_N],
            "delta_E_2_minus_1_by_N": {str(nc): dE_by_N[nc] for nc in coex_scan_Ns},
            "N_spinodal_1sheet_o2": n_spin,
            "last_stable_N_and_eig": [prev_spin_eig[0], prev_spin_eig[1]],
            "first_unstable_eig": onset_spin_eig,
            "min_nonsymmetry_o2_eig_by_N": {str(ns): spin_eigs_by_N[ns] for ns in spinodal_scan_Ns},
        })

        # Equal-split phase comparison m in {1, 2, 3, 4} at N in {24, 32, 40} for d2 in {0.02, 0.005, 0.001}
        if d2_val in (0.02, 0.005, 0.001):
            rows_q = []
            for N_q in (24, 32, 40):
                if d2_val == D2_BASE:
                    m_rows = []
                    for m_q in (1, 2, 3, 4):
                        src_b = branches_by_N[N_q][m_q]
                        m_rows.append({
                            "N": N_q,
                            "d2": d2_val,
                            "m_sheets": m_q,
                            "partition_family": "equal_split",
                            "sheet_sizes": list(src_b["sheet_sizes"]),
                            "sector_key": src_b["sector_key"],
                            "stability_scope": src_b["stability_scope"],
                            "full_4N2_tested": src_b["full_4N2_tested"],
                            "o2_stationary_verified": src_b["o2_stationary_verified"],
                            "o2_subspace_classification": src_b["o2_subspace_classification"],
                            "ker_DK": src_b["ker_DK"],
                            "S_pure": src_b["S_pure"],
                            "grad_o2_inf": src_b["grad_o2_inf"],
                            "o2_inertia": list(src_b["o2_inertia"]),
                            "negative_eigenvalues": list(src_b["negative_eigenvalues"]),
                            "min_positive_eig": src_b["min_positive_eig"],
                            "ds_peak_inc": src_b["ds_peak_inc"],
                            "Xi_breath": src_b["Xi_breath"],
                        })
                else:
                    eng_q = O2BlockDiracEngine(N_q)
                    Q_q = z2_even_orthonormal_basis(N_q)
                    th1_base = lib1_base[N_q]
                    m_rows = []
                    if d2_val == 0.02 and N_q == 32:
                        # At d2 = 0.02, N = 32, naive TRF from d2 = 0.005 stalls in a local merit trap;
                        # stepping across the ridge locates the genuine unpinched ker = 4 saddle (n_- = 3)!
                        th1_q, _trf32_q = solve_unpinched_ker4_beyond_trf_trap(
                            eng_q, Q_q, Q_q.T @ th1_base, c_step=0.6, d2=d2_val
                        )
                    else:
                        yh_q = Q_q.T @ th1_base
                        for _ in range(15):
                            _, gfq = eng_q.action_and_grad(Q_q @ yh_q, d2=d2_val)
                            if float(np.max(np.abs(gfq))) < 1e-12:
                                break
                            gyq = Q_q.T @ gfq
                            g2q = float(np.dot(gyq, gyq))
                            Hfq = exact_chiral_loewner_hessian_o2(eng_q, Q_q @ yh_q, d2=d2_val)
                            Hyq = 0.5 * (Q_q.T @ Hfq @ Q_q + (Q_q.T @ Hfq @ Q_q).T)
                            heq, hvq = np.linalg.eigh(Hyq)
                            acc_q = False
                            for damp_q in (0.0, 1e-4, 1e-2, 1e-1, 1.0):
                                if damp_q == 0.0:
                                    nzq = np.abs(heq) > 1e-7
                                    dyq = -hvq[:, nzq] @ ((hvq[:, nzq].T @ gyq) / heq[nzq])
                                else:
                                    mu_dq = max(1e-12, damp_q * np.sqrt(g2q))
                                    dyq = -hvq @ ((heq / (heq * heq + mu_dq * mu_dq)) * (hvq.T @ gyq))
                                step_q = 1.0
                                for _lsq in range(8):
                                    th_tq = Q_q @ (yh_q + step_q * dyq)
                                    if float(np.min(np.abs(th_tq[: N_q - 1]))) > 0.08:
                                        _, gftq = eng_q.action_and_grad(th_tq, d2=d2_val)
                                        if float(np.dot(Q_q.T @ gftq, Q_q.T @ gftq)) < (1.0 - 1e-4 * step_q) * g2q:
                                            yh_q = yh_q + step_q * dyq
                                            acc_q = True
                                            break
                                    step_q *= 0.5
                                if acc_q:
                                    break
                            if not acc_q:
                                break
                        th1_q = Q_q @ yh_q

                    S1_q, g1_q, ev1_q = eng_q.eval_action_grad_eigs(th1_q, d2=d2_val)
                    gn1_q = float(np.max(np.abs(g1_q)))
                    _check(gn1_q < 1e-11 and float(np.min(np.abs(th1_q[: N_q - 1]))) > 0.08,
                           f"d2={d2_val} ker=4 polish failed at N={N_q}: |g|={gn1_q}")
                    H1_q = exact_chiral_loewner_hessian_o2(eng_q, th1_q, d2=d2_val)
                    he1_q = np.linalg.eigvalsh(H1_q)
                    in1_q = [
                        int(np.sum(he1_q < -tol_o2)),
                        int(np.sum(np.abs(he1_q) <= tol_o2)),
                        int(np.sum(he1_q > tol_o2)),
                    ]
                    _check(in1_q[1] == 3 and in1_q[0] >= 1, f"Unexpected ker=4 O(2) inertia at d2={d2_val}, N={N_q}: {in1_q}")
                    obs1_q = compute_extended_observables(o2_theta_to_hs(th1_q, N_q), ev1_q, N_q, d2=d2_val)
                    _check(obs1_q["ker_DK"] == 4, f"Expected ker_DK == 4 at d2={d2_val}, N={N_q}, got {obs1_q['ker_DK']}")
                    m_rows.append({
                        "N": N_q,
                        "d2": d2_val,
                        "m_sheets": 1,
                        "partition_family": "equal_split",
                        "sheet_sizes": [N_q],
                        **make_stability_provenance(N_q, [N_q], gn1_q, in1_q, d2=d2_val, sector_key="single"),
                        "ker_DK": obs1_q["ker_DK"],
                        "S_pure": S1_q,
                        "grad_o2_inf": gn1_q,
                        "o2_inertia": in1_q,
                        "negative_eigenvalues": [float(v) for v in he1_q[he1_q < -tol_o2]],
                        "min_positive_eig": float(np.min(he1_q[he1_q > tol_o2])),
                        "ds_peak_inc": obs1_q["ds_peak_inc"],
                        "Xi_breath": obs1_q["Xi_breath"],
                    })
                    for m_q in (2, 3, 4):
                        part_q = balanced_partition(N_q, m_q)
                        th_mq0 = eq_thetas_24_32_40[(N_q, m_q)].copy()
                        th_mq, Smq, gmq, _, hemq = optimize_o2_stationary(
                            eng_q, th_mq0, d2=d2_val, lbfgs_gtol=1e-7, lbfgs_maxiter=100, compute_hess=True
                        )
                        gnmq = float(np.max(np.abs(gmq)))
                        p_mq = [int(i) for i in np.where(np.abs(th_mq[: N_q - 1]) < 1e-6)[0]]
                        sz_mq = np.diff([0] + [p + 1 for p in p_mq] + [N_q]).tolist()
                        in_mq = [
                            int(np.sum(hemq < -tol_o2)),
                            int(np.sum(np.abs(hemq) <= tol_o2)),
                            int(np.sum(hemq > tol_o2)),
                        ]
                        _check(
                            gnmq < 1e-11 and sz_mq == part_q and in_mq == [0, 3, 3 * N_q - 4],
                            f"d2={d2_val} m={m_q} polish/inertia failed at N={N_q}: sz={sz_mq}, in={in_mq}",
                        )
                        _, _, evmq = eng_q.eval_action_grad_eigs(th_mq, d2=d2_val)
                        obsmq = compute_extended_observables(o2_theta_to_hs(th_mq, N_q), evmq, N_q, d2=d2_val)
                        _check(obsmq["ker_DK"] == 4 * m_q, f"d2={d2_val} ker mismatch at N={N_q}, m={m_q}")
                        m_rows.append({
                            "N": N_q,
                            "d2": d2_val,
                            "m_sheets": m_q,
                            "partition_family": "equal_split",
                            "sheet_sizes": part_q,
                            **make_stability_provenance(N_q, part_q, gnmq, in_mq, d2=d2_val, sector_key="parallel"),
                            "ker_DK": obsmq["ker_DK"],
                            "S_pure": Smq,
                            "grad_o2_inf": gnmq,
                            "o2_inertia": in_mq,
                            "negative_eigenvalues": [],
                            "min_positive_eig": float(np.min(hemq[hemq > tol_o2])),
                            "ds_peak_inc": obsmq["ds_peak_inc"],
                            "Xi_breath": obsmq["Xi_breath"],
                        })
                m_rows.sort(key=lambda r: r["S_pure"])
                _check(m_rows[0]["m_sheets"] == 2 and m_rows[0]["o2_inertia"] == [0, 3, 3 * N_q - 4],
                       f"Expected equal-split O(2)-minimal m*=2 at N={N_q}, d2={d2_val}, got {m_rows[0]}")
                rows_q.append({
                    "N": N_q,
                    "lowest_tested_equal_split_m_sheets": m_rows[0]["m_sheets"],
                    "lowest_tested_equal_split_S_pure": m_rows[0]["S_pure"],
                    "equal_split_branches_sorted_by_energy": m_rows,
                })
            phase_at_24_32_40[f"d2={d2_val}"] = rows_q

    return {
        "asymptotic_scaling_and_Xi_branch_consistency": asymptotic_summary,
        "spinodal_and_coexistence_vs_d2": d2_threshold_records,
        "equal_split_phase_comparison_at_N24_32_40": phase_at_24_32_40,
    }


# =============================================================================
# 8. Master Execution, Dict-Level Integrity Audit & Timing-Free JSON Writer
# =============================================================================

EXPECTED_SUMMARY_GATE_KEYS = (
    "loewner_dense_charge_sector_and_O2_hessians_match_fd4_and_dense",
    "full_4N2_quotient_local_minimality_27_crystals_N12_to_N36_and_q2_buckling_saddles",
    "commutant_round_S2_stacks_N10_to_N18_and_N20_buckling_verified",
    "exact_integer_coexistence_thresholds_1to2_N12_and_2to3_dome_N22",
    "ker4_spinodal_N23_and_s_fold_multistability_N32_to_N34_verified",
    "inter_brane_2sheet_spinodal_suppression_through_N88_and_asymmetric_N80",
    "equal_split_cascade_m3_overtakes_m2_at_N78_and_m4_crosses_m2_saddle_at_N104",
    "tapered_4d_ball_dome_cascade_5_stages_m1_to_m5_through_N112",
    "asymptotic_R2_Xmax_match_ds_4d_dome_climb_and_Xi_N80_partition_insensitivity",
    "d2_scan_spinodal_invariance_vs_coexistence_shift_verified",
    "zero_c2_overflow_guard_activations",
)


def _is_strict_bool(val):
    return isinstance(val, bool)


def _is_strict_true(val):
    return isinstance(val, bool) and bool(val)


def _is_strict_int(val):
    return isinstance(val, int) and not isinstance(val, bool)


def compute_summary_gates_from_payload(payload):
    """Pure dict-level recomputation of all 11 headline summary gates directly from serialized payload."""
    params = payload["parameters"]
    sec1 = payload["section_1_foundational_and_hessian_crosschecks"]
    sec2 = payload["section_2_full_4N2_stability_and_round_s2_stacks"]
    sec3 = payload["section_3_large_N_phase_diagram_and_cascade"]
    sec4 = payload["section_4_asymptotics_ds_Xi_and_d2_scan"]

    f4_recs = sec2["full_4N2_frobenius_hessian_certifications"]
    q2_wits = sec2["q2_transverse_buckling_fd4_and_negative_controls"]
    buck_recs = sec2["commutant_round_s2_stacks_and_N18_to_N20_buckling"]
    k4_recs = sec3["unpinched_z2_even_ker4_branch_N7_to_N46"]
    sfold = sec3["s_fold_multistability_and_continuation_N32_to_N34"]
    asym2_recs = sec3["asymmetric_p24_2sheet_spinodal_suppression_N24_to_N80"]
    eq_casc = sec3["equal_split_multi_sheet_cascade_N7_to_N112"]
    dome_casc = sec3["tapered_dome_multi_sheet_cascade_N19_to_N112"]
    d2_recs = sec4["spinodal_and_coexistence_vs_d2"]

    eq_map = {row["N"]: {b["m_sheets"]: b for b in row["branches_sorted_by_energy"]} for row in eq_casc}

    return {
        "loewner_dense_charge_sector_and_O2_hessians_match_fd4_and_dense": bool(
            sec1["loewner_4N2_hessian_vs_fd4_N5"]["max_abs_diff_vs_fd4"] < 1e-8
            and sec1["loewner_o2_chiral_hessian_vs_fd4_N9"]["max_abs_diff_vs_fd4"] < 1e-8
            and sec1["charge_sector_4N2_vs_dense_and_fd4_N7"]["max_all_196_eig_diff_vs_dense"] < 1e-11
            and sec1["charge_sector_4N2_vs_dense_and_fd4_N7"]["q2_vec_diff_vs_fd4"] < 1e-8
            and sec2["N12_seed23_resolution"]["loewner_vs_fd4_6col_max_diff"] < 1e-8
            and sec2["N12_seed23_resolution"]["charge_sector_vs_dense_all_576_eigs_max_diff"] < 1e-11
        ),
        "full_4N2_quotient_local_minimality_27_crystals_N12_to_N36_and_q2_buckling_saddles": bool(
            len(f4_recs) == 31
            and sum(1 for r in f4_recs if r["hessian_4N2_inertia"][0] == 0) == 27
            and all(r["hessian_4N2_inertia"][0] == 0 for r in f4_recs if r["N"] in (12, 14, 16))
            and all(r["max_sheet_R2_spread"] < 1e-11 for r in f4_recs if r["unbuckled_round_s2_subblocks_verified"])
            and len(q2_wits) == 2
            and all(w["abs_diff_analytic_vs_fd4"] < 1e-8 and w["omitted_transverse_q0_only_n_neg"] == 0 for w in q2_wits)
            and sec2["N12_seed23_resolution"]["hessian_4N2_inertia"] == [0, 149, 427]
            and sec2["N12_seed23_resolution"]["abs_action_diff_vs_o2_5plus7"] < 1e-11
        ),
        "commutant_round_S2_stacks_N10_to_N18_and_N20_buckling_verified": bool(
            len(buck_recs) == 12
            and all(r["max_sheet_R2_spread"] < 1e-12 for r in buck_recs if r["N"] <= 18)
            and all(r["max_sheet_R2_spread"] > 0.10 for r in buck_recs if r["N"] == 20)
            and next(r for r in buck_recs if r["N"] == 18 and r["sector"] == "opposite_brane_antibrane")["so2_invariant_z2_rJ"] < 1e-10
            and next(r for r in buck_recs if r["N"] == 20 and r["sector"] == "opposite_brane_antibrane")["so2_invariant_z2_rJ"] > 0.15
        ),
        "exact_integer_coexistence_thresholds_1to2_N12_and_2to3_dome_N22": bool(
            sec2["coexistence_threshold_d2_0p005"]["N_coex_1_to_2_integer"] == 12
            and sec2["coexistence_threshold_d2_0p005"]["N11_delta_E_2_minus_1"] > 0.0
            and sec2["coexistence_threshold_d2_0p005"]["N12_delta_E_2_minus_1"] < 0.0
            and sec2["coexistence_threshold_d2_0p005"]["N_coex_2_to_3_dome_integer"] == 22
            and sec2["coexistence_threshold_d2_0p005"]["N21_delta_E_3dome_minus_2sheet"] > 0.0
            and sec2["coexistence_threshold_d2_0p005"]["N22_delta_E_3dome_minus_best_2sheet"] < 0.0
        ),
        "ker4_spinodal_N23_and_s_fold_multistability_N32_to_N34_verified": bool(
            len(k4_recs) == 24
            and all(r["grad_o2_inf"] < 1e-11 and r["ker_DK"] == 4 for r in k4_recs)
            and all(r["o2_inertia"][0] == 0 for r in k4_recs if r["N"] <= 22)
            and next(r for r in k4_recs if r["N"] == 23)["o2_inertia"][0] == 1
            and next(r for r in k4_recs if r["N"] == 33)["o2_inertia"][0] == 2
            and next(r for r in k4_recs if r["N"] == 34)["o2_inertia"][0] == 2
            and all(r["o2_inertia"][0] == 3 for r in k4_recs if r["N"] >= 42)
            and sfold["N33_z2_even_continuation_relaxation_3sheet_12_9_12"]["sheet_sizes"] == [12, 9, 12]
            and sfold["N33_true_equal_split_3sheet_11_11_11"]["sheet_sizes"] == [11, 11, 11]
        ),
        "inter_brane_2sheet_spinodal_suppression_through_N88_and_asymmetric_N80": bool(
            all(eq_map[n][2]["o2_inertia"] == [0, 3, 3 * n - 4] for n in (10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 40, 48, 56, 64, 72, 76, 78, 80, 88))
            and eq_map[96][2]["o2_inertia"] == [1, 3, 283]
            and eq_map[104][2]["o2_inertia"] == [1, 3, 307]
            and len(asym2_recs) == 4
            and asym2_recs[-1]["N"] == 80
            and asym2_recs[-1]["o2_inertia"] == [0, 3, 236]
        ),
        "equal_split_cascade_m3_overtakes_m2_at_N78_and_m4_crosses_m2_saddle_at_N104": bool(
            len(eq_casc) == 26
            and eq_map[76][2]["S_pure"] < eq_map[76][3]["S_pure"]
            and all(eq_map[n][3]["S_pure"] < eq_map[n][2]["S_pure"] for n in (78, 80, 88, 96, 104))
            and all(eq_map[n][3]["o2_inertia"] == [0, 3, 3 * n - 4] for n in (80, 88, 96, 104, 112))
            and all(eq_map[n][4]["o2_inertia"] == [0, 3, 3 * n - 4] for n in (80, 96, 104))
            and eq_map[104][3]["S_pure"] < eq_map[104][4]["S_pure"] < eq_map[104][2]["S_pure"]
        ),
        "tapered_4d_ball_dome_cascade_5_stages_m1_to_m5_through_N112": bool(
            len(dome_casc) == 18
            and all(r["lowest_tested_O2_dome_m_sheets"] == 2 for r in dome_casc if r["N"] <= 21)
            and all(r["lowest_tested_O2_dome_m_sheets"] == 3 for r in dome_casc if 22 <= r["N"] <= 40)
            and all(r["lowest_tested_O2_dome_m_sheets"] == 4 for r in dome_casc if 48 <= r["N"] <= 88)
            and all(r["lowest_tested_O2_dome_m_sheets"] == 5 for r in dome_casc if 96 <= r["N"] <= 112)
            and dome_casc[-1]["lowest_tested_O2_dome_S_pure"] < eq_map[112][3]["S_pure"] - 3.0
        ),
        "asymptotic_R2_Xmax_match_ds_4d_dome_climb_and_Xi_N80_partition_insensitivity": bool(
            sec4["asymptotic_scaling_and_Xi_branch_consistency"]["N80_m2_R2_vs_Xmax4_rel_err"] < 0.0015
            and sec4["asymptotic_scaling_and_Xi_branch_consistency"]["N80_abs_diff_Xi_breath_equal_m2_vs_m3"] < 2.0e-4
            and sec4["asymptotic_scaling_and_Xi_branch_consistency"]["N80_max_Xi_breath_spread_including_domes_m2_to_m5"] < 5.0e-4
            and sec4["asymptotic_scaling_and_Xi_branch_consistency"]["N112_dome_m5_12_28_32_28_12_ds_peak_var_noz"] > 3.35
        ),
        "d2_scan_spinodal_invariance_vs_coexistence_shift_verified": bool(
            len(d2_recs) == 5
            and [r["N_spinodal_1sheet_o2"] for r in d2_recs] == [23, 23, 23, 23, 24]
            and [r["N_coex_1_to_2_all_integers"] for r in d2_recs] == [9, 10, 12, 14, 18]
            and [r["N_coex_1_to_2_even_equal_split"] for r in d2_recs] == [10, 10, 12, 14, 18]
        ),
        "zero_c2_overflow_guard_activations": bool(params["overflow_guard_activations"] == 0),
    }


EXPECTED_PHASE_CMP_M1_INERTIA = {
    "d2=0.02": {24: [1, 3, 67], 32: [3, 3, 89], 40: [3, 3, 113]},
    "d2=0.005": {24: [1, 3, 67], 32: [1, 3, 91], 40: [2, 3, 114]},
    "d2=0.001": {24: [1, 3, 67], 32: [1, 3, 91], 40: [3, 3, 113]},
}

EXPECTED_MUTATION_PROBE_COUNT = 34


def verify_serialized_payload_integrity(payload):
    """
    Independent dict-level re-verification guarding against silent row deletion, case
    duplication, coordinated partition-and-provenance spoofing, inertia/nullity/sector/eigenvalue
    tampering, or derived-field mutation.
    """
    params = payload["parameters"]
    sec1 = payload["section_1_foundational_and_hessian_crosschecks"]
    sec2 = payload["section_2_full_4N2_stability_and_round_s2_stacks"]
    sec3 = payload["section_3_large_N_phase_diagram_and_cascade"]
    sec4 = payload["section_4_asymptotics_ds_Xi_and_d2_scan"]
    vsum = payload["verification_summary"]

    _check(
        params["alpha"] == ALPHA_BASE
        and params["c_F"] == CF_BASE
        and params["d2_baseline"] == D2_BASE
        and _is_strict_int(params["overflow_guard_activations"])
        and params["overflow_guard_activations"] == 0,
        f"Top-level parameters integrity failed: {params}",
    )

    sg = vsum.get("summary_gates")
    _check(
        _is_strict_true(payload.get("all_checks_passed"))
        and _is_strict_true(vsum.get("all_checks_passed"))
        and isinstance(sg, dict)
        and tuple(sg.keys()) == EXPECTED_SUMMARY_GATE_KEYS
        and all(_is_strict_true(v) for v in sg.values())
        and sg == compute_summary_gates_from_payload(payload),
        "Top-level strict boolean summary_gates / all_checks_passed recomputation failed",
    )
    _check(
        _is_strict_int(vsum.get("payload_mutation_negative_controls_rejected"))
        and vsum["payload_mutation_negative_controls_rejected"] == EXPECTED_MUTATION_PROBE_COUNT
        and _is_strict_int(vsum.get("total_runtime_checks_executed"))
        and 250000 <= vsum["total_runtime_checks_executed"] <= 500000,
        f"Finalized verification counters invalid: {vsum}",
    )

    # Section 1 cross-check tolerances
    _check(
        sec1["loewner_4N2_hessian_vs_fd4_N5"]["max_abs_diff_vs_fd4"] < 1e-8
        and sec1["loewner_o2_chiral_hessian_vs_fd4_N9"]["max_abs_diff_vs_fd4"] < 1e-8
        and sec1["loewner_o2_chiral_hessian_vs_fd4_N9"]["max_abs_diff_vs_dk2d_loewner"] < 1e-10
        and sec1["charge_sector_4N2_vs_dense_and_fd4_N7"]["max_all_196_eig_diff_vs_dense"] < 1e-11
        and sec1["charge_sector_4N2_vs_dense_and_fd4_N7"]["q2_vec_diff_vs_fd4"] < 1e-8
        and sec1["charge_sector_4N2_vs_dense_and_fd4_N7"]["sum_sector_real_dims"] == 196,
        "Section 1 Hessian / charge-sector tolerances failed payload check",
    )

    f4_recs = sec2["full_4N2_frobenius_hessian_certifications"]
    q2_wits = sec2["q2_transverse_buckling_fd4_and_negative_controls"]
    buck_recs = sec2["commutant_round_s2_stacks_and_N18_to_N20_buckling"]
    coex = sec2["coexistence_threshold_d2_0p005"]
    uneq_recs = sec2["unequal_o2_two_sheet_splits"]
    s23_rec = sec2["N12_seed23_resolution"]
    k4_recs = sec3["unpinched_z2_even_ker4_branch_N7_to_N46"]
    sfold = sec3["s_fold_multistability_and_continuation_N32_to_N34"]
    asym2_recs = sec3["asymmetric_p24_2sheet_spinodal_suppression_N24_to_N80"]
    eq_casc = sec3["equal_split_multi_sheet_cascade_N7_to_N112"]
    eq_traj = sec3["lowest_tested_equal_split_trajectory"]
    dome_casc = sec3["tapered_dome_multi_sheet_cascade_N19_to_N112"]
    dome_traj = sec3["lowest_tested_dome_partition_trajectory"]
    nb24_recs = sec3["N24_dome_neighbor_partition_optimality"]
    asym_sc = sec4["asymptotic_scaling_and_Xi_branch_consistency"]
    d2_recs = sec4["spinodal_and_coexistence_vs_d2"]
    ph_cmp = sec4["equal_split_phase_comparison_at_N24_32_40"]

    # Exact ordered 31-case identity, orbit-rank saturation, min_4N2_eig, and charge-sector verification
    _check(len(f4_recs) == len(EXPECTED_31_FULL_4N2_CASES), f"Expected 31 full-4N^2 records, got {len(f4_recs)}")
    f4_by_label_N = {}
    f4_by_key = {}
    for idx_4, (r, exp_c) in enumerate(zip(f4_recs, EXPECTED_31_FULL_4N2_CASES)):
        exp_lbl, exp_N, exp_sz, exp_sec, exp_nn, exp_n0, exp_ker, exp_neg_qs = exp_c
        _check(
            r["family_label"] == exp_lbl
            and r["N"] == exp_N
            and tuple(r["sheet_sizes"]) == exp_sz
            and r["sector_key"] == exp_sec
            and r["dim_4N2"] == 4 * exp_N * exp_N
            and sum(r["hessian_4N2_inertia"]) == 4 * exp_N * exp_N
            and r["hessian_4N2_inertia"][0] == exp_nn
            and r["hessian_4N2_inertia"][1] == exp_n0
            and r["symmetry_orbit_rank"] == exp_n0
            and r["observables"]["ker_DK"] == exp_ker
            and r["palais_grad_4N2_inf_norm"] < 1e-11
            and _is_strict_true(r["full_4N2_tested"])
            and _is_strict_true(r["o2_stationary_verified"])
            and r["o2_subspace_classification"] == "O2_quotient_local_min",
            f"Full-4N^2 case #{idx_4} identity/nullity/Palais check failed: got {(r['family_label'], r['N'], r['hessian_4N2_inertia'])}",
        )
        neg_q_dict = r["negative_charge_sector_min_eigs"]
        if exp_nn == 0:
            _check(
                r["stability_scope"] == "full_4N2_and_O2_subspace_verified_quotient_local_min"
                and abs(r["min_4N2_eig"]) <= 1e-5
                and r["min_positive_4N2_eig"] >= 0.07570
                and r["min_4N2_eig"] < r["min_positive_4N2_eig"]
                and isinstance(neg_q_dict, dict)
                and len(neg_q_dict) == 0,
                f"4N^2 quotient local-min eig/sector check failed on {exp_lbl} N={exp_N}",
            )
        else:
            _check(
                r["stability_scope"] == "O2_subspace_min_full_4N2_transverse_saddle_verified"
                and r["min_4N2_eig"] < -1e-2
                and r["min_positive_4N2_eig"] >= 0.07570
                and isinstance(neg_q_dict, dict)
                and tuple(sorted(neg_q_dict.keys())) == tuple(sorted(exp_neg_qs))
                and all(v < -1e-3 for v in neg_q_dict.values())
                and abs(min(neg_q_dict.values()) - r["min_4N2_eig"]) < 1e-12,
                f"4N^2 transverse saddle sector/eig check failed on {exp_lbl} N={exp_N}: {neg_q_dict}",
            )
        if r["unbuckled_round_s2_subblocks_verified"]:
            _check(r["max_sheet_R2_spread"] < 1e-11, f"4N^2 round-S^2 R2_spread failed on {exp_lbl} N={exp_N}")
        if r["delta_E_minus_ker4"] is not None:
            _check(abs(r["delta_E_minus_ker4"] - (r["S_pure"] - r["S_pure_irreducible_ker4"])) < 1e-12,
                   f"4N^2 delta_E recomputation failed on {exp_lbl} N={exp_N}")
        f4_by_label_N[(exp_lbl, exp_N)] = r
        f4_by_key[(exp_N, exp_sz, exp_sec)] = r

    def _audit_negative_eigs(neg_list, n_neg_exp, label_ctx):
        _check(
            isinstance(neg_list, list)
            and len(neg_list) == n_neg_exp
            and all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(float(v))
                and float(v) < -1e-5
                for v in neg_list
            )
            and all(
                float(neg_list[i]) <= float(neg_list[i + 1]) + 1e-12
                for i in range(max(0, len(neg_list) - 1))
            ),
            f"Negative-eigenvalue list count/sign/finiteness/order failed on {label_ctx}: exp_n={n_neg_exp}, got={neg_list}",
        )

    def _audit_provenance(rec, N_exp, sz_exp, grad_val, o2_in_val, d2_val=D2_BASE, sec_k_exp=None):
        exp_p = make_stability_provenance(N_exp, sz_exp, grad_val, o2_in_val, d2=d2_val, sector_key=sec_k_exp)
        _check(
            rec.get("sector_key") == exp_p["sector_key"]
            and rec.get("stability_scope") == exp_p["stability_scope"]
            and _is_strict_bool(rec.get("full_4N2_tested"))
            and rec["full_4N2_tested"] == exp_p["full_4N2_tested"]
            and _is_strict_bool(rec.get("o2_stationary_verified"))
            and _is_strict_true(rec["o2_stationary_verified"])
            and rec["o2_stationary_verified"] == exp_p["o2_stationary_verified"]
            and rec.get("o2_subspace_classification") == exp_p["o2_subspace_classification"],
            f"Provenance registry audit failed at N={N_exp}, sz={sz_exp}, d2={d2_val}: got {rec.get('stability_scope')}",
        )
        if exp_p["full_4N2_tested"]:
            k_4n2 = (int(N_exp), tuple(int(s) for s in sz_exp), exp_p["sector_key"])
            _check(
                k_4n2 in f4_by_key and abs(float(rec["S_pure"]) - float(f4_by_key[k_4n2]["S_pure"])) < 1e-10,
                f"Full-4N^2 claimed record S_pure mismatch vs certification registry on {k_4n2}: "
                f"{rec.get('S_pure')} vs {f4_by_key.get(k_4n2, {}).get('S_pure')}",
            )
            if "ds_peak_inc" in rec and "Xi_breath" in rec:
                ref_obs = f4_by_key[k_4n2]["observables"]
                _check(
                    abs(float(rec["ds_peak_inc"]) - float(ref_obs["ds_peak_inc"])) < 1e-12
                    and abs(float(rec["Xi_breath"]) - float(ref_obs["Xi_breath"])) < 1e-12,
                    f"Full-4N^2 claimed record observable mismatch vs certification registry on {k_4n2}",
                )

    _check([(ur["N"], tuple(ur["split"])) for ur in uneq_recs] == [(11, (5, 6)), (12, (5, 7)), (14, (6, 8)), (16, (7, 9))],
           "Unequal O(2) split grid mismatch")
    for ur in uneq_recs:
        _audit_provenance(ur, ur["N"], ur["split"], ur["grad_o2_inf"], ur["o2_inertia"], sec_k_exp="parallel")
        _check(
            ur["sheet_sizes"] == ur["split"]
            and sum(ur["split"]) == ur["N"]
            and ur["grad_o2_inf"] < 1e-11
            and ur["o2_inertia"] == [0, 3, 3 * ur["N"] - 4]
            and abs(ur["delta_E_minus_ker4"] - (ur["S_pure"] - ur["S_pure_ker4"])) < 1e-12,
            f"Unequal O(2) split recomputation failed at N={ur['N']}",
        )

    rec_5plus7 = f4_by_label_N[("unequal_parallel_5+7", 12)]
    _check(
        s23_rec["N"] == 12
        and s23_rec["sheet_sizes"] == [7, 5]
        and s23_rec["stability_scope"] == "full_4N2_and_O2_subspace_verified_quotient_local_min"
        and _is_strict_true(s23_rec["full_4N2_tested"])
        and _is_strict_true(s23_rec["o2_stationary_verified"])
        and s23_rec["hessian_4N2_inertia"] == [0, 149, 427]
        and s23_rec["symmetry_orbit_rank"] == 149
        and s23_rec["loewner_vs_fd4_6col_max_diff"] < 1e-8
        and s23_rec["charge_sector_vs_dense_all_576_eigs_max_diff"] < 1e-11
        and abs(s23_rec["abs_action_diff_vs_o2_5plus7"] - abs(s23_rec["S_pure"] - rec_5plus7["S_pure"])) < 1e-13
        and s23_rec["abs_action_diff_vs_o2_5plus7"] < 1e-11
        and s23_rec["abs_delta_com_diff_vs_o2_5plus7"] < 1e-10,
        "Seed 23 spectral/invariant agreement or FD4 recomputation failed",
    )

    # Recompute all Section 2 coexistence delta_E margins & threshold inequalities directly
    _check(
        coex["N_coex_1_to_2_integer"] == 12
        and coex["N_coex_2_to_3_dome_integer"] == 22
        and abs(coex["N10_delta_E_2_minus_1"] - (coex["N10_S_5plus5_parallel"] - coex["N10_S_ker4"])) < 1e-12
        and abs(coex["N11_delta_E_2_minus_1"] - (coex["N11_S_5plus6_parallel"] - coex["N11_S_ker4"])) < 1e-12
        and abs(coex["N12_delta_E_2_minus_1"] - (coex["N12_S_6plus6_parallel"] - coex["N12_S_ker4"])) < 1e-12
        and abs(coex["N21_delta_E_3dome_minus_2sheet"] - (coex["N21_S_3sheet_5plus11plus5"] - coex["N21_S_2sheet_10plus11"])) < 1e-12
        and abs(coex["N22_delta_E_3dome_minus_best_2sheet"] - (coex["N22_S_3sheet_5plus12plus5"] - coex["N22_S_2sheet_10plus12"])) < 1e-12
        and coex["N10_delta_E_2_minus_1"] > 0.0
        and coex["N11_delta_E_2_minus_1"] > 0.0
        and coex["N12_delta_E_2_minus_1"] < 0.0
        and coex["N21_delta_E_3dome_minus_2sheet"] > 0.0
        and coex["N22_delta_E_3dome_minus_best_2sheet"] < 0.0
        and coex["N22_S_3sheet_5plus12plus5"] < coex["N22_S_2sheet_10plus12"] < coex["N22_S_2sheet_11plus11_equal"],
        "Coexistence delta_E recomputation or sign check failed",
    )

    _check(
        [(w["family_label"], w["N"]) for w in q2_wits]
        == [("irreducible_ker4_q2_saddle", 18), ("parallel_buckled_10+10_q2_saddle", 20)],
        f"q=2 buckling witness identities mismatch: {[(w['family_label'], w['N']) for w in q2_wits]}",
    )
    for w in q2_wits:
        ref_4n2 = f4_by_label_N[(w["family_label"], w["N"])]
        _check(
            abs(w["S_pure_stationary"] - ref_4n2["S_pure"]) < 1e-13
            and abs(w["q2_eigenvalue_analytic"] - ref_4n2["negative_charge_sector_min_eigs"]["q=2"]) < 1e-13
            and abs(w["abs_diff_analytic_vs_fd4"] - abs(w["q2_directional_fd4_4N2"] - w["q2_eigenvalue_analytic"])) < 1e-14
            and w["abs_diff_analytic_vs_fd4"] < 1e-8
            and w["q2_eigenvalue_analytic"] < -0.05
            and w["delta_S_at_eps_0p05_along_q2"] < -1e-5
            and w["omitted_transverse_q0_only_n_neg"] == 0,
            f"q=2 buckling FD4 witness cross-table check failed on {w['family_label']} N={w['N']}",
        )

    _check(
        [(br["N"], br["sector"]) for br in buck_recs]
        == [
            (n_b, sec_b)
            for n_b in (10, 12, 14, 16, 18, 20)
            for sec_b in ("parallel_brane_brane", "opposite_brane_antibrane")
        ],
        "Stack buckling (N, sector) grid mismatch",
    )
    for br in buck_recs:
        sec_kb = "parallel" if br["sector"] == "parallel_brane_brane" else "opposite"
        _audit_provenance(br, br["N"], br["sheet_sizes"], br["grad_o2_inf"], br["o2_inertia"], sec_k_exp=sec_kb)
        _check(
            br["sheet_sizes"] == [br["N"] // 2, br["N"] // 2]
            and br["o2_inertia"] == [0, 3, 3 * br["N"] - 4]
            and br["isolated_S2_L2_curvature"] < -1.0
            and 0.54 < br["delta_com_norm_axis4"] < 0.61
            and ((br["max_sheet_R2_spread"] < 1e-12) if br["N"] <= 18 else (br["max_sheet_R2_spread"] > 0.10)),
            f"Stack buckling record check failed at N={br['N']}, {br['sector']}",
        )

    _check([r["N"] for r in k4_recs] == [7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 23, 24, 28, 30, 32, 33, 34, 35, 36, 40, 42, 44, 46],
           "ker=4 N grid mismatch")
    _check([r["N"] for r in eq_casc] == [7, 8, 9, 10, 11, 12, 14, 16, 18, 20, 22, 24, 28, 32, 40, 48, 56, 64, 72, 76, 78, 80, 88, 96, 104, 112],
           "Equal-split cascade N grid mismatch")
    _check([r["N"] for r in dome_casc] == [19, 20, 21, 22, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112],
           "Dome cascade N grid mismatch")

    def _audit_branch_rec(b, N_exp, sec_k_exp=None):
        _check(
            b["N"] == N_exp
            and sum(b["sheet_sizes"]) == N_exp
            and len(b["sheet_sizes"]) == b["m_sheets"]
            and b["ker_DK"] == 4 * b["m_sheets"]
            and b["grad_o2_inf"] < 1e-11
            and b.get("o2_inertia") is not None
            and sum(b["o2_inertia"]) == 3 * N_exp - 1
            and b["o2_inertia"][1] == 3
            and b["min_positive_eig"] > 1e-4
            and abs(b["S_over_N2"] - b["S_pure"] / float(N_exp * N_exp)) < 1e-12
            and abs(b["X_max_over_4alpha"] - b["X_max_alpha_D2"] / (4.0 * ALPHA_BASE)) < 1e-12
            and abs(b["R2_vs_Xmax_over_4alpha_rel_err"] - abs(b["R2_mean"] - b["X_max_over_4alpha"]) / b["R2_mean"]) < 1e-13
            and 0.0 < b["Xi_breath"] < b["Xi_CS"] < 1.0
            and b["ds_search_log_tau_window"] == [-4.0, 8.0]
            and _is_strict_true(b["ds_inc_peak_strictly_interior"])
            and _is_strict_true(b["ds_var_noz_peak_strictly_interior"])
            and 1.5 < b["ds_peak_inc"] < 3.6
            and 2.0 < b["ds_peak_var_noz"] < 4.0
            and b["ds_peak_inc"] > max(b["ds_inc_window_endpoints"]) + 1e-3
            and b["ds_peak_var_noz"] > max(b["ds_var_noz_window_endpoints"]) + 1e-3,
            f"Serialized branch formula/spectral-dimension audit failed at N={N_exp}, m={b.get('m_sheets')}",
        )
        _audit_provenance(b, N_exp, b["sheet_sizes"], b["grad_o2_inf"], b["o2_inertia"], sec_k_exp=sec_k_exp)

    k4_by_N_v = {}
    for r in k4_recs:
        _audit_branch_rec(r, r["N"], sec_k_exp="single")
        exp_neg = 0 if r["N"] <= 22 else (1 if r["N"] <= 32 else (2 if r["N"] <= 40 else 3))
        _audit_negative_eigs(r.get("negative_eigenvalues"), exp_neg, f"ker4 N={r['N']}")
        _check(
            r["partition_family"] == "equal_split"
            and r["min_abs_u"] > 0.10
            and r["o2_inertia"][0] == exp_neg
            and ((r["min_z2_even_subspace_eig"] > 0.10) if r["N"] <= 32 else (r["min_z2_even_subspace_eig"] < -0.10))
            and (exp_neg == 0 or r["min_z2_even_subspace_eig"] >= min(r["negative_eigenvalues"]) - 1e-10),
            f"ker=4 spinodal / Z_2-even subspace eigenvalue audit failed at N={r['N']}: {r['min_z2_even_subspace_eig']}",
        )
        k4_by_N_v[r["N"]] = r

    # S-fold multistability & continuation summary N = 32..34
    sf_l32 = sfold["N32_lower_branch_n_neg_1"]
    sf_u32 = sfold["N32_upper_branch_n_neg_2"]
    sf_k33 = sfold["N33_unpinched_ker4_branch_n_neg_2"]
    sf_t33 = sfold["N33_upward_continuation_local_trf_merit_trap"]
    sf_r33 = sfold["N33_z2_even_continuation_relaxation_3sheet_12_9_12"]
    sf_e33 = sfold["N33_true_equal_split_3sheet_11_11_11"]
    sf_k34 = sfold["N34_unpinched_ker4_branch_n_neg_2"]
    for sf_rec, sf_N, sf_sz, sf_sec in (
        (sf_l32, 32, [32], "single"),
        (sf_u32, 32, [32], "single"),
        (sf_k33, 33, [33], "single"),
        (sf_r33, 33, [12, 9, 12], "parallel"),
        (sf_e33, 33, [11, 11, 11], "parallel"),
        (sf_k34, 34, [34], "single"),
    ):
        _check(
            sf_rec["N"] == sf_N and sf_rec["sheet_sizes"] == sf_sz and sf_rec["grad_o2_inf"] < 1e-11,
            f"S-fold record N/sheet_sizes/stationarity mismatch: exp {(sf_N, sf_sz)}, got {(sf_rec.get('N'), sf_rec.get('sheet_sizes'))}",
        )
        _audit_provenance(sf_rec, sf_N, sf_sz, sf_rec["grad_o2_inf"], sf_rec["o2_inertia"], sec_k_exp=sf_sec)
    _audit_negative_eigs(sf_l32.get("negative_eigenvalues"), 1, "sfold N32_lower")
    _audit_negative_eigs(sf_u32.get("negative_eigenvalues"), 2, "sfold N32_upper")
    _audit_negative_eigs(sf_k33.get("negative_eigenvalues"), 2, "sfold N33_ker4")
    _audit_negative_eigs(sf_k34.get("negative_eigenvalues"), 2, "sfold N34_ker4")
    for sf_dup, k4_ref in ((sf_l32, k4_by_N_v[32]), (sf_k33, k4_by_N_v[33]), (sf_k34, k4_by_N_v[34])):
        _check(
            abs(sf_dup["S_pure"] - k4_ref["S_pure"]) < 1e-14
            and sf_dup["o2_inertia"] == k4_ref["o2_inertia"]
            and abs(sf_dup["min_z2_even_subspace_eig"] - k4_ref["min_z2_even_subspace_eig"]) < 1e-14
            and sf_dup["negative_eigenvalues"] == k4_ref["negative_eigenvalues"],
            f"S-fold duplicate instability record mismatch vs ker4 table at N={k4_ref['N']}",
        )
    _check(
        sf_l32["o2_inertia"] == [1, 3, 91]
        and sf_u32["o2_inertia"] == [2, 3, 90]
        and sf_u32["min_z2_even_subspace_eig"] < -1.0
        and sf_u32["min_z2_even_subspace_eig"] >= min(sf_u32["negative_eigenvalues"]) - 1e-10
        and sf_l32["S_pure"] < sf_u32["S_pure"]
        and sf_k33["o2_inertia"] == [2, 3, 93]
        and sf_k33["min_abs_u"] > 0.20
        and sf_t33["stability_scope"] == "O2_subspace_3Nm1_only_full_4N2_untested"
        and not sf_t33["full_4N2_tested"]
        and not sf_t33["o2_stationary_verified"]
        and 0.04 < sf_t33["grad_Qeven_l2_norm"] < 0.06
        and sf_t33["merit_stationarity_Hy_gy_l2"] < 1e-6
        and sf_r33["sheet_sizes"] == [12, 9, 12]
        and sf_r33["ker_DK"] == 12
        and sf_r33["o2_inertia"] == [0, 3, 95]
        and sf_e33["sheet_sizes"] == [11, 11, 11]
        and sf_e33["ker_DK"] == 12
        and sf_e33["o2_inertia"] == [0, 3, 95]
        and sf_e33["S_pure"] < sf_r33["S_pure"] - 0.10
        and sf_k34["o2_inertia"] == [2, 3, 96],
        "S-fold N=32..34 multistability audit failed",
    )

    # Asymmetric / opposite-chirality P24 2-sheet spinodal suppression trajectory N = 24 -> 40 -> 64 -> 80
    _check(
        [(r["N"], tuple(r["sheet_sizes"])) for r in asym2_recs] == [(24, (12, 12)), (40, (20, 20)), (64, (32, 32)), (80, (40, 40))],
        f"Asymmetric 2-sheet trajectory (N, sheet_sizes) grid mismatch: {[(r.get('N'), r.get('sheet_sizes')) for r in asym2_recs]}",
    )
    for ar in asym2_recs:
        _audit_provenance(ar, ar["N"], ar["sheet_sizes"], ar["grad_o2_inf"], ar["o2_inertia"], sec_k_exp="opposite")
        _check(
            len(ar["sheet_sizes"]) == 2
            and sum(ar["sheet_sizes"]) == ar["N"]
            and ar["grad_o2_inf"] < 1e-11
            and ar["o2_inertia"] == [0, 3, 3 * ar["N"] - 4]
            and ar["min_positive_eig"] > 1e-3,
            f"Asymmetric 2-sheet record failed audit at N={ar['N']}",
        )

    eq_by_N_m = {}
    _check(len(eq_traj) == len(eq_casc), "Equal-split trajectory length mismatch")
    for idx_e, row in enumerate(eq_casc):
        bs = row["branches_sorted_by_energy"]
        min_bs = [b for b in bs if b["o2_inertia"][0] == 0]
        tr_e = eq_traj[idx_e]
        exp_eq_ms = sorted(([1] if row["N"] in k4_by_N_v else []) + list(CANONICAL_EQUAL_SPLIT_M_SCHEDULE.get(row["N"], ())))
        _check(
            len(bs) == len(exp_eq_ms)
            and sorted(b["m_sheets"] for b in bs) == exp_eq_ms
            and len(min_bs) >= 1
            and all(bs[i]["S_pure"] <= bs[i + 1]["S_pure"] + 1e-12 for i in range(len(bs) - 1))
            and row["tested_m_sheets"] == exp_eq_ms
            and row["jointly_tests_m2_and_m3"] == bool(2 in exp_eq_ms and 3 in exp_eq_ms)
            and row["lowest_tested_equal_split_S_pure"] == bs[0]["S_pure"]
            and row["lowest_tested_equal_split_m_sheets"] == bs[0]["m_sheets"]
            and row["lowest_tested_equal_split_ker_DK"] == bs[0]["ker_DK"]
            and row["lowest_tested_O2_minimal_equal_split_m_sheets"] == min_bs[0]["m_sheets"]
            and row["lowest_tested_O2_minimal_equal_split_S_pure"] == min_bs[0]["S_pure"]
            and bs[0]["o2_inertia"] == [0, 3, 3 * row["N"] - 4]
            and tr_e["N"] == row["N"]
            and tr_e["m_sheets"] == bs[0]["m_sheets"]
            and tr_e["sheet_sizes"] == bs[0]["sheet_sizes"]
            and tr_e["o2_inertia"] == bs[0]["o2_inertia"]
            and tr_e["stability_scope"] == bs[0]["stability_scope"]
            and tr_e["full_4N2_tested"] == bs[0]["full_4N2_tested"]
            and abs(tr_e["S_pure"] - bs[0]["S_pure"]) < 1e-14
            and abs(tr_e["ds_peak_inc"] - bs[0]["ds_peak_inc"]) < 1e-14
            and abs(tr_e["ds_peak_var_noz"] - bs[0]["ds_peak_var_noz"]) < 1e-14
            and abs(tr_e["Xi_breath"] - bs[0]["Xi_breath"]) < 1e-15,
            f"Equal-split winner/trajectory/canonical-m-set recomputation failed at N={row['N']}",
        )
        eq_by_N_m[row["N"]] = {b["m_sheets"]: b for b in bs}
        for b in bs:
            _check(
                b["partition_family"] == "equal_split"
                and b["sheet_sizes"] == balanced_partition(row["N"], b["m_sheets"]),
                f"Equal-split partition/family mismatch in payload at N={row['N']}, m={b['m_sheets']}",
            )
            exp_nn_b = (
                (0 if row["N"] <= 22 else (1 if row["N"] <= 32 else (2 if row["N"] <= 40 else 3)))
                if b["m_sheets"] == 1
                else (1 if (b["m_sheets"] == 2 and row["N"] in (96, 104)) else 0)
            )
            _check(b["o2_inertia"][0] == exp_nn_b,
                   f"Equal-split branch inertia mismatch at N={row['N']}, m={b['m_sheets']}: {b['o2_inertia']}")
            _audit_negative_eigs(b.get("negative_eigenvalues"), exp_nn_b, f"eq_casc N={row['N']} m={b['m_sheets']}")
            if b["m_sheets"] == 2 and row["N"] == 96:
                _check(-0.50 < b["negative_eigenvalues"][0] < -0.20,
                       f"Unexpected N=96 m=2 saddle eigenvalue: {b['negative_eigenvalues']}")
            if b["m_sheets"] == 2 and row["N"] == 104:
                _check(-0.50 < b["negative_eigenvalues"][0] < -0.25,
                       f"Unexpected N=104 m=2 saddle eigenvalue: {b['negative_eigenvalues']}")
            if b["m_sheets"] == 1:
                k4_r = k4_by_N_v[row["N"]]
                _check(
                    abs(b["S_pure"] - k4_r["S_pure"]) < 1e-14
                    and b["o2_inertia"] == k4_r["o2_inertia"]
                    and b["negative_eigenvalues"] == k4_r["negative_eigenvalues"]
                    and abs(b["min_positive_eig"] - k4_r["min_positive_eig"]) < 1e-14
                    and abs(b["ds_peak_inc"] - k4_r["ds_peak_inc"]) < 1e-14
                    and abs(b["Xi_breath"] - k4_r["Xi_breath"]) < 1e-15,
                    f"Equal-split m=1 duplicate record mismatch vs ker4 table at N={row['N']}",
                )
            _audit_branch_rec(b, row["N"], sec_k_exp=("single" if b["m_sheets"] == 1 else "parallel"))

    _check(
        [row["N"] for row in eq_casc if row["jointly_tests_m2_and_m3"]]
        == [12, 18, 24, 28, 32, 40, 48, 56, 64, 72, 76, 78, 80, 88, 96, 104]
        and eq_by_N_m[76][2]["S_pure"] < eq_by_N_m[76][3]["S_pure"]
        and all(eq_by_N_m[n][3]["S_pure"] < eq_by_N_m[n][2]["S_pure"] for n in (78, 80, 88, 96, 104))
        and eq_by_N_m[96][3]["S_pure"] < eq_by_N_m[96][2]["S_pure"] < eq_by_N_m[96][4]["S_pure"]
        and eq_by_N_m[104][3]["S_pure"] < eq_by_N_m[104][4]["S_pure"] < eq_by_N_m[104][2]["S_pure"],
        "Equal-split m=2/3/4 crossover inequalities failed in payload audit",
    )

    _check([r["N"] for r in dome_traj] == [7, 8, 9, 10, 11, 12, 14, 16, 18] + [r["N"] for r in dome_casc],
           "Dome trajectory N grid mismatch")
    dome_traj_by_N = {r["N"]: r for r in dome_traj}
    for N_lo in (7, 8, 9, 10, 11, 12, 14, 16, 18):
        tr_lo = dome_traj_by_N[N_lo]
        ref_lo = eq_by_N_m[N_lo][2 if N_lo >= 12 else 1]
        _check(
            tr_lo["m_sheets"] == ref_lo["m_sheets"]
            and tr_lo["sheet_sizes"] == ref_lo["sheet_sizes"]
            and tr_lo["o2_inertia"] == ref_lo["o2_inertia"]
            and tr_lo["stability_scope"] == ref_lo["stability_scope"]
            and tr_lo["full_4N2_tested"] == ref_lo["full_4N2_tested"]
            and abs(tr_lo["S_pure"] - ref_lo["S_pure"]) < 1e-14
            and abs(tr_lo["ds_peak_inc"] - ref_lo["ds_peak_inc"]) < 1e-14
            and abs(tr_lo["ds_peak_var_noz"] - ref_lo["ds_peak_var_noz"]) < 1e-14,
            f"Low-N dome trajectory cross-reference failed at N={N_lo}",
        )

    dome_by_N_v = {}
    for row in dome_casc:
        bs = row["tested_partitions_sorted_by_energy"]
        tr_d = dome_traj_by_N[row["N"]]
        exp_dome_fam_by_part = {pt: "tapered_dome_or_asymmetric" for pt in CANONICAL_DOME_DICT[row["N"]]}
        for m_eq_c in CANONICAL_EQUAL_SPLIT_M_SCHEDULE.get(row["N"], ()):
            if m_eq_c >= 2 and not (m_eq_c == 2 and row["N"] in (96, 104)):
                pt_eq = tuple(balanced_partition(row["N"], m_eq_c))
                if pt_eq not in exp_dome_fam_by_part:
                    exp_dome_fam_by_part[pt_eq] = "equal_split"
        obs_parts = [tuple(b["sheet_sizes"]) for b in bs]
        _check(
            len(obs_parts) == len(set(obs_parts)) and set(obs_parts) == set(exp_dome_fam_by_part.keys()),
            f"Dome canonical partition set or uniqueness violated at N={row['N']}: got {obs_parts}, exp {sorted(exp_dome_fam_by_part)}",
        )
        _check(
            len(bs) >= 1
            and all(bs[i]["S_pure"] <= bs[i + 1]["S_pure"] + 1e-12 for i in range(len(bs) - 1))
            and row["lowest_tested_O2_dome_S_pure"] == bs[0]["S_pure"]
            and row["lowest_tested_O2_dome_m_sheets"] == bs[0]["m_sheets"]
            and row["lowest_tested_O2_dome_sheet_sizes"] == bs[0]["sheet_sizes"]
            and row["lowest_tested_O2_dome_ker_DK"] == bs[0]["ker_DK"]
            and tr_d["m_sheets"] == bs[0]["m_sheets"]
            and tr_d["sheet_sizes"] == bs[0]["sheet_sizes"]
            and tr_d["o2_inertia"] == bs[0]["o2_inertia"]
            and tr_d["stability_scope"] == bs[0]["stability_scope"]
            and tr_d["full_4N2_tested"] == bs[0]["full_4N2_tested"]
            and abs(tr_d["S_pure"] - bs[0]["S_pure"]) < 1e-14
            and abs(tr_d["ds_peak_inc"] - bs[0]["ds_peak_inc"]) < 1e-14
            and abs(tr_d["ds_peak_var_noz"] - bs[0]["ds_peak_var_noz"]) < 1e-14
            and abs(tr_d["Xi_breath"] - bs[0]["Xi_breath"]) < 1e-15,
            f"Dome winner/trajectory recomputation failed at N={row['N']}",
        )
        dome_by_N_v[row["N"]] = bs
        for b in bs:
            pt_b = tuple(b["sheet_sizes"])
            _check(
                b["partition_family"] == exp_dome_fam_by_part[pt_b],
                f"Dome partition_family mismatch at N={row['N']}, part={pt_b}: {b['partition_family']} != {exp_dome_fam_by_part[pt_b]}",
            )
            _audit_branch_rec(b, row["N"], sec_k_exp="parallel")
            _check(b["o2_inertia"] == [0, 3, 3 * row["N"] - 4],
                   f"Dome candidate must be an O(2) quotient local minimum at N={row['N']}, {b['sheet_sizes']}: got {b['o2_inertia']}")
            _audit_negative_eigs(b.get("negative_eigenvalues"), 0, f"dome_casc N={row['N']} part={pt_b}")
            if b["partition_family"] == "equal_split":
                eq_ref_b = eq_by_N_m[row["N"]][b["m_sheets"]]
                _check(
                    abs(b["S_pure"] - eq_ref_b["S_pure"]) < 1e-14
                    and b["o2_inertia"] == eq_ref_b["o2_inertia"]
                    and abs(b["min_positive_eig"] - eq_ref_b["min_positive_eig"]) < 1e-14
                    and abs(b["ds_peak_inc"] - eq_ref_b["ds_peak_inc"]) < 1e-14
                    and abs(b["Xi_breath"] - eq_ref_b["Xi_breath"]) < 1e-15
                    and b["stability_scope"] == eq_ref_b["stability_scope"]
                    and b["full_4N2_tested"] == eq_ref_b["full_4N2_tested"],
                    f"Dome equal-split competitor mismatch vs equal-split table at N={row['N']}, part={pt_b}",
                )
            if b["partition_family"] == "tapered_dome_or_asymmetric" and b["m_sheets"] == 4 and b["sheet_sizes"] == b["sheet_sizes"][::-1] and row["N"] >= 48:
                _check(
                    (b["z2_link_reflection_asymmetry"] < 1e-10) if row["N"] <= 80 else (b["z2_link_reflection_asymmetry"] > 0.10),
                    f"4-sheet dome Z_2 link-reflection asymmetry diagnostic failed at N={row['N']}: {b['z2_link_reflection_asymmetry']}",
                )
            if b.get("delta_E_vs_equal_split_same_m") is not None and row["N"] in eq_by_N_m and b["m_sheets"] in eq_by_N_m[row["N"]]:
                _check(
                    abs(b["delta_E_vs_equal_split_same_m"] - (b["S_pure"] - eq_by_N_m[row["N"]][b["m_sheets"]]["S_pure"])) < 1e-11,
                    f"Dome delta_E_vs_equal_split_same_m recomputation failed at N={row['N']}, {b['sheet_sizes']}",
                )

    S24_best_dome = dome_by_N_v[24][0]["S_pure"]
    _check([nr["sheet_sizes"] for nr in nb24_recs] == [[5, 14, 5], [7, 10, 7], [8, 8, 8]],
           "N=24 neighbor partition list mismatch")
    for nr in nb24_recs:
        _audit_provenance(nr, 24, nr["sheet_sizes"], nr["grad_o2_inf"], nr["o2_inertia"], sec_k_exp="parallel")
        _check(
            nr["o2_inertia"] == [0, 3, 68]
            and abs(nr["excess_over_6_12_6"] - (nr["S_pure"] - S24_best_dome)) < 1e-12
            and nr["excess_over_6_12_6"] > 1e-2,
            "N=24 neighbor partition optimality recomputation failed",
        )

    # Cross-table audit of ALL Section 4 headline asymptotic & spectral-dimension summaries against Section 3!
    dome80_win = dome_by_N_v[80][0]
    dome112_m5 = next(b for b in dome_by_N_v[112] if b["sheet_sizes"] == [12, 28, 32, 28, 12])
    dome112_m6 = next(b for b in dome_by_N_v[112] if b["sheet_sizes"] == [8, 21, 27, 27, 21, 8])
    _check(
        abs(asym_sc["N80_m2_R2_mean"] - eq_by_N_m[80][2]["R2_mean"]) < 1e-15
        and abs(asym_sc["N80_m2_X_max_over_4alpha"] - eq_by_N_m[80][2]["X_max_over_4alpha"]) < 1e-15
        and abs(
            asym_sc["N80_m2_R2_vs_Xmax4_rel_err"]
            - abs(asym_sc["N80_m2_R2_mean"] - asym_sc["N80_m2_X_max_over_4alpha"]) / asym_sc["N80_m2_R2_mean"]
        ) < 1e-14
        and asym_sc["N80_m2_R2_vs_Xmax4_rel_err"] < 0.0015
        and abs(
            asym_sc["N80_abs_diff_Xi_breath_equal_m2_vs_m3"]
            - abs(eq_by_N_m[80][2]["Xi_breath"] - eq_by_N_m[80][3]["Xi_breath"])
        ) < 1e-15
        and abs(asym_sc["N80_dome_m4_13_27_27_13_Xi_breath"] - dome80_win["Xi_breath"]) < 1e-15
        and abs(asym_sc["N112_dome_m5_12_28_32_28_12_ds_peak_inc"] - dome112_m5["ds_peak_inc"]) < 1e-15
        and abs(asym_sc["N112_dome_m5_12_28_32_28_12_ds_peak_var_noz"] - dome112_m5["ds_peak_var_noz"]) < 1e-15
        and abs(asym_sc["N112_dome_m6_8_21_27_27_21_8_ds_peak_inc"] - dome112_m6["ds_peak_inc"]) < 1e-15
        and abs(asym_sc["N112_dome_m6_8_21_27_27_21_8_ds_peak_var_noz"] - dome112_m6["ds_peak_var_noz"]) < 1e-15
        and asym_sc["lowest_dome_trajectory_N112_summary"] == dome_traj[-1],
        "Section 4 headline N=80 / N=112 cross-table equivalence failed",
    )

    for xrow in asym_sc["branch_and_dome_Xi_comparisons"]:
        n_x = xrow["N"]
        exp_xis = {f"eq_m={mk}": eq_by_N_m[n_x][mk]["Xi_breath"] for mk in sorted(eq_by_N_m[n_x].keys())}
        if n_x in dome_by_N_v:
            for dr in dome_by_N_v[n_x]:
                if dr["partition_family"] == "tapered_dome_or_asymmetric":
                    exp_xis[f"dome_m={dr['m_sheets']}_{'x'.join(str(s) for s in dr['sheet_sizes'])}"] = dr["Xi_breath"]
        xvals = list(xrow["Xi_breath_by_branch_and_dome"].values())
        w0 = xrow["lambert_W0_alpha_cF_N"]
        _check(
            xrow["Xi_breath_by_branch_and_dome"] == exp_xis
            and abs(xrow["max_all_tested_Xi_breath_spread"] - (max(xvals) - min(xvals))) < 1e-15
            and abs(w0 * math.exp(w0) - ALPHA_BASE * CF_BASE * n_x) < 1e-12,
            f"Xi branch dictionary / spread / Lambert-W0 recomputation failed at N={n_x}",
        )
    xrow80 = next(x for x in asym_sc["branch_and_dome_Xi_comparisons"] if x["N"] == 80)
    _check(
        abs(asym_sc["N80_max_Xi_breath_spread_including_domes_m2_to_m5"] - xrow80["max_all_tested_Xi_breath_spread"]) < 1e-15
        and asym_sc["N80_abs_diff_Xi_breath_equal_m2_vs_m3"] < 2.0e-4
        and asym_sc["N80_max_Xi_breath_spread_including_domes_m2_to_m5"] < 5.0e-4,
        "N=80 max Xi spread recomputation failed",
    )

    _check(
        [r["d2"] for r in d2_recs] == [0.02, 0.01, 0.005, 0.002, 0.001]
        and [r["N_spinodal_1sheet_o2"] for r in d2_recs] == [23, 23, 23, 23, 24]
        and [r["N_coex_1_to_2_all_integers"] for r in d2_recs] == [9, 10, 12, 14, 18]
        and [r["N_coex_1_to_2_even_equal_split"] for r in d2_recs] == [10, 10, 12, 14, 18],
        "d2 grid or threshold sequence mismatch",
    )
    for dr2 in d2_recs:
        c_map = {int(k): v for k, v in dr2["delta_E_2_minus_1_by_N"].items()}
        s_map = {int(k): v for k, v in dr2["min_nonsymmetry_o2_eig_by_N"].items()}
        nc_all = dr2["N_coex_1_to_2_all_integers"]
        nc_ev = dr2["N_coex_1_to_2_even_equal_split"]
        ns_1 = dr2["N_spinodal_1sheet_o2"]
        _check(
            dr2["coexistence_scan_N_grid"] == list(range(7, 21))
            and dr2["spinodal_scan_N_grid"] == list(range(20, 26))
            and sorted(c_map.keys()) == list(range(7, 21))
            and sorted(s_map.keys()) == list(range(20, 26))
            and all(c_map[n] > 1e-5 for n in range(7, nc_all))
            and c_map[nc_all] < -1e-5
            and all(c_map[n] > 1e-5 for n in range(8, nc_ev, 2))
            and all(c_map[n] < -1e-5 for n in range(nc_ev, 21, 2))
            and abs(dr2["delta_E_at_N_coex_minus_1"] - c_map[nc_all - 1]) < 1e-14
            and abs(dr2["delta_E_at_N_coex"] - c_map[nc_all]) < 1e-14
            and all(s_map[n] > 0.0 for n in range(20, ns_1))
            and all(s_map[n] < 0.0 for n in range(ns_1, 26))
            and dr2["last_stable_N_and_eig"] == [ns_1 - 1, s_map[ns_1 - 1]]
            and abs(dr2["first_unstable_eig"] - s_map[ns_1]) < 1e-14,
            f"d2 fixed-grid scan audit failed at d2={dr2['d2']}",
        )

    _check(set(ph_cmp.keys()) == {"d2=0.02", "d2=0.005", "d2=0.001"}, "Phase comparison d2 keys mismatch")
    for dk, prows in ph_cmp.items():
        d2_num = float(dk.split("=")[1])
        _check([pr["N"] for pr in prows] == [24, 32, 40], f"Phase comparison N grid mismatch on {dk}")
        for pr in prows:
            eb = pr["equal_split_branches_sorted_by_energy"]
            _check(
                len(eb) == 4
                and sorted(b["m_sheets"] for b in eb) == [1, 2, 3, 4]
                and all(eb[i]["S_pure"] <= eb[i + 1]["S_pure"] + 1e-12 for i in range(3))
                and pr["lowest_tested_equal_split_m_sheets"] == 2
                and eb[0]["m_sheets"] == 2
                and pr["lowest_tested_equal_split_S_pure"] == eb[0]["S_pure"],
                f"Phase comparison winner/branch-set mismatch on {dk}, N={pr['N']}",
            )
            for b in eb:
                _audit_provenance(
                    b, pr["N"], b["sheet_sizes"], b["grad_o2_inf"], b["o2_inertia"],
                    d2_val=d2_num, sec_k_exp=("single" if b["m_sheets"] == 1 else "parallel"),
                )
                exp_in_ph = EXPECTED_PHASE_CMP_M1_INERTIA[dk][pr["N"]] if b["m_sheets"] == 1 else [0, 3, 3 * pr["N"] - 4]
                _check(
                    b["partition_family"] == "equal_split"
                    and b["sheet_sizes"] == balanced_partition(pr["N"], b["m_sheets"])
                    and b["ker_DK"] == 4 * b["m_sheets"]
                    and b["grad_o2_inf"] < 1e-11
                    and b["o2_inertia"] == exp_in_ph
                    and b["min_positive_eig"] > 1e-4,
                    f"Phase comparison branch inertia/partition mismatch on {dk}, N={pr['N']}, m={b['m_sheets']}: {b['o2_inertia']}",
                )
                _audit_negative_eigs(b.get("negative_eigenvalues"), exp_in_ph[0], f"ph_cmp {dk} N={pr['N']} m={b['m_sheets']}")
                if dk == "d2=0.005":
                    eq_ref_ph = eq_by_N_m[pr["N"]][b["m_sheets"]]
                    _check(
                        abs(b["S_pure"] - eq_ref_ph["S_pure"]) < 1e-14
                        and b["o2_inertia"] == eq_ref_ph["o2_inertia"]
                        and b["negative_eigenvalues"] == eq_ref_ph["negative_eigenvalues"]
                        and abs(b["min_positive_eig"] - eq_ref_ph["min_positive_eig"]) < 1e-14
                        and abs(b["ds_peak_inc"] - eq_ref_ph["ds_peak_inc"]) < 1e-14
                        and abs(b["Xi_breath"] - eq_ref_ph["Xi_breath"]) < 1e-15,
                        f"d2=0.005 phase-comparison cross-table mismatch at N={pr['N']}, m={b['m_sheets']}",
                    )


def run_payload_mutation_self_tests(base_payload):
    """
    Execute 34 runtime negative-control mutation probes confirming that
    verify_serialized_payload_integrity actively rejects corrupted case identities,
    nullities, negative charge sectors, coordinated partition-and-provenance upgrades,
    saddle indices, negative-eigenvalue sign/erasure tampering, headline spectral dimensions,
    strict booleans, finalized counters, inertias, thresholds, and derived formulas under python -O.
    """
    def _mut_pass2_n24_888_to_6126(d):
        row24 = next(r for r in d["section_3_large_N_phase_diagram_and_cascade"]["tapered_dome_multi_sheet_cascade_N19_to_N112"] if r["N"] == 24)
        b888 = next(b for b in row24["tested_partitions_sorted_by_energy"] if b["sheet_sizes"] == [8, 8, 8])
        b888["sheet_sizes"] = [6, 12, 6]
        b888["full_4N2_tested"] = bool(1)
        b888["stability_scope"] = "full_4N2_and_O2_subspace_verified_quotient_local_min"

    mutations = [
        ("overflow_guard_nonzero", lambda d: d["parameters"].__setitem__("overflow_guard_activations", 1)),
        ("summary_gate_false", lambda d: d["verification_summary"]["summary_gates"].__setitem__("zero_c2_overflow_guard_activations", bool(0))),
        ("sec1_fd4_tol_breach", lambda d: d["section_1_foundational_and_hessian_crosschecks"]["loewner_4N2_hessian_vs_fd4_N5"].__setitem__("max_abs_diff_vs_fd4", 1e-4)),
        ("coex_N12_delta_E_corrupt", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["coexistence_threshold_d2_0p005"].__setitem__("N12_delta_E_2_minus_1", -0.999)),
        ("seed23_dS_corrupt", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["N12_seed23_resolution"].__setitem__("abs_action_diff_vs_o2_5plus7", 0.005)),
        ("full_4n2_inertia_sum_corrupt", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"][0].__setitem__("hessian_4N2_inertia", [0, 151, 424])),
        ("full_4n2_delta_E_corrupt", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"][1].__setitem__("delta_E_minus_ker4", 0.123)),
        ("q2_witness_diff_corrupt", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["q2_transverse_buckling_fd4_and_negative_controls"][0].__setitem__("abs_diff_analytic_vs_fd4", 0.01)),
        ("ker4_S_over_N2_corrupt", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["unpinched_z2_even_ker4_branch_N7_to_N46"][5].__setitem__("S_over_N2", 9.99)),
        ("sfold_N33_12_9_12_partition_corrupt", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["s_fold_multistability_and_continuation_N32_to_N34"]["N33_z2_even_continuation_relaxation_3sheet_12_9_12"].__setitem__("sheet_sizes", [11, 11, 11])),
        ("eq_winner_m_corrupt", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["equal_split_multi_sheet_cascade_N7_to_N112"][-1].__setitem__("lowest_tested_equal_split_m_sheets", 2)),
        ("dome_winner_S_corrupt", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["tapered_dome_multi_sheet_cascade_N19_to_N112"][-1].__setitem__("lowest_tested_O2_dome_S_pure", 123.45)),
        ("nb24_excess_corrupt", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["N24_dome_neighbor_partition_optimality"][0].__setitem__("excess_over_6_12_6", 0.001)),
        ("N80_Xi_spread_corrupt", lambda d: d["section_4_asymptotics_ds_Xi_and_d2_scan"]["asymptotic_scaling_and_Xi_branch_consistency"].__setitem__("N80_max_Xi_breath_spread_including_domes_m2_to_m5", 0.0)),
        ("lambert_W0_corrupt", lambda d: d["section_4_asymptotics_ds_Xi_and_d2_scan"]["asymptotic_scaling_and_Xi_branch_consistency"]["branch_and_dome_Xi_comparisons"][0].__setitem__("lambert_W0_alpha_cF_N", 1.2345)),
        ("codex_replace_N36_4n2_with_dup_N12", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"].__setitem__(-1, copy.deepcopy(d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"][0]))),
        ("codex_N12_nullity_152_to_153", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"][0].__setitem__("hessian_4N2_inertia", [0, 153, 423])),
        ("codex_min_lowest_4n2_eig_minus10", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"][0].__setitem__("min_4N2_eig", -10.0)),
        ("codex_erase_N18_saddle_neg_sectors", lambda d: next(r for r in d["section_2_full_4N2_stability_and_round_s2_stacks"]["full_4N2_frobenius_hessian_certifications"] if r["N"] == 18 and r["hessian_4N2_inertia"][0] > 0).__setitem__("negative_charge_sector_min_eigs", {})),
        ("codex_duplicate_q2_witness", lambda d: d["section_2_full_4N2_stability_and_round_s2_stacks"]["q2_transverse_buckling_fd4_and_negative_controls"].__setitem__(1, copy.deepcopy(d["section_2_full_4N2_stability_and_round_s2_stacks"]["q2_transverse_buckling_fd4_and_negative_controls"][0]))),
        ("codex_N23_even_subspace_eig_minus99", lambda d: next(r for r in d["section_3_large_N_phase_diagram_and_cascade"]["unpinched_z2_even_ker4_branch_N7_to_N46"] if r["N"] == 23).__setitem__("min_z2_even_subspace_eig", -99.0)),
        ("codex_remove_asym_2sheet_traj", lambda d: d["section_3_large_N_phase_diagram_and_cascade"].__setitem__("asymmetric_p24_2sheet_spinodal_suppression_N24_to_N80", [])),
        ("codex_N112_winning_dome_inertia_saddle", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["tapered_dome_multi_sheet_cascade_N19_to_N112"][-1]["tested_partitions_sorted_by_energy"][0].__setitem__("o2_inertia", [1, 3, 331])),
        ("codex_upgrade_untested_dome_to_full_4N2", lambda d: d["section_3_large_N_phase_diagram_and_cascade"]["tapered_dome_multi_sheet_cascade_N19_to_N112"][-1]["tested_partitions_sorted_by_energy"][0].__setitem__("stability_scope", "full_4N2_and_O2_subspace_verified_quotient_local_min")),
        ("codex_N112_headline_ds_minus42", lambda d: d["section_4_asymptotics_ds_Xi_and_d2_scan"]["asymptotic_scaling_and_Xi_branch_consistency"].__setitem__("N112_dome_m5_12_28_32_28_12_ds_peak_var_noz", -42.0)),
        ("codex_empty_summary_gates", lambda d: d["verification_summary"].__setitem__("summary_gates", {})),
        ("codex_string_false_all_checks_passed", lambda d: d.__setitem__("all_checks_passed", "false")),
        ("codex_zero_final_counters", lambda d: (d["verification_summary"].__setitem__("payload_mutation_negative_controls_rejected", 0), d["verification_summary"].__setitem__("total_runtime_checks_executed", 0))),
        ("pass2_d2_0p02_N32_m1_inertia_3_to_1", lambda d: next(b for b in d["section_4_asymptotics_ds_Xi_and_d2_scan"]["equal_split_phase_comparison_at_N24_32_40"]["d2=0.02"][1]["equal_split_branches_sorted_by_energy"] if b["m_sheets"] == 1).__setitem__("o2_inertia", [1, 3, 91])),
        ("pass2_d2_0p02_N32_m1_erase_neg_eigs", lambda d: next(b for b in d["section_4_asymptotics_ds_Xi_and_d2_scan"]["equal_split_phase_comparison_at_N24_32_40"]["d2=0.02"][1]["equal_split_branches_sorted_by_energy"] if b["m_sheets"] == 1).__setitem__("negative_eigenvalues", [])),
        ("pass2_N96_m2_neg_eig_plus1", lambda d: next(b for r in d["section_3_large_N_phase_diagram_and_cascade"]["equal_split_multi_sheet_cascade_N7_to_N112"] if r["N"] == 96 for b in r["branches_sorted_by_energy"] if b["m_sheets"] == 2).__setitem__("negative_eigenvalues", [1.0])),
        ("pass2_N104_m2_neg_eig_plus1", lambda d: next(b for r in d["section_3_large_N_phase_diagram_and_cascade"]["equal_split_multi_sheet_cascade_N7_to_N112"] if r["N"] == 104 for b in r["branches_sorted_by_energy"] if b["m_sheets"] == 2).__setitem__("negative_eigenvalues", [1.0])),
        ("pass2_N24_coordinated_888_to_6126_4N2_upgrade", _mut_pass2_n24_888_to_6126),
        ("pass2_counters_set_to_1001", lambda d: (d["verification_summary"].__setitem__("payload_mutation_negative_controls_rejected", 1001), d["verification_summary"].__setitem__("total_runtime_checks_executed", 1001))),
    ]
    n_rejected = 0
    for label, mut_fn in mutations:
        mut_copy = copy.deepcopy(base_payload)
        mut_fn(mut_copy)
        saved_checks = _N_CHECKS[0]
        caught = False
        try:
            verify_serialized_payload_integrity(mut_copy)
        except RuntimeError as exc:
            if "VERIFICATION FAILED:" in str(exc):
                caught = True
        finally:
            _N_CHECKS[0] = saved_checks
        _check(caught, f"Payload mutation negative control '{label}' was NOT rejected!")
        n_rejected += 1
    return n_rejected


def main():
    t_wall_start = time.perf_counter()

    sec1 = run_foundational_and_hessian_crosschecks()
    lib1_24 = build_1sheet_z2_even_library(max_N=24)
    sec2 = run_section2_full_4n2_and_round_s2_stacks(lib1_24)
    par_small = sec2.pop("_parallel_thetas")
    opp_small = sec2.pop("_opposite_thetas")
    dome_small_cache = sec2.pop("_dome_small_hess_cache")

    sec3 = run_section3_large_n_phase_diagram_and_cascade(lib1_24, par_small, opp_small, dome_small_cache)
    branches_by_N = sec3.pop("_branches_by_N")
    dome_by_N = sec3.pop("_dome_by_N")
    eq_thetas_24_32_40 = sec3.pop("_eq_thetas_24_32_40")
    lib1_full = sec3.pop("_lib1")

    sec4 = run_section4_asymptotics_and_d2_scan(
        branches_by_N,
        dome_by_N,
        eq_thetas_24_32_40,
        sec3["lowest_tested_equal_split_trajectory"],
        sec3["lowest_tested_dome_partition_trajectory"],
        lib1_full,
    )

    max_ax_str = fmt_up(MAX_ALPHA_X_OBSERVED)
    results_payload = {
        "paper": "Paper XXV (Part III, Monograph 5)",
        "section": "Section 3 -- Full-4N^2 Stability, Two-Sided Round-S^2 Domes & Large-N Multi-Sheet Cascade",
        "script": "verify_large_n_crystal_cascade_and_4n2_stability.py",
        "parameters": {
            "k_spinor_qubits": 2,
            "spinor_dim": 4,
            "alpha": ALPHA_BASE,
            "c_F": CF_BASE,
            "d2_baseline": D2_BASE,
            "c2_overflow_guard_u_max": U_MAX,
            "overflow_guard_activations": int(OVERFLOW_GUARD_ACTIVATIONS),
            "max_alpha_x_observed": float(MAX_ALPHA_X_OBSERVED),
            "max_alpha_x_outward_upper_bound": max_ax_str,
        },
        "scope_notes": {
            "stability_subspace_and_partition_scope": (
                "Numerically verified strict local minimality modulo the continuous symmetry orbit in full "
                "R^{4N^2} (||grad_{4N^2}||_inf < 1e-11, zero-mode threshold |lambda| <= 1e-5, exact nullity "
                "saturation n_0 == symmetry_orbit_rank, n_- == 0, transverse spectral gap lambda_{min,+} >= "
                "0.07570; evaluated via U(1)_axial charge-sector decomposition with O(N^3) working storage "
                "cross-checked against dense 4N^2 Loewner-DK and 4-pt central FD) is certified explicitly on "
                "27 crystals across N in {12, 14, 16, 18, 19, 20, 21, 22, 24, 28, 32, 36} (up to dim = 5184): "
                "irreducible ker=4 at N = 12, 14, 16; equal-split parallel and opposite 2-sheet round-S^2 "
                "stacks at N = 12, 14, 16, 18; unequal 2-sheet stacks [5,7] / Seed 23 (N=12), [9,10] (N=19), "
                "[9,11] (N=20), [10,11] (N=21), [10,12] (N=22); tapered 3-sheet round-S^2 domes [4,11,4] "
                "(N=19), [4,11,5] (N=20), [5,11,5] (N=21), [5,12,5] (N=22), [6,12,6] (N=24), [7,14,7] (N=28), "
                "[8,16,8] (N=32), [9,17,10] (N=36); and 4-sheet round-S^2 domes [3,9,9,3] (N=24), [3,11,11,3] "
                "(N=28), [3,13,13,3] (N=32). Conversely, irreducible ker=4 at N = 18 (-0.172737, q=2) and "
                "N = 20 (-0.830117, q=1,2), together with equal-split buckled 10+10 at N = 20 (-0.063115 "
                "parallel, -0.012120 opposite, q=2 quadrupole), are O(2)-subspace quotient local minima that "
                "acquire transverse azimuthal tachyons in full R^{4N^2}. Every non-full-4N^2-tested point "
                "carries stability_scope = 'O2_subspace_3Nm1_only_full_4N2_untested' and full_4N2_tested = "
                "false alongside its separate O(2) stationarity and O(2) quotient-minimum vs saddle "
                "classification, and energetic winners are strictly scoped to the tested equal-split or "
                "tapered dome O(2) partition families."
            ),
            "two_sided_inter_brane_dome_mechanism": (
                "An isolated fuzzy 2-sphere S^2_n develops an L = 2 transverse instability for n >= 5, "
                "which one-sided inter-brane repulsion in an equal-split 2-sheet stack [n, n] suppresses "
                "in full R^{4N^2} through n = 9 (N = 18) before intra-brane SO(3) -> O(2) cup buckling and "
                "q = 2 azimuthal quadrupole buckling occur at n = 10 (N = 20), and suppresses within the "
                "(3N - 1)-parameter O(2) subspace through N = 88 before [N/2, N/2] becomes an O(2) saddle "
                "at N = 96 (-0.253071) and N = 104 (-0.321333). In tapered 3-sheet [n_out, n_mid, n_out] "
                "and 4-sheet [n_out, n_in, n_in, n_out] domes matching the parabolic 4D-ball cross-section "
                "area profile n(x_4) ~ R^2 - x_4^2, two-sided inter-brane repulsion keeps inner spheres "
                "unbuckled round fuzzy 2-spheres through S^2_{17} (N = 36, n_0 = N^2 + 7 - m), yielding a "
                "5-stage tested O(2) dome cascade m* = 1 (N<=11) -> 2 (12..21) -> 3 (22..40) -> 4 (48..88, "
                "with axial Z_2 link-reflection symmetry breaking ||u - u[::-1]||/||u|| > 0.10 at N = 88, "
                "96) -> 5 (96..112) while leaving Xi_breath(N) at N = 80 invariant within < 5.0e-4 across "
                "all 5 tested equal-split and dome branches m = 2..5 (|Xi(eq_m=2) - Xi(eq_m=3)| < 2.0e-4 at N = 80)."
            ),
            "s_fold_N32_to_N34_note": (
                "Along the Z_2-even unpinched ker=4 manifold, O(2)-subspace quotient local minimality holds "
                "for 7 <= N <= 22, the 1st Z_2-odd O(2) spinodal opens at N = 23 (-0.081429) with n_- = 1 "
                "across 23 <= N <= 32, and S-shaped multistability occurs across N = 32..34 inside Q_even: "
                "at N = 32 both the n_- = 1 lower branch (175.768262) and n_- = 2 upper fold branch "
                "(175.769911) coexist at ||grad_O2||_inf < 1e-11; at N = 33 naive upward TRF continuation "
                "from N = 32 encounters a nonzero-residual local merit trap (||Q_even^T grad||_2 = 0.047159), "
                "while stepping across that ridge locates the genuine unpinched N = 33 ker=4 stationary "
                "saddle (183.149464, min|u| = 0.253454, n_- = 2, min_Qeven = -2.449520), and unconstrained "
                "Q_even energy relaxation from N = 32 lands on the symmetric unequal 3-sheet [12, 9, 12] "
                "O(2) quotient local minimum (182.631535) above the true equal-split [11, 11, 11] O(2) "
                "quotient local minimum (182.488318); and across 33 <= N <= 40 the unpinched ker=4 branch "
                "carries n_- = 2 (-0.488286 in Q_even at N = 34) before reaching n_- = 3 at N = 42..46."
            ),
            "coexistence_parity_note": (
                "At d2 = 0.02, allowing odd-N unequal two-sheet splits on the fixed scan grid N = 7..20 "
                "gives S(4+5) < S(ker=4) by -0.017266 at N = 9 (whereas S(4+4) > S(ker=4) by +0.022525 at "
                "N = 8), yielding the strictly monotone all-integer 1->2 threshold sequence "
                "N_coex^{(1->2)} = [9, 10, 12, 14, 18] across d2 in {0.02, 0.01, 0.005, 0.002, 0.001} "
                "([10, 10, 12, 14, 18] over even equal-split N)."
            ),
        },
        "section_1_foundational_and_hessian_crosschecks": sec1,
        "section_2_full_4N2_stability_and_round_s2_stacks": sec2,
        "section_3_large_N_phase_diagram_and_cascade": sec3,
        "section_4_asymptotics_ds_Xi_and_d2_scan": sec4,
        "verification_summary": {
            "summary_gates": {},
            "all_checks_passed": bool(0),
            "payload_mutation_negative_controls_rejected": EXPECTED_MUTATION_PROBE_COUNT,
            "total_runtime_checks_executed": 0,
        },
        "all_checks_passed": bool(0),
    }

    summary_gates = compute_summary_gates_from_payload(results_payload)
    all_passed = bool(all(summary_gates.values()))
    _check(all_passed, f"Summary verification gate failed: {summary_gates}")
    results_payload["verification_summary"]["summary_gates"] = summary_gates
    results_payload["verification_summary"]["all_checks_passed"] = all_passed
    results_payload["all_checks_passed"] = all_passed
    results_payload["verification_summary"]["total_runtime_checks_executed"] = int(_N_CHECKS[0])

    c_audit_start = int(_N_CHECKS[0])
    verify_serialized_payload_integrity(results_payload)
    k_audit_checks = int(_N_CHECKS[0]) - c_audit_start

    n_mut_rejected = run_payload_mutation_self_tests(results_payload)
    _check(
        n_mut_rejected == EXPECTED_MUTATION_PROBE_COUNT,
        f"Expected {EXPECTED_MUTATION_PROBE_COUNT} payload mutation self-tests rejected, got {n_mut_rejected}",
    )
    results_payload["verification_summary"]["payload_mutation_negative_controls_rejected"] = int(n_mut_rejected)

    final_check_count = int(_N_CHECKS[0]) + k_audit_checks + 2
    results_payload["verification_summary"]["total_runtime_checks_executed"] = final_check_count
    verify_serialized_payload_integrity(results_payload)

    out_path = Path(__file__).resolve().parent / "large_n_crystal_cascade_and_4n2_stability_results.json"
    json_text = json.dumps(results_payload, indent=2, ensure_ascii=True) + "\n"
    _check(all(ord(ch) < 128 for ch in json_text), "Non-ASCII character detected in JSON output")
    _check("\r" not in json_text, "CR character detected in JSON text")
    if _N_CHECKS[0] != final_check_count:
        raise RuntimeError(f"Runtime check count mismatch: recorded {final_check_count} vs actual {_N_CHECKS[0]}")
    with open(out_path, "w", encoding="ascii", newline="\n") as fp:
        fp.write(json_text)

    wall_s = time.perf_counter() - t_wall_start
    log("\n" + "=" * 80)
    log(
        f"ALL {_N_CHECKS[0]} VERIFICATION CHECKS PASSED "
        f"(overflow_guard_activations = {OVERFLOW_GUARD_ACTIVATIONS}, "
        f"max_alpha_x <= {max_ax_str})"
    )
    log(f"Deterministic JSON written to: {out_path}")
    log(f"Wall-clock runtime (stdout only, excluded from JSON): {wall_s:.2f}s")
    log("=" * 80)


if __name__ == "__main__":
    main()
