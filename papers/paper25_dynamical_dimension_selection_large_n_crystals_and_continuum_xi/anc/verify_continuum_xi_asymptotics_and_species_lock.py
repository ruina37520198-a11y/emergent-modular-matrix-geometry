#!/usr/bin/env python3
"""
Paper XXV (Part III, Monograph 5) -- Ancillary Verification Script 3:
Exact Euler-Maclaurin Large-N Asymptotics, Double-Scaling Species-Scale Lock,
Decaying-Kernel d = 4 Pole No-Go for Xi_geom, and 4D O(2) Multi-Sheet Sum-Rule
Compensation.

Conventions (consistent with Papers XIX-XXIV and Sections 2-4 of Paper XXV):
  - k = 2 modular spinor register C^4 with Jordan-Wigner Clifford generators:
      gamma^1 = sigma_x (x) I_2,    gamma^2 = sigma_y (x) I_2,
      gamma^3 = sigma_z (x) sigma_x, gamma^4 = sigma_z (x) sigma_y,
      gamma_5 = sigma_z (x) sigma_z, Gamma^mu = i gamma^mu gamma_5.
  - Adjoint Kostant-Dirac operator on C^4 (x) M_N(C) (dim = 4 N^2):
      D_K(h) = sum_{mu=1}^4 Gamma^mu (x) ad(h_mu),  ad(h_mu)(X) = [h_mu, X].
  - Spinor-normalized spectral action at k = 2 (baseline alpha = 1.0,
    c_F = 0.25, d2 = 0.005):
      S_pure^{bare}[D_K] = Tr(D_K^2 exp(alpha D_K^2)) / (4 N)
                           - (c_F / 4) Tr ln(D_K^2 + d2 I_{4 N^2}),
    and UV-reference-normalized dimensionless Pfaffian action (with fixed
    field-independent measure reference scale Lambda_ref^2 > 0):
      S_pure^{(Lambda_ref)}[D_K] = Tr(D_K^2 exp(alpha D_K^2)) / (4 N)
                                   - (c_F / 4) Tr ln((D_K^2 + d2) / Lambda_ref^2)
                                 = S_pure^{bare}[D_K] + c_F N^2 ln(Lambda_ref^2).

Verified Claims (Section 4):
  1. Theorem 4.1 (Exact Grouped S^2_N Euler-Maclaurin & Large-N Limit Xi -> 1):
     - First-principles 4N^2 x 4N^2 D_K^2 spectrum cross-check on S^2_N
       (N in {3, 4, 5, 6}) and ungrouped (L, L+1) Kostant doublet cross-check
       (N up to 1000) confirming exact eigenvalues u_n = n^2 (n = 0..N) and
       multiplicities m_0 = 4, m_n = 8 n (1 <= n <= N-1), m_N = 4(N-1) summing
       identically to 4 N^2, plus direct 4-pt central-FD radial susceptibility
       check on full 4N^2 D_K(S^2_4) (< 1e-11).
     - Closed-form continuum integrals I_0, I_1, I_2, J_stat, K_1, K_2, M_0,
       M_1, M_2 verified to < 1e-42 against 50-digit mpmath quadrature, and
       1st/4th-order Euler-Maclaurin asymptotic expansion verified against
       50-digit exact discrete sums across N in {10^3, 10^4, 10^5}
       (|dXi_EM4| ~ 4.94e-21 at N = 10^3 down to 4.20e-40 at N = 10^5) and
       exact float64 discrete sum at N = 10^6 (< 1e-15).
     - Lambert-W stationarity X_max(N) = W_0(alpha c_F N) + ... and asymptotic
       expansions Xi_CS = 1 - X_max^{-2} + 3 X_max^{-4} + O(X_max^{-6}) -> 1,
       Xi_breath = 1 - X_max^{-1} + ... -> 1 across
       N in {10^3, 10^4, 10^5, 10^6, 10^9, 10^{12}, 10^{20}, 10^{50}}, plus
       exact discrete fixed-bare-d2 S^2_N entry/exit integers for [0.349, 0.72]
       (N in [4, 240], exiting at N = 241) and bare-action sign turnover
       (N = 363 -> 364).
  2. Theorem 4.2 (Probability Master Identity, Universal Edge Law & Species Lock):
     - Exact non-asymptotic tilted-measure identity
       Xi_breath = (E_w[Y])^2 / (E_w[Y^2] + R_F E_w[Y(1+Y)/(2+Y)]) verified to
       machine precision (< 1e-13) on all discrete ensembles and via independent
       direct density/Brillouin-zone quadrature on continuum families.
     - Universal 3-term upper-edge expansion in (X_*, gamma, a_1, R_F) verified
       to < 1e-12 at X_* = 3000..4000 across Beta(alpha_IR, gamma) families
       (R_F = 1, dy2 > 0, and fixed nontrivial d_F in {0.25, 0.50} cubic-term
       sensitivity) and T^{1,2,3,4} Brillouin zones.
     - Double-scaling species-scale lock for a fixed normalized spectral density
       rho_tilde as td2 = d2 / Lambda_UV^2 -> 0^+: limiting equivalence
       lambda_F(N) -> lambda_0 in (0, inf) <=> X_*(N) -> X_0 in (0, inf) with
       lambda_0 = J_stat(X_0) (and boundedness equivalence 0 < liminf lambda_F
       <= limsup lambda_F < inf <=> 0 < liminf X_* <= limsup X_* < inf); exact
       closed-form X_* = 1 anchors across sharp Weyl S^2_inf, S^3_inf, S^4_inf,
       Wigner/MP q = 1, T^{2,3,4} Brillouin, and MP q = 0.5; exact [0.349, 0.72]
       pre-images in (X_*, lambda_F, 4 lambda_F) across all 8 continuum families
       (global 8-family upper envelope X_* <= 4.4484, 4 lambda_F <= 321.24); and
       UV-reference Pfaffian action positivity: unshifted S_pure^{(Lambda_UV)} > 0
       holds on the small-regulator Jensen domain E[u] + td2 <= 1 (while failing
       at large td2, e.g. stationary S^2_inf at td2 = 1), whereas shifted
       S_pure^{(Lambda_UV + d2)} / (c_F N^2) > 0 holds unconditionally for all
       (X_* > 0, td2 >= 0), verified with an independent Cl_{12} (k = 6) vs
       Cl_4 (k = 2) operator trace check (exact 16x Section 2 Pillar 2 ratio).
  3. Theorem 4.3 (Decaying-Kernel Gamma Duality & d = 4 Pole No-Go):
     - Exact Gamma-function moments verified against 50-digit quadrature to
       < 1e-25 across d in {1, 2, 3, 4, 6, 8, 12}, exact rational
       Xi_CS^{(-)}(d) = (d - 2)^2 / ((d - 4)(d + 2)) with d = 4 pole 4/0 where
       <O_2> proportional to f(0) = 0 (dimensionless M_0 := alpha f(0) = 0),
       strictly negative radial bosonic slope for all d > 0, and Paper XIX
       shifted kernel f_1(x) = (1 + alpha x)/alpha * exp(-alpha x)
       (f_1(0) = 1/alpha, M_0 := alpha f_1(0) = 1) curing d = 4 to
       Xi_CS^{(f_1)}(4) = 8/9 and Xi_breath^{(f_1, p=4)}(4) = 2/3 in
       [0.349, 0.72] when stabilized by a finite homogeneous radial scaling
       counterterm c_4 exp(4 s) independent of the uniform Higgs shift
       eps = phi^2 (noting that an unregularized continuum Tr(D^4) diverges on
       unbounded Weyl space).
  4. Proposition 4.4 (Self-Contained 4D O(2) Crystal Sum-Rule Compensation):
     - Self-contained conserved-charge O(2) block engine with Loewner-
       Daleckii-Krein (3N-1) x (3N-1) Hessian evaluation and first-principles
       full-4N^2 Palais symmetric-criticality checks (< 1e-11 on tested small-N
       configurations).
     - Sweep across N in {7, 8, 12, 16, 20, 24, 28, 32, 40} and multi-sheet
       stationary candidates m in {1, 2, 3} (ker D_K in {4, 8, 12}, including
       asymmetric 3-sheet partitions [6,12,6], [7,14,7], [8,16,8], [11,18,11]
       that attain strictly lower O(2) action than equal-split parallel m = 2):
       |Xi_breath[O(2)_N] - Xi_breath[S^2_N]| decreases strictly monotonically
       along the named canonical trajectory for N >= 8 (+0.005807 -> +0.001345)
       and along the sampled opposite-chirality m = 2 branch (+0.003514 ->
       +0.001345), multi-branch spread across all tested branches shrinks
       monotonically over N in {24, 32, 40} (2.52e-3 -> 1.65e-3 -> 8.43e-4),
       ker = 4 vs opposite pinched ker = 8 agree to 4.81e-6 at N = 32, and
       tilted centroid mu_Y locks via stationarity sum-rule compensation within
       <= 0.882% (< 0.89%) for N <= 28 and <= 0.971% (< 0.98%) across all
       tested N <= 40 and m in {1, 2, 3} branches.
"""

import os
import sys

sys.dont_write_bytecode = True
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
import json
import math
from pathlib import Path
import time

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import i0e, i1e, lambertw

mp.mp.dps = 50

ALPHA_BASE = 1.0
CF_BASE = 0.25
D2_BASE = 0.005
BENCHMARK_XI_LO = 0.349
BENCHMARK_XI_HI = 0.720


# =============================================================================
# 0. Strict -O-Safe Verification Helper & Exact Decimal Outward Rounding
# =============================================================================

_N_CHECKS = [0]


def _check(cond, msg):
    """Always-on verification gate (remains active under python -O)."""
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
        _check(Decimal(s) >= d, f"fmt_up outward-rounding violated: Decimal({s}) < {d}")
    return s


def verify_fmt_up_unit_test():
    """Verify exact decimal outward rounding on binary64 edge cases."""
    for test_v in (0.0, 0.1, 0.09999999, 1.0e-15, 5.0e-324, 9.999e12):
        s = fmt_up(test_v, sig=3)
        with localcontext() as ctx:
            ctx.prec = 120
            _check(Decimal(s) >= Decimal.from_float(test_v), f"fmt_up unit test failed on {test_v}: {s}")
    _check(fmt_up(0.1, sig=3) == "1.01e-01", f"Expected fmt_up(0.1, 3) == '1.01e-01', got {fmt_up(0.1, 3)}")


# =============================================================================
# 1. Explicit Cl_4 Full-4N^2 Reference Operator & Exact S^2_N Euler-Maclaurin
# =============================================================================

def build_cl4_axials():
    """Jordan-Wigner Cl_4 axial Dirac matrices Gamma^1..Gamma^4 and gamma_5 on C^4."""
    i2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
    gammas = [np.kron(sx, i2), np.kron(sy, i2), np.kron(sz, sx), np.kron(sz, sy)]
    gamma5 = np.kron(sz, sz)
    axials = [1.0j * g @ gamma5 for g in gammas]
    id4 = np.eye(4, dtype=np.complex128)
    for mu in range(4):
        _check(float(np.linalg.norm(axials[mu] - axials[mu].conj().T)) < 1e-15, f"Gamma^{mu+1} non-Hermitian")
        _check(float(np.linalg.norm(axials[mu] @ gamma5 + gamma5 @ axials[mu])) < 1e-15, f"Gamma^{mu+1} chirality anti-comm")
        for nu in range(mu, 4):
            anti = axials[mu] @ axials[nu] + axials[nu] @ axials[mu]
            target = (2.0 if mu == nu else 0.0) * id4
            _check(float(np.linalg.norm(anti - target)) < 1e-15, f"Cl_4 relation failed ({mu},{nu})")
    return axials, gamma5


_CL4_AXIALS, _CL4_GAMMA5 = None, None


def full_4N2_eval_eigs_and_grad(hs, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    First-principles 4N^2 x 4N^2 Kostant-Dirac operator D_K(h), squared spectrum,
    pure spectral action S_pure^{bare}, and Frobenius matrix gradients dS / dh_mu
    (projected onto traceless Hermitian M_N(C)^4). Used solely for independent
    validation of closed-form S^2_N and conserved-charge O(2) block reductions.
    """
    global _CL4_AXIALS, _CL4_GAMMA5
    if _CL4_AXIALS is None:
        _CL4_AXIALS, _CL4_GAMMA5 = build_cl4_axials()
    N = hs[0].shape[0]
    iN = np.eye(N, dtype=np.complex128)
    ads = [np.kron(h, iN) - np.kron(iN, h.T) for h in hs]
    dk = sum(np.kron(_CL4_AXIALS[mu], ads[mu]) for mu in range(4))
    dk = 0.5 * (dk + dk.conj().T)
    lam, V = np.linalg.eigh(dk)
    x = np.maximum(lam * lam, 0.0)
    e_ax = np.exp(alpha * x)
    S_val = float(np.sum(x * e_ax) / (4.0 * float(N)) - 0.25 * cF * np.sum(np.log(x + d2)))

    # Exact first derivative wrt D_K: dS/dD_K = V diag(2 lam g'(lam^2)) V^+
    g_prime = ((1.0 + alpha * x) * e_ax) / (4.0 * float(N)) - 0.25 * cF / (x + d2)
    phi_p = 2.0 * lam * g_prime
    grad_dk = (V * phi_p[None, :]) @ V.conj().T

    grads_h = []
    for mu in range(4):
        # Tr_{C^4}((Gamma^mu (x) I_{N^2}) grad_dk) -> N^2 x N^2 matrix G_mu
        G_mu = np.zeros((N * N, N * N), dtype=np.complex128)
        G_ax = _CL4_AXIALS[mu]
        for s1 in range(4):
            for s2 in range(4):
                c = G_ax[s1, s2]
                if abs(c) > 0.0:
                    G_mu += c * grad_dk[s2 * N * N : (s2 + 1) * N * N, s1 * N * N : (s1 + 1) * N * N]
        # Adjoint of h -> h (x) I_N - I_N (x) h^T wrt Re Tr(A^+ B):
        G4 = G_mu.reshape(N, N, N, N)
        # (h (x) I)[i,j,k,l] = h[i,k] delta_{j,l}; (I (x) h^T)[i,j,k,l] = delta_{i,k} h[l,j]
        dh = np.trace(G4, axis1=1, axis2=3) - np.trace(G4, axis1=0, axis2=2).T
        dh = 0.5 * (dh + dh.conj().T)
        dh -= (np.trace(dh) / float(N)) * iN
        grads_h.append(dh)
    return S_val, np.sort(x), grads_h


def verify_cl12_vs_cl4_uv_action_ratio_on_s2_3():
    """
    Independent non-vacuous Cl_{12} (k = 6, spinor dim 64) vs Cl_4 (k = 2, spinor dim 4)
    operator trace verification on S^2_3 (N = 3) embedded as (h_1, h_2, h_3, 0_9).
    Constructs all 12 Jordan-Wigner Cl_{12} axial generators explicitly on C^{64},
    verifies {Gamma^mu, Gamma^nu} = 2 delta^{mu,nu} I_{64}, diagonalizes both full
    Kostant-Dirac operators (576 x 576 at k = 6 vs 36 x 36 at k = 2), and checks
    S_tot^{(k=6, Lambda_ref)} / S_tot^{(k=2, Lambda_ref)} == 16 to < 1e-12.
    """
    def _kron_list(mats):
        out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
        for m in mats:
            out = np.kron(out, m)
        return out

    i2 = np.eye(2, dtype=np.complex128)
    sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
    sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

    k6 = 6
    gammas12 = []
    for j in range(k6):
        gammas12.append(_kron_list([sz] * j + [sx] + [i2] * (k6 - 1 - j)))
        gammas12.append(_kron_list([sz] * j + [sy] + [i2] * (k6 - 1 - j)))
    gamma_chi12 = _kron_list([sz] * k6)
    axials12 = [1.0j * g @ gamma_chi12 for g in gammas12]
    id64 = np.eye(64, dtype=np.complex128)
    max_cliff12_err = 0.0
    for mu in range(12):
        for nu in range(mu, 12):
            anti = axials12[mu] @ axials12[nu] + axials12[nu] @ axials12[mu]
            target = (2.0 if mu == nu else 0.0) * id64
            max_cliff12_err = max(max_cliff12_err, float(np.linalg.norm(anti - target)))
    _check(max_cliff12_err < 1e-14, f"Cl_12 Clifford relation failed: {max_cliff12_err}")

    N_t = 3
    rec3 = s2_exact_discrete_float64(N_t)
    hs4 = build_su2_spin_j_matrices(N_t, r_scale=rec3["r_star"])
    iN = np.eye(N_t, dtype=np.complex128)
    ads4 = [np.kron(h, iN) - np.kron(iN, h.T) for h in hs4]

    # k = 2 full 36 x 36 operator
    _, x_k2, _ = full_4N2_eval_eigs_and_grad(hs4)
    # k = 6 full 576 x 576 operator with h_5..h_{12} = 0
    dk12 = sum(np.kron(axials12[mu], ads4[mu]) for mu in range(4))
    dk12 = 0.5 * (dk12 + dk12.conj().T)
    lam12 = np.linalg.eigvalsh(dk12)
    x_k6 = np.sort(np.maximum(lam12 * lam12, 0.0))
    _check(len(x_k2) == 4 * N_t * N_t and len(x_k6) == 64 * N_t * N_t, "k=2 vs k=6 dimension mismatch")
    spec_mult_diff = float(np.max(np.abs(x_k6 - np.sort(np.repeat(x_k2, 16)))))
    _check(spec_mult_diff < 1e-13, f"Cl_12 vs 16x Cl_4 spectrum multiplicity diff: {spec_mult_diff}")

    lam_ref2 = (rec3["X_max"] / ALPHA_BASE) + D2_BASE
    S_tot_k2 = float(
        np.sum(x_k2 * np.exp(ALPHA_BASE * x_k2)) / float(N_t)
        - CF_BASE * np.sum(np.log((x_k2 + D2_BASE) / lam_ref2))
    )
    S_tot_k6 = float(
        np.sum(x_k6 * np.exp(ALPHA_BASE * x_k6)) / float(N_t)
        - CF_BASE * np.sum(np.log((x_k6 + D2_BASE) / lam_ref2))
    )
    ratio_k6_k2 = S_tot_k6 / S_tot_k2
    _check(S_tot_k2 > 0.0 and abs(ratio_k6_k2 - 16.0) < 1e-12, f"Non-vacuous Cl_12/Cl_4 ratio failed: {ratio_k6_k2}")
    return {
        "N": N_t,
        "cl12_max_clifford_err": max_cliff12_err,
        "cl12_vs_16x_cl4_max_spectrum_diff": spec_mult_diff,
        "S_tot_k2_uv_plus_d2": S_tot_k2,
        "S_tot_k6_uv_plus_d2": S_tot_k6,
        "measured_S_tot_k6_over_k2_ratio": ratio_k6_k2,
    }


def build_su2_spin_j_matrices(N, r_scale=1.0):
    """Standard SU(2) spin j = (N - 1)/2 Hermitian generators (r J_1, r J_2, r J_3, 0)."""
    j = 0.5 * float(N - 1)
    m_vals = np.arange(j, -j - 1.0, -1.0, dtype=np.float64)
    idx = np.arange(N - 1, dtype=np.float64)
    ladder = np.sqrt((idx + 1.0) * (float(N - 1) - idx))
    jp = np.zeros((N, N), dtype=np.complex128)
    jp[np.arange(N - 1), np.arange(1, N)] = ladder
    jm = jp.conj().T
    j1 = 0.5 * (jp + jm)
    j2 = -0.5j * (jp - jm)
    j3 = np.diag(m_vals).astype(np.complex128)
    zN = np.zeros((N, N), dtype=np.complex128)
    return [r_scale * j1, r_scale * j2, r_scale * j3, zN]


def s2_spectrum_grouped(N):
    """
    Exact grouped eigenvalues u_n = n^2 (n = 0..N) and multiplicities m_n of D_K^2 / r^2 on S^2_N:
      m_0 = 4,
      m_n = 8 * n        for 1 <= n <= N - 1,
      m_N = 4 * (N - 1)  for n = N.
    Total multiplicity: 4 + 4 N (N - 1) + 4 (N - 1) = 4 N^2.
    """
    n = np.arange(N + 1, dtype=np.float64)
    u = n * n
    m = 8.0 * n
    m[0] = 4.0
    m[N] = 4.0 * float(N - 1)
    return n, u, m


def s2_ungrouped_doublet_spectrum(N):
    """Independent ungrouped (L, L + 1) spin-orbit doublet enumeration for S^2_N (L = 0..N-1)."""
    eig_mult = {}
    for L in range(N):
        e1 = float(L * L)
        eig_mult[e1] = eig_mult.get(e1, 0) + 4 * (L + 1)
        if L >= 1:
            e2 = float((L + 1) * (L + 1))
            eig_mult[e2] = eig_mult.get(e2, 0) + 4 * L
    u_vals = np.array(sorted(eig_mult.keys()), dtype=np.float64)
    w_mult = np.array([eig_mult[val] for val in u_vals], dtype=np.float64)
    return u_vals, w_mult


def s2_exact_discrete_float64(N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Exact discrete finite-N evaluation on S^2_N. Stationarity root-finding and the
    susceptibility ratios Xi_breath, Xi_CS apply exp(-X_*) scaling before multiplying
    fermionic prefactors (overflow-free for finite float64 inputs alpha, cF, alpha*cF,
    and X_*); unscaled S_pure_bare and bulk moments M_0..M_2 reconstruct exp(X_*) and
    require 4 N^2 max(1, X_*)^2 exp(X_*) < 1.79e308 to remain finite in IEEE-754
    float64 (larger regimes are evaluated in arbitrary-precision mpmath via
    s2_euler_maclaurin_mp).
    """
    _, _, m = s2_spectrum_grouped(N)
    t2 = (np.arange(N + 1, dtype=np.float64) / float(N)) ** 2
    tcF = alpha * cF
    dy2 = alpha * d2

    def stat_X(X):
        y = X * t2
        eb = np.exp(y - X)
        lhs = float(np.sum(m * y * (1.0 + y) * eb)) / (4.0 * float(N) * float(N))
        scaled_ferm = (tcF * float(np.exp(-X))) / (4.0 * float(N))
        rhs = scaled_ferm * float(np.sum(m[1:] * y[1:] / (y[1:] + dy2)))
        return lhs - rhs

    log_z_est = math.log(max(alpha, 1e-300)) + math.log(max(cF, 1e-300)) + math.log(float(N))
    if log_z_est < 690.0:
        w_est = float(np.real(lambertw(max(tcF * float(N), 0.1))))
    else:
        w_est = log_z_est - math.log(log_z_est)
    X_lo = max(1e-4, 0.25 * w_est)
    X_hi = max(4.0, 2.5 * w_est + 3.0)
    _check(stat_X(X_lo) < 0.0 and stat_X(X_hi) > 0.0, f"Stationarity bracket failed on S^2_{N}")
    X_star = float(brentq(stat_X, X_lo, X_hi, xtol=1e-15, rtol=1e-15))
    r_star = math.sqrt(X_star / alpha) / float(N)

    y = X_star * t2
    eb = np.exp(y - X_star)
    s_F2_s = float(np.sum(m * (2.0 + y) * eb))
    s_yF2_s = float(np.sum(m * y * (2.0 + y) * eb))
    s_y2F2_s = float(np.sum(m * (y * y) * (2.0 + y) * eb))
    ferm_curv_s = (tcF * math.exp(-X_star)) * float(N) * float(
        np.sum(m[1:] * (y[1:] ** 2) / ((y[1:] + dy2) ** 2))
    )

    xi_breath = (s_yF2_s ** 2) / (s_F2_s * (s_y2F2_s + ferm_curv_s))
    xi_cs = (s_yF2_s ** 2) / (s_F2_s * s_y2F2_s)

    x = y / alpha
    lambda_uv2 = X_star / alpha
    S_bare = float(
        (math.exp(X_star) / (4.0 * float(N) * alpha)) * float(np.sum(m * y * eb))
        - 0.25 * cF * float(np.sum(m * np.log(x + d2)))
    )
    S_uv_norm = float(S_bare + cF * float(N * N) * math.log(lambda_uv2))
    S_uv_plus_d2 = float(S_bare + cF * float(N * N) * math.log(lambda_uv2 + d2))

    e_X = math.exp(X_star)
    M0 = e_X * float(np.sum(m * eb))
    M1 = e_X * float(np.sum(m * y * eb))
    M2 = e_X * float(np.sum(m * (y * y) * eb))

    R_F = float(np.sum(m[1:] * (y[1:] ** 2) / ((y[1:] + dy2) ** 2))) / float(
        np.sum(m[1:] * y[1:] / (y[1:] + dy2))
    )
    w_prob = (m * (2.0 + y) * eb) / s_F2_s
    mu_Y = float(np.sum(w_prob * y))
    ey2 = float(np.sum(w_prob * y * y))
    ey_rat = float(np.sum(w_prob * y * (1.0 + y) / (2.0 + y)))
    xi_prob_id = (mu_Y ** 2) / (ey2 + R_F * ey_rat)

    return {
        "N": int(N),
        "r_star": r_star,
        "r_star_times_N": r_star * float(N),
        "X_max": X_star,
        "S_pure_bare": S_bare,
        "S_pure_uv_normalized": S_uv_norm,
        "S_pure_uv_plus_d2_normalized": S_uv_plus_d2,
        "s_bare_over_cF_N2": S_bare / (cF * float(N * N)),
        "s_uv_norm_over_cF_N2": S_uv_norm / (cF * float(N * N)),
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "Xi_prob_identity_diff": abs(xi_breath - xi_prob_id),
        "R_F": R_F,
        "mu_Y": mu_Y,
        "var_Y": ey2 - mu_Y * mu_Y,
        "M0": M0,
        "M1": M1,
        "M2": M2,
    }


def s2_exact_discrete_mp(N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """50-digit mpmath exact discrete sum on S^2_N for ground-truth verification."""
    N_mp = mp.mpf(N)
    alp = mp.mpf(str(alpha))
    cf = mp.mpf(str(cF))
    d2_mp = mp.mpf(str(d2))
    tcf = alp * cf
    dy2 = alp * d2_mp

    t2_list = [(mp.mpf(n) / N_mp) ** 2 for n in range(N + 1)]
    m_list = [mp.mpf(4)] + [mp.mpf(8 * n) for n in range(1, N)] + [mp.mpf(4 * (N - 1))]

    def stat_mp(X):
        emX = mp.exp(-X)
        s_b = mp.mpf(0)
        s_f = mp.mpf(0)
        for n in range(1, N + 1):
            y = X * t2_list[n]
            s_b += m_list[n] * y * (1 + y) * mp.exp(y - X)
            s_f += m_list[n] * y / (y + dy2)
        return s_b - N_mp * tcf * emX * s_f

    w0 = mp.lambertw(tcf * N_mp)
    X_guess = w0 + (1 - dy2 * mp.log(w0 / dy2)) / (w0 + 1)
    X_star = mp.findroot(stat_mp, X_guess)
    r_star = mp.sqrt(X_star / alp) / N_mp

    s_F2 = mp.mpf(4) * 2 * mp.exp(-X_star)
    s_yF2 = mp.mpf(0)
    s_y2F2 = mp.mpf(0)
    s_fc = mp.mpf(0)
    M0_s = mp.mpf(4) * mp.exp(-X_star)
    M1_s = mp.mpf(0)
    M2_s = mp.mpf(0)
    for n in range(1, N + 1):
        y = X_star * t2_list[n]
        eb = mp.exp(y - X_star)
        mn = m_list[n]
        w = mn * (2 + y) * eb
        s_F2 += w
        s_yF2 += y * w
        s_y2F2 += y * y * w
        s_fc += mn * (y * y) / ((y + dy2) ** 2)
        M0_s += mn * eb
        M1_s += mn * y * eb
        M2_s += mn * y * y * eb

    xi_breath = (s_yF2 ** 2) / (s_F2 * (s_y2F2 + N_mp * tcf * mp.exp(-X_star) * s_fc))
    xi_cs = (s_yF2 ** 2) / (s_F2 * s_y2F2)
    eX = mp.exp(X_star)
    return {
        "N": N,
        "X_max": X_star,
        "r_star": r_star,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "M0": eX * M0_s,
        "M1": eX * M1_s,
        "M2": eX * M2_s,
    }


def _em_sum_s2_mp(N_mp, X, h_func, int_h, K_terms=4):
    """
    Exact Euler-Maclaurin asymptotic expansion to order N^{-(2*K_terms - 2)} for
      Sigma_N[h] = sum_{n=0}^N m_n h(X n^2 / N^2)
                 = (4 N^2 / X) int_0^X h(y) dy + 4 [h(0) - h(X)]
                   + 8 sum_{k=1}^{K_terms} (B_{2k} / (2k)!) [f^{(2k-1)}(1) - f^{(2k-1)}(0)] / N^{2k-2},
    where f(t) = t * h(X t^2).
    For K_terms = 1 (k = 1, B_2 = 1/6), the O(N^0) correction simplifies identically to:
      (10/3) [h(0) - h(X)] + (4/3) X h'(X).
    """
    f_func = lambda t: t * h_func(X * t * t)
    max_ord = 2 * K_terms
    tay_1 = mp.taylor(f_func, mp.mpf(1), max_ord)
    tay_0 = mp.taylor(f_func, mp.mpf(0), max_ord)

    tot = (4 * N_mp * N_mp / X) * int_h(X) + 4 * h_func(mp.mpf(0)) - 4 * h_func(X)
    for k in range(1, K_terms + 1):
        ord_d = 2 * k - 1
        b2k = mp.bernoulli(2 * k)
        df = tay_1[ord_d] - tay_0[ord_d]
        tot += 8 * (b2k / mp.mpf(2 * k)) * df / (N_mp ** (2 * k - 2))
    return tot


def verify_closed_form_s2_integrals_and_em1_identity():
    """Verify all 9 closed-form S^2 continuum integrals and the explicit K=1 EM endpoint coefficient to < 1e-42."""
    X_t = mp.mpf("2.5")
    dy2 = mp.mpf("0.005")
    N_t = mp.mpf(100)

    cases = [
        ("I0", lambda y: (2 + y) * mp.exp(y), lambda X: (X + 1) * mp.exp(X) - 1, lambda y: (3 + y) * mp.exp(y)),
        ("I1", lambda y: y * (2 + y) * mp.exp(y), lambda X: (X * X) * mp.exp(X), lambda y: (2 + 4 * y + y * y) * mp.exp(y)),
        (
            "I2",
            lambda y: (y * y) * (2 + y) * mp.exp(y),
            lambda X: (X ** 3 - X * X + 2 * X - 2) * mp.exp(X) + 2,
            lambda y: y * (4 + 5 * y + y * y) * mp.exp(y),
        ),
        (
            "J_stat",
            lambda y: y * (1 + y) * mp.exp(y),
            lambda X: (X * X - X + 1) * mp.exp(X) - 1,
            lambda y: (1 + 3 * y + y * y) * mp.exp(y),
        ),
        ("K1", lambda y: y / (y + dy2), lambda X: X - dy2 * mp.log(1 + X / dy2), lambda y: dy2 / ((y + dy2) ** 2)),
        (
            "K2",
            lambda y: (y * y) / ((y + dy2) ** 2),
            lambda X: X - 2 * dy2 * mp.log(1 + X / dy2) + dy2 * X / (X + dy2),
            lambda y: 2 * dy2 * y / ((y + dy2) ** 3),
        ),
        ("M0", mp.exp, lambda X: mp.exp(X) - 1, mp.exp),
        ("M1", lambda y: y * mp.exp(y), lambda X: (X - 1) * mp.exp(X) + 1, lambda y: (1 + y) * mp.exp(y)),
        ("M2", lambda y: y * y * mp.exp(y), lambda X: (X * X - 2 * X + 2) * mp.exp(X) - 2, lambda y: y * (2 + y) * mp.exp(y)),
    ]

    max_int_err = 0.0
    max_em1_err = 0.0
    for name, h_fn, int_fn, hp_fn in cases:
        num_q = mp.quad(h_fn, [0, X_t])
        err_q = float(abs(num_q - int_fn(X_t)))
        _check(err_q < 1e-42, f"Closed-form integral {name} mismatch: {err_q}")
        max_int_err = max(max_int_err, err_q)

        em1_taylor = _em_sum_s2_mp(N_t, X_t, h_fn, int_fn, K_terms=1)
        em1_closed = (
            (4 * N_t * N_t / X_t) * int_fn(X_t)
            + (mp.mpf(10) / 3) * (h_fn(mp.mpf(0)) - h_fn(X_t))
            + (mp.mpf(4) / 3) * X_t * hp_fn(X_t)
        )
        err_e1 = float(abs(em1_taylor - em1_closed))
        _check(err_e1 < 1e-42, f"EM K=1 closed-form coefficient mismatch on {name}: {err_e1}")
        max_em1_err = max(max_em1_err, err_e1)

    return {"max_closed_form_integral_err_50dps": max_int_err, "max_em_k1_closed_form_err_50dps": max_em1_err}


def s2_euler_maclaurin_mp(N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, K_terms=4):
    """
    O(1)-cost 50-digit Euler-Maclaurin evaluation of S^2_N for arbitrarily large N
    (e.g. N = 10^3 .. 10^50). K_terms = 0 is the pure continuum Weyl integral;
    K_terms >= 1 includes discrete endpoint & Bernoulli corrections up to N^{-(2*K_terms - 2)}.
    """
    N_mp = mp.mpf(N)
    alp = mp.mpf(str(alpha))
    cf = mp.mpf(str(cF))
    dy2 = alp * mp.mpf(str(d2))
    tcf = alp * cf

    int_Jstat = lambda X: (X * X - X + 1) * mp.exp(X) - 1
    int_K1 = lambda X: X - dy2 * mp.log(1 + X / dy2)
    int_K2 = lambda X: X - 2 * dy2 * mp.log(1 + X / dy2) + dy2 * X / (X + dy2)
    int_I0 = lambda X: (X + 1) * mp.exp(X) - 1
    int_I1 = lambda X: (X * X) * mp.exp(X)
    int_I2 = lambda X: (X ** 3 - X * X + 2 * X - 2) * mp.exp(X) + 2

    int_M0 = lambda X: mp.exp(X) - 1
    int_M1 = lambda X: (X - 1) * mp.exp(X) + 1
    int_M2 = lambda X: (X * X - 2 * X + 2) * mp.exp(X) - 2

    h_Jstat = lambda y: y * (1 + y) * mp.exp(y)
    h_K1 = lambda y: y / (y + dy2)
    h_K2 = lambda y: (y * y) / ((y + dy2) ** 2)
    h_I0 = lambda y: (2 + y) * mp.exp(y)
    h_I1 = lambda y: y * (2 + y) * mp.exp(y)
    h_I2 = lambda y: (y * y) * (2 + y) * mp.exp(y)

    w0 = mp.lambertw(tcf * N_mp)
    X_init = w0 + (1 - dy2 * mp.log(w0 / dy2)) / (w0 + 1)

    if K_terms == 0:
        stat_0 = lambda X: int_Jstat(X) * mp.exp(-X) - N_mp * tcf * mp.exp(-X) * int_K1(X)
        X_star = mp.findroot(stat_0, X_init)
        I0 = int_I0(X_star)
        I1 = int_I1(X_star)
        I2 = int_I2(X_star)
        Jst = int_Jstat(X_star)
        K1 = int_K1(X_star)
        K2 = int_K2(X_star)
        xi_cs = (I1 * I1) / (I0 * I2)
        xi_breath = (I1 * I1) / (I0 * (I2 + Jst * (K2 / K1)))
        r_star = mp.sqrt(X_star / alp) / N_mp
        pref = 4 * N_mp * N_mp / X_star
        return {
            "X_max": X_star,
            "r_star": r_star,
            "Xi_breath": xi_breath,
            "Xi_CS": xi_cs,
            "M0": pref * int_M0(X_star),
            "M1": pref * int_M1(X_star),
            "M2": pref * int_M2(X_star),
        }

    def stat_em(X):
        emX = mp.exp(-X)
        lhs = _em_sum_s2_mp(N_mp, X, h_Jstat, int_Jstat, K_terms=K_terms) * emX
        rhs = N_mp * tcf * _em_sum_s2_mp(N_mp, X, h_K1, int_K1, K_terms=K_terms) * emX
        return (lhs - rhs) / (4 * N_mp * N_mp)

    X_star = mp.findroot(stat_em, X_init)
    r_star = mp.sqrt(X_star / alp) / N_mp
    s_F2 = _em_sum_s2_mp(N_mp, X_star, h_I0, int_I0, K_terms=K_terms)
    s_yF2 = _em_sum_s2_mp(N_mp, X_star, h_I1, int_I1, K_terms=K_terms)
    s_y2F2 = _em_sum_s2_mp(N_mp, X_star, h_I2, int_I2, K_terms=K_terms)
    s_K2 = _em_sum_s2_mp(N_mp, X_star, h_K2, int_K2, K_terms=K_terms)

    xi_breath = (s_yF2 ** 2) / (s_F2 * (s_y2F2 + N_mp * tcf * s_K2))
    xi_cs = (s_yF2 ** 2) / (s_F2 * s_y2F2)
    M0 = _em_sum_s2_mp(N_mp, X_star, mp.exp, int_M0, K_terms=K_terms)
    M1 = _em_sum_s2_mp(N_mp, X_star, lambda y: y * mp.exp(y), int_M1, K_terms=K_terms)
    M2 = _em_sum_s2_mp(N_mp, X_star, lambda y: y * y * mp.exp(y), int_M2, K_terms=K_terms)

    # Continuum/EM normalized UV action density s_uv = S^{(Lambda_UV)} / (c_F N^2)
    # Using Lambda_UV^2 = X_star / alpha and ln((x + d2)/Lambda_UV^2) = ln((y + dy2)/X_star):
    int_ln = lambda X: (X + dy2) * mp.log((X + dy2) / X) - X - dy2 * mp.log(dy2 / X)
    h_ln = lambda y: mp.log((y + dy2) / X_star)
    s_ln = _em_sum_s2_mp(N_mp, X_star, h_ln, int_ln, K_terms=K_terms)
    S_uv_over_cF_N2 = (M1 / (4 * N_mp * N_mp * tcf * N_mp)) - (s_ln / (4 * N_mp * N_mp))
    return {
        "X_max": X_star,
        "r_star": r_star,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "M0": M0,
        "M1": M1,
        "M2": M2,
        "s_uv_norm_over_cF_N2": S_uv_over_cF_N2,
    }


def s2_fixed_regulator_cubic_xi_mp(X_mp, dy2_mp):
    """
    Shared arbitrary-precision evaluator for the fixed-regulator S^2_inf cubic
    asymptotic expansion:
      Xi_breath(X; dy2) = 1 - 1/X + dy2*(L_d - 1)/X^2
                          + [1 - 2*dy2*(L_d - 1) + dy2^2*(L_d^2 - L_d + 2)] / X^3,
    where L_d = ln(X / dy2). Shared directly between production Lambert-W series
    evaluation and 80-digit scaled-residual verification.
    """
    Ld = mp.log(X_mp / dy2_mp)
    return (
        1
        - 1 / X_mp
        + dy2_mp * (Ld - 1) / (X_mp ** 2)
        + (1 - 2 * dy2_mp * (Ld - 1) + (dy2_mp ** 2) * (Ld * Ld - Ld + 2)) / (X_mp ** 3)
    )


def s2_explicit_lambertw_and_log_series(N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Explicit closed-form Lambert-W and pure-logarithmic L = ln(alpha c_F N) asymptotic approximations."""
    tcf = mp.mpf(str(alpha)) * mp.mpf(str(cF))
    dy2 = mp.mpf(str(alpha)) * mp.mpf(str(d2))
    N_mp = mp.mpf(N)
    z = tcf * N_mp
    W = mp.lambertw(z)
    L = mp.log(z)

    X_W1 = W + (1 - dy2 * mp.log(W / dy2)) / (W + 1)
    Xi_W2 = 1 - 1 / W + (dy2 * mp.log(W / dy2) - dy2) / (W * W)
    Xi_X3 = s2_fixed_regulator_cubic_xi_mp(X_W1, dy2)
    Xi_CS_X4 = 1 - 1 / (X_W1 ** 2) + 3 / (X_W1 ** 4)

    X_L2 = L - mp.log(L) + (mp.log(L) + 1 - dy2 * mp.log(L / dy2)) / L
    Xi_L2 = 1 - 1 / L - (mp.log(L) - dy2 * mp.log(L / dy2) + dy2) / (L * L)

    return {
        "W0": float(W),
        "L": float(L),
        "X_lambertw_2term": float(X_W1),
        "X_log_2term": float(X_L2),
        "Xi_breath_lambertw_2term": float(Xi_W2),
        "Xi_breath_X3_at_XW1": float(Xi_X3),
        "Xi_breath_log_2term": float(Xi_L2),
        "Xi_CS_X4_at_XW1": float(Xi_CS_X4),
    }


def verify_s2_fixed_regulator_cubic_asymptotic_mp(dy2_val=0.005):
    """
    80-digit scaled-residual verification of the shared production evaluator
    s2_fixed_regulator_cubic_xi_mp(X, dy2):
      Xi_breath(X; dy2) = 1 - 1/X + dy2*(L_d - 1)/X^2
                          + [1 - 2*dy2*(L_d - 1) + dy2^2*(L_d^2 - L_d + 2)] / X^3
                          + O(L_d^3 / X^4),   L_d = ln(X / dy2),
    proving X^3 |Xi_exact - Xi_cubic| -> 0 while omitting dy2^2*(L_d^2 - L_d + 2)/X^3
    leaves a non-vanishing O(dy2^2 L_d^2) residual.
    """
    rows = []
    with mp.workdps(80):
        dy2 = mp.mpf(str(dy2_val))
        for X_int in (10_000, 1_000_000, 1_000_000_000):
            X = mp.mpf(X_int)
            # Scale-free exact continuum S^2_inf evaluation (multiply moments by e^{-X})
            emX = mp.exp(-X)
            I0_s = (X + 1) - emX
            I1_s = X * X
            I2_s = (X ** 3 - X * X + 2 * X - 2) + 2 * emX
            J_s = (X * X - X + 1) - emX
            K1 = X - dy2 * mp.log(1 + X / dy2)
            K2 = X - 2 * dy2 * mp.log(1 + X / dy2) + dy2 * X / (X + dy2)
            xi_ex = (I1_s ** 2) / (I0_s * (I2_s + J_s * (K2 / K1)))

            Ld = mp.log(X / dy2)
            quad_reg_coeff = (dy2 ** 2) * (Ld * Ld - Ld + 2)
            xi_full_x3 = s2_fixed_regulator_cubic_xi_mp(X, dy2)
            xi_omitted_x3 = (
                1
                - 1 / X
                + dy2 * (Ld - 1) / (X ** 2)
                + (1 - 2 * dy2 * (Ld - 1)) / (X ** 3)
            )
            _check(
                abs((X ** 3) * (xi_full_x3 - xi_omitted_x3) - quad_reg_coeff) < mp.mpf("1e-45"),
                "Shared production cubic evaluator missing exact dy2^2*(L_d^2 - L_d + 2)/X^3 contribution",
            )
            scaled_x3_err_full = float((X ** 3) * abs(xi_ex - xi_full_x3))
            scaled_x3_err_omitted = float((X ** 3) * abs(xi_ex - xi_omitted_x3))
            rows.append({
                "X": int(X_int),
                "X3_times_abs_err_full_cubic": scaled_x3_err_full,
                "X3_times_abs_err_without_dy2_sq_term": scaled_x3_err_omitted,
                "predicted_dy2_sq_coeff": float(quad_reg_coeff),
            })
    _check(
        rows[0]["X3_times_abs_err_full_cubic"]
        > rows[1]["X3_times_abs_err_full_cubic"]
        > rows[2]["X3_times_abs_err_full_cubic"],
        "X^3-scaled residual of full S^2 cubic expansion did not decay monotonically",
    )
    _check(rows[1]["X3_times_abs_err_full_cubic"] < 2e-4 and rows[2]["X3_times_abs_err_full_cubic"] < 4e-7,
           f"Full S^2 cubic expansion X^3-scaled residual failed O(L^3/X) decay: {rows}")
    _check(rows[2]["X3_times_abs_err_without_dy2_sq_term"] > 1e-2,
           "Sensitivity check failed: omitting dy2^2(L^2-L+2)/X^3 must leave > 1e-2 X^3-scaled error at X=10^9")
    return rows


# =============================================================================
# 2. Universal Continuum Scaling Law, 8 Geometry Families & UV Action Positivity
# =============================================================================

_GL64_NODES, _GL64_WEIGHTS = np.polynomial.legendre.leggauss(64)
_GL128_NODES, _GL128_WEIGHTS = np.polynomial.legendre.leggauss(128)


def _gl64_panel_quad(fn_vec, panels):
    """Deterministic warning-free multi-panel 64-pt Gauss-Legendre quadrature."""
    tot = 0.0
    for a, b in zip(panels[:-1], panels[1:]):
        half = 0.5 * (b - a)
        mid = 0.5 * (a + b)
        pts = mid + half * _GL64_NODES
        tot += half * float(np.sum(_GL64_WEIGHTS * fn_vec(pts)))
    return tot


def _beta_E_ln_u_plus_td2_gl64(a_f, g_f, td2_f):
    """Deterministic 3-panel 64-pt Gauss-Legendre evaluation of E[ln(u + td2)] under Beta(a, g) via u = sin^2(theta)."""
    beta_norm = float(mp.beta(mp.mpf(str(a_f)), mp.mpf(str(g_f))))
    p1 = min(0.08, max(1e-4, 2.0 * math.sqrt(max(td2_f, 1e-12))))
    panels = [0.0, p1, 0.35, 0.5 * math.pi]

    def _fn(th):
        s = np.sin(th)
        c = np.cos(th)
        return (2.0 / beta_norm) * (s ** (2.0 * a_f - 1.0)) * (c ** (2.0 * g_f - 1.0)) * np.log(s * s + td2_f)

    return _gl64_panel_quad(_fn, panels)


def beta_family_exact_mp(X_val, alpha_ir, gamma_edge, dy2_val=0.0, include_action=True, R_F_override=None):
    """
    Exact 50-digit continuum evaluation for Beta(alpha_ir, gamma_edge) squared-eigenvalue
    density on u in [0, 1]:
      rho_tilde(u) = u^{alpha_ir - 1} (1 - u)^{gamma_edge - 1} / B(alpha_ir, gamma_edge).
    Note: dy2_val denotes delta_y^2 = X_* * tilde_delta^2 (so y / (y + dy2_val) = u / (u + td2)).
    """
    X = mp.mpf(str(X_val))
    a = mp.mpf(str(alpha_ir))
    g = mp.mpf(str(gamma_edge))
    dy2 = mp.mpf(str(dy2_val))
    ab = a + g

    def E_up_exp(m):
        poch_ratio = mp.rf(a, m) / mp.rf(ab, m)
        return poch_ratio * mp.hyp1f1(a + m, ab + m, X)

    e0 = E_up_exp(0)
    e1 = E_up_exp(1)
    e2 = E_up_exp(2)
    e3 = E_up_exp(3)

    I0 = 2 * e0 + X * e1
    I1 = 2 * X * e1 + (X ** 2) * e2
    I2 = 2 * (X ** 2) * e2 + (X ** 3) * e3
    J_stat = X * e1 + (X ** 2) * e2
    M1_norm = X * e1  # E[Y e^Y]

    if dy2 == 0:
        R_F = mp.mpf(1)
        K1 = mp.mpf(1)
        lambda_F = J_stat
        E_ln_u_plus_td2 = (mp.psi(0, a) - mp.psi(0, ab)) if include_action else mp.mpf(0)
    else:
        z = -X / dy2
        K1 = (X / dy2) * (a / ab) * mp.hyp2f1(1, a + 1, ab + 1, z)
        K2 = ((X / dy2) ** 2) * (a * (a + 1) / (ab * (ab + 1))) * mp.hyp2f1(2, a + 2, ab + 2, z)
        R_F = K2 / K1
        lambda_F = J_stat / K1
        td2 = dy2 / X
        E_ln_u_plus_td2 = (
            mp.mpf(_beta_E_ln_u_plus_td2_gl64(float(a), float(g), float(td2))) if include_action else mp.mpf(0)
        )

    if R_F_override is not None:
        R_F = mp.mpf(str(R_F_override))

    xi_cs = (I1 ** 2) / (I0 * I2)
    xi_breath = (I1 ** 2) / (I0 * (I2 + R_F * J_stat))

    # Normalized action densities S / (c_F N^2) at stationarity lambda_F = J_stat / K1:
    # Bosonic density S_B / (c_F N^2) = E[Y e^Y] / lambda_F
    s_bos = M1_norm / lambda_F
    td2_eff = dy2 / X if X > 0 else mp.mpf(0)
    s_uv_norm = s_bos - E_ln_u_plus_td2
    s_uv_plus_d2 = s_bos - (E_ln_u_plus_td2 - mp.log(1 + td2_eff))
    s_bare_alpha1 = s_uv_norm - mp.log(X)

    # Probability master identity check in continuum
    mu_Y = I1 / I0
    ey2 = I2 / I0
    ey_rat = J_stat / I0
    xi_prob = (mu_Y ** 2) / (ey2 + R_F * ey_rat)

    return {
        "X_max": X,
        "alpha_ir": a,
        "gamma": g,
        "dy2": dy2,
        "E_u": a / ab,
        "td2": td2_eff,
        "lambda_F": lambda_F,
        "R_F": R_F,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "Xi_prob_diff": abs(xi_breath - xi_prob),
        "s_bare_alpha1_over_cF_N2": s_bare_alpha1,
        "s_uv_norm_over_cF_N2": s_uv_norm,
        "s_uv_plus_d2_over_cF_N2": s_uv_plus_d2,
    }


def universal_edge_asymptotic_mp(X_val, gamma_edge, a1_slope, R_F_val=1.0):
    """
    Universal large-X boundary-layer asymptotic formulas for ANY spectral density
    with upper-edge behavior rho_tilde(1 - v) = C_gamma * v^{gamma - 1} * [1 + a_1 v + O(v^2)]
    and d_F := 1 - R_F:
      Xi_CS(X)     = 1 - gamma / X^2 - 2 * gamma * (gamma + a_1 - 1) / X^3 + O(X^{-4}),
      Xi_breath(X) = 1 - 1/X - 2*(gamma - 1)/X^2 - [3*gamma^2 + 3*(a_1 - 3)*gamma + 5]/X^3
                     + d_F / X + [(gamma - 3)*d_F + d_F^2] / X^2
                     + [(gamma^2 + (a_1 - 9)*gamma + 9)*d_F + (2*gamma - 5)*d_F^2 + d_F^3] / X^3
                     + O(X^{-4}).
    """
    X = mp.mpf(str(X_val))
    g = mp.mpf(str(gamma_edge))
    a1 = mp.mpf(str(a1_slope))
    dF = 1 - mp.mpf(str(R_F_val))

    xi_cs_asym = 1 - g / (X ** 2) - 2 * g * (g + a1 - 1) / (X ** 3)
    xi_br_asym = (
        1
        - 1 / X
        - 2 * (g - 1) / (X ** 2)
        - (3 * g * g + 3 * (a1 - 3) * g + 5) / (X ** 3)
        + dF / X
        + ((g - 3) * dF + dF * dF) / (X ** 2)
        + ((g * g + (a1 - 9) * g + 9) * dF + (2 * g - 5) * (dF ** 2) + (dF ** 3)) / (X ** 3)
    )
    return xi_br_asym, xi_cs_asym


def torus_td_bessel_exact(X_val, d, dy2_val=0.0):
    """
    Exact continuum d-torus T^d Brillouin-zone evaluation for D^2(k) = sum_{mu=1}^d sin^2(k_mu),
    u(k) = D^2(k) / d in [0, 1], via exact Bessel factorization:
      E[exp(beta * u)] = [exp(beta / (2d)) I_0(beta / (2d))]^d.
    Uses deterministic fixed-panel Gauss-Legendre quadrature for Schwinger proper-time integrals
    when dy2_val > 0 (zero QUADPACK warnings, 15-digit accuracy).
    """
    X = float(X_val)
    d_f = float(d)
    dy2 = float(dy2_val)

    z = X / (2.0 * d_f)
    if z == 0.0:
        r = 0.0
        rp = 0.5
        rpp = 0.0
    else:
        r = float(i1e(z) / i0e(z))
        rp = 1.0 - r / z - r * r
        rpp = -rp / z + r / (z * z) - 2.0 * r * rp

    k1 = 0.5 * (1.0 + r)
    k2 = rp / (4.0 * d_f)
    k3 = rpp / (8.0 * d_f * d_f)

    m0 = 1.0
    m1 = k1
    m2 = k2 + k1 * k1
    m3 = k3 + 3.0 * k2 * k1 + (k1 ** 3)

    I0_s = 2.0 * m0 + X * m1
    I1_s = 2.0 * X * m1 + (X ** 2) * m2
    I2_s = 2.0 * (X ** 2) * m2 + (X ** 3) * m3
    J_stat_s = X * m1 + (X ** 2) * m2
    M1_s = X * m1

    td2 = dy2 / X if X > 0.0 else 0.0
    if dy2 == 0.0:
        R_F = 1.0
        K1 = 1.0
        # Exact Frullani integral for E[-ln u] on T^d (u in [0, 1]):
        # -ln u = int_0^inf (e^{-t u} - e^{-t}) / t dt
        # => E[-ln u] = int_0^inf ([i0e(t/(2d))]^d - e^{-t}) / t dt > 0,
        # with 3-term Bessel asymptotic tail [i0e(t/(2d))]^d = (d/(pi t))^{d/2} [1 + d^2/(4 t) + d^3(d+8)/(32 t^2) + O(t^{-3})]:
        panels_ln = [0.0, 0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0]
        e_neg_ln_u = _gl64_panel_quad(
            lambda t: ((i0e(t / (2.0 * d_f)) ** d) - np.exp(-t)) / t,
            panels_ln,
        )
        t_max = panels_ln[-1]
        c_tail = (d_f / math.pi) ** (0.5 * d_f)
        hd_f = 0.5 * d_f
        e_neg_ln_u += c_tail * (
            1.0 / (hd_f * (t_max ** hd_f))
            + (d_f * d_f / 4.0) / ((hd_f + 1.0) * (t_max ** (hd_f + 1.0)))
            + ((d_f ** 3) * (d_f + 8.0) / 32.0) / ((hd_f + 2.0) * (t_max ** (hd_f + 2.0)))
        )
        E_ln_u_plus_td2 = -e_neg_ln_u
    else:
        c_arg = X / (2.0 * d_f * dy2)
        s1 = min(0.5, 1.0 / max(c_arg, 1.0))
        panels_s = [0.0, s1, 1.0, 3.0, 8.0, 20.0, 45.0, 85.0]
        i_k1 = _gl64_panel_quad(lambda s: np.exp(-s) * (i0e(c_arg * s) ** d), panels_s)
        i_k2 = _gl64_panel_quad(lambda s: (2.0 - s) * np.exp(-s) * (i0e(c_arg * s) ** d), panels_s)
        K1 = 1.0 - i_k1
        K2 = 1.0 - i_k2
        R_F = K2 / K1
        # Frullani identity for E[ln(u + td2)]:
        # -ln(u + td2) = int_0^inf (e^{-t(u + td2)} - e^{-t}) / t dt
        panels_td = [0.0, 0.25, 1.0, 4.0, 16.0, 64.0, min(256.0, 80.0 / max(td2, 1e-3))]
        if panels_td[-1] <= panels_td[-2]:
            panels_td = [0.0, 0.25, 1.0, 4.0, 16.0, 80.0 / max(td2, 1e-3)]
        t_hi = max(panels_td[-1], 80.0 / max(td2, 1e-6))
        if t_hi > panels_td[-1]:
            panels_td.append(min(t_hi, 2000.0))
            if t_hi > 2000.0:
                panels_td.append(min(t_hi, 20000.0))
                if t_hi > 20000.0:
                    panels_td.append(t_hi)
        e_neg_ln = _gl64_panel_quad(
            lambda t: (np.exp(-td2 * t) * (i0e(t / (2.0 * d_f)) ** d) - np.exp(-t)) / t,
            panels_td,
        )
        E_ln_u_plus_td2 = -e_neg_ln

    xi_cs = (I1_s ** 2) / (I0_s * I2_s)
    xi_breath = (I1_s ** 2) / (I0_s * (I2_s + R_F * J_stat_s))
    log_ZX = d_f * (X / d_f + math.log(float(i0e(z))))
    lambda_F = math.exp(log_ZX) * J_stat_s / K1 if log_ZX < 650.0 else float("inf")

    # s_bos = E[Y e^Y] / lambda_F = (Z(X) * M1_s) / (Z(X) * J_stat_s / K1) = K1 * M1_s / J_stat_s (scale-free!)
    s_bos = K1 * M1_s / J_stat_s if J_stat_s > 0.0 else 0.0
    s_uv_norm = s_bos - E_ln_u_plus_td2
    s_uv_plus_d2 = s_bos - (E_ln_u_plus_td2 - math.log(1.0 + td2))
    s_bare_alpha1 = s_uv_norm - math.log(X) if X > 0.0 else float("inf")

    xi_prob = ((I1_s / I0_s) ** 2) / ((I2_s / I0_s) + R_F * (J_stat_s / I0_s))

    return {
        "d": int(d),
        "gamma_van_hove": 0.5 * d_f,
        "a1_van_hove": 0.5 * d_f,
        "X_max": X,
        "dy2": dy2,
        "E_u": 0.5,
        "td2": td2,
        "R_F": R_F,
        "lambda_F": lambda_F,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "Xi_prob_diff": abs(xi_breath - xi_prob),
        "s_bare_alpha1_over_cF_N2": s_bare_alpha1,
        "s_uv_norm_over_cF_N2": s_uv_norm,
        "s_uv_plus_d2_over_cF_N2": s_uv_plus_d2,
    }


def marchenko_pastur_exact(X_val, q_aspect, dy2_val=0.0):
    """
    Exact Marchenko-Pastur evaluation for aspect ratio q in (0, 1] on u in [u_-, 1],
    u_- = ((1 - sqrt(q)) / (1 + sqrt(q)))^2. For q = 1, reduces identically to Beta(1/2, 3/2).
    """
    if abs(q_aspect - 1.0) < 1e-15:
        res = beta_family_exact_mp(X_val, 0.5, 1.5, dy2_val)
        return {
            "q": 1.0,
            "gamma": 1.5,
            "X_max": float(X_val),
            "dy2": float(dy2_val),
            "E_u": float(res["E_u"]),
            "td2": float(res["td2"]),
            "R_F": float(res["R_F"]),
            "lambda_F": float(res["lambda_F"]) if res["lambda_F"] < mp.mpf("1e300") else float("inf"),
            "Xi_breath": float(res["Xi_breath"]),
            "Xi_CS": float(res["Xi_CS"]),
            "Xi_prob_diff": float(res["Xi_prob_diff"]),
            "s_bare_alpha1_over_cF_N2": float(res["s_bare_alpha1_over_cF_N2"]),
            "s_uv_norm_over_cF_N2": float(res["s_uv_norm_over_cF_N2"]),
            "s_uv_plus_d2_over_cF_N2": float(res["s_uv_plus_d2_over_cF_N2"]),
        }

    X = float(X_val)
    q = float(q_aspect)
    dy2 = float(dy2_val)
    sq = math.sqrt(q)
    u_min = ((1.0 - sq) / (1.0 + sq)) ** 2
    pref = ((1.0 + sq) ** 2) / (2.0 * math.pi * q)
    span = 1.0 - u_min

    def _int_mp(g_u):
        th_pts = 0.25 * math.pi * (_GL128_NODES + 1.0)
        s = np.sin(th_pts)
        c = np.cos(th_pts)
        u = u_min + span * s * s
        integrand = pref * (2.0 * span * span * s * s * c * c / u) * g_u(u)
        return float(0.25 * math.pi * np.sum(_GL128_WEIGHTS * integrand))

    norm_chk = _int_mp(lambda u: np.ones_like(u))
    _check(abs(norm_chk - 1.0) < 1e-14, f"MP normalization failed at q={q}: {norm_chk}")

    I0_s = _int_mp(lambda u: (2.0 + X * u) * np.exp(X * (u - 1.0)))
    I1_s = _int_mp(lambda u: (X * u) * (2.0 + X * u) * np.exp(X * (u - 1.0)))
    I2_s = _int_mp(lambda u: ((X * u) ** 2) * (2.0 + X * u) * np.exp(X * (u - 1.0)))
    Jst_s = _int_mp(lambda u: (X * u) * (1.0 + X * u) * np.exp(X * (u - 1.0)))
    M1_s = _int_mp(lambda u: (X * u) * np.exp(X * (u - 1.0)))

    td2 = dy2 / X if X > 0.0 else 0.0
    if dy2 == 0.0:
        R_F = 1.0
        K1 = 1.0
    else:
        K1 = _int_mp(lambda u: (X * u) / (X * u + dy2))
        K2 = _int_mp(lambda u: ((X * u) ** 2) / ((X * u + dy2) ** 2))
        R_F = K2 / K1

    # Since u_min > 0 for q < 1, ln(u + td2) is analytic on [u_min, 1]!
    E_ln_u_plus_td2 = _int_mp(lambda u: np.log(u + td2))

    xi_cs = (I1_s ** 2) / (I0_s * I2_s)
    xi_breath = (I1_s ** 2) / (I0_s * (I2_s + R_F * Jst_s))
    lambda_F = (math.exp(X) * Jst_s / K1) if X < 650.0 else float("inf")

    s_bos = K1 * M1_s / Jst_s
    s_uv_norm = s_bos - E_ln_u_plus_td2
    s_uv_plus_d2 = s_bos - (E_ln_u_plus_td2 - math.log(1.0 + td2))
    s_bare_alpha1 = s_uv_norm - math.log(X)
    xi_prob = ((I1_s / I0_s) ** 2) / ((I2_s / I0_s) + R_F * (Jst_s / I0_s))

    E_u_val = _int_mp(lambda u: u)
    return {
        "q": q,
        "gamma": 1.5,
        "X_max": X,
        "dy2": dy2,
        "E_u": E_u_val,
        "td2": td2,
        "R_F": R_F,
        "lambda_F": lambda_F,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "Xi_prob_diff": abs(xi_breath - xi_prob),
        "s_bare_alpha1_over_cF_N2": s_bare_alpha1,
        "s_uv_norm_over_cF_N2": s_uv_norm,
        "s_uv_plus_d2_over_cF_N2": s_uv_plus_d2,
    }


def round_sd_discrete_dirac(d, L_max, X_val, dy2_val=0.0):
    """
    Exact discrete Dirac spectrum on round d-sphere S^d truncated at angular level l = 0..L_max
    (Camporesi-Higuchi 1996 / Bar 1996): |lambda_l| = l + d/2, m_l proportional to binom(l + d - 1, l).
    """
    ell = np.arange(L_max + 1, dtype=np.float64)
    lam = ell + 0.5 * float(d)
    u = (lam / lam[-1]) ** 2
    mult = np.empty(L_max + 1, dtype=np.float64)
    mult[0] = 1.0
    for l_i in range(1, L_max + 1):
        mult[l_i] = mult[l_i - 1] * float(l_i + d - 1) / float(l_i)
    mult /= np.sum(mult)

    X = float(X_val)
    dy2 = float(dy2_val)
    y = X * u
    eb = np.exp(y - X)
    I0_s = float(np.sum(mult * (2.0 + y) * eb))
    I1_s = float(np.sum(mult * y * (2.0 + y) * eb))
    I2_s = float(np.sum(mult * y * y * (2.0 + y) * eb))
    Jst_s = float(np.sum(mult * y * (1.0 + y) * eb))
    K1 = 1.0 if dy2 == 0.0 else float(np.sum(mult * y / (y + dy2)))
    K2 = 1.0 if dy2 == 0.0 else float(np.sum(mult * y * y / ((y + dy2) ** 2)))
    R_F = K2 / K1
    return {
        "d": int(d),
        "L_max": int(L_max),
        "X_max": X,
        "Xi_breath": (I1_s ** 2) / (I0_s * (I2_s + R_F * Jst_s)),
        "Xi_CS": (I1_s ** 2) / (I0_s * I2_s),
    }


# =============================================================================
# 3. Exact Continuum Gamma Duality & d = 4 Pole No-Go for Decaying f(x) = x e^{-ax}
# =============================================================================

def decaying_continuum_gamma_analysis():
    """
    Exact analytic Gamma-function evaluation of the decaying continuum spectral action
    f(x) = x e^{-alpha x} (f(0) = 0, dimensionless M_0 := alpha f(0) = 0) and Paper XIX's
    shifted kernel f_1(x) = (1 + alpha x)/alpha * e^{-alpha x} (f_1(0) = 1/alpha,
    M_0 := alpha f_1(0) = 1) on unbounded d-dimensional Weyl space (lambda in [0, inf),
    zero UV cutoff) across d in {1, 2, 3, 4, 6, 8, 12}. For the p = 4 stabilization check,
    the effective radial action models stabilization by a finite homogeneous counterterm
    c_4 exp(4 s) independent of the uniform Higgs shift eps = phi^2 (an unregularized
    continuum Tr(D^4) diverges on unbounded Weyl space).
    """
    # With A(e) = Gamma(d/2)(1+d/2+e) exp(-e)/2, stationarity of
    # exp(-ds) A(e) + c_p exp(ps) gives p*c_p=d*A(0), S_ss=d(d+p)*A(0).
    # Hence S_se^2/(S_ee*S_ss) = d^3/((d-2)(d+2)(d+p)).
    powers = []
    for dim in (3, 4, 6, 8, 12):
        h = mp.mpf(dim)/2
        for power in (2, 3, 4, 6, 8):
            cp = dim * mp.gamma(h)*(1+h)/(2*power)

            def potential(s, e):
                return mp.gamma(h)*(1+h+e)*mp.exp(-dim*s-e)/2 + cp*mp.exp(power*s)

            def deriv(i, j):
                return mp.diff(potential, (0, 0), (i, j))

            xi = deriv(1, 1)**2 / (deriv(2, 0)*deriv(0, 2))
            target = mp.mpf(dim)**3 / ((dim-2)*(dim+2)*(dim+power))
            _check(abs(deriv(1, 0)) < 1e-40 and abs(xi-target) < 1e-40,
                   f"Counterterm mismatch d={dim}, p={power}")
            powers.append(dict(d=dim, p=power, Xi=float(xi)))
    window = [16/(3*y)-4 for y in (0.72, 0.349)]
    _check([round(v, 2) for v in window] == [3.41, 11.28], "Power window")
    # 3a. Direct verification of the d = 4 integration-by-parts identity:
    #     int_0^inf x * g''(x) dx = [x g'(x) - g(x)]_0^inf = g(0)
    ibp_checks = []
    for kname, g_fn, g2_fn, g0_exact in (
        ("bare_f_xe_minus_x", lambda x: x * mp.exp(-x), lambda x: (x - 2) * mp.exp(-x), mp.mpf(0)),
        ("shifted_PaperXIX_f1", lambda x: (1 + x) * mp.exp(-x), lambda x: (x - 1) * mp.exp(-x), mp.mpf(1)),
        ("gaussian_e_minus_x", mp.exp, mp.exp, mp.mpf(1)),
    ):
        if kname == "gaussian_e_minus_x":
            val_q = mp.quad(lambda u: 2 * (u ** 3) * mp.exp(-u * u), [0, mp.inf])
        else:
            val_q = mp.quad(lambda u: 2 * (u ** 3) * g2_fn(u * u), [0, mp.inf])
        err_ibp = float(abs(val_q - g0_exact))
        _check(err_ibp < 1e-42, f"d=4 IBP boundary identity failed for {kname}: {err_ibp}")
        ibp_checks.append({"kernel": kname, "g_at_zero": float(g0_exact), "quad_50dps_err": err_ibp})

    # 3b. Direct 2D variational derivative check at d = 4 for Paper XIX f_1(x) + Tr(D^4) (p=4) stabilization:
    #     S_eff(s, eps) = int_0^inf lam^3 f_1(e^{2s} lam^2 + eps) dlam + c_4 e^{4s},
    #     with stationarity dS_eff/ds(0, 0) = 0 => 4 c_4 = 4 A_0 => c_4 = A_0, where
    #     A_0 = int_0^inf lam^3 (1 + lam^2) e^{-lam^2} dlam = (1/2) * (1 + 2) * Gamma(2) = 3/2.
    c4_stab = mp.mpf("1.5")
    S_eff_d4 = lambda s, eps: (
        mp.exp(-4 * s) * (1 + 2 + eps) * mp.exp(-eps) / 2 + c4_stab * mp.exp(4 * s)
    )
    # Cross-check S_eff_d4 closed-form integral against direct quadrature at test (s, eps)
    s_t, e_t = mp.mpf("0.07"), mp.mpf("0.03")
    q_d4 = mp.quad(lambda lam: (lam ** 3) * (1 + mp.exp(2 * s_t) * lam * lam + e_t) * mp.exp(-(mp.exp(2 * s_t) * lam * lam + e_t)), [0, mp.inf]) + c4_stab * mp.exp(4 * s_t)
    _check(float(abs(q_d4 - S_eff_d4(s_t, e_t))) < 1e-42, "d=4 S_eff(s, eps) closed-form integral mismatch")
    dS_ds_0 = mp.diff(lambda s: S_eff_d4(s, mp.mpf(0)), mp.mpf(0))
    S_ss_0 = mp.diff(lambda s: S_eff_d4(s, mp.mpf(0)), mp.mpf(0), 2)
    S_ee_0 = mp.diff(lambda e: S_eff_d4(mp.mpf(0), e), mp.mpf(0), 2)
    S_se_0 = mp.diff(lambda s: mp.diff(lambda e: S_eff_d4(s, e), mp.mpf(0)), mp.mpf(0))
    xi_d4_p4_var = (S_se_0 ** 2) / (S_ee_0 * S_ss_0)
    err_d4_p4_var = float(abs(xi_d4_p4_var - mp.mpf(2) / 3))
    _check(float(abs(dS_ds_0)) < 1e-42 and err_d4_p4_var < 1e-40, f"d=4 2D variational Xi=2/3 check failed: {err_d4_p4_var}")

    dims = [1, 2, 3, 4, 6, 8, 12]
    records = []
    for d in dims:
        hd = mp.mpf(d) / 2
        g_hd = mp.gamma(hd)

        m0_an = ((mp.mpf(d) - 4) / 2) * g_hd
        m1_an = (mp.mpf(d) * (mp.mpf(d) - 2) / 4) * g_hd
        m2_an = ((mp.mpf(d) ** 2) * (mp.mpf(d) + 2) / 8) * g_hd
        jstat_an = -(mp.mpf(d) ** 2 / 4) * g_hd
        _check(jstat_an < 0, f"Expected strictly negative bosonic radial slope at d={d}")

        m0_num = mp.quad(lambda u: 2 * (u ** (d - 1)) * (u * u - 2) * mp.exp(-u * u), [0, mp.inf])
        m1_num = mp.quad(lambda u: 2 * (u ** (d + 1)) * (u * u - 2) * mp.exp(-u * u), [0, mp.inf])
        m2_num = mp.quad(lambda u: 2 * (u ** (d + 3)) * (u * u - 2) * mp.exp(-u * u), [0, mp.inf])
        jstat_num = mp.quad(lambda u: 2 * (u ** (d + 1)) * (1 - u * u) * mp.exp(-u * u), [0, mp.inf])

        err_max_bare = float(
            max(abs(m0_an - m0_num), abs(m1_an - m1_num), abs(m2_an - m2_num), abs(jstat_an - jstat_num))
        )
        _check(err_max_bare < 1e-25, f"Decaying Gamma integral mismatch at d={d}: {err_max_bare}")

        if d == 4:
            xi_cs_bare = None
            xi_bos_curv_bare = None
            rat_str = "POLE (4/0)"
            bare_status = "SINGULAR_POLE_O2_EQUALS_ZERO_M0_NO_GO"
            _check(m0_an == 0 and m1_an == 2 * g_hd, "d=4 pole numerator/denominator check failed")
        else:
            frac_cs = Fraction((d - 2) ** 2, (d - 4) * (d + 2))
            frac_bc = Fraction((d - 2) ** 2, d * (d - 4))
            xi_cs_mp = mp.mpf(frac_cs.numerator) / mp.mpf(frac_cs.denominator)
            xi_bc_mp = mp.mpf(frac_bc.numerator) / mp.mpf(frac_bc.denominator)
            _check(float(abs(xi_cs_mp - (m1_an ** 2) / (m0_an * m2_an))) < 1e-42, f"Xi_CS_bare ratio mismatch d={d}")
            _check(
                float(abs(xi_bc_mp - (m1_an ** 2) / ((m0_an / 2) * (mp.mpf(d) ** 3 / 4 * g_hd)))) < 1e-42,
                f"Xi_bos_curv_bare ratio mismatch d={d}",
            )
            xi_cs_bare = float(xi_cs_mp)
            xi_bos_curv_bare = float(xi_bc_mp)
            rat_str = f"{frac_cs.numerator}/{frac_cs.denominator}"
            if d < 4:
                bare_status = "UNPHYSICAL_NEGATIVE_O2_DENOMINATOR" if d != 2 else "ZERO_NUMERATOR_AND_NEGATIVE_O2"
            elif d == 6:
                bare_status = "DEGENERATE_XI_CS_EQ_1_NONCONVEX_KERNEL"
            else:
                bare_status = "FINITE_POSITIVE_BUT_NO_FERMIONIC_STATIONARITY"

        # Shifted Paper XIX kernel f_1(x) = (1 + alpha x)/alpha * e^{-alpha x}, f_1''(x) = alpha (y - 1) e^{-y}
        m0_f1_an = ((mp.mpf(d) - 2) / 2) * g_hd
        m1_f1_an = ((mp.mpf(d) ** 2) / 4) * g_hd
        m2_f1_an = (mp.mpf(d) * ((mp.mpf(d) + 2) ** 2) / 8) * g_hd
        m0_f1_num = mp.quad(lambda u: 2 * (u ** (d - 1)) * (u * u - 1) * mp.exp(-u * u), [0, mp.inf])
        m1_f1_num = mp.quad(lambda u: 2 * (u ** (d + 1)) * (u * u - 1) * mp.exp(-u * u), [0, mp.inf])
        m2_f1_num = mp.quad(lambda u: 2 * (u ** (d + 3)) * (u * u - 1) * mp.exp(-u * u), [0, mp.inf])
        err_max_f1 = float(max(abs(m0_f1_an - m0_f1_num), abs(m1_f1_an - m1_f1_num), abs(m2_f1_an - m2_f1_num)))
        _check(err_max_f1 < 1e-25, f"Shifted f_1 Gamma integral mismatch at d={d}: {err_max_f1}")

        if d == 2:
            xi_cs_f1 = None
            xi_p4_f1 = None
            rat_cs_f1 = "POLE (8/0)"
            rat_p4_f1 = "POLE (8/0)"
            err_2d_var_p4_d = None
        else:
            fr_cs_f1 = Fraction(d ** 3, (d - 2) * ((d + 2) ** 2))
            fr_p4_f1 = Fraction(d ** 3, (d - 2) * (d + 2) * (d + 4))
            xi_cs_f1_mp = mp.mpf(fr_cs_f1.numerator) / mp.mpf(fr_cs_f1.denominator)
            xi_p4_f1_mp = mp.mpf(fr_p4_f1.numerator) / mp.mpf(fr_p4_f1.denominator)
            _check(float(abs(xi_cs_f1_mp - (m1_f1_an ** 2) / (m0_f1_an * m2_f1_an))) < 1e-42, f"f_1 Xi_CS mismatch d={d}")
            # Direct 2D variational partial-derivative verification across ALL d != 2:
            # S_eff^{(d)}(s, eps) = int_0^inf lam^{d-1} (1 + e^{2s} lam^2 + eps) e^{-(e^{2s} lam^2 + eps)} dlam + c_4^{(d)} e^{4s}
            #                     = (1/2) e^{-d s} Gamma(d/2) (1 + d/2 + eps) e^{-eps} + c_4^{(d)} e^{4s},  4 c_4^{(d)} = d A_0^{(d)}.
            A0_d = mp.mpf("0.5") * g_hd * (1 + hd)
            c4_d = (mp.mpf(d) / 4) * A0_d
            S_eff_d = lambda s, eps, _d=mp.mpf(d), _g=g_hd, _hd=hd, _c4=c4_d: (
                mp.mpf("0.5") * _g * mp.exp(-_d * s) * (1 + _hd + eps) * mp.exp(-eps) + _c4 * mp.exp(4 * s)
            )
            S_ss_d = mp.diff(lambda s: S_eff_d(s, mp.mpf(0)), mp.mpf(0), 2)
            S_ee_d = mp.diff(lambda e: S_eff_d(mp.mpf(0), e), mp.mpf(0), 2)
            S_se_d = mp.diff(lambda s: mp.diff(lambda e: S_eff_d(s, e), mp.mpf(0)), mp.mpf(0))
            err_2d_var_p4_d = float(abs((S_se_d ** 2) / (S_ee_d * S_ss_d) - xi_p4_f1_mp))
            _check(err_2d_var_p4_d < 1e-40, f"2D variational p=4 check failed at d={d}: {err_2d_var_p4_d}")
            xi_cs_f1 = float(xi_cs_f1_mp)
            xi_p4_f1 = float(xi_p4_f1_mp)
            rat_cs_f1 = f"{fr_cs_f1.numerator}/{fr_cs_f1.denominator}"
            rat_p4_f1 = f"{fr_p4_f1.numerator}/{fr_p4_f1.denominator}"

        records.append({
            "d": d,
            "bare_f_xe_minus_ax": {
                "alpha_times_f_at_zero_M0": 0.0,
                "bosonic_radial_slope_over_Gamma_d2": float(-(mp.mpf(d) ** 2) / 4),
                "bosonic_radial_slope_sign": -1,
                "fermionic_stationarity_with_cF_pos": False,
                "I0_over_Gamma_d2": float((mp.mpf(d) - 4) / 2),
                "I1_over_Gamma_d2": float(mp.mpf(d) * (mp.mpf(d) - 2) / 4),
                "I2_over_Gamma_d2": float((mp.mpf(d) ** 2) * (mp.mpf(d) + 2) / 8),
                "quadrature_50dps_max_err": err_max_bare,
                "Xi_CS_nonstationary": xi_cs_bare,
                "Xi_pure_bosonic_d2S_ds2": xi_bos_curv_bare,
                "exact_rational_Xi_CS": rat_str,
                "status": bare_status,
            },
            "shifted_PaperXIX_f1_1_plus_ax_e_minus_ax": {
                "f1_at_zero_times_alpha_M0": 1.0,
                "quadrature_50dps_max_err": err_max_f1,
                "Xi_CS_linear_D2_stabilized": xi_cs_f1,
                "exact_rational_Xi_CS": rat_cs_f1,
                "Xi_D4_stabilized_p4": xi_p4_f1,
                "exact_rational_Xi_D4_p4": rat_p4_f1,
                "variational_2D_p4_err_50dps": err_2d_var_p4_d,
            },
        })

    return {
        "counterterm_powers": powers,
        "d4_power_window": window,
        "bare_ratio_scope": "Non-stationary moment ratio",
        "stabilizer_hypothesis_note": (
            "In the unbounded Weyl continuum, f_1(0) = 1/alpha (dimensionless Taylor moment M_0 := alpha f_1(0) = 1). "
            "The p = 4 calculation models radial stabilization by a finite homogeneous scaling term c_4 exp(4 s) "
            "independent of the uniform Higgs shift eps = phi^2 (an unregularized continuum Tr(D^4) diverges on [0, inf))."
        ),
        "d4_integration_by_parts_boundary_checks": ibp_checks,
        "d4_shifted_f1_2D_variational_p4_err_vs_2_over_3": err_d4_p4_var,
        "dimension_sweep_records": records,
    }


# =============================================================================
# 4. Self-Contained Conserved-Charge 4D O(2) Crystal Engine & Analytic Hessian
# =============================================================================

class SelfContainedO2CrystalEngine:
    """
    100% self-contained conserved-charge C = m + 1/2 > 0 O(2) block Kostant-Dirac
    engine with exact analytic gradient, numerical evaluation of the analytic
    Loewner-Daleckii-Krein (3N - 1) x (3N - 1) Hessian, and full-4N^2 matrix
    reconstruction for Palais symmetric-criticality verification.
    """

    def __init__(self, N):
        self.N = int(N)
        self.blocks_pos = []
        for m in range(0, N):  # C = m + 1/2 > 0; charge conjugation gives exact multiplicity 2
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

            # Precompute sparse derivative triples (row, col, param_idx, coeff) of MC(theta) for analytic Hessian
            t_rows, t_cols, t_pids, t_vals = [], [], [], []
            off_z = N - 1
            off_w = 2 * N - 1
            for a in range(n0):
                ia, ka = int(i0[a]), int(k0[a])
                if ia != ka:
                    t_rows.extend([a, a, a, a])
                    t_cols.extend([a, a, a, a])
                    t_pids.extend([off_w + ia, off_w + ka, off_z + ia, off_z + ka])
                    t_vals.extend([-1.0 + 0.0j, +1.0 + 0.0j, -1.0j, +1.0j])
            for b in range(n1):
                ib, kb = int(i1[b]), int(k1[b])
                rb = n0 + b
                if ib != kb:
                    t_rows.extend([rb, rb, rb, rb])
                    t_cols.extend([rb, rb, rb, rb])
                    t_pids.extend([off_w + ib, off_w + kb, off_z + ib, off_z + kb])
                    t_vals.extend([-1.0 + 0.0j, +1.0 + 0.0j, +1.0j, -1.0j])
            for a_i, b_i, u_i in zip(e1_a, e1_b, e1_u):
                rb = n0 + b_i
                t_rows.extend([rb, a_i])
                t_cols.extend([a_i, rb])
                t_pids.extend([u_i, u_i])
                t_vals.extend([-1.0j, -1.0j])
            for a_i, b_i, u_i in zip(e2_a, e2_b, e2_u):
                rb = n0 + b_i
                t_rows.extend([rb, a_i])
                t_cols.extend([a_i, rb])
                t_pids.extend([u_i, u_i])
                t_vals.extend([+1.0j, +1.0j])

            active_pids, inv_pids = np.unique(np.array(t_pids, dtype=np.int64), return_inverse=True)
            T = len(t_rows)
            S_inc = np.zeros((len(active_pids), T), dtype=np.complex128)
            for t_idx in range(T):
                S_inc[inv_pids[t_idx], t_idx] += t_vals[t_idx]

            self.blocks_pos.append({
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
                "t_rows": np.array(t_rows, dtype=np.int64),
                "t_cols": np.array(t_cols, dtype=np.int64),
                "active_pids": active_pids,
                "S_inc": S_inc,
            })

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
            a, b = blk["e1_a"], n0 + blk["e1_b"]
            val = -1.0j * u[blk["e1_u"]]
            MC[b, a] += val
            MC[a, b] += val
        if len(blk["e2_a"]) > 0:
            a, b = blk["e2_a"], n0 + blk["e2_b"]
            val = +1.0j * u[blk["e2_u"]]
            MC[b, a] += val
            MC[a, b] += val
        return MC

    def theta_to_4_hermitian_matrices(self, theta):
        """
        Embed O(2) parameters theta = (u_{0..N-2}, z_{0..N-1}, w_{0..N-1}) into
        explicit traceless Hermitian N x N matrices (h_1, h_2, h_3, h_4).
        With U_{i, i+1} = u_i, h_1 = (U + U^+) / 2, h_2 = -i (U - U^+) / 2,
        h_3 = diag(z - mean(z)), and h_4 = diag(w - mean(w)), one has
        h_1 + i h_2 = U and h_1 - i h_2 = U^+, matching the exact off-diagonal
        couplings of build_MC.
        """
        N = self.N
        u = theta[: N - 1]
        z = theta[N - 1 : 2 * N - 1] - np.mean(theta[N - 1 : 2 * N - 1])
        w = theta[2 * N - 1 : 3 * N - 1] - np.mean(theta[2 * N - 1 : 3 * N - 1])
        U = np.zeros((N, N), dtype=np.complex128)
        U[np.arange(N - 1), np.arange(1, N)] = u
        h1 = 0.5 * (U + U.conj().T)
        h2 = -0.5j * (U - U.conj().T)
        h3 = np.diag(z).astype(np.complex128)
        h4 = np.diag(w).astype(np.complex128)
        return [h1, h2, h3, h4]

    def eval_S_grad_eigs(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        N = self.N
        u = theta[: N - 1]
        z = theta[N - 1 : 2 * N - 1]
        w = theta[2 * N - 1 : 3 * N - 1]
        gu = np.zeros(N - 1, dtype=np.float64)
        gz = np.zeros(N, dtype=np.float64)
        gw = np.zeros(N, dtype=np.float64)
        S_tot = 0.0
        pos_eigs = []
        for blk in self.blocks_pos:
            n0, n1 = blk["n0"], blk["n1"]
            MC = self.build_MC(blk, u, z, w)
            Hp = MC @ MC.conj().T
            Hp = 0.5 * (Hp + Hp.conj().T)
            ev, U = np.linalg.eigh(Hp)
            ev = np.maximum(ev, 0.0)
            pos_eigs.append(ev)
            e_ax = np.exp(alpha * ev)
            F0 = ev * e_ax
            F1 = (1.0 + alpha * ev) * e_ax
            # Each C > 0 block eigenvalue of MC MC^+ appears 4 times in D_K^2 (+/-C and +/-chirality):
            # 4 * [F0 / (4 N) - (c_F / 4) ln(ev + d2)] = F0 / N - c_F ln(ev + d2)
            S_tot += float(np.sum(F0) / float(N) - cF * np.sum(np.log(ev + d2)))
            g_eig = 2.0 * (F1 / (2.0 * float(N)) - 0.5 * cF / (ev + d2))
            WC = (U * g_eig[None, :]) @ (U.conj().T @ MC)
            if n0 > 0:
                i0, k0 = blk["i0"], blk["k0"]
                d0_d = np.diag(WC)[:n0]
                rw, rz = -2.0 * np.real(d0_d), -2.0 * np.imag(d0_d)
                np.add.at(gw, i0, rw)
                np.add.at(gw, k0, -rw)
                np.add.at(gz, i0, rz)
                np.add.at(gz, k0, -rz)
            if n1 > 0:
                i1, k1 = blk["i1"], blk["k1"]
                d1_d = np.diag(WC)[n0:]
                rw, rz = -2.0 * np.real(d1_d), +2.0 * np.imag(d1_d)
                np.add.at(gw, i1, rw)
                np.add.at(gw, k1, -rw)
                np.add.at(gz, i1, rz)
                np.add.at(gz, k1, -rz)
            if len(blk["e1_a"]) > 0:
                a, b = blk["e1_a"], n0 + blk["e1_b"]
                np.add.at(gu, blk["e1_u"], -2.0 * (np.imag(WC[b, a]) + np.imag(WC[a, b])))
            if len(blk["e2_a"]) > 0:
                a, b = blk["e2_a"], n0 + blk["e2_b"]
                np.add.at(gu, blk["e2_u"], +2.0 * (np.imag(WC[b, a]) + np.imag(WC[a, b])))
        x_all_4n2 = np.sort(np.repeat(np.concatenate(pos_eigs), 4))
        _check(len(x_all_4n2) == 4 * N * N, f"Expected 4N^2 eigenvalues, got {len(x_all_4n2)}")
        return S_tot, np.concatenate([gu, gz, gw]), x_all_4n2

    def exact_hessian_o2(self, theta, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
        """
        Numerical evaluation of the analytic (3N - 1) x (3N - 1) Loewner-Daleckii-Krein
        O(2) Hessian (using 3-point Gauss-Legendre quadrature for near-degenerate
        |lambda_i - lambda_j| <= 1e-3 divided differences and 1e-14 relative eigenvalue
        filtering on the Loewner matrix Phi).
        """
        N = self.N
        m = 3 * N - 1
        u = theta[: N - 1]
        z = theta[N - 1 : 2 * N - 1]
        w = theta[2 * N - 1 : 3 * N - 1]

        def phi_p(l_arr):
            sq = l_arr * l_arr
            e_ax = np.exp(alpha * sq)
            F1 = (1.0 + alpha * sq) * e_ax
            return 2.0 * l_arr * (F1 / (4.0 * float(N)) - 0.25 * cF / (sq + d2))

        def phi_pp(l_arr):
            sq = l_arr * l_arr
            e_ax = np.exp(alpha * sq)
            F1 = (1.0 + alpha * sq) * e_ax
            F2 = alpha * (2.0 + alpha * sq) * e_ax
            g = F1 / (4.0 * float(N)) - 0.25 * cF / (sq + d2)
            gp = F2 / (4.0 * float(N)) + 0.25 * cF / ((sq + d2) ** 2)
            return 2.0 * g + 4.0 * sq * gp

        s_gl = 0.5 * math.sqrt(3.0 / 5.0)
        H = np.zeros((m, m), dtype=np.float64)
        for blk in self.blocks_pos:
            if len(blk["active_pids"]) == 0:
                continue
            MC = self.build_MC(blk, u, z, w)
            d = blk["n0"] + blk["n1"]
            Z = np.zeros((d, d), dtype=np.complex128)
            DK_C = np.block([[Z, MC], [MC.conj().T, Z]])
            lam, V = np.linalg.eigh(DK_C)
            diff = lam[:, None] - lam[None, :]
            mid = 0.5 * (lam[:, None] + lam[None, :])
            mask = np.abs(diff) > 1e-3
            gl3 = (5.0 * phi_pp(mid - s_gl * diff) + 8.0 * phi_pp(mid) + 5.0 * phi_pp(mid + s_gl * diff)) / 18.0
            Phi = np.where(
                mask,
                (phi_p(lam[:, None]) - phi_p(lam[None, :])) / np.where(mask, diff, 1.0),
                gl3,
            )
            Phi = 0.5 * (Phi + Phi.T)
            kap, Uphi = np.linalg.eigh(Phi)
            keep = np.abs(kap) > 1e-14 * max(1.0, float(np.max(np.abs(kap))))
            kap = kap[keep]
            Uphi = Uphi[:, keep]

            r_arr = blk["t_rows"]
            c_arr = blk["t_cols"]
            S_inc = blk["S_inc"]
            T = len(r_arr)
            K1 = np.zeros((T, T), dtype=np.complex128)
            K2 = np.zeros((T, T), dtype=np.complex128)
            V0 = V[:d, :]
            V1 = V[d:, :]
            for s_i in range(len(kap)):
                ks = float(kap[s_i])
                q = Uphi[:, s_i]
                As = (V0 * q[None, :]) @ V0.conj().T
                Bsh = (V1 * q[None, :]) @ V0.conj().T
                Cs = (V1 * q[None, :]) @ V1.conj().T
                B_cr = Bsh[np.ix_(c_arr, r_arr)]
                K1 += ks * (B_cr * B_cr.T)
                K2 += ks * (Cs[np.ix_(c_arr, c_arr)] * As[np.ix_(r_arr, r_arr)].T)

            # Factor 2 from +/-C charge conjugation * factor 2 from Re(...) Loewner trace = 4.0
            H_sub = 4.0 * np.real(S_inc @ K1 @ S_inc.T + S_inc @ K2 @ S_inc.conj().T)
            idxs = blk["active_pids"]
            H[np.ix_(idxs, idxs)] += H_sub
        return 0.5 * (H + H.T)

    def optimize(self, th_init, z2_basis=None, newton_only=False):
        """Fast L-BFGS-B + exact analytic Newton polish (or pure Newton saddle continuation when newton_only=True)."""
        if z2_basis is not None:
            Q = z2_basis
            fun_y = lambda y: (lambda sg: (sg[0], Q.T @ sg[1]))(self.eval_S_grad_eigs(Q @ y)[:2])
            y = Q.T @ th_init
            if not newton_only:
                res0 = minimize(
                    fun_y,
                    y,
                    method="L-BFGS-B",
                    jac=True,
                    options={"gtol": 1e-11, "ftol": 0.0, "maxiter": 600, "maxfun": 1800, "maxcor": 35},
                )
                y = res0.x.copy()
            for _ in range(15 if newton_only else 5):
                _, g_full = self.eval_S_grad_eigs(Q @ y)[:2]
                if float(np.max(np.abs(g_full))) < 1e-12:
                    break
                g_y = Q.T @ g_full
                H_raw = Q.T @ self.exact_hessian_o2(Q @ y) @ Q
                H_y = 0.5 * (H_raw + H_raw.T)
                he, hv = np.linalg.eigh(H_y)
                nz = np.abs(he) > 1e-6
                dy = -hv[:, nz] @ ((hv[:, nz].T @ g_y) / he[nz])
                if newton_only:
                    dy_norm = float(np.linalg.norm(dy))
                    if dy_norm > 0.15:
                        dy = dy * (0.15 / dy_norm)
                    y = y + dy
                else:
                    step = 1.0
                    gn_old = float(np.linalg.norm(g_y))
                    for _ls in range(8):
                        _, g_try = self.eval_S_grad_eigs(Q @ (y + step * dy))[:2]
                        if float(np.linalg.norm(Q.T @ g_try)) < gn_old:
                            y = y + step * dy
                            break
                        step *= 0.5
            th_fin = Q @ y
            th_fin[self.N - 1 : 2 * self.N - 1] -= np.mean(th_fin[self.N - 1 : 2 * self.N - 1])
            th_fin[2 * self.N - 1 : 3 * self.N - 1] -= np.mean(th_fin[2 * self.N - 1 : 3 * self.N - 1])
            return th_fin

        fun = lambda th: self.eval_S_grad_eigs(th)[:2]
        res = minimize(
            fun,
            th_init,
            method="L-BFGS-B",
            jac=True,
            options={"gtol": 1e-6, "ftol": 0.0, "maxiter": 450, "maxfun": 1350, "maxcor": 35},
        )
        x = res.x.copy()
        for _ in range(6):
            _, g = fun(x)
            if float(np.max(np.abs(g))) < 1e-13:
                break
            H = self.exact_hessian_o2(x)
            he, hv = np.linalg.eigh(H)
            accepted = False
            for tol_h in (1e-5, 1e-3):
                nz = np.abs(he) > tol_h
                if not np.any(nz):
                    continue
                dx = -hv[:, nz] @ ((hv[:, nz].T @ g) / he[nz])
                gn_old = float(np.linalg.norm(g))
                step = 1.0
                for _ls in range(8):
                    _, g_try = fun(x + step * dx)
                    if float(np.linalg.norm(g_try)) < gn_old:
                        x = x + step * dx
                        accepted = True
                        break
                    step *= 0.5
                if accepted:
                    break
            if not accepted:
                break
        if float(np.max(np.abs(fun(x)[1]))) >= 1e-12:
            res2 = minimize(fun, x, method="L-BFGS-B", jac=True, options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 1000})
            x = res2.x.copy()
        x[self.N - 1 : 2 * self.N - 1] -= np.mean(x[self.N - 1 : 2 * self.N - 1])
        x[2 * self.N - 1 : 3 * self.N - 1] -= np.mean(x[2 * self.N - 1 : 3 * self.N - 1])
        return x


def build_z2_even_basis(N):
    """Orthonormal basis of Z_2-even traceless O(2) parameters (u rev-even, z rev-odd, w rev-even & zero-mean)."""
    cols = []
    # u_i = u_{N-2-i}
    for i in range((N - 1 + 1) // 2):
        v = np.zeros(3 * N - 1, dtype=np.float64)
        j = N - 2 - i
        v[i] = 1.0
        v[j] = 1.0
        cols.append(v / np.linalg.norm(v))
    # z_i = -z_{N-1-i} (automatically zero-mean)
    for i in range(N // 2):
        v = np.zeros(3 * N - 1, dtype=np.float64)
        j = N - 1 - i
        v[N - 1 + i] = 1.0
        v[N - 1 + j] = -1.0
        cols.append(v / np.linalg.norm(v))
    # w_i = w_{N-1-i}, projected orthogonal to constant vector
    w_vecs = []
    for i in range((N + 1) // 2):
        w = np.zeros(N, dtype=np.float64)
        w[i] = 1.0
        w[N - 1 - i] = 1.0
        w -= np.mean(w)
        if np.linalg.norm(w) > 1e-12:
            w_vecs.append(w)
    if w_vecs:
        Qw, Rw = np.linalg.qr(np.column_stack(w_vecs))
        for c_i in range( min(Qw.shape[1], Rw.shape[0]) ):
            if abs(float(Rw[c_i, c_i])) <= 1e-10:
                continue
            col_w = Qw[:, c_i]
            if np.linalg.norm(col_w) > 1e-10 and abs(np.sum(col_w)) < 1e-10:
                v = np.zeros(3 * N - 1, dtype=np.float64)
                v[2 * N - 1 :] = col_w
                cols.append(v)
    Q, R = np.linalg.qr(np.column_stack(cols))
    keep = np.abs(np.diag(R)) > 1e-10
    return Q[:, keep]


def init_o2_z2_sym(N):
    j = 0.5 * float(N - 1)
    m = np.arange(j, -j - 1.0, -1.0, dtype=np.float64)
    idx = np.arange(N - 1, dtype=np.float64)
    r0 = 0.85 / float(N)
    u = r0 * np.sqrt((idx + 1.0) * (float(N - 1) - idx))
    t = m / max(j, 1.0)
    z = r0 * (m + 0.15 * (5.0 * (t ** 3) - 3.0 * t))
    w = r0 * 0.5 * (3.0 * (t ** 2) - 1.0)
    z -= np.mean(z)
    w -= np.mean(w)
    return np.concatenate([u, z, w])


def continue_o2_theta(th_p, N_p, N_n, z2_sym=True, preserve_pinch=False):
    u_p = th_p[: N_p - 1]
    z_p = th_p[N_p - 1 : 2 * N_p - 1]
    w_p = th_p[2 * N_p - 1 : 3 * N_p - 1]
    xn_p, xn_n = np.linspace(-1.0, 1.0, N_p), np.linspace(-1.0, 1.0, N_n)
    xe_p, xe_n = np.linspace(-1.0, 1.0, N_p - 1), np.linspace(-1.0, 1.0, N_n - 1)
    u_n = np.interp(xe_n, xe_p, u_p)
    z_n = np.interp(xn_n, xn_p, z_p)
    w_n = np.interp(xn_n, xn_p, w_p)
    if z2_sym:
        u_n = 0.5 * (u_n + u_n[::-1])
        z_n = 0.5 * (z_n - z_n[::-1])
        w_n = 0.5 * (w_n + w_n[::-1])
    elif preserve_pinch and float(np.min(np.abs(u_p))) < 1e-8:
        px = xe_p[int(np.argmin(np.abs(u_p)))]
        u_n[int(np.argmin(np.abs(xe_n - px)))] = 0.0
    z_n -= np.mean(z_n)
    w_n -= np.mean(w_n)
    return np.concatenate([u_n, z_n, w_n])


def build_multisheet_parallel_seed(sheet_sizes, sep=0.56):
    """Self-contained closed-form m-sheet parallel-chirality O(2) brane-stack seed."""
    u_parts, z_parts, w_parts = [], [], []
    m = len(sheet_sizes)
    for idx, ns in enumerate(sheet_sizes):
        shift = (idx - 0.5 * float(m - 1)) * sep
        j_s = 0.5 * float(ns - 1)
        m_arr = np.arange(j_s, -j_s - 1.0, -1.0, dtype=np.float64)
        r_idx = np.arange(ns - 1, dtype=np.float64)
        r0 = 0.95 / max(float(ns), 1.0)
        us = r0 * np.sqrt((r_idx + 1.0) * (float(ns - 1) - r_idx))
        zs = r0 * m_arr
        t_arr = m_arr / max(j_s, 1.0)
        ws = 0.015 * r0 * (3.0 * (t_arr ** 2) - 1.0) + shift
        u_parts.append(us)
        if idx < m - 1:
            u_parts.append(np.array([0.0], dtype=np.float64))
        z_parts.append(zs)
        w_parts.append(ws)
    u_all = np.concatenate(u_parts)
    z_all = np.concatenate(z_parts)
    w_all = np.concatenate(w_parts)
    z_all -= np.mean(z_all)
    w_all -= np.mean(w_all)
    return np.concatenate([u_all, z_all, w_all])


def analyze_o2_spectrum_and_sum_rule(x_all, N, s2_ref, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """Extract X_max, probability master moments, empirical edge exponent, and S^2_N sum-rule comparison."""
    y = alpha * np.asarray(x_all, dtype=np.float64)
    X_max = float(np.max(y))
    dy2 = alpha * d2
    tcF = alpha * cF

    eb = np.exp(y - X_max)
    w_raw = (2.0 + y) * eb
    Z_w = float(np.sum(w_raw))
    w = w_raw / Z_w

    mu_Y = float(np.sum(w * y))
    ey2 = float(np.sum(w * y * y))
    var_Y = ey2 - mu_Y * mu_Y
    ey_rat = float(np.sum(w * y * (1.0 + y) / (2.0 + y)))

    nz = y > 1e-9
    R_F = float(np.sum((y[nz] ** 2) / ((y[nz] + dy2) ** 2))) / float(np.sum(y[nz] / (y[nz] + dy2)))
    ferm_curv_s = float(N) * tcF * math.exp(-X_max) * float(np.sum((y[nz] ** 2) / ((y[nz] + dy2) ** 2)))

    xi_breath = ((float(np.sum(y * w_raw))) ** 2) / (Z_w * (float(np.sum(y * y * w_raw)) + ferm_curv_s))
    xi_cs = (mu_Y ** 2) / ey2
    xi_prob = (mu_Y ** 2) / (ey2 + R_F * ey_rat)

    # Verify discrete radial stationarity sum rule:
    # (1 / 4N^2) sum_k y_k (1 + y_k) e^{y_k} - (N alpha c_F / 4N^2) sum_{y_k > 0} y_k / (y_k + dy2) == 0
    stat_lhs_s = float(np.sum(y * (1.0 + y) * eb)) / (4.0 * float(N * N))
    stat_rhs_s = float(N) * tcF * math.exp(-X_max) * float(np.sum(y[nz] / (y[nz] + dy2))) / (4.0 * float(N * N))
    stat_sum_rule_res = abs(stat_lhs_s - stat_rhs_s) / max(stat_lhs_s, 1e-30)

    u = y / X_max
    v_pos = np.sort(1.0 - u)[np.sort(1.0 - u) > 1e-9]
    if len(v_pos) >= 20:
        q_grid = np.linspace(0.06, 0.30, 15)
        v_q = np.quantile(1.0 - u[nz], q_grid)
        c_q = np.array([float(np.mean((1.0 - u[nz]) <= vq)) for vq in v_q])
        mask_fit = (v_q > 1e-6) & (c_q > 0)
        gamma_stair = float(np.polyfit(np.log(v_q[mask_fit]), np.log(c_q[mask_fit]), 1)[0])
    else:
        gamma_stair = float("nan")

    xi_cont_s2_same_X = float(beta_family_exact_mp(X_max, 1.0, 1.0, dy2, include_action=False)["Xi_breath"])
    xi_cont_d4_same_X = float(beta_family_exact_mp(X_max, 2.0, 1.0, dy2, include_action=False)["Xi_breath"])

    rel_X_vs_s2 = (X_max - s2_ref["X_max"]) / s2_ref["X_max"]
    rel_mu_vs_s2 = abs(mu_Y - s2_ref["mu_Y"]) / s2_ref["mu_Y"]

    return {
        "N": int(N),
        "ker_DK": int(np.sum(y <= 1e-9)),
        "X_max": X_max,
        "mu_Y": mu_Y,
        "Delta_BL_Xmax_minus_muY": X_max - mu_Y,
        "var_Y": var_Y,
        "gamma_staircase_top_edge": gamma_stair,
        "R_F": R_F,
        "stationarity_sum_rule_rel_residual": stat_sum_rule_res,
        "Xi_breath": xi_breath,
        "Xi_CS": xi_cs,
        "Xi_prob_master_diff": abs(xi_breath - xi_prob),
        "Xi_cont_S2_at_same_Xmax": xi_cont_s2_same_X,
        "Xi_cont_d4_sharp_at_same_Xmax": xi_cont_d4_same_X,
        "S2_same_N_X_max": s2_ref["X_max"],
        "S2_same_N_mu_Y": s2_ref["mu_Y"],
        "S2_same_N_Xi_breath": s2_ref["Xi_breath"],
        "rel_excess_Xmax_over_S2": rel_X_vs_s2,
        "rel_diff_mu_Y_vs_S2": rel_mu_vs_s2,
        "diff_Xi_O2_minus_S2_same_N": xi_breath - s2_ref["Xi_breath"],
    }


def verify_independent_continuum_anchors_and_prob_master(anchors_dict):
    """
    Independent non-tautological verification of ALL serialized unit species-lock
    anchors (and MP X_* = 2 anchors) directly from raw normalized tilted probability
    measures w(u) proportional to rho_tilde(u) (2 + X u) exp(X u) WITHOUT reusing
    beta_family_exact_mp, torus_td_bessel_exact, or marchenko_pastur_exact:
      - Direct 35-dps tanh-sinh mpmath quadrature on u in [u_-, 1] for S^2_inf,
        S^3_inf, S^4_inf, Wigner/MP q = 1 (X = 1, 2), and MP q = 0.5 (X = 1, 2).
      - Direct d-dimensional Brillouin-zone periodic midpoint grid on [0, pi)^d
        (zero Bessel functions!) for T^2 (24^2), T^3 (20^3), and T^4 (16^4).
    """
    checks_out = {}
    with mp.workdps(35):
        def _raw_prob_1d(rho_fn, u_lo_mp, X_mp):
            norm_rho = mp.quad(rho_fn, [u_lo_mp, mp.mpf(1)])
            _check(float(abs(norm_rho - 1)) < 1e-18, f"Raw density norm != 1: {norm_rho}")
            w_unnorm = lambda u: rho_fn(u) * (2 + X_mp * u) * mp.exp(X_mp * (u - 1))
            Z_w = mp.quad(w_unnorm, [u_lo_mp, mp.mpf(1)])
            mu_y = mp.quad(lambda u: (X_mp * u) * w_unnorm(u), [u_lo_mp, mp.mpf(1)]) / Z_w
            m2_y = mp.quad(lambda u: ((X_mp * u) ** 2) * w_unnorm(u), [u_lo_mp, mp.mpf(1)]) / Z_w
            mrat_y = mp.quad(
                lambda u: ((X_mp * u) * (1 + X_mp * u) / (2 + X_mp * u)) * w_unnorm(u),
                [u_lo_mp, mp.mpf(1)],
            ) / Z_w
            return float((mu_y ** 2) / (m2_y + mrat_y))

        xi_s2_raw = _raw_prob_1d(lambda u: mp.mpf(1), mp.mpf(0), mp.mpf(1))
        xi_s3_raw = _raw_prob_1d(lambda u: mp.mpf("1.5") * mp.sqrt(u), mp.mpf(0), mp.mpf(1))
        xi_s4_raw = _raw_prob_1d(lambda u: mp.mpf(2) * u, mp.mpf(0), mp.mpf(1))

        rho_mp1 = lambda u: (2 / mp.pi) * mp.sqrt((1 - u) / u)
        xi_mp1_x1_raw = _raw_prob_1d(rho_mp1, mp.mpf(0), mp.mpf(1))
        xi_mp1_x2_raw = _raw_prob_1d(rho_mp1, mp.mpf(0), mp.mpf(2))

        q_mp = mp.mpf("0.5")
        sq_mp = mp.sqrt(q_mp)
        u_min_05 = ((1 - sq_mp) / (1 + sq_mp)) ** 2
        pref_05 = ((1 + sq_mp) ** 2) / (2 * mp.pi * q_mp)
        rho_mp05 = lambda u: pref_05 * mp.sqrt((u - u_min_05) * (1 - u)) / u
        xi_mp05_x1_raw = _raw_prob_1d(rho_mp05, u_min_05, mp.mpf(1))
        xi_mp05_x2_raw = _raw_prob_1d(rho_mp05, u_min_05, mp.mpf(2))

    def _raw_brillouin_prob_td(d_dim, m_grid, X_f=1.0):
        th_1d = (np.arange(m_grid, dtype=np.float64) + 0.5) * (math.pi / float(m_grid))
        s2_1d = np.sin(th_1d) ** 2
        grids = np.meshgrid(*([s2_1d] * d_dim), indexing="ij")
        u_grid = sum(grids) / float(d_dim)
        y_grid = X_f * u_grid
        w_un = (2.0 + y_grid) * np.exp(y_grid - X_f)
        w_pr = w_un / float(np.sum(w_un))
        mu_y = float(np.sum(w_pr * y_grid))
        ey2 = float(np.sum(w_pr * y_grid * y_grid))
        ey_rat = float(np.sum(w_pr * y_grid * (1.0 + y_grid) / (2.0 + y_grid)))
        return (mu_y ** 2) / (ey2 + ey_rat)

    xi_t2_raw = _raw_brillouin_prob_td(2, 24, 1.0)
    xi_t3_raw = _raw_brillouin_prob_td(3, 20, 1.0)
    xi_t4_raw = _raw_brillouin_prob_td(4, 16, 1.0)

    pairs = [
        ("S2_X1", anchors_dict["d2_sharp_Weyl_S2_inf"]["value"], xi_s2_raw),
        ("S3_X1", anchors_dict["d3_sharp_Weyl_S3_inf"]["value"], xi_s3_raw),
        ("S4_X1", anchors_dict["d4_sharp_Weyl_S4_inf"]["value"], xi_s4_raw),
        ("MP_q1_X1", anchors_dict["Wigner_Marchenko_Pastur_q1"]["value_X1"], xi_mp1_x1_raw),
        ("MP_q1_X2", anchors_dict["Wigner_Marchenko_Pastur_q1"]["value_X2"], xi_mp1_x2_raw),
        ("MP_q0p5_X1", anchors_dict["Marchenko_Pastur_q0p5"]["value_X1"], xi_mp05_x1_raw),
        ("MP_q0p5_X2", anchors_dict["Marchenko_Pastur_q0p5"]["value_X2"], xi_mp05_x2_raw),
        ("T2_X1", anchors_dict["Torus_Brillouin_T2_T3_T4"]["T2_X1"], xi_t2_raw),
        ("T3_X1", anchors_dict["Torus_Brillouin_T2_T3_T4"]["T3_X1"], xi_t3_raw),
        ("T4_X1", anchors_dict["Torus_Brillouin_T2_T3_T4"]["T4_X1"], xi_t4_raw),
    ]
    max_err = 0.0
    for key, val_ser, val_raw in pairs:
        err_k = abs(float(val_ser) - float(val_raw))
        _check(err_k < 1e-13, f"Independent raw-measure anchor check failed on {key}: {val_ser} vs {val_raw}")
        checks_out[key + "_abs_err_vs_raw_prob_measure"] = err_k
        max_err = max(max_err, err_k)
    checks_out["max_abs_err_all_10_anchors"] = max_err
    return checks_out


# =============================================================================
# 5. Main Production Verification Suite
# =============================================================================

def fixed_lambda_benchmarks():
    """Compare parallel seeds at alpha=1, c_F=3/N and delta^2=0.005."""
    rows = []
    for n, partitions in (
        (12, [[12], [6, 6], [3, 6, 3]]),
        (22, [[22], [11, 11], [5, 12, 5], [3, 8, 8, 3]]),
        (48, [[48], [24, 24], [12, 24, 12], [6, 18, 18, 6], [5, 11, 16, 11, 5]]),
    ):
        eng = SelfContainedO2CrystalEngine(n)
        candidates = []
        for part in partitions:
            seed = build_multisheet_parallel_seed(part)
            # Reject remote trial points before exponentiation. The accepted
            # solution must lie in the interior and pass the full gradient test.
            def objective(th):
                if np.max(abs(th)) > 3:
                    return 1e60, 1e60*th
                return eng.eval_S_grad_eigs(th, cF=3.0/n)[:2]

            opt = minimize(objective, seed, method="L-BFGS-B", jac=True,
                           options=dict(gtol=1e-6, ftol=0.0, maxiter=450, maxcor=35))
            sol = opt.x
            _check(max(abs(sol)) < 2, "Remote trial point")
            action, grad, _ = eng.eval_S_grad_eigs(sol, cF=3.0/n)
            cuts = np.flatnonzero(abs(sol[:n-1]) < 1e-7) + 1
            sizes = np.diff(np.r_[0, cuts, n]).tolist()
            residual = float(np.max(abs(grad)))
            print(n, part, sizes, action, residual, flush=True)
            _check(np.isfinite(action) and residual < 1e-5, f"Unconverged seed {part}")
            candidates.append(dict(seed=part, sheets=sizes, S=action, grad_inf=residual))
        best = min(candidates, key=lambda r: r["S"])
        rows.append(dict(N=n, lambda_F=3, candidates=candidates, m_star=len(best["sheets"])))
    _check([r["m_star"] for r in rows] == [2, 3, 4], "Sheet ranking changed")
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Paper XXV Section 4 Verification: Continuum Xi Asymptotics, Species Lock & d=4 Pole No-Go"
    )
    default_out = Path(__file__).resolve().parent / "continuum_xi_asymptotics_and_species_lock_results.json"
    parser.add_argument("--output", type=Path, default=default_out, help="Output JSON path")
    args = parser.parse_args()

    t_wall_start = time.perf_counter()
    verify_fmt_up_unit_test()

    print("=" * 82)
    print("Paper XXV Script 3: Exact Continuum-Xi Asymptotics, Species Lock & d=4 Pole No-Go")
    print("=" * 82)

    # -------------------------------------------------------------------------
    # SECTION 1 (Theorem 4.1): First-Principles S^2_N Spectrum, 50-Digit EM &
    #                          Large-N Limit Xi_breath -> 1
    # -------------------------------------------------------------------------
    print("\n[Section 1 / Theorem 4.1] S^2_N Exact Grouped Sums, 50-Digit Euler-Maclaurin & Large-N Limit")

    # 1a. Direct 4N^2 x 4N^2 Kostant-Dirac operator cross-check on S^2_N (N = 3, 4, 5, 6)
    s2_4n2_crosschecks = []
    for N_sm in (3, 4, 5, 6):
        rec_s2 = s2_exact_discrete_float64(N_sm)
        hs_s2 = build_su2_spin_j_matrices(N_sm, r_scale=rec_s2["r_star"])
        S_4n2, x_4n2, grads_4n2 = full_4N2_eval_eigs_and_grad(hs_s2)
        _, u_g, m_g = s2_spectrum_grouped(N_sm)
        _check(int(np.sum(m_g)) == 4 * N_sm * N_sm, f"Multiplicity sum != 4N^2 at N={N_sm}")
        x_grouped = np.sort(np.repeat(u_g * (rec_s2["r_star"] ** 2), m_g.astype(np.int64)))
        spec_diff = float(np.max(np.abs(x_4n2 - x_grouped)))
        S_diff = abs(S_4n2 - rec_s2["S_pure_bare"])
        grad_inf = max(float(np.max(np.abs(g_m))) for g_m in grads_4n2)
        _check(spec_diff < 1e-13, f"4N^2 vs grouped S^2_{N_sm} spectrum diff: {spec_diff}")
        _check(S_diff < 1e-12, f"4N^2 vs grouped S^2_{N_sm} action diff: {S_diff}")
        _check(grad_inf < 1e-12, f"4N^2 S^2_{N_sm} stationarity gradient too large: {grad_inf}")
        s2_4n2_crosschecks.append({
            "N": N_sm,
            "total_multiplicity": int(np.sum(m_g)),
            "max_D2_spectrum_diff_vs_grouped": spec_diff,
            "abs_action_diff_vs_grouped": S_diff,
            "full_4N2_stationary_grad_inf": grad_inf,
        })

    # Direct 4-pt central-FD radial breathing susceptibility check on full 4N^2 D_K(S^2_4)
    rec_s2_4 = s2_exact_discrete_float64(4)
    r4 = rec_s2_4["r_star"]

    def _s2_4_radial_dSds_O1_O2(s_shift):
        hs_s = build_su2_spin_j_matrices(4, r_scale=r4 * math.exp(s_shift))
        _, x_v, g_hs = full_4N2_eval_eigs_and_grad(hs_s)
        dS_ds_v = sum(float(np.real(np.trace(hs_s[m_i] @ g_hs[m_i]))) for m_i in range(4))
        e_ax = np.exp(ALPHA_BASE * x_v)
        O1_v = float(np.sum((1.0 + ALPHA_BASE * x_v) * e_ax)) / 16.0
        O2_v = float(np.sum(ALPHA_BASE * (2.0 + ALPHA_BASE * x_v) * e_ax)) / 16.0
        return dS_ds_v, O1_v, O2_v

    eps_s = 5e-4
    dS_0, _, O2_0 = _s2_4_radial_dSds_O1_O2(0.0)
    _check(abs(dS_0) < 1e-12, f"Full 4N^2 radial slope not zero at r_star on S^2_4: {dS_0}")
    dS_p1, O1_p1, _ = _s2_4_radial_dSds_O1_O2(+eps_s)
    dS_m1, O1_m1, _ = _s2_4_radial_dSds_O1_O2(-eps_s)
    dS_p2, O1_p2, _ = _s2_4_radial_dSds_O1_O2(+2.0 * eps_s)
    dS_m2, O1_m2, _ = _s2_4_radial_dSds_O1_O2(-2.0 * eps_s)
    dO1_ds = (-O1_p2 + 8.0 * O1_p1 - 8.0 * O1_m1 + O1_m2) / (12.0 * eps_s)
    d2S_ds2 = (-dS_p2 + 8.0 * dS_p1 - 8.0 * dS_m1 + dS_m2) / (12.0 * eps_s)
    xi_s2_4_fd = (dO1_ds ** 2) / (O2_0 * d2S_ds2)
    s2_4_fd_xi_diff = abs(xi_s2_4_fd - rec_s2_4["Xi_breath"])
    _check(s2_4_fd_xi_diff < 1e-12, f"Full 4N^2 FD radial Xi_breath mismatch on S^2_4: {s2_4_fd_xi_diff}")

    # Ungrouped doublet cross-check across N up to 1000
    for N_chk in (3, 4, 10, 50, 200, 1000):
        _, u_g, m_g = s2_spectrum_grouped(N_chk)
        u_r, m_r = s2_ungrouped_doublet_spectrum(N_chk)
        _check(np.array_equal(u_g, u_r) and np.array_equal(m_g, m_r), f"Grouped S^2_{N_chk} spectrum mismatch")
        _check(int(np.sum(m_g)) == 4 * N_chk * N_chk, f"Multiplicity sum != 4N^2 at N={N_chk}")
        rec_chk = s2_exact_discrete_float64(N_chk)
        _check(rec_chk["Xi_prob_identity_diff"] < 1e-15, f"Probability identity diff >= 1e-15 at N={N_chk}")
        _check(0.0 < rec_chk["Xi_breath"] < rec_chk["Xi_CS"] < 1.0, f"Inequality 0 < Xi_breath < Xi_CS < 1 failed at N={N_chk}")

    # 1b. Closed-form integrals, EM K=1 algebraic identity, and 80-dps fixed-regulator cubic asymptotic check
    integral_checks = verify_closed_form_s2_integrals_and_em1_identity()
    s2_cubic_reg_checks = verify_s2_fixed_regulator_cubic_asymptotic_mp(dy2_val=ALPHA_BASE * D2_BASE)

    # 1c. Exact discrete sums (50-digit mpmath + float64) vs Euler-Maclaurin (K = 0, 1, 4)
    large_Ns_exact = [1000, 10_000, 100_000, 1_000_000]
    s2_large_n_records = []
    for N_big in large_Ns_exact:
        rec_f64 = s2_exact_discrete_float64(N_big)
        em_cont = s2_euler_maclaurin_mp(N_big, K_terms=0)
        em_k1 = s2_euler_maclaurin_mp(N_big, K_terms=1)
        em_k4 = s2_euler_maclaurin_mp(N_big, K_terms=4)
        lw_ser = s2_explicit_lambertw_and_log_series(N_big)
        err_f64_vs_em4_xi = abs(rec_f64["Xi_breath"] - float(em_k4["Xi_breath"]))

        if N_big <= 100_000:
            mp_gt = s2_exact_discrete_mp(N_big)
            err_em4_xi = float(abs(em_k4["Xi_breath"] - mp_gt["Xi_breath"]))
            err_em4_X = float(abs(em_k4["X_max"] - mp_gt["X_max"]))
            err_em4_r = float(abs(em_k4["r_star"] - mp_gt["r_star"]))
            err_em1_xi = float(abs(em_k1["Xi_breath"] - mp_gt["Xi_breath"]))
            err_cont_xi = float(abs(em_cont["Xi_breath"] - mp_gt["Xi_breath"]))
            err_f64_vs_mp_xi = abs(rec_f64["Xi_breath"] - float(mp_gt["Xi_breath"]))
            _check(err_f64_vs_mp_xi < 1e-14, f"float64 vs mpmath discrete sum diff too large at N={N_big}")
        else:
            err_em4_xi = err_f64_vs_em4_xi
            err_em4_X = abs(float(em_k4["X_max"]) - rec_f64["X_max"])
            err_em4_r = abs(float(em_k4["r_star"]) - rec_f64["r_star"])
            err_em1_xi = abs(float(em_k1["Xi_breath"]) - rec_f64["Xi_breath"])
            err_cont_xi = abs(float(em_cont["Xi_breath"]) - rec_f64["Xi_breath"])
            err_f64_vs_mp_xi = None
            _check(err_em4_xi < 1e-14 and err_em4_X < 1e-14, f"EM(K=4) vs float64 failed at N=10^6: {err_em4_xi}")

        _check(rec_f64["s_uv_norm_over_cF_N2"] > 1.0, f"UV-normalized action not > c_F N^2 at N={N_big}")

        row = {
            **rec_f64,
            "Xi_breath_continuum_K0": float(em_cont["Xi_breath"]),
            "Xi_breath_EM_K1_O_Nminus2": float(em_k1["Xi_breath"]),
            "Xi_breath_EM_K4_50dps": mp.nstr(em_k4["Xi_breath"], 20),
            "X_max_EM_K4_50dps": mp.nstr(em_k4["X_max"], 20),
            "abs_err_continuum_K0_Xi": err_cont_xi,
            "abs_err_EM_K1_Xi": err_em1_xi,
            "abs_err_EM_K4_Xi": err_em4_xi,
            "abs_err_EM_K4_Xmax": err_em4_X,
            "abs_err_EM_K4_rstar": err_em4_r,
            "abs_err_float64_vs_mp50_discrete_Xi": err_f64_vs_mp_xi,
            "abs_err_float64_vs_EM_K4_50dps_Xi": err_f64_vs_em4_xi,
            "lambertw_and_log_approximations": lw_ser,
        }
        s2_large_n_records.append(row)
        print(
            f"  N={N_big:7d}: X_max={rec_f64['X_max']:.9f}, Xi_breath={rec_f64['Xi_breath']:.12f}, "
            f"Xi_CS={rec_f64['Xi_CS']:.12f} | |dXi_K0|={err_cont_xi:.2e}, |dXi_EM1|={err_em1_xi:.2e}, |dXi_EM4|={err_em4_xi:.2e}"
        )

    # Guard serialized K=0, K=1, K=4 values and explicit Lambert-W / log approximations on every row
    def _verify_serialized_lambertw_dict(lw, n_exact_int):
        z_m = mp.mpf(str(ALPHA_BASE)) * mp.mpf(str(CF_BASE)) * mp.mpf(n_exact_int)
        dy2_m = mp.mpf(str(ALPHA_BASE)) * mp.mpf(str(D2_BASE))
        w_m = mp.mpf(str(lw["W0"]))
        l_m = mp.mpf(str(lw["L"]))
        xw1_m = mp.mpf(str(lw["X_lambertw_2term"]))
        # Defining equations W0 * exp(W0) == alpha * c_F * N and L == ln(alpha * c_F * N)
        if w_m <= 0 or float(abs(w_m * mp.exp(w_m) - z_m) / z_m) >= 1e-13:
            return False
        l_true = mp.log(z_m)
        if float(abs(l_m - l_true)) >= 1e-13 * max(1.0, float(abs(l_true))):
            return False
        # Reconstruct all serialized asymptotic fields from recorded (W0, L, X_W1)
        xw1_rec = w_m + (1 - dy2_m * mp.log(w_m / dy2_m)) / (w_m + 1)
        xl2_rec = l_m - mp.log(l_m) + (mp.log(l_m) + 1 - dy2_m * mp.log(l_m / dy2_m)) / l_m
        xi_w2_rec = 1 - 1 / w_m + (dy2_m * mp.log(w_m / dy2_m) - dy2_m) / (w_m * w_m)
        ld_rec = mp.log(xw1_m / dy2_m)
        xi_x3_rec = (
            1
            - 1 / xw1_m
            + dy2_m * (ld_rec - 1) / (xw1_m ** 2)
            + (1 - 2 * dy2_m * (ld_rec - 1) + (dy2_m ** 2) * (ld_rec * ld_rec - ld_rec + 2)) / (xw1_m ** 3)
        )
        xi_l2_rec = 1 - 1 / l_m - (mp.log(l_m) - dy2_m * mp.log(l_m / dy2_m) + dy2_m) / (l_m * l_m)
        xi_cs_rec = 1 - 1 / (xw1_m ** 2) + 3 / (xw1_m ** 4)
        if abs(float(xw1_rec) - lw["X_lambertw_2term"]) >= 1e-13 * max(1.0, abs(lw["X_lambertw_2term"])):
            return False
        if abs(float(xl2_rec) - lw["X_log_2term"]) >= 1e-13 * max(1.0, abs(lw["X_log_2term"])):
            return False
        if abs(float(xi_w2_rec) - lw["Xi_breath_lambertw_2term"]) >= 1e-14:
            return False
        if abs(float(xi_x3_rec) - lw["Xi_breath_X3_at_XW1"]) >= 1e-14:
            return False
        if abs(float(xi_l2_rec) - lw["Xi_breath_log_2term"]) >= 1e-14:
            return False
        if abs(float(xi_cs_rec) - lw["Xi_CS_X4_at_XW1"]) >= 1e-14:
            return False
        return True

    def _verify_s2_large_n_row_guards(rows_ln):
        ok = True
        for r in rows_ln:
            n_f = float(r["N"])
            xi_ref = r["Xi_breath"]
            x_ref = r["X_max"]
            xics_ref = r["Xi_CS"]
            k0_diff = abs(r["Xi_breath_continuum_K0"] - xi_ref)
            k1_diff = abs(r["Xi_breath_EM_K1_O_Nminus2"] - xi_ref)
            k4_diff = abs(float(mp.mpf(r["Xi_breath_EM_K4_50dps"])) - xi_ref)
            ok = ok and (abs(k0_diff - r["abs_err_continuum_K0_Xi"]) < 1e-14)
            ok = ok and (abs(k1_diff - r["abs_err_EM_K1_Xi"]) < 1e-14)
            ok = ok and (k4_diff < 1e-14)
            ok = ok and (0.0 < r["abs_err_continuum_K0_Xi"] < 5e-7 * ((1000.0 / n_f) ** 2))
            ok = ok and (0.0 <= r["abs_err_EM_K1_Xi"] < 2e-11 * ((1000.0 / n_f) ** 4) + 1e-15)
            if r["N"] <= 100_000:
                ok = ok and (0.0 < r["abs_err_EM_K4_Xi"] < r["abs_err_EM_K1_Xi"] < r["abs_err_continuum_K0_Xi"])
            lw = r["lambertw_and_log_approximations"]
            ok = ok and _verify_serialized_lambertw_dict(lw, int(r["N"]))
            ok = ok and (abs(lw["X_lambertw_2term"] - x_ref) < 0.04)
            ok = ok and (abs(lw["X_log_2term"] - x_ref) < 0.05)
            ok = ok and (abs(lw["Xi_breath_lambertw_2term"] - xi_ref) < 0.025)
            ok = ok and (abs(lw["Xi_breath_X3_at_XW1"] - xi_ref) < 0.001)
            ok = ok and (abs(lw["Xi_breath_log_2term"] - xi_ref) < 0.02)
            ok = ok and (abs(lw["Xi_CS_X4_at_XW1"] - xics_ref) < 0.001)
        return ok

    s2_large_n_all_fields_guarded = _verify_s2_large_n_row_guards(s2_large_n_records)
    _check(s2_large_n_all_fields_guarded, "Serialized K=0/K=1/K=4 or Lambert-W/log fields failed guard check")
    _check(s2_large_n_records[0]["abs_err_EM_K4_Xi"] < 1e-20, "EM(K=4) at N=10^3 not < 1e-20")
    _check(s2_large_n_records[1]["abs_err_EM_K4_Xi"] < 1e-29, "EM(K=4) at N=10^4 not < 1e-29")
    _check(s2_large_n_records[2]["abs_err_EM_K4_Xi"] < 1e-39, "EM(K=4) at N=10^5 not < 1e-39")

    # 1d. Ultra-large-N asymptotic trajectory N in {10^9, 10^{12}, 10^{20}, 10^{50}}
    ultra_exponents = [9, 12, 20, 50]
    s2_ultra_records = []
    for k_exp in ultra_exponents:
        N_u = 10 ** k_exp
        em_u = s2_euler_maclaurin_mp(N_u, K_terms=2)
        lw_u = s2_explicit_lambertw_and_log_series(N_u)
        X_u = em_u["X_max"]
        xi_br_u = em_u["Xi_breath"]
        xi_cs_u = em_u["Xi_CS"]
        err_x3_series = abs(float(xi_br_u) - lw_u["Xi_breath_X3_at_XW1"])
        cs_coeff_x4 = float((xi_cs_u - (1 - 1 / (X_u ** 2))) * (X_u ** 4))
        _check(float(em_u["s_uv_norm_over_cF_N2"]) > 1.0, f"UV-normalized action not > 1 at 10^{k_exp}")
        s2_ultra_records.append({
            "log10_N": k_exp,
            "X_max": float(X_u),
            "r_star_times_N": float(mp.sqrt(X_u)),
            "Xi_breath": float(xi_br_u),
            "Xi_CS": float(xi_cs_u),
            "s_uv_norm_over_cF_N2": float(em_u["s_uv_norm_over_cF_N2"]),
            "one_minus_Xi_breath_times_Xmax": float((1 - xi_br_u) * X_u),
            "one_minus_Xi_CS_times_Xmax2": float((1 - xi_cs_u) * (X_u ** 2)),
            "Xi_CS_X4_subleading_coeff_approaching_3": cs_coeff_x4,
            "abs_err_explicit_LambertW_X3_series": err_x3_series,
            "lambertw_and_log_approximations": lw_u,
        })
        print(
            f"  N=10^{k_exp:2d}: X_max={float(X_u):8.4f}, Xi_breath={float(xi_br_u):.10f}, "
            f"(1-Xi)*X={float((1-xi_br_u)*X_u):.6f}, (1-Xi_CS)*X^2={float((1-xi_cs_u)*(X_u**2)):.6f}, "
            f"c4_CS={cs_coeff_x4:.5f}"
        )

    def _verify_s2_ultra_guards(rows_u):
        ok = True
        for ru in rows_u:
            lw = ru["lambertw_and_log_approximations"]
            ok = ok and _verify_serialized_lambertw_dict(lw, 10 ** int(ru["log10_N"]))
            ok = ok and (abs(lw["X_lambertw_2term"] - ru["X_max"]) < 3e-3)
            ok = ok and (abs(lw["X_log_2term"] - ru["X_max"]) < 1e-2)
            ok = ok and (abs(lw["Xi_breath_lambertw_2term"] - ru["Xi_breath"]) < 5e-4)
            ok = ok and (abs(lw["Xi_breath_X3_at_XW1"] - ru["Xi_breath"]) < 1e-5)
            ok = ok and (abs(lw["Xi_breath_log_2term"] - ru["Xi_breath"]) < 5e-4)
            ok = ok and (abs(lw["Xi_CS_X4_at_XW1"] - ru["Xi_CS"]) < 5e-6)
            ok = ok and (abs(abs(ru["Xi_breath"] - lw["Xi_breath_X3_at_XW1"]) - ru["abs_err_explicit_LambertW_X3_series"]) < 1e-15)
        ok = ok and (rows_u[-1]["abs_err_explicit_LambertW_X3_series"] < 1e-8)
        return ok

    s2_ultra_all_fields_guarded = _verify_s2_ultra_guards(s2_ultra_records)
    _check(s2_ultra_all_fields_guarded, "Ultra-large-N Lambert-W/log approximation guard failed")
    _check(abs(s2_ultra_records[-1]["one_minus_Xi_breath_times_Xmax"] - 1.0) < 5e-4, "Large-N (1-Xi)*X != 1")
    _check(abs(s2_ultra_records[-1]["one_minus_Xi_CS_times_Xmax2"] - 1.0) < 5e-4, "Large-N (1-Xi_CS)*X^2 != 1")
    _check(abs(s2_ultra_records[-1]["Xi_CS_X4_subleading_coeff_approaching_3"] - 3.0) < 2e-3, "Xi_CS 3/X^4 coeff != 3")

    # 1e. Full discrete integer sweep N = 2..500 guarding interior points, monotonicity,
    #     exact [0.349, 0.72] membership (4 <= N <= 240, 237 integers), and action signs
    s2_int_sweep = [s2_exact_discrete_float64(N_i) for N_i in range(2, 501)]
    s2_by_int_N = {r["N"]: r for r in s2_int_sweep}
    s2_strict_monotone_N2_to_500 = bool(
        all(s2_int_sweep[i]["Xi_breath"] < s2_int_sweep[i + 1]["Xi_breath"] for i in range(len(s2_int_sweep) - 1))
    )
    s2_benchmark_integers_N2_to_500 = [
        r["N"] for r in s2_int_sweep if BENCHMARK_XI_LO <= r["Xi_breath"] <= BENCHMARK_XI_HI
    ]
    s2_positive_bare_integers_N2_to_500 = [r["N"] for r in s2_int_sweep if r["S_pure_bare"] > 0.0]
    s2_uv_plus_d2_all_positive_N2_to_500 = bool(
        all(r["S_pure_uv_plus_d2_normalized"] > 0.0 and r["S_pure_uv_normalized"] > 0.0 for r in s2_int_sweep)
    )
    _check(s2_strict_monotone_N2_to_500, "S^2_N Xi_breath not strictly increasing across N = 2..500")
    _check(
        s2_benchmark_integers_N2_to_500 == list(range(4, 241)),
        f"S^2_N benchmark integer set != [4..240]: count={len(s2_benchmark_integers_N2_to_500)}",
    )
    _check(
        s2_positive_bare_integers_N2_to_500 == list(range(2, 364)),
        f"S^2_N positive bare action set != [2..363]: count={len(s2_positive_bare_integers_N2_to_500)}",
    )
    _check(s2_uv_plus_d2_all_positive_N2_to_500, "UV-normalized S^2_N positivity failed on N = 2..500")

    s2_n3 = s2_by_int_N[3]
    s2_n4 = s2_by_int_N[4]
    s2_n100 = s2_by_int_N[100]
    s2_n240 = s2_by_int_N[240]
    s2_n241 = s2_by_int_N[241]
    s2_n321 = s2_by_int_N[321]
    s2_n363 = s2_by_int_N[363]
    s2_n364 = s2_by_int_N[364]

    # -------------------------------------------------------------------------
    # SECTION 2 (Theorem 4.2): Universal Edge Law, 8 Continuum Families,
    #                          Double-Scaling Species Lock & UV Action Positivity
    # -------------------------------------------------------------------------
    print("\n[Section 2 / Theorem 4.2] Universal Edge Law, 8 Continuum Families & UV-Normalized Positivity")

    edge_test_cases = [
        ("T1_edge_gamma_0p5", 0.5, 0.5, 0.0),
        ("S2_Weyl_d2_gamma_1", 1.0, 1.0, 0.0),
        ("S3_Weyl_d3_gamma_1", 1.5, 1.0, 0.0),
        ("S4_Weyl_d4_gamma_1", 2.0, 1.0, 0.0),
        ("Wigner_MP_q1_gamma_1p5", 0.5, 1.5, 0.0),
        ("T4_Beta_2_2_gamma_2", 2.0, 2.0, 0.0),
        ("Soft_edge_gamma_2p5", 1.0, 2.5, 0.0),
        ("Wigner_MP_q1_nonzero_dy2", 0.5, 1.5, 0.5),
    ]
    edge_verifications = []
    for label, a_ir, g_ed, dy2_test in edge_test_cases:
        a1_sl = 1.0 - a_ir
        ex_3000 = beta_family_exact_mp(3000, a_ir, g_ed, dy2_val=dy2_test)
        _check(float(ex_3000["Xi_prob_diff"]) < 1e-45, f"Continuum probability master identity failed on {label}")
        as_br, as_cs = universal_edge_asymptotic_mp(3000, g_ed, a1_sl, R_F_val=ex_3000["R_F"])
        err_br = float(abs(ex_3000["Xi_breath"] - as_br))
        err_cs = float(abs(ex_3000["Xi_CS"] - as_cs))
        _check(err_br < 1e-12 and err_cs < 1e-12, f"Universal edge asymptotic failed on {label}: {err_br}, {err_cs}")
        edge_verifications.append({
            "case": label,
            "alpha_ir": a_ir,
            "gamma": g_ed,
            "a1_slope": a1_sl,
            "dy2": dy2_test,
            "R_F": float(ex_3000["R_F"]),
            "X_test": 3000,
            "Xi_breath_exact_50dps": float(ex_3000["Xi_breath"]),
            "Xi_breath_3term_asym": float(as_br),
            "abs_err_Xi_breath_at_X3000": err_br,
            "abs_err_Xi_CS_at_X3000": err_cs,
        })

    # Fixed nontrivial d_F in {0.25, 0.50} cubic-term sensitivity tests at X = 3000
    fixed_dF_sensitivity_checks = []
    for label_df, a_ir_df, g_df, rf_fixed in (
        ("Wigner_Beta_0p5_1p5_fixed_dF_0p25", 0.5, 1.5, 0.75),
        ("T4_Beta_2_2_fixed_dF_0p50", 2.0, 2.0, 0.50),
    ):
        a1_df = 1.0 - a_ir_df
        X_df = mp.mpf(3000)
        rf_mp = mp.mpf(str(rf_fixed))
        df_mp = 1 - rf_mp
        ex_b = beta_family_exact_mp(X_df, a_ir_df, g_df, dy2_val=0.0, include_action=False, R_F_override=rf_mp)
        _check(float(ex_b["Xi_prob_diff"]) < 1e-45, f"Fixed R_F prob master identity failed on {label_df}")
        xi_ex_rf = ex_b["Xi_breath"]
        xi_as_full, _ = universal_edge_asymptotic_mp(X_df, g_df, a1_df, R_F_val=rf_mp)
        g_m = mp.mpf(str(g_df))
        a1_m = mp.mpf(str(a1_df))
        cubic_df_term = (
            (g_m * g_m + (a1_m - 9) * g_m + 9) * df_mp
            + (2 * g_m - 5) * (df_mp ** 2)
            + (df_mp ** 3)
        ) / (X_df ** 3)
        xi_as_no_cubic_df = xi_as_full - cubic_df_term
        err_full_df = float(abs(xi_ex_rf - xi_as_full))
        err_no_cubic_df = float(abs(xi_ex_rf - xi_as_no_cubic_df))
        _check(
            err_full_df < 5e-13 and err_no_cubic_df > 1e-11 and err_no_cubic_df > 200.0 * err_full_df,
            f"Fixed d_F cubic sensitivity check failed on {label_df}: full={err_full_df}, no_cubic={err_no_cubic_df}",
        )
        fixed_dF_sensitivity_checks.append({
            "case": label_df,
            "R_F": rf_fixed,
            "d_F": float(df_mp),
            "X_test": 3000,
            "abs_err_full_cubic_dF": err_full_df,
            "abs_err_without_cubic_dF_term": err_no_cubic_df,
            "sensitivity_ratio_omitted_over_full": err_no_cubic_df / err_full_df,
        })

    # Verify T^d Brillouin exact Bessel formula against 50-digit mpmath AND Van Hove edge asymptotic (gamma = d/2, a_1 = d/2)
    torus_edge_verifications = []
    X_td_test = mp.mpf(4000)
    for d_t in (1, 2, 3, 4):
        d_mp = mp.mpf(d_t)
        z_mp = X_td_test / (2 * d_mp)
        r_mp = mp.besseli(1, z_mp) / mp.besseli(0, z_mp)
        rp_mp = 1 - r_mp / z_mp - r_mp * r_mp
        rpp_mp = -rp_mp / z_mp + r_mp / (z_mp * z_mp) - 2 * r_mp * rp_mp
        k1_m = (1 + r_mp) / 2
        k2_m = rp_mp / (4 * d_mp)
        k3_m = rpp_mp / (8 * d_mp * d_mp)
        m1_m, m2_m, m3_m = k1_m, k2_m + k1_m ** 2, k3_m + 3 * k2_m * k1_m + k1_m ** 3
        I0_m = 2 + X_td_test * m1_m
        I1_m = 2 * X_td_test * m1_m + (X_td_test ** 2) * m2_m
        I2_m = 2 * (X_td_test ** 2) * m2_m + (X_td_test ** 3) * m3_m
        Jst_m = X_td_test * m1_m + (X_td_test ** 2) * m2_m
        xi_br_td_mp = (I1_m ** 2) / (I0_m * (I2_m + Jst_m))
        xi_cs_td_mp = (I1_m ** 2) / (I0_m * I2_m)
        td_f64 = torus_td_bessel_exact(4000.0, d_t, dy2_val=0.0)
        _check(abs(td_f64["Xi_breath"] - float(xi_br_td_mp)) < 1e-14, f"T^{d_t} float64 vs mpmath mismatch")
        as_br_t, as_cs_t = universal_edge_asymptotic_mp(4000, 0.5 * d_t, 0.5 * d_t, R_F_val=1.0)
        err_td_br = float(abs(xi_br_td_mp - as_br_t))
        err_td_cs = float(abs(xi_cs_td_mp - as_cs_t))
        _check(err_td_br < 1e-12 and err_td_cs < 1e-12, f"T^{d_t} Van Hove edge asymptotic mismatch: {err_td_br}")
        # Cross-check T^d Gauss-Legendre Schwinger K1, K2 at X=2.0, dy2=0.005 against mpmath.quad
        td_dy = torus_td_bessel_exact(2.0, d_t, dy2_val=0.005)
        c_mp = mp.mpf(2) / (2 * d_mp * mp.mpf("0.005"))
        k1_mp = 1 - mp.quad(lambda s: mp.exp(-s) * ((mp.exp(-c_mp * s) * mp.besseli(0, c_mp * s)) ** d_t), [0, mp.inf])
        k2_mp = 1 - mp.quad(lambda s: (2 - s) * mp.exp(-s) * ((mp.exp(-c_mp * s) * mp.besseli(0, c_mp * s)) ** d_t), [0, mp.inf])
        rf_err = abs(td_dy["R_F"] - float(k2_mp / k1_mp))
        _check(rf_err < 1e-13, f"T^{d_t} GL64 vs mpmath Schwinger R_F mismatch: {rf_err}")
        torus_edge_verifications.append({
            "d": d_t,
            "gamma_van_hove": 0.5 * d_t,
            "a1_van_hove": 0.5 * d_t,
            "X_test": 4000,
            "abs_err_Xi_breath_at_X4000": err_td_br,
            "abs_err_Xi_CS_at_X4000": err_td_cs,
            "schwinger_GL64_vs_mp50_RF_err_at_X2": rf_err,
        })

    # Cross-check upgraded 3-term Frullani tail on T^2 (slowest t^{-1} decay) against 50-dps mpmath
    t2_x1_full = torus_td_bessel_exact(1.0, 2, 0.0)
    mp_t2_neg_ln = float(
        mp.quad(
            lambda t: (((mp.exp(-t / 4) * mp.besseli(0, t / 4)) ** 2) - mp.exp(-t)) / t,
            [0, 1, 16, 256, 4096, mp.inf],
        )
    )
    r_t2_mp = float(mp.besseli(1, mp.mpf("0.25")) / mp.besseli(0, mp.mpf("0.25")))
    k1_t2_mp = 0.5 * (1.0 + r_t2_mp)
    k2_t2_mp = (1.0 - r_t2_mp / 0.25 - r_t2_mp * r_t2_mp) / 8.0
    s_bos_t2_mp = k1_t2_mp / (k1_t2_mp + k2_t2_mp + k1_t2_mp * k1_t2_mp)
    t2_frullani_action_err = abs(t2_x1_full["s_uv_norm_over_cF_N2"] - (s_bos_t2_mp + mp_t2_neg_ln))
    _check(t2_frullani_action_err < 1e-13, f"T^2 3-term Frullani action error too large: {t2_frullani_action_err}")

    # Round S^d discrete Dirac convergence to sharp Weyl Beta(d/2, 1)
    round_sd_convergence = []
    for d_s in (2, 3, 4):
        sd_weyl = float(beta_family_exact_mp(2.0, 0.5 * d_s, 1.0, dy2_val=0.005)["Xi_breath"])
        diffs = {}
        for L_m in (200, 1000, 4000):
            sd_d = round_sd_discrete_dirac(d_s, L_m, X_val=2.0, dy2_val=0.005)
            diffs[f"L_max={L_m}"] = abs(sd_d["Xi_breath"] - sd_weyl)
        _check(diffs["L_max=200"] > diffs["L_max=1000"] > diffs["L_max=4000"], f"S^{d_s} discrete convergence not monotone")
        _check(diffs["L_max=4000"] < 5e-4, f"Round S^{d_s} discrete vs Weyl continuum mismatch: {diffs['L_max=4000']}")
        round_sd_convergence.append({"d": d_s, "X_test": 2.0, "dy2": 0.005, "Xi_weyl_continuum": sd_weyl, "abs_diffs": diffs})

    # Exact closed-form X_* = 1, td2 -> 0^+ species-lock anchors (50-digit verification + independent raw-measure check)
    e_mp = mp.e
    erfi1_mp = mp.sqrt(mp.pi) * mp.erfi(1)
    b0_half = mp.besseli(0, mp.mpf("0.5"))
    b1_half = mp.besseli(1, mp.mpf("0.5"))

    s2_X1_mp = beta_family_exact_mp(1, 1.0, 1.0, 0.0)["Xi_breath"]
    s3_X1_mp = beta_family_exact_mp(1, 1.5, 1.0, 0.0)["Xi_breath"]
    s4_X1_mp = beta_family_exact_mp(1, 2.0, 1.0, 0.0)["Xi_breath"]
    mp1_X1_mp = beta_family_exact_mp(1, 0.5, 1.5, 0.0)["Xi_breath"]

    s2_X1_cf = (e_mp ** 2) / ((2 * e_mp - 1) * (e_mp + 1))
    s3_X1_cf = ((10 * e_mp - 3 * erfi1_mp) ** 2) / ((6 * e_mp - erfi1_mp) * (27 * erfi1_mp - 10 * e_mp))
    s4_X1_cf = 1 / (e_mp * (e_mp - 2))
    mp1_X1_cf = ((b0_half + b1_half) ** 2) / (2 * (2 * b0_half - b1_half) * (b0_half + 2 * b1_half))

    _check(float(abs(s2_X1_mp - s2_X1_cf)) < 1e-48, "d=2 S^2_inf X_*=1 closed form failed")
    _check(float(abs(s3_X1_mp - s3_X1_cf)) < 1e-48, "d=3 S^3_inf X_*=1 closed form failed")
    _check(float(abs(s4_X1_mp - s4_X1_cf)) < 1e-48, "d=4 S^4_inf X_*=1 closed form failed")
    _check(float(abs(mp1_X1_mp - mp1_X1_cf)) < 1e-48, "MP q=1 X_*=1 Bessel closed form failed")

    t2_X1 = t2_x1_full["Xi_breath"]
    t3_X1 = torus_td_bessel_exact(1.0, 3, 0.0)["Xi_breath"]
    t4_X1 = torus_td_bessel_exact(1.0, 4, 0.0)["Xi_breath"]
    mp05_X1 = marchenko_pastur_exact(1.0, 0.5, 0.0)["Xi_breath"]
    mp05_X2 = marchenko_pastur_exact(2.0, 0.5, 0.0)["Xi_breath"]
    mp1_X2 = marchenko_pastur_exact(2.0, 1.0, 0.0)["Xi_breath"]
    _check(0.4462 < t2_X1 < t3_X1 < t4_X1 < 0.4478, "T^{2,3,4} X_*=1 Brillouin ordering/range check failed")
    _check(BENCHMARK_XI_LO <= float(s2_X1_mp) <= BENCHMARK_XI_HI, "S^2_inf(X_*=1) not in [0.349, 0.72]")
    _check(BENCHMARK_XI_LO <= float(s3_X1_mp) <= BENCHMARK_XI_HI, "S^3_inf(X_*=1) not in [0.349, 0.72]")
    _check(BENCHMARK_XI_LO <= float(s4_X1_mp) <= BENCHMARK_XI_HI, "S^4_inf(X_*=1) not in [0.349, 0.72]")
    _check(BENCHMARK_XI_LO <= mp05_X1 <= BENCHMARK_XI_HI and BENCHMARK_XI_LO <= mp1_X2 <= BENCHMARK_XI_HI, "MP window check failed")

    unit_species_lock_anchors_dict = {
        "d2_sharp_Weyl_S2_inf": {
            "formula": "e^2 / ((2e - 1)(e + 1))",
            "value": float(s2_X1_mp),
            "abs_err_vs_50dps_1F1": float(abs(s2_X1_mp - s2_X1_cf)),
        },
        "d3_sharp_Weyl_S3_inf": {
            "formula": "(10e - 3 sqrt(pi) erfi(1))^2 / ((6e - sqrt(pi) erfi(1))(27 sqrt(pi) erfi(1) - 10e))",
            "value": float(s3_X1_mp),
            "abs_err_vs_50dps_1F1": float(abs(s3_X1_mp - s3_X1_cf)),
        },
        "d4_sharp_Weyl_S4_inf": {
            "formula": "1 / (e * (e - 2))",
            "value": float(s4_X1_mp),
            "abs_err_vs_50dps_1F1": float(abs(s4_X1_mp - s4_X1_cf)),
        },
        "Wigner_Marchenko_Pastur_q1": {
            "formula": "(I_0(1/2) + I_1(1/2))^2 / (2 * (2 I_0(1/2) - I_1(1/2)) * (I_0(1/2) + 2 I_1(1/2)))",
            "value_X1": float(mp1_X1_mp),
            "value_X2": mp1_X2,
            "abs_err_vs_50dps_1F1": float(abs(mp1_X1_mp - mp1_X1_cf)),
        },
        "Marchenko_Pastur_q0p5": {"value_X1": mp05_X1, "value_X2": mp05_X2},
        "Torus_Brillouin_T2_T3_T4": {"T2_X1": t2_X1, "T3_X1": t3_X1, "T4_X1": t4_X1},
    }
    indep_anchor_checks = verify_independent_continuum_anchors_and_prob_master(unit_species_lock_anchors_dict)
    unit_species_lock_anchors_dict["independent_raw_probability_measure_verification"] = indep_anchor_checks

    print(
        f"  [Species-lock X_*=1, td2->0^+] S^2_inf={float(s2_X1_mp):.12f}, S^3_inf={float(s3_X1_mp):.12f}, "
        f"S^4_inf={float(s4_X1_mp):.12f} | T^2..4=({t2_X1:.6f}, {t3_X1:.6f}, {t4_X1:.6f}) | "
        f"MP(q=0.5,X=1)={mp05_X1:.6f}, MP(q=1,X=1)={float(mp1_X1_mp):.6f}, MP(q=1,X=2)={mp1_X2:.6f}"
    )

    # Cross-check _beta_E_ln_u_plus_td2_gl64 against 50-digit mpmath quadrature at (a=0.5, g=1.5, td2=0.00125)
    gl_ln_chk = _beta_E_ln_u_plus_td2_gl64(0.5, 1.5, 0.00125)
    mp_ln_chk = float(
        (2 / mp.pi) * mp.quad(lambda th: 2 * (mp.cos(th) ** 2) * mp.log(mp.sin(th) ** 2 + mp.mpf("0.00125")), [0, mp.pi / 2])
    )
    _check(abs(gl_ln_chk - mp_ln_chk) < 1e-14, f"Beta E[ln(u+td2)] GL64 check failed: {abs(gl_ln_chk - mp_ln_chk)}")

    # All 8 continuum geometry families: curves, [0.349, 0.72] pre-images, and UV-normalized action positivity
    families = [
        ("S2_Weyl_d2_sharp_gamma1", lambda X, dy, act=True: beta_family_exact_mp(X, 1.0, 1.0, dy, include_action=act)),
        ("S3_Weyl_d3_sharp_gamma1", lambda X, dy, act=True: beta_family_exact_mp(X, 1.5, 1.0, dy, include_action=act)),
        ("S4_Weyl_d4_sharp_gamma1", lambda X, dy, act=True: beta_family_exact_mp(X, 2.0, 1.0, dy, include_action=act)),
        ("T2_Brillouin_gamma1", lambda X, dy, act=True: torus_td_bessel_exact(X, 2, dy)),
        ("T3_Brillouin_gamma1p5", lambda X, dy, act=True: torus_td_bessel_exact(X, 3, dy)),
        ("T4_Brillouin_gamma2", lambda X, dy, act=True: torus_td_bessel_exact(X, 4, dy)),
        ("Wigner_MP_q1_gamma1p5", lambda X, dy, act=True: (
            beta_family_exact_mp(X, 0.5, 1.5, dy, include_action=act) if not act else marchenko_pastur_exact(X, 1.0, dy)
        )),
        ("Marchenko_Pastur_q0p5_gamma1p5", lambda X, dy, act=True: marchenko_pastur_exact(X, 0.5, dy)),
    ]
    families_by_name = dict(families)

    double_scaling_windows = []
    X_grid_sample = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0]
    family_curves_td0 = {}
    uv_action_positivity_records = []
    jstat_strictly_increasing_all_8 = True
    jensen_domain_all_baseline = True

    for fname, f_eval in families:
        curve_dict = {}
        pos_samples = []
        lam_grid_vals = []
        for xv in X_grid_sample:
            ev0 = f_eval(xv, 0.0, True)
            xi_v = float(ev0["Xi_breath"])
            lam_grid_vals.append(float(ev0["lambda_F"]))
            s_bare_v = float(ev0["s_bare_alpha1_over_cF_N2"])
            s_uv_v = float(ev0["s_uv_norm_over_cF_N2"])
            s_uv_d2_v = float(ev0["s_uv_plus_d2_over_cF_N2"])
            e_u_plus_td2 = float(ev0["E_u"]) + float(ev0["td2"])
            jensen_domain_all_baseline = jensen_domain_all_baseline and (e_u_plus_td2 <= 1.0)
            _check(float(ev0["Xi_prob_diff"]) < 1e-14, f"Prob identity failed on {fname} X={xv}")
            _check(e_u_plus_td2 <= 1.0, f"Jensen condition E[u]+td2 <= 1 failed on td2=0 {fname} X={xv}")
            _check(s_uv_v > 0.0 and s_uv_d2_v > 0.0, f"UV-normalized continuum action not positive on {fname} X={xv}")
            if xv <= 10.0:
                curve_dict[f"X={xv}"] = xi_v
            if xv in (0.5, 1.0, 2.0, 4.0, 10.0, 20.0):
                pos_samples.append({
                    "X_star": xv,
                    "E_u_plus_td2": e_u_plus_td2,
                    "s_bare_alpha1_over_cF_N2": s_bare_v,
                    "s_uv_norm_over_cF_N2": s_uv_v,
                    "s_uv_plus_d2_over_cF_N2": s_uv_d2_v,
                })
        family_curves_td0[fname] = curve_dict
        fam_jstat_inc = all(lam_grid_vals[i] < lam_grid_vals[i + 1] for i in range(len(lam_grid_vals) - 1))
        jstat_strictly_increasing_all_8 = jstat_strictly_increasing_all_8 and fam_jstat_inc
        _check(fam_jstat_inc, f"J_stat(X) not strictly increasing on {fname}")

        bare_turn_bool = bool(pos_samples[0]["s_bare_alpha1_over_cF_N2"] > 0.0 > pos_samples[-1]["s_bare_alpha1_over_cF_N2"])
        _check(bare_turn_bool, f"Expected bare action sign turnover between X=0.5 and X=20 on {fname}")
        ev_X1 = f_eval(1.0, 0.0, True)
        s_uv_X1 = float(ev_X1["s_uv_norm_over_cF_N2"])
        lam_X1 = float(ev_X1["lambda_F"])
        s_bare_X1_N4 = s_uv_X1 - math.log(4.0 * CF_BASE / lam_X1)
        s_bare_X1_N1000 = s_uv_X1 - math.log(1000.0 * CF_BASE / lam_X1)
        _check(s_bare_X1_N4 > 0.0 > s_bare_X1_N1000 and s_uv_X1 > 0.0,
               f"Species-lock X_*=1 bare sign turnover vs UV positivity check failed on {fname}")
        uv_action_positivity_records.append({
            "family": fname,
            "min_s_uv_norm_across_grid": min(r["s_uv_norm_over_cF_N2"] for r in pos_samples),
            "min_s_uv_plus_d2_across_grid": min(r["s_uv_plus_d2_over_cF_N2"] for r in pos_samples),
            "bare_alpha1_positive_at_X0p5_and_negative_at_X20": bare_turn_bool,
            "species_lock_X1_s_uv_norm_N_independent": s_uv_X1,
            "species_lock_X1_s_bare_at_N4_cF0p25": s_bare_X1_N4,
            "species_lock_X1_s_bare_at_N1000_cF0p25": s_bare_X1_N1000,
            "samples_td2_0": pos_samples,
        })

        for dy_v in (0.0, 0.005):
            x_lo = float(brentq(lambda x: float(f_eval(x, dy_v, False)["Xi_breath"]) - BENCHMARK_XI_LO, 0.05, 15.0, xtol=1e-13))
            x_hi = float(brentq(lambda x: float(f_eval(x, dy_v, False)["Xi_breath"]) - BENCHMARK_XI_HI, 0.05, 25.0, xtol=1e-13))
            ev_lo = f_eval(x_lo, dy_v, True)
            ev_hi = f_eval(x_hi, dy_v, True)
            ev_1 = f_eval(1.0, dy_v, True)
            ev_2 = f_eval(2.0, dy_v, True)
            lam_lo = float(ev_lo["lambda_F"])
            lam_hi = float(ev_hi["lambda_F"])
            for ev_w in (ev_lo, ev_hi, ev_1, ev_2):
                jensen_domain_all_baseline = jensen_domain_all_baseline and (
                    float(ev_w["E_u"]) + float(ev_w["td2"]) <= 1.0
                )
            _check(
                float(ev_lo["s_uv_norm_over_cF_N2"]) > 0.0
                and float(ev_hi["s_uv_norm_over_cF_N2"]) > 0.0
                and float(ev_lo["s_uv_plus_d2_over_cF_N2"]) > 0.0
                and float(ev_hi["s_uv_plus_d2_over_cF_N2"]) > 0.0,
                f"UV-normalized action not positive on {fname} [0.349, 0.72] window",
            )
            rec_ds = {
                "family": fname,
                "dy2": dy_v,
                "Xi_at_X1": float(ev_1["Xi_breath"]),
                "Xi_at_X2": float(ev_2["Xi_breath"]),
                "X_window_for_0p349_0p72": [x_lo, x_hi],
                "tHooft_lambdaF_window_N_alpha_cF": [lam_lo, lam_hi],
                "implied_N_window_at_alpha1_cF0p25": [4.0 * lam_lo, 4.0 * lam_hi],
                "max_E_u_plus_td2_at_window_endpoints": max(
                    float(ev_lo["E_u"]) + float(ev_lo["td2"]),
                    float(ev_hi["E_u"]) + float(ev_hi["td2"]),
                ),
                "s_uv_norm_over_cF_N2_at_window_endpoints": [
                    float(ev_lo["s_uv_norm_over_cF_N2"]),
                    float(ev_hi["s_uv_norm_over_cF_N2"]),
                ],
                "s_uv_plus_d2_over_cF_N2_at_window_endpoints": [
                    float(ev_lo["s_uv_plus_d2_over_cF_N2"]),
                    float(ev_hi["s_uv_plus_d2_over_cF_N2"]),
                ],
            }
            double_scaling_windows.append(rec_ds)
            if dy_v == 0.0:
                print(
                    f"  [DS Window td2=0] {fname:30s}: Xi(1)={rec_ds['Xi_at_X1']:.4f}, Xi(2)={rec_ds['Xi_at_X2']:.4f} | "
                    f"X in [{x_lo:.4f}, {x_hi:.4f}], lambda_F in [{lam_lo:.4f}, {lam_hi:.4f}] "
                    f"(4*lambda_F in [{4*lam_lo:.2f}, {4*lam_hi:.2f}])"
                )

    # Guard all 16 serialized double-scaling window records directly from their dict fields
    def _verify_all_16_window_records(win_list):
        if len(win_list) != 16:
            return False
        for rw in win_list:
            fev = families_by_name[rw["family"]]
            dy_w = rw["dy2"]
            x_l, x_h = rw["X_window_for_0p349_0p72"]
            lam_l, lam_h = rw["tHooft_lambdaF_window_N_alpha_cF"]
            n_l, n_h = rw["implied_N_window_at_alpha1_cF0p25"]
            if not (0.0 < x_l < x_h and 0.0 < lam_l < lam_h):
                return False
            chk_l = fev(x_l, dy_w, False)
            chk_h = fev(x_h, dy_w, False)
            chk_1 = fev(1.0, dy_w, False)
            chk_2 = fev(2.0, dy_w, False)
            if abs(float(chk_l["Xi_breath"]) - BENCHMARK_XI_LO) >= 1e-12:
                return False
            if abs(float(chk_h["Xi_breath"]) - BENCHMARK_XI_HI) >= 1e-12:
                return False
            if abs(float(chk_1["Xi_breath"]) - rw["Xi_at_X1"]) >= 1e-13:
                return False
            if abs(float(chk_2["Xi_breath"]) - rw["Xi_at_X2"]) >= 1e-13:
                return False
            if abs(float(chk_l["lambda_F"]) - lam_l) >= 1e-11 or abs(float(chk_h["lambda_F"]) - lam_h) >= 1e-10:
                return False
            if abs(4.0 * lam_l - n_l) >= 1e-10 or abs(4.0 * lam_h - n_h) >= 1e-9:
                return False
        return True

    all_16_windows_endpoints_verified = _verify_all_16_window_records(double_scaling_windows)
    _check(all_16_windows_endpoints_verified, "Serialized double-scaling window endpoint verification failed")
    _check(jensen_domain_all_baseline, "Baseline dy2 in {0, 0.005} failed sufficient Jensen condition E[u]+td2 <= 1")

    # Stationary large-td2 counterexample witness on S^2_inf (td2 = 1, lambda_F = e - 1):
    # demonstrates why unshifted Lambda_ref^2 = Lambda_UV^2 requires a small-regulator
    # hypothesis (such as E[u] + td2 <= 1), whereas shifted Lambda_ref^2 = Lambda_UV^2 + d2
    # is unconditionally strictly positive for ALL (X_* > 0, td2 >= 0).
    lam_ce_target = math.e - 1.0
    x_ce_td1 = float(
        brentq(
            lambda x: float(beta_family_exact_mp(x, 1.0, 1.0, dy2_val=x, include_action=False)["lambda_F"]) - lam_ce_target,
            0.1,
            2.0,
            xtol=1e-15,
        )
    )
    ev_ce_td1 = beta_family_exact_mp(x_ce_td1, 1.0, 1.0, dy2_val=x_ce_td1, include_action=True)
    s_uv_unshifted_ce = float(ev_ce_td1["s_uv_norm_over_cF_N2"])
    s_uv_shifted_ce = float(ev_ce_td1["s_uv_plus_d2_over_cF_N2"])
    xi_ce = float(ev_ce_td1["Xi_breath"])
    e_u_plus_td2_ce = float(ev_ce_td1["E_u"]) + float(ev_ce_td1["td2"])
    _check(
        BENCHMARK_XI_LO <= xi_ce <= BENCHMARK_XI_HI
        and e_u_plus_td2_ce > 1.0
        and s_uv_unshifted_ce < -0.15
        and s_uv_shifted_ce > 0.50,
        f"Large-td2 S^2_inf counterexample check failed: s_uv={s_uv_unshifted_ce}, s_uv_d2={s_uv_shifted_ce}",
    )
    unshifted_large_td2_counterexample = {
        "family": "S2_Weyl_d2_sharp_gamma1",
        "lambda_F": lam_ce_target,
        "td2_d2_over_LambdaUV2": 1.0,
        "X_star": x_ce_td1,
        "dy2": x_ce_td1,
        "E_u_plus_td2": e_u_plus_td2_ce,
        "Xi_breath": xi_ce,
        "s_uv_unshifted_LambdaUV2_over_cF_N2": s_uv_unshifted_ce,
        "s_uv_shifted_LambdaUV2_plus_d2_over_cF_N2": s_uv_shifted_ce,
    }

    max_X_hi_all_8 = max(r["X_window_for_0p349_0p72"][1] for r in double_scaling_windows)
    max_N_hi_all_8 = max(r["implied_N_window_at_alpha1_cF0p25"][1] for r in double_scaling_windows)
    min_X_lo_all_8 = min(r["X_window_for_0p349_0p72"][0] for r in double_scaling_windows)
    min_N_lo_all_8 = min(r["implied_N_window_at_alpha1_cF0p25"][0] for r in double_scaling_windows)
    _check(4.44 < max_X_hi_all_8 < 4.46, f"Expected global 8-family upper X_* ~ 4.45, got {max_X_hi_all_8}")
    _check(321.0 < max_N_hi_all_8 < 321.5, f"Expected global 8-family upper 4*lambda_F ~ 321.24, got {max_N_hi_all_8}")

    # Non-vacuous k = 6 (Cl_{12}, 576 x 576) vs k = 2 (Cl_4, 36 x 36) operator eigenvalue check on S^2_3
    cl12_ratio_check = verify_cl12_vs_cl4_uv_action_ratio_on_s2_3()

    # -------------------------------------------------------------------------
    # SECTION 3 (Theorem 4.3): Decaying Continuum f(x) = x e^{-ax} Gamma Duality,
    #                          d = 4 Pole No-Go & Paper XIX Shifted f_1(x) Cure
    # -------------------------------------------------------------------------
    print("\n[Section 3 / Theorem 4.3] Decaying Kernel f(x) = x e^{-alpha x} d=4 Pole No-Go vs Shifted f_1(x)")
    benchmarks = fixed_lambda_benchmarks()
    decaying_analysis = decaying_continuum_gamma_analysis()
    decaying_by_d = {r["d"]: r for r in decaying_analysis["dimension_sweep_records"]}

    def _verify_all_7_decaying_records(recs_d):
        expected_ds = [1, 2, 3, 4, 6, 8, 12]
        if [r["d"] for r in recs_d] != expected_ds:
            return False
        for dr in recs_d:
            d_i = dr["d"]
            b = dr["bare_f_xe_minus_ax"]
            s = dr["shifted_PaperXIX_f1_1_plus_ax_e_minus_ax"]
            if b["quadrature_50dps_max_err"] >= 1e-25 or s["quadrature_50dps_max_err"] >= 1e-25:
                return False
            if b["bosonic_radial_slope_sign"] != -1 or b["bosonic_radial_slope_over_Gamma_d2"] >= 0.0:
                return False
            if d_i == 4:
                if b["Xi_CS_nonstationary"] is not None or b["Xi_pure_bosonic_d2S_ds2"] is not None:
                    return False
                if b["exact_rational_Xi_CS"] != "POLE (4/0)":
                    return False
            else:
                ex_cs_b = ((d_i - 2) ** 2) / float((d_i - 4) * (d_i + 2))
                ex_bc_b = ((d_i - 2) ** 2) / float(d_i * (d_i - 4))
                if abs(b["Xi_CS_nonstationary"] - ex_cs_b) >= 1e-14:
                    return False
                if abs(b["Xi_pure_bosonic_d2S_ds2"] - ex_bc_b) >= 1e-14:
                    return False
            if d_i == 2:
                if s["Xi_CS_linear_D2_stabilized"] is not None or s["Xi_D4_stabilized_p4"] is not None:
                    return False
            else:
                ex_cs_s = (d_i ** 3) / float((d_i - 2) * ((d_i + 2) ** 2))
                ex_p4_s = (d_i ** 3) / float((d_i - 2) * (d_i + 2) * (d_i + 4))
                if abs(s["Xi_CS_linear_D2_stabilized"] - ex_cs_s) >= 1e-14:
                    return False
                if abs(s["Xi_D4_stabilized_p4"] - ex_p4_s) >= 1e-14:
                    return False
                if s["variational_2D_p4_err_50dps"] is None or s["variational_2D_p4_err_50dps"] >= 1e-40:
                    return False
        return True

    all_7_decaying_dims_verified = _verify_all_7_decaying_records(decaying_analysis["dimension_sweep_records"])
    _check(all_7_decaying_dims_verified, "Decaying-kernel 7-dimension rational/variational guard failed")
    _check(BENCHMARK_XI_LO <= decaying_by_d[4]["shifted_PaperXIX_f1_1_plus_ax_e_minus_ax"]["Xi_D4_stabilized_p4"] <= BENCHMARK_XI_HI,
           "Shifted f_1 d=4 p=4 Xi_breath = 2/3 not in [0.349, 0.72]")
    for dr in decaying_analysis["dimension_sweep_records"]:
        b = dr["bare_f_xe_minus_ax"]
        s = dr["shifted_PaperXIX_f1_1_plus_ax_e_minus_ax"]
        print(
            f"  d={dr['d']:2d}: bare Xi_CS={b['exact_rational_Xi_CS']:>10s} ({b['status']}) | "
            f"shifted f_1: Xi_CS={s['exact_rational_Xi_CS']:>10s}, Xi_D4(p=4)={s['exact_rational_Xi_D4_p4']:>10s}"
        )

    # -------------------------------------------------------------------------
    # SECTION 4 (Proposition 4.4): Self-Contained 4D O(2) Crystal Sum-Rule
    #                              Compensation (N = 7..40 & m = 1, 2, 3)
    # -------------------------------------------------------------------------
    print("\n[Section 4 / Proposition 4.4] 4D O(2) Crystal Sum-Rule Compensation (N = 7..40, m = 1, 2, 3)")

    # 4a. First-principles O(2) block engine validation: analytic grad & Loewner Hessian vs 4-pt FD at generic N = 7
    eng7 = SelfContainedO2CrystalEngine(7)
    th7_generic = init_o2_z2_sym(7) + 0.03 * np.sin(np.arange(1, 21, dtype=np.float64))
    th7_generic[6:13] -= np.mean(th7_generic[6:13])
    th7_generic[13:20] -= np.mean(th7_generic[13:20])
    _, g7_an, x7_o2 = eng7.eval_S_grad_eigs(th7_generic)
    H7_an = eng7.exact_hessian_o2(th7_generic)
    eps_fd_g = 5e-4
    eps_fd_H = 1e-4
    g7_fd4 = np.zeros_like(g7_an)
    H7_fd4 = np.zeros_like(H7_an)
    for j_p in range(len(th7_generic)):
        d_g = np.zeros_like(th7_generic)
        d_g[j_p] = eps_fd_g
        sp1, _, _ = eng7.eval_S_grad_eigs(th7_generic + d_g)
        sm1, _, _ = eng7.eval_S_grad_eigs(th7_generic - d_g)
        sp2, _, _ = eng7.eval_S_grad_eigs(th7_generic + 2.0 * d_g)
        sm2, _, _ = eng7.eval_S_grad_eigs(th7_generic - 2.0 * d_g)
        g7_fd4[j_p] = (-sp2 + 8.0 * sp1 - 8.0 * sm1 + sm2) / (12.0 * eps_fd_g)

        d_h = np.zeros_like(th7_generic)
        d_h[j_p] = eps_fd_H
        _, gp1, _ = eng7.eval_S_grad_eigs(th7_generic + d_h)
        _, gm1, _ = eng7.eval_S_grad_eigs(th7_generic - d_h)
        _, gp2, _ = eng7.eval_S_grad_eigs(th7_generic + 2.0 * d_h)
        _, gm2, _ = eng7.eval_S_grad_eigs(th7_generic - 2.0 * d_h)
        H7_fd4[:, j_p] = (-gp2 + 8.0 * gp1 - 8.0 * gm1 + gm2) / (12.0 * eps_fd_H)
    H7_fd4 = 0.5 * (H7_fd4 + H7_fd4.T)
    err_o2_grad_fd = float(np.max(np.abs(g7_an - g7_fd4)))
    rel_err_o2_grad_fd = err_o2_grad_fd / max(1.0, float(np.max(np.abs(g7_an))))
    err_o2_hess_fd = float(np.max(np.abs(H7_an - H7_fd4)))
    _check(err_o2_grad_fd < 5e-11 and rel_err_o2_grad_fd < 1e-11, f"O(2) analytic grad vs 4-pt FD failed: {err_o2_grad_fd}")
    _check(err_o2_hess_fd < 1e-9, f"O(2) Loewner Hessian evaluation vs 4-pt FD failed: {err_o2_hess_fd}")

    # Cross-check O(2) block D_K^2 spectrum against full 4N^2 x 4N^2 operator at generic N = 7
    S7_4n2, x7_4n2, _ = full_4N2_eval_eigs_and_grad(eng7.theta_to_4_hermitian_matrices(th7_generic))
    S7_o2, _, _ = eng7.eval_S_grad_eigs(th7_generic)
    err_o2_4n2_spec = float(np.max(np.abs(x7_o2 - x7_4n2)))
    err_o2_4n2_S = abs(S7_o2 - S7_4n2)
    _check(err_o2_4n2_spec < 1e-13 and err_o2_4n2_S < 1e-12, f"O(2) vs full 4N^2 generic mismatch: {err_o2_4n2_spec}")

    # 4b. Z_2-even m = 1 (ker D_K = 4) continuation across N in {7, 8, 12, 16, 20, 24, 28, 32}
    #     (below the Z_2-even 3-sheet spinodal N = 34)
    s2_cache = {N_v: s2_by_int_N[N_v] for N_v in (7, 8, 12, 16, 20, 24, 28, 32, 40)}
    target_m1_Ns = [7, 8, 12, 16, 20, 24, 28, 32]
    cont_grid_m1 = [7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32]

    m1_thetas = {}
    m1_records = []
    th_prev, N_prev = None, None
    for N_c in cont_grid_m1:
        eng_c = SelfContainedO2CrystalEngine(N_c)
        Q_even = build_z2_even_basis(N_c)
        th_0 = init_o2_z2_sym(N_c) if th_prev is None else continue_o2_theta(th_prev, N_prev, N_c, z2_sym=True)
        th_opt = eng_c.optimize(th_0, z2_basis=Q_even)
        S_c, g_c, x_c = eng_c.eval_S_grad_eigs(th_opt)
        gn_c = float(np.max(np.abs(g_c)))
        _check(gn_c < 1e-10, f"m=1 Z_2-even stationarity failed at N={N_c}: |g|={gn_c}")
        m1_thetas[N_c] = th_opt
        th_prev, N_prev = th_opt, N_c

        if N_c in target_m1_Ns:
            rec_m1 = analyze_o2_spectrum_and_sum_rule(x_c, N_c, s2_cache[N_c])
            _check(rec_m1["ker_DK"] == 4, f"Expected ker_DK=4 on m=1 branch at N={N_c}, got {rec_m1['ker_DK']}")
            _check(rec_m1["Xi_prob_master_diff"] < 1e-13, f"Prob master diff >= 1e-13 at m=1 N={N_c}: {rec_m1['Xi_prob_master_diff']}")
            _check(rec_m1["stationarity_sum_rule_rel_residual"] < 1e-11, f"Sum-rule residual at m=1 N={N_c}")
            rec_m1["m_sheets"] = 1
            rec_m1["branch_type"] = "z2_even_irreducible_ker4"
            rec_m1["S_pure_bare"] = S_c
            rec_m1["grad_inf_norm"] = gn_c
            if N_c in (7, 8):
                _, _, grads_p = full_4N2_eval_eigs_and_grad(eng_c.theta_to_4_hermitian_matrices(th_opt))
                palais_inf = max(float(np.max(np.abs(gm))) for gm in grads_p)
                _check(palais_inf < 1e-11, f"Palais full-4N^2 stationarity failed at m=1 N={N_c}: {palais_inf}")
                rec_m1["palais_full_4N2_grad_inf"] = palais_inf
            m1_records.append(rec_m1)

    # 4c. Paper XXIV's opposite-chirality pinched m = 2 (ker D_K = 8) branch via +-v_neg descent at N = 24, 28,
    #     continued downward to N = 12, 16, 20 and upward to N = 32, 40
    eng24 = SelfContainedO2CrystalEngine(24)
    _, hv24 = np.linalg.eigh(eng24.exact_hessian_o2(m1_thetas[24]))
    th_pinch_24 = eng24.optimize(m1_thetas[24] + 0.08 * hv24[:, 0])

    eng28 = SelfContainedO2CrystalEngine(28)
    _, hv28 = np.linalg.eigh(eng28.exact_hessian_o2(m1_thetas[28]))
    th_pinch_28 = eng28.optimize(m1_thetas[28] + 0.08 * hv28[:, 0])

    opp_pinch_thetas = {24: th_pinch_24, 28: th_pinch_28}
    th_cur, N_cur = th_pinch_24, 24
    for N_d in (22, 20, 16, 12):
        eng_d = SelfContainedO2CrystalEngine(N_d)
        th_cur = eng_d.optimize(continue_o2_theta(th_cur, N_cur, N_d, z2_sym=False, preserve_pinch=True))
        opp_pinch_thetas[N_d] = th_cur
        N_cur = N_d

    th_cur, N_cur = th_pinch_28, 28
    for N_u in (32, 36, 40):
        eng_u = SelfContainedO2CrystalEngine(N_u)
        th_cur = eng_u.optimize(continue_o2_theta(th_cur, N_cur, N_u, z2_sym=False, preserve_pinch=True))
        opp_pinch_thetas[N_u] = th_cur
        N_cur = N_u

    m2_opp_records = []
    for N_p in (12, 16, 20, 24, 28, 32, 40):
        eng_p = SelfContainedO2CrystalEngine(N_p)
        th_p = opp_pinch_thetas[N_p]
        S_p, g_p, x_p = eng_p.eval_S_grad_eigs(th_p)
        gn_p = float(np.max(np.abs(g_p)))
        _check(gn_p < 1e-10, f"Opposite m=2 ker=8 stationarity failed at N={N_p}: {gn_p}")
        rec_p = analyze_o2_spectrum_and_sum_rule(x_p, N_p, s2_cache[N_p])
        _check(rec_p["ker_DK"] == 8, f"Expected ker_DK=8 on opposite m=2 branch at N={N_p}, got {rec_p['ker_DK']}")
        _check(rec_p["Xi_prob_master_diff"] < 1e-13, f"Prob master diff >= 1e-13 at m=2 opp N={N_p}: {rec_p['Xi_prob_master_diff']}")
        _check(rec_p["stationarity_sum_rule_rel_residual"] < 1e-11, f"Sum-rule residual at m=2 opp N={N_p}")
        rec_p["m_sheets"] = 2
        rec_p["branch_type"] = "opposite_chirality_pinched_ker8"
        rec_p["S_pure_bare"] = S_p
        rec_p["grad_inf_norm"] = gn_p
        rec_p["pinch_link_index"] = int(np.argmin(np.abs(th_p[: N_p - 1])))
        rec_p["min_abs_u"] = float(np.min(np.abs(th_p[: N_p - 1])))
        _check(rec_p["min_abs_u"] < 1e-12, f"Pinched link u not zero at m=2 opp N={N_p}: {rec_p['min_abs_u']}")
        m2_opp_records.append(rec_p)

    # 4d. Stationary equal-split parallel-chirality m = 2 (ker D_K = 8) candidates (N in 12..40),
    #     near-equal parallel m = 3 (ker D_K = 12) stacks (N in {24, 32, 40}), AND lower-action
    #     asymmetric [n_out, n_mid, n_out] parallel m = 3 (ker D_K = 12) stationary stacks
    #     at N in {24, 28, 32, 40} (which attain strictly lower O(2) action than equal-split m = 2!)
    m2_par_records = []
    th_par_prev, N_par_prev = None, None
    for N_p in (12, 16, 20, 24, 28, 32, 40):
        eng_p = SelfContainedO2CrystalEngine(N_p)
        if th_par_prev is None or N_p <= 20:
            th_seed = build_multisheet_parallel_seed([N_p // 2, N_p // 2], sep=0.56)
        else:
            th_seed = continue_o2_theta(th_par_prev, N_par_prev, N_p, z2_sym=False, preserve_pinch=True)
        th_par = eng_p.optimize(th_seed)
        th_par_prev, N_par_prev = th_par, N_p
        S_p, g_p, x_p = eng_p.eval_S_grad_eigs(th_par)
        gn_p = float(np.max(np.abs(g_p)))
        _check(gn_p < 1e-10, f"Parallel m=2 ker=8 stationarity failed at N={N_p}: {gn_p}")
        rec_p = analyze_o2_spectrum_and_sum_rule(x_p, N_p, s2_cache[N_p])
        _check(rec_p["ker_DK"] == 8, f"Expected ker_DK=8 on parallel m=2 branch at N={N_p}, got {rec_p['ker_DK']}")
        _check(rec_p["Xi_prob_master_diff"] < 1e-13, f"Prob master diff >= 1e-13 at m=2 par N={N_p}: {rec_p['Xi_prob_master_diff']}")
        _check(rec_p["stationarity_sum_rule_rel_residual"] < 1e-11, f"Sum-rule residual at m=2 par N={N_p}")
        rec_p["m_sheets"] = 2
        rec_p["sheet_split"] = [N_p // 2, N_p // 2]
        rec_p["branch_type"] = "parallel_chirality_equal_split_ker8"
        rec_p["S_pure_bare"] = S_p
        rec_p["grad_inf_norm"] = gn_p
        rec_p["min_abs_u"] = float(np.min(np.abs(th_par[: N_p - 1])))
        _check(rec_p["min_abs_u"] < 1e-12, f"Pinched link u not zero at m=2 par N={N_p}")
        if N_p == 12:
            _, _, grads_p12 = full_4N2_eval_eigs_and_grad(eng_p.theta_to_4_hermitian_matrices(th_par))
            palais_12 = max(float(np.max(np.abs(gm))) for gm in grads_p12)
            _check(palais_12 < 1e-11, f"Palais full-4N^2 stationarity failed at m=2 par N=12: {palais_12}")
            rec_p["palais_full_4N2_grad_inf"] = palais_12
        m2_par_records.append(rec_p)

    m3_records = []
    for N_3, split_3 in ((24, [8, 8, 8]), (32, [11, 10, 11]), (40, [13, 14, 13])):
        eng_3 = SelfContainedO2CrystalEngine(N_3)
        th_3 = eng_3.optimize(build_multisheet_parallel_seed(split_3, sep=0.56))
        S_3, g_3, x_3 = eng_3.eval_S_grad_eigs(th_3)
        gn_3 = float(np.max(np.abs(g_3)))
        _check(gn_3 < 1e-10, f"Parallel near-equal m=3 ker=12 stationarity failed at N={N_3}: {gn_3}")
        rec_3 = analyze_o2_spectrum_and_sum_rule(x_3, N_3, s2_cache[N_3])
        _check(rec_3["ker_DK"] == 12, f"Expected ker_DK=12 on m=3 branch at N={N_3}, got {rec_3['ker_DK']}")
        _check(rec_3["Xi_prob_master_diff"] < 1e-13, f"Prob master diff >= 1e-13 at m=3 par N={N_3}: {rec_3['Xi_prob_master_diff']}")
        _check(rec_3["stationarity_sum_rule_rel_residual"] < 1e-11, f"Sum-rule residual at m=3 par N={N_3}")
        rec_3["m_sheets"] = 3
        rec_3["sheet_split"] = split_3
        rec_3["branch_type"] = "parallel_chirality_near_equal_3sheet_ker12"
        rec_3["S_pure_bare"] = S_3
        rec_3["grad_inf_norm"] = gn_3
        m3_records.append(rec_3)

    m2_par_by_N = {r["N"]: r for r in m2_par_records}
    m3_asym_records = []
    for N_3a, split_3a in ((24, [6, 12, 6]), (28, [7, 14, 7]), (32, [8, 16, 8]), (40, [11, 18, 11])):
        eng_3a = SelfContainedO2CrystalEngine(N_3a)
        th_3a = eng_3a.optimize(build_multisheet_parallel_seed(split_3a, sep=0.56))
        S_3a, g_3a, x_3a = eng_3a.eval_S_grad_eigs(th_3a)
        gn_3a = float(np.max(np.abs(g_3a)))
        _check(gn_3a < 1e-10, f"Asymmetric m=3 ker=12 stationarity failed at N={N_3a}: {gn_3a}")
        rec_3a = analyze_o2_spectrum_and_sum_rule(x_3a, N_3a, s2_cache[N_3a])
        _check(rec_3a["ker_DK"] == 12, f"Expected ker_DK=12 on asymmetric m=3 at N={N_3a}, got {rec_3a['ker_DK']}")
        _check(rec_3a["Xi_prob_master_diff"] < 1e-13, f"Prob master diff >= 1e-13 at asym m=3 N={N_3a}")
        _check(rec_3a["stationarity_sum_rule_rel_residual"] < 1e-11, f"Sum-rule residual at asym m=3 N={N_3a}")
        dS_vs_m2_par = S_3a - m2_par_by_N[N_3a]["S_pure_bare"]
        _check(dS_vs_m2_par < -0.10, f"Expected asymmetric m=3 {split_3a} to beat equal-split m=2 at N={N_3a}: dS={dS_vs_m2_par}")
        rec_3a["m_sheets"] = 3
        rec_3a["sheet_split"] = split_3a
        rec_3a["branch_type"] = "parallel_chirality_asymmetric_3sheet_ker12"
        rec_3a["S_pure_bare"] = S_3a
        rec_3a["S_pure_minus_equal_split_m2_parallel"] = dS_vs_m2_par
        rec_3a["grad_inf_norm"] = gn_3a
        m3_asym_records.append(rec_3a)

    # Index records by N for headline Section 4 cross-checks across {7, 8, 12, 16, 20, 28, 32, 40}
    m1_by_N = {r["N"]: r for r in m1_records}
    m2_opp_by_N = {r["N"]: r for r in m2_opp_records}
    m3_by_N = {r["N"]: r for r in m3_records}
    m3_asym_by_N = {r["N"]: r for r in m3_asym_records}

    # Build canonical 8-size summary table across N in {7, 8, 12, 16, 20, 28, 32, 40}
    # (tracking m=1 ker=4 through its continuation regime N=7..32 and opposite pinched ker=8 at N=40,
    #  plus full m=1, 2, 3 comparison including asymmetric 3-sheet competitors!)
    canonical_8_Ns = [7, 8, 12, 16, 20, 28, 32, 40]
    canonical_trajectory = []
    for N_k in canonical_8_Ns:
        primary = m1_by_N[N_k] if N_k <= 32 else m2_opp_by_N[N_k]
        entry = {
            "N": N_k,
            "primary_branch": primary["branch_type"],
            "primary_ker_DK": primary["ker_DK"],
            "X_max_O2": primary["X_max"],
            "X_max_S2": primary["S2_same_N_X_max"],
            "rel_excess_Xmax_over_S2": primary["rel_excess_Xmax_over_S2"],
            "mu_Y_O2": primary["mu_Y"],
            "mu_Y_S2": primary["S2_same_N_mu_Y"],
            "rel_diff_mu_Y_vs_S2": primary["rel_diff_mu_Y_vs_S2"],
            "Xi_breath_O2": primary["Xi_breath"],
            "Xi_breath_S2": primary["S2_same_N_Xi_breath"],
            "abs_diff_Xi_O2_minus_S2": abs(primary["diff_Xi_O2_minus_S2_same_N"]),
            "signed_diff_Xi_O2_minus_S2": primary["diff_Xi_O2_minus_S2_same_N"],
        }
        if N_k in m2_par_by_N:
            entry["Xi_breath_m2_parallel_equal_split"] = m2_par_by_N[N_k]["Xi_breath"]
            if N_k in m1_by_N:
                entry["S_pure_m2_parallel_minus_m1"] = m2_par_by_N[N_k]["S_pure_bare"] - m1_by_N[N_k]["S_pure_bare"]
                _check(entry["S_pure_m2_parallel_minus_m1"] < 0.0, f"Expected parallel m=2 < m=1 energy for N={N_k} >= 12")
        if N_k in m2_opp_by_N:
            entry["Xi_breath_m2_opposite"] = m2_opp_by_N[N_k]["Xi_breath"]
        if N_k in m3_by_N:
            entry["Xi_breath_m3_parallel_near_equal"] = m3_by_N[N_k]["Xi_breath"]
        if N_k in m3_asym_by_N:
            entry["Xi_breath_m3_parallel_asymmetric_lower_action"] = m3_asym_by_N[N_k]["Xi_breath"]
            entry["S_pure_m3_asymmetric_minus_m2_parallel"] = m3_asym_by_N[N_k]["S_pure_minus_equal_split_m2_parallel"]
        canonical_trajectory.append(entry)
        print(
            f"  N={N_k:2d} ({primary['ker_DK']:2d}): X_O2={primary['X_max']:.5f} (+{primary['rel_excess_Xmax_over_S2']*100:.2f}% vs S^2), "
            f"mu_Y={primary['mu_Y']:.5f} (rel={primary['rel_diff_mu_Y_vs_S2']*100:.3f}%), "
            f"Xi_O2={primary['Xi_breath']:.6f} vs Xi_S2={primary['S2_same_N_Xi_breath']:.6f} "
            f"(dXi={primary['diff_Xi_O2_minus_S2_same_N']:+.6f})"
        )

    # Branchwise monotonicity predicates (computed dynamically, distinguishing named decreasing
    # trajectories from non-monotone equal-split parallel m=2 and increasing near-equal m=3):
    diffs_from_N8 = [r["abs_diff_Xi_O2_minus_S2"] for r in canonical_trajectory if r["N"] >= 8]
    canonical_monotone_N8_to_N40 = bool(
        all(diffs_from_N8[i_d] > diffs_from_N8[i_d + 1] for i_d in range(len(diffs_from_N8) - 1))
    )
    opp_diffs = [abs(r["diff_Xi_O2_minus_S2_same_N"]) for r in m2_opp_records]
    opp_m2_monotone_N12_to_N40 = bool(
        all(opp_diffs[i_d] > opp_diffs[i_d + 1] for i_d in range(len(opp_diffs) - 1))
    )
    par_m2_diffs = [abs(r["diff_Xi_O2_minus_S2_same_N"]) for r in m2_par_records]
    par_m2_consec = [par_m2_diffs[i_d + 1] - par_m2_diffs[i_d] for i_d in range(len(par_m2_diffs) - 1)]
    par_m2_nonmonotone_N12_to_N40 = bool(
        any(d_step > 0.0 for d_step in par_m2_consec) and any(d_step < 0.0 for d_step in par_m2_consec)
    )
    par_m3_eq_diffs = [abs(r["diff_Xi_O2_minus_S2_same_N"]) for r in m3_records]
    par_m3_eq_increasing_N24_to_N40 = bool(
        all(par_m3_eq_diffs[i_d] < par_m3_eq_diffs[i_d + 1] for i_d in range(len(par_m3_eq_diffs) - 1))
    )
    _check(canonical_monotone_N8_to_N40, "Canonical trajectory |Xi(O2) - Xi(S2)| not strictly decreasing for N >= 8")
    _check(opp_m2_monotone_N12_to_N40, "Opposite ker=8 |Xi - Xi_S2| not strictly decreasing across N = 12..40")
    _check(par_m2_nonmonotone_N12_to_N40 and par_m3_eq_increasing_N24_to_N40, "Parallel branchwise discrepancy behavior check failed")

    # Verify ker=4 vs pinched opposite ker=8 agreement at N = 32 (~4.81e-6 < 1e-5)
    diff_ker4_vs_ker8_opp_N32 = abs(m1_by_N[32]["Xi_breath"] - m2_opp_by_N[32]["Xi_breath"])
    _check(diff_ker4_vs_ker8_opp_N32 < 1e-5, f"N=32 ker=4 vs pinched ker=8 diff too large: {diff_ker4_vs_ker8_opp_N32}")

    # Verify multi-sheet m = 1, 2, 3 consistency (including asymmetric m = 3) across N = 24, 32, 40
    multisheet_spreads = {}
    for N_ms in (24, 32, 40):
        vals_ms = [
            m2_opp_by_N[N_ms]["Xi_breath"],
            m2_par_by_N[N_ms]["Xi_breath"],
            m3_by_N[N_ms]["Xi_breath"],
            m3_asym_by_N[N_ms]["Xi_breath"],
        ]
        if N_ms in m1_by_N:
            vals_ms.insert(0, m1_by_N[N_ms]["Xi_breath"])
        spread_ms = max(vals_ms) - min(vals_ms)
        _check(spread_ms < 2.6e-3, f"Multi-sheet Xi_breath spread too large at N={N_ms}: {spread_ms}")
        multisheet_spreads[f"N={N_ms}"] = {
            "Xi_m1_ker4": m1_by_N[N_ms]["Xi_breath"] if N_ms in m1_by_N else None,
            "Xi_m2_opp_ker8": m2_opp_by_N[N_ms]["Xi_breath"],
            "Xi_m2_par_equal_split_ker8": m2_par_by_N[N_ms]["Xi_breath"],
            "Xi_m3_par_near_equal_ker12": m3_by_N[N_ms]["Xi_breath"],
            "Xi_m3_par_asymmetric_lower_action_ker12": m3_asym_by_N[N_ms]["Xi_breath"],
            "max_spread_across_branches": spread_ms,
        }
    multisheet_spread_monotone_shrinking = bool(
        multisheet_spreads["N=24"]["max_spread_across_branches"]
        > multisheet_spreads["N=32"]["max_spread_across_branches"]
        > multisheet_spreads["N=40"]["max_spread_across_branches"]
    )
    _check(
        multisheet_spread_monotone_shrinking,
        "Multi-sheet Xi_breath spread did not shrink monotonically across N=24, 32, 40",
    )

    # Verify centroid mu_Y sum-rule locking bounds across all 29 stationary configurations:
    #   - Across N in {7..28} (Paper XXIV range, all tested m in {1, 2, 3} branches): <= 0.882% (outward-rounded 8.82e-03 < 0.89%)
    #   - Across all N in {7..40} and all tested m in {1, 2, 3} branches (incl. asymmetric m=3): <= 0.971% (outward-rounded 9.71e-03 < 0.98%)
    all_o2_records = m1_records + m2_opp_records + m2_par_records + m3_records + m3_asym_records
    max_rel_mu_N7_to_28 = max(r["rel_diff_mu_Y_vs_S2"] for r in all_o2_records if r["N"] <= 28)
    max_rel_mu_m3_near_equal = max(r["rel_diff_mu_Y_vs_S2"] for r in m3_records)
    max_rel_mu_m3_all = max(r["rel_diff_mu_Y_vs_S2"] for r in (m3_records + m3_asym_records))
    max_rel_mu_all_N7_to_40 = max(r["rel_diff_mu_Y_vs_S2"] for r in all_o2_records)
    rel_X_excess_m1_N32 = m1_by_N[32]["rel_excess_Xmax_over_S2"]
    rel_X_excess_m2_N40 = m2_opp_by_N[40]["rel_excess_Xmax_over_S2"]
    _check(max_rel_mu_N7_to_28 <= 0.00882, f"mu_Y lock > 0.882% for N <= 28: {max_rel_mu_N7_to_28}")
    _check(max_rel_mu_m3_near_equal <= 0.00865, f"mu_Y lock > 0.865% on near-equal m=3 stacks: {max_rel_mu_m3_near_equal}")
    _check(max_rel_mu_m3_all <= 0.00905, f"mu_Y lock > 0.905% on all m=3 stacks: {max_rel_mu_m3_all}")
    _check(max_rel_mu_all_N7_to_40 <= 0.00971, f"mu_Y lock > 0.971% across N <= 40: {max_rel_mu_all_N7_to_40}")
    _check(
        rel_X_excess_m1_N32 > 0.045 and rel_X_excess_m2_N40 > 0.045,
        f"Expected > 4.5% X_max excess at N=32..40 compensated to < 1% in mu_Y: {rel_X_excess_m1_N32}, {rel_X_excess_m2_N40}",
    )

    # -------------------------------------------------------------------------
    # Summary Verification Gates (Computed Dynamically -- Never Hardcoded!)
    # -------------------------------------------------------------------------
    summary_gates = {
        "thm41_s2_4N2_and_grouped_multiplicities_exact": bool(
            len(s2_4n2_crosschecks) == 4
            and all(r["total_multiplicity"] == 4 * (r["N"] ** 2) and r["max_D2_spectrum_diff_vs_grouped"] < 1e-13 for r in s2_4n2_crosschecks)
            and s2_4_fd_xi_diff < 1e-11
        ),
        "thm41_closed_form_integrals_and_euler_maclaurin_50dps": bool(
            integral_checks["max_closed_form_integral_err_50dps"] < 1e-42
            and integral_checks["max_em_k1_closed_form_err_50dps"] < 1e-42
            and len(s2_large_n_records) == 4
            and s2_large_n_all_fields_guarded
            and s2_large_n_records[0]["abs_err_EM_K4_Xi"] < 1e-20
            and s2_large_n_records[2]["abs_err_EM_K4_Xi"] < 1e-39
            and s2_large_n_records[3]["abs_err_EM_K4_Xi"] < 1e-14
        ),
        "thm41_lambertw_large_N_limit_Xi_to_1_and_fixed_d2_exit": bool(
            len(s2_ultra_records) == 4
            and s2_ultra_all_fields_guarded
            and s2_cubic_reg_checks[-1]["X3_times_abs_err_full_cubic"] < 4e-7
            and s2_cubic_reg_checks[-1]["X3_times_abs_err_without_dy2_sq_term"] > 1e-2
            and abs(s2_ultra_records[-1]["one_minus_Xi_breath_times_Xmax"] - 1.0) < 5e-4
            and abs(s2_ultra_records[-1]["one_minus_Xi_CS_times_Xmax2"] - 1.0) < 5e-4
            and s2_strict_monotone_N2_to_500
            and s2_benchmark_integers_N2_to_500 == list(range(4, 241))
            and s2_positive_bare_integers_N2_to_500 == list(range(2, 364))
            and s2_uv_plus_d2_all_positive_N2_to_500
            and abs(s2_n3["Xi_CS"] - 0.707581030956) < 1e-9
            and abs(s2_n4["Xi_CS"] - 0.758135924782) < 1e-9
            and abs(s2_n100["Xi_CS"] - 0.913395484212) < 1e-9
            and abs(s2_n240["Xi_CS"] - 0.932766584711) < 1e-9
            and abs(s2_n241["Xi_CS"] - 0.932847912202) < 1e-9
            and all(0.0 < d["Xi_breath"] < d["Xi_CS"] < 1.0 for d in (s2_n3, s2_n4, s2_n100, s2_n240, s2_n241, s2_n321))
        ),
        "thm42_probability_master_identity_and_universal_edge_law": bool(
            len(edge_verifications) == 8
            and len(fixed_dF_sensitivity_checks) == 2
            and len(torus_edge_verifications) == 4
            and indep_anchor_checks["max_abs_err_all_10_anchors"] < 1e-13
            and all(r["abs_err_Xi_breath_at_X3000"] < 1e-12 and r["abs_err_Xi_CS_at_X3000"] < 1e-12 for r in edge_verifications)
            and all(r["abs_err_full_cubic_dF"] < 5e-13 and r["sensitivity_ratio_omitted_over_full"] > 200.0 for r in fixed_dF_sensitivity_checks)
            and all(r["abs_err_Xi_breath_at_X4000"] < 1e-12 for r in torus_edge_verifications)
            and t2_frullani_action_err < 1e-13
        ),
        "thm42_species_lock_8_families_and_uv_action_positivity": bool(
            len(family_curves_td0) == 8
            and jstat_strictly_increasing_all_8
            and all_16_windows_endpoints_verified
            and jensen_domain_all_baseline
            and len(uv_action_positivity_records) == 8
            and all(r["min_s_uv_norm_across_grid"] > 0.0 and r["min_s_uv_plus_d2_across_grid"] > 0.0 for r in uv_action_positivity_records)
            and unshifted_large_td2_counterexample["s_uv_unshifted_LambdaUV2_over_cF_N2"] < 0.0
            and unshifted_large_td2_counterexample["s_uv_shifted_LambdaUV2_plus_d2_over_cF_N2"] > 0.0
            and abs(cl12_ratio_check["measured_S_tot_k6_over_k2_ratio"] - 16.0) < 1e-12
            and 321.0 < max_N_hi_all_8 < 321.5
            and 4.44 < max_X_hi_all_8 < 4.46
        ),
        "thm43_decaying_kernel_d4_pole_no_go_and_shifted_f1_cure": bool(
            all_7_decaying_dims_verified
            and decaying_by_d[4]["bare_f_xe_minus_ax"]["Xi_CS_nonstationary"] is None
            and abs(decaying_by_d[4]["shifted_PaperXIX_f1_1_plus_ax_e_minus_ax"]["Xi_CS_linear_D2_stabilized"] - 8.0 / 9.0) < 1e-15
            and abs(decaying_by_d[4]["shifted_PaperXIX_f1_1_plus_ax_e_minus_ax"]["Xi_D4_stabilized_p4"] - 2.0 / 3.0) < 1e-15
            and decaying_analysis["d4_shifted_f1_2D_variational_p4_err_vs_2_over_3"] < 1e-40
        ),
        "prop44_o2_crystal_sum_rule_compensation_and_m123_consistency": bool(
            len(canonical_trajectory) == 8
            and len(m1_records) == 8
            and len(m2_opp_records) == 7
            and len(m2_par_records) == 7
            and len(m3_records) == 3
            and len(m3_asym_records) == 4
            and all(r["S_pure_minus_equal_split_m2_parallel"] < -0.10 for r in m3_asym_records)
            and canonical_monotone_N8_to_N40
            and opp_m2_monotone_N12_to_N40
            and multisheet_spread_monotone_shrinking
            and diff_ker4_vs_ker8_opp_N32 < 1e-5
            and max_rel_mu_N7_to_28 <= 0.00882
            and max_rel_mu_all_N7_to_40 <= 0.00971
        ),
    }
    all_passed = bool(all(summary_gates.values()))
    _check(all_passed, f"Summary verification gate failed: {summary_gates}")
    max_rel_mu_N7_to_28_outward = fmt_up(max_rel_mu_N7_to_28)
    max_rel_mu_all_N7_to_40_outward = fmt_up(max_rel_mu_all_N7_to_40)
    # Account for the 3 final ASCII/LF checks on script source and JSON output below
    final_check_count = int(_N_CHECKS[0]) + 3

    results_payload = {
        "paper": "Paper XXV (Part III, Monograph 5)",
        "section": "Section 4 -- Continuum-Xi Asymptotics, Species-Scale Lock, and Decaying-Kernel d=4 Pole No-Go",
        "script": "verify_continuum_xi_asymptotics_and_species_lock.py",
        "baseline_parameters": {
            "k_spinor_qubits": 2,
            "spinor_dim": 4,
            "alpha": ALPHA_BASE,
            "c_F": CF_BASE,
            "d2": D2_BASE,
            "part_II_benchmark_comparison_interval": [BENCHMARK_XI_LO, BENCHMARK_XI_HI],
        },
        "theorem_4_1_s2_euler_maclaurin_and_large_N_limit": {
            "exact_limit": "lim_{N -> inf} Xi_breath[S^2_N] = 1 (at any fixed alpha > 0, c_F > 0, d2 > 0)",
            "exact_scaling_laws": {
                "grouped_multiplicities": "m_0 = 4, m_n = 8 n (1 <= n <= N - 1), m_N = 4 (N - 1); sum_{n=0}^N m_n = 4 N^2",
                "X_max_of_N": "W_0(alpha c_F N) + [1 - dy2 * ln(W_0 / dy2)] / (W_0 + 1) + O((ln W_0)^2 / W_0^2)",
                "r_star_of_N": "sqrt(X_max(N) / alpha) / N ~ sqrt(ln(alpha c_F N)) / (sqrt(alpha) * N)",
                "Xi_CS_of_X": "1 - 1/X_max^2 + 3/X_max^4 + O(X_max^{-6})",
                "Xi_breath_of_X": (
                    "1 - 1/X_max + dy2*(L_d - 1)/X_max^2 "
                    "+ [1 - 2*dy2*(L_d - 1) + dy2^2*(L_d^2 - L_d + 2)]/X_max^3 + O(L_d^3 / X_max^4), "
                    "L_d = ln(X_max / dy2)"
                ),
            },
            "foundational_4N2_and_integral_checks": {
                "full_4N2_operator_checks_N3_to_N6": s2_4n2_crosschecks,
                "S2_4_full_4N2_4pt_FD_radial_Xi_abs_diff": s2_4_fd_xi_diff,
                **integral_checks,
                "fixed_regulator_cubic_asymptotic_80dps_checks": s2_cubic_reg_checks,
            },
            "fixed_bare_d2_benchmark_and_action_sign_thresholds_S2_N": {
                "full_integer_sweep_range_verified": [2, 500],
                "strict_monotone_Xi_breath_N2_to_500": s2_strict_monotone_N2_to_500,
                "exact_benchmark_integer_interval": [4, 240],
                "exact_benchmark_integer_count": len(s2_benchmark_integers_N2_to_500),
                "interior_anchor_N100": {"N": 100, "X_max": s2_n100["X_max"], "Xi_breath": s2_n100["Xi_breath"], "Xi_CS": s2_n100["Xi_CS"]},
                "entry_below_0p349_N3": {"N": 3, "X_max": s2_n3["X_max"], "Xi_breath": s2_n3["Xi_breath"], "Xi_CS": s2_n3["Xi_CS"]},
                "entry_inside_0p349_N4": {"N": 4, "X_max": s2_n4["X_max"], "Xi_breath": s2_n4["Xi_breath"], "Xi_CS": s2_n4["Xi_CS"]},
                "last_inside_0p72_N240": {"N": 240, "X_max": s2_n240["X_max"], "Xi_breath": s2_n240["Xi_breath"], "Xi_CS": s2_n240["Xi_CS"]},
                "first_above_0p72_N241": {"N": 241, "X_max": s2_n241["X_max"], "Xi_breath": s2_n241["Xi_breath"], "Xi_CS": s2_n241["Xi_CS"]},
                "reference_N321_at_8family_MP_ceiling": {"N": 321, "X_max": s2_n321["X_max"], "Xi_breath": s2_n321["Xi_breath"], "Xi_CS": s2_n321["Xi_CS"]},
                "last_positive_bare_action_N363": {
                    "N": 363,
                    "X_max": s2_n363["X_max"],
                    "S_pure_bare": s2_n363["S_pure_bare"],
                    "S_pure_uv_normalized": s2_n363["S_pure_uv_normalized"],
                    "S_pure_uv_plus_d2_normalized": s2_n363["S_pure_uv_plus_d2_normalized"],
                },
                "first_negative_bare_action_N364": {
                    "N": 364,
                    "X_max": s2_n364["X_max"],
                    "S_pure_bare": s2_n364["S_pure_bare"],
                    "S_pure_uv_normalized": s2_n364["S_pure_uv_normalized"],
                    "S_pure_uv_plus_d2_normalized": s2_n364["S_pure_uv_plus_d2_normalized"],
                },
            },
            "exact_discrete_vs_euler_maclaurin_N1e3_to_1e6": s2_large_n_records,
            "ultra_large_N_trajectory_1e9_to_1e50": s2_ultra_records,
        },
        "theorem_4_2_probability_master_identity_and_species_lock": {
            "exact_probability_master_identity": (
                "Xi_breath = (E_w[Y])^2 / (E_w[Y^2] + R_F * E_w[Y(1+Y)/(2+Y)]), "
                "w(y) proportional to rho_tilde(y/X_*)*(2+y)*e^y, R_F = E[Y^2/(Y+dy2)^2] / E[Y/(Y+dy2)]"
            ),
            "species_lock_equivalence_theorem": (
                "For a fixed normalized continuum density rho_tilde with vanishing dimensionless regulator "
                "td2 = d2 / Lambda_UV^2 -> 0^+, J_stat : (0, inf) -> (0, inf) is a strictly increasing "
                "homeomorphism: lambda_F(N) -> lambda_0 in (0, inf) <=> X_*(N) -> X_0 in (0, inf) with "
                "lambda_0 = J_stat(X_0); equivalently, 0 < liminf lambda_F <= limsup lambda_F < inf <=> "
                "0 < liminf X_* <= limsup X_* < inf."
            ),
            "universal_edge_asymptotic_theorem": {
                "Xi_CS": "1 - gamma / X^2 - 2 * gamma * (gamma + a_1 - 1) / X^3 + O(X^{-4})",
                "Xi_breath": (
                    "1 - 1/X - 2*(gamma - 1)/X^2 - [3*gamma^2 + 3*(a_1 - 3)*gamma + 5]/X^3 "
                    "+ d_F/X + [(gamma - 3)*d_F + d_F^2]/X^2 "
                    "+ [(gamma^2 + (a_1 - 9)*gamma + 9)*d_F + (2*gamma - 5)*d_F^2 + d_F^3]/X^3 + O(X^{-4}), d_F = 1 - R_F"
                ),
                "beta_family_X3000_verifications": edge_verifications,
                "fixed_dF_cubic_sensitivity_checks_X3000": fixed_dF_sensitivity_checks,
                "torus_van_hove_X4000_verifications": torus_edge_verifications,
                "T2_3term_frullani_action_err_vs_50dps": t2_frullani_action_err,
                "round_Sd_discrete_camporesi_higuchi_convergence": round_sd_convergence,
            },
            "unit_species_lock_X1_closed_form_anchors_td2_0": unit_species_lock_anchors_dict,
            "family_curves_td2_0": family_curves_td0,
            "double_scaling_windows_0p349_0p72": {
                "global_8family_envelope": {
                    "min_X_lo": min_X_lo_all_8,
                    "max_X_hi": max_X_hi_all_8,
                    "min_implied_N_lo_at_alpha1_cF0p25": min_N_lo_all_8,
                    "max_implied_N_hi_at_alpha1_cF0p25": max_N_hi_all_8,
                },
                "per_family_windows": double_scaling_windows,
            },
            "continuum_regularized_action_positivity_and_pillar2_link": {
                "variational_note": (
                    "Lambda_ref^2 > 0 is a fixed field-independent Pfaffian Grassmann measure reference scale "
                    "(S^{(Lambda_ref)} = S^{bare} + c_F N^2 ln Lambda_ref^2), leaving all matrix gradients nabla_h S, "
                    "Hessians H_{4N^2}, stationary crystals h_*, and susceptibilities Xi_geom identically invariant. "
                    "With the shifted UV reference Lambda_ref^2 = Lambda_UV^2 + d2, -ln((D^2 + d2)/(Lambda_UV^2 + d2)) >= 0 "
                    "holds pointwise on [0, Lambda_UV^2], so S^{(Lambda_UV + d2)} / (c_F N^2) > 0 is unconditionally strictly "
                    "positive for all (X_* > 0, td2 >= 0) and all N, preserving Section 2 Pillar 2 total-action scaling "
                    "S_tot^{(k)} = 2^k S_norm^{(k)} (16x at k=6 vs k=2). By contrast, unshifted Lambda_ref^2 = Lambda_UV^2 is "
                    "strictly positive on the small-regulator Jensen domain E[u] + td2 <= 1 (satisfied across all baseline "
                    "d2 in {0, 0.005} tests) while admitting a negative stationary counterexample at large td2 = 1."
                ),
                "baseline_jensen_domain_E_u_plus_td2_le_1_all_satisfied": jensen_domain_all_baseline,
                "unshifted_large_td2_counterexample_S2_inf": unshifted_large_td2_counterexample,
                "non_vacuous_Cl12_k6_vs_Cl4_k2_operator_check_S2_3": cl12_ratio_check,
                "per_family_positivity_checks": uv_action_positivity_records,
            },
        },
        "fixed_lambda_benchmarks": benchmarks,
        "theorem_4_3_decaying_kernel_gamma_duality_and_d4_pole_no_go": decaying_analysis,
        "proposition_4_4_o2_crystal_sum_rule_compensation": {
            "foundational_o2_engine_checks": {
                "N7_generic_analytic_grad_vs_4pt_FD_max_err": err_o2_grad_fd,
                "N7_generic_loewner_hessian_eval_vs_4pt_FD_max_err": err_o2_hess_fd,
                "N7_generic_o2_blocks_vs_full_4N2_spectrum_max_err": err_o2_4n2_spec,
                "N7_generic_o2_blocks_vs_full_4N2_action_abs_err": err_o2_4n2_S,
            },
            "branch_scope_note": (
                "All m in {1, 2, 3} O(2) branches below are stationary critical points within the conserved-charge "
                "O(2) sector (||grad||_inf < 1e-10). Asymmetric 3-sheet partitions [n_out, n_mid, n_out] attain strictly "
                "lower O(2) action than equal-split parallel m = 2 at N in {24, 28, 32, 40}; full-4N^2 transverse "
                "stability and multi-sheet vacuum selection across partitions are analyzed in Script 2."
            ),
            "headline_sum_rule_metrics": {
                "diff_Xi_N7_m1_ker4": m1_by_N[7]["diff_Xi_O2_minus_S2_same_N"],
                "diff_Xi_N8_m1_ker4_peak": m1_by_N[8]["diff_Xi_O2_minus_S2_same_N"],
                "diff_Xi_N40_m2_opposite_ker8": m2_opp_by_N[40]["diff_Xi_O2_minus_S2_same_N"],
                "diff_Xi_N40_m2_parallel_equal_split_ker8": m2_par_by_N[40]["diff_Xi_O2_minus_S2_same_N"],
                "diff_Xi_N40_m3_parallel_near_equal_ker12": m3_by_N[40]["diff_Xi_O2_minus_S2_same_N"],
                "diff_Xi_N40_m3_parallel_asymmetric_ker12": m3_asym_by_N[40]["diff_Xi_O2_minus_S2_same_N"],
                "canonical_trajectory_strictly_monotone_decreasing_N8_to_N40": canonical_monotone_N8_to_N40,
                "opposite_m2_ker8_strictly_monotone_decreasing_N12_to_N40": opp_m2_monotone_N12_to_N40,
                "parallel_m2_equal_split_nonmonotone_N12_to_N40": par_m2_nonmonotone_N12_to_N40,
                "parallel_m3_near_equal_increasing_N24_to_N40": par_m3_eq_increasing_N24_to_N40,
                "abs_diff_ker4_vs_pinched_ker8_opposite_at_N32": diff_ker4_vs_ker8_opp_N32,
                "max_rel_diff_mu_Y_vs_S2_N7_to_N28": max_rel_mu_N7_to_28,
                "max_rel_diff_mu_Y_vs_S2_N7_to_N28_outward": max_rel_mu_N7_to_28_outward,
                "max_rel_diff_mu_Y_vs_S2_m3_near_equal_N24_to_N40": max_rel_mu_m3_near_equal,
                "max_rel_diff_mu_Y_vs_S2_m3_all_partitions_N24_to_N40": max_rel_mu_m3_all,
                "max_rel_diff_mu_Y_vs_S2_all_branches_N7_to_N40": max_rel_mu_all_N7_to_40,
                "max_rel_diff_mu_Y_vs_S2_all_branches_N7_to_N40_outward": max_rel_mu_all_N7_to_40_outward,
                "multisheet_m1_m2_m3_consistency_N24_N32_N40": multisheet_spreads,
            },
            "canonical_8size_trajectory_N7_to_N40": canonical_trajectory,
            "m1_z2_even_ker4_branch_N7_to_N32": m1_records,
            "m2_opposite_chirality_pinched_ker8_branch_N12_to_N40": m2_opp_records,
            "m2_parallel_chirality_equal_split_ker8_branch_N12_to_N40": m2_par_records,
            "m3_parallel_chirality_near_equal_3sheet_ker12_branch_N24_to_N40": m3_records,
            "m3_parallel_chirality_asymmetric_3sheet_ker12_competitors_N24_to_N40": m3_asym_records,
        },
        "verification_summary": {
            "summary_gates": summary_gates,
            "all_checks_passed": all_passed,
            "total_runtime_checks_executed": final_check_count,
        },
        "all_checks_passed": all_passed,
    }

    script_bytes = Path(__file__).resolve().read_bytes()
    _check(all(b < 128 for b in script_bytes) and b"\r" not in script_bytes, "Script source must be pure 7-bit ASCII LF-only")

    json_text = json.dumps(results_payload, indent=2, ensure_ascii=True) + "\n"
    _check(all(ord(ch) < 128 for ch in json_text), "Non-ASCII character detected in JSON output")
    _check("\r" not in json_text, "CR character detected in JSON text")
    if _N_CHECKS[0] != final_check_count:
        raise RuntimeError(f"Runtime check count mismatch: recorded {final_check_count} vs actual {_N_CHECKS[0]}")

    out_path = args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="ascii", newline="\n") as fp:
        fp.write(json_text)

    wall_s = time.perf_counter() - t_wall_start
    print("\n" + "=" * 82)
    print(f"ALL {_N_CHECKS[0]} VERIFICATION CHECKS PASSED")
    print(f"Deterministic JSON written to: {out_path}")
    print(f"Wall-clock runtime (stdout only, excluded from JSON): {wall_s:.2f}s")
    print("=" * 82)


if __name__ == "__main__":
    main()
