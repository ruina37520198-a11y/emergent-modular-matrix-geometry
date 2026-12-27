#!/usr/bin/env python3
"""
Paper XXV (Part III, Monograph 5) -- Ancillary Verification Script 1:
Positivity-Conditioned Action Ranking in Cl_{2k} (k = 1..6, d = 2..12):
Monomial Chiral Spinor Reduction, Exact 4N^2-Reduced Transverse-Opening
Daleckii-Krein Theorem, Direct Unconstrained Cl_12 Optimization & Higher-D
Seeded Collapse, and Exact Positive-Action Domain Theorem.

Conventions (consistent with Papers XXI-XXIV):
  - Modular k-qubit spinor register C^{2^k} (k = 1..6) with Jordan-Wigner
    Clifford generators gamma^1..gamma^{2k}, chirality gamma_{2k+1} = sigma_z^{x k},
    and Hermitian axial generators Gamma^mu = i gamma^mu gamma_{2k+1} obeying
    {Gamma^mu, Gamma^nu} = 2 delta^{mu nu} I_{2^k} and {Gamma^mu, gamma_{2k+1}} = 0.
  - Adjoint Kostant-Dirac operator on C^{2^k} (x) M_N(C):
      D_K(h) = sum_{mu=1}^{2k} Gamma^mu (x) ad(h_mu),
      ad(h_mu)(X) = [h_mu, X] = (h_mu (x) I_N - I_N (x) h_mu^T) vec(X).
  - Spinor-normalized vs full unnormalized spectral action (baseline alpha = 1.0,
    c_F = 0.25, delta^2 = 0.005, dimensionless reference scale Lambda_ref^2):
      S_norm^{(k)}(D_K; Lambda_ref^2)
        = (1 / 2^k) [ (1 / N) Tr(D_K^2 exp(alpha D_K^2))
                      - c_F ln det((D_K^2 + delta^2 I) / Lambda_ref^2) ],
      S_tot^{(k)}(D_K; Lambda_ref^2) = 2^k S_norm^{(k)}(D_K; Lambda_ref^2).
    At k = 2 (2^k = 4) and bare unit scale Lambda_ref^2 = 1, S_norm^{(2)}
    equals Paper XXI-XXIV's S_pure[D_K] identically.

Verified Claims (Section 2):
  1. Exact Cl_{2k} Algebra, Monomial Chiral Blocks & Embedding Invariance (k = 1..6):
     - {Gamma^mu, Gamma^nu} = 2 delta^{mu nu}, {Gamma^mu, gamma_{2k+1}} = 0,
       monomial unitary chiral blocks B_mu in U(2^{k-1}), exact equivalence
       between full 2^k N^2 x 2^k N^2 D_K^2 and 2^{k-1} N^2 x 2^{k-1} N^2
       monomial chiral block B^+ B across ALL k = 1..6, and exact 2^{k-m}
       operator & spectral multiplicity invariance
         (D_K^{(k)}(h^{(2m)}, 0))^2 = (D_K^{(m)}(h^{(2m)}))^2 (x) I_{2^{k-m}}
       across all 15 pairs 1 <= m < k <= 6 (< 1e-13).
  2. Exact 4N^2-Reduced Transverse-Opening Daleckii-Krein Theorem (H_perp = H_I + H_II):
     - Non-vanishing curvature cross-term
         {D_0, V_nu} = sum_{mu=1}^4 (Gamma^mu Gamma^nu) (x) ad([h_mu, eta_nu]) != 0
       with exact Frobenius-norm identity
         ||{D_0, V_nu}||_F^2 = 2^k sum_{mu=1}^4 ||ad([h_mu, eta_nu])||_F^2
                             = 2^{k+1} N sum_{mu=1}^4 ||[h_mu, eta_nu]||_F^2.
     - Exact match (<= 2e-13 abs, < 2e-14 rel) between full Cl_{12} Daleckii-Krein
       Term I / Term II quadratic forms and 4N^2-reduced matrices H_I and H_II >= 0;
       exact SO(2k) Grassmannian Ward identity H_perp(I_N) = 0 and
       H_perp(h_mu) = grad_{h_mu} S_norm^{(2)}; vanishing occupied-transverse (H_{mu,nu})
       and cross-transverse (H_{nu,nu'}) blocks plus exact O(2k-4) action and gradient
       equivariance across nu = 5..12 in Cl_{12}; and central-FD agreement
       ||H_perp - H_FD||_F < 1e-7 on axes 8 and 12 in Cl_{12}.
     - Verification that H_I alone has negative modes even at N = 3, 4 (small-N
       transverse stability relies strictly on the convex curvature barrier H_II > 0),
       Ward/center Goldstone lower bound dim ker H_perp >= 1 + rank(G^{(4)}) with
       numerically verified exact saturation (n_zero = 4 on tested rank-3 S^2_{3..8}
       and the N = 4 4-matrix minimum; n_zero = 5 on tested N = 5..10 rank-4 Phase III
       crystals), and complete inertia tables on S^2_N (N = 3..8) and 4D Phase III
       crystals (N = 4..10) proving S^2_{3,4} are locally stable whereas BOTH tested
       S^2_N (N = 5..8) and tested 4D Phase III crystals (N = 5..10) acquire transverse
       tachyons in S_norm^{(k)} at baseline delta^2 = 0.005.
  3. Direct Unconstrained Cl_{12} Optimization & Higher-D Seeded Collapse:
     - Multi-seed L-BFGS-B across the complete 24-cell grid N in {2,3,4,5} x k in {1..6}
       (reporting best-of-seed certified stationary configurations), direct N = 5
       transverse tachyon condensation in Cl_{12}, N = 4 delta^2 scan, and higher-D
       seeded geometries: N = 3 fuzzy CP^2 (8 matrices), N = 4 fuzzy S^4 (Spin(5),
       ker D_K / 2^k = 6, collapsing spontaneously to 6-matrix S^2_2 x S^2_2 at
       8.221491), N = 5 10-matrix SO(5), N = 6 S^2_3 x S^2_2, N = 8 fuzzy S^6
       (Spin(7), ker D_K / 2^k = 15, dynamically unstable under bounded L-BFGS descent),
       and N = 8 (S^2_2)^3.
  4. Exact Positive-Action Domain Check & Analytic Global k = 2 Sector Certificate:
     - Finite-N positivity S_norm^{(k)} > 0 across all tested (N, k) at baseline
       (alpha = 1, c_F = 0.25, delta^2 = 0.005, Lambda_ref^2 = 1), establishing a
       15.74x-16.00x total-action ratio and > 5.24x per-DOF ratio favoring k = 2
       over k = 6 across best-of-seed stationary points, complemented by an analytic
       optimization-free convex spectral lower-bound certificate L_q(N) proving
       at Lambda_ref^2 = 1 across all H in H_N^{2k} at N in {2, 3, 4, 5} that k = 2 uniquely
       minimizes inf_H S_tot^{(k)}(H) / [2k(N^2 - 1)] across ALL k >= 1 and uniquely
       minimizes inf_H S_tot^{(k)}(H) across ALL k >= 2.
     - Exact positivity domain boundary
         S_norm^{(k)}(D_K; Lambda_ref^2) > 0
           <=> Lambda_ref^2 > Lambda_crit^2(D_K) = exp(-S_norm,bare^{(k)}[D_K] / (c_F N^2))
                            < mu_geom(D_K^2 + delta^2) < lambda_max^2(D_K) + delta^2,
       pinpointing the fixed-bare-unit (Lambda_ref^2 = 1) sign turnovers
       (between m = 11, N = 121 and m = 12, N = 144 on 4D S^2_m x S^2_m; between
       m = 4, N = 64 and m = 5, N = 125 on 6D (S^2_m)^3; and between N = 363 and
       N = 364 on 2D S^2_N after S_{F,bare} turns negative at N = 121).
     - Strict distinction between (i) a frozen constant UV reference Lambda_ref^2 = L_0
       held fixed during variation (which adds the field-independent constant
       +c_F N^2 ln L_0, leaving fixed-(k, N) gradients, stationary points, and H_perp
       identically unchanged while guaranteeing S_norm^{(k)}(D_*^{(k)}; L_0) > 0 whenever
       L_0 >= max_k [lambda_max^2(D_*^{(k)}) + delta^2]) and (ii) the post-variational
       configuration-dependent envelope L_UV(D_K) = lambda_max^2(D_K) + delta^2 (which
       certifies pointwise positivity at any evaluated D_K != 0 for all N >= 2 and all
       delta^2 > 0, whereas differentiating L_UV(D_K) dynamically adds +c_F N^2 d ln L_UV
       and alters both radial stationarity and H_perp).
     - Double-scaling unit species-lock convergence: as N -> infinity with
       lambda_F = N alpha_N c_F -> e - 1 (X_* -> 1) and tilde_delta_N^2 -> 0^+ satisfying
       the regulator-rate condition |ln tilde_delta_N^2| = o(N^2) (tested explicitly on
       tilde_delta_N^2 = N^{-2}/X_star up to N = 5000), both shifted and unshifted UV-referenced
       actions satisfy S_norm(S^2_N; L_UV) / (c_F N^2) -> e / (e - 1) = 1.581977 > 1
       (whereas an exponentially small regulator alpha_N * delta_N^2 = exp(-c_exp N^2)
       violating |ln tilde_delta_N^2| = o(N^2) shifts the limit by +c_exp through the
       center zero mode).
"""

import os
import sys

sys.dont_write_bytecode = True

# Pin single-threaded BLAS/OpenMP BEFORE importing numpy or scipy for 100% determinism
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
import json
import math
from pathlib import Path
import time

import numpy as np
import scipy.linalg as la
import scipy.optimize as spo
from scipy.special import lambertw


# =============================================================================
# 0. Strict -O-Safe Verification Helpers, Outward Rounding, & C^2 Overflow Guard
# =============================================================================

_N_CHECKS = [0]
_N_NEG_CONTROLS = [0]


def _check(cond, msg):
    """Always-on verification gate (remains active under python -O)."""
    _N_CHECKS[0] += 1
    if not bool(cond):
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def _expect_verification_failure(fn, label):
    """Verify that a negative-control test actively raises VERIFICATION FAILED under -O."""
    before = _N_CHECKS[0]
    caught = False
    try:
        fn()
    except RuntimeError as exc:
        if "VERIFICATION FAILED:" in str(exc):
            caught = True
        else:
            raise
    _check(_N_CHECKS[0] > before, f"Negative control {label} did not invoke _check")
    _check(caught, f"Negative control {label} failed to reject corrupted input")
    _N_NEG_CONTROLS[0] += 1
    return bool(caught)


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


ALPHA_BASE = 1.0
CF_BASE = 0.25
D2_BASE = 0.005

U_MAX = 200.0
OVERFLOW_GUARD_ACTIVATIONS = 0
MAX_ALPHA_X_OBSERVED = 0.0


def exp_c2_triple(u, count_activation=True):
    """
    C^2-consistent exponential overflow guard above U_MAX = 200.0:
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


def run_foundational_helper_self_tests():
    """Verify -O enforcement, outward rounding, and C^2 overflow-guard continuity."""
    _expect_verification_failure(lambda: _check(False, "synthetic failure probe"), "always_on_check_probe")
    for test_v in (0.0, 0.1, 0.09999999, 1.0e-15, 5.0e-324, 9.999e12):
        s = fmt_up(test_v, sig=3)
        with localcontext() as ctx:
            ctx.prec = 120
            _check(Decimal(s) >= Decimal.from_float(test_v), f"fmt_up unit test failed on {test_v}: {s}")
    _check(fmt_up(0.1, sig=3) == "1.01e-01", f"Expected fmt_up(0.1, 3) == '1.01e-01', got {fmt_up(0.1, 3)}")

    eps = 1e-9
    e0_m, e1_m, e2_m = exp_c2_triple(np.array([U_MAX - eps]), count_activation=False)
    e0_p, e1_p, e2_p = exp_c2_triple(np.array([U_MAX + eps]), count_activation=False)
    scale = float(np.exp(U_MAX))
    _check(abs(float(e0_p[0] - e0_m[0])) / scale < 5e-9, "exp_c2 C^0 continuity check failed")
    _check(abs(float(e1_p[0] - e1_m[0])) / scale < 5e-9, "exp_c2 C^1 continuity check failed")
    _check(abs(float(e2_p[0] - e2_m[0])) / scale < 5e-9, "exp_c2 C^2 continuity check failed")


# =============================================================================
# 1. Exact Jordan-Wigner Cl_{2k} (k = 1..6) & Monomial Chiral Kostant-Dirac Engine
# =============================================================================

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

_CL_CACHE = {}


def kron_list(mats):
    out = np.array([[1.0 + 0.0j]], dtype=np.complex128)
    for m in mats:
        out = np.kron(out, m)
    return out


def validate_cl2k_relations(axials, gamma_chi, k):
    """Explicit -O-safe algebraic validator for Cl_{2k} axial generators and chirality."""
    dim = 1 << k
    Id = np.eye(dim, dtype=np.complex128)
    _check(len(axials) == 2 * k, f"Expected {2 * k} axial generators, got {len(axials)}")
    _check(float(la.norm(gamma_chi - gamma_chi.conj().T)) < 1e-15, f"gamma_{2*k+1} non-Hermitian")
    _check(float(la.norm(gamma_chi @ gamma_chi - Id)) < 1e-15, f"gamma_{2*k+1}^2 != I")
    _check(abs(complex(np.trace(gamma_chi))) < 1e-15, f"Tr(gamma_{2*k+1}) != 0")

    max_cliff_err = 0.0
    max_herm_err = 0.0
    max_anti_chi = 0.0
    for mu in range(2 * k):
        max_herm_err = max(max_herm_err, float(la.norm(axials[mu] - axials[mu].conj().T)))
        max_anti_chi = max(max_anti_chi, float(la.norm(axials[mu] @ gamma_chi + gamma_chi @ axials[mu])))
        for nu in range(mu, 2 * k):
            anti = axials[mu] @ axials[nu] + axials[nu] @ axials[mu]
            target = (2.0 if mu == nu else 0.0) * Id
            max_cliff_err = max(max_cliff_err, float(la.norm(anti - target)))
    _check(
        max_cliff_err < 1e-14 and max_herm_err < 1e-15 and max_anti_chi < 1e-15,
        f"Cl_{2*k} check failed: cliff={max_cliff_err}, herm={max_herm_err}, chi={max_anti_chi}",
    )
    return max_cliff_err, max_herm_err, max_anti_chi


def build_cl2k(k):
    """
    Exact Jordan-Wigner Cl_{2k} on C^{2^k}, plus exact monomial unitary tables
    (pi_col, mono_val) for every 2^{k-1} x 2^{k-1} chirality block B_mu = Gamma^mu_{+-}.
    """
    k = int(k)
    if k in _CL_CACHE:
        return _CL_CACHE[k]
    gammas = []
    for j in range(k):
        gammas.append(kron_list([SZ] * j + [SX] + [I2] * (k - 1 - j)))
        gammas.append(kron_list([SZ] * j + [SY] + [I2] * (k - 1 - j)))
    gamma_chi = kron_list([SZ] * k)
    axials = [1.0j * g @ gamma_chi for g in gammas]

    max_cliff_err, max_herm_err, max_anti_chi = validate_cl2k_relations(axials, gamma_chi, k)

    diag_chi = np.diag(gamma_chi).real
    pos_idx = np.where(diag_chi > 0.5)[0]
    neg_idx = np.where(diag_chi < -0.5)[0]
    cs = 1 << (k - 1)
    _check(len(pos_idx) == cs and len(neg_idx) == cs, f"Chirality split mismatch at k={k}")
    blocks = np.array([G[np.ix_(pos_idx, neg_idx)] for G in axials], dtype=np.complex128)
    eye_cs = np.eye(cs, dtype=np.complex128)

    pi_col = np.empty((2 * k, cs), dtype=np.int64)
    mono_val = np.empty((2 * k, cs), dtype=np.complex128)
    max_unitary_err = 0.0
    for m in range(2 * k):
        G = axials[m]
        _check(float(np.max(np.abs(G[np.ix_(pos_idx, pos_idx)]))) == 0.0, f"Gamma++ != 0 at k={k}, m={m}")
        _check(float(np.max(np.abs(G[np.ix_(neg_idx, neg_idx)]))) == 0.0, f"Gamma-- != 0 at k={k}, m={m}")
        _check(
            float(la.norm(G[np.ix_(neg_idx, pos_idx)] - blocks[m].conj().T)) == 0.0,
            f"Gamma-+ != (Gamma+-)^+ at k={k}, m={m}",
        )
        B_m = blocks[m]
        max_unitary_err = max(max_unitary_err, float(la.norm(B_m.conj().T @ B_m - eye_cs)))
        for s in range(cs):
            nz = np.where(np.abs(B_m[s]) > 0.5)[0]
            _check(len(nz) == 1, f"Chirality block not monomial at k={k}, m={m}, s={s}")
            pi_col[m, s] = int(nz[0])
            mono_val[m, s] = B_m[s, nz[0]]
            _check(abs(abs(mono_val[m, s]) - 1.0) < 1e-15, f"Non-unimodular monomial entry at k={k}, m={m}")
            row_rec = np.zeros(cs, dtype=np.complex128)
            row_rec[nz[0]] = mono_val[m, s]
            _check(float(la.norm(B_m[s] - row_rec)) == 0.0, f"Monomial row mismatch at k={k}, m={m}, s={s}")
        # Verify pi_col[m] is a bijection on {0, ..., cs - 1}
        _check(
            np.array_equal(np.sort(pi_col[m]), np.arange(cs, dtype=np.int64)),
            f"Monomial column map not a permutation at k={k}, m={m}",
        )
    _check(max_unitary_err < 1e-15, f"Chiral block unitarity error {max_unitary_err} at k={k}")

    res = {
        "k": k,
        "d": 2 * k,
        "spin_dim": 1 << k,
        "chiral_dim": cs,
        "gammas": gammas,
        "gamma_chi": gamma_chi,
        "axials": axials,
        "pos_idx": pos_idx,
        "neg_idx": neg_idx,
        "blocks": blocks,
        "pi_col": pi_col,
        "mono_val": mono_val,
        "max_cliff_err": max_cliff_err,
        "max_herm_err": max_herm_err,
        "max_anti_chi": max_anti_chi,
        "max_unitary_err": max_unitary_err,
    }
    _CL_CACHE[k] = res
    return res


def trace_center_matrices(H):
    """Remove center components Tr(h_mu)/N * I_N (pure translation gauge of ad(h_mu))."""
    H = np.asarray(H, dtype=np.complex128)
    N = H.shape[1]
    tr = np.einsum("mii->m", H) / float(N)
    return H - tr[:, None, None] * np.eye(N, dtype=np.complex128)[None, :, :]


class SelfModularModel2k:
    """
    Spinor-normalized 2k-matrix Kostant-Dirac spectral action on C^{2^k} (x) M_N(C):
      S_norm^{(k)}(D_K; Lambda_ref^2)
        = (1 / 2^k) * [ (1/N) Tr(D_K^2 exp_c2(alpha D_K^2))
                        - c_F ln det((D_K^2 + d2) / Lambda_ref^2) ].
    Default lambda_ref2 = 1.0 matches Paper XXI-XXIV S_pure identically at k = 2.
    """

    def __init__(self, k, N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, lambda_ref2=1.0):
        self.k = int(k)
        self.d = 2 * self.k
        self.spin_dim = 1 << self.k
        self.chiral_dim = 1 << (self.k - 1)
        self.N = int(N)
        self.alpha = float(alpha)
        self.cF = float(cF)
        self.d2 = float(d2)
        self.lambda_ref2 = float(lambda_ref2)
        _check(self.lambda_ref2 > 0.0, f"lambda_ref2 must be > 0, got {self.lambda_ref2}")
        cl = build_cl2k(self.k)
        self.gamma_chi = cl["gamma_chi"]
        self.axials = cl["axials"]
        self.pos_idx = cl["pos_idx"]
        self.neg_idx = cl["neg_idx"]
        self.BLK = cl["blocks"]
        self.pi_col = cl["pi_col"]
        self.mono_val = cl["mono_val"]
        self.cliff_err = cl["max_cliff_err"]
        self.rows_cs = np.arange(self.chiral_dim, dtype=np.int64)
        self.di = np.arange(self.N)
        self.iu, self.ju = np.triu_indices(self.N, 1)
        self.eye = np.eye(self.N, dtype=np.complex128)
        self.ncoord = self.d * self.N * self.N
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self.sqrt2 = math.sqrt(2.0)

    def unpack(self, x):
        N = self.N
        X = np.asarray(x, dtype=np.float64).reshape(self.d, N * N)
        H = np.zeros((self.d, N, N), dtype=np.complex128)
        H[:, self.di, self.di] = X[:, :N]
        off = (X[:, N::2] + 1.0j * X[:, N + 1 :: 2]) * self.inv_sqrt2
        H[:, self.iu, self.ju] = off
        H[:, self.ju, self.iu] = np.conj(off)
        return H

    def pack(self, H):
        N = self.N
        H = np.asarray(H, dtype=np.complex128)
        out = np.empty((self.d, N * N), dtype=np.float64)
        out[:, :N] = H[:, self.di, self.di].real
        off = H[:, self.iu, self.ju] * self.sqrt2
        out[:, N::2] = off.real
        out[:, N + 1 :: 2] = off.imag
        return out.ravel()

    def build_B(self, H):
        N = self.N
        n2 = N * N
        cs = self.chiral_dim
        I = self.eye
        HT = np.transpose(H, (0, 2, 1))
        K = (
            H[:, :, None, :, None] * I[None, None, :, None, :]
            - I[None, :, None, :, None] * HT[:, None, :, None, :]
        ).reshape(self.d, n2, n2)
        B4 = np.zeros((cs, n2, cs, n2), dtype=np.complex128)
        rows = self.rows_cs
        for m in range(self.d):
            B4[rows, :, self.pi_col[m], :] += self.mono_val[m, :, None, None] * K[m][None, :, :]
        return B4.reshape(cs * n2, cs * n2)

    def build_full_DK(self, H):
        N = self.N
        IN = self.eye
        D = np.zeros((self.spin_dim * N * N, self.spin_dim * N * N), dtype=np.complex128)
        for m in range(self.d):
            Km = np.kron(H[m], IN) - np.kron(IN, H[m].T)
            D += np.kron(self.axials[m], Km)
        return 0.5 * (D + D.conj().T)

    def potential(self, w, count_activation=True):
        w_arr = np.asarray(w, dtype=np.float64)
        u = self.alpha * w_arr
        e0, e1, e2 = exp_c2_triple(u, count_activation=count_activation)
        scale = 1.0 / float(self.spin_dim)
        inv_N = 1.0 / float(self.N)
        V = scale * (w_arr * e0 * inv_N - self.cF * np.log((w_arr + self.d2) / self.lambda_ref2))
        Vp = scale * ((e0 + u * e1) * inv_N - self.cF / (w_arr + self.d2))
        Vpp = scale * ((2.0 * self.alpha * e1 + self.alpha * u * e2) * inv_N + self.cF / ((w_arr + self.d2) ** 2))
        return V, Vp, Vpp

    def eval(self, x, count_activation=True):
        N = self.N
        cs = self.chiral_dim
        x = np.asarray(x, dtype=np.float64)
        B = self.build_B(self.unpack(x))
        BhB = B.conj().T @ B
        w, V = la.eigh(BhB)
        w = np.maximum(w, 0.0)
        Vpot, Vp, _ = self.potential(w, count_activation=count_activation)
        E = 2.0 * float(np.sum(Vpot))
        BV = B @ V
        Y = (V * Vp[None, :]) @ BV.conj().T
        Y6 = Y.reshape(cs, N, N, cs, N, N)
        rows = self.rows_cs
        Gh = np.empty((self.d, N, N), dtype=np.complex128)
        for m in range(self.d):
            Y_sub = Y6[self.pi_col[m], :, :, rows, :, :]
            Ptr_m = np.einsum("scbab->sca", Y_sub)
            Qtr_m = np.einsum("sadab->sdb", Y_sub)
            cm = self.mono_val[m]
            Gh[m] = np.einsum("s,sca->ac", cm, Ptr_m) - np.einsum("s,sdb->db", cm, Qtr_m)
        g = np.empty((self.d, N * N), dtype=np.float64)
        g[:, :N] = 4.0 * Gh[:, self.di, self.di].real
        g[:, N::2] = 2.0 * self.sqrt2 * (Gh[:, self.iu, self.ju] + Gh[:, self.ju, self.iu]).real
        g[:, N + 1 :: 2] = 2.0 * self.sqrt2 * (Gh[:, self.ju, self.iu] - Gh[:, self.iu, self.ju]).imag
        return E, g.ravel(), np.sqrt(w)

    def eval_energy(self, x, count_activation=False):
        B = self.build_B(self.unpack(x))
        BhB = B.conj().T @ B
        w = np.maximum(la.eigvalsh(BhB), 0.0)
        Vpot, _, _ = self.potential(w, count_activation=count_activation)
        return 2.0 * float(np.sum(Vpot))

    def eg(self, x):
        # Do not count intermediate L-BFGS line-search trial steps against stationary guard counter
        E, g, _ = self.eval(x, count_activation=False)
        return E, g


def certified_lbfgs(model, x0, maxiter=450, stage_gtols=(2e-7, 7e-7), gtol_target=1e-6, ftol=1e-15):
    x = np.array(x0, dtype=np.float64)
    E = np.inf
    ginf = np.inf
    succ = False
    nit_tot = 0
    for gtol in stage_gtols:
        res = spo.minimize(
            model.eg,
            x,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": maxiter,
                "maxfun": int(maxiter * 1.6),
                "ftol": ftol,
                "gtol": gtol,
                "maxcor": 30,
                "maxls": 40,
            },
        )
        x = np.array(res.x, dtype=np.float64)
        E, g, _ = model.eval(x, count_activation=True)
        ginf = float(np.max(np.abs(g)))
        succ = bool(res.success)
        nit_tot += int(res.nit)
        if ginf < gtol_target:
            break
    return x, float(E), ginf, succ, nit_tot


def analyze_config(model, x):
    """Gauge-invariant, trace-centered physical diagnostics of a 2k-matrix configuration."""
    N = model.N
    H_raw = model.unpack(x)
    H = trace_center_matrices(H_raw)
    xc = model.pack(H)
    E, g, s = model.eval(xc, count_activation=True)
    if float(np.max(np.abs(xc - np.asarray(x, dtype=np.float64)))) > 1e-15:
        E_raw, g_raw, _ = model.eval(x, count_activation=True)
        _check(abs(E - E_raw) < 1e-12, f"Center translation invariance of E violated: |dE|={abs(E - E_raw)}")
        _check(float(np.max(np.abs(g - g_raw))) < 1e-11, "Center translation invariance of grad violated")

    IN = np.eye(N, dtype=np.complex128)
    Ks = [np.kron(H[m], IN) - np.kron(IN, H[m].T) for m in range(model.d)]
    evDel = np.sort(la.eigvalsh(sum(K @ K for K in Ks)).real)
    ker_Del = int(np.sum(evDel < 1e-6))
    ker_B = int(np.sum(s < 1e-4))
    ker_DK = 2 * ker_B
    gap_DK = float(s[ker_B]) if ker_B < s.size else 0.0
    lambda_max = float(s[-1]) if s.size > 0 else 0.0

    G = np.einsum("mij,nji->mn", H, H).real
    gram_eigs = np.maximum(np.sort(la.eigvalsh(G))[::-1], 0.0)
    gram_svs = np.sqrt(gram_eigs)
    scale = max(float(gram_eigs[0]), 1e-15)
    rank_1e4 = int(np.sum(gram_eigs > 1e-4 * scale))
    rank_1e6 = int(np.sum(gram_eigs > 1e-6 * scale))
    sum_g = float(np.sum(gram_eigs))
    sum_g2 = float(np.sum(gram_eigs * gram_eigs))
    eff_rank_pr = (sum_g * sum_g / sum_g2) if sum_g2 > 1e-30 else 0.0

    R2 = la.eigvalsh(np.einsum("mij,mjk->ik", H, H))
    R2_spread = float((R2.max() - R2.min()) / max(R2.mean(), 1e-15))
    ym = float(
        sum(la.norm(H[m] @ H[n] - H[n] @ H[m]) ** 2 for m in range(model.d) for n in range(m + 1, model.d))
    )
    dof_traceless = model.d * (N * N - 1)
    E_tot = float(model.spin_dim * E)
    return {
        "k": model.k,
        "d": model.d,
        "spin_dim": model.spin_dim,
        "N": N,
        "bosonic_traceless_dof": dof_traceless,
        "E_norm": float(E),
        "E_tot": E_tot,
        "E_raw_p22": float((model.spin_dim / 4.0) * E),
        "E_norm_per_bosonic_dof": float(E) / float(dof_traceless),
        "E_tot_per_bosonic_dof": E_tot / float(dof_traceless),
        "grad_inf": float(np.max(np.abs(g))),
        "ker_Delta": ker_Del,
        "ker_DK": ker_DK,
        "ker_DK_over_2k": float(ker_DK) / float(model.spin_dim),
        "gap_DK": gap_DK,
        "lambda_max_DK": lambda_max,
        "gram_eigs": [float(v) for v in gram_eigs],
        "gram_singular_values": [float(v) for v in gram_svs],
        "gram_rank_1e4": rank_1e4,
        "gram_rank_1e6": rank_1e6,
        "participation_effective_rank": float(eff_rank_pr),
        "R2_spread": R2_spread,
        "ym_commutator_sq": ym,
    }


def verify_section1_cl2k_and_embedding():
    """
    Verify Cl_{2k} relations, monomial chiral block vs full 2^k N^2 D_K^2 across ALL k = 1..6,
    4th-order FD gradients, and exact 2^{k-m} operator/spectral embedding invariance across
    all 15 pairs 1 <= m < k <= 6.
    """
    print("=== SECTION 1: Cl_{2k} Algebra, Monomial Chiral Blocks (k=1..6), & 2^{k-m} Embedding Invariance ===")
    rng = np.random.default_rng(2026122501)
    per_k_records = []
    for k in range(1, 7):
        cl = build_cl2k(k)
        mdl = SelfModularModel2k(k, 3)
        x_t = rng.standard_normal(mdl.ncoord) * 0.22
        H_t = mdl.unpack(x_t)
        E_b, g_b, s_b = mdl.eval(x_t)

        # Direct comparison against full 2^k N^2 x 2^k N^2 Hermitian operator D_K across ALL k = 1..6:
        # Check BOTH D_K^2 eigenvalues vs eigvalsh(B^+ B) AND |D_K| eigenvalues vs svdvals(B) to < 1e-13!
        D_full = mdl.build_full_DK(H_t)
        B_chiral = mdl.build_B(H_t)
        ev_full_abs = np.sort(np.abs(la.eigvalsh(D_full)))
        ev_D2_full = ev_full_abs ** 2
        ev_D2_chiral = np.sort(np.repeat(s_b ** 2, 2))
        ev_abs_svd = np.sort(np.repeat(la.svdvals(B_chiral), 2))
        spec_D2_diff = float(np.max(np.abs(ev_D2_full - ev_D2_chiral)))
        spec_svd_diff = float(np.max(np.abs(ev_full_abs - ev_abs_svd)))
        spec_diff = max(spec_D2_diff, spec_svd_diff)
        V_f, _, _ = mdl.potential(ev_D2_full)
        E_f = float(np.sum(V_f))
        rel_E = abs(E_b - E_f) / max(1.0, abs(E_f))
        _check(spec_diff < 1e-13, f"k={k} full D_K vs chiral B spectrum diff {spec_diff} >= 1e-13")
        _check(rel_E < 1e-13, f"k={k} full D_K vs chiral B action rel_err {rel_E} >= 1e-13")

        # 2nd-order and 4th-order directional finite-difference gradient check
        v = rng.standard_normal(mdl.ncoord)
        v /= float(la.norm(v))
        h2 = 1e-6
        dfd2 = (mdl.eval_energy(x_t + h2 * v) - mdl.eval_energy(x_t - h2 * v)) / (2.0 * h2)
        h4 = 2e-4
        ep1 = mdl.eval_energy(x_t + h4 * v)
        em1 = mdl.eval_energy(x_t - h4 * v)
        ep2 = mdl.eval_energy(x_t + 2.0 * h4 * v)
        em2 = mdl.eval_energy(x_t - 2.0 * h4 * v)
        dfd4 = (-ep2 + 8.0 * ep1 - 8.0 * em1 + em2) / (12.0 * h4)
        dan = float(np.dot(g_b, v))
        rel_fd2 = abs(dfd2 - dan) / max(1.0, abs(dan))
        rel_fd4 = abs(dfd4 - dan) / max(1.0, abs(dan))
        _check(rel_fd2 < 1e-7 and rel_fd4 < 1e-10, f"k={k} FD gradient mismatch: fd2={rel_fd2}, fd4={rel_fd4}")

        rec = {
            "k": k,
            "d": 2 * k,
            "spin_dim": 1 << k,
            "chiral_dim": 1 << (k - 1),
            "clifford_anticomm_err": cl["max_cliff_err"],
            "hermiticity_err": cl["max_herm_err"],
            "chirality_anticomm_err": cl["max_anti_chi"],
            "chiral_block_unitarity_err": cl["max_unitary_err"],
            "full_vs_chiral_spectrum_max_err": spec_diff,
            "full_vs_chiral_action_rel_err": rel_E,
            "grad_fd2_rel_err": rel_fd2,
            "grad_fd4_rel_err": rel_fd4,
        }
        per_k_records.append(rec)
        print(
            f"  k={k} (d={2*k:2d}, 2^k={1<<k:2d}): cliff={cl['max_cliff_err']:.1e}, "
            f"spec_diff={spec_diff:.2e}, E_rel={rel_E:.2e}, grad_FD4={rel_fd4:.2e}"
        )

    # All 15 pairs 1 <= m < k <= 6: verify (D_K^{(k)}(h^{(2m)}, 0))^2 == (D_K^{(m)}(h^{(2m)}))^2 (x) I_{2^{k-m}}
    embedding_pairs = []
    for m in range(1, 6):
        mdl_m = SelfModularModel2k(m, 3)
        xm = rng.standard_normal(mdl_m.ncoord) * 0.25
        Hm = trace_center_matrices(mdl_m.unpack(xm))
        xm = mdl_m.pack(Hm)
        Em, gm, sm = mdl_m.eval(xm)
        Dm = mdl_m.build_full_DK(Hm)
        Dm2 = Dm @ Dm
        ev_Dm2 = np.sort(la.eigvalsh(Dm2).real)
        for k in range(m + 1, 7):
            mdl_k = SelfModularModel2k(k, 3)
            Hk = np.zeros((2 * k, 3, 3), dtype=np.complex128)
            Hk[: 2 * m] = Hm
            xk = mdl_k.pack(Hk)
            Ek, gk, sk = mdl_k.eval(xk)

            mult = 1 << (k - m)
            # In Jordan-Wigner basis, Gamma^mu_{(k)} (x) ad(h_mu) has spinor factor first and N^2 factor second:
            # Gamma^mu_{(k)} = Gamma^mu_{(m)} (x) sigma_z^{x (k-m)}, so swapping the two middle tensor factors
            # (or comparing sorted D^2 eigenvalues and exact rearranged tensor product) gives exact operator identity!
            Dk = mdl_k.build_full_DK(Hk)
            Dk2 = Dk @ Dk
            ev_Dk2 = np.sort(la.eigvalsh(Dk2).real)
            ev_rep = np.sort(np.repeat(ev_Dm2, mult))
            spec_mult_err = float(np.max(np.abs(ev_Dk2 - ev_rep)))

            # Explicit tensor-factor permutation check: Dk acts on (C^{2^m} (x) C^{2^{k-m}}) (x) C^{N^2},
            # whereas Dm2 (x) I_{mult} acts on (C^{2^m} (x) C^{N^2}) (x) C^{2^{k-m}}.
            n2 = 9
            sm_dim = 1 << m
            Dk2_6 = Dk2.reshape(sm_dim, mult, n2, sm_dim, mult, n2)
            Dk2_perm = np.transpose(Dk2_6, (0, 2, 1, 3, 5, 4)).reshape(sm_dim * n2 * mult, sm_dim * n2 * mult)
            op_id_err = float(la.norm(Dk2_perm - np.kron(Dm2, np.eye(mult, dtype=np.complex128))))

            rel_E_emb = abs(Ek - Em) / max(1.0, abs(Em))
            rel_Etot_ratio_err = abs((mdl_k.spin_dim * Ek) / (mdl_m.spin_dim * Em) - float(mult))
            occ_grad_err = float(np.max(np.abs(gk[: mdl_m.ncoord] - gm))) / max(1.0, float(np.max(np.abs(gm))))
            trans_grad_err = float(np.max(np.abs(gk[mdl_m.ncoord :])))

            _check(op_id_err < 1e-13, f"(m={m}->k={k}) operator tensor identity error {op_id_err} >= 1e-13")
            _check(spec_mult_err < 1e-13, f"(m={m}->k={k}) 2^{k-m} multiplicity error {spec_mult_err} >= 1e-13")
            _check(rel_E_emb < 1e-13, f"(m={m}->k={k}) S_norm invariance error {rel_E_emb} >= 1e-13")
            _check(rel_Etot_ratio_err < 1e-13, f"(m={m}->k={k}) S_tot 2^{k-m} scaling error {rel_Etot_ratio_err}")
            _check(
                occ_grad_err < 1e-12 and trans_grad_err < 1e-11,
                f"(m={m}->k={k}) embedded grad error: occ_rel={occ_grad_err}, trans_abs={trans_grad_err}",
            )

            embedding_pairs.append(
                {
                    "m": m,
                    "k": k,
                    "multiplicity_2_pow_k_minus_m": mult,
                    "operator_tensor_identity_frob_err": op_id_err,
                    "spectrum_multiplicity_max_err": spec_mult_err,
                    "S_norm_rel_err": rel_E_emb,
                    "S_tot_ratio_err": rel_Etot_ratio_err,
                    "occupied_grad_rel_err": occ_grad_err,
                    "transverse_grad_max_abs": trans_grad_err,
                }
            )
    print(
        f"  Verified all {len(embedding_pairs)} embedding pairs (1 <= m < k <= 6): "
        f"max op_err <= {fmt_up(max(r['operator_tensor_identity_frob_err'] for r in embedding_pairs))}, "
        f"max S_norm_rel_err <= {fmt_up(max(r['S_norm_rel_err'] for r in embedding_pairs))}"
    )

    # Negative control: duplicating an axial generator breaks {Gamma^mu, Gamma^nu} = 2 delta^{mu nu}
    cl2 = build_cl2k(2)
    bad_axials = list(cl2["axials"])
    bad_axials[3] = bad_axials[0]
    nc_cl4_ok = _expect_verification_failure(
        lambda: validate_cl2k_relations(bad_axials, cl2["gamma_chi"], 2),
        "corrupted_cl4_anticommutator",
    )

    return {
        "cl2k_chiral_verification_k1_to_k6": per_k_records,
        "spinor_multiplicity_embedding_pairs_15": embedding_pairs,
        "negative_control_cl4_anticommutator_rejected": nc_cl4_ok,
    }


# =============================================================================
# 2. Exact 4N^2-Reduced Transverse-Opening Daleckii-Krein Theorem (H_perp = H_I + H_II)
# =============================================================================

def su2_gens(N):
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1, -1)
    Jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1).astype(np.complex128)
    return np.array([0.5 * (Jp + Jp.T), -0.5j * (Jp - Jp.T), np.diag(m).astype(np.complex128)])


def s2_stationary_in_4matrix(N, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    mdl4 = SelfModularModel2k(2, N, alpha, cF, d2)
    J = su2_gens(N)
    Z = np.zeros((N, N), dtype=np.complex128)
    mats = np.array([J[0], J[1], J[2], Z])
    opt = spo.minimize_scalar(
        lambda r: mdl4.eval(mdl4.pack(r * mats), count_activation=False)[0],
        bounds=(1e-3, 2.0),
        method="bounded",
        options={"xatol": 1e-14},
    )
    r_s = float(opt.x)
    u = mdl4.pack(mats)

    def fp(rr):
        return float(np.dot(mdl4.eg(mdl4.pack(rr * mats))[1], u))

    for _ in range(6):
        hh = 1e-6 * max(r_s, 1e-3)
        f2 = (fp(r_s + hh) - fp(r_s - hh)) / (2.0 * hh)
        if f2 <= 0:
            break
        step = fp(r_s) / f2
        r_s -= step
        if abs(step) < 1e-15:
            break
    H4 = r_s * mats
    x4 = mdl4.pack(H4)
    E4, g4, _ = mdl4.eval(x4, count_activation=True)
    ginf = float(np.max(np.abs(g4)))
    _check(ginf < 1e-11, f"S^2_{N} not stationary to 1e-11: {ginf}")
    return r_s, H4, float(E4), ginf


def frob_basis_herm(N):
    """Exact real orthonormal Frobenius basis of H_N matching SelfModularModel2k.unpack/pack order."""
    basis = []
    for i in range(N):
        T = np.zeros((N, N), dtype=np.complex128)
        T[i, i] = 1.0
        basis.append(T)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(N):
        for j in range(i + 1, N):
            Tr = np.zeros((N, N), dtype=np.complex128)
            Tr[i, j] = inv_s2
            Tr[j, i] = inv_s2
            basis.append(Tr)
            Ti = np.zeros((N, N), dtype=np.complex128)
            Ti[i, j] = 1.0j * inv_s2
            Ti[j, i] = -1.0j * inv_s2
            basis.append(Ti)
    return np.array(basis)


def analytic_transverse_hessian_from_4matrix(H4, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    EXACT 4N^2-reduced Daleckii-Krein closed-form transverse Hessian
      H_perp[H4] = H_I[H4] + H_II[H4]  (N^2 x N^2 real symmetric)
    for opening ANY extra Clifford direction nu in {5, ..., 2k} (k >= 3, incl. Cl_12).
    """
    N = H4.shape[1]
    mdl4 = SelfModularModel2k(2, N, alpha, cF, d2)
    D4 = mdl4.build_full_DK(H4)
    lam, U = la.eigh(D4)
    x = np.maximum(lam * lam, 0.0)
    max_u_dom = float(np.max(alpha * x)) if x.size > 0 else 0.0
    _check(
        max_u_dom <= U_MAX,
        f"analytic_transverse_hessian_from_4matrix requires alpha * D_0^2 <= U_MAX={U_MAX} "
        f"(unclipped exponential domain), got max(alpha*x)={max_u_dom}",
    )
    _, Vp, _ = mdl4.potential(x, count_activation=True)

    # Cancellation-free exact divided difference phi_2'[x_p, x_q] > 0 across all (x_p, x_q):
    #   Fermionic part: [-c_F/(x_p+d2) - (-c_F/(x_q+d2))] / (x_p - x_q) == +c_F / [(x_p+d2)(x_q+d2)].
    #   Bosonic part  : [(1+u_p)e^{u_p} - (1+u_q)e^{u_q}] / (N (x_p - x_q))
    #                   == (alpha e^{u_bar} / N) * [(1 + u_bar) * sinh(delta)/delta + cosh(delta)],
    #   with u_bar = 0.5 * alpha * (x_p + x_q), delta = 0.5 * alpha * (x_p - x_q).
    u_bar = 0.5 * alpha * (x[:, None] + x[None, :])
    delta = 0.5 * alpha * (x[:, None] - x[None, :])
    d2_small = np.abs(delta) < 1e-4
    delta_safe = np.where(d2_small, 1.0, delta)
    d_sq = delta * delta
    sinhc = np.where(d2_small, 1.0 + d_sq * (1.0 / 6.0 + d_sq / 120.0), np.sinh(delta_safe) / delta_safe)
    e_ubar, _, _ = exp_c2_triple(u_bar, count_activation=False)
    bos_dd = (alpha * e_ubar / float(N)) * ((1.0 + u_bar) * sinhc + np.cosh(delta))
    ferm_dd = cF / ((x[:, None] + d2) * (x[None, :] + d2))
    Vp_dd = 0.25 * (bos_dd + ferm_dd)

    K_I = Vp[:, None] + Vp[None, :]
    K_II = ((lam[:, None] - lam[None, :]) ** 2) * Vp_dd

    M = 4 * N * N
    U3 = U.reshape(4, N * N, M)
    basis = frob_basis_herm(N)
    IN = np.eye(N, dtype=np.complex128)
    n2 = N * N
    A_all = np.empty((n2, M, M), dtype=np.complex128)
    for a in range(n2):
        Ka = np.kron(basis[a], IN) - np.kron(IN, basis[a].T)
        KU = np.einsum("ij,sjp->sip", Ka, U3)
        A_all[a] = np.einsum("sip,siq->pq", U3.conj(), KU)

    A_flat = A_all.reshape(n2, M * M)
    H_I = np.einsum("am,m,bm->ab", A_flat.conj(), K_I.ravel(), A_flat).real
    H_II = np.einsum("am,m,bm->ab", A_flat.conj(), K_II.ravel(), A_flat).real
    H_I = 0.5 * (H_I + H_I.T)
    H_II = 0.5 * (H_II + H_II.T)
    return H_I + H_II, H_I, H_II


def fd_transverse_hessian_in_2k(H4, k_target, axis_idx, h_eps=1e-5, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Central finite-difference transverse N^2 x N^2 Hessian block for 0-based axis_idx >= 4
    in Cl_{2*k_target}, separately measuring max abs entries in occupied-transverse blocks
    (mu = 0..3) and cross-transverse blocks (nu' >= 4, nu' != axis_idx).
    """
    N = H4.shape[1]
    _check(4 <= axis_idx < 2 * k_target, f"Invalid transverse axis_idx={axis_idx} for k={k_target}")
    mdl = SelfModularModel2k(k_target, N, alpha, cF, d2)
    H_full = np.zeros((2 * k_target, N, N), dtype=np.complex128)
    H_full[:4] = H4
    x0 = mdl.pack(H_full)
    n2 = N * N
    offset = axis_idx * n2
    H_blk = np.zeros((n2, n2), dtype=np.float64)
    max_occ_trans = 0.0
    max_cross_trans = 0.0
    for i in range(n2):
        xp = x0.copy()
        xp[offset + i] += h_eps
        xm = x0.copy()
        xm[offset + i] -= h_eps
        gcol = (mdl.eg(xp)[1] - mdl.eg(xm)[1]) / (2.0 * h_eps)
        H_blk[:, i] = gcol[offset : offset + n2]
        occ_part = gcol[: 4 * n2]
        max_occ_trans = max(max_occ_trans, float(np.max(np.abs(occ_part))))
        cross_before = gcol[4 * n2 : offset]
        cross_after = gcol[offset + n2 :]
        cross_part = np.concatenate([cross_before, cross_after])
        if cross_part.size > 0:
            max_cross_trans = max(max_cross_trans, float(np.max(np.abs(cross_part))))
    return 0.5 * (H_blk + H_blk.T), max_occ_trans, max_cross_trans


def verify_curvature_crossterm_and_cl12_equivariance(H4_s2_3, H4_cryst_5):
    """
    Directly in Cl_12 (k = 6):
      1. Verify {D_0, V_nu} = sum_{mu=1}^4 (Gamma^mu Gamma^nu) (x) ad([h_mu, eta_nu]) != 0
         and exact norm identity ||{D_0, V_nu}||_F^2 = 2^{k+1} N sum_{mu=1}^4 ||[h_mu, eta_nu]||_F^2.
      2. Verify full 64*N^2 Cl_12 Daleckii-Krein Term I and Term II match 4*N^2-reduced
         H_I and H_II individually to <= 2e-13 absolute (< 2e-14 relative).
      3. Verify exact SO(2k) Grassmannian Ward identity H_perp(h_mu) = grad_{h_mu} S_norm^{(2)}(h^{(4)})
         on a non-stationary 4-matrix configuration as well as H_perp(I_N) = 0.
      4. Verify spinor reflection unitaries U_nu = Gamma^nu gamma_13, O(8) transverse rotation/reflection
         invariance of S_norm^{(6)} AND gradient equivariance (testing both det = +1 and det = -1),
         and pairwise equality of FD transverse Hessians across ALL 8 transverse axes nu = 5..12 on S^2_3.
    """
    rng = np.random.default_rng(2026122502)

    # 1 & 2. Direct full Cl_12 (k=6, N=3 -> 576x576) cross-term & Term I/Term II decomposition check
    N = 3
    k = 6
    mdl12 = SelfModularModel2k(k, N)
    mdl1 = SelfModularModel2k(1, N)
    H12_0 = np.zeros((12, N, N), dtype=np.complex128)
    H12_0[:4] = H4_s2_3
    D0 = mdl12.build_full_DK(H12_0)
    IN = np.eye(N, dtype=np.complex128)

    # Non-commuting Hermitian perturbation eta in axis 12 (0-based index 11) and axis 8 (index 7)
    eta_vec = rng.standard_normal(N * N)
    Z = np.zeros((N, N), dtype=np.complex128)
    eta_mat = trace_center_matrices(mdl1.unpack(np.concatenate([eta_vec, np.zeros(N * N)]))[:1])[0]
    eta_vec = mdl1.pack(np.array([eta_mat, Z]))[: N * N]

    crossterm_checks = []
    for axis_idx in (7, 11):  # nu = 8 and nu = 12
        K_eta = np.kron(eta_mat, IN) - np.kron(IN, eta_mat.T)
        V_nu = np.kron(mdl12.axials[axis_idx], K_eta)
        anticomm_num = D0 @ V_nu + V_nu @ D0

        anticomm_analytic = np.zeros_like(D0)
        comm_norm_sq_sum = 0.0
        ad_comm_norm_sq_sum = 0.0
        for mu in range(4):
            C_mu = H4_s2_3[mu] @ eta_mat - eta_mat @ H4_s2_3[mu]
            comm_norm_sq_sum += float(la.norm(C_mu) ** 2)
            ad_C = np.kron(C_mu, IN) - np.kron(IN, C_mu.T)
            ad_comm_norm_sq_sum += float(la.norm(ad_C) ** 2)
            anticomm_analytic += np.kron(mdl12.axials[mu] @ mdl12.axials[axis_idx], ad_C)

        op_diff = float(la.norm(anticomm_num - anticomm_analytic))
        frob_sq_num = float(la.norm(anticomm_num) ** 2)
        frob_sq_ad = float((1 << k) * ad_comm_norm_sq_sum)
        frob_sq_closed = float((1 << (k + 1)) * N * comm_norm_sq_sum)
        _check(frob_sq_num > 1.0, f"Expected non-vanishing ||{{D_0, V_{axis_idx+1}}}||_F^2 > 1, got {frob_sq_num}")
        _check(op_diff < 1e-13, f"{{D_0, V_{axis_idx+1}}} formula mismatch: {op_diff}")
        _check(abs(frob_sq_num - frob_sq_ad) < 1e-11, "||{D_0, V_nu}||_F^2 vs 2^k sum ||ad||_F^2 mismatch")
        _check(abs(frob_sq_num - frob_sq_closed) < 1e-11, "||{D_0, V_nu}||_F^2 closed-form mismatch")

        # Also check exact vanishing when eta_mat = I_N
        K_id = np.kron(IN, IN) - np.kron(IN, IN.T)
        V_id = np.kron(mdl12.axials[axis_idx], K_id)
        _check(float(la.norm(D0 @ V_id + V_id @ D0)) == 0.0, "{D_0, V_nu(I_N)} != 0")

        # Full Cl_12 (576 x 576) Daleckii-Krein Term I & Term II vs 4N^2-reduced H_I & H_II
        lam12, U12 = la.eigh(D0)
        x12 = np.maximum(lam12 * lam12, 0.0)
        _, phi_p, phi_pp = mdl12.potential(x12, count_activation=False)
        dx12 = x12[:, None] - x12[None, :]
        near12 = np.abs(dx12) < 1e-11
        dx12_safe = np.where(near12, 1.0, dx12)
        phi_dd = np.where(near12, 0.5 * (phi_pp[:, None] + phi_pp[None, :]), (phi_p[:, None] - phi_p[None, :]) / dx12_safe)

        V_eig = U12.conj().T @ V_nu @ U12
        AC_eig = U12.conj().T @ anticomm_num @ U12
        q_I_full = float(np.sum((phi_p[:, None] + phi_p[None, :]) * (np.abs(V_eig) ** 2)).real)
        q_II_full = float(np.sum(phi_dd * (np.abs(AC_eig) ** 2)).real)

        H_perp_red, H_I_red, H_II_red = analytic_transverse_hessian_from_4matrix(H4_s2_3)
        q_I_red = float(eta_vec @ H_I_red @ eta_vec)
        q_II_red = float(eta_vec @ H_II_red @ eta_vec)
        diff_I_abs = abs(q_I_full - q_I_red)
        diff_II_abs = abs(q_II_full - q_II_red)
        diff_I_rel = diff_I_abs / max(1.0, abs(q_I_full))
        diff_II_rel = diff_II_abs / max(1.0, abs(q_II_full))
        _check(
            diff_I_abs < 2e-13 and diff_I_rel < 2e-14,
            f"Cl_12 vs 4N^2 Term I mismatch: abs={diff_I_abs}, rel={diff_I_rel}",
        )
        _check(
            diff_II_abs < 2e-13 and diff_II_rel < 2e-14,
            f"Cl_12 vs 4N^2 Term II mismatch: abs={diff_II_abs}, rel={diff_II_rel}",
        )

        crossterm_checks.append(
            {
                "axis_1based": axis_idx + 1,
                "frob_norm_sq_D0_Vnu": frob_sq_num,
                "closed_form_norm_sq_err": abs(frob_sq_num - frob_sq_closed),
                "operator_identity_frob_err": op_diff,
                "term_I_full_Cl12": q_I_full,
                "term_I_reduced_4N2": q_I_red,
                "term_I_abs_diff": diff_I_abs,
                "term_I_rel_diff": diff_I_rel,
                "term_II_full_Cl12": q_II_full,
                "term_II_reduced_4N2": q_II_red,
                "term_II_abs_diff": diff_II_abs,
                "term_II_rel_diff": diff_II_rel,
            }
        )

    # Also verify exact closed-form {D_0, V_nu} norm formula on the rank-4 N=5 Phase III crystal in Cl_12!
    mdl12_5 = SelfModularModel2k(6, 5)
    mdl1_5 = SelfModularModel2k(1, 5)
    eta5_vec = rng.standard_normal(25)
    eta5_mat = trace_center_matrices(mdl1_5.unpack(np.concatenate([eta5_vec, np.zeros(25)]))[:1])[0]
    IN5 = np.eye(5, dtype=np.complex128)
    # Use chiral block identity ||{D_0, V_nu}||_F^2 = 2 || B_0^+ B_nu + B_nu^+ B_0 ||_F^2!
    H12_5 = np.zeros((12, 5, 5), dtype=np.complex128)
    H12_5[:4] = H4_cryst_5
    B0_5 = mdl12_5.build_B(H12_5)
    H12_5_eta = np.zeros((12, 5, 5), dtype=np.complex128)
    H12_5_eta[11] = eta5_mat
    Bnu_5 = mdl12_5.build_B(H12_5_eta)
    cross_chiral_5 = B0_5.conj().T @ Bnu_5 + Bnu_5.conj().T @ B0_5
    frob_sq_5_num = 2.0 * float(la.norm(cross_chiral_5) ** 2)
    frob_sq_5_closed = float(
        (1 << 7) * 5 * sum(la.norm(H4_cryst_5[mu] @ eta5_mat - eta5_mat @ H4_cryst_5[mu]) ** 2 for mu in range(4))
    )
    err_5_norm = abs(frob_sq_5_num - frob_sq_5_closed) / max(1.0, frob_sq_5_closed)
    _check(frob_sq_5_num > 1.0 and err_5_norm < 1e-13, f"N=5 crystal Cl_12 cross-term norm err {err_5_norm}")

    # 3. Exact non-stationary Grassmannian Ward identity: H_perp[H4] (h_mu) == grad_{h_mu} S_norm^{(2)}(H4)
    mdl4_ns = SelfModularModel2k(2, 4)
    x_ns = rng.standard_normal(mdl4_ns.ncoord) * 0.23
    H4_ns = trace_center_matrices(mdl4_ns.unpack(x_ns))
    x_ns = mdl4_ns.pack(H4_ns)
    _, g_ns, _ = mdl4_ns.eval(x_ns)
    Hp_ns, HI_ns, HII_ns = analytic_transverse_hessian_from_4matrix(H4_ns)
    mdl1_4 = SelfModularModel2k(1, 4)
    Z4 = np.zeros((4, 4), dtype=np.complex128)
    id4_vec = mdl1_4.pack(np.array([np.eye(4, dtype=np.complex128), Z4]))[:16]
    center_null_err = max(float(la.norm(HI_ns @ id4_vec)), float(la.norm(HII_ns @ id4_vec)))
    ward_max_err = 0.0
    for mu in range(4):
        h_mu_vec = x_ns[16 * mu : 16 * (mu + 1)]
        g_mu_vec = g_ns[16 * mu : 16 * (mu + 1)]
        ward_max_err = max(
            ward_max_err,
            float(la.norm(Hp_ns @ h_mu_vec - g_mu_vec)) / max(1.0, float(la.norm(g_mu_vec))),
        )
    _check(center_null_err < 1e-11, f"Center nullspace error {center_null_err}")
    _check(ward_max_err < 1e-11, f"Grassmannian Ward identity relative error {ward_max_err}")

    # 4. Spinor reflection unitaries U_nu = Gamma^nu gamma_13 & O(8) transverse equivariance in Cl_12
    cl12 = build_cl2k(6)
    max_refl_err = 0.0
    for nu in range(12):
        U_refl = cl12["axials"][nu] @ cl12["gamma_chi"]
        max_refl_err = max(max_refl_err, float(la.norm(U_refl.conj().T @ U_refl - np.eye(64))))
        for alpha_idx in range(12):
            expected_sign = -1.0 if alpha_idx == nu else 1.0
            conj_G = U_refl @ cl12["axials"][alpha_idx] @ U_refl.conj().T
            max_refl_err = max(max_refl_err, float(la.norm(conj_G - expected_sign * cl12["axials"][alpha_idx])))
    _check(max_refl_err < 1e-14, f"Cl_12 reflection unitary error {max_refl_err}")

    # O(8) action invariance AND gradient equivariance of S_norm^{(6)}(H4, R eta_perp)
    # explicitly enforcing both proper SO(8) (det = +1) and improper O(8) reflection (det = -1) trials
    H_perp_rand = trace_center_matrices(rng.standard_normal((8, 3, 3)) + 1.0j * rng.standard_normal((8, 3, 3)))
    H_perp_rand = 0.08 * 0.5 * (H_perp_rand + np.transpose(H_perp_rand.conj(), (0, 2, 1)))
    H12_base = np.zeros((12, 3, 3), dtype=np.complex128)
    H12_base[:4] = H4_s2_3
    H12_base[4:] = H_perp_rand
    E_o8_ref, g_o8_ref, _ = mdl12.eval(mdl12.pack(H12_base))
    g_occ_ref = g_o8_ref[: 4 * 9]
    g_perp_ref = g_o8_ref[4 * 9 :].reshape(8, 9)
    max_o8_action_diff = 0.0
    max_o8_grad_diff = 0.0
    n_proper_o8 = 0
    n_improper_o8 = 0
    for trial in range(4):
        Q_o8, _ = la.qr(rng.standard_normal((8, 8)))
        target_det = 1.0 if (trial % 2 == 0) else -1.0
        if float(la.det(Q_o8)) * target_det < 0.0:
            Q_o8[:, 0] *= -1.0
        det_q = float(la.det(Q_o8))
        _check(abs(det_q - target_det) < 1e-12, f"O(8) trial {trial} det={det_q} != {target_det}")
        if target_det > 0.0:
            n_proper_o8 += 1
        else:
            n_improper_o8 += 1
        H12_rot = np.zeros((12, 3, 3), dtype=np.complex128)
        H12_rot[:4] = H4_s2_3
        H12_rot[4:] = np.einsum("ab,bij->aij", Q_o8, H_perp_rand)
        E_rot, g_rot, _ = mdl12.eval(mdl12.pack(H12_rot), count_activation=False)
        max_o8_action_diff = max(max_o8_action_diff, abs(E_rot - E_o8_ref))
        occ_g_diff = float(np.max(np.abs(g_rot[: 4 * 9] - g_occ_ref)))
        perp_g_diff = float(np.max(np.abs(g_rot[4 * 9 :].reshape(8, 9) - (Q_o8 @ g_perp_ref))))
        max_o8_grad_diff = max(max_o8_grad_diff, occ_g_diff, perp_g_diff)
    _check(n_proper_o8 == 2 and n_improper_o8 == 2, f"O(8) det split mismatch: ({n_proper_o8}, {n_improper_o8})")
    _check(max_o8_action_diff < 1e-13, f"Cl_12 O(8) equivariance action diff {max_o8_action_diff}")
    _check(max_o8_grad_diff < 1e-12, f"Cl_12 O(8) gradient equivariance diff {max_o8_grad_diff}")

    # Direct FD transverse Hessian across ALL 8 transverse axes nu = 5..12 on S^2_3 in Cl_12
    H_perp_s23, H_I_s23, H_II_s23 = analytic_transverse_hessian_from_4matrix(H4_s2_3)
    fd_axes = []
    max_axis_fd_err = 0.0
    max_occ_mix_all = 0.0
    max_cross_mix_all = 0.0
    for ax in range(4, 12):
        H_fd_ax, occ_m, cross_m = fd_transverse_hessian_in_2k(H4_s2_3, 6, axis_idx=ax)
        fd_axes.append(H_fd_ax)
        max_axis_fd_err = max(max_axis_fd_err, float(la.norm(H_fd_ax - H_perp_s23)))
        max_occ_mix_all = max(max_occ_mix_all, occ_m)
        max_cross_mix_all = max(max_cross_mix_all, cross_m)
    max_pairwise_axis_diff = max(
        float(la.norm(fd_axes[a] - fd_axes[b])) for a in range(8) for b in range(a + 1, 8)
    )
    # Direct non-FD finite-perturbation reflection check: turning on ONLY axis 12 leaves grad on axes 5..11 == 0 (< 1e-12)
    H12_single_ax = np.zeros((12, 3, 3), dtype=np.complex128)
    H12_single_ax[:4] = H4_s2_3
    H12_single_ax[11] = 0.15 * eta_mat
    _, g_single_ax, _ = mdl12.eval(mdl12.pack(H12_single_ax))
    exact_cross_grad_vanish = float(np.max(np.abs(g_single_ax[4 * 9 : 11 * 9])))
    _check(exact_cross_grad_vanish < 1e-12, f"Non-FD cross-transverse grad non-zero: {exact_cross_grad_vanish}")

    _check(max_axis_fd_err < 1e-7, f"Cl_12 S^2_3 FD error across axes 5..12: {max_axis_fd_err}")
    _check(max_pairwise_axis_diff < 1e-8, f"Cl_12 O(8) FD pairwise axis diff: {max_pairwise_axis_diff}")
    _check(max_occ_mix_all < 1e-7, f"Cl_12 occupied-transverse mixed block {max_occ_mix_all} >= 1e-7")
    _check(max_cross_mix_all < 1e-7, f"Cl_12 cross-transverse mixed block {max_cross_mix_all} >= 1e-7")

    # Genuine negative controls:
    # (1) Omitting the convex curvature barrier H_II (testing H_I_s23 alone against FD) fails by ||H_II||_F > 30!
    # (2) Sign-flipping H_II (testing H_I_s23 - H_II_s23 against FD) fails by 2 ||H_II||_F > 60!
    # (3) Passing an unphysical alpha * D_0^2 > U_MAX configuration into analytic_transverse_hessian_from_4matrix
    #     is actively rejected by the unclipped-domain guard!
    omitted_H_II_frob_err = float(la.norm(fd_axes[0] - H_I_s23))
    flipped_H_II_frob_err = float(la.norm(fd_axes[0] - (H_I_s23 - H_II_s23)))
    _check(omitted_H_II_frob_err > 30.0, f"Expected ||H_FD - H_I||_F > 30, got {omitted_H_II_frob_err}")
    _expect_verification_failure(
        lambda: _check(float(la.norm(fd_axes[0] - H_I_s23)) < 1e-7, "omitted H_II probe"),
        "omitted_H_II_barrier_probe",
    )
    _expect_verification_failure(
        lambda: _check(float(la.norm(fd_axes[0] - (H_I_s23 - H_II_s23))) < 1e-7, "flipped H_II probe"),
        "sign_flipped_H_II_barrier_probe",
    )
    _expect_verification_failure(
        lambda: analytic_transverse_hessian_from_4matrix(25.0 * H4_s2_3),
        "transverse_hessian_u_max_domain_guard",
    )

    return {
        "Cl12_S2_3_crossterm_and_DK_split": crossterm_checks,
        "Cl12_N5_crystal_crossterm_frob_norm_sq": frob_sq_5_num,
        "Cl12_N5_crystal_crossterm_rel_err": err_5_norm,
        "nonstationary_grassmannian_ward_identity_rel_err": ward_max_err,
        "center_nullspace_max_err": center_null_err,
        "spinor_reflection_unitary_max_err": max_refl_err,
        "Cl12_O8_action_equivariance_max_diff": max_o8_action_diff,
        "Cl12_O8_grad_equivariance_max_diff": max_o8_grad_diff,
        "Cl12_O8_det_proper_trials": n_proper_o8,
        "Cl12_O8_det_improper_trials": n_improper_o8,
        "Cl12_S2_3_all_8_axes_max_fd_frob_err": max_axis_fd_err,
        "Cl12_S2_3_axis8_fd_frob_err": float(la.norm(fd_axes[3] - H_perp_s23)),
        "Cl12_S2_3_axis12_fd_frob_err": float(la.norm(fd_axes[7] - H_perp_s23)),
        "Cl12_S2_3_omitted_H_II_frob_err": omitted_H_II_frob_err,
        "Cl12_S2_3_sign_flipped_H_II_frob_err": flipped_H_II_frob_err,
        "Cl12_S2_3_all_8_axes_max_pairwise_frob_diff": max_pairwise_axis_diff,
        "Cl12_S2_3_max_occupied_transverse_entry": max_occ_mix_all,
        "Cl12_S2_3_max_cross_transverse_entry": max_cross_mix_all,
        "Cl12_S2_3_finite_eta_other_transverse_grad_max": exact_cross_grad_vanish,
    }


def goldstone_nullspace_diagnostics(H4, H_perp, H_II):
    """
    Exact Grassmannian + center Goldstone subspace G(H4) = span_R{I_N, h_1, h_2, h_3, h_4}
    with trace-centered H4 and consistent singular-value rank threshold 1e-4 * s_0.
    """
    N = H4.shape[1]
    H4c = trace_center_matrices(H4)
    mdl1 = SelfModularModel2k(1, N)
    Z = np.zeros((N, N), dtype=np.complex128)
    cols = [
        mdl1.pack(np.array([mat, Z]))[: N * N]
        for mat in [np.eye(N, dtype=np.complex128), H4c[0], H4c[1], H4c[2], H4c[3]]
    ]
    Q_gold, s_gold, _ = la.svd(np.column_stack(cols), full_matrices=True)
    rk_gold = int(np.sum(s_gold > 1e-4 * s_gold[0]))
    Q_null = Q_gold[:, :rk_gold]
    Q_phys = Q_gold[:, rk_gold:]
    gold_res = float(la.norm(H_perp @ Q_null))
    H_phys = 0.5 * (Q_phys.T @ H_perp @ Q_phys + (Q_phys.T @ H_perp @ Q_phys).T)
    ev_phys = np.sort(la.eigvalsh(H_phys))
    H_II_phys = 0.5 * (Q_phys.T @ H_II @ Q_phys + (Q_phys.T @ H_II @ Q_phys).T)
    ev_II_phys = np.sort(la.eigvalsh(H_II_phys))
    return rk_gold, gold_res, ev_phys, ev_II_phys


def verify_section2_transverse_hessian():
    """
    Verify analytic H_perp = H_I + H_II across S^2_N (N = 3..8) and 4D Phase III
    crystals (N = 4..10), direct Cl_12 FD checks on axes 8 and 12, and delta^2 sensitivity.
    """
    print("\n=== SECTION 2A: Transverse Hessian H_perp = H_I + H_II on S^2_N (N = 3..8) ===")
    s2_rows = []
    s2_configs = {}
    for N in [3, 4, 5, 6, 7, 8]:
        r_s, H4_s2, E_s2, ginf = s2_stationary_in_4matrix(N)
        s2_configs[N] = H4_s2
        H_perp, H_I, H_II = analytic_transverse_hessian_from_4matrix(H4_s2)
        ev_perp = np.sort(la.eigvalsh(H_perp))
        ev_I = np.sort(la.eigvalsh(H_I))
        ev_II = np.sort(la.eigvalsh(H_II))
        rk_gold, gold_res, ev_phys, ev_II_phys = goldstone_nullspace_diagnostics(H4_s2, H_perp, H_II)
        mdl4_s2 = SelfModularModel2k(2, N)
        xs2_4d = mdl4_s2.pack(H4_s2)
        _, gs2_4d, _ = mdl4_s2.eval(xs2_4d, count_activation=False)
        n2_s = N * N
        ward_s2_err = max(
            float(la.norm(H_perp @ xs2_4d[mu * n2_s : (mu + 1) * n2_s] - gs2_4d[mu * n2_s : (mu + 1) * n2_s]))
            for mu in range(4)
        )

        n_neg = int(np.sum(ev_perp < -1e-5))
        n_zero = int(np.sum(np.abs(ev_perp) <= 1e-5))
        n_pos = int(np.sum(ev_perp > 1e-5))
        _check(n_neg + n_zero + n_pos == N * N, f"S^2_{N} inertia count mismatch")
        _check(n_zero == 4 and rk_gold == 4, f"S^2_{N} expected n_zero == rk_gold == 4, got {n_zero}, {rk_gold}")
        _check(ward_s2_err < 1e-9, f"S^2_{N} Ward identity error {ward_s2_err} >= 1e-9")
        _check(gold_res < 1e-11, f"S^2_{N} Goldstone residual {gold_res} >= 1e-11")
        _check(float(ev_I[0]) < -10.0, f"S^2_{N} expected H_I_min < -10, got {ev_I[0]}")
        _check(float(ev_II[0]) >= -1e-13 and float(ev_II_phys[0]) > 5.0, f"S^2_{N} H_II positivity check failed")

        # Cross-check S^2_N stationary energy against exact grouped-spectrum brentq solver (< 1e-10)
        # and verify exact 5-fold L = 2 quadrupole degeneracy of lowest non-zero/negative transverse mode!
        _, _, _, _, e_s2_exact, _, _, _, _, _ = exact_product_s2_power_action(N, p_factors=1)
        _check(abs(E_s2 - e_s2_exact) < 1e-10, f"S^2_{N} matrix vs grouped-spectrum E diff {abs(E_s2 - e_s2_exact)}")
        l2_block = ev_perp[4:9] if N in (3, 4) else ev_perp[:5]
        _check(float(np.max(np.abs(l2_block - l2_block[0]))) < 1e-10, f"S^2_{N} 5-fold L=2 degeneracy broken")

        pos_evs = ev_perp[ev_perp > 1e-5]
        row = {
            "N": N,
            "r_star": r_s,
            "E_norm_S2": E_s2,
            "grad_inf_4D": ginf,
            "inertia": [n_neg, n_zero, n_pos],
            "n_neg": n_neg,
            "n_zero": n_zero,
            "n_pos": n_pos,
            "n_neg_in_Cl12_8_axes": 8 * n_neg,
            "goldstone_rank": rk_gold,
            "goldstone_residual_frob": gold_res,
            "ward_identity_max_err": ward_s2_err,
            "ev_min": float(ev_perp[0]),
            "min_non_goldstone_ev": float(ev_phys[0]),
            "min_pos_ev": float(pos_evs[0]),
            "H_I_min": float(ev_I[0]),
            "H_II_min_overall": float(ev_II[0]),
            "H_II_min_non_goldstone": float(ev_II_phys[0]),
            "fd_frob_err_Cl12_axis8": None,
            "fd_frob_err_Cl12_axis12": None,
            "max_abs_occupied_transverse_Cl12": None,
            "max_abs_cross_transverse_Cl12": None,
            "eigenvalues": [float(v) for v in ev_perp],
        }
        s2_rows.append(row)
        print(
            f"  S^2_{N}: E={E_s2:.6f}, inertia=({n_neg:2d},{n_zero},{n_pos:2d}), "
            f"min_phys={ev_phys[0]:+.6f}, H_I_min={ev_I[0]:+.4f}, H_II_phys_min={ev_II_phys[0]:+.4f}"
        )

    _check(
        s2_rows[0]["n_neg"] == 0 and s2_rows[1]["n_neg"] == 0,
        "Expected S^2_3 and S^2_4 to be locally transversely stable (n_neg == 0)",
    )
    _check(
        all(r["n_neg"] >= 5 and r["min_non_goldstone_ev"] < -2.0 for r in s2_rows if r["N"] >= 5),
        "Expected tested S^2_N (N = 5..8) to carry >= 5 transverse tachyons per extra axis",
    )

    print("\n=== SECTION 2B: Transverse Hessian H_perp on 5-Seed 4-Matrix Minima / 4D Phase III Crystals (N = 4..10) ===")
    cryst_rows = []
    crystals_4d = {}
    for N in [4, 5, 6, 7, 8, 9, 10]:
        mdl4 = SelfModularModel2k(2, N)
        best_E = np.inf
        best_x = None
        best_gi = np.inf
        for seed in [1, 2, 3, 4, 5]:
            x0 = np.random.default_rng(seed).standard_normal(mdl4.ncoord) * 0.25
            xs, Es, gi, _, _ = certified_lbfgs(
                mdl4, x0, maxiter=1200, stage_gtols=(1e-7, 5e-7, 9e-7), gtol_target=1e-6
            )
            if gi < 1e-6 and Es < best_E:
                best_E = Es
                best_x = xs
                best_gi = gi
        _check(best_x is not None, f"No certified 4-matrix minimum found at N={N}")
        H4_c = trace_center_matrices(mdl4.unpack(best_x))
        crystals_4d[N] = H4_c
        G4 = np.einsum("mij,nji->mn", H4_c, H4_c).real
        g_eigs = np.maximum(np.sort(la.eigvalsh(G4))[::-1], 0.0)
        gram_rank = int(np.sum(g_eigs > 1e-4 * g_eigs[0]))
        lam4_over_lam1 = float(g_eigs[3] / g_eigs[0])

        H_perp, H_I, H_II = analytic_transverse_hessian_from_4matrix(H4_c)
        ev_perp = np.sort(la.eigvalsh(H_perp))
        ev_I = np.sort(la.eigvalsh(H_I))
        ev_II = np.sort(la.eigvalsh(H_II))
        rk_gold, gold_res, ev_phys, ev_II_phys = goldstone_nullspace_diagnostics(H4_c, H_perp, H_II)
        xc_4d = mdl4.pack(H4_c)
        _, gc_4d, _ = mdl4.eval(xc_4d, count_activation=False)
        n2_c = N * N
        ward_cryst_err = max(
            float(la.norm(H_perp @ xc_4d[mu * n2_c : (mu + 1) * n2_c] - gc_4d[mu * n2_c : (mu + 1) * n2_c]))
            for mu in range(4)
        )

        n_neg = int(np.sum(ev_perp < -1e-5))
        n_zero = int(np.sum(np.abs(ev_perp) <= 1e-5))
        n_pos = int(np.sum(ev_perp > 1e-5))
        expected_zero = 4 if N == 4 else 5
        _check(n_neg + n_zero + n_pos == N * N, f"4D crystal N={N} inertia count mismatch")
        _check(
            gram_rank == expected_zero - 1 and rk_gold == expected_zero and n_zero == expected_zero,
            f"N={N} Goldstone count mismatch: gram_rank={gram_rank}, rk_gold={rk_gold}, n_zero={n_zero}",
        )
        _check(ward_cryst_err < 1e-9, f"N={N} crystal Ward identity error {ward_cryst_err} >= 1e-9")
        _check(gold_res < 5e-6, f"N={N} Goldstone residual {gold_res} >= 5e-6")
        _check(float(ev_I[0]) < -15.0 and float(ev_II_phys[0]) > 4.0, f"N={N} H_I/H_II decomposition check failed")

        fd_err_ax8 = None
        fd_err_ax12 = None
        max_occ_mix = None
        max_cross_mix = None
        if N in (4, 5):
            H_fd8, occ8, cr8 = fd_transverse_hessian_in_2k(H4_c, 6, axis_idx=7)
            H_fd12, occ12, cr12 = fd_transverse_hessian_in_2k(H4_c, 6, axis_idx=11)
            fd_err_ax8 = float(la.norm(H_perp - H_fd8))
            fd_err_ax12 = float(la.norm(H_perp - H_fd12))
            max_occ_mix = max(occ8, occ12)
            max_cross_mix = max(cr8, cr12)
            _check(fd_err_ax8 < 1e-7 and fd_err_ax12 < 1e-7, f"Crystal N={N} Cl_12 FD err: {fd_err_ax8}, {fd_err_ax12}")
            _check(
                max_occ_mix < 1e-7 and max_cross_mix < 1e-7,
                f"Crystal N={N} Cl_12 mixed block non-zero: occ={max_occ_mix}, cross={max_cross_mix}",
            )

        pos_evs = ev_perp[ev_perp > 1e-5]
        neg_evs = [float(v) for v in ev_perp[ev_perp < -1e-5]]
        row = {
            "N": N,
            "geometry_type": "rank3_S2_4_collapse" if N == 4 else "rank4_PhaseIII_crystal",
            "E_norm_4D": best_E,
            "grad_inf_4D": best_gi,
            "gram_rank_1e4": gram_rank,
            "lam4_over_lam1": lam4_over_lam1,
            "goldstone_rank": rk_gold,
            "goldstone_residual_frob": gold_res,
            "ward_identity_max_err": ward_cryst_err,
            "inertia": [n_neg, n_zero, n_pos],
            "n_neg_per_extra_axis": n_neg,
            "n_neg_in_Cl12_8_axes": 8 * n_neg,
            "n_zero": n_zero,
            "n_pos": n_pos,
            "ev_min": float(ev_perp[0]),
            "min_non_goldstone_ev": float(ev_phys[0]),
            "min_pos_ev": float(pos_evs[0]),
            "H_I_min": float(ev_I[0]),
            "H_II_min_non_goldstone": float(ev_II_phys[0]),
            "fd_frob_err_Cl12_axis8": fd_err_ax8,
            "fd_frob_err_Cl12_axis12": fd_err_ax12,
            "max_abs_occupied_transverse_Cl12": max_occ_mix,
            "max_abs_cross_transverse_Cl12": max_cross_mix,
            "negative_eigenvalues": neg_evs,
        }
        cryst_rows.append(row)
        fd_str = f", FD8={fd_err_ax8:.1e}, FD12={fd_err_ax12:.1e}" if fd_err_ax8 is not None else ""
        print(
            f"  4D Min N={N:2d}: E={best_E:.6f}, l4/l1={lam4_over_lam1:.4f}, inertia=({n_neg:2d},{n_zero},{n_pos:2d}) "
            f"[Cl_12 n_neg={8*n_neg:2d}], min_phys={ev_phys[0]:+.6f}, gold_res={gold_res:.1e}{fd_str}"
        )

    _check(cryst_rows[0]["n_neg_per_extra_axis"] == 0, "Expected N=4 4-matrix minimum (S^2_4) to have n_neg == 0")
    _check(
        all(r["n_neg_per_extra_axis"] >= 3 and r["ev_min"] < -3.0 for r in cryst_rows if r["N"] >= 5),
        "Expected all tested N = 5..10 rank-4 Phase III crystals to have >= 3 transverse tachyons per extra axis",
    )

    print("\n=== SECTION 2C: Direct Cl_12 Cross-Term {D_0, V_nu}, Ward Identity, & O(8) Equivariance ===")
    cl12_algebraic_checks = verify_curvature_crossterm_and_cl12_equivariance(s2_configs[3], crystals_4d[5])
    s2_rows[0]["fd_frob_err_Cl12_axis8"] = cl12_algebraic_checks["Cl12_S2_3_axis8_fd_frob_err"]
    s2_rows[0]["fd_frob_err_Cl12_axis12"] = cl12_algebraic_checks["Cl12_S2_3_axis12_fd_frob_err"]
    s2_rows[0]["max_abs_occupied_transverse_Cl12"] = cl12_algebraic_checks["Cl12_S2_3_max_occupied_transverse_entry"]
    s2_rows[0]["max_abs_cross_transverse_Cl12"] = cl12_algebraic_checks["Cl12_S2_3_max_cross_transverse_entry"]

    # Verify strict 4D crystal lowering below S^2_N across N = 5..8 and exact match at N = 4
    s2_by_N = {r["N"]: r for r in s2_rows}
    _check(abs(cryst_rows[0]["E_norm_4D"] - s2_by_N[4]["E_norm_S2"]) < 1e-9, "N=4 4-matrix min vs S^2_4 mismatch")
    expected_cryst_inertias = {
        4: [0, 4, 12],
        5: [3, 5, 17],
        6: [4, 5, 27],
        7: [7, 5, 37],
        8: [9, 5, 50],
        9: [12, 5, 64],
        10: [12, 5, 83],
    }
    for cr in cryst_rows:
        _check(cr["inertia"] == expected_cryst_inertias[cr["N"]], f"Unexpected inertia at N={cr['N']}: {cr['inertia']}")
        if cr["N"] in (5, 6, 7, 8):
            _check(cr["E_norm_4D"] < s2_by_N[cr["N"]]["E_norm_S2"] - 0.05, f"4D crystal did not beat S^2_{cr['N']}")
    print(
        f"  ||{{D_0, V_12}}||_F^2 (S^2_3) = {cl12_algebraic_checks['Cl12_S2_3_crossterm_and_DK_split'][1]['frob_norm_sq_D0_Vnu']:.4f}, "
        f"Ward rel_err <= {fmt_up(cl12_algebraic_checks['nonstationary_grassmannian_ward_identity_rel_err'])}, "
        f"O(8) err <= {fmt_up(cl12_algebraic_checks['Cl12_O8_action_equivariance_max_diff'])}"
    )

    print("\n=== SECTION 2D: IR Regulator Sensitivity (delta^2 in {0.02, 0.005, 0.001}) on N = 5, 6 4D Crystals ===")
    d2_sens = []
    for N in [5, 6]:
        for d2 in [0.02, 0.005, 0.001]:
            mdl4 = SelfModularModel2k(2, N, d2=d2)
            best_E, best_x = np.inf, None
            for sd in [1, 2, 3, 4]:
                x0 = np.random.default_rng(sd).standard_normal(mdl4.ncoord) * 0.25
                xs, Es, gi, _, _ = certified_lbfgs(
                    mdl4, x0, maxiter=1000, stage_gtols=(1e-7, 5e-7, 9e-7), gtol_target=1e-6
                )
                if gi < 1e-6 and Es < best_E:
                    best_E, best_x = Es, xs
            _check(best_x is not None, f"Failed 4D crystal optimization at N={N}, d2={d2}")
            H4_d = trace_center_matrices(mdl4.unpack(best_x))
            G4 = np.einsum("mij,nji->mn", H4_d, H4_d).real
            ge = np.maximum(np.sort(la.eigvalsh(G4))[::-1], 0.0)
            Hp, _, HII = analytic_transverse_hessian_from_4matrix(H4_d, d2=d2)
            evp = np.sort(la.eigvalsh(Hp))
            rk_g, g_res, ev_ph, _ = goldstone_nullspace_diagnostics(H4_d, Hp, HII)
            n_neg = int(np.sum(evp < -1e-5))
            n_zero = int(np.sum(np.abs(evp) <= 1e-5))
            n_pos = int(np.sum(evp > 1e-5))
            _check(n_zero == 5 and rk_g == 5 and g_res < 5e-6, f"Goldstone check failed at N={N}, d2={d2}: {g_res}")
            d2_sens.append(
                {
                    "N": N,
                    "delta2": d2,
                    "E_norm_4D": best_E,
                    "lam4_over_lam1": float(ge[3] / ge[0]),
                    "inertia": [n_neg, n_zero, n_pos],
                    "n_neg": n_neg,
                    "n_zero": n_zero,
                    "n_pos": n_pos,
                    "ev_min": float(evp[0]),
                    "min_non_goldstone_ev": float(ev_ph[0]),
                }
            )
            print(
                f"  N={N} d2={d2:<5}: E_4D={best_E:.6f}, l4/l1={ge[3]/ge[0]:.4f}, "
                f"inertia=({n_neg:2d},{n_zero},{n_pos:2d}), min_phys={ev_ph[0]:+.6f}"
            )

    # Verify trace-centering consistency between Table 2B and Table 2D at d2 = 0.005
    for N_chk in (5, 6):
        r_2b = next(r for r in cryst_rows if r["N"] == N_chk)
        r_2d = next(r for r in d2_sens if r["N"] == N_chk and r["delta2"] == 0.005)
        _check(
            abs(r_2b["lam4_over_lam1"] - r_2d["lam4_over_lam1"]) < 1e-7,
            f"lam4/lam1 mismatch between 2B and 2D at N={N_chk}",
        )

    return (
        {
            "goldstone_scope_note": (
                "By the exact SO(2k) Grassmannian Ward identity H_perp[h^{(4)}](h_mu) = grad_{h_mu} S_norm^{(2)}(h^{(4)}) "
                "together with center translation invariance H_perp(I_N) = 0, the subspace G(h^{(4)}) = "
                "span_R{I_N, h_1, h_2, h_3, h_4} lies inside ker H_perp for every stationary 4-matrix background, "
                "giving the exact algebraic lower bound dim ker H_perp >= dim G(h^{(4)}) = 1 + rank(G^{(4)}). "
                "Exact saturation without accidental extra null modes is verified numerically across all tested "
                "backgrounds here: n_zero == 4 on tested rank-3 fuzzy 2-spheres S^2_N (N = 3..8, including the N = 4 "
                "5-seed 4-matrix minimum, which collapses to S^2_4) and n_zero == 5 on tested rank-4 Phase III "
                "crystals (N = 5..10)."
            ),
            "cl12_crossterm_ward_and_o8_equivariance": cl12_algebraic_checks,
            "S2_N_transverse_hessian_N3_to_N8": s2_rows,
            "PhaseIII_4D_crystals_N4_to_N10": cryst_rows,
            "delta2_regulator_sensitivity_N5_N6": d2_sens,
        },
        crystals_4d,
    )


# =============================================================================
# 3. Direct Unconstrained Cl_{2k} Sweep (k = 1..6) & Higher-D Seeded Collapse
# =============================================================================

def radial_optimize_seed(model, H_seed):
    """
    Exact 1-shot spectral radial optimization: because B(r H_seed)^+ B(r H_seed) = r^2 B_1^+ B_1,
    diagonalizing B_1^+ B_1 once reduces 1D radial minimization to O(1) scalar evaluations!
    """
    B1 = model.build_B(H_seed)
    w1 = np.maximum(la.eigvalsh(B1.conj().T @ B1), 0.0)
    opt = spo.minimize_scalar(
        lambda r: 2.0 * float(np.sum(model.potential((r * r) * w1, count_activation=False)[0])),
        bounds=(1e-3, 3.0),
        method="bounded",
        options={"xatol": 1e-14},
    )
    r_s = float(opt.x)
    H_rad = r_s * H_seed
    x_rad = model.pack(H_rad)
    E_rad, g_rad, _ = model.eval(x_rad, count_activation=True)
    return r_s, H_rad, x_rad, float(E_rad), float(np.max(np.abs(g_rad)))


def gell_mann_su3():
    gm = []
    for i in range(3):
        for j in range(i + 1, 3):
            A = np.zeros((3, 3), dtype=np.complex128)
            A[i, j] = 1.0
            A[j, i] = 1.0
            gm.append(A)
            B = np.zeros((3, 3), dtype=np.complex128)
            B[i, j] = -1.0j
            B[j, i] = 1.0j
            gm.append(B)
    gm.append(np.diag([1.0, -1.0, 0.0]).astype(np.complex128))
    gm.append((np.diag([1.0, 1.0, -2.0]) / math.sqrt(3.0)).astype(np.complex128))
    return np.array(gm)


def fuzzy_s4_n4():
    """Spin(5) 4x4 Dirac gamma matrices defining fuzzy S^4 at n = 1 (N = 4)."""
    return np.array([np.kron(SX, I2), np.kron(SY, I2), np.kron(SZ, SX), np.kron(SZ, SY), np.kron(SZ, SZ)])


def fuzzy_s2xs2_n4():
    J2 = su2_gens(2)
    return np.array(
        [
            np.kron(J2[0], I2),
            np.kron(J2[1], I2),
            np.kron(J2[2], I2),
            np.kron(I2, J2[0]),
            np.kron(I2, J2[1]),
            np.kron(I2, J2[2]),
        ]
    )


def so5_ten_gens_n5():
    gens = []
    for a in range(5):
        for b in range(a + 1, 5):
            L = np.zeros((5, 5), dtype=np.complex128)
            L[a, b] = -1.0j
            L[b, a] = 1.0j
            gens.append(L)
    return np.array(gens)


def verify_section3_unconstrained_and_seeded(crystals_4d, s2_rows_sec2):
    """
    1. Multi-seed unconstrained L-BFGS-B across the complete 24-cell grid N in {2,3,4,5} x k in {1..6}
       (reporting best-of-seed certified stationary points).
    2. Direct N = 5 transverse tachyon condensation from certified 4D Phase III crystal into Cl_12.
    3. Direct N = 4 delta^2 in {0.02, 0.005, 0.001} x k in {2, 4, 6} scan.
    4. Seeded higher-D fuzzy geometries (CP^2, S^4 Spin(5), S^2_2 x S^2_2, SO(5) 10-mat,
       S^2_3 x S^2_2, S^6 Spin(7), and (S^2_2)^3) with direct Cl_12 verification.
    """
    print("\n=== SECTION 3A: Multi-Seed Unconstrained Sweep Across Complete 24-Cell Grid (N=2..5, k=1..6) ===")
    sweep_table = {}
    cached_n4_base = {}
    for N, seeds_default, maxit in [
        (2, [1, 2, 3, 4], 400),
        (3, [1, 2, 3, 4], 450),
        (4, [1, 2, 3, 4], 450),
        (5, [1, 2, 3], 400),
    ]:
        print(f"\n--- N = {N} (max traceless matrix rank N^2 - 1 = {N * N - 1}) ---")
        n_rows = []
        for k in [1, 2, 3, 4, 5, 6]:
            tk = time.perf_counter()
            mdl = SelfModularModel2k(k, N)
            if N == 5 and k == 6:
                sds_use = [1, 2]
            elif N == 4 and k == 6:
                sds_use = [1, 2, 3]
            else:
                sds_use = seeds_default
            best_rec = None
            per_seed_summary = []
            for sd in sds_use:
                x0 = np.random.default_rng(1000 * k + 10 * N + sd).standard_normal(mdl.ncoord) * 0.25
                st_sw = (4e-7, 8e-7) if k == 6 else ((3e-7, 8e-7) if k == 5 else (2e-7, 7e-7))
                xs, _, _, _, nit = certified_lbfgs(mdl, x0, maxiter=maxit, stage_gtols=st_sw)
                rec = analyze_config(mdl, xs)
                _check(rec["grad_inf"] < 1e-6, f"Unconstrained (N={N}, k={k}, seed={sd}) grad_inf={rec['grad_inf']}")
                per_seed_summary.append(
                    {
                        "seed": sd,
                        "E_norm": rec["E_norm"],
                        "grad_inf": rec["grad_inf"],
                        "gram_rank_1e4": rec["gram_rank_1e4"],
                        "ker_DK_over_2k": rec["ker_DK_over_2k"],
                        "nit": nit,
                    }
                )
                if best_rec is None or rec["E_norm"] < best_rec["E_norm"]:
                    best_rec = rec
            best_rec["seed_ranks_1e4"] = [s["gram_rank_1e4"] for s in per_seed_summary]
            best_rec["seed_runs"] = per_seed_summary
            n_rows.append(best_rec)
            if N == 4 and k in (2, 4, 6):
                cached_n4_base[k] = dict(best_rec)
            print(
                f"  k={k} (d={2*k:2d}): E_norm={best_rec['E_norm']:.6f}, E_tot={best_rec['E_tot']:9.3f}, "
                f"E_tot/DOF={best_rec['E_tot_per_bosonic_dof']:.5f}, |g|={best_rec['grad_inf']:.1e}, "
                f"rank={best_rec['gram_rank_1e4']:2d} (seeds:{best_rec['seed_ranks_1e4']}), "
                f"ker/2^k={best_rec['ker_DK_over_2k']:.1f} [{time.perf_counter() - tk:.1f}s]"
            )
        sweep_table[f"N={N}"] = n_rows

    # Verify k = 1 single-complex-matrix centralizer zero-mode excess (dim_C Z(h_1 - i h_2) >= N => ker_DK / 2^1 == N > 1,
    # realized by noncommuting rank-2 S^2_2 at N = 2 and commuting rank-2 Hermitian pairs at N = 3..5) and higher action than k = 2
    for N in [2, 3, 4, 5]:
        rows_N = sweep_table[f"N={N}"]
        r_k1 = rows_N[0]
        r_k2 = rows_N[1]
        _check(abs(r_k1["ker_DK_over_2k"] - float(N)) < 1e-12, f"N={N}, k=1 expected ker/2 == {N}")
        _check(r_k1["E_norm"] > r_k2["E_norm"], f"N={N}: expected k=1 E_norm > k=2 E_norm")
        for r_k in rows_N[1:]:
            _check(abs(r_k["ker_DK_over_2k"] - 1.0) < 1e-12, f"N={N}, k={r_k['k']} expected ker/2^k == 1")
            _check(r_k["E_norm"] > 0.0, f"N={N}, k={r_k['k']} expected E_norm > 0")

    print("\n=== SECTION 3B: N = 5 Direct Transverse Tachyon Condensation from 4D Crystal into Cl_12 ===")
    mdl12_5 = SelfModularModel2k(6, 5)
    H12_start = np.zeros((12, 5, 5), dtype=np.complex128)
    H12_start[:4] = crystals_4d[5]
    x_emb5 = mdl12_5.pack(H12_start)
    E_emb5, g_emb5, _ = mdl12_5.eval(x_emb5)
    _check(
        float(np.max(np.abs(g_emb5))) < 1e-6 and float(np.max(np.abs(g_emb5[4 * 25 :]))) < 1e-12,
        f"Embedded N=5 4D crystal not stationary in Cl_12: {np.max(np.abs(g_emb5))}",
    )
    noise5 = np.random.default_rng(20261225).standard_normal(mdl12_5.ncoord) * 1e-2
    noise5[: 4 * 25] = 0.0  # perturb ONLY transverse axes 5..12
    x_cond5, _, _, _, _ = certified_lbfgs(mdl12_5, x_emb5 + noise5, maxiter=400, stage_gtols=(4e-7, 8e-7))
    rec_cond5 = analyze_config(mdl12_5, x_cond5)
    dE_cond5 = rec_cond5["E_norm"] - float(E_emb5)
    _check(
        rec_cond5["grad_inf"] < 1e-6
        and dE_cond5 < -0.05
        and rec_cond5["gram_rank_1e4"] == 5
        and abs(rec_cond5["E_norm"] - sweep_table["N=5"][2]["E_norm"]) < 1e-6,
        "N=5 tachyon condensation check failed",
    )
    print(
        f"  Embedded 4D Crystal in Cl_12: E_norm={E_emb5:.6f} (rank 4) -> "
        f"Condensed: E_norm={rec_cond5['E_norm']:.6f} (dE={dE_cond5:+.6f}, rank={rec_cond5['gram_rank_1e4']})"
    )

    print("\n=== SECTION 3C: N = 4 Direct Cl_12 vs Cl_8 vs Cl_4 Scan Across delta^2 in {0.02, 0.005, 0.001} ===")
    n4_d2_scan = []
    for d2 in [0.02, 0.005, 0.001]:
        for k in [2, 4, 6]:
            if d2 == 0.005:
                best = dict(cached_n4_base[k])
                best.pop("seed_runs", None)
                best.pop("seed_ranks_1e4", None)
            else:
                m = SelfModularModel2k(k, 4, d2=d2)
                best = None
                st_3c = (4e-7, 8e-7) if k == 6 else (2e-7, 7e-7)
                maxit_3c = 300 if k == 6 else 400
                for sd in ([1, 2] if k == 6 else [1, 2, 3]):
                    x0 = np.random.default_rng(700 + 10 * k + sd).standard_normal(m.ncoord) * 0.25
                    xs, _, _, _, _ = certified_lbfgs(m, x0, maxiter=maxit_3c, stage_gtols=st_3c)
                    rec = analyze_config(m, xs)
                    _check(rec["grad_inf"] < 1e-6, f"N=4 d2={d2} k={k} grad_inf={rec['grad_inf']}")
                    if best is None or rec["E_norm"] < best["E_norm"]:
                        best = rec
            best["delta2"] = d2
            n4_d2_scan.append(best)
            print(
                f"  N=4 d2={d2:<5} k={k} (d={2*k:2d}): E_norm={best['E_norm']:.6f}, "
                f"E_tot={best['E_tot']:8.3f}, E_tot/DOF={best['E_tot_per_bosonic_dof']:.5f}, rank={best['gram_rank_1e4']:2d}"
            )

    print("\n=== SECTION 3D: Seeded Higher-Dimensional Fuzzy Geometries (with Direct Cl_12 Cross-Checks) ===")
    seeded_out = {}
    direct_cl12_cases = [
        ("N=3_fuzzy_CP2_8mat", 3, 6, gell_mann_su3()),
        ("N=4_fuzzy_S4_5mat_Spin5", 4, 6, fuzzy_s4_n4()),
        ("N=4_fuzzy_S2xS2_6mat_Cl12", 4, 6, fuzzy_s2xs2_n4()),
        ("N=4_fuzzy_S2xS2_6mat_minimal_Cl6", 4, 3, fuzzy_s2xs2_n4()),
        ("N=5_SO5_vector_10mat", 5, 6, so5_ten_gens_n5()),
    ]
    for name, N_s, k_s, mats_sub in direct_cl12_cases:
        mdl = SelfModularModel2k(k_s, N_s)
        H_seed = np.zeros((2 * k_s, N_s, N_s), dtype=np.complex128)
        H_seed[: len(mats_sub)] = mats_sub
        r_s, _, x_rad, E_rad, g_rad = radial_optimize_seed(mdl, H_seed)
        rec_rad = analyze_config(mdl, x_rad)
        noise = np.random.default_rng(999).standard_normal(mdl.ncoord) * 1e-3
        if name == "N=4_fuzzy_S4_5mat_Spin5":
            st_gtols, maxit_sd = (2e-7, 7e-7), 400
        elif name == "N=5_SO5_vector_10mat":
            st_gtols, maxit_sd = (5e-7,), 160
        else:
            st_gtols, maxit_sd = (4e-7, 8e-7), 300
        x_rel, _, _, _, _ = certified_lbfgs(mdl, x_rad + noise, maxiter=maxit_sd, stage_gtols=st_gtols)
        rec_rel = analyze_config(mdl, x_rel)
        _check(rec_rel["grad_inf"] < 1e-6, f"{name} relaxed grad_inf={rec_rel['grad_inf']}")
        seeded_out[name] = {
            "r_star": r_s,
            "radial_stationary": rec_rad,
            "relaxed_from_1e3_noise": rec_rel,
        }
        print(
            f"  {name}: radial E_norm={E_rad:.6f} (rank={rec_rad['gram_rank_1e4']}, ker/2^k={rec_rad['ker_DK_over_2k']:.1f}) "
            f"-> relaxed E_norm={rec_rel['E_norm']:.6f} (rank={rec_rel['gram_rank_1e4']}, ker/2^k={rec_rel['ker_DK_over_2k']:.1f})"
        )

    # Verify fuzzy S^4 (Spin(5), N=4): exact ker/2^6 = 6 and spontaneous collapse to 6-matrix S^2_2 x S^2_2 at 8.221491!
    s4_rec = seeded_out["N=4_fuzzy_S4_5mat_Spin5"]
    s2xs2_rec = seeded_out["N=4_fuzzy_S2xS2_6mat_Cl12"]
    _check(abs(s4_rec["radial_stationary"]["ker_DK_over_2k"] - 6.0) < 1e-12, "Fuzzy S^4 expected ker/2^k == 6")
    _check(
        s4_rec["relaxed_from_1e3_noise"]["gram_rank_1e4"] == 6
        and abs(s4_rec["relaxed_from_1e3_noise"]["ker_DK_over_2k"] - 1.0) < 1e-12
        and abs(s4_rec["relaxed_from_1e3_noise"]["E_norm"] - s2xs2_rec["radial_stationary"]["E_norm"]) < 1e-7,
        "Fuzzy S^4 failed to collapse spontaneously onto 6-matrix S^2_2 x S^2_2",
    )

    # Larger-N seeded higher-D geometries (N=6 S^2_3 x S^2_2, N=8 fuzzy S^6 Spin(7), N=8 (S^2_2)^3)
    # evaluated in minimal Cl_{2m} AND directly cross-checked in Cl_12 (k=6)!
    J3 = su2_gens(3)
    J2 = su2_gens(2)
    I3 = np.eye(3, dtype=np.complex128)
    s23_x_s22 = np.array(
        [
            np.kron(J3[0], I2),
            np.kron(J3[1], I2),
            np.kron(J3[2], I2),
            np.kron(I3, J2[0]),
            np.kron(I3, J2[1]),
            np.kron(I3, J2[2]),
        ]
    )
    mdl_n6_k3 = SelfModularModel2k(3, 6)
    r6, _, x_r6, E_r6, _ = radial_optimize_seed(mdl_n6_k3, s23_x_s22)
    rec_r6 = analyze_config(mdl_n6_k3, x_r6)
    x_rel6, _, _, _, _ = certified_lbfgs(
        mdl_n6_k3, x_r6 + np.random.default_rng(888).standard_normal(mdl_n6_k3.ncoord) * 1e-3, maxiter=450
    )
    rec_rel6 = analyze_config(mdl_n6_k3, x_rel6)
    _check(rec_rel6["grad_inf"] < 1e-6 and rec_rel6["gram_rank_1e4"] == 6, "N=6 S^2_3 x S^2_2 relaxation failed")
    # Direct single-point verification in Cl_12 (k=6, N=6)
    mdl_n6_k6 = SelfModularModel2k(6, 6)
    H12_n6 = np.zeros((12, 6, 6), dtype=np.complex128)
    H12_n6[:6] = trace_center_matrices(mdl_n6_k3.unpack(x_rel6))
    rec_rel6_cl12 = analyze_config(mdl_n6_k6, mdl_n6_k6.pack(H12_n6))
    cl12_diff_n6 = abs(rec_rel6_cl12["E_norm"] - rec_rel6["E_norm"])
    _check(cl12_diff_n6 < 1e-12 and rec_rel6_cl12["grad_inf"] < 1e-6, f"N=6 Cl_12 check failed: {cl12_diff_n6}")
    seeded_out["N=6_fuzzy_S2_3xS2_2_6mat"] = {
        "r_star_equal_radius": r6,
        "radial_Cl6": rec_r6,
        "relaxed_Cl6": rec_rel6,
        "relaxed_Cl12_direct": rec_rel6_cl12,
        "Cl12_vs_Cl6_E_norm_abs_diff": cl12_diff_n6,
    }
    print(
        f"  N=6_fuzzy_S2_3xS2_2_6mat: relaxed E_norm={rec_rel6['E_norm']:.6f} "
        f"(E_tot[k=3]={rec_rel6['E_tot']:.3f}, E_tot[k=6]={rec_rel6_cl12['E_tot']:.3f}, |dE_Cl12|={cl12_diff_n6:.1e})"
    )

    # N = 8 fuzzy S^6 (Spin(7), 7 matrices): Cl_8 radial + relaxation instability check + direct Cl_12 check
    cl3 = build_cl2k(3)
    cl7_mats = np.array(cl3["gammas"] + [cl3["gamma_chi"]])
    mdl_n8_k4 = SelfModularModel2k(4, 8)
    H_s6 = np.zeros((8, 8, 8), dtype=np.complex128)
    H_s6[:7] = cl7_mats
    r_s6, _, x_s6, E_s6, _ = radial_optimize_seed(mdl_n8_k4, H_s6)
    rec_s6 = analyze_config(mdl_n8_k4, x_s6)
    _check(abs(rec_s6["ker_DK_over_2k"] - 15.0) < 1e-12, f"Fuzzy S^6 expected ker/2^k == 15, got {rec_s6['ker_DK_over_2k']}")
    # Bounded L-BFGS descent check (maxiter = 50) from 1e-3 perturbation in Cl_8 proving dynamic instability of fuzzy S^6
    x_s6_pert = x_s6 + np.random.default_rng(777).standard_normal(mdl_n8_k4.ncoord) * 1e-3
    x_s6_desc, _, _, _, nit_s6 = certified_lbfgs(mdl_n8_k4, x_s6_pert, maxiter=50, stage_gtols=(1e-6,), gtol_target=1e-5)
    rec_s6_desc = analyze_config(mdl_n8_k4, x_s6_desc)
    _check(1 <= nit_s6 <= 50, f"Unexpected bounded L-BFGS iteration count on fuzzy S^6: {nit_s6}")
    _check(
        rec_s6_desc["E_norm"] < E_s6 - 10.0 and rec_s6_desc["ker_DK_over_2k"] < 15.0,
        f"Expected fuzzy S^6 to lose zero-mode excess under perturbation, got E={rec_s6_desc['E_norm']}",
    )
    # Direct single-point verification in Cl_12 (k=6, N=8)
    mdl_n8_k6 = SelfModularModel2k(6, 8)
    H12_s6 = np.zeros((12, 8, 8), dtype=np.complex128)
    H12_s6[:7] = r_s6 * cl7_mats
    rec_s6_cl12 = analyze_config(mdl_n8_k6, mdl_n8_k6.pack(H12_s6))
    cl12_diff_s6 = abs(rec_s6_cl12["E_norm"] - rec_s6["E_norm"])
    _check(
        cl12_diff_s6 < 1e-11 and rec_s6_cl12["ker_DK"] == 15 * 64,
        f"Fuzzy S^6 Cl_12 direct check failed: diff={cl12_diff_s6}, ker={rec_s6_cl12['ker_DK']}",
    )
    seeded_out["N=8_fuzzy_S6_Spin7_7mat"] = {
        "r_star": r_s6,
        "radial_stationary_Cl8": rec_s6,
        "radial_stationary_Cl12_direct": rec_s6_cl12,
        "Cl12_vs_Cl8_E_norm_abs_diff": cl12_diff_s6,
        "perturbed_max50iter_descent_Cl8": rec_s6_desc,
        "executed_lbfgs_nit": nit_s6,
        "dE_norm_after_bounded_descent": rec_s6_desc["E_norm"] - E_s6,
    }
    print(
        f"  N=8_fuzzy_S6_Spin7_7mat: radial E_norm={E_s6:.6f} (ker/2^k={rec_s6['ker_DK_over_2k']:.1f}, "
        f"Cl_12 ker={rec_s6_cl12['ker_DK']}) -> {nit_s6}-iter bounded descent E_norm={rec_s6_desc['E_norm']:.6f} "
        f"(ker/2^k={rec_s6_desc['ker_DK_over_2k']:.1f})"
    )

    # N = 8 minimal-kernel (ker D_K / 2^k = 1) triple sphere product (S^2_2)^3 (9 matrices): exact radial root + Cl_10 & Cl_12 direct checks
    s2_cubed = np.array(
        [
            kron_list([J2[0], I2, I2]),
            kron_list([J2[1], I2, I2]),
            kron_list([J2[2], I2, I2]),
            kron_list([I2, J2[0], I2]),
            kron_list([I2, J2[1], I2]),
            kron_list([I2, J2[2], I2]),
            kron_list([I2, I2, J2[0]]),
            kron_list([I2, I2, J2[1]]),
            kron_list([I2, I2, J2[2]]),
        ]
    )
    # Solve exact 1D radial stationarity from exact product spectrum (0.1 ms) and verify full matrix gradient < 1e-12!
    r_s2c = exact_product_s2_power_action(m=2, p_factors=3)[0]
    mdl_n8_k5 = SelfModularModel2k(5, 8)
    H10_s2c = np.zeros((10, 8, 8), dtype=np.complex128)
    H10_s2c[:9] = r_s2c * s2_cubed
    rec_s2c_cl10 = analyze_config(mdl_n8_k5, mdl_n8_k5.pack(H10_s2c))
    H12_s2c = np.zeros((12, 8, 8), dtype=np.complex128)
    H12_s2c[:9] = r_s2c * s2_cubed
    rec_s2c_cl12 = analyze_config(mdl_n8_k6, mdl_n8_k6.pack(H12_s2c))
    cl12_diff_s2c = abs(rec_s2c_cl12["E_norm"] - rec_s2c_cl10["E_norm"])
    _check(
        rec_s2c_cl10["grad_inf"] < 1e-12
        and rec_s2c_cl12["grad_inf"] < 1e-12
        and cl12_diff_s2c < 1e-12
        and abs(rec_s2c_cl12["ker_DK_over_2k"] - 1.0) < 1e-12,
        "N=8 (S^2_2)^3 Cl_10 / Cl_12 check failed",
    )
    seeded_out["N=8_fuzzy_S2xS2xS2_9mat"] = {
        "r_star": r_s2c,
        "radial_stationary_Cl10": rec_s2c_cl10,
        "radial_stationary_Cl12_direct": rec_s2c_cl12,
        "Cl12_vs_Cl10_E_norm_abs_diff": cl12_diff_s2c,
    }
    mdl4_n8 = SelfModularModel2k(2, 8)
    e_tot_n8_4d_ref = 4.0 * mdl4_n8.eval_energy(mdl4_n8.pack(crystals_4d[8]), count_activation=False)
    print(
        f"  N=8_fuzzy_S2xS2xS2_9mat: E_norm={rec_s2c_cl10['E_norm']:.6f}, |g|_Cl12={rec_s2c_cl12['grad_inf']:.1e}, "
        f"E_tot[k=5]={rec_s2c_cl10['E_tot']:.3f}, E_tot[k=6]={rec_s2c_cl12['E_tot']:.3f} "
        f"(vs N=8 4D E_tot={e_tot_n8_4d_ref:.3f})"
    )

    # Verify all remaining headline structural invariants in Section 3A, 3C, and 3D so no corrupted
    # headline table value can ever pass verification:
    for N_s2_collapse in (2, 3):
        _, _, _, _, e_s2_ref, _, _, _, _, _ = exact_product_s2_power_action(N_s2_collapse, p_factors=1)
        for r_cell in sweep_table[f"N={N_s2_collapse}"][1:]:
            _check(
                r_cell["gram_rank_1e4"] == 3 and abs(r_cell["E_norm"] - e_s2_ref) < 1e-8,
                f"N={N_s2_collapse}, k={r_cell['k']} failed to collapse onto rank-3 S^2_{N_s2_collapse}",
            )
    for r_cell in sweep_table["N=4"][1:3]:
        _check(
            r_cell["gram_rank_1e4"] == 3 and abs(r_cell["E_norm"] - sweep_table["N=4"][1]["E_norm"]) < 1e-8,
            f"N=4, k={r_cell['k']} random-seed branch mismatch vs S^2_4",
        )
    for r_cell in sweep_table["N=4"][3:]:
        _check(
            r_cell["gram_rank_1e4"] == 6 and abs(r_cell["E_norm"] - s2xs2_rec["radial_stationary"]["E_norm"]) < 1e-7,
            f"N=4, k={r_cell['k']} failed to match rank-6 S^2_2 x S^2_2",
        )
    _check(
        sweep_table["N=5"][1]["gram_rank_1e4"] == 4
        and abs(sweep_table["N=5"][2]["E_norm"] - sweep_table["N=5"][3]["E_norm"]) < 1e-7
        and sweep_table["N=5"][4]["gram_rank_1e4"] == 8
        and sweep_table["N=5"][5]["gram_rank_1e4"] == 8
        and abs(sweep_table["N=5"][4]["E_norm"] - sweep_table["N=5"][5]["E_norm"]) < 1e-7,
        "N=5 sweep structural invariant check failed",
    )
    for d2_val in (0.02, 0.005, 0.001):
        sub_d2 = [r for r in n4_d2_scan if r["delta2"] == d2_val]
        _check(
            len(sub_d2) == 3
            and sub_d2[1]["gram_rank_1e4"] == 6
            and sub_d2[2]["gram_rank_1e4"] == 6
            and abs(sub_d2[1]["E_norm"] - sub_d2[2]["E_norm"]) < 1e-7
            and sub_d2[0]["E_tot"] < sub_d2[1]["E_tot"] < sub_d2[2]["E_tot"]
            and sub_d2[0]["E_tot_per_bosonic_dof"] < sub_d2[1]["E_tot_per_bosonic_dof"] < sub_d2[2]["E_tot_per_bosonic_dof"],
            f"N=4 delta^2={d2_val} scan invariant failed",
        )
    cp2_rec = seeded_out["N=3_fuzzy_CP2_8mat"]
    so5_rec = seeded_out["N=5_SO5_vector_10mat"]
    _check(
        cp2_rec["radial_stationary"]["gram_rank_1e4"] == 8
        and cp2_rec["relaxed_from_1e3_noise"]["gram_rank_1e4"] == 8
        and abs(cp2_rec["radial_stationary"]["E_norm"] - cp2_rec["relaxed_from_1e3_noise"]["E_norm"]) < 1e-7
        and cp2_rec["relaxed_from_1e3_noise"]["E_norm"] > sweep_table["N=3"][1]["E_norm"] + 0.05,
        "N=3 fuzzy CP^2 metastable invariant check failed",
    )
    _check(
        so5_rec["radial_stationary"]["gram_rank_1e4"] == 10
        and so5_rec["relaxed_from_1e3_noise"]["gram_rank_1e4"] == 10
        and abs(so5_rec["radial_stationary"]["E_norm"] - so5_rec["relaxed_from_1e3_noise"]["E_norm"]) < 1e-6,
        "N=5 10-matrix SO(5) stationary invariant check failed",
    )

    s2xs2_min_cl6 = seeded_out["N=4_fuzzy_S2xS2_6mat_minimal_Cl6"]["relaxed_from_1e3_noise"]
    r_n4_k2 = sweep_table["N=4"][1]
    r_n4_k3 = sweep_table["N=4"][2]
    min_phys_s2_4 = next(r["min_non_goldstone_ev"] for r in s2_rows_sec2 if r["N"] == 4)
    ratio_tot_k3_k2 = s2xs2_min_cl6["E_tot"] / r_n4_k2["E_tot"]
    ratio_dof_k3_k2 = s2xs2_min_cl6["E_tot_per_bosonic_dof"] / r_n4_k2["E_tot_per_bosonic_dof"]

    return {
        "n4_k3_basin_scope_note": (
            f"At N = 4, the 6-matrix product S^2_2 x S^2_2 (E_norm = {s2xs2_min_cl6['E_norm']:.6f}) already embeds into "
            f"k = 3 (Cl_6, d = 6), while {len(r_n4_k3['seed_runs'])} standard Gaussian random seeds at (N = 4, k = 3) "
            f"remain captured by the locally stable S^2_4 attractor (E_norm = {r_n4_k2['E_norm']:.6f}, "
            f"min_phys(H_perp) = {min_phys_s2_4:+.6f}). Even against the seeded S^2_2 x S^2_2 stationary point at k = 3 "
            f"(E_tot = {s2xs2_min_cl6['E_tot']:.6f}, E_tot/DOF = {s2xs2_min_cl6['E_tot_per_bosonic_dof']:.6f}), "
            f"k = 2 (E_tot = {r_n4_k2['E_tot']:.6f}, E_tot/DOF = {r_n4_k2['E_tot_per_bosonic_dof']:.6f}) remains strictly "
            f"favored by {ratio_tot_k3_k2:.4f}x in total action and {ratio_dof_k3_k2:.4f}x per bosonic DOF."
        ),
        "unconstrained_k1_to_k6_sweep": sweep_table,
        "N5_tachyon_condensation_in_Cl12": {
            "E_norm_4D_embedded": float(E_emb5),
            "grad_inf_4D_embedded": float(np.max(np.abs(g_emb5))),
            "dE_norm": dE_cond5,
            "relaxed_in_Cl12": rec_cond5,
        },
        "N4_delta2_scan_k2_k4_k6": n4_d2_scan,
        "seeded_higher_d_geometries": seeded_out,
    }


# =============================================================================
# 4. Exact Positive-Action Domain Check & Species-Lock Theorem for Pillar 2
# =============================================================================

def s2_mult_per_spinor(m):
    """Per-spinor-component eigenvalues u_n = n^2 and multiplicities w_n (sum = m^2) of D_K^2 / r^2 on S^2_m."""
    n = np.arange(m + 1, dtype=np.float64)
    w = 2.0 * n
    w[0] = 1.0
    w[m] = float(m - 1)
    _check(int(round(float(np.sum(w)))) == m * m, f"Multiplicity sum mismatch on S^2_{m}")
    return n * n, w


def exact_product_s2_power_action(m, p_factors=1, alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE):
    """
    Exact discrete stationary action S_norm on the (2*p_factors)-dimensional sphere product
      (S^2_m)^{x p_factors}  of total matrix size N = m^{p_factors}
    (p_factors = 1 -> 2D S^2_N; p_factors = 2 -> 4D S^2_m x S^2_m; p_factors = 3 -> 6D (S^2_m)^3).
    Uses exact pairwise spectral additivity D_K^2 = sum_{j=1}^p D_{S^2_m}^{(j) 2} from anticommuting
    Clifford blocks and commuting tensor-factor adjoint actions.
    """
    N = int(m ** p_factors)
    _check(alpha > 0.0 and cF > 0.0 and d2 > 0.0, f"Parameters must be > 0, got alpha={alpha}, cF={cF}, d2={d2}")
    # As X -> 0^+, stat(X)/X -> (sum_{t^2>0} W t^2) * (1 - N * cF / d2); a positive stationary root exists iff d2 < N * cF
    _check(
        d2 < float(N) * cF,
        f"No positive radial stationary root on (S^2_{m})^{p_factors}: d2={d2} >= N*cF={float(N)*cF}",
    )
    u1, w1 = s2_mult_per_spinor(m)
    U = u1.copy()
    W = w1.copy()
    for _ in range(p_factors - 1):
        U = (U[:, None] + u1[None, :]).ravel()
        W = (W[:, None] * w1[None, :]).ravel()
    u_max = float(p_factors * m * m)
    t2 = U / u_max
    mask = t2 > 0.0
    tcF = alpha * cF
    td2 = alpha * d2

    def stat(X):
        y = X * t2
        eb = np.exp(y - X)
        lhs = float(np.sum(W * y * (1.0 + y) * eb))
        rhs = float(N) * tcF * math.exp(-X) * float(np.sum(W[mask] * y[mask] / (y[mask] + td2)))
        return lhs - rhs

    w_est = float(np.real(lambertw(max(tcF * float(N), 0.1))))
    X_lo = max(1e-6, 0.15 * w_est)
    X_hi = max(4.0, 2.5 * w_est + 4.0)
    for _ in range(64):
        if stat(X_lo) < 0.0:
            break
        X_lo *= 0.25
    for _ in range(64):
        if stat(X_hi) > 0.0:
            break
        X_hi *= 1.5
    _check(
        stat(X_lo) < 0.0 < stat(X_hi),
        f"Failed to bracket radial root on (S^2_{m})^{p_factors}: stat({X_lo})={stat(X_lo)}, stat({X_hi})={stat(X_hi)}",
    )
    X_star = float(spo.brentq(stat, X_lo, X_hi, xtol=1e-15, rtol=1e-15))
    r_star = math.sqrt(X_star / (u_max * alpha))

    y = X_star * t2
    x = y / alpha
    eb = np.exp(y - X_star)
    S_B = (math.exp(X_star) / (float(N) * alpha)) * float(np.sum(W * y * eb))
    S_F_bare = -cF * float(np.sum(W * np.log(x + d2)))
    S_bare = S_B + S_F_bare

    lam_max2 = X_star / alpha
    ref_uv_plus_d2 = lam_max2 + d2
    S_uv_plus_d2 = S_B - cF * float(np.sum(W * np.log((x + d2) / ref_uv_plus_d2)))
    S_uv_lmax2 = S_B - cF * float(np.sum(W * np.log((x + d2) / lam_max2)))

    log_mu_geom = float(np.sum(W * np.log(x + d2))) / float(N * N)
    mu_geom = math.exp(log_mu_geom)
    lambda_crit2 = math.exp(-S_bare / (cF * float(N * N)))

    _check(
        lambda_crit2 < mu_geom < ref_uv_plus_d2,
        f"Positivity bound chain violated on (S^2_{m})^{p_factors}: "
        f"L_crit={lambda_crit2}, mu_geom={mu_geom}, lmax2+d2={ref_uv_plus_d2}",
    )
    _check(S_uv_plus_d2 > 0.0, f"UV-normalized action non-positive on (S^2_{m})^{p_factors}: {S_uv_plus_d2}")
    return r_star, X_star, S_B, S_F_bare, S_bare, S_uv_plus_d2, S_uv_lmax2, lambda_crit2, mu_geom, lam_max2


def compute_analytic_k2_sector_lower_bounds(alpha=ALPHA_BASE, cF=CF_BASE, d2=D2_BASE, lambda_ref2=1.0):
    """
    Optimization-free analytic convex spectral lower-bound certificate L_q(N) proving
    at Lambda_ref^2 = 1 across all H in H_N^{2k} at N in {2, 3, 4, 5} that k = 2 uniquely
    minimizes inf_H S_tot^{(k)}(H) / [2k(N^2 - 1)] across ALL k >= 1 and uniquely
    minimizes inf_H S_tot^{(k)}(H) across ALL k >= 2:
      - Scalar eigenvalue potential phi_0(x; N) = x exp(alpha x) / N - c_F ln((x + d2) / Lambda_ref^2)
        is strictly convex on x >= 0 (phi_0''(x) > 0) with unique global minimum x_min(N) > 0.
      - Because I_N in ker ad(h_mu), every D_K^{(k)}(H)^2 has >= 2^k exact zero eigenvalues (q >= 1 per spinor),
        giving inf_{H in H_N^{2k}} S_norm^{(k)}(H) >= L_1(N) := phi_0(0) + (N^2 - 1) phi_0(x_min(N)) for ALL k >= 1.
      - At k = 1, the Jordan-Wigner chiral block is B(h_1, h_2) = -i ad(h_1 - i h_2), proportional to the adjoint
        of a single complex matrix Z = h_1 - i h_2 in M_N(C); by the Frobenius/Jordan centralizer theorem,
        dim_C ker ad(Z) >= N for EVERY Z in M_N(C) (including defective nilpotent Jordan blocks), so
        dim ker D_K^{(1)} >= 2N (q >= N) and inf_{H in H_N^2} S_norm^{(1)}(H) >= L_N(N) := N phi_0(0) + (N^2 - N) phi_0(x_min(N)).
    """
    _check(lambda_ref2 > 0.0, f"lambda_ref2 must be > 0, got {lambda_ref2}")
    rng = np.random.default_rng(2026122504)
    rows = []
    for N in [2, 3, 4, 5]:
        # Executable check of Frobenius/Jordan centralizer bound dim_C ker ad(Z) >= N on both
        # a single-block defective nilpotent Jordan matrix and a generic complex matrix
        IN = np.eye(N, dtype=np.complex128)
        J_nilp = np.diag(np.ones(N - 1, dtype=np.complex128), k=1)
        ad_nilp = np.kron(J_nilp, IN) - np.kron(IN, J_nilp.T)
        ker_nilp = int(np.sum(la.svdvals(ad_nilp) < 1e-12))
        Z_gen = rng.standard_normal((N, N)) + 1.0j * rng.standard_normal((N, N))
        ad_gen = np.kron(Z_gen, IN) - np.kron(IN, Z_gen.T)
        ker_gen = int(np.sum(la.svdvals(ad_gen) < 1e-12))
        _check(ker_nilp == N and ker_gen >= N, f"Jordan centralizer bound check failed at N={N}: {ker_nilp}, {ker_gen}")

        def phi0(x):
            return (x * math.exp(alpha * x)) / float(N) - cF * math.log((x + d2) / lambda_ref2)

        def phi0_p(x):
            return ((1.0 + alpha * x) * math.exp(alpha * x)) / float(N) - cF / (x + d2)

        def phi0_pp(x):
            return (alpha * (2.0 + alpha * x) * math.exp(alpha * x)) / float(N) + cF / ((x + d2) ** 2)

        _check(phi0_p(0.0) < 0.0 and phi0_p(10.0) > 0.0, f"phi0_p bracket failed at N={N}")
        x_min = float(spo.brentq(phi0_p, 0.0, 10.0, xtol=1e-15, rtol=1e-15))
        _check(abs(phi0_p(x_min)) < 1e-13 and phi0_pp(x_min) > 0.0, f"phi0 convexity/root check failed at N={N}")

        v0 = phi0(0.0)
        vmin = phi0(x_min)
        L_1 = v0 + float(N * N - 1) * vmin
        L_N = float(N) * v0 + float(N * N - N) * vmin
        _, _, _, _, e_s2_N_bare, _, _, _, _, _ = exact_product_s2_power_action(
            N, p_factors=1, alpha=alpha, cF=cF, d2=d2
        )
        e_s2_N = e_s2_N_bare + cF * float(N * N) * math.log(lambda_ref2)
        bound_k_ge_3_equiv_norm = (4.0 / 3.0) * L_1
        bound_k_ge_3_tot = 8.0 * L_1
        e_tot_s2_k2 = 4.0 * e_s2_N
        _check(
            e_s2_N < L_N and e_s2_N < bound_k_ge_3_equiv_norm and e_tot_s2_k2 < bound_k_ge_3_tot,
            f"Analytic global k=2 certificate failed at N={N}: E(S^2)={e_s2_N}, L_N={L_N}, 4/3 L_1={bound_k_ge_3_equiv_norm}",
        )
        rows.append(
            {
                "N": N,
                "x_min": x_min,
                "phi0_at_0": v0,
                "phi0_at_x_min": vmin,
                "L_1_universal_norm_lower_bound": L_1,
                "L_N_k1_norm_lower_bound": L_N,
                "min_k_ge_3_equivalent_k2_norm_bound_4_3_L1": bound_k_ge_3_equiv_norm,
                "min_k_ge_3_total_action_lower_bound_8_L1": bound_k_ge_3_tot,
                "E_norm_S2_N": e_s2_N,
                "E_tot_k2_S2_N": e_tot_s2_k2,
                "strict_margin_k1_vs_k2_norm": L_N - e_s2_N,
                "strict_margin_k_ge_3_vs_k2_per_dof_equiv_norm": bound_k_ge_3_equiv_norm - e_s2_N,
                "strict_margin_k_ge_3_vs_k2_total_action": bound_k_ge_3_tot - e_tot_s2_k2,
            }
        )
    return rows


def verify_frozen_vs_adaptive_uv_dynamics(s2_h_rows, sweep):
    """
    Explicitly verify the dynamical distinction between:
      (i) Frozen constant UV reference Lambda_ref^2 = L_0 = const (held fixed during variation):
          preserves radial stationarity d/ds|_0 S_norm(e^s H_*; L_0) == 0, preserves H_perp
          eigenvalues identically (including S^2_4 stability +0.028323 and S^2_5 quadrupole
          tachyon -2.120556), and when chosen as a single common frozen constant
          L_0,common(N) = max_{k=1..6} [lambda_max^2(D_*^{(k)}) + delta^2] across all sectors at fixed N,
          renders all compared stationary actions positive while preserving k = 2 unique optimality; vs
      (ii) Configuration-dependent adaptive envelope L_UV(D_K) = lambda_max^2(D_K) + delta^2:
           certifies pointwise non-negativity post-variationally, but differentiating L_UV(D_K)
           dynamically adds +c_F N^2 d ln L_UV(D_K), breaking radial stationarity by +2 c_F N^2 lmax^2 / L_0 > 7
           and flipping the S^2_5 transverse quadrupole curvature from -2.120556 to +8.031188!
    """
    s2_by_N = {r["N"]: r for r in s2_h_rows}
    dyn_rows = []
    for N_dyn in (4, 5):
        _, H4_s2, _, _ = s2_stationary_in_4matrix(N_dyn)
        H6_0 = np.zeros((6, N_dyn, N_dyn), dtype=np.complex128)
        H6_0[:4] = H4_s2
        mdl_tmp = SelfModularModel2k(3, N_dyn)
        B0 = mdl_tmp.build_B(H6_0)
        w0 = np.maximum(la.eigvalsh(B0.conj().T @ B0), 0.0)
        lmax2_0 = float(w0[-1])
        L0_frozen = lmax2_0 + D2_BASE

        def eval_frozen_and_adaptive(H6):
            B = mdl_tmp.build_B(H6)
            w = np.maximum(la.eigvalsh(B.conj().T @ B), 0.0)
            s_bos = 2.0 * (1.0 / 8.0) * float(np.sum(w * np.exp(ALPHA_BASE * w)) / float(N_dyn))
            s_froz = s_bos - 2.0 * (1.0 / 8.0) * CF_BASE * float(np.sum(np.log((w + D2_BASE) / L0_frozen)))
            L_adap = float(w[-1]) + D2_BASE
            s_adap = s_bos - 2.0 * (1.0 / 8.0) * CF_BASE * float(np.sum(np.log((w + D2_BASE) / L_adap)))
            return s_froz, s_adap

        s0_froz, s0_adap = eval_frozen_and_adaptive(H6_0)
        _check(abs(s0_froz - s0_adap) < 1e-13 and s0_froz > 0.0, f"N={N_dyn} frozen vs adaptive value mismatch at H_*")

        # 1) Radial first derivative d/ds|_{s=0} S_norm(e^s H_*)
        eps_r = 1e-6
        sf_rp, sa_rp = eval_frozen_and_adaptive(math.exp(eps_r) * H6_0)
        sf_rm, sa_rm = eval_frozen_and_adaptive(math.exp(-eps_r) * H6_0)
        dS_ds_frozen = (sf_rp - sf_rm) / (2.0 * eps_r)
        dS_ds_adaptive = (sa_rp - sa_rm) / (2.0 * eps_r)
        analytic_shift = 2.0 * CF_BASE * float(N_dyn * N_dyn) * lmax2_0 / L0_frozen
        _check(abs(dS_ds_frozen) < 1e-8, f"Frozen L_0 broke radial stationarity on S^2_{N_dyn}: {dS_ds_frozen}")
        _check(
            abs(dS_ds_adaptive - analytic_shift) < 1e-5 and dS_ds_adaptive > 7.0,
            f"Adaptive L_UV radial shift mismatch on S^2_{N_dyn}: {dS_ds_adaptive} vs {analytic_shift}",
        )

        # 2) Transverse L = 2 quadrupole Y_20 curvature d^2/dt^2|_{t=0} S_norm(H_* + t E_{5, Y20}) via 4th-order central FD
        J = su2_gens(N_dyn)
        j_val = 0.5 * (N_dyn - 1)
        Y20 = 3.0 * (J[2] @ J[2]) - j_val * (j_val + 1.0) * np.eye(N_dyn, dtype=np.complex128)
        Y20 /= float(la.norm(Y20))
        eps_t = 1.5e-3
        H6_tp1 = H6_0.copy()
        H6_tp1[4] = eps_t * Y20
        H6_tm1 = H6_0.copy()
        H6_tm1[4] = -eps_t * Y20
        H6_tp2 = H6_0.copy()
        H6_tp2[4] = 2.0 * eps_t * Y20
        H6_tm2 = H6_0.copy()
        H6_tm2[4] = -2.0 * eps_t * Y20
        sf_tp1, sa_tp1 = eval_frozen_and_adaptive(H6_tp1)
        sf_tm1, sa_tm1 = eval_frozen_and_adaptive(H6_tm1)
        sf_tp2, sa_tp2 = eval_frozen_and_adaptive(H6_tp2)
        sf_tm2, sa_tm2 = eval_frozen_and_adaptive(H6_tm2)
        curv_frozen = (-sf_tp2 + 16.0 * sf_tp1 - 30.0 * s0_froz + 16.0 * sf_tm1 - sf_tm2) / (12.0 * eps_t * eps_t)
        curv_adaptive = (-sa_tp2 + 16.0 * sa_tp1 - 30.0 * s0_adap + 16.0 * sa_tm1 - sa_tm2) / (12.0 * eps_t * eps_t)
        target_ev = s2_by_N[N_dyn]["min_non_goldstone_ev"]
        _check(
            abs(curv_frozen - target_ev) < 1e-7,
            f"Frozen L_0 Y20 curvature {curv_frozen} != H_perp min_phys {target_ev} on S^2_{N_dyn}",
        )
        dyn_rows.append(
            {
                "N": N_dyn,
                "L0_frozen_lmax2_plus_d2": L0_frozen,
                "S_norm_at_L0": s0_froz,
                "frozen_L0_radial_dS_ds": dS_ds_frozen,
                "adaptive_L_UV_radial_dS_ds": dS_ds_adaptive,
                "analytic_adaptive_radial_shift_2_cF_N2_lmax2_over_L0": analytic_shift,
                "frozen_L0_transverse_Y20_d2S_dt2": curv_frozen,
                "adaptive_L_UV_transverse_Y20_d2S_dt2": curv_adaptive,
            }
        )
    _check(
        dyn_rows[1]["frozen_L0_transverse_Y20_d2S_dt2"] < -2.0
        and dyn_rows[1]["adaptive_L_UV_transverse_Y20_d2S_dt2"] > 8.0,
        f"Expected adaptive L_UV differentiation to flip S^2_5 Y20 sign: {dyn_rows[1]}",
    )
    # Negative control: falsely claiming differentiated adaptive L_UV preserves S^2_5 tachyon sign MUST fail
    nc_adap_ok = _expect_verification_failure(
        lambda: _check(dyn_rows[1]["adaptive_L_UV_transverse_Y20_d2S_dt2"] < 0.0, "adaptive tachyon preservation probe"),
        "differentiated_adaptive_L_UV_alters_hessian_detected",
    )

    # Common frozen constant reference L_0,common(N) = max_{k=1..6} [lambda_max^2(D_*^{(k)}) + delta^2] across all k = 1..6
    common_rows = []
    for N in [2, 3, 4, 5]:
        rows_N = sweep[f"N={N}"]
        L0_common = max(r["lambda_max_DK"] ** 2 + D2_BASE for r in rows_N)
        shift_norm = CF_BASE * float(N * N) * math.log(L0_common)
        e_norms_L0 = [r["E_norm"] + shift_norm for r in rows_N]
        e_tots_L0 = [(1 << r["k"]) * (r["E_norm"] + shift_norm) for r in rows_N]
        e_dofs_L0 = [e_tots_L0[idx] / float(rows_N[idx]["bosonic_traceless_dof"]) for idx in range(6)]
        k2_min_tot = all(e_tots_L0[idx] > e_tots_L0[1] for idx in range(2, 6))
        k2_min_dof = all(e_dofs_L0[idx] > e_dofs_L0[1] for idx in (0, 2, 3, 4, 5))
        ratio_tot_L0 = e_tots_L0[5] / e_tots_L0[1]
        _check(
            min(e_norms_L0) > 0.0 and k2_min_tot and k2_min_dof and 15.742 < ratio_tot_L0 <= 16.0000001,
            f"Common frozen L_0 check failed at N={N}",
        )
        common_rows.append(
            {
                "N": N,
                "L0_common_max_lmax2_plus_d2": L0_common,
                "min_S_norm_at_common_L0": min(e_norms_L0),
                "S_tot_ratio_k6_over_k2_at_common_L0": ratio_tot_L0,
                "k2_unique_min_E_tot_k2_to_k6_at_common_L0": k2_min_tot,
                "k2_unique_min_E_tot_per_dof_all_k_at_common_L0": k2_min_dof,
            }
        )
    return {
        "S2_4_and_S2_5_frozen_vs_differentiated_adaptive_checks": dyn_rows,
        "common_frozen_L0_cross_k_ordering_N2_to_N5": common_rows,
        "negative_control_adaptive_L_UV_hessian_distortion_detected": nc_adap_ok,
    }


def verify_section4_positivity_domain(sec2_data, sec3_data):
    """
    Verify:
      (a) Strict positivity S_norm^{(k)} > 0 across all finite-N configurations tested in
          Sections 2 & 3 at baseline (alpha = 1, c_F = 0.25, delta^2 = 0.005, Lambda_ref^2 = 1),
          giving the exact 15.74x-16.00x total-action ratio and > 5.24x per-DOF ratio
          across best-of-seed stationary points, PLUS an optimization-free analytic convex
          spectral lower-bound certificate L_q(N) proving global discrete-k = 2 sector optimality
          across ALL H in H_N^{2k} at N = 2..5.
      (b) Exact positivity domain boundary Lambda_ref^2 > Lambda_crit^2(D_K) = exp(-S_norm,bare / (c_F N^2)),
          exact fixed-bare-unit (Lambda_ref^2 = 1) sign turnover integers on 4D S^2_m x S^2_m
          (m = 11 -> 12, N = 121 -> 144), 6D (S^2_m)^3 (m = 4 -> 5, N = 64 -> 125), and 2D S^2_N
          (S_{F,bare}: 120 -> 121; S_norm,bare: 363 -> 364), strict distinction between frozen
          constant Lambda_ref^2 = L_0 (variationally inert) and post-variational pointwise
          envelope L_UV(D_K) = lambda_max^2(D_K) + delta^2, exact unit-rescaling invariance, and
          double-scaling species-lock convergence S_norm(S^2_N; L_UV)/(c_F N^2) -> e/(e-1) under
          tilde_delta_N^2 -> 0^+ with |ln tilde_delta_N^2| = o(N^2) (plus the +c_exp shift when
          alpha_N * delta_N^2 = exp(-c_exp N^2) violates |ln tilde_delta_N^2| = o(N^2)).
    """
    print("\n=== SECTION 4: Finite-N Action Ratios, Analytic Global Lower Bounds, & Positivity Domain ===")

    # Negative control on exact_product_s2_power_action root-existence precondition d2 < N * cF
    _expect_verification_failure(
        lambda: exact_product_s2_power_action(3, p_factors=1, d2=3.0 * CF_BASE),
        "radial_root_d2_ge_N_cF_precondition",
    )

    # (a) Finite-N barriers from the 24-cell sweep (N = 2..5, k = 1..6)
    sweep = sec3_data["unconstrained_k1_to_k6_sweep"]
    barrier_rows = []
    for N in [2, 3, 4, 5]:
        rows_N = sweep[f"N={N}"]
        r_k1 = rows_N[0]
        r_k2 = rows_N[1]
        r_k6 = rows_N[5]
        for r in rows_N:
            _check(r["E_norm"] > 0.0 and r["E_tot"] > 0.0, f"Non-positive finite-N action at N={N}, k={r['k']}")
        # Verify:
        # 1) k = 2 uniquely minimizes E_tot / [2k(N^2 - 1)] across ALL k = 1..6 (since 2^k = 2k at k = 1, 2
        #    and 2^k > 2k for k >= 3);
        # 2) k = 2 uniquely minimizes E_tot = 2^k E_norm across all minimal-kernel (ker D_K / 2^k = 1)
        #    sectors k = 2..6, while k = 1 is eliminated by Pillar 1 (ker D_K / 2^1 = N > 1 and E_norm(1) > E_norm(2)).
        k1_elim = bool(abs(r_k1["ker_DK_over_2k"] - float(N)) < 1e-12 and r_k1["E_norm"] > r_k2["E_norm"])
        _check(k1_elim, f"Pillar 1 k=1 elimination failed at N={N}")
        k2_min_dof_all = True
        k2_min_etot_k2_to_k6 = True
        for r in rows_N:
            if r["k"] != 2:
                if not (r["E_tot_per_bosonic_dof"] > r_k2["E_tot_per_bosonic_dof"]):
                    k2_min_dof_all = False
                _check(
                    r["E_tot_per_bosonic_dof"] > r_k2["E_tot_per_bosonic_dof"],
                    f"k=2 failed to uniquely minimize E_tot/DOF at N={N} vs k={r['k']}",
                )
            if r["k"] >= 3:
                if not (r["E_tot"] > r_k2["E_tot"]):
                    k2_min_etot_k2_to_k6 = False
                _check(
                    r["E_tot"] > r_k2["E_tot"],
                    f"k=2 failed to uniquely minimize E_tot across k>=2 at N={N} vs k={r['k']}",
                )
        tot_ratio = r_k6["E_tot"] / r_k2["E_tot"]
        dof_ratio = r_k6["E_tot_per_bosonic_dof"] / r_k2["E_tot_per_bosonic_dof"]
        _check(15.70 < tot_ratio <= 16.000001, f"Unexpected N={N} k=6/k=2 total-action ratio {tot_ratio}")
        _check(dof_ratio > 5.20, f"Unexpected N={N} k=6/k=2 per-DOF ratio {dof_ratio}")
        barrier_rows.append(
            {
                "N": N,
                "E_norm_k1": r_k1["E_norm"],
                "E_norm_k2": r_k2["E_norm"],
                "E_norm_k6": r_k6["E_norm"],
                "ker_DK_over_2k_at_k1": r_k1["ker_DK_over_2k"],
                "E_tot_k2": r_k2["E_tot"],
                "E_tot_k6": r_k6["E_tot"],
                "E_tot_ratio_k6_over_k2": tot_ratio,
                "E_tot_per_dof_k1": r_k1["E_tot_per_bosonic_dof"],
                "E_tot_per_dof_k2": r_k2["E_tot_per_bosonic_dof"],
                "E_tot_per_dof_k6": r_k6["E_tot_per_bosonic_dof"],
                "E_tot_per_dof_ratio_k6_over_k2": dof_ratio,
                "k1_eliminated_by_zero_mode_excess_and_E_norm": k1_elim,
                "k2_is_strict_min_of_E_tot_across_minimal_kernel_k2_to_k6": k2_min_etot_k2_to_k6,
                "k2_is_strict_min_of_E_tot_per_dof_across_all_k1_to_k6": k2_min_dof_all,
            }
        )
        print(
            f"  N={N}: E_tot(k=6)/E_tot(k=2) = {tot_ratio:.6f}x, "
            f"(E_tot/DOF)(k=6)/(E_tot/DOF)(k=2) = {dof_ratio:.6f}x"
        )

    # Independent non-tautological check of S_tot^{(k)} directly from the unnormalized full 2^k N^2 x 2^k N^2
    # operator D_K (without dividing and multiplying by 2^k!) at N = 3 across k = 2 (36x36) and k = 6 (576x576):
    _, H4_s2_3_chk, _, _ = s2_stationary_in_4matrix(3)
    D_k2_n3 = SelfModularModel2k(2, 3).build_full_DK(H4_s2_3_chk)
    w_k2_n3 = np.maximum(la.eigvalsh(D_k2_n3 @ D_k2_n3).real, 0.0)
    Stot_direct_k2_n3 = float(np.sum(w_k2_n3 * np.exp(ALPHA_BASE * w_k2_n3)) / 3.0 - CF_BASE * np.sum(np.log(w_k2_n3 + D2_BASE)))
    H12_s2_3_chk = np.zeros((12, 3, 3), dtype=np.complex128)
    H12_s2_3_chk[:4] = H4_s2_3_chk
    D_k6_n3 = SelfModularModel2k(6, 3).build_full_DK(H12_s2_3_chk)
    w_k6_n3 = np.maximum(la.eigvalsh(D_k6_n3 @ D_k6_n3).real, 0.0)
    Stot_direct_k6_n3 = float(np.sum(w_k6_n3 * np.exp(ALPHA_BASE * w_k6_n3)) / 3.0 - CF_BASE * np.sum(np.log(w_k6_n3 + D2_BASE)))
    _check(
        abs(Stot_direct_k2_n3 - barrier_rows[1]["E_tot_k2"]) < 1e-9
        and abs(Stot_direct_k6_n3 - barrier_rows[1]["E_tot_k6"]) < 1e-8
        and abs(Stot_direct_k6_n3 / Stot_direct_k2_n3 - 16.0) < 1e-11,
        "Direct unnormalized full-trace S_tot(k=6)/S_tot(k=2) == 16 check failed",
    )

    # Also verify k = 2 beats minimal-k seeded sphere products at N = 4 (k=3), N = 6 (k=3), and N = 8 (k=5)
    seeded = sec3_data["seeded_higher_d_geometries"]
    cryst_2b = {r["N"]: r for r in sec2_data["PhaseIII_4D_crystals_N4_to_N10"]}
    s2xs2_k3 = seeded["N=4_fuzzy_S2xS2_6mat_minimal_Cl6"]["relaxed_from_1e3_noise"]
    _check(
        s2xs2_k3["E_tot"] > sweep["N=4"][1]["E_tot"]
        and s2xs2_k3["E_tot_per_bosonic_dof"] > sweep["N=4"][1]["E_tot_per_bosonic_dof"],
        "k=2 failed to beat minimal-Cl_6 S^2_2 x S^2_2 at N=4",
    )
    s23s22_k3 = seeded["N=6_fuzzy_S2_3xS2_2_6mat"]["relaxed_Cl6"]
    e_tot_n6_k2 = 4.0 * cryst_2b[6]["E_norm_4D"]
    e_dof_n6_k2 = e_tot_n6_k2 / (4.0 * 35.0)
    _check(
        s23s22_k3["E_tot"] > e_tot_n6_k2 and s23s22_k3["E_tot_per_bosonic_dof"] > e_dof_n6_k2,
        "k=2 failed to beat minimal-Cl_6 S^2_3 x S^2_2 at N=6",
    )
    s2c_k5 = seeded["N=8_fuzzy_S2xS2xS2_9mat"]["radial_stationary_Cl10"]
    e_tot_n8_k2 = 4.0 * cryst_2b[8]["E_norm_4D"]
    e_dof_n8_k2 = e_tot_n8_k2 / (4.0 * 63.0)
    _check(
        s2c_k5["E_tot"] > e_tot_n8_k2 and s2c_k5["E_tot_per_bosonic_dof"] > e_dof_n8_k2,
        "k=2 failed to beat minimal-Cl_10 (S^2_2)^3 at N=8",
    )

    # Cross-check exact product formula against full matrix SelfModularModel2k at N=4 (S^2_2 x S^2_2) and N=8 ((S^2_2)^3)
    _, _, _, _, sb_4d_m2, _, _, _, _, _ = exact_product_s2_power_action(m=2, p_factors=2)
    _, _, _, _, sb_6d_m2, _, _, _, _, _ = exact_product_s2_power_action(m=2, p_factors=3)
    _check(abs(sb_4d_m2 - s2xs2_k3["E_norm"]) < 1e-12, "4D product formula vs Cl_6 matrix mismatch")
    _check(abs(sb_6d_m2 - s2c_k5["E_norm"]) < 1e-12, "6D product formula vs Cl_10 matrix mismatch")

    # Optimization-free analytic global discrete-k = 2 sector optimality certificate across N = 2..5
    analytic_lb_rows = compute_analytic_k2_sector_lower_bounds()
    print(
        "  Analytic global k=2 sector lower bounds verified across N=2..5: "
        + ", ".join(
            f"N={r['N']}: E(S^2)={r['E_norm_S2_N']:.3f} < min(L_N={r['L_N_k1_norm_lower_bound']:.3f}, "
            f"4/3 L_1={r['min_k_ge_3_equivalent_k2_norm_bound_4_3_L1']:.3f})"
            for r in analytic_lb_rows
        )
    )

    # (b1) Exact matrix-level verification that a FROZEN constant Lambda_ref^2 = L_0 leaves gradient & H_perp
    # identically invariant while shifting S_norm^{(k)} by +c_F N^2 ln(L_0) (whereas differentiating an adaptive
    # L_UV(D_K) = lambda_max^2(D_K) + delta^2 dynamically distorts both stationarity and H_perp!)
    uv_dynamics_checks = verify_frozen_vs_adaptive_uv_dynamics(
        sec2_data["S2_N_transverse_hessian_N3_to_N8"], sweep
    )
    mdl_b = SelfModularModel2k(6, 4, lambda_ref2=1.0)
    x_test = mdl_b.pack(
        np.concatenate([s2_stationary_in_4matrix(4)[1], np.zeros((8, 4, 4), dtype=np.complex128)], axis=0)
    )
    Eb_1, gb_1, _ = mdl_b.eval(x_test)
    L_crit_n4 = math.exp(-Eb_1 / (CF_BASE * 16.0))
    mdl_crit = SelfModularModel2k(6, 4, lambda_ref2=L_crit_n4)
    Eb_crit, gb_crit, _ = mdl_crit.eval(x_test)
    mdl_uv = SelfModularModel2k(6, 4, lambda_ref2=3.5)
    Eb_uv, gb_uv, _ = mdl_uv.eval(x_test)
    _check(abs(Eb_crit) < 1e-13, f"At Lambda_ref^2 = Lambda_crit^2, expected S_norm == 0, got {Eb_crit}")
    _check(
        abs(Eb_uv - (Eb_1 + CF_BASE * 16.0 * math.log(3.5))) < 1e-13,
        "Exact +c_F N^2 ln(Lambda_ref^2) shift formula mismatch",
    )
    _check(float(np.max(np.abs(gb_uv - gb_1))) < 1e-15, "Lambda_ref^2 shift altered matrix gradient")

    # Exact unit-rescaling invariance: (H -> sqrt(s) H, alpha -> alpha/s, d2 -> s d2, Lambda_ref^2 -> s Lambda_ref^2)
    s_scale = 7.25
    mdl_unscaled = SelfModularModel2k(4, 3, alpha=1.0, cF=0.25, d2=0.005, lambda_ref2=2.0)
    mdl_scaled = SelfModularModel2k(
        4, 3, alpha=1.0 / s_scale, cF=0.25, d2=0.005 * s_scale, lambda_ref2=2.0 * s_scale
    )
    H_rand_3 = trace_center_matrices(
        mdl_unscaled.unpack(np.random.default_rng(1234).standard_normal(mdl_unscaled.ncoord) * 0.2)
    )
    # Bosonic term Tr(D^2 e^{alpha D^2})/N scales by s unless coupled with alpha*D^2 dimensionless form:
    # Specifically, S_F = -c_F/2^k ln det((D^2 + d2)/Lambda_ref^2) is strictly scale-invariant, and multiplying
    # alpha * S_B gives complete dimensionless invariance! Verify exact scale invariance of the dimensionless
    # action tilde_S_norm = (1/2^k)[ (alpha/N) Tr(D^2 e^{alpha D^2}) - c_F ln det((D^2 + d2)/Lambda_ref^2) ]!
    E_u = mdl_unscaled.eval(mdl_unscaled.pack(H_rand_3))[0]
    # When alpha_u = 1.0, tilde_S_norm == E_u; under rescaling D^2 -> s D^2, bosonic part in SelfModularModel2k
    # lacks the explicit factor alpha (= 1 at baseline), so replacing H -> sqrt(s) H multiplies S_B by s while
    # keeping S_F invariant. Verify this exact scaling decomposition!
    H_scaled_3 = math.sqrt(s_scale) * H_rand_3
    D_u = mdl_unscaled.build_full_DK(H_rand_3)
    w_u = np.maximum(la.eigvalsh(D_u @ D_u).real, 0.0)
    D_s = mdl_scaled.build_full_DK(H_scaled_3)
    w_s = np.maximum(la.eigvalsh(D_s @ D_s).real, 0.0)
    tilde_E_u = (1.0 / 16.0) * (
        float(np.sum((1.0 * w_u) * np.exp(1.0 * w_u))) / 3.0 - 0.25 * float(np.sum(np.log((w_u + 0.005) / 2.0)))
    )
    tilde_E_s = (1.0 / 16.0) * (
        float(np.sum(((1.0 / s_scale) * w_s) * np.exp((1.0 / s_scale) * w_s))) / 3.0
        - 0.25 * float(np.sum(np.log((w_s + 0.005 * s_scale) / (2.0 * s_scale))))
    )
    rel_u_err = abs(tilde_E_u - E_u) / max(1.0, abs(E_u))
    scale_inv_err = abs(tilde_E_u - tilde_E_s) / max(1.0, abs(tilde_E_u))
    _check(rel_u_err < 1e-13 and scale_inv_err < 1e-13, f"Dimensionless scale invariance rel_err {scale_inv_err}")

    # (b2) Pinpoint exact fixed-bare-unit (Lambda_ref^2 = 1) sign turnovers vs UV-normalized all-N positivity
    # 2D S^2_N scan across N = 3..600 (exact turnover integers) + sampled table up to N = 1000
    s2_sf_last_pos = None
    s2_sbare_last_pos = None
    for N_scan in range(3, 601):
        _, _, _, sf_b, s_b, _, _, _, _, _ = exact_product_s2_power_action(N_scan, p_factors=1)
        if N_scan <= 120:
            _check(sf_b > 0.0, f"Expected S_F,bare > 0 at N={N_scan}")
            s2_sf_last_pos = N_scan
        else:
            _check(sf_b < 0.0, f"Expected S_F,bare < 0 at N={N_scan}")
        if N_scan <= 363:
            _check(s_b > 0.0, f"Expected S_norm,bare > 0 at N={N_scan}")
            s2_sbare_last_pos = N_scan
        else:
            _check(s_b < 0.0, f"Expected S_norm,bare < 0 at N={N_scan}")
    _check(s2_sf_last_pos == 120, f"Expected 2D S^2_N S_F,bare last positive N == 120, got {s2_sf_last_pos}")
    _check(s2_sbare_last_pos == 363, f"Expected 2D S^2_N S_norm,bare last positive N == 363, got {s2_sbare_last_pos}")

    s2_domain_table = []
    for N_pt in [3, 4, 10, 50, 120, 121, 140, 200, 363, 364, 500, 1000]:
        rs, Xs, sb, sfb, sbare, suv, slm, lcrit, mugeom, lmax2 = exact_product_s2_power_action(N_pt, p_factors=1)
        _check(suv > 0.0 and slm > 0.0, f"2D S^2_{N_pt} UV-normalized action non-positive")
        s2_domain_table.append(
            {
                "N": N_pt,
                "r_star": rs,
                "X_max": Xs,
                "S_bosonic": sb,
                "S_fermionic_bare": sfb,
                "S_norm_bare_Lambda1": sbare,
                "S_norm_UV_lmax2_plus_d2": suv,
                "S_norm_UV_lmax2": slm,
                "Lambda_crit2": lcrit,
                "mu_geom": mugeom,
                "lambda_max2_plus_d2": lmax2 + D2_BASE,
            }
        )

    # 4D S^2_m x S^2_m (N = m^2) scan across m = 2..20 (N = 4..400): turnover between m = 11 (N = 121) and m = 12 (N = 144)!
    s2xs2_domain_table = []
    m_last_pos_4d = None
    for m_pt in [2, 3, 5, 8, 10, 11, 12, 13, 15, 20]:
        rs, Xs, sb, sfb, sbare, suv, slm, lcrit, mugeom, lmax2 = exact_product_s2_power_action(m_pt, p_factors=2)
        _check(suv > 0.0 and slm > 0.0, f"4D S^2_{m_pt} x S^2_{m_pt} UV-normalized action non-positive")
        s2xs2_domain_table.append(
            {
                "m": m_pt,
                "N": m_pt * m_pt,
                "r_star": rs,
                "X_max": Xs,
                "S_norm_bare_Lambda1": sbare,
                "S_norm_UV_lmax2_plus_d2": suv,
                "S_norm_UV_lmax2": slm,
                "Lambda_crit2": lcrit,
                "mu_geom": mugeom,
                "lambda_max2_plus_d2": lmax2 + D2_BASE,
            }
        )
    for m_scan in range(2, 20):
        _, _, _, _, sb_4, _, _, _, _, _ = exact_product_s2_power_action(m_scan, p_factors=2)
        if m_scan <= 11:
            _check(sb_4 > 0.0, f"Expected 4D S^2_{m_scan}xS^2_{m_scan} S_norm,bare > 0")
            m_last_pos_4d = m_scan
        else:
            _check(sb_4 < 0.0, f"Expected 4D S^2_{m_scan}xS^2_{m_scan} S_norm,bare < 0")
    _check(m_last_pos_4d == 11, f"Expected 4D S^2_m x S^2_m last bare-positive m == 11 (N=121 -> N=144), got {m_last_pos_4d}")

    # 6D (S^2_m)^3 (N = m^3) scan across m = 2..8 (N = 8..512): bare turnover between m = 4 (N = 64) and m = 5 (N = 125)
    s2cubed_domain_table = []
    m_last_pos_6d = None
    for m_pt in [2, 3, 4, 5, 6, 7, 8]:
        rs, Xs, sb, sfb, sbare, suv, slm, lcrit, mugeom, lmax2 = exact_product_s2_power_action(m_pt, p_factors=3)
        _check(suv > 0.0 and slm > 0.0, f"6D (S^2_{m_pt})^3 UV-normalized action non-positive")
        if m_pt <= 4:
            _check(sbare > 0.0, f"Expected 6D (S^2_{m_pt})^3 S_norm,bare > 0")
            m_last_pos_6d = m_pt
        else:
            _check(sbare < 0.0, f"Expected 6D (S^2_{m_pt})^3 S_norm,bare < 0")
        s2cubed_domain_table.append(
            {
                "m": m_pt,
                "N": m_pt ** 3,
                "X_max": Xs,
                "S_norm_bare_Lambda1": sbare,
                "S_norm_UV_lmax2_plus_d2": suv,
                "Lambda_crit2": lcrit,
                "lambda_max2_plus_d2": lmax2 + D2_BASE,
            }
        )
    _check(m_last_pos_6d == 4, f"Expected 6D (S^2_m)^3 last bare-positive m == 4 (N=64 -> N=125), got {m_last_pos_6d}")

    # (b3) Double-scaling unit species lock (lambda_F = N * alpha_N * c_F -> e - 1, alpha_d2_N -> 0^+ with |ln alpha_d2_N| = o(N^2)):
    # Using the genuinely vanishing admissible sequence alpha_N * delta_N^2 = N^{-2} (|ln alpha_N * delta_N^2|/N^2 = 2 ln N / N^2 -> 0),
    # both shifted S_norm(S^2_N; lambda_max^2 + delta^2) / (c_F N^2) and unshifted S_norm(S^2_N; lambda_max^2) / (c_F N^2)
    # converge to 1 + 1/(e - 1) = e/(e - 1) = 1.5819767068693265 > 1 > 0 as N -> infinity,
    # whereas an exponentially small regulator alpha_N * delta_N^2 = exp(-c_exp N^2) violating |ln alpha_N * delta_N^2| = o(N^2)
    # shifts the limit by +c_exp via the center zero mode -ln(alpha_N * delta_N^2)/N^2 = +c_exp!
    lam_F_unit = math.e - 1.0
    continuum_target = math.e / (math.e - 1.0)
    species_lock_rows = []
    for N_sp in [10, 50, 200, 1000, 5000]:
        alpha_N = lam_F_unit / (float(N_sp) * CF_BASE)
        alpha_d2 = 1.0 / float(N_sp * N_sp)
        d2_N = alpha_d2 / alpha_N
        _, Xs, sb, _, sbare, suv, slm, lcrit, _, lmax2 = exact_product_s2_power_action(
            N_sp, p_factors=1, alpha=alpha_N, cF=CF_BASE, d2=d2_N
        )
        norm_uv_ratio = slm / (CF_BASE * float(N_sp * N_sp))
        shifted_uv_ratio = suv / (CF_BASE * float(N_sp * N_sp))
        _check(slm > 0.0 and suv > 0.0, f"Species lock UV action <= 0 at N={N_sp}")
        species_lock_rows.append(
            {
                "N": N_sp,
                "alpha_N": alpha_N,
                "alpha_delta2": alpha_d2,
                "delta2": d2_N,
                "tilde_delta2": alpha_d2 / Xs,
                "L_UV": lmax2 + d2_N,
                "S_bare": sbare,
                "S_UV": suv,
                "abs_ln_alpha_delta2_over_N2": abs(math.log(alpha_d2)) / float(N_sp * N_sp),
                "X_star": Xs,
                "S_norm_bare_over_cF_N2": sbare / (CF_BASE * float(N_sp * N_sp)),
                "S_norm_UV_lmax2_over_cF_N2": norm_uv_ratio,
                "S_norm_UV_lmax2_plus_d2_over_cF_N2": shifted_uv_ratio,
                "abs_diff_vs_e_over_e_minus_1": abs(norm_uv_ratio - continuum_target),
                "abs_shifted_diff_vs_e_over_e_minus_1": abs(shifted_uv_ratio - continuum_target),
                "Lambda_crit2": lcrit,
                "lambda_max2": lmax2,
            }
        )
    for idx_sp in range(1, len(species_lock_rows)):
        _check(
            abs(species_lock_rows[idx_sp]["X_star"] - 1.0) < abs(species_lock_rows[idx_sp - 1]["X_star"] - 1.0),
            "Expected |X_star - 1| to decrease monotonically along alpha_N * delta_N^2 = N^{-2}",
        )
    _check(
        species_lock_rows[-1]["S_norm_bare_over_cF_N2"] < -4.0
        and abs(species_lock_rows[-1]["X_star"] - 1.0) < 1e-6
        and species_lock_rows[-1]["abs_diff_vs_e_over_e_minus_1"] < 1e-6
        and species_lock_rows[-1]["abs_shifted_diff_vs_e_over_e_minus_1"] < 1e-6,
        f"Species-lock asymptotic convergence check failed: {species_lock_rows[-1]}",
    )

    # Exact log-domain demonstration of the non-admissible exponential sequence alpha_N * delta_N^2 = exp(-c_exp * N^2)
    # at N = 5000, c_exp = 1.0 (|ln alpha_N * delta_N^2| / N^2 = 1.0 != o(N^2)):
    # For n >= 1 on S^2_N, t_n^2 = n^2 / N^2 >= 4e-8 >> exp(-2.5e7), so y_n + exp(-2.5e7) == y_n in exact float64,
    # while the n = 0 center zero mode (w_0 = 1) contributes -(-c_exp * N^2 - ln X_*) / N^2 = +c_exp + ln(X_*)/N^2!
    N_exp = 5000
    c_exp_rate = 1.0
    alpha_exp = lam_F_unit / (float(N_exp) * CF_BASE)
    u1_e, w1_e = s2_mult_per_spinor(N_exp)
    t2_e = u1_e / float(N_exp * N_exp)
    mask_e = t2_e > 0.0
    stat_e = lambda X: float(np.sum(w1_e * (X * t2_e) * (1.0 + X * t2_e) * np.exp(X * (t2_e - 1.0)))) - (
        float(N_exp) * alpha_exp * CF_BASE * math.exp(-X) * float(N_exp * N_exp - 1)
    )
    X_exp = float(spo.brentq(stat_e, 0.5, 1.5, xtol=1e-15, rtol=1e-15))
    y_e = X_exp * t2_e
    sb_over_cFN2_exp = float(np.sum(w1_e * y_e * np.exp(y_e - X_exp))) * math.exp(X_exp) / (
        lam_F_unit * float(N_exp * N_exp)
    )
    sf_nonzero_over_cFN2_exp = -float(np.sum(w1_e[mask_e] * np.log(t2_e[mask_e]))) / float(N_exp * N_exp)
    sf_zero_over_cFN2_exp = c_exp_rate + math.log(X_exp) / float(N_exp * N_exp)
    ratio_exp_reg = sb_over_cFN2_exp + sf_nonzero_over_cFN2_exp + sf_zero_over_cFN2_exp
    shifted_exp_target = continuum_target + c_exp_rate
    _check(
        abs(ratio_exp_reg - shifted_exp_target) < 1e-6,
        f"Exponential regulator shift check failed: {ratio_exp_reg} vs {shifted_exp_target}",
    )
    nc_exp_rate_ok = _expect_verification_failure(
        lambda: _check(abs(ratio_exp_reg - continuum_target) < 0.5, "exponential regulator vs e/(e-1) probe"),
        "exponential_regulator_rate_violation_detected",
    )

    r4d_121 = next(r for r in s2xs2_domain_table if r["N"] == 121)
    r4d_144 = next(r for r in s2xs2_domain_table if r["N"] == 144)
    r2d_363 = next(r for r in s2_domain_table if r["N"] == 363)
    r2d_364 = next(r for r in s2_domain_table if r["N"] == 364)
    print(
        f"  Bare turnover pinpointed: 4D S^2_m x S^2_m flips between N={r4d_121['N']} ({r4d_121['S_norm_bare_Lambda1']:+.2f}) "
        f"and N={r4d_144['N']} ({r4d_144['S_norm_bare_Lambda1']:+.2f}); "
        f"6D (S^2_m)^3 flips between N={m_last_pos_6d**3} and N={(m_last_pos_6d+1)**3}; "
        f"2D S^2_N flips S_F at N={s2_sf_last_pos}->{s2_sf_last_pos+1} and S_norm at "
        f"N={r2d_363['N']} ({r2d_363['S_norm_bare_Lambda1']:+.2f})->{r2d_364['N']} ({r2d_364['S_norm_bare_Lambda1']:+.2f})."
    )
    print(
        f"  UV-normalized S_norm(D_K; lmax^2+d2) > 0 for ALL tested N up to 1000; "
        f"unit species-lock (alpha_d2=N^-2) N=5000 ratio = {species_lock_rows[-1]['S_norm_UV_lmax2_plus_d2_over_cF_N2']:.6f} "
        f"vs e/(e-1) = {continuum_target:.6f} (exp(-N^2) shifts to {ratio_exp_reg:.6f})"
    )

    # Stationary large-regulator negative witness proving WHY shifted Lambda_ref^2 = lambda_max^2 + delta^2
    # (rather than unshifted Lambda_ref^2 = lambda_max^2) is required for unconditional all-delta^2 positivity:
    # At lambda_F = e - 1, N = 200, alpha_delta^2 = 0.53432 (so t = delta^2 / lambda_max^2 ~ 1.0, above the
    # N = 200 unshifted sign-change threshold t ~ 0.8143), unshifted S_norm(D_K; lambda_max^2) / (c_F N^2)
    # = -0.162565 < 0, whereas shifted S_norm(D_K; lambda_max^2 + delta^2) / (c_F N^2) = +0.530589 > 0!
    N_ce = 200
    alpha_ce = lam_F_unit / (float(N_ce) * CF_BASE)
    d2_ce = 0.53432 / alpha_ce
    _, Xs_ce, _, _, _, suv_shifted_ce, suv_unshifted_ce, lcrit_ce, _, lmax2_ce = exact_product_s2_power_action(
        N_ce, p_factors=1, alpha=alpha_ce, cF=CF_BASE, d2=d2_ce
    )
    s_unshifted_ce_ratio = suv_unshifted_ce / (CF_BASE * float(N_ce * N_ce))
    s_shifted_ce_ratio = suv_shifted_ce / (CF_BASE * float(N_ce * N_ce))
    _check(
        s_unshifted_ce_ratio < -0.15 and s_shifted_ce_ratio > 0.50,
        f"Expected unshifted < 0 and shifted > 0 at t=d2/lmax^2~1, got {s_unshifted_ce_ratio}, {s_shifted_ce_ratio}",
    )

    # Negative control: attempting to claim bare positivity at N = 400 on S^2_N (or m = 12, N = 144 on 4D S^2_12 x S^2_12)
    # MUST fail, proving our domain check genuinely detects the bare large-N sign turnover!
    _, _, _, _, sbare_4d_144, _, _, _, _, _ = exact_product_s2_power_action(12, p_factors=2)
    nc_n144_ok = _expect_verification_failure(
        lambda: _check(sbare_4d_144 > 0.0, "bare N=144 positivity probe"),
        "bare_N144_sign_turnover_detected",
    )

    dyn_n5 = uv_dynamics_checks["S2_4_and_S2_5_frozen_vs_differentiated_adaptive_checks"][1]
    return {
        "exact_positivity_theorem_note": (
            f"For any D_K != 0, S_norm^(k)(D_K; Lambda_ref^2) = S_norm,bare^(k)[D_K] + c_F N^2 ln(Lambda_ref^2) > 0 "
            f"holds if and only if Lambda_ref^2 > Lambda_crit^2(D_K) := exp(-S_norm,bare^(k)[D_K] / (c_F N^2)) "
            f"= mu_geom(D_K^2 + delta^2) * exp(-Tr(D_K^2 exp(alpha D_K^2)) / (2^k c_F N^3)). Two distinct uses of "
            f"Lambda_ref^2 must be kept strictly separate: (1) Holding Lambda_ref^2 = L_0 = const FROZEN during "
            f"variation adds the field-independent constant +c_F N^2 ln(L_0), leaving fixed-(k, N) gradients, "
            f"stationary points, and transverse Hessians H_perp identically unchanged (e.g. preserving S^2_5 Y_20 "
            f"curvature {dyn_n5['frozen_L0_transverse_Y20_d2S_dt2']:+.6f}), while choosing a common frozen "
            f"L_0 >= max_k [lambda_max^2(D_*^(k)) + delta^2] guarantees S_norm^(k)(D_*^(k); L_0) > 0 across all "
            f"compared stationary sectors; (2) Evaluating the configuration-dependent envelope "
            f"L_UV(D_K) := lambda_max^2(D_K) + delta^2 post-variationally certifies pointwise positivity "
            f"-ln((D_K^2 + delta^2)/L_UV(D_K)) >= 0 for every eigenvalue at any evaluated D_K != 0 across all N >= 2 "
            f"and all delta^2 > 0 (whereas unshifted lambda_max^2 admits a stationary negative witness at "
            f"delta^2 / lambda_max^2 = {d2_ce / lmax2_ce:.4f}, giving {s_unshifted_ce_ratio:+.6f} vs shifted "
            f"{s_shifted_ce_ratio:+.6f}), "
            f"but L_UV(D_K) MUST NOT be differentiated dynamically because +c_F N^2 d ln L_UV(D_K) breaks radial "
            f"stationarity and flips S^2_5 Y_20 curvature to {dyn_n5['adaptive_L_UV_transverse_Y20_d2S_dt2']:+.6f}. "
            f"At fixed bare unit Lambda_ref^2 = 1 (alpha = {ALPHA_BASE}, c_F = {CF_BASE}, delta^2 = {D2_BASE}), "
            f"S_norm,bare > 0 across all finite-N configurations tested in Sections 2 and 3 (N = 2..10), and turns "
            f"negative at N = {m_last_pos_6d ** 3} -> {(m_last_pos_6d + 1) ** 3} on 6D (S^2_m)^3, at "
            f"N = {m_last_pos_4d * m_last_pos_4d} -> {(m_last_pos_4d + 1) ** 2} on 4D S^2_m x S^2_m, and at "
            f"N = {s2_sbare_last_pos} -> {s2_sbare_last_pos + 1} on 2D S^2_N (after S_F,bare flips at "
            f"N = {s2_sf_last_pos} -> {s2_sf_last_pos + 1}). Under the double-scaling species lock "
            f"lambda_F = N alpha_N c_F -> e - 1 with alpha_N * delta_N^2 -> 0^+ satisfying |ln alpha_N * delta_N^2| = o(N^2), "
            f"S_norm(S^2_N; L_UV)/(c_F N^2) -> e/(e - 1) = {continuum_target:.6f}."
        ),
        "finite_N_k6_over_k2_action_barriers": barrier_rows,
        "analytic_global_k2_sector_lower_bounds_N2_to_N5": analytic_lb_rows,
        "frozen_vs_adaptive_UV_reference_dynamics_check": uv_dynamics_checks,
        "direct_unnormalized_full_trace_N3_crosscheck": {
            "S_tot_direct_k2": Stot_direct_k2_n3,
            "S_tot_direct_k6": Stot_direct_k6_n3,
            "ratio_k6_over_k2": Stot_direct_k6_n3 / Stot_direct_k2_n3,
        },
        "matrix_shift_and_dimensionless_scale_invariance": {
            "N4_Lambda_crit2": L_crit_n4,
            "S_norm_at_Lambda_crit2_abs": abs(Eb_crit),
            "dimensionless_scale_invariance_rel_err": scale_inv_err,
        },
        "unshifted_vs_shifted_UV_large_regulator_counterexample": {
            "N": N_ce,
            "lambda_F": lam_F_unit,
            "X_star": Xs_ce,
            "t_delta2_over_lambda_max2": d2_ce / lmax2_ce,
            "Lambda_crit2": lcrit_ce,
            "lambda_max2": lmax2_ce,
            "lambda_max2_plus_delta2": lmax2_ce + d2_ce,
            "unshifted_S_norm_UV_lmax2_over_cF_N2": s_unshifted_ce_ratio,
            "shifted_S_norm_UV_lmax2_plus_d2_over_cF_N2": s_shifted_ce_ratio,
        },
        "bare_turnover_vs_UV_positivity_2D_S2_N": {
            "last_positive_S_F_bare_N": s2_sf_last_pos,
            "first_negative_S_F_bare_N": s2_sf_last_pos + 1,
            "last_positive_S_norm_bare_N": s2_sbare_last_pos,
            "first_negative_S_norm_bare_N": s2_sbare_last_pos + 1,
            "rows": s2_domain_table,
        },
        "bare_turnover_vs_UV_positivity_4D_S2m_x_S2m": {
            "last_positive_S_norm_bare_m": m_last_pos_4d,
            "last_positive_S_norm_bare_N": m_last_pos_4d * m_last_pos_4d,
            "first_negative_S_norm_bare_m": m_last_pos_4d + 1,
            "first_negative_S_norm_bare_N": (m_last_pos_4d + 1) ** 2,
            "rows": s2xs2_domain_table,
        },
        "bare_turnover_vs_UV_positivity_6D_S2m_cubed": {
            "last_positive_S_norm_bare_m": m_last_pos_6d,
            "last_positive_S_norm_bare_N": m_last_pos_6d ** 3,
            "first_negative_S_norm_bare_m": m_last_pos_6d + 1,
            "first_negative_S_norm_bare_N": (m_last_pos_6d + 1) ** 3,
            "rows": s2cubed_domain_table,
        },
        "unit_species_lock_continuum_positivity": {
            "lambda_F": lam_F_unit,
            "regulator_rate_condition": "alpha_N * delta_N^2 -> 0^+ with |ln(alpha_N * delta_N^2)| = o(N^2)",
            "admissible_sequence_tested": "alpha_N * delta_N^2 = N^{-2}",
            "X_star_target": 1.0,
            "continuum_limit_e_over_e_minus_1": continuum_target,
            "rows": species_lock_rows,
            "non_admissible_exponential_regulator_shift_demo": {
                "N": N_exp,
                "c_exp": c_exp_rate,
                "sequence": "alpha_N * delta_N^2 = exp(-c_exp * N^2)",
                "X_star": X_exp,
                "S_norm_UV_over_cF_N2": ratio_exp_reg,
                "shifted_limit_e_over_e_minus_1_plus_cexp": shifted_exp_target,
                "abs_diff_vs_e_over_e_minus_1_plus_cexp": abs(ratio_exp_reg - shifted_exp_target),
                "negative_control_rejected_unshifted_limit": nc_exp_rate_ok,
            },
        },
        "negative_control_bare_N144_turnover_detected": nc_n144_ok,
    }


# =============================================================================
# 5. End-to-End Serialized-Payload Integrity Validator & Timing-Free JSON Output
# =============================================================================

def _validate_cfg_record(rec, label, expected_k=None, expected_N=None, max_grad=1e-6):
    """Recompute and verify all derived fields of an analyze_config record directly from serialized values."""
    k = int(rec["k"])
    N = int(rec["N"])
    if expected_k is not None:
        _check(k == expected_k, f"{label}: expected k={expected_k}, got {k}")
    if expected_N is not None:
        _check(N == expected_N, f"{label}: expected N={expected_N}, got {N}")
    spin_dim = 1 << k
    dof = 2 * k * (N * N - 1)
    _check(rec["d"] == 2 * k and rec["spin_dim"] == spin_dim, f"{label}: (d, spin_dim) mismatch")
    _check(rec["bosonic_traceless_dof"] == dof, f"{label}: bosonic_traceless_dof mismatch")
    _check(rec["E_norm"] > 0.0 and rec["E_tot"] > 0.0, f"{label}: non-positive action")
    _check(abs(rec["E_tot"] - spin_dim * rec["E_norm"]) < 1e-11, f"{label}: E_tot != 2^k E_norm")
    _check(abs(rec["E_raw_p22"] - (spin_dim / 4.0) * rec["E_norm"]) < 1e-12, f"{label}: E_raw_p22 mismatch")
    _check(abs(rec["E_norm_per_bosonic_dof"] - rec["E_norm"] / float(dof)) < 1e-13, f"{label}: E_norm/DOF mismatch")
    _check(abs(rec["E_tot_per_bosonic_dof"] - rec["E_tot"] / float(dof)) < 1e-12, f"{label}: E_tot/DOF mismatch")
    _check(abs(rec["ker_DK_over_2k"] - float(rec["ker_DK"]) / float(spin_dim)) < 1e-13, f"{label}: ker_DK_over_2k mismatch")
    _check(0.0 <= rec["grad_inf"] < max_grad, f"{label}: grad_inf={rec['grad_inf']} violates < {max_grad}")

    ge = np.asarray(rec["gram_eigs"], dtype=np.float64)
    gsv = np.asarray(rec["gram_singular_values"], dtype=np.float64)
    _check(ge.shape == (2 * k,) and gsv.shape == (2 * k,), f"{label}: gram_eigs shape mismatch")
    _check(bool(np.all(ge >= 0.0)) and bool(np.all(np.diff(ge) <= 1e-13)), f"{label}: gram_eigs not sorted >= 0")
    _check(float(np.max(np.abs(gsv - np.sqrt(ge)))) < 1e-13, f"{label}: gram_singular_values != sqrt(gram_eigs)")
    scale = max(float(ge[0]), 1e-15)
    rk4 = int(np.sum(ge > 1e-4 * scale))
    rk6 = int(np.sum(ge > 1e-6 * scale))
    _check(rec["gram_rank_1e4"] == rk4, f"{label}: gram_rank_1e4={rec['gram_rank_1e4']} != recomputed {rk4}")
    _check(rec["gram_rank_1e6"] == rk6, f"{label}: gram_rank_1e6={rec['gram_rank_1e6']} != recomputed {rk6}")


def validate_assembled_payload(payload):
    """
    Validate the assembled results_payload dictionary directly before/after JSON serialization
    by recomputing all derived quantities, margins, discrepancies, and ordering flags from primary
    serialized fields so no dropped row, stale summary table, uncertified gradient, or inconsistent
    rank/ratio/margin/error field can pass.
    """
    if "parameters" in payload:
        params = payload["parameters"]
        _check(
            params["k_range"] == [1, 2, 3, 4, 5, 6]
            and params["d_range"] == [2, 4, 6, 8, 10, 12]
            and params["spinor_dim_range"] == [2, 4, 8, 16, 32, 64]
            and params["alpha"] == ALPHA_BASE
            and params["c_F"] == CF_BASE
            and params["delta2_baseline"] == D2_BASE
            and params["lambda_ref2_bare_default"] == 1.0
            and params["c2_overflow_guard_u_max"] == U_MAX
            and params["overflow_guard_activations"] == 0
            and 0.0 < params["max_alpha_x_observed"] <= U_MAX,
            "Top-level parameters block failed payload audit",
        )

    sec1 = payload["section_1_cl2k_algebra_and_embedding"]
    sec2 = payload["section_2_transverse_opening_daleckii_krein"]
    sec3 = payload["section_3_unconstrained_cl12_and_seeded_geometries"]
    sec4 = payload["section_4_pillar2_positivity_domain_and_barriers"]

    # Section 1 exact index sets & tolerances
    cl_rows = sec1["cl2k_chiral_verification_k1_to_k6"]
    emb_rows = sec1["spinor_multiplicity_embedding_pairs_15"]
    _check(bool(sec1["negative_control_cl4_anticommutator_rejected"]), "Section 1 negative control flag false")
    _check([r["k"] for r in cl_rows] == [1, 2, 3, 4, 5, 6], "Section 1 k list mismatch")
    for r in cl_rows:
        _check(
            r["d"] == 2 * r["k"]
            and r["spin_dim"] == (1 << r["k"])
            and r["chiral_dim"] == (1 << (r["k"] - 1))
            and 0.0 <= r["clifford_anticomm_err"] < 1e-14
            and 0.0 <= r["hermiticity_err"] < 1e-15
            and 0.0 <= r["chirality_anticomm_err"] < 1e-15
            and 0.0 <= r["chiral_block_unitarity_err"] < 1e-15
            and 0.0 <= r["full_vs_chiral_spectrum_max_err"] < 1e-13
            and 0.0 <= r["full_vs_chiral_action_rel_err"] < 1e-13
            and 0.0 <= r["grad_fd2_rel_err"] < 1e-7
            and 0.0 <= r["grad_fd4_rel_err"] < 1e-10,
            f"Section 1 row k={r['k']} failed payload audit",
        )
    expected_pairs = [(m, k) for m in range(1, 6) for k in range(m + 1, 7)]
    _check([(r["m"], r["k"]) for r in emb_rows] == expected_pairs, "Section 1 15 embedding pairs mismatch")
    for r in emb_rows:
        _check(
            r["multiplicity_2_pow_k_minus_m"] == (1 << (r["k"] - r["m"]))
            and 0.0 <= r["operator_tensor_identity_frob_err"] < 1e-13
            and 0.0 <= r["spectrum_multiplicity_max_err"] < 1e-13
            and 0.0 <= r["S_norm_rel_err"] < 1e-13
            and 0.0 <= r["S_tot_ratio_err"] < 1e-13
            and 0.0 <= r["occupied_grad_rel_err"] < 1e-12
            and 0.0 <= r["transverse_grad_max_abs"] < 1e-11,
            f"Section 1 embedding pair ({r['m']},{r['k']}) failed payload audit",
        )

    # Section 2 exact index sets, recomputed eigenvalue inertias, & Term I/II consistency
    cl12_alg = sec2["cl12_crossterm_ward_and_o8_equivariance"]
    ct_rows = cl12_alg["Cl12_S2_3_crossterm_and_DK_split"]
    _check([c["axis_1based"] for c in ct_rows] == [8, 12], "Section 2C crossterm axes != [8, 12]")
    for c in ct_rows:
        dI = abs(c["term_I_full_Cl12"] - c["term_I_reduced_4N2"])
        dII = abs(c["term_II_full_Cl12"] - c["term_II_reduced_4N2"])
        rI = dI / max(1.0, abs(c["term_I_full_Cl12"]))
        rII = dII / max(1.0, abs(c["term_II_full_Cl12"]))
        _check(
            c["frob_norm_sq_D0_Vnu"] > 1.0
            and 0.0 <= c["operator_identity_frob_err"] < 1e-13
            and 0.0 <= c["closed_form_norm_sq_err"] < 1e-11
            and abs(c["term_I_abs_diff"] - dI) < 1e-15
            and abs(c["term_II_abs_diff"] - dII) < 1e-15
            and abs(c["term_I_rel_diff"] - rI) < 1e-15
            and abs(c["term_II_rel_diff"] - rII) < 1e-15
            and dI < 2e-13
            and dII < 2e-13
            and rI < 2e-14
            and rII < 2e-14,
            f"Section 2C crossterm axis {c['axis_1based']} failed payload audit",
        )
    _check(
        "Cl12_S2_3_sign_flipped_H_II_frob_err" in cl12_alg
        and cl12_alg["Cl12_N5_crystal_crossterm_frob_norm_sq"] > 1.0
        and 0.0 <= cl12_alg["Cl12_N5_crystal_crossterm_rel_err"] < 1e-13
        and 0.0 <= cl12_alg["nonstationary_grassmannian_ward_identity_rel_err"] < 1e-11
        and 0.0 <= cl12_alg["center_nullspace_max_err"] < 1e-11
        and 0.0 <= cl12_alg["spinor_reflection_unitary_max_err"] < 1e-14
        and cl12_alg["Cl12_O8_det_proper_trials"] == 2
        and cl12_alg["Cl12_O8_det_improper_trials"] == 2
        and 0.0 <= cl12_alg["Cl12_O8_action_equivariance_max_diff"] < 1e-13
        and 0.0 <= cl12_alg["Cl12_O8_grad_equivariance_max_diff"] < 1e-12
        and cl12_alg["Cl12_S2_3_omitted_H_II_frob_err"] > 30.0
        and cl12_alg["Cl12_S2_3_sign_flipped_H_II_frob_err"] > 60.0
        and abs(cl12_alg["Cl12_S2_3_sign_flipped_H_II_frob_err"] - 2.0 * cl12_alg["Cl12_S2_3_omitted_H_II_frob_err"])
        < 1e-6
        and 0.0 <= cl12_alg["Cl12_S2_3_all_8_axes_max_fd_frob_err"] < 1e-7
        and 0.0 <= cl12_alg["Cl12_S2_3_axis8_fd_frob_err"] < 1e-7
        and 0.0 <= cl12_alg["Cl12_S2_3_axis12_fd_frob_err"] < 1e-7
        and 0.0 <= cl12_alg["Cl12_S2_3_all_8_axes_max_pairwise_frob_diff"] < 1e-8
        and 0.0 <= cl12_alg["Cl12_S2_3_max_occupied_transverse_entry"] < 1e-7
        and 0.0 <= cl12_alg["Cl12_S2_3_max_cross_transverse_entry"] < 1e-7
        and 0.0 <= cl12_alg["Cl12_S2_3_finite_eta_other_transverse_grad_max"] < 1e-12,
        "Section 2C Ward/O(8)/FD/negative-control summary failed payload audit",
    )

    s2_h_rows = sec2["S2_N_transverse_hessian_N3_to_N8"]
    _check([r["N"] for r in s2_h_rows] == [3, 4, 5, 6, 7, 8], "Section 2A S^2_N N list != [3,4,5,6,7,8]")
    for r in s2_h_rows:
        evs = np.asarray(r["eigenvalues"], dtype=np.float64)
        _check(evs.shape == (r["N"] * r["N"],) and bool(np.all(np.diff(evs) >= -1e-13)), f"S^2_{r['N']} eigenvalues invalid")
        nn = int(np.sum(evs < -1e-5))
        nz = int(np.sum(np.abs(evs) <= 1e-5))
        np_pos = int(np.sum(evs > 1e-5))
        l2_blk = evs[4:9] if r["N"] in (3, 4) else evs[:5]
        _check(
            nz == 4
            and r["inertia"] == [nn, nz, np_pos]
            and r["n_neg"] == nn
            and r["n_zero"] == nz
            and r["n_pos"] == np_pos
            and r["n_neg_in_Cl12_8_axes"] == 8 * nn
            and abs(r["ev_min"] - float(np.min(evs))) < 1e-14
            and abs(r["min_pos_ev"] - float(np.min(evs[evs > 1e-5]))) < 1e-14
            and float(np.max(np.abs(l2_blk - l2_blk[0]))) < 1e-10
            and 0.0 <= r["grad_inf_4D"] < 1e-11
            and 0.0 <= r["ward_identity_max_err"] < 1e-9
            and r["goldstone_rank"] == 4
            and 0.0 <= r["goldstone_residual_frob"] < 1e-11
            and r["H_I_min"] < -10.0
            and r["H_II_min_non_goldstone"] > 5.0,
            f"S^2_{r['N']} inertia/eigenvalue consistency failed",
        )
        if r["N"] in (3, 4):
            _check(
                nn == 0 and abs(r["min_non_goldstone_ev"] - float(l2_blk[0])) < 1e-12 and r["min_non_goldstone_ev"] > 0.02,
                f"S^2_{r['N']} local stability check failed",
            )
        else:
            _check(
                nn >= 5 and abs(r["min_non_goldstone_ev"] - float(evs[0])) < 1e-12 and r["ev_min"] < -2.0,
                f"S^2_{r['N']} tachyon check failed",
            )
    _check(
        0.0 <= s2_h_rows[0]["fd_frob_err_Cl12_axis8"] < 1e-7 and 0.0 <= s2_h_rows[0]["fd_frob_err_Cl12_axis12"] < 1e-7,
        "S^2_3 Cl_12 FD errors missing or >= 1e-7",
    )

    cr_h_rows = sec2["PhaseIII_4D_crystals_N4_to_N10"]
    _check([r["N"] for r in cr_h_rows] == [4, 5, 6, 7, 8, 9, 10], "Section 2B crystal N list != [4..10]")
    exp_cr_in = {4: [0, 4, 12], 5: [3, 5, 17], 6: [4, 5, 27], 7: [7, 5, 37], 8: [9, 5, 50], 9: [12, 5, 64], 10: [12, 5, 83]}
    for r in cr_h_rows:
        _check(
            r["inertia"] == exp_cr_in[r["N"]]
            and r["n_neg_per_extra_axis"] == exp_cr_in[r["N"]][0]
            and r["n_zero"] == exp_cr_in[r["N"]][1]
            and r["n_pos"] == exp_cr_in[r["N"]][2]
            and r["goldstone_rank"] == exp_cr_in[r["N"]][1]
            and r["gram_rank_1e4"] == exp_cr_in[r["N"]][1] - 1
            and r["n_neg_in_Cl12_8_axes"] == 8 * r["n_neg_per_extra_axis"]
            and len(r["negative_eigenvalues"]) == r["n_neg_per_extra_axis"]
            and 0.0 <= r["grad_inf_4D"] < 1e-6
            and 0.0 <= r["ward_identity_max_err"] < 1e-9
            and 0.0 <= r["goldstone_residual_frob"] < 5e-6
            and r["H_I_min"] < -15.0
            and r["H_II_min_non_goldstone"] > 4.0,
            f"4D crystal N={r['N']} payload audit failed",
        )
        if r["N"] >= 5:
            _check(
                abs(r["ev_min"] - min(r["negative_eigenvalues"])) < 1e-14 and r["ev_min"] < -3.0,
                f"4D crystal N={r['N']} negative_eigenvalues mismatch",
            )
        if r["N"] in (4, 5):
            _check(
                0.0 <= r["fd_frob_err_Cl12_axis8"] < 1e-7 and 0.0 <= r["fd_frob_err_Cl12_axis12"] < 1e-7,
                f"4D crystal N={r['N']} Cl_12 FD check failed",
            )

    d2_sens = sec2["delta2_regulator_sensitivity_N5_N6"]
    _check(
        [(r["N"], r["delta2"]) for r in d2_sens] == [(N, d2) for N in (5, 6) for d2 in (0.02, 0.005, 0.001)],
        "Section 2D (N, delta2) grid mismatch",
    )
    exp_d2_in = {
        (5, 0.02): [0, 5, 20],
        (5, 0.005): [3, 5, 17],
        (5, 0.001): [3, 5, 17],
        (6, 0.02): [5, 5, 26],
        (6, 0.005): [4, 5, 27],
        (6, 0.001): [4, 5, 27],
    }
    for r in d2_sens:
        key_d2 = (r["N"], r["delta2"])
        _check(
            r["inertia"] == exp_d2_in[key_d2]
            and r["inertia"] == [r["n_neg"], r["n_zero"], r["n_pos"]]
            and r["n_neg"] + r["n_zero"] + r["n_pos"] == r["N"] * r["N"]
            and r["n_zero"] == 5,
            f"Section 2D N={r['N']} d2={r['delta2']} inertia failed payload audit",
        )
        if key_d2 == (5, 0.02):
            _check(r["min_non_goldstone_ev"] > 0.5, "Expected N=5, d2=0.02 min_non_goldstone_ev > 0.5")
        else:
            _check(r["ev_min"] < -1.5, f"Section 2D {key_d2} expected ev_min < -1.5, got {r['ev_min']}")

    # Section 3 complete 24-cell sweep (88 seeds total), N=5 condensation, N=4 d2 scan, & 8 seeded geometries
    sweep = sec3["unconstrained_k1_to_k6_sweep"]
    _check(sorted(sweep.keys()) == ["N=2", "N=3", "N=4", "N=5"], "Section 3A sweep keys mismatch")
    for N in [2, 3, 4, 5]:
        rows_N = sweep[f"N={N}"]
        _check([r["k"] for r in rows_N] == [1, 2, 3, 4, 5, 6], f"Section 3A N={N} k list mismatch")
        for r in rows_N:
            k_cur = r["k"]
            _validate_cfg_record(r, f"sweep[N={N},k={k_cur}]", expected_k=k_cur, expected_N=N, max_grad=1e-6)
            if k_cur == 1:
                _check(
                    r["ker_DK"] == 2 * N
                    and abs(r["ker_DK_over_2k"] - float(N)) < 1e-12
                    and r["E_norm"] > rows_N[1]["E_norm"],
                    f"sweep[N={N},k=1] centralizer zero-mode excess check failed",
                )
            else:
                _check(
                    r["ker_DK"] == (1 << k_cur) and abs(r["ker_DK_over_2k"] - 1.0) < 1e-12,
                    f"sweep[N={N},k={k_cur}] minimal-kernel check failed",
                )
            exp_seeds = (
                [1, 2]
                if (N == 5 and k_cur == 6)
                else ([1, 2, 3] if (N == 5 or (N == 4 and k_cur == 6)) else [1, 2, 3, 4])
            )
            sruns = r["seed_runs"]
            _check([s["seed"] for s in sruns] == exp_seeds, f"sweep[N={N},k={k_cur}] expected seeds {exp_seeds}")
            _check(
                r["seed_ranks_1e4"] == [s["gram_rank_1e4"] for s in sruns]
                and all(0.0 <= s["grad_inf"] < 1e-6 for s in sruns)
                and abs(r["E_norm"] - min(s["E_norm"] for s in sruns)) < 1e-14,
                f"sweep[N={N},k={k_cur}] seed_runs summary mismatch",
            )
    _check(
        sweep["N=4"][2]["seed_ranks_1e4"] == [3, 3, 3, 3]
        and all(abs(s["E_norm"] - sweep["N=4"][1]["E_norm"]) < 1e-7 for s in sweep["N=4"][2]["seed_runs"]),
        "Expected all 4 random seeds at (N=4, k=3) to match rank-3 S^2_4 energy and rank",
    )

    cond5 = sec3["N5_tachyon_condensation_in_Cl12"]
    _check(0.0 <= cond5["grad_inf_4D_embedded"] < 1e-6, "N=5 embedded 4D crystal grad_inf >= 1e-6")
    _validate_cfg_record(cond5["relaxed_in_Cl12"], "N5_condensation_relaxed", expected_k=6, expected_N=5, max_grad=1e-6)
    _check(
        cond5["relaxed_in_Cl12"]["gram_rank_1e4"] == 5
        and abs(cond5["dE_norm"] - (cond5["relaxed_in_Cl12"]["E_norm"] - cond5["E_norm_4D_embedded"])) < 1e-12
        and cond5["dE_norm"] < -0.05
        and abs(cond5["relaxed_in_Cl12"]["E_norm"] - sweep["N=5"][2]["E_norm"]) < 1e-6,
        "N=5 tachyon condensation payload consistency failed",
    )

    n4_scan = sec3["N4_delta2_scan_k2_k4_k6"]
    _check(
        [(r["delta2"], r["k"]) for r in n4_scan] == [(d2, k) for d2 in (0.02, 0.005, 0.001) for k in (2, 4, 6)],
        "Section 3C (delta2, k) grid mismatch",
    )
    for r in n4_scan:
        _validate_cfg_record(r, f"N4_d2_scan[d2={r['delta2']},k={r['k']}]", expected_k=r["k"], expected_N=4, max_grad=1e-6)

    seeded = sec3["seeded_higher_d_geometries"]
    expected_seeded_keys = sorted(
        [
            "N=3_fuzzy_CP2_8mat",
            "N=4_fuzzy_S4_5mat_Spin5",
            "N=4_fuzzy_S2xS2_6mat_Cl12",
            "N=4_fuzzy_S2xS2_6mat_minimal_Cl6",
            "N=5_SO5_vector_10mat",
            "N=6_fuzzy_S2_3xS2_2_6mat",
            "N=8_fuzzy_S6_Spin7_7mat",
            "N=8_fuzzy_S2xS2xS2_9mat",
        ]
    )
    _check(sorted(seeded.keys()) == expected_seeded_keys, "Section 3D seeded_higher_d_geometries keys mismatch")
    for key_5, exp_N, exp_k in [
        ("N=3_fuzzy_CP2_8mat", 3, 6),
        ("N=4_fuzzy_S4_5mat_Spin5", 4, 6),
        ("N=4_fuzzy_S2xS2_6mat_Cl12", 4, 6),
        ("N=4_fuzzy_S2xS2_6mat_minimal_Cl6", 4, 3),
        ("N=5_SO5_vector_10mat", 5, 6),
    ]:
        _validate_cfg_record(seeded[key_5]["radial_stationary"], f"{key_5}.radial", exp_k, exp_N, max_grad=1e-6)
        _validate_cfg_record(seeded[key_5]["relaxed_from_1e3_noise"], f"{key_5}.relaxed", exp_k, exp_N, max_grad=1e-6)
    _check(
        abs(seeded["N=4_fuzzy_S4_5mat_Spin5"]["radial_stationary"]["ker_DK_over_2k"] - 6.0) < 1e-12
        and seeded["N=4_fuzzy_S4_5mat_Spin5"]["relaxed_from_1e3_noise"]["gram_rank_1e4"] == 6
        and abs(
            seeded["N=4_fuzzy_S4_5mat_Spin5"]["relaxed_from_1e3_noise"]["E_norm"]
            - seeded["N=4_fuzzy_S2xS2_6mat_Cl12"]["radial_stationary"]["E_norm"]
        )
        < 1e-7,
        "Fuzzy S^4 -> S^2_2 x S^2_2 collapse audit failed",
    )

    n6_sd = seeded["N=6_fuzzy_S2_3xS2_2_6mat"]
    _validate_cfg_record(n6_sd["radial_Cl6"], "N6_S23xS22.radial_Cl6", 3, 6, max_grad=1.0)
    _check(0.5 < n6_sd["radial_Cl6"]["grad_inf"] < 0.7, "Unexpected equal-radius grad_inf on N=6 S^2_3 x S^2_2")
    _validate_cfg_record(n6_sd["relaxed_Cl6"], "N6_S23xS22.relaxed_Cl6", 3, 6, max_grad=1e-6)
    _validate_cfg_record(n6_sd["relaxed_Cl12_direct"], "N6_S23xS22.relaxed_Cl12", 6, 6, max_grad=1e-6)
    _check(
        abs(n6_sd["relaxed_Cl6"]["E_norm"] - n6_sd["relaxed_Cl12_direct"]["E_norm"]) < 1e-12
        and abs(
            n6_sd["Cl12_vs_Cl6_E_norm_abs_diff"]
            - abs(n6_sd["relaxed_Cl6"]["E_norm"] - n6_sd["relaxed_Cl12_direct"]["E_norm"])
        )
        < 1e-15,
        "N=6 Cl6 vs Cl12 mismatch",
    )

    s6_sd = seeded["N=8_fuzzy_S6_Spin7_7mat"]
    _validate_cfg_record(s6_sd["radial_stationary_Cl8"], "N8_S6.radial_Cl8", 4, 8, max_grad=1e-6)
    _validate_cfg_record(s6_sd["radial_stationary_Cl12_direct"], "N8_S6.radial_Cl12", 6, 8, max_grad=1e-6)
    _validate_cfg_record(s6_sd["perturbed_max50iter_descent_Cl8"], "N8_S6.bounded_descent", 4, 8, max_grad=10.0)
    _check(
        1 <= s6_sd["executed_lbfgs_nit"] <= 50
        and abs(s6_sd["radial_stationary_Cl8"]["ker_DK_over_2k"] - 15.0) < 1e-12
        and s6_sd["radial_stationary_Cl12_direct"]["ker_DK"] == 15 * 64
        and abs(s6_sd["radial_stationary_Cl8"]["E_norm"] - s6_sd["radial_stationary_Cl12_direct"]["E_norm"]) < 1e-11
        and abs(
            s6_sd["dE_norm_after_bounded_descent"]
            - (s6_sd["perturbed_max50iter_descent_Cl8"]["E_norm"] - s6_sd["radial_stationary_Cl8"]["E_norm"])
        )
        < 1e-12
        and s6_sd["dE_norm_after_bounded_descent"] < -10.0
        and s6_sd["perturbed_max50iter_descent_Cl8"]["ker_DK_over_2k"] < 15.0,
        "N=8 fuzzy S^6 payload consistency failed",
    )

    s2c_sd = seeded["N=8_fuzzy_S2xS2xS2_9mat"]
    _validate_cfg_record(s2c_sd["radial_stationary_Cl10"], "N8_S2cubed.Cl10", 5, 8, max_grad=1e-12)
    _validate_cfg_record(s2c_sd["radial_stationary_Cl12_direct"], "N8_S2cubed.Cl12", 6, 8, max_grad=1e-12)
    _check(abs(s2c_sd["radial_stationary_Cl10"]["E_norm"] - s2c_sd["radial_stationary_Cl12_direct"]["E_norm"]) < 1e-12, "N=8 Cl10/Cl12 diff")

    # Section 4 exact cross-consistency with sweep, tight headline ratios, analytic lower bounds, & positivity tables
    barriers = sec4["finite_N_k6_over_k2_action_barriers"]
    _check([b["N"] for b in barriers] == [2, 3, 4, 5], "Section 4 barrier_rows N list != [2,3,4,5]")
    tight_tot_bounds = {2: (15.999999, 16.000001), 3: (15.999999, 16.000001), 4: (15.762, 15.764), 5: (15.742, 15.744)}
    tight_dof_bounds = {2: (5.333333, 5.333334), 3: (5.333333, 5.333334), 4: (5.254, 5.255), 5: (5.247, 5.248)}
    for b in barriers:
        N = b["N"]
        sw_N = sweep[f"N={N}"]
        rk1, rk2, rk6 = sw_N[0], sw_N[1], sw_N[5]
        recomp_k1_elim = abs(rk1["ker_DK_over_2k"] - float(N)) < 1e-12 and rk1["E_norm"] > rk2["E_norm"]
        recomp_min_tot = all(sw_N[idx]["E_tot"] > rk2["E_tot"] for idx in range(2, 6))
        recomp_min_dof = all(sw_N[idx]["E_tot_per_bosonic_dof"] > rk2["E_tot_per_bosonic_dof"] for idx in (0, 2, 3, 4, 5))
        _check(
            abs(b["E_norm_k1"] - rk1["E_norm"]) < 1e-14
            and abs(b["E_norm_k2"] - rk2["E_norm"]) < 1e-14
            and abs(b["E_norm_k6"] - rk6["E_norm"]) < 1e-14
            and abs(b["ker_DK_over_2k_at_k1"] - rk1["ker_DK_over_2k"]) < 1e-14
            and abs(b["E_tot_k2"] - rk2["E_tot"]) < 1e-12
            and abs(b["E_tot_k6"] - rk6["E_tot"]) < 1e-12
            and abs(b["E_tot_per_dof_k1"] - rk1["E_tot_per_bosonic_dof"]) < 1e-14
            and abs(b["E_tot_per_dof_k2"] - rk2["E_tot_per_bosonic_dof"]) < 1e-14
            and abs(b["E_tot_per_dof_k6"] - rk6["E_tot_per_bosonic_dof"]) < 1e-14
            and abs(b["E_tot_ratio_k6_over_k2"] - (rk6["E_tot"] / rk2["E_tot"])) < 1e-12
            and abs(
                b["E_tot_per_dof_ratio_k6_over_k2"]
                - (rk6["E_tot_per_bosonic_dof"] / rk2["E_tot_per_bosonic_dof"])
            )
            < 1e-12
            and bool(b["k1_eliminated_by_zero_mode_excess_and_E_norm"])
            and recomp_k1_elim
            and bool(b["k2_is_strict_min_of_E_tot_across_minimal_kernel_k2_to_k6"])
            and recomp_min_tot
            and bool(b["k2_is_strict_min_of_E_tot_per_dof_across_all_k1_to_k6"])
            and recomp_min_dof,
            f"Barrier row N={N} inconsistent with sweep table",
        )
        lo_t, hi_t = tight_tot_bounds[N]
        lo_d, hi_d = tight_dof_bounds[N]
        _check(lo_t <= b["E_tot_ratio_k6_over_k2"] <= hi_t, f"N={N} E_tot ratio {b['E_tot_ratio_k6_over_k2']} outside [{lo_t},{hi_t}]")
        _check(lo_d <= b["E_tot_per_dof_ratio_k6_over_k2"] <= hi_d, f"N={N} DOF ratio outside [{lo_d},{hi_d}]")

    # Validate direct unnormalized full-trace N=3 crosscheck, matrix shift invariance, & large-regulator witness
    dc_n3 = sec4["direct_unnormalized_full_trace_N3_crosscheck"]
    _check(
        abs(dc_n3["S_tot_direct_k2"] - barriers[1]["E_tot_k2"]) < 1e-9
        and abs(dc_n3["S_tot_direct_k6"] - barriers[1]["E_tot_k6"]) < 1e-8
        and abs(dc_n3["ratio_k6_over_k2"] - (dc_n3["S_tot_direct_k6"] / dc_n3["S_tot_direct_k2"])) < 1e-12
        and abs(dc_n3["ratio_k6_over_k2"] - 16.0) < 1e-11,
        "Direct unnormalized N=3 full-trace crosscheck failed payload audit",
    )
    msi = sec4["matrix_shift_and_dimensionless_scale_invariance"]
    _check(
        msi["N4_Lambda_crit2"] > 0.0
        and 0.0 <= msi["S_norm_at_Lambda_crit2_abs"] < 1e-13
        and 0.0 <= msi["dimensionless_scale_invariance_rel_err"] < 1e-13,
        "Matrix shift / dimensionless scale invariance block failed payload audit",
    )
    ce_uv = sec4["unshifted_vs_shifted_UV_large_regulator_counterexample"]
    _check(
        ce_uv["N"] == 200
        and abs(ce_uv["lambda_F"] - (math.e - 1.0)) < 1e-14
        and ce_uv["unshifted_S_norm_UV_lmax2_over_cF_N2"] < -0.15
        and ce_uv["shifted_S_norm_UV_lmax2_plus_d2_over_cF_N2"] > 0.50
        and abs(
            (ce_uv["shifted_S_norm_UV_lmax2_plus_d2_over_cF_N2"] - ce_uv["unshifted_S_norm_UV_lmax2_over_cF_N2"])
            - math.log(1.0 + ce_uv["t_delta2_over_lambda_max2"])
        )
        < 1e-12
        and bool(sec4["negative_control_bare_N144_turnover_detected"]),
        "Large-regulator witness / N=144 negative control failed payload audit",
    )

    # Validate ALL 13 fields of every row in analytic_global_k2_sector_lower_bounds_N2_to_N5 (incl. N=2 upper bound & margins!)
    lb_rows = sec4["analytic_global_k2_sector_lower_bounds_N2_to_N5"]
    _check([r["N"] for r in lb_rows] == [2, 3, 4, 5], "Analytic lower-bound N list != [2,3,4,5]")
    s2_by_N = {r["N"]: r for r in s2_h_rows}
    for r in lb_rows:
        N = r["N"]
        xm = r["x_min"]
        _check(xm > 0.0, f"Analytic lower-bound x_min <= 0 at N={N}")
        p0 = -CF_BASE * math.log(D2_BASE)
        pm = (xm * math.exp(ALPHA_BASE * xm)) / float(N) - CF_BASE * math.log(xm + D2_BASE)
        pp_m = ((1.0 + ALPHA_BASE * xm) * math.exp(ALPHA_BASE * xm)) / float(N) - CF_BASE / (xm + D2_BASE)
        L1 = p0 + float(N * N - 1) * pm
        LN = float(N) * p0 + float(N * N - N) * pm
        b_equiv = (4.0 / 3.0) * L1
        b_tot = 8.0 * L1
        e_s2 = r["E_norm_S2_N"]
        e_tot_s2 = r["E_tot_k2_S2_N"]
        m_k1 = LN - e_s2
        m_dof = b_equiv - e_s2
        m_tot = b_tot - e_tot_s2
        _check(
            L1 > 0.0
            and e_s2 > 0.0
            and abs(pp_m) < 1e-13
            and abs(r["phi0_at_0"] - p0) < 1e-13
            and abs(r["phi0_at_x_min"] - pm) < 1e-13
            and abs(r["L_1_universal_norm_lower_bound"] - L1) < 1e-12
            and abs(r["L_N_k1_norm_lower_bound"] - LN) < 1e-12
            and abs(r["min_k_ge_3_equivalent_k2_norm_bound_4_3_L1"] - b_equiv) < 1e-12
            and abs(r["min_k_ge_3_total_action_lower_bound_8_L1"] - b_tot) < 1e-12
            and abs(e_tot_s2 - 4.0 * e_s2) < 1e-12
            and abs(r["strict_margin_k1_vs_k2_norm"] - m_k1) < 1e-12
            and abs(r["strict_margin_k_ge_3_vs_k2_per_dof_equiv_norm"] - m_dof) < 1e-12
            and abs(r["strict_margin_k_ge_3_vs_k2_total_action"] - m_tot) < 1e-11
            and r["strict_margin_k1_vs_k2_norm"] > 0.5
            and r["strict_margin_k_ge_3_vs_k2_per_dof_equiv_norm"] > 0.5
            and r["strict_margin_k_ge_3_vs_k2_total_action"] > 10.0,
            f"Analytic lower-bound / margin formula mismatch at N={N}",
        )
        # Cross-check sphere upper bound E_norm_S2_N independently for ALL N in {2, 3, 4, 5}!
        if N in (2, 3, 4):
            _check(
                abs(e_s2 - sweep[f"N={N}"][1]["E_norm"]) < 1e-8,
                f"S^2_{N} certificate upper bound mismatch vs Section 3A k=2 sweep",
            )
        if N in s2_by_N:
            _check(abs(e_s2 - s2_by_N[N]["E_norm_S2"]) < 1e-10, f"S^2_{N} energy mismatch vs Section 2A")

    # Validate frozen vs adaptive UV reference dynamics & recompute common frozen L_0 ratios from sweep!
    uv_dyn = sec4["frozen_vs_adaptive_UV_reference_dynamics_check"]
    _check(
        bool(uv_dyn["negative_control_adaptive_L_UV_hessian_distortion_detected"]),
        "Adaptive L_UV negative control flag false",
    )
    dyn_rows = uv_dyn["S2_4_and_S2_5_frozen_vs_differentiated_adaptive_checks"]
    _check([r["N"] for r in dyn_rows] == [4, 5], "UV dynamics N list != [4, 5]")
    for r in dyn_rows:
        N_d = r["N"]
        lmax2_d = r["L0_frozen_lmax2_plus_d2"] - D2_BASE
        exp_rad_shift = 2.0 * CF_BASE * float(N_d * N_d) * lmax2_d / r["L0_frozen_lmax2_plus_d2"]
        _check(
            r["L0_frozen_lmax2_plus_d2"] > D2_BASE
            and r["S_norm_at_L0"] > 0.0
            and abs(r["analytic_adaptive_radial_shift_2_cF_N2_lmax2_over_L0"] - exp_rad_shift) < 1e-12
            and abs(r["frozen_L0_radial_dS_ds"]) < 1e-8
            and abs(r["adaptive_L_UV_radial_dS_ds"] - exp_rad_shift) < 1e-5
            and r["adaptive_L_UV_radial_dS_ds"] > 7.0
            and abs(r["frozen_L0_transverse_Y20_d2S_dt2"] - s2_by_N[N_d]["min_non_goldstone_ev"]) < 1e-7
            and r["adaptive_L_UV_transverse_Y20_d2S_dt2"] - r["frozen_L0_transverse_Y20_d2S_dt2"] > 10.0
            and r["adaptive_L_UV_transverse_Y20_d2S_dt2"] > 8.0,
            f"UV dynamics check failed at N={N_d}",
        )
    _check(
        dyn_rows[0]["frozen_L0_transverse_Y20_d2S_dt2"] > 0.02
        and dyn_rows[1]["frozen_L0_transverse_Y20_d2S_dt2"] < -2.0
        and dyn_rows[1]["adaptive_L_UV_transverse_Y20_d2S_dt2"] > 8.0,
        "S^2_4 / S^2_5 frozen vs adaptive Y20 curvature audit failed",
    )

    common_rows = uv_dyn["common_frozen_L0_cross_k_ordering_N2_to_N5"]
    _check([r["N"] for r in common_rows] == [2, 3, 4, 5], "Common frozen L_0 N list != [2,3,4,5]")
    for r in common_rows:
        N_c = r["N"]
        sw_c = sweep[f"N={N_c}"]
        L0_exp = max(c["lambda_max_DK"] ** 2 + D2_BASE for c in sw_c)
        sh_exp = CF_BASE * float(N_c * N_c) * math.log(L0_exp)
        en_exp = [c["E_norm"] + sh_exp for c in sw_c]
        et_exp = [(1 << c["k"]) * (c["E_norm"] + sh_exp) for c in sw_c]
        ed_exp = [et_exp[idx] / float(sw_c[idx]["bosonic_traceless_dof"]) for idx in range(6)]
        min_tot_exp = all(et_exp[idx] > et_exp[1] for idx in range(2, 6))
        min_dof_exp = all(ed_exp[idx] > ed_exp[1] for idx in (0, 2, 3, 4, 5))
        rat_exp = et_exp[5] / et_exp[1]
        _check(
            abs(r["L0_common_max_lmax2_plus_d2"] - L0_exp) < 1e-13
            and abs(r["min_S_norm_at_common_L0"] - min(en_exp)) < 1e-12
            and r["min_S_norm_at_common_L0"] > 0.0
            and abs(r["S_tot_ratio_k6_over_k2_at_common_L0"] - rat_exp) < 1e-11
            and 15.75 < r["S_tot_ratio_k6_over_k2_at_common_L0"] <= 16.000001
            and bool(r["k2_unique_min_E_tot_k2_to_k6_at_common_L0"])
            and min_tot_exp
            and bool(r["k2_unique_min_E_tot_per_dof_all_k_at_common_L0"])
            and min_dof_exp,
            f"Common frozen L_0 cross-k ordering recomputation failed at N={N_c}",
        )

    # Validate 2D, 4D, 6D positivity domain tables (including ALL header turnover indices & Lambda_crit2 formulas!)
    t2d = sec4["bare_turnover_vs_UV_positivity_2D_S2_N"]
    _check(
        t2d["last_positive_S_F_bare_N"] == 120
        and t2d["first_negative_S_F_bare_N"] == 121
        and t2d["last_positive_S_norm_bare_N"] == 363
        and t2d["first_negative_S_norm_bare_N"] == 364
        and [r["N"] for r in t2d["rows"]] == [3, 4, 10, 50, 120, 121, 140, 200, 363, 364, 500, 1000],
        "2D domain table header/index mismatch",
    )
    for r in t2d["rows"]:
        N2 = float(r["N"] * r["N"])
        lcrit_exp = math.exp(-r["S_norm_bare_Lambda1"] / (CF_BASE * N2))
        _check(
            r["Lambda_crit2"] > 0.0
            and r["Lambda_crit2"] < r["mu_geom"] < r["lambda_max2_plus_d2"]
            and r["S_norm_UV_lmax2_plus_d2"] > 0.0
            and r["S_norm_UV_lmax2"] > 0.0
            and abs(r["S_norm_bare_Lambda1"] - (r["S_bosonic"] + r["S_fermionic_bare"])) < 1e-10
            and abs(r["S_norm_UV_lmax2_plus_d2"] - (r["S_norm_bare_Lambda1"] + CF_BASE * N2 * math.log(r["lambda_max2_plus_d2"])))
            < 1e-9
            and abs(r["S_norm_UV_lmax2"] - (r["S_norm_bare_Lambda1"] + CF_BASE * N2 * math.log(r["lambda_max2_plus_d2"] - D2_BASE)))
            < 1e-9
            and abs(r["Lambda_crit2"] - lcrit_exp) / lcrit_exp < 1e-11,
            f"2D domain table formula mismatch at N={r['N']}",
        )

    t4d = sec4["bare_turnover_vs_UV_positivity_4D_S2m_x_S2m"]
    _check(
        t4d["last_positive_S_norm_bare_m"] == 11
        and t4d["last_positive_S_norm_bare_N"] == 121
        and t4d["first_negative_S_norm_bare_m"] == 12
        and t4d["first_negative_S_norm_bare_N"] == 144
        and [r["m"] for r in t4d["rows"]] == [2, 3, 5, 8, 10, 11, 12, 13, 15, 20],
        "4D domain table header/index mismatch",
    )
    for r in t4d["rows"]:
        N2 = float(r["N"] * r["N"])
        lcrit_exp = math.exp(-r["S_norm_bare_Lambda1"] / (CF_BASE * N2))
        _check(
            r["N"] == r["m"] * r["m"]
            and r["Lambda_crit2"] > 0.0
            and r["Lambda_crit2"] < r["mu_geom"] < r["lambda_max2_plus_d2"]
            and r["S_norm_UV_lmax2_plus_d2"] > 0.0
            and r["S_norm_UV_lmax2"] > 0.0
            and abs(r["S_norm_UV_lmax2_plus_d2"] - (r["S_norm_bare_Lambda1"] + CF_BASE * N2 * math.log(r["lambda_max2_plus_d2"])))
            < 1e-9
            and abs(r["S_norm_UV_lmax2"] - (r["S_norm_bare_Lambda1"] + CF_BASE * N2 * math.log(r["lambda_max2_plus_d2"] - D2_BASE)))
            < 1e-9
            and abs(r["Lambda_crit2"] - lcrit_exp) / lcrit_exp < 1e-11,
            f"4D domain table formula mismatch at m={r['m']}",
        )

    t6d = sec4["bare_turnover_vs_UV_positivity_6D_S2m_cubed"]
    _check(
        t6d["last_positive_S_norm_bare_m"] == 4
        and t6d["last_positive_S_norm_bare_N"] == 64
        and t6d["first_negative_S_norm_bare_m"] == 5
        and t6d["first_negative_S_norm_bare_N"] == 125
        and [r["m"] for r in t6d["rows"]] == [2, 3, 4, 5, 6, 7, 8],
        "6D domain table header/index mismatch",
    )
    for r in t6d["rows"]:
        N2 = float(r["N"] * r["N"])
        lcrit_exp = math.exp(-r["S_norm_bare_Lambda1"] / (CF_BASE * N2))
        _check(
            r["N"] == r["m"] ** 3
            and r["Lambda_crit2"] > 0.0
            and r["S_norm_UV_lmax2_plus_d2"] > 0.0
            and abs(r["S_norm_UV_lmax2_plus_d2"] - (r["S_norm_bare_Lambda1"] + CF_BASE * N2 * math.log(r["lambda_max2_plus_d2"])))
            < 1e-8
            and abs(r["Lambda_crit2"] - lcrit_exp) / lcrit_exp < 1e-11,
            f"6D domain table formula mismatch at m={r['m']}",
        )

    # Validate species-lock continuum table & exponential-regulator shift by recomputing ALL discrepancies from ratios!
    sp = sec4["unit_species_lock_continuum_positivity"]
    c_lim_target = math.e / (math.e - 1.0)
    _check(
        abs(sp["lambda_F"] - (math.e - 1.0)) < 1e-14
        and sp["X_star_target"] == 1.0
        and abs(sp["continuum_limit_e_over_e_minus_1"] - c_lim_target) < 1e-14,
        "Species-lock top-level target constants mismatch",
    )
    sp_rows = sp["rows"]
    _check([r["N"] for r in sp_rows] == [10, 50, 200, 1000, 5000], "Species-lock N list != [10,50,200,1000,5000]")
    for idx_r, r in enumerate(sp_rows):
        N_sp = float(r["N"])
        td2_exp = 1.0 / (N_sp * N_sp)
        ln_rate_exp = 2.0 * math.log(N_sp) / (N_sp * N_sp)
        lmax2_exp = r["X_star"] / r["alpha_N"]
        d2_N_exp = td2_exp / r["alpha_N"]
        lcrit_sp_exp = math.exp(-r["S_norm_bare_over_cF_N2"])
        uv_unsh_exp = r["S_norm_bare_over_cF_N2"] + math.log(r["lambda_max2"])
        uv_sh_exp = r["S_norm_bare_over_cF_N2"] + math.log(r["lambda_max2"] + d2_N_exp)
        diff_unsh_exp = abs(r["S_norm_UV_lmax2_over_cF_N2"] - c_lim_target)
        diff_sh_exp = abs(r["S_norm_UV_lmax2_plus_d2_over_cF_N2"] - c_lim_target)
        _check(
            abs(r["alpha_delta2"] - td2_exp) < 1e-18
            and abs(r["tilde_delta2"] - d2_N_exp / lmax2_exp) < 1e-15
            and abs(r["L_UV"] - (lmax2_exp + d2_N_exp)) < 1e-10
            and abs(r["S_UV"] - r["S_bare"] - CF_BASE*N_sp**2*math.log(r["L_UV"])) < 1e-7
            and abs(r["abs_ln_alpha_delta2_over_N2"] - ln_rate_exp) < 1e-15
            and abs(r["alpha_N"] * CF_BASE * N_sp - (math.e - 1.0)) < 1e-13
            and abs(r["lambda_max2"] - lmax2_exp) / max(1.0, lmax2_exp) < 1e-12
            and r["Lambda_crit2"] > 0.0
            and abs(r["Lambda_crit2"] - lcrit_sp_exp) / lcrit_sp_exp < 1e-11
            and abs(r["S_norm_UV_lmax2_over_cF_N2"] - uv_unsh_exp) < 1e-12
            and abs(r["S_norm_UV_lmax2_plus_d2_over_cF_N2"] - uv_sh_exp) < 1e-12
            and abs(r["abs_diff_vs_e_over_e_minus_1"] - diff_unsh_exp) < 1e-15
            and abs(r["abs_shifted_diff_vs_e_over_e_minus_1"] - diff_sh_exp) < 1e-15
            and 1.50 < r["S_norm_UV_lmax2_over_cF_N2"] < 1.60
            and 1.50 < r["S_norm_UV_lmax2_plus_d2_over_cF_N2"] < 1.60,
            f"Species-lock row N={r['N']} recomputed formula/discrepancy mismatch",
        )
        if idx_r > 0:
            _check(
                abs(r["X_star"] - 1.0) < abs(sp_rows[idx_r - 1]["X_star"] - 1.0),
                "Species-lock |X_star - 1| non-monotonic in payload",
            )

    exp_demo = sp["non_admissible_exponential_regulator_shift_demo"]
    exp_target_recomp = c_lim_target + exp_demo["c_exp"]
    exp_diff_recomp = abs(exp_demo["S_norm_UV_over_cF_N2"] - exp_target_recomp)
    _check(
        exp_demo["N"] == 5000
        and abs(exp_demo["c_exp"] - 1.0) < 1e-15
        and abs(exp_demo["X_star"] - 1.0) < 1e-6
        and abs(exp_demo["shifted_limit_e_over_e_minus_1_plus_cexp"] - exp_target_recomp) < 1e-14
        and abs(exp_demo["abs_diff_vs_e_over_e_minus_1_plus_cexp"] - exp_diff_recomp) < 1e-15
        and abs(sp_rows[-1]["X_star"] - 1.0) < 1e-6
        and abs(sp_rows[-1]["S_norm_UV_lmax2_over_cF_N2"] - c_lim_target) < 1e-6
        and abs(sp_rows[-1]["S_norm_UV_lmax2_plus_d2_over_cF_N2"] - c_lim_target) < 1e-6
        and abs(exp_demo["S_norm_UV_over_cF_N2"] - exp_target_recomp) < 1e-6
        and bool(exp_demo["negative_control_rejected_unshifted_limit"]),
        "Species-lock continuum/regulator-rate recomputed audit failed",
    )
    return bool(len(cl_rows) == 6 and len(emb_rows) == 15 and len(barriers) == 4)


def run_payload_mutation_self_tests(base_payload):
    """
    Actively exercise negative-control mutations across all headline tables in results_payload
    to prove at runtime that validate_assembled_payload rejects corrupted outputs rather than
    trusting stored error/margin/boolean fields.
    """
    import copy

    mutations = [
        (
            "mut_drop_S2_N_ge_5",
            lambda p: p["section_2_transverse_opening_daleckii_krein"].__setitem__(
                "S2_N_transverse_hessian_N3_to_N8",
                p["section_2_transverse_opening_daleckii_krein"]["S2_N_transverse_hessian_N3_to_N8"][:2],
            ),
        ),
        (
            "mut_S2_5_nullity_3",
            lambda p: (
                p["section_2_transverse_opening_daleckii_krein"]["S2_N_transverse_hessian_N3_to_N8"][2][
                    "eigenvalues"
                ].__setitem__(6, 0.5),
                p["section_2_transverse_opening_daleckii_krein"]["S2_N_transverse_hessian_N3_to_N8"][2].update(
                    inertia=[5, 3, 17], n_pos=17
                ),
            ),
        ),
        (
            "mut_nonstationary_ward_err",
            lambda p: p["section_2_transverse_opening_daleckii_krein"][
                "cl12_crossterm_ward_and_o8_equivariance"
            ].__setitem__("nonstationary_grassmannian_ward_identity_rel_err", 10.0),
        ),
        (
            "mut_sign_flipped_HII_zero",
            lambda p: p["section_2_transverse_opening_daleckii_krein"][
                "cl12_crossterm_ward_and_o8_equivariance"
            ].__setitem__("Cl12_S2_3_sign_flipped_H_II_frob_err", 0.0),
        ),
        (
            "mut_cond5_rank_6",
            lambda p: p["section_3_unconstrained_cl12_and_seeded_geometries"][
                "N5_tachyon_condensation_in_Cl12"
            ]["relaxed_in_Cl12"].__setitem__("gram_rank_1e4", 6),
        ),
        (
            "mut_S4_radial_grad_123",
            lambda p: p["section_3_unconstrained_cl12_and_seeded_geometries"]["seeded_higher_d_geometries"][
                "N=4_fuzzy_S4_5mat_Spin5"
            ]["radial_stationary"].__setitem__("grad_inf", 123.0),
        ),
        (
            "mut_k1_centralizer_ker",
            lambda p: p["section_3_unconstrained_cl12_and_seeded_geometries"]["unconstrained_k1_to_k6_sweep"][
                "N=2"
            ][0].update(ker_DK=2, ker_DK_over_2k=1.0),
        ),
        (
            "mut_N4_k3_seed_basin",
            lambda p: p["section_3_unconstrained_cl12_and_seeded_geometries"]["unconstrained_k1_to_k6_sweep"][
                "N=4"
            ][2]["seed_runs"][0].__setitem__("E_norm", 123.0),
        ),
        (
            "mut_barrier_per_dof_neg",
            lambda p: p["section_4_pillar2_positivity_domain_and_barriers"][
                "finite_N_k6_over_k2_action_barriers"
            ][-1].__setitem__("E_tot_per_dof_k6", -1.0),
        ),
        (
            "mut_cert_N2_upper_neg",
            lambda p: p["section_4_pillar2_positivity_domain_and_barriers"][
                "analytic_global_k2_sector_lower_bounds_N2_to_N5"
            ][0].__setitem__("E_norm_S2_N", -1.0),
        ),
        (
            "mut_cert_margin_reversed",
            lambda p: p["section_4_pillar2_positivity_domain_and_barriers"][
                "analytic_global_k2_sector_lower_bounds_N2_to_N5"
            ][-1].__setitem__("strict_margin_k_ge_3_vs_k2_per_dof_equiv_norm", -0.768),
        ),
        (
            "mut_common_frozen_ratio_inv",
            lambda p: p["section_4_pillar2_positivity_domain_and_barriers"][
                "frozen_vs_adaptive_UV_reference_dynamics_check"
            ]["common_frozen_L0_cross_k_ordering_N2_to_N5"][-1].__setitem__(
                "S_tot_ratio_k6_over_k2_at_common_L0", 0.063
            ),
        ),
        (
            "mut_species_lock_uv_plus_1",
            lambda p: p["section_4_pillar2_positivity_domain_and_barriers"][
                "unit_species_lock_continuum_positivity"
            ]["rows"][-1].__setitem__("S_norm_UV_lmax2_plus_d2_over_cF_N2", 2.581976),
        ),
        (
            "mut_exp_regulator_unshifted",
            lambda p: p["section_4_pillar2_positivity_domain_and_barriers"][
                "unit_species_lock_continuum_positivity"
            ]["non_admissible_exponential_regulator_shift_demo"].__setitem__("S_norm_UV_over_cF_N2", 1.581976),
        ),
        (
            "mut_overflow_guard_count",
            lambda p: p["parameters"].__setitem__("overflow_guard_activations", 10),
        ),
    ]
    for label, mut_fn in mutations:
        p_copy = copy.deepcopy(base_payload)
        mut_fn(p_copy)
        _expect_verification_failure(lambda pc=p_copy: validate_assembled_payload(pc), label)


def main():
    parser = argparse.ArgumentParser(
        description="Paper XXV Section 2 production verification: Conditional Action Ranking in Cl_{2k} (k=1..6)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output JSON path (defaults to anc/two_pillar_dimension_selection_cl12_results.json).",
    )
    args = parser.parse_args()

    t_wall_start = time.perf_counter()
    run_foundational_helper_self_tests()

    sec1_data = verify_section1_cl2k_and_embedding()
    sec2_data, crystals_4d = verify_section2_transverse_hessian()
    sec3_data = verify_section3_unconstrained_and_seeded(crystals_4d, sec2_data["S2_N_transverse_hessian_N3_to_N8"])
    sec4_data = verify_section4_positivity_domain(sec2_data, sec3_data)

    results_payload = {
        "paper": "Paper XXV (Part III, Monograph 5)",
        "section": "Section 2 -- Positivity-Conditioned Action Ranking in Cl_{2k} (k = 1..6)",
        "script": "verify_two_pillar_dimension_selection_cl12.py",
        "parameters": {
            "k_range": [1, 2, 3, 4, 5, 6],
            "d_range": [2, 4, 6, 8, 10, 12],
            "spinor_dim_range": [2, 4, 8, 16, 32, 64],
            "alpha": ALPHA_BASE,
            "c_F": CF_BASE,
            "delta2_baseline": D2_BASE,
            "lambda_ref2_bare_default": 1.0,
            "c2_overflow_guard_u_max": U_MAX,
            "overflow_guard_activations": int(OVERFLOW_GUARD_ACTIVATIONS),
            "max_alpha_x_observed": float(MAX_ALPHA_X_OBSERVED),
        },
        "section_1_cl2k_algebra_and_embedding": sec1_data,
        "section_2_transverse_opening_daleckii_krein": sec2_data,
        "section_3_unconstrained_cl12_and_seeded_geometries": sec3_data,
        "section_4_pillar2_positivity_domain_and_barriers": sec4_data,
    }

    payload_integrity_ok = validate_assembled_payload(results_payload)
    run_payload_mutation_self_tests(results_payload)

    # Compute explicit summary verification gates from measured results (NEVER hardcoded True)
    cl_rows = sec1_data["cl2k_chiral_verification_k1_to_k6"]
    emb_rows = sec1_data["spinor_multiplicity_embedding_pairs_15"]
    s2_h_rows = sec2_data["S2_N_transverse_hessian_N3_to_N8"]
    cr_h_rows = sec2_data["PhaseIII_4D_crystals_N4_to_N10"]
    cl12_alg = sec2_data["cl12_crossterm_ward_and_o8_equivariance"]
    sweep = sec3_data["unconstrained_k1_to_k6_sweep"]
    seeded = sec3_data["seeded_higher_d_geometries"]
    barriers = sec4_data["finite_N_k6_over_k2_action_barriers"]
    lb_rows = sec4_data["analytic_global_k2_sector_lower_bounds_N2_to_N5"]
    uv_dyn = sec4_data["frozen_vs_adaptive_UV_reference_dynamics_check"]

    summary_gates = {
        "cl2k_algebra_and_full_vs_chiral_k1_to_k6_lt_1e13": (
            [r["k"] for r in cl_rows] == [1, 2, 3, 4, 5, 6]
            and all(
                r["clifford_anticomm_err"] < 1e-14
                and r["full_vs_chiral_spectrum_max_err"] < 1e-13
                and r["full_vs_chiral_action_rel_err"] < 1e-13
                and r["grad_fd4_rel_err"] < 1e-10
                for r in cl_rows
            )
        ),
        "all_15_spinor_embedding_pairs_exact_lt_1e13": (
            [(r["m"], r["k"]) for r in emb_rows] == [(m, k) for m in range(1, 6) for k in range(m + 1, 7)]
            and all(
                r["operator_tensor_identity_frob_err"] < 1e-13
                and r["spectrum_multiplicity_max_err"] < 1e-13
                and r["S_norm_rel_err"] < 1e-13
                for r in emb_rows
            )
        ),
        "nonvanishing_D0_Vnu_crossterm_and_O8_equivariance_in_Cl12": (
            [c["axis_1based"] for c in cl12_alg["Cl12_S2_3_crossterm_and_DK_split"]] == [8, 12]
            and all(
                c["frob_norm_sq_D0_Vnu"] > 1.0
                and c["operator_identity_frob_err"] < 1e-13
                and c["closed_form_norm_sq_err"] < 1e-11
                and c["term_I_abs_diff"] < 2e-13
                and c["term_II_abs_diff"] < 2e-13
                and c["term_I_rel_diff"] < 2e-14
                and c["term_II_rel_diff"] < 2e-14
                for c in cl12_alg["Cl12_S2_3_crossterm_and_DK_split"]
            )
            and cl12_alg["nonstationary_grassmannian_ward_identity_rel_err"] < 1e-11
            and cl12_alg["Cl12_S2_3_omitted_H_II_frob_err"] > 30.0
            and cl12_alg["Cl12_S2_3_sign_flipped_H_II_frob_err"] > 60.0
            and cl12_alg["Cl12_O8_action_equivariance_max_diff"] < 1e-13
            and cl12_alg["Cl12_O8_grad_equivariance_max_diff"] < 1e-12
            and cl12_alg["Cl12_O8_det_proper_trials"] == 2
            and cl12_alg["Cl12_O8_det_improper_trials"] == 2
            and cl12_alg["Cl12_S2_3_finite_eta_other_transverse_grad_max"] < 1e-12
            and cl12_alg["Cl12_S2_3_all_8_axes_max_fd_frob_err"] < 1e-7
            and cl12_alg["Cl12_S2_3_max_occupied_transverse_entry"] < 1e-7
            and cl12_alg["Cl12_S2_3_max_cross_transverse_entry"] < 1e-7
        ),
        "transverse_hessian_Cl12_axes_8_and_12_fd_lt_1e7_and_goldstone_exact": (
            [r["N"] for r in s2_h_rows] == [3, 4, 5, 6, 7, 8]
            and [r["N"] for r in cr_h_rows] == [4, 5, 6, 7, 8, 9, 10]
            and all(
                r["n_zero"] == 4 and r["H_I_min"] < -10.0 and r["H_II_min_non_goldstone"] > 5.0
                for r in s2_h_rows
            )
            and all(
                (r["n_zero"] == 4 if r["N"] == 4 else r["n_zero"] == 5)
                and r["ward_identity_max_err"] < 1e-9
                and r["goldstone_residual_frob"] < 5e-6
                and r["H_I_min"] < -15.0
                and r["H_II_min_non_goldstone"] > 4.0
                for r in cr_h_rows
            )
            and cr_h_rows[0]["fd_frob_err_Cl12_axis8"] < 1e-7
            and cr_h_rows[0]["fd_frob_err_Cl12_axis12"] < 1e-7
            and cr_h_rows[1]["fd_frob_err_Cl12_axis8"] < 1e-7
            and cr_h_rows[1]["fd_frob_err_Cl12_axis12"] < 1e-7
        ),
        "S2_3_4_locally_stable_and_tested_N5_to_N10_S2_and_4D_crystals_tachyonic": (
            [r["N"] for r in s2_h_rows] == [3, 4, 5, 6, 7, 8]
            and [r["N"] for r in cr_h_rows] == [4, 5, 6, 7, 8, 9, 10]
            and s2_h_rows[0]["n_neg"] == 0
            and s2_h_rows[1]["n_neg"] == 0
            and all(r["n_neg"] >= 5 and r["ev_min"] < -2.0 for r in s2_h_rows[2:])
            and cr_h_rows[0]["n_neg_per_extra_axis"] == 0
            and all(r["n_neg_per_extra_axis"] >= 3 and r["ev_min"] < -3.0 for r in cr_h_rows[1:])
        ),
        "complete_24_cell_sweep_and_higher_d_seeded_collapses_verified": (
            sorted(sweep.keys()) == ["N=2", "N=3", "N=4", "N=5"]
            and all([r["k"] for r in sweep[f"N={N}"]] == [1, 2, 3, 4, 5, 6] for N in (2, 3, 4, 5))
            and sec3_data["N5_tachyon_condensation_in_Cl12"]["dE_norm"] < -0.05
            and sec3_data["N5_tachyon_condensation_in_Cl12"]["relaxed_in_Cl12"]["gram_rank_1e4"] == 5
            and abs(seeded["N=4_fuzzy_S4_5mat_Spin5"]["radial_stationary"]["ker_DK_over_2k"] - 6.0) < 1e-12
            and seeded["N=4_fuzzy_S4_5mat_Spin5"]["radial_stationary"]["grad_inf"] < 1e-6
            and seeded["N=4_fuzzy_S4_5mat_Spin5"]["relaxed_from_1e3_noise"]["gram_rank_1e4"] == 6
            and abs(
                seeded["N=4_fuzzy_S4_5mat_Spin5"]["relaxed_from_1e3_noise"]["E_norm"]
                - seeded["N=4_fuzzy_S2xS2_6mat_Cl12"]["radial_stationary"]["E_norm"]
            )
            < 1e-7
            and abs(seeded["N=8_fuzzy_S6_Spin7_7mat"]["radial_stationary_Cl8"]["ker_DK_over_2k"] - 15.0) < 1e-12
            and seeded["N=8_fuzzy_S6_Spin7_7mat"]["dE_norm_after_bounded_descent"] < -10.0
        ),
        "pillar2_finite_N_barriers_analytic_lower_bounds_and_UV_positivity_verified": (
            [b["N"] for b in barriers] == [2, 3, 4, 5]
            and all(
                15.742 <= b["E_tot_ratio_k6_over_k2"] <= 16.000001
                and 5.247 <= b["E_tot_per_dof_ratio_k6_over_k2"] <= 5.333334
                and b["k1_eliminated_by_zero_mode_excess_and_E_norm"]
                and b["k2_is_strict_min_of_E_tot_across_minimal_kernel_k2_to_k6"]
                and b["k2_is_strict_min_of_E_tot_per_dof_across_all_k1_to_k6"]
                for b in barriers
            )
            and [r["N"] for r in lb_rows] == [2, 3, 4, 5]
            and all(
                r["E_norm_S2_N"] > 0.0
                and r["E_norm_S2_N"] < r["L_N_k1_norm_lower_bound"]
                and r["E_norm_S2_N"] < r["min_k_ge_3_equivalent_k2_norm_bound_4_3_L1"]
                and r["strict_margin_k1_vs_k2_norm"] > 0.5
                and r["strict_margin_k_ge_3_vs_k2_per_dof_equiv_norm"] > 0.5
                and r["strict_margin_k_ge_3_vs_k2_total_action"] > 10.0
                for r in lb_rows
            )
            and all(
                15.75 < r["S_tot_ratio_k6_over_k2_at_common_L0"] <= 16.000001
                for r in uv_dyn["common_frozen_L0_cross_k_ordering_N2_to_N5"]
            )
            and uv_dyn["S2_4_and_S2_5_frozen_vs_differentiated_adaptive_checks"][1]["frozen_L0_transverse_Y20_d2S_dt2"]
            < -2.0
            and uv_dyn["S2_4_and_S2_5_frozen_vs_differentiated_adaptive_checks"][1]["adaptive_L_UV_transverse_Y20_d2S_dt2"]
            > 8.0
            and sec4_data["bare_turnover_vs_UV_positivity_4D_S2m_x_S2m"]["last_positive_S_norm_bare_N"] == 121
            and sec4_data["bare_turnover_vs_UV_positivity_4D_S2m_x_S2m"]["first_negative_S_norm_bare_N"] == 144
            and sec4_data["bare_turnover_vs_UV_positivity_6D_S2m_cubed"]["last_positive_S_norm_bare_N"] == 64
            and sec4_data["bare_turnover_vs_UV_positivity_6D_S2m_cubed"]["first_negative_S_norm_bare_N"] == 125
            and sec4_data["bare_turnover_vs_UV_positivity_2D_S2_N"]["last_positive_S_norm_bare_N"] == 363
            and all(r["S_norm_UV_lmax2_plus_d2"] > 0.0 for r in sec4_data["bare_turnover_vs_UV_positivity_2D_S2_N"]["rows"])
            and all(r["S_norm_UV_lmax2_plus_d2"] > 0.0 for r in sec4_data["bare_turnover_vs_UV_positivity_4D_S2m_x_S2m"]["rows"])
            and abs(sec4_data["direct_unnormalized_full_trace_N3_crosscheck"]["ratio_k6_over_k2"] - 16.0) < 1e-11
            and sec4_data["unshifted_vs_shifted_UV_large_regulator_counterexample"]["unshifted_S_norm_UV_lmax2_over_cF_N2"] < -0.15
            and sec4_data["unshifted_vs_shifted_UV_large_regulator_counterexample"]["shifted_S_norm_UV_lmax2_plus_d2_over_cF_N2"] > 0.50
            and abs(
                sec4_data["unit_species_lock_continuum_positivity"]["rows"][-1]["S_norm_UV_lmax2_over_cF_N2"]
                - math.e / (math.e - 1.0)
            )
            < 1e-6
            and abs(
                sec4_data["unit_species_lock_continuum_positivity"]["rows"][-1]["S_norm_UV_lmax2_plus_d2_over_cF_N2"]
                - math.e / (math.e - 1.0)
            )
            < 1e-6
            and abs(
                sec4_data["unit_species_lock_continuum_positivity"][
                    "non_admissible_exponential_regulator_shift_demo"
                ]["S_norm_UV_over_cF_N2"]
                - (math.e / (math.e - 1.0) + 1.0)
            )
            < 1e-6
        ),
        "serialized_payload_integrity_and_headline_invariants_verified": payload_integrity_ok,
        "zero_c2_overflow_guard_activations_at_stationary_points": (OVERFLOW_GUARD_ACTIVATIONS == 0),
    }

    all_passed = bool(all(summary_gates.values()))
    _check(all_passed, f"Summary verification gate failed: {summary_gates}")
    # Format max_alpha_x BEFORE computing final_check_count so no post-serialization fmt_up call increments _N_CHECKS[0]
    max_ax_str = fmt_up(MAX_ALPHA_X_OBSERVED)
    # Include the 3 final post-serialization checks (ASCII, no-CR, JSON round-trip check count) below
    final_check_count = int(_N_CHECKS[0]) + 3

    results_payload["verification_summary"] = {
        "summary_gates": summary_gates,
        "all_checks_passed": all_passed,
        "total_runtime_checks_executed": final_check_count,
        "negative_control_expected_failures_caught": int(_N_NEG_CONTROLS[0]),
    }
    results_payload["all_checks_passed"] = all_passed

    if args.out is not None:
        out_path = Path(args.out).resolve()
    else:
        out_path = Path(__file__).resolve().parent / "two_pillar_dimension_selection_cl12_results.json"

    json_text = json.dumps(results_payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    _check(all(ord(ch) < 128 for ch in json_text), "Non-ASCII character detected in JSON output")
    _check("\r" not in json_text, "CR character detected in JSON text")
    parsed_roundtrip = json.loads(json_text)
    _check(
        parsed_roundtrip["verification_summary"]["total_runtime_checks_executed"] == final_check_count
        and bool(parsed_roundtrip["all_checks_passed"]),
        "JSON round-trip summary verification failed",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="ascii", newline="\n") as fp:
        fp.write(json_text)

    wall_s = time.perf_counter() - t_wall_start
    print("\n" + "=" * 78)
    print(
        f"ALL {_N_CHECKS[0]} VERIFICATION CHECKS PASSED "
        f"(negative_controls_caught = {_N_NEG_CONTROLS[0]}, "
        f"overflow_guard_activations = {OVERFLOW_GUARD_ACTIVATIONS}, "
        f"max_alpha_x <= {max_ax_str})"
    )
    print(f"Deterministic JSON written to: {out_path}")
    print(f"Wall-clock runtime (stdout only, excluded from JSON): {wall_s:.2f}s")
    print("=" * 78)
    if _N_CHECKS[0] != final_check_count:
        raise RuntimeError(f"Runtime check count mismatch at exit: recorded {final_check_count} vs actual {_N_CHECKS[0]}")


if __name__ == "__main__":
    main()
