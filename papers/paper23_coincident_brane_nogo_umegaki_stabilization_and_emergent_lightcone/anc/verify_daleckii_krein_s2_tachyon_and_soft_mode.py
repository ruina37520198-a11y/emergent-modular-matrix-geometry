#!/usr/bin/env python3
r"""
Paper XXIII (Part III, Monograph 3) -- Ancillary Script for Section 4:
Exact Daleckii-Krein / Wigner-6j Transverse Hessian of Fuzzy S^2_N, Large-N
Quadrupole Tachyon, Kramers-Paired Four-Axis Crystals (N = 6, 8, 10, 12),
Spectral-Dimension Climb, and N = 6 Soft-Mode Anatomy.

Conventions are identical to Paper XXII (Ancillary Scripts 2 and 3):
  k = 2 modular register, Jordan-Wigner gamma^1..4, gamma_5 = sz x sz,
  Gamma^mu = i gamma^mu gamma_5,  D_K = sum_mu Gamma^mu x ad_{h_mu} on C^4 x M_N(C),
  S_pure[D] = Tr(D^2 e^{alpha D^2})/(4N) - (cF/4) ln det(D^2 + d2 I),
  (alpha, cF, d2) = (1.0, 0.25, 0.005); packed Hermitian coordinates with
  Frobenius weights 1 (diagonal) and 2 (off-diagonal real/imag parts).

Verifies deterministically (zero PyTorch; NumPy/SciPy only; every check is an
explicit runtime _check that stays active under `python -O -B -W error`):

  Theorem 4.1 (Exact Daleckii-Krein formula and finite-N tachyon scan of S^2_N):
    (a)-(c) Clifford spin structure chi_3 = -i Gamma^1 Gamma^2 Gamma^3,
        S_a = chi_3 Gamma^a / 2, [Gamma^4, S_a] = 0, {Gamma^4, chi_3} = 0;
        V_L = Gamma^4 x ad_{Y_{L,0}} is spin-scalar, chirality-flipping, obeys the
        orbital parity rule (-1)^{L+l+l'+1} = +1, matches the closed-form
        Wigner-6j orbital weights, and annihilates the 4-dim kernel of D_K.
        O(N) closed-form Wigner-6j Daleckii-Krein sum for the transverse H_4
        eigenvalue of the (2L+1)-plet, cross-checked against the full
        4N^2 x 4N^2 Daleckii-Krein formula, the exact L = 1 Goldstone zero mode
        for N = 3..50, and Monograph 2 (Paper XXII) Table 2, then evaluated for
        L = 2, 3, 4 (and all 2 <= L <= N-1) across N = 3..50.

  Proposition 4.2 (Kramers-paired crystals, spectral dimension, soft mode):
    (a) Exact gamma_5 chirality-block speedup D_K = [[0, B], [B^dag, 0]],
        L-BFGS-B + gradient-only Newton-CG polish at N = 6, 8, 10, 12
        (seeds 11, 15, 210, 213), ker = 1/4 branch, 4-axis Gram rank, signed
        K^2 = -1 Kramers certificate with signs (-,-,-,+) on the centered
        principal Gram axes (a_4 doublets), full 32-pattern K^2 = -1/+1 scan
        including the rotation-invariant K^2 = +1 partner (+,+ | - | +) =
        exp(i pi J_3) K at N = 6, 8, 12 (approx. at N = 10), and strictly
        climbing spectral-dimension peaks of D_K^2 (> 2 at N = 10, 12) and
        Delta_mod. N = 6 is Hessian-certified; N = 8, 10, 12 are stationary
        candidates.
    (b) N = 6 144 x 144 Frobenius Hessian: 45 zero modes, 99 positive modes,
        anatomy of the lowest six physical modes, quartic stiffening of the
        soft mode, and beta-matched 1D thermal (beta = 100, 200, 400) equipartition deficits.

Outputs: `daleckii_krein_s2_tachyon_and_soft_mode_results.json` (ASCII, LF, sorted keys, deterministic: no wall-clock timings in JSON).
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import itertools
import json
import math
import pathlib
import time
from fractions import Fraction
from functools import lru_cache

import numpy as np
import scipy.integrate as spi
import scipy.linalg as la
import scipy.optimize as spo

ALPHA = 1.0
CF = 0.25
D2 = 0.005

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

# gamma_5 = diag(+1, -1, -1, +1): positive / negative chirality register indices
PIDX = (0, 3)
MIDX = (1, 2)
GPM = [A[np.ix_(PIDX, MIDX)] for A in AXIALS]

# Paper XXII reference data (read-only JSON / Table 2 of Paper XXII)
TABLE2_L2 = {3: 2.769653, 4: 0.028322, 5: -2.120556, 6: -3.917335, 7: -5.483715}
# Paper XXII JSON (transverse_H4_tachyons_N3_to_N7) rounds the L=3 and L=4 multiplets to 3 decimals
TABLE2_L3_3DEC = {4: 6.621, 5: 3.508, 6: 0.816, 7: -1.576}
TABLE2_L4_3DEC = {5: 9.776, 6: 6.782, 7: 4.037}
# Overflow-guard and SVD-driver fallback bookkeeping
GUARD = {"n_triggered": 0, "max_alpha_e2_seen": 0.0}
SVD_FALLBACKS = {"gesvd_count": 0}
_N_CHECKS = [0]
P22_RSTAR = {3: 0.2635970504583302, 4: 0.2150290455711536, 5: 0.18275188704931813,
             6: 0.15957231989028828, 7: 0.1420319836395315}
P22_ES2 = {3: 5.434563208966431, 4: 8.345178776773334, 5: 11.739618534875063,
           6: 15.571243755007103, 7: 19.802824636969472, 8: 24.40367856044874,
           10: 34.61304785604043}
P22_EP3 = {6: 15.363204047328015, 8: 23.634795352609835, 10: 32.97630154201933}
P22_N6_SOFT = 0.01472


def _check(cond, msg):
    _N_CHECKS[0] += 1
    if not bool(cond):
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def fro(A):
    return float(np.linalg.norm(A))


def _ub(v):
    """Outward-rounded (ceil) 3-significant-digit upper bound string for a nonnegative error value."""
    v = abs(float(v))
    if v == 0.0:
        return "0"
    e = math.floor(math.log10(v))
    scale = 10.0 ** (e - 2)
    m = math.ceil(v / scale - 1e-9) * scale
    if m < v:
        m += scale
    return f"{m:.2e}"


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def ad_op(h):
    return left_op(h) - right_op(h)


def su2_gens(N):
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1, -1)
    Jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1)
    return [(0.5 * (Jp + Jp.T)).astype(complex), (-0.5j * (Jp - Jp.T)).astype(complex),
            np.diag(m).astype(complex), np.zeros((N, N), dtype=complex)]


# ---------------------------------------------------------------------------
# Spectral function f(u), u = lambda^2, split into bosonic (B) and fermionic (F)
# parts; g(lambda) = f(lambda^2), g'(lambda) = 2 lambda f'(lambda^2),
# g''(lambda) = 2 f'(lambda^2) + 4 lambda^2 f''(lambda^2).
# ---------------------------------------------------------------------------
def f_parts(u, N):
    ex = np.exp(ALPHA * u)
    return u * ex / (4.0 * N), -(CF / 4.0) * np.log(u + D2)


def fp_parts(u, N, cf=CF):
    ex = np.exp(ALPHA * u)
    return (1.0 + ALPHA * u) * ex / (4.0 * N), -(cf / 4.0) / (u + D2)


def fpp_parts(u, N, cf=CF):
    ex = np.exp(ALPHA * u)
    return ALPHA * (2.0 + ALPHA * u) * ex / (4.0 * N), (cf / 4.0) / (u + D2) ** 2


def gp_parts(lam, N, cf=CF):
    fb, ff = fp_parts(lam * lam, N, cf)
    return 2.0 * lam * fb, 2.0 * lam * ff


def gpp_parts(lam, N, cf=CF):
    u = lam * lam
    fb, ff = fp_parts(u, N, cf)
    fbb, fff = fpp_parts(u, N, cf)
    return 2.0 * fb + 4.0 * u * fbb, 2.0 * ff + 4.0 * u * fff


# ---------------------------------------------------------------------------
# Exact closed-form S^2_N spectrum (Paper XXII Theorem 3.3) and radius r_*(N)
# ---------------------------------------------------------------------------
def s2_unit_spectrum(N):
    vals = [0.0]
    mults = [4.0]
    for l in range(1, N):
        vals.extend([float(l * l), float((l + 1) * (l + 1))])
        mults.extend([2.0 * (2 * l + 2), 2.0 * (2 * l)])
    return np.array(vals), np.array(mults)


def s2_energy(r, N):
    vals, mults = s2_unit_spectrum(N)
    fb, ff = f_parts(r * r * vals, N)
    return float(np.sum(mults * (fb + ff)))


def s2_radial_force(r, N, cf=CF):
    # dE/dr = 2 r sum_k m_k lam_k^2 f'(r^2 lam_k^2); the positive factor 2r is dropped
    vals, mults = s2_unit_spectrum(N)
    fb, ff = fp_parts(r * r * vals, N, cf)
    return float(np.sum(mults * vals * (fb + ff)))


def s2_rstar(N, cf=CF):
    a, b = 0.05 / N, 6.0 / N
    fa, fb = s2_radial_force(a, N, cf), s2_radial_force(b, N, cf)
    _check(fa < 0.0 < fb, f"r_* bracket failed at N={N}: F({a})={fa}, F({b})={fb}")
    return float(spo.brentq(s2_radial_force, a, b, args=(N, cf), xtol=1e-16, maxiter=500))


# ---------------------------------------------------------------------------
# Exact Wigner 6j symbols (Racah formula, exact rational arithmetic, doubled args)
# ---------------------------------------------------------------------------
_FACT = [1]
for _i in range(1, 600):
    _FACT.append(_FACT[-1] * _i)


def _tri2(a, b, c):
    return (a + b + c) % 2 == 0 and abs(a - b) <= c <= a + b


def _delta_sq(a, b, c):
    return Fraction(_FACT[(a + b - c) // 2] * _FACT[(a - b + c) // 2] * _FACT[(b + c - a) // 2],
                    _FACT[(a + b + c) // 2 + 1])


@lru_cache(maxsize=None)
def wigner6j_2(t1, t2, t3, t4, t5, t6):
    """{j1 j2 j3; j4 j5 j6} with all arguments given as doubled integers t = 2j."""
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
        den = (_FACT[t - a1] * _FACT[t - a2] * _FACT[t - a3] * _FACT[t - a4]
               * _FACT[b1 - t] * _FACT[b2 - t] * _FACT[b3 - t])
        term = Fraction(_FACT[t + 1], den)
        s = s + term if t % 2 == 0 else s - term
    if s == 0:
        return 0.0
    pref = _delta_sq(t1, t2, t3) * _delta_sq(t1, t5, t6) * _delta_sq(t4, t2, t6) * _delta_sq(t4, t5, t3)
    val = math.sqrt(float(s * s * pref))
    return val if s > 0 else -val


def orbital_weight(N, L, l, lp):
    """A_{l l'} = ||P_{l'} ad_{Y_{L,0}} P_l||_F^2 with Tr(Y^2) = 1 (closed form)."""
    if (L + l + lp) % 2 == 0:
        return 0.0
    v = wigner6j_2(N - 1, 2 * lp, N - 1, 2 * l, N - 1, 2 * L)
    return 4.0 * (2 * l + 1) * (2 * lp + 1) * v * v


def spin_orbit_factor(L, l, j2, lp, jp2):
    """(2j+1)(2j'+1) {l' j' 1/2; j l L}^2 (j2 = 2j, jp2 = 2j')."""
    v = wigner6j_2(2 * lp, jp2, 1, j2, 2 * l, 2 * L)
    return (j2 + 1) * (jp2 + 1) * v * v


def j_list(l):
    return [1] if l == 0 else [2 * l - 1, 2 * l + 1]


def d_val(l, j2):
    # D_K eigenvalue on W_+ x (l, j) in units of r: +l for j = l + 1/2, -(l+1) for j = l - 1/2
    return l if j2 == 2 * l + 1 else -(l + 1)


def analytic_h4(N, L, r, cf=CF):
    """Exact O(N) Wigner-6j Daleckii-Krein value of the transverse H_4 (2L+1)-plet."""
    tot_b = 0.0
    tot_f = 0.0
    sum_A = 0.0
    max_spin_sum_err = 0.0
    n_terms = 0
    for l in range(N):
        for lp in range(max(0, l - L), min(N - 1, l + L) + 1):
            A = orbital_weight(N, L, l, lp)
            sum_A += A
            if A == 0.0:
                continue
            spin_sum = 0.0
            for j2 in j_list(l):
                for jp2 in j_list(lp):
                    so = spin_orbit_factor(L, l, j2, lp, jp2)
                    spin_sum += so
                    if so == 0.0:
                        continue
                    w = so * A
                    d, dp = d_val(l, j2), d_val(lp, jp2)
                    x, y = r * d, -r * dp
                    if d + dp == 0:
                        gb, gf = gpp_parts(x, N, cf)
                    else:
                        gbx, gfx = gp_parts(x, N, cf)
                        gby, gfy = gp_parts(y, N, cf)
                        gb, gf = (gbx - gby) / (x - y), (gfx - gfy) / (x - y)
                    tot_b += 2.0 * w * float(gb)
                    tot_f += 2.0 * w * float(gf)
                    n_terms += 1
            max_spin_sum_err = max(max_spin_sum_err, abs(spin_sum - 2.0))
    return {
        "total": tot_b + tot_f,
        "bosonic": tot_b,
        "fermionic": tot_f,
        "sum_orbital_weights": sum_A,
        "max_spin_recoupling_sum_err": max_spin_sum_err,
        "n_nonzero_terms": n_terms,
    }


def y_l0(N, L):
    """Frobenius-normalized real diagonal Y_{L,0} (Tr Y^2 = 1) via discrete Gram-Schmidt in m."""
    m = np.diag(su2_gens(N)[2]).real
    Vd = np.vander(m, L + 1, increasing=True)
    Q, _ = np.linalg.qr(Vd)
    y = Q[:, L]
    if y[0] < 0:
        y = -y
    return np.diag(y).astype(complex)


def dk_kernel_matrix(lam, N):
    """Daleckii-Krein kernels of g' (bosonic, fermionic) with exact-degeneracy limit g''."""
    gb, gf = gp_parts(lam, N)
    diff = lam[:, None] - lam[None, :]
    scale = max(1.0, float(np.max(np.abs(lam))))
    mask = np.abs(diff) > 1e-9 * scale
    safe = np.where(mask, diff, 1.0)
    avg = 0.5 * (lam[:, None] + lam[None, :])
    gbb, gff = gpp_parts(avg, N)
    Kb = np.where(mask, (gb[:, None] - gb[None, :]) / safe, gbb)
    Kf = np.where(mask, (gf[:, None] - gf[None, :]) / safe, gff)
    return Kb, Kf


def full_dk_h4(N, L, r):
    """Full 4N^2 x 4N^2 Daleckii-Krein second variation along h_4 = t Y_{L,0}."""
    mats = su2_gens(N)
    D0 = sum(np.kron(AXIALS[a], ad_op(r * mats[a])) for a in range(3))
    D0 = 0.5 * (D0 + D0.conj().T)
    lam, U = la.eigh(D0)
    Y = y_l0(N, L)
    V = np.kron(AXIALS[3], ad_op(Y))
    Vt = U.conj().T @ V @ U
    W2 = (Vt.real ** 2 + Vt.imag ** 2)
    Kb, Kf = dk_kernel_matrix(lam, N)
    hb = float(np.sum(W2 * Kb))
    hf = float(np.sum(W2 * Kf))
    return {"total": hb + hf, "bosonic": hb, "fermionic": hf, "lam": lam, "sum_V2": float(np.sum(W2))}


def analytic_signed_spectrum(N, r):
    ev = [0.0] * 4
    for l in range(1, N):
        ev.extend([float(l)] * (2 * l + 2) + [-float(l)] * (2 * l + 2))
        ev.extend([float(l + 1)] * (2 * l) + [-float(l + 1)] * (2 * l))
    return r * np.sort(np.array(ev))


# =====================================================================
# THEOREM 4.1 (1): Clifford spin structure and parity selection rule
# =====================================================================
def part1_clifford_and_selection(rstar):
    G = AXIALS
    I4 = np.eye(4, dtype=complex)
    chi3 = -1j * G[0] @ G[1] @ G[2]
    S = [0.5 * chi3 @ G[a] for a in range(3)]
    eps = np.zeros((3, 3, 3))
    for a, b, c in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
        eps[a, b, c] = 1.0
        eps[b, a, c] = -1.0
    comm_err = 0.0
    for a in range(3):
        for b in range(3):
            lhs = S[a] @ S[b] - S[b] @ S[a]
            rhs = 1j * sum(eps[a, b, c] * S[c] for c in range(3))
            comm_err = max(comm_err, fro(lhs - rhs))
    cas_err = fro(sum(S[a] @ S[a] for a in range(3)) - 0.75 * I4)
    g4_S_comm = max(fro(G[3] @ S[a] - S[a] @ G[3]) for a in range(3))
    g4_chi_anti = fro(G[3] @ chi3 + chi3 @ G[3])
    chi_sq = fro(chi3 @ chi3 - I4)
    chi_herm = fro(chi3 - chi3.conj().T)
    chi_tr = abs(complex(np.trace(chi3)))
    chi_Ga_comm = max(fro(chi3 @ G[a] - G[a] @ chi3) for a in range(3))
    gamma_split = max(fro(G[a] - 2.0 * chi3 @ S[a]) for a in range(3))
    block_err = 0.0
    for mu in range(4):
        block_err = max(block_err, fro(G[mu][np.ix_(PIDX, PIDX)]), fro(G[mu][np.ix_(MIDX, MIDX)]),
                        fro(G[mu] @ g5 + g5 @ G[mu]))
    cliff = {
        "su2_commutator_err": comm_err,
        "spin_casimir_err": cas_err,
        "Gamma4_S_commutator_err": g4_S_comm,
        "Gamma4_chi3_anticommutator_err": g4_chi_anti,
        "chi3_squared_minus_I_err": chi_sq,
        "chi3_hermiticity_err": chi_herm,
        "chi3_trace_abs": chi_tr,
        "chi3_Gamma_a_commutator_err": chi_Ga_comm,
        "Gamma_a_minus_2chi3_S_a_err": gamma_split,
        "Gamma_mu_gamma5_block_offdiag_err": block_err,
    }
    for k, v in cliff.items():
        _check(v < 1e-15, f"Clifford identity {k} = {v}")
    print(f"  Clifford spin: su2_commutator_err<={_ub(comm_err)}, spin_casimir_err<={_ub(cas_err)}, "
          f"Gamma4_S_commutator_err<={_ub(g4_S_comm)}, Gamma4_chi3_anticommutator_err<={_ub(g4_chi_anti)}, "
          f"chirality_offdiag_err<={_ub(block_err)}")

    Pp = 0.5 * (I4 + chi3)
    Pm = 0.5 * (I4 - chi3)
    expected_dl = {2: [1], 3: [0, 2], 4: [1, 3]}
    per_N = {}
    for N in (4, 5, 6, 7):
        r = rstar[N]
        N2 = N * N
        IN2 = np.eye(N2, dtype=complex)
        mats = su2_gens(N)
        adL = [ad_op(mats[a]) for a in range(3)]
        D0 = sum(np.kron(G[a], r * adL[a]) for a in range(3))
        SL = sum(np.kron(S[a], adL[a]) for a in range(3))
        so_err = fro(D0 - 2.0 * r * np.kron(chi3, IN2) @ SL)
        vecI = np.eye(N, dtype=complex).reshape(-1) / math.sqrt(N)
        Kex = np.column_stack([np.kron(I4[:, s], vecI) for s in range(4)])
        ker_res = fro(D0 @ Kex)
        lam, U = la.eigh(0.5 * (D0 + D0.conj().T))
        kmask = np.abs(lam) < 1e-8
        ker_num = int(np.sum(kmask))
        Uk = U[:, kmask]
        proj_diff = fro(Uk @ Uk.conj().T - Kex @ Kex.conj().T)
        C = sum(A @ A for A in adL)
        cev, cU = la.eigh(0.5 * (C + C.conj().T))
        lv = np.rint((-1.0 + np.sqrt(1.0 + 4.0 * np.maximum(cev, 0.0))) / 2.0).astype(int)
        cas_spec_err = float(np.max(np.abs(cev - lv * (lv + 1))))
        Pl = {l: cU[:, lv == l] for l in range(N)}
        dims_ok = all(Pl[l].shape[1] == 2 * l + 1 for l in range(N))
        J3 = np.kron(S[2], IN2) + np.kron(I4, adL[2])
        _check(so_err < 1e-13 and ker_res < 1e-13 and ker_num == 4 and proj_diff < 1e-10
               and cas_spec_err < 1e-10 and dims_ok,
               f"S^2_{N} spin-orbit/kernel structure: so={so_err}, ker_res={ker_res}, ker={ker_num}, "
               f"proj={proj_diff}, cas={cas_spec_err}, dims={dims_ok}")
        rowN = {"r_star": r, "D_eq_2r_chi3_SdotL_err": so_err, "exact_kernel_residual": ker_res,
                "ker_DK": ker_num, "kernel_projector_diff": proj_diff, "adjoint_casimir_err": cas_spec_err}
        for L in (2, 3, 4):
            if L > N - 1:
                continue
            Y = y_l0(N, L)
            trY2 = float(np.trace(Y @ Y).real)
            dc = sum(mats[a] @ (mats[a] @ Y - Y @ mats[a]) - (mats[a] @ Y - Y @ mats[a]) @ mats[a] for a in range(3))
            cas_Y = fro(dc - L * (L + 1) * Y)
            adY = ad_op(Y)
            V = np.kron(G[3], adY)
            KPp, KPm = np.kron(Pp, IN2), np.kron(Pm, IN2)
            same_chi = max(fro(KPp @ V @ KPp), fro(KPm @ V @ KPm))
            spin_scalar = max(fro(V @ np.kron(S[a], IN2) - np.kron(S[a], IN2) @ V) for a in range(3))
            j3_comm = fro(V @ J3 - J3 @ V)
            v_ker2 = fro(V @ Kex) ** 2
            v_ker2_eig = fro(V @ Uk) ** 2
            forb_max = 0.0
            sixj_err = 0.0
            sumA = 0.0
            seen = set()
            blocks = []
            for l in range(N):
                for lp in range(N):
                    Anum = fro(Pl[lp].conj().T @ adY @ Pl[l]) ** 2
                    A6 = orbital_weight(N, L, l, lp)
                    sumA += Anum
                    sixj_err = max(sixj_err, abs(Anum - A6))
                    allowed = ((L + l + lp) % 2 == 1) and (abs(l - lp) <= L <= l + lp)
                    if not allowed:
                        forb_max = max(forb_max, Anum)
                    elif Anum > 1e-20:
                        seen.add(abs(l - lp))
                        if l <= lp:
                            blocks.append({"l": l, "lp": lp, "A_numeric": Anum, "A_6j": A6})
            seen_l = sorted(seen)
            _check(abs(trY2 - 1.0) < 1e-13 and cas_Y < 1e-10, f"Y_{L},0 at N={N}: TrY2={trY2}, casimir={cas_Y}")
            _check(same_chi < 1e-13 and spin_scalar < 1e-13 and j3_comm < 1e-12,
                   f"V_{L} structure N={N}: same_chi={same_chi}, spin={spin_scalar}, J3={j3_comm}")
            _check(v_ker2 < 1e-26 and v_ker2_eig < 1e-20, f"V_{L} couples to kernel at N={N}: {v_ker2}, {v_ker2_eig}")
            _check(forb_max < 1e-24 and sixj_err < 1e-12 and abs(sumA - 2.0 * N) < 1e-10,
                   f"Parity/6j orbital weights N={N} L={L}: forb={forb_max}, 6j_err={sixj_err}, sumA={sumA}")
            _check(seen_l == expected_dl[L], f"|l-l'| set {seen_l} != expected {expected_dl[L]} (N={N}, L={L})")
            rowN[f"L={L}"] = {
                "TrY2": trY2,
                "casimir_eigen_err": cas_Y,
                "same_chirality_block_norm": same_chi,
                "spin_scalar_commutator_err": spin_scalar,
                "J3_commutator_err": j3_comm,
                "V_ker_sq_exact_kernel": v_ker2,
                "V_ker_sq_eigh_kernel": v_ker2_eig,
                "max_forbidden_block_sq": forb_max,
                "max_abs_err_numeric_vs_6j_orbital_weight": sixj_err,
                "sum_orbital_weights": sumA,
                "observed_abs_l_minus_lp": seen_l,
                "expected_abs_l_minus_lp": expected_dl[L],
                "observed_equals_expected": seen_l == expected_dl[L],
                "orbital_blocks_l_le_lp": blocks,
            }
        per_N[f"N={N}"] = rowN
        Ls = [L for L in (2, 3, 4) if L <= N - 1]
        print(f"  S^2_{N}: ker=4 exact, |V_ker|^2=0, parity rule + 6j orbital weights verified for L in {{{','.join(str(L) for L in Ls)}}}")
    return {"clifford_spin_identities": cliff, "s2_selection_rules_N4_to_N7": per_N}


# =====================================================================
# THEOREM 4.1 (2): Closed-form Daleckii-Krein formula and large-N scan
# =====================================================================
def sixj_self_tests():
    out = {}
    err_id = 0.0
    for ta, tb, tc in [(1, 1, 2), (2, 3, 1), (4, 6, 4), (7, 5, 4), (20, 14, 10)]:
        v = wigner6j_2(ta, tb, tc, 0, tc, tb)
        ex = (-1.0) ** ((ta + tb + tc) // 2) / math.sqrt((tb + 1) * (tc + 1))
        err_id = max(err_id, abs(v - ex))
    err_orth = 0.0
    for ta, tb, tc, td, te in [(4, 6, 8, 10, 6), (1, 4, 5, 6, 5), (6, 6, 6, 6, 4)]:
        s = 0.0
        for tx in range(0, 64):
            v = wigner6j_2(ta, tb, tx, tc, td, te)
            s += (tx + 1) * (te + 1) * v * v
        err_orth = max(err_orth, abs(s - 1.0))
    _check(err_id < 1e-14 and err_orth < 1e-13, f"Wigner 6j self-tests failed: id={err_id}, orth={err_orth}")
    out["identity_j4_zero_max_err"] = err_id
    out["orthogonality_max_err"] = err_orth
    return out


def onset_of_negativity(rows, key):
    Ns = sorted(n for n in rows if key in rows[n])
    onset = None
    for n in reversed(Ns):
        if rows[n][key]["total"] < 0.0:
            onset = n
        else:
            break
    first_neg = next((n for n in Ns if rows[n][key]["total"] < 0.0), None)
    return onset, first_neg


def part1_dk_formula(rstar):
    out = {"wigner6j_self_tests": sixj_self_tests()}
    # (a) r_*(N) and E_{S^2_N} vs Paper XXII
    rs_cmp = {}
    for N in range(3, 8):
        dr = abs(rstar[N] - P22_RSTAR[N])
        _check(dr < 1e-6, f"r_*({N}) mismatch vs Paper XXII: {rstar[N]} vs {P22_RSTAR[N]}")
        rs_cmp[f"N={N}"] = {"r_star": rstar[N], "r_star_paper22": P22_RSTAR[N], "abs_diff": dr}
    for N, e_ref in P22_ES2.items():
        e = s2_energy(rstar[N], N)
        # Paper XXII: xatol = 1e-12 for N <= 7 (H4 table), default bounded-Brent xatol for N = 8, 10
        tol_e = 1e-8 if N <= 7 else 1e-5
        _check(abs(e - e_ref) < tol_e and e <= e_ref + 1e-10, f"E_S2({N}) mismatch: {e} vs {e_ref}")
        rs_cmp.setdefault(f"N={N}", {})["E_S2"] = e
        rs_cmp[f"N={N}"]["E_S2_abs_diff_vs_paper22"] = abs(e - e_ref)
    out["r_star_and_E_S2_vs_paper22"] = rs_cmp

    # (b) analytic O(N) 6j formula vs full 4N^2 x 4N^2 Daleckii-Krein + Paper XXII Table 2
    cross = {}
    max_err = 0.0
    for N in (3, 4, 5, 6, 7, 10):
        r = rstar[N]
        for L in (2, 3, 4):
            if L > N - 1:
                continue
            an = analytic_h4(N, L, r)
            fu = full_dk_h4(N, L, r)
            spec_err = float(np.max(np.abs(np.sort(fu["lam"]) - analytic_signed_spectrum(N, r))))
            e_t = abs(an["total"] - fu["total"])
            e_b = abs(an["bosonic"] - fu["bosonic"])
            e_f = abs(an["fermionic"] - fu["fermionic"])
            max_err = max(max_err, e_t, e_b, e_f)
            _check(spec_err < 1e-12, f"Closed-form spectrum mismatch N={N}: {spec_err}")
            _check(abs(fu["sum_V2"] - 8.0 * N) < 1e-9, f"||V||_F^2 != 8N at N={N}: {fu['sum_V2']}")
            _check(max(e_t, e_b, e_f) < 1e-11, f"6j DK vs full DK N={N} L={L}: {e_t}, {e_b}, {e_f}")
            row = {"analytic_total": an["total"], "analytic_bosonic": an["bosonic"],
                   "analytic_fermionic": an["fermionic"], "full_dk_total": fu["total"],
                   "abs_err_total": e_t, "abs_err_bosonic": e_b, "abs_err_fermionic": e_f,
                   "closed_form_spectrum_err": spec_err}
            ref = None
            tol = None
            if L == 2 and N in TABLE2_L2:
                ref, tol = TABLE2_L2[N], 1e-5
            elif L == 3 and N in TABLE2_L3_3DEC:
                ref, tol = TABLE2_L3_3DEC[N], 5e-4
            elif L == 4 and N in TABLE2_L4_3DEC:
                ref, tol = TABLE2_L4_3DEC[N], 5e-4
            if ref is not None:
                d = abs(an["total"] - ref)
                _check(d < tol, f"Paper XXII Table 2 mismatch N={N} L={L}: {an['total']} vs {ref}")
                row["paper22_table2"] = ref
                row["abs_diff_vs_table2"] = d
                row["table2_tolerance"] = tol
            cross[f"N={N},L={L}"] = row
            print(f"  N={N:2d} L={L}: H4(6j)={an['total']:+.6f} = B {an['bosonic']:+.4f} + F {an['fermionic']:+.4f}; "
                  f"|6j - full DK|<={_ub(max(e_t, e_b, e_f))}"
                  + (f", |6j - Table2|<={_ub(row['abs_diff_vs_table2'])}" if ref is not None else ""))
    out["analytic_vs_full_dk_and_table2"] = cross
    out["max_abs_err_analytic_vs_full_dk"] = max_err

    # (c) finite-N closed-form scan N = 3..50 (including exact L = 1 Goldstone check and full 2 <= L <= N-1 scan)
    rows = {}
    max_l1_goldstone = 0.0
    most_neg_by_N = {}
    all_L_totals = {}
    for N in range(3, 51):
        r = rstar[N]
        c = r * N
        an1 = analytic_h4(N, 1, r)
        _check(abs(an1["sum_orbital_weights"] - 2.0 * N) < 1e-9 and an1["max_spin_recoupling_sum_err"] < 1e-12,
               f"6j sum rules N={N} L=1: {an1['sum_orbital_weights']}, {an1['max_spin_recoupling_sum_err']}")
        _check(abs(an1["total"]) < 1e-11, f"L=1 Goldstone rotation mode nonzero at N={N}: H_4(1;{N})={an1['total']}")
        max_l1_goldstone = max(max_l1_goldstone, abs(an1["total"]))
        row = {"r_star": r, "r_star_times_N": c, "rN_over_sqrt_lnN": c / math.sqrt(math.log(N)),
               "lambert_kappa_c2_exp_c2_over_N": c * c * math.exp(c * c) / N, "E_S2": s2_energy(r, N),
               "L=1_goldstone_total": an1["total"]}
        per_L = {}
        for L in range(2, N):
            an = analytic_h4(N, L, r)
            _check(abs(an["sum_orbital_weights"] - 2.0 * N) < 1e-9 and an["max_spin_recoupling_sum_err"] < 1e-12,
                   f"6j sum rules N={N} L={L}: {an['sum_orbital_weights']}, {an['max_spin_recoupling_sum_err']}")
            _check(an["bosonic"] > 0.0, f"Bosonic DK part not positive at N={N} L={L}: {an['bosonic']}")
            per_L[L] = an["total"]
            if L in (2, 3, 4):
                row[f"L={L}"] = {"total": an["total"], "bosonic": an["bosonic"], "fermionic": an["fermionic"]}
        best_L = min(per_L, key=per_L.get)
        row["most_negative_L_all_2_to_N_minus_1"] = int(best_L)
        row["most_negative_H4_all_2_to_N_minus_1"] = float(per_L[best_L])
        most_neg_by_N[str(N)] = {"L": int(best_L), "H4": float(per_L[best_L])}
        all_L_totals[N] = per_L
        rows[N] = row
    on2, f2 = onset_of_negativity(rows, "L=2")
    on3, f3 = onset_of_negativity(rows, "L=3")
    on4, f4 = onset_of_negativity(rows, "L=4")
    _check(on2 == 5 and f2 == 5, f"L=2 tachyon onset {on2} (first negative {f2}) != 5")
    _check(on3 == 7 and f3 == 7, f"L=3 tachyon onset {on3} (first negative {f3}) != 7")
    _check(on4 == 9 and f4 == 9, f"L=4 tachyon onset {on4} (first negative {f4}) != 9")
    _check(all(rows[N]["L=4"]["total"] < 0.0 for N in range(9, 51)), "L=4 not negative for all N=9..50")
    _check(all(rows[N]["L=3"]["total"] < 0.0 for N in range(7, 51)), "L=3 not negative for all N=7..50")
    _check(all(rows[N]["L=2"]["total"] < 0.0 for N in range(5, 51)), "L=2 not negative for all N=5..50")
    # Higher-L crossovers among L = 2, 3, 4
    cross_3_lt_2 = next(N for N in range(4, 51) if rows[N]["L=3"]["total"] < rows[N]["L=2"]["total"])
    cross_4_lt_2 = next(N for N in range(5, 51) if rows[N]["L=4"]["total"] < rows[N]["L=2"]["total"])
    cross_4_lt_3 = next(N for N in range(5, 51) if rows[N]["L=4"]["total"] < rows[N]["L=3"]["total"])
    _check((cross_3_lt_2, cross_4_lt_2, cross_4_lt_3) == (14, 17, 21),
           f"Unexpected higher-L crossover N: {(cross_3_lt_2, cross_4_lt_2, cross_4_lt_3)}")
    for N in range(5, 51):
        b, fm = rows[N]["L=2"]["bosonic"], rows[N]["L=2"]["fermionic"]
        _check(fm < 0.0 and abs(fm) > b, f"L=2 fermionic dominance fails at N={N}: B={b}, F={fm}")
    cs = [rows[N]["r_star_times_N"] for N in range(3, 51)]
    _check(all(cs[i + 1] > cs[i] for i in range(len(cs) - 1)), "r_* N not strictly increasing in N")
    ratios = [rows[N]["rN_over_sqrt_lnN"] for N in range(10, 51)]
    ratio_spread = max(ratios) / min(ratios)
    _check(ratio_spread < 1.15, f"r_* N / sqrt(ln N) not stable on N=10..50: spread={ratio_spread}")
    kap_all = [rows[N]["lambert_kappa_c2_exp_c2_over_N"] for N in range(3, 51)]
    kap_monotone_dec = all(kap_all[i + 1] < kap_all[i] for i in range(len(kap_all) - 1))
    _check(kap_monotone_dec, "Expected kappa_N strictly decreasing on N=3..50")
    kap = [rows[N]["lambert_kappa_c2_exp_c2_over_N"] for N in range(10, 51)]

    def slope(key, part, n1, n2):
        a, b = abs(rows[n1][key][part]), abs(rows[n2][key][part])
        return math.log(b / a) / math.log(n2 / n1)

    growth = {
        "L2_bosonic_loglog_slope_N25_to_N50": slope("L=2", "bosonic", 25, 50),
        "L2_fermionic_loglog_slope_N25_to_N50": slope("L=2", "fermionic", 25, 50),
        "L2_total_loglog_slope_N25_to_N50": slope("L=2", "total", 25, 50),
        "L2_bosonic_over_lnN": {str(n): rows[n]["L=2"]["bosonic"] / math.log(n) for n in (10, 20, 30, 40, 50)},
        "L2_fermionic_over_N": {str(n): rows[n]["L=2"]["fermionic"] / n for n in (10, 20, 30, 40, 50)},
        "L2_fermionic_times_rN_sq_over_N": {str(n): rows[n]["L=2"]["fermionic"] * rows[n]["r_star_times_N"] ** 2 / n
                                            for n in (10, 20, 30, 40, 50)},
        "L2_abs_F_over_B": {str(n): abs(rows[n]["L=2"]["fermionic"]) / rows[n]["L=2"]["bosonic"]
                            for n in (5, 10, 20, 30, 40, 50)},
    }
    out["max_abs_L1_goldstone_N3_to_N50"] = max_l1_goldstone
    out["large_N_scan_N3_to_N50"] = {str(N): rows[N] for N in rows}
    out["tachyon_onsets"] = {"L=2": on2, "L=3": on3, "L=4": on4,
                             "L2_negative_for_all_N5_to_N50": True,
                             "L3_negative_for_all_N7_to_N50": True,
                             "L4_negative_for_all_N9_to_N50": True,
                             "N4_L2_bosonic_fermionic_cancellation": {
                                 "bosonic": rows[4]["L=2"]["bosonic"],
                                 "fermionic": rows[4]["L=2"]["fermionic"],
                                 "total": rows[4]["L=2"]["total"],
                                 "note": "0.3% cancellation specific to (alpha, cF, d2) = (1.0, 0.25, 0.005)",
                             }}
    out["higher_L_crossovers_and_full_scan"] = {
        "first_N_H4_L3_below_H4_L2": cross_3_lt_2,
        "first_N_H4_L4_below_H4_L2": cross_4_lt_2,
        "first_N_H4_L4_below_H4_L3": cross_4_lt_3,
        "most_negative_multiplet_by_N": most_neg_by_N,
        "N50_most_negative": {"L": rows[50]["most_negative_L_all_2_to_N_minus_1"],
                              "H4": rows[50]["most_negative_H4_all_2_to_N_minus_1"]},
    }
    out["r_star_scaling"] = {
        "rN_over_sqrt_lnN_min_N10_50": min(ratios), "rN_over_sqrt_lnN_max_N10_50": max(ratios),
        "rN_over_sqrt_lnN_spread_ratio_N10_50": ratio_spread,
        "rN_over_sqrt_lnN_at_N3": rows[3]["rN_over_sqrt_lnN"],
        "rN_over_sqrt_lnN_min_attained_at_N": 10,
        "lambert_kappa_at_N3": rows[3]["lambert_kappa_c2_exp_c2_over_N"],
        "lambert_kappa_min_N10_50": min(kap), "lambert_kappa_max_N10_50": max(kap),
        "lambert_kappa_strictly_decreasing_N3_to_N50": kap_monotone_dec,
        "finite_N_scan_range": "N=3..50 (exact r_* from the closed-form spectrum); ratio and kappa ranges quoted on N=10..50",
        "note": ("Finite-N fact (scan N=3..50): kappa_N := (r_* N)^2 exp((r_* N)^2) / N decreases monotonically from "
                 "0.3896 (N=3) and 0.3726 (N=10) to 0.3407 (N=50) with no observed plateau on N <= 50, while "
                 "r_* N / sqrt(ln N) attains a minimum 0.7109 at N=10 and rises to 0.7319 at N=50. Asymptotic heuristic "
                 "(untested premise, not proved here): if kappa_N tends to a positive constant, then "
                 "(r_* N)^2 = W(kappa_N N) ~ ln N - ln ln N, so r_* N = O(sqrt(ln N))."),
    }
    out["growth_diagnostics"] = growth
    print(f"  Scan N=3..50: L=1 Goldstone max|H4|<={_ub(max_l1_goldstone)}; onsets L=2 -> N={on2}, L=3 -> N={on3}, L=4 -> N={on4}; "
          f"crossovers L=3<L=2 at N={cross_3_lt_2}, L=4<L=3 at N={cross_4_lt_3} (N=50 argmin L={rows[50]['most_negative_L_all_2_to_N_minus_1']}); "
          f"r_*N/sqrt(lnN) [N=10..50] in [{math.floor(min(ratios) * 1e4) / 1e4:.4f}, {math.ceil(max(ratios) * 1e4) / 1e4:.4f}]; "
          f"L=2 at N=50: B={rows[50]['L=2']['bosonic']:+.3f}, F={rows[50]['L=2']['fermionic']:+.3f}")
    return out


# =====================================================================
# PROPOSITION 4.2 machinery: Paper XXII packing, chirality-block objective
# =====================================================================
class Packer:
    """Paper XXII packed Hermitian coordinates (diag; then (Re, Im) of i<j in row-major order)."""

    def __init__(self, N):
        self.N = N
        self.blk = N * N
        self.iu = np.triu_indices(N, 1)
        self.nup = N * (N - 1) // 2
        w1 = np.concatenate([np.ones(N), 2.0 * np.ones(2 * self.nup)])
        self.w = np.tile(w1, 4)
        self.sw = np.sqrt(self.w)
        self.di = np.diag_indices(N)

    def unpack(self, x):
        N = self.N
        hs = []
        for mu in range(4):
            seg = x[mu * self.blk:(mu + 1) * self.blk]
            A = np.zeros((N, N), dtype=complex)
            A[self.di] = seg[:N]
            off = seg[N:]
            z = off[0::2] + 1j * off[1::2]
            A[self.iu] = z
            A[self.iu[1], self.iu[0]] = np.conj(z)
            hs.append(A)
        return hs

    def pack(self, hs):
        out = []
        for h in hs:
            seg = np.empty(self.blk)
            seg[:self.N] = np.diag(h).real
            z = h[self.iu]
            seg[self.N::2] = z.real
            seg[self.N + 1::2] = z.imag
            out.append(seg)
        return np.concatenate(out)

    def pack_grad(self, Ghs):
        out = []
        for G_h in Ghs:
            seg = np.empty(self.blk)
            seg[:self.N] = np.diag(G_h).real
            z = G_h[self.iu]
            seg[self.N::2] = 2.0 * z.real
            seg[self.N + 1::2] = 2.0 * z.imag
            out.append(seg)
        return np.concatenate(out)


def contract_grad(G_D, N):
    """Paper XXII contraction of dE/dD into Hermitian gradients dE/dh_mu (verbatim einsums)."""
    G4 = G_D.reshape(4, N, N, 4, N, N)
    out = []
    for mu in range(4):
        M_mu = np.einsum("sabtcd,ts->abcd", G4, AXIALS[mu])
        G_h = np.einsum("abcb->ac", M_mu) - np.einsum("abad->bd", M_mu).T
        out.append(0.5 * (G_h + G_h.conj().T))
    return out


def full_pure_eg(x, P):
    """Reference: Paper XXII safe_pure_eg on the full 4N^2 x 4N^2 operator."""
    N = P.N
    hs = P.unpack(x)
    D = sum(np.kron(AXIALS[mu], ad_op(hs[mu])) for mu in range(4))
    D = 0.5 * (D + D.conj().T)
    ev, U = la.eigh(D)
    e2 = ev * ev
    if float(np.max(ALPHA * e2)) > 200.0:
        return 1e30, np.zeros_like(x)
    ex = np.exp(ALPHA * e2)
    E = float(np.sum(e2 * ex) / (4.0 * N) - (CF / 4.0) * np.sum(np.log(e2 + D2)))
    Vp = (1.0 + ALPHA * e2) * ex / (4.0 * N) - (CF / 4.0) / (e2 + D2)
    G_D = (U * (2.0 * ev * Vp)) @ U.conj().T
    return E, P.pack_grad(contract_grad(G_D, N))


def chiral_block(hs):
    """B = sum_mu Gamma^mu[P, M] x ad_{h_mu}, so that D_K = [[0, B], [B^dag, 0]] in the gamma_5 basis."""
    return sum(np.kron(GPM[mu], ad_op(hs[mu])) for mu in range(4))


def _svd(B):
    try:
        return np.linalg.svd(B)
    except np.linalg.LinAlgError:
        SVD_FALLBACKS["gesvd_count"] += 1
        return la.svd(B, lapack_driver="gesvd")


def block_eg(x, P):
    """Chirality-block energy/gradient: E = 2 sum_k f(s_k^2), s_k singular values of B."""
    N = P.N
    N2 = N * N
    hs = P.unpack(x)
    B = chiral_block(hs)
    U, s, Vh = _svd(B)
    e2 = s * s
    mx = float(np.max(ALPHA * e2))
    GUARD["max_alpha_e2_seen"] = max(GUARD["max_alpha_e2_seen"], mx)
    if mx > 200.0:
        GUARD["n_triggered"] += 1
        return 1e30, np.zeros_like(x)
    ex = np.exp(ALPHA * e2)
    E = 2.0 * float(np.sum(e2 * ex) / (4.0 * N) - (CF / 4.0) * np.sum(np.log(e2 + D2)))
    Vp = (1.0 + ALPHA * e2) * ex / (4.0 * N) - (CF / 4.0) / (e2 + D2)
    X = (U * (2.0 * s * Vp)) @ Vh
    X4 = X.reshape(2, N2, 2, N2)
    G6 = np.zeros((4, N2, 4, N2), dtype=complex)
    for ip, p in enumerate(PIDX):
        for im, m in enumerate(MIDX):
            blk = X4[ip, :, im, :]
            G6[p, :, m, :] = blk
            G6[m, :, p, :] = blk.conj().T
    return E, P.pack_grad(contract_grad(G6.reshape(4 * N2, 4 * N2), N))


def block_energy(x, P):
    hs = P.unpack(x)
    s = np.linalg.svd(chiral_block(hs), compute_uv=False)
    e2 = s * s
    fb, ff = f_parts(e2, P.N)
    return 2.0 * float(np.sum(fb + ff))


def newton_cg_polish(x, P, max_outer=8, max_cg=120, target=1e-12):
    """Gradient-only truncated Newton-CG in Frobenius coordinates y = sqrt(w) x.
    Hessian-vector products by central differences of the analytic gradient; steps are
    accepted on decrease of ||grad|| (no energy line search, immune to E round-off)."""
    sw = P.sw

    def gy(yv):
        E, g = block_eg(yv / sw, P)
        return E, g / sw

    y = x * sw
    E, g = gy(y)
    hist = [float(np.max(np.abs(g * sw)))]
    n_eval = 1
    for _ in range(max_outer):
        if float(np.max(np.abs(g * sw))) < target:
            break
        if len(hist) >= 2 and hist[-1] > 0.3 * hist[-2]:
            break  # stagnation at the gradient round-off floor
        p = np.zeros_like(y)
        r = -g.copy()
        d = r.copy()
        rr = float(r @ r)
        r0 = math.sqrt(rr)
        eta = max(1e-8, min(1e-2, math.sqrt(r0)))
        for _it in range(max_cg):
            dn = math.sqrt(float(d @ d))
            hfd = 1e-5 / dn
            _, gp = gy(y + hfd * d)
            _, gm = gy(y - hfd * d)
            n_eval += 2
            Hd = (gp - gm) / (2.0 * hfd)
            dHd = float(d @ Hd)
            if dHd <= 1e-10 * dn * dn:
                break
            a = rr / dHd
            p = p + a * d
            r = r - a * Hd
            rr_new = float(r @ r)
            if math.sqrt(rr_new) < eta * r0:
                break
            d = r + (rr_new / rr) * d
            rr = rr_new
        accepted = False
        gnorm = float(np.linalg.norm(g))
        for frac in (1.0, 0.5, 0.25, 0.125):
            E_t, g_t = gy(y + frac * p)
            n_eval += 1
            if float(np.linalg.norm(g_t)) < gnorm and E_t <= E + 1e-9:
                y, E, g = y + frac * p, E_t, g_t
                accepted = True
                break
        hist.append(float(np.max(np.abs(g * sw))))
        if not accepted:
            break
    return y / sw, {"grad_inf_history_x": hist, "n_grad_evals": n_eval, "n_outer_max": max_outer,
                    "target_grad_inf": target, "polish_target_reached": bool(hist[-1] < target)}


def principal_axes(hs):
    G = np.array([[float(np.trace(hs[m] @ hs[n]).real) for n in range(4)] for m in range(4)])
    gev, O = la.eigh(G)
    order = np.argsort(gev)[::-1]
    gev = gev[order]
    O = O[:, order]
    axes = [sum(O[mu, k] * hs[mu] for mu in range(4)) for k in range(4)]
    return gev, axes


def kramers_scan(axes, N):
    """Search for anti-unitary K = U conj with U h_k^* U^dag = s_k h_k on skew (K^2=-1) or symmetric (K^2=+1) U."""
    iu = np.triu_indices(N, 1)
    nb = len(iu[0])
    Bskew = np.zeros((N * N, nb))
    Bsym = np.zeros((N * N, nb + N))
    for k, (i, j) in enumerate(zip(iu[0], iu[1])):
        Bskew[i * N + j, k] = 1.0 / math.sqrt(2.0)
        Bskew[j * N + i, k] = -1.0 / math.sqrt(2.0)
        Bsym[i * N + j, k] = 1.0 / math.sqrt(2.0)
        Bsym[j * N + i, k] = 1.0 / math.sqrt(2.0)
    for i in range(N):
        Bsym[i * N + i, nb + i] = 1.0
    IN = np.eye(N, dtype=complex)
    hscale = max(float(np.linalg.norm(h, 2)) for h in axes)
    res = {}
    best = {}
    for label, Bas in (("skew_K2_minus1", Bskew), ("symmetric_K2_plus1", Bsym)):
        pats = []
        for s in itertools.product((1, -1), repeat=4):
            A = np.vstack([(np.kron(IN, axes[k]) - s[k] * np.kron(axes[k], IN)) @ Bas for k in range(4)])
            _, sv, Vh = np.linalg.svd(A, full_matrices=False)
            smin = float(sv[-1])
            rel = smin / (2.0 * hscale)
            row = {"signs": list(s), "sigma_min": smin, "sigma_min_rel": rel,
                   "nullity_rel_lt_1e-6": int(np.sum(sv / (2.0 * hscale) < 1e-6))}
            if rel < 1e-6:
                c = Vh[-1].conj()
                Um = (Bas @ c).reshape(N, N)
                Pp, _, Qh = np.linalg.svd(Um)
                W = Pp @ Qh
                skew = label.startswith("skew")
                row["UK_transpose_sym_residual"] = fro(W.T + W) if skew else fro(W.T - W)
                row["UK_unitarity_residual"] = fro(W @ W.conj().T - IN)
                # K^2 = U conj(U): -I for the skew (symplectic) case, +I for the symmetric (orthogonal) case
                row["UK_antiunitary_involution_residual"] = fro(W @ W.conj() + IN) if skew else fro(W @ W.conj() - IN)
                row["max_conjugation_residual"] = max(fro(W @ axes[k].conj() @ W.conj().T - s[k] * axes[k]) for k in range(4))
            pats.append(row)
        pats.sort(key=lambda r_: r_["sigma_min_rel"])
        res[label] = pats
        best[label] = {"signs": pats[0]["signs"], "sigma_min_rel": pats[0]["sigma_min_rel"],
                       "exists_rel_lt_1e-6": bool(pats[0]["sigma_min_rel"] < 1e-6)}
    return res, best


SIGMAS = np.logspace(-4.0, 5.0, 1801)


def spectral_dimension(e2):
    """Paper XXI convention: d_s(sigma) = -2 dln Tr e^{-sigma X}/dln sigma = 2 sigma <X>_sigma (full trace)."""
    e2 = np.maximum(np.asarray(e2, dtype=float), 0.0)
    W = np.exp(-SIGMAS[:, None] * e2[None, :])
    ds = 2.0 * SIGMAS * (W @ e2) / np.sum(W, axis=1)
    i = int(np.argmax(ds))
    _check(0 < i < len(SIGMAS) - 1, f"Spectral-dimension peak at grid boundary (index {i})")
    return ds, float(ds[i]), float(SIGMAS[i])


def symmetry_tangent(xstar, P):
    """Paper XXII symmetry generators (4 shifts, N^2-1 SU(N), 6 SO(4)) in Frobenius coordinates."""
    N = P.N
    hs = P.unpack(xstar)
    sw = P.sw
    cols = []
    IN = np.eye(N, dtype=complex)
    Z = np.zeros((N, N), dtype=complex)
    for mu in range(4):
        dh = [Z] * 4
        dh[mu] = IN
        cols.append(sw * P.pack(dh))
    gens = []
    for k in range(1, N):
        d = np.zeros(N, dtype=complex)
        d[:k] = 1.0
        d[k] = -float(k)
        gens.append(np.diag(d))
    for i in range(N):
        for j in range(i + 1, N):
            E_re = np.zeros((N, N), dtype=complex)
            E_re[i, j] = 1.0
            E_re[j, i] = 1.0
            gens.append(E_re)
            E_im = np.zeros((N, N), dtype=complex)
            E_im[i, j] = -1j
            E_im[j, i] = 1j
            gens.append(E_im)
    for T in gens:
        cols.append(sw * P.pack([1j * (T @ h - h @ T) for h in hs]))
    for a in range(4):
        for b in range(a + 1, 4):
            dh = [Z] * 4
            dh[a] = hs[b]
            dh[b] = -hs[a]
            cols.append(sw * P.pack(dh))
    return np.column_stack(cols)


def fd_frob_hessian(x, P, h_eps=1e-5):
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        xp = x.copy()
        xp[i] += h_eps
        xm = x.copy()
        xm[i] -= h_eps
        _, gp = block_eg(xp, P)
        _, gm = block_eg(xm, P)
        H[:, i] = (gp - gm) / (2.0 * h_eps)
    inv_sw = 1.0 / P.sw
    Hf = H * np.outer(inv_sw, inv_sw)
    asym = fro(Hf - Hf.T)
    return 0.5 * (Hf + Hf.T), asym, Hf


def fd_frob_column(x, P, i, h_eps):
    xp = x.copy()
    xp[i] += h_eps
    xm = x.copy()
    xm[i] -= h_eps
    _, gp = block_eg(xp, P)
    _, gm = block_eg(xm, P)
    return (gp - gm) / (2.0 * h_eps) / (P.sw * P.sw[i])


def fd_rayleigh(x, P, v, h_eps):
    """v^T H v for a unit Frobenius-coordinate vector v, by central differences of the gradient."""
    dx = v / P.sw
    _, gp = block_eg(x + h_eps * dx, P)
    _, gm = block_eg(x - h_eps * dx, P)
    return float(((gp - gm) / (2.0 * h_eps)) @ dx)


def composite_simpson(y, h):
    _check(len(y) % 2 == 1 and len(y) >= 3, "Simpson rule needs an odd number of samples")
    return h / 3.0 * float(y[0] + y[-1] + 4.0 * np.sum(y[1:-1:2]) + 2.0 * np.sum(y[2:-1:2]))


def thermal_cubic_quartic(lam, c3, c4, beta):
    """Two-sided 1D model V(q) = lam q^2/2 + c3 q^3 + c4 q^4 on [-q_max, q_max] with beta V(+-q_max) >= 60."""
    _check(c4 > 0.0 and c3 * c3 < 2.0 * c4 * lam, f"Cubic-quartic potential not positive: lam={lam}, c3={c3}, c4={c4}")

    def V(q):
        return 0.5 * lam * q * q + c3 * q ** 3 + c4 * q ** 4

    q = math.sqrt((-0.5 * lam + math.sqrt(0.25 * lam * lam + 4.0 * c4 * 60.0 / beta)) / (2.0 * c4))
    for _ in range(60):
        if beta * V(q) >= 60.0 and beta * V(-q) >= 60.0:
            break
        q *= 1.1
    _check(beta * V(q) >= 60.0 and beta * V(-q) >= 60.0, "Cubic-quartic integration window not found")

    def w(t):
        return math.exp(-beta * V(t))

    kw = {"epsabs": 0.0, "epsrel": 1e-11, "limit": 400, "points": [0.0]}
    Z = spi.quad(w, -q, q, **kw)[0]
    EV = spi.quad(lambda t: V(t) * w(t), -q, q, **kw)[0]
    QV = spi.quad(lambda t: t * (lam * t + 3.0 * c3 * t * t + 4.0 * c4 * t ** 3) * w(t), -q, q, **kw)[0]
    return 2.0 * beta * EV / Z, beta * QV / Z, q


def thermal_equipartition(lam, c4, beta):
    """2 beta <V> and virial beta <q V'(q)> for V(q) = lam q^2 / 2 + c4 q^4 (even; integrate on [0, q_max])."""
    target = 60.0 / beta
    q2 = (-0.5 * lam + math.sqrt(0.25 * lam * lam + 4.0 * c4 * target)) / (2.0 * c4)
    qmax = math.sqrt(q2)

    def V(q):
        return 0.5 * lam * q * q + c4 * q ** 4

    def w(q):
        return math.exp(-beta * V(q))

    kw = {"epsabs": 0.0, "epsrel": 1e-11, "limit": 200}
    Z = spi.quad(w, 0.0, qmax, **kw)[0]
    EV = spi.quad(lambda q: V(q) * w(q), 0.0, qmax, **kw)[0]
    QV = spi.quad(lambda q: q * (lam * q + 4.0 * c4 * q ** 3) * w(q), 0.0, qmax, **kw)[0]
    return 2.0 * beta * EV / Z, beta * QV / Z, qmax


def crystal_observables(N, P, x, E_S2):
    IN = np.eye(N, dtype=complex)
    hs = [h - (float(np.trace(h).real) / N) * IN for h in P.unpack(x)]
    Ks = [ad_op(h) for h in hs]
    evDel = np.sort(la.eigvalsh(sum(K @ K for K in Ks)))
    s = np.sort(np.linalg.svd(chiral_block(hs), compute_uv=False))
    e2D = np.concatenate([s * s, s * s])
    kd = int(np.sum(evDel < 1e-6))
    kdk = 2 * int(np.sum(s < 1e-4))
    R2 = la.eigvalsh(sum(h @ h for h in hs))
    gev, axes = principal_axes(hs)
    pair_rows = []
    for k, a in enumerate(axes):
        ev = np.sort(la.eigvalsh(a))
        split = float(np.max(np.abs(ev[1::2] - ev[0::2])))
        width = float(ev[-1] - ev[0])
        pair_rows.append({"axis": k + 1, "gram_eig": float(gev[k]), "max_pair_split": split,
                          "eig_range": width, "max_pair_split_rel": split / width,
                          "eigenvalues": [float(v) for v in ev]})
    kr_full, kr_best = kramers_scan(axes, N)
    ds_D, pk_D, sg_D = spectral_dimension(e2D)
    ds_L, pk_L, sg_L = spectral_dimension(evDel)
    gaps = [float((gev[k] - gev[k + 1]) / gev[0]) for k in range(3)]
    return {
        "ker_Delta": kd,
        "ker_DK": kdk,
        "ker_ratio": kd / kdk if kdk else None,
        "gap_DK": float(s[2]),
        "R2_spread": float((R2.max() - R2.min()) / R2.mean()),
        "gram4_eigs": [float(v) for v in gev],
        "gram4_ratio_lam4_over_lam1": float(gev[-1] / gev[0]),
        "gram4_relative_gaps": gaps,
        "gram4_near_degenerate_axes": bool(min(gaps) < 1e-3),
        "kramers_pairing_principal_axes": pair_rows,
        "kramers_operator_best": kr_best,
        "kramers_operator_scan": kr_full,
        "kramers_axes_convention": ("centered principal Gram axes a_1..a_4 (traceless h_mu rotated to the eigenbasis of "
                                    "G_mn = Tr(h_m h_n), descending; a_4 = smallest-Gram axis)"),
        "spectral_dim_DK2_peak": pk_D,
        "spectral_dim_DK2_sigma_peak": sg_D,
        "spectral_dim_Delta_mod_peak": pk_L,
        "spectral_dim_Delta_mod_sigma_peak": sg_L,
        "spectral_dim_DK2_curve_sampled": [[float(SIGMAS[i]), float(ds_D[i])] for i in range(0, len(SIGMAS), 50)],
        "spectral_dim_Delta_mod_curve_sampled": [[float(SIGMAS[i]), float(ds_L[i])] for i in range(0, len(SIGMAS), 50)],
    }


def part2_block_crosscheck():
    """Exact 2N^2 chirality-block reduction vs full 4N^2 eigh at N = 6 (seed-11 start point)."""
    N = 6
    P = Packer(N)
    x0 = np.random.default_rng(11).standard_normal(4 * N * N) * 0.25
    t0 = time.time()
    for _ in range(5):
        E_f, g_f = full_pure_eg(x0, P)
    t_full = (time.time() - t0) / 5.0
    t0 = time.time()
    for _ in range(5):
        E_b, g_b = block_eg(x0, P)
    t_blk = (time.time() - t0) / 5.0
    hs = P.unpack(x0)
    D = sum(np.kron(AXIALS[mu], ad_op(hs[mu])) for mu in range(4))
    e2_full = np.sort(la.eigvalsh(0.5 * (D + D.conj().T)) ** 2)
    s = np.linalg.svd(chiral_block(hs), compute_uv=False)
    e2_blk = np.sort(np.concatenate([s * s, s * s]))
    spec_err = float(np.max(np.abs(e2_full - e2_blk)))
    N2 = N * N
    Dperm = D[np.ix_([p * N2 + k for p in PIDX for k in range(N2)], [m * N2 + k for m in MIDX for k in range(N2)])]
    blk_err = fro(Dperm - chiral_block(hs))
    e_rel = abs(E_f - E_b) / max(1.0, abs(E_f))
    g_err = float(np.max(np.abs(g_f - g_b))) / max(1.0, float(np.max(np.abs(g_f))))
    v = np.random.default_rng(2026121323).standard_normal(len(x0))
    hfd = 1e-6
    dE_fd = (block_energy(x0 + hfd * v, P) - block_energy(x0 - hfd * v, P)) / (2.0 * hfd)
    dE_an = float(g_b @ v)
    fd_rel = abs(dE_fd - dE_an) / max(1.0, abs(dE_an))
    # coordinate-wise central FD covering diagonal, Re(off-diagonal) and Im(off-diagonal) entries of every h_mu
    coord_rows = []
    coord_max = 0.0
    for mu in range(4):
        base = mu * N2
        for kind, idx in (("diag", base + 0), ("re_offdiag", base + N), ("im_offdiag", base + N + 1),
                          ("diag_last", base + N - 1), ("im_offdiag_last", base + N2 - 1)):
            xp = x0.copy()
            xp[idx] += hfd
            xm = x0.copy()
            xm[idx] -= hfd
            gfd = (block_energy(xp, P) - block_energy(xm, P)) / (2.0 * hfd)
            err = abs(gfd - float(g_b[idx])) / max(1.0, abs(float(g_b[idx])))
            coord_max = max(coord_max, err)
            coord_rows.append({"mu": mu, "kind": kind, "index": idx, "grad_analytic": float(g_b[idx]),
                               "grad_fd": gfd, "rel_err": err})
    _check(spec_err < 1e-13 and blk_err < 1e-13, f"Chirality block spectrum mismatch: spec={spec_err}, block={blk_err}")
    _check(e_rel < 1e-13 and g_err < 1e-10, f"Block vs full energy/gradient mismatch: dE_rel={e_rel}, dg_rel={g_err}")
    _check(fd_rel < 1e-6 and coord_max < 1e-6, f"Block gradient vs finite difference: dir={fd_rel}, coord={coord_max}")
    print(f"  2N^2 chirality block at N=6: |spec diff|<={_ub(spec_err)}, |dE|/E<={_ub(e_rel)}, grad_rel_diff<={_ub(g_err)}, "
          f"FD dir<={_ub(fd_rel)}, FD coord (diag/Re/Im)<={_ub(coord_max)}, "
          f"t_full={1e3 * t_full:.2f} ms, t_block={1e3 * t_blk:.2f} ms")
    return {"N": N, "DK2_spectrum_max_abs_diff": spec_err, "D_offdiag_block_equals_B_err": blk_err,
            "energy_rel_diff": e_rel, "grad_rel_diff": g_err, "grad_vs_central_fd_rel": fd_rel,
            "coordinate_fd_checks": coord_rows, "coordinate_fd_max_rel_err": coord_max}


def part2_crystals(rstar):
    seeds = {6: 11, 8: 15, 10: 210, 12: 213}
    maxit = {6: 600, 8: 500, 10: 350, 12: 300}
    # N = 6, 8: tight settings (N = 6 feeds the 144 x 144 Hessian); N = 10, 12: relaxed L-BFGS-B
    # tolerances and polish target for wall time (final |g|_inf < 1e-8 is still hard-checked).
    gtols = {6: 1e-10, 8: 1e-10, 10: 1e-9, 12: 1e-9}
    ftols = {6: 1e-15, 8: 1e-15, 10: 1e-13, 12: 1e-13}
    # polish targets sit above the ~1e-12 gradient round-off floor so that they are actually reached
    polish_target = {6: 1e-11, 8: 1e-11, 10: 1e-10, 12: 1e-10}
    certification = {6: "hessian_certified_local_minimum", 8: "stationary_candidate",
                     10: "stationary_candidate", 12: "stationary_candidate"}
    rows = []
    xs = {}
    for N in (6, 8, 10, 12):
        t0 = time.time()
        P = Packer(N)
        x0 = np.random.default_rng(seeds[N]).standard_normal(4 * N * N) * 0.25
        res = spo.minimize(block_eg, x0, args=(P,), method="L-BFGS-B", jac=True,
                           options={"maxiter": maxit[N], "gtol": gtols[N], "ftol": ftols[N]})
        _, g_l = block_eg(res.x, P)
        x_opt, pinfo = newton_cg_polish(res.x.copy(), P, target=polish_target[N])
        E, g = block_eg(x_opt, P)
        g_inf = float(np.max(np.abs(g)))
        g_frob = float(np.linalg.norm(g / P.sw))
        E_S2 = s2_energy(rstar[N], N)
        obs = crystal_observables(N, P, x_opt, E_S2)
        hs_fin = P.unpack(x_opt)
        s_fin = np.linalg.svd(chiral_block(hs_fin), compute_uv=False)
        max_exp = float(np.max(ALPHA * s_fin * s_fin))
        _check(max_exp < 200.0, f"N={N} final crystal exceeds overflow guard: alpha*e2_max={max_exp}")
        row = {"N": N, "seed": seeds[N], "opt_maxiter": maxit[N], "opt_nit": int(res.nit),
               "opt_success": bool(res.success), "opt_status": int(res.status), "opt_message": str(res.message),
               "opt_gtol": gtols[N], "opt_ftol": ftols[N], "polish_target_grad_inf": polish_target[N],
               "lbfgsb_grad_inf": float(np.max(np.abs(g_l))), "newton_cg_polish": pinfo,
               "final_max_alpha_e2_exponent": max_exp,
               "grad_inf_norm": g_inf, "final_grad_inf_norm": g_inf, "grad_frobenius_2norm": g_frob,
               "lbfgs_success": bool(res.success), "polish_target_reached": pinfo["polish_target_reached"],
               "certification_level": certification[N],
               "E_P3": E, "E_S2": E_S2, "E_P3_minus_E_S2": E - E_S2, "r_star_S2": rstar[N]}
        row.update(obs)
        if N in P22_EP3:
            row["E_P3_paper22"] = P22_EP3[N]
            row["E_P3_minus_paper22"] = E - P22_EP3[N]
        _check(bool(res.success), f"N={N} L-BFGS-B did not report success: status={res.status}, message={res.message}")
        _check(pinfo["polish_target_reached"], f"N={N} Newton-CG polish missed target {polish_target[N]}: {pinfo['grad_inf_history_x']}")
        _check(g_inf < 1e-8, f"N={N} crystal not converged: grad_inf={g_inf} (history {pinfo['grad_inf_history_x']})")
        _check(obs["ker_Delta"] == 1 and obs["ker_DK"] == 4, f"N={N} not on ker=1/4 branch: {obs['ker_Delta']}/{obs['ker_DK']}")
        gev = obs["gram4_eigs"]
        _check(gev[-1] > 0.0 and gev[-1] / gev[0] > 0.1, f"N={N} Gram matrix not 4-axis positive definite: {gev}")
        _check(obs["gram4_relative_gaps"][2] > 1e-3, f"N={N} smallest Gram axis a_4 not isolated: {obs['gram4_relative_gaps']}")
        split4 = obs["kramers_pairing_principal_axes"][3]["max_pair_split"]
        _check(split4 < 1e-10, f"N={N} h_4 eigenvalues not Kramers-paired: max split {split4}")
        kr = next((r_ for r_ in obs["kramers_operator_scan"]["skew_K2_minus1"] if r_["signs"] == [-1, -1, -1, 1]), None)
        _check(kr is not None and "max_conjugation_residual" in kr,
               f"N={N} no K^2=-1 operator with signs (-1,-1,-1,+1): {kr}")
        kr_res = {k_: kr[k_] for k_ in ("UK_unitarity_residual", "UK_antiunitary_involution_residual",
                                        "UK_transpose_sym_residual", "max_conjugation_residual")}
        _check(max(kr_res.values()) < 1e-10, f"N={N} signed Kramers operator residuals too large: {kr_res}")
        row["signed_kramers_certificate"] = {
            "acts_on": "centered principal Gram axes a_1..a_4 (a_4 = smallest Gram eigenvalue)",
            "K": "K = U_K o complex conjugation, U_K^T = -U_K, U_K U_K^dag = I, K^2 = U_K U_K^* = -I",
            "signs": [-1, -1, -1, 1],
            "meaning": "U_K a_k^* U_K^dag = -a_k (k=1,2,3: +-lambda spectral pairing), U_K a_4^* U_K^dag = +a_4 (Kramers doublets)",
            "sigma_min_rel": kr["sigma_min_rel"], "pair_split_h4": split4, **kr_res}
        # Rotation-invariant K^2 = +1 partner (+,+ | - | +) on (degenerate Gram pair | singlet axis | a_4),
        # corresponding to K_+ = exp(i pi J_3) K near S^2_N.
        if N in (6, 12):
            pair_axes, singlet_axis, inv_signs = [1, 2], 3, [1, 1, -1, 1]
            pair_gap = obs["gram4_relative_gaps"][0]
            sep_gap = obs["gram4_relative_gaps"][1]
        elif N == 8:
            pair_axes, singlet_axis, inv_signs = [2, 3], 1, [-1, 1, 1, 1]
            pair_gap = obs["gram4_relative_gaps"][1]
            sep_gap = obs["gram4_relative_gaps"][0]
        else:  # N == 10: (a_2, a_3) gap ~ 1e-14, a_1 within 1.03e-6; K^2=+1 only approximately resolved (~1e-8)
            pair_axes, singlet_axis, inv_signs = [2, 3], 1, [-1, 1, 1, 1]
            pair_gap = obs["gram4_relative_gaps"][1]
            sep_gap = obs["gram4_relative_gaps"][0]
        kp_scan = obs["kramers_operator_scan"]["symmetric_K2_plus1"]
        kp_inv = next((r_ for r_ in kp_scan if r_["signs"] == inv_signs), None)
        _check(kp_inv is not None, f"N={N} missing K^2=+1 scan entry for {inv_signs}")
        if N in (6, 8, 12):
            _check(pair_gap < 1e-11 and sep_gap > 1e-3,
                   f"N={N} unexpected Gram pair/singlet gap structure: {obs['gram4_relative_gaps']}")
            _check("max_conjugation_residual" in kp_inv and kp_inv["max_conjugation_residual"] < 1e-10,
                   f"N={N} rotation-invariant K^2=+1 partner (+,+|-|+) failed certification: {kp_inv}")
            p0_idx, p1_idx = pair_axes[0] - 1, pair_axes[1] - 1
            unequal_pair_patterns = [
                r_["signs"] for r_ in kp_scan
                if r_["sigma_min_rel"] < 1e-6 and r_["signs"][p0_idx] != r_["signs"][p1_idx]
            ]
            other_equal_pair = [
                r_["signs"] for r_ in kp_scan
                if r_["sigma_min_rel"] < 1e-6 and r_["signs"][p0_idx] == r_["signs"][p1_idx] and r_["signs"] != inv_signs
            ]
            _check(len(other_equal_pair) == 0,
                   f"N={N} unexpected equal-pair K^2=+1 pattern besides {inv_signs}: {other_equal_pair}")
            row["pair_invariant_K2_plus1_partner"] = {
                "form": "(+1, +1 | -1 | +1) on (degenerate Gram pair | singlet equatorial axis | a_4); model exp(i pi J_3) K",
                "degenerate_pair_axes_1based": pair_axes,
                "singlet_axis_1based": singlet_axis,
                "degenerate_pair_rel_gap": pair_gap,
                "signs_principal_axes": inv_signs,
                "sigma_min_rel": kp_inv["sigma_min_rel"],
                "max_conjugation_residual": kp_inv["max_conjugation_residual"],
                "resolved_below_1e-10": True,
                "unequal_pair_sign_patterns_basis_dependent": unequal_pair_patterns,
            }
        else:
            # At N = 10, K^2=+1 patterns sit at ~7e-9..1.2e-8 conjugation residual (not certified at 1e-10)
            best_kp = kp_scan[0]
            _check(best_kp["sigma_min_rel"] < 1e-6, f"N=10 K^2=+1 approx pattern missing: {best_kp}")
            row["pair_invariant_K2_plus1_partner"] = {
                "form": "only approximately resolved at N=10 (a_1 within rel gap 1.03e-6 of degenerate pair (a_2, a_3))",
                "degenerate_pair_axes_1based": pair_axes,
                "singlet_axis_1based": singlet_axis,
                "degenerate_pair_rel_gap": pair_gap,
                "a1_to_pair_rel_gap": sep_gap,
                "best_K2_plus1_signs": best_kp["signs"],
                "best_K2_plus1_max_conjugation_residual": best_kp.get("max_conjugation_residual"),
                "candidate_inv_signs_max_conjugation_residual": kp_inv.get("max_conjugation_residual"),
                "resolved_below_1e-10": False,
            }
        _check(E - E_S2 < 0.0, f"N={N} crystal does not beat S^2_N: {E} vs {E_S2}")
        if N == 6:
            _check(abs(E - P22_EP3[6]) < 1e-6, f"N=6 crystal differs from Paper XXII minimum: {E}")
        elif N in P22_EP3:
            _check(E < P22_EP3[N] + 1e-4, f"N={N} crystal above Paper XXII value: {E} vs {P22_EP3[N]}")
        rows.append(row)
        xs[N] = (P, x_opt)
        print(f"  N={N:2d} seed={seeds[N]:3d}: E_P3={E:.6f}, E_P3-E_S2={E - E_S2:+.4f}, ker={obs['ker_Delta']}/{obs['ker_DK']}, "
              f"|g|_inf<={_ub(g_inf)}, R2_spr={obs['R2_spread']:.4f}, lam4/lam1={obs['gram4_ratio_lam4_over_lam1']:.4f}, "
              f"pair_split(h4)<={_ub(split4)}, K^2=-1 signs (-,-,-,+) residual<={_ub(max(kr_res.values()))}, "
              f"d_s peak={obs['spectral_dim_DK2_peak']:.4f}, [{certification[N]}] ({time.time() - t0:.1f}s)")
    peaks = [r_["spectral_dim_DK2_peak"] for r_ in rows]
    peaks_L = [r_["spectral_dim_Delta_mod_peak"] for r_ in rows]
    diffs = [r_["E_P3_minus_E_S2"] for r_ in rows]
    _check(all(peaks[i + 1] > peaks[i] for i in range(3)), f"Peak d_s(D_K^2) not strictly climbing: {peaks}")
    _check(all(peaks_L[i + 1] > peaks_L[i] for i in range(3)), f"Peak d_s(Delta_mod) not strictly climbing: {peaks_L}")
    _check(peaks[2] > 2.0 and peaks[3] > 2.0, f"Peak d_s(D_K^2) does not exceed 2 at N=10 and N=12: {peaks}")
    _check(all(diffs[i + 1] < diffs[i] for i in range(3)), f"E_P3 - E_S2 not strictly decreasing: {diffs}")
    summary = {
        "peak_ds_DK2_by_N": {str(r_["N"]): r_["spectral_dim_DK2_peak"] for r_ in rows},
        "peak_ds_Delta_mod_by_N": {str(r_["N"]): r_["spectral_dim_Delta_mod_peak"] for r_ in rows},
        "peak_ds_DK2_strictly_increasing": True,
        "peak_ds_Delta_mod_strictly_increasing": True,
        "peak_ds_DK2_exceeds_2_at_N10": bool(rows[2]["spectral_dim_DK2_peak"] > 2.0),
        "peak_ds_DK2_exceeds_2_at_N12": bool(rows[3]["spectral_dim_DK2_peak"] > 2.0),
        "certification_level_by_N": {str(r_["N"]): r_["certification_level"] for r_ in rows},
        "certification_note": ("N=6: stationary point with full 144x144 Hessian certification (Prop. 4.2(b)); "
                               "N=8,10,12: stationary candidates (|g|_inf < 1e-8, ker=1/4, 4-axis Gram rank) "
                               "without Hessian certification in this script."),
        "signed_kramers_K2_minus1_signs_minus_minus_minus_plus_certified_all_N": True,
        "pair_invariant_K2_plus1_partner_by_N": {str(r_["N"]): r_["pair_invariant_K2_plus1_partner"] for r_ in rows},
        "lam4_over_lam1_by_N": {str(r_["N"]): r_["gram4_ratio_lam4_over_lam1"] for r_ in rows},
        "E_P3_minus_E_S2_by_N": {str(r_["N"]): r_["E_P3_minus_E_S2"] for r_ in rows},
        "kramers_K2_minus1_exists_by_N": {str(r_["N"]): r_["kramers_operator_best"]["skew_K2_minus1"]["exists_rel_lt_1e-6"] for r_ in rows},
        "kramers_K2_plus1_exists_by_N": {str(r_["N"]): r_["kramers_operator_best"]["symmetric_K2_plus1"]["exists_rel_lt_1e-6"] for r_ in rows},
        "spectral_dimension_convention": "Paper XXI: d_s = 2 sigma Tr(X e^{-sigma X}) / Tr(e^{-sigma X}), full trace incl. zero modes, sigma in [1e-4, 1e5] (1801 log points)",
        "kramers_note": ("Sign patterns refer to the centered principal Gram axes a_1..a_4 (descending). The certified "
                         "K^2=-1 pattern (-1,-1,-1,+1) is invariant under all O(3) rotations of a_1..a_3 and singles out "
                         "the non-degenerate smallest axis a_4. Ordering the three equatorial axes as "
                         "(degenerate Gram pair | singlet | a_4), a rotation-invariant K^2=+1 partner (+1,+1 | -1 | +1) "
                         "-- corresponding to exp(i pi J_3) K, whose composition with K is a unitary pi-rotation "
                         "(-1,-1 | +1 | +1) -- coexists at N=6 ((+1,+1,-1,+1), residual 4.71e-13), N=8 ((-1,+1,+1,+1), "
                         "residual 5.09e-11) and N=12 ((+1,+1,-1,+1), residual 9.59e-12), and is only approximately "
                         "resolved at N=10 (residuals 6.99e-9..1.15e-8, where a_1 lies within 1.03e-6 of (a_2,a_3)). "
                         "Only the unequal-sign K^2=+1 patterns on the degenerate Gram pair (present at N=8,12) are "
                         "basis dependent within that 2D eigenspace."),
    }
    return rows, summary, xs


def part2_soft_mode(P, x6):
    N = P.N
    E0 = block_energy(x6, P)
    H, H_asym, H_raw = fd_frob_hessian(x6, P)
    _check(H_asym < 1e-5 * max(1.0, fro(H)), f"FD Hessian pre-symmetrization asymmetry too large: {H_asym}")
    evH = np.sort(la.eigvalsh(H))
    n_zero = int(np.sum(np.abs(evH) < 1e-5))
    n_neg = int(np.sum(evH < -1e-5))
    n_pos = int(np.sum(evH > 1e-5))
    _check(n_zero == 45 and n_neg == 0 and n_pos == 99 and float(np.max(np.abs(evH[:45]))) < 1e-5 and evH[45] > 1e-3,
           f"N=6 Hessian counts: zero={n_zero}, neg={n_neg}, pos={n_pos}, max|zero|={np.max(np.abs(evH[:45]))}, lam46={evH[45]}")
    T = symmetry_tangent(x6, P)
    Us, ss, _ = la.svd(T, full_matrices=True)
    rank = int(np.sum(ss > 1e-8 * ss[0]))
    _check(rank == 45, f"Symmetry orbit rank {rank} != 45")
    Q = Us[:, :rank]
    hq = float(np.linalg.norm(H @ Q, 2))
    evals_all, U_H = la.eigh(H)
    order = np.argsort(np.abs(evals_all))
    Qz = U_H[:, order[:45]]
    proj = float(np.linalg.norm(Q @ Q.T - Qz @ Qz.T, 2))
    _check(hq < 1e-5 and proj < 1e-3, f"Orbit/zero-space mismatch: ||HQ||={hq}, proj={proj}")
    C = Us[:, rank:]
    lc, Uc = la.eigh(C.T @ H @ C)
    proj_vs_raw = float(np.max(np.abs(lc[:6] - evH[45:51])))
    _check(proj_vs_raw < 1e-6, f"Projected vs raw lowest physical eigenvalues differ: {proj_vs_raw}")
    # second finite-difference step: sample columns (diag / Re / Im entries) and the mode-45 Rayleigh quotient
    col_idx = [0, N, N + 1, 2 * N * N + N - 1, 4 * N * N - 1]
    col_diff = max(float(np.max(np.abs(fd_frob_column(x6, P, i, 5e-6) - H_raw[:, i]))) for i in col_idx)
    v45 = C @ Uc[:, 0]
    rq_1 = fd_rayleigh(x6, P, v45, 1e-5)
    rq_2 = fd_rayleigh(x6, P, v45, 5e-6)
    _check(col_diff < 1e-6 and abs(rq_1 - rq_2) < 1e-7 and abs(rq_1 - float(lc[0])) < 1e-6,
           f"FD step sensitivity: columns={col_diff}, RQ(1e-5)={rq_1}, RQ(5e-6)={rq_2}, lam={lc[0]}")
    fd_step = {"steps": [1e-5, 5e-6], "sample_column_indices": col_idx, "max_abs_column_diff": col_diff,
               "mode45_rayleigh_step_1e-5": rq_1, "mode45_rayleigh_step_5e-6": rq_2,
               "mode45_rayleigh_vs_eigenvalue_abs_diff": abs(rq_1 - float(lc[0]))}
    hs = [h - (float(np.trace(h).real) / N) * np.eye(N) for h in P.unpack(x6)]
    tpos = np.array([0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1])
    beta = 200.0
    modes = []
    for k in range(6):
        v = C @ Uc[:, k]
        dx = v / P.sw
        dh = P.unpack(dx)
        nrm = float(sum(np.trace(d @ d).real for d in dh))
        lor = fro(sum(1j * (hs[m] @ dh[m] - dh[m] @ hs[m]) for m in range(4)))
        dR2 = sum(hs[m] @ dh[m] + dh[m] @ hs[m] for m in range(4))
        trdR2 = abs(float(np.trace(dR2).real))
        dGr = np.array([[float(np.trace(hs[a] @ dh[b] + dh[a] @ hs[b]).real) for b in range(4)] for a in range(4)])
        tr_shift = max(abs(float(np.trace(d).real)) for d in dh)
        lam = float(lc[k])
        Ep = np.array([block_energy(x6 + t * dx, P) - E0 for t in tpos])
        Em = np.array([block_energy(x6 - t * dx, P) - E0 for t in tpos])
        sym = 0.5 * (Ep + Em)
        asym = 0.5 * (Ep - Em)
        c_odd = np.linalg.lstsq(np.column_stack([tpos, tpos ** 3, tpos ** 5]), asym, rcond=None)[0]
        yq = (sym - 0.5 * lam * tpos ** 2) / tpos ** 4
        c_ev = np.linalg.lstsq(np.column_stack([np.ones_like(tpos), tpos ** 2, tpos ** 4]), yq, rcond=None)[0]
        c_free = np.linalg.lstsq(np.column_stack([tpos ** 2, tpos ** 4, tpos ** 6, tpos ** 8]), sym, rcond=None)[0]
        c4 = float(c_ev[0])
        m05 = tpos <= 0.05 + 1e-12
        c_ev05 = np.linalg.lstsq(np.column_stack([np.ones(int(np.sum(m05))), tpos[m05] ** 2, tpos[m05] ** 4]),
                                 yq[m05], rcond=None)[0]
        row = {"mode_idx_0based": 45 + k, "mode_num_1based": 46 + k,
               "label": f"lambda_{46 + k} (0-based Hessian index {45 + k})", "eigenvalue": lam,
               "c4_fit_range_abs_t_le_0p05": float(c_ev05[0]),
               "c4_fit_range_rel_diff": abs(float(c_ev05[0]) - c4) / max(abs(c4), 1e-300), "frobenius_norm_sq": nrm, "lorenz_divergence": lor,
               "breathing_abs_Tr_dR2": trdR2, "dR2_frobenius": fro(dR2), "dG_raw_frobenius": fro(dGr),
               "dG_over_N_frobenius": fro(dGr) / N, "max_abs_trace_dh": tr_shift,
               "dE_plus": [float(v_) for v_ in Ep], "dE_minus": [float(v_) for v_ in Em], "t_values": [float(t) for t in tpos],
               "max_abs_dE_asymmetry": float(np.max(np.abs(Ep - Em))), "c1_fit": float(c_odd[0]), "c3_fit": float(c_odd[1]),
               "c4": c4, "c6": float(c_ev[1]), "c8": float(c_ev[2]),
               "free_fit_2a2_minus_lam": float(2.0 * c_free[0] - lam), "free_fit_c4": float(c_free[1])}
        _check(abs(nrm - 1.0) < 1e-10 and lor < 1e-8 and tr_shift < 1e-10, f"Mode {45 + k} normalization/gauge: {nrm}, {lor}, {tr_shift}")
        _check(math.isfinite(c4) and c4 > 0.0, f"Mode {45 + k} (0-based) has non-positive quartic coefficient c4={c4}")
        eq, vir, qmax = thermal_equipartition(lam, c4, beta)
        _check(abs(vir - 1.0) < 1e-10, f"Virial identity failed for mode {45 + k}: {vir}")
        _check(0.5 - 1e-9 < eq < 1.0 + 1e-9, f"eq out of [0.5, 1] for mode {45 + k}: {eq}")
        row.update({"thermal_eq_2beta_V": eq, "virial_beta_qVprime": vir, "q_max": qmax, "deficit_1_minus_eq": 1.0 - eq,
                    "thermal_model": "independent_even_quartic_approximation"})
        if abs(float(c_odd[1])) > 1e-3:
            c3 = float(c_odd[1])
            eq3, vir3, q3 = thermal_cubic_quartic(lam, c3, c4, beta)
            _check(abs(vir3 - 1.0) < 1e-10, f"Cubic-quartic virial failed for mode {45 + k}: {vir3}")
            row["cubic_quartic_sensitivity"] = {
                "model": "V(q) = lam q^2/2 + c3 q^3 + c4 q^4 on [-q_max, q_max] (two-sided)",
                "positivity_c3sq_lt_2_c4_lam": True, "c3": c3,
                "thermal_eq_2beta_V": eq3, "virial_beta_qVprime": vir3, "q_max": q3,
                "eq_minus_even_quartic_eq": eq3 - eq}
        modes.append(row)
    m45 = modes[0]
    _check(abs(m45["eigenvalue"] - P22_N6_SOFT) < 2e-4, f"lam_46 = {m45['eigenvalue']} vs {P22_N6_SOFT}")
    _check(m45["lorenz_divergence"] < 1e-5 and m45["breathing_abs_Tr_dR2"] < 1e-5,
           f"Mode 45 not transverse/non-breathing: lorenz={m45['lorenz_divergence']}, TrdR2={m45['breathing_abs_Tr_dR2']}")
    _check(m45["dG_raw_frobenius"] > 0.04,
           f"Mode 45 raw Gram/shape variation ||dG_raw||_F too small: {m45['dG_raw_frobenius']}")
    _check(m45["c4"] > 5.0, f"Mode 45 quartic stiffening c4={m45['c4']} <= 5")
    _check(abs(m45["c3_fit"]) < 0.01 * m45["c4"], f"Mode 45 cubic term not negligible: c3={m45['c3_fit']}")
    _check(m45["c4_fit_range_rel_diff"] < 0.1,
           f"Mode 45 c4 fit-range sensitivity too large: {m45['c4_fit_range_abs_t_le_0p05']} vs {m45['c4']}")
    # Direct 1D exact-action thermal integral along the mode-45 line (no polynomial truncation)
    qg = np.linspace(-0.30, 0.30, 241)
    hq_ = float(qg[1] - qg[0])
    dx45 = (C @ Uc[:, 0]) / P.sw
    Vex = np.array([block_energy(x6 + q_ * dx45, P) - E0 for q_ in qg])
    _check(bool(np.all(Vex[np.abs(qg) > 1e-12] > 0.0)), "Exact mode-45 line energy not positive away from q=0")
    wex = np.exp(-beta * (Vex - float(np.min(Vex))))
    Zex = composite_simpson(wex, hq_)
    EVex = composite_simpson(Vex * wex, hq_)
    eq_exact = 2.0 * beta * EVex / Zex
    tail = float(max(wex[0], wex[-1]) / np.max(wex))
    _check(tail < 1e-6, f"Exact-action integration window [-0.3, 0.3] too narrow: edge weight {tail}")
    _check(abs(eq_exact - m45["thermal_eq_2beta_V"]) < 0.05,
           f"Exact-action vs quartic-fit thermal mismatch: {eq_exact} vs {m45['thermal_eq_2beta_V']}")
    m45["exact_action_1d_thermal_check"] = {
        "q_grid": "[-0.30, 0.30], 241 points, composite Simpson", "beta": beta,
        "eq_exact_2beta_V": eq_exact, "eq_even_quartic_fit": m45["thermal_eq_2beta_V"],
        "abs_diff": abs(eq_exact - m45["thermal_eq_2beta_V"]), "edge_weight_ratio": tail,
        "V_exact_at_q_0p30": float(Vex[-1]), "V_exact_at_q_minus_0p30": float(Vex[0])}
    betas_hmc = (100, 200, 400)
    quartic_by_beta = {}
    for b_int in betas_hmc:
        b_val = float(b_int)
        per_mode_eq = []
        per_mode_def = []
        for m in modes:
            eq_b, vir_b, qmax_b = thermal_equipartition(m["eigenvalue"], m["c4"], b_val)
            _check(abs(vir_b - 1.0) < 1e-10, f"Virial identity failed for mode {m['mode_idx_0based']} at beta={b_int}: {vir_b}")
            _check(0.5 - 1e-9 < eq_b < 1.0 + 1e-9, f"eq out of [0.5, 1] for mode {m['mode_idx_0based']} at beta={b_int}: {eq_b}")
            m.setdefault("thermal_by_beta", {})[str(b_int)] = {
                "beta": b_val,
                "thermal_eq_2beta_V": eq_b,
                "virial_beta_qVprime": vir_b,
                "q_max": qmax_b,
                "deficit_1_minus_eq": 1.0 - eq_b,
            }
            per_mode_eq.append(eq_b)
            per_mode_def.append(1.0 - eq_b)
        _check(len(per_mode_def) == 6 and all(math.isfinite(d) and d > 0.0 for d in per_mode_def),
               f"Soft-mode thermal deficits (idx 45..50) at beta={b_int} not all finite and > 0: {per_mode_def}")
        d_sum_b = float(sum(per_mode_def))
        single = 99.0 - per_mode_def[0]
        extra = sum(per_mode_def[1:])
        _check(round(single, 3) == {100: 98.507, 200: 98.510, 400: 98.514}[b_int]
               and abs(single - extra - (99.0 - d_sum_b)) < 1e-12, "Paper XXII soft-mode overlap")
        quartic_by_beta[b_int] = {
            "single_mode_Q_beta": single,
            "additional_deficit_modes_46_to_50": extra,
            "beta": b_val,
            "mode45_thermal_eq_2beta_V": per_mode_eq[0],
            "mode45_deficit": per_mode_def[0],
            "deficit_sum_modes_45_to_50": d_sum_b,
            "predicted_2beta_dE": 99.0 - d_sum_b,
        }
    defs = [m["deficit_1_minus_eq"] for m in modes]
    _check(len(defs) == 6 and all(math.isfinite(d) and d > 0.0 for d in defs), f"Soft-mode thermal deficits (idx 45..50) not all finite and > 0: {defs}")
    # Final Paper XXII Proposition 4.2 / Table 6 (180 trajectories, tau ~ 0.5, Sokal tau_int) N=6 HMC values relative to n_phys = 99:
    hmc_hot_100_val, hmc_hot_100_mcse = 95.88013688161539, 1.4856016078463068
    hmc_cold_100_val, hmc_cold_100_mcse = 94.88467126187103, 1.5630883662893602
    hmc_hot_200_val, hmc_hot_200_mcse = 96.55120826637642, 1.5995590841322491
    hmc_cold_200_val, hmc_cold_200_mcse = 96.89874839235841, 2.445808321154916
    hmc_hot_400_val, hmc_hot_400_mcse = 97.51874667992269, 2.48091637110945
    hmc_cold_400_val, hmc_cold_400_mcse = 98.29172858082273, 1.7762192024152814
    hmc_hot_100_def, hmc_cold_100_def = 99.0 - hmc_hot_100_val, 99.0 - hmc_cold_100_val
    hmc_hot, hmc_cold = 99.0 - hmc_hot_200_val, 99.0 - hmc_cold_200_val
    hmc_hot_400_def, hmc_cold_400_def = 99.0 - hmc_hot_400_val, 99.0 - hmc_cold_400_val
    def_sum_100 = quartic_by_beta[100]["deficit_sum_modes_45_to_50"]
    pred_100 = quartic_by_beta[100]["predicted_2beta_dE"]
    def_sum = quartic_by_beta[200]["deficit_sum_modes_45_to_50"]
    pred_2beta_dE = quartic_by_beta[200]["predicted_2beta_dE"]
    def_sum_400 = quartic_by_beta[400]["deficit_sum_modes_45_to_50"]
    pred_400 = quartic_by_beta[400]["predicted_2beta_dE"]
    _check(abs(def_sum - float(sum(defs))) < 1e-15, f"beta=200 deficit sum mismatch: {def_sum} vs {sum(defs)}")
    _check(abs((pred_100 - hmc_hot_100_val) - (hmc_hot_100_def - def_sum_100)) < 1e-12
           and abs((pred_100 - hmc_cold_100_val) - (hmc_cold_100_def - def_sum_100)) < 1e-12
           and abs((pred_2beta_dE - hmc_hot_200_val) - (hmc_hot - def_sum)) < 1e-12
           and abs((pred_2beta_dE - hmc_cold_200_val) - (hmc_cold - def_sum)) < 1e-12
           and abs((pred_400 - hmc_hot_400_val) - (hmc_hot_400_def - def_sum_400)) < 1e-12
           and abs((pred_400 - hmc_cold_400_val) - (hmc_cold_400_def - def_sum_400)) < 1e-12,
           "HMC residual deficit arithmetic mismatch")
    _check((hmc_cold - def_sum) / hmc_cold_200_mcse < 1.0
           and (hmc_hot - def_sum) / hmc_hot_200_mcse < 1.5
           and (pred_400 - hmc_hot_400_val) / hmc_hot_400_mcse < 0.5
           and (pred_400 - hmc_cold_400_val) / hmc_cold_400_mcse < 0.5,
           "Expected beta=200 and beta=400 HMC agreement within 1.5 sigma (and 0.5 sigma at beta=400) of beta-matched independent even-quartic prediction")
    summary = {
        "hessian_dim": 144,
        "certification_level": "hessian_certified_local_minimum (modulo the rank-45 symmetry orbit)",
        "mode_indexing": "mode_idx_0based k = 45..50 in the ascending Hessian spectrum <-> lambda_{k+1} (1-based, lambda_46..lambda_51)",
        "fd_hessian_presymmetrization_asymmetry_frobenius": H_asym,
        "fd_second_step_check": fd_step,
        "n_zero_abs_lt_1e-5": n_zero, "n_neg": n_neg, "n_pos": n_pos,
        "max_abs_zero_eig": float(np.max(np.abs(evH[:45]))),
        "orbit_rank": rank, "hessian_norm_on_orbit": hq, "zero_subspace_projector_diff": proj,
        "lowest_6_physical_raw": [float(v_) for v_ in evH[45:51]],
        "lowest_6_physical_orbit_projected": [float(v_) for v_ in lc[:6]],
        "projected_vs_raw_max_diff": proj_vs_raw,
        "beta": beta,
        "betas_evaluated": [float(b) for b in betas_hmc],
        "mode45_dG_normalization_exceeding_0p04": "raw G_mn = Tr(h_m h_n) (hard-checked); Tr(h_m h_n)/N recorded only",
        "mode45_deficit": m45["deficit_1_minus_eq"],
        "thermal_model": "independent_even_quartic_approximation (each mode treated as an uncoupled 1D even quartic oscillator at matching beta)",
        "independent_even_quartic_by_beta": {str(b): quartic_by_beta[b] for b in betas_hmc},
        "independent_even_quartic_deficit_sum_beta100": def_sum_100,
        "independent_even_quartic_predicted_2beta_dE_beta100": pred_100,
        "independent_even_quartic_deficit_sum_modes_45_to_50": def_sum,
        "independent_even_quartic_predicted_2beta_dE": pred_2beta_dE,
        "independent_even_quartic_deficit_sum_beta400": def_sum_400,
        "independent_even_quartic_predicted_2beta_dE_beta400": pred_400,
        "n_modes_with_defined_deficit": len(defs),
        "paper22_hmc_n_meas_trajectories": 180,
        "paper22_hmc_beta100_2beta_dE_hot": hmc_hot_100_val,
        "paper22_hmc_beta100_2beta_dE_hot_mcse": hmc_hot_100_mcse,
        "paper22_hmc_beta100_2beta_dE_cold": hmc_cold_100_val,
        "paper22_hmc_beta100_2beta_dE_cold_mcse": hmc_cold_100_mcse,
        "paper22_hmc_beta200_2beta_dE_hot": hmc_hot_200_val,
        "paper22_hmc_beta200_2beta_dE_hot_mcse": hmc_hot_200_mcse,
        "paper22_hmc_beta200_2beta_dE_cold": hmc_cold_200_val,
        "paper22_hmc_beta200_2beta_dE_cold_mcse": hmc_cold_200_mcse,
        "paper22_hmc_beta400_2beta_dE_hot": hmc_hot_400_val,
        "paper22_hmc_beta400_2beta_dE_hot_mcse": hmc_hot_400_mcse,
        "paper22_hmc_beta400_2beta_dE_cold": hmc_cold_400_val,
        "paper22_hmc_beta400_2beta_dE_cold_mcse": hmc_cold_400_mcse,
        "paper22_hmc_beta100_deficit_hot": hmc_hot_100_def,
        "paper22_hmc_beta100_deficit_cold": hmc_cold_100_def,
        "paper22_hmc_beta200_deficit_hot": hmc_hot,
        "paper22_hmc_beta200_deficit_cold": hmc_cold,
        "paper22_hmc_beta400_deficit_hot": hmc_hot_400_def,
        "paper22_hmc_beta400_deficit_cold": hmc_cold_400_def,
        "beta100_unexplained_deficit_hot_after_multiplet": hmc_hot_100_def - def_sum_100,
        "beta100_unexplained_deficit_cold_after_multiplet": hmc_cold_100_def - def_sum_100,
        "unexplained_deficit_hot_after_multiplet": hmc_hot - def_sum,
        "unexplained_deficit_cold_after_multiplet": hmc_cold - def_sum,
        "beta400_unexplained_deficit_hot_after_multiplet": hmc_hot_400_def - def_sum_400,
        "beta400_unexplained_deficit_cold_after_multiplet": hmc_cold_400_def - def_sum_400,
        "unexplained_deficit_hot_sigma": (hmc_hot - def_sum) / hmc_hot_200_mcse,
        "unexplained_deficit_cold_sigma": (hmc_cold - def_sum) / hmc_cold_200_mcse,
        "beta100_hot_shortfall_below_quartic_sigma": (pred_100 - hmc_hot_100_val) / hmc_hot_100_mcse,
        "beta100_cold_shortfall_below_quartic_sigma": (pred_100 - hmc_cold_100_val) / hmc_cold_100_mcse,
        "beta400_hot_shortfall_below_quartic_sigma": (pred_400 - hmc_hot_400_val) / hmc_hot_400_mcse,
        "beta400_cold_shortfall_below_quartic_sigma": (pred_400 - hmc_cold_400_val) / hmc_cold_400_mcse,
        "note": ("Independent 1D even-quartic approximation evaluated at each matching beta in {100, 200, 400} "
                 "across soft modes 45..50 (0-based). Mode 45 is already in Paper XXII Q_beta. Modes 46/47 (0-based) are degenerate, so their per-mode "
                 "anatomy is basis dependent. Mode 49 carries a nonzero cubic term; its two-sided cubic+quartic "
                 "sensitivity at beta=200 is recorded per mode. Against Paper XXII Proposition 4.2 / Table 6 "
                 "(180 measurement trajectories, tau ~ 0.5, Sokal tau_int), the beta-matched independent multiplet "
                 "predictions 98.4352 (beta=100, deficit 0.5648), 98.4727 (beta=200, deficit 0.5273), and "
                 "98.4952 (beta=400, deficit 0.5048) leave beta=100 shortfalls of 1.72 sigma hot (95.88 +/- 1.49; "
                 "residual 2.56 +/- 1.49) and 2.27 sigma cold (94.88 +/- 1.56; residual 3.55 +/- 1.56), agree at "
                 "beta=200 within 1.20 sigma hot (96.55 +/- 1.60; residual 1.92 +/- 1.60) and 0.64 sigma cold "
                 "(96.90 +/- 2.45; residual 1.57 +/- 2.45), and close at beta=400 to 0.39 sigma hot "
                 "(97.52 +/- 2.48; residual 0.98 +/- 2.48) and 0.11 sigma cold (98.29 +/- 1.78; residual "
                 "0.20 +/- 1.78); O(1/beta) coupled multi-mode anharmonicity and 180-trajectory finite-chain "
                 "statistics remain untested hypotheses."),
    }
    print(f"  N=6 Hessian: zero={n_zero} (orbit rank {rank}, ||HQ||<={_ub(hq)}), neg={n_neg}, pos={n_pos}; "
          f"||H-H^T||<={_ub(H_asym)}, FD-step col diff<={_ub(col_diff)}; "
          f"lowest physical={[round(float(v_), 5) for v_ in lc[:6]]}")
    print(f"  Mode idx 45 (0-based; lambda_46): lam={m45['eigenvalue']:.6f}, lorenz<={_ub(m45['lorenz_divergence'])}, "
          f"|TrdR2|<={_ub(m45['breathing_abs_Tr_dR2'])}, ||dG_raw||={m45['dG_raw_frobenius']:.4f}, "
          f"|c3|<={_ub(m45['c3_fit'])}, c4={m45['c4']:.4f} (|t|<=0.05 fit: {m45['c4_fit_range_abs_t_le_0p05']:.4f}), "
          f"eq={m45['thermal_eq_2beta_V']:.4f} vs exact-action {eq_exact:.4f}")
    m49 = modes[4].get("cubic_quartic_sensitivity")
    _check(m49 is not None, f"Mode idx 49 cubic+quartic sensitivity not evaluated (c3={modes[4]['c3_fit']})")
    if m49 is not None:
        print(f"  Mode idx 49 (0-based; lambda_50): c3={m49['c3']:.4f}, two-sided cubic+quartic eq={m49['thermal_eq_2beta_V']:.6f} "
              f"(even-quartic {modes[4]['thermal_eq_2beta_V']:.6f})")
    print(f"  Beta-matched independent even-quartic predictions (idx 45..50): "
          f"beta=100 pred={pred_100:.6f} (def={def_sum_100:.6f}), "
          f"beta=200 pred={pred_2beta_dE:.6f} (def={def_sum:.6f}), "
          f"beta=400 pred={pred_400:.6f} (def={def_sum_400:.6f})")
    return {"summary": summary, "lowest_6_physical_modes": modes}


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        v = float(o)
        _check(math.isfinite(v), f"Non-finite value {v} reached the JSON output")
        return v
    if o is None or isinstance(o, str):
        return o
    return str(o)


def fixed_product_scan():
    """Locate the first negative channel from its first allowed N through N=9."""
    scans = {}
    for product in (1.0, 1.5, 12.0):
        rows = {}
        for N in range(3, 10):
            cf = product / N
            r = s2_rstar(N, cf)
            _check(abs(analytic_h4(N, 1, r, cf)["total"]) < 1e-10, "fixed-product rotation")
            rows[N] = {L: analytic_h4(N, L, r, cf)["total"] for L in range(2, min(N, 5))}
        onset = {L: next(n for n in rows if L in rows[n] and rows[n][L] < 0)
                 for L in (2, 3, 4)}
        _check(onset == {2: 5 if product == 1 else 4, 3: 7, 4: 9}, f"onsets at {product}")
        scans[str(product)] = dict(onset=onset, H4_by_N_L=rows)
    root = spo.brentq(lambda c: analytic_h4(4, 2, s2_rstar(4, c), c)["total"], 0.27, 0.28)
    _check(round(root, 5) == 0.27728, "6j quadrupole crossing")
    return dict(scans=scans, critical_NcF=4 * root)


def main():
    t_start = time.time()
    timings = {}
    results = {"script": "verify_daleckii_krein_s2_tachyon_and_soft_mode.py",
               "parameters": {"alpha": ALPHA, "cF": CF, "d2": D2}}

    print("=== Theorem 4.1 (a)-(c): Clifford spin structure, parity selection rule, kernel decoupling ===")
    t0 = time.time()
    rstar = {N: s2_rstar(N) for N in range(3, 51)}
    results["theorem_4_1_part1_selection_rules"] = part1_clifford_and_selection(rstar)
    timings["theorem_4_1_part1"] = time.time() - t0

    print("=== Theorem 4.1: Exact Wigner-6j Daleckii-Krein formula, L=1 Goldstone, and N=3..50 scan ===")
    t0 = time.time()
    results["theorem_4_1_part2_daleckii_krein"] = part1_dk_formula(rstar)
    results["fixed_NcF"] = fixed_product_scan()
    timings["theorem_4_1_part2"] = time.time() - t0

    print("=== Proposition 4.2 (a): Chirality-block speedup and Kramers-paired crystals N=6,8,10,12 ===")
    t0 = time.time()
    results["proposition_4_2_chirality_block_crosscheck"] = part2_block_crosscheck()
    rows, summ, xs = part2_crystals(rstar)
    results["proposition_4_2_part1_crystals"] = {"rows": rows, "summary": summ}
    timings["proposition_4_2_part1"] = time.time() - t0

    print("=== Proposition 4.2 (b): N=6 soft-mode anatomy (seed 11 Phase III crystal) ===")
    t0 = time.time()
    P6, x6 = xs[6]
    results["proposition_4_2_part2_soft_mode"] = part2_soft_mode(P6, x6)
    timings["proposition_4_2_part2"] = time.time() - t0

    timings["total"] = time.time() - t_start
    _check(SVD_FALLBACKS["gesvd_count"] == 0, f"Unexpected SVD gesvd fallback triggered: {SVD_FALLBACKS}")
    results["svd_driver_fallbacks"] = dict(SVD_FALLBACKS)
    results["overflow_guard_block_objective"] = {
        "threshold_alpha_e2": 200.0,
        "n_triggered_all_evaluations": GUARD["n_triggered"],
        "max_alpha_e2_seen_all_evaluations": GUARD["max_alpha_e2_seen"],
        "note": ("Guard returns E = 1e30 (rejected trial point) as in Paper XXII; triggers, if any, occur only at "
                 "L-BFGS-B line-search trial points. Every final crystal is hard-checked below the threshold."),
    }
    results["n_checks_passed"] = int(_N_CHECKS[0])
    results["all_checks_passed"] = bool(_N_CHECKS[0] > 0)

    th = results["theorem_4_1_part2_daleckii_krein"]
    print("=== SUMMARY ===")
    print(f"  Thm 4.1: Clifford/parity/kernel identities exact; 6j DK vs full DK max err <= "
          f"{_ub(th['max_abs_err_analytic_vs_full_dk'])}; onsets L=2:{th['tachyon_onsets']['L=2']}, "
          f"L=3:{th['tachyon_onsets']['L=3']}, L=4:{th['tachyon_onsets']['L=4']} (each stays < 0 through N=50)")
    print(f"  Prop 4.2: ker=1/4 crystals at N=6 (Hessian-certified), N=8,10,12 (stationary candidates); "
          f"K^2=-1 signs (-,-,-,+) on centered principal axes verified to residual < 1e-10 at all tested N; peak d_s(D_K^2) = "
          + ", ".join(f"{v:.4f}" for v in summ["peak_ds_DK2_by_N"].values())
          + "; peak d_s(Delta_mod) = " + ", ".join(f"{v:.4f}" for v in summ["peak_ds_Delta_mod_by_N"].values()))
    print("  Timings (s): " + ", ".join(f"{k}={v:.1f}" for k, v in timings.items()))

    out_path = pathlib.Path(__file__).resolve().parent / "daleckii_krein_s2_tachyon_and_soft_mode_results.json"
    text = json.dumps(_clean(results), indent=2, sort_keys=True) + "\n"
    with open(out_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    print(f"ALL CHECKS PASSED -> {out_path.name}")


if __name__ == "__main__":
    main()
