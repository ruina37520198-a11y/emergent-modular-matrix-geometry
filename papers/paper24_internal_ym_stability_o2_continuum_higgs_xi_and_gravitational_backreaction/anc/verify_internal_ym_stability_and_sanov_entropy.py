#!/usr/bin/env python3
r"""
Paper XXIV (Part III, Monograph 4) -- Ancillary Script 1:
Quadratic Stability of J_M-Symmetrized Adjoint-Coupled Internal Fluctuations,
Left-Only Chiral Inner-Fluctuation Dichotomy with De-confounded Control Matrix,
and Keyl-Werner Schur-Weyl Large-Deviation Model for Umegaki Relative Entropy.

Conventions (identical to Papers XXII and XXIII):
  - k = 2 modular register, Jordan-Wigner gamma^1..4 = (sx x I, sy x I,
    sz x sx, sz x sy), gamma_5 = sz x sz, Gamma^mu = i gamma^mu gamma_5.
  - H_M = C^4 x M_N(C), row-major vec(X), L(A) = A x I_N, R(B) = I_N x B^T,
    ad_A = L(A) - R(A), D_K[h] = sum_{mu=1}^4 Gamma^mu x ad_{h_mu}.
  - Product space H_tot = H_M x H_F with spectator internal color space
    H_F = C^{d_F} carrying internal gauge algebra A_F = M_k(C) (k = d_F = 2,
    SU(2) generators T^a = sigma_a / 2, Tr(T^a T^b) = delta_{ab}/2,
    Tr(T^a T^b) / d_F = delta_{ab} / 4), background D_0 = D_K[h] x I_2, and
    normalized action
      S_tot[D] = (1 / d_F) [ Tr(D^2 exp(alpha D^2)) / (4 N)
                             - (cF / 4) ln det(D^2 + d2 I) ],
    baseline (alpha, cF, d2) = (1.0, 0.25, 0.005).
  - Componentwise J_M-symmetrization on H_M (with H_F a spectator multiplicity
    space; because J_M is anti-linear on H_M, no anti-linear tensor product
    J_M x I_{H_F} on H_M x_C H_F is formed):
      for V_L(A) = sum_{mu,a} X_{mu,a} x T^a  with X_{mu,a} = Gamma^mu x L(A_mu^a),
      V_ad(A) := sum_{mu,a} (X_{mu,a} + J_M X_{mu,a} J_M^{-1}) x T^a
               = sum_{mu,a} Gamma^mu x ad_{A_mu^a} x T^a.
    Self-checks verify explicitly that: (i) left-only M_k(C) on C^k violates
    Connes' order-zero condition; (ii) under J_tot = J_M x J_F with pseudoreal
    J_F = i sigma_y o C on C^2, D_0 is J_tot-even whereas V_ad is J_tot-odd
    (violating J_tot D = +D J_tot); and (iii) the faithful order-zero bimodule
    H_F = M_k(C) (J_F Y = Y^dag) yields ad_{A x T^a} on M_{k N}(C), which
    reproduces Paper XXIII's coincident-brane No-Go J operator.

Deterministic (NumPy/SciPy only, zero PyTorch, single-threaded BLAS, pure 7-bit
ASCII, LF line endings, zero wall-clock fields in JSON). Every verification
gate uses _check(...) raising RuntimeError and remains active under
`python -O -B -W error`. The exponential in V, V', V'' uses a C^2-consistent
Taylor extension exp_c2 above alpha * x = U_MAX = 200.0 and hard-requires zero
activations across the entire run.

Sections:
  Self-checks:
    Clifford algebra, chirality-block reduction vs full 8N^2 product action,
    modular real structure J_M = (C_reg x P_swap) o C (C_reg = gamma^2 gamma^4)
    verifying J_M D_K[h] J_M^{-1} = +D_K[h] and
      (Gamma^mu x L(A)) + J_M (Gamma^mu x L(A)) J_M^{-1} = Gamma^mu x ad_A,
    internal J_tot / order-zero / bimodule No-Go J obstruction checks,
    SU(2) trace identity Tr(T^a T^b)/d_F = (1/4) delta_{ab}, and fmt_up test.
  Section 1 -- Theorem 2.1(a) & Prop. 2.2(a) (Quadratic Stability of V_ad):
    1A  Constant color shift A_mu^a = I_N decouples identically (ad_{I_N} = 0),
        and V_ad(A)(C^4 x 1_N x C^k) = 0 preserves the minimal Dirac kernel to
        ALL orders in A (dim ker(D_0 + V_ad(A)) >= 4 d_F), contrasted against
        actual matrix evaluations of V_L scalar shifts and 2 x S^2_3
        coincident-brane separation (No-Go J).
    1B  Full SU(2) 3-color block factorization, color off-diagonality, and
        vanishing mixed geometry-gauge Hessian d^2 S_tot / dh dA = 0 on
        D_0 = D_K[S^2_3] x I_2 (dim H_tot = 72, 96 x 96 3-color Hessian):
        H_{(mu,a),(nu,b)} = (Tr(T^a T^b)/d_F) H_K^{(geom)}[h]_{(mu,nu)}
        (k^2 - 1 decoupled copies of pure-geometry fluctuations at quadratic
        order; no field-strength kinetic term yet generated).
    1C  Exact Daleckii-Krein full Hessian spectrum (cross-checked against FD on
        D_0 to < 1e-7) for V_ad on S^2_3 (tangential & 4D), S^2_4 (tangential &
        4D), and 4D Phase III crystals N=5 (0/30/66) and N=6 (0/41/99).
    1D  Quadratic pseudo-Goldstone nature of ker H_ad and non-Abelian local
        SU(k) gauge non-closure on 4D S^2_3 x C^2: sampled numerical evidence
        of positive quartic lifting Delta S_tot / eps^4 > 0 at eps = 0.05 across
        all 33 basis modes and 8-start BFGS minimization over S^{32} <= ker H_ad
        (Schur-minimized over (ker H_ad)^perp, consistent with the single-color
        orbit second-fundamental-form formula II(v,v); uniform all-direction
        analytic lower-bound certificate open), plus exact finite commutator
        leakage ||[ad_A x T^a, ad_Lambda x T^b] - proj_{V_ad}||_F > 0 into
        {ad_A, ad_Lambda} x [T^a, T^b] and the color singlet 1_k.
  Section 2 -- Theorem 2.1(b) & Prop. 2.2(b) (Left-Only V_L Dichotomy & Controls):
    2A  Second-variation kernel decoupling ||P_ker V_L P_ker||_F^2 < 1e-28 for
        traceless A_mu^a in i*su(N) on S^2_3, S^2_4, and Phase III N=5; d2 pole
        scan across d2 in [5e-2, 5e-3, 5e-4, 5e-5] contrasting scalar trace and
        raw Connes 1-form (-c/d2 in 2nd variation) against curved hedgehog
        (+0.857 in 2nd variation), PLUS verification of conditional quadratic
        zero-mode lifting |lam_ker(eps)| ~ |mu_r| eps^2 whenever BOTH
        P_ker V_L P_ker = 0 AND P_ker V_L D_0^+ V_L P_ker != 0 (contrasted with
        single-color pure-gauge V_L modes where V_pg K_0 != 0 yet
        P_ker V_pg D_0^+ V_pg P_ker = 0, and two-color pure-gauge V_L modes
        where non-Abelian [T^1, T^2] != 0 makes P_ker V_pg D_0^+ V_pg P_ker != 0),
        driving d^4 S_tot / d eps^4 |_0 ~ -(6 cF / (d_F d2)) sum_r mu_r^2 < 0.
    2B  3-color V_L block off-diagonality on S^2_3 x C^2 and full de-confounded
        V_L Hessian control matrix across tangential/3-axis (mu=1..3) and full
        4D (mu=1..4) sectors on S^2_3, S^2_4, Phase III N=5 (including principal
        Gram 3-axis subsets), and Phase III N=6: V_L is tachyon-free ONLY in the
        tangential mu=1..3 sector of S^2_{3,4} (h_4=0), and develops O(1)
        anticommutator tachyons in 4D S^2_3 (3/8/21), 4D S^2_4 (8/15/37), 3-axis
        and 4D Phase III N=5 (7/4/61 and 8/24/64), and 3-axis and 4D Phase III
        N=6 (8/5/92 and 9/35/96).
  Section 3 -- Theorem 2.3 & Cor. 2.4 (Keyl-Werner Schur-Weyl Model):
    3A  Exact SU(4) Schur-Weyl / Keyl-Werner probability P_M(lambda), exact
        normalization sum P_M == 1, proved Keyl sandwich bounds, and empirical
        isotropic-scale envelope ((N^2-1)/(2M)) ln(M+N) tested for M <= 50.
    3B  Two-term Stirling-Weyl asymptotic theorem across M in [10, 20, 48, 50,
        100, 200, 500, 1000, 1920, 2000]:
          r_M(lambda_M) - S_rel(lambda_M/M || I_4/4)
            = (kappa(p_M) ln M + c_0(p_M)) / M
              + O(M^{-2} (p_min^{-1} + Delta_min^{-1}))
        under (H1)+(H2), uniform shifted-Vandermonde refinement under (H1),
        Vandermonde degeneracy-strata jump Delta kappa = 12, and c_0-free
        exact-doubling slope verification of kappa.
    3C  Under the explicit M-copy Reservoir Assumption, leading-order asymptotic
        identification lambda_ent = M / beta (testing ln N - S(rho') against
        tracial I_N/N), with like-for-like exact M equiv 0 (mod 4) finite-M
        subleading comparisons at M/beta = 48 (M=48 vs M=1920) and M/beta = 50
        (M=48 vs M=2000, contrasting M=50's split (13,13,12,12) baseline).

Output: internal_ym_stability_and_sanov_entropy_results.json
"""

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import math
import pathlib
import time
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction

import numpy as np
import scipy.linalg as la
import scipy.optimize as spo

SCRIPT_NAME = "verify_internal_ym_stability_and_sanov_entropy.py"
OUT_NAME = "internal_ym_stability_and_sanov_entropy_results.json"

ALPHA = 1.0
CF = 0.25
D2_BASE = 0.005
D_F = 2

I2 = np.eye(2, dtype=complex)
sx = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
sy = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
sz = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
g1 = np.kron(sx, I2)
g2 = np.kron(sy, I2)
g3 = np.kron(sz, sx)
g4 = np.kron(sz, sy)
g5 = np.kron(sz, sz)
GAMMAS = [g1, g2, g3, g4]
AXIALS = [1.0j * g @ g5 for g in GAMMAS]
C_REG = g2 @ g4

# Internal SU(2) generators T^a = sigma_a / 2 on H_F = C^2 (d_F = 2)
T_SU2 = [0.5 * sx, 0.5 * sy, 0.5 * sz]

# gamma_5 = diag(+1, -1, -1, +1): chiral (+) indices {0, 3}, (-) indices {1, 2}
PIDX = (0, 3)
MIDX = (1, 2)
GPM = [A[np.ix_(PIDX, MIDX)] for A in AXIALS]

_N_CHECKS = [0]


def _check(cond, msg):
    _N_CHECKS[0] += 1
    if not bool(cond):
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def fmt_up(x):
    """Exact decimal outward-rounded (ROUND_CEILING to 2 significant digits) scientific bound string:
    guarantees exact mathematical inequality Decimal(s) >= Decimal.from_float(|x|) for every finite float x."""
    v = abs(float(x))
    _check(math.isfinite(v), f"fmt_up requires finite float, got {x}")
    if v == 0.0:
        return "0.0e+00"
    dv = Decimal.from_float(v)
    with localcontext() as ctx:
        ctx.prec = 2
        ctx.rounding = ROUND_CEILING
        d_up = +dv
    e = int(d_up.adjusted())
    mant = d_up.scaleb(-e)
    s = f"{mant:.1f}e{e:+03d}"
    _check(Decimal(s) >= dv, f"fmt_up failed exact decimal outward rounding for {dv}: got {s}")
    return s


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        _check(math.isfinite(v), f"Non-finite float reached JSON output: {v}")
        return v
    if obj is None or isinstance(obj, str):
        return obj
    raise TypeError(f"Unsupported type in JSON serialization _clean: {type(obj)!r}")


# ---------------------------------------------------------------------------
# C^2-consistent overflow-guarded spectral potential V_{d2,N}(x), x = lam^2.
# Above u = alpha * x = U_MAX = 200.0, exp(u) is extended by its C^2 Taylor
# polynomial exp_c2(u) = e^{U_MAX} (1 + du + du^2 / 2) so V, V', V'' remain
# mutually C^2-consistent everywhere. Activations are counted globally and
# hard-checked to equal zero.
# ---------------------------------------------------------------------------
U_MAX = 200.0
_GUARD = {"max_exponent": 0.0, "activations": 0}


def exp_c2(x):
    u = ALPHA * np.asarray(x, dtype=float)
    umax = float(np.max(u)) if u.size else 0.0
    if umax > _GUARD["max_exponent"]:
        _GUARD["max_exponent"] = umax
    act = u > U_MAX
    nact = int(np.count_nonzero(act))
    ec = np.exp(np.minimum(u, U_MAX))
    if nact == 0:
        return ec, ec, ec, act, 0
    _GUARD["activations"] += nact
    du = np.where(act, u - U_MAX, 0.0)
    e0 = np.where(act, ec * (1.0 + du + 0.5 * du * du), ec)
    e1 = np.where(act, ec * (1.0 + du), ec)
    return e0, e1, ec, act, nact


def pot_V(x, N, d2=D2_BASE):
    x_arr = np.asarray(x, dtype=float)
    e0, _, _, _, _ = exp_c2(x_arr)
    return x_arr * e0 / (4.0 * N) - (CF / 4.0) * np.log(x_arr + d2)


def pot_V1(x, N, d2=D2_BASE):
    x_arr = np.asarray(x, dtype=float)
    e0, e1, _, act, nact = exp_c2(x_arr)
    bos = (1.0 + ALPHA * x_arr) * e0
    if nact:
        bos = np.where(act, e0 + ALPHA * x_arr * e1, bos)
    return bos / (4.0 * N) - (CF / 4.0) / (x_arr + d2)


def pot_V2(x, N, d2=D2_BASE):
    x_arr = np.asarray(x, dtype=float)
    e0, e1, e2, act, nact = exp_c2(x_arr)
    bos = (2.0 * ALPHA + ALPHA * ALPHA * x_arr) * e0
    if nact:
        bos = np.where(act, 2.0 * ALPHA * e1 + ALPHA * ALPHA * x_arr * e2, bos)
    return bos / (4.0 * N) + (CF / 4.0) / (x_arr + d2) ** 2


# ---------------------------------------------------------------------------
# Linear-algebra and Paper XXII/XXIII operator primitives
# ---------------------------------------------------------------------------
def fro(A):
    return float(np.linalg.norm(A))


def herm(A):
    return 0.5 * (A + A.conj().T)


def eigh_checked(D, label="D"):
    """Hermitian eigendecomposition via np.linalg.eigh (LAPACKevd) with strict unitarity check."""
    Dh = herm(np.asarray(D, dtype=complex))
    lam, U = np.linalg.eigh(Dh)
    dim = Dh.shape[0]
    orth_err = fro(U.conj().T @ U - np.eye(dim, dtype=complex))
    eig_err = fro(Dh @ U - U * lam[None, :]) / max(1.0, fro(Dh))
    _check(orth_err < 1e-12 and eig_err < 1e-12,
           f"eigh_checked failed on {label}: orth={orth_err:.2e}, eig={eig_err:.2e}")
    return lam, U


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def ad_op(h):
    return left_op(h) - right_op(h)


def anticomm_op(a):
    return left_op(a) + right_op(a)


def p_swap_matrix(N):
    P = np.zeros((N * N, N * N), dtype=complex)
    for i in range(N):
        for j in range(N):
            P[i * N + j, j * N + i] = 1.0
    return P


def su2_gens(N):
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1, -1)
    Jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1)
    return [
        (0.5 * (Jp + Jp.T)).astype(complex),
        (-0.5j * (Jp - Jp.T)).astype(complex),
        np.diag(m).astype(complex),
        np.zeros((N, N), dtype=complex),
    ]


def sun_orthonormal_basis(N):
    """Orthonormal Hermitian basis of i*su(N) with Tr(B_p B_q) = delta_{pq}, Tr(B_p) = 0."""
    mats = []
    s2 = 1.0 / math.sqrt(2.0)
    for k in range(1, N):
        d = np.zeros(N, dtype=complex)
        d[:k] = 1.0
        d[k] = -float(k)
        mats.append(np.diag(d) / math.sqrt(k * (k + 1.0)))
    for i in range(N):
        for j in range(i + 1, N):
            er = np.zeros((N, N), dtype=complex)
            er[i, j] = s2
            er[j, i] = s2
            ei = np.zeros((N, N), dtype=complex)
            ei[i, j] = -1.0j * s2
            ei[j, i] = 1.0j * s2
            mats.extend([er, ei])
    _check(len(mats) == N * N - 1, f"su({N}) basis count {len(mats)} != {N * N - 1}")
    return mats


def build_DK(hs):
    return herm(sum(np.kron(AXIALS[mu], ad_op(hs[mu])) for mu in range(4)))


def build_D0_tot(hs):
    return np.kron(build_DK(hs), np.eye(D_F, dtype=complex))


def s_tot_from_operator(D_tot, N, d2=D2_BASE):
    lam = np.linalg.eigvalsh(herm(D_tot))
    return float(np.sum(pot_V(lam * lam, N, d2))) / float(D_F)


def s_tot_dir_deriv(D_tot, V_tot, N, d2=D2_BASE):
    """Exact first directional derivative d/dt S_tot[D_tot + t V_tot]|_{t=0}."""
    lam, U = eigh_checked(D_tot, "D_tot_dir")
    diag_V = np.einsum("ij,ij->j", U.conj(), V_tot @ U).real
    return float(np.sum(2.0 * lam * pot_V1(lam * lam, N, d2) * diag_V)) / float(D_F)


def s_tot_grad_on_basis(D_tot, V_basis, N, d2=D2_BASE):
    """Exact gradient vector d S_tot / d c_p at D_tot along Hermitian operators V_basis[p]."""
    lam, U = eigh_checked(D_tot, "D_tot_grad")
    fp = 2.0 * lam * pot_V1(lam * lam, N, d2) / float(D_F)
    G_D = (U * fp[None, :]) @ U.conj().T
    return np.array([float(np.einsum("ij,ji->", G_D, V).real) for V in V_basis], dtype=float)


def s2_unit_spectrum(N):
    vals = [0.0]
    mults = [4.0]
    for l_val in range(1, N):
        vals.extend([float(l_val * l_val), float((l_val + 1) * (l_val + 1))])
        mults.extend([2.0 * (2 * l_val + 2), 2.0 * (2 * l_val)])
    return np.array(vals, dtype=float), np.array(mults, dtype=float)


def s2_energy_closed(r, N, d2=D2_BASE):
    vals, mults = s2_unit_spectrum(N)
    return float(np.sum(mults * pot_V(r * r * vals, N, d2)))


def s2_radial_deriv(r, N, d2=D2_BASE):
    vals, mults = s2_unit_spectrum(N)
    return float(np.sum(2.0 * r * mults * vals * pot_V1(r * r * vals, N, d2)))


def solve_s2_rstar(N, d2=D2_BASE):
    """Solve stationary radius r_* of S^2_N via brentq to < 1e-14."""
    vals, mults = s2_unit_spectrum(N)

    def force(r):
        return float(np.sum(mults * vals * pot_V1(r * r * vals, N, d2)))

    lo, hi = 0.05 / N, 6.0 / N
    _check(force(lo) < 0.0 < force(hi), f"S^2_{N} radial bracket failed at d2={d2}")
    r_star = float(spo.brentq(force, lo, hi, xtol=1e-16, rtol=4e-15, maxiter=500))
    dE_dr = s2_radial_deriv(r_star, N, d2)
    _check(abs(dE_dr) < 1e-13, f"S^2_{N} radial stationarity residual too large: {dE_dr}")
    return r_star, dE_dr


# ---------------------------------------------------------------------------
# Paper XXII packed Hermitian coordinates & 2N^2 chirality-block optimizer
# ---------------------------------------------------------------------------
class Packer:
    """Paper XXII packed Hermitian coordinates: N diagonal entries then (Re, Im) of i < j."""

    def __init__(self, N):
        self.N = int(N)
        self.blk = self.N * self.N
        self.iu = np.triu_indices(self.N, 1)
        self.nup = self.N * (self.N - 1) // 2
        w1 = np.concatenate([np.ones(self.N), 2.0 * np.ones(2 * self.nup)])
        self.w = np.tile(w1, 4)
        self.sw = np.sqrt(self.w)
        self.di = np.diag_indices(self.N)

    def unpack(self, x):
        N = self.N
        hs = []
        for mu in range(4):
            seg = x[mu * self.blk:(mu + 1) * self.blk]
            A = np.zeros((N, N), dtype=complex)
            A[self.di] = seg[:N]
            off = seg[N:]
            z = off[0::2] + 1.0j * off[1::2]
            A[self.iu] = z
            A[self.iu[1], self.iu[0]] = np.conj(z)
            hs.append(A)
        return hs

    def pack(self, hs):
        out = []
        for h in hs:
            seg = np.empty(self.blk, dtype=float)
            seg[:self.N] = np.diag(h).real
            z = h[self.iu]
            seg[self.N::2] = z.real
            seg[self.N + 1::2] = z.imag
            out.append(seg)
        return np.concatenate(out)

    def pack_grad(self, Ghs):
        out = []
        for G_h in Ghs:
            seg = np.empty(self.blk, dtype=float)
            seg[:self.N] = np.diag(G_h).real
            z = G_h[self.iu]
            seg[self.N::2] = 2.0 * z.real
            seg[self.N + 1::2] = 2.0 * z.imag
            out.append(seg)
        return np.concatenate(out)


def chiral_block(hs):
    return sum(np.kron(GPM[mu], ad_op(hs[mu])) for mu in range(4))


_SVD_GESVD_FALLBACKS = [0]


def _svd_safe(B):
    try:
        return np.linalg.svd(B)
    except np.linalg.LinAlgError:
        _SVD_GESVD_FALLBACKS[0] += 1
        return la.svd(B, lapack_driver="gesvd")


def contract_grad_DK(G_D, N):
    G4 = G_D.reshape(4, N, N, 4, N, N)
    out = []
    for mu in range(4):
        M_mu = np.einsum("sabtcd,ts->abcd", G4, AXIALS[mu])
        G_h = np.einsum("abcb->ac", M_mu) - np.einsum("abad->bd", M_mu).T
        out.append(herm(G_h))
    return out


def block_eg(x, P, d2=D2_BASE):
    """Exact 2N^2 chirality-block energy & gradient using C^2-consistent exp_c2 guard."""
    N = P.N
    N2 = N * N
    hs = P.unpack(x)
    B = chiral_block(hs)
    U, s, Vh = _svd_safe(B)
    e2 = s * s
    E = 2.0 * float(np.sum(pot_V(e2, N, d2)))
    Vp = pot_V1(e2, N, d2)
    X = (U * (2.0 * s * Vp)[None, :]) @ Vh
    X4 = X.reshape(2, N2, 2, N2)
    G6 = np.zeros((4, N2, 4, N2), dtype=complex)
    for ip, p in enumerate(PIDX):
        for im, m in enumerate(MIDX):
            blk = X4[ip, :, im, :]
            G6[p, :, m, :] = blk
            G6[m, :, p, :] = blk.conj().T
    return E, P.pack_grad(contract_grad_DK(G6.reshape(4 * N2, 4 * N2), N))


def newton_cg_polish(x, P, max_outer=10, max_cg=150, target=1e-12):
    """Gradient-only truncated Newton-CG polish in Frobenius coordinates y = sw * x."""
    sw = P.sw

    def gy(yv):
        E_val, g_val = block_eg(yv / sw, P)
        return E_val, g_val / sw

    y = x * sw
    E, g = gy(y)
    hist = [float(np.max(np.abs(g * sw)))]
    for _ in range(max_outer):
        if hist[-1] < target:
            break
        p = np.zeros_like(y)
        r = -g.copy()
        d = r.copy()
        rr = float(r @ r)
        r0 = math.sqrt(rr)
        eta = max(1e-9, min(1e-2, math.sqrt(r0)))
        for _it in range(max_cg):
            dn = math.sqrt(float(d @ d))
            hfd = 1e-5 / dn
            _, gp = gy(y + hfd * d)
            _, gm = gy(y - hfd * d)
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
        gnorm = float(np.linalg.norm(g))
        accepted = False
        for frac in (1.0, 0.5, 0.25, 0.125):
            Et, gt = gy(y + frac * p)
            if float(np.linalg.norm(gt)) < gnorm and Et <= E + 1e-9:
                y, E, g = y + frac * p, Et, gt
                accepted = True
                break
        hist.append(float(np.max(np.abs(g * sw))))
        if not accepted:
            break
    return y / sw, hist


def solve_phase3_crystal(N, seed):
    """Deterministic Paper XXII seed optimization + Newton-CG polish + L-BFGS-B certificate."""
    P = Packer(N)
    x0 = np.random.default_rng(seed).standard_normal(4 * N * N) * 0.25
    res1 = spo.minimize(
        block_eg,
        x0,
        args=(P,),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 600, "gtol": 1e-10, "ftol": 1e-15, "maxcor": 30, "maxls": 40},
    )
    xp, hist = newton_cg_polish(res1.x.copy(), P, target=1e-12)
    res2 = spo.minimize(
        block_eg,
        xp,
        args=(P,),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 60, "gtol": 1e-12, "ftol": 1e-15},
    )
    E_p, g_p = block_eg(xp, P)
    E_2, g_2 = block_eg(res2.x, P)
    if bool(res2.success) and float(np.max(np.abs(g_2))) <= float(np.max(np.abs(g_p))):
        xf, Ef, gf = res2.x.copy(), E_2, g_2
    else:
        xf, Ef, gf = xp.copy(), E_p, g_p
    ginf = float(np.max(np.abs(gf)))
    gfrob = float(np.linalg.norm(gf / P.sw))
    ok = bool(res1.success) and bool(res2.success) and (ginf < 1e-9)
    _check(ok, f"Phase III crystal N={N} seed={seed} failed convergence: res1={res1.success}, res2={res2.success}, |g|_inf={ginf}")

    IN = np.eye(N, dtype=complex)
    hs = [herm(h - (float(np.trace(h).real) / N) * IN) for h in P.unpack(xf)]
    # Centering shifts h_mu by multiples of I_N, leaving ad_{h_mu} invariant
    xf_centered = P.pack(hs)
    Ec, gc = block_eg(xf_centered, P)
    _check(abs(Ec - Ef) < 1e-13 and float(np.max(np.abs(gc))) < 1e-9,
           f"Centered crystal N={N} altered energy/gradient: dE={abs(Ec - Ef)}, |g|={np.max(np.abs(gc))}")

    Ks = [ad_op(h) for h in hs]
    ev_del = np.linalg.eigvalsh(herm(sum(K @ K for K in Ks)))
    ker_del = int(np.sum(ev_del < 1e-6))
    sv = np.sort(np.linalg.svd(chiral_block(hs), compute_uv=False))
    ker_dk = 2 * int(np.sum(sv < 1e-4))
    Gmat = np.array([[float(np.trace(hs[a] @ hs[b]).real) for b in range(4)] for a in range(4)])
    gram_eigs = np.sort(np.linalg.eigvalsh(0.5 * (Gmat + Gmat.T)))[::-1]
    _check(ker_del == 1 and ker_dk == 4 and gram_eigs[-1] / gram_eigs[0] > 0.1,
           f"Phase III N={N} not on irreducible 4-axis ker=1/4 branch: ker={ker_del}/{ker_dk}, gram={gram_eigs}")

    meta = {
        "N": N,
        "seed": seed,
        "lbfgs_stage1_success": bool(res1.success),
        "lbfgs_stage1_nit": int(res1.nit),
        "lbfgs_stage2_success": bool(res2.success),
        "polish_grad_inf_history": hist,
        "E": float(Ec),
        "grad_inf_norm": float(np.max(np.abs(gc))),
        "grad_frob_norm": gfrob,
        "ker_Delta_mod": ker_del,
        "ker_DK": ker_dk,
        "gap_DK": float(sv[2]),
        "gram4_eigs": [float(v) for v in gram_eigs],
        "gram4_ratio_lam4_over_lam1": float(gram_eigs[3] / gram_eigs[0]),
    }
    return P, xf_centered, hs, meta


# ---------------------------------------------------------------------------
# Exact Daleckii-Krein Hessian and numerical finite-difference cross-checks
# ---------------------------------------------------------------------------
def dk_divided_difference(lam, N, d2=D2_BASE, dtol=1e-8):
    """Exact Daleckii-Krein kernel K_{ij} = (f'(lam_i) - f'(lam_j))/(lam_i - lam_j)
    for f(lam) = V_{d2,N}(lam^2), with smooth C^2 limit f''(lam) on |lam_i - lam_j| < dtol."""
    l2 = lam * lam
    fp = 2.0 * lam * pot_V1(l2, N, d2)
    dl = lam[:, None] - lam[None, :]
    close = np.abs(dl) < dtol
    lm = 0.5 * (lam[:, None] + lam[None, :])
    m2 = np.where(close, lm * lm, 1.0)
    fpp = 2.0 * pot_V1(m2, N, d2) + 4.0 * m2 * pot_V2(m2, N, d2)
    safe_dl = np.where(close, 1.0, dl)
    return np.where(close, fpp, (fp[:, None] - fp[None, :]) / safe_dl)


def dk_hessian_from_eigh(lam, U, V_list, N, d2=D2_BASE, scale=1.0):
    """Exact Hessian H_{pq} = scale * sum_{i,j} K_{ij} Re(W^p_{ij}^* W^q_{ij}), W^p = U^dag V_p U."""
    K = dk_divided_difference(lam, N, d2)
    Ws = np.array([U.conj().T @ V @ U for V in V_list])
    KW = K[None, :, :] * Ws
    H = scale * np.einsum("pij,qij->pq", Ws.conj(), KW).real
    return 0.5 * (H + H.T)


def dk_single_curvature_split(lam, U, V, N, d2=D2_BASE, scale=1.0, ztol=1e-7):
    """Single-mode Daleckii-Krein second derivative split into zero-zero, zero-nonzero, nonzero-nonzero."""
    K = dk_divided_difference(lam, N, d2)
    W = U.conj().T @ V @ U
    W2 = (W.real * W.real + W.imag * W.imag)
    z = np.abs(lam) < ztol
    n = ~z
    zz = scale * float(np.sum(W2[np.ix_(z, z)] * K[np.ix_(z, z)]))
    zn = scale * 2.0 * float(np.sum(W2[np.ix_(z, n)] * K[np.ix_(z, n)]))
    nn = scale * float(np.sum(W2[np.ix_(n, n)] * K[np.ix_(n, n)]))
    pvp_f2 = float(np.sum(W2[np.ix_(z, z)]))
    return zz + zn + nn, {
        "zero_zero": zz,
        "zero_nonzero": zn,
        "nonzero_nonzero": nn,
        "PVP_ker_F2": pvp_f2,
        "PVP_ker_F": math.sqrt(max(pvp_f2, 0.0)),
        "n_zero_eigs": int(np.sum(z)),
    }


def fd_rich_dir_curvature(D_tot, V_tot, N, d2=D2_BASE, eps=1e-4):
    """Richardson-extrapolated central FD second derivative of S_tot[D_tot + t V_tot] from exact 1st deriv."""
    fp1 = s_tot_dir_deriv(D_tot + eps * V_tot, V_tot, N, d2)
    fm1 = s_tot_dir_deriv(D_tot - eps * V_tot, V_tot, N, d2)
    fp2 = s_tot_dir_deriv(D_tot + 2.0 * eps * V_tot, V_tot, N, d2)
    fm2 = s_tot_dir_deriv(D_tot - 2.0 * eps * V_tot, V_tot, N, d2)
    c1 = (fp1 - fm1) / (2.0 * eps)
    c2 = (fp2 - fm2) / (4.0 * eps)
    return (4.0 * c1 - c2) / 3.0, c1


def scaled_err(a, b):
    return abs(float(a) - float(b)) / max(1.0, abs(float(b)))


def build_mode_operator_tot(vec, basis, axes_or_n, op_fn, Ta):
    """Reconstruct sum_{mu in axes} Gamma^mu x op_fn(A_mu) x Ta on H_M x H_F from basis coefficients."""
    axes_idx = tuple(range(axes_or_n)) if isinstance(axes_or_n, int) else tuple(axes_or_n)
    nb = len(basis)
    N = basis[0].shape[0]
    acc = np.zeros((4 * N * N, 4 * N * N), dtype=complex)
    for k_ax, mu in enumerate(axes_idx):
        A_mu = sum(float(vec[k_ax * nb + p]) * basis[p] for p in range(nb))
        acc = acc + np.kron(AXIALS[mu], op_fn(A_mu))
    return herm(np.kron(acc, Ta))


def crosscheck_hessian_modes_fd(D0_tot, H_dk, basis, axes_or_n, op_fn, N, Ta=None, eps=1e-4):
    """Cross-check Daleckii-Krein Hessian eigenvalues/Rayleigh quotients against direct numerical FD
    on D_0 = D_K x I_2 along lowest physical mode, highest mode, negative/zero modes, and a fixed random vector."""
    if Ta is None:
        Ta = T_SU2[2]
    axes_idx = tuple(range(axes_or_n)) if isinstance(axes_or_n, int) else tuple(axes_or_n)
    n_axes = len(axes_idx)
    ev, Vh = np.linalg.eigh(H_dk)
    pos_idx = np.where(ev > 1e-5)[0]
    neg_idx = np.where(ev < -1e-5)[0]
    zero_idx = np.where(np.abs(ev) <= 1e-5)[0]

    probes = []
    if neg_idx.size > 0:
        probes.append(("most_negative_eigvec", Vh[:, int(neg_idx[0])]))
    if zero_idx.size > 0:
        probes.append(("zero_mode_eigvec_0", Vh[:, int(zero_idx[0])]))
    if pos_idx.size > 0:
        probes.append(("min_positive_eigvec", Vh[:, int(pos_idx[0])]))
        probes.append(("max_positive_eigvec", Vh[:, int(pos_idx[-1])]))
    rng = np.random.default_rng(20262400 + N * 17 + sum((m + 1) * 3 for m in axes_idx))
    vr = rng.standard_normal(H_dk.shape[0])
    vr /= np.linalg.norm(vr)
    probes.append(("unit_random_direction", vr))

    rows = []
    max_err = 0.0
    for name, v in probes:
        dk_val = float(v @ H_dk @ v)
        V_tot = build_mode_operator_tot(v, basis, axes_idx, op_fn, Ta)
        fd_rich, fd_raw = fd_rich_dir_curvature(D0_tot, V_tot, N, D2_BASE, eps=eps)
        err = scaled_err(fd_rich, dk_val)
        max_err = max(max_err, err)
        _check(err < 1e-7, f"Hessian FD cross-check failed on N={N} axes={axes_idx} {name}: DK={dk_val}, FD={fd_rich}, err={err}")
        rows.append({
            "probe": name,
            "dk_curvature": dk_val,
            "fd_richardson": fd_rich,
            "fd_raw_eps": fd_raw,
            "scaled_err": err,
        })
    return {"max_scaled_err": max_err, "fd_eps": eps, "probes": rows}


def build_traceless_symmetry_basis(hs, basis, n_axes, include_rotations):
    """Construct symmetry tangent vectors in the orthonormal su(N) basis:
      - (N^2 - 1) pure-gauge generators delta A_mu = i [h_mu, Lambda_p],
      - SO(4) rotations among included axes (for S^2_N 4D: 3 h_a -> h_4 generators;
        for 4-axis crystals: all 6 (a < b) SO(4) generators).
    """
    N = hs[0].shape[0]
    Z = np.zeros((N, N), dtype=complex)
    cols = []
    for Lam in basis:
        dA = [1.0j * (hs[mu] @ Lam - Lam @ hs[mu]) for mu in range(n_axes)]
        cols.append(np.array([float(np.trace(B @ dA[mu]).real) for mu in range(n_axes) for B in basis]))
    n_gauge_gens = len(cols)
    n_rot_gens = 0
    if include_rotations == "s2_4d":
        _check(n_axes == 4, "s2_4d rotation mode requires n_axes == 4")
        for a in range(3):
            dA = [Z, Z, Z, hs[a]]
            cols.append(np.array([float(np.trace(B @ dA[mu]).real) for mu in range(4) for B in basis]))
            n_rot_gens += 1
    elif include_rotations == "so4_full":
        _check(n_axes == 4, "so4_full rotation mode requires n_axes == 4")
        for a in range(4):
            for b in range(a + 1, 4):
                dA = [Z, Z, Z, Z]
                dA[a] = hs[b]
                dA[b] = -hs[a]
                cols.append(np.array([float(np.trace(B @ dA[mu]).real) for mu in range(4) for B in basis]))
                n_rot_gens += 1
    elif include_rotations != "none":
        raise RuntimeError(f"Unknown include_rotations mode: {include_rotations}")

    Smat = np.column_stack(cols)
    Us, ss, _ = la.svd(Smat, full_matrices=False)
    rank = int(np.sum(ss > 1e-8 * ss[0]))
    Q_sym = Us[:, :rank]
    return Q_sym, rank, ss, {"n_gauge_generators": n_gauge_gens, "n_rotation_generators": n_rot_gens}


# ===========================================================================
# Self-checks: Clifford algebra, modular real structure J_M, SU(2) trace,
# chirality block vs full 8N^2 product operator, and fmt_up outward rounding
# ===========================================================================
def run_self_checks(results):
    print("=== Self-checks: Clifford algebra, real structure J_M, SU(2) trace, chiral block vs 8N^2 ===")
    out = {}

    # 1. Clifford & chirality structure
    I4 = np.eye(4, dtype=complex)
    cliff_err = 0.0
    chiral_diag_err = 0.0
    for mu in range(4):
        chiral_diag_err = max(
            chiral_diag_err,
            fro(GAMMAS[mu][np.ix_(PIDX, PIDX)]),
            fro(GAMMAS[mu][np.ix_(MIDX, MIDX)]),
            fro(AXIALS[mu][np.ix_(PIDX, PIDX)]),
            fro(AXIALS[mu][np.ix_(MIDX, MIDX)]),
            fro(AXIALS[mu] @ g5 + g5 @ AXIALS[mu]),
        )
        for nu in range(4):
            target = 2.0 * I4 if mu == nu else np.zeros((4, 4), dtype=complex)
            cliff_err = max(
                cliff_err,
                fro(GAMMAS[mu] @ GAMMAS[nu] + GAMMAS[nu] @ GAMMAS[mu] - target),
                fro(AXIALS[mu] @ AXIALS[nu] + AXIALS[nu] @ AXIALS[mu] - target),
            )
    _check(cliff_err == 0.0 and chiral_diag_err == 0.0, "Clifford / chirality block check failed")
    out["clifford_anticommutator_err"] = cliff_err
    out["chiral_diagonal_block_err"] = chiral_diag_err

    # 2. SU(2) internal algebra A_F = M_2(C), T^a = sigma_a / 2, Tr(T^a T^b)/d_F = delta_{ab}/4
    tr_mat = np.array([[float(np.trace(T_SU2[a] @ T_SU2[b]).real) / D_F for b in range(3)] for a in range(3)])
    tr_err = fro(tr_mat - 0.25 * np.eye(3))
    su2_comm_err = max(
        fro(T_SU2[0] @ T_SU2[1] - T_SU2[1] @ T_SU2[0] - 1.0j * T_SU2[2]),
        fro(T_SU2[1] @ T_SU2[2] - T_SU2[2] @ T_SU2[1] - 1.0j * T_SU2[0]),
        fro(T_SU2[2] @ T_SU2[0] - T_SU2[0] @ T_SU2[2] - 1.0j * T_SU2[1]),
    )
    tr_single_err = max(abs(complex(np.trace(T))) for T in T_SU2)
    _check(tr_err < 1e-15 and su2_comm_err < 1e-15 and tr_single_err == 0.0, "SU(2) generator check failed")
    out["su2_trace_over_dF_matrix"] = tr_mat
    out["su2_trace_over_dF_err_vs_quarter_I3"] = tr_err
    out["su2_lie_commutator_err"] = su2_comm_err

    # 3. Modular real structure J_M(psi x X) = (C_reg psi^*) x X^dag on H_M (N = 3)
    # Using Paper XXII C_reg = gamma^2 gamma^4: J_M^2 = -I, J_M D_K[h] J_M^{-1} = +D_K[h],
    # and (Gamma^mu x L(A)) + J_M (Gamma^mu x L(A)) J_M^{-1} = Gamma^mu x (L(A) - R(A)) = Gamma^mu x ad_A.
    N_rs = 3
    U_JM = np.kron(C_REG, p_swap_matrix(N_rs))
    jm_sq_plus_I = fro(U_JM @ U_JM.conj() + np.eye(4 * N_rs * N_rs, dtype=complex))
    _check(jm_sq_plus_I == 0.0, f"J_M^2 != -I: {jm_sq_plus_I}")
    # Since J_M(v) = U_JM v^* and U_JM U_JM^* = -I, J_M^{-1}(w) = -U_JM w^*, so J_M O J_M^{-1} = -U_JM O^* U_JM
    rng = np.random.default_rng(20262401)
    P3 = Packer(N_rs)
    hs_r = P3.unpack(rng.standard_normal(4 * N_rs * N_rs) * 0.3)
    DK_r = build_DK(hs_r)
    JM_DK = -(U_JM @ DK_r.conj() @ U_JM)
    dk_real_err = fro(JM_DK - DK_r)
    sym_ad_err = 0.0
    for mu in range(4):
        for B in sun_orthonormal_basis(N_rs):
            OL = np.kron(AXIALS[mu], left_op(B))
            JM_OL = -(U_JM @ OL.conj() @ U_JM)
            sym_ad_err = max(sym_ad_err, fro((OL + JM_OL) - np.kron(AXIALS[mu], ad_op(B))))
    _check(dk_real_err < 1e-14 and sym_ad_err < 1e-14,
           f"Modular real-structure symmetrization check failed: DK={dk_real_err}, ad={sym_ad_err}")
    out["modular_real_structure_JM"] = {
        "C_reg": "gamma^2 @ gamma^4 (Paper XXII convention)",
        "JM_squared_plus_I_err": jm_sq_plus_I,
        "JM_DK_JM_inv_minus_DK_err": dk_real_err,
        "max_L_plus_JM_L_JM_inv_minus_ad_err": sym_ad_err,
    }

    # 3b. Explicit obstructions for product J_tot on spectator C^2 vs faithful bimodule M_2(C) (S1-P1-1):
    #   (i)  Left-only M_2(C) on H_F = C^2 with pseudoreal J_F = i sigma_y o C (J_F^2 = -I_2, J_F T^a J_F^{-1} = -T^a):
    #        - Violates Connes' order-zero condition [pi_F(X), J_F pi_F(Y^dag) J_F^{-1}] != 0;
    #        - Under J_tot = J_M x J_F (J_tot^2 = +I), J_tot D_0 J_tot^{-1} = +D_0 whereas
    #          J_tot V_ad J_tot^{-1} = -V_ad, so D_0 + V_ad does NOT satisfy J_tot D = +D J_tot.
    #   (ii) Faithful bimodule H_F_bimod = M_2(C) with J_F_bimod(Y) = Y^dag:
    #        - Satisfies order-zero [L_F(X), J_F_bimod L_F(Y^dag) J_F_bimod^{-1}] = [L_F(X), R_F(Y)] = 0;
    #        - J_M x J_F_bimod symmetrization of Gamma^mu x L_M(A) x L_F(T^a) yields
    #          Gamma^mu x (L_M(A) x L_F(T^a) - R_M(A) x R_F(T^a)) ~= Gamma^mu x ad_{A x T^a} on M_{2N}(C),
    #          which is nonzero on spatially constant A = I_N / sqrt(N) and reproduces No-Go J.
    U_JF = 1.0j * sy
    jf_sq_plus_I = fro(U_JF @ U_JF.conj() + I2)
    jf_ta_odd_err = max(fro(-(U_JF @ Ta.conj() @ U_JF) + Ta) for Ta in T_SU2)
    # Order-zero test on C^2: [T^1, J_F (T^2)^dag J_F^{-1}] = [T^1, -T^2] = -i T^3 != 0
    jt2_opp = -(U_JF @ T_SU2[1].conj().T.conj() @ U_JF)
    order_zero_c2_comm_frob = fro(T_SU2[0] @ jt2_opp - jt2_opp @ T_SU2[0])
    U_Jtot = np.kron(U_JM, U_JF)
    jtot_sq_minus_I = fro(U_Jtot @ U_Jtot.conj() - np.eye(4 * N_rs * N_rs * D_F, dtype=complex))
    D0_rs = np.kron(DK_r, I2)
    jtot_D0_even_err = fro(U_Jtot @ D0_rs.conj() @ U_Jtot.conj().T - D0_rs)
    B0_rs = sun_orthonormal_basis(N_rs)[0]
    Vad_sample = np.kron(np.kron(AXIALS[0], ad_op(B0_rs)), T_SU2[0])
    jtot_Vad_odd_err = fro(U_Jtot @ Vad_sample.conj() @ U_Jtot.conj().T + Vad_sample)
    jtot_Vad_even_violation = fro(U_Jtot @ Vad_sample.conj() @ U_Jtot.conj().T - Vad_sample)
    _check(
        jf_sq_plus_I == 0.0
        and jf_ta_odd_err == 0.0
        and order_zero_c2_comm_frob > 0.5
        and jtot_sq_minus_I == 0.0
        and jtot_D0_even_err < 1e-14
        and jtot_Vad_odd_err < 1e-14
        and jtot_Vad_even_violation > 1.0,
        "Spectator C^2 order-zero / J_tot parity obstruction check failed",
    )

    P_swap_2 = p_swap_matrix(2)
    bimod_order_zero_err = 0.0
    for Ta in T_SU2:
        for Tb in T_SU2:
            LF_a = left_op(Ta)
            # On M_2(C), J_F_bimod(v) = P_swap_2 v^* (P_swap_2^2 = +I_4), so J_F_bimod O J_F_bimod^{-1} = P_swap_2 O^* P_swap_2
            opp_b = P_swap_2 @ left_op(Tb.conj().T).conj() @ P_swap_2
            bimod_order_zero_err = max(bimod_order_zero_err, fro(LF_a @ opp_b - opp_b @ LF_a))
    U_Jtot_bimod = np.kron(U_JM, P_swap_2)  # (U_JM x P_swap_2)(U_JM^* x P_swap_2) = -I, so J O J^{-1} = -U O^* U
    I3_norm = np.eye(N_rs, dtype=complex) / math.sqrt(float(N_rs))
    OL_bimod_const = np.kron(np.kron(AXIALS[3], left_op(I3_norm)), left_op(T_SU2[2]))
    J_OL_bimod_const = -(U_Jtot_bimod @ OL_bimod_const.conj() @ U_Jtot_bimod)
    Vad_bimod_const = OL_bimod_const + J_OL_bimod_const
    expected_bimod_ad_const = np.kron(
        AXIALS[3],
        np.kron(left_op(I3_norm), left_op(T_SU2[2])) - np.kron(right_op(I3_norm), right_op(T_SU2[2])),
    )
    bimod_ad_err = fro(Vad_bimod_const - expected_bimod_ad_const)
    bimod_const_norm = fro(Vad_bimod_const)
    _check(
        bimod_order_zero_err < 1e-15 and bimod_ad_err < 1e-15 and bimod_const_norm > 1.0,
        f"Faithful bimodule M_2(C) No-Go J reproduction check failed: oz={bimod_order_zero_err}, ad={bimod_ad_err}, norm={bimod_const_norm}",
    )
    out["internal_real_structure_obstructions"] = {
        "spectator_C2_order_zero_commutator_frob": order_zero_c2_comm_frob,
        "spectator_C2_JF_squared_plus_I_err": jf_sq_plus_I,
        "spectator_C2_JF_Ta_odd_err": jf_ta_odd_err,
        "Jtot_D0_even_err": jtot_D0_even_err,
        "Jtot_Vad_is_odd_err": jtot_Vad_odd_err,
        "Jtot_Vad_fails_even_norm": jtot_Vad_even_violation,
        "bimodule_M2_order_zero_commutator_err": bimod_order_zero_err,
        "bimodule_M2_symmetrization_vs_ad_AxT_err": bimod_ad_err,
        "bimodule_M2_constant_mode_ad_INxT3_frob_norm": bimod_const_norm,
    }

    # 4. 2N^2 chirality block vs full 8N^2 S_tot[D_K x I_2] at N = 5
    N_chk = 5
    P5 = Packer(N_chk)
    x5 = rng.standard_normal(4 * N_chk * N_chk) * 0.25
    E_blk, g_blk = block_eg(x5, P5)
    hs5 = P5.unpack(x5)
    D0_5 = build_D0_tot(hs5)
    E_tot = s_tot_from_operator(D0_5, N_chk, D2_BASE)
    e_err = scaled_err(E_blk, E_tot)
    v_dir = rng.standard_normal(x5.size)
    v_dir /= np.linalg.norm(v_dir)
    dhs5 = P5.unpack(v_dir)
    dD0_5 = np.kron(build_DK(dhs5), np.eye(D_F, dtype=complex))
    d1_blk = float(g_blk @ v_dir)
    d1_tot = s_tot_dir_deriv(D0_5, dD0_5, N_chk, D2_BASE)
    d1_fd = (s_tot_from_operator(D0_5 + 1e-6 * dD0_5, N_chk) - s_tot_from_operator(D0_5 - 1e-6 * dD0_5, N_chk)) / 2e-6
    g_err = scaled_err(d1_blk, d1_tot)
    fd_err = scaled_err(d1_fd, d1_tot)
    _check(e_err < 1e-13 and g_err < 1e-13 and fd_err < 1e-7,
           f"2N^2 block vs 8N^2 S_tot mismatch: E={e_err}, g={g_err}, fd={fd_err}")
    out["chiral_block_vs_full_8N2_N5"] = {
        "E_block": E_blk,
        "E_tot_8N2": E_tot,
        "E_scaled_err": e_err,
        "dir_grad_scaled_err": g_err,
        "dir_grad_fd_scaled_err": fd_err,
    }

    # 5. fmt_up exact decimal outward-rounding self-test (incl. binary64 0.1 > Decimal('0.10') and subnormal 5e-324)
    test_vals = [0.0, 5e-324, 1e-16, 1.00001e-12, 1.04e-8, 9.95e-7, 3.14159e-5, 0.1, 0.12345]
    for tv in test_vals:
        s_up = fmt_up(tv)
        _check(Decimal(s_up) >= Decimal.from_float(abs(tv)), f"fmt_up decimal bound failed on {tv}: {s_up}")
    _check(fmt_up(0.1) == "1.1e-01", f"fmt_up(0.1) must round binary64 0.10000000000000000555... up to 1.1e-01, got {fmt_up(0.1)}")
    out["fmt_up_self_test_passed"] = True

    print(f"  Clifford err<={fmt_up(cliff_err)}, Tr(T^a T^b)/d_F err<={fmt_up(tr_err)}, "
          f"real-structure ad err<={fmt_up(sym_ad_err)}, 2N^2 vs 8N^2 E err<={fmt_up(e_err)}")
    results["self_checks"] = out


# ===========================================================================
# SECTION 1: Theorem 2.1(a) & Prop. 2.2(a) -- Quadratic Stability of V_ad
# ===========================================================================
def run_section_1_internal_ym(results):
    print("=== Section 1: Theorem 2.1(a) & Prop. 2.2(a) -- Quadratic stability of J_M-symmetrized internal V_ad ===")
    sec = {}

    # ---------------- 1A: Constant color-shift decoupling & ALL-ORDERS minimal-kernel survival ----------------
    rng_1a = np.random.default_rng(20262411)
    shift_rows = {}
    for N in (3, 4, 5, 6):
        IN = np.eye(N, dtype=complex) / math.sqrt(float(N))
        ad_norm = fro(ad_op(IN))
        vad_max = max(fro(np.kron(np.kron(AXIALS[mu], ad_op(IN)), T_SU2[a])) for mu in range(4) for a in range(3))
        _check(ad_norm == 0.0 and vad_max == 0.0, f"ad(I_N) not identically zero at N={N}: {ad_norm}, {vad_max}")

        # All-orders minimal-kernel survival: V_ad(A)(C^4 x C*1_N x C^{d_F}) = 0 for ANY non-Abelian A_mu^a in Herm(N)
        basis_N = sun_orthonormal_basis(N)
        Vad_rand = np.zeros((4 * N * N * D_F, 4 * N * N * D_F), dtype=complex)
        for mu in range(4):
            for a in range(3):
                coeffs = rng_1a.standard_normal(len(basis_N))
                A_rand = sum(float(coeffs[p]) * basis_N[p] for p in range(len(basis_N)))
                Vad_rand = Vad_rand + np.kron(np.kron(AXIALS[mu], ad_op(A_rand)), T_SU2[a])
        Vad_rand = herm(Vad_rand)
        vecI_N = np.eye(N, dtype=complex).reshape(-1) / math.sqrt(float(N))
        I4 = np.eye(4, dtype=complex)
        IdF = np.eye(D_F, dtype=complex)
        K_exact_N = np.column_stack([
            np.kron(np.kron(I4[:, s], vecI_N), IdF[:, r])
            for s in range(4)
            for r in range(D_F)
        ])
        vad_ker_action_frob = fro(Vad_rand @ K_exact_N)
        _check(vad_ker_action_frob < 1e-14 and fro(Vad_rand) > 1.0,
               f"All-orders V_ad kernel annihilation failed at N={N}: {vad_ker_action_frob}")
        shift_rows[f"N={N}"] = {
            "frob_norm_ad_IN_normalized": ad_norm,
            "max_frob_norm_Vad_IN": vad_max,
            "random_nonabelian_Vad_frob_norm": fro(Vad_rand),
            "all_orders_Vad_on_minimal_kernel_frob_norm": vad_ker_action_frob,
        }

    # Contrast directly across d2 in [5e-2, 5e-3, 5e-4, 5e-5]:
    #   (i)   V_ad(I_3/sqrt(3) x T^3) on S^2_3 x C^2: decoupling ad_{I_3} == 0 => computed DK & FD curvature == 0.0;
    #   (ii)  finite-amplitude structured hedgehog V_ad(A_hedge) on S^2_3 x C^2 (dim ker == 8 == 4 d_F), alongside
    #         a non-Abelian background-cancelling field (A_mu^3 = -4 h_mu, A_4^1 = J_1) with dim ker == 24 > 8,
    #         confirming the universal lower bound dim ker(D_0 + V_ad(A)) >= 4 d_F;
    #   (iii) actual 144x144 matrix evaluation of Paper XXIII's 2 x S^2_3 coincident-brane separation
    #         delta h_4 = (sigma_z / sqrt(6)) x I_3 (unit Frobenius norm in M_6(C)) on S_pure[D_K].
    r3_base, _ = solve_s2_rstar(3, D2_BASE)
    J3 = su2_gens(3)
    hs_s2_3 = [r3_base * J3[0], r3_base * J3[1], r3_base * J3[2], np.zeros((3, 3), dtype=complex)]
    D0_s2_3 = build_D0_tot(hs_s2_3)
    lam3_tot, U3_tot = eigh_checked(D0_s2_3, "D0_S2_3_1A")
    I3_unit = np.eye(3, dtype=complex) / math.sqrt(3.0)
    Vad_I3 = np.kron(np.kron(AXIALS[3], ad_op(I3_unit)), T_SU2[2])

    # Actual 144x144 2 x S^2_3 coincident-brane background in M_6(C) (radially stationary for N = k * N_0 = 6)
    vals_3, mults_3 = s2_unit_spectrum(3)
    r3_coin = float(spo.brentq(
        lambda r: float(np.sum(mults_3 * vals_3 * pot_V1(r * r * vals_3, 6, D2_BASE))),
        0.05 / 3.0, 2.0, xtol=1e-16, rtol=4e-15, maxiter=500,
    ))
    hs_coin_6 = [r3_coin * np.kron(I2, J3[0]), r3_coin * np.kron(I2, J3[1]), r3_coin * np.kron(I2, J3[2]), np.zeros((6, 6), dtype=complex)]
    DK_coin_6 = build_DK(hs_coin_6)
    lam_coin6, U_coin6 = eigh_checked(DK_coin_6, "DK_2xS2_3_coincident")
    dH4_coin = np.kron(sz / math.sqrt(6.0), np.eye(3, dtype=complex))
    _check(abs(fro(dH4_coin) - 1.0) < 1e-15, "Coincident brane separation mode must have unit Frobenius norm")
    V_coin_6 = herm(np.kron(AXIALS[3], ad_op(dH4_coin)))

    # Finite-amplitude structured hedgehog V_ad kernel check on S^2_3 x C^2 (dim ker == 8 == 4 d_F),
    # contrasted with a non-Abelian background-cancelling control (A_mu^3 = -4 h_mu for mu=1..3, A_4^1 = J_1)
    # where the 8 minimal kernel modes survive AND additional modes enter ker(D_0 + 0.5 V_ad) (dim ker == 24 > 8),
    # demonstrating that dim ker(D_0 + V_ad(A)) >= 4 d_F is a universal lower bound rather than an exact equality!
    Vad_hedgehog_3 = herm(sum(
        np.kron(np.kron(AXIALS[a], ad_op(J3[a] / fro(J3[a]))), T_SU2[a]) for a in range(3)
    ))
    ev_hedgehog_3 = np.linalg.eigvalsh(herm(D0_s2_3 + 0.5 * Vad_hedgehog_3))
    n_ker_hedgehog_3 = int(np.sum(np.abs(ev_hedgehog_3) < 1e-12))
    _check(
        n_ker_hedgehog_3 == 4 * D_F,
        f"Expected hedgehog kernel dim 8 == 4*d_F for D_0 + 0.5 V_ad(A_hedge), got {n_ker_hedgehog_3}",
    )
    Vad_jump_ctrl_3 = herm(
        sum(np.kron(np.kron(AXIALS[mu], ad_op(-4.0 * hs_s2_3[mu])), T_SU2[2]) for mu in range(3))
        + np.kron(np.kron(AXIALS[3], ad_op(J3[0])), T_SU2[0])
    )
    vecI3_1a = np.eye(3, dtype=complex).reshape(-1) / math.sqrt(3.0)
    K_ex3_1a = np.column_stack([
        np.kron(np.kron(np.eye(4, dtype=complex)[:, s], vecI3_1a), np.eye(D_F, dtype=complex)[:, r])
        for s in range(4)
        for r in range(D_F)
    ])
    jump_ctrl_min_ker_res = fro(Vad_jump_ctrl_3 @ K_ex3_1a)
    ev_jump_ctrl_3 = np.linalg.eigvalsh(herm(D0_s2_3 + 0.5 * Vad_jump_ctrl_3))
    n_ker_jump_ctrl_3 = int(np.sum(np.abs(ev_jump_ctrl_3) < 1e-12))
    _check(
        jump_ctrl_min_ker_res < 1e-14 and n_ker_jump_ctrl_3 == 24 and n_ker_jump_ctrl_3 > 4 * D_F,
        f"Non-Abelian kernel-jump control failed: res={jump_ctrl_min_ker_res}, dim_ker={n_ker_jump_ctrl_3}",
    )

    d2_scan_nogo = {}
    for d2 in (5e-2, 5e-3, 5e-4, 5e-5):
        E0 = s_tot_from_operator(D0_s2_3, 3, d2)
        Ep = s_tot_from_operator(D0_s2_3 + 0.1 * Vad_I3, 3, d2)
        diff_E = abs(Ep - E0)
        dk_vad_const, _ = dk_single_curvature_split(lam3_tot, U3_tot, Vad_I3, 3, d2, scale=1.0 / float(D_F))
        fd_vad_const, _ = fd_rich_dir_curvature(D0_s2_3, Vad_I3, 3, d2, eps=1e-4)
        _check(diff_E == 0.0 and dk_vad_const == 0.0 and fd_vad_const == 0.0,
               f"Constant color shift nonzero for V_ad at d2={d2}: dE={diff_E}, dk={dk_vad_const}, fd={fd_vad_const}")
        coincident_pole_formula = -4.0 * 2.0 * CF / (3.0 * d2)
        dk_coin_tot, p_coin = dk_single_curvature_split(lam_coin6, U_coin6, V_coin_6, 6, d2, scale=1.0)
        # Cross-check coincident 2xS^2_3 DK curvature against direct energy central FD on 144x144 DK_coin_6
        eps_c = 1e-3 * math.sqrt(d2)
        lam_cp = np.linalg.eigvalsh(herm(DK_coin_6 + eps_c * V_coin_6))
        lam_cm = np.linalg.eigvalsh(herm(DK_coin_6 - eps_c * V_coin_6))
        E_c0 = float(np.sum(pot_V(lam_coin6 * lam_coin6, 6, d2)))
        E_cp = float(np.sum(pot_V(lam_cp * lam_cp, 6, d2)))
        E_cm = float(np.sum(pot_V(lam_cm * lam_cm, 6, d2)))
        fd_coin_tot = (E_cp - 2.0 * E_c0 + E_cm) / (eps_c * eps_c)
        _check(scaled_err(fd_coin_tot, dk_coin_tot) < 1e-5,
               f"Coincident 2xS^2_3 DK vs FD mismatch at d2={d2}: dk={dk_coin_tot}, fd={fd_coin_tot}")
        d2_scan_nogo[f"d2={d2}"] = {
            "internal_AF_Vad_constant_color_shift_delta_S": diff_E,
            "internal_AF_Vad_computed_dk_curvature": dk_vad_const,
            "internal_AF_Vad_computed_fd_curvature": fd_vad_const,
            "contrast_paper23_coincident_2xS2_3_matrix_dk_curvature": dk_coin_tot,
            "contrast_paper23_coincident_2xS2_3_matrix_fd_curvature": fd_coin_tot,
            "contrast_paper23_coincident_2xS2_3_zero_zero_part": p_coin["zero_zero"],
            "contrast_paper23_coincident_2xS2_3_analytic_pole": coincident_pole_formula,
        }
    _check(abs(d2_scan_nogo["d2=0.005"]["contrast_paper23_coincident_2xS2_3_matrix_dk_curvature"] - (-144.956383)) < 1e-4,
           "2xS^2_3 coincident matrix curvature did not reproduce Paper XXIII -144.956383 at d2=0.005")
    _check(
        abs(d2_scan_nogo["d2=0.05"]["contrast_paper23_coincident_2xS2_3_analytic_pole"] - (-40.0 / 3.0)) < 1e-12
        and abs(d2_scan_nogo["d2=5e-05"]["contrast_paper23_coincident_2xS2_3_analytic_pole"] - (-40000.0 / 3.0)) < 1e-8,
        "2xS^2_3 coincident analytic pole range check (-40/3 to -40000/3) failed",
    )
    sec["1A_constant_color_shift_decoupling_and_all_orders_kernel"] = {
        "by_N": shift_rows,
        "universal_minimal_kernel_dim_lower_bound_4_dF": 4 * D_F,
        "finite_amplitude_hedgehog_Vad_kernel_dim_S2_3_eps_0p5": n_ker_hedgehog_3,
        "finite_amplitude_cancelling_control_Vad_kernel_dim_S2_3_eps_0p5": n_ker_jump_ctrl_3,
        "finite_amplitude_cancelling_control_minimal_kernel_residual_frob": jump_ctrl_min_ker_res,
        "d2_scan_on_S2_3_x_C2": d2_scan_nogo,
        "mechanism": (
            "ad_{I_N} = L(I_N) - R(I_N) = 0 identically on H_M, so the No-Go J spatially constant color-shift "
            "channel decouples identically (rather than acquiring positive stiffness), and V_ad(A) annihilates "
            "C^4 x C*1_N x C^{d_F} for ALL A_mu^a in Herm(N), guaranteeing C^4 x C*1_N x C^{d_F} <= ker(D_0 + V_ad(A)) "
            "and the universal lower bound dim ker(D_0 + V_ad(A)) >= 4 d_F to all orders (with dim ker == 8 realized on "
            "the S^2_3 hedgehog field and dim ker == 24 > 8 on the background-cancelling control)."
        ),
    }
    print("  1A constant color shift decouples (ad_{I_N}==0) and V_ad(A) preserves minimal kernel to ALL orders "
          f"(2xS^2_3 matrix contrast at d2=0.005: {d2_scan_nogo['d2=0.005']['contrast_paper23_coincident_2xS2_3_matrix_dk_curvature']:.6f})")

    # ---------------- 1B: Full SU(2) 3-color block factorization & off-diagonality at N = 3 ----------------
    basis3 = sun_orthonormal_basis(3)
    nb3 = len(basis3)  # 8
    n_axes_1b = 4
    dim_1col = n_axes_1b * nb3  # 32
    dim_3col = 3 * dim_1col     # 96

    # Build single-geometry reference Hessian H_K^{(geom)}[h] on H_M (dim = 36)
    DK_3 = build_DK(hs_s2_3)
    lam_M3, U_M3 = eigh_checked(DK_3, "DK_S2_3")
    V_geom_3 = [np.kron(AXIALS[mu], ad_op(B)) for mu in range(n_axes_1b) for B in basis3]
    H_geom_3 = dk_hessian_from_eigh(lam_M3, U_M3, V_geom_3, 3, D2_BASE, scale=1.0)

    # Build full 3-color basis on D_0 = D_K x I_2 (dim H_tot = 72, 96 operators ordered by color a = 0, 1, 2)
    V_3col = [
        np.kron(V_geom_3[idx], T_SU2[a])
        for a in range(3)
        for idx in range(dim_1col)
    ]
    lam_tot3, U_tot3 = eigh_checked(D0_s2_3, "D0_tot_S2_3")
    H_3col_dk = dk_hessian_from_eigh(lam_tot3, U_tot3, V_3col, 3, D2_BASE, scale=1.0 / float(D_F))

    # Direct numerical Richardson central FD Hessian on D_0 = D_K x I_2 (using exact analytic gradient of S_tot on 72x72 D_tot).
    # Optimal Richardson step h_fd = 8e-3 balances O(h_fd^4) ~ 4e-9 truncation on diagonal blocks against
    # eps_mach / h_fd ~ 8e-14 floating-point eigh roundoff on off-diagonal blocks.
    h_fd = 8e-3
    H_3col_fd_raw = np.zeros((dim_3col, dim_3col), dtype=float)
    for j in range(dim_3col):
        gp1 = s_tot_grad_on_basis(D0_s2_3 + h_fd * V_3col[j], V_3col, 3, D2_BASE)
        gm1 = s_tot_grad_on_basis(D0_s2_3 - h_fd * V_3col[j], V_3col, 3, D2_BASE)
        gp2 = s_tot_grad_on_basis(D0_s2_3 + 2.0 * h_fd * V_3col[j], V_3col, 3, D2_BASE)
        gm2 = s_tot_grad_on_basis(D0_s2_3 - 2.0 * h_fd * V_3col[j], V_3col, 3, D2_BASE)
        c1 = (gp1 - gm1) / (2.0 * h_fd)
        c2 = (gp2 - gm2) / (4.0 * h_fd)
        H_3col_fd_raw[:, j] = (4.0 * c1 - c2) / 3.0
    fd_asym = fro(H_3col_fd_raw - H_3col_fd_raw.T) / max(1.0, fro(H_3col_fd_raw))
    H_3col_fd = 0.5 * (H_3col_fd_raw + H_3col_fd_raw.T)

    # Also check pure energy-based 4-point mixed partial FD on sample cross-color pairs (a != b)
    eps_e = 1e-2
    energy_offdiag_max = 0.0
    for (a, idx_a, b, idx_b) in ((0, 0, 1, 0), (0, 5, 2, 5), (1, 11, 2, 27)):
        Va = V_3col[a * dim_1col + idx_a]
        Vb = V_3col[b * dim_1col + idx_b]
        epp = s_tot_from_operator(D0_s2_3 + eps_e * Va + eps_e * Vb, 3, D2_BASE)
        epm = s_tot_from_operator(D0_s2_3 + eps_e * Va - eps_e * Vb, 3, D2_BASE)
        emp = s_tot_from_operator(D0_s2_3 - eps_e * Va + eps_e * Vb, 3, D2_BASE)
        emm = s_tot_from_operator(D0_s2_3 - eps_e * Va - eps_e * Vb, 3, D2_BASE)
        mixed = abs((epp - epm - emp + emm) / (4.0 * eps_e * eps_e))
        energy_offdiag_max = max(energy_offdiag_max, mixed)

    diag_dk_err = 0.0
    diag_fd_err = 0.0
    offdiag_dk_max = 0.0
    offdiag_dk_frob = 0.0
    offdiag_fd_max = 0.0
    offdiag_fd_frob = 0.0
    block_table = {}
    for a in range(3):
        sa = slice(a * dim_1col, (a + 1) * dim_1col)
        for b in range(3):
            sb = slice(b * dim_1col, (b + 1) * dim_1col)
            B_dk = H_3col_dk[sa, sb]
            B_fd = H_3col_fd[sa, sb]
            factor = float(np.trace(T_SU2[a] @ T_SU2[b]).real) / float(D_F)
            B_ref = factor * H_geom_3
            if a == b:
                _check(abs(factor - 0.25) < 1e-15, f"Expected factor 0.25 for color {a}")
                e_dk = fro(B_dk - B_ref) / max(1.0, fro(B_ref))
                e_fd = fro(B_fd - B_ref) / max(1.0, fro(B_ref))
                diag_dk_err = max(diag_dk_err, e_dk)
                diag_fd_err = max(diag_fd_err, e_fd)
            else:
                offdiag_dk_max = max(offdiag_dk_max, float(np.max(np.abs(B_dk))))
                offdiag_dk_frob = max(offdiag_dk_frob, fro(B_dk))
                offdiag_fd_max = max(offdiag_fd_max, float(np.max(np.abs(B_fd))))
                offdiag_fd_frob = max(offdiag_fd_frob, fro(B_fd))
            block_table[f"color_({a+1},{b+1})"] = {
                "trace_factor_Tr_TaTb_over_dF": factor,
                "dk_frob_norm": fro(B_dk),
                "fd_frob_norm": fro(B_fd),
                "max_abs_diff_dk_vs_factor_Hgeom": float(np.max(np.abs(B_dk - B_ref))),
                "max_abs_diff_fd_vs_factor_Hgeom": float(np.max(np.abs(B_fd - B_ref))),
            }

    _check(diag_dk_err < 1e-13 and diag_fd_err < 1e-7,
           f"3-color diagonal factorization mismatch: dk={diag_dk_err}, fd={diag_fd_err}")
    _check(offdiag_dk_frob < 1e-13 and offdiag_fd_frob < 1e-12 and energy_offdiag_max < 1e-9,
           f"3-color off-diagonal residual too large: dk={offdiag_dk_frob}, fd={offdiag_fd_frob}, E_fd={energy_offdiag_max}")

    # Full 96-column step-invariance cross-check at h_fd_alt = 4e-3 across ALL 6 off-diagonal color blocks (a != b)
    h_fd_alt = 4e-3
    H_3col_fd_alt_raw = np.zeros((dim_3col, dim_3col), dtype=float)
    for j_alt in range(dim_3col):
        gp1_alt = s_tot_grad_on_basis(D0_s2_3 + h_fd_alt * V_3col[j_alt], V_3col, 3, D2_BASE)
        gm1_alt = s_tot_grad_on_basis(D0_s2_3 - h_fd_alt * V_3col[j_alt], V_3col, 3, D2_BASE)
        gp2_alt = s_tot_grad_on_basis(D0_s2_3 + 2.0 * h_fd_alt * V_3col[j_alt], V_3col, 3, D2_BASE)
        gm2_alt = s_tot_grad_on_basis(D0_s2_3 - 2.0 * h_fd_alt * V_3col[j_alt], V_3col, 3, D2_BASE)
        H_3col_fd_alt_raw[:, j_alt] = (
            4.0 * (gp1_alt - gm1_alt) / (2.0 * h_fd_alt) - (gp2_alt - gm2_alt) / (4.0 * h_fd_alt)
        ) / 3.0
    H_3col_fd_alt = 0.5 * (H_3col_fd_alt_raw + H_3col_fd_alt_raw.T)
    offdiag_fd_alt_col0_frob = fro(H_3col_fd_alt_raw[dim_1col:, 0])
    offdiag_fd_alt_max_block_frob = max(
        fro(H_3col_fd_alt[a * dim_1col : (a + 1) * dim_1col, b * dim_1col : (b + 1) * dim_1col])
        for a in range(3)
        for b in range(3)
        if a != b
    )
    _check(
        offdiag_fd_alt_col0_frob < 1e-12 and offdiag_fd_alt_max_block_frob < 2e-12,
        f"Alt FD step h={h_fd_alt} full 96x96 color off-diagonal block residual too large: "
        f"block_max={offdiag_fd_alt_max_block_frob}, col0={offdiag_fd_alt_col0_frob}",
    )

    # Mixed geometry-gauge Hessian d^2 S_tot / dh_{mu,p} dA_{nu,q}^a |_{A=0} = 0 identically by Tr_F(T^a) = 0:
    # verify BOTH exact Daleckii-Krein and direct numerical FD across ALL 32 geometry directions (full 32 x 96 matrix)
    V_geom_tot3 = [np.kron(Vg, I2) for Vg in V_geom_3]
    K_tot3 = dk_divided_difference(lam_tot3, 3, D2_BASE)
    Ws_geom = np.array([U_tot3.conj().T @ Vg @ U_tot3 for Vg in V_geom_tot3])
    Ws_3col = np.array([U_tot3.conj().T @ Va @ U_tot3 for Va in V_3col])
    H_mixed_dk = (1.0 / float(D_F)) * np.einsum("pij,qij->pq", Ws_geom.conj(), K_tot3[None, :, :] * Ws_3col).real
    mixed_geom_gauge_dk_frob = fro(H_mixed_dk)
    H_mixed_fd_2pt = np.zeros((dim_1col, dim_3col), dtype=float)
    H_mixed_fd_rich = np.zeros((dim_1col, dim_3col), dtype=float)
    for p_g in range(dim_1col):
        gp_mix = s_tot_grad_on_basis(D0_s2_3 + h_fd * V_geom_tot3[p_g], V_3col, 3, D2_BASE)
        gm_mix = s_tot_grad_on_basis(D0_s2_3 - h_fd * V_geom_tot3[p_g], V_3col, 3, D2_BASE)
        gp2_mix = s_tot_grad_on_basis(D0_s2_3 + 2.0 * h_fd * V_geom_tot3[p_g], V_3col, 3, D2_BASE)
        gm2_mix = s_tot_grad_on_basis(D0_s2_3 - 2.0 * h_fd * V_geom_tot3[p_g], V_3col, 3, D2_BASE)
        c1_mix = (gp_mix - gm_mix) / (2.0 * h_fd)
        c2_mix = (gp2_mix - gm2_mix) / (4.0 * h_fd)
        H_mixed_fd_2pt[p_g, :] = c1_mix
        H_mixed_fd_rich[p_g, :] = (4.0 * c1_mix - c2_mix) / 3.0
    mixed_geom_gauge_fd_col0_frob = fro(H_mixed_fd_2pt[0, :])
    mixed_geom_gauge_fd_2pt_full_frob = fro(H_mixed_fd_2pt)
    mixed_geom_gauge_fd_rich_full_frob = fro(H_mixed_fd_rich)
    mixed_geom_gauge_fd_full_max_abs = float(np.max(np.abs(H_mixed_fd_rich)))
    _check(
        mixed_geom_gauge_dk_frob < 1e-13
        and mixed_geom_gauge_fd_2pt_full_frob < 5e-12
        and mixed_geom_gauge_fd_rich_full_frob < 5e-12,
        f"Mixed 32x96 geometry-gauge Hessian nonzero: dk={mixed_geom_gauge_dk_frob}, "
        f"fd_2pt={mixed_geom_gauge_fd_2pt_full_frob}, fd_rich={mixed_geom_gauge_fd_rich_full_frob}",
    )

    sec["1B_su2_three_color_factorization_N3"] = {
        "N": 3,
        "d_F": D_F,
        "dim_H_tot": int(D0_s2_3.shape[0]),
        "dim_per_color_4d_su3": dim_1col,
        "dim_full_3color_hessian": dim_3col,
        "exact_factor_Tr_TaTa_over_dF": 0.25,
        "quadratic_interpretation": (
            "At quadratic order around A=0 on fixed h, H_ad = (Tr_F(T^a T^b)/d_F) H_K^{(geom)}[h] decomposes into "
            "k^2 - 1 = 3 decoupled copies of pure-geometry traceless fluctuations with zero mixed (h, A) Hessian; "
            "no non-Abelian field-strength kinetic term Tr(F_{mu nu} F^{mu nu}) is yet generated."
        ),
        "fd_step": h_fd,
        "fd_alt_step_crosscheck": h_fd_alt,
        "fd_alt_step_max_offdiag_color_block_frob": offdiag_fd_alt_max_block_frob,
        "fd_alt_step_col0_offdiag_frob": offdiag_fd_alt_col0_frob,
        "fd_presymmetrization_rel_asymmetry": fd_asym,
        "max_diag_rel_err_dk_vs_quarter_Hgeom": diag_dk_err,
        "max_diag_rel_err_fd_vs_quarter_Hgeom": diag_fd_err,
        "max_offdiag_color_abs_entry_dk": offdiag_dk_max,
        "max_offdiag_color_frob_dk": offdiag_dk_frob,
        "max_offdiag_color_abs_entry_fd": offdiag_fd_max,
        "max_offdiag_color_frob_fd": offdiag_fd_frob,
        "sample_4pt_energy_fd_offdiag_max": energy_offdiag_max,
        "mixed_geom_gauge_hessian_dk_frob": mixed_geom_gauge_dk_frob,
        "mixed_geom_gauge_hessian_fd_2pt_full_32x96_frob": mixed_geom_gauge_fd_2pt_full_frob,
        "mixed_geom_gauge_hessian_fd_rich_full_32x96_frob": mixed_geom_gauge_fd_rich_full_frob,
        "mixed_geom_gauge_hessian_fd_rich_full_32x96_max_abs": mixed_geom_gauge_fd_full_max_abs,
        "mixed_geom_gauge_hessian_fd_row0_2pt_frob": mixed_geom_gauge_fd_col0_frob,
        "blocks": block_table,
    }
    print(f"  1B SU(2) 3-color 96x96 Hessian on D_0=D_K[S^2_3]xI_2: factor=0.25 exact (DK err<={fmt_up(diag_dk_err)}, "
          f"FD err<={fmt_up(diag_fd_err)}), color off-diag FD frob<={fmt_up(offdiag_fd_frob)} (< 1e-12)")

    # ---------------- 1C: Exact Daleckii-Krein full Hessian spectra of V_ad ----------------
    # Because H_{(mu,a),(nu,b)} = (1/4) delta_{ab} H_K^{(geom)}[h]_{(mu,nu)}, each unit-color
    # channel T^a (a in {1,2,3}) carries the exact per-color Hessian (1/4) H_K^{(geom),traceless}[h],
    # and the full 3-color SU(2) spectrum is its exact 3-fold copy.
    one_c = {}

    def analyze_vad_background(tag, N, hs, n_axes, rot_mode, exp_counts):
        basis = sun_orthonormal_basis(N)
        DK = build_DK(hs)
        D0_tot = np.kron(DK, np.eye(D_F, dtype=complex))
        lam_M, U_M = eigh_checked(DK, f"DK_{tag}")
        V_geom = [np.kron(AXIALS[mu], ad_op(B)) for mu in range(n_axes) for B in basis]
        H_geom = dk_hessian_from_eigh(lam_M, U_M, V_geom, N, D2_BASE, scale=1.0)
        H_ad = 0.25 * H_geom

        # Direct verification on D_0 = D_K x I_2 for T^3 that DK on H_tot equals 0.25 * H_geom
        lam_T, U_T = eigh_checked(D0_tot, f"D0_tot_{tag}")
        V_tot_list = [np.kron(V, T_SU2[2]) for V in V_geom]
        H_ad_direct = dk_hessian_from_eigh(lam_T, U_T, V_tot_list, N, D2_BASE, scale=1.0 / float(D_F))
        direct_diff = fro(H_ad_direct - H_ad) / max(1.0, fro(H_ad))
        _check(direct_diff < 1e-13, f"Direct H_tot DK vs 0.25*H_geom mismatch on {tag}: {direct_diff}")

        ev, Vh = np.linalg.eigh(H_ad)
        ztol = 1e-6
        n_neg = int(np.sum(ev < -ztol))
        n_zero = int(np.sum(np.abs(ev) <= ztol))
        n_pos = int(np.sum(ev > ztol))
        _check((n_neg, n_zero, n_pos) == exp_counts,
               f"V_ad inertia mismatch on {tag}: got ({n_neg}, {n_zero}, {n_pos}), expected {exp_counts}")

        Q_sym, rank_sym, sv_sym, gen_counts = build_traceless_symmetry_basis(hs, basis, n_axes, rot_mode)
        _check(rank_sym == exp_counts[1], f"Symmetry tangent rank {rank_sym} != {exp_counts[1]} on {tag}")
        hq_frob = fro(H_ad @ Q_sym)
        order = np.argsort(np.abs(ev))
        Q_zero = Vh[:, order[:rank_sym]]
        proj_diff = float(np.linalg.norm(Q_sym @ Q_sym.T - Q_zero @ Q_zero.T, ord=2))
        _check(hq_frob < 1e-7 and proj_diff < 1e-4,
               f"Symmetry tangent mismatch on {tag}: ||H Q_sym||_F={hq_frob}, proj_diff={proj_diff}")

        fd_chk = crosscheck_hessian_modes_fd(D0_tot, H_ad_direct, basis, n_axes, ad_op, N)
        ev_direct = np.linalg.eigvalsh(H_ad_direct)
        ev_direct_pos = ev_direct[ev_direct > ztol]
        ev_pos = ev[ev > ztol]
        ev_geom_pos = np.linalg.eigvalsh(H_geom)
        ev_geom_pos = ev_geom_pos[ev_geom_pos > 4.0 * ztol]
        min_pos = float(ev_direct_pos[0])
        min_pos_geom = float(ev_geom_pos[0])
        _check(abs(min_pos - 0.25 * min_pos_geom) < 1e-13,
               f"Direct 8N^2 min_pos {min_pos} != 0.25 * 4N^2 min_pos_geom {0.25 * min_pos_geom}")

        print(f"  1C V_ad {tag:22s} (dim={len(ev):3d}): neg={n_neg}, zero={n_zero:2d} (sym rank={rank_sym:2d}, "
              f"||HQ||_F<={fmt_up(hq_frob)}), pos={n_pos:2d}, min_pos={min_pos:.9f}, FD err<={fmt_up(fd_chk['max_scaled_err'])}")
        return {
            "N": N,
            "n_axes": n_axes,
            "dim_per_color": int(len(ev)),
            "dim_full_su2_3color": int(3 * len(ev)),
            "zero_tol": ztol,
            "n_neg": n_neg,
            "n_zero": n_zero,
            "n_pos": n_pos,
            "full_su2_3color_inertia": {"n_neg": 3 * n_neg, "n_zero": 3 * n_zero, "n_pos": 3 * n_pos},
            "max_abs_zero_eig": float(np.max(np.abs(ev[order[:rank_sym]]))),
            "min_positive_eig": min_pos,
            "min_positive_eig_geom_HK": min_pos_geom,
            "max_positive_eig": float(ev_pos[-1]),
            "lowest_6_positive_eigs": [float(v) for v in ev_pos[:6]],
            "direct_Htot_vs_quarter_Hgeom_rel_diff": direct_diff,
            "symmetry_tangent": {
                **gen_counts,
                "rank": rank_sym,
                "min_nonzero_sv_ratio": float(sv_sym[rank_sym - 1] / sv_sym[0]),
                "H_Qsym_frobenius_norm": hq_frob,
                "zero_eigenspace_projector_2norm_diff": proj_diff,
            },
            "fd_crosscheck": fd_chk,
        }

    # (1) Stationary S^2_3
    r3, dE3 = solve_s2_rstar(3, D2_BASE)
    P3_pack = Packer(3)
    E3_blk, g3_blk = block_eg(P3_pack.pack(hs_s2_3), P3_pack)
    _check(float(np.max(np.abs(g3_blk))) < 1e-13, f"S^2_3 full gradient not stationary: {np.max(np.abs(g3_blk))}")
    one_c["S2_3_stationarity"] = {
        "r_star": r3,
        "dE_dr": dE3,
        "E_star": E3_blk,
        "packed_grad_inf_norm": float(np.max(np.abs(g3_blk))),
    }
    one_c["S2_3_tangential_mu123"] = analyze_vad_background("S^2_3 tangential", 3, hs_s2_3, 3, "none", (0, 8, 16))
    one_c["S2_3_full4D_mu1234"] = analyze_vad_background("S^2_3 full 4D", 3, hs_s2_3, 4, "s2_4d", (0, 11, 21))

    # (2) Stationary S^2_4
    r4, dE4 = solve_s2_rstar(4, D2_BASE)
    J4 = su2_gens(4)
    hs_s2_4 = [r4 * J4[0], r4 * J4[1], r4 * J4[2], np.zeros((4, 4), dtype=complex)]
    P4_pack = Packer(4)
    E4_blk, g4_blk = block_eg(P4_pack.pack(hs_s2_4), P4_pack)
    _check(float(np.max(np.abs(g4_blk))) < 1e-13, f"S^2_4 full gradient not stationary: {np.max(np.abs(g4_blk))}")
    one_c["S2_4_stationarity"] = {
        "r_star": r4,
        "dE_dr": dE4,
        "E_star": E4_blk,
        "packed_grad_inf_norm": float(np.max(np.abs(g4_blk))),
    }
    one_c["S2_4_tangential_mu123"] = analyze_vad_background("S^2_4 tangential", 4, hs_s2_4, 3, "none", (0, 15, 30))
    one_c["S2_4_full4D_mu1234"] = analyze_vad_background("S^2_4 full 4D", 4, hs_s2_4, 4, "s2_4d", (0, 18, 42))

    # (3) Converged 4D Phase III crystal N = 5 (seed = 1)
    _, _, hs_p3_5, meta5 = solve_phase3_crystal(5, 1)
    r5_s2, _ = solve_s2_rstar(5, D2_BASE)
    E_s2_5 = s2_energy_closed(r5_s2, 5, D2_BASE)
    _check(meta5["E"] < E_s2_5, f"Phase III N=5 energy {meta5['E']} not below S^2_5 {E_s2_5}")
    meta5["E_S2_5"] = E_s2_5
    meta5["E_minus_E_S2_5"] = meta5["E"] - E_s2_5
    one_c["PhaseIII_N5_seed1_crystal"] = meta5
    one_c["PhaseIII_N5_full4D_mu1234"] = analyze_vad_background(
        "PhaseIII N=5 full 4D", 5, hs_p3_5, 4, "so4_full", (0, 30, 66)
    )

    # (4) Converged 4D Phase III crystal N = 6 (seed = 11)
    _, _, hs_p3_6, meta6 = solve_phase3_crystal(6, 11)
    r6_s2, _ = solve_s2_rstar(6, D2_BASE)
    E_s2_6 = s2_energy_closed(r6_s2, 6, D2_BASE)
    _check(meta6["E"] < E_s2_6 and abs(meta6["E"] - 15.363204047328015) < 1e-7,
           f"Phase III N=6 energy mismatch: {meta6['E']}")
    meta6["E_S2_6"] = E_s2_6
    meta6["E_minus_E_S2_6"] = meta6["E"] - E_s2_6
    one_c["PhaseIII_N6_seed11_crystal"] = meta6
    res_n6 = analyze_vad_background("PhaseIII N=6 full 4D", 6, hs_p3_6, 4, "so4_full", (0, 41, 99))
    _check(abs(res_n6["min_positive_eig_geom_HK"] - 0.014718) < 1e-6
           and abs(res_n6["min_positive_eig"] - 0.25 * 0.014718) < 2.5e-7,
           f"Phase III N=6 soft-mode mismatch: {res_n6['min_positive_eig']} vs 0.25*0.014718")
    one_c["PhaseIII_N6_full4D_mu1234"] = res_n6

    sec["1C_vad_hessian_spectra"] = one_c

    # ---------------- 1D: Sampled quartic lifting of ker H_ad & non-Abelian gauge non-closure ----------------
    # On 4D S^2_3 x C^2 (dim = 96), H_3col_dk has dim ker H_ad = 3 * 11 = 33, spanning (k^2 - 1) = 3 copies
    # of the base-geometry orbit tangent space T_h O(h). Because D_0 = D_K[h] x 1_2 freezes the singlet
    # background h x 1_2 while V_ad(A) lies strictly in ad_{i*su(N)} x su(k), per-color orbit tangents in
    # ker H_ad are quadratic pseudo-Goldstone zero modes around A = 0 (NOT continuous symmetries of S_tot):
    #   (a) Sampled numerical evidence at eps = 0.05 (cross-checked at eps = 0.025) shows positive Schur-
    #       minimized quartic lifting Delta S_tot / eps^4 > 0 on named probes, all 33 basis directions, and
    #       8-start BFGS minimization over S^{32} <= ker H_ad, consistent on single-color orbit chords with
    #       the analytic orbit second-fundamental-form formula (1/128) II(v,v)^T H_K^{(geom)} II(v,v) (leaving
    #       an all-direction uniform analytic quartic lower-bound certificate open).
    #   (b) Infinitesimal local non-Abelian SU(k) gauge transformations fail algebraically to close on V_ad,
    #       generating {ad_A, ad_Lambda} x [T^a, T^b] (norm sqrt(11/2)) and singlet ad_{[A,Lambda]} x 1_k
    #       (norm sqrt(3/2)) leakage.
    ev_3c, Vh_3c = np.linalg.eigh(H_3col_dk)
    n_zero_3c = int(np.sum(np.abs(ev_3c) <= 1e-6))
    _check(n_zero_3c == 33 and float(np.max(np.abs(ev_3c[:33]))) < 1e-13 and float(ev_3c[33]) > 0.69,
           f"Unexpected 3-color 4D S^2_3 spectrum split: n_zero={n_zero_3c}, ev33={ev_3c[33]}")
    Q0_3c = Vh_3c[:, :33]
    Qp_3c = Vh_3c[:, 33:]
    evp_3c = ev_3c[33:]
    VT_3col = np.array(V_3col)
    E0_s2_3_tot = s_tot_from_operator(D0_s2_3, 3, D2_BASE)

    Q_sym_1c, rank_1c, _, _ = build_traceless_symmetry_basis(hs_s2_3, basis3, 4, "s2_4d")
    _check(rank_1c == 11, f"Expected rank-11 base-geometry orbit tangent space on 4D S^2_3, got {rank_1c}")
    Q_orbit_3copies = np.zeros((dim_3col, 3 * rank_1c), dtype=float)
    for a_c in range(3):
        Q_orbit_3copies[a_c * dim_1col:(a_c + 1) * dim_1col, a_c * rank_1c:(a_c + 1) * rank_1c] = Q_sym_1c
    orb_3c_proj_diff = float(np.linalg.norm(Q_orbit_3copies @ Q_orbit_3copies.T - Q0_3c @ Q0_3c.T, ord=2))
    _check(orb_3c_proj_diff < 1e-12, f"3-copy orbit tangent projector mismatch on 4D S^2_3: {orb_3c_proj_diff}")

    def schur_quartic_eval(c_vec, eps_q):
        nrm = float(np.linalg.norm(c_vec))
        _check(nrm > 1e-12, "Zero direction passed to schur_quartic_eval")
        chat = c_vec / nrm
        v96 = Q0_3c @ chat
        Vv = np.tensordot(v96, VT_3col, axes=(0, 0))
        dE_raw = s_tot_from_operator(D0_s2_3 + eps_q * Vv, 3, D2_BASE) - E0_s2_3_tot
        d_perp = np.zeros(dim_3col - 33, dtype=float)
        for _ in range(3):
            D_cur = D0_s2_3 + eps_q * Vv + np.tensordot(Qp_3c @ d_perp, VT_3col, axes=(0, 0))
            g_cur = s_tot_grad_on_basis(D_cur, V_3col, 3, D2_BASE)
            d_perp = d_perp - (Qp_3c.T @ g_cur) / evp_3c
        D_opt = D0_s2_3 + eps_q * Vv + np.tensordot(Qp_3c @ d_perp, VT_3col, axes=(0, 0))
        dE_opt = s_tot_from_operator(D_opt, 3, D2_BASE) - E0_s2_3_tot
        g_opt = s_tot_grad_on_basis(D_opt, V_3col, 3, D2_BASE)
        gp_res = float(np.linalg.norm(Qp_3c.T @ g_opt))
        _check(gp_res < 1e-9, f"Transverse Schur Newton polish residual too large at eps={eps_q}: {gp_res}")
        g_c0 = eps_q * (Q0_3c.T @ g_opt)
        g_sphere = (g_c0 - float(chat @ g_c0) * chat) / nrm
        eps4 = eps_q ** 4
        return {
            "raw_dS_over_eps4": dE_raw / eps4,
            "schur_dS_over_eps4": dE_opt / eps4,
            "grad_sphere_over_eps4": g_sphere / eps4,
            "transverse_grad_residual_2norm": gp_res,
            "y_perp_2norm": float(np.linalg.norm(d_perp)) / (eps_q * eps_q),
        }

    def pack_1col_unit(dA_mats):
        vec = np.array([float(np.trace(B @ dA_mats[mu]).real) for mu in range(4) for B in basis3], dtype=float)
        return vec / float(np.linalg.norm(vec))

    Z3_mat = np.zeros((3, 3), dtype=complex)
    v_rot_h1 = pack_1col_unit([Z3_mat, Z3_mat, Z3_mat, hs_s2_3[0]])
    v_rot_h2 = pack_1col_unit([Z3_mat, Z3_mat, Z3_mat, hs_s2_3[1]])
    # Exact second-fundamental-form prediction for single-color SO(4)/SO(3) rotation (h_1 cos t, ..., h_1 sin t):
    # For unit-Frobenius v = (0,0,0, h_1/||h_1||_F), the background orbit acceleration is II(v,v) = (-h_1/||h_1||_F^2, 0,0,0),
    # and on D_0 + V_ad(eps v x T^a) = D_K[h + (eps/2)v] (+) D_K[h - (eps/2)v],
    # lim_{eps->0} min_{y_perp} Delta S_tot / eps^4 = (1/128) II(v,v)^T H_K^{(geom)}[S^2_3] II(v,v).
    h1_frob2 = float(np.trace(hs_s2_3[0] @ hs_s2_3[0]).real)
    ii_rot_vec = np.array(
        [float(np.trace(B @ (-hs_s2_3[0] / h1_frob2)).real) if mu == 0 else 0.0 for mu in range(4) for B in basis3],
        dtype=float,
    )
    analytic_rot_quartic_limit = float(ii_rot_vec @ H_geom_3 @ ii_rot_vec) / 128.0

    eps_q_main = 0.05
    eps_q_half = 0.025
    named_probes_96 = {
        "single_color_su3_gauge_tangent": np.concatenate([Q_sym_1c[:, 0], np.zeros(64)]),
        "two_color_noncommuting_su3_gauge_tangents": np.concatenate([
            Q_sym_1c[:, 0] / math.sqrt(2.0), Q_sym_1c[:, 1] / math.sqrt(2.0), np.zeros(32)
        ]),
        "single_color_so4_rotation_h4": np.concatenate([v_rot_h1, np.zeros(64)]),
        "two_color_independent_so4_rotations_h4": np.concatenate([
            v_rot_h1 / math.sqrt(2.0), v_rot_h2 / math.sqrt(2.0), np.zeros(32)
        ]),
    }
    probe_quartic_rows = {}
    for pname, v96_p in named_probes_96.items():
        c_p = Q0_3c.T @ v96_p
        ker_leak = float(np.linalg.norm(v96_p - Q0_3c @ c_p))
        _check(abs(float(np.linalg.norm(v96_p)) - 1.0) < 1e-14 and ker_leak < 1e-13,
               f"Probe {pname} not unit vector in ker H_ad: leak={ker_leak}")
        q_main = schur_quartic_eval(c_p, eps_q_main)
        q_half = schur_quartic_eval(c_p, eps_q_half)
        quartic_ratio = (q_main["schur_dS_over_eps4"] * (eps_q_main ** 4)) / (q_half["schur_dS_over_eps4"] * (eps_q_half ** 4))
        _check(q_main["schur_dS_over_eps4"] > 0.5 and abs(quartic_ratio - 16.0) < 0.05,
               f"Quartic lifting check failed on {pname}: q4={q_main['schur_dS_over_eps4']}, ratio={quartic_ratio}")
        probe_quartic_rows[pname] = {
            "raw_dS_over_eps4_at_0p05": q_main["raw_dS_over_eps4"],
            "schur_min_dS_over_eps4_at_0p05": q_main["schur_dS_over_eps4"],
            "schur_min_dS_over_eps4_at_0p025": q_half["schur_dS_over_eps4"],
            "doubling_energy_ratio_0p05_over_0p025": quartic_ratio,
            "transverse_grad_residual_2norm": q_main["transverse_grad_residual_2norm"],
            "optimal_y_perp_2norm": q_main["y_perp_2norm"],
        }
    rot_ii_rel_err = abs(
        probe_quartic_rows["single_color_so4_rotation_h4"]["schur_min_dS_over_eps4_at_0p025"] - analytic_rot_quartic_limit
    ) / analytic_rot_quartic_limit
    _check(analytic_rot_quartic_limit > 1.0 and rot_ii_rel_err < 5e-4,
           f"Second-fundamental-form II(v,v) quartic formula mismatch: {rot_ii_rel_err}")

    basis33_schur_vals = []
    for k_z in range(33):
        ek = np.zeros(33, dtype=float)
        ek[k_z] = 1.0
        qk = schur_quartic_eval(ek, eps_q_main)
        basis33_schur_vals.append(qk["schur_dS_over_eps4"])
    _check(min(basis33_schur_vals) > 0.5, f"Basis mode in ker H_ad failed quartic lifting: {min(basis33_schur_vals)}")

    # 8-start sampled BFGS minimization of Schur-minimized Delta S_tot / eps^4 over the unit sphere S^{32} <= ker H_ad
    # (finite-eps sampled numerical evidence; not an all-direction analytic global-minimum proof)
    rng_1d = np.random.default_rng(20262455)
    s32_min_vals = []
    best_c_s32 = None
    best_val_s32 = float("inf")
    for _s_idx in range(8):
        c_init = rng_1d.standard_normal(33)
        c_init /= np.linalg.norm(c_init)
        res_q = spo.minimize(
            lambda cv: (
                lambda d: (d["schur_dS_over_eps4"], d["grad_sphere_over_eps4"])
            )(schur_quartic_eval(cv, eps_q_main)),
            c_init,
            jac=True,
            method="BFGS",
            options={"gtol": 1e-10, "maxiter": 120},
        )
        c_cur = res_q.x / float(np.linalg.norm(res_q.x))
        qf = schur_quartic_eval(c_cur, eps_q_main)
        g_cur = qf["grad_sphere_over_eps4"]
        # Riemannian Barzilai-Borwein polish directly on unit sphere S^{32} (eliminating radial gauge mode)
        step_bb = 0.25
        for _bb in range(25):
            if float(np.linalg.norm(g_cur)) < 1e-8:
                break
            c_next = c_cur - step_bb * g_cur
            c_next /= float(np.linalg.norm(c_next))
            q_next = schur_quartic_eval(c_next, eps_q_main)
            g_next = q_next["grad_sphere_over_eps4"]
            dc = c_next - c_cur
            dg = g_next - g_cur
            denom = float(dc @ dg)
            if denom > 1e-16:
                step_bb = min(2.0, max(1e-3, float(dc @ dc) / denom))
            else:
                step_bb *= 0.5
            c_cur, qf, g_cur = c_next, q_next, g_next
        _check(float(np.linalg.norm(qf["grad_sphere_over_eps4"])) < 1e-5,
               f"S^32 quartic minimizer did not converge: |g_S32|={np.linalg.norm(qf['grad_sphere_over_eps4'])}")
        s32_min_vals.append(qf["schur_dS_over_eps4"])
        if qf["schur_dS_over_eps4"] < best_val_s32:
            best_val_s32 = qf["schur_dS_over_eps4"]
            best_c_s32 = c_cur.copy()
    q_best_half = schur_quartic_eval(best_c_s32, eps_q_half)
    best_s32_ratio = (best_val_s32 * (eps_q_main ** 4)) / (q_best_half["schur_dS_over_eps4"] * (eps_q_half ** 4))
    _check(best_val_s32 > 0.60 and max(s32_min_vals) - min(s32_min_vals) < 1e-3 and abs(best_s32_ratio - 16.0) < 0.05,
           f"Sampled 8-start S^32 BFGS quartic check failed: min={best_val_s32}, spread={max(s32_min_vals)-min(s32_min_vals)}, ratio={best_s32_ratio}")

    # (b) Explicit non-Abelian finite gauge non-closure of V_ad^(1-axis) = span{ad_B x T^a} on M_3(C) x C^2:
    vad_1ax_on = []
    for B_m in basis3:
        adB = ad_op(B_m)
        for Ta_m in T_SU2:
            M_op = np.kron(adB, Ta_m)
            vad_1ax_on.append(M_op / fro(M_op))
    gram_vad_1ax_err = fro(
        np.array([[np.vdot(X_op, Y_op).real for Y_op in vad_1ax_on] for X_op in vad_1ax_on]) - np.eye(len(vad_1ax_on))
    )
    _check(gram_vad_1ax_err < 1e-14, f"V_ad 1-axis orthonormal basis Gram error: {gram_vad_1ax_err}")

    def proj_vad_1ax(Op):
        return sum(complex(np.vdot(B_op, Op)) * B_op for B_op in vad_1ax_on)

    Op_A_T1 = np.kron(ad_op(J3[0]), T_SU2[0])
    Op_L_T2 = np.kron(ad_op(J3[1]), T_SU2[1])
    Op_L_T1 = np.kron(ad_op(J3[1]), T_SU2[0])
    Op_L_mix = np.kron(ad_op(J3[1]), (T_SU2[0] + T_SU2[1]) / math.sqrt(2.0))

    Comm_T1_T2 = Op_A_T1 @ Op_L_T2 - Op_L_T2 @ Op_A_T1
    expected_anticomm_T3 = 0.5 * np.kron(
        ad_op(J3[0]) @ ad_op(J3[1]) + ad_op(J3[1]) @ ad_op(J3[0]),
        T_SU2[0] @ T_SU2[1] - T_SU2[1] @ T_SU2[0],
    )
    anticomm_id_err = fro(Comm_T1_T2 - expected_anticomm_T3)
    proj_T1_T2_norm = fro(proj_vad_1ax(Comm_T1_T2))
    leak_T1_T2_norm = fro(Comm_T1_T2 - proj_vad_1ax(Comm_T1_T2))

    Comm_T1_T1 = Op_A_T1 @ Op_L_T1 - Op_L_T1 @ Op_A_T1
    expected_singlet_I2 = 0.25j * np.kron(ad_op(J3[2]), I2)
    singlet_id_err = fro(Comm_T1_T1 - expected_singlet_I2)
    proj_T1_T1_norm = fro(proj_vad_1ax(Comm_T1_T1))
    leak_T1_T1_norm = fro(Comm_T1_T1 - proj_vad_1ax(Comm_T1_T1))

    Comm_mix = Op_A_T1 @ Op_L_mix - Op_L_mix @ Op_A_T1
    proj_mix_norm = fro(proj_vad_1ax(Comm_mix))
    leak_mix_norm = fro(Comm_mix - proj_vad_1ax(Comm_mix))

    _check(
        anticomm_id_err < 1e-14
        and singlet_id_err < 1e-14
        and proj_T1_T2_norm < 1e-14
        and proj_T1_T1_norm < 1e-14
        and proj_mix_norm < 1e-14
        and abs(leak_T1_T2_norm - math.sqrt(5.5)) < 1e-13
        and abs(leak_T1_T1_norm - math.sqrt(1.5)) < 1e-13
        and abs(leak_mix_norm - math.sqrt(3.5)) < 1e-13,
        f"Non-Abelian finite gauge non-closure check failed: leak12={leak_T1_T2_norm}, leak11={leak_T1_T1_norm}, leak_mix={leak_mix_norm}",
    )

    sec["1D_pseudo_goldstone_quartic_lifting_and_gauge_nonclosure"] = {
        "background": "4D S^2_3 x C^2 (N=3, d_F=2, dim=96, dim ker H_ad = 33 = 3 x 11)",
        "three_copy_base_orbit_projector_2norm_diff": orb_3c_proj_diff,
        "eps_main": eps_q_main,
        "eps_half": eps_q_half,
        "analytic_so4_rotation_II_quartic_limit_0_eps": analytic_rot_quartic_limit,
        "analytic_vs_eps0p025_so4_rotation_rel_err": rot_ii_rel_err,
        "named_direction_probes": probe_quartic_rows,
        "ker_basis_33_modes_min_schur_dS_over_eps4": float(min(basis33_schur_vals)),
        "ker_basis_33_modes_max_schur_dS_over_eps4": float(max(basis33_schur_vals)),
        "sampled_S32_bfgs_multistart_count": 8,
        "sampled_S32_bfgs_min_schur_dS_over_eps4_at_0p05": best_val_s32,
        "sampled_S32_bfgs_min_schur_dS_over_eps4_at_0p025": q_best_half["schur_dS_over_eps4"],
        "sampled_S32_bfgs_min_doubling_ratio_0p05_over_0p025": best_s32_ratio,
        "sampled_S32_bfgs_all_start_minima_at_0p05": [float(v) for v in s32_min_vals],
        "certification_scope": (
            "sampled_finite_eps_numerical_evidence (33 basis directions and 8-start BFGS + Riemannian BB polish "
            "at eps = 0.05, cross-checked at eps = 0.025 and against the analytic single-color II(v,v) limit; "
            "uniform all-direction analytic quartic lower-bound certificate on S^32 remains open)"
        ),
        "nonabelian_gauge_nonclosure_S2_3_x_C2": {
            "vad_1axis_orthonormal_gram_err": gram_vad_1ax_err,
            "comm_adJ1xT1_adJ2xT2_anticommutator_identity_err": anticomm_id_err,
            "comm_adJ1xT1_adJ2xT2_proj_Vad_frob": proj_T1_T2_norm,
            "comm_adJ1xT1_adJ2xT2_leakage_frob": leak_T1_T2_norm,
            "comm_adJ1xT1_adJ2xT1_singlet_identity_err": singlet_id_err,
            "comm_adJ1xT1_adJ2xT1_proj_Vad_frob": proj_T1_T1_norm,
            "comm_adJ1xT1_adJ2xT1_singlet_leakage_frob": leak_T1_T1_norm,
            "comm_mixed_color_proj_Vad_frob": proj_mix_norm,
            "comm_mixed_color_total_leakage_frob": leak_mix_norm,
        },
        "physical_conclusion": (
            "ker H_ad spans (k^2 - 1) copies of the base-geometry orbit tangent space T_h O(h): per-color "
            "spacetime rotations and SU(N) tangents are not symmetries of S_tot (which freezes singlet h x 1_k), "
            "V_ad fails finite non-Abelian local SU(k) gauge closure algebraically (generating {ad_A, ad_Lambda} "
            "x [T^a, T^b] of norm sqrt(11/2) and color-singlet 1_k leakage of norm sqrt(3/2)), and sampled "
            "numerical evaluations on 4D S^2_3 x C^2 at eps = 0.05 show positive quartic lifting across all 33 "
            "basis directions (>= +0.922430) and 8-start BFGS minimization over S^32 (min_sampled Delta S_tot / "
            "eps^4 = +0.626346 > 0, consistent with (1/128) II(v,v)^T H_K^{(geom)} II(v,v) on single-color orbit "
            "chords to <= 4.2e-4 at eps = 0.025), while an all-direction uniform analytic quartic lower-bound "
            "certificate remains open."
        ),
    }
    print(f"  1D ker H_ad sampled quartic lifting on 4D S^2_3 x C^2: 8-start BFGS min_sampled_(S^32, y_perp) dS/eps^4 = "
          f"+{best_val_s32:.6f} > 0 at eps=0.05 (basis min +{min(basis33_schur_vals):.6f}, II formula err<={fmt_up(rot_ii_rel_err)}); "
          f"exact non-Abelian gauge leakage ||[ad_J1 x T^1, ad_J2 x T^2] - proj||_F = {leak_T1_T2_norm:.6f}, singlet = {leak_T1_T1_norm:.6f}")

    results["section_1_theorem_2_1a_internal_ym_stability"] = sec
    return {"hs_s2_3": hs_s2_3, "hs_s2_4": hs_s2_4, "hs_p3_5": hs_p3_5, "hs_p3_6": hs_p3_6}


# ===========================================================================
# SECTION 2: Theorem 2.1(b) -- Left-Only Chiral Inner-Fluctuation Dichotomy
# ===========================================================================
def run_section_2_left_only_dichotomy(results, bg):
    print("=== Section 2: Theorem 2.1(b) -- Left-only chiral inner-fluctuation dichotomy ===")
    sec = {}

    # ---------------- 2A: Exact kernel decoupling P_ker V_L P_ker = 0 (< 1e-28) ----------------
    ker_dec = {}
    for label, N, hs in (("S2_3", 3, bg["hs_s2_3"]), ("S2_4", 4, bg["hs_s2_4"]), ("PhaseIII_N5", 5, bg["hs_p3_5"])):
        D0_tot = build_D0_tot(hs)
        lam, U = eigh_checked(D0_tot, f"D0_{label}_VL")
        kmask = np.abs(lam) < 1e-7
        n_ker = int(np.sum(kmask))
        _check(n_ker == 4 * D_F, f"Expected ker(D_0) = {4 * D_F} on {label}, got {n_ker}")
        Uk = U[:, kmask]

        # Exact analytic kernel basis: e_s x (vec(I_N)/sqrt(N)) x e_r (4 * d_F = 8 orthonormal columns)
        vecI = np.eye(N, dtype=complex).reshape(-1) / math.sqrt(float(N))
        I4 = np.eye(4, dtype=complex)
        IdF = np.eye(D_F, dtype=complex)
        K_exact = np.column_stack([
            np.kron(np.kron(I4[:, s], vecI), IdF[:, r])
            for s in range(4)
            for r in range(D_F)
        ])
        ker_res = fro(D0_tot @ K_exact)
        proj_diff = fro(Uk @ Uk.conj().T - K_exact @ K_exact.conj().T)
        _check(ker_res < 1e-13 and proj_diff < 1e-10,
               f"Kernel projector mismatch on {label}: res={ker_res}, proj={proj_diff}")

        basis = sun_orthonormal_basis(N)
        max_eigh_f2 = 0.0
        max_eigh_f = 0.0
        max_exact_f2 = 0.0
        max_exact_f = 0.0
        n_modes = 0
        for mu in range(4):
            for B in basis:
                for Ta in T_SU2:
                    VL = np.kron(np.kron(AXIALS[mu], left_op(B)), Ta)
                    Me = Uk.conj().T @ (VL @ Uk)
                    Mx = K_exact.conj().T @ (VL @ K_exact)
                    fe = fro(Me)
                    fx = fro(Mx)
                    max_eigh_f = max(max_eigh_f, fe)
                    max_eigh_f2 = max(max_eigh_f2, fe * fe)
                    max_exact_f = max(max_exact_f, fx)
                    max_exact_f2 = max(max_exact_f2, fx * fx)
                    n_modes += 1
        _check(max_eigh_f2 < 1e-28 and max_exact_f2 < 1e-28 and max_exact_f < 1e-15,
               f"P_ker V_L P_ker != 0 on {label}: eigh_F2={max_eigh_f2}, exact_F2={max_exact_f2}")
        ker_dec[label] = {
            "N": N,
            "ker_D0_dim": n_ker,
            "n_traceless_modes_checked": n_modes,
            "exact_kernel_residual_norm": ker_res,
            "eigh_vs_exact_kernel_projector_diff": proj_diff,
            "max_PVP_F2_eigh_kernel": max_eigh_f2,
            "max_PVP_F_eigh_kernel": max_eigh_f,
            "max_PVP_F2_exact_kernel": max_exact_f2,
            "max_PVP_F_exact_kernel": max_exact_f,
        }
        print(f"  2A {label:11s} ({n_modes:3d} traceless modes): max ||P_ker V_L P_ker||_F^2 (eigh)<={fmt_up(max_eigh_f2)}, "
              f"||P_ker V_L P_ker||_F^2 (exact)<={fmt_up(max_exact_f2)}")

    # ---------------- 2A-pole: d2 scan in [5e-2, 5e-3, 5e-4, 5e-5] ----------------
    # Contrast three normalized fluctuations on fixed baseline S^2_3 (and curved hedgehog on S^2_4):
    #   (1) Scalar trace mode: V_scalar = Gamma^1 x L(I_3 / sqrt(3)) x T^3  -> diverges as -cF / (2 N d2) = -cF / (6 d2)
    #   (2) Unprojected raw Connes 1-form in Omega^1_{D_0}(M_3(C) x M_2(C)):
    #         omega_0 = (1/2) (pi(J_1 x T^3)[D_0, pi(-i J_2 x I_2)] + h.c.),
    #       normalized so sum_mu ||A_mu||_F^2 = 1. Even though J_1, J_2 in su(3) are traceless,
    #       non-Abelian multiplication generates L(J_1^2) along Gamma^3 with Tr(J_1^2) = 2 != 0,
    #       producing a nonzero P_ker omega_raw P_ker and a -c_raw / d2 pole!
    #   (3) Curved non-Abelian hedgehog: V_hedge = sum_{a=1}^3 Gamma^a x L(J_a / sqrt(sum_b ||J_b||_F^2)) x T^a
    #       -> traceless, P_ker V_hedge P_ker = 0, converges to strictly positive stiffness +0.857!
    N_p = 3
    hs3 = bg["hs_s2_3"]
    D0_3 = build_D0_tot(hs3)
    lam3, U3 = eigh_checked(D0_3, "D0_S2_3_pole")

    V_scalar = herm(np.kron(np.kron(AXIALS[0], left_op(np.eye(N_p, dtype=complex) / math.sqrt(float(N_p)))), T_SU2[2]))

    J3 = su2_gens(N_p)
    pi_J1_T3 = np.kron(np.kron(np.eye(4, dtype=complex), left_op(J3[0])), T_SU2[2])
    pi_miJ2_I2 = np.kron(np.kron(np.eye(4, dtype=complex), left_op(-1.0j * J3[1])), np.eye(D_F, dtype=complex))
    comm_D0 = D0_3 @ pi_miJ2_I2 - pi_miJ2_I2 @ D0_3
    omega_unnorm = herm(0.5 * (pi_J1_T3 @ comm_D0 + (pi_J1_T3 @ comm_D0).conj().T))
    # Verify algebraic identity: omega_unnorm = r_* [ Gamma^1 x L({J_1,J_3}/2) - Gamma^3 x L(J_1^2) ] x T^3
    r3_val = float(solve_s2_rstar(3, D2_BASE)[0])
    A_raw_1 = 0.5 * (J3[0] @ J3[2] + J3[2] @ J3[0])
    A_raw_3 = -(J3[0] @ J3[0])
    omega_alg = r3_val * (
        np.kron(np.kron(AXIALS[0], left_op(A_raw_1)), T_SU2[2])
        + np.kron(np.kron(AXIALS[2], left_op(A_raw_3)), T_SU2[2])
    )
    raw_alg_err = fro(omega_unnorm - omega_alg)
    _check(raw_alg_err < 1e-14, f"Raw inner fluctuation algebraic reduction mismatch: {raw_alg_err}")
    raw_profile_norm = math.sqrt(float(np.trace(A_raw_1 @ A_raw_1 + A_raw_3 @ A_raw_3).real)) * r3_val
    V_raw = omega_unnorm / raw_profile_norm
    tr_raw_A3 = float(np.trace(r3_val * A_raw_3 / raw_profile_norm).real)

    norm_J3 = math.sqrt(sum(float(np.trace(J3[a] @ J3[a]).real) for a in range(3)))
    V_hedge_3 = herm(sum(np.kron(np.kron(AXIALS[a], left_op(J3[a] / norm_J3)), T_SU2[a]) for a in range(3)))

    # Also prepare curved hedgehog on S^2_4
    hs4 = bg["hs_s2_4"]
    D0_4 = build_D0_tot(hs4)
    lam4, U4 = eigh_checked(D0_4, "D0_S2_4_pole")
    J4 = su2_gens(4)
    norm_J4 = math.sqrt(sum(float(np.trace(J4[a] @ J4[a]).real) for a in range(3)))
    V_hedge_4 = herm(sum(np.kron(np.kron(AXIALS[a], left_op(J4[a] / norm_J4)), T_SU2[a]) for a in range(3)))

    pole_scan = {}
    d2_list = [5e-2, 5e-3, 5e-4, 5e-5]
    for d2 in d2_list:
        eps_fd = 1e-2 * math.sqrt(d2)
        c_sc, p_sc = dk_single_curvature_split(lam3, U3, V_scalar, 3, d2, scale=1.0 / float(D_F))
        fd_sc, _ = fd_rich_dir_curvature(D0_3, V_scalar, 3, d2, eps=eps_fd)
        _check(scaled_err(fd_sc, c_sc) < 1e-6, f"Scalar pole FD mismatch at d2={d2}")

        c_rw, p_rw = dk_single_curvature_split(lam3, U3, V_raw, 3, d2, scale=1.0 / float(D_F))
        fd_rw, _ = fd_rich_dir_curvature(D0_3, V_raw, 3, d2, eps=eps_fd)
        _check(scaled_err(fd_rw, c_rw) < 1e-6, f"Raw 1-form pole FD mismatch at d2={d2}")

        c_h3, p_h3 = dk_single_curvature_split(lam3, U3, V_hedge_3, 3, d2, scale=1.0 / float(D_F))
        fd_h3, _ = fd_rich_dir_curvature(D0_3, V_hedge_3, 3, d2, eps=1e-4)
        _check(scaled_err(fd_h3, c_h3) < 1e-6 and p_h3["PVP_ker_F2"] < 1e-28, f"Hedgehog S^2_3 FD/ker mismatch at d2={d2}")

        c_h4, p_h4 = dk_single_curvature_split(lam4, U4, V_hedge_4, 4, d2, scale=1.0 / float(D_F))
        fd_h4, _ = fd_rich_dir_curvature(D0_4, V_hedge_4, 4, d2, eps=1e-4)
        _check(scaled_err(fd_h4, c_h4) < 1e-6 and p_h4["PVP_ker_F2"] < 1e-28, f"Hedgehog S^2_4 FD/ker mismatch at d2={d2}")

        pole_scan[f"d2={d2}"] = {
            "scalar_IN_over_sqrtN_x_T3_S2_3": {
                "dk_curvature": c_sc,
                "fd_richardson": fd_sc,
                "curvature_times_d2": c_sc * d2,
                "zero_zero_pole_part": p_sc["zero_zero"],
                "PVP_ker_F2": p_sc["PVP_ker_F2"],
            },
            "unprojected_raw_inner_fluctuation_S2_3": {
                "dk_curvature": c_rw,
                "fd_richardson": fd_rw,
                "curvature_times_d2": c_rw * d2,
                "zero_zero_pole_part": p_rw["zero_zero"],
                "PVP_ker_F2": p_rw["PVP_ker_F2"],
            },
            "curved_hedgehog_L_Ja_x_Ta_S2_3": {
                "dk_curvature": c_h3,
                "fd_richardson": fd_h3,
                "PVP_ker_F2": p_h3["PVP_ker_F2"],
            },
            "curved_hedgehog_L_Ja_x_Ta_S2_4": {
                "dk_curvature": c_h4,
                "fd_richardson": fd_h4,
                "PVP_ker_F2": p_h4["PVP_ker_F2"],
            },
        }
        print(f"  2A d2={d2:.0e}: scalar={c_sc:+10.4f} (c*d2={c_sc*d2:+.5f}), raw_1form={c_rw:+10.4f} "
              f"(c*d2={c_rw*d2:+.5f}), hedgehog(S^2_3)={c_h3:+.6f}, hedgehog(S^2_4)={c_h4:+.6f}")

    # Exact d2 -> 0 limit on fixed baseline S^2_3 and S^2_4 (well-defined because P_ker V_hedge P_ker = 0):
    def dk_limit_d2_zero(lam_vec, U_mat, V_op, N_val):
        z = np.abs(lam_vec) < 1e-7
        n = ~z
        Un = U_mat[:, n]
        Uz = U_mat[:, z]
        ln = lam_vec[n]
        ln2 = ln * ln
        Wzz = Uz.conj().T @ (V_op @ Uz)
        _check(fro(Wzz) ** 2 < 1e-28, "d2 -> 0 limit requires P_ker V P_ker = 0")
        Wzn = Uz.conj().T @ (V_op @ Un)
        Wnn = Un.conj().T @ (V_op @ Un)
        kn = 2.0 * float(np.sum((Wzn.real ** 2 + Wzn.imag ** 2) * (2.0 * pot_V1(ln2, N_val, 0.0))[None, :]))
        K_nn = dk_divided_difference(ln, N_val, 0.0)
        nn = float(np.sum((Wnn.real ** 2 + Wnn.imag ** 2) * K_nn))
        return (kn + nn) / float(D_F)

    h3_lim0 = dk_limit_d2_zero(lam3, U3, V_hedge_3, 3)
    h4_lim0 = dk_limit_d2_zero(lam4, U4, V_hedge_4, 4)

    # Also record radially re-equilibrated r_*(d2) scan on S^2_3 for completeness
    pole_scan_reeq = {}
    for d2 in d2_list:
        r3_d2, _ = solve_s2_rstar(3, d2)
        hs3_d2 = [r3_d2 * J3[0], r3_d2 * J3[1], r3_d2 * J3[2], np.zeros((3, 3), dtype=complex)]
        D0_3_d2 = build_D0_tot(hs3_d2)
        l3_d2, U3_d2 = eigh_checked(D0_3_d2, f"D0_S2_3_reeq_{d2}")
        c_sc_r, _ = dk_single_curvature_split(l3_d2, U3_d2, V_scalar, 3, d2, scale=1.0 / float(D_F))
        c_h3_r, _ = dk_single_curvature_split(l3_d2, U3_d2, V_hedge_3, 3, d2, scale=1.0 / float(D_F))
        pole_scan_reeq[f"d2={d2}"] = {
            "r_star_of_d2": r3_d2,
            "scalar_dk_curvature": c_sc_r,
            "curved_hedgehog_S2_3_dk_curvature": c_h3_r,
        }

    # Verify strict -c/d2 pole asymptotics and positive hedgehog limit ~ +0.857
    sc_5e5 = pole_scan["d2=5e-05"]["scalar_IN_over_sqrtN_x_T3_S2_3"]
    rw_5e5 = pole_scan["d2=5e-05"]["unprojected_raw_inner_fluctuation_S2_3"]
    h3_5e5 = pole_scan["d2=5e-05"]["curved_hedgehog_L_Ja_x_Ta_S2_3"]["dk_curvature"]
    h4_5e5 = pole_scan["d2=5e-05"]["curved_hedgehog_L_Ja_x_Ta_S2_4"]["dk_curvature"]
    _check(abs(sc_5e5["PVP_ker_F2"] - 2.0 / float(N_p)) < 1e-12
           and abs(sc_5e5["curvature_times_d2"] + CF / (2.0 * float(N_p))) < 1e-4,
           f"Scalar mode pole coefficient != -cF/(2N): {sc_5e5}")
    expected_raw_pole_coeff = -0.25 * CF * (rw_5e5["PVP_ker_F2"])
    _check(rw_5e5["PVP_ker_F2"] > 0.3 and abs(rw_5e5["curvature_times_d2"] - expected_raw_pole_coeff) < 1e-4,
           f"Raw inner fluctuation pole mismatch: {rw_5e5}")
    _check(abs(h3_5e5 - 0.857) < 1e-3 and abs(h3_lim0 - 0.85709) < 1e-4 and abs(h4_5e5 - 0.8578) < 1e-3,
           f"Curved hedgehog stiffness did not converge to ~+0.857: S^2_3={h3_5e5} (lim {h3_lim0}), S^2_4={h4_5e5}")

    # ---------------- 2A-quartic: Conditional O(eps^4 / d2) zero-mode lifting pole of traceless V_L (S1-P1-2) ----------------
    # Under BOTH hypotheses (1) P_ker V_L P_ker = 0 (traceless A_mu^a, avoiding the +O(1/d2^2) fourth-derivative pole of
    # first-order splitting) AND (2) H_eff^{(2)} := -K_0^dag V_L D_0^+ V_L K_0 != 0 (unlike V_ad, which annihilates
    # ker D_0 identically, and unlike SINGLE-COLOR linearized pure-gauge V_L modes i[D_0, I_4 x L(Lambda) x T^a],
    # which satisfy V_pg K_0 != 0 yet H_eff^{(2)} = 0; whereas multi-color pure-gauge sums can have H_eff^{(2)} != 0
    # via [T^a, T^b] != 0), the kernel eigenvalues lift at O(eps^2) as lam_r(eps) = mu_r eps^2 + O(eps^3),
    # generating a negative fourth-variation pole d^4 S_tot / d eps^4 |_0 = -(6 cF / (d_F d2)) sum_{r=1}^8 mu_r^2 + O(1).
    vecI3 = np.eye(3, dtype=complex).reshape(-1) / math.sqrt(3.0)
    I4_c = np.eye(4, dtype=complex)
    IdF_c = np.eye(D_F, dtype=complex)
    K_ex3 = np.column_stack([
        np.kron(np.kron(I4_c[:, s], vecI3), IdF_c[:, r])
        for s in range(4)
        for r in range(D_F)
    ])
    vl_on_ker_norm = fro(V_hedge_3 @ K_ex3)
    _check(vl_on_ker_norm > 0.5, f"Expected V_hedge_3 to map ker D_0 out of ker D_0, got norm={vl_on_ker_norm}")
    nz_mask3 = np.abs(lam3) >= 1e-7
    U3_nz = U3[:, nz_mask3]
    lam3_nz = lam3[nz_mask3]
    VK3 = U3_nz.conj().T @ (V_hedge_3 @ K_ex3)
    H_eff2_ker = -herm(VK3.conj().T @ (VK3 / lam3_nz[:, None]))
    mu_eff2 = np.sort(np.abs(np.linalg.eigvalsh(H_eff2_ker)))
    _check(float(mu_eff2[0]) > 1e-2, f"Expected all 8 kernel modes of V_hedge_3 to lift at O(eps^2), got {mu_eff2}")
    eps_lift = 1e-4
    ev_lifted = np.sort(np.abs(np.linalg.eigvalsh(herm(D0_3 + eps_lift * V_hedge_3))))[: 4 * D_F]
    lift_rel_err = float(np.max(np.abs(ev_lifted / (eps_lift * eps_lift) - mu_eff2) / mu_eff2))
    _check(lift_rel_err < 1e-4, f"Quadratic zero-mode lifting mismatch on V_hedge_3: {lift_rel_err}")

    # Contrast 1 (single-color pure-gauge exception): V_pg^{(1-col)} = i[D_0, I_4 x L(J_1) x T^3] (normalized)
    # maps ker D_0 out of ker D_0 (||V_pg K_0||_F > 0.4), YET H_eff^{(2)} = -K_0^dag V_pg D_0^+ V_pg K_0 = 0
    # by Tr(J_1 [h_mu, J_1]) = 0!
    dA_pg3 = [1.0j * (hs3[mu] @ J3[0] - J3[0] @ hs3[mu]) for mu in range(3)]
    norm_pg3 = math.sqrt(sum(float(np.trace(A_m @ A_m).real) for A_m in dA_pg3))
    V_pg3 = herm(sum(np.kron(np.kron(AXIALS[mu], left_op(dA_pg3[mu] / norm_pg3)), T_SU2[2]) for mu in range(3)))
    vpg_on_ker_norm = fro(V_pg3 @ K_ex3)
    VK3_pg = U3_nz.conj().T @ (V_pg3 @ K_ex3)
    H_eff2_pg_frob = fro(herm(VK3_pg.conj().T @ (VK3_pg / lam3_nz[:, None])))
    _check(
        vpg_on_ker_norm > 0.4 and H_eff2_pg_frob < 1e-14,
        f"Single-color pure-gauge V_L Schur check failed: ||V_pg K||_F={vpg_on_ker_norm}, ||H_eff2_pg||_F={H_eff2_pg_frob}",
    )

    # Contrast 2 (two-color linearized pure-gauge counterexample): X_2col = I_4 x [L(J_1) x T^1 + L(J_2) x T^2],
    # V_pg^{(2-col)} = i[D_0, X_2col] has P_ker V P_ker = 0, YET because [T^1, T^2] = i T^3 != 0 (unlike full
    # nonlinear gauge conjugation exp(i eps X) D_0 exp(-i eps X)), its truncated linear operator has H_eff^{(2)} != 0!
    X_2col = np.kron(np.eye(4, dtype=complex), np.kron(left_op(J3[0]), T_SU2[0]) + np.kron(left_op(J3[1]), T_SU2[1]))
    V_pg_2col = herm(1.0j * (D0_3 @ X_2col - X_2col @ D0_3))
    pvp_pg_2col_frob = fro(K_ex3.conj().T @ (V_pg_2col @ K_ex3))
    VK3_pg_2col = U3_nz.conj().T @ (V_pg_2col @ K_ex3)
    H_eff2_pg_2col = -herm(VK3_pg_2col.conj().T @ (VK3_pg_2col / lam3_nz[:, None]))
    H_eff2_pg_2col_frob = fro(H_eff2_pg_2col)
    _check(
        pvp_pg_2col_frob < 1e-15 and abs(H_eff2_pg_2col_frob - 0.248521686) < 1e-6,
        f"Two-color linearized pure-gauge V_L Schur check failed: ||PVP||={pvp_pg_2col_frob}, ||H_eff2||={H_eff2_pg_2col_frob}",
    )

    # Contrast 3 (traceful first-order-splitting counterexample): V_tr = V_hedge_3 + Gamma^4 x L(I_3) x T^3
    # has BOTH H_eff^{(2)} != 0 AND P_ker V_tr P_ker != 0, producing a POSITIVE +0.1875 / d2^2 fourth-variation pole,
    # proving that P_ker V_L P_ker = 0 is required alongside H_eff^{(2)} != 0 for the -O(1/d2) fourth-variation law!
    V_tr_ctrl = herm(V_hedge_3 + np.kron(np.kron(AXIALS[3], left_op(np.eye(3, dtype=complex))), T_SU2[2]))
    pvp_tr_ctrl_frob = fro(K_ex3.conj().T @ (V_tr_ctrl @ K_ex3))
    VK3_tr_ctrl = U3_nz.conj().T @ (V_tr_ctrl @ K_ex3)
    H_eff2_tr_ctrl_frob = fro(herm(VK3_tr_ctrl.conj().T @ (VK3_tr_ctrl / lam3_nz[:, None])))
    _check(
        abs(pvp_tr_ctrl_frob - math.sqrt(2.0)) < 1e-12 and H_eff2_tr_ctrl_frob > 0.4,
        f"Traceful counterexample check failed: ||PVP||={pvp_tr_ctrl_frob}, ||H_eff2||={H_eff2_tr_ctrl_frob}",
    )

    sum_mu2 = float(np.sum(mu_eff2 * mu_eff2))
    analytic_quartic_pole_coeff = -(6.0 * CF / float(D_F)) * sum_mu2  # lim_{d2->0} d2 * (d^4 S_tot / d eps^4)|_0

    def fd_romberg_fourth_deriv(D_op, V_op, N_val, d2_val, h_step):
        """O(h^6) 2-level Romberg/Richardson 4th derivative from exact 1st directional derivatives at h, h/2, h/4."""
        def d3(hs):
            fp1 = s_tot_dir_deriv(D_op + hs * V_op, V_op, N_val, d2_val)
            fm1 = s_tot_dir_deriv(D_op - hs * V_op, V_op, N_val, d2_val)
            fp2 = s_tot_dir_deriv(D_op + 2.0 * hs * V_op, V_op, N_val, d2_val)
            fm2 = s_tot_dir_deriv(D_op - 2.0 * hs * V_op, V_op, N_val, d2_val)
            return ((fp2 - fm2) - 2.0 * (fp1 - fm1)) / (2.0 * (hs ** 3))

        r1_h = (4.0 * d3(0.5 * h_step) - d3(h_step)) / 3.0
        r1_h2 = (4.0 * d3(0.25 * h_step) - d3(0.5 * h_step)) / 3.0
        r2 = (16.0 * r1_h2 - r1_h) / 15.0
        return r2, r1_h2

    quartic_pole_scan = {}
    for d2_q in (5e-2, 5e-3, 5e-4, 5e-5):
        h_q = 0.03 * (d2_q ** 0.25)
        d4_vl, d4_r1 = fd_romberg_fourth_deriv(D0_3, V_hedge_3, 3, d2_q, h_q)
        d4_vl_half, _ = fd_romberg_fourth_deriv(D0_3, V_hedge_3, 3, d2_q, 0.8 * h_q)
        step_conv_err = scaled_err(d4_vl, d4_vl_half)
        _check(
            step_conv_err < 2e-7 and scaled_err(d4_r1, d4_vl) < 5e-6,
            f"Fourth-derivative FD step convergence failed at d2={d2_q}: d4={d4_vl}, alt={d4_vl_half}, err={step_conv_err}",
        )
        quartic_pole_scan[f"d2={d2_q}"] = {
            "d4_S_tot_d_eps4_at_0": d4_vl,
            "d2_times_d4_S_tot": d2_q * d4_vl,
            "step_invariance_rel_err": step_conv_err,
        }
    q_5e5 = quartic_pole_scan["d2=5e-05"]["d2_times_d4_S_tot"]
    _check(scaled_err(q_5e5, analytic_quartic_pole_coeff) < 2e-3 and quartic_pole_scan["d2=5e-05"]["d4_S_tot_d_eps4_at_0"] < -1e3,
           f"V_L fourth-variation O(1/d2) pole mismatch: got d2*S^(4)={q_5e5}, analytic={analytic_quartic_pole_coeff}")
    print(f"  2A-quartic V_L zero-mode lifting |lam|~|mu_r|*eps^2 (rel err<={fmt_up(lift_rel_err)}): "
          f"d2 * S^(4)(0) at 5e-5 = {q_5e5:.6f} vs analytic {analytic_quartic_pole_coeff:.6f}")

    sec["2A_kernel_decoupling_and_d2_pole_dichotomy"] = {
        "scope_note": (
            "Traceless P_ker V_L P_ker = 0 cancels the 1/d2 pole strictly in the SECOND variation (O(eps^2)). "
            "Whenever BOTH P_ker V_L P_ker = 0 AND the second-order Schur-complement operator "
            "H_eff^{(2)} = -P_ker V_L D_0^+ V_L P_ker != 0 (unlike single-color linearized pure-gauge V_L modes "
            "i[D_0, I_4 x L(Lambda) x T^a] where V_pg K_0 != 0 yet H_eff^{(2)} = 0; note that multi-color "
            "linearized pure-gauge sums can have H_eff^{(2)} != 0 via [T^a, T^b] != 0, while traceful modes with "
            "P_ker V_L P_ker != 0 produce a +O(1/d2^2) fourth-derivative pole), zero modes lift at O(eps^2) "
            "and induce a negative quartic pole -(cF / (4 d_F)) sum_r ln(1 + mu_r^2 eps^4 / d2) = O(-eps^4 / d2) "
            "(valid as a Taylor series for eps^2 << sqrt(d2), while dominance of the O(eps^2) quadratic term over "
            "the O(eps^4 / d2) quartic pole requires eps^2 << d2). By contrast, V_ad(A) annihilates "
            "C^4 x C*1_N x C^{d_F} to ALL orders."
        ),
        "kernel_decoupling_by_geometry": ker_dec,
        "raw_inner_fluctuation_algebraic_check": {
            "definition": "omega_0 = (1/2)(pi(J_1 x T^3)[D_0, pi(-i J_2 x I_2)] + h.c.), normalized to unit spatial Frobenius norm",
            "algebraic_reduction_err": raw_alg_err,
            "induced_trace_along_Gamma3": tr_raw_A3,
        },
        "d2_scan_fixed_baseline_background": pole_scan,
        "d2_zero_exact_limit_fixed_baseline": {
            "curved_hedgehog_S2_3_limit_d2_0": h3_lim0,
            "curved_hedgehog_S2_4_limit_d2_0": h4_lim0,
        },
        "d2_scan_radially_reequilibrated_S2_3": pole_scan_reeq,
        "quartic_zero_mode_lifting_pole_V_hedge_S2_3": {
            "VL_action_on_kernel_frob_norm": vl_on_ker_norm,
            "single_color_pure_gauge_Vpg_on_kernel_frob_norm": vpg_on_ker_norm,
            "single_color_pure_gauge_Heff2_frob_norm": H_eff2_pg_frob,
            "two_color_pure_gauge_PVP_frob_norm": pvp_pg_2col_frob,
            "two_color_pure_gauge_Heff2_frob_norm": H_eff2_pg_2col_frob,
            "traceful_counterexample_PVP_frob_norm": pvp_tr_ctrl_frob,
            "traceful_counterexample_Heff2_frob_norm": H_eff2_tr_ctrl_frob,
            "second_order_schur_lifting_coefficients_abs_mu": [float(v) for v in mu_eff2],
            "eigenvalue_lifting_rel_err_at_eps_1e_4": lift_rel_err,
            "analytic_d2_times_d4S_limit": analytic_quartic_pole_coeff,
            "d2_scan_fourth_variation": quartic_pole_scan,
        },
    }

    # ---------------- 2B: 3-Color V_L Factorization Check & De-confounded Control Matrix ----------------
    two_b = {}

    # Direct 3-color 96x96 V_L Hessian verification on D_0 = D_K[S^2_3] x I_2 (S1-P2-5):
    # Verify diagonal color blocks match per-color H_L and all 6 off-diagonal color blocks (a != b) vanish!
    basis3_vl = sun_orthonormal_basis(3)
    dim_1c_vl = 4 * len(basis3_vl)  # 32
    dim_3c_vl = 3 * dim_1c_vl       # 96
    VL_M3_4d = [np.kron(AXIALS[mu], left_op(B)) for mu in range(4) for B in basis3_vl]
    H_L3_1c_ref = dk_hessian_from_eigh(
        *eigh_checked(build_DK(hs3), "DK_S2_3_VL3col"), VL_M3_4d, 3, D2_BASE, scale=0.25
    )
    VL_3col_ops = [np.kron(VL_M3_4d[idx], T_SU2[a]) for a in range(3) for idx in range(dim_1c_vl)]
    H_VL_3col_dk = dk_hessian_from_eigh(lam3, U3, VL_3col_ops, 3, D2_BASE, scale=1.0 / float(D_F))
    h_fd_vl = 8e-3
    H_VL_3col_fd_raw = np.zeros((dim_3c_vl, dim_3c_vl), dtype=float)
    for j in range(dim_3c_vl):
        gp1 = s_tot_grad_on_basis(D0_3 + h_fd_vl * VL_3col_ops[j], VL_3col_ops, 3, D2_BASE)
        gm1 = s_tot_grad_on_basis(D0_3 - h_fd_vl * VL_3col_ops[j], VL_3col_ops, 3, D2_BASE)
        gp2 = s_tot_grad_on_basis(D0_3 + 2.0 * h_fd_vl * VL_3col_ops[j], VL_3col_ops, 3, D2_BASE)
        gm2 = s_tot_grad_on_basis(D0_3 - 2.0 * h_fd_vl * VL_3col_ops[j], VL_3col_ops, 3, D2_BASE)
        H_VL_3col_fd_raw[:, j] = (4.0 * (gp1 - gm1) / (2.0 * h_fd_vl) - (gp2 - gm2) / (4.0 * h_fd_vl)) / 3.0
    H_VL_3col_fd = 0.5 * (H_VL_3col_fd_raw + H_VL_3col_fd_raw.T)
    vl_diag_dk_err = 0.0
    vl_diag_fd_err = 0.0
    vl_offdiag_dk_frob = 0.0
    vl_offdiag_fd_frob = 0.0
    for a in range(3):
        sa = slice(a * dim_1c_vl, (a + 1) * dim_1c_vl)
        for b in range(3):
            sb = slice(b * dim_1c_vl, (b + 1) * dim_1c_vl)
            B_dk = H_VL_3col_dk[sa, sb]
            B_fd = H_VL_3col_fd[sa, sb]
            if a == b:
                vl_diag_dk_err = max(vl_diag_dk_err, fro(B_dk - H_L3_1c_ref) / max(1.0, fro(H_L3_1c_ref)))
                vl_diag_fd_err = max(vl_diag_fd_err, fro(B_fd - H_L3_1c_ref) / max(1.0, fro(H_L3_1c_ref)))
            else:
                vl_offdiag_dk_frob = max(vl_offdiag_dk_frob, fro(B_dk))
                vl_offdiag_fd_frob = max(vl_offdiag_fd_frob, fro(B_fd))
    ev_vl_3col = np.linalg.eigvalsh(H_VL_3col_dk)
    n_neg_3c = int(np.sum(ev_vl_3col < -1e-6))
    n_zero_3c = int(np.sum(np.abs(ev_vl_3col) <= 1e-6))
    n_pos_3c = int(np.sum(ev_vl_3col > 1e-6))
    _check(
        vl_diag_dk_err < 1e-13
        and vl_diag_fd_err < 1e-7
        and vl_offdiag_dk_frob < 1e-13
        and vl_offdiag_fd_frob < 1e-11
        and (n_neg_3c, n_zero_3c, n_pos_3c) == (9, 24, 63),
        f"3-color 96x96 V_L factorization/inertia check failed: dk_off={vl_offdiag_dk_frob}, fd_off={vl_offdiag_fd_frob}, inertia=({n_neg_3c},{n_zero_3c},{n_pos_3c})",
    )
    two_b["su2_three_color_VL_factorization_S2_3_full4D"] = {
        "dim_full_3color_hessian": dim_3c_vl,
        "full_3color_inertia": {"n_neg": n_neg_3c, "n_zero": n_zero_3c, "n_pos": n_pos_3c},
        "max_diag_rel_err_dk": vl_diag_dk_err,
        "max_diag_rel_err_fd": vl_diag_fd_err,
        "max_offdiag_color_frob_dk": vl_offdiag_dk_frob,
        "max_offdiag_color_frob_fd": vl_offdiag_fd_frob,
    }
    print(f"  2B 3-color 96x96 V_L on S^2_3 4D: inertia={n_neg_3c}/{n_zero_3c}/{n_pos_3c} (== 3 * 3/8/21), "
          f"color off-diag FD frob<={fmt_up(vl_offdiag_fd_frob)}")

    def analyze_vl_background(tag, N, hs, axes_idx, exp_counts, has_full_pure_gauge=True):
        axes_idx = tuple(axes_idx)
        n_axes = len(axes_idx)
        basis = sun_orthonormal_basis(N)
        DK = build_DK(hs)
        D0_tot = np.kron(DK, np.eye(D_F, dtype=complex))
        lam_M, U_M = eigh_checked(DK, f"DK_VL_{tag}")
        VL_M = [np.kron(AXIALS[mu], left_op(B)) for mu in axes_idx for B in basis]
        # Trace over H_F gives Tr(T^a T^b) / d_F = (1/4) delta_{ab}
        H_L = dk_hessian_from_eigh(lam_M, U_M, VL_M, N, D2_BASE, scale=0.25)

        # Direct verification on D_0 = D_K x I_2 with T^3
        lam_T, U_T = eigh_checked(D0_tot, f"D0_tot_VL_{tag}")
        VL_tot = [np.kron(V, T_SU2[2]) for V in VL_M]
        H_L_direct = dk_hessian_from_eigh(lam_T, U_T, VL_tot, N, D2_BASE, scale=1.0 / float(D_F))
        direct_diff = fro(H_L_direct - H_L) / max(1.0, fro(H_L))
        _check(direct_diff < 1e-13, f"V_L direct H_tot vs 0.25*H_L_M mismatch on {tag}: {direct_diff}")

        ev, Vh = np.linalg.eigh(H_L)
        ztol = 1e-6
        n_neg = int(np.sum(ev < -ztol))
        n_zero = int(np.sum(np.abs(ev) <= ztol))
        n_pos = int(np.sum(ev > ztol))
        _check((n_neg, n_zero, n_pos) == exp_counts,
               f"V_L inertia mismatch on {tag}: got ({n_neg}, {n_zero}, {n_pos}), expected {exp_counts}")

        fd_chk = crosscheck_hessian_modes_fd(D0_tot, H_L_direct, basis, axes_idx, left_op, N)
        ev_neg = ev[ev < -ztol]
        ev_pos = ev[ev > ztol]

        gauge_info = None
        if has_full_pure_gauge:
            # Pure-gauge identity holds whenever all nonzero background axes h_mu are included in axes_idx:
            # delta A_mu = i [h_mu, Lambda_p] for every Lambda_p in i*su(N)
            cols_g = []
            max_gauge_curv_dk = 0.0
            max_gauge_curv_fd = 0.0
            for p_idx, Lam in enumerate(basis):
                dA = [1.0j * (hs[mu] @ Lam - Lam @ hs[mu]) for mu in axes_idx]
                vec_raw = np.array([float(np.trace(B @ dA[k_ax]).real) for k_ax in range(n_axes) for B in basis])
                cols_g.append(vec_raw)
                nrm = float(np.linalg.norm(vec_raw))
                _check(nrm > 1e-8, f"Degenerate gauge generator {p_idx} on {tag}")
                vec_u = vec_raw / nrm
                c_dk = abs(float(vec_u @ H_L @ vec_u))
                max_gauge_curv_dk = max(max_gauge_curv_dk, c_dk)
                Vg_tot = build_mode_operator_tot(vec_u, basis, axes_idx, left_op, T_SU2[2])
                c_fd, _ = fd_rich_dir_curvature(D0_tot, Vg_tot, N, D2_BASE, eps=1e-4)
                max_gauge_curv_fd = max(max_gauge_curv_fd, abs(c_fd))
            Ug, sv_g, _ = la.svd(np.column_stack(cols_g), full_matrices=False)
            rank_g = int(np.sum(sv_g > 1e-8 * sv_g[0]))
            Q_g = Ug[:, :rank_g]
            _check(rank_g == N * N - 1, f"V_L pure-gauge rank {rank_g} != {N * N - 1} on {tag}")
            hl_qg_frob = fro(H_L @ Q_g)
            order = np.argsort(np.abs(ev))
            Q_zero = Vh[:, order[:rank_g]]
            proj_diff = float(np.linalg.norm(Q_g @ Q_g.T - Q_zero @ Q_zero.T, ord=2))
            _check(max_gauge_curv_dk < 1e-10 and max_gauge_curv_fd < 1e-10 and hl_qg_frob < 1e-9 and proj_diff < 1e-6,
                   f"V_L pure-gauge zero-mode check failed on {tag}: dk={max_gauge_curv_dk}, fd={max_gauge_curv_fd}, "
                   f"||H_L Q_g||={hl_qg_frob}, proj={proj_diff}")
            gauge_info = {
                "expected_rank_N2_minus_1": N * N - 1,
                "rank": rank_g,
                "min_nonzero_sv_ratio": float(sv_g[rank_g - 1] / sv_g[0]),
                "max_abs_dk_curvature_over_all_suN_generators": max_gauge_curv_dk,
                "max_abs_fd_curvature_over_all_suN_generators": max_gauge_curv_fd,
                "HL_Qgauge_frobenius_norm": hl_qg_frob,
                "zero_eigenspace_projector_2norm_diff": proj_diff,
            }
            print(f"  2B V_L  {tag:28s} (dim={len(ev):3d}): neg={n_neg}, zero={n_zero:2d} (gauge rank={rank_g:2d}, "
                  f"max|c_gauge|<={fmt_up(max(max_gauge_curv_dk, max_gauge_curv_fd))}), pos={n_pos:2d}, "
                  f"min_nz={float(ev_neg[0]) if n_neg else float(ev_pos[0]):+.6f}, FD err<={fmt_up(fd_chk['max_scaled_err'])}")
        else:
            # Partial 3-axis slice of a 4-axis background: the 4-axis pure-gauge sum is truncated by the
            # actual omitted axis omit_idx = ({0,1,2,3} \ axes_idx), leaving exactly the stabilizer generators
            # Lambda in ker(ad_{h_{omit_idx}}|_{i*su(N)}) as pure-gauge zero modes on the 3-axis slice.
            omitted_set = sorted(set(range(4)) - set(axes_idx))
            _check(len(omitted_set) == 1, f"Expected single omitted axis on 3-axis slice {tag}, got {omitted_set}")
            omit_idx = int(omitted_set[0])
            nb = len(basis)
            C_omit = np.array(
                [
                    [
                        float(np.trace(basis[p] @ (1.0j * (hs[omit_idx] @ basis[q] - basis[q] @ hs[omit_idx]))).real)
                        for q in range(nb)
                    ]
                    for p in range(nb)
                ],
                dtype=float,
            )
            _, sv_c, Vt_c = la.svd(C_omit, full_matrices=True)
            null_rows = Vt_c[sv_c < 1e-8]
            comm_omit_rank = int(null_rows.shape[0])
            _check(
                comm_omit_rank == n_zero,
                f"Restricted 3-axis V_L nullspace {n_zero} != dim ker(ad_{{h_{omit_idx+1}}}|_{{su(N)}}) = {comm_omit_rank} on {tag}",
            )
            stab_cols = []
            max_stab_comm_err = 0.0
            for c_idx in range(comm_omit_rank):
                c_vec = null_rows[c_idx]
                Lam_s = herm(sum(float(c_vec[p]) * basis[p] for p in range(nb)))
                comm_err = fro(hs[omit_idx] @ Lam_s - Lam_s @ hs[omit_idx])
                max_stab_comm_err = max(max_stab_comm_err, comm_err)
                _check(comm_err < 1e-12, f"Stabilizer generator {c_idx} failed [h_omit, Lambda]=0 on {tag}: {comm_err}")
                dA_s = [1.0j * (hs[mu] @ Lam_s - Lam_s @ hs[mu]) for mu in axes_idx]
                stab_cols.append(np.array([float(np.trace(B @ dA_s[k_ax]).real) for k_ax in range(n_axes) for B in basis]))
            Us_st, sv_st, _ = la.svd(np.column_stack(stab_cols), full_matrices=False)
            rank_st = int(np.sum(sv_st > 1e-8 * sv_st[0]))
            _check(rank_st == n_zero, f"Stabilizer pure-gauge tangent rank {rank_st} != {n_zero} on {tag}")
            Q_stab = Us_st[:, :rank_st]
            hl_qstab_frob = fro(H_L @ Q_stab)
            order_z = np.argsort(np.abs(ev))
            Q_zero_st = Vh[:, order_z[:rank_st]]
            proj_diff_st = float(np.linalg.norm(Q_stab @ Q_stab.T - Q_zero_st @ Q_zero_st.T, ord=2))
            _check(
                hl_qstab_frob < 1e-11 and proj_diff_st < 1e-9,
                f"Restricted 3-axis stabilizer pure-gauge zero-mode check failed on {tag}: "
                f"||H_L Q_stab||_F={hl_qstab_frob}, proj_diff={proj_diff_st}",
            )
            gauge_info = {
                "partial_axis_slice_note": (
                    "Restricting V_L to 3 axes on an irreducible 4-axis crystal truncates the 4-axis pure-gauge "
                    "identity sum_{mu=1}^4 Gamma^mu x L(i[h_mu, Lambda]); only generators commuting with the "
                    "omitted axis ([h_omitted, Lambda] = 0, rank N - 1 for non-degenerate h_omitted) remain null, "
                    "and their 3-axis pure-gauge tangent vectors span ker(H_L) identically."
                ),
                "omitted_axis_0based": omit_idx,
                "stabilizer_rank_of_omitted_axis_in_suN": comm_omit_rank,
                "max_stabilizer_commutator_err": max_stab_comm_err,
                "HL_Qstabilizer_frobenius_norm": hl_qstab_frob,
                "zero_eigenspace_projector_2norm_diff": proj_diff_st,
            }
            print(f"  2B V_L  {tag:28s} (dim={len(ev):3d}): neg={n_neg}, zero={n_zero:2d} "
                  f"(omit={omit_idx}, stab={comm_omit_rank:2d}, ||H_L Q_st||_F<={fmt_up(hl_qstab_frob)}), "
                  f"pos={n_pos:2d}, min_eig={float(ev_neg[0]):+.6f}, FD err<={fmt_up(fd_chk['max_scaled_err'])}")

        return {
            "N": N,
            "axes_0based": list(axes_idx),
            "n_axes": n_axes,
            "dim_per_color": int(len(ev)),
            "dim_full_su2_3color": int(3 * len(ev)),
            "n_neg": n_neg,
            "n_zero": n_zero,
            "n_pos": n_pos,
            "full_su2_3color_inertia": {"n_neg": 3 * n_neg, "n_zero": 3 * n_zero, "n_pos": 3 * n_pos},
            "negative_eigs": [float(v) for v in ev_neg],
            "min_nonzero_eig": float(ev_neg[0]) if n_neg > 0 else float(ev_pos[0]),
            "min_positive_eig": float(ev_pos[0]),
            "max_positive_eig": float(ev_pos[-1]),
            "lowest_6_positive_eigs": [float(v) for v in ev_pos[:6]],
            "direct_Htot_vs_quarter_HL_rel_diff": direct_diff,
            "pure_gauge_orbit": gauge_info,
            "fd_crosscheck": fd_chk,
        }

    # Full de-confounded 2x2 control matrix across (background: S^2_{3,4} vs Phase III N=5,6) x (axes: mu=1..3 vs mu=1..4):
    two_b["S2_3_tangential_mu123"] = analyze_vl_background("S^2_3 tangential (1..3)", 3, bg["hs_s2_3"], (0, 1, 2), (0, 8, 16), True)
    two_b["S2_3_full4D_mu1234"] = analyze_vl_background("S^2_3 full 4D (1..4)", 3, bg["hs_s2_3"], (0, 1, 2, 3), (3, 8, 21), True)
    two_b["S2_4_tangential_mu123"] = analyze_vl_background("S^2_4 tangential (1..3)", 4, bg["hs_s2_4"], (0, 1, 2), (0, 15, 30), True)
    two_b["S2_4_full4D_mu1234"] = analyze_vl_background("S^2_4 full 4D (1..4)", 4, bg["hs_s2_4"], (0, 1, 2, 3), (8, 15, 37), True)
    two_b["PhaseIII_N5_restricted_mu123"] = analyze_vl_background("PhaseIII N=5 3-axis (1..3)", 5, bg["hs_p3_5"], (0, 1, 2), (7, 4, 61), False)

    # Also check principal Gram 3-axis subsets on Phase III N=5 so coordinate-frame choice cannot hide stability
    hs5_c = bg["hs_p3_5"]
    G5_mat = np.array([[float(np.trace(hs5_c[a] @ hs5_c[b]).real) for b in range(4)] for a in range(4)])
    ge5, gv5 = np.linalg.eigh(0.5 * (G5_mat + G5_mat.T))
    idx5_desc = np.argsort(ge5)[::-1]
    gv5 = gv5[:, idx5_desc]
    if np.linalg.det(gv5) < 0.0:
        gv5[:, 0] *= -1.0
    hs5_prin = [herm(sum(gv5[mu, a] * hs5_c[mu] for mu in range(4))) for a in range(4)]
    two_b["PhaseIII_N5_principal_axes_a123"] = analyze_vl_background(
        "PhaseIII N=5 prin (a1,a2,a3)", 5, hs5_prin, (0, 1, 2), (7, 4, 61), False
    )
    two_b["PhaseIII_N5_principal_axes_a124"] = analyze_vl_background(
        "PhaseIII N=5 prin (a1,a2,a4)", 5, hs5_prin, (0, 1, 3), (8, 4, 60), False
    )
    two_b["PhaseIII_N5_full4D_mu1234"] = analyze_vl_background("PhaseIII N=5 full 4D (1..4)", 5, bg["hs_p3_5"], (0, 1, 2, 3), (8, 24, 64), True)
    two_b["PhaseIII_N6_restricted_mu123"] = analyze_vl_background("PhaseIII N=6 3-axis (1..3)", 6, bg["hs_p3_6"], (0, 1, 2), (8, 5, 92), False)
    two_b["PhaseIII_N6_full4D_mu1234"] = analyze_vl_background("PhaseIII N=6 full 4D (1..4)", 6, bg["hs_p3_6"], (0, 1, 2, 3), (9, 35, 96), True)

    sec["2B_vl_hessian_and_pure_gauge_identity"] = two_b
    results["section_2_theorem_2_1b_left_only_chiral_dichotomy"] = sec


# ===========================================================================
# SECTION 3: Theorem 2.3 & Cor. 2.4 -- Keyl-Werner Schur-Weyl Umegaki Model
# ===========================================================================
def partitions_max_len(M, N):
    """Exact descending integer partitions lambda |- M into at most N nonnegative parts."""
    def _rec(rem, max_v, slots):
        if slots == 1:
            if rem <= max_v:
                yield (rem,)
            return
        lo = (rem + slots - 1) // slots
        hi = min(rem, max_v)
        for v in range(hi, lo - 1, -1):
            for tail in _rec(rem - v, v, slots - 1):
                yield (v,) + tail

    return list(_rec(M, M, N))


def log_schur_weyl_prob(lam, N):
    """Exact log P_M(lambda) = ln dim(V_lambda) + ln dim(S_lambda) - M ln N via math.lgamma."""
    M = sum(lam)
    lt = [lam[i] + N - 1 - i for i in range(N)]
    log_vand = 0.0
    log_weyl_den = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            _check(lt[i] > lt[j], f"Shifted partition not strictly decreasing: {lt}")
            log_vand += math.log(float(lt[i] - lt[j]))
            log_weyl_den += math.log(float(j - i))
    log_dim_V = log_vand - log_weyl_den
    log_dim_S = math.lgamma(M + 1) + log_vand - sum(math.lgamma(x + 1) for x in lt)
    log_P = log_dim_V + log_dim_S - M * math.log(float(N))
    return log_P, log_dim_V, log_dim_S


def exact_rational_log_prob(lam, N):
    """Exact arbitrary-precision rational P_M(lambda) via math.factorial + Fraction (for cross-check)."""
    M = sum(lam)
    lt = [lam[i] + N - 1 - i for i in range(N)]
    vand = 1
    weyl_den = 1
    for i in range(N):
        for j in range(i + 1, N):
            vand *= (lt[i] - lt[j])
            weyl_den *= (j - i)
    dim_V = vand // weyl_den
    num_S = math.factorial(M) * vand
    den_S = 1
    for x in lt:
        den_S *= math.factorial(x)
    dim_S = num_S // den_S
    _check(vand % weyl_den == 0 and num_S % den_S == 0, "Weyl/Frobenius integer division remainder nonzero")
    # log(dim_V * dim_S / N^M) computed from exact integers without float overflow
    prod_int = dim_V * dim_S
    return math.log(prod_int) - M * math.log(float(N)), Fraction(prod_int, N ** M)


def umegaki_s_rel_uniform(probs, N):
    return math.log(float(N)) + sum(p * math.log(p) for p in probs if p > 0.0)


def approx_partition(probs, M):
    """Closest descending integer partition lambda |- M to M * probs (largest-remainder rounding)."""
    p = sorted([float(x) for x in probs], reverse=True)
    raw = [M * x for x in p]
    fl = [int(math.floor(x)) for x in raw]
    rem = M - sum(fl)
    order = sorted(range(len(p)), key=lambda i: (raw[i] - fl[i], -i), reverse=True)
    for k in range(rem):
        fl[order[k]] += 1
    fl.sort(reverse=True)
    _check(sum(fl) == M and all(fl[i] >= fl[i + 1] >= 0 for i in range(len(fl) - 1)),
           f"Invalid partition rounding for M={M}: {fl}")
    return tuple(fl)


def check_spectral_gap_hypotheses(lam, target_probs, p_min=0.02, min_gap_floor=0.02):
    """Verify the two uniform hypotheses required for the unshifted two-term Stirling-Weyl expansion
    to have O(1/M^2) remainder along an empirical sequence p_M = lam / M -> p_target:
      (H1) Uniform interiority: min_i p_{M,i} >= p_min > 0;
      (H2) Fixed degeneracy pattern & uniform inter-block spectral gap:
           (lam_i == lam_j) iff (p_target,i == p_target,j), AND min_{lam_i > lam_j}(p_{M,i} - p_{M,j}) >= min_gap_floor > 0.
    When integer rounding splits a degenerate target block by 1 (e.g. M=50 -> (13,13,12,12) for [0.25]^4),
    p_{M,i} - p_{M,j} = 1/M violates (H2) and the shifted Vandermonde term is O(1/M) rather than O(1/M^2).
    """
    M = sum(lam)
    N = len(lam)
    p_emp = [x / float(M) for x in lam]
    p_tgt = sorted([float(x) for x in target_probs], reverse=True)
    interior_ok = min(p_emp) >= p_min
    degen_preserved = all(
        (lam[i] == lam[j]) == (abs(p_tgt[i] - p_tgt[j]) < 1e-13)
        for i in range(N) for j in range(i + 1, N)
    )
    distinct_gaps = [p_emp[i] - p_emp[j] for i in range(N) for j in range(i + 1, N) if lam[i] > lam[j]]
    min_gap = min(distinct_gaps) if distinct_gaps else None
    gap_ok = True if min_gap is None else (min_gap >= min_gap_floor)
    return bool(interior_ok and degen_preserved and gap_ok), float(min(p_emp)), min_gap, bool(degen_preserved)


def stirling_weyl_two_term(lam, N):
    """Analytic Stirling-Weyl leading + subleading expansion of r_M(lam) - S_rel(lam/M || I_N/N)
    for interior partitions (lam_i / M >= p_min > 0).
      1. Unshifted continuum-gap two-term formula (O(M^{-2}(p_min^{-1} + Delta_min^{-1})) under uniform interiority (H1)
         AND preserved degeneracy pattern with uniform inter-block spectral gap p_i - p_j >= Delta_min > 0 (H2)):
           r_M(lam) - S_rel(lam/M || I_N/N)
             = (kappa(p) ln M + c_0(p)) / M + O(M^{-2}(p_min^{-1} + Delta_min^{-1})),
           kappa(p) = (N^2 - 1)/2 - dim_R(O_p) = 2 * n_deg - (N - 1)^2 / 2,
         where n_deg = |{(i < j) : lam_i == lam_j}| and O_p = U(N) / prod_alpha U(m_alpha).
      2. Shifted-Vandermonde Stirling formula (retaining delta_Vand(lam) = -(2/M) sum_{lam_i > lam_j}
         ln(1 + (j - i)/(lam_i - lam_j)), valid to O(1 / (M^2 p_min)) uniformly across ALL interior
         partitions without requiring inter-block gap separation, even when lam_i - lam_j = 1).
    """
    _check(all(x > 0 for x in lam), f"Stirling interior expansion requires lam_i > 0: {lam}")
    M = sum(lam)
    p = [x / float(M) for x in lam]
    n_deg = sum(1 for i in range(N) for j in range(i + 1, N) if lam[i] == lam[j])
    dim_orbit = N * (N - 1) - 2 * n_deg
    kappa = 0.5 * (N * N - 1) - float(dim_orbit)
    _check(abs(kappa - (2.0 * n_deg - 0.5 * (N - 1) ** 2)) < 1e-15, "kappa identity mismatch")
    c0 = 0.5 * (N - 1) * math.log(2.0 * math.pi)
    c0 += sum(math.lgamma(k + 1) for k in range(1, N))
    c0 += sum((N - 1 - i + 0.5) * math.log(p[i]) for i in range(N))
    delta_vand = 0.0
    for i in range(N):
        for j in range(i + 1, N):
            if lam[i] > lam[j]:
                c0 -= 2.0 * math.log(p[i] - p[j])
                delta_vand -= (2.0 / float(M)) * math.log(1.0 + float(j - i) / float(lam[i] - lam[j]))
            else:
                c0 -= 2.0 * math.log(float(j - i))
    unshifted_pred = (kappa * math.log(float(M)) + c0) / float(M)
    shifted_pred = unshifted_pred + delta_vand
    return kappa, c0, unshifted_pred, delta_vand, shifted_pred, dim_orbit, n_deg


def steered_spectrum(c):
    """Sorted descending eigenvalues of rho'(c) = diag(e^{-c}, e^{-c}, e^c, e^c) / (4 cosh c)."""
    hi = math.exp(abs(c)) / (4.0 * math.cosh(c))
    lo = math.exp(-abs(c)) / (4.0 * math.cosh(c))
    return [hi, hi, lo, lo]


def run_section_3_quantum_sanov(results):
    print("=== Section 3: Theorem 2.3 & Cor. 2.4 -- Keyl-Werner Schur-Weyl model for Umegaki relative entropy ===")
    N = 4
    sec = {}

    # ---------------- 3A: Exact normalization & rational big-integer cross-check up to M = 2000 ----------------
    norm_rows = {}
    for M in (4, 6, 8, 10, 20, 48, 50):
        parts = partitions_max_len(M, N)
        probs = [math.exp(log_schur_weyl_prob(lam, N)[0]) for lam in parts]
        total_p = float(sum(probs))
        abs_err = abs(total_p - 1.0)
        _check(abs_err < 1e-13, f"Schur-Weyl normalization failed at M={M}: |sum-1|={abs_err}")
        row = {"M": M, "n_partitions": len(parts), "sum_P_M": total_p, "abs_err_from_1": abs_err}
        if M <= 10:
            exact_sum = sum((exact_rational_log_prob(lam, N)[1] for lam in parts), Fraction(0, 1))
            _check(exact_sum == Fraction(1, 1), f"Exact rational sum P_M != 1 at M={M}: {exact_sum}")
            row["exact_rational_sum_equals_1"] = True
        norm_rows[f"M={M}"] = row

    # Verify zero overflow and exact agreement between lgamma and big-integer factorial up to M = 2000
    lgamma_vs_bigint = {}
    for M_chk in (10, 48, 100, 500, 2000):
        lam_chk = approx_partition([0.45, 0.30, 0.15, 0.10], M_chk)
        lp_lg, _, _ = log_schur_weyl_prob(lam_chk, N)
        lp_int, _ = exact_rational_log_prob(lam_chk, N)
        diff_lp = abs(lp_lg - lp_int)
        _check(diff_lp < 1e-11, f"lgamma vs exact bigint mismatch at M={M_chk}: {diff_lp}")
        lgamma_vs_bigint[f"M={M_chk}"] = {
            "partition": list(lam_chk),
            "log_P_lgamma": lp_lg,
            "log_P_exact_int": lp_int,
            "abs_diff": diff_lp,
        }

    # Verify proved non-asymptotic Keyl sandwich bounds exhaustively across all partitions of M in {4, 6, 8, 10, 20, 48, 50},
    # and separately record the empirical isotropic-scale envelope ((N^2 - 1)/(2M)) ln(M + N) (which is NOT implied by
    # the proved upper coefficient (N - 1)(N + 2)/2 = 9 > 7.5 = (N^2 - 1)/2, so is explicitly labelled empirical!).
    exhaustive_bounds = {}
    for M in (4, 6, 8, 10, 20, 48, 50):
        parts = partitions_max_len(M, N)
        ub_emp_n2m1 = 0.5 * (N * N - 1) * math.log(float(M + N)) / float(M)
        ub_proved = 0.5 * (N - 1) * (N + 2) * math.log(float(M + N - 1)) / float(M)
        lb_proved = -0.5 * N * (N - 1) * math.log(float(M + 1)) / float(M)
        min_tilde = 1e9
        min_tilde_nonpure = 1e9
        max_tilde = -1e9
        min_r_diff = 1e9
        max_r_diff = -1e9
        for lam in parts:
            lp, lV, _ = log_schur_weyl_prob(lam, N)
            r_M = -lp / float(M)
            tilde_r_M = -(lp - lV) / float(M)
            sr = umegaki_s_rel_uniform([x / float(M) for x in lam], N)
            dt = tilde_r_M - sr
            dr = r_M - sr
            min_tilde = min(min_tilde, dt)
            if lam[1] >= 1:
                min_tilde_nonpure = min(min_tilde_nonpure, dt)
            max_tilde = max(max_tilde, dt)
            min_r_diff = min(min_r_diff, dr)
            max_r_diff = max(max_r_diff, dr)
        _check(min_tilde >= -1e-14 and min_tilde_nonpure > 0.0 and max_tilde <= ub_proved + 1e-14,
               f"Per-irrep proved Keyl bound violated at M={M}: min={min_tilde}, max={max_tilde}, ub={ub_proved}")
        _check(lb_proved - 1e-14 <= min_r_diff and max_r_diff <= ub_proved + 1e-14,
               f"Two-sided proved Keyl sandwich violated at M={M}: [{min_r_diff}, {max_r_diff}]")
        emp_env_ok = bool(max_tilde <= ub_emp_n2m1 + 1e-14 and max(abs(min_r_diff), abs(max_r_diff)) <= ub_emp_n2m1 + 1e-14)
        _check(emp_env_ok, f"Empirical isotropic-scale envelope failed on tested M={M}")
        exhaustive_bounds[f"M={M}"] = {
            "n_partitions": len(parts),
            "min_tilde_r_minus_Srel": min_tilde,
            "min_tilde_r_minus_Srel_nonpure": min_tilde_nonpure,
            "max_tilde_r_minus_Srel": max_tilde,
            "min_r_minus_Srel": min_r_diff,
            "max_r_minus_Srel": max_r_diff,
            "proved_lower_bound": lb_proved,
            "proved_upper_bound": ub_proved,
            "empirical_isotropic_scale_envelope_tested_M_le_50": ub_emp_n2m1,
            "empirical_envelope_holds_at_this_M": emp_env_ok,
        }

    sec["3A_normalization_and_universal_keyl_bounds"] = {
        "N": N,
        "normalization_checks": norm_rows,
        "lgamma_vs_exact_bigint_crosscheck": lgamma_vs_bigint,
        "exhaustive_nonasymptotic_keyl_bounds": exhaustive_bounds,
    }
    max_norm_err = max(v["abs_err_from_1"] for v in norm_rows.values())
    print(f"  3A normalization M in {{4,6,8,10,20,48,50}}: max|sum P_M - 1|<={fmt_up(max_norm_err)} (exact Fraction==1 for M<=10)")

    # ---------------- 3B: Single-axis M = 10..2000 convergence & exact Stirling-Weyl subleading theorem ----------------
    M_grid = [10, 20, 48, 50, 100, 200, 500, 1000, 1920, 2000]
    state_defs = {
        "steered_c_0p5": steered_spectrum(0.5),
        "steered_c_1p0": steered_spectrum(1.0),
        "nondegenerate_45_30_15_10": [0.45, 0.30, 0.15, 0.10],
        "isotropic_reference_I_over_4": [0.25, 0.25, 0.25, 0.25],
    }
    trajectories = {}
    for sname, probs in state_defs.items():
        s_target = umegaki_s_rel_uniform(probs, N)
        rows = []
        for M in M_grid:
            lam = approx_partition(probs, M)
            lp, lV, lS = log_schur_weyl_prob(lam, N)
            r_M = -lp / float(M)
            tilde_r_M = -(lp - lV) / float(M)
            p_emp = [x / float(M) for x in lam]
            s_emp = umegaki_s_rel_uniform(p_emp, N)
            diff_emp = r_M - s_emp
            tilde_diff_emp = tilde_r_M - s_emp
            kap, c0, asymp_diff, delta_vand, shifted_pred, dim_orb, n_deg = stirling_weyl_two_term(lam, N)
            hyp_ok, min_p_emp, min_gap_emp, degen_ok = check_spectral_gap_hypotheses(lam, probs)
            rem_unshifted = diff_emp - asymp_diff
            rem_shifted = diff_emp - shifted_pred
            ub_proved = 0.5 * (N - 1) * (N + 2) * math.log(float(M + N - 1)) / float(M)
            lb_proved = -0.5 * N * (N - 1) * math.log(float(M + 1)) / float(M)
            _check(0.0 < tilde_diff_emp <= ub_proved and lb_proved <= diff_emp <= ub_proved,
                   f"Trajectory proved Keyl sandwich failed on {sname} M={M}")
            # Shifted-Vandermonde Stirling remainder is O(1/(M^2 p_min)) for ALL interior M >= 20
            # (even when integer rounding splits a degenerate level by 1, as at M=50 for [0.25]^4)
            if M >= 20:
                _check(abs(rem_shifted) * M * M < 120.0,
                       f"Shifted-Vandermonde Stirling O(1/M^2) bound failed on {sname} M={M}: {rem_shifted * M * M}")
            # Unshifted two-term O(M^{-2}(p_min^{-1} + Delta_min^{-1})) bound holds wherever (H1)+(H2) holds
            if hyp_ok and M >= 48:
                _check(abs(rem_unshifted) * M * M < 120.0,
                       f"Unshifted Stirling-Weyl O(1/M^2) bound failed under (H1)+(H2) on {sname} M={M}: {rem_unshifted * M * M}")
            rows.append({
                "M": M,
                "lambda_M": list(lam),
                "log_dim_V": lV,
                "log_dim_S": lS,
                "r_M": r_M,
                "tilde_r_M_per_irrep": tilde_r_M,
                "S_rel_empirical_lam_over_M": s_emp,
                "S_rel_target_rho_prime": s_target,
                "r_M_minus_S_rel_empirical": diff_emp,
                "tilde_r_M_minus_S_rel_empirical": tilde_diff_emp,
                "abs_r_M_minus_S_rel_target": abs(r_M - s_target),
                "uniform_gap_hypothesis_H1_H2_satisfied": hyp_ok,
                "target_degeneracy_pattern_preserved": degen_ok,
                "min_empirical_p_i": min_p_emp,
                "min_distinct_empirical_gap": min_gap_emp,
                "stirling_weyl_kappa": kap,
                "stirling_weyl_c0": c0,
                "stirling_weyl_two_term_prediction": asymp_diff,
                "stirling_weyl_unshifted_remainder": rem_unshifted,
                "unshifted_remainder_times_M2_when_H1_H2_valid": (rem_unshifted * M * M) if hyp_ok else None,
                "shifted_vandermonde_correction": delta_vand,
                "shifted_vandermonde_stirling_prediction": shifted_pred,
                "shifted_vandermonde_O_1_over_M2_residual": rem_shifted,
                "shifted_residual_times_M2": rem_shifted * M * M,
                "coadjoint_orbit_real_dim": dim_orb,
                "n_degenerate_pairs": n_deg,
            })

        # Hard checks on asymptotic convergence and O(1/M^2) accuracy at M = 500, 1000, 1920, 2000 (where H1+H2 holds)
        rows_by_M = {r_row["M"]: r_row for r_row in rows}
        r500, r1000, r1920, r2000 = rows_by_M[500], rows_by_M[1000], rows_by_M[1920], rows_by_M[2000]
        _check(all(r_row["uniform_gap_hypothesis_H1_H2_satisfied"] for r_row in (r500, r1000, r1920, r2000)),
               f"Expected (H1)+(H2) to hold at M=500,1000,1920,2000 on {sname}")
        _check(abs(r2000["r_M_minus_S_rel_empirical"]) < 0.025
               and abs(r2000["stirling_weyl_unshifted_remainder"]) < 3e-5,
               f"Asymptotic convergence / Stirling residual check failed on {sname}: {r2000}")

        # Genuine c_0-FREE exact-doubling slope & 3-point Richardson estimator (S1-P2-2):
        # Taking (lam_M, 2*lam_M, 4*lam_M) at M=500 makes p == lam_500/500 identical at M=500, 1000, 2000, so
        # f(M) := M (r_M - S_rel(p)) = kappa(p) ln M + c_0(p) + c_1(p)/M + O(1/M^2) has identical c_0(p) and c_1(p).
        # Hence d_1 = (f(1000)-f(500))/ln(2) and d_2 = (f(2000)-f(1000))/ln(2) eliminate c_0(p), and Richardson
        # kappa_rich = 2*d_2 - d_1 eliminates BOTH c_0(p) and c_1(p)/M to O(1/M^2) without using analytic c_0!
        lam_500_b = tuple(r500["lambda_M"])
        lam_1000_b = tuple(2 * x for x in lam_500_b)
        lam_2000_b = tuple(4 * x for x in lam_500_b)
        sr_b = umegaki_s_rel_uniform([x / 500.0 for x in lam_500_b], N)
        f500 = 500.0 * (-log_schur_weyl_prob(lam_500_b, N)[0] / 500.0 - sr_b)
        f1000 = 1000.0 * (-log_schur_weyl_prob(lam_1000_b, N)[0] / 1000.0 - sr_b)
        f2000 = 2000.0 * (-log_schur_weyl_prob(lam_2000_b, N)[0] / 2000.0 - sr_b)
        kappa_doubling_1000_2000 = (f2000 - f1000) / math.log(2.0)
        kappa_doubling_500_1000 = (f1000 - f500) / math.log(2.0)
        kappa_richardson_c0_free = 2.0 * kappa_doubling_1000_2000 - kappa_doubling_500_1000
        _check(
            abs(kappa_doubling_1000_2000 - r2000["stirling_weyl_kappa"]) < 0.08
            and abs(kappa_richardson_c0_free - r2000["stirling_weyl_kappa"]) < 2e-3,
            f"c_0-free Richardson kappa mismatch on {sname}: 2pt={kappa_doubling_1000_2000}, rich={kappa_richardson_c0_free} vs {r2000['stirling_weyl_kappa']}",
        )

        c0_sub_k_2000 = (2000.0 * r2000["r_M_minus_S_rel_empirical"] - r2000["stirling_weyl_c0"]) / math.log(2000.0)
        _check(abs(c0_sub_k_2000 - r2000["stirling_weyl_kappa"]) < 1e-2,
               f"c0-subtracted kappa check mismatch on {sname}: {c0_sub_k_2000} vs {r2000['stirling_weyl_kappa']}")

        trajectories[sname] = {
            "target_spectrum": probs,
            "S_rel_target": s_target,
            "asymptotic_kappa_lnM_over_M": r2000["stirling_weyl_kappa"],
            "c0_free_doubling_slope_kappa_1000_2000": kappa_doubling_1000_2000,
            "c0_free_richardson_kappa_500_1000_2000": kappa_richardson_c0_free,
            "c0_subtracted_kappa_consistency_at_M2000": c0_sub_k_2000,
            "coadjoint_orbit_real_dim": r2000["coadjoint_orbit_real_dim"],
            "rows": rows,
        }
        print(f"  3B {sname:28s}: S_rel_tgt={s_target:.6f}, kappa={r2000['stirling_weyl_kappa']:+4.1f} "
              f"(c0-free Rich {kappa_richardson_c0_free:+.5f}), |r_2000-S_rel_emp|={abs(r2000['r_M_minus_S_rel_empirical']):.6f}, "
              f"2-term err@2000<={fmt_up(abs(r2000['stirling_weyl_unshifted_remainder']))}")

    # Verify Vandermonde degeneracy-strata jump Delta kappa = 12 between isotropic (+7.5) and nondegenerate (-4.5)
    kappa_iso = trajectories["isotropic_reference_I_over_4"]["asymptotic_kappa_lnM_over_M"]
    kappa_2blk = trajectories["steered_c_1p0"]["asymptotic_kappa_lnM_over_M"]
    kappa_nondeg = trajectories["nondegenerate_45_30_15_10"]["asymptotic_kappa_lnM_over_M"]
    _check(kappa_iso - kappa_nondeg == 12.0 and kappa_iso - kappa_2blk == 8.0,
           "Unexpected Vandermonde degeneracy-strata kappa jump")

    sec["3B_single_axis_asymptotics_and_stirling_weyl_theorem"] = {
        "M_grid": M_grid,
        "stirling_weyl_formula": (
            "Under uniform interiority p_{M,i} >= p_min > 0 (H1) and preserved block-degeneracy pattern with "
            "uniform inter-block spectral gap p_{M,i} - p_{M,j} >= Delta_min > 0 across distinct blocks (H2): "
            "r_M(lam) - S_rel(lam/M || I_N/N) = (kappa(p) ln M + c_0(p)) / M + O(M^{-2}(p_min^{-1} + Delta_min^{-1})), "
            "with kappa(p) = (N^2 - 1)/2 - dim_R(O_p) = 2 n_deg(p) - (N - 1)^2 / 2."
        ),
        "vandermonde_degeneracy_strata_nonuniformity_note": (
            "The O((ln M)/M) coefficient kappa(p) is discontinuous across degeneracy strata (jumping by up to "
            "N(N-1) = 12 at N=4: +7.5 on isotropic [0.25]^4, -0.5 on two-block steered states, and -4.5 on "
            "non-degenerate spectra), while c_0(p) carries logarithmic Vandermonde repulsion -2 ln(p_i - p_j) "
            "approaching degenerate strata. Retaining delta_Vand explicitly restores O(1/(M^2 p_min)) accuracy "
            "uniformly across all interior partitions without any gap assumption."
        ),
        "trajectories": trajectories,
    }

    # ---------------- 3C: Multi-axis product rate function & Paper XXIII thresholds ----------------
    # First-principles derivation of Paper XXIII N = 4 thresholds:
    #   (i)  Fixed-configuration two-axis steered flat collapse vs S^2_4 crossing:
    #          lambda_cross = (E(S^2_4) - E_flat) / S_rel_tot(c_*) = 44.799015434...
    #   (ii) Local pure-a traceless Hessian threshold at S^2_4 (computed via exact 60x60
    #        Daleckii-Krein Hessian of S_pure[D_K[S^2_4] + sum_mu gamma^mu x (L(a_mu)+R(a_mu))],
    #        cross-checked against numerical FD!):
    #          lambda_pure_a = -N * min_eig(H_{aa}^{(traceless)}(S^2_4)) = 45.808158908...
    r4, _ = solve_s2_rstar(N, D2_BASE)
    E_S2_4 = s2_energy_closed(r4, N, D2_BASE)
    x_flat = float(spo.brentq(lambda x: float(pot_V1(x, N, D2_BASE)), 1e-9, 10.0, xtol=1e-16))
    E_flat = 4.0 * N * N * float(pot_V(x_flat, N, D2_BASE))
    c_star = float(spo.brentq(
        lambda c: 8.0 * (c * c + math.log(math.cosh(c)) ** 2) - x_flat, 1e-9, 5.0, xtol=1e-16
    ))
    s_rel_two_axis = 2.0 * (c_star * math.tanh(c_star) - math.log(math.cosh(c_star)))
    lambda_cross = (E_S2_4 - E_flat) / s_rel_two_axis

    J4 = su2_gens(N)
    hs_s2_4 = [r4 * J4[0], r4 * J4[1], r4 * J4[2], np.zeros((N, N), dtype=complex)]
    DK_4 = build_DK(hs_s2_4)
    lam_M4, U_M4 = eigh_checked(DK_4, "DK_S2_4_pure_a")
    basis4 = sun_orthonormal_basis(N)
    Va_list = [np.kron(GAMMAS[mu], anticomm_op(B)) for mu in range(4) for B in basis4]
    H_aa_dk = dk_hessian_from_eigh(lam_M4, U_M4, Va_list, N, D2_BASE, scale=1.0)
    ev_aa, V_aa = np.linalg.eigh(H_aa_dk)
    min_ev_aa = float(ev_aa[0])
    lambda_pure_a = -float(N) * min_ev_aa

    # FD cross-check of the most negative pure-a eigenmode at S^2_4
    v_min_a = V_aa[:, 0]
    nb4 = len(basis4)
    Va_min_M = herm(sum(
        np.kron(GAMMAS[mu], anticomm_op(sum(float(v_min_a[mu * nb4 + p]) * basis4[p] for p in range(nb4))))
        for mu in range(4)
    ))
    D0_4_tot = np.kron(DK_4, np.eye(D_F, dtype=complex))
    Va_min_tot = np.kron(Va_min_M, np.eye(D_F, dtype=complex))
    fd_min_aa, _ = fd_rich_dir_curvature(D0_4_tot, Va_min_tot, N, D2_BASE, eps=1e-4)
    pure_a_fd_err = scaled_err(fd_min_aa, min_ev_aa)
    _check(pure_a_fd_err < 1e-7, f"pure-a min eigenvalue FD mismatch: DK={min_ev_aa}, FD={fd_min_aa}")
    _check(abs(lambda_cross - 44.799015434) < 1e-6 and abs(lambda_pure_a - 45.808158908) < 1e-6,
           f"Paper XXIII threshold mismatch: cross={lambda_cross}, pure_a={lambda_pure_a}")

    # Multi-axis product rate function scan across M in M_grid for:
    #   (a) General 4-axis steered state (c_1, c_2, c_3, c_4) = (1.0, 0.5, 0.25, nondegen)
    #   (b) Exact Paper XXIII two-axis flat collapse state (c_*, -c_*, 0, 0)
    multi_configs = {
        "four_axis_mixed_steered": [
            steered_spectrum(1.0),
            steered_spectrum(0.5),
            steered_spectrum(0.25),
            [0.45, 0.30, 0.15, 0.10],
        ],
        "paper23_two_axis_flat_collapse_c_star": [
            steered_spectrum(c_star),
            steered_spectrum(-c_star),
            [0.25, 0.25, 0.25, 0.25],
            [0.25, 0.25, 0.25, 0.25],
        ],
    }
    multi_rows = {}
    for mname, axes_probs in multi_configs.items():
        s_sum_target = sum(umegaki_s_rel_uniform(p_mu, N) for p_mu in axes_probs)
        if mname == "paper23_two_axis_flat_collapse_c_star":
            _check(abs(s_sum_target - s_rel_two_axis) < 1e-14, "Two-axis S_rel sum mismatch")
        m_scan = []
        for M in M_grid:
            lam_iso = approx_partition([0.25, 0.25, 0.25, 0.25], M)
            r_iso = -log_schur_weyl_prob(lam_iso, N)[0] / float(M)
            lams = [approx_partition(p_mu, M) for p_mu in axes_probs]
            lps = [log_schur_weyl_prob(lm, N)[0] for lm in lams]
            r_prod_M = -sum(lps) / float(M)
            s_sum_emp = sum(umegaki_s_rel_uniform([x / float(M) for x in lm], N) for lm in lams)
            sw_info = [stirling_weyl_two_term(lm, N) for lm in lams]
            hyp_4ax = all(check_spectral_gap_hypotheses(lm, p_mu)[0] for lm, p_mu in zip(lams, axes_probs))
            sw_sum_unshifted = sum(info[2] for info in sw_info)
            sw_sum_shifted = sum(info[4] for info in sw_info)
            sw_rem_unshifted = (r_prod_M - s_sum_emp) - sw_sum_unshifted
            sw_rem_shifted = (r_prod_M - s_sum_emp) - sw_sum_shifted
            m_scan.append({
                "M": M,
                "partitions_4axes": [list(lm) for lm in lams],
                "uniform_gap_hypothesis_H1_H2_all_4axes": hyp_4ax,
                "product_rate_r_M_tot": r_prod_M,
                "excess_rate_minus_4_r_M_isotropic": r_prod_M - 4.0 * r_iso,
                "sum_S_rel_empirical": s_sum_emp,
                "sum_S_rel_target": s_sum_target,
                "r_M_tot_minus_sum_S_rel_empirical": r_prod_M - s_sum_emp,
                "stirling_weyl_4axis_unshifted_prediction": sw_sum_unshifted,
                "stirling_weyl_4axis_unshifted_remainder": sw_rem_unshifted,
                "stirling_weyl_4axis_shifted_vandermonde_prediction": sw_sum_shifted,
                "stirling_weyl_4axis_shifted_O_1_over_M2_residual": sw_rem_shifted,
                "abs_err_vs_target_sum_S_rel": abs(r_prod_M - s_sum_target),
            })
        # Verify exact 4-axis Stirling-Weyl convergence at M = 500, 1000, 1920, 2000 (where H1+H2 holds on all 4 axes)
        m_by_M = {r_m["M"]: r_m for r_m in m_scan}
        _check(all(m_by_M[mv]["uniform_gap_hypothesis_H1_H2_all_4axes"] for mv in (48, 500, 1000, 1920, 2000)),
               f"Expected (H1)+(H2) on all 4 axes at M=48,500,1000,1920,2000 for {mname}")
        d2000 = abs(m_by_M[2000]["r_M_tot_minus_sum_S_rel_empirical"])
        rem500 = abs(m_by_M[500]["stirling_weyl_4axis_unshifted_remainder"])
        rem1000 = abs(m_by_M[1000]["stirling_weyl_4axis_unshifted_remainder"])
        rem2000 = abs(m_by_M[2000]["stirling_weyl_4axis_unshifted_remainder"])
        _check(d2000 < 0.06 and rem2000 < rem1000 < rem500 and rem2000 < 1e-4,
               f"Multi-axis product rate failed convergence check on {mname}: {m_by_M[2000]}")
        multi_rows[mname] = {"sum_S_rel_target": s_sum_target, "scan": m_scan}

    beta_table = {}
    for beta in (1.0, 10.0, 200.0):
        beta_table[f"beta={beta:g}"] = {
            "beta": beta,
            "asymptotic_M_cross_estimate_beta_lambda_cross": beta * lambda_cross,
            "asymptotic_M_cross_3dec_beta_44p799": beta * 44.799,
            "asymptotic_M_cross_ceil_estimate": int(math.ceil(beta * lambda_cross)),
            "asymptotic_M_pure_a_estimate_beta_lambda_pure_a": beta * lambda_pure_a,
            "asymptotic_M_pure_a_3dec_beta_45p808": beta * 45.808,
            "asymptotic_M_pure_a_ceil_estimate": int(math.ceil(beta * lambda_pure_a)),
        }

    # Quantify finite-M subleading behavior with LIKE-FOR-LIKE exact M equiv 0 (mod 4) tracial baselines (S1-P1-6):
    #   (1) Exact integer M/beta = 48.0 > lambda_cross = 44.799015...:
    #       (beta=1, M=48, baseline (12,12,12,12)) vs (beta=40, M=1920, baseline (480,480,480,480)).
    #   (2) Fixed ratio M/beta = 50.0 > lambda_cross:
    #       (beta=0.96, M=48, exact baseline (12,12,12,12)) vs (beta=40, M=2000, exact baseline (500,500,500,500)),
    #       explicitly contrasting (beta=1, M=50) where M != 0 (mod 4) splits the baseline into (13,13,12,12).
    flat_scan_by_M = {row["M"]: row for row in multi_rows["paper23_two_axis_flat_collapse_c_star"]["scan"]}
    _check(
        flat_scan_by_M[48]["uniform_gap_hypothesis_H1_H2_all_4axes"]
        and flat_scan_by_M[1920]["uniform_gap_hypothesis_H1_H2_all_4axes"]
        and flat_scan_by_M[2000]["uniform_gap_hypothesis_H1_H2_all_4axes"]
        and not flat_scan_by_M[50]["uniform_gap_hypothesis_H1_H2_all_4axes"],
        "Expected exact M equiv 0 (mod 4) baselines at M=48,1920,2000 to satisfy (H1)+(H2) and M=50 to split",
    )
    lead_diff_lam48 = (E_flat + 48.0 * s_rel_two_axis) - E_S2_4
    finite_diff_b1_M48 = (E_flat + 48.0 * flat_scan_by_M[48]["excess_rate_minus_4_r_M_isotropic"]) - E_S2_4
    finite_diff_b40_M1920 = (E_flat + 48.0 * flat_scan_by_M[1920]["excess_rate_minus_4_r_M_isotropic"]) - E_S2_4

    lead_diff_lam50 = (E_flat + 50.0 * s_rel_two_axis) - E_S2_4
    finite_diff_b0p96_M48 = (E_flat + 50.0 * flat_scan_by_M[48]["excess_rate_minus_4_r_M_isotropic"]) - E_S2_4
    finite_diff_b40_M2000 = (E_flat + 50.0 * flat_scan_by_M[2000]["excess_rate_minus_4_r_M_isotropic"]) - E_S2_4
    finite_diff_b1_M50_split = (E_flat + 50.0 * flat_scan_by_M[50]["excess_rate_minus_4_r_M_isotropic"]) - E_S2_4
    _check(
        abs(lead_diff_lam48 - 0.169607) < 1e-5
        and abs(lead_diff_lam50 - 0.275579) < 1e-5
        and abs(finite_diff_b1_M48 - (-21.288388)) < 1e-5
        and abs(finite_diff_b40_M1920 - (-1.707191)) < 1e-5
        and abs(finite_diff_b0p96_M48 - (-22.076499)) < 1e-5
        and abs(finite_diff_b40_M2000 - (-1.599262)) < 1e-5
        and abs(finite_diff_b1_M50_split - (-13.525681)) < 1e-5,
        "Finite-copy Schur-Weyl subleading sign-reversal energy differences regressed",
    )

    sec["3C_multi_axis_product_rate_and_copy_thresholds"] = {
        "reservoir_modelling_assumption": (
            "Explicit Assumption (not derived from S_pure): each steered modular spectrum spec(rho'_mu) is modelled "
            "as the empirical partition p_{M,mu} = lambda_{M,mu} / M of an independent M-copy auxiliary reservoir "
            "(C^N)^{x M} in the tracial reference state (I_N / N)^{x M}. Because the reference state is tracial, "
            "S_rel(rho'_mu || I_N/N) = ln N - S(rho'_mu); non-commuting reference states are not tested."
        ),
        "boltzmann_measure_identification": (
            "Under the Reservoir Assumption, exp(-beta S_pure) * prod_{mu=1}^4 P_M(lambda_{M,mu}) = "
            "exp(-beta [ S_pure + (M / beta) sum_{mu=1}^4 S_rel(rho'_mu || I_N/N) + O((ln M) / beta) ]), "
            "identifying lambda_ent = M / beta in the leading-order asymptotic limit M -> inf, beta -> inf "
            "at fixed M / beta (with strata-dependent O((ln M)/beta) Vandermonde subleading terms)."
        ),
        "N": N,
        "E_S2_4": E_S2_4,
        "r_star_S2_4": r4,
        "x_star_flat": x_flat,
        "E_flat_two_axis": E_flat,
        "c_star_two_axis": c_star,
        "S_rel_tot_two_axis": s_rel_two_axis,
        "lambda_cross_exact": lambda_cross,
        "lambda_cross_rounded_3dec": round(lambda_cross, 3),
        "min_eig_H_aa_traceless_S2_4_dk": min_ev_aa,
        "min_eig_H_aa_traceless_S2_4_fd": fd_min_aa,
        "pure_a_dk_vs_fd_scaled_err": pure_a_fd_err,
        "lambda_pure_a_exact": lambda_pure_a,
        "lambda_pure_a_rounded_3dec": round(lambda_pure_a, 3),
        "paper23_coupled_schur_threshold_ref": "Paper XXIII, Section 3.2, Proposition 3.2 (estimated ~32292.48)",
        "leading_asymptotic_copy_number_estimates_by_beta": beta_table,
        "finite_M_subleading_comparison_exact_mod4_M_over_beta_48": {
            "isotropic_baseline_M48": [12, 12, 12, 12],
            "isotropic_baseline_M1920": [480, 480, 480, 480],
            "leading_asymptotic_E_flat_plus_48_Srel_minus_E_S2_4": lead_diff_lam48,
            "exact_excess_schur_weyl_diff_beta1_M48": finite_diff_b1_M48,
            "exact_excess_schur_weyl_diff_beta40_M1920": finite_diff_b40_M1920,
            "note": (
                f"Like-for-like M equiv 0 (mod 4) comparison at M/beta = 48 > 44.799: leading continuum functional "
                f"gives {lead_diff_lam48:+.4f}, whereas exact Schur-Weyl subleading O((ln M)/beta) terms give "
                f"{finite_diff_b1_M48:+.3f} at (beta=1, M=48, baseline (12)^4) and {finite_diff_b40_M1920:+.3f} at "
                f"(beta=40, M=1920, baseline (480)^4)."
            ),
        },
        "finite_M_subleading_comparison_at_M_over_beta_50": {
            "isotropic_baseline_M48_exact": [12, 12, 12, 12],
            "isotropic_baseline_M2000_exact": [500, 500, 500, 500],
            "split_rounding_baseline_M50_H2_false": [13, 13, 12, 12],
            "leading_asymptotic_E_flat_plus_50_Srel_minus_E_S2_4": lead_diff_lam50,
            "exact_excess_schur_weyl_diff_beta0p96_M48": finite_diff_b0p96_M48,
            "exact_excess_schur_weyl_diff_beta40_M2000": finite_diff_b40_M2000,
            "split_baseline_excess_schur_weyl_diff_beta1_M50": finite_diff_b1_M50_split,
            "note": (
                f"At M/beta = 50 (leading continuum difference {lead_diff_lam50:+.4f}), like-for-like exact "
                f"M equiv 0 (mod 4) tracial baselines give {finite_diff_b0p96_M48:+.3f} at (beta=0.96, M=48, (12)^4) "
                f"and {finite_diff_b40_M2000:+.3f} at (beta=40, M=2000, (500)^4); using M=50 (beta=1) splits the "
                f"baseline into (13,13,12,12) (kappa=-0.5 instead of +7.5, H2 false), yielding {finite_diff_b1_M50_split:+.3f}."
            ),
        },
        "scope_note": (
            "Leading-order asymptotic scope ONLY under the Reservoir Assumption: M_cross ~ beta * 44.799015... and "
            "M_pure_a ~ beta * 45.808159... translate Paper XXIII's continuum couplings into copy-number estimates "
            "in the joint M, beta -> inf (fixed M/beta) regime; exact finite-M energy-crossing or discrete-partition "
            "Hessian stability guarantees are NOT claimed and fail at small beta. Moreover, as in Paper XXIII "
            "Section 3.2 (Proposition 3.2), lambda_cross is only a fixed-configuration crossing lower bound and "
            "lambda_pure_a = -N * lambda_min(H_{aa}^{tr}) freezes h (coupled (H', h) Schur stability requires ~32292.48)."
        ),
        "multi_axis_scans": multi_rows,
    }
    print(f"  3C multi-axis Sanov -> asymptotic lambda_ent = M/beta: lambda_cross={lambda_cross:.6f} (M_cross ~ 44.799*beta), "
          f"lambda_pure_a={lambda_pure_a:.6f} (M_pure_a ~ 45.808*beta, DK vs FD err<={fmt_up(pure_a_fd_err)})")
    results["section_3_theorem_2_3_quantum_sanov_umegaki"] = sec


# ===========================================================================
# Main entry point
# ===========================================================================
def main():
    t_start = time.time()
    results = {
        "script": SCRIPT_NAME,
        "parameters": {
            "alpha": ALPHA,
            "cF": CF,
            "d2_baseline": D2_BASE,
            "d_F": D_F,
            "internal_algebra": "A_F = M_2(C), SU(2) generators T^a = sigma_a / 2, Tr(T^a T^b) / d_F = (1/4) delta_{ab}",
            "action_S_tot": "(1/d_F) * [ Tr(D^2 exp(alpha D^2))/(4N) - (cF/4) ln det(D^2 + d2 I) ]",
        },
    }

    t0 = time.time()
    run_self_checks(results)
    t_self = time.time() - t0

    t0 = time.time()
    bg = run_section_1_internal_ym(results)
    t_sec1 = time.time() - t0

    t0 = time.time()
    run_section_2_left_only_dichotomy(results, bg)
    t_sec2 = time.time() - t0

    t0 = time.time()
    run_section_3_quantum_sanov(results)
    t_sec3 = time.time() - t0

    _check(_GUARD["activations"] == 0, f"Overflow guard activated {_GUARD['activations']} times")
    _check(_SVD_GESVD_FALLBACKS[0] == 0, f"Unexpected SVD gesvd fallback activations: {_SVD_GESVD_FALLBACKS[0]}")
    max_exp_up = fmt_up(_GUARD["max_exponent"])
    results["overflow_guard"] = {
        "U_MAX": U_MAX,
        "extension": "C^2 Taylor extension exp_c2(u) = exp(U_MAX)*(1 + du + du^2/2) across V, V', V''",
        "max_exponent_seen": float(_GUARD["max_exponent"]),
        "activations": int(_GUARD["activations"]),
        "svd_gesvd_fallbacks": int(_SVD_GESVD_FALLBACKS[0]),
    }
    summary_gates = {
        "zero_overflow_guard_activations": (_GUARD["activations"] == 0),
        "zero_svd_gesvd_fallbacks": (_SVD_GESVD_FALLBACKS[0] == 0),
        "vad_all_tested_backgrounds_tachyon_free": all(
            results["section_1_theorem_2_1a_internal_ym_stability"]["1C_vad_hessian_spectra"][k]["n_neg"] == 0
            for k in (
                "S2_3_tangential_mu123",
                "S2_3_full4D_mu1234",
                "S2_4_tangential_mu123",
                "S2_4_full4D_mu1234",
                "PhaseIII_N5_full4D_mu1234",
                "PhaseIII_N6_full4D_mu1234",
            )
        ),
        "vl_deconfounded_dichotomy_verified": (
            results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["S2_3_tangential_mu123"]["n_neg"] == 0
            and results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["S2_4_tangential_mu123"]["n_neg"] == 0
            and results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["S2_3_full4D_mu1234"]["n_neg"] == 3
            and results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["S2_4_full4D_mu1234"]["n_neg"] == 8
            and results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["PhaseIII_N5_restricted_mu123"]["n_neg"] == 7
            and results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["PhaseIII_N5_full4D_mu1234"]["n_neg"] == 8
            and results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]["PhaseIII_N6_full4D_mu1234"]["n_neg"] == 9
        ),
        "all_expected_collection_sizes_populated": (
            len(results["section_1_theorem_2_1a_internal_ym_stability"]["1A_constant_color_shift_decoupling_and_all_orders_kernel"]["by_N"]) == 4
            and len(results["section_1_theorem_2_1a_internal_ym_stability"]["1C_vad_hessian_spectra"]) == 10
            and len(results["section_2_theorem_2_1b_left_only_chiral_dichotomy"]["2B_vl_hessian_and_pure_gauge_identity"]) == 11
            and len(results["section_3_theorem_2_3_quantum_sanov_umegaki"]["3B_single_axis_asymptotics_and_stirling_weyl_theorem"]["trajectories"]) == 4
            and all(
                len(tr["rows"]) == 10
                for tr in results["section_3_theorem_2_3_quantum_sanov_umegaki"]["3B_single_axis_asymptotics_and_stirling_weyl_theorem"]["trajectories"].values()
            )
            and len(results["section_3_theorem_2_3_quantum_sanov_umegaki"]["3C_multi_axis_product_rate_and_copy_thresholds"]["multi_axis_scans"]) == 2
        ),
        "vad_pseudo_goldstone_quartic_lift_and_nonclosure_verified": (
            results["section_1_theorem_2_1a_internal_ym_stability"]["1D_pseudo_goldstone_quartic_lifting_and_gauge_nonclosure"]["sampled_S32_bfgs_min_schur_dS_over_eps4_at_0p05"] > 0.60
            and results["section_1_theorem_2_1a_internal_ym_stability"]["1D_pseudo_goldstone_quartic_lifting_and_gauge_nonclosure"]["nonabelian_gauge_nonclosure_S2_3_x_C2"]["comm_adJ1xT1_adJ2xT2_leakage_frob"] > 2.0
            and results["section_1_theorem_2_1a_internal_ym_stability"]["1D_pseudo_goldstone_quartic_lifting_and_gauge_nonclosure"]["nonabelian_gauge_nonclosure_S2_3_x_C2"]["comm_adJ1xT1_adJ2xT1_singlet_leakage_frob"] > 1.0
        ),
        "runtime_checks_positive": (_N_CHECKS[0] > 0),
    }
    all_passed = bool(all(summary_gates.values()))
    _check(all_passed, f"Summary gate failed: {summary_gates}")
    cleaned = _clean(results)
    # Include the final ASCII/LF payload check in the count so JSON and stdout report the exact same integer
    final_check_count = int(_N_CHECKS[0]) + 1
    cleaned["verification_summary"] = {
        "summary_gates": summary_gates,
        "all_checks_passed": all_passed,
        "total_runtime_checks_executed": final_check_count,
    }

    out_path = pathlib.Path(__file__).resolve().parent / OUT_NAME
    payload = json.dumps(cleaned, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    _check(all(ord(ch) < 128 for ch in payload) and "\r" not in payload, "JSON payload violates 7-bit ASCII / LF")
    if _N_CHECKS[0] != final_check_count:
        raise RuntimeError(f"Check count mismatch: recorded {final_check_count} vs actual {_N_CHECKS[0]}")
    with open(out_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(payload)

    t_tot = time.time() - t_start
    print("=== TIMINGS (stdout only; excluded from JSON for byte-for-byte reproducibility) ===")
    print(f"  self_checks={t_self:.2f}s, section_1={t_sec1:.2f}s, section_2={t_sec2:.2f}s, "
          f"section_3={t_sec3:.2f}s, total={t_tot:.2f}s")
    print(f"  overflow_guard: activations={_GUARD['activations']}, max_alpha_x<={max_exp_up} (< {U_MAX})")
    print(f"ALL {_N_CHECKS[0]} CHECKS PASSED -> {out_path.name}")


if __name__ == "__main__":
    main()
