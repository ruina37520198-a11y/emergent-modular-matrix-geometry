#!/usr/bin/env python3
r"""
Paper XXIV (Part III, Monograph 4) -- Ancillary Verification Script 3:
Matter-Coupled Gravitational Backreaction, Restricted Radial-Ansatz Contraction
& Exact Coupled Virial Identity, Connes Proper-Distance Stretching, Compact
Revival-Peak Propagation (Raw vs. Radius-Normalized t * R_bar), and O(eps^2)
Transverse l = 2 Quadrupole Deformation Wavefront Entanglement & Radius-Matched Control.

Conventions (identical to Papers XXII and XXIII):
  - k = 2 modular register, Jordan-Wigner Clifford generators
      gamma^1..4 = (sx x I2, sy x I2, sz x sx, sz x sy),
      gamma_5    = sz x sz = diag(+1, -1, -1, +1),
      Gamma^mu   = i gamma^mu gamma_5  (Hermitian, Clifford, {Gamma^mu, gamma_5} = 0).
  - Hilbert space H_M = C^4 x M_N(C), row-major vec(X) indexed by (s, i, j):
      L(a) = a x I_N,  R(b) = I_N x b^T,  ad_h = L(h) - R(h),
      D_K(h) = sum_{mu=1}^4 Gamma^mu x ad_{h_mu},  pi(a) = I_4 x a x I_N.
  - Pure spectral action at baseline (alpha, cF, d2) = (1.0, 0.25, 0.005):
      S_pure[D_K(h)] = Tr(D_K^2 exp(alpha D_K^2)) / (4 N)
                       - (cF / 4) ln det(D_K^2 + d2 I),
    with C^2-consistent Taylor overflow extension exp_c2(u) above U_MAX = 200.0
    across V, V', V'' and strict runtime check overflow_guard_activations == 0.

Deterministic (NumPy/SciPy only, zero PyTorch, single-threaded BLAS, fixed seeds).
Every runtime check uses _check(...) raising RuntimeError and remains active under
`python -O -B -W error`. No wall-clock timing fields are written to the JSON output
so clean-%TEMP% reruns reproduce `gravitational_backreaction_and_shear_focusing_results.json`
byte-for-byte.

Scope verified:
  1. Theorem 5.1(a)-(c) (Matter Variance Identity, Gauge-Projected Linear Response,
     Restricted Radial-Ansatz Contraction, and Exact Coupled Virial Identity):
       S_coupled[h; g_m] = S_pure[D_K(h)] + g_m <Phi_src | D_K(h)^2 | Phi_src>,
       |Phi_src> = chi_0 x P_src  (||Phi_src|| = 1, g_m >= 0).
     - (a) Exact analytic gradients of S_pure (via 2N^2 chirality block) and
       E_matter(h) = ||D_K(h) Phi_src||^2 = sum_mu ||[h_mu, P_src]||_F^2,
       cross-checked against direct 4N^2 operator evaluation (< 1e-13) and
       central finite differences (< 1e-8).
     - (b) Exact analytic Daleckii-Krein Frobenius Hessian H_F(x*) (cross-checked
       against central FD to < 1e-6), pseudoinverse H_F^+, symmetry tangent space
       (rank 22 -> 42 positive physical modes on S^2_4; rank 45 -> 99 positive
       physical modes on Phase III N = 6, seed = 11), full-operator equivalence
       H_F^+ == Q_phys H_phys^{-1} Q_phys^T, unconstrained C^2-branch linear
       response when Q_sym^T nabla_F E_matter(h*) = 0 (S^2_4 point source and
       Phase III N = 6 rank-1 equatorial min-variance coherent state), and
       orbit-constrained physical-slice IFT linear response when
       Q_sym^T nabla_F E_matter(h*) != 0 (two-source D_{2d}-paired h_3-even
       equatorial control, recording ||Q_sym^T nabla_F E_matter||_2 and
       ||Q_sym^T nabla_F S_coupled||_2 explicitly).
     - (c) Restricted 1-parameter radial-ansatz contraction delta s_breath < 0
       and exact coupled virial identity
       d/ds S_pure[D_K[e^s h(g_m)]]|_{s=0} = -2 g_m E_matter(h(g_m)) <= 0
       (strictly < 0 whenever g_m E_matter(h(g_m)) > 0, and = 0 when g_m E_matter = 0)
       verified across all unconstrained stationary points and the h = 0 boundary case.

  2. Section 5.1 Nonlinear Backreaction Scans (g_m in {0.0, 0.05, 0.15, 0.30}):
     - Warm-started Frobenius-continuation gauge on S^2_4 (equatorial point source
       +e_1 with computed per-axis Tr(h_mu(0) dh_mu) diagnostics and genuine two-leg
       meridional sum d_D(N,src) + d_D(src,S), plus azimuthally symmetric equatorial
       belt control P_belt) and Phase III N = 6 (unconstrained min-variance equatorial
       coherent state reporting both fixed-baseline pole-projector and moving h_3(g_m)
       continuation-frame spectral-pole Connes distances alongside deformed Gram
       2nd/3rd eigenvalue degeneracy diagnostics, plus companion (2,3)-plane
       Kramers-doublet orbit-constrained physical-slice scan reporting explicit
       baseline and g_m > 0 ||Q_sym^T nabla_F S_coupled||_2 projections).
     - Compact-geometry revival-peak arrival times t_k reported alongside
       radius-normalized t_k * R_bar(g_m) and t_k / d_D(N,S), distinguishing
       trivial 1/R_bar breathing dilation on the S^2_4 point source (where
       t_k * R_bar slightly advances by -0.19% / -0.24%) from genuine excess
       delay beyond radial dilation on the S^2_4 belt and Phase III N = 6.

  3. Proposition 5.2 (O(eps^2) Transverse l = 2 Quadrupole Deformation Wavefront
     Entanglement, Exact Antipodal Distance Invariance, & Radius-Matched Control, N >= 3):
     - Unit-radius S^2_N for N >= 3 (evaluated on S^2_6 and S^2_8; h_a = J_a,
       h_4 = eps Y_{2,0}, ||Y_{2,0}||_F = 1), exact antipodal Connes-distance
       invariance d_eps(0, pi) = d_0(0, pi) cross-checked by fp64 primal-dual SDP
       enclosures across all eps in {0.05, 0.10, 0.20, 0.40}, reflection symmetry
       S_vN(-eps) == S_vN(+eps), per-t full-rank positivity rho_L(t; eps) > 0,
       quadratic O(eps^2) wavefront broadening Delta S_vN > 0, Delta A_eff > 0,
       and monotone defocusing P_1(eps) < P_1(0).
     - Radius-matched (Tr(R^2)/N-preserving) control h_{1..3} = c(eps) J_{1..3},
       h_4 = eps Y_{2,0} with c(eps) = sqrt(1 - eps^2/(N R2_mean_0)) > 0
       (|eps| < sqrt(N R2_mean_0)) verifying exact d_eps^{rm}(0, pi) = d_0(0, pi)/c(eps)
       and isolating genuine anisotropic quadrupole broadening/defocusing from the
       +eps^2/N radial trace shift, plus source-dependent Delta P_1 comparison across
       all four matter scans.
"""

import os

for _env_key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import decimal
import json
import math
import pathlib
import time

import numpy as np
import scipy.linalg as la
import scipy.optimize as spo

SCRIPT_NAME = "verify_gravitational_backreaction_and_shear_focusing.py"
OUT_NAME = "gravitational_backreaction_and_shear_focusing_results.json"

ALPHA = 1.0
CF = 0.25
D2 = 0.005
U_MAX = 200.0
SPIN_DIM = 4

I2 = np.eye(2, dtype=complex)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
G1 = np.kron(SX, I2)
G2 = np.kron(SY, I2)
G3 = np.kron(SZ, SX)
G4 = np.kron(SZ, SY)
G5 = np.kron(SZ, SZ)
GAMMAS = [G1, G2, G3, G4]
AXIALS = [1.0j * g @ G5 for g in GAMMAS]

PIDX = (0, 3)
MIDX = (1, 2)
GPM = np.array([A[np.ix_(PIDX, MIDX)] for A in AXIALS])

CHI0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)

_CHECK_COUNT = [0]
_OVERFLOW_GUARD = {"activations": 0, "max_u_seen": 0.0}


def _check(cond, msg):
    _CHECK_COUNT[0] += 1
    if not bool(cond):
        raise RuntimeError("VERIFICATION FAILED: " + str(msg))


_DEC_CEIL_CTX = decimal.Context(prec=3, rounding=decimal.ROUND_CEILING)


def fmt_up(x):
    """Exact decimal outward-rounded (ROUND_CEILING, 3 sig figs) scientific bound >= exact |x|."""
    v = abs(float(x))
    _check(math.isfinite(v), "fmt_up received non-finite value: %r" % (x,))
    if v == 0.0:
        return "0.00e+00"
    d_exact = decimal.Decimal.from_float(v)
    d_up = _DEC_CEIL_CTX.create_decimal(d_exact)
    exp10 = int(d_up.adjusted())
    mant = d_up.scaleb(-exp10)
    s = format(mant, ".2f") + ("e%+03d" % exp10)
    if decimal.Decimal(s) < d_exact:
        d_up = _DEC_CEIL_CTX.next_plus(d_up)
        exp10 = int(d_up.adjusted())
        mant = d_up.scaleb(-exp10)
        s = format(mant, ".2f") + ("e%+03d" % exp10)
    _check(decimal.Decimal(s) >= d_exact, "fmt_up exact decimal outward-rounding invariant failed")
    return s


def herm(a):
    a = np.asarray(a, dtype=complex)
    return 0.5 * (a + a.conj().T)


def fro(a):
    return float(np.linalg.norm(a))


def opnorm(a):
    a = np.asarray(a)
    if a.size == 0:
        return 0.0
    return float(la.svdvals(a)[0])


def fix_phase(v):
    v = np.asarray(v, dtype=complex)
    k = int(np.argmax(np.abs(v)))
    v = v * (abs(v[k]) / v[k])
    return v / la.norm(v)


def proj(v):
    v = np.asarray(v, dtype=complex)
    return np.outer(v, v.conj())


def left_op(a):
    n = a.shape[0]
    return np.kron(a, np.eye(n, dtype=complex))


def right_op(b):
    n = b.shape[0]
    return np.kron(np.eye(n, dtype=complex), b.T)


def ad_op(h):
    return left_op(h) - right_op(h)


def build_dk(hs):
    n = hs[0].shape[0]
    d = np.zeros((SPIN_DIM * n * n, SPIN_DIM * n * n), dtype=complex)
    for mu in range(4):
        d = d + np.kron(AXIALS[mu], ad_op(hs[mu]))
    return herm(d)


def reduced_commutator(hs, a):
    n = hs[0].shape[0]
    out = np.zeros((SPIN_DIM * n, SPIN_DIM * n), dtype=complex)
    for mu in range(4):
        out = out + np.kron(AXIALS[mu], hs[mu] @ a - a @ hs[mu])
    return out


def lipschitz(hs, a):
    return opnorm(reduced_commutator(hs, a))


# ---------------------------------------------------------------------------
# C^2-consistent overflow guard exp_c2(u) across V, V', V'' above U_MAX = 200
# ---------------------------------------------------------------------------
def exp_c2_pure(u):
    """C^2 Taylor extension of exp(u) above u = U_MAX (does not touch global counter)."""
    u_arr = np.asarray(u, dtype=float)
    act = u_arr > U_MAX
    ec = np.exp(np.minimum(u_arr, U_MAX))
    if not bool(np.any(act)):
        return ec, ec, ec, 0
    du = np.where(act, u_arr - U_MAX, 0.0)
    e0 = np.where(act, ec * (1.0 + du + 0.5 * du * du), ec)
    e1 = np.where(act, ec * (1.0 + du), ec)
    return e0, e1, ec, int(np.count_nonzero(act))


def exp_c2(u):
    """Production exp_c2(u): records max exponent and counts any activation u > U_MAX."""
    u_arr = np.asarray(u, dtype=float)
    if u_arr.size > 0:
        umax = float(np.max(u_arr))
        if umax > _OVERFLOW_GUARD["max_u_seen"]:
            _OVERFLOW_GUARD["max_u_seen"] = umax
    e0, e1, e2, nact = exp_c2_pure(u_arr)
    _OVERFLOW_GUARD["activations"] += nact
    return e0, e1, e2


def _pot_from_exp(x_arr, n_dim, e0, e1, e2):
    v0 = x_arr * e0 / (4.0 * n_dim) - (CF / 4.0) * np.log(x_arr + D2)
    v1 = (e0 + ALPHA * x_arr * e1) / (4.0 * n_dim) - (CF / 4.0) / (x_arr + D2)
    v2 = (2.0 * ALPHA * e1 + ALPHA * ALPHA * x_arr * e2) / (4.0 * n_dim) + (CF / 4.0) / ((x_arr + D2) ** 2)
    return v0, v1, v2


def pot_V_all(x, n_dim):
    x_arr = np.asarray(x, dtype=float)
    e0, e1, e2 = exp_c2(ALPHA * x_arr)
    return _pot_from_exp(x_arr, n_dim, e0, e1, e2)


def verify_exp_c2_self_test():
    """Verify exact C^2 knot continuity at u = U_MAX and derivative consistency above U_MAX."""
    n_test = 4
    x_knot = U_MAX / ALPHA
    eps_k = 1e-7
    pts = np.array([x_knot - eps_k, x_knot, x_knot + eps_k])
    e0, e1, e2, nact = exp_c2_pure(ALPHA * pts)
    _check(nact == 1, "exp_c2_pure knot activation count mismatch")
    v0, v1, v2 = _pot_from_exp(pts, n_test, e0, e1, e2)
    rel_j0 = abs(float(v0[2] - v0[0])) / max(1.0, abs(float(v0[1])))
    rel_j1 = abs(float(v1[2] - v1[0])) / max(1.0, abs(float(v1[1])))
    rel_j2 = abs(float(v2[2] - v2[0])) / max(1.0, abs(float(v2[1])))
    _check(rel_j0 < 1e-6 and rel_j1 < 1e-6 and rel_j2 < 1e-6, "exp_c2 not C^2 continuous at U_MAX")

    # Above-knot 4th-order central-FD consistency at u = 205.0 (exact on cubic polynomial part)
    x_hi = 205.0 / ALPHA
    h_hi = 1e-2
    pts_hi = np.array([x_hi - 2.0 * h_hi, x_hi - h_hi, x_hi, x_hi + h_hi, x_hi + 2.0 * h_hi])
    eh0, eh1, eh2, nact_hi = exp_c2_pure(ALPHA * pts_hi)
    _check(nact_hi == 5, "exp_c2_pure high-point activation count mismatch")
    vh0, vh1, vh2 = _pot_from_exp(pts_hi, n_test, eh0, eh1, eh2)
    fd_v1 = float(vh0[0] - 8.0 * vh0[1] + 8.0 * vh0[3] - vh0[4]) / (12.0 * h_hi)
    fd_v2 = float(vh1[0] - 8.0 * vh1[1] + 8.0 * vh1[3] - vh1[4]) / (12.0 * h_hi)
    rel_v1 = abs(fd_v1 - float(vh1[2])) / abs(float(vh1[2]))
    rel_v2 = abs(fd_v2 - float(vh2[2])) / abs(float(vh2[2]))
    _check(rel_v1 < 1e-11 and rel_v2 < 1e-11, "exp_c2 V, V', V'' mutually inconsistent above U_MAX")
    return {
        "u_max_threshold": U_MAX,
        "knot_jump_rel_V": rel_j0,
        "knot_jump_rel_V1": rel_j1,
        "knot_jump_rel_V2": rel_j2,
        "above_knot_u205_fd_rel_err_V1": rel_v1,
        "above_knot_u205_fd_rel_err_V2": rel_v2,
    }


# ---------------------------------------------------------------------------
# SU(2) fuzzy sphere S^2_N, Packer, chirality-block S_pure, and E_matter
# ---------------------------------------------------------------------------
def su2_gens(n):
    j = 0.5 * (n - 1)
    m = np.arange(j, -j - 1, -1)
    jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1)
    return [
        (0.5 * (jp + jp.T)).astype(complex),
        (-0.5j * (jp - jp.T)).astype(complex),
        np.diag(m).astype(complex),
        np.zeros((n, n), dtype=complex),
    ]


def y20_unit_frob(n):
    _check(
        int(n) >= 3,
        "Unit-Frobenius l = 2 quadrupole Y_{2,0} requires N >= 3 (at N = 2, 3 J_3^2 - j(j+1) I_2 == 0)",
    )
    gens = su2_gens(n)
    j = 0.5 * (n - 1)
    y = herm(3.0 * (gens[2] @ gens[2]) - j * (j + 1) * np.eye(n, dtype=complex))
    _check(abs(float(np.trace(y).real)) < 1e-12, "Y_{2,0} not traceless")
    nrm = fro(y)
    _check(nrm > 1e-14, "Y_{2,0} norm vanished at N=%d" % int(n))
    y = y / nrm
    _check(abs(fro(y) - 1.0) < 1e-14, "Y_{2,0} not unit Frobenius norm")
    return y


def s2_unit_spectrum(n):
    vals = [0.0]
    mults = [4.0]
    for l in range(1, n):
        vals.extend([float(l * l), float((l + 1) * (l + 1))])
        mults.extend([2.0 * (2 * l + 2), 2.0 * (2 * l)])
    return np.array(vals), np.array(mults)


def s2_energy(r, n):
    vals, mults = s2_unit_spectrum(n)
    v0, _, _ = pot_V_all(r * r * vals, n)
    return float(np.sum(mults * v0))


def s2_radial_force(r, n):
    vals, mults = s2_unit_spectrum(n)
    _, v1, _ = pot_V_all(r * r * vals, n)
    return float(np.sum(mults * vals * v1))


def s2_rstar(n):
    a, b = 0.05 / n, 6.0 / n
    fa, fb = s2_radial_force(a, n), s2_radial_force(b, n)
    _check(fa < 0.0 < fb, "s2_rstar bracket failed at N=%d" % n)
    r = float(spo.brentq(s2_radial_force, a, b, args=(n,), xtol=1e-16, maxiter=500))
    _check(abs(s2_radial_force(r, n)) < 1e-13, "s2_rstar residual too large at N=%d" % n)
    return r


class Packer:
    """Packed real coordinates for 4 Hermitian N x N matrices with Frobenius weights (1 diag, 2 off-diag)."""

    def __init__(self, n):
        self.N = int(n)
        self.blk = self.N * self.N
        self.ncoord = 4 * self.blk
        self.di = np.arange(self.N)
        self.iu, self.ju = np.triu_indices(self.N, 1)
        self.nup = self.N * (self.N - 1) // 2
        w1 = np.concatenate([np.ones(self.N), 2.0 * np.ones(2 * self.nup)])
        self.w = np.tile(w1, 4)
        self.sw = np.sqrt(self.w)
        self.eye = np.eye(self.N, dtype=complex)

    def unpack(self, x):
        n = self.N
        X = np.asarray(x, dtype=float).reshape(4, self.blk)
        H = np.zeros((4, n, n), dtype=complex)
        H[:, self.di, self.di] = X[:, :n]
        off = X[:, n::2] + 1.0j * X[:, n + 1::2]
        H[:, self.iu, self.ju] = off
        H[:, self.ju, self.iu] = np.conj(off)
        return [H[mu] for mu in range(4)]

    def pack(self, hs):
        n = self.N
        out = np.empty((4, self.blk), dtype=float)
        for mu in range(4):
            h = hs[mu]
            out[mu, :n] = h[self.di, self.di].real
            off = h[self.iu, self.ju]
            out[mu, n::2] = off.real
            out[mu, n + 1::2] = off.imag
        return out.ravel()

    def pack_grad(self, ghs):
        n = self.N
        out = np.empty((4, self.blk), dtype=float)
        for mu in range(4):
            g = ghs[mu]
            out[mu, :n] = g[self.di, self.di].real
            off = g[self.iu, self.ju]
            out[mu, n::2] = 2.0 * off.real
            out[mu, n + 1::2] = 2.0 * off.imag
        return out.ravel()


def chiral_block(hs):
    """2N^2 x 2N^2 chirality block B with D_K = [[0, B], [B^dag, 0]] in the gamma_5 eigenbasis."""
    n = hs[0].shape[0]
    H = np.asarray(hs, dtype=complex)
    I = np.eye(n, dtype=complex)
    HT = np.transpose(H, (0, 2, 1))
    K = (
        H[:, :, None, :, None] * I[None, None, :, None, :]
        - I[None, :, None, :, None] * HT[:, None, :, None, :]
    ).reshape(4, n * n, n * n)
    return np.einsum("mst,mab->satb", GPM, K).reshape(2 * n * n, 2 * n * n)


def _svd_robust(b_mat):
    try:
        return np.linalg.svd(b_mat)
    except np.linalg.LinAlgError:
        return la.svd(b_mat, lapack_driver="gesvd")


def pure_block_eg(x, packer):
    """Exact S_pure[D_K(h)] and analytic gradient nabla_x S_pure via 2N^2 chirality block."""
    n = packer.N
    hs = packer.unpack(x)
    b_mat = chiral_block(hs)
    u_mat, s_vals, vh_mat = _svd_robust(b_mat)
    w = s_vals * s_vals
    v0, v1, _ = pot_V_all(w, n)
    energy = 2.0 * float(np.sum(v0))
    # dS/dB* = U (2 s V'(s^2)) V^dag; contract directly with GPM* without 4N^2 padding
    x_mat = ((u_mat * (2.0 * s_vals * v1)) @ vh_mat).reshape(2, n * n, 2, n * n)
    z_op = np.einsum("mst,satb->mab", np.conj(GPM), x_mat)
    m_op = (z_op + np.conj(np.transpose(z_op, (0, 2, 1)))).reshape(4, n, n, n, n)
    ghs = [
        herm(np.einsum("abcb->ac", m_op[mu]) - np.einsum("abad->bd", m_op[mu]).T)
        for mu in range(4)
    ]
    return energy, packer.pack_grad(ghs)


def pure_full_eg(x, packer):
    """Full 4N^2 x 4N^2 reference evaluation of S_pure and nabla_x S_pure."""
    n = packer.N
    hs = packer.unpack(x)
    d_mat = build_dk(hs)
    ev, u_mat = la.eigh(d_mat)
    e2 = ev * ev
    v0, v1, _ = pot_V_all(e2, n)
    energy = float(np.sum(v0))
    g_d = (u_mat * (2.0 * ev * v1)) @ u_mat.conj().T
    g4 = g_d.reshape(4, n, n, 4, n, n)
    ghs = []
    for mu in range(4):
        m_mu = np.einsum("sabtcd,ts->abcd", g4, AXIALS[mu])
        g_h = np.einsum("abcb->ac", m_mu) - np.einsum("abad->bd", m_mu).T
        ghs.append(herm(g_h))
    return energy, packer.pack_grad(ghs)


def make_phi_src(p_src):
    """Normalized matter state |Phi_src> = chi_0 x P_src in C^4 x M_N(C)."""
    p_mat = herm(p_src)
    nrm = fro(p_mat)
    _check(nrm > 1e-14, "make_phi_src received zero matrix")
    p_unit = p_mat / nrm
    phi = np.einsum("s,ij->sij", CHI0, p_unit)
    _check(abs(fro(phi) - 1.0) < 1e-14, "Phi_src normalization failed")
    return phi, p_unit


def matter_eg(x, packer, phi_src):
    """Exact E_matter(h) = ||D_K(h) Phi_src||^2 and analytic gradient nabla_x E_matter(h)."""
    hs = packer.unpack(x)
    psi = np.zeros_like(phi_src, dtype=complex)
    for mu in range(4):
        h = hs[mu]
        comm = np.matmul(h[None, :, :], phi_src) - np.matmul(phi_src, h[None, :, :])
        psi = psi + np.einsum("st,tij->sij", AXIALS[mu], comm)
    e_mat = float(np.real(np.vdot(psi, psi)))
    phi_dag = np.conj(np.transpose(phi_src, (0, 2, 1)))
    ghs = []
    for mu in range(4):
        chi = np.einsum("ts,sij->tij", AXIALS[mu], psi)
        chi_dag = np.conj(np.transpose(chi, (0, 2, 1)))
        a_mat = np.sum(np.matmul(phi_src, chi_dag) - np.matmul(chi_dag, phi_src), axis=0)
        # Note: d E_matter = 2 Re Tr(dh_mu * sum_t (phi_t chi_t^dag - chi_t^dag phi_t))
        #                  = Tr(dh_mu * (a_mat + a_mat^dag))
        _ = phi_dag  # explicit variable clarity
        ghs.append(herm(a_mat + a_mat.conj().T))
    return e_mat, packer.pack_grad(ghs)


def coupled_eg(x, packer, phi_src, g_m):
    e_p, g_p = pure_block_eg(x, packer)
    if g_m == 0.0:
        return e_p, g_p
    e_m, g_m_vec = matter_eg(x, packer, phi_src)
    return e_p + g_m * e_m, g_p + g_m * g_m_vec


# ---------------------------------------------------------------------------
# Exact Analytic Daleckii-Krein Frobenius Hessian & Symmetry Tangent Basis
# ---------------------------------------------------------------------------
def analytic_dk_frob_hessian(hs, packer):
    """Exact analytic Daleckii-Krein Frobenius Hessian H_F(x*) = M^{-1/2} (nabla_x^2 S_pure) M^{-1/2}.
    Because D_K(h) is strictly linear in h, the second variation at any point (and in particular
    at a stationary point) is given exactly by the Daleckii-Krein divided-difference matrix of g'(lam)."""
    n = packer.N
    d_mat = build_dk(hs)
    lam, u_eig = la.eigh(d_mat)
    _, v1, _ = pot_V_all(lam * lam, n)
    gp = 2.0 * lam * v1
    diff = lam[:, None] - lam[None, :]
    scale = max(1.0, float(np.max(np.abs(lam))))
    mask = np.abs(diff) > 1e-9 * scale
    safe = np.where(mask, diff, 1.0)
    avg = 0.5 * (lam[:, None] + lam[None, :])
    _, v1_avg, v2_avg = pot_V_all(avg * avg, n)
    gpp_avg = 2.0 * v1_avg + 4.0 * (avg * avg) * v2_avg
    k_dk = np.where(mask, (gp[:, None] - gp[None, :]) / safe, gpp_avg)

    e_list = []
    for i in range(n):
        m_mat = np.zeros((n, n), dtype=complex)
        m_mat[i, i] = 1.0
        e_list.append(m_mat)
    s2 = 1.0 / math.sqrt(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            mr = np.zeros((n, n), dtype=complex)
            mr[i, j] = s2
            mr[j, i] = s2
            mi = np.zeros((n, n), dtype=complex)
            mi[i, j] = 1.0j * s2
            mi[j, i] = -1.0j * s2
            e_list.append(mr)
            e_list.append(mi)
    e_arr = np.array(e_list)

    dim_d = SPIN_DIM * n * n
    ur = u_eig.reshape(SPIN_DIM, n, n, dim_d)
    gur = np.array([np.einsum("st,tija->sija", AXIALS[mu], ur) for mu in range(4)])
    l_ten = np.einsum("sija,mskjb->mikab", np.conj(ur), gur).reshape(4, n, n, dim_d * dim_d)
    r_ten = np.einsum("sija,msikb->mjkab", np.conj(ur), gur).reshape(4, n, n, dim_d * dim_d)
    vt = (
        np.einsum("pik,mikq->mpq", e_arr, l_ten)
        - np.einsum("pkj,mjkq->mpq", e_arr, r_ten)
    ).reshape(4 * n * n, dim_d * dim_d)
    kvt = vt * k_dk.ravel()[None, :]
    hf = np.real(kvt @ np.conj(vt.T))
    return 0.5 * (hf + hf.T), lam


def fd_frob_hessian(x, packer, h_eps=1e-5):
    """Central finite-difference Frobenius Hessian for cross-checking analytic Daleckii-Krein H_F."""
    nc = len(x)
    h_raw = np.zeros((nc, nc), dtype=float)
    for i in range(nc):
        xp = x.copy()
        xp[i] += h_eps
        xm = x.copy()
        xm[i] -= h_eps
        _, gp = pure_block_eg(xp, packer)
        _, gm = pure_block_eg(xm, packer)
        h_raw[:, i] = (gp - gm) / (2.0 * h_eps)
    inv_sw = 1.0 / packer.sw
    hf = h_raw * np.outer(inv_sw, inv_sw)
    return 0.5 * (hf + hf.T), fro(hf - hf.T)


def symmetry_tangent(xstar, packer):
    """Construct all continuous symmetry generators of S_pure in orthonormal Frobenius coordinates:
    4 trace shifts, N^2 - 1 SU(N) gauge generators, and 6 SO(4) rotations."""
    n = packer.N
    hs = packer.unpack(xstar)
    sw = packer.sw
    cols = []
    eye_n = np.eye(n, dtype=complex)
    zero_n = np.zeros((n, n), dtype=complex)
    # 0..3: 4 trace translations
    for mu in range(4):
        dh = [zero_n] * 4
        dh[mu] = eye_n
        cols.append(sw * packer.pack(dh))
    # 4..(4 + N^2 - 2): N^2 - 1 SU(N) unitary gauge generators
    gens = []
    for k in range(1, n):
        d = np.zeros(n, dtype=complex)
        d[:k] = 1.0
        d[k] = -float(k)
        gens.append(np.diag(d))
    for i in range(n):
        for j in range(i + 1, n):
            e_re = np.zeros((n, n), dtype=complex)
            e_re[i, j] = 1.0
            e_re[j, i] = 1.0
            gens.append(e_re)
            e_im = np.zeros((n, n), dtype=complex)
            e_im[i, j] = -1.0j
            e_im[j, i] = 1.0j
            gens.append(e_im)
    for t_gen in gens:
        cols.append(sw * packer.pack([1.0j * (t_gen @ h - h @ t_gen) for h in hs]))
    # last 6: SO(4) rotations
    for a in range(4):
        for b in range(a + 1, 4):
            dh = [zero_n] * 4
            dh[a] = hs[b]
            dh[b] = -hs[a]
            cols.append(sw * packer.pack(dh))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Newton-CG Polishers & Principal-Axis / Equatorial Source Builders
# ---------------------------------------------------------------------------
def newton_cg_polish_unconstrained(x_init, packer, phi_src=None, g_m=0.0, max_outer=10, max_cg=140, target=1e-12):
    """Gradient-only truncated Newton-CG polish in Frobenius coordinates y = M^{1/2} x."""
    sw = packer.sw

    def eval_y(yv):
        if phi_src is None or g_m == 0.0:
            e_val, gx = pure_block_eg(yv / sw, packer)
        else:
            e_val, gx = coupled_eg(yv / sw, packer, phi_src, g_m)
        return e_val, gx / sw

    y = x_init * sw
    e_cur, g_cur = eval_y(y)
    for _ in range(max_outer):
        if float(np.max(np.abs(g_cur * sw))) < target:
            break
        p = np.zeros_like(y)
        r = -g_cur.copy()
        d = r.copy()
        rr = float(r @ r)
        r0 = math.sqrt(rr)
        eta = max(1e-9, min(1e-2, math.sqrt(r0)))
        for _it in range(max_cg):
            dn = math.sqrt(float(d @ d))
            if dn == 0.0:
                break
            hfd = 1e-5 / dn
            _, gp = eval_y(y + hfd * d)
            _, gm = eval_y(y - hfd * d)
            hd = (gp - gm) / (2.0 * hfd)
            dhd = float(d @ hd)
            if dhd <= 1e-11 * dn * dn:
                break
            alpha_cg = rr / dhd
            p = p + alpha_cg * d
            r = r - alpha_cg * hd
            rr_new = float(r @ r)
            if math.sqrt(rr_new) < eta * r0:
                break
            d = r + (rr_new / rr) * d
            rr = rr_new
        gnorm = float(la.norm(g_cur))
        accepted = False
        for frac in (1.0, 0.5, 0.25, 0.125):
            e_try, g_try = eval_y(y + frac * p)
            if float(la.norm(g_try)) < gnorm and e_try <= e_cur + 1e-9:
                y, e_cur, g_cur = y + frac * p, e_try, g_try
                accepted = True
                break
        if not accepted:
            break
    return y / sw


def solve_coupled_unconstrained(x_start, packer, phi_src, g_m, gtol=1e-10, polish_target=1e-12):
    res0 = spo.minimize(
        coupled_eg,
        x_start,
        args=(packer, phi_src, g_m),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1200, "gtol": gtol, "ftol": 1e-15},
    )
    x_pol = newton_cg_polish_unconstrained(res0.x.copy(), packer, phi_src=phi_src, g_m=g_m, target=polish_target)
    res = spo.minimize(
        coupled_eg,
        x_pol,
        args=(packer, phi_src, g_m),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 400, "gtol": gtol, "ftol": 1e-15},
    )
    e_fin, g_fin = coupled_eg(res.x, packer, phi_src, g_m)
    if float(np.max(np.abs(g_fin))) <= float(np.max(np.abs(coupled_eg(x_pol, packer, phi_src, g_m)[1]))):
        x_out = res.x.copy()
    else:
        x_out = x_pol
        e_fin, g_fin = coupled_eg(x_out, packer, phi_src, g_m)
    msg = res.message.decode("ascii", errors="replace") if isinstance(res.message, bytes) else str(res.message)
    return x_out, {
        "lbfgsb_success": bool(res.success),
        "lbfgsb_initial_success": bool(res0.success),
        "lbfgsb_status": int(res.status),
        "lbfgsb_nit": int(res0.nit + res.nit),
        "lbfgsb_message": msg,
        "E_coupled": float(e_fin),
        "grad_inf_norm": float(np.max(np.abs(g_fin))),
        "grad_frob_norm": float(la.norm(g_fin / packer.sw)),
    }


def solve_coupled_physical_slice(z_start, xstar, packer, q_phys, phi_src, g_m, target=1e-12, q_sym=None):
    """Minimize S_coupled(xstar + M^{-1/2} Q_phys z; g_m) on the orbit-constrained transverse physical slice,
    and explicitly evaluate the full 4N^2 coupled gradient and its Q_sym orbit-constraint reaction force."""
    sw = packer.sw

    def fz(zv):
        dx = (q_phys @ zv) / sw
        e_val, gx = coupled_eg(xstar + dx, packer, phi_src, g_m)
        return e_val, q_phys.T @ (gx / sw)

    res0 = spo.minimize(
        fz,
        z_start,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 1000, "gtol": 1e-10, "ftol": 1e-15},
    )
    z = res0.x.copy()
    e_cur, g_cur = fz(z)
    for _ in range(6):
        if float(np.max(np.abs(g_cur))) < target:
            break
        p = np.zeros_like(z)
        r = -g_cur.copy()
        d = r.copy()
        rr = float(r @ r)
        r0 = math.sqrt(rr)
        for _it in range(100):
            dn = math.sqrt(float(d @ d))
            if dn == 0.0:
                break
            hfd = 1e-5 / dn
            hd = (fz(z + hfd * d)[1] - fz(z - hfd * d)[1]) / (2.0 * hfd)
            dhd = float(d @ hd)
            if dhd <= 1e-12 * dn * dn:
                break
            a = rr / dhd
            p = p + a * d
            r = r - a * hd
            rr_new = float(r @ r)
            if math.sqrt(rr_new) < 1e-6 * r0:
                break
            d = r + (rr_new / rr) * d
            rr = rr_new
        gnorm = float(la.norm(g_cur))
        for frac in (1.0, 0.5, 0.25):
            et, gt = fz(z + frac * p)
            if float(la.norm(gt)) < gnorm and et <= e_cur + 1e-9:
                z, e_cur, g_cur = z + frac * p, et, gt
                break
    res = spo.minimize(
        fz,
        z,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "gtol": 1e-10, "ftol": 1e-15},
    )
    if float(np.max(np.abs(fz(res.x)[1]))) <= float(np.max(np.abs(g_cur))):
        z = res.x.copy()
        e_cur, g_cur = fz(z)
    msg = res.message.decode("ascii", errors="replace") if isinstance(res.message, bytes) else str(res.message)
    x_sol = xstar + (q_phys @ z) / sw
    _, gx_full = coupled_eg(x_sol, packer, phi_src, g_m)
    gy_full = gx_full / sw
    rec = {
        "lbfgsb_success": bool(res.success),
        "lbfgsb_initial_success": bool(res0.success),
        "lbfgsb_status": int(res.status),
        "lbfgsb_nit": int(res0.nit + res.nit),
        "lbfgsb_message": msg,
        "E_coupled": float(e_cur),
        "slice_grad_inf_norm": float(np.max(np.abs(g_cur))),
        "slice_grad_2_norm": float(la.norm(g_cur)),
        "full_coupled_grad_inf_norm": float(np.max(np.abs(gx_full))),
        "full_coupled_grad_frob_norm": float(la.norm(gy_full)),
    }
    if q_sym is not None:
        gsym_norm = float(la.norm(q_sym.T @ gy_full))
        gphys_norm = float(la.norm(g_cur))
        gfull_sq = float(gy_full @ gy_full)
        pyth_err = abs(gfull_sq - (gsym_norm * gsym_norm + gphys_norm * gphys_norm))
        _check(
            pyth_err < 1e-12 * max(1.0, gfull_sq),
            "Slice coupled gradient Q_sym (+) Q_phys orthogonal decomposition failed: %.3e" % pyth_err,
        )
        rec["coupled_grad_sym_projection_2norm"] = gsym_norm
    return z, x_sol, rec


def principal_axes(hs):
    """Traceless-center hs and rotate to descending principal Gram axes G_{ab} = Tr(h_a h_b) / N."""
    n = hs[0].shape[0]
    eye_n = np.eye(n, dtype=complex)
    hs_c = [herm(h - (float(np.trace(h).real) / n) * eye_n) for h in hs]
    gram = np.array([[float(np.trace(hs_c[a] @ hs_c[b]).real) / n for b in range(4)] for a in range(4)])
    gram = 0.5 * (gram + gram.T)
    w, o_mat = la.eigh(gram)
    order = np.argsort(w)[::-1]
    w = w[order]
    o_mat = o_mat[:, order]
    for k in range(4):
        idx = int(np.argmax(np.abs(o_mat[:, k])))
        if o_mat[idx, k] < 0.0:
            o_mat[:, k] = -o_mat[:, k]
    hr = [herm(sum(o_mat[mu, k] * hs_c[mu] for mu in range(4))) for k in range(4)]
    gr = np.array([[float(np.trace(hr[a] @ hr[b]).real) / n for b in range(4)] for a in range(4)])
    off = float(np.max(np.abs(gr - np.diag(np.diag(gr)))))
    return hr, w, o_mat, off


def build_phase3_n6():
    """Converge Phase III N = 6 (seed = 11) and rotate to principal Gram axes."""
    packer = Packer(6)
    x0 = np.random.default_rng(11).standard_normal(packer.ncoord) * 0.25
    res = spo.minimize(
        pure_block_eg,
        x0,
        args=(packer,),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 600, "gtol": 1e-11, "ftol": 1e-15},
    )
    _check(bool(res.success), "Phase III N=6 seed=11 L-BFGS-B failed")
    x_pol = newton_cg_polish_unconstrained(res.x.copy(), packer, target=1e-13)
    hs_p, gram_w, _, gram_off = principal_axes(packer.unpack(x_pol))
    _check(gram_off < 1e-13, "Phase III N=6 principal-axis off-diagonal residual too large")
    x_p = packer.pack(hs_p)
    e_p, g_p = pure_block_eg(x_p, packer)
    _check(float(np.max(np.abs(g_p))) < 1e-11, "Phase III N=6 polished gradient above 1e-11")
    _check(abs(e_p - 15.363204047328015) < 1e-7, "Phase III N=6 energy mismatch vs Paper XXII")
    return packer, x_p, hs_p, e_p, float(np.max(np.abs(g_p))), gram_w, gram_off


def find_equatorial_minvar_state_n6(hs):
    """Deterministically compute and polish a minimum-variance coherent state |v_eq*> on CP^5
    (stationary minimum of E_matter(h*; |v><v|) = 2 sum_mu Var_{|v>}(h*_mu), cross-checked against
    16 fixed-seed multi-starts and polished via central-FD Riemannian Newton on CP^5) so that
    |v_eq*> sits on the equator <h_2*> ~ 0 with ||Q_sym^T nabla_F E_matter|| < 1e-13, and verify
    the D_{2d} roto-reflection partner |v_eq^->."""
    n = hs[0].shape[0]
    r2_0 = herm(sum(h @ h for h in hs))

    def obj_eg(z):
        v = z[:n] + 1.0j * z[n:]
        n2 = float(np.real(np.vdot(v, v)))
        sn = math.sqrt(n2)
        vn = v / sn
        r2v = float(np.real(np.vdot(vn, r2_0 @ vn)))
        exps = [float(np.real(np.vdot(vn, h @ vn))) for h in hs]
        val = 2.0 * (r2v - sum(e * e for e in exps))
        gv = 4.0 * (
            (r2_0 @ vn - r2v * vn)
            - sum(2.0 * exps[m] * (hs[m] @ vn - exps[m] * vn) for m in range(4))
        ) / sn
        return val, np.concatenate([gv.real, gv.imag])

    def polish_cp(v_init):
        v = fix_phase(v_init)
        # Tangent basis on CP^{N-1}: 2N - 2 real directions orthogonal to v and i v
        for _ in range(10):
            # Build real orthonormal basis of C^N orthogonal to v and i*v
            vr = np.concatenate([v.real, v.imag])
            iv = np.concatenate([-v.imag, v.real])
            q_mat, _ = la.qr(np.column_stack([vr, iv]), mode="full")
            b_tan = q_mat[:, 2:]  # shape (2N, 2N - 2)
            _, g_raw = obj_eg(vr)
            g_tan = b_tan.T @ g_raw
            if float(la.norm(g_tan)) < 1e-15:
                break
            dim_t = b_tan.shape[1]
            h_tan = np.zeros((dim_t, dim_t), dtype=float)
            eps_t = 1e-6
            for k in range(dim_t):
                ek = np.zeros(dim_t)
                ek[k] = eps_t
                _, gp = obj_eg(vr + b_tan @ ek)
                _, gm = obj_eg(vr - b_tan @ ek)
                h_tan[:, k] = b_tan.T @ ((gp - gm) / (2.0 * eps_t))
            h_tan = 0.5 * (h_tan + h_tan.T)
            step = -la.solve(h_tan, g_tan)
            v_next_r = vr + b_tan @ step
            v = fix_phase(v_next_r[:n] + 1.0j * v_next_r[n:])
        val_f, g_f = obj_eg(np.concatenate([v.real, v.imag]))
        return v, val_f, float(la.norm(g_f))

    # Deterministic algebraic seed in the <h_3> > 0, <h_0> > 0 quadrant: top eigenvector of hs[0] + hs[3]
    _, u_alg = la.eigh(herm(hs[0] + hs[3]))
    v_seed = fix_phase(u_alg[:, -1])
    z_seed = np.concatenate([v_seed.real, v_seed.imag])
    r_det = spo.minimize(obj_eg, z_seed, method="L-BFGS-B", jac=True, options={"gtol": 1e-14, "ftol": 0.0, "maxiter": 500})
    v_plus, f_plus, g_plus = polish_cp(r_det.x[:n] + 1.0j * r_det.x[n:])

    # Partner D_{2d} minimum in <h_3> < 0: top eigenvector of -0.5*hs[0] - hs[1] - hs[3]
    _, u_alg_m = la.eigh(herm(-0.5 * hs[0] - hs[1] - hs[3]))
    v_seed_m = fix_phase(u_alg_m[:, -1])
    r_det_m = spo.minimize(
        obj_eg,
        np.concatenate([v_seed_m.real, v_seed_m.imag]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-14, "ftol": 0.0, "maxiter": 500},
    )
    v_minus, f_minus, g_minus = polish_cp(r_det_m.x[:n] + 1.0j * r_det_m.x[n:])

    # Cross-check against 16 fixed-seed random starts on CP^5 (multi-start consistency check)
    rng = np.random.default_rng(240501)
    best_rand = float("inf")
    for _ in range(16):
        rr = spo.minimize(obj_eg, rng.standard_normal(2 * n), method="L-BFGS-B", jac=True, options={"gtol": 1e-13, "ftol": 0.0, "maxiter": 400})
        if rr.fun < best_rand:
            best_rand = float(rr.fun)
        if (abs(f_minus - f_plus) > 1e-10 or float(np.real(np.vdot(v_minus, hs[3] @ v_minus))) > -0.20) and abs(rr.fun - f_plus) < 1e-7:
            vc = rr.x[:n] + 1.0j * rr.x[n:]
            vc = vc / la.norm(vc)
            if float(np.real(np.vdot(vc, hs[3] @ vc))) < -0.20:
                v_minus, f_minus, g_minus = polish_cp(vc)
    _check(abs(f_plus - best_rand) < 1e-11 and abs(f_minus - f_plus) < 1e-12, "CP^5 minimum-variance state failed 16-start consistency check")
    _check(g_plus < 1e-13 and g_minus < 1e-13, "CP^5 central-FD Newton polish did not reach < 1e-13")
    exp_plus = [float(np.real(np.vdot(v_plus, h @ v_plus))) for h in hs]
    exp_minus = [float(np.real(np.vdot(v_minus, h @ v_minus))) for h in hs]
    _check(abs(exp_plus[2]) < 1e-9 and exp_plus[3] > 0.20, "v_eq+ is not on the <h_2>=0 equator with <h_3> > 0")
    _check(abs(exp_minus[2]) < 1e-9 and exp_minus[3] < -0.20, "v_eq- is not on the <h_2>=0 equator with <h_3> < 0")
    # Verify exact D_{2d} roto-reflection parity (<h_0>, <h_1>, <h_2>, <h_3>)_- == (<h_1>, -<h_0>, -<h_2>, -<h_3>)_+
    d2d_parity_err = max(
        abs(exp_minus[0] - exp_plus[1]),
        abs(exp_minus[1] + exp_plus[0]),
        abs(exp_minus[2] + exp_plus[2]),
        abs(exp_minus[3] + exp_plus[3]),
    )
    _check(d2d_parity_err < 1e-10, "D_{2d} roto-reflection parity between v_eq+ and v_eq- failed: %.3e" % d2d_parity_err)
    sum_exp_pair = [float(exp_plus[k] + exp_minus[k]) for k in range(4)]
    _check(
        abs(sum_exp_pair[0] - (exp_plus[0] + exp_plus[1])) < 1e-10 and sum_exp_pair[0] > 0.20,
        "D_{2d} paired <h_0>_+ + <h_0>_- sum diagnostic mismatch",
    )
    return v_plus, v_minus, {
        "E_matter_min_16start_best": f_plus,
        "polish_method": "L-BFGS-B + central-FD Riemannian Newton on CP^5 (cross-checked against 16 fixed-seed multi-starts)",
        "cp5_grad_norm_plus": g_plus,
        "cp5_grad_norm_minus": g_minus,
        "multistart_16_best_diff": abs(f_plus - best_rand),
        "d2d_roto_reflection_parity_err": d2d_parity_err,
        "expectation_h_plus": exp_plus,
        "expectation_h_minus": exp_minus,
        "sum_expectation_h_d2d_pair": sum_exp_pair,
        "sum_a1_expectation_d2d_pair": float(sum_exp_pair[0]),
    }


# ---------------------------------------------------------------------------
# Numerical Primal-Dual Connes Spectral Distance SDP Enclosure (fp64, gap < 1e-6)
# ---------------------------------------------------------------------------
_GM_CACHE = {}


def gellmann_basis(n):
    if n in _GM_CACHE:
        return _GM_CACHE[n]
    mats = []
    s2 = 1.0 / math.sqrt(2.0)
    for i in range(n):
        for j in range(i + 1, n):
            a = np.zeros((n, n), dtype=complex)
            a[i, j] = s2
            a[j, i] = s2
            mats.append(a)
            b = np.zeros((n, n), dtype=complex)
            b[i, j] = -1.0j * s2
            b[j, i] = 1.0j * s2
            mats.append(b)
    for k in range(1, n):
        d = np.zeros(n, dtype=float)
        d[:k] = 1.0
        d[k] = -float(k)
        d = d / math.sqrt(k * (k + 1.0))
        mats.append(np.diag(d).astype(complex))
    tb = np.array(mats)
    _GM_CACHE[n] = tb
    return tb


def _is_pd(mat):
    try:
        np.linalg.cholesky(mat)
        return True
    except np.linalg.LinAlgError:
        return False


def _spd_newton_solve(hm, rhs):
    d = np.sqrt(np.clip(np.diag(hm), 1e-300, None))
    hsc = hm / np.outer(d, d)
    nvar = hm.shape[0]
    chol = None
    for reg in (0.0, 1e-15, 1e-13, 1e-11, 1e-9):
        try:
            chol = np.linalg.cholesky(hsc + reg * np.eye(nvar))
            break
        except np.linalg.LinAlgError:
            chol = None
    _check(chol is not None, "Connes SDP barrier Newton system not positive definite")
    y = la.solve_triangular(chol, rhs / d, lower=True)
    z = la.solve_triangular(chol.T, y, lower=False)
    return z / d


def connes_distance_sdp(hs, rho0, rho1, candidates, gap_target=5e-9):
    """Numerical fp64 primal-dual log-barrier SDP enclosure for Connes spectral distance
      d_D(rho0, rho1) = sup { Tr((rho0 - rho1) f) : f = f^dag, ||[D_K(h), pi(f)]||_op <= 1 }.
    Uses conservative fp64 primal rescaling (recomputed operator norm <= 1) and dual PSD-shift +
    residual allowances to produce a numerical primal-dual enclosure [d_low, d_up] with
    0 <= d_up - d_low < 1e-6 (standard IEEE-754 fp64 arithmetic, not interval arithmetic)."""
    n = hs[0].shape[0]
    m = SPIN_DIM * n
    tb = gellmann_basis(n)
    na = tb.shape[0]
    hmat = np.zeros((na, m, m), dtype=complex)
    for mu in range(4):
        comm = np.einsum("ij,ajk->aik", hs[mu], tb) - np.einsum("aij,jk->aik", tb, hs[mu])
        hmat = hmat + 1.0j * np.einsum("st,aij->asitj", AXIALS[mu], comm).reshape(na, m, m)
    hmat = 0.5 * (hmat + np.conj(np.transpose(hmat, (0, 2, 1))))
    # Soundness of one-sided log barrier I - H(x) > 0: because {Gamma^mu, gamma_5} = 0,
    # (gamma_5 x I_N) H_a (gamma_5 x I_N) == -H_a for every basis element a, so H(x) has an
    # identically +/- symmetric spectrum and I - H(x) > 0 <==> -I < H(x) < I <==> ||H(x)||_op < 1.
    g5_red = np.kron(G5, np.eye(n, dtype=complex))
    chirality_sym_err = float(max(opnorm(g5_red @ hmat[a] @ g5_red + hmat[a]) for a in range(na)))
    _check(
        chirality_sym_err < 1e-14,
        "Connes H_a chirality +/- spectrum symmetry failed: %.3e" % chirality_sym_err,
    )
    delta = np.asarray(rho0 - rho1, dtype=complex)
    cvec = np.real(np.einsum("ij,aji->a", delta, tb))
    hflat = hmat.reshape(na, m * m)
    gram = np.real(np.conj(hflat) @ hflat.T)
    gram = 0.5 * (gram + gram.T)
    gram_eigs = la.eigvalsh(gram)
    lam_min_lb = max(float(gram_eigs[0]) - 1e-12 * float(gram_eigs[-1]), 0.0)
    _check(lam_min_lb > 1e-10, "Connes constraint map not injective on traceless Herm_N")
    y_max = math.sqrt(m / lam_min_lb)

    def hx(x):
        return np.tensordot(x, hmat, axes=(0, 0))

    def opn(x):
        w = la.eigvalsh(herm(hx(x)))
        return float(max(abs(w[0]), abs(w[-1]))), w

    cand_vals = {}
    best_val, best_x, best_src = -1.0, None, None
    for name, f_cand in candidates:
        xf = np.real(np.einsum("ij,aji->a", f_cand, tb))
        nr, _ = opn(xf)
        if nr > 1e-14:
            val = float(cvec @ xf) / nr
            if val < 0.0:
                xf, val = -xf, -val
            cand_vals[name] = val
            if val > best_val:
                best_val, best_x, best_src = val, xf / nr, name

    eye_m = np.eye(m, dtype=complex)

    def newton_center(x, tpar, max_iter, lam_tol):
        prev = None
        steps = 0
        for _ in range(max_iter):
            s = herm(eye_m - hx(x))
            sinv = herm(np.linalg.inv(s))
            amat = np.matmul(sinv, hmat)
            grad = -tpar * cvec + np.real(np.trace(amat, axis1=1, axis2=2))
            af = amat.reshape(na, m * m)
            at = np.transpose(amat, (0, 2, 1)).reshape(na, m * m)
            hess = np.real(af @ at.T)
            hess = 0.5 * (hess + hess.T)
            dx = _spd_newton_solve(hess, -grad)
            lam2 = float(-(grad @ dx))
            steps += 1
            if lam2 < lam_tol:
                break
            if prev is not None and lam2 < 1e-11 and lam2 > 0.5 * prev:
                break
            prev = lam2
            lam = math.sqrt(max(lam2, 0.0))
            step = 1.0 if lam < 0.25 else 1.0 / (1.0 + lam)
            accepted = False
            xn = x
            for _ls in range(60):
                xn = x + step * dx
                if _is_pd(herm(eye_m - hx(xn))):
                    accepted = True
                    break
                step *= 0.5
            if not accepted:
                break
            x = xn
        return x, steps

    def dual_upper_bound(x, tpar):
        s = herm(eye_m - hx(x))
        _check(_is_pd(s), "Connes SDP barrier iterate lost strict feasibility")
        zmat = herm(np.linalg.inv(s)) / tpar
        ez = la.eigvalsh(zmat)
        shift_a = max(0.0, -float(ez[0])) + 1e-13 * float(np.max(np.abs(ez)))
        zmat = zmat + shift_a * eye_m
        resid = np.real(np.einsum("ij,aji->a", zmat, hmat)) - cvec
        w_a = np.linalg.solve(gram, resid)
        gres_a = float(la.norm(resid - gram @ w_a))
        tn_a = float(np.sum(np.abs(la.eigvalsh(herm(hx(w_a))))))
        bound_a = float(np.real(np.trace(zmat))) + tn_a + y_max * gres_a

        zp = herm(zmat - hx(w_a))
        ep = la.eigvalsh(zp)
        shift_b = max(0.0, -float(ep[0])) + 1e-13 * float(np.max(np.abs(ep)))
        zpp = zp + shift_b * eye_m
        resid_b = np.real(np.einsum("ij,aji->a", zpp, hmat)) - cvec
        w_b = np.linalg.solve(gram, resid_b)
        gres_b = float(la.norm(resid_b - gram @ w_b))
        tn_b = float(np.sum(np.abs(la.eigvalsh(herm(hx(w_b))))))
        bound_b = float(np.real(np.trace(zpp))) + tn_b + y_max * gres_b
        return min(bound_a, bound_b)

    x = np.zeros(na, dtype=float)
    tpar = 1.0
    t_final = m / gap_target
    t_dual_start = m / 1e-4
    best_up = float("inf")
    total_newton = 0
    while True:
        final = tpar >= t_final
        tight_zone = tpar >= t_dual_start
        x, st = newton_center(x, tpar, 400 if (final or tight_zone) else 150, 1e-14 if (final or tight_zone) else 1e-9)
        total_newton += st
        nr_k, _ = opn(x)
        if nr_k > 1e-14:
            dk = float(cvec @ x) / nr_k
            if dk > best_val:
                best_val, best_x, best_src = dk, x / nr_k, "log_barrier_sdp"
        if tight_zone or final:
            up = dual_upper_bound(x, tpar)
            if up < best_up:
                best_up = up
            if best_up - best_val < 5e-8:
                break
        if final:
            break
        tpar = min(tpar * (2.0 if tight_zone else 4.0), t_final)

    f_raw = herm(np.tensordot(best_x, tb, axes=(0, 0)))
    l_raw = lipschitz(hs, f_raw)
    f_best = f_raw / (l_raw * (1.0 + 1e-13))
    norm_opt = lipschitz(hs, f_best)
    n_shrink = 0
    while norm_opt > 1.0 and n_shrink < 8:
        f_best = f_best * (1.0 - 1e-13 * (2.0 ** n_shrink))
        norm_opt = lipschitz(hs, f_best)
        n_shrink += 1
    _check(norm_opt <= 1.0 and norm_opt > 1.0 - 1e-10, "Connes primal witness norm outside (1 - 1e-10, 1]")
    w_primal = la.eigvalsh(herm(reduced_commutator(hs, f_best)))
    _check(
        abs(float(w_primal[0] + w_primal[-1])) < 1e-13 * max(1.0, abs(float(w_primal[-1]))),
        "Connes primal witness commutator spectrum is not +/- symmetric",
    )
    d_low = float(np.real(np.trace(delta @ f_best)))
    d_up = float(best_up)
    gap = d_up - d_low
    _check(0.0 <= gap < 1e-6, "Connes SDP numerical primal-dual gap %.3e outside [0, 1e-6)" % gap)
    return {
        "enclosure_type": "numerical_primal_dual_sdp_enclosure_fp64 (standard IEEE-754 fp64 eigensolver/norm arithmetic with conservative primal shrink and dual PSD-shift/residual allowances; not interval-arithmetic certified)",
        "d_low": d_low,
        "d_D": d_low,
        "d_up": d_up,
        "primal_dual_gap": gap,
        "constraint_norm_at_primal": norm_opt,
        "chirality_spectrum_symmetry_max_err": chirality_sym_err,
        "candidates": cand_vals,
        "best_source": best_src,
        "newton_steps": int(total_newton),
    }


# ---------------------------------------------------------------------------
# Real-time Dirac Wavepacket Propagation & Peak Refinement
# ---------------------------------------------------------------------------
def propagate_and_refine_peaks(hs, v_north, v_south, peak_windows):
    """Evolve psi(0) = chi_0 x vec(|v_N><v_N|) under i d_t psi = D_K(h) psi and refine
    antipodal arrival peaks P_S(t) = <psi(t)| pi(|v_S><v_S|) |psi(t)>: t_peak is located to
    xtol = 1e-14 (< 1e-9) via brentq on the exact analytic derivative dP_S/dt = 0, and
    cross-checked against value-based minimize_scalar (xatol = 1e-11, parabolic-flatness
    limited to O(sqrt(eps_mach)) ~ 2e-7 in t and < 1e-12 in P_S)."""
    n = hs[0].shape[0]
    d_mat = build_dk(hs)
    e_vals, v_eig = la.eigh(d_mat)
    psi0 = np.kron(CHI0, proj(v_north).reshape(-1))
    _check(abs(la.norm(psi0) - 1.0) < 1e-14, "Wavepacket initial state not unit normalized")
    c_vec = v_eig.conj().T @ psi0
    vr = v_eig.reshape(SPIN_DIM, n, n, -1)
    uv = np.einsum("i,sijk->sjk", np.conj(v_south), vr).reshape(SPIN_DIM * n, -1)
    k_mat = herm(uv.conj().T @ uv)

    def p_val(t):
        a = np.exp(-1.0j * float(t) * e_vals) * c_vec
        return float(np.real(np.vdot(a, k_mat @ a)))

    def dp_dt(t):
        a = np.exp(-1.0j * float(t) * e_vals) * c_vec
        return float(2.0 * np.imag(np.vdot(a, k_mat @ (e_vals * a))))

    out_peaks = []
    for t_win_lo, t_win_hi, n_grid in peak_windows:
        ts = np.linspace(t_win_lo, t_win_hi, n_grid)
        a_grid = np.exp(-1.0j * np.outer(e_vals, ts)) * c_vec[:, None]
        p_grid = np.real(np.sum(np.conj(a_grid) * (k_mat @ a_grid), axis=0))
        interior = [
            k for k in range(1, len(ts) - 1)
            if float(p_grid[k]) > float(p_grid[k - 1]) and float(p_grid[k]) > float(p_grid[k + 1])
        ]
        _check(len(interior) >= 1, "No interior wavepacket peak found in window [%.3f, %.3f]" % (t_win_lo, t_win_hi))
        k_max = max(interior, key=lambda idx: float(p_grid[idx]))
        b_lo, b_hi = float(ts[k_max - 1]), float(ts[k_max + 1])
        res = spo.minimize_scalar(
            lambda tt: -p_val(tt),
            bounds=(b_lo, b_hi),
            method="bounded",
            options={"xatol": 1e-11},
        )
        _check(bool(res.success), "minimize_scalar peak refinement failed")
        t_min = float(res.x)
        p_min = p_val(t_min)
        _check(p_min >= max(p_val(b_lo), p_val(b_hi)) - 1e-12, "Refined peak below bracket endpoints")
        # Cross-check minimize_scalar (value-based, O(sqrt(eps_mach)) ~ 1e-8 on t, <1e-13 on P)
        # with exact analytic dP/dt = 0 root via brentq (1e-14 < 1e-9 precision on t_peak)
        d_lo, d_hi = dp_dt(b_lo), dp_dt(b_hi)
        _check(d_lo > 0.0 and d_hi < 0.0, "Exact dP/dt does not bracket maximum on [%.6f, %.6f]" % (b_lo, b_hi))
        t_root = float(spo.brentq(dp_dt, b_lo, b_hi, xtol=1e-14, maxiter=200))
        p_root = p_val(t_root)
        _check(abs(t_min - t_root) < 5e-7 and abs(p_min - p_root) < 1e-12, "minimize_scalar vs exact dP/dt root mismatch: dt=%.3e dP=%.3e" % (abs(t_min - t_root), abs(p_min - p_root)))
        out_peaks.append({
            "t_peak": t_root,
            "P_peak": p_root,
            "t_minimize_scalar": t_min,
            "P_minimize_scalar": p_min,
            "t_minimize_scalar_vs_brentq_diff": abs(t_min - t_root),
            "dP_dt_at_root": abs(dp_dt(t_root)),
        })
    return out_peaks


# ---------------------------------------------------------------------------
# Section 0: Analytic Gradient & Variance Identity Verification
# ---------------------------------------------------------------------------
def verify_gradients_and_identities():
    out = {}
    for n, seed in ((4, 2401), (6, 2402)):
        packer = Packer(n)
        rng = np.random.default_rng(seed)
        x_test = rng.standard_normal(packer.ncoord) * (0.14 if n == 4 else 0.10)
        v_rand = rng.standard_normal(n) + 1.0j * rng.standard_normal(n)
        v_rand = fix_phase(v_rand)
        phi_src, p_unit = make_phi_src(proj(v_rand))

        # 1. Reduced 2N^2 chirality block vs full 4N^2 eigh
        e_blk, g_blk = pure_block_eg(x_test, packer)
        e_ful, g_ful = pure_full_eg(x_test, packer)
        rel_e = abs(e_blk - e_ful) / max(1.0, abs(e_ful))
        rel_g = float(la.norm(g_blk - g_ful)) / max(1.0, float(la.norm(g_ful)))
        _check(rel_e < 1e-13 and rel_g < 1e-13, "Chirality-block vs full 4N^2 mismatch at N=%d" % n)

        # 2. Coordinate-wise central finite difference on S_pure and E_matter (< 1e-8)
        e_mat, g_mat = matter_eg(x_test, packer, phi_src)
        # Algebraic variance identity: direct 4N^2 ||D_K(h)(chi_0 x P_src)||^2 == sum_mu ||[h_mu, P_src]||_F^2
        hs_t = packer.unpack(x_test)
        e_var = sum(fro(h @ p_unit - p_unit @ h) ** 2 for h in hs_t)
        d_full_mat = build_dk(hs_t)
        phi_vec4 = np.kron(CHI0, p_unit.reshape(-1))
        d_phi_vec4 = d_full_mat @ phi_vec4
        e_direct_4n2 = float(np.real(np.vdot(d_phi_vec4, d_phi_vec4)))
        var_diff = abs(e_mat - e_var)
        direct_vs_var_diff = abs(e_direct_4n2 - e_var)
        direct_vs_mat_diff = abs(e_direct_4n2 - e_mat)
        _check(
            var_diff < 1e-14 and direct_vs_var_diff < 1e-14 and direct_vs_mat_diff < 1e-14,
            "E_matter direct 4N^2 vs variance identity mismatch at N=%d: engine=%.3e direct=%.3e"
            % (n, var_diff, direct_vs_var_diff),
        )

        h_fd4 = 2e-4
        h_fd2_mat = 1e-6
        max_pure_fd = 0.0
        max_mat_fd = 0.0
        sample_indices = list(range(packer.ncoord)) if n == 4 else list(range(0, packer.ncoord, 3))
        for idx in sample_indices:
            # 4-point O(h^4) central FD for S_pure (avoids 1/d2^3 third-derivative O(h^2) floor)
            x_m2 = x_test.copy(); x_m2[idx] -= 2.0 * h_fd4
            x_m1 = x_test.copy(); x_m1[idx] -= h_fd4
            x_p1 = x_test.copy(); x_p1[idx] += h_fd4
            x_p2 = x_test.copy(); x_p2[idx] += 2.0 * h_fd4
            fd_p = (
                pure_block_eg(x_m2, packer)[0]
                - 8.0 * pure_block_eg(x_m1, packer)[0]
                + 8.0 * pure_block_eg(x_p1, packer)[0]
                - pure_block_eg(x_p2, packer)[0]
            ) / (12.0 * h_fd4)
            # 2-point central FD for E_matter (quadratic in h, zero O(h^2) truncation)
            xp = x_test.copy(); xp[idx] += h_fd2_mat
            xm = x_test.copy(); xm[idx] -= h_fd2_mat
            fd_m = (matter_eg(xp, packer, phi_src)[0] - matter_eg(xm, packer, phi_src)[0]) / (2.0 * h_fd2_mat)
            err_p = abs(fd_p - float(g_blk[idx])) / max(1.0, abs(float(g_blk[idx])))
            err_m = abs(fd_m - float(g_mat[idx])) / max(1.0, abs(float(g_mat[idx])))
            max_pure_fd = max(max_pure_fd, err_p)
            max_mat_fd = max(max_mat_fd, err_m)

        # Random directional FD check across all coordinates
        d_vec = rng.standard_normal(packer.ncoord)
        d_vec = d_vec / la.norm(d_vec)
        dir_fd_p = (
            pure_block_eg(x_test - 2.0 * h_fd4 * d_vec, packer)[0]
            - 8.0 * pure_block_eg(x_test - h_fd4 * d_vec, packer)[0]
            + 8.0 * pure_block_eg(x_test + h_fd4 * d_vec, packer)[0]
            - pure_block_eg(x_test + 2.0 * h_fd4 * d_vec, packer)[0]
        ) / (12.0 * h_fd4)
        dir_fd_m = (
            matter_eg(x_test + h_fd2_mat * d_vec, packer, phi_src)[0]
            - matter_eg(x_test - h_fd2_mat * d_vec, packer, phi_src)[0]
        ) / (2.0 * h_fd2_mat)
        dir_err_p = abs(dir_fd_p - float(g_blk @ d_vec)) / max(1.0, abs(float(g_blk @ d_vec)))
        dir_err_m = abs(dir_fd_m - float(g_mat @ d_vec)) / max(1.0, abs(float(g_mat @ d_vec)))

        _check(max_pure_fd < 1e-8 and dir_err_p < 1e-8, "S_pure gradient FD error >= 1e-8 at N=%d" % n)
        _check(max_mat_fd < 1e-8 and dir_err_m < 1e-8, "E_matter gradient FD error >= 1e-8 at N=%d" % n)
        print(
            "  N=%d gradients: |E_blk-E_full|/E <= %s, ||g_blk-g_full||/||g|| <= %s, "
            "FD(S_pure) <= %s, FD(E_matter) <= %s, |E_m - sum||[h,P]||^2| <= %s"
            % (n, fmt_up(rel_e), fmt_up(rel_g), fmt_up(max(max_pure_fd, dir_err_p)), fmt_up(max(max_mat_fd, dir_err_m)), fmt_up(var_diff))
        )
        out["N%d" % n] = {
            "N": n,
            "seed": seed,
            "block_vs_full_energy_rel_err": rel_e,
            "block_vs_full_grad_rel_err": rel_g,
            "S_pure_coord_fd_max_err": max_pure_fd,
            "S_pure_directional_fd_rel_err": dir_err_p,
            "E_matter_coord_fd_max_err": max_mat_fd,
            "E_matter_directional_fd_rel_err": dir_err_m,
            "E_matter_variance_identity_abs_err": var_diff,
            "E_matter_direct_4N2_vs_variance_abs_err": direct_vs_var_diff,
            "E_matter_engine_vs_direct_4N2_abs_err": direct_vs_mat_diff,
        }
    return out


# ---------------------------------------------------------------------------
# Theorem 5.1(b)-(c): Exact Gauge-Projected Linear Response & Restricted Radial-Ansatz Contraction
# ---------------------------------------------------------------------------
def analyze_linear_response_and_breathing(s2_ctx, p3_ctx):
    out = {}

    # --- 1. Stationary S^2_4 (N = 4: 22 symmetry zero modes, 42 positive physical modes) ---
    p4, x4, hs4, r4 = s2_ctx["packer"], s2_ctx["xstar"], s2_ctx["hs"], s2_ctx["r_star"]
    phi4 = s2_ctx["phi_src_point"]

    hf4, lam4 = analytic_dk_frob_hessian(hs4, p4)
    hf4_fd, hf4_asym = fd_frob_hessian(x4, p4, h_eps=1e-5)
    dk_vs_fd_4 = fro(hf4 - hf4_fd)
    _check(dk_vs_fd_4 < 1e-6 and hf4_asym < 1e-7, "S^2_4 analytic DK vs FD Hessian mismatch: %.3e" % dk_vs_fd_4)

    ev_h4, u_h4 = la.eigh(hf4)
    n_neg4 = int(np.sum(ev_h4 < -1e-7))
    n_zero4 = int(np.sum(np.abs(ev_h4) <= 1e-7))
    n_pos4 = int(np.sum(ev_h4 > 1e-7))
    _check(n_neg4 == 0 and n_zero4 == 22 and n_pos4 == 42, "S^2_4 Hessian inertia (%d,%d,%d) != (0,22,42)" % (n_neg4, n_zero4, n_pos4))

    t_sym4 = symmetry_tangent(x4, p4)
    ut4, st4, _ = la.svd(t_sym4, full_matrices=True)
    rk4 = int(np.sum(st4 > 1e-8 * st4[0]))
    _check(rk4 == 22, "S^2_4 symmetry tangent rank %d != 22" % rk4)
    q_sym4, q_phys4 = ut4[:, :rk4], ut4[:, rk4:]
    hq_sym4 = opnorm(hf4 @ q_sym4)
    proj_diff4 = opnorm(q_sym4 @ q_sym4.T - u_h4[:, :22] @ u_h4[:, :22].T)
    _check(hq_sym4 < 1e-12 and proj_diff4 < 1e-11, "S^2_4 symmetry zero-space mismatch")

    mask_pos4 = ev_h4 > 1e-7
    hf4_pinv = (u_h4[:, mask_pos4] / ev_h4[mask_pos4]) @ u_h4[:, mask_pos4].T
    h_phys4 = 0.5 * (q_phys4.T @ hf4 @ q_phys4 + (q_phys4.T @ hf4 @ q_phys4).T)

    em4, gx_m4 = matter_eg(x4, p4, phi4)
    gy_m4 = gx_m4 / p4.sw
    sym_orth_4 = float(la.norm(q_sym4.T @ gy_m4))
    _check(sym_orth_4 < 1e-14, "S^2_4 symmetry zero-mode orthogonality failed: %.3e" % sym_orth_4)

    dy_lin4_unit = -hf4_pinv @ gy_m4
    dy_lin4_proj = -q_phys4 @ la.solve(h_phys4, q_phys4.T @ gy_m4)
    gauge_eq_op_err4 = opnorm(hf4_pinv - (q_phys4 @ la.inv(h_phys4) @ q_phys4.T))
    gauge_eq_op_rel4 = gauge_eq_op_err4 / opnorm(hf4_pinv)
    gauge_eq_err4 = float(la.norm(dy_lin4_unit - dy_lin4_proj)) / float(la.norm(dy_lin4_unit))
    _check(
        gauge_eq_op_rel4 < 1e-11 and gauge_eq_err4 < 1e-13,
        "S^2_4 H_F^+ vs gauge-projected equivalence failed: op_rel=%.3e vec_rel=%.3e" % (gauge_eq_op_rel4, gauge_eq_err4),
    )
    dx_lin4_unit = dy_lin4_unit / p4.sw
    dh_lin4_hs = p4.unpack(dx_lin4_unit)
    lin_tr_h0_dh4 = [float(np.real(np.trace(hs4[mu] @ dh_lin4_hs[mu]))) for mu in range(4)]
    _check(
        lin_tr_h0_dh4[0] > 0.0
        and lin_tr_h0_dh4[1] < 0.0
        and lin_tr_h0_dh4[2] < 0.0
        and abs(lin_tr_h0_dh4[1] - lin_tr_h0_dh4[2]) < 1e-13
        and abs(lin_tr_h0_dh4[3]) < 1e-15,
        "S^2_4 linear-response per-axis Tr(h0_mu dh_mu) tidal anisotropy sign check failed",
    )

    lr_s2_runs = {}
    for gm_val in (1e-4, 1e-3):
        x_nl, opt_rec = solve_coupled_unconstrained(x4 + gm_val * dx_lin4_unit, p4, phi4, gm_val, gtol=1e-10, polish_target=1e-13)
        _check(opt_rec["lbfgsb_success"] and opt_rec["grad_inf_norm"] < 1e-10, "S^2_4 linear-response optimization failed at g_m=%g" % gm_val)
        dy_nl = (x_nl - x4) * p4.sw
        dy_nl_phys = q_phys4 @ (q_phys4.T @ dy_nl)
        dy_pred = gm_val * dy_lin4_unit
        rel_err_phys = float(la.norm(dy_nl_phys - dy_pred)) / float(la.norm(dy_pred))
        rel_err_full = float(la.norm(dy_nl - dy_pred)) / float(la.norm(dy_pred))
        lr_s2_runs["%.0e" % gm_val] = {
            "g_m": gm_val,
            "optimization": opt_rec,
            "norm_dy_lin": float(la.norm(dy_pred)),
            "norm_dy_nl_phys": float(la.norm(dy_nl_phys)),
            "rel_err_phys_subspace": rel_err_phys,
            "rel_err_full_space": rel_err_full,
        }
    _check(lr_s2_runs["1e-04"]["rel_err_phys_subspace"] < 5e-4, "S^2_4 g_m=1e-4 rel_err >= 5e-4")
    _check(lr_s2_runs["1e-03"]["rel_err_phys_subspace"] < 5e-3, "S^2_4 g_m=1e-3 rel_err >= 5e-3")
    ratio_s2 = lr_s2_runs["1e-03"]["rel_err_phys_subspace"] / lr_s2_runs["1e-04"]["rel_err_phys_subspace"]
    _check(abs(ratio_s2 - 10.0) < 0.05, "S^2_4 relative error does not scale linearly as O(g_m): ratio=%.4f" % ratio_s2)

    print(
        "  S^2_4 linear response: inertia=0/22/42, ||H_DK-H_FD||_F <= %s, ||Q_sym^T g_m|| <= %s, "
        "rel_err(1e-4)=%.3e (<5e-4), rel_err(1e-3)=%.3e (<5e-3), O(g_m) ratio=%.4f"
        % (
            fmt_up(dk_vs_fd_4),
            fmt_up(sym_orth_4),
            lr_s2_runs["1e-04"]["rel_err_phys_subspace"],
            lr_s2_runs["1e-03"]["rel_err_phys_subspace"],
            ratio_s2,
        )
    )

    out["S2_4"] = {
        "N": 4,
        "r_star": r4,
        "hessian_dim": 64,
        "n_neg": n_neg4,
        "n_zero": n_zero4,
        "n_pos_physical": n_pos4,
        "min_positive_hessian_eig": float(ev_h4[22]),
        "max_abs_zero_hessian_eig": float(np.max(np.abs(ev_h4[:22]))),
        "dk_vs_fd_hessian_fro_diff": dk_vs_fd_4,
        "symmetry_orbit_rank": rk4,
        "hessian_on_symmetry_orbit_opnorm": hq_sym4,
        "zero_projector_diff_opnorm": proj_diff4,
        "matter_grad_sym_projection_2norm": sym_orth_4,
        "linear_response_per_axis_Tr_h0_dh_over_gm": lin_tr_h0_dh4,
        "pinv_vs_gauge_projected_operator_opnorm_diff": gauge_eq_op_err4,
        "pinv_vs_gauge_projected_operator_rel_opnorm_diff": gauge_eq_op_rel4,
        "pinv_vs_gauge_projected_rel_diff": gauge_eq_err4,
        "nonlinear_vs_linear_runs": lr_s2_runs,
        "rel_err_ratio_1e-3_over_1e-4": ratio_s2,
    }

    # --- 2. Converged Phase III N = 6 (seed = 11: 45 symmetry zero modes, 99 positive physical modes) ---
    p6, x6, hs6 = p3_ctx["packer"], p3_ctx["xstar"], p3_ctx["hs"]
    phi6_eq = p3_ctx["phi_src_eq_minvar"]
    phi6_sym = p3_ctx["phi_src_eq_d2d_paired_h3_even"]
    phi6_23 = p3_ctx["phi_src_plane23_bloch"]
    phi6_kram = p3_ctx["phi_src_plane23_kramers_doublet"]

    hf6, lam6 = analytic_dk_frob_hessian(hs6, p6)
    hf6_fd, hf6_asym = fd_frob_hessian(x6, p6, h_eps=1e-5)
    dk_vs_fd_6 = fro(hf6 - hf6_fd)
    _check(dk_vs_fd_6 < 1e-6 and hf6_asym < 1e-6, "Phase III N=6 analytic DK vs FD Hessian mismatch: %.3e" % dk_vs_fd_6)

    ev_h6, u_h6 = la.eigh(hf6)
    n_neg6 = int(np.sum(ev_h6 < -1e-6))
    n_zero6 = int(np.sum(np.abs(ev_h6) <= 1e-6))
    n_pos6 = int(np.sum(ev_h6 > 1e-6))
    _check(n_neg6 == 0 and n_zero6 == 45 and n_pos6 == 99, "Phase III N=6 Hessian inertia (%d,%d,%d) != (0,45,99)" % (n_neg6, n_zero6, n_pos6))

    t_sym6 = symmetry_tangent(x6, p6)
    ut6, st6, _ = la.svd(t_sym6, full_matrices=True)
    rk6 = int(np.sum(st6 > 1e-8 * st6[0]))
    _check(rk6 == 45, "Phase III N=6 symmetry tangent rank %d != 45" % rk6)
    q_sym6, q_phys6 = ut6[:, :rk6], ut6[:, rk6:]
    hq_sym6 = opnorm(hf6 @ q_sym6)
    proj_diff6 = opnorm(q_sym6 @ q_sym6.T - u_h6[:, :45] @ u_h6[:, :45].T)
    _check(hq_sym6 < 1e-9 and proj_diff6 < 1e-6, "Phase III N=6 symmetry zero-space mismatch")

    mask_pos6 = ev_h6 > 1e-6
    hf6_pinv = (u_h6[:, mask_pos6] / ev_h6[mask_pos6]) @ u_h6[:, mask_pos6].T
    h_phys6 = 0.5 * (q_phys6.T @ hf6 @ q_phys6 + (q_phys6.T @ hf6 @ q_phys6).T)
    gauge_eq_op_err6 = opnorm(hf6_pinv - (q_phys6 @ la.inv(h_phys6) @ q_phys6.T))
    gauge_eq_op_rel6 = gauge_eq_op_err6 / opnorm(hf6_pinv)
    _check(
        gauge_eq_op_err6 < 1e-7 and gauge_eq_op_rel6 < 1e-9,
        "Phase III N=6 full-operator H_F^+ vs Q_phys H_phys^-1 Q_phys^T diff too large: abs=%.3e rel=%.3e"
        % (gauge_eq_op_err6, gauge_eq_op_rel6),
    )
    v_soft6 = u_h6[:, 45]
    lam_soft6 = float(ev_h6[45])
    lam_second6 = float(ev_h6[46])
    lam47_over_lam46_ratio = lam_second6 / lam_soft6
    inv_lam46_amplification = 1.0 / lam_soft6
    _check(
        290.0 < lam47_over_lam46_ratio < 300.0 and 65.0 < inv_lam46_amplification < 70.0,
        "Phase III N=6 soft-mode eigenvalue ratio out of expected range",
    )

    # (2a) Primary symmetry-stationary rank-1 equatorial coherent state |v_eq*> (<h_2*>=0, unconstrained!)
    em6_eq, gx_m6_eq = matter_eg(x6, p6, phi6_eq)
    gy_m6_eq = gx_m6_eq / p6.sw
    sym_orth_6_eq = float(la.norm(q_sym6.T @ gy_m6_eq))
    _check(sym_orth_6_eq < 1e-12, "Phase III N=6 symmetry-stationary equatorial source not orthogonal to Q_sym: %.3e" % sym_orth_6_eq)
    dy_lin6_eq = -hf6_pinv @ gy_m6_eq
    dy_lin6_eq_proj = -q_phys6 @ la.solve(h_phys6, q_phys6.T @ gy_m6_eq)
    gauge_eq_err6 = float(la.norm(dy_lin6_eq - dy_lin6_eq_proj)) / float(la.norm(dy_lin6_eq))
    _check(gauge_eq_err6 < 1e-8, "Phase III N=6 H_F^+ vs gauge-projected equivalence failed: %.3e" % gauge_eq_err6)
    dx_lin6_eq = dy_lin6_eq / p6.sw

    lr_p3_eq_runs = {}
    for gm_val in (1e-5, 1e-4, 1e-3):
        x_nl, opt_rec = solve_coupled_unconstrained(x6 + gm_val * dx_lin6_eq, p6, phi6_eq, gm_val, gtol=1e-10, polish_target=1e-13)
        _check(opt_rec["lbfgsb_success"] and opt_rec["grad_inf_norm"] < 1e-10, "Phase III N=6 unconstrained linear-response failed at g_m=%g" % gm_val)
        dy_nl = (x_nl - x6) * p6.sw
        dy_nl_phys = q_phys6 @ (q_phys6.T @ dy_nl)
        dy_pred = gm_val * dy_lin6_eq
        rel_err_phys = float(la.norm(dy_nl_phys - dy_pred)) / float(la.norm(dy_pred))
        lr_p3_eq_runs["%.0e" % gm_val] = {
            "g_m": gm_val,
            "optimization": opt_rec,
            "norm_dy_lin": float(la.norm(dy_pred)),
            "norm_dy_nl_phys": float(la.norm(dy_nl_phys)),
            "rel_err_phys_subspace": rel_err_phys,
        }
    ratio_p3_low = lr_p3_eq_runs["1e-04"]["rel_err_phys_subspace"] / lr_p3_eq_runs["1e-05"]["rel_err_phys_subspace"]
    ratio_p3_hi = lr_p3_eq_runs["1e-03"]["rel_err_phys_subspace"] / lr_p3_eq_runs["1e-04"]["rel_err_phys_subspace"]
    emp_slope_low = lr_p3_eq_runs["1e-05"]["rel_err_phys_subspace"] / 1e-5
    _check(lr_p3_eq_runs["1e-05"]["rel_err_phys_subspace"] < 5e-4, "Phase III N=6 g_m=1e-5 rel_err >= 5e-4")
    _check(lr_p3_eq_runs["1e-04"]["rel_err_phys_subspace"] < 5e-3, "Phase III N=6 g_m=1e-4 rel_err >= 5e-3")
    _check(lr_p3_eq_runs["1e-03"]["rel_err_phys_subspace"] < 3e-2, "Phase III N=6 g_m=1e-3 rel_err >= 3e-2")
    _check(abs(ratio_p3_low - 10.0) < 0.15 and abs(ratio_p3_hi - 10.0) < 0.6, "Phase III N=6 O(g_m) scaling failed")

    # (2b) Two-source D_{2d}-paired h_3-even equatorial control on the orbit-constrained physical slice
    #      (orthogonal to h_3-odd soft mode lambda_46, while Q_sym^T nabla_F E_matter != 0 in SU(6))
    _, gx_m6_sym = matter_eg(x6, p6, phi6_sym)
    gy_m6_sym = gx_m6_sym / p6.sw
    sym_orth_6_sym = float(la.norm(q_sym6.T @ gy_m6_sym))
    shift_norm_sym = float(la.norm(t_sym6[:, :4].T @ gy_m6_sym))
    su6_raw_norm_sym = float(la.norm(t_sym6[:, 4:39].T @ gy_m6_sym))
    so4_norm_sym = float(la.norm(t_sym6[:, 39:45].T @ gy_m6_sym))
    _check(
        shift_norm_sym < 1e-14 and so4_norm_sym < 1e-14 and sym_orth_6_sym > 1e-2,
        "D_{2d}-paired two-source control expected nonzero SU(6) orbit gradient projection",
    )
    soft_dot_sym = abs(float(v_soft6 @ gy_m6_sym))
    _check(soft_dot_sym < 1e-8, "D_{2d}-paired h_3-even equatorial source not orthogonal to h_3-odd soft mode: %.3e" % soft_dot_sym)
    dy_lin6_sym = -hf6_pinv @ gy_m6_sym
    z_lin6_sym = q_phys6.T @ dy_lin6_sym
    gauge_eq_err6_sym = float(la.norm(dy_lin6_sym - (-q_phys6 @ la.solve(h_phys6, q_phys6.T @ gy_m6_sym)))) / float(la.norm(dy_lin6_sym))
    _check(gauge_eq_err6_sym < 1e-8, "Phase III N=6 H_F^+ vs slice-projected equivalence failed on D_{2d}-paired source: %.3e" % gauge_eq_err6_sym)

    lr_p3_even_runs = {}
    for gm_val in (1e-4, 1e-3):
        z_nl, _, opt_rec = solve_coupled_physical_slice(
            gm_val * z_lin6_sym, x6, p6, q_phys6, phi6_sym, gm_val, target=1e-13, q_sym=q_sym6
        )
        _check(opt_rec["lbfgsb_success"] and opt_rec["slice_grad_inf_norm"] < 1e-10, "Phase III N=6 slice optimization failed")
        _check(
            opt_rec["coupled_grad_sym_projection_2norm"] > 1e-6,
            "Orbit-constrained slice Q_sym Lagrange reaction unexpectedly vanished",
        )
        z_pred = gm_val * z_lin6_sym
        rel_err = float(la.norm(z_nl - z_pred)) / float(la.norm(z_pred))
        lr_p3_even_runs["%.0e" % gm_val] = {
            "g_m": gm_val,
            "optimization": opt_rec,
            "norm_dy_lin": float(la.norm(z_pred)),
            "rel_err_phys_subspace": rel_err,
        }
    _check(lr_p3_even_runs["1e-04"]["rel_err_phys_subspace"] < 5e-4, "Phase III N=6 D2d-paired slice g_m=1e-4 rel_err >= 5e-4")
    _check(lr_p3_even_runs["1e-03"]["rel_err_phys_subspace"] < 5e-3, "Phase III N=6 D2d-paired slice g_m=1e-3 rel_err >= 5e-3")
    ratio_p3_even = lr_p3_even_runs["1e-03"]["rel_err_phys_subspace"] / lr_p3_even_runs["1e-04"]["rel_err_phys_subspace"]
    _check(abs(ratio_p3_even - 10.0) < 0.05, "Phase III N=6 D2d-paired slice O(g_m) scaling failed")

    # Also verify operator equivalence & record baseline Q_sym projection on (2,3)-plane Bloch and Kramers-doublet sources
    _, gx_m6_23 = matter_eg(x6, p6, phi6_23)
    gy_m6_23 = gx_m6_23 / p6.sw
    sym_norm_23 = float(la.norm(q_sym6.T @ gy_m6_23))
    shift_norm_23 = float(la.norm(t_sym6[:, :4].T @ gy_m6_23))
    so4_norm_23 = float(la.norm(t_sym6[:, 39:45].T @ gy_m6_23))
    _check(shift_norm_23 < 1e-14 and so4_norm_23 < 1e-14 and sym_norm_23 > 1e-2, "Unexpected symmetry projection pattern on (2,3) Bloch source")
    dy_23_pinv = -hf6_pinv @ gy_m6_23
    dy_23_proj = -q_phys6 @ la.solve(h_phys6, q_phys6.T @ gy_m6_23)
    gauge_eq_23 = float(la.norm(dy_23_pinv - dy_23_proj)) / float(la.norm(dy_23_pinv))
    _check(gauge_eq_23 < 1e-8, "Gauge-projected equivalence failed on (2,3) Bloch source: %.3e" % gauge_eq_23)

    _, gx_m6_kram = matter_eg(x6, p6, phi6_kram)
    gy_m6_kram = gx_m6_kram / p6.sw
    sym_norm_kram = float(la.norm(q_sym6.T @ gy_m6_kram))
    _check(sym_norm_kram > 1e-2, "Expected nonzero SU(6) orbit gradient projection on (2,3)-plane Kramers-doublet projector")

    print(
        "  Phase III N=6 linear response: inertia=0/45/99 (soft lam_46=%.6f, lam_47=%.4f, ratio=%.2f), ||H_DK-H_FD||_F <= %s; "
        "unconstrained rank-1 eq source (||Q_sym^T g_m|| <= %s): rel_err(1e-5,1e-4,1e-3)=(%.3e, %.3e, %.3e) [ratios %.2f, %.2f]; "
        "soft-mode-decoupled D2d-paired h3-even orbit-constrained slice (||Q_sym^T g_m||=%.4e): rel_err(1e-4)=%.3e, rel_err(1e-3)=%.3e, ratio=%.4f"
        % (
            lam_soft6,
            lam_second6,
            lam47_over_lam46_ratio,
            fmt_up(dk_vs_fd_6),
            fmt_up(sym_orth_6_eq),
            lr_p3_eq_runs["1e-05"]["rel_err_phys_subspace"],
            lr_p3_eq_runs["1e-04"]["rel_err_phys_subspace"],
            lr_p3_eq_runs["1e-03"]["rel_err_phys_subspace"],
            ratio_p3_low,
            ratio_p3_hi,
            sym_orth_6_sym,
            lr_p3_even_runs["1e-04"]["rel_err_phys_subspace"],
            lr_p3_even_runs["1e-03"]["rel_err_phys_subspace"],
            ratio_p3_even,
        )
    )

    exp_h3_plus = float(p3_ctx["minvar_source_info"]["expectation_h_plus"][3])
    out["phase_III_N6"] = {
        "N": 6,
        "seed": 11,
        "hessian_dim": 144,
        "n_neg": n_neg6,
        "n_zero": n_zero6,
        "n_pos_physical": n_pos6,
        "soft_mode_lambda_46": lam_soft6,
        "second_physical_lambda_47": lam_second6,
        "lam47_over_lam46_ratio": lam47_over_lam46_ratio,
        "inv_lam46_amplification": inv_lam46_amplification,
        "max_abs_zero_hessian_eig": float(np.max(np.abs(ev_h6[:45]))),
        "dk_vs_fd_hessian_fro_diff": dk_vs_fd_6,
        "symmetry_orbit_rank": rk6,
        "hessian_on_symmetry_orbit_opnorm": hq_sym6,
        "zero_projector_diff_opnorm": proj_diff6,
        "pinv_vs_gauge_projected_operator_opnorm_diff": gauge_eq_op_err6,
        "pinv_vs_gauge_projected_operator_rel_opnorm_diff": gauge_eq_op_rel6,
        "unconstrained_rank1_equatorial_minvar_source": {
            "matter_grad_sym_projection_2norm": sym_orth_6_eq,
            "soft_mode_coupling_abs": abs(float(v_soft6 @ gy_m6_eq)),
            "pinv_vs_gauge_projected_rel_diff": gauge_eq_err6,
            "empirical_rel_err_slope_at_1e-5": emp_slope_low,
            "soft_mode_amplification_note": (
                "Rank-1 equatorial source (<h_2*>~0, <h_3*>=%+.5f) couples to the h_3-odd soft mode "
                "lambda_46 = %.6f (%.2fx below lambda_47 = %.4f), giving perturbative parameter "
                "g_m / lambda_46 = %.2f g_m and asymptotic O(g_m) linear scaling across g_m in {1e-5, 1e-4, 1e-3} "
                "(observed decade ratios %.2f and %.2f; empirical slope %.2f g_m)."
                % (
                    exp_h3_plus,
                    lam_soft6,
                    lam47_over_lam46_ratio,
                    lam_second6,
                    inv_lam46_amplification,
                    ratio_p3_low,
                    ratio_p3_hi,
                    emp_slope_low,
                )
            ),
            "runs": lr_p3_eq_runs,
            "rel_err_ratio_1e-4_over_1e-5": ratio_p3_low,
            "rel_err_ratio_1e-3_over_1e-4": ratio_p3_hi,
        },
        "soft_mode_decoupled_d2d_paired_h3_even_orbit_constrained_slice": {
            "matter_grad_sym_projection_2norm": sym_orth_6_sym,
            "shift_projection_2norm": shift_norm_sym,
            "su6_raw_projection_2norm": su6_raw_norm_sym,
            "so4_projection_2norm": so4_norm_sym,
            "is_full_orbit_stationary_source": bool(sym_orth_6_sym < 1e-10),
            "soft_mode_coupling_abs": soft_dot_sym,
            "pinv_vs_gauge_projected_rel_diff": gauge_eq_err6_sym,
            "stationarity_scope_note": (
                "Because the two-source D_{2d}-paired h_3-even control has nonzero SU(6) orbit gradient "
                "projection ||Q_sym^T nabla_F E_matter(h*)||_2 = %.6f > 0, freezing all 45 orbit coordinates "
                "defines an orbit-constrained physical slice (Q_phys^T nabla_F S_coupled = 0 with nonzero "
                "Lagrange force Q_sym^T nabla_F S_coupled != 0), directly verifying the constrained-slice "
                "IFT linear-response formula z(g_m) = -g_m H_phys^{-1} Q_phys^T nabla_F E_matter + O(g_m^2)."
                % sym_orth_6_sym
            ),
            "runs": lr_p3_even_runs,
            "rel_err_ratio_1e-3_over_1e-4": ratio_p3_even,
        },
        "plane23_bloch_gauge_projection_check": {
            "shift_projection_2norm": shift_norm_23,
            "so4_projection_2norm": so4_norm_23,
            "su6_gauge_projection_2norm": sym_norm_23,
            "pinv_vs_gauge_projected_rel_diff": gauge_eq_23,
            "plane23_kramers_doublet_baseline_sym_projection_2norm": sym_norm_kram,
        },
        "_q_phys": q_phys6,
        "_q_sym": q_sym6,
    }

    # --- 3. Theorem 5.1(c): Restricted Radial-Ansatz Contraction ---
    breath_rows = {}
    for label, packer, xstar, hf_mat, lam_d, phi_s, dy_lin_u, expect_rad_eig in (
        ("S2_4", p4, x4, hf4, lam4, phi4, dy_lin4_unit, True),
        ("phase_III_N6", p6, x6, hf6, lam6, phi6_eq, dy_lin6_eq, False),
    ):
        e_m, gx_m = matter_eg(xstar, packer, phi_s)
        euler_lhs = float(xstar @ gx_m)
        euler_err = abs(euler_lhs - 2.0 * e_m)
        _check(e_m > 0.0 and euler_err < 1e-14, "%s Euler degree-2 homogeneity failed" % label)

        # Analytic radial curvature d^2 S_pure(e^s h*)/ds^2|_{s=0} = 4 sum_k lam_k^4 V''(lam_k^2)
        u_vals = lam_d * lam_d
        _, v1_r, v2_r = pot_V_all(u_vals, packer.N)
        rad_first_analytic = float(2.0 * np.sum(u_vals * v1_r))
        kappa_rad_analytic = float(4.0 * np.sum((u_vals * u_vals) * v2_r))
        eps_s = 1e-5
        xp_s = math.exp(eps_s) * xstar
        xm_s = math.exp(-eps_s) * xstar
        ds_p = float(xp_s @ pure_block_eg(xp_s, packer)[1])
        ds_m = float(xm_s @ pure_block_eg(xm_s, packer)[1])
        kappa_rad_fd = (ds_p - ds_m) / (2.0 * eps_s)
        kappa_rel_err = abs(kappa_rad_analytic - kappa_rad_fd) / kappa_rad_analytic
        _check(abs(rad_first_analytic) < 1e-10 and kappa_rad_analytic > 0.0 and kappa_rel_err < 1e-9, "%s radial curvature check failed" % label)

        ds_breath_per_gm = -2.0 * e_m / kappa_rad_analytic
        _check(ds_breath_per_gm < 0.0, "%s radial breathing slope not strictly negative" % label)

        ystar = xstar * packer.sw
        u_rad = ystar / float(la.norm(ystar))
        hu_rad = hf_mat @ u_rad
        lam_rad_rq = float(u_rad @ hu_rad)
        rad_eig_resid = float(la.norm(hu_rad - lam_rad_rq * u_rad)) / max(1.0, abs(lam_rad_rq))
        full_lin_rad_proj = float(ystar @ dy_lin_u) / float(ystar @ ystar)
        breath_vs_full_diff = abs(full_lin_rad_proj - ds_breath_per_gm)
        _check(full_lin_rad_proj < 0.0, "%s full linear-response Tr(R^2) shift not negative" % label)
        if expect_rad_eig:
            _check(rad_eig_resid < 1e-13 and breath_vs_full_diff < 1e-15, "S^2_4 radial eigenvector residual check failed")
        else:
            _check(rad_eig_resid > 1e-3, "Phase III N=6 radial vector unexpectedly an exact H_F eigenvector")

        breath_rows[label] = {
            "E_matter": e_m,
            "euler_inner_product_x_dot_grad": euler_lhs,
            "euler_homogeneity_abs_err": euler_err,
            "radial_stationarity_residual": rad_first_analytic,
            "d2S_pure_ds2_analytic": kappa_rad_analytic,
            "d2S_pure_ds2_central_fd": kappa_rad_fd,
            "d2S_pure_ds2_rel_diff": kappa_rel_err,
            "delta_s_breath_over_g_m": ds_breath_per_gm,
            "full_H_pinv_radial_projection_over_g_m": full_lin_rad_proj,
            "abs_diff_breath_vs_full_H_pinv_rad_proj": breath_vs_full_diff,
            "radial_hessian_rayleigh_quotient": lam_rad_rq,
            "radial_eigenvector_rel_residual": rad_eig_resid,
            "radial_vector_is_exact_hessian_eigenvector": bool(rad_eig_resid < 1e-12),
        }
        print(
            "  Restricted radial ansatz [%s]: <x*,grad E_m>=2 E_m (err <= %s), d^2S/ds^2=%.6f > 0, "
            "ds_breath/g_m = %.6f < 0 (full H_F^+ radial proj = %.6f < 0)"
            % (label, fmt_up(euler_err), kappa_rad_analytic, ds_breath_per_gm, full_lin_rad_proj)
        )

    out["restricted_radial_ansatz_contraction"] = {
        "statement": (
            "On the restricted 1-parameter radial family e^s h* around any radially stationary background h* of "
            "S_pure with D_K(h*) Phi_src != 0, E_matter(e^s h*) = e^{2s} E_matter(h*) > 0 and d^2 S_pure(e^s h*)/ds^2|_0 > 0 "
            "give delta s_breath = -2 g_m E_matter(h*) / (d^2 S_pure / ds^2|_0) < 0 (exact full-Hessian radial projection "
            "when y* is an H_F eigenvector, as on S^2_4, and numerically verified negative alongside full H_F^+ on Phase III N=6). "
            "Uniform first-order Connes-distance stretching holds on the scaled ansatz e^{s(g_m)} h*, whereas full unconstrained "
            "anisotropic deformations satisfy the exact coupled virial identity d/ds S_pure[D_K[e^s h(g_m)]]|_{s=0} = "
            "-2 g_m E_matter(h(g_m)) <= 0 (for g_m >= 0) at every full stationary point h(g_m)---strictly < 0 whenever "
            "g_m E_matter(h(g_m)) > 0---while permitting source-dependent shifts on individual endpoint pairs."
        ),
        "verifications": breath_rows,
    }
    return out


# ---------------------------------------------------------------------------
# Section 5.1: Full Nonlinear Backreaction Scans g_m in {0.0, 0.05, 0.15, 0.30}
# ---------------------------------------------------------------------------
def _coupled_virial_diagnostics(x_sol, packer, phi_src, g_m):
    """Verify exact coupled virial identity d/ds S_pure[D_K[e^s h(g_m)]]|_{s=0} == -2 g_m E_matter(h(g_m)) <= 0
    (for g_m >= 0, strictly < 0 whenever g_m E_matter(h(g_m)) > 0) at any unconstrained stationary point x_sol of S_coupled."""
    _, gx_p = pure_block_eg(x_sol, packer)
    e_m, _ = matter_eg(x_sol, packer, phi_src)
    ds_pure = float(x_sol @ gx_p)
    eps_v = 1e-6
    ep_plus = pure_block_eg(math.exp(eps_v) * x_sol, packer)[0]
    ep_minus = pure_block_eg(math.exp(-eps_v) * x_sol, packer)[0]
    ds_pure_fd = (ep_plus - ep_minus) / (2.0 * eps_v)
    fd_err = abs(ds_pure - ds_pure_fd)
    virial_rhs = -2.0 * g_m * e_m
    virial_err = abs(ds_pure - virial_rhs)
    _check(
        fd_err < 1e-8 and virial_err < 1e-9,
        "Coupled virial identity failed at g_m=%g: virial_err=%.3e fd_err=%.3e" % (g_m, virial_err, fd_err),
    )
    if g_m >= 0.0:
        _check(ds_pure <= 1e-9, "Stationary coupled solution at g_m=%g violated nonpositivity dS_pure/ds <= 0" % g_m)
    if g_m * e_m > 0.0:
        _check(ds_pure < 0.0, "Stationary coupled solution with g_m*E_matter > 0 not strictly < 0 at g_m=%g" % g_m)
    else:
        _check(abs(ds_pure) < 1e-9, "Stationary coupled solution with g_m*E_matter == 0 gave nonzero dS_pure/ds")
    return {
        "dS_pure_ds_at_stationary": ds_pure,
        "minus_2_gm_E_matter": virial_rhs,
        "virial_identity_abs_err": virial_err,
        "dS_pure_ds_central_fd_err": fd_err,
        "strict_contraction_side": bool(g_m * e_m > 0.0 and ds_pure < 0.0),
    }


def _radius_normalized_arrival_diagnostics(pks, r2_mean, pks0, r2_mean0, d_ns):
    """Compare raw compact-geometry revival-peak times t_k against uniform radial-breathing
    dilation 1 / R_bar(g_m) (R_bar := sqrt(Tr(R^2)/N)) and Connes distance d_D(N, S)."""
    r_bar = math.sqrt(r2_mean)
    r_bar0 = math.sqrt(r2_mean0)
    breath_scale = r_bar0 / r_bar
    norm_list = []
    for idx in (0, 1):
        tk = float(pks[idx]["t_peak"])
        tk0 = float(pks0[idx]["t_peak"])
        tk_pred = tk0 * breath_scale
        tk_rbar = tk * r_bar
        rel_vs_breath_pct = 100.0 * (tk - tk_pred) / tk_pred
        norm_list.append({
            "t_times_R_bar": tk_rbar,
            "t_breathing_dilation_pred": tk_pred,
            "rel_shift_vs_breathing_pct": rel_vs_breath_pct,
            "t_over_d_D_NS": tk / float(d_ns),
        })
    return r_bar, norm_list[0], norm_list[1]


def _source_stabilizer_and_pole_alignment(xstar, x_sol, packer, p_src_mat, pole_axis, v_n_base, v_s_base):
    """Measure residual drift along the exact source-stabilizer subgroup Stab(P_src) <= SU(N)
    (unitary conjugations [T, P_src] = 0 that leave S_coupled invariant) and record moving
    spectral-pole overlaps |<v_{N,S}(0) | v_{N,S}(h_pole(g_m))>| in the fixed continuation frame."""
    n = packer.N
    tb = gellmann_basis(n)
    na = tb.shape[0]
    comm_c = np.column_stack([(tb[a] @ p_src_mat - p_src_mat @ tb[a]).ravel() for a in range(na)])
    comm_real = np.vstack([comm_c.real, comm_c.imag])
    _, sv, vt = la.svd(comm_real, full_matrices=True)
    null_mask = np.ones(na, dtype=bool)
    null_mask[: len(sv)] = sv < 1e-12
    null_vecs = vt.T[:, null_mask]
    hs0 = packer.unpack(xstar)
    stab_cols = []
    for k in range(null_vecs.shape[1]):
        c_real = null_vecs[:, k]
        t_gen = herm(np.tensordot(c_real, tb, axes=(0, 0)))
        stab_cols.append(packer.sw * packer.pack([1.0j * (t_gen @ h - h @ t_gen) for h in hs0]))
    dy = (x_sol - xstar) * packer.sw
    dy_norm = float(la.norm(dy))
    if stab_cols and dy_norm > 0.0:
        t_stab = np.column_stack(stab_cols)
        u_st, s_st, _ = la.svd(t_stab, full_matrices=False)
        rk_st = int(np.sum(s_st > 1e-8 * s_st[0]))
        q_st = u_st[:, :rk_st]
        stab_proj = float(la.norm(q_st.T @ dy))
        stab_rel = stab_proj / dy_norm
    else:
        rk_st = len(stab_cols)
        stab_proj = 0.0
        stab_rel = 0.0
    hs_cur = packer.unpack(x_sol)
    _, u_p = la.eigh(herm(hs_cur[pole_axis]))
    vn_cur, vs_cur = fix_phase(u_p[:, -1]), fix_phase(u_p[:, 0])
    return {
        "source_stabilizer_orbit_rank": int(rk_st),
        "stabilizer_tangent_drift_2norm": stab_proj,
        "stabilizer_tangent_drift_rel": stab_rel,
        "continuation_frame_pole_north_overlap_abs": float(abs(np.vdot(v_n_base, vn_cur))),
        "continuation_frame_pole_south_overlap_abs": float(abs(np.vdot(v_s_base, vs_cur))),
        "_vn_cur": vn_cur,
        "_vs_cur": vs_cur,
    }


def run_nonlinear_backreaction_scans(s2_ctx, p3_ctx, q_phys6, q_sym6):
    gm_grid = [0.0, 0.05, 0.15, 0.30]
    out = {}

    # --- 1. Fuzzy S^2_4: Localized Equatorial Point Source (theta = pi/2, phi = 0) ---
    p4, x4_0, r4 = s2_ctx["packer"], s2_ctx["xstar"], s2_ctx["r_star"]
    v_n4, v_s4 = s2_ctx["v_north"], s2_ctx["v_south"]
    v_e1_plus, v_e1_minus = s2_ctx["v_src_point"], s2_ctx["v_antipode_point"]
    phi4_pt = s2_ctx["phi_src_point"]
    rho_n4, rho_s4 = proj(v_n4), proj(v_s4)
    rho_e1p, rho_e1m = proj(v_e1_plus), proj(v_e1_minus)
    hs4_0_trless = [herm(h - (float(np.trace(h).real) / 4.0) * np.eye(4, dtype=complex)) for h in p4.unpack(x4_0)]
    frob2_4_0 = [float(np.real(np.trace(h @ h))) for h in hs4_0_trless]

    # Boundary stationary-point virial self-test at h = 0 (E_matter = 0, g_m = 0.30 => dS_pure/ds == 0)
    vir_zero_ctrl = _coupled_virial_diagnostics(np.zeros(p4.ncoord, dtype=float), p4, phi4_pt, 0.30)
    _check(
        not vir_zero_ctrl["strict_contraction_side"] and abs(vir_zero_ctrl["dS_pure_ds_at_stationary"]) == 0.0,
        "Boundary h = 0 stationary virial self-test failed",
    )

    # Exact baseline peak windows on S^2_4 (period 2 pi / r_*)
    t_per4 = 2.0 * math.pi / r4
    win_s2 = [(0.15 * t_per4, 0.48 * t_per4, 401), (0.52 * t_per4, 0.85 * t_per4, 401)]

    s2_point_rows = {}
    x_cur = x4_0.copy()
    pks4_0 = None
    r2_mean4_0 = None
    d_ns4_0 = None
    for gm_val in gm_grid:
        if gm_val == 0.0:
            x_sol = x4_0.copy()
            e0, g0 = pure_block_eg(x_sol, p4)
            base_prov4 = {
                "provenance": "analytic_brentq_stationary_S2_4",
                "E_coupled": float(e0),
                "grad_inf_norm": float(np.max(np.abs(g0))),
                "grad_frob_norm": float(la.norm(g0 / p4.sw)),
            }
            _check(base_prov4["grad_inf_norm"] < 1e-12, "S^2_4 baseline stationarity residual too large")
            opt_rec = None
            ginf_print4 = base_prov4["grad_inf_norm"]
        else:
            x_sol, opt_rec = solve_coupled_unconstrained(x_cur, p4, phi4_pt, gm_val, gtol=1e-10, polish_target=1e-12)
            x_cur = x_sol.copy()
            _check(opt_rec["lbfgsb_success"] and opt_rec["grad_inf_norm"] < 1e-9, "S^2_4 nonlinear solve failed at g_m=%g" % gm_val)
            base_prov4 = None
            ginf_print4 = opt_rec["grad_inf_norm"]

        hs = [herm(h - (float(np.trace(h).real) / 4.0) * np.eye(4, dtype=complex)) for h in p4.unpack(x_sol)]
        r2_mat = herm(sum(h @ h for h in hs))
        r2_src = float(np.real(np.vdot(v_e1_plus, r2_mat @ v_e1_plus)))
        r2_pole = float(np.real(np.vdot(v_n4, r2_mat @ v_n4)))
        r2_mean = float(np.real(np.trace(r2_mat)) / 4.0)

        c_ns = connes_distance_sdp(hs, rho_n4, rho_s4, [("linear_h3", hs[2])])
        c_src_axis = connes_distance_sdp(hs, rho_e1p, rho_e1m, [("linear_h1", hs[0])])
        c_n_to_src = connes_distance_sdp(hs, rho_n4, rho_e1p, [("linear_h3_minus_h1", hs[2] - hs[0])])
        c_src_to_s = connes_distance_sdp(hs, rho_e1p, rho_s4, [("linear_h1_plus_h3", hs[0] + hs[2])])
        _check(
            abs(c_n_to_src["d_D"] - c_src_to_s["d_D"]) < 1e-8,
            "S^2_4 N->src vs src->S meridional symmetry broken beyond SDP tolerance",
        )
        pks = propagate_and_refine_peaks(hs, v_n4, v_s4, win_s2)
        stab_diag4 = _source_stabilizer_and_pole_alignment(x4_0, x_sol, p4, rho_e1p, 2, v_n4, v_s4)
        vir_diag4 = _coupled_virial_diagnostics(x_sol, p4, phi4_pt, gm_val)

        if gm_val == 0.0:
            pks4_0 = pks
            r2_mean4_0 = r2_mean
            d_ns4_0 = c_ns["d_D"]
        r_bar4, early_rn4, late_rn4 = _radius_normalized_arrival_diagnostics(pks, r2_mean, pks4_0, r2_mean4_0, c_ns["d_D"])

        dhs4 = [hs[mu] - hs4_0_trless[mu] for mu in range(4)]
        tr_h0_dh4 = [float(np.real(np.trace(hs4_0_trless[mu] @ dhs4[mu]))) for mu in range(4)]
        frob2_cur4 = [float(np.real(np.trace(hs[mu] @ hs[mu]))) for mu in range(4)]
        frob2_shift4 = [frob2_cur4[mu] - frob2_4_0[mu] for mu in range(4)]
        if gm_val > 0.0:
            _check(
                tr_h0_dh4[0] > 0.0
                and tr_h0_dh4[1] < 0.0
                and tr_h0_dh4[2] < 0.0
                and abs(tr_h0_dh4[1] - tr_h0_dh4[2]) < 1e-7
                and frob2_shift4[0] > 0.0
                and frob2_shift4[1] < 0.0
                and frob2_shift4[2] < 0.0
                and abs(frob2_shift4[3]) < 1e-20,
                "S^2_4 nonlinear per-axis Tr(h0_mu dh_mu) / ||h_mu||_F^2 tidal diagnostic failed at g_m=%g" % gm_val,
            )

        key = "%.2f" % gm_val
        row4 = {
            "g_m": gm_val,
            "coupled_virial_check": vir_diag4,
            "gauge_alignment_diagnostics": stab_diag4,
            "E_pure": float(pure_block_eg(x_sol, p4)[0]),
            "E_matter": float(matter_eg(x_sol, p4, phi4_pt)[0]),
            "R2_src": r2_src,
            "R2_pole": r2_pole,
            "R2_src_over_R2_pole": r2_src / r2_pole,
            "R2_mean": r2_mean,
            "R_bar": r_bar4,
            "per_axis_Tr_h0_dh": tr_h0_dh4,
            "per_axis_frob_sq": frob2_cur4,
            "per_axis_frob_sq_shift": frob2_shift4,
            "d_lin_NS": float(c_ns["candidates"]["linear_h3"]),
            "connes_NS": c_ns,
            "d_NS_rel_change_pct": 100.0 * (c_ns["d_D"] - d_ns4_0) / d_ns4_0,
            "connes_antipodal_through_source": c_src_axis,
            "connes_pole_to_source": c_n_to_src,
            "connes_source_to_south": c_src_to_s,
            "meridional_distance_N_src_plus_src_S": c_n_to_src["d_D"] + c_src_to_s["d_D"],
            "early_peak": pks[0],
            "early_peak_radius_normalized": early_rn4,
            "late_peak": pks[1],
            "late_peak_radius_normalized": late_rn4,
        }
        if gm_val == 0.0:
            row4["baseline_provenance"] = base_prov4
        else:
            row4["optimization"] = opt_rec
        s2_point_rows[key] = row4
        print(
            "  S^2_4 [point eq] g_m=%.2f: |g|_inf <= %s, R2(src)/R2(pole)=%.6f, R2_mean=%.6f, "
            "d_D(src,-src)=%.6f, d_D(N,src)=%.6f, d_D(N,S)=%.6f (%+.4f%%), "
            "t1=%.5f (t1*Rbar=%.5f, vs breath %+.2f%%, P1=%.5f), t2=%.5f (t2*Rbar=%.5f, vs breath %+.2f%%)"
            % (
                gm_val,
                fmt_up(ginf_print4),
                r2_src / r2_pole,
                r2_mean,
                c_src_axis["d_D"],
                c_n_to_src["d_D"],
                c_ns["d_D"],
                s2_point_rows[key]["d_NS_rel_change_pct"],
                pks[0]["t_peak"],
                early_rn4["t_times_R_bar"],
                early_rn4["rel_shift_vs_breathing_pct"],
                pks[0]["P_peak"],
                pks[1]["t_peak"],
                late_rn4["t_times_R_bar"],
                late_rn4["rel_shift_vs_breathing_pct"],
            )
        )

    # Strict physical checks on S^2_4 point source (zero containment slack on exact closed form!)
    keys = ["%.2f" % g for g in gm_grid]
    b0 = s2_point_rows["0.00"]
    d_closed_s2_4 = sum(1.0 / math.sqrt(k * (4 - k)) for k in range(1, 4)) / r4
    _check(
        b0["connes_NS"]["d_low"] <= d_closed_s2_4 <= b0["connes_NS"]["d_up"],
        "S^2_4 g_m=0 numerical SDP enclosure does not contain exact closed-form distance without slack",
    )
    for k_prev, k_cur in zip(keys[:-1], keys[1:]):
        rp, rc = s2_point_rows[k_prev], s2_point_rows[k_cur]
        _check(rc["R2_src_over_R2_pole"] < rp["R2_src_over_R2_pole"] and rc["R2_src_over_R2_pole"] < 1.0, "S^2_4 R2(src)/R2(pole) pinch not strictly < 1")
        _check(rc["R2_mean"] < rp["R2_mean"], "S^2_4 R2_mean did not contract")
        _check(rc["d_lin_NS"] > rp["d_lin_NS"], "S^2_4 d_lin(N,S) did not increase")
        # Proper-distance stretching on endpoint pairs intersecting the source (+e1/-e1, N/src, and src/S)
        _check(
            rc["connes_antipodal_through_source"]["d_low"] > rp["connes_antipodal_through_source"]["d_up"],
            "S^2_4 source-axis Connes distance did not stretch outside numerical SDP gap",
        )
        _check(
            rc["connes_pole_to_source"]["d_low"] > rp["connes_pole_to_source"]["d_up"]
            and rc["connes_source_to_south"]["d_low"] > rp["connes_source_to_south"]["d_up"],
            "S^2_4 pole-to-source or source-to-south Connes distance did not stretch outside numerical SDP gap",
        )
        # Explicit regression check on the observed -1.0260% decrease of unconstrained N-S distance under localized +e1 point source
        _check(
            rc["connes_NS"]["d_up"] < rp["connes_NS"]["d_low"],
            "S^2_4 point-source unconstrained d_D(N,S) interval did not decrease monotonically",
        )
        # Raw revival-peak t_1, t_2 increase slightly, but radius-normalized t_k * R_bar decreases (smaller than trivial 1/R_bar dilation!)
        dt1 = rc["early_peak"]["t_peak"] - rp["early_peak"]["t_peak"]
        dt2 = rc["late_peak"]["t_peak"] - rp["late_peak"]["t_peak"]
        _check(0.0 < dt1 < 0.20 and 0.0 < dt2 < 0.20, "S^2_4 point-source raw peak shift / continuity check failed")
        _check(
            rc["early_peak_radius_normalized"]["t_times_R_bar"] < rp["early_peak_radius_normalized"]["t_times_R_bar"]
            and rc["late_peak_radius_normalized"]["t_times_R_bar"] < rp["late_peak_radius_normalized"]["t_times_R_bar"]
            and rc["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"] < 0.0
            and rc["late_peak_radius_normalized"]["rel_shift_vs_breathing_pct"] < 0.0,
            "S^2_4 point-source radius-normalized t_k * R_bar advancement check failed",
        )
        _check(rc["early_peak"]["P_peak"] > rp["early_peak"]["P_peak"], "S^2_4 point-source early P_1 did not increase")

    # --- 1b. Auxiliary Control on S^2_4: Azimuthally Symmetric Equatorial Belt P_belt ---
    # Closing the phi = +/-pi/2 azimuthal tidal detour verifies direct d_D(N, S) stretching and excess delay beyond 1/R_bar dilation!
    p_belt = np.diag([0.0, 1.0, 1.0, 0.0]).astype(complex) / math.sqrt(2.0)
    phi4_belt, _ = make_phi_src(p_belt)
    s2_belt_rows = {}
    x_cur_b = x4_0.copy()
    r2_b0 = herm(sum(h @ h for h in hs4_0_trless))
    r2_eq_over_pole_b0 = (0.5 * float(np.real(r2_b0[1, 1] + r2_b0[2, 2]))) / float(np.real(r2_b0[0, 0]))
    _check(abs(r2_eq_over_pole_b0 - 1.0) < 1e-14, "S^2_4 baseline belt R2_eq/R2_pole != 1")
    for gm_val in gm_grid:
        if gm_val == 0.0:
            s2_belt_rows["0.00"] = {
                "g_m": 0.0,
                "grad_inf_norm": b0["baseline_provenance"]["grad_inf_norm"],
                "coupled_virial_check": _coupled_virial_diagnostics(x4_0, p4, phi4_belt, 0.0),
                "R2_eq_over_R2_pole": r2_eq_over_pole_b0,
                "R2_mean": b0["R2_mean"],
                "R_bar": b0["R_bar"],
                "connes_NS": b0["connes_NS"],
                "early_peak": b0["early_peak"],
                "early_peak_radius_normalized": b0["early_peak_radius_normalized"],
                "late_peak": b0["late_peak"],
                "late_peak_radius_normalized": b0["late_peak_radius_normalized"],
            }
            continue
        x_sol_b, opt_b = solve_coupled_unconstrained(x_cur_b, p4, phi4_belt, gm_val, gtol=1e-10, polish_target=1e-12)
        x_cur_b = x_sol_b.copy()
        _check(opt_b["lbfgsb_success"] and opt_b["grad_inf_norm"] < 1e-9, "S^2_4 belt solve failed")
        vir_b = _coupled_virial_diagnostics(x_sol_b, p4, phi4_belt, gm_val)
        hs_b = [herm(h - (float(np.trace(h).real) / 4.0) * np.eye(4, dtype=complex)) for h in p4.unpack(x_sol_b)]
        r2_b = herm(sum(h @ h for h in hs_b))
        r2_eq_b = 0.5 * float(np.real(r2_b[1, 1] + r2_b[2, 2]))
        r2_pl_b = float(np.real(r2_b[0, 0]))
        r2_mean_b = float(np.real(np.trace(r2_b)) / 4.0)
        c_ns_b = connes_distance_sdp(hs_b, rho_n4, rho_s4, [("linear_h3", hs_b[2])])
        pks_b = propagate_and_refine_peaks(hs_b, v_n4, v_s4, win_s2)
        r_bar_b, early_rn_b, late_rn_b = _radius_normalized_arrival_diagnostics(pks_b, r2_mean_b, pks4_0, r2_mean4_0, c_ns_b["d_D"])
        s2_belt_rows["%.2f" % gm_val] = {
            "g_m": gm_val,
            "grad_inf_norm": opt_b["grad_inf_norm"],
            "coupled_virial_check": vir_b,
            "R2_eq_over_R2_pole": r2_eq_b / r2_pl_b,
            "R2_mean": r2_mean_b,
            "R_bar": r_bar_b,
            "connes_NS": c_ns_b,
            "early_peak": pks_b[0],
            "early_peak_radius_normalized": early_rn_b,
            "late_peak": pks_b[1],
            "late_peak_radius_normalized": late_rn_b,
        }
    for k_prev, k_cur in zip(keys[:-1], keys[1:]):
        rp, rc = s2_belt_rows[k_prev], s2_belt_rows[k_cur]
        _check(rc["R2_eq_over_R2_pole"] < rp["R2_eq_over_R2_pole"], "S^2_4 belt pinch not monotone")
        _check(rc["connes_NS"]["d_low"] > rp["connes_NS"]["d_up"], "S^2_4 belt d_D(N,S) did not stretch strictly outside numerical SDP gap")
        dt1_b = rc["early_peak"]["t_peak"] - rp["early_peak"]["t_peak"]
        dt2_b = rc["late_peak"]["t_peak"] - rp["late_peak"]["t_peak"]
        _check(0.0 < dt1_b < 0.20 and 0.0 < dt2_b < 0.25, "S^2_4 belt raw peak shift / continuity check failed")
        _check(
            rc["early_peak_radius_normalized"]["t_times_R_bar"] > rp["early_peak_radius_normalized"]["t_times_R_bar"]
            and rc["late_peak_radius_normalized"]["t_times_R_bar"] > rp["late_peak_radius_normalized"]["t_times_R_bar"]
            and rc["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"] > 0.0,
            "S^2_4 belt radius-normalized excess delay beyond 1/R_bar dilation failed",
        )
        _check(rc["early_peak"]["P_peak"] < rp["early_peak"]["P_peak"], "S^2_4 belt P_1 did not decrease monotonically")
    print(
        "  S^2_4 [azimuthal belt control]: d_D(N,S) stretches %.6f -> %.6f -> %.6f -> %.6f, "
        "t1: %.5f -> %.5f (t1*Rbar: %.5f -> %.5f, %+.2f%% vs breath), t2: %.5f -> %.5f"
        % (
            s2_belt_rows["0.00"]["connes_NS"]["d_D"],
            s2_belt_rows["0.05"]["connes_NS"]["d_D"],
            s2_belt_rows["0.15"]["connes_NS"]["d_D"],
            s2_belt_rows["0.30"]["connes_NS"]["d_D"],
            s2_belt_rows["0.00"]["early_peak"]["t_peak"],
            s2_belt_rows["0.30"]["early_peak"]["t_peak"],
            s2_belt_rows["0.00"]["early_peak_radius_normalized"]["t_times_R_bar"],
            s2_belt_rows["0.30"]["early_peak_radius_normalized"]["t_times_R_bar"],
            s2_belt_rows["0.30"]["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
            s2_belt_rows["0.00"]["late_peak"]["t_peak"],
            s2_belt_rows["0.30"]["late_peak"]["t_peak"],
        )
    )

    min_ov_s2_4 = min(
        min(
            s2_point_rows[k]["gauge_alignment_diagnostics"]["continuation_frame_pole_north_overlap_abs"],
            s2_point_rows[k]["gauge_alignment_diagnostics"]["continuation_frame_pole_south_overlap_abs"],
        )
        for k in keys
    )
    max_drift_s2_4 = max(s2_point_rows[k]["gauge_alignment_diagnostics"]["stabilizer_tangent_drift_rel"] for k in keys)
    _check(min_ov_s2_4 > 0.99989 and max_drift_s2_4 < 0.0025, "S^2_4 pole overlap or stabilizer drift out of bounds")

    out["S2_4"] = {
        "closed_form_antipodal_distance_g0": d_closed_s2_4,
        "min_continuation_frame_pole_overlap_abs": min_ov_s2_4,
        "max_stabilizer_tangent_drift_rel": max_drift_s2_4,
        "gauge_convention": (
            "Unconstrained nonlinear solutions are obtained by warm-started L-BFGS-B + Frobenius-metric "
            "Newton-CG continuation from x*(0); fixed-baseline pole-projector observables (P_N(0), P_S(0)) "
            "are reported under this continuation gauge alongside Stab(P_src) tangent-drift diagnostics "
            "(max rel drift %.4f%%) and continuation-frame h_3(g_m) spectral-pole overlaps "
            "|<v_{N,S}(0)|v_{N,S}(h_3(g_m))>| (min %.6f)."
            % (100.0 * max_drift_s2_4, min_ov_s2_4)
        ),
        "equatorial_point_source_scan": s2_point_rows,
        "azimuthal_equatorial_belt_control_scan": s2_belt_rows,
        "geometric_interpretation_note": (
            "Measured endpoint facts on S^2_4: for the localized point source at (theta=pi/2, phi=0), "
            "d_D(+e1,-e1), d_D(N,src), and d_D(src,S) increase monotonically outside the <1e-6 numerical SDP gap, "
            "while unconstrained d_D(N,S) decreases by %+.4f%% at g_m=0.30 and radius-normalized arrival times "
            "t_1 * R_bar (%+.2f%%) and t_2 * R_bar (%+.2f%%) slightly advance relative to trivial 1/R_bar breathing "
            "dilation. Computed per-axis traces confirm Tr(h_1(0) dh_1) = %+.6f > 0 while Tr(h_2(0) dh_2) = "
            "Tr(h_3(0) dh_3) = %+.6f < 0 at g_m=0.30 (heuristic azimuthal-slack picture; no geodesic path "
            "reconstruction is performed). For the U(1)-symmetric equatorial belt P_belt, d_D(N,S) stretches "
            "monotonically (%.6f -> %.6f) and t_1 * R_bar exhibits genuine excess delay (%+.2f%% beyond 1/R_bar)."
            % (
                s2_point_rows["0.30"]["d_NS_rel_change_pct"],
                s2_point_rows["0.30"]["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
                s2_point_rows["0.30"]["late_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
                s2_point_rows["0.30"]["per_axis_Tr_h0_dh"][0],
                s2_point_rows["0.30"]["per_axis_Tr_h0_dh"][1],
                s2_belt_rows["0.00"]["connes_NS"]["d_D"],
                s2_belt_rows["0.30"]["connes_NS"]["d_D"],
                s2_belt_rows["0.30"]["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
            )
        ),
    }

    # --- 2. Emergent Phase III N = 6 (seed = 11, principal Gram axes, polar axis a_3 [0-based index 2]) ---
    p6, x6_0 = p3_ctx["packer"], p3_ctx["xstar"]
    v_n6, v_s6 = p3_ctx["v_north"], p3_ctx["v_south"]
    v_eq6 = p3_ctx["v_eq_minvar_plus"]
    phi6_eq = p3_ctx["phi_src_eq_minvar"]
    rho_n6, rho_s6 = proj(v_n6), proj(v_s6)

    # Early focusing peak (t_1 ~ 17.00, P_1(0) = 0.6264) and late focusing peak (t_2 ~ 50.83, P_2(0) = 0.5289)
    win_p3 = [(14.0, 21.0, 301), (46.0, 55.0, 301)]

    p3_unconstrained_rows = {}
    x_cur6 = x6_0.copy()
    pks6_0 = None
    r2_mean6_0 = None
    for gm_val in gm_grid:
        if gm_val == 0.0:
            x_sol6 = x6_0.copy()
            e0_6, g0_6 = pure_block_eg(x_sol6, p6)
            base_prov6 = {
                "provenance": "converged_seed11_principal_gram_axes",
                "E_coupled": float(e0_6),
                "grad_inf_norm": float(np.max(np.abs(g0_6))),
                "grad_frob_norm": float(la.norm(g0_6 / p6.sw)),
            }
            _check(base_prov6["grad_inf_norm"] < 1e-11, "Phase III N=6 baseline stationarity residual too large")
            opt_rec6 = None
            ginf_print6 = base_prov6["grad_inf_norm"]
        else:
            x_sol6, opt_rec6 = solve_coupled_unconstrained(x_cur6, p6, phi6_eq, gm_val, gtol=1e-10, polish_target=1e-12)
            x_cur6 = x_sol6.copy()
            _check(opt_rec6["lbfgsb_success"] and opt_rec6["grad_inf_norm"] < 1e-9, "Phase III N=6 nonlinear solve failed at g_m=%g" % gm_val)
            base_prov6 = None
            ginf_print6 = opt_rec6["grad_inf_norm"]

        hs6 = [herm(h - (float(np.trace(h).real) / 6.0) * np.eye(6, dtype=complex)) for h in p6.unpack(x_sol6)]
        gram_cur6 = np.array([[float(np.trace(hs6[a] @ hs6[b]).real) / 6.0 for b in range(4)] for a in range(4)])
        gram_cur6 = 0.5 * (gram_cur6 + gram_cur6.T)
        w_gram6 = np.sort(la.eigvalsh(gram_cur6))[::-1]
        gram_23_gap6 = float(w_gram6[1] - w_gram6[2])
        r2_6 = herm(sum(h @ h for h in hs6))
        r2_src6 = float(np.real(np.vdot(v_eq6, r2_6 @ v_eq6)))
        r2_pole6 = float(np.real(np.vdot(v_n6, r2_6 @ v_n6)))
        r2_mean6 = float(np.real(np.trace(r2_6)) / 6.0)

        c_ns6 = connes_distance_sdp(hs6, rho_n6, rho_s6, [("linear_h2_pole_axis", hs6[2])])
        pks6 = propagate_and_refine_peaks(hs6, v_n6, v_s6, win_p3)
        stab_diag6 = _source_stabilizer_and_pole_alignment(x6_0, x_sol6, p6, proj(v_eq6), 2, v_n6, v_s6)
        vir_diag6 = _coupled_virial_diagnostics(x_sol6, p6, phi6_eq, gm_val)
        if gm_val == 0.0:
            c_ns6_cf = c_ns6
            pks6_0 = pks6
            r2_mean6_0 = r2_mean6
        else:
            c_ns6_cf = connes_distance_sdp(
                hs6,
                proj(stab_diag6["_vn_cur"]),
                proj(stab_diag6["_vs_cur"]),
                [("linear_h2_pole_axis", hs6[2])],
            )
        r_bar6, early_rn6, late_rn6 = _radius_normalized_arrival_diagnostics(pks6, r2_mean6, pks6_0, r2_mean6_0, c_ns6["d_D"])

        key = "%.2f" % gm_val
        row6 = {
            "g_m": gm_val,
            "coupled_virial_check": vir_diag6,
            "gauge_alignment_diagnostics": stab_diag6,
            "deformed_gram_eigs_over_N_desc": [float(v) for v in w_gram6],
            "deformed_gram_2nd_3rd_gap": gram_23_gap6,
            "E_pure": float(pure_block_eg(x_sol6, p6)[0]),
            "E_matter": float(matter_eg(x_sol6, p6, phi6_eq)[0]),
            "R2_src": r2_src6,
            "R2_pole": r2_pole6,
            "R2_src_over_R2_pole": r2_src6 / r2_pole6,
            "R2_mean": r2_mean6,
            "R_bar": r_bar6,
            "d_lin_NS": float(c_ns6["candidates"]["linear_h2_pole_axis"]),
            "connes_NS": c_ns6,
            "connes_NS_continuation_frame_h3_poles": c_ns6_cf,
            "early_peak": pks6[0],
            "early_peak_radius_normalized": early_rn6,
            "late_peak": pks6[1],
            "late_peak_radius_normalized": late_rn6,
        }
        if gm_val == 0.0:
            row6["baseline_provenance"] = base_prov6
        else:
            row6["optimization"] = opt_rec6
        p3_unconstrained_rows[key] = row6
        print(
            "  Phase III N=6 [unconstrained eq] g_m=%.2f: |g|_inf <= %s, R2(src)/R2(pole)=%.6f, R2_mean=%.6f, "
            "d_D(N,S)=%.6f (h3_frame=%.6f, gram23_gap=%.2e), t1=%.5f (t1*Rbar=%.5f, %+.2f%% vs breath, P1=%.5f), t2=%.5f (%+.2f%% vs breath)"
            % (
                gm_val,
                fmt_up(ginf_print6),
                r2_src6 / r2_pole6,
                r2_mean6,
                c_ns6["d_D"],
                c_ns6_cf["d_D"],
                gram_23_gap6,
                pks6[0]["t_peak"],
                early_rn6["t_times_R_bar"],
                early_rn6["rel_shift_vs_breathing_pct"],
                pks6[0]["P_peak"],
                pks6[1]["t_peak"],
                late_rn6["rel_shift_vs_breathing_pct"],
            )
        )

    b6_0 = p3_unconstrained_rows["0.00"]
    _check(b6_0["early_peak"]["P_peak"] > 0.62, "Phase III N=6 (2,3)-plane baseline early focusing peak below 0.62")
    _check(
        p3_unconstrained_rows["0.15"]["deformed_gram_2nd_3rd_gap"] < 1e-12
        and p3_unconstrained_rows["0.30"]["deformed_gram_2nd_3rd_gap"] < 1e-12,
        "Expected near-degeneracy of 2nd and 3rd deformed Gram eigenvalues on Phase III N=6 at g_m in {0.15, 0.30}",
    )
    for k_prev, k_cur in zip(keys[:-1], keys[1:]):
        rp, rc = p3_unconstrained_rows[k_prev], p3_unconstrained_rows[k_cur]
        _check(rc["R2_src_over_R2_pole"] < 1.0 and rc["R2_src_over_R2_pole"] < rp["R2_src_over_R2_pole"], "Phase III N=6 R2(src)/R2(pole) pinch failed")
        _check(rc["R2_mean"] < rp["R2_mean"], "Phase III N=6 R2_mean contraction failed")
        _check(rc["connes_NS"]["d_low"] > b6_0["connes_NS"]["d_up"], "Phase III N=6 d_D(N,S) > d_D(0) failed outside numerical SDP gap")
        _check(
            rc["connes_NS_continuation_frame_h3_poles"]["d_low"] > b6_0["connes_NS"]["d_up"],
            "Phase III N=6 continuation-frame h_3(g_m) pole d_D(N,S) > d_D(0) failed outside numerical SDP gap",
        )
        dt1_6 = rc["early_peak"]["t_peak"] - rp["early_peak"]["t_peak"]
        dt2_6 = rc["late_peak"]["t_peak"] - rp["late_peak"]["t_peak"]
        _check(0.0 < dt1_6 < 0.50 and 0.0 < dt2_6 < 0.50, "Phase III N=6 peak continuity / delay check failed")
        _check(
            rc["early_peak_radius_normalized"]["t_times_R_bar"] > rp["early_peak_radius_normalized"]["t_times_R_bar"]
            and rc["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"] > 0.0
            and rc["late_peak_radius_normalized"]["rel_shift_vs_breathing_pct"] > 0.0,
            "Phase III N=6 radius-normalized excess delay beyond 1/R_bar dilation failed",
        )
    # Hard-check g_m = 0.15 maximum against EVERY other sampled coupling (0.00, 0.05, 0.30) outside SDP enclosures
    for k_other in ("0.00", "0.05", "0.30"):
        _check(
            p3_unconstrained_rows["0.15"]["connes_NS"]["d_low"] > p3_unconstrained_rows[k_other]["connes_NS"]["d_up"],
            "Phase III N=6 fixed-baseline d_D(N,S) did not strictly peak at g_m=0.15 vs g_m=%s" % k_other,
        )
        _check(
            p3_unconstrained_rows["0.15"]["connes_NS_continuation_frame_h3_poles"]["d_low"]
            > p3_unconstrained_rows[k_other]["connes_NS_continuation_frame_h3_poles"]["d_up"],
            "Phase III N=6 continuation-frame h_3(g_m) pole d_D(N,S) did not strictly peak at g_m=0.15 vs g_m=%s" % k_other,
        )
    _check(
        p3_unconstrained_rows["0.30"]["early_peak"]["P_peak"] < b6_0["early_peak"]["P_peak"],
        "Phase III N=6 unconstrained P_1 did not decrease at g_m=0.30",
    )

    # --- 2b. Companion Check: Fixed (2,3)-Plane Kramers-Doublet Equatorial Projector on Orbit-Constrained Physical Slice ---
    phi6_kram = p3_ctx["phi_src_plane23_kramers_doublet"]
    p_kram_prob = p3_ctx["p_prob_plane23_kramers_doublet"]
    _, gx_kram_0 = matter_eg(x6_0, p6, phi6_kram)
    sym_kram_g0 = float(la.norm(q_sym6.T @ (gx_kram_0 / p6.sw)))
    _check(sym_kram_g0 > 1e-2, "Expected nonzero baseline Q_sym gradient projection on Kramers-doublet projector")
    _, gx_pure_6_0 = pure_block_eg(x6_0, p6)
    gy_pure_6_0 = gx_pure_6_0 / p6.sw
    gphys_pure_6_0 = q_phys6.T @ gy_pure_6_0
    gsym_pure_6_0 = q_sym6.T @ gy_pure_6_0
    gfull_sq_6_0 = float(gy_pure_6_0 @ gy_pure_6_0)
    _check(
        abs(gfull_sq_6_0 - (float(gphys_pure_6_0 @ gphys_pure_6_0) + float(gsym_pure_6_0 @ gsym_pure_6_0)))
        < 1e-24 * max(1.0, gfull_sq_6_0),
        "Baseline g_m=0 Kramers-slice Q_sym (+) Q_phys gradient Pythagoras decomposition failed",
    )
    p3_slice_rows = {}
    z_cur = np.zeros(99, dtype=float)
    for gm_val in gm_grid:
        if gm_val == 0.0:
            r2_0_mat = herm(sum(h @ h for h in p3_ctx["hs"]))
            r2_k0 = float(np.real(np.trace(p_kram_prob @ r2_0_mat)))
            p3_slice_rows["0.00"] = {
                "g_m": 0.0,
                "slice_grad_inf_norm": float(np.max(np.abs(gphys_pure_6_0))),
                "slice_grad_2_norm": float(la.norm(gphys_pure_6_0)),
                "coupled_grad_sym_projection_2norm": float(la.norm(gsym_pure_6_0)),
                "full_coupled_grad_frob_norm": float(la.norm(gy_pure_6_0)),
                "matter_grad_sym_projection_2norm_g0": sym_kram_g0,
                "R2_src_over_R2_pole": r2_k0 / b6_0["R2_pole"],
                "R2_mean": b6_0["R2_mean"],
                "R_bar": b6_0["R_bar"],
                "connes_NS": b6_0["connes_NS"],
                "early_peak": b6_0["early_peak"],
                "early_peak_radius_normalized": b6_0["early_peak_radius_normalized"],
                "late_peak": b6_0["late_peak"],
                "late_peak_radius_normalized": b6_0["late_peak_radius_normalized"],
            }
            continue
        z_cur, x_sl, opt_sl = solve_coupled_physical_slice(
            z_cur, x6_0, p6, q_phys6, phi6_kram, gm_val, target=1e-12, q_sym=q_sym6
        )
        _check(opt_sl["lbfgsb_success"] and opt_sl["slice_grad_inf_norm"] < 1e-9, "Phase III N=6 companion slice solve failed")
        _check(
            opt_sl["coupled_grad_sym_projection_2norm"] > 1e-3,
            "Phase III N=6 orbit-constrained slice Q_sym reaction force unexpectedly vanished",
        )
        hs_sl = [herm(h - (float(np.trace(h).real) / 6.0) * np.eye(6, dtype=complex)) for h in p6.unpack(x_sl)]
        r2_sl = herm(sum(h @ h for h in hs_sl))
        r2_src_sl = float(np.real(np.trace(p_kram_prob @ r2_sl)))
        r2_pole_sl = float(np.real(np.vdot(v_n6, r2_sl @ v_n6)))
        r2_mean_sl = float(np.real(np.trace(r2_sl)) / 6.0)
        c_ns_sl = connes_distance_sdp(hs_sl, rho_n6, rho_s6, [("linear_h2_pole_axis", hs_sl[2])])
        pks_sl = propagate_and_refine_peaks(hs_sl, v_n6, v_s6, win_p3)
        r_bar_sl, early_rn_sl, late_rn_sl = _radius_normalized_arrival_diagnostics(pks_sl, r2_mean_sl, pks6_0, r2_mean6_0, c_ns_sl["d_D"])
        p3_slice_rows["%.2f" % gm_val] = {
            "g_m": gm_val,
            "slice_grad_inf_norm": opt_sl["slice_grad_inf_norm"],
            "coupled_grad_sym_projection_2norm": opt_sl["coupled_grad_sym_projection_2norm"],
            "full_coupled_grad_frob_norm": opt_sl["full_coupled_grad_frob_norm"],
            "R2_src_over_R2_pole": r2_src_sl / r2_pole_sl,
            "R2_mean": r2_mean_sl,
            "R_bar": r_bar_sl,
            "connes_NS": c_ns_sl,
            "early_peak": pks_sl[0],
            "early_peak_radius_normalized": early_rn_sl,
            "late_peak": pks_sl[1],
            "late_peak_radius_normalized": late_rn_sl,
        }
        _check(c_ns_sl["d_low"] > b6_0["connes_NS"]["d_up"], "Phase III N=6 companion slice d_D(N,S) > d_D(0) failed")
        _check(
            early_rn_sl["rel_shift_vs_breathing_pct"] > 0.0 and late_rn_sl["rel_shift_vs_breathing_pct"] > 0.0,
            "Phase III N=6 orbit-constrained slice radius-normalized excess delay failed",
        )
    for k_prev, k_cur in zip(keys[:-1], keys[1:]):
        rp_sl, rc_sl = p3_slice_rows[k_prev], p3_slice_rows[k_cur]
        _check(
            rc_sl["R2_src_over_R2_pole"] < rp_sl["R2_src_over_R2_pole"],
            "Phase III N=6 companion slice R2(src)/R2(pole) did not decrease monotonically",
        )
        dt1_sl = rc_sl["early_peak"]["t_peak"] - rp_sl["early_peak"]["t_peak"]
        dt2_sl = rc_sl["late_peak"]["t_peak"] - rp_sl["late_peak"]["t_peak"]
        _check(0.0 < dt1_sl < 0.25 and 0.0 < dt2_sl < 0.35, "Phase III N=6 orbit-constrained slice peak continuity check failed")
    for k_other_sl in ("0.00", "0.05", "0.30"):
        _check(
            p3_slice_rows["0.15"]["connes_NS"]["d_low"] > p3_slice_rows[k_other_sl]["connes_NS"]["d_up"],
            "Phase III N=6 orbit-constrained slice d_D(N,S) did not strictly peak at g_m=0.15 vs g_m=%s" % k_other_sl,
        )
    _check(p3_slice_rows["0.30"]["R2_src_over_R2_pole"] < 1.0, "Phase III N=6 companion slice R2(src)/R2(pole) did not cross < 1 at g_m=0.30")
    _check(
        p3_slice_rows["0.30"]["early_peak"]["P_peak"] < b6_0["early_peak"]["P_peak"],
        "Phase III N=6 orbit-constrained slice P_1 did not decrease at g_m=0.30",
    )

    min_ov_n6 = min(
        min(
            p3_unconstrained_rows[k]["gauge_alignment_diagnostics"]["continuation_frame_pole_north_overlap_abs"],
            p3_unconstrained_rows[k]["gauge_alignment_diagnostics"]["continuation_frame_pole_south_overlap_abs"],
        )
        for k in keys
    )
    max_drift_n6 = max(p3_unconstrained_rows[k]["gauge_alignment_diagnostics"]["stabilizer_tangent_drift_rel"] for k in keys)
    _check(min_ov_n6 > 0.99760 and max_drift_n6 < 0.12, "Phase III N=6 pole overlap or stabilizer drift out of bounds")

    out["phase_III_N6"] = {
        "min_continuation_frame_pole_overlap_abs": min_ov_n6,
        "max_stabilizer_tangent_drift_rel": max_drift_n6,
        "companion_slice_matter_grad_sym_projection_2norm_g0": sym_kram_g0,
        "gauge_convention": (
            "Primary unconstrained scan uses warm-started L-BFGS-B + Frobenius-metric Newton-CG continuation "
            "from the centered principal-axis crystal x*(0), reporting fixed-baseline pole-projector observables "
            "(P_N(0), P_S(0)) and moving h_3(g_m) [0-based index 2] spectral-pole Connes distances in the fixed "
            "continuation frame alongside Stab(P_src) tangent-drift diagnostics (max rel drift %.2f%%), pole "
            "overlaps (min %.5f), and deformed Gram 2nd/3rd eigenvalue gaps (which collapse to <= %s at "
            "g_m in {0.15, 0.30}, making moving-pole distances continuation-frame dependent without an extra "
            "SO(4) orientation prescription); the companion orbit-constrained physical-slice scan freezes all "
            "45 symmetry-orbit coordinates to zero and records ||Q_sym^T nabla_F S_coupled||_2 explicitly."
            % (
                100.0 * max_drift_n6,
                min_ov_n6,
                fmt_up(max(p3_unconstrained_rows["0.15"]["deformed_gram_2nd_3rd_gap"], p3_unconstrained_rows["0.30"]["deformed_gram_2nd_3rd_gap"])),
            )
        ),
        "unconstrained_gauge_stationary_equatorial_scan": p3_unconstrained_rows,
        "companion_plane23_kramers_doublet_orbit_constrained_slice_scan": p3_slice_rows,
        "distance_and_pinch_behavior_note": (
            "On Phase III N=6, d_D(N,S) exceeds d_D(0) = %.6f outside the numerical SDP gap for every tested "
            "g_m in {0.05, 0.15, 0.30} across fixed-baseline poles (peaking at %.6f at g_m=0.15 vs %.6f at 0.05 "
            "and %.6f at 0.30), moving h_3(g_m) spectral poles in the fixed continuation frame (peaking at %.6f "
            "at g_m=0.15 vs %.6f at 0.05 and %.6f at 0.30; note the 2nd and 3rd deformed Gram eigenvalues become "
            "degenerate to <= %s at g_m=0.15, 0.30), and the orbit-constrained slice (peaking at %.6f at "
            "g_m=0.15, %.6f at g_m=0.30). In the unconstrained scan R2(src)/R2(pole) drops strictly below 1 for "
            "all g_m >= 0.05 (%.6f -> %.6f); on the orbit-constrained slice (||Q_sym^T nabla_F S_coupled||_2 = "
            "%.6f at g_m=0.30) R2(src)/R2(pole) decreases monotonically (%.6f -> %.6f), crossing below 1 at g_m=0.30."
            % (
                b6_0["connes_NS"]["d_D"],
                p3_unconstrained_rows["0.15"]["connes_NS"]["d_D"],
                p3_unconstrained_rows["0.05"]["connes_NS"]["d_D"],
                p3_unconstrained_rows["0.30"]["connes_NS"]["d_D"],
                p3_unconstrained_rows["0.15"]["connes_NS_continuation_frame_h3_poles"]["d_D"],
                p3_unconstrained_rows["0.05"]["connes_NS_continuation_frame_h3_poles"]["d_D"],
                p3_unconstrained_rows["0.30"]["connes_NS_continuation_frame_h3_poles"]["d_D"],
                fmt_up(max(p3_unconstrained_rows["0.15"]["deformed_gram_2nd_3rd_gap"], p3_unconstrained_rows["0.30"]["deformed_gram_2nd_3rd_gap"])),
                p3_slice_rows["0.15"]["connes_NS"]["d_D"],
                p3_slice_rows["0.30"]["connes_NS"]["d_D"],
                b6_0["R2_src_over_R2_pole"],
                p3_unconstrained_rows["0.30"]["R2_src_over_R2_pole"],
                p3_slice_rows["0.30"]["coupled_grad_sym_projection_2norm"],
                p3_slice_rows["0.00"]["R2_src_over_R2_pole"],
                p3_slice_rows["0.30"]["R2_src_over_R2_pole"],
            )
        ),
        "peak_structure_note": (
            "On Phase III N=6 along the non-degenerate polar axis a_3 (0-based index 2, sign-fixed by max-|entry| "
            "of the Gram eigenvector, opposite chiral orientation to Paper XXIII's unpolished seed-11 run), the "
            "compact-geometry wavepacket e^{-i t D_K} exhibits early revival peak (t_1 = %.5f, P_1 = %.5f) "
            "and late recurrence peak (t_2 = %.5f, P_2 = %.5f). Under equatorial positive-energy matter "
            "backreaction, raw t_1(g_m) and t_2(g_m) increase monotonically, while radius-normalized "
            "t_1(g_m) * R_bar(g_m) increases monotonically (%+.2f%% beyond 1/R_bar dilation at g_m=0.30) "
            "and t_2(g_m) * R_bar(g_m) exceeds baseline 1/R_bar dilation at every tested g_m > 0 "
            "(peaking at %+.2f%% at g_m=0.15 and %+.2f%% at g_m=0.30, mirroring d_D(N,S))."
            % (
                b6_0["early_peak"]["t_peak"],
                b6_0["early_peak"]["P_peak"],
                b6_0["late_peak"]["t_peak"],
                b6_0["late_peak"]["P_peak"],
                p3_unconstrained_rows["0.30"]["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
                p3_unconstrained_rows["0.15"]["late_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
                p3_unconstrained_rows["0.30"]["late_peak_radius_normalized"]["rel_shift_vs_breathing_pct"],
            )
        ),
    }
    return out


# ---------------------------------------------------------------------------
# Proposition 5.2: Exact O(eps^2) Transverse l = 2 Quadrupole Deformation & Radius-Matched Control
# ---------------------------------------------------------------------------
def rho_left_from_psi(psi_vec, n):
    """Reduced spatial density matrix rho_L = Tr_{spin, R}(|psi><psi|) on C^N."""
    p_ten = psi_vec.reshape(SPIN_DIM, n, n)
    rho = np.einsum("sij,skj->ik", p_ten, np.conj(p_ten))
    return herm(rho)


def spatial_entanglement_metrics(rho_l, p_pi):
    raw_ev = la.eigvalsh(rho_l).real
    min_ev = float(raw_ev[0])
    ev = np.clip(raw_ev, 0.0, None)
    tr_err = abs(float(np.sum(ev)) - 1.0)
    _check(tr_err < 1e-12, "rho_L trace conservation failed: %.3e" % tr_err)
    pos = ev > 0.0
    s_vn = float(-np.sum(ev[pos] * np.log(ev[pos])))
    purity = float(np.sum(ev * ev))
    a_eff = 1.0 / purity
    p_anti = float(np.real(np.trace(rho_l @ p_pi)))
    return s_vn, a_eff, p_anti, min_ev


def verify_proposition_5_2_quadrupole(matter_scans_summary):
    eps_pos = [0.0, 0.05, 0.10, 0.20, 0.40]
    eps_sym_pairs = [0.05, 0.10, 0.20, 0.40]

    # Verify Clifford reflection operator S_c = i Gamma^1 Gamma^2 Gamma^3 algebraically
    # and document the N >= 3 domain boundary (at N = 2, j = 1/2 gives 3 J_3^2 - j(j+1) I_2 == 0 identically)
    g2_su2 = su2_gens(2)
    _check(
        fro(3.0 * (g2_su2[2] @ g2_su2[2]) - 0.75 * np.eye(2, dtype=complex)) < 1e-15,
        "N = 2 l = 2 quadrupole matrix unexpectedly nonzero",
    )
    s_c = 1.0j * AXIALS[0] @ AXIALS[1] @ AXIALS[2]
    sc_unitary_err = opnorm(s_c @ s_c.conj().T - np.eye(SPIN_DIM))
    sc_comm_123 = max(opnorm(s_c @ AXIALS[a] - AXIALS[a] @ s_c) for a in range(3))
    sc_anti_4 = opnorm(s_c @ AXIALS[3] + AXIALS[3] @ s_c)
    _check(
        sc_unitary_err < 1e-14 and sc_comm_123 < 1e-14 and sc_anti_4 < 1e-14,
        "S_c = i Gamma^1 Gamma^2 Gamma^3 reflection identities failed",
    )

    per_n = {}
    for n in (6, 8):
        gens = su2_gens(n)
        y20 = y20_unit_frob(n)
        v_n = np.zeros(n, dtype=complex)
        v_n[0] = 1.0
        v_s = np.zeros(n, dtype=complex)
        v_s[-1] = 1.0
        p0 = proj(v_n)
        ppi = proj(v_s)
        psi0 = np.kron(CHI0, p0.reshape(-1))

        # Baseline eps = 0 refined early and late focusing peaks (t_1, t_2 = 2 pi - t_1)
        hs0 = [gens[0], gens[1], gens[2], np.zeros((n, n), dtype=complex)]
        pks0 = propagate_and_refine_peaks(hs0, v_n, v_s, [(1.5, math.pi, 301), (math.pi, 4.8, 301)])
        t1_0 = pks0[0]["t_peak"]
        t2_0 = pks0[1]["t_peak"]
        _check(abs((t1_0 + t2_0) - 2.0 * math.pi) < 1e-9, "S^2_%d mirror peak symmetry t1 + t2 = 2 pi failed" % n)

        sample_times = [
            ("t_1p0", 1.0),
            ("t_1p5", 1.5),
            ("t_2p0", 2.0),
            ("t_1_early_focus", t1_0),
            ("t_pi_turnaround", math.pi),
            ("t_2_late_focus", t2_0),
        ]

        # Exact two-part proof & runtime check of antipodal Connes-distance invariance d_eps(0, pi) = d_0(0, pi):
        # (1) Lower bound d_eps(0, pi) >= d_0(0, pi): exact J_3-diagonal optimal witness f_diag* commutes with Y_{2,0}
        d0_closed = sum(1.0 / math.sqrt(k * (n - k)) for k in range(1, n))
        f_diag_entries = np.array([sum(1.0 / math.sqrt(k * (n - k)) for k in range(m_idx, n)) for m_idx in range(1, n + 1)], dtype=float)
        f_diag_entries = f_diag_entries - float(np.mean(f_diag_entries))
        f_diag_opt = np.diag(f_diag_entries).astype(complex)
        l0_fdiag = lipschitz(hs0, f_diag_opt)
        obj_fdiag = float(np.real(np.trace((p0 - ppi) @ f_diag_opt)))
        comm_y20_fdiag = opnorm(y20 @ f_diag_opt - f_diag_opt @ y20)
        _check(abs(l0_fdiag - 1.0) < 1e-14 and abs(obj_fdiag - d0_closed) < 1e-14 and comm_y20_fdiag < 1e-15, "S^2_%d diagonal Connes witness check failed" % n)
        # (2) Upper bound d_eps <= d_0 for all states: H_0(f) = (H_eps(f) + (S_c x I_N) H_eps(f) (S_c x I_N)^dag)/2 => L_0(f) <= L_eps(f),
        #     plus U(1)_{J_3} rotational-averaging check L_0(diag(f)) <= L_0(f) with identical pole objective
        sc_red = np.kron(s_c, np.eye(n, dtype=complex))
        rng_sh = np.random.default_rng(245200 + n)
        f_rand = herm(rng_sh.standard_normal((n, n)) + 1.0j * rng_sh.standard_normal((n, n)))
        f_rand_j3_avg = np.diag(np.diag(f_rand))
        j3_avg_obj_diff = abs(float(np.real(np.trace((p0 - ppi) @ (f_rand - f_rand_j3_avg)))))
        _check(
            j3_avg_obj_diff < 1e-14 and lipschitz(hs0, f_rand_j3_avg) <= lipschitz(hs0, f_rand) + 1e-13,
            "S^2_%d U(1)_{J_3} rotational-averaging convexity check failed" % n,
        )
        h0_rand = reduced_commutator(hs0, f_rand)
        max_avg_id_err = 0.0
        max_leps_fdiag_diff = 0.0
        max_r2_shift_err = 0.0
        r2_mean_0 = float(np.real(np.trace(sum(h @ h for h in hs0))) / n)
        sdp_by_eps = {}
        for eps_chk in (0.05, 0.10, 0.20, 0.40):
            hs_chk = [gens[0], gens[1], gens[2], eps_chk * y20]
            he_rand = reduced_commutator(hs_chk, f_rand)
            avg_err = opnorm(h0_rand - 0.5 * (he_rand + sc_red @ he_rand @ sc_red.conj().T))
            _check(avg_err < 1e-13 and opnorm(h0_rand) <= opnorm(he_rand) + 1e-13, "S^2_%d S_c convexity upper-bound identity failed" % n)
            max_avg_id_err = max(max_avg_id_err, avg_err)
            ldiff = abs(lipschitz(hs_chk, f_diag_opt) - l0_fdiag)
            _check(ldiff < 1e-14, "S^2_%d L_eps(f_diag*) != L_0(f_diag*)" % n)
            max_leps_fdiag_diff = max(max_leps_fdiag_diff, ldiff)
            r2_mean_e = float(np.real(np.trace(sum(h @ h for h in hs_chk))) / n)
            r2_err = abs((r2_mean_e - r2_mean_0) - (eps_chk * eps_chk) / n)
            _check(r2_err < 1e-14, "S^2_%d mean-square radius shift != +eps^2/N" % n)
            max_r2_shift_err = max(max_r2_shift_err, r2_err)
            sdp_e = connes_distance_sdp(hs_chk, p0, ppi, [("exact_f_diag_opt", f_diag_opt)])
            _check(sdp_e["d_low"] <= d0_closed <= sdp_e["d_up"], "S^2_%d eps=%.2f numerical SDP enclosure missed d_0(0,pi)" % (n, eps_chk))
            sdp_by_eps["%.2f" % eps_chk] = sdp_e

        # Evaluate all +/- eps for symmetry, full-rank analyticity, and quadratic scaling
        eval_cache = {}
        sc_big = np.kron(s_c, np.eye(n * n, dtype=complex))
        max_dk_sc_err = 0.0
        max_conj_dk_err = 0.0
        max_psi_conj_err = 0.0
        min_rho_eig_all = float("inf")

        for eps in [-0.40, -0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20, 0.40]:
            hs_e = [gens[0], gens[1], gens[2], eps * y20]
            d_e = build_dk(hs_e)
            e_vals, v_eig = la.eigh(d_e)
            c_vec = v_eig.conj().T @ psi0
            t_dict = {}
            psi_dict = {}
            for lab, t_val in sample_times:
                psi_t = v_eig @ (np.exp(-1.0j * t_val * e_vals) * c_vec)
                rho_l = rho_left_from_psi(psi_t, n)
                svn, aeff, panti, min_ev = spatial_entanglement_metrics(rho_l, ppi)
                # Per-t strict full-rank positivity rho_L(t; eps) > 0 rules out eps^2 ln|eps| kernel-lifting singularities
                _check(min_ev > 1e-10, "S^2_%d %s eps=%g rho_L not strictly full-rank positive definite (min_eig=%.3e)" % (n, lab, eps, min_ev))
                min_rho_eig_all = min(min_rho_eig_all, min_ev)
                t_dict[lab] = {
                    "t": float(t_val),
                    "S_vN": svn,
                    "A_eff": aeff,
                    "P_pi": panti,
                    "rho_L_min_eig": min_ev,
                }
                psi_dict[lab] = psi_t
            pks_e = propagate_and_refine_peaks(hs_e, v_n, v_s, [(1.5, math.pi, 251), (math.pi, 4.8, 251)])
            eval_cache[eps] = {"by_time": t_dict, "D": d_e, "psi": psi_dict, "early_peak": pks_e[0], "late_peak": pks_e[1]}

        max_svn_sym_diff = 0.0
        max_aeff_sym_diff = 0.0
        max_ppi_sym_diff = 0.0
        for eps in eps_sym_pairs:
            d_plus = eval_cache[eps]["D"]
            d_minus = eval_cache[-eps]["D"]
            max_dk_sc_err = max(max_dk_sc_err, fro(sc_big @ d_plus @ sc_big.conj().T - d_minus))
            max_conj_dk_err = max(max_conj_dk_err, fro(np.conj(d_plus) + d_minus))
            for lab, _ in sample_times:
                max_psi_conj_err = max(
                    max_psi_conj_err,
                    fro(np.conj(eval_cache[eps]["psi"][lab]) - eval_cache[-eps]["psi"][lab]),
                )
                rp = eval_cache[eps]["by_time"][lab]
                rm = eval_cache[-eps]["by_time"][lab]
                max_svn_sym_diff = max(max_svn_sym_diff, abs(rm["S_vN"] - rp["S_vN"]))
                max_aeff_sym_diff = max(max_aeff_sym_diff, abs(rm["A_eff"] - rp["A_eff"]))
                max_ppi_sym_diff = max(max_ppi_sym_diff, abs(rm["P_pi"] - rp["P_pi"]))

        _check(max_dk_sc_err < 1e-13 and max_conj_dk_err < 1e-13, "S^2_%d operator reflection identities failed" % n)
        _check(max_psi_conj_err < 1e-12, "S^2_%d wavepacket conjugation identity psi(-eps) = psi(+eps)^* failed" % n)
        _check(
            max_svn_sym_diff < 1e-13 and max_aeff_sym_diff < 1e-13 and max_ppi_sym_diff < 1e-13,
            "S^2_%d S_vN(-eps) == S_vN(+eps) reflection symmetry exceeded 1e-13" % n,
        )

        # Build positive-eps table and verify clean O(eps^2) scaling (< 3% from 4.0) & strict positivity
        by_eps_out = {}
        for eps in eps_pos:
            by_eps_out["%.2f" % eps] = {
                "eps": eps,
                "by_time": eval_cache[eps]["by_time"],
                "refined_early_peak": eval_cache[eps]["early_peak"],
                "refined_late_peak": eval_cache[eps]["late_peak"],
            }

        scaling_by_time = {}
        max_quad_rel_dev_svn = 0.0
        max_quad_rel_dev_aeff = 0.0
        for lab, t_val in sample_times:
            s0 = eval_cache[0.0]["by_time"][lab]["S_vN"]
            a0 = eval_cache[0.0]["by_time"][lab]["A_eff"]
            p0_val = eval_cache[0.0]["by_time"][lab]["P_pi"]
            ds = {e: eval_cache[e]["by_time"][lab]["S_vN"] - s0 for e in (0.05, 0.10, 0.20, 0.40)}
            da = {e: eval_cache[e]["by_time"][lab]["A_eff"] - a0 for e in (0.05, 0.10, 0.20, 0.40)}
            dp = {e: eval_cache[e]["by_time"][lab]["P_pi"] - p0_val for e in (0.05, 0.10, 0.20, 0.40)}
            for e in (0.05, 0.10, 0.20, 0.40):
                _check(ds[e] > 0.0 and da[e] > 0.0, "S^2_%d %s eps=%g Delta S_vN or Delta A_eff not > 0" % (n, lab, e))
            rs_10_05 = ds[0.10] / ds[0.05]
            rs_20_10 = ds[0.20] / ds[0.10]
            ra_10_05 = da[0.10] / da[0.05]
            ra_20_10 = da[0.20] / da[0.10]
            dev_s = max(abs(rs_10_05 - 4.0) / 4.0, abs(rs_20_10 - 4.0) / 4.0)
            dev_a = max(abs(ra_10_05 - 4.0) / 4.0, abs(ra_20_10 - 4.0) / 4.0)
            _check(dev_s < 0.03 and dev_a < 0.03, "S^2_%d %s O(eps^2) ratio deviated >= 3%% from 4.0" % (n, lab))
            max_quad_rel_dev_svn = max(max_quad_rel_dev_svn, dev_s)
            max_quad_rel_dev_aeff = max(max_quad_rel_dev_aeff, dev_a)
            scaling_by_time[lab] = {
                "t": float(t_val),
                "S_vN_eps0": s0,
                "A_eff_eps0": a0,
                "P_pi_eps0": p0_val,
                "delta_S_vN": {"%.2f" % e: ds[e] for e in (0.05, 0.10, 0.20, 0.40)},
                "delta_A_eff": {"%.2f" % e: da[e] for e in (0.05, 0.10, 0.20, 0.40)},
                "delta_P_pi": {"%.2f" % e: dp[e] for e in (0.05, 0.10, 0.20, 0.40)},
                "ratio_S_vN_0p10_over_0p05": rs_10_05,
                "ratio_S_vN_0p20_over_0p10": rs_20_10,
                "ratio_A_eff_0p10_over_0p05": ra_10_05,
                "ratio_A_eff_0p20_over_0p10": ra_20_10,
            }

        # Peak continuity and monotone defocusing P_1(eps) across all tested eps in {0, 0.05, 0.10, 0.20, 0.40}
        p1_seq = [eval_cache[e]["early_peak"]["P_peak"] for e in eps_pos]
        t1_seq = [eval_cache[e]["early_peak"]["t_peak"] for e in eps_pos]
        t2_seq = [eval_cache[e]["late_peak"]["t_peak"] for e in eps_pos]
        for idx_e in range(1, len(eps_pos)):
            _check(p1_seq[idx_e] < p1_seq[idx_e - 1], "S^2_%d quadrupole deformation P_1 defocusing not strictly monotone across eps" % n)
            _check(
                abs(t1_seq[idx_e] - t1_seq[idx_e - 1]) < 0.02 and abs(t2_seq[idx_e] - t2_seq[idx_e - 1]) < 0.02,
                "S^2_%d quadrupole peak continuity across eps failed" % n,
            )
        p1_quad_shift = eval_cache[0.20]["early_peak"]["P_peak"] - eval_cache[0.0]["early_peak"]["P_peak"]

        # --- Radius-matched (Tr(R^2)/N-preserving) control: h_{1..3} = c(eps) J_{1..3}, h_4 = eps Y_{2,0} ---
        # Removes the +eps^2/N radial trace shift identically to isolate pure quadrupole anisotropy!
        s0_t1 = eval_cache[0.0]["by_time"]["t_1_early_focus"]["S_vN"]
        a0_t1 = eval_cache[0.0]["by_time"]["t_1_early_focus"]["A_eff"]
        rm_rows = {}
        p1_rm_prev = pks0[0]["P_peak"]
        t1_rm_prev = t1_0
        max_rm_r2_err = 0.0
        for eps_rm in (0.05, 0.10, 0.20, 0.40):
            _check(
                (eps_rm * eps_rm) < n * r2_mean_0,
                "S^2_%d radius-matched eps=%.2f outside c(eps) > 0 domain |eps| < sqrt(N R2_mean_0)" % (n, eps_rm),
            )
            c_sc = math.sqrt(1.0 - (eps_rm * eps_rm) / (n * r2_mean_0))
            _check(c_sc > 0.0, "S^2_%d radius-matched c_scale not strictly positive" % n)
            hs_rm = [c_sc * gens[0], c_sc * gens[1], c_sc * gens[2], eps_rm * y20]
            r2_rm = float(np.real(np.trace(sum(h @ h for h in hs_rm))) / n)
            r2_rm_err = abs(r2_rm - r2_mean_0)
            _check(r2_rm_err < 1e-13, "S^2_%d radius-matched control did not preserve Tr(R^2)/N" % n)
            max_rm_r2_err = max(max_rm_r2_err, r2_rm_err)
            # Exact rescaled antipodal Connes distance d_eps^{rm}(0, pi) = d_0(0, pi) / c(eps)
            d_rm_exact = d0_closed / c_sc
            f_rm_opt = f_diag_opt / c_sc
            _check(abs(lipschitz(hs_rm, f_rm_opt) - 1.0) < 1e-13, "S^2_%d radius-matched optimal witness Lipschitz norm != 1" % n)
            he_rm_rand = reduced_commutator(hs_rm, f_rand)
            _check(
                opnorm(c_sc * h0_rand - 0.5 * (he_rm_rand + sc_red @ he_rm_rand @ sc_red.conj().T)) < 1e-13,
                "S^2_%d radius-matched S_c averaging identity failed" % n,
            )
            d_rm_op = build_dk(hs_rm)
            ev_rm, u_rm = la.eigh(d_rm_op)
            c_rm = u_rm.conj().T @ psi0
            pks_rm = propagate_and_refine_peaks(hs_rm, v_n, v_s, [(1.5, math.pi, 251), (math.pi, 4.8, 251)])
            t1_rm = pks_rm[0]["t_peak"]
            p1_rm = pks_rm[0]["P_peak"]
            _check(p1_rm < p1_rm_prev and abs(t1_rm - t1_rm_prev) < 0.02, "S^2_%d radius-matched P_1 defocusing or continuity failed" % n)
            p1_rm_prev = p1_rm
            t1_rm_prev = t1_rm
            psi_rm_fix = u_rm @ (np.exp(-1.0j * t1_0 * ev_rm) * c_rm)
            s_rm_fix, a_rm_fix, _, min_ev_fix = spatial_entanglement_metrics(rho_left_from_psi(psi_rm_fix, n), ppi)
            psi_rm_pk = u_rm @ (np.exp(-1.0j * t1_rm * ev_rm) * c_rm)
            s_rm_pk, a_rm_pk, _, min_ev_pk = spatial_entanglement_metrics(rho_left_from_psi(psi_rm_pk, n), ppi)
            _check(min_ev_fix > 1e-10 and min_ev_pk > 1e-10, "S^2_%d radius-matched rho_L lost full rank" % n)
            _check(
                (s_rm_fix - s0_t1) > 0.0 and (a_rm_fix - a0_t1) > 0.0 and (s_rm_pk - s0_t1) > 0.0 and (a_rm_pk - a0_t1) > 0.0,
                "S^2_%d radius-matched Delta S_vN or Delta A_eff not strictly positive" % n,
            )
            rm_rows["%.2f" % eps_rm] = {
                "eps": eps_rm,
                "c_scale": c_sc,
                "R2_mean_diff_from_eps0": r2_rm - r2_mean_0,
                "d_antipodal_exact": d_rm_exact,
                "t1_refined": t1_rm,
                "P1_refined": p1_rm,
                "delta_P1_refined": p1_rm - pks0[0]["P_peak"],
                "delta_S_vN_at_t1_eps0": s_rm_fix - s0_t1,
                "delta_A_eff_at_t1_eps0": a_rm_fix - a0_t1,
                "delta_S_vN_at_t1_refined": s_rm_pk - s0_t1,
                "delta_A_eff_at_t1_refined": a_rm_pk - a0_t1,
            }
        c_sc_04 = rm_rows["0.40"]["c_scale"]
        sdp_rm_04 = connes_distance_sdp(
            [c_sc_04 * gens[0], c_sc_04 * gens[1], c_sc_04 * gens[2], 0.40 * y20],
            p0,
            ppi,
            [("exact_rescaled_f_diag_opt", f_diag_opt / c_sc_04)],
        )
        _check(
            sdp_rm_04["d_low"] <= rm_rows["0.40"]["d_antipodal_exact"] <= sdp_rm_04["d_up"],
            "S^2_%d radius-matched eps=0.40 SDP enclosure missed d_0(0,pi)/c(0.40)" % n,
        )
        for key_metric in ("delta_S_vN_at_t1_eps0", "delta_A_eff_at_t1_eps0", "delta_S_vN_at_t1_refined", "delta_A_eff_at_t1_refined"):
            r1 = rm_rows["0.10"][key_metric] / rm_rows["0.05"][key_metric]
            r2 = rm_rows["0.20"][key_metric] / rm_rows["0.10"][key_metric]
            _check(abs(r1 - 4.0) / 4.0 < 0.03 and abs(r2 - 4.0) / 4.0 < 0.03, "S^2_%d radius-matched %s O(eps^2) ratio failed" % (n, key_metric))

        print(
            "  S^2_%d quadrupole: |S_vN(-eps)-S_vN(+eps)| <= %s, max O(eps^2) dev: S_vN %.3f%%, A_eff %.3f%%; "
            "at t_1=%.4f (eps=0.20): unrescaled (dS=%+.3e, dA=%+.3e, dP1=%+.3e) vs radius-matched at t1_rm (dS=%+.3e, dA=%+.3e, dP1=%+.3e)"
            % (
                n,
                fmt_up(max_svn_sym_diff),
                100.0 * max_quad_rel_dev_svn,
                100.0 * max_quad_rel_dev_aeff,
                t1_0,
                scaling_by_time["t_1_early_focus"]["delta_S_vN"]["0.20"],
                scaling_by_time["t_1_early_focus"]["delta_A_eff"]["0.20"],
                p1_quad_shift,
                rm_rows["0.20"]["delta_S_vN_at_t1_refined"],
                rm_rows["0.20"]["delta_A_eff_at_t1_refined"],
                rm_rows["0.20"]["delta_P1_refined"],
            )
        )

        full_rank_ok = bool(min_rho_eig_all > 1e-10)
        _check(full_rank_ok, "S^2_%d full_rank_analyticity_verified gate failed" % n)
        per_n["S2_%d" % n] = {
            "N": n,
            "t1_eps0": t1_0,
            "t2_eps0": t2_0,
            "P1_eps0": pks0[0]["P_peak"],
            "min_rho_L_eigenvalue_across_all_sampled_t_and_eps": min_rho_eig_all,
            "full_rank_analyticity_verified": full_rank_ok,
            "antipodal_connes_distance_invariance_checks": {
                "d0_closed_form": d0_closed,
                "L0_f_diag_opt": l0_fdiag,
                "comm_Y20_f_diag_opt_opnorm": comm_y20_fdiag,
                "max_Sc_averaging_identity_err_random_f": max_avg_id_err,
                "max_abs_Leps_minus_L0_on_f_diag_opt": max_leps_fdiag_diff,
                "max_mean_R2_shift_minus_eps2_over_N_err": max_r2_shift_err,
                "numerical_sdp_crosscheck_eps_0p40": sdp_by_eps["0.40"],
                "numerical_sdp_crosschecks_by_eps": sdp_by_eps,
            },
            "reflection_symmetry_checks": {
                "max_op_err_Sc_DK_plus_Sc_dag_minus_DK_minus": max_dk_sc_err,
                "max_op_err_conj_DK_plus_plus_DK_minus": max_conj_dk_err,
                "max_state_err_conj_psi_plus_minus_psi_minus": max_psi_conj_err,
                "max_abs_diff_S_vN_minus_vs_plus_eps": max_svn_sym_diff,
                "max_abs_diff_A_eff_minus_vs_plus_eps": max_aeff_sym_diff,
                "max_abs_diff_P_pi_minus_vs_plus_eps": max_ppi_sym_diff,
            },
            "max_quadratic_ratio_rel_dev_from_4_S_vN": max_quad_rel_dev_svn,
            "max_quadratic_ratio_rel_dev_from_4_A_eff": max_quad_rel_dev_aeff,
            "by_eps": by_eps_out,
            "quadratic_scaling_by_time": scaling_by_time,
            "radius_matched_constant_R2_control": {
                "R2_mean_target": r2_mean_0,
                "max_abs_R2_mean_err": max_rm_r2_err,
                "numerical_sdp_crosscheck_eps_0p40": sdp_rm_04,
                "by_eps": rm_rows,
            },
        }

    _check(
        matter_scans_summary["S2_4_point_source"]["P1_shift_g0p30"] > 0.0
        and matter_scans_summary["S2_4_equatorial_belt"]["P1_shift_g0p30"] < 0.0
        and matter_scans_summary["phase_III_N6_unconstrained"]["P1_shift_g0p30"] < 0.0
        and matter_scans_summary["phase_III_N6_orbit_constrained_slice"]["P1_shift_g0p30"] < 0.0,
        "Source-dependent Delta P_1 sign pattern across matter backreaction scans unexpected",
    )

    return {
        "S_c_clifford_checks": {
            "S_c_unitarity_err": sc_unitary_err,
            "S_c_comm_Gamma123_max_err": sc_comm_123,
            "S_c_anticomm_Gamma4_err": sc_anti_4,
            "mechanism": (
                "Unitary S_c = i Gamma^1 Gamma^2 Gamma^3 commutes with Gamma^1..3 and anticommutes with Gamma^4, "
                "giving (S_c x I) D_K(+eps) (S_c x I)^dag = D_K(-eps) and exact antipodal Connes-distance invariance "
                "d_eps(0, pi) = d_0(0, pi); combined with complex conjugation C D_K(+eps) C = -D_K(-eps) and real "
                "initial state psi(0)^* = psi(0), psi_{-eps}(t) = psi_{+eps}(t)^* and rho_L(t; -eps) = rho_L(t; +eps)^T, "
                "forcing all linear O(eps) responses of S_vN(t), A_eff(t), and P_pi(t) to vanish identically."
            ),
        },
        "configurations": per_n,
        "contrast_with_matter_backreaction": {
            "transverse_l2_quadrupole_deformation": (
                "Antipodal-Connes-distance-preserving transverse l = 2 matrix-scalar quadrupole deformation "
                "h_4 = eps Y_{2,0} (||Y_{2,0}||_F = 1, d_eps(0, pi) = d_0(0, pi) proved via S_c averaging + "
                "[Y_{2,0}, f_diag*] = 0, while Tr(R^2)/N shifts by +eps^2 / N): O(eps) response vanishes "
                "identically by reflection symmetry and per-t strict full-rank positivity rho_L(t; 0) > 0 "
                "guarantees smooth analytic O(eps^2) expansion (no eps^2 ln|eps| term). On sampled S^2_{6,8} "
                "(both unrescaled and under the Tr(R^2)/N-preserving radius-matched control), it increases "
                "spatial entanglement (Delta S_vN > 0), broadens effective inverse-purity area (Delta A_eff > 0, "
                "opposite in sign to a continuum Raychaudhuri area deficit; the Part I analogy holds strictly "
                "at the level of quadratic O(eps^2) order), and monotonically defocuses P_1(eps) < P_1(0)."
            ),
            "source_dependent_matter_P1_note": (
                "Under positive-energy matter backreaction, the sign of Delta P_1 is source- and geometry-dependent: "
                "P_1 increases slightly on the S^2_4 equatorial point source, whereas matter lowers P_1 on the "
                "S^2_4 equatorial belt, unconstrained Phase III N=6, and the Phase III N=6 orbit-constrained slice."
            ),
            "positive_energy_matter_backreaction_g0p30_all_scans": matter_scans_summary,
        },
    }


def _clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean_json(obj.tolist())
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        _check(math.isfinite(v), "Non-finite float %r reached JSON serializer" % (v,))
        return v
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


def main():
    t_total_start = time.perf_counter()
    print("=== Paper XXIV Ancillary Script 3: Gravitational Backreaction & Transverse Quadrupole Response ===")

    # 0. C^2 overflow guard self-test & gradient cross-checks
    t_sec = time.perf_counter()
    print("[1/4] Verifying C^2 overflow guard exp_c2(u) and analytic gradients of S_pure & E_matter...")
    c2_report = verify_exp_c2_self_test()
    grad_report = verify_gradients_and_identities()
    print("      done in %.2f s (stdout only)" % (time.perf_counter() - t_sec))

    # Build stationary S^2_4 and Phase III N=6 basepoints and localized sources
    t_sec = time.perf_counter()
    print("[2/4] Preparing stationary S^2_4 (N=4) and emergent Phase III crystal (N=6, seed=11)...")
    p4 = Packer(4)
    r4 = s2_rstar(4)
    hs4 = [r4 * g for g in su2_gens(4)]
    x4 = p4.pack(hs4)
    _, g4_base = pure_block_eg(x4, p4)
    _check(float(np.max(np.abs(g4_base))) < 1e-13, "S^2_4 analytic r_* is not stationary")

    ev3_4, u3_4 = la.eigh(hs4[2])
    v_n4, v_s4 = fix_phase(u3_4[:, -1]), fix_phase(u3_4[:, 0])
    ev1_4, u1_4 = la.eigh(hs4[0])
    v_src4, v_anti4 = fix_phase(u1_4[:, -1]), fix_phase(u1_4[:, 0])
    phi4_pt, _ = make_phi_src(proj(v_src4))
    s2_ctx = {
        "packer": p4,
        "r_star": r4,
        "hs": hs4,
        "xstar": x4,
        "v_north": v_n4,
        "v_south": v_s4,
        "v_src_point": v_src4,
        "v_antipode_point": v_anti4,
        "phi_src_point": phi4_pt,
    }

    p6, x6, hs6, e6, g6_inf, gram_w6, gram_off6 = build_phase3_n6()
    # Non-degenerate polar axis is principal Gram axis 2 (0-based), fourth Kramers axis is 3 (0-based)
    ev2_6, u2_6 = la.eigh(hs6[2])
    v_n6, v_s6 = fix_phase(u2_6[:, -1]), fix_phase(u2_6[:, 0])
    v_eq6_p, v_eq6_m, mv_info = find_equatorial_minvar_state_n6(hs6)
    phi6_eq, _ = make_phi_src(proj(v_eq6_p))
    phi6_sym, _ = make_phi_src(proj(v_eq6_p) + proj(v_eq6_m))

    # Canonical (2,3)-plane theta -> (pi/2)^- Bloch eigenstate and Kramers doublet projector
    ev3_6, u3_6 = la.eigh(hs6[3])
    kramers_pair_split_h3 = max(
        abs(float(ev3_6[1] - ev3_6[0])),
        abs(float(ev3_6[3] - ev3_6[2])),
        abs(float(ev3_6[5] - ev3_6[4])),
    )
    _check(kramers_pair_split_h3 < 1e-11 and float(ev3_6[4] - ev3_6[3]) > 0.20, "Phase III N=6 h_3 Kramers doublet degeneracy check failed")
    u_kram = u3_6[:, -2:]
    _, u_sub = la.eigh(herm(u_kram.conj().T @ hs6[2] @ u_kram))
    v_bloch_23 = fix_phase(u_kram @ u_sub[:, -1])
    phi6_23, _ = make_phi_src(proj(v_bloch_23))
    p_kram_raw = herm(u_kram @ u_kram.conj().T)
    phi6_kram, _ = make_phi_src(p_kram_raw)

    p3_ctx = {
        "packer": p6,
        "hs": hs6,
        "xstar": x6,
        "E_pure": e6,
        "grad_inf": g6_inf,
        "gram_eigs_over_N": [float(v) for v in gram_w6],
        "gram_offdiag_err": gram_off6,
        "v_north": v_n6,
        "v_south": v_s6,
        "v_eq_minvar_plus": v_eq6_p,
        "minvar_source_info": mv_info,
        "phi_src_eq_minvar": phi6_eq,
        "phi_src_eq_d2d_paired_h3_even": phi6_sym,
        "phi_src_plane23_bloch": phi6_23,
        "phi_src_plane23_kramers_doublet": phi6_kram,
        "p_prob_plane23_kramers_doublet": p_kram_raw / 2.0,
    }

    thm51_bc = analyze_linear_response_and_breathing(s2_ctx, p3_ctx)
    q_phys6 = thm51_bc["phase_III_N6"]["_q_phys"]
    q_sym6 = thm51_bc["phase_III_N6"]["_q_sym"]
    print("      done in %.2f s (stdout only)" % (time.perf_counter() - t_sec))

    # 3. Section 5.1 Full nonlinear backreaction scans
    t_sec = time.perf_counter()
    print("[3/4] Running Section 5.1 nonlinear backreaction scans g_m in {0.0, 0.05, 0.15, 0.30}...")
    nl_scans = run_nonlinear_backreaction_scans(s2_ctx, p3_ctx, q_phys6, q_sym6)
    print("      done in %.2f s (stdout only)" % (time.perf_counter() - t_sec))

    # 4. Proposition 5.2 Transverse l = 2 quadrupole deformation & radius-matched control on S^2_6 and S^2_8
    t_sec = time.perf_counter()
    print("[4/4] Running Proposition 5.2 transverse l = 2 quadrupole scans & radius-matched control on S^2_6 and S^2_8...")

    def _scan_shift_summary(rows_dict, pinch_key="R2_src_over_R2_pole"):
        r0 = rows_dict["0.00"]
        r30 = rows_dict["0.30"]
        return {
            "pinch_ratio_g0p30": float(r30[pinch_key]),
            "R2_mean_shift_g0p30": float(r30["R2_mean"] - r0["R2_mean"]),
            "d_D_NS_shift_g0p30": float(r30["connes_NS"]["d_D"] - r0["connes_NS"]["d_D"]),
            "raw_t1_shift_g0p30": float(r30["early_peak"]["t_peak"] - r0["early_peak"]["t_peak"]),
            "t1_times_R_bar_shift_g0p30": float(
                r30["early_peak_radius_normalized"]["t_times_R_bar"] - r0["early_peak_radius_normalized"]["t_times_R_bar"]
            ),
            "t1_rel_shift_vs_breathing_pct_g0p30": float(r30["early_peak_radius_normalized"]["rel_shift_vs_breathing_pct"]),
            "P1_shift_g0p30": float(r30["early_peak"]["P_peak"] - r0["early_peak"]["P_peak"]),
        }

    s2_pt_sum = _scan_shift_summary(nl_scans["S2_4"]["equatorial_point_source_scan"], "R2_src_over_R2_pole")
    s2_pt_sum["d_D_through_source_shift_g0p30"] = float(
        nl_scans["S2_4"]["equatorial_point_source_scan"]["0.30"]["connes_antipodal_through_source"]["d_D"]
        - nl_scans["S2_4"]["equatorial_point_source_scan"]["0.00"]["connes_antipodal_through_source"]["d_D"]
    )
    matter_scans_summary = {
        "S2_4_point_source": s2_pt_sum,
        "S2_4_equatorial_belt": _scan_shift_summary(nl_scans["S2_4"]["azimuthal_equatorial_belt_control_scan"], "R2_eq_over_R2_pole"),
        "phase_III_N6_unconstrained": _scan_shift_summary(nl_scans["phase_III_N6"]["unconstrained_gauge_stationary_equatorial_scan"], "R2_src_over_R2_pole"),
        "phase_III_N6_orbit_constrained_slice": _scan_shift_summary(
            nl_scans["phase_III_N6"]["companion_plane23_kramers_doublet_orbit_constrained_slice_scan"], "R2_src_over_R2_pole"
        ),
    }
    prop52 = verify_proposition_5_2_quadrupole(matter_scans_summary)
    print("      done in %.2f s (stdout only)" % (time.perf_counter() - t_sec))

    # Strict final overflow-guard invariance check
    _check(
        _OVERFLOW_GUARD["activations"] == 0,
        "Overflow guard exp_c2 activated %d times during production run" % _OVERFLOW_GUARD["activations"],
    )
    _check(
        _OVERFLOW_GUARD["max_u_seen"] < U_MAX,
        "Maximum seen exponent alpha*lambda^2 = %.4f reached U_MAX = %.1f" % (_OVERFLOW_GUARD["max_u_seen"], U_MAX),
    )

    # Self-test fmt_up on binary64 boundary & subnormal cases (incl. binary64 0.1 > Decimal('0.1'))
    for _tv in (0.0, 0.1, 1.0, 9.999e-5, 5e-324):
        _ts = fmt_up(_tv)
        _check(decimal.Decimal(_ts) >= decimal.Decimal.from_float(abs(_tv)), "fmt_up edge-case check failed")

    summary_gates = {
        "overflow_guard_zero_activations": bool(_OVERFLOW_GUARD["activations"] == 0 and _OVERFLOW_GUARD["max_u_seen"] < U_MAX),
        "direct_4N2_variance_identity_verified": bool(
            grad_report["N4"]["E_matter_direct_4N2_vs_variance_abs_err"] < 1e-14
            and grad_report["N6"]["E_matter_direct_4N2_vs_variance_abs_err"] < 1e-14
        ),
        "linear_response_O_gm_verified": bool(
            abs(thm51_bc["S2_4"]["rel_err_ratio_1e-3_over_1e-4"] - 10.0) < 0.05
            and abs(thm51_bc["phase_III_N6"]["unconstrained_rank1_equatorial_minvar_source"]["rel_err_ratio_1e-4_over_1e-5"] - 10.0) < 0.15
        ),
        "restricted_radial_ansatz_and_virial_verified": bool(
            thm51_bc["restricted_radial_ansatz_contraction"]["verifications"]["S2_4"]["delta_s_breath_over_g_m"] < 0.0
            and thm51_bc["restricted_radial_ansatz_contraction"]["verifications"]["phase_III_N6"]["delta_s_breath_over_g_m"] < 0.0
            and nl_scans["S2_4"]["equatorial_point_source_scan"]["0.30"]["coupled_virial_check"]["virial_identity_abs_err"] < 1e-9
            and nl_scans["phase_III_N6"]["unconstrained_gauge_stationary_equatorial_scan"]["0.30"]["coupled_virial_check"]["virial_identity_abs_err"] < 1e-9
        ),
        "orbit_constrained_slice_reaction_disclosed": bool(
            thm51_bc["phase_III_N6"]["soft_mode_decoupled_d2d_paired_h3_even_orbit_constrained_slice"]["matter_grad_sym_projection_2norm"] > 1e-2
            and nl_scans["phase_III_N6"]["companion_plane23_kramers_doublet_orbit_constrained_slice_scan"]["0.00"]["coupled_grad_sym_projection_2norm"] < 1e-13
            and nl_scans["phase_III_N6"]["companion_plane23_kramers_doublet_orbit_constrained_slice_scan"]["0.30"]["coupled_grad_sym_projection_2norm"] > 1e-3
        ),
        "radius_normalized_delays_and_point_advancement_verified": bool(
            matter_scans_summary["S2_4_point_source"]["t1_rel_shift_vs_breathing_pct_g0p30"] < 0.0
            and matter_scans_summary["S2_4_equatorial_belt"]["t1_rel_shift_vs_breathing_pct_g0p30"] > 0.0
            and matter_scans_summary["phase_III_N6_unconstrained"]["t1_rel_shift_vs_breathing_pct_g0p30"] > 0.0
        ),
        "quadrupole_distance_invariance_and_radius_matched_control_verified": bool(
            prop52["configurations"]["S2_6"]["full_rank_analyticity_verified"]
            and prop52["configurations"]["S2_8"]["full_rank_analyticity_verified"]
            and prop52["configurations"]["S2_6"]["radius_matched_constant_R2_control"]["max_abs_R2_mean_err"] < 1e-13
            and prop52["configurations"]["S2_8"]["radius_matched_constant_R2_control"]["max_abs_R2_mean_err"] < 1e-13
        ),
    }
    all_passed = bool(all(summary_gates.values()))
    _check(all_passed, "summary_gates failed: %r" % (summary_gates,))

    results = {
        "script": SCRIPT_NAME,
        "paper": "Paper XXIV (Part III, Monograph 4)",
        "parameters": {
            "alpha": ALPHA,
            "cF": CF,
            "d2": D2,
            "u_max_overflow_guard": U_MAX,
        },
        "thread_env": {
            k: os.environ.get(k, "")
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        },
        "overflow_guard": {
            "u_max_threshold": U_MAX,
            "overflow_guard_activations": int(_OVERFLOW_GUARD["activations"]),
            "max_alpha_e2_seen": float(_OVERFLOW_GUARD["max_u_seen"]),
            "c2_continuity_self_test": c2_report,
        },
        "theorem_5_1_part_a_gradient_and_variance_identity_crosschecks": grad_report,
        "basepoint_configurations": {
            "S2_4": {
                "N": 4,
                "r_star": r4,
                "E_pure": float(s2_energy(r4, 4)),
                "grad_inf_norm": float(np.max(np.abs(g4_base))),
            },
            "phase_III_N6": {
                "N": 6,
                "seed": 11,
                "E_pure": e6,
                "grad_inf_norm": g6_inf,
                "gram_eigs_over_N_desc": [float(v) for v in gram_w6],
                "principal_axis_offdiag_err": gram_off6,
                "h3_kramers_max_pair_split": kramers_pair_split_h3,
                "equatorial_minvar_coherent_source": mv_info,
            },
        },
        "theorem_5_1_parts_b_c_linear_response_and_radial_ansatz": thm51_bc,
        "section_5_1_nonlinear_backreaction_scans": nl_scans,
        "proposition_5_2_transverse_l2_quadrupole_deformation": prop52,
        "summary_gates": summary_gates,
        "all_checks_passed": all_passed,
    }

    cleaned = _clean_json(results)
    # Synchronize JSON n_checks_passed with the final ASCII/LF payload _check below (+1)
    cleaned["n_checks_passed"] = int(_CHECK_COUNT[0]) + 1
    out_path = pathlib.Path(__file__).resolve().parent / OUT_NAME
    payload = (json.dumps(cleaned, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("ascii")
    _check(
        all(b < 128 for b in payload)
        and payload.count(b"\r") == 0
        and cleaned["n_checks_passed"] == int(_CHECK_COUNT[0]) + 1,
        "Final JSON ASCII/LF/check-counter synchronization failed",
    )
    with open(out_path, "wb") as fh:
        fh.write(payload)

    elapsed = time.perf_counter() - t_total_start
    print(
        "ALL %d CHECKS PASSED (overflow_guard_activations=%d, max_u=%.4f < %.1f) in %.2f s -> %s"
        % (_CHECK_COUNT[0], _OVERFLOW_GUARD["activations"], _OVERFLOW_GUARD["max_u_seen"], U_MAX, elapsed, OUT_NAME)
    )


if __name__ == "__main__":
    main()
