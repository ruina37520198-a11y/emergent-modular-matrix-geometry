#!/usr/bin/env python3
r"""
Paper XXIII (Part III, Monograph 3) -- Ancillary Script 1:
Coincident-Brane Chiral Zero-Mode Repulsion (No-Go J), an Observed N = 12
Branch-Ordering Reversal between the Irreducible Kramers Crystal and the
Two-Latitude S^2 Foliation, and the Exact O(1/d2) Zero-Mode Cancellation with
Umegaki Relative-Entropy Regularization of the Anticommutator Sector A_mu.

Deterministic (NumPy/SciPy only, fixed seeds, single-threaded BLAS). Every
check uses _check(...) and stays active under `python -O -B -W error`.
The exponential in V, V', V'' is extended C^2-consistently above
alpha*x = U_MAX = 200 (exp_c2); every activation is counted and the run
hard-requires zero activations.

Section 1 -- Theorem 2.1 (No-Go J):
  1A  exact curvature (4k/N0) sum_{lam in Spec D_K^(0)} V'_{d2,kN0}(lam^2) of the
      Frobenius-normalized SU(k) Higgs separation delta h_4 = eps T x I_N0 on
      radially stationary k x S^2_N0 (2xS^2_3, 2xS^2_4, 3xS^2_2), with exact
      zero-mode pole -4 k cF / (N0 d2), vs direct central finite differences.
  1B  full 144x144 orthonormal Frobenius Hessian of 2 x S^2_3 (N = 6): full
      inertia (21 / 39 / 84), explicit 39-dim symmetry tangent space,
      3-fold Higgs tachyon in su(2) x I_3 (4th axis), tangential su(2) x I_3
      (axes 1-3) and relative-breathing T x J_a modes, each with an exact
      Daleckii-Krein cross-check.
  1C  2 x PhaseIII_{N0=5} (N = 10): ker(D_K) = 16, direct 400x400 finite
      differences on all four axes, exact brane-block decomposition and the
      Daleckii-Krein split (zero-mode pole -80 + O(1)).
  1D  general-n0 three-axis stack (h^(0) = 0.25*(sx, sy, 0, 0) on M_2,
      irreducible with n0 = 8 > 4), non-trivial k = 3 T = diag(1, 1, -2)
      T-independence check, and Corollary 2.2 on a genuine four-axis n0 = 12
      background exercising strict 4 < ||P_0 (Gamma^mu x I) P_0||_F^2 < n0.
Section 2 -- Proposition 2.3 (N = 12):
  2A  unconstrained L-BFGS-B at seeds 212..215 (exact chiral-block energy and
      gradient, verified against the full 4N^2 operator), with recorded
      convergence data and classification of every seed. Convergence is
      guaranteed (L-BFGS-B success and recomputed packed-gradient
      inf-norm < 2.5e-6) only for ACCEPTED final solutions; exploratory
      multi-start trials that hit maxiter are recorded, never accepted.
  2B  exact two-latitude S^2_n1 (+) S^2_n2 ansatz for (6,6),(5,7),(4,8),(3,9);
      (6,6) is hard-checked to be the lowest partition at both d2 values.
  2C  d2 = 5e-4 continuation. The result is an OBSERVED BRANCH-ORDERING
      REVERSAL among the tested branches (ker 1/4 Kramers crystal vs the
      ker 2/8 two-latitude family); it is not an exhaustive global
      phase-boundary proof.
  2D  intra-sheet l = 2 curvature of S^2_6 (+) S^2_6 along the 4th axis at
      d2 = 0.005 and d2 = 5e-4.
Section 3 -- Theorem 3.1 & Proposition 3.2 (N = 4):
  3A  exact O(1/d2) zero-mode cancellation for traceless a_1 (Daleckii-Krein
      vs finite differences for d2 = 5e-2..5e-6, and the d2 -> 0 limit).
  3B  Umegaki relative-entropy regularization on the normalized steered
      modular submanifold: exact 8-matrix gradient; the FIXED-CONFIGURATION
      crossing lambda_ent at which the two-axis flat collapse plus its entropy
      cost equals E(S^2_4) (only a lower bound on any global stabilization
      threshold, NOT a global threshold); local thresholds at S^2_4
      (single-mode U/2, pure-a, and the Schur complement with its hypotheses
      enforced); and the lambda_ent scan with connectivity-resolved labels.

Statements fixed by the theory are "hard" expectations: all are evaluated,
the JSON is written, and the script then exits non-zero if any failed.
"Soft" expectations are regression references (reported, never fatal).

Output: coincident_brane_nogo_and_umegaki_stabilization_results.json
(beside this script; ASCII, LF, indent=2, sorted keys).
"""

import json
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

ALPHA = 1.0
CF = 0.25
D2_BASE = 0.005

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

# gamma_5 = diag(1, -1, -1, 1): chiral (+) indices {0, 3}, chiral (-) indices {1, 2}
CHI_P = [0, 3]
CHI_M = [1, 2]
AXB = [A[np.ix_(CHI_P, CHI_M)] for A in AXIALS]
GAB = [G[np.ix_(CHI_P, CHI_M)] for G in GAMMAS]

EXPECTATIONS = []


def _check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def _expect(name, cond, detail, hard):
    EXPECTATIONS.append({"name": str(name), "passed": bool(cond), "hard": bool(hard), "detail": str(detail)})
    tag = "ok" if cond else ("HARD-MISMATCH" if hard else "soft-mismatch")
    print(f"    [expect {tag}] {name}: {detail}")


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_clean(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else str(v)
    if isinstance(obj, (complex, np.complexfloating)):
        return [_clean(float(np.real(obj))), _clean(float(np.imag(obj)))]
    if obj is None or isinstance(obj, str):
        return obj
    return str(obj)


# ---------------------------------------------------------------------------
# Single-eigenvalue potential V_{d2,N}(x), x = lam^2. Above u = alpha x = U_MAX
# the exponential is replaced by its C^2 Taylor extension
#   exp_c2(u) = e^U (1 + du + du^2/2), exp_c2' = e^U (1 + du), exp_c2'' = e^U,
# du = u - U_MAX, so V, V', V'' stay exactly mutually consistent everywhere.
# Below U_MAX the original formulas are used bit-for-bit. Every evaluation
# updates the global maximum exponent and the activation counter.
# ---------------------------------------------------------------------------
U_MAX = 200.0
_GUARD = {"max_exponent": 0.0, "activations": 0}


def _exp_parts(x):
    u = ALPHA * np.asarray(x, dtype=float)
    umax = float(np.max(u))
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


def pot_V(x, N, d2, cf=CF):
    e0, _, _, _, _ = _exp_parts(x)
    return x * e0 / (4.0 * N) - (cf / 4.0) * np.log(x + d2)


def pot_V1(x, N, d2, cf=CF):
    e0, e1, _, act, nact = _exp_parts(x)
    bos = (1.0 + ALPHA * x) * e0
    if nact:
        bos = np.where(act, e0 + ALPHA * x * e1, bos)
    return bos / (4.0 * N) - (cf / 4.0) / (x + d2)


def pot_V2(x, N, d2, cf=CF):
    e0, e1, e2, act, nact = _exp_parts(x)
    bos = (2.0 * ALPHA + ALPHA * ALPHA * x) * e0
    if nact:
        bos = np.where(act, 2.0 * ALPHA * e1 + ALPHA * ALPHA * x * e2, bos)
    return bos / (4.0 * N) + (cf / 4.0) / (x + d2) ** 2


def energy_from_ev(ev, N, d2):
    return float(np.sum(pot_V(ev * ev, N, d2)))


# ---------------------------------------------------------------------------
# Paper XXII conventions
# ---------------------------------------------------------------------------
def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def K_op(h):
    return left_op(h) - right_op(h)


def A_op(a):
    return left_op(a) + right_op(a)


def su2_gens(N):
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1, -1)
    Jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1)
    return [0.5 * (Jp + Jp.T), -0.5j * (Jp - Jp.T), np.diag(m), np.zeros((N, N), dtype=complex)]


def su2_c(N):
    return [np.asarray(M, dtype=complex) for M in su2_gens(N)]


def s2_signed(N0):
    """Exact signed spectrum of D_K[S^2_N0] at r = 1."""
    ev = [0.0] * 4
    for l_val in range(1, N0):
        ev += [float(l_val)] * (2 * l_val + 2) + [-float(l_val)] * (2 * l_val + 2)
        ev += [float(l_val + 1)] * (2 * l_val) + [-float(l_val + 1)] * (2 * l_val)
    return np.sort(np.array(ev, dtype=float))


def radial_root(lam2_unit, N, d2, cf=CF):
    """Unique r > 0 with sum lam^2 V'_{d2,N}(r^2 lam^2) = 0 (V' increasing => unique minimum)."""
    nz = lam2_unit[lam2_unit > 1e-12]

    def g(r):
        return float(np.sum(nz * pot_V1(r * r * nz, N, d2, cf)))

    lo = 1e-4
    _check(g(lo) < 0.0, "radial root: g(lo) not negative")
    hi = 0.05
    it = 0
    while g(hi) <= 0.0:
        hi *= 1.5
        it += 1
        _check(it < 200, "radial root bracket failed")
    return float(spo.brentq(g, lo, hi, xtol=1e-15, rtol=4e-15, maxiter=500))


# ---------------------------------------------------------------------------
# Vectorized Hermitian packing (Paper XXII ordering: diag, then (Re, Im) of i<j)
# ---------------------------------------------------------------------------
_TRI = {}


def _tri(N):
    if N not in _TRI:
        _TRI[N] = np.triu_indices(N, 1)
    return _TRI[N]


def unpack_herm(v, N):
    iu, ju = _tri(N)
    A = np.zeros((N, N), dtype=complex)
    d = np.arange(N)
    A[d, d] = v[:N]
    z = v[N::2] + 1j * v[N + 1::2]
    A[iu, ju] = z
    A[ju, iu] = np.conj(z)
    return A


def unpack_herm4(x, N):
    n2 = N * N
    return [unpack_herm(x[m * n2:(m + 1) * n2], N) for m in range(len(x) // n2)]


def pack_herm(A):
    N = A.shape[0]
    iu, ju = _tri(N)
    out = np.empty(N * N)
    out[:N] = np.real(np.diag(A))
    z = A[iu, ju]
    out[N::2] = np.real(z)
    out[N + 1::2] = np.imag(z)
    return out


def pack_grad(G):
    N = G.shape[0]
    iu, ju = _tri(N)
    out = np.empty(N * N)
    out[:N] = np.real(np.diag(G))
    z = G[iu, ju]
    out[N::2] = 2.0 * np.real(z)
    out[N + 1::2] = 2.0 * np.imag(z)
    return out


def pack_herm4(hs):
    return np.concatenate([pack_herm(np.asarray(h, dtype=complex)) for h in hs])


def mass_vec(N, n_mats=4):
    m = np.full(N * N, 2.0)
    m[:N] = 1.0
    return np.tile(m, n_mats)


def ydir(mats, N):
    """Orthonormal-Frobenius coordinate vector of a list of Hermitian matrices."""
    return np.sqrt(mass_vec(N, len(mats))) * pack_herm4(mats)


def traceless_basis(N, n_mats):
    """Orthonormal basis (in Frobenius y-coordinates) of the traceless subspace."""
    n2 = N * N
    cols = []
    for m in range(n_mats):
        base = m * n2
        for k in range(1, N):
            v = np.zeros(n_mats * n2)
            v[base:base + k] = 1.0
            v[base + k] = -float(k)
            cols.append(v / np.sqrt(k * k + k))
        for j in range(N, n2):
            v = np.zeros(n_mats * n2)
            v[base + j] = 1.0
            cols.append(v)
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Dirac operators: full 4N^2 and exact chiral block B (D = [[0, B], [B^+, 0]])
# ---------------------------------------------------------------------------
def build_D(as_, hs_):
    D = sum(np.kron(AXIALS[mu], K_op(hs_[mu])) for mu in range(4))
    if as_ is not None:
        D = D + sum(np.kron(GAMMAS[mu], A_op(as_[mu])) for mu in range(4))
    return 0.5 * (D + D.conj().T)


def build_B(as_, hs_):
    B = sum(np.kron(AXB[mu], K_op(hs_[mu])) for mu in range(4))
    if as_ is not None:
        B = B + sum(np.kron(GAB[mu], A_op(as_[mu])) for mu in range(4))
    return B


def chiral_E(as_, hs_, N, d2, cf=CF):
    B = build_B(as_, hs_)
    Hp = B @ B.conj().T
    ev2 = np.maximum(np.linalg.eigvalsh(0.5 * (Hp + Hp.conj().T)), 0.0)
    return 2.0 * float(np.sum(pot_V(ev2, N, d2, cf=cf)))


def chiral_eg(as_, hs_, N, d2, cf=CF):
    """E = 2 Tr V(B B^+); G_B = 2 V'(B B^+) B; dE = 2 Re Tr(G_B^+ dB)."""
    B = build_B(as_, hs_)
    Hp = B @ B.conj().T
    ev2, U = np.linalg.eigh(0.5 * (Hp + Hp.conj().T))
    ev2 = np.maximum(ev2, 0.0)
    E = 2.0 * float(np.sum(pot_V(ev2, N, d2, cf=cf)))
    Vp = pot_V1(ev2, N, d2, cf=cf)
    GB = 2.0 * ((U * Vp) @ (U.conj().T @ B))
    C6 = GB.conj().T.reshape(2, N, N, 2, N, N)
    Cd1 = np.einsum("sabtcb->stac", C6)
    Cd2 = np.einsum("sabtad->stbd", C6)
    gh = []
    for mu in range(4):
        X = np.einsum("ts,stac->ac", AXB[mu], Cd1)
        Y = np.einsum("ts,stbd->bd", AXB[mu], Cd2)
        Q = X - Y.T
        gh.append(Q + Q.conj().T)
    ga = None
    if as_ is not None:
        ga = []
        for mu in range(4):
            X = np.einsum("ts,stac->ac", GAB[mu], Cd1)
            Y = np.einsum("ts,stbd->bd", GAB[mu], Cd2)
            Q = X + Y.T
            ga.append(Q + Q.conj().T)
    return E, ga, gh


def full_eg(as_, hs_, N, d2):
    """Reference full 4N^2 implementation (Paper XXII full8_eg contraction)."""
    D = build_D(as_, hs_)
    ev, U = la.eigh(D)
    e2 = ev * ev
    E = float(np.sum(pot_V(e2, N, d2)))
    GD = (U * (2.0 * ev * pot_V1(e2, N, d2))) @ U.conj().T
    G6 = GD.reshape(4, N, N, 4, N, N)
    Cd1 = np.einsum("sabtcb->stac", G6)
    Cd2 = np.einsum("sabtad->stbd", G6)
    gh = []
    for mu in range(4):
        X = np.einsum("ts,stac->ac", AXIALS[mu], Cd1)
        Y = np.einsum("ts,stbd->bd", AXIALS[mu], Cd2)
        G = X - Y.T
        gh.append(0.5 * (G + G.conj().T))
    ga = None
    if as_ is not None:
        ga = []
        for mu in range(4):
            X = np.einsum("ts,stac->ac", GAMMAS[mu], Cd1)
            Y = np.einsum("ts,stbd->bd", GAMMAS[mu], Cd2)
            G = X + Y.T
            ga.append(0.5 * (G + G.conj().T))
    return E, ga, gh


def eg_x4(x, N, d2):
    hs = unpack_herm4(x, N)
    E, _, gh = chiral_eg(None, hs, N, d2)
    return E, np.concatenate([pack_grad(G) for G in gh])


def paper22_pure_eg(x, N, d2):
    """Bit-faithful copy of Paper XXII multi_mass_eg with weights [(cF, d2)] (overflow-guarded exp)."""
    hs = []
    idx = 0
    for _ in range(4):
        A = np.zeros((N, N), dtype=complex)
        for i in range(N):
            A[i, i] = x[idx]
            idx += 1
        for i in range(N):
            for j in range(i + 1, N):
                A[i, j] = x[idx] + 1j * x[idx + 1]
                A[j, i] = x[idx] - 1j * x[idx + 1]
                idx += 2
        hs.append(A)
    Ks = [left_op(h) - right_op(h) for h in hs]
    D = sum(np.kron(AXIALS[mu], Ks[mu]) for mu in range(4))
    D = 0.5 * (D + D.conj().T)
    ev, U = la.eigh(D)
    e2 = ev * ev
    ex, ex1, _, act, nact = _exp_parts(e2)
    E = float(np.sum(e2 * ex) / (4.0 * N))
    Vp = (1.0 + ALPHA * e2) * ex / (4.0 * N)
    if nact:
        Vp = np.where(act, (ex + ALPHA * e2 * ex1) / (4.0 * N), Vp)
    E -= (CF / 4.0) * float(np.sum(np.log(e2 + d2)))
    Vp -= (CF / 4.0) / (e2 + d2)
    G_D = (U * (2.0 * ev * Vp)) @ U.conj().T
    G4 = G_D.reshape(4, N, N, 4, N, N)
    g_vec = []
    for mu in range(4):
        M_mu = np.einsum("sabtcd,ts->abcd", G4, AXIALS[mu])
        G_h = np.einsum("abcb->ac", M_mu) - np.einsum("abad->bd", M_mu).T
        G_h = 0.5 * (G_h + G_h.conj().T)
        for i in range(N):
            g_vec.append(G_h[i, i].real)
        for i in range(N):
            for j in range(i + 1, N):
                g_vec.append(2.0 * G_h[i, j].real)
                g_vec.append(2.0 * G_h[i, j].imag)
    return E, np.array(g_vec, dtype=float)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def diag_h(hs, N):
    IN = np.eye(N)
    ht = [h - (np.trace(h).real / N) * IN for h in hs]
    Ks = [K_op(h) for h in ht]
    Del = sum(K @ K for K in Ks)
    evDel = np.linalg.eigvalsh(0.5 * (Del + Del.conj().T))
    sv = la.svdvals(build_B(None, ht))
    absev = np.sort(np.repeat(sv, 2))
    G = np.array([[np.trace(ht[m] @ ht[n]).real for n in range(4)] for m in range(4)])
    gev, gvec = np.linalg.eigh(G)
    order = np.argsort(gev)[::-1]
    gram = gev[order]
    O = gvec[:, order]
    # principal-axis frame (rotation-invariant): hp[0..2] leading axes, hp[3] weakest axis
    hp = [sum(O[mu, i] * ht[mu] for mu in range(4)) for i in range(4)]
    num = 0.0
    den = 0.0
    nrm = 0.0
    Cs = []
    for i, j, k in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        C = hp[i] @ hp[j] - hp[j] @ hp[i]
        Cs.append((C, hp[k]))
        num += float(np.trace(-1j * hp[k] @ C).real)
        nrm += float(la.norm(hp[k]) ** 2)
        den += float(la.norm(C) ** 2)
    kappa = num / max(nrm, 1e-300)
    res2 = sum(float(la.norm(C - 1j * kappa * hk) ** 2) for C, hk in Cs)
    su2_res = float(np.sqrt(res2 / den)) if den > 1e-300 else 0.0
    ev4 = np.sort(np.linalg.eigvalsh(0.5 * (hp[3] + hp[3].conj().T)))
    h4_split = float(np.max(np.abs(ev4[1::2] - ev4[0::2]))) if N % 2 == 0 else None
    R2 = sum(h @ h for h in ht)
    evR = np.linalg.eigvalsh(0.5 * (R2 + R2.conj().T))
    kd = int(np.sum(evDel < 1e-6))
    kdk = int(np.sum(absev < 1e-4))
    return {
        "ker_Delta_mod": kd,
        "ker_DK": kdk,
        "gap_DK": float(absev[kdk]) if kdk < absev.size else 0.0,
        "laplacian_gap_min_nonzero_Delta_mod": float(evDel[kd]) if kd < evDel.size else 0.0,
        "gram4": [float(v) for v in gram],
        "gram4_ratio_lam4_over_lam1": float(gram[3] / max(gram[0], 1e-300)),
        "fourth_axis_rms_fraction": float(np.sqrt(max(gram[3], 0.0) / max(float(np.sum(gram[:3])), 1e-300))),
        "su2_commutator_residual_principal_axes": su2_res,
        "su2_commutator_kappa": float(kappa),
        "max_h4_pair_split_principal_axis": h4_split,
        "R2_spread": float((evR[-1] - evR[0]) / max(1e-12, float(np.mean(evR)))),
    }


def classify(dg):
    kd, kdk, g = dg["ker_Delta_mod"], dg["ker_DK"], dg["gram4"]
    if kd == 1 and kdk == 4:
        if g[3] > 1e-3 * g[0]:
            return "irreducible_4axis_kramers_crystal"
        return "irreducible_reduced_axis_single_sheet"
    if kd == 2 and kdk == 8:
        return "separated_two_sheet"
    return f"multi_sheet_ker_{kd}_{kdk}"


# Hard acceptance tolerance (packed-coordinate gradient infinity norm) for every ACCEPTED final
# solution; exploratory multi-start trials are recorded but only accepted solutions must meet it.
ACCEPT_GRAD_TOL = 2.5e-6


def frob_grad_norm(g, N):
    """Exact Frobenius norm of the matrix gradient, sqrt(g^T M^{-1} g), M = Paper XXII packing weights."""
    return float(la.norm(g / np.sqrt(mass_vec(N, g.size // (N * N)))))


def lbfgs(fun, x0, args, maxiter, ftol, gtol, polish_maxiter=0, grad_tol=ACCEPT_GRAD_TOL):
    """L-BFGS-B with an optional polish restart and a full convergence record (args[0] must be N)."""
    res = spo.minimize(fun, x0, args=args, method="L-BFGS-B", jac=True,
                       options={"maxiter": maxiter, "ftol": ftol, "gtol": gtol})
    nit = int(res.nit)
    restarts = 0
    E, g = fun(res.x, *args)
    gi = float(np.max(np.abs(g)))
    if polish_maxiter > 0 and not (bool(res.success) and gi < grad_tol):
        res = spo.minimize(fun, res.x, args=args, method="L-BFGS-B", jac=True,
                           options={"maxiter": polish_maxiter, "ftol": ftol, "gtol": gtol})
        nit += int(res.nit)
        restarts = 1
        E, g = fun(res.x, *args)
        gi = float(np.max(np.abs(g)))
    rec = {"success": bool(res.success), "status": int(res.status), "message": str(res.message),
           "nit_total": nit, "maxiter": int(maxiter), "polish_restarts": restarts, "polish_maxiter": int(polish_maxiter),
           "ftol": float(ftol), "gtol": float(gtol), "E": float(E), "grad_inf_norm": gi,
           "grad_frob_norm": frob_grad_norm(g, int(args[0])), "accept_grad_tol": float(grad_tol),
           "converged": bool(res.success) and gi < grad_tol}
    return res.x.copy(), rec


def kramers_K2_minus1_principal_axes(hs, N):
    """Test anti-unitary K = U_K o conj (U_K^T = -U_K, K^2 = -I) with signs (-1,-1,-1,+1)
    on centered principal Gram axes a_1..a_4 (descending; cross-ref Script 2 Prop. 4.2(a))."""
    if N % 2 != 0:
        return {"applicable_even_N": False}
    IN = np.eye(N, dtype=complex)
    ht = [h - (np.trace(h).real / N) * IN for h in hs]
    G = np.array([[np.trace(ht[m] @ ht[n]).real for n in range(4)] for m in range(4)])
    gev, gvec = np.linalg.eigh(G)
    order = np.argsort(gev)[::-1]
    O = gvec[:, order]
    axes = [sum(O[mu, k] * ht[mu] for mu in range(4)) for k in range(4)]
    iu = np.triu_indices(N, 1)
    nb = len(iu[0])
    Bskew = np.zeros((N * N, nb))
    for k, (i, j) in enumerate(zip(iu[0], iu[1])):
        Bskew[i * N + j, k] = 1.0 / np.sqrt(2.0)
        Bskew[j * N + i, k] = -1.0 / np.sqrt(2.0)
    signs = (-1.0, -1.0, -1.0, 1.0)
    hscale = max(float(la.norm(a, ord=2)) for a in axes)
    A = np.vstack([(np.kron(IN, axes[k]) - signs[k] * np.kron(axes[k], IN)) @ Bskew for k in range(4)])
    _, sv, Vh = np.linalg.svd(A, full_matrices=False)
    smin = float(sv[-1])
    rel = smin / max(2.0 * hscale, 1e-300)
    Um = (Bskew @ Vh[-1].conj()).reshape(N, N)
    Pp, _, Qh = np.linalg.svd(Um)
    W = Pp @ Qh
    conj_res = max(float(la.norm(W @ axes[k].conj() @ W.conj().T - signs[k] * axes[k])) for k in range(4))
    inv_res = float(la.norm(W @ W.conj() + IN))
    return {
        "signs_principal_axes": [-1, -1, -1, 1],
        "sigma_min_rel": rel,
        "max_conjugation_residual": conj_res,
        "K2_plus_I_frobenius_residual": inv_res,
        "cross_ref": "Script 2 (Proposition 4.2(a)) polishes N=12 seed 213 with Newton-CG to conjugation residual 1.39e-12 and a_4 doublet split 6.13e-13",
    }


# ---------------------------------------------------------------------------
# Daleckii-Krein second derivative of S = sum_i f(lam_i), f(lam) = V(lam^2),
# along D(eps) = D_0 + eps V, split into zero-zero / zero-nonzero / nonzero-
# nonzero blocks (zero modes treated as exactly 0; f'(0) = 0).
# ---------------------------------------------------------------------------
def dk_second(lam, U, V, N, d2, ztol=1e-6, dtol=1e-7, cf=CF):
    z = np.abs(lam) < ztol
    n = ~z
    Uz = U[:, z]
    Un = U[:, n]
    ln = lam[n]
    VUn = V @ Un
    Wzz = Uz.conj().T @ (V @ Uz)
    Wzn = Uz.conj().T @ VUn
    Wnn = Un.conj().T @ VUn
    wzz = float(np.sum(np.abs(Wzz) ** 2))
    if d2 > 0.0:
        kk = wzz * 2.0 * float(pot_V1(0.0, N, d2, cf))
    else:
        _check(wzz < 1e-20, f"d2 -> 0 limit requires P_ker V P_ker = 0, got {wzz}")
        kk = 0.0
    ln2 = ln * ln
    kn = 2.0 * float(np.sum(np.abs(Wzn) ** 2 * (2.0 * pot_V1(ln2, N, d2, cf))[None, :]))
    fp = 2.0 * ln * pot_V1(ln2, N, d2, cf)
    dl = ln[:, None] - ln[None, :]
    close = np.abs(dl) < dtol
    lm = 0.5 * (ln[:, None] + ln[None, :])
    m2 = np.where(close, lm * lm, 1.0)
    fpp = 2.0 * pot_V1(m2, N, d2, cf) + 4.0 * m2 * pot_V2(m2, N, d2, cf)
    F = np.where(close, fpp, (fp[:, None] - fp[None, :]) / np.where(close, 1.0, dl))
    nn = float(np.sum(np.abs(Wnn) ** 2 * F))
    parts = {"zero_zero": kk, "zero_nonzero": kn, "nonzero_nonzero": nn, "PVP_F2": wzz, "n_zero": int(np.sum(z))}
    return kk + kn + nn, parts


def phi_dir(D, V, N, d2):
    """Exact directional derivative Tr(f'(D) V)."""
    lam, U = np.linalg.eigh(D)
    dW = np.einsum("ij,ij->j", U.conj(), V @ U).real
    return float(np.sum(2.0 * lam * pot_V1(lam * lam, N, d2) * dW))


def fd_curv_grad(dirder, eps):
    c1 = (dirder(eps) - dirder(-eps)) / (2.0 * eps)
    c2 = (dirder(2.0 * eps) - dirder(-2.0 * eps)) / (4.0 * eps)
    return (4.0 * c1 - c2) / 3.0, c1


def fd_curvature(Efun, eps):
    s0 = Efun(0.0)
    sp1, sm1 = Efun(eps), Efun(-eps)
    sp2, sm2 = Efun(2.0 * eps), Efun(-2.0 * eps)
    c1 = (sp1 - 2.0 * s0 + sm1) / eps ** 2
    c2 = (sp2 - 2.0 * s0 + sm2) / (4.0 * eps ** 2)
    return {"rich": (4.0 * c1 - c2) / 3.0, "raw_eps": c1, "raw_2eps": c2, "first_deriv": (sp1 - sm1) / (2.0 * eps), "S0": s0}


def fd_hessian(grad_fn, x0, h):
    n = x0.size
    H = np.zeros((n, n))
    for i in range(n):
        xp = x0.copy()
        xp[i] += h
        xm = x0.copy()
        xm[i] -= h
        H[:, i] = (grad_fn(xp) - grad_fn(xm)) / (2.0 * h)
    return H


def scaled_err(a, b):
    """|a - b| / max(1, |b|): absolute below unit scale, relative above it."""
    return abs(a - b) / max(1.0, abs(b))


# ===========================================================================
# Self-checks: chirality structure, packing, exact S^2 spectrum, chiral block
# ===========================================================================
def self_checks(results):
    print("=== Self-checks: chiral-block reduction, packing, exact fuzzy S^2 spectrum ===")
    out = {}
    offdiag = 0.0
    for M in GAMMAS + AXIALS:
        offdiag = max(offdiag, float(la.norm(M[np.ix_(CHI_P, CHI_P)])), float(la.norm(M[np.ix_(CHI_M, CHI_M)])))
    _check(offdiag == 0.0, "gamma / axial matrices not chirally off-diagonal")
    out["chiral_diagonal_block_norm"] = offdiag

    rng = np.random.default_rng(20261213)
    x = rng.standard_normal(4 * 25)
    rt = float(np.max(np.abs(pack_herm4(unpack_herm4(x, 5)) - x)))
    _check(rt == 0.0, "pack/unpack roundtrip failed")
    out["pack_roundtrip_err"] = rt

    spec = {}
    for N0 in list(range(2, 7)) + [12]:
        J = su2_c(N0)
        ev = np.sort(np.linalg.eigvalsh(build_D(None, J)))
        err = float(np.max(np.abs(ev - s2_signed(N0))))
        _check(err < 1e-12, f"exact S^2_{N0} spectrum mismatch {err}")
        spec[f"N0={N0}"] = err
    out["exact_S2_spectrum_max_err"] = spec

    # Physical-scale chiral-block vs full 4N^2 checks (where E ~ O(10) so the fermionic
    # -(cF/4) ln det(D^2 + d2) term is O(10) and strongly resolved in fp64, unlike large
    # random scale 0.25 where exp(alpha D^2) ~ 1e17 swamps ln det), plus a cF-perturbation
    # sensitivity test proving that altering cF immediately trips the check.
    cmp = {}
    phys_cases = []
    r101 = np.random.default_rng(101)
    phys_cases.append(("N4_8matrix_phys", 4, unpack_herm4(r101.standard_normal(4 * 16) * 0.03, 4),
                       unpack_herm4(r101.standard_normal(4 * 16) * 0.03, 4)))
    r102 = np.random.default_rng(102)
    phys_cases.append(("N12_4matrix_phys", 12, None,
                       unpack_herm4(r102.standard_normal(4 * 144) * 0.03, 12)))
    J6_sc = su2_c(6)
    hs_66_sc = [la.block_diag(0.16 * J6_sc[a], 0.16 * J6_sc[a]).astype(complex) for a in range(3)]
    hs_66_sc.append(np.diag([0.20] * 6 + [-0.20] * 6).astype(complex))
    phys_cases.append(("N12_two_sheet_phys", 12, None, hs_66_sc))
    max_abs_e = 0.0
    for label, N, as_, hs in phys_cases:
        Ec, gac, ghc = chiral_eg(as_, hs, N, D2_BASE)
        Ef, gaf, ghf = full_eg(as_, hs, N, D2_BASE)
        _check(abs(Ef) < 200.0, f"chiral self-check {label} not at physical energy scale: E_full={Ef}")
        gc = np.concatenate([pack_grad(G) for G in ((gac or []) + ghc)])
        gf = np.concatenate([pack_grad(G) for G in ((gaf or []) + ghf)])
        e_abs = abs(Ec - Ef)
        g_abs = float(np.max(np.abs(gc - gf)))
        e_err = e_abs / max(1.0, abs(Ef))
        g_err = g_abs / max(1.0, float(np.max(np.abs(gf))))
        _check(e_abs < 1e-12 and g_abs < 1e-12,
               f"chiral block vs full mismatch {label}: |dE|={e_abs}, |dg|_inf={g_abs}")
        # Genuinely recompute chiral_eg at perturbed cF*(1+1e-5) against unperturbed full_eg:
        # requires the 1e-12 comparison tolerance to fail AND matches the analytic log-det shift.
        Ec_pert_cF, gac_pert, ghc_pert = chiral_eg(as_, hs, N, D2_BASE, cf=CF * (1.0 + 1e-5))
        gc_pert = np.concatenate([pack_grad(G) for G in ((gac_pert or []) + ghc_pert)])
        ferm_shift = abs(Ec_pert_cF - Ef)
        ferm_grad_shift = float(np.max(np.abs(gc_pert - gf)))
        B_sc = build_B(as_, hs)
        Hp_sc = B_sc @ B_sc.conj().T
        ev2_sc = np.maximum(np.linalg.eigvalsh(0.5 * (Hp_sc + Hp_sc.conj().T)), 0.0)
        expected_shift = -2.0 * (1e-5 * CF / 4.0) * float(np.sum(np.log(ev2_sc + D2_BASE)))
        shift_rel_err = abs((Ec_pert_cF - Ec) - expected_shift) / max(1e-30, abs(expected_shift))
        _check(ferm_shift > 1e-4 and ferm_grad_shift > 1e-6 and shift_rel_err < 1e-9,
               f"chiral self-check {label} cF-perturbation failed: dE={ferm_shift}, dg={ferm_grad_shift}, rel={shift_rel_err}")
        max_abs_e = max(max_abs_e, e_abs)
        cmp[label] = {
            "E_full": Ef, "E_abs_err": e_abs, "E_scaled_err": e_err,
            "grad_abs_err": g_abs, "grad_scaled_err": g_err,
            "cF_rel_perturbation_1e-5_abs_E_shift_vs_full": ferm_shift,
            "cF_rel_perturbation_1e-5_grad_inf_shift_vs_full": ferm_grad_shift,
            "cF_rel_perturbation_1e-5_vs_logdet_rel_err": shift_rel_err,
            "dim_full": 4 * N * N, "dim_block": 2 * N * N,
        }
        print(f"  chiral block vs full ({label}, E={Ef:.4f}): |dE|={e_abs:.2e}, |dg|={g_abs:.2e}, dE(dcF/cF=1e-5)={ferm_shift:.2e}")
    out["chiral_block_vs_full"] = cmp
    out["chiral_block_vs_full_max_abs_E_err"] = max_abs_e

    # gradient finite-difference check of the chiral 4-matrix gradient at N = 5.
    # D_K always carries 4 exact zero modes (e_s x I_N), where V''' ~ cF/d2^3, so the
    # check uses d2 = 0.05 (Paper XXII S1 convention) and Richardson-extrapolated
    # central differences (eps = 1e-5 and 5e-6) to remove the O(eps^2) truncation.
    d2_fd = 0.05
    x5 = np.random.default_rng(103).standard_normal(100) * 0.3
    _, g5a = eg_x4(x5, 5, d2_fd)

    def _cd(idx, h):
        xp = x5.copy()
        xp[idx] += h
        xm = x5.copy()
        xm[idx] -= h
        return (eg_x4(xp, 5, d2_fd)[0] - eg_x4(xm, 5, d2_fd)[0]) / (2.0 * h)

    fd = 0.0
    for idx in range(0, 100, 7):
        gn = (4.0 * _cd(idx, 5e-6) - _cd(idx, 1e-5)) / 3.0
        fd = max(fd, abs(g5a[idx] - gn) / max(1.0, abs(gn)))
    _check(fd < 1e-7, f"chiral gradient FD mismatch {fd}")
    out["chiral_gradient_fd_scaled_err_N5"] = fd
    out["chiral_gradient_fd_setup"] = "N=5, d2=0.05, Richardson (4 g(5e-6) - g(1e-5))/3, every 7th coordinate"
    results["self_checks"] = out


# ===========================================================================
# SECTION 1: Theorem 2.1 (No-Go J)
# ===========================================================================
def section_1(results):
    print("=== Section 1: Theorem 2.1 (No-Go J) -- coincident-brane chiral zero-mode repulsion ===")
    d2 = D2_BASE
    sec = {}
    r_store = {}
    analytic_store = {}

    # ---------------- 1A ----------------
    one_a = {}
    for k, N0, expv in ((2, 3, -144.956), (2, 4, -117.540), (3, 2, -306.973)):
        N = k * N0
        lam0 = s2_signed(N0)
        lam2 = lam0 * lam0
        r = radial_root(lam2, N, d2)
        r_store[(k, N0)] = r
        J = su2_c(N0)
        Ik = np.eye(k, dtype=complex)
        hk = [np.kron(Ik, r * J[a]) for a in range(3)] + [np.zeros((N, N), dtype=complex)]
        Dk = build_D(None, hk)
        evk = np.sort(np.linalg.eigvalsh(Dk))
        spec_err = float(np.max(np.abs(evk - np.sort(np.repeat(r * lam0, k * k)))))
        kerk = int(np.sum(np.abs(evk) < 1e-4))
        _check(spec_err < 1e-10, f"k x S^2 spectrum != k^2-fold S^2 spectrum ({spec_err})")
        _check(kerk == 4 * k * k, f"ker(D_K) of {k}xS^2_{N0} = {kerk} != {4 * k * k}")
        T = np.zeros((k, k), dtype=complex)
        T[0, 0] = 1.0
        T[1, 1] = -1.0
        T /= np.sqrt(2.0 * N0)
        dT = np.kron(T, np.eye(N0, dtype=complex))
        _check(abs(la.norm(dT) - 1.0) < 1e-14, "Higgs direction not Frobenius-normalized")
        adT = K_op(T)
        tr_adT2 = float(np.trace(adT @ adT).real)
        _check(abs(tr_adT2 - 2.0 * k / N0) < 1e-13, "Tr(ad_T^2) != 2k/N0")
        dD = np.kron(AXIALS[3], K_op(dT))
        anti = float(la.norm(Dk @ dD + dD @ Dk))
        _check(anti < 1e-12, f"{{D_K, delta D}} != 0 ({anti})")
        x = r * r * lam2
        analytic = (4.0 * k / N0) * float(np.sum(pot_V1(x, N, d2)))
        pole = -4.0 * k * CF / (N0 * d2)
        zm_total = (4.0 * k / N0) * 4.0 * float(pot_V1(0.0, N, d2))
        _check(abs(zm_total - (pole + 4.0 / N0 ** 2)) < 1e-10, "zero-mode decomposition mismatch")
        E_closed = k * k * float(np.sum(pot_V(x, N, d2)))
        dEdr = k * k * float(np.sum(2.0 * r * lam2 * pot_V1(x, N, d2)))

        def S_of(eps, hk=hk, dT=dT, N=N):
            return energy_from_ev(np.linalg.eigvalsh(build_D(None, hk[:3] + [eps * dT])), N, d2)

        fdc = fd_curvature(S_of, 1e-4)
        _check(abs(fdc["S0"] - E_closed) < 1e-10 * max(1.0, abs(E_closed)), "closed-form energy mismatch")
        rr = scaled_err(fdc["rich"], analytic)
        rw = scaled_err(fdc["raw_eps"], analytic)
        _check(rr < 1e-6 and rw < 1e-5, f"1A FD vs analytic: rich {rr}, raw {rw}")
        # Verify finite-d2 radial-stationarity negativity identity (d2 < k N0 cF => S''(0) < 0 strictly):
        # x_* sum V'(x) = -sum (x - x_*) V'(x) < 0 where V'_{d2,N}(x_*) = 0.
        _check(d2 < N * CF, "d2 >= k N0 cF")
        x_zero_v1 = float(spo.brentq(lambda xx: float(pot_V1(xx, N, d2)), 1e-12, 50.0, xtol=1e-15))
        lhs_id = x_zero_v1 * float(np.sum(pot_V1(x, N, d2)))
        rhs_id = -float(np.sum((x - x_zero_v1) * pot_V1(x, N, d2)))
        _check(abs(lhs_id - rhs_id) < 1e-10 and rhs_id < 0.0,
               f"radial-stationarity monotonicity identity failed: {lhs_id} vs {rhs_id}")
        t_indep_alt = None
        if k == 3:
            T_alt = np.diag([1.0, 1.0, -2.0]).astype(complex) / np.sqrt(6.0 * N0)
            dT_alt = np.kron(T_alt, np.eye(N0, dtype=complex))
            _check(abs(la.norm(dT_alt) - 1.0) < 1e-14 and abs(np.trace(T_alt).real) < 1e-14,
                   "k=3 diag(1,1,-2) T not normalized/traceless")
            fdc_alt = fd_curvature(
                lambda eps, hk=hk, dT_alt=dT_alt, N=N: energy_from_ev(
                    np.linalg.eigvalsh(build_D(None, hk[:3] + [eps * dT_alt])), N, d2), 1e-4)
            rr_alt = scaled_err(fdc_alt["rich"], analytic)
            _check(rr_alt < 1e-6, f"1A k=3 diag(1,1,-2) T-independence failed: {rr_alt}")
            t_indep_alt = {"T": "diag(1,1,-2)/sqrt(6*N0)", "fd_richardson": fdc_alt["rich"],
                           "scaled_err_vs_analytic": rr_alt}
        analytic_store[(k, N0)] = analytic
        _expect(f"1A_{k}xS2_{N0}_curvature", abs(analytic - expv) < 0.01, f"analytic {analytic:.6f} vs expected {expv}", True)
        one_a[f"{k}xS2_{N0}"] = {
            "k": k, "N0": N0, "N": N, "r_star": r, "E_star": E_closed, "radial_dE_dr": dEdr,
            "spectrum_err_vs_k2_fold": spec_err, "ker_DK": kerk, "anticommutator_norm": anti,
            "Tr_adT_squared": tr_adT2, "analytic_curvature": analytic,
            "zero_mode_pole_minus_4k_cF_over_N0_d2": pole,
            "zero_mode_total_incl_bosonic_4_over_N0sq": zm_total,
            "nonzero_mode_part": analytic - zm_total,
            "radial_stationarity_x_star_V1_zero": x_zero_v1,
            "radial_stationarity_monotonicity_sum_neg": rhs_id,
            "fd_raw_eps_1e-4": fdc["raw_eps"], "fd_raw_eps_2e-4": fdc["raw_2eps"],
            "fd_richardson": fdc["rich"], "scaled_err_richardson": rr, "scaled_err_raw_eps_1e-4": rw,
            "fd_first_derivative": fdc["first_deriv"], "expected_value": expv,
        }
        if t_indep_alt is not None:
            one_a[f"{k}xS2_{N0}"]["T_independence_diag_1_1_minus2"] = t_indep_alt
        print(f"  1A {k}xS^2_{N0} (N={N}): r*={r:.6f}, analytic={analytic:.6f} (pole {pole:.4f}), FD={fdc['rich']:.6f}, rel={rr:.1e}")
    sec["1A_exact_curvature_vs_fd"] = one_a

    # ---------------- 1B ----------------
    t0 = time.time()
    k, N0, N = 2, 3, 6
    r = r_store[(2, 3)]
    J = su2_c(N0)
    I3 = np.eye(3, dtype=complex)
    Zc = np.zeros((N, N), dtype=complex)
    hk = [np.kron(I2, r * J[a]) for a in range(3)] + [Zc]
    x0 = pack_herm4(hk)
    E0, g0 = eg_x4(x0, N, d2)
    gi = float(np.max(np.abs(g0)))
    _check(gi < 1e-7, f"2xS^2_3 not stationary: {gi}")
    Hx = fd_hessian(lambda xx: eg_x4(xx, N, d2)[1], x0, 1e-5)
    asym = float(la.norm(Hx - Hx.T) / la.norm(Hx))
    _check(asym < 1e-6, f"Hessian asymmetry {asym}")
    sw = np.sqrt(mass_vec(N))
    Hy = 0.5 * (Hx + Hx.T) / np.outer(sw, sw)
    evH, VH = np.linalg.eigh(Hy)
    n_neg = int(np.sum(evH < -1e-4))
    n_zero = int(np.sum(np.abs(evH) <= 1e-4))
    n_pos = int(np.sum(evH > 1e-4))
    sig = [sx, sy, sz]
    nrm = 1.0 / np.sqrt(2.0 * N0)
    Q3 = np.column_stack([ydir([Zc, Zc, Zc, nrm * np.kron(s, I3)], N) for s in sig])
    _check(float(la.norm(Q3.T @ Q3 - np.eye(3))) < 1e-12, "Higgs basis not orthonormal")
    an = analytic_store[(2, 3)]
    H3 = Q3.T @ Hy @ Q3
    ev3 = np.linalg.eigvalsh(0.5 * (H3 + H3.T))
    err3 = float(np.max(np.abs(ev3 - an)) / abs(an))
    leak3 = float(la.norm(Hy @ Q3 - Q3 @ H3) / la.norm(H3))
    sel = np.abs(evH - an) < 1e-3 * abs(an)
    n_sel = int(np.sum(sel))
    overlap3 = float(la.norm(Q3.T @ VH[:, sel]) ** 2)
    _check(err3 < 1e-5 and leak3 < 1e-5, f"Higgs block mismatch: err {err3}, leak {leak3}")
    _check(n_sel == 3 and abs(overlap3 - 3.0) < 1e-6, f"Higgs eigenvectors: n={n_sel}, overlap={overlap3}")
    # exact Daleckii-Krein on the brane blocks (2 off-diagonal blocks, tau^2 = 2/N0 each)
    D0s = build_D(None, [r * J[0], r * J[1], r * J[2], np.zeros((N0, N0), dtype=complex)])
    lam_s, U_s = la.eigh(D0s)
    dk4, _ = dk_second(lam_s, U_s, np.kron(AXIALS[3], np.eye(N0 * N0)), N, d2)
    _check(scaled_err((4.0 / N0) * dk4, an) < 1e-10, "Daleckii-Krein Higgs curvature != 1A formula")
    dk1, p1 = dk_second(lam_s, U_s, np.kron(AXIALS[0], np.eye(N0 * N0)), N, d2)
    tang_exact = (4.0 / N0) * dk1
    # tangential 9-dim su(2) x I_3 on axes 1..3
    tcols = []
    for a in range(3):
        for s in sig:
            mats = [Zc] * 4
            mats[a] = nrm * np.kron(s, I3)
            tcols.append(ydir(mats, N))
    Q9 = np.column_stack(tcols)
    H9 = Q9.T @ Hy @ Q9
    ev9 = np.linalg.eigvalsh(0.5 * (H9 + H9.T))
    v_t = Q9[:, 2]
    ray_t = float(v_t @ Hy @ v_t)
    dh_t = [nrm * np.kron(sz, I3), Zc, Zc, Zc]
    fdt = fd_curvature(lambda e: chiral_E(None, [hk[m] + e * dh_t[m] for m in range(4)], N, d2), 1e-4)
    _check(scaled_err(ray_t, tang_exact) < 1e-5 and scaled_err(fdt["rich"], tang_exact) < 1e-6,
           f"tangential mode mismatch: Rayleigh {ray_t}, FD {fdt['rich']}, DK {tang_exact}")
    # relative breathing T x J_a (a = 1..3), SU(2)_brane triplet
    bcols = []
    for s in sig:
        v = ydir([np.kron(s, J[a]) for a in range(3)] + [Zc], N)
        bcols.append(v / la.norm(v))
    Qb = np.column_stack(bcols)
    Hb = Qb.T @ Hy @ Qb
    evb = np.linalg.eigvalsh(0.5 * (Hb + Hb.T))
    bz = [np.kron(sz, J[a]) for a in range(3)] + [Zc]
    bn = float(np.sqrt(sum(la.norm(M) ** 2 for M in bz)))
    bz = [M / bn for M in bz]
    fdb = fd_curvature(lambda e: chiral_E(None, [hk[m] + e * bz[m] for m in range(4)], N, d2), 1e-4)
    ray_b = float(Qb[:, 2] @ Hy @ Qb[:, 2])
    _check(abs(ray_b - fdb["rich"]) < 1e-5 * max(1.0, abs(ray_b)), f"breathing Rayleigh {ray_b} vs FD {fdb['rich']}")
    # exact Daleckii-Krein for the normalized breathing direction on the full 144x144 D_K
    D2b = build_D(None, hk)
    lam_2b, U_2b = la.eigh(D2b)
    ker_2b = int(np.sum(np.abs(lam_2b) < 1e-4))
    Vb = sum(np.kron(AXIALS[a], K_op(bz[a])) for a in range(3))
    dkb, pb = dk_second(lam_2b, U_2b, Vb, N, d2)
    eb_ray = scaled_err(ray_b, dkb)
    eb_fd = scaled_err(fdb["rich"], dkb)
    _check(eb_ray < 1e-6 and eb_fd < 1e-6, f"breathing DK {dkb} vs Rayleigh {ray_b} ({eb_ray}) / FD {fdb['rich']} ({eb_fd})")
    # explicit 39-dim symmetry tangent space: 4 translations + 32 gauge (su(6)/su(2)) + 3 SO(4)/SO(3)
    IN6 = np.eye(N, dtype=complex)
    scols = []
    for mu in range(4):
        mats = [Zc] * 4
        mats[mu] = IN6
        scols.append(ydir(mats, N))
    gens = []
    for kk in range(1, N):
        dvec = np.zeros(N, dtype=complex)
        dvec[:kk] = 1.0
        dvec[kk] = -float(kk)
        gens.append(np.diag(dvec))
    for i in range(N):
        for jj in range(i + 1, N):
            Er = np.zeros((N, N), dtype=complex)
            Er[i, jj] = 1.0
            Er[jj, i] = 1.0
            Ei = np.zeros((N, N), dtype=complex)
            Ei[i, jj] = -1j
            Ei[jj, i] = 1j
            gens.extend([Er, Ei])
    for Tg in gens:
        scols.append(ydir([1j * (Tg @ h - h @ Tg) for h in hk], N))
    for a in range(3):
        mats = [Zc] * 4
        mats[3] = hk[a]
        scols.append(ydir(mats, N))
    Us_, ss_, _ = la.svd(np.column_stack(scols), full_matrices=False)
    rank_sym = int(np.sum(ss_ > 1e-8 * ss_[0]))
    Qsym = Us_[:, :rank_sym]
    hq_sym = float(la.norm(Hy @ Qsym))
    Qz = VH[:, np.argsort(np.abs(evH))[:rank_sym]]
    proj_sym = float(la.norm(Qsym @ Qsym.T - Qz @ Qz.T, ord=2))
    _check(proj_sym < 1e-6, f"1B symmetry tangent projector mismatch vs Hessian zero eigenspace: {proj_sym}")
    _expect("1B_symmetry_tangent_rank_39", rank_sym == 39, f"rank = {rank_sym}", True)
    _expect("1B_hessian_annihilates_symmetry_tangent", hq_sym < 1e-5, f"||H Q_sym||_F = {hq_sym:.2e}", True)
    _expect("1B_inertia_21_39_84", (n_neg, n_zero, n_pos) == (21, 39, 84), f"(neg, zero, pos) = ({n_neg}, {n_zero}, {n_pos})", True)
    _expect("1B_ker_DK_16", ker_2b == 16, f"ker(D_K) = {ker_2b}", True)
    i25 = int(np.argmin(np.abs(evH - dkb)))
    v25 = float(evH[i25])
    sel25 = np.abs(evH - v25) < 1e-4 * max(1.0, abs(v25))
    V25 = VH[:, sel25]
    _expect("1B_breathing_is_hessian_eigenvalue_triplet", abs(v25 - dkb) < 1e-5 * max(1.0, abs(dkb)) and int(np.sum(sel25)) == 3,
            f"nearest eigenvalue {v25:.6f} (mult {int(np.sum(sel25))}) vs DK {dkb:.6f}", True)
    _expect("1B_breathing_regression_+25.391541", abs(dkb - 25.391541) < 1e-4, f"DK breathing = {dkb:.6f}", False)
    sec["1B_full_hessian_2xS2_3"] = {
        "N": N, "dim": int(Hy.shape[0]), "r_star": r, "E": E0, "grad_inf_norm": gi,
        "hessian_fd_step": 1e-5, "hessian_rel_asymmetry": asym,
        "ker_DK": ker_2b,
        "n_neg": n_neg, "n_zero": n_zero, "n_pos": n_pos,
        "symmetry_tangent": {
            "construction": "4 translations I_6 + 35 su(6) commutators i[T, h_mu] (32 independent: su(2) x I_3 stabilizer inside su(6)) + 3 rotations h_a -> h_4",
            "n_generators": len(scols), "rank": rank_sym, "min_kept_sv_ratio": float(ss_[rank_sym - 1] / ss_[0]),
            "hessian_norm_on_tangent_F": hq_sym, "projector_diff_vs_zero_eigenspace": proj_sym,
        },
        "negative_eigenvalues": [round(float(v), 6) for v in evH[evH < -1e-4]],
        "lowest_10_positive": [round(float(v), 6) for v in evH[evH > 1e-4][:10]],
        "higgs_su2_x_I3_axis4": {
            "analytic_1A": an, "restricted_eigs": [float(v) for v in ev3], "rel_err_vs_1A": err3,
            "invariant_subspace_leak": leak3, "n_eigs_at_analytic": n_sel, "eigvec_overlap_sum_sq": overlap3,
        },
        "tangential_su2_x_I3_axes123": {
            "restricted_9x9_eigs": [float(v) for v in ev9], "rayleigh_T3_axis1": ray_t,
            "daleckii_krein_exact": tang_exact, "dk_parts_per_unit_block": p1, "fd_energy_richardson": fdt["rich"],
            "note": "pole part identical to the Higgs mode; same-axis commutator term 4 sum |(ad h_1)_ij|^2 V'[x_i,x_j] >= 0 is added",
        },
        "relative_breathing_T_x_J_a": {"restricted_3x3_eigs": [float(v) for v in evb], "rayleigh": ray_b,
                                       "fd_energy_richardson": fdb["rich"], "daleckii_krein_exact": dkb,
                                       "dk_parts": pb, "scaled_err_rayleigh_vs_dk": eb_ray, "scaled_err_fd_vs_dk": eb_fd},
        "eigenvalue_nearest_breathing": {
            "value": v25, "multiplicity": int(np.sum(sel25)),
            "overlap_with_tangential_9dim": float(la.norm(Q9.T @ V25) ** 2),
            "overlap_with_breathing_3dim": float(la.norm(Qb.T @ V25) ** 2),
            "overlap_with_higgs_3dim": float(la.norm(Q3.T @ V25) ** 2),
        },
    }
    print(f"  1B 2xS^2_3 Hessian (144x144, {time.time() - t0:.1f}s): neg={n_neg}, zero={n_zero}, pos={n_pos}, Higgs={ev3[0]:.5f} (x3), "
          f"tangential={ray_t:.5f}, breathing={ray_b:.5f} (DK {dkb:.6f}), sym rank={rank_sym}, ||HQ||={hq_sym:.1e}")

    # ---------------- 1C ----------------
    t0 = time.time()
    N0, k = 5, 2
    found = None
    tried = []
    for seed in (205, 206, 207, 208, 209):
        xs = np.random.default_rng(seed).standard_normal(4 * N0 * N0) * 0.25
        res = spo.minimize(paper22_pure_eg, xs, args=(N0, d2), method="L-BFGS-B", jac=True, options={"maxiter": 180})
        _, g_st1 = eg_x4(res.x, N0, d2)
        stage1 = {"success": bool(res.success), "status": int(res.status), "message": str(res.message),
                  "nit": int(res.nit), "maxiter": 180, "E": float(res.fun),
                  "grad_inf_norm": float(np.max(np.abs(g_st1))), "grad_frob_norm": frob_grad_norm(g_st1, N0),
                  "role": "preliminary Paper XXII-faithful stage (not an accepted solution; polished below)"}
        x5, rec5 = lbfgs(eg_x4, res.x, (N0, d2), 400, 1e-14, 1e-7, polish_maxiter=200)
        dg = diag_h(unpack_herm4(x5, N0), N0)
        tried.append({"seed": seed, "paper22_stage": stage1, "polish": rec5,
                      "ker_Delta_mod": dg["ker_Delta_mod"], "ker_DK": dg["ker_DK"]})
        if dg["ker_Delta_mod"] == 1 and dg["ker_DK"] == 4 and dg["gram4"][3] > 1e-6 and rec5["converged"]:
            found = (seed, x5, rec5, dg)
            break
    _check(found is not None, f"no converged Phase III crystal at N0 = 5: {tried}")
    seed, x5, rec5, dg5 = found
    _check(rec5["grad_inf_norm"] < ACCEPT_GRAD_TOL and rec5["success"], f"Phase III N0=5 not converged: {rec5}")
    IN0 = np.eye(N0)
    h0 = [h - (np.trace(h).real / N0) * IN0 for h in unpack_herm4(x5, N0)]
    lam0 = np.linalg.eigvalsh(build_D(None, h0))
    s_star = radial_root(lam0 * lam0, k * N0, d2)
    h0s = [s_star * h for h in h0]
    Nk = k * N0
    hk = [np.kron(I2, h) for h in h0s]
    D_two = build_D(None, hk)
    ev400 = np.sort(np.linalg.eigvalsh(D_two))
    ker16 = int(np.sum(np.abs(ev400) < 1e-4))
    spec_err = float(np.max(np.abs(ev400 - np.sort(np.repeat(s_star * lam0, 4)))))
    _check(ker16 == 16 and spec_err < 1e-10, f"2xPhaseIII: ker={ker16}, spec err={spec_err}")
    E_two = 4.0 * float(np.sum(pot_V(s_star * s_star * lam0 * lam0, Nk, d2)))
    D0b = build_D(None, h0s)
    lam_b, U_b = la.eigh(D0b)
    tau = 2.0 / np.sqrt(10.0)
    T = np.diag([1.0, -1.0]).astype(complex) / np.sqrt(10.0)
    dT = np.kron(T, np.eye(N0, dtype=complex))
    _check(abs(la.norm(dT) - 1.0) < 1e-14, "1C Higgs direction not normalized")
    pole_exact = 2.0 * tau * tau * 4.0 * 2.0 * float(pot_V1(0.0, Nk, d2))
    pole_1_over_d2 = -4.0 * k * CF / (N0 * d2)
    axes = {}
    for mu in range(4):
        def S_mu(eps, mu=mu):
            hs = list(hk)
            hs[mu] = hk[mu] + eps * dT
            return energy_from_ev(np.linalg.eigvalsh(build_D(None, hs)), Nk, d2)

        fdc = fd_curvature(S_mu, 1e-4)
        Vmu = np.kron(AXIALS[mu], np.eye(N0 * N0))
        dk, parts = dk_second(lam_b, U_b, Vmu, Nk, d2)
        _check(parts["n_zero"] == 4, f"1C zero-mode count {parts['n_zero']}")
        analytic = 2.0 * tau * tau * dk
        pole_part = 2.0 * tau * tau * parts["zero_zero"]
        rr = scaled_err(fdc["rich"], analytic)
        _check(rr < 1e-6, f"1C axis {mu}: FD {fdc['rich']} vs DK {analytic}")
        _check(abs(parts["PVP_F2"] - 4.0) < 1e-10 and abs(pole_part - pole_exact) < 1e-8 * abs(pole_exact),
               f"1C axis {mu}: zero-mode pole mismatch {parts['PVP_F2']}, {pole_part}")
        hs_b = list(hk)
        hs_b[mu] = hk[mu] + 1e-3 * dT
        ev_dir = np.sort(np.linalg.eigvalsh(build_D(None, hs_b)))
        ev_blk = np.sort(np.concatenate([lam_b, lam_b, np.linalg.eigvalsh(D0b + 1e-3 * tau * Vmu),
                                         np.linalg.eigvalsh(D0b - 1e-3 * tau * Vmu)]))
        blk_err = float(np.max(np.abs(ev_dir - ev_blk)))
        _check(blk_err < 1e-10, f"1C axis {mu}: brane-block decomposition err {blk_err}")
        axes[f"mu={mu}"] = {
            "fd_richardson": fdc["rich"], "fd_raw_eps_1e-4": fdc["raw_eps"], "fd_first_derivative": fdc["first_deriv"],
            "daleckii_krein_exact": analytic, "scaled_err": rr,
            "zero_mode_pole_part": pole_part, "zero_nonzero_part": 2.0 * tau * tau * parts["zero_nonzero"],
            "nonzero_nonzero_part": 2.0 * tau * tau * parts["nonzero_nonzero"],
            "block_decomposition_err_eps_1e-3": blk_err,
        }
        print(f"  1C axis {mu}: curvature FD={fdc['rich']:.5f}, DK={analytic:.5f} = pole {pole_part:.4f} + "
              f"O(1) {2.0 * tau * tau * (parts['zero_nonzero'] + parts['nonzero_nonzero']):.5f}")
    all_neg = all(v["daleckii_krein_exact"] < 0.0 for v in axes.values())
    _expect("1C_all_four_axes_negative_curvature", all_neg,
            "curvatures " + ", ".join(f"{v['daleckii_krein_exact']:.4f}" for v in axes.values()), True)
    sec["1C_two_brane_phaseIII_N5"] = {
        "phaseIII_seed": seed, "phaseIII_seeds_tried": tried, "phaseIII_N5_E": rec5["E"],
        "phaseIII_N5_optimizer": rec5, "phaseIII_N5_diag": dg5,
        "radial_rescale_s_star_N10": s_star, "E_two_brane_N10": E_two,
        "radially_stationary_only_note": "rescaled for the N = 10 action; Higgs first derivative vanishes by U(2)_brane symmetry",
        "ker_DK_N10": ker16, "spectrum_err_vs_4_fold": spec_err,
        "T": "diag(1,-1)/sqrt(10)", "tau": tau, "zero_mode_pole_exact_incl_bosonic": pole_exact,
        "zero_mode_pole_1_over_d2": pole_1_over_d2, "axes": axes, "all_four_axes_negative": all_neg,
    }
    print(f"  1C done ({time.time() - t0:.1f}s): seed={seed}, s*={s_star:.6f}, ker(D_K)={ker16}, pole={pole_exact:.4f} (1/d2 part {pole_1_over_d2:.1f})")

    # ---------------- 1D: General n_0 > 4 (3-axis Theorem 2.1 and 4-axis Corollary 2.2) ----------------
    # (i) Irreducible 3-axis background with n_0 = 8 > 4: h^(0) = 0.25 * (sx, sy, 0, 0) on M_2(C), k = 2.
    k_g1, N0_g1, N_g1 = 2, 2, 4
    Z2_c = np.zeros((2, 2), dtype=complex)
    h0_g1 = [0.25 * sx, 0.25 * sy, Z2_c, Z2_c]
    dg_g1 = diag_h(h0_g1, N0_g1)
    D0_g1 = build_D(None, h0_g1)
    lam_g1 = np.linalg.eigvalsh(D0_g1)
    n0_g1 = int(np.sum(np.abs(lam_g1) < 1e-10))
    _check(dg_g1["ker_Delta_mod"] == 1 and n0_g1 == 8, f"1D(i) expected irreducible n0=8, got {dg_g1['ker_Delta_mod']}/{n0_g1}")
    hk_g1 = [np.kron(I2, h) for h in h0_g1]
    T_g1 = np.diag([1.0, -1.0]).astype(complex) / np.sqrt(2.0 * N0_g1)
    dT_g1 = np.kron(T_g1, np.eye(N0_g1, dtype=complex))
    an_g1 = (4.0 * k_g1 / N0_g1) * float(np.sum(pot_V1(lam_g1 * lam_g1, N_g1, d2)))
    pole_g1 = -(k_g1 * n0_g1 * CF) / (N0_g1 * d2)
    zm_g1 = (4.0 * k_g1 / N0_g1) * n0_g1 * float(pot_V1(0.0, N_g1, d2))
    _check(abs(zm_g1 - (pole_g1 + n0_g1 / (N0_g1 ** 2))) < 1e-10, "1D(i) general-n0 pole split mismatch")
    fdc_g1 = fd_curvature(
        lambda eps: energy_from_ev(np.linalg.eigvalsh(build_D(None, hk_g1[:3] + [eps * dT_g1])), N_g1, d2), 1e-4)
    rr_g1 = scaled_err(fdc_g1["rich"], an_g1)
    _check(rr_g1 < 1e-6 and an_g1 < 0.0, f"1D(i) general-n0 3-axis FD vs analytic mismatch: {rr_g1}")

    # (ii) Genuine Gram-rank-4 4-axis background with n_0 = 12 > 4 (Corollary 2.2):
    # h^(0) = (0.30 sx (+) 0.25 sx, 0.30 sy (+) 0.25 sy, 0 (+) 0.25 sz, 0.10 I_2 (+) (0.20 sz - 0.10 I_2))
    # on M_4(C), k = 2 (N = 8). Centered Gram rank is 4 (min eigenvalue > 0.02); n_0 = 12 > 4; and
    # ||P_0(Gamma^mu x I)P_0||_F^2 = (8, 8, 12, 12) exercises strict 4 < 8 < n_0 = 12.
    k_g2, N0_g2, N_g2 = 2, 4, 8
    h0_g2 = [
        la.block_diag(0.30 * sx, 0.25 * sx).astype(complex),
        la.block_diag(0.30 * sy, 0.25 * sy).astype(complex),
        la.block_diag(Z2_c, 0.25 * sz).astype(complex),
        la.block_diag(0.10 * I2, 0.20 * sz - 0.10 * I2).astype(complex),
    ]
    dg_g2 = diag_h(h0_g2, N0_g2)
    _check(all(float(la.norm(M)) > 0.1 for M in h0_g2) and dg_g2["gram4"][3] > 1e-2,
           f"1D(ii) background does not have centered Gram rank 4: gram4={dg_g2['gram4']}")
    D0_g2 = build_D(None, h0_g2)
    lam_g2, U_g2 = la.eigh(D0_g2)
    z_g2 = np.abs(lam_g2) < 1e-10
    n0_g2 = int(np.sum(z_g2))
    gap_g2 = float(np.min(np.abs(lam_g2[~z_g2])))
    _check(n0_g2 == 12 and gap_g2 > 0.05,
           f"1D(ii) unexpected kernel {n0_g2} or gap {gap_g2}")
    hk_g2 = [np.kron(I2, h) for h in h0_g2]
    T_g2 = np.diag([1.0, -1.0]).astype(complex) / np.sqrt(2.0 * N0_g2)
    dT_g2 = np.kron(T_g2, np.eye(N0_g2, dtype=complex))
    tau_sq_sum_g2 = 2.0 * k_g2 / N0_g2  # sum_{i,j} (t_i - t_j)^2 = 2k Tr(T^2) = 2k / N0
    cor_axes = {}
    pvp_seen = []
    for mu in range(4):
        def S_cor(eps, mu=mu):
            hs_c = list(hk_g2)
            hs_c[mu] = hk_g2[mu] + eps * dT_g2
            return chiral_E(None, hs_c, N_g2, d2)

        even_err = abs(S_cor(1e-3) - S_cor(-1e-3))
        _check(even_err < 1e-12, f"1D(ii) S(eps) not even on axis {mu}: {even_err}")
        fdc_c = fd_curvature(S_cor, 1e-4)
        Vmu_g2 = np.kron(AXIALS[mu], np.eye(N0_g2 * N0_g2))
        dk_c, parts_c = dk_second(lam_g2, U_g2, Vmu_g2, N_g2, d2)
        p0_f2 = parts_c["PVP_F2"]
        pvp_seen.append(p0_f2)
        _check(4.0 - 1e-10 <= p0_f2 <= n0_g2 + 1e-10,
               f"1D(ii) Corollary 2.2 bound 4 <= ||P0(Gamma^mu x I)P0||_F^2 <= n0 violated: {p0_f2}")
        an_c = tau_sq_sum_g2 * dk_c
        pole_1_d2_c = -(k_g2 * CF / (N0_g2 * d2)) * p0_f2
        zm_c = tau_sq_sum_g2 * parts_c["zero_zero"]
        _check(abs(zm_c - (pole_1_d2_c + p0_f2 / (N0_g2 ** 2))) < 1e-10,
               f"1D(ii) axis {mu} pole formula mismatch: {zm_c}")
        rr_c = scaled_err(fdc_c["rich"], an_c)
        _check(rr_c < 1e-6 and an_c < 0.0, f"1D(ii) axis {mu} FD vs DK mismatch: {rr_c}, {an_c}")
        cor_axes[f"mu={mu}"] = {
            "P0_Gamma_mu_P0_F2": p0_f2,
            "pole_1_over_d2": pole_1_d2_c,
            "zero_zero_part": zm_c,
            "zero_nonzero_part": tau_sq_sum_g2 * parts_c["zero_nonzero"],
            "nonzero_nonzero_part": tau_sq_sum_g2 * parts_c["nonzero_nonzero"],
            "daleckii_krein_exact": an_c,
            "fd_richardson": fdc_c["rich"],
            "scaled_err": rr_c,
            "evenness_abs_diff_eps_1e-3": even_err,
        }
    _check(any(4.0 + 1e-6 < v < n0_g2 - 1e-6 for v in pvp_seen),
           f"1D(ii) did not exercise strict 4 < ||P0(Gamma^mu x I)P0||_F^2 < n0: {pvp_seen}")
    _expect("1D_general_n0_and_4axis_corollary_verified",
            rr_g1 < 1e-6 and all(v["daleckii_krein_exact"] < 0.0 and v["scaled_err"] < 1e-6 for v in cor_axes.values()),
            f"3-axis n0=8 curv={an_g1:.4f} (rel={rr_g1:.1e}); 4-axis n0=12 ||P0 Gamma P0||^2={[round(v, 2) for v in pvp_seen]}",
            True)
    sec["1D_general_n0_and_4axis_corollary"] = {
        "three_axis_irreducible_n0_8": {
            "k": k_g1, "N0": N0_g1, "N": N_g1, "ker_Delta_mod": dg_g1["ker_Delta_mod"], "n0_ker_DK": n0_g1,
            "analytic_curvature": an_g1, "pole_minus_k_n0_cF_over_N0_d2": pole_g1,
            "fd_richardson": fdc_g1["rich"], "scaled_err": rr_g1,
        },
        "four_axis_n0_12_corollary_2_2": {
            "k": k_g2, "N0": N0_g2, "N": N_g2, "n0_ker_DK": n0_g2,
            "gram4": dg_g2["gram4"], "nonzero_dirac_gap": gap_g2,
            "axes": cor_axes,
        },
    }
    print(f"  1D general-n0 (n0=8 3-axis curv={an_g1:.4f}, rel={rr_g1:.1e}) & Corollary 2.2 (4-axis n0=12, "
          f"||P0 Gamma P0||_F^2={[round(v, 1) for v in pvp_seen]}) verified")
    results["section_1_theorem_2_1_nogo_J"] = sec


# ===========================================================================
# Two-latitude ansatz h_a = r1 J^(n1) (+) r2 J^(n2), h_4 = c I_n1 (+) (-c n1/n2) I_n2.
# Diagonal blocks: exact S^2 spectra. Off-diagonal blocks: Gamma^4 anticommutes with
# the 3-axis part, so lam^2 = mu^2 + (c (1 + n1/n2))^2 with mu from a 4 n1 n2 block.
# ===========================================================================
def two_lat_setup(n1, n2):
    Js = [su2_c(n1)[:3], su2_c(n2)[:3]]
    ns = [n1, n2]
    blocks = []
    for p, q in ((0, 1), (1, 0)):
        Ip = np.eye(ns[p], dtype=complex)
        Iq = np.eye(ns[q], dtype=complex)
        Xrow = sum(np.kron(AXIALS[a], np.kron(Js[p][a], Iq)) for a in range(3))
        Xcol = sum(np.kron(AXIALS[a], np.kron(Ip, Js[q][a].T)) for a in range(3))
        blocks.append((p, q, Xrow, Xcol))
    return {"n1": n1, "n2": n2, "lam2": [s2_signed(n1) ** 2, s2_signed(n2) ** 2], "blocks": blocks, "ratio": 1.0 + n1 / n2}


def two_lat_eg(params, st, N, d2):
    r = [float(params[0]), float(params[1])]
    c = float(params[2])
    dc = c * st["ratio"]
    E = 0.0
    g = np.zeros(3)
    for p in range(2):
        lam2 = st["lam2"][p]
        x = r[p] * r[p] * lam2
        E += float(np.sum(pot_V(x, N, d2)))
        g[p] += float(np.sum(2.0 * r[p] * lam2 * pot_V1(x, N, d2)))
    for p, q, Xrow, Xcol in st["blocks"]:
        mu, U = np.linalg.eigh(r[p] * Xrow - r[q] * Xcol)
        x = mu * mu + dc * dc
        E += float(np.sum(pot_V(x, N, d2)))
        v1 = pot_V1(x, N, d2)
        gmu = 2.0 * mu * v1
        g[p] += float(np.sum(gmu * np.einsum("ij,ij->j", U.conj(), Xrow @ U).real))
        g[q] -= float(np.sum(gmu * np.einsum("ij,ij->j", U.conj(), Xcol @ U).real))
        g[2] += float(np.sum(v1)) * 2.0 * dc * st["ratio"]
    return E, g


def two_lat_hs(params, n1, n2):
    r1, r2, c = (float(v) for v in params)
    J1 = su2_c(n1)
    J2 = su2_c(n2)
    hs = [la.block_diag(r1 * J1[a], r2 * J2[a]).astype(complex) for a in range(3)]
    hs.append(np.diag(np.concatenate([np.full(n1, c), np.full(n2, -c * n1 / n2)])).astype(complex))
    return hs


def two_lat_run(n1, n2, d2, N=12, init=None):
    st = two_lat_setup(n1, n2)
    if init is not None:
        starts = [np.asarray(init, dtype=float)]
    else:
        r1 = radial_root(st["lam2"][0], N, d2)
        r2 = radial_root(st["lam2"][1], N, d2)
        starts = [np.array([r1, r2, 0.15]), np.array([r1, r2, 0.4])]
    # Bounds keep every line-search trial at alpha*x < 100 << U_MAX (r <= 1 gives lam^2 r^2 <= 81 on
    # S^2_9; |mu|^2 + (c (1 + n1/n2))^2 stays well below 100); converged optima must be interior.
    bnds = [(1e-3, 1.0), (1e-3, 1.0), (0.0, 2.0)]
    opts = {"maxiter": 1000, "ftol": 1e-14, "gtol": 1e-9}
    best = None
    for s0 in starts:
        res = spo.minimize(two_lat_eg, s0, args=(st, N, d2), method="L-BFGS-B", jac=True, bounds=bnds, options=opts)
        if best is None or res.fun < best.fun:
            best = res
    nit = int(best.nit)
    restarts = 0
    while not bool(best.success) and restarts < 2:
        best = spo.minimize(two_lat_eg, best.x, args=(st, N, d2), method="L-BFGS-B", jac=True, bounds=bnds, options=opts)
        nit += int(best.nit)
        restarts += 1
    E_ans, g_ans = two_lat_eg(best.x, st, N, d2)
    hs = two_lat_hs(best.x, n1, n2)
    E_full, _, gh = chiral_eg(None, hs, N, d2)
    e_err = abs(E_full - E_ans) / max(1.0, abs(E_full))
    _check(e_err < 1e-10, f"two-latitude block energy vs full operator mismatch {e_err} ({n1},{n2})")
    gvec = np.concatenate([pack_grad(G) for G in gh])
    gfull = float(np.max(np.abs(gvec)))
    dg = diag_h(hs, N)
    opt = {"success": bool(best.success), "status": int(best.status), "message": str(best.message), "nit_total": nit,
           "maxiter": opts["maxiter"], "restarts": restarts, "ftol": opts["ftol"], "gtol": opts["gtol"],
           "ansatz_grad_inf_norm": float(np.max(np.abs(g_ans))), "grad_inf_norm": gfull,
           "grad_frob_norm": frob_grad_norm(gvec, N), "accept_grad_tol": ACCEPT_GRAD_TOL,
           "converged": bool(best.success) and gfull < ACCEPT_GRAD_TOL}
    row = {
        "n1": n1, "n2": n2, "d2": d2, "r1": float(best.x[0]), "r2": float(best.x[1]), "c_sep": float(best.x[2]),
        "fourth_axis_gap_c_times_1_plus_n1_over_n2": float(best.x[2]) * st["ratio"],
        "E": float(E_ans), "E_block_vs_full_scaled_err": e_err, "optimizer": opt, "classification": classify(dg),
    }
    row.update(dg)
    _expect(f"2B_two_latitude_{n1}_{n2}_d2_{d2}_ker_2_8", dg["ker_Delta_mod"] == 2 and dg["ker_DK"] == 8,
            f"ker = {dg['ker_Delta_mod']}/{dg['ker_DK']}", True)
    _expect(f"2B_two_latitude_{n1}_{n2}_d2_{d2}_converged_full_space_stationary", opt["converged"],
            f"success = {opt['success']}, full grad inf = {gfull:.2e}", True)
    interior = all(lo + 1e-6 < float(v) < hi - 1e-6 for v, (lo, hi) in zip(best.x, bnds))
    row["optimizer"]["bounds"] = [list(b) for b in bnds]
    row["optimizer"]["optimum_strictly_interior"] = interior
    _expect(f"2B_two_latitude_{n1}_{n2}_d2_{d2}_optimum_interior_to_bounds", interior,
            f"(r1, r2, c) = ({best.x[0]:.6f}, {best.x[1]:.6f}, {best.x[2]:.6f})", True)
    return row, best.x.copy(), hs


# ===========================================================================
# SECTION 2: Proposition 2.3 (N = 12)
# ===========================================================================
def section_2(results):
    print("=== Section 2: Proposition 2.3 -- N = 12 Kramers crystal vs two-latitude foliation ===")
    N = 12
    d2a = D2_BASE
    d2b = 5e-4
    sec = {}
    lam2_12 = s2_signed(12) ** 2
    ref = {}
    for d2 in (d2a, d2b):
        r12 = radial_root(lam2_12, N, d2)
        ref[f"d2={d2}"] = {"r_star": r12, "E_S2_12": float(np.sum(pot_V(r12 * r12 * lam2_12, N, d2)))}
    sec["reference_single_S2_12"] = ref

    # two-latitude gradient FD check (once)
    st = two_lat_setup(5, 7)
    p0 = np.array([0.3, 0.25, 0.2])
    _, ga = two_lat_eg(p0, st, N, d2a)
    gerr = 0.0
    for i in range(3):
        pp = p0.copy()
        pp[i] += 1e-6
        pm = p0.copy()
        pm[i] -= 1e-6
        gn = (two_lat_eg(pp, st, N, d2a)[0] - two_lat_eg(pm, st, N, d2a)[0]) / 2e-6
        gerr = max(gerr, abs(ga[i] - gn) / max(1.0, abs(gn)))
    _check(gerr < 1e-7, f"two-latitude gradient FD mismatch {gerr}")
    sec["two_latitude_gradient_fd_scaled_err"] = gerr

    # ---------------- 2A ----------------
    t0 = time.time()
    rows = []
    kramers = []
    MAXIT, FTOL, GTOL, POLISH = 400, 1e-14, 1e-7, 150
    for seed in (212, 213, 214, 215):
        ts = time.time()
        x0 = np.random.default_rng(seed).standard_normal(4 * 144) * 0.25
        xopt, rec = lbfgs(eg_x4, x0, (N, d2a), MAXIT, FTOL, GTOL, polish_maxiter=POLISH)
        hs = unpack_herm4(xopt, N)
        dg = diag_h(hs, N)
        label = classify(dg)
        kr_chk = kramers_K2_minus1_principal_axes(hs, N)
        row = {"seed": seed, "start": "default_rng(seed).standard_normal(576) * 0.25", "optimizer": rec,
               "E": rec["E"], "classification": label, "kramers_K2_minus1_principal_axes": kr_chk}
        row.update(dg)
        rows.append(row)
        if label == "irreducible_4axis_kramers_crystal" and rec["converged"]:
            kramers.append((rec["E"], f"seed_{seed}", xopt.copy(), rec, row))
        print(f"  2A seed {seed}: E={rec['E']:.6f}, nit={rec['nit_total']}, |g|inf={rec['grad_inf_norm']:.1e}, "
              f"success={rec['success']}, ker={dg['ker_Delta_mod']}/{dg['ker_DK']}, "
              f"h4_split={dg['max_h4_pair_split_principal_axis']:.2e}, "
              f"gram4={[round(v, 4) for v in dg['gram4']]} -> {label} ({time.time() - ts:.1f}s)")
    fallback = None
    if not kramers:
        print("  2A: no converged seed in 212..215 reached ker = 1/4; running seeded start from S^2_12 + noise")
        r12 = ref[f"d2={d2a}"]["r_star"]
        J12 = su2_c(12)
        x0 = pack_herm4([r12 * J12[a] for a in range(3)] + [J12[3]]) + 0.05 * np.random.default_rng(2120).standard_normal(576)
        xopt, rec = lbfgs(eg_x4, x0, (N, d2a), MAXIT, FTOL, GTOL, polish_maxiter=POLISH)
        hs = unpack_herm4(xopt, N)
        dg = diag_h(hs, N)
        label = classify(dg)
        kr_chk = kramers_K2_minus1_principal_axes(hs, N)
        fallback = {"start": "S^2_12 at r_* plus 0.05 * default_rng(2120) noise", "optimizer": rec, "E": rec["E"],
                    "classification": label, "kramers_K2_minus1_principal_axes": kr_chk}
        fallback.update(dg)
        if label == "irreducible_4axis_kramers_crystal" and rec["converged"]:
            kramers.append((rec["E"], "seeded_S2_12", xopt.copy(), rec, fallback))
    # Unconditional per-seed Kramers certificate (S1-P1-2): seed 212 must converge to the odd-block
    # separated_two_sheet branch (S^2_5 (+) S^2_7) and violate h4 Kramers pairing & K^2=-1 conjugation,
    # while each of seeds 213, 214, 215 must individually converge to irreducible_4axis_kramers_crystal
    # and jointly pass h4 doublet splitting < 1e-5, K^2=-1 conjugation residual < 1e-4, and ||W Wbar + I||_F < 1e-12.
    rows_by_seed = {r_["seed"]: r_ for r_ in rows}
    r212 = rows_by_seed[212]
    _expect("2A_seed_212_converged_odd_two_sheet_breaks_h4_kramers_doublets",
            r212["optimizer"]["converged"]
            and r212["classification"] == "separated_two_sheet"
            and r212["max_h4_pair_split_principal_axis"] > 0.1
            and r212["kramers_K2_minus1_principal_axes"]["sigma_min_rel"] > 1e-2
            and r212["kramers_K2_minus1_principal_axes"]["max_conjugation_residual"] > 0.1,
            f"seed 212 class={r212['classification']}, conv={r212['optimizer']['converged']}, "
            f"h4_split={r212['max_h4_pair_split_principal_axis']:.4f}, "
            f"sigma_min_rel={r212['kramers_K2_minus1_principal_axes']['sigma_min_rel']:.4f}", True)
    for s_kr in (213, 214, 215):
        rs = rows_by_seed[s_kr]
        kr_s = rs["kramers_K2_minus1_principal_axes"]
        _expect(f"2A_seed_{s_kr}_converged_kramers_certificate",
                rs["optimizer"]["converged"]
                and rs["classification"] == "irreducible_4axis_kramers_crystal"
                and rs["max_h4_pair_split_principal_axis"] < 1e-5
                and kr_s["max_conjugation_residual"] < 1e-4
                and kr_s["K2_plus_I_frobenius_residual"] < 1e-12,
                f"seed {s_kr} class={rs['classification']}, conv={rs['optimizer']['converged']}, "
                f"h4_split={rs['max_h4_pair_split_principal_axis']:.2e}, "
                f"conj_res={kr_s['max_conjugation_residual']:.2e}, "
                f"K2+I_res={kr_s['K2_plus_I_frobenius_residual']:.2e}", True)
    _check(len(kramers) == 3 and fallback is None,
           f"expected seeds 213..215 to supply 3 converged Kramers crystals without fallback, got {len(kramers)}")
    sec["2A_unconstrained_seeds_d2_0.005"] = {
        "seeds": rows, "fallback_seeded_start": fallback,
        "acceptance_rule": ("convergence guarantees apply to ACCEPTED final solutions only: a solution is used downstream "
                            "only if L-BFGS-B success and recomputed grad_inf_norm < 2.5e-6; exploratory seeds that hit "
                            "maxiter are recorded with converged = false and never accepted"),
    }
    print(f"  2A done ({time.time() - t0:.1f}s)")

    # ---------------- 2B ----------------
    t0 = time.time()
    parts = [(6, 6), (5, 7), (4, 8), (3, 9)]
    lat_a = {}
    params_a = {}
    hs66 = None
    for n1, n2 in parts:
        row, p, hs = two_lat_run(n1, n2, d2a)
        lat_a[f"S2_{n1}+S2_{n2}"] = row
        params_a[(n1, n2)] = p
        if (n1, n2) == (6, 6):
            hs66 = hs
        print(f"  2B d2=0.005 S^2_{n1}+S^2_{n2}: E={row['E']:.6f}, r1={row['r1']:.5f}, r2={row['r2']:.5f}, c={row['c_sep']:.5f}, "
              f"ker={row['ker_Delta_mod']}/{row['ker_DK']}")
    best_k_a = min(kramers, key=lambda t: t[0]) if kramers else None
    _expect("2B_converged_kramers_crystal_available_d2_0.005", best_k_a is not None,
            "source: " + (best_k_a[1] if best_k_a else "none"), True)
    if best_k_a is not None:
        h4_sp_a = best_k_a[4]["max_h4_pair_split_principal_axis"]
        kr_res_a = best_k_a[4]["kramers_K2_minus1_principal_axes"]["max_conjugation_residual"]
        kr_inv_a = best_k_a[4]["kramers_K2_minus1_principal_axes"]["K2_plus_I_frobenius_residual"]
        _expect("2B_kramers_d2_0.005_ker_1_4_converged_h4_kramers_doublets",
                best_k_a[1] in ("seed_213", "seed_214", "seed_215")
                and best_k_a[4]["classification"] == "irreducible_4axis_kramers_crystal" and best_k_a[3]["converged"]
                and best_k_a[3]["grad_inf_norm"] < ACCEPT_GRAD_TOL and h4_sp_a < 1e-5
                and kr_res_a < 1e-4 and kr_inv_a < 1e-12,
                f"src={best_k_a[1]}, grad_inf={best_k_a[3]['grad_inf_norm']:.2e}, h4_pair_split={h4_sp_a:.2e}, "
                f"K^2=-1 res={kr_res_a:.2e}, K2+I={kr_inv_a:.2e}", True)
    best_lat_a = min(lat_a.values(), key=lambda v: v["E"])
    _expect("2B_S2_6+S2_6_lowest_two_latitude_partition_d2_0.005", (best_lat_a["n1"], best_lat_a["n2"]) == (6, 6),
            ", ".join(f"{k}: {v['E']:.6f}" for k, v in lat_a.items()), True)
    sec["2B_two_latitude_d2_0.005"] = {
        "partitions": lat_a, "best_partition": f"S2_{best_lat_a['n1']}+S2_{best_lat_a['n2']}",
        "E_best_kramers": best_k_a[0] if best_k_a else None, "best_kramers_source": best_k_a[1] if best_k_a else None,
    }
    print(f"  2B done ({time.time() - t0:.1f}s)")

    # ---------------- 2C ----------------
    t0 = time.time()
    lat_b = {}
    hs66b = None
    for n1, n2 in parts:
        row, _, hsb = two_lat_run(n1, n2, d2b, init=params_a[(n1, n2)])
        lat_b[f"S2_{n1}+S2_{n2}"] = row
        if (n1, n2) == (6, 6):
            hs66b = hsb
        print(f"  2C d2=5e-4 S^2_{n1}+S^2_{n2}: E={row['E']:.6f}, c={row['c_sep']:.5f}")
    comp = {
        "two_latitude_d2_5e-4": lat_b,
        "scope_note": ("observed branch-ordering reversal among the tested N = 12 branches (converged ker 1/4 Kramers "
                       "crystal from the seeds above vs the ker 2/8 two-latitude S^2_n1 (+) S^2_n2 family); "
                       "not an exhaustive global phase-boundary proof"),
    }
    if best_k_a is not None:
        xkb, reckb = lbfgs(eg_x4, best_k_a[2], (N, d2b), MAXIT, FTOL, GTOL, polish_maxiter=POLISH)
        hkb = unpack_herm4(xkb, N)
        dg = diag_h(hkb, N)
        kr_chkb = kramers_K2_minus1_principal_axes(hkb, N)
        kb = {"E": reckb["E"], "optimizer": reckb, "classification": classify(dg),
              "kramers_K2_minus1_principal_axes": kr_chkb}
        kb.update(dg)
        h4_sp_b = kb["max_h4_pair_split_principal_axis"]
        kr_res_b = kr_chkb["max_conjugation_residual"]
        kr_inv_b = kr_chkb["K2_plus_I_frobenius_residual"]
        _expect("2C_kramers_d2_5e-4_ker_1_4_converged_h4_kramers_doublets",
                kb["classification"] == "irreducible_4axis_kramers_crystal" and reckb["converged"]
                and reckb["grad_inf_norm"] < ACCEPT_GRAD_TOL and h4_sp_b < 1e-5
                and kr_res_b < 1e-4 and kr_inv_b < 1e-12,
                f"{kb['classification']}, grad_inf = {reckb['grad_inf_norm']:.2e}, h4_pair_split = {h4_sp_b:.2e}, "
                f"K^2=-1 res = {kr_res_b:.2e}, K2+I = {kr_inv_b:.2e}", True)
        E66a = lat_a["S2_6+S2_6"]["E"]
        E66b = lat_b["S2_6+S2_6"]["E"]
        best_lat_b = min(lat_b.values(), key=lambda v: v["E"])
        _expect("2C_S2_6+S2_6_lowest_two_latitude_partition_d2_5e-4", (best_lat_b["n1"], best_lat_b["n2"]) == (6, 6),
                ", ".join(f"{k}: {v['E']:.6f}" for k, v in lat_b.items()), True)
        E_lat_min_a = best_lat_a["E"]
        E_lat_min_b = best_lat_b["E"]
        dEa = best_k_a[0] - E66a
        dEb = kb["E"] - E66b
        naive = CF * np.log(d2a / d2b)
        sep_pref_a = dEa > 0.0
        kr_pref_b = dEb < 0.0
        comp.update({
            "kramers_d2_5e-4": kb, "E_kramers_d2_0.005": best_k_a[0], "E_S2_6+S2_6_d2_0.005": E66a,
            "E_kramers_d2_5e-4": kb["E"], "E_S2_6+S2_6_d2_5e-4": E66b,
            "Delta_E_kramers_minus_S6S6_d2_0.005": dEa, "Delta_E_kramers_minus_S6S6_d2_5e-4": dEb,
            "shift_of_Delta_E": dEb - dEa,
            "naive_zero_mode_penalty_shift_minus_cF_ln10": -naive,
            "two_latitude_lower_among_tested_at_d2_0.005": sep_pref_a, "kramers_lower_among_tested_at_d2_5e-4": kr_pref_b,
            "observed_branch_ordering_reversal": bool(sep_pref_a and kr_pref_b),
            "best_two_latitude_d2_5e-4": E_lat_min_b,
            "Delta_E_kramers_minus_min_over_4_partitions_d2_0.005": best_k_a[0] - E_lat_min_a,
            "Delta_E_kramers_minus_min_over_4_partitions_d2_5e-4": kb["E"] - E_lat_min_b,
            "reversal_vs_min_over_4_partitions": bool(best_k_a[0] - E_lat_min_a > 0.0 and kb["E"] - E_lat_min_b < 0.0),
        })
        _expect("2C_observed_branch_ordering_reversal",
                sep_pref_a and kr_pref_b and (best_k_a[0] - E_lat_min_a > 0.0) and (kb["E"] - E_lat_min_b < 0.0),
                f"dE(0.005)={dEa:+.6f}, dE(5e-4)={dEb:+.6f}", True)
        _expect("2C_branch_reversal_regression",
                abs(dEa - 0.042299) < 5e-5 and abs(dEb - (-0.345639)) < 5e-5,
                f"dE(0.005)={dEa:+.6f} vs +0.042299, dE(5e-4)={dEb:+.6f} vs -0.345639", True)
        print(f"  2C Kramers vs S^2_6+S^2_6: dE(0.005)={dEa:+.6f}, dE(5e-4)={dEb:+.6f}, shift={dEb - dEa:+.5f} "
              f"(naive -cF ln10 = {-naive:+.5f}) [{time.time() - t0:.1f}s]")
    else:
        comp["note"] = "no converged ker = 1/4 Kramers crystal at d2 = 0.005; comparison not performed"
    sec["2C_branch_ordering_d2_5e-4"] = comp

    # ---------------- 2D ----------------
    t0 = time.time()
    j = 2.5
    m = np.arange(j, -j - 1, -1)
    Y = np.diag(m * m - j * (j + 1) / 3.0).astype(complex)
    Y /= la.norm(Y)
    Z6 = np.zeros((6, 6), dtype=complex)
    dirs = {
        "sheet1_only": la.block_diag(Y, Z6),
        "symmetric": la.block_diag(Y, Y) / np.sqrt(2.0),
        "antisymmetric": la.block_diag(Y, -Y) / np.sqrt(2.0),
    }
    l2_all = {}
    for d2v, hsv in ((d2a, hs66), (d2b, hs66b)):
        l2 = {}
        for name, dY in dirs.items():
            _check(abs(np.trace(dY).real) < 1e-13 and abs(la.norm(dY) - 1.0) < 1e-13, "l=2 direction not traceless/unit")

            def dirder(t, dY=dY, hsv=hsv, d2v=d2v):
                hs = list(hsv)
                hs[3] = hsv[3] + t * dY
                _, _, gh = chiral_eg(None, hs, N, d2v)
                return float(np.trace(gh[3] @ dY).real)

            first = dirder(0.0)
            cg, cg_raw = fd_curv_grad(dirder, 1e-4)

            def Ef(t, dY=dY, hsv=hsv, d2v=d2v):
                hs = list(hsv)
                hs[3] = hsv[3] + t * dY
                return chiral_E(None, hs, N, d2v)

            fe = fd_curvature(Ef, 1e-3)
            _check(abs(first) < 1e-8, f"2D {name} d2={d2v}: first derivative {first}")
            _check(abs(cg - fe["rich"]) < 1e-5 * max(1.0, abs(cg)),
                   f"2D {name} d2={d2v}: gradient-FD {cg} vs energy-FD {fe['rich']}")
            _check(cg > 1.0 and fe["rich"] > 1.0,
                   f"2D {name} d2={d2v}: intra-sheet l=2 curvature failed positivity ({cg}, {fe['rich']})")
            l2[name] = {"first_derivative": first, "curvature_gradient_fd": cg, "curvature_gradient_fd_raw": cg_raw,
                        "curvature_energy_fd": fe["rich"], "negative": bool(cg < -1e-6)}
            print(f"  2D d2={d2v:g} S^2_6+S^2_6 l=2 {name}: d1={first:.1e}, d2S={cg:.6f}")
        any_neg = any(v["negative"] for v in l2.values())
        _expect(f"2D_intra_sheet_l2_all_positive_d2_{d2v}", not any_neg,
                ", ".join(f"{k}:{v['curvature_gradient_fd']:.6f}" for k, v in l2.items()), True)
        l2_all[f"d2={d2v}"] = {
            "d2": d2v, "directions": l2, "intra_sheet_l2_instability": any_neg,
            "verdict": "saddle (negative intra-sheet l=2 curvature)" if any_neg else "locally stable along intra-sheet l=2",
        }
    sec["2D_S2_6_plus_S2_6_local_l2_stability"] = {
        "Y20_definition": "diag(m^2 - j(j+1)/3), j = 5/2, Frobenius-normalized, along the 4th axis",
        "by_d2": l2_all,
    }
    print(f"  2D done ({time.time() - t0:.1f}s)")
    results["section_2_proposition_2_3_N12_branch_ordering"] = sec


# ===========================================================================
# Normalized steered modular submanifold: rho_0 = I/N, rho'_mu = exp(-H'_mu)/Z_mu,
# a_mu = H'_mu + (ln Z_mu - ln N) I, S_rel = ln N - ln Z_mu - Tr(rho'_mu H'_mu).
# ===========================================================================
def steer_map(Hs, N):
    as_, rhos, gsr = [], [], []
    srel = 0.0
    lnN = float(np.log(N))
    IN = np.eye(N, dtype=complex)
    for H in Hs:
        e, V = np.linalg.eigh(H)
        m = float(e[0])
        w = np.exp(-(e - m))
        Zs = float(np.sum(w))
        p = w / Zs
        lnZ = -m + float(np.log(Zs))
        emean = float(np.sum(p * e))
        as_.append(H + (lnZ - lnN) * IN)
        rhos.append((V * p) @ V.conj().T)
        gsr.append((V * (p * (e - emean))) @ V.conj().T)
        srel += lnN - lnZ - emean
    return as_, rhos, gsr, srel


def umegaki_eg(x, N, d2, lam_ent, cf=CF):
    n4 = 4 * N * N
    Hs = unpack_herm4(x[:n4], N)
    hs = unpack_herm4(x[n4:], N)
    as_, rhos, gsr, srel = steer_map(Hs, N)
    E, ga, gh = chiral_eg(as_, hs, N, d2, cf)
    gH = [ga[mu] - np.trace(ga[mu]).real * rhos[mu] + lam_ent * gsr[mu] for mu in range(4)]
    return E + lam_ent * srel, np.concatenate([pack_grad(G) for G in gH] + [pack_grad(G) for G in gh])


def umegaki_state(x, N, d2, lam_ent, E_S2):
    n4 = 4 * N * N
    Hs = unpack_herm4(x[:n4], N)
    hs = unpack_herm4(x[n4:], N)
    as_, _, _, srel = steer_map(Hs, N)
    E_pure = chiral_E(as_, hs, N, d2)
    IN = np.eye(N)
    Hp_F = float(np.sqrt(sum(la.norm(H - (np.trace(H).real / N) * IN) ** 2 for H in Hs)))
    a_F = float(np.sqrt(sum(la.norm(a) ** 2 for a in as_)))
    absev = np.sort(np.abs(np.linalg.eigvalsh(build_D(as_, hs))))
    ker_D = int(np.sum(absev < 1e-4))
    flat = float((absev[-1] - absev[0]) / max(float(absev[-1]), 1e-12))
    dg = diag_h(hs, N)
    E_tot = E_pure + lam_ent * srel
    kd, kdk = dg["ker_Delta_mod"], dg["ker_DK"]
    if Hp_F < 1e-3 and abs(E_tot - E_S2) < 1e-4:
        regime = "S2_4_fixed_point"
    elif Hp_F < 0.05 and srel < 5e-4 and 0.0 <= E_S2 - E_tot < 0.05:
        # weakly deformed neighbourhood of S^2_4 (small H', small entropy cost, small energy gap);
        # NOT a claim of exact rank-3 convergence: the 4th Gram eigenvalue decays slowly
        regime = "near_S2_4_weakly_deformed"
    elif flat < 1e-3:
        regime = "flat_spectrum_collapse"
    elif kd == 2 and kdk == 8:
        regime = "reducible_two_sheet_ker_2_8"
    elif kd == 1 and kdk == 4 and dg["gram4"][3] > 1e-2 * dg["gram4"][0]:
        regime = "irreducible_4axis_crystal_ker_1_4"
    elif kd == 1 and kdk == 4:
        regime = "irreducible_reduced_axis_ker_1_4"
    else:
        regime = f"other_connectivity_ker_{kd}_{kdk}"
    h_F = float(np.sqrt(sum(dg["gram4"])))
    out = {"lambda_ent": lam_ent, "E_tot": E_tot, "E_pure": E_pure, "S_rel_tot": srel, "H_prime_F_norm": Hp_F,
           "a_F_norm": a_F, "ker_D": ker_D, "abs_ev_rel_spread": flat, "ker_Delta_mod": kd,
           "ker_DK_of_h": kdk, "laplacian_gap_of_h": dg["laplacian_gap_min_nonzero_Delta_mod"],
           "Gram4_K": dg["gram4"], "gram4_ratio_4_to_1": dg["gram4_ratio_lam4_over_lam1"],
           "fourth_axis_rms_fraction": dg["fourth_axis_rms_fraction"],
           "h_traceless_F_norm": h_F,
           "h_su2_commutator_residual": dg["su2_commutator_residual_principal_axes"],
           "h_su2_kappa": dg["su2_commutator_kappa"], "R2_spread": dg["R2_spread"],
           "E_tot_minus_E_S2_4": E_tot - E_S2, "regime": regime}
    return out


# ===========================================================================
# SECTION 3: Theorem 3.1 & Proposition 3.2 (N = 4)
# ===========================================================================
def section_3(results):
    print("=== Section 3: Theorem 3.1 & Proposition 3.2 -- zero-mode cancellation and Umegaki stabilization ===")
    N = 4
    sec = {}
    J4 = su2_c(4)
    Z4 = np.zeros((4, 4), dtype=complex)
    U4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
    lam2 = s2_signed(4) ** 2

    # ---------------- 3A ----------------
    t0 = time.time()
    dirs = [("scalar_I_over_2", 0.5 * np.eye(4, dtype=complex)), ("traceless_U_over_2", 0.5 * U4),
            ("traceless_J1_normalized", J4[0] / la.norm(J4[0])), ("traceless_J3_normalized", J4[2] / la.norm(J4[2]))]
    for name, a1 in dirs:
        _check(abs(la.norm(a1) - 1.0) < 1e-14, f"{name} not Frobenius-normalized")
    table = {}
    for d2 in (5e-2, 5e-3, 5e-4, 5e-5, 5e-6):
        r = radial_root(lam2, N, d2)
        D0 = build_D(None, [r * J4[0], r * J4[1], r * J4[2], Z4])
        lam, U = la.eigh(D0)
        _check(int(np.sum(np.abs(lam) < 1e-8)) == 4, "S^2_4 kernel != 4")
        row = {"r_star": r}
        for name, a1 in dirs:
            V = np.kron(GAMMAS[0], A_op(a1))
            dk, parts = dk_second(lam, U, V, N, d2)
            fd, fd_raw = fd_curv_grad(lambda t, V=V, D0=D0, d2=d2: phi_dir(D0 + t * V, V, N, d2), 1e-2 * np.sqrt(d2))
            rr = scaled_err(fd, dk)
            _check(rr < 1e-6, f"3A {name} d2={d2}: DK {dk} vs FD {fd} ({rr})")
            ent = {"daleckii_krein": dk, "fd_richardson": fd, "fd_raw": fd_raw, "scaled_err": rr,
                   "PVP_ker_F": float(np.sqrt(parts["PVP_F2"])), "zero_zero": parts["zero_zero"],
                   "zero_nonzero": parts["zero_nonzero"], "nonzero_nonzero": parts["nonzero_nonzero"]}
            if name.startswith("scalar"):
                kk_exact = 2.0 / N - 2.0 * CF / d2
                _check(abs(parts["PVP_F2"] - 4.0) < 1e-10 and scaled_err(parts["zero_zero"], kk_exact) < 1e-10,
                       f"scalar pole mismatch at d2={d2}")
                ent["pole_minus_2cF_over_d2"] = -2.0 * CF / d2
                ent["curvature_times_d2"] = dk * d2
            else:
                _check(np.sqrt(parts["PVP_F2"]) < 1e-12, f"{name}: P_ker V P_ker != 0 ({parts['PVP_F2']})")
            row[name] = ent
        table[f"d2={d2}"] = row
        print(f"  3A d2={d2:.0e}: scalar={row['scalar_I_over_2']['daleckii_krein']:.4f}, U/2={row['traceless_U_over_2']['daleckii_krein']:.6f}, "
              f"J1={row['traceless_J1_normalized']['daleckii_krein']:.6f}, J3={row['traceless_J3_normalized']['daleckii_krein']:.6f}")
    r0 = radial_root(lam2, N, 0.0)
    D00 = build_D(None, [r0 * J4[0], r0 * J4[1], r0 * J4[2], Z4])
    lam0, U0 = la.eigh(D00)
    limit = {"r_star_d2_0": r0}
    for name, a1 in dirs[1:]:
        lim, _ = dk_second(lam0, U0, np.kron(GAMMAS[0], A_op(a1)), N, 0.0)
        last = table["d2=5e-06"][name]["daleckii_krein"]
        conv = scaled_err(last, lim)
        _check(conv < 1e-3, f"3A {name}: d2 -> 0 limit {lim} vs d2 = 5e-6 value {last}")
        limit[name] = {"limit_d2_0": lim, "abs_err_d2_5e-6_vs_limit": abs(last - lim),
                       "scaled_err_d2_5e-6_vs_limit": conv,
                       "sequence": [table[k][name]["daleckii_krein"] for k in table]}
    cand = {nm: limit[nm]["limit_d2_0"] for nm, _ in dirs[1:]}
    # Also verify Theorem 3.1 on axis mu = 4 (GAMMAS[3], transverse to S^2_4) at d2 = 0.005:
    r_mu4 = radial_root(lam2, N, D2_BASE)
    D0_mu4 = build_D(None, [r_mu4 * J4[0], r_mu4 * J4[1], r_mu4 * J4[2], Z4])
    lam_mu4, U_mu4 = la.eigh(D0_mu4)
    axis4_chk = {}
    for name, a4 in dirs:
        V4 = np.kron(GAMMAS[3], A_op(a4))
        dk4_a, parts4_a = dk_second(lam_mu4, U_mu4, V4, N, D2_BASE)
        fd4_a, _ = fd_curv_grad(lambda t, V4=V4, D0_mu4=D0_mu4: phi_dir(D0_mu4 + t * V4, V4, N, D2_BASE),
                                1e-2 * np.sqrt(D2_BASE))
        rr4_a = scaled_err(fd4_a, dk4_a)
        _check(rr4_a < 1e-6, f"3A axis 4 {name}: DK {dk4_a} vs FD {fd4_a} ({rr4_a})")
        if name.startswith("scalar"):
            _check(abs(parts4_a["PVP_F2"] - 4.0) < 1e-10, f"3A axis 4 scalar PVP_F2={parts4_a['PVP_F2']}")
        else:
            _check(parts4_a["PVP_F2"] < 1e-24, f"3A axis 4 traceless {name} PVP_F2={parts4_a['PVP_F2']}")
        axis4_chk[name] = {"daleckii_krein": dk4_a, "fd_richardson": fd4_a, "scaled_err": rr4_a,
                           "PVP_ker_F": float(np.sqrt(parts4_a["PVP_F2"]))}
    sec["3A_zero_mode_cancellation_S2_4"] = {
        "table": table, "d2_zero_limit": limit, "axis_4_crosscheck_d2_0.005": axis4_chk,
        "note": "finite d2 -> 0 limits are direction dependent (a_1 breaks the SO(3) symmetry of S^2_4); all are recorded, plus axis mu=4 cross-check",
    }
    print(f"  3A done ({time.time() - t0:.1f}s): limits " + ", ".join(f"{k}={v:.6f}" for k, v in cand.items()))

    # ---------------- 3B ----------------
    t0 = time.time()
    d2 = D2_BASE
    r4 = radial_root(lam2, N, d2)
    hS2 = [r4 * J4[0], r4 * J4[1], r4 * J4[2], Z4]
    E_S2 = float(np.sum(pot_V(r4 * r4 * lam2, N, d2)))
    _expect("3B_E_S2_4_matches_paper22_8.345179", abs(E_S2 - 8.345179) < 2e-6, f"E(S^2_4) = {E_S2:.7f}", True)
    xs = float(spo.brentq(lambda x: float(pot_V1(x, N, d2)), 1e-9, 10.0, xtol=1e-15))
    E_flat = 4.0 * N * N * float(pot_V(xs, N, d2))
    c_st = float(spo.brentq(lambda c: 8.0 * (c * c + np.log(np.cosh(c)) ** 2) - xs, 1e-9, 5.0, xtol=1e-15))
    b_st = float(np.log(np.cosh(c_st)))
    srel_formula = 2.0 * (c_st * np.tanh(c_st) - b_st)
    Hflat = [c_st * U4, -c_st * U4, Z4, Z4]
    hflat = [c_st * U4, c_st * U4, Z4, Z4]
    as_f, _, _, srel_f = steer_map(Hflat, N)
    E_pf = chiral_E(as_f, hflat, N, d2)
    _check(abs(E_pf - E_flat) < 1e-10 and abs(srel_f - srel_formula) < 1e-12
           and float(la.norm(as_f[0] - (c_st * U4 + b_st * np.eye(4)))) < 1e-13,
           f"two-axis steered flat collapse check failed: E {E_pf} vs {E_flat}, S_rel {srel_f} vs {srel_formula}")
    # Fixed-configuration crossing ONLY: E_flat + lambda S_flat = E(S^2_4) at the frozen two-axis
    # flat collapse (c = c_*). Along the flat family dE_tot/dc|_{c_*} = lambda S'(c_*) > 0 with
    # S(c) = 2 (c tanh c - ln cosh c), S'(c) = 2 c sech^2 c, so the family itself relaxes below this
    # value; the crossing is a lower bound on any global stabilization threshold, not a global threshold.
    lam_cross = (E_S2 - E_flat) / srel_formula
    dS_dc = 2.0 * c_st / np.cosh(c_st) ** 2
    _expect("3B_lambda_ent_flat_vs_S2_crossing_regression_44.799015", abs(lam_cross - 44.799015) < 1e-5,
            f"lambda_ent_flat_vs_S2_crossing = {lam_cross:.6f}", True)
    print(f"  3B E(S^2_4)={E_S2:.6f}, E_flat={E_flat:.6f}, c*={c_st:.6f}, S_rel_tot={srel_formula:.6f}, "
          f"flat-vs-S^2_4 crossing lambda={lam_cross:.6f} (fixed configuration only)")

    # S_rel invariance / positivity / normalization
    rng = np.random.default_rng(777)
    M = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    Hr = 0.5 * (M + M.conj().T)
    a1, _, _, s1 = steer_map([Hr], N)
    a2, _, _, s2 = steer_map([Hr + 0.73 * np.eye(4)], N)
    az, _, _, sz0 = steer_map([0.37 * np.eye(4, dtype=complex)], N)
    trn = float(np.trace(la.expm(-(np.log(N) * np.eye(4) + a1[0]))).real)
    _check(abs(s1 - s2) < 1e-13 and float(la.norm(a1[0] - a2[0])) < 1e-12 and s1 > 0.0
           and abs(sz0) < 1e-14 and float(la.norm(az[0])) < 1e-14 and abs(trn - 1.0) < 1e-12,
           "S_rel shift-invariance / positivity / normalization failed")
    # full 8-matrix gradient FD check (all 128 coordinates)
    xr = np.random.default_rng(31415).standard_normal(8 * N * N) * 0.2
    _, gan = umegaki_eg(xr, N, d2, 50.0)
    gfd = np.zeros_like(xr)
    for i in range(xr.size):
        xp = xr.copy()
        xp[i] += 1e-6
        xm = xr.copy()
        xm[i] -= 1e-6
        gfd[i] = (umegaki_eg(xp, N, d2, 50.0)[0] - umegaki_eg(xm, N, d2, 50.0)[0]) / 2e-6
    g_err = float(np.max(np.abs(gan - gfd)) / max(1.0, float(np.max(np.abs(gfd)))))
    _check(g_err < 1e-7, f"Umegaki 8-matrix gradient FD mismatch {g_err}")
    print(f"  3B analytic 8-matrix gradient vs FD (128 coords): rel err {g_err:.2e}")

    # local threshold at S^2_4 (H' = 0)
    n4 = 4 * N * N
    x_S2 = np.concatenate([np.zeros(n4), pack_herm4(hS2)])
    _, g_S2 = umegaki_eg(x_S2, N, d2, 0.0)
    g_S2_inf = float(np.max(np.abs(g_S2)))
    _expect("3B_S2_4_stationary_for_E_tot", g_S2_inf < 1e-10, f"grad_inf at (H' = 0, h = S^2_4) = {g_S2_inf:.2e}", True)
    _, ga_S2, _ = chiral_eg([Z4] * 4, hS2, N, d2)
    sw8 = np.sqrt(mass_vec(N, 8))
    Bt = traceless_basis(N, 8)
    nt = 4 * (N * N - 1)

    def traceless_hessian(lmb, hstep, point=x_S2, cf=CF):
        Hx_ = fd_hessian(lambda xx: umegaki_eg(xx, N, d2, lmb, cf)[1], point, hstep)
        Hy_ = 0.5 * (Hx_ + Hx_.T) / np.outer(sw8, sw8)
        return Hy_, Bt.T @ Hy_ @ Bt

    def schur_threshold(Ht):
        HH_ = Ht[:nt, :nt]
        Hh_ = Ht[nt:, nt:]
        HHh_ = Ht[:nt, nt:]
        evh_, Vh_ = np.linalg.eigh(Hh_)
        rmask_ = evh_ > 1e-5
        zmask_ = np.abs(evh_) <= 1e-5
        Qr_ = Vh_[:, rmask_]
        sch = HH_ - HHh_ @ (Qr_ * (1.0 / evh_[rmask_])) @ Qr_.T @ HHh_.T
        ev_s_ = np.linalg.eigvalsh(0.5 * (sch + sch.T))
        return {"HH": HH_, "Hh": Hh_, "HHh": HHh_, "evh": evh_, "Vh": Vh_, "rmask": rmask_, "zmask": zmask_,
                "ev_s": ev_s_, "lam_loc": max(0.0, -N * float(ev_s_[0]))}

    # The unit axial quadrupole spans a representative of the L=2 multiplet.
    quad = 3 * J4[2] @ J4[2] - 15 / 4 * np.eye(N)
    quad /= la.norm(quad)
    perturbation = np.kron(AXIALS[3], K_op(quad))

    def sphere_at(cf):
        radius = radial_root(lam2, N, d2, cf)
        return [radius * j for j in J4[:3]] + [Z4]

    def curvature(cf):
        lam, U = np.linalg.eigh(build_D([Z4] * 4, sphere_at(cf)))
        return float(dk_second(lam, U, perturbation, N, d2, cf=cf)[0])

    critical = spo.brentq(curvature, 0.27, 0.28, xtol=1e-14)
    _check(round(critical, 5) == 0.27728 and abs(curvature(critical)) < 1e-11
           and curvature(0.28) < 0, "quadrupole crossing")
    window = []
    q = Bt[n4:, nt:].T @ (sw8[n4:] * pack_herm4([Z4] * 3 + [quad]))
    for cf in (0.20, 0.24, 0.25, 0.26, 0.27, 0.276, critical):
        point = np.concatenate([np.zeros(n4), pack_herm4(sphere_at(cf))])
        _, H = traceless_hessian(0.0, 2e-4, point, cf)
        _, fine = traceless_hessian(0.0, 1e-4, point, cf)
        H = (4 * fine - H) / 3  # suppress symmetry leakage near the soft eigenvalue
        h2 = curvature(cf)
        coupling = float(la.norm(H[:nt, nt:] @ q))
        _check(la.norm(H[nt:, nt:] @ q - h2 * q) < 1e-6 and coupling > 1,
               f"quadrupole eigenvector and mixed block at {cf}")
        threshold = None
        if cf < critical:
            sch = schur_threshold(H)
            _check(h2 > 0 and abs(sch["evh"][18] - h2) < 1e-6
                   and max(abs(sch["evh"][:18])) < 1e-6
                   and la.norm(sch["HHh"] @ sch["Vh"][:, :18]) < 1e-6,
                   f"Schur range and spectrum at {cf}: {sch['evh'][:19]}")
            threshold = sch["lam_loc"]
            _check(not window or threshold > window[-1]["lambda_Schur"], "threshold growth")
        window.append(dict(cF=cf, H4_L2=h2, mixed_norm=coupling, lambda_Schur=threshold))
    results["S2_4_window"] = dict(critical_cF=critical, scan=window, H4_L2_at_028=curvature(0.28))

    H0y, Ht0 = traceless_hessian(0.0, 1e-5)
    H1y, _ = traceless_hessian(1.0, 1e-5)
    srel_h = (Bt.T @ (H1y - H0y) @ Bt)[:nt, :nt]
    srel_err = float(np.max(np.abs(srel_h - np.eye(nt) / N)))
    _check(srel_err < 1e-6, f"Hessian of S_rel at H' = 0 != (1/N) I ({srel_err})")
    sch_a = schur_threshold(Ht0)
    _, Ht0_half = traceless_hessian(0.0, 5e-6)
    sch_b = schur_threshold(Ht0_half)
    HH = sch_a["HH"]
    HHh = sch_a["HHh"]
    evh = sch_a["evh"]
    Vh = sch_a["Vh"]
    rmask = sch_a["rmask"]
    zmask = sch_a["zmask"]
    min_evh = float(evh[0])
    n_zero_h = int(np.sum(zmask))
    Q0 = Vh[:, zmask]
    Qr = Vh[:, rmask]
    leak = float(la.norm(HHh @ Q0))
    min_pos_h = float(np.min(evh[rmask]))
    lam_loc_full = sch_a["lam_loc"]
    schur_step_rel = abs(sch_a["lam_loc"] - sch_b["lam_loc"]) / max(1.0, abs(sch_a["lam_loc"]))
    _expect("3B_H_hh_no_negative_modes", min_evh > -1e-6, f"min eig H_hh = {min_evh:.3e}", True)
    _expect("3B_H_hh_zero_count_18_traceless", n_zero_h == 18,
            f"numerical zero modes (|ev| <= 1e-5) = {n_zero_h}; expected count 15 su(4) + 3 SO(4)/SO(3)", True)
    _expect("3B_mixed_coupling_onto_H_hh_kernel_negligible", leak < 1e-6, f"||H_Hh Q_ker||_F = {leak:.2e}", True)
    _expect("3B_schur_threshold_fd_step_stable", schur_step_rel < 1e-3,
            f"lambda_loc(1e-5) = {sch_a['lam_loc']:.6f}, lambda_loc(5e-6) = {sch_b['lam_loc']:.6f}, rel {schur_step_rel:.2e}", True)
    _expect("3B_H_hh_smallest_positive_regression_0.028322", abs(min_pos_h - 0.028322) < 5e-5,
            f"numerical smallest positive H_hh eigenvalue = {min_pos_h:.6f} (matches the Paper XXII l = 2 mode value)", True)

    def ga_vec(xa):
        _, ga, _ = chiral_eg(unpack_herm4(xa, N), hS2, N, d2)
        return np.concatenate([pack_grad(G) for G in ga])

    sw4 = np.sqrt(mass_vec(N, 4))
    Hax = fd_hessian(ga_vec, np.zeros(n4), 1e-5)
    Ha = traceless_basis(N, 4).T @ (0.5 * (Hax + Hax.T) / np.outer(sw4, sw4)) @ traceless_basis(N, 4)
    ev_a = np.linalg.eigvalsh(Ha)
    ev_HH = np.linalg.eigvalsh(HH)
    ev_s = sch_a["ev_s"]
    lam_loc_pure_a = max(0.0, -N * float(ev_a[0]))
    lam_loc_HH = max(0.0, -N * float(ev_HH[0]))
    # single-mode threshold along Frobenius-normalized a_1 = U/2 (Theorem 3.1 direction)
    curv_U2_pure = float(table["d2=0.005"]["traceless_U_over_2"]["daleckii_krein"])
    vU2 = ydir([0.5 * U4, Z4, Z4, Z4, Z4, Z4, Z4, Z4], N)
    curv_U2_Hprime = float(vU2 @ H0y @ vU2)
    lam_loc_U2 = max(0.0, -N * curv_U2_pure)
    _check(abs(curv_U2_Hprime - curv_U2_pure) < 1e-5 * max(1.0, abs(curv_U2_pure))
           + abs(float(np.trace(ga_S2[0]).real)) / N,
           f"U/2 curvature: H'-Hessian Rayleigh {curv_U2_Hprime} vs Daleckii-Krein {curv_U2_pure}")
    verify = None
    if lam_loc_full > 0.0 and leak < 1e-6 and min_evh > -1e-6:
        C = la.block_diag(np.eye(nt), Qr)
        P = la.block_diag(np.eye(nt), np.zeros((nt, nt)))

        def min_ev(lmb):
            Mx = C.T @ (Ht0 + (lmb / N) * P) @ C
            return float(np.linalg.eigvalsh(0.5 * (Mx + Mx.T))[0])

        v_hi = min_ev(1.01 * lam_loc_full)
        v_lo = min_ev(0.99 * lam_loc_full)
        _check(v_hi > -1e-7 and v_lo < 0.0, f"Schur threshold verification failed: {v_hi}, {v_lo}")
        verify = {"min_ev_at_1.01_lambda_loc": v_hi, "min_ev_at_0.99_lambda_loc": v_lo}
    _check(0.0 < lam_loc_U2 < lam_loc_pure_a < lam_loc_full,
           f"local threshold hierarchy violated: {lam_loc_U2}, {lam_loc_pure_a}, {lam_loc_full}")
    _expect("3B_lambda_loc_full_schur_regression_32292.48", abs(lam_loc_full - 32292.4776) < 1e-3 * 32292.4776,
            f"lambda_loc (Schur) = {lam_loc_full:.4f}", True)
    _expect("3B_lambda_loc_pure_a_regression_45.8082", abs(lam_loc_pure_a - 45.8082) < 1e-3,
            f"lambda_loc (pure a) = {lam_loc_pure_a:.6f}", True)
    _expect("3B_lambda_loc_U_over_2_single_mode_regression_9.34786", abs(lam_loc_U2 - 9.34786) < 1e-4,
            f"-N * curv(U/2) = {lam_loc_U2:.6f}", True)
    Hh_pinv = (Qr * (1.0 / evh[rmask])) @ Qr.T
    sch_mat = HH - HHh @ Hh_pinv @ HHh.T
    lead_schur = np.linalg.eigh(0.5 * (sch_mat + sch_mat.T))[1][:, 0]
    h_resp = -Hh_pinv @ HHh.T @ lead_schur
    local = {
        "grad_inf_at_S2_full": g_S2_inf,
        "grad_inf_at_S2_H_prime_block": float(np.max(np.abs(g_S2[:n4]))),
        "grad_inf_at_S2_h_block": float(np.max(np.abs(g_S2[n4:]))),
        "Tr_G_a_at_S2": [float(np.trace(G).real) for G in ga_S2],
        "srel_hessian_err_vs_I_over_N": srel_err,
        "pure_a_traceless_hessian_lowest_6": [float(v) for v in ev_a[:6]],
        "H_prime_traceless_hessian_lowest_6": [float(v) for v in ev_HH[:6]],
        "H_hh_min_eigenvalue": min_evh, "H_hh_n_numerical_zero_modes_traceless": n_zero_h,
        "H_hh_numerical_zero_threshold": 1e-5,
        "H_hh_smallest_retained_positive": min_pos_h,
        "H_hh_smallest_retained_positive_note": ("numerical smallest positive H_hh eigenvalue (finite-difference Hessian), "
                                                 "matching the Paper XXII l = 2 mode value ~0.02832"),
        "H_hh_lowest_8": [float(v) for v in evh[:8]],
        "mixed_coupling_onto_h_kernel_norm": leak,
        "schur_lowest_6": [float(v) for v in ev_s[:6]],
        "schur_fd_step_1e-5_lambda_loc": sch_a["lam_loc"], "schur_fd_step_5e-6_lambda_loc": sch_b["lam_loc"],
        "schur_fd_step_rel_diff": schur_step_rel,
        "leading_schur_mode_h_response_norm_ratio": float(la.norm(h_resp)),
        "leading_schur_mode_note": ("unit H'-direction of the most negative Schur eigenvalue; the induced optimal h "
                                    "response -H_hh^+ H_hH v has the recorded norm (large ratio = soft coupled (a, h) mode)"),
        "curvature_U_over_2_pure_a_daleckii_krein": curv_U2_pure,
        "curvature_U_over_2_H_prime_rayleigh": curv_U2_Hprime,
        "lambda_loc_U_over_2_single_mode": lam_loc_U2,
        "lambda_loc_pure_a": lam_loc_pure_a, "lambda_loc_H_prime_block": lam_loc_HH,
        "lambda_loc_full_schur": lam_loc_full, "schur_verification": verify,
        "threshold_hierarchy_note": ("single-mode U/2 threshold <= pure-a (whole traceless a block) <= full Schur "
                                     "(including (a, h) mixing through the numerically smallest positive h-mode, identified "
                                     "with the Paper XXII l = 2 mode by its value); hypotheses enforced numerically: "
                                     "stationarity, H_hh >= -1e-6, 18 numerical zero modes (|ev| <= 1e-5), "
                                     "||H_Hh Q_ker|| < 1e-6"),
    }
    print(f"  3B local thresholds: U/2 single-mode {lam_loc_U2:.4f}, pure-a {lam_loc_pure_a:.4f}, "
          f"H'-block {lam_loc_HH:.4f}, full Schur {lam_loc_full:.4f}")

    # lambda_ent scan
    lam_list = [0.0, 20.0, 50.0, 80.0, 120.0, 200.0, 260.0, 400.0, 600.0, 1000.0]
    x_flat = np.concatenate([pack_herm4(Hflat), pack_herm4(hflat)])
    scan = []
    x_prev = None
    for i, lmb in enumerate(lam_list):
        rng = np.random.default_rng(4400 + i)
        starts = []
        if x_prev is not None:
            starts.append(("warm_continuation", x_prev.copy()))
        starts.append(("near_S2_4", x_S2 + 0.02 * rng.standard_normal(x_S2.size)))
        starts.append(("near_two_axis_flat", x_flat + 0.02 * rng.standard_normal(x_S2.size)))
        starts.append(("cold_random", 0.25 * rng.standard_normal(x_S2.size)))
        best = None
        per = {}
        for name, xs0 in starts:
            xo, rec = lbfgs(umegaki_eg, xs0, (N, d2, lmb), 400, 1e-14, 1e-7)
            per[name] = rec
            if best is None or rec["E"] < best[2]["E"]:
                best = (name, xo, rec)
        if not best[2]["converged"]:
            xo, rec = lbfgs(umegaki_eg, best[1], (N, d2, lmb), 600, 1e-14, 1e-7, polish_maxiter=600)
            per[best[0] + "_polished"] = rec
            if rec["E"] <= best[2]["E"] + 1e-12:
                best = (best[0] + "_polished", xo, rec)
        _expect(f"3B_scan_lambda_{lmb:g}_winner_converged", best[2]["converged"],
                f"success = {best[2]['success']}, grad_inf = {best[2]['grad_inf_norm']:.2e}", True)
        x_prev = best[1].copy()
        stt = umegaki_state(best[1], N, d2, lmb, E_S2)
        stt["best_start"] = best[0]
        stt["optimizer_winner"] = best[2]
        stt["optimizer_all_starts"] = per
        scan.append(stt)
        print(f"  3B lambda={lmb:6.1f}: E_tot={stt['E_tot']:.6f} (E_pure {stt['E_pure']:.6f}, S_rel {stt['S_rel_tot']:.2e}), "
              f"|H'|={stt['H_prime_F_norm']:.2e}, ker={stt['ker_Delta_mod']}/{stt['ker_DK_of_h']}, ker_D={stt['ker_D']}, "
              f"g4/g1={stt['gram4_ratio_4_to_1']:.4f}, su2res={stt['h_su2_commutator_residual']:.3f}, "
              f"|g|={best[2]['grad_inf_norm']:.1e} -> {stt['regime']} [{best[0]}]")
    by = {s["lambda_ent"]: s for s in scan}
    large = (400.0, 600.0, 1000.0)
    large_ok = all(by[l]["regime"] == "near_S2_4_weakly_deformed" for l in large)
    large_mono = (by[400.0]["H_prime_F_norm"] > by[600.0]["H_prime_F_norm"] > by[1000.0]["H_prime_F_norm"]
                  and by[400.0]["E_tot"] < by[600.0]["E_tot"] < by[1000.0]["E_tot"] <= E_S2 + 1e-8)
    _expect("3B_large_lambda_near_S2_4_weakly_deformed", large_ok, ", ".join(f"{l:g}:{by[l]['regime']}" for l in large), True)
    _expect("3B_large_lambda_monotone_approach_to_S2_4", large_mono,
            ", ".join(f"{l:g}: |H'|={by[l]['H_prime_F_norm']:.4f}, E={by[l]['E_tot']:.6f}, g4/g1={by[l]['gram4_ratio_4_to_1']:.4f}"
                      for l in large), True)
    max_gap = max(s["E_tot_minus_E_S2_4"] for s in scan)
    _expect("3B_E_tot_below_E_S2_4_for_all_scanned_lambda", max_gap < -1e-4, f"max (E_tot - E(S^2_4)) = {max_gap:.6f}", True)
    sec["3B_umegaki_stabilization_N4"] = {
        "E_S2_4": E_S2, "r_star_S2_4": r4, "x_star_flat": xs, "E_flat_global_min": E_flat,
        "two_axis_c_star": c_st, "two_axis_b_star_ln_cosh_c": b_st, "S_rel_tot_two_axis": srel_formula,
        "lambda_ent_flat_vs_S2_crossing": lam_cross,
        "lambda_ent_flat_vs_S2_crossing_note": (
            "strictly the fixed-configuration crossing E_flat + lambda S_flat = E(S^2_4) at the frozen two-axis flat "
            "collapse; a lower bound on any global stabilization threshold, NOT a global threshold: along the flat family "
            "dE_tot/dc|_{c_*} = lambda S'(c_*) > 0, and every scanned lambda <= 1000 has E_tot < E(S^2_4)"),
        "flat_family_dS_dc_at_c_star": dS_dc,
        "max_over_scan_E_tot_minus_E_S2_4": max_gap,
        "gradient_fd_scaled_err_128": g_err,
        "local_threshold_at_S2_4": local, "scan": scan,
        "scan_labels": {f"{s['lambda_ent']:g}": s["regime"] for s in scan},
        "scan_note": ("labels are resolved by connectivity (ker Delta_mod / ker D_K of h); near_S2_4_weakly_deformed means "
                      "small |H'|, S_rel and E gap to S^2_4 only; the 4th Gram eigenvalue decays slowly and the configuration "
                      "is not claimed to reach exact rank-3 S^2_4 at the scanned lambda (lambda_loc Schur is far larger)"),
    }
    print(f"  3B done ({time.time() - t0:.1f}s)")
    results["section_3_theorem_3_1_prop_3_2_umegaki"] = sec


def main():
    t_start = time.time()
    results = {
        "script": "verify_coincident_brane_nogo_and_umegaki_stabilization.py",
        "conventions": {
            "alpha": ALPHA, "cF": CF, "d2_baseline": D2_BASE,
            "action": "S_pure[D] = Tr(D^2 exp(alpha D^2))/(4N) - (cF/4) ln det(D^2 + d2 I)",
            "dirac": "D = sum_mu GAMMAS[mu] x (L(a_mu)+R(a_mu)) + AXIALS[mu] x (L(h_mu)-R(h_mu)), symmetrized",
            "chiral_block": "D = [[0,B],[B^+,0]] on gamma_5 = diag(1,-1,-1,1); E = 2 Tr V(B B^+)",
            "frobenius_coordinates": "diag weight 1, off-diagonal (Re, Im) weight 2 (Paper XXII packing)",
        },
    }
    for fn in (self_checks, section_1, section_2, section_3):
        ts = time.time()
        fn(results)
        print(f"  [{fn.__name__}: {time.time() - ts:.1f}s]")
    results["overflow_guard"] = {
        "U_MAX": U_MAX, "max_exponent_seen": _GUARD["max_exponent"], "activations": _GUARD["activations"],
        "scope": "every V / V' / V'' evaluation in the run, including optimizer line-search trial points",
    }
    _expect("overflow_guard_never_activated", _GUARD["activations"] == 0,
            f"activations = {_GUARD['activations']}, max alpha*x = {_GUARD['max_exponent']:.4f}", True)
    hard_fail = [e["name"] for e in EXPECTATIONS if e["hard"] and not e["passed"]]
    soft_fail = [e["name"] for e in EXPECTATIONS if (not e["hard"]) and not e["passed"]]
    results["expectations"] = EXPECTATIONS
    results["hard_expectation_mismatches"] = hard_fail
    results["soft_expectation_mismatches"] = soft_fail
    results["all_hard_checks_passed"] = len(hard_fail) == 0
    out_path = pathlib.Path(__file__).resolve().parent / "coincident_brane_nogo_and_umegaki_stabilization_results.json"
    with open(out_path, "w", encoding="ascii", newline="\n") as f:
        json.dump(_clean(results), f, indent=2, sort_keys=True)
        f.write("\n")
    print(f"Total runtime {time.time() - t_start:.1f}s; soft mismatches: {soft_fail}")
    _check(len(hard_fail) == 0, f"hard expectation mismatches: {hard_fail} (details in {out_path.name})")
    print(f"ALL CHECKS PASSED -> {out_path.name}")


if __name__ == "__main__":
    main()
