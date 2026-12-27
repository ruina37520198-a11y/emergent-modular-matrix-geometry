#!/usr/bin/env python3
r"""
Paper XXIII (Part III, Monograph 3) -- Ancillary Script:
Causal Freeze-Out, Short-Time and Ladder-Nilpotency Commutator Bounds, Connes Spectral
Distance, and Operational Dirac Propagation Fronts for the Self-Modular Dirac Operator D_K

Conventions (identical to Paper XXII ancillary scripts):
  - k = 2 modular register, Jordan-Wigner gamma^1..4 = (sx x I, sy x I, sz x sx, sz x sy),
    gamma_5 = sz x sz, Gamma^mu = i gamma^mu gamma_5 (Hermitian, Clifford, anticommuting
    with gamma_5).
  - H_M = C^4 x M_N(C), row-major vec(X) (index (s, i, j)), L(a) = a x I_N,
    R(b) = I_N x b^T, ad(h) = L(h) - R(h),
    D_K = sum_mu Gamma^mu x ad(h_mu),  pi(a) = I_4 x L(a) = I_4 x a x I_N.
  - Real-time Lorentzian evolution i d_t psi = D_K psi, psi(t) = exp(-i t D_K) psi(0),
    Heisenberg pi(a)(t) = exp(+i t D_K) pi(a) exp(-i t D_K).
  - Exact fuzzy S^2_N with Paper XXII normalization: h_a = r J_a (a = 1, 2, 3), h_4 = 0,
    with raw spin-j SU(2) generators J_a (Casimir sum_a h_a^2 = r^2 j(j+1) I_N), r = 1.0,
    so spec(D_K) = {0 (x4), +/- r l (mult 2l+2), +/- r (l+1) (mult 2l)}, l = 1..N-1.
    (A Casimir-normalized choice sum_a h_a^2 = r^2 I_N is the same geometry with every
    time rescaled by sqrt(j(j+1)), since D_K is linear in h; it would push the antipodal
    arrival far outside the t in [0, 6] window.)
  - Phase III four-axis crystals: exact Paper XXII optimizations (N = 6: seed 11,
    safe_pure_eg, L-BFGS-B maxiter 500 / gtol 1e-10 / ftol 1e-15 as in
    verify_hessian_stability_and_euclidean_hmc.py; N = 8: seed 15, multi_mass_eg,
    L-BFGS-B maxiter 180 as in verify_ko6_hierarchy_and_s2_dimensional_inflation.py),
    followed (only if needed) by a stationarity polish with the same objective so that
    L-BFGS-B reports success or ||grad E||_inf < 1e-6; traceless-centered and rotated to
    principal Gram axes (descending eigenvalues).

Verifies deterministically (NumPy/SciPy only; every check is an explicit _check that
stays active under `python -O -B -W error`):
  - Basic identities: D_K Hermitian, exp(-i t D_K) unitary, and the exact reduction
    [D_K, pi(a)] = (sum_mu Gamma^mu x [h_mu, a]) x I_N (operator norms agree).
  - Theorem 5.1:
      (i)  exact commuting causal freeze-out on Phase I configurations (diagonal and
           unitarily rotated);
      (ii) universal short-time Lipschitz commutator bound C(t) <= min(1/2, |t| L_D(P_0))
           for orthogonal projectors P_0 P_1 = 0 (sharp constant 1 saturated by adjacent
           J_3 eigenprojectors on S^2_6, S^2_8; vacuous for |t| >= 1/(2 L_D(P_0))), plus
           the exact S^2_N separation-dependent ladder-nilpotency bound: for J_3
           eigenprojectors separated by Delta_m = |m - m'| >= 1, pi(P_{m'}) D_K^k pi(P_m) = 0
           for all k < 2 Delta_m - 1 and C_{m,m'}(t) <= min(1/2, (r N |t|)^{2 Delta_m - 1} /
           (2 Delta_m - 1)!), with exact antipodal leading coefficient
           ||pi(P_pi) D_K^{2N-3} pi(P_0)|| = (N-1)! (N-2)! sqrt(N-1);
      (iii) reduction of [D_K, pi(f)] on S^2_N to the Grosse-Presnajder (1995) /
           Grosse-Klimcik-Presnajder (1997, hep-th/9507074) fuzzy-sphere Dirac commutator,
           recovering the exact D'Andrea-Lizzi-Varilly (2013, Prop. 4.4 / Cor. 4.5)
           J_3-eigenstate Connes distance d(0, pi) = sum_{k=1}^{N-1} 1/sqrt(k (N-k)) -> pi;
      (iv) exact quadrupole distance invariance d_eps(0, pi) = d_0(0, pi) via the unitary
           chirality involution chi_3 = -i Gamma^1 Gamma^2 Gamma^3.
  - Halmos two-projection identity: ||[Y Y^+, U U^+]|| = max_k c_k sqrt(1 - c_k^2),
    c_k = svd(U^+ Y), cross-checked against brute-force commutator norms.
  - Lemma 5.2: exact 2 pi revival and chiral time reflection P(t; theta) = P(2 pi - t; theta)
    on S^2_N at r = 1.
  - Numerical Result 5.3 coverage matrix:
      fuzzy S^2_6, S^2_8 : wavepacket + Heisenberg causal commutator + Connes SDP
      fuzzy S^2_12       : wavepacket only
      Phase III N = 6    : wavepacket + Heisenberg causal commutator (no Connes SDP)
      Phase III N = 8    : wavepacket only (no commutator, no Connes SDP)
      geometric probes   : radial rescaling and l = 2 quadrupole, both on S^2_8
    Every retained rank-1 target projector is guarded by top_eigen_gap > 1e-3; at
    theta = pi/2 on planes containing the Kramers axis (axis 3), n_theta . h = h_3 carries
    a numerical Kramers doublet (exact in the K-symmetric limit; numerical splitting
    ~1.1e-7..1.05e-6 on these independently optimized configs), so rank-1 target selection
    is ill-defined there and theta = pi/2 is excluded from rank-1 front sets (with canonical
    rank-2 doublet observables recorded alongside). Fixed-spinor (s_0 = e_0) Phase III
    wavepacket curves depend on the oriented Gram frame convention; spin-averaged densities
    and Heisenberg commutators on plane (2, 3) are verified O(2)-invariant across the
    degenerate Gram pair.
  - Connes distance: fp64 primal-dual SDP enclosure (self-concordant log barrier, strictly
    feasible at x = 0 by Slater, compact feasible set with Gram lambda_min = 8; primal f
    rescaled conservatively so fp64 constraint norm <= 1; dual bounds with outward fp64
    residual and PSD-shift allowances; not interval arithmetic).

Outputs: `emergent_dirac_lightcone_and_focusing_results.json` (ASCII, LF, sorted keys, deterministic: no wall-clock timings in JSON).
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import json
import math
import platform
import time

import numpy as np
import scipy
import scipy.linalg as la
import scipy.optimize as spo

SCRIPT_NAME = "verify_emergent_dirac_lightcone_and_focusing.py"
OUT_NAME = "emergent_dirac_lightcone_and_focusing_results.json"

# ---------------------------------------------------------------------------
# k = 2 modular register (Paper XXII conventions)
# ---------------------------------------------------------------------------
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
SPIN_DIM = 4

ALPHA, C_F, DELTA2 = 1.0, 0.25, 0.005
S2_R = 1.0
EPS_MACH = float(np.finfo(float).eps)

THETAS = [0.0, math.pi / 6.0, math.pi / 3.0, math.pi / 2.0, 2.0 * math.pi / 3.0, 5.0 * math.pi / 6.0, math.pi]
THETA_LABELS = ["0", "pi/6", "pi/3", "pi/2", "2pi/3", "5pi/6", "pi"]

T_GRID = np.linspace(0.0, 6.0, 241)            # dt = 0.025
T_GRID3 = np.linspace(0.0, 4.0 * math.pi, 503)  # Phase III densities, dt ~ 0.025
T_GRID3C = np.linspace(0.0, 4.0 * math.pi, 252)  # Phase III commutators, dt ~ 0.05
TS_FREEZE = [0.5, 1.0, 2.5, 5.0, 10.0]
TS_BOUND = [1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0]
TS_SCALING = [0.05, 0.1, 0.2, 0.4, 0.8]
P_FRONT_THRESHOLD = 0.10
C_FRONT_THRESHOLD = 0.10

PAPER22_E_REF = {6: 15.363204047328015, 8: 23.634795352609835}

# Phase III great-circle planes (start axis, second axis) in principal Gram axes (descending).
P3_PLANES = {6: [(0, 1), (0, 3), (2, 3)], 8: [(0, 1), (0, 3)]}
P3_NONDEGEN_AXIS = {6: 2, 8: 0}
P3_GRAM_PATTERN = {6: "2+1+1", 8: "1+2+1"}
P3_MONO_REQUIRED = {6: True, 8: False}
P3_GRAM_DEGEN_REL_TOL = 2e-3
P3_GRAM_NOTE = {
    6: "Gram spectrum 2+1+1: axes 0,1 span a degenerate 2D Gram eigenspace (their split is basis-dependent), "
       "axis 2 is the unique non-degenerate equatorial axis, axis 3 the emergent fourth axis",
    8: "Gram spectrum 1+2+1: axis 0 is the unique non-degenerate equatorial axis, axes 1,2 span a degenerate 2D "
       "Gram eigenspace, axis 3 the emergent fourth axis",
}
P3_POLICY_NOTE = (
    "Every plane: P(0; pi) < 1e-12, P_max(pi) > 2/N (twice uniform 1/N), t_rise(pi) > 1.0 (delayed arrival). "
    "Every retained rank-1 target projector is guarded by top_eigen_gap > 1e-3; on planes containing the Kramers "
    "axis (b = 3), theta = pi/2 has a numerical Kramers doublet (exact for an exactly K-symmetric crystal; "
    "rescaled splitting ~1.10e-7 at N=6, 1.05e-6 at N=8 < 1e-4) and is excluded from rank-1 front sets. "
    "Fixed-spinor (s_0 = e_0) benchmarks use the oriented principal-Gram frame convention (largest-|entry| component "
    "positive per column). Planes starting on the non-degenerate equatorial axis: P_max(pi) > 0.50. "
    "N = 6: strictly monotone t_rise required among retained resolved rank-1 angles. "
    "N = 8: monotonicity recorded only; t_rise(pi) > first resolved arrival required."
)
P3_N8_MECHANISMS = {
    "plane_0_1": "Threshold effect on a well-gapped plane (min top_eigen_gap = 0.121): with a fixed absolute threshold "
                 "0.10, the taller antipodal focusing peak at pi (0.5350) crosses 0.10 slightly before the lower 5pi/6 "
                 "curve (1.5873 vs 1.6348); under the 20%-of-peak relative threshold, arrival is strictly monotone "
                 "(1.0868 < 1.3633 < 1.6065).",
    "plane_0_3": "Kramers mirror orthogonality + narrow avoided crossing: for an exactly K-symmetric crystal "
                 "(K^2 = -I, K h_0 K^-1 = -h_0, K h_3 K^-1 = +h_3), K maps H(theta) = cos(theta) h_0 + sin(theta) h_3 "
                 "to H(pi - theta), forcing a Kramers doublet at theta = pi/2 (rescaled numerical splitting 1.05e-6 on "
                 "this configuration, excluded from rank-1 targets) and mapping simple mirrored eigenstates |n_theta> "
                 "to orthogonal states K|n_theta> (<v|Kv> = 0); in addition, on [0, pi/6] the deposited numerical "
                 "configuration exhibits a narrow avoided crossing near theta = 0.06455 rad (min rescaled top-two gap "
                 "2.49e-6, Weyl/Lipschitz 68-leaf positive lower bound 2.19e-7 > 2.0e-7 across [0, pi/6]), rotating the "
                 "top eigenvector nearly orthogonally (|<n_0|n_{pi/6}>| = 1.16e-5).",
}
TOP_EIGEN_GAP_MIN = 1e-3
P3_GRAD_TARGET = 1e-6
P3_GRAD_MAX = 1e-5
CONNES_GAP_EARLY_STOP = 1e-8
CERT_LABEL = ("fp64 numerical primal-dual SDP enclosure (self-concordant log-barrier, Slater-feasible at x = 0, "
              "compact via Gram lambda_min > 0; conservative fp64 primal rescaling so constraint norm <= 1; "
              "dual bounds with outward fp64 residual and PSD-shift allowances; not interval arithmetic)")
COVERAGE_MATRIX = {
    "fuzzy_S2_6": "wavepacket + Heisenberg causal commutator + Connes SDP (incl. DLV closed-form antipodal distance)",
    "fuzzy_S2_8": "wavepacket + Heisenberg causal commutator + Connes SDP (incl. DLV closed-form antipodal distance) + geometric probes",
    "fuzzy_S2_12": "wavepacket only",
    "phase_III_N6": "wavepacket + Heisenberg causal commutator (no Connes SDP)",
    "phase_III_N8": "wavepacket only (no Heisenberg causal commutator, no Connes SDP)",
    "geometric_probes": "radial rescaling and l = 2 quadrupole, both on S^2_8",
}


def fmt_up(x):
    """Two-significant-digit scientific string rounded OUTWARD (never below |x|) for printed bounds."""
    x = abs(float(x))
    if x == 0.0:
        return "0.0e+00"
    s = "%.1e" % x
    if float(s) < x:
        mant, ex = s.split("e")
        e = int(ex)
        m10 = int(round(float(mant) * 10.0)) + 1
        if m10 >= 100:
            m10 = 10
            e += 1
        s = "%.1fe%+03d" % (m10 / 10.0, e)
    return s


def closed_form_antipodal_distance(n):
    return float(sum(1.0 / math.sqrt(k * (n - k)) for k in range(1, n)))


def degeneracy_pattern(w, rel=P3_GRAM_DEGEN_REL_TOL):
    """Group descending eigenvalues whose consecutive gap is below rel * largest eigenvalue."""
    groups = [[0]]
    for k in range(1, len(w)):
        if abs(float(w[k]) - float(w[k - 1])) <= rel * abs(float(w[0])):
            groups[-1].append(k)
        else:
            groups.append([k])
    return "+".join(str(len(g)) for g in groups), groups

_N_CHECKS = [0]


def _check(cond, msg):
    _N_CHECKS[0] += 1
    if not cond:
        raise RuntimeError("VERIFICATION FAILED: " + str(msg))


CONNES_GAP_TARGET = 1e-7   # aimed-for certified duality gap (recorded per solve)
CONNES_GAP_MAX = 1e-5      # hard acceptance threshold for the certified gap
ZERO_FLOOR = 1e-13
EIGH_FLOOR_RULE = "max(1e-13, 32 eps_mach max(1, ||D_K||) max(1, t) sqrt(4 N^2))"


def eigh_floor(sysm, t=1.0):
    """Honest machine-precision floor for quantities propagated through the dense
    (4N^2 x 4N^2) eigendecomposition exp(+/- i t D_K) = V exp(+/- i t E) V^+."""
    return max(ZERO_FLOOR, 32.0 * EPS_MACH * max(1.0, sysm.norm) * max(1.0, float(t)) * math.sqrt(float(sysm.dim)))


# ---------------------------------------------------------------------------
# Elementary linear algebra helpers
# ---------------------------------------------------------------------------
def herm(a):
    a = np.asarray(a, dtype=complex)
    return 0.5 * (a + a.conj().T)


def opnorm(a):
    a = np.asarray(a)
    if a.size == 0:
        return 0.0
    return float(la.svdvals(a)[0])


def left_op(a):
    n = a.shape[0]
    return np.kron(a, np.eye(n, dtype=complex))


def right_op(b):
    n = b.shape[0]
    return np.kron(np.eye(n, dtype=complex), b.T)


def pi_rep(a):
    return np.kron(np.eye(SPIN_DIM, dtype=complex), left_op(np.asarray(a, dtype=complex)))


def build_dk(hs):
    n = hs[0].shape[0]
    d = np.zeros((SPIN_DIM * n * n, SPIN_DIM * n * n), dtype=complex)
    for mu in range(4):
        d = d + np.kron(AXIALS[mu], left_op(hs[mu]) - right_op(hs[mu]))
    return d


def reduced_commutator(hs, a):
    """sum_mu Gamma^mu x [h_mu, a] (4N x 4N); [D_K, pi(a)] = this x I_N."""
    n = hs[0].shape[0]
    out = np.zeros((SPIN_DIM * n, SPIN_DIM * n), dtype=complex)
    for mu in range(4):
        out = out + np.kron(AXIALS[mu], hs[mu] @ a - a @ hs[mu])
    return out


def lipschitz(hs, a):
    """Exact Connes-Lipschitz seminorm L_D(a) = ||[D_K, pi(a)]||_op."""
    return opnorm(reduced_commutator(hs, a))


def isometry(vec, n):
    """U = I_4 x |vec> x I_N, a (4N^2) x (4N) isometry with pi(|vec><vec|) = U U^+."""
    return np.kron(np.eye(SPIN_DIM, dtype=complex), np.kron(np.asarray(vec, dtype=complex).reshape(n, 1), np.eye(n, dtype=complex)))


def proj(vec):
    vec = np.asarray(vec, dtype=complex)
    return np.outer(vec, vec.conj())


def fix_phase(v):
    v = np.asarray(v, dtype=complex)
    k = int(np.argmax(np.abs(v)))
    v = v * (abs(v[k]) / v[k])
    return v / la.norm(v)


def unit_dir(theta, a, b):
    n = np.zeros(4)
    ca = math.cos(theta)
    sa = math.sin(theta)
    if abs(ca) < 1e-14:
        ca = 0.0
    if abs(sa) < 1e-14:
        sa = 0.0
    n[a] = ca
    n[b] = sa
    return n


def ndot(n, hs):
    out = np.zeros_like(hs[0], dtype=complex)
    for mu in range(4):
        out = out + n[mu] * hs[mu]
    return herm(out)


def left_contract(y, vec, n):
    """U^+ Y for U = I_4 x |vec> x I_N; rows indexed by (s, j)."""
    yr = y.reshape(SPIN_DIM, n, n, -1)
    return np.einsum("i,sijk->sjk", np.conj(vec), yr).reshape(SPIN_DIM * n, -1)


def left_expand(m, vec, n):
    """U M for U = I_4 x |vec> x I_N."""
    mr = m.reshape(SPIN_DIM, n, -1)
    return np.einsum("i,sjk->sijk", vec, mr).reshape(SPIN_DIM * n * n, -1)


def comm_norm_from_range(y, vec, n):
    """||[Y Y^+, U U^+]||_op = ||B A (1 - B)||_op = ||(Y - U M) M^+||_op with M = U^+ Y.
    Numerically stable form of the Halmos identity max_k c_k s_k."""
    m = left_contract(y, vec, n)
    r = y - left_expand(m, vec, n)
    return float(la.svdvals(r @ m.conj().T)[0]), m


def halmos_cos_form(m):
    c = la.svdvals(m)
    s = np.sqrt(np.clip(1.0 - c * c, 0.0, None))
    return float(np.max(c * s)), c


def left_density(psi_cols, vec, n):
    """|| (I_4 x |vec><vec| x I_N) psi ||^2 for every column of psi_cols."""
    nt = psi_cols.shape[1]
    pr = psi_cols.reshape(SPIN_DIM, n, n, nt)
    w = np.einsum("i,sijt->sjt", np.conj(vec), pr)
    return np.sum(np.abs(w) ** 2, axis=(0, 1))


class DiracSystem:
    def __init__(self, hs):
        hs = [herm(h) for h in hs]
        n = hs[0].shape[0]
        while len(hs) < 4:
            hs.append(np.zeros((n, n), dtype=complex))
        self.hs = hs
        self.n = n
        self.dim = SPIN_DIM * n * n
        d = build_dk(hs)
        self.herm_err = float(la.norm(d - d.conj().T))
        self.D = 0.5 * (d + d.conj().T)
        self.E, self.V = la.eigh(self.D)
        self.Vh = self.V.conj().T
        self.norm = float(np.max(np.abs(self.E)))

    def heis_range(self, x, t):
        """exp(+i t D_K) X."""
        if t == 0.0:
            return np.array(x, dtype=complex, copy=True)
        return self.V @ (np.exp(1j * t * self.E)[:, None] * (self.Vh @ x))

    def schrod_grid(self, psi0, ts):
        """Columns exp(-i t D_K) psi0 for t in ts (exact spectral evaluation)."""
        ts = np.asarray(ts, dtype=float)
        c = self.Vh @ psi0
        out = self.V @ (np.exp(-1j * np.outer(self.E, ts)) * c[:, None])
        for k in range(len(ts)):
            if ts[k] == 0.0:
                out[:, k] = psi0
        return out


class DensityTool:
    """Exact P(t) = <psi(t)| I_4 x P_vec x I_N |psi(t)> and dP/dt = 2 Im <Q psi | D psi>."""

    def __init__(self, sysm, psi0, vec):
        self.E = sysm.E
        self.c = sysm.Vh @ psi0
        uv = left_contract(sysm.V, vec, sysm.n)
        self.K = uv.conj().T @ uv

    def value(self, t):
        a = np.exp(-1j * t * self.E) * self.c
        return float(np.real(np.vdot(a, self.K @ a)))

    def deriv(self, t):
        a = np.exp(-1j * t * self.E) * self.c
        return float(2.0 * np.imag(np.vdot(a, self.K @ (self.E * a))))


def refine_peak(tool, t_lo, t_hi):
    f_lo = tool.deriv(t_lo)
    f_hi = tool.deriv(t_hi)
    if f_lo > 0.0 and f_hi < 0.0:
        t_star = float(spo.brentq(tool.deriv, t_lo, t_hi, xtol=1e-14, maxiter=200))
        method = "brentq_on_exact_dP_dt"
    else:
        res = spo.minimize_scalar(lambda tt: -tool.value(tt), bounds=(t_lo, t_hi), method="bounded", options={"xatol": 1e-12})
        t_star = float(res.x)
        _check(bool(res.success), "fallback peak refinement did not converge on [%.6f, %.6f]" % (t_lo, t_hi))
        _check(tool.value(t_star) >= max(tool.value(t_lo), tool.value(t_hi)) - 1e-12,
               "fallback peak refinement returned a value below the bracket endpoints")
        method = "bounded_scalar_fallback"
    return t_star, tool.value(t_star), method


def grid_bracket(ts, k):
    return float(ts[max(k - 1, 0)]), float(ts[min(k + 1, len(ts) - 1)])


def first_crossing(ts, f, thr):
    idx = np.where(f >= thr)[0]
    if idx.size == 0:
        return None
    k = int(idx[0])
    if k == 0:
        return 0.0
    t0, t1 = float(ts[k - 1]), float(ts[k])
    f0, f1 = float(f[k - 1]), float(f[k])
    return t0 + (thr - f0) * (t1 - t0) / (f1 - f0)


def front_analysis(ts, curves, thr, excluded_indices=()):
    """Arrival time = first crossing of thr, for well-gapped rank-1 target angles whose t = 0 value is below thr/2."""
    excl = set(excluded_indices)
    rows = {}
    defined = []
    for k in range(1, len(THETAS)):
        f = curves[k]
        f0 = float(f[0])
        if k in excl:
            rows[THETA_LABELS[k]] = {
                "value_at_t0": None, "in_front_set": False, "t_cross": None, "threshold": float(thr),
                "status": "excluded: Kramers doublet at theta = pi/2 (top_eigen_gap < 1e-3; rank-1 top projector ill-defined)",
            }
            continue
        in_set = f0 < 0.5 * thr
        tc = first_crossing(ts, f, thr) if in_set else None
        if not in_set:
            status = "unresolved: excluded (t = 0 value not below half threshold)"
        elif tc is None:
            status = "unresolved: threshold never crossed within time window"
        else:
            status = "resolved"
        rows[THETA_LABELS[k]] = {"value_at_t0": f0, "in_front_set": bool(in_set), "t_cross": tc, "threshold": float(thr), "status": status}
        if tc is not None:
            defined.append((THETAS[k], tc, THETA_LABELS[k]))
    mono = all(defined[i + 1][1] > defined[i][1] for i in range(len(defined) - 1))
    rows["_unresolved_angles"] = [lab for lab in THETA_LABELS[1:] if rows[lab]["t_cross"] is None]
    rows["_excluded_kramers_doublet_angles"] = [THETA_LABELS[k] for k in sorted(excl) if k >= 1]
    return rows, defined, bool(mono)


def relative_front_analysis(ts, curves, frac=0.2, excluded_indices=()):
    """Secondary arrival definition: first crossing of frac * (grid maximum of that curve for t > 0)."""
    excl = set(excluded_indices)
    rows = {}
    defined = []
    for k in range(1, len(THETAS)):
        f = curves[k]
        thr = frac * float(np.max(f[1:]))
        f0 = float(f[0])
        if k in excl:
            rows[THETA_LABELS[k]] = {
                "threshold": None, "value_at_t0": None, "t_cross": None,
                "status": "excluded: Kramers doublet at theta = pi/2 (rank-1 top projector ill-defined)",
            }
            continue
        in_set = thr > 0.0 and f0 < 0.5 * thr
        tc = first_crossing(ts, f, thr) if in_set else None
        rows[THETA_LABELS[k]] = {"threshold": thr, "value_at_t0": f0, "t_cross": tc}
        if tc is not None:
            defined.append((THETAS[k], tc, THETA_LABELS[k]))
    mono = all(defined[i + 1][1] > defined[i][1] for i in range(len(defined) - 1))
    return rows, bool(mono)


def loglog_slopes(ts, vals, floor=1e-10):
    out = []
    for i in range(len(ts) - 1):
        a, b = float(vals[i]), float(vals[i + 1])
        slope = None
        if a > floor and b > floor:
            slope = math.log(b / a) / math.log(ts[i + 1] / ts[i])
        out.append({"t1": float(ts[i]), "t2": float(ts[i + 1]), "slope": slope})
    return out


def lr_grid(sysm, v0, targets, ts):
    """C(t; target) = ||[exp(itD) pi(P_0) exp(-itD), pi(P_target)]||_op on a time grid."""
    n = sysm.n
    v0m = isometry(v0, n)
    yb = sysm.Vh @ v0m
    out = np.zeros((len(targets), len(ts)))
    for k, t in enumerate(ts):
        if float(t) == 0.0:
            y = v0m
        else:
            y = sysm.V @ (np.exp(1j * float(t) * sysm.E)[:, None] * yb)
        for a, v in enumerate(targets):
            out[a, k] = comm_norm_from_range(y, v, n)[0]
    return out


def halmos_crosscheck(sysm, v0, v1, t):
    n = sysm.n
    v0m = isometry(v0, n)
    u1 = isometry(v1, n)
    y_raw = sysm.heis_range(v0m, t)
    iso_defect = opnorm(y_raw.conj().T @ y_raw - np.eye(y_raw.shape[1]))
    # Orthonormal basis of the (computed) evolved range: the Halmos identity concerns the
    # projector onto range(Y), so both sides below use the same exact isometry.
    y, _ = la.qr(y_raw, mode="economic")
    c_stable, m = comm_norm_from_range(y, v1, n)
    c_halmos, cosines = halmos_cos_form(m)
    a = y @ y.conj().T
    b = u1 @ u1.conj().T
    sv = la.svdvals(a @ b - b @ a)
    prods = np.sort(cosines * np.sqrt(np.clip(1.0 - cosines * cosines, 0.0, None)))[::-1]
    doubled = np.repeat(prods[:3], 2)
    # Range-basis invariance: a non-orthonormal (well-conditioned) basis of the same range,
    # re-orthonormalized by QR, must give the same commutator norm.
    k_cols = y.shape[1]
    rng_b = np.random.default_rng(2312777)
    mix = np.eye(k_cols) + 0.3 * (rng_b.standard_normal((k_cols, k_cols)) + 1j * rng_b.standard_normal((k_cols, k_cols))) / math.sqrt(2.0 * k_cols)
    y_skew = y @ mix
    y_skew_q, _ = la.qr(y_skew, mode="economic")
    c_skew, _ = comm_norm_from_range(y_skew_q, v1, n)
    return {
        "range_basis_invariance_err": abs(c_skew - c_stable),
        "nonorthonormal_basis_isometry_defect": opnorm(y_skew.conj().T @ y_skew - np.eye(k_cols)),
        "t": float(t),
        "C_brute_force_full_space": float(sv[0]),
        "C_stable_form": c_stable,
        "C_halmos_cosine_form": c_halmos,
        "abs_diff_stable_vs_brute": abs(c_stable - float(sv[0])),
        "abs_diff_halmos_vs_brute": abs(c_halmos - float(sv[0])),
        "top6_singular_values_vs_doubled_cs_err": float(np.max(np.abs(sv[:6] - doubled))),
        "max_cosine": float(np.max(cosines)),
        "evolved_range_isometry_defect_before_qr": iso_defect,
    }


# ---------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------
def su2_gens(n):
    j = 0.5 * (n - 1)
    m = np.arange(j, -j - 1, -1)
    jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1)
    return [0.5 * (jp + jp.T), -0.5j * (jp - jp.T), np.diag(m), np.zeros((n, n), dtype=complex)]


def fuzzy_s2(n, r=S2_R):
    gens = su2_gens(n)
    _check(gens[2].shape == (n, n), "su2_gens size mismatch at N=%d" % n)
    return [herm(r * np.asarray(g, dtype=complex)) for g in gens]


def random_herm4(n, seed):
    rng = np.random.default_rng(seed)
    hs = []
    for _ in range(4):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        h = herm(a) / math.sqrt(n)
        h = h - (np.trace(h).real / n) * np.eye(n, dtype=complex)
        hs.append(herm(h))
    return hs


def phase_one_config(n, seed, rotate):
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((n, 4))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    if rotate:
        z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        q, r = la.qr(z)
        dr = np.diag(r)
        q = q * (dr / np.abs(dr))[None, :]
    else:
        q = np.eye(n, dtype=complex)
    hs = [herm(q @ np.diag(pts[:, mu]).astype(complex) @ q.conj().T) for mu in range(4)]
    vecs = [np.array(q[:, i], dtype=complex) for i in range(n)]
    return hs, vecs, pts


def coherent_vectors(hs, a, b):
    """Rank-1 Berezin/Bloch projector vectors: top eigenvector of n_theta . h on the
    great circle in the (a, b) plane; theta = pi uses the bottom eigenvector of the same
    e_a . h decomposition (exact antipode, exactly orthogonal to theta = 0)."""
    ev0, u0 = la.eigh(herm(hs[a]))
    vecs, gaps = [], []
    for th in THETAS:
        if th == 0.0:
            v, gap = u0[:, -1], ev0[-1] - ev0[-2]
        elif th == math.pi:
            v, gap = u0[:, 0], ev0[1] - ev0[0]
        else:
            ev, u = la.eigh(ndot(unit_dir(th, a, b), hs))
            v, gap = u[:, -1], ev[-1] - ev[-2]
        vecs.append(fix_phase(v))
        gaps.append(float(gap))
    return vecs, gaps


# --- Paper XXII Phase III machinery (verbatim numerics; errstate only silences FP flags) ---
def unpack_herm4(x, N):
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
    return hs


def safe_pure_eg(x, N, alpha, cF, d2):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        hs = unpack_herm4(x, N)
        Ks = [left_op(h) - right_op(h) for h in hs]
        D = sum(np.kron(AXIALS[mu], Ks[mu]) for mu in range(4))
        D = 0.5 * (D + D.conj().T)
        ev, U = la.eigh(D)
        e2 = ev * ev
        if float(np.max(alpha * e2)) > 200.0:
            return np.inf, np.zeros_like(x)
        ex = np.exp(alpha * e2)
        E = float(np.sum(e2 * ex) / (4.0 * N) - (cF / 4.0) * np.sum(np.log(e2 + d2)))
        Vp = (1.0 + alpha * e2) * ex / (4.0 * N) - (cF / 4.0) / (e2 + d2)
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


def multi_mass_eg(x, N, alpha, mass_weights):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        hs = unpack_herm4(x, N)
        Ks = [left_op(h) - right_op(h) for h in hs]
        D = sum(np.kron(AXIALS[mu], Ks[mu]) for mu in range(4))
        D = 0.5 * (D + D.conj().T)
        ev, U = la.eigh(D)
        e2 = ev * ev
        ex = np.exp(alpha * e2)
        E = float(np.sum(e2 * ex) / (4.0 * N))
        Vp = (1.0 + alpha * e2) * ex / (4.0 * N)
        for w, m2 in mass_weights:
            E -= (w / 4.0) * float(np.sum(np.log(e2 + m2)))
            Vp -= (w / 4.0) / (e2 + m2)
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


def _lbfgsb(fun, x0, args, options):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        return spo.minimize(fun, x0, args=args, method="L-BFGS-B", jac=True, options=options)


def _opt_record(res, fun, args):
    e_chk, g_chk = fun(res.x, *args)
    return {
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
        "nit": int(res.nit),
        "nfev": int(res.nfev),
        "fun": float(res.fun),
        "E_recomputed": float(e_chk),
        "grad_inf_recomputed": float(np.max(np.abs(g_chk))),
        "grad_2_recomputed": float(la.norm(g_chk)),
    }


def phase_three_config(n):
    """Paper XXII recipe, then (only if needed) a stationarity polish with the same objective."""
    if n == 6:
        rng = np.random.default_rng(11)
        x0 = rng.standard_normal(4 * 36) * 0.25
        fun, args = safe_pure_eg, (6, ALPHA, C_F, DELTA2)
        opts = {"maxiter": 500, "gtol": 1e-10, "ftol": 1e-15}
        seed, recipe = 11, "safe_pure_eg, L-BFGS-B maxiter=500 gtol=1e-10 ftol=1e-15 (Paper XXII Hessian script)"
    elif n == 8:
        rng = np.random.default_rng(15)
        x0 = rng.standard_normal(4 * 64) * 0.25
        fun, args = multi_mass_eg, (8, 1.0, [(0.25, 0.005)])
        opts = {"maxiter": 180}
        seed, recipe = 15, "multi_mass_eg [(0.25, 0.005)], L-BFGS-B maxiter=180 (Paper XXII KO-6 script)"
    else:
        raise RuntimeError("VERIFICATION FAILED: unsupported Phase III size")
    res = _lbfgsb(fun, x0, args, opts)
    rec0 = _opt_record(res, fun, args)
    x_p22 = np.array(res.x, dtype=float, copy=True)
    x = x_p22
    final = rec0
    polish = []
    if not (rec0["success"] and rec0["grad_inf_recomputed"] < P3_GRAD_TARGET):
        for _attempt in range(3):
            r2 = _lbfgsb(fun, x, args, {"maxiter": 400, "gtol": 1e-9, "ftol": 1e-14})
            rec = _opt_record(r2, fun, args)
            polish.append(rec)
            if np.isfinite(rec["E_recomputed"]) and rec["E_recomputed"] <= final["E_recomputed"] + 1e-12:
                x = np.array(r2.x, dtype=float, copy=True)
                final = rec
            if final["success"] and final["grad_inf_recomputed"] < P3_GRAD_TARGET:
                break
    converged_success = bool(final["success"] and final["grad_inf_recomputed"] < P3_GRAD_MAX)
    converged_stationary = bool(np.isfinite(final["E_recomputed"]) and final["grad_inf_recomputed"] < P3_GRAD_TARGET)
    info = {
        "seed": seed,
        "recipe": recipe,
        "paper22_recipe_result": rec0,
        "polish_attempts": polish,
        "polish_options": "L-BFGS-B maxiter=400 gtol=1e-9 ftol=1e-14, up to 3 restarts when not (success and ||g||_inf < 1e-6), accepted only if E <= E_prev + 1e-12",
        "final": final,
        "converged_by_success_flag": converged_success,
        "converged_by_stationarity_grad_inf_lt_1e-6": converged_stationary,
        "displacement_inf_from_paper22_recipe": float(np.max(np.abs(x - x_p22))),
        "E_change_from_paper22_recipe": float(final["E_recomputed"] - rec0["E_recomputed"]),
        "gradient_coordinates": "Paper XXII packed real coordinates (diagonal entries, then Re/Im of upper triangle)",
    }
    e_min = float(final["E_recomputed"])
    hs = [h - np.trace(h) * np.eye(n) / n for h in unpack_herm4(x, n)]
    hs = [herm(h) for h in hs]
    return hs, e_min, info


def principal_axes(hs):
    n = hs[0].shape[0]
    g = np.array([[float(np.trace(hs[a] @ hs[b]).real) / n for b in range(4)] for a in range(4)])
    g = 0.5 * (g + g.T)
    w, o = la.eigh(g)
    order = np.argsort(w)[::-1]
    w = w[order]
    o = o[:, order]
    for k in range(4):
        idx = int(np.argmax(np.abs(o[:, k])))
        if o[idx, k] < 0.0:
            o[:, k] = -o[:, k]
    hr = []
    for k in range(4):
        acc = np.zeros((n, n), dtype=complex)
        for mu in range(4):
            acc = acc + o[mu, k] * hs[mu]
        hr.append(herm(acc))
    gr = np.array([[float(np.trace(hr[a] @ hr[b]).real) / n for b in range(4)] for a in range(4)])
    off = float(np.max(np.abs(gr - np.diag(np.diag(gr)))))
    return hr, w, o, off


def kramers_certificate_principal_axes(hs_axes):
    """Construct best skew-symmetric unitary U_K (K = U_K o conj, K^2 = -I) for signs (-1,-1,-1,+1)
    directly on Script 3's centered principal Gram axes."""
    n = hs_axes[0].shape[0]
    in_mat = np.eye(n, dtype=complex)
    iu = np.triu_indices(n, 1)
    nb = len(iu[0])
    bskew = np.zeros((n * n, nb), dtype=float)
    for k, (i, j) in enumerate(zip(iu[0], iu[1])):
        bskew[i * n + j, k] = 1.0 / math.sqrt(2.0)
        bskew[j * n + i, k] = -1.0 / math.sqrt(2.0)
    signs = (-1.0, -1.0, -1.0, 1.0)
    hscale = max(float(la.norm(a, ord=2)) for a in hs_axes)
    amat = np.vstack([(np.kron(in_mat, hs_axes[k]) - signs[k] * np.kron(hs_axes[k], in_mat)) @ bskew for k in range(4)])
    _, sv, vh = np.linalg.svd(amat, full_matrices=False)
    smin = float(sv[-1])
    um = (bskew @ vh[-1].conj()).reshape(n, n)
    pp, _, qh = np.linalg.svd(um)
    uk = pp @ qh
    unit_res = float(la.norm(uk @ uk.conj().T - in_mat))
    skew_res = float(la.norm(uk + uk.T))
    inv_res = float(la.norm(uk @ uk.conj() + in_mat))
    conj_res = [float(la.norm(uk @ hs_axes[k].conj() @ uk.conj().T - signs[k] * hs_axes[k])) for k in range(4)]
    return {
        "signs_principal_axes": [-1, -1, -1, 1],
        "sigma_min_rel": smin / max(2.0 * hscale, 1e-300),
        "UK_unitarity_residual": unit_res,
        "UK_skew_symmetry_residual": skew_res,
        "K2_plus_I_frobenius_residual": inv_res,
        "conjugation_residuals_by_axis": conj_res,
        "max_conjugation_residual": max(conj_res),
    }


def avoided_crossing_scan(ha, hb, th_lo=0.0, th_hi=math.pi / 6.0):
    """Locate the minimum top-two eigenvalue gap of H(theta) = cos(theta) ha + sin(theta) hb on [th_lo, th_hi]
    and verify strict fp64 positivity across [th_lo, th_hi] via adaptive Weyl/Lipschitz subdivision."""
    lip = 2.0 * math.sqrt(float(la.norm(ha, ord=2)) ** 2 + float(la.norm(hb, ord=2)) ** 2)

    def gap_fn(th):
        ev = la.eigvalsh(herm(math.cos(th) * ha + math.sin(th) * hb))
        return float(ev[-1] - ev[-2])

    res = spo.minimize_scalar(gap_fn, bounds=(th_lo, th_hi), method="bounded", options={"xatol": 1e-13})
    th_min = float(res.x)
    g_min = gap_fn(th_min)
    # Adaptive Weyl/Lipschitz subdivision: on [u, v] with midpoint m, max_{th in [u,v]} |th - m| = (v - u)/2,
    # so min_{th in [u,v]} g(th) >= g(m) - 0.5 * lip * (v - u).
    stack = [(float(th_lo), float(th_hi))]
    worst_lb = float("inf")
    n_leaves = 0
    while stack:
        u, v = stack.pop()
        m = 0.5 * (u + v)
        gm = gap_fn(m)
        lb = gm - 0.5 * lip * (v - u)
        if lb > 2e-7:
            worst_lb = min(worst_lb, lb)
            n_leaves += 1
        else:
            _check(v - u > 1e-12, "Weyl subdivision failed to separate positive top-two gap near %.12f (gm=%.3e)" % (m, gm))
            stack.append((u, m))
            stack.append((m, v))
    return {
        "interval_rad": [float(th_lo), float(th_hi)],
        "theta_min_gap_rad": th_min,
        "min_top_two_gap": g_min,
        "weyl_lipschitz_constant": lip,
        "weyl_subdivision_min_lower_bound_fp64": worst_lb,
        "weyl_subdivision_leaves": n_leaves,
        "note": "fp64 numerical minimization + Weyl/Lipschitz adaptive subdivision lower bound g(m) - 0.5*L*(v-u) (not interval arithmetic)",
    }


def verify_avoided_crossing_negative_control():
    """Negative control: construct a 3x3 Hermitian pencil H(theta) = cos(theta) A + sin(theta) B on [0, pi/6]
    with a decoy narrow avoided crossing near theta_1 = 0.31 AND an exact top-two crossing at theta_0 = 0.01,
    and verify that avoided_crossing_scan rejects it with RuntimeError('VERIFICATION FAILED: ...')."""
    th0, th1, delta = 0.01, 0.31, 1.5e-6
    # Block (1,2) in 0-based indices {1,2}: bar_f(th)*I_2 + Delta(th)*sigma_z + delta*cos(th)*sigma_x
    # with bar_f(th) = cos(th - th1) and Delta(th) = sin(th - th1).
    # At th = th0, its upper eigenvalue is e_plus_0:
    e_plus_0 = math.cos(th0 - th1) + math.sqrt(math.sin(th0 - th1) ** 2 + (delta * math.cos(th0)) ** 2)
    # Uncoupled entry (0,0): f0(th) = e_plus_0 * cos(th - th0) - 2.0 * sin(th - th0) crosses e_plus(th)
    # at th = th0 (exact top-two degeneracy g(th0) = 0) while lying well below block (1,2) near th = th1.
    a_syn = np.zeros((3, 3), dtype=complex)
    b_syn = np.zeros((3, 3), dtype=complex)
    a_syn[0, 0] = e_plus_0 * math.cos(th0) + 2.0 * math.sin(th0)
    b_syn[0, 0] = e_plus_0 * math.sin(th0) - 2.0 * math.cos(th0)
    # bar_f + Delta = cos(th)*(cos th1 - sin th1) + sin(th)*(sin th1 + cos th1)
    # bar_f - Delta = cos(th)*(cos th1 + sin th1) + sin(th)*(sin th1 - cos th1)
    a_syn[1, 1] = math.cos(th1) - math.sin(th1)
    b_syn[1, 1] = math.sin(th1) + math.cos(th1)
    a_syn[2, 2] = math.cos(th1) + math.sin(th1)
    b_syn[2, 2] = math.sin(th1) - math.cos(th1)
    a_syn[1, 2] = a_syn[2, 1] = delta
    ev_at_th0 = la.eigvalsh(herm(math.cos(th0) * a_syn + math.sin(th0) * b_syn))
    _check(abs(float(ev_at_th0[-1] - ev_at_th0[-2])) < 1e-14,
           "synthetic exact-crossing control did not cross at theta_0")
    rejected = False
    try:
        avoided_crossing_scan(a_syn, b_syn, 0.0, math.pi / 6.0)
    except RuntimeError as exc:
        rejected = str(exc).startswith("VERIFICATION FAILED:")
    _check(rejected, "avoided_crossing_scan failed to reject synthetic exact crossing at theta_0 = 0.01")


# ---------------------------------------------------------------------------
# Connes spectral distance: log-barrier SDP with explicit dual certificate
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
            b[i, j] = -1j * s2
            b[j, i] = 1j * s2
            mats.append(b)
    for k in range(1, n):
        d = np.zeros(n)
        d[:k] = 1.0
        d[k] = -float(k)
        d = d / math.sqrt(k * (k + 1.0))
        mats.append(np.diag(d).astype(complex))
    tb = np.array(mats)
    _GM_CACHE[n] = tb
    return tb


def _is_pd(s):
    try:
        np.linalg.cholesky(s)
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
    if chol is None:
        raise RuntimeError("VERIFICATION FAILED: barrier Newton system not positive definite")
    y = la.solve_triangular(chol, rhs / d, lower=True)
    z = la.solve_triangular(chol.T, y, lower=False)
    return z / d


def connes_distance(hs, rho0, rho1, candidates, gap_target=CONNES_GAP_EARLY_STOP):
    """d_D(rho0, rho1) = sup { Tr((rho0 - rho1) f) : f = f^+, ||sum_mu Gamma^mu x [h_mu, f]||_op <= 1 }.
    Convex SDP in traceless Hermitian f (generalized Gell-Mann coordinates x): maximize c.x
    s.t. H(x) = i sum_mu Gamma^mu x [h_mu, f(x)] <= I (the spectrum of H(x) is symmetric
    because gamma_5 x I anticommutes with it, so this is the full norm constraint).
    Primal: best feasible value (linear-coordinate candidates and log-barrier iterate,
    each rescaled conservatively so the recomputed fp64 constraint norm is <= 1). Barrier
    schedule t -> 4 t up to t = 4N / gap_target with damped-Newton centering at each stage;
    every stage with 4N/t <= 1e-4 yields a dual certificate and the tightest one is kept.
    Result: numerical primal-dual SDP certificate [d_D, d_upper_certified]."""
    n = hs[0].shape[0]
    m = SPIN_DIM * n
    tb = gellmann_basis(n)
    na = tb.shape[0]
    hmat = np.zeros((na, m, m), dtype=complex)
    for mu in range(4):
        comm = np.einsum("ij,ajk->aik", hs[mu], tb) - np.einsum("aij,jk->aik", tb, hs[mu])
        hmat = hmat + 1j * np.einsum("st,aij->asitj", AXIALS[mu], comm).reshape(na, m, m)
    hmat = 0.5 * (hmat + np.conj(np.transpose(hmat, (0, 2, 1))))
    delta = np.asarray(rho0 - rho1, dtype=complex)
    cvec = np.real(np.einsum("ij,aji->a", delta, tb))
    hflat = hmat.reshape(na, m * m)
    gram = np.real(np.conj(hflat) @ hflat.T)
    gram = 0.5 * (gram + gram.T)
    gram_eigs = la.eigvalsh(gram)
    lam_min_g = float(gram_eigs[0])
    lam_max_g = float(gram_eigs[-1])
    lam_min_lb = max(lam_min_g - 1e-12 * lam_max_g, 0.0)
    _check(lam_min_lb > 1e-10, "Connes constraint map not injective on traceless f (lambda_min lower bound=%.3e)" % lam_min_lb)
    y_max = math.sqrt(m / lam_min_lb)   # ||y||_2 <= y_max for every feasible y (||H(y)||_op <= 1)
    trace_h_max = float(np.max(np.abs(np.trace(hmat, axis1=1, axis2=2))))
    base = {
        "certificate_type": CERT_LABEL,
        "slater_strict_feasibility_at_x0": "H(0) = 0 < I_4N (strictly feasible origin)",
        "gram_lambda_min": lam_min_g,
        "gram_lambda_max": lam_max_g,
        "gram_lambda_min_lower_bound": lam_min_lb,
        "feasible_coordinate_norm_bound_y_max": y_max,
        "max_abs_trace_H_a": trace_h_max,
    }

    def hx(x):
        return np.tensordot(x, hmat, axes=(0, 0))

    def opn(x):
        w = la.eigvalsh(herm(hx(x)))
        return float(max(abs(w[0]), abs(w[-1]))), w

    if np.array_equal(np.asarray(rho0), np.asarray(rho1)):
        out = dict(base)
        out.update({"d_D": 0.0, "d_upper_certified": 0.0, "certified_gap": 0.0, "best_source": "identical_states",
                    "candidates": {}, "_f_opt": np.zeros((n, n), dtype=complex)})
        return out
    c_norm = float(la.norm(cvec))
    if c_norm < 1e-14:
        # distinct but numerically indistinguishable states: conservative certified enclosure [0, y_max ||c||]
        ub = y_max * c_norm
        out = dict(base)
        out.update({"d_D": 0.0, "d_upper_certified": ub, "certified_gap": ub, "best_source": "tiny_objective_conservative_bound",
                    "candidates": {}, "objective_norm": c_norm, "_f_opt": np.zeros((n, n), dtype=complex)})
        return out

    cand = {}
    best_val, best_x, best_src = -1.0, None, None
    for name, f in candidates:
        xf = np.real(np.einsum("ij,aji->a", f, tb))
        nr, _ = opn(xf)
        if nr < 1e-14:
            continue
        val = float(cvec @ xf) / nr
        if val < 0.0:
            xf, val = -xf, -val
        cand[name] = val
        if val > best_val:
            best_val, best_x, best_src = val, xf / nr, name

    eye_m = np.eye(m, dtype=complex)

    def newton_center(x, tpar, max_iter, lam_tol):
        """Damped Newton centering of phi_t(x) = -t c.x - log det(I - H(x)) (self-concordant)."""
        prev = None
        steps = 0
        lam2 = 1.0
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
            # roundoff plateau: Newton decrement no longer contracting at the noise level
            if prev is not None and lam2 < 1e-9 and lam2 > 0.25 * prev:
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
        return x, steps, lam2

    def trace_norm_of_h(wvec):
        return float(np.sum(np.abs(la.eigvalsh(herm(hx(wvec))))))

    def certificate(x, tpar):
        """Two dual upper bounds; for every feasible y (||H(y)||_op <= 1, ||y|| <= y_max) and Z >= 0
        with r_a = Tr(Z H_a) - c_a, w ~ G^-1 r (G = Gram, solved numerically):
          c.y = Tr(Z H(y)) - (G w).y - (r - G w).y
              <= Tr(Z) + ||H(w)||_1 + y_max ||r - G w||_2.
        (A) Z = S^-1 / t + s_A I (s_A = outward PSD shift incl. margin 1e-13 ||Z||).
        (B) Z' = Z - H(w) (constraint residual projected out), Z'' = Z' + s_B I >= 0, same bound
            with its own (tiny) residual; Tr(H_a) ~ 0 so the shift barely moves the constraint."""
        s = herm(eye_m - hx(x))
        _check(_is_pd(s), "Connes barrier iterate not strictly feasible")
        zmat = herm(np.linalg.inv(s)) / tpar
        ez = la.eigvalsh(zmat)
        shift_a = max(0.0, -float(ez[0])) + 1e-13 * float(np.max(np.abs(ez)))
        zmat = zmat + shift_a * eye_m
        resid = np.real(np.einsum("ij,aji->a", zmat, hmat)) - cvec
        w_a = np.linalg.solve(gram, resid)
        gres_a = float(la.norm(resid - gram @ w_a))
        bound_a = float(np.real(np.trace(zmat))) + trace_norm_of_h(w_a) + y_max * gres_a
        zp = herm(zmat - hx(w_a))
        ep = la.eigvalsh(zp)
        shift_b = max(0.0, -float(ep[0])) + 1e-13 * float(np.max(np.abs(ep)))
        zpp = zp + shift_b * eye_m
        resid_b = np.real(np.einsum("ij,aji->a", zpp, hmat)) - cvec
        w_b = np.linalg.solve(gram, resid_b)
        gres_b = float(la.norm(resid_b - gram @ w_b))
        bound_b = float(np.real(np.trace(zpp))) + trace_norm_of_h(w_b) + y_max * gres_b
        return {
            "upper": min(bound_a, bound_b),
            "selected": "bound_A" if bound_a <= bound_b else "bound_B",
            "bound_A": bound_a,
            "bound_B": bound_b,
            "dual_residual_norm": float(la.norm(resid)),
            "dual_residual_norm_after_projection": float(la.norm(resid_b)),
            "gram_solve_residual_norm_A": gres_a,
            "gram_solve_residual_norm_B": gres_b,
            "psd_shift_A": shift_a,
            "psd_shift_B": shift_b,
        }

    # Barrier path t -> 4 t. Every stage with m/t <= 1e-4 produces a rigorous dual certificate
    # and a feasible primal point; the tightest upper and best lower bounds over all stages are
    # kept (any valid certificate bounds the optimum). This avoids relying on the very
    # ill-conditioned regime m/t << 1e-8, where inv(S)/t loses digits to cancellation.
    x = np.zeros(na)
    tpar = 1.0
    t_final = m / gap_target
    t_cert_start = m / 1e-4
    n_newton = 0
    n_stages = 0
    n_certs = 0
    lam2_last = 1.0
    best_cert = None
    while True:
        final = tpar >= t_final
        x, st, lam2_last = newton_center(x, tpar, 400 if final else 200, 1e-14 if final else 1e-8)
        n_newton += st
        n_stages += 1
        nr_k, _ = opn(x)
        if nr_k > 1e-14:
            d_k = float(cvec @ x) / nr_k
            if d_k > best_val:
                best_val, best_x, best_src = d_k, x / nr_k, "log_barrier_sdp"
        if tpar >= t_cert_start or final:
            cert = certificate(x, tpar)
            n_certs += 1
            if best_cert is None or cert["upper"] < best_cert["upper"]:
                best_cert = dict(cert)
                best_cert.update({"stage_index": int(n_stages), "t": float(tpar), "newton_decrement_sq": float(lam2_last)})
            if best_cert["upper"] - best_val < gap_target:
                break
        if final:
            break
        tpar = min(tpar * 4.0, t_final)

    nr, w = opn(x)
    spec_sym = float(np.max(np.abs(w + w[::-1])))
    d_bar = float(cvec @ x) / nr
    if d_bar > best_val:
        best_val, best_x, best_src = d_bar, x / nr, "log_barrier_sdp"

    # Conservative fp64 primal: rescale so the directly recomputed constraint norm is <= 1.0.
    f_raw = herm(np.tensordot(best_x, tb, axes=(0, 0)))
    l_raw = lipschitz(hs, f_raw)
    scale = 1.0 / (l_raw * (1.0 + 1e-13))
    f_best = f_raw * scale
    norm_at_opt = lipschitz(hs, f_best)
    n_shrink = 0
    while norm_at_opt > 1.0 and n_shrink < 8:
        f_best = f_best * (1.0 - 1e-13 * (2.0 ** n_shrink))
        norm_at_opt = lipschitz(hs, f_best)
        n_shrink += 1
    d_primal = float(np.real(np.trace(delta @ f_best)))
    obj_coords = float(cvec @ best_x) * scale
    d_upper = float(best_cert["upper"])
    out = dict(base)
    out.update({
        "d_D": d_primal,
        "d_upper_certified": d_upper,
        "certified_gap": float(d_upper - d_primal),
        "certified_gap_below_target_1e-7": bool(d_upper - d_primal < CONNES_GAP_TARGET),
        "d_barrier_iterate": d_bar,
        "best_source": best_src,
        "candidates": cand,
        "certificate_selected": best_cert["selected"],
        "certificate_bound_A_trace_norm_residual": best_cert["bound_A"],
        "certificate_bound_B_projected_dual": best_cert["bound_B"],
        "dual_residual_norm": best_cert["dual_residual_norm"],
        "dual_residual_norm_after_projection": best_cert["dual_residual_norm_after_projection"],
        "gram_solve_residual_norm": max(best_cert["gram_solve_residual_norm_A"], best_cert["gram_solve_residual_norm_B"]),
        "psd_shift_A": best_cert["psd_shift_A"],
        "psd_shift_B": best_cert["psd_shift_B"],
        "certificate_stage_index": best_cert["stage_index"],
        "barrier_t_winning": best_cert["t"],
        "barrier_m_over_t_winning": float(m / best_cert["t"]),
        "certificate_stage_newton_decrement_sq": best_cert["newton_decrement_sq"],
        "certificates_evaluated": int(n_certs),
        "newton_steps": int(n_newton),
        "barrier_stages": int(n_stages),
        "barrier_t_final": float(tpar),
        "final_newton_decrement_sq": float(lam2_last),
        "primal_rescale_factor": scale,
        "primal_extra_shrink_steps": int(n_shrink),
        "constraint_norm_at_optimum": norm_at_opt,
        "objective_recomputed_at_optimum": d_primal,
        "objective_via_coordinates": obj_coords,
        "spectrum_symmetry_err": spec_sym,
        "_f_opt": f_best,
    })
    return out


def public(res):
    """JSON-serializable copy of a connes_distance result (drops private matrix entries)."""
    return {k: v for k, v in res.items() if not k.startswith("_")}


def connes_checks(tag, res):
    src = res["best_source"]
    if src == "identical_states":
        return
    _check(res["certified_gap"] >= 0.0, tag + ": dual certificate below primal value (gap %.3e)" % res["certified_gap"])
    _check(res["certified_gap"] < CONNES_GAP_MAX, tag + ": certified duality gap too large (%.3e >= %.0e)" % (res["certified_gap"], CONNES_GAP_MAX))
    _check(res["max_abs_trace_H_a"] < 1e-12, tag + ": constraint generators H_a not traceless")
    if src == "tiny_objective_conservative_bound":
        return
    _check(res["constraint_norm_at_optimum"] <= 1.0, tag + ": primal f violates fp64 norm constraint (%.17g)" % res["constraint_norm_at_optimum"])
    _check(res["constraint_norm_at_optimum"] > 1.0 - 1e-10, tag + ": primal f not on the constraint boundary")
    _check(abs(res["objective_via_coordinates"] - res["d_D"]) < 1e-10, tag + ": objective mismatch at optimum")
    _check(res["spectrum_symmetry_err"] < 1e-10, tag + ": spectrum of H(f) not symmetric")


def coherent_connes_scan(hs, vecs, a_axis, b_axis):
    rho0 = proj(vecs[0])
    n0 = unit_dir(0.0, a_axis, b_axis)
    f0 = ndot(n0, hs)
    out = {}
    fopts = {}
    for k, th in enumerate(THETAS):
        rho = proj(vecs[k])
        f_diff = ndot(n0 - unit_dir(th, a_axis, b_axis), hs)
        res = connes_distance(hs, rho0, rho, [("linear_n0_dot_h", f0), ("linear_diff_dot_h", f_diff)])
        connes_checks("Connes theta=" + THETA_LABELS[k], res)
        fopts[THETA_LABELS[k]] = res["_f_opt"]
        entry = public(res)
        if k == 0:
            _check(res["best_source"] == "identical_states" and res["d_upper_certified"] == 0.0, "theta = 0 must be the identical-state case")
            entry.update({"d_lin_n0": 0.0, "d_lin_diff": 0.0})
            out[THETA_LABELS[k]] = entry
            continue
        d_lin = res["candidates"].get("linear_n0_dot_h", 0.0)
        d_lin2 = res["candidates"].get("linear_diff_dot_h", 0.0)
        _check(res["d_D"] >= d_lin - 1e-10 and res["d_D"] >= d_lin2 - 1e-10, "Connes distance below linear-coordinate bound")
        _check(res["d_upper_certified"] >= max(d_lin, d_lin2) - 1e-10, "dual certificate below linear-coordinate bound")
        entry.update({"d_lin_n0": d_lin, "d_lin_diff": d_lin2})
        out[THETA_LABELS[k]] = entry
    ds = [out[lab]["d_D"] for lab in THETA_LABELS]
    ups = [out[lab]["d_upper_certified"] for lab in THETA_LABELS]
    _check(all(ds[i + 1] > ds[i] + 1e-9 for i in range(len(ds) - 1)), "Connes distance not strictly increasing in theta: %s" % ds)
    _check(all(ups[i] < ds[i + 1] for i in range(len(ds) - 1)),
           "certified intervals not strictly ordered (upper(k) >= lower(k+1)): %s / %s" % (ups, ds))
    return out, ds, ups, fopts


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    t_all = time.perf_counter()
    timings = {}
    s0 = np.zeros(SPIN_DIM, dtype=complex)
    s0[0] = 1.0
    results = {
        "script": SCRIPT_NAME,
        "paper": "Paper XXIII (Part III, Monograph 3)",
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "thread_env": {k: os.environ.get(k, "") for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
        },
        "coverage_matrix": COVERAGE_MATRIX,
        "conventions": {
            "connes_gap_tolerances": {
                "early_stop_target": CONNES_GAP_EARLY_STOP,
                "reporting_target": CONNES_GAP_TARGET,
                "hard_check_max": CONNES_GAP_MAX,
                "meaning": "barrier stops once certified gap < early_stop_target; certified_gap_below_target_1e-7 is recorded per solve; every solve must satisfy 0 <= gap < hard_check_max",
            },
            "connes_certificate_type": CERT_LABEL,
            "key_glossary": {
                "*_grid / *_sampled_grid": "maximum over the sampled time grid only",
                "P_max_pi, t_peak_*, P_at_late_peak": "continuous-time refined maxima (root of the exact dP/dt, or bounded scalar fallback, method recorded)",
                "t_rise / t_LR": "linear-interpolated threshold crossing on the sampled grid",
            },
            "speed_bound_hypotheses": "P_0, P_1 orthogonal projectors (P_0 P_1 = 0, so [P_0, P_1] = 0 and [pi(P_0), pi(P_1)] = 0)",
            "gammas": "gamma^1..4 = (sx x I2, sy x I2, sz x sx, sz x sy), gamma_5 = sz x sz, Gamma^mu = i gamma^mu gamma_5",
            "dirac_operator": "D_K = sum_mu Gamma^mu x (h_mu x I_N - I_N x h_mu^T) on C^4 x M_N(C), row-major vec(X), index (s, i, j)",
            "representation": "pi(a) = I_4 x a x I_N (left multiplication)",
            "evolution": "psi(t) = exp(-i t D_K) psi(0); pi(a)(t) = exp(+i t D_K) pi(a) exp(-i t D_K)",
            "fuzzy_s2": "Paper XXII normalization h_a = r J_a with raw spin-j generators (sum_a h_a^2 = r^2 j(j+1) I_N), h_4 = 0, r = 1.0; spec(D_K) integer",
            "fuzzy_s2_note": "The Casimir-normalized choice sum_a h_a^2 = r^2 I_N rescales every time by sqrt(j(j+1)) (D_K linear in h)",
            "great_circle_s2": "plane (h_3, h_1): n_theta = cos(theta) e_3 + sin(theta) e_1; P_0 = |j, m=j><j, m=j|",
            "coherent_projector": "P_theta = |n_theta><n_theta|, unique top eigenvector of n_theta . h (guarded by top_eigen_gap > 1e-3; theta = pi/2 on Kramers-axis b = 3 planes has a numerical Kramers doublet and is excluded from rank-1 front sets); theta = pi uses bottom eigenvector of e_a . h",
            "initial_spinor": "s_0 = e_0 = [1,0,0,0]^T (a gamma_5 = +1 and -i Gamma^1 Gamma^2 = sz x I_2 = +1 eigenvector); Phase III fixed-spinor densities use the oriented principal-Gram frame convention (argmax_|o_{mu,k}| entry > 0 per column), with spin-averaged O(2)-invariance verified separately",
            "initial_state": "psi(0) = s_0 x vec(P_0), ||psi(0)|| = 1",
            "causal_commutator": "C(t; theta) = ||[exp(itD) pi(P_0) exp(-itD), pi(P_theta)]||_op = max_k c_k sqrt(1 - c_k^2) (Halmos), evaluated in the stable form ||(Y - U M) M^+||",
            "phase_iii_time_unit": "Phase III h rescaled by 1/r_eff with r_eff = sqrt(Tr(sum h^2)/N / (j(j+1))) (S^2_N-equivalent Casimir); raw time = t / r_eff",
            "front_definition": "t_rise / t_LR = first linear-interpolated crossing of threshold 0.10, for target angles whose t = 0 value is below 0.05",
            "zero_tolerance_rule": "exact-zero identities checked at 1e-13 (N x N or exact t = 0 quantities) or at the dense-eigh floor "
            + EIGH_FLOOR_RULE + " for quantities propagated through exp(+/- i t D_K); measured values and strict < 1e-14 flags are recorded",
        },
    }

    # -----------------------------------------------------------------------
    # Basic identities
    # -----------------------------------------------------------------------
    print("=== Basic identities: Hermiticity, unitarity, exact [D_K, pi(a)] reduction ===")
    sec = time.perf_counter()
    S2SYS = {n: DiracSystem(fuzzy_s2(n)) for n in (6, 8, 12)}
    rng_id = np.random.default_rng(2312001)
    id_rows = {}
    id_cfgs = [
        ("fuzzy_S2_6", S2SYS[6]),
        ("random_noncommuting_N6", DiracSystem(random_herm4(6, 2312002))),
        ("phaseI_rotated_N6", DiracSystem(phase_one_config(6, 2312003, True)[0])),
    ]
    for label, sysm in id_cfgs:
        n = sysm.n
        _check(sysm.herm_err < 1e-14, label + ": D_K not Hermitian (%.3e)" % sysm.herm_err)
        w_t = sysm.V @ (np.exp(-1j * 1.7 * sysm.E)[:, None] * sysm.Vh)
        u_err = opnorm(w_t.conj().T @ w_t - np.eye(sysm.dim))
        _check(u_err < max(1e-12, eigh_floor(sysm, 1.7)), label + ": exp(-itD) not unitary (%.3e)" % u_err)
        max_mat, max_nrm = 0.0, 0.0
        for _ in range(3):
            a = rng_id.standard_normal((n, n)) + 1j * rng_id.standard_normal((n, n))
            pa = pi_rep(a)
            full = sysm.D @ pa - pa @ sysm.D
            red = reduced_commutator(sysm.hs, a)
            n_full = opnorm(full)
            n_red = opnorm(red)
            mat_err = opnorm(full - np.kron(red, np.eye(n)))
            _check(mat_err < 1e-12 * max(1.0, n_full), label + ": [D, pi(a)] != (sum Gamma x [h, a]) x I_N")
            _check(abs(n_full - n_red) < 1e-13 * max(1.0, n_full), label + ": operator-norm reduction failed")
            max_mat = max(max_mat, mat_err)
            max_nrm = max(max_nrm, abs(n_full - n_red))
        id_rows[label] = {
            "N": n,
            "hermiticity_err_frobenius": sysm.herm_err,
            "unitarity_err_t1p7": u_err,
            "max_commutator_matrix_identity_err": max_mat,
            "max_abs_opnorm_diff_full_vs_reduced": max_nrm,
        }
        print("  %-24s ||D-D^+|| <= %s, unitarity err <= %s, ||[D,pi(a)]|| full-vs-reduced diff <= %s" % (
            label, fmt_up(sysm.herm_err), fmt_up(u_err), fmt_up(max_nrm)))
    for n in (6, 8, 12):
        e = S2SYS[n].E
        int_err = float(np.max(np.abs(e - np.round(e))))
        ker = int(np.sum(np.abs(e) < 1e-10))
        _check(int_err < 1e-11 and ker == 4, "S^2_%d spectrum not integer with ker 4: err=%.2e ker=%d" % (n, int_err, ker))
        cas = sum(h @ h for h in S2SYS[n].hs[:3])
        j = 0.5 * (n - 1)
        cas_err = opnorm(cas - (S2_R ** 2) * j * (j + 1) * np.eye(n))
        _check(cas_err < 1e-12, "S^2_%d Casimir mismatch" % n)
        id_rows["fuzzy_S2_%d_spectrum" % n] = {"max_dist_to_integer": int_err, "ker_DK": ker, "casimir_err": cas_err, "D_K_norm": S2SYS[n].norm}
    results["basic_identities"] = id_rows
    timings["basic_identities"] = time.perf_counter() - sec

    # -----------------------------------------------------------------------
    # Theorem 5.1 (i): exact commuting causal freeze-out (Phase I)
    # -----------------------------------------------------------------------
    print("=== Theorem 5.1(i): exact commuting causal freeze-out (Phase I, N = 6, 8) ===")
    sec = time.perf_counter()
    freeze = {}
    phase1_cmax_global = 0.0
    for n, seed in ((6, 5101), (8, 5102)):
        for rotate in (False, True):
            label = "N%d_%s" % (n, "rotated" if rotate else "diagonal")
            hs, vecs, pts = phase_one_config(n, seed, rotate)
            dmin = min(float(la.norm(pts[i] - pts[k])) for i in range(n) for k in range(i + 1, n))
            _check(dmin > 1e-3, label + ": Phase I points not distinct")
            sysm = DiracSystem(hs)
            _check(sysm.herm_err < 1e-14, label + ": D_K not Hermitian")
            projs = [proj(v) for v in vecs]
            comm_h = max(opnorm(h @ p - p @ h) for h in sysm.hs for p in projs)
            idem = max(opnorm(p @ p - p) for p in projs)
            orth = max(opnorm(projs[i] @ projs[k]) for i in range(n) for k in range(n) if i != k)
            rank_err = max(abs(float(np.trace(p).real) - 1.0) for p in projs)
            _check(comm_h < ZERO_FLOOR and idem < ZERO_FLOOR and orth < ZERO_FLOOR and rank_err < ZERO_FLOOR,
                   label + ": spectral projector checks failed (%.2e, %.2e, %.2e, %.2e)" % (comm_h, idem, orth, rank_err))
            lip_full = max(opnorm(sysm.D @ pi_rep(p) - pi_rep(p) @ sysm.D) for p in projs)
            lip_red = max(lipschitz(sysm.hs, p) for p in projs)
            _check(lip_full < ZERO_FLOOR and lip_red < ZERO_FLOOR, label + ": [D_K, pi(P_i)] != 0 (%.2e, %.2e)" % (lip_full, lip_red))
            cmax_t = {}
            dens_max = 0.0
            strict_ok = True
            for i in range(n):
                vi = isometry(vecs[i], n)
                yb = sysm.Vh @ vi
                psi0 = np.kron(s0, projs[i].reshape(-1)) / la.norm(projs[i])
                psi_t = sysm.schrod_grid(psi0, TS_FREEZE)
                for k, t in enumerate(TS_FREEZE):
                    y = sysm.V @ (np.exp(1j * t * sysm.E)[:, None] * yb)
                    for jdx in range(n):
                        if jdx == i:
                            continue
                        cval = comm_norm_from_range(y, vecs[jdx], n)[0]
                        cmax_t[t] = max(cmax_t.get(t, 0.0), cval)
                        dval = float(left_density(psi_t[:, k:k + 1], vecs[jdx], n)[0])
                        dens_max = max(dens_max, dval)
            tol_t = {}
            for t in TS_FREEZE:
                tol = eigh_floor(sysm, t)
                tol_t[t] = tol
                _check(cmax_t[t] < tol, label + ": causal commutator nonzero at t=%g (%.3e >= floor %.3e)" % (t, cmax_t[t], tol))
                if cmax_t[t] >= 1e-14:
                    strict_ok = False
            _check(dens_max < ZERO_FLOOR, label + ": transition density nonzero (%.3e)" % dens_max)
            phase1_cmax_global = max(phase1_cmax_global, max(cmax_t.values()))
            freeze[label] = {
                "N": n,
                "seed": seed,
                "min_point_separation_on_S3": dmin,
                "max_comm_h_mu_P_i": comm_h,
                "max_projector_idempotency_err": idem,
                "max_projector_orthogonality_err": orth,
                "max_DK_commutator_full_space": lip_full,
                "max_DK_commutator_reduced": lip_red,
                "DK_commutator_strict_below_1e-14": bool(lip_full < 1e-14 and lip_red < 1e-14),
                "max_causal_commutator_by_t": {"%g" % t: cmax_t[t] for t in TS_FREEZE},
                "causal_commutator_tolerance_by_t": {"%g" % t: tol_t[t] for t in TS_FREEZE},
                "causal_commutator_strict_below_1e-14_all_t": bool(strict_ok),
                "commutator_tolerance_rule": EIGH_FLOOR_RULE + " (dense eigh / unitary-propagation roundoff floor)",
                "max_transition_density": dens_max,
                "transition_density_strict_below_1e-14": bool(dens_max < 1e-14),
                "D_K_norm": sysm.norm,
                "dim_H": sysm.dim,
            }
            print("  %-12s ||[D,pi(P_i)]|| <= %s, max_t C <= %s (floor at t=10: %.1e), max transition density <= %s, strict<1e-14: %s" % (
                label, fmt_up(lip_full), fmt_up(max(cmax_t.values())), tol_t[TS_FREEZE[-1]], fmt_up(dens_max), "yes" if strict_ok else "no"))
    timings["theorem_5_1a_freeze_out"] = time.perf_counter() - sec

    # -----------------------------------------------------------------------
    # Theorem 5.1 (ii): short-time Lipschitz commutator bound & S^2_N ladder-nilpotency bound
    # -----------------------------------------------------------------------
    print("=== Theorem 5.1(ii): short-time Lipschitz bound C(t) <= min(1/2, |t| L_D(P_0)) & S^2_N (2 Delta_m - 1) nilpotency bound ===")
    sec = time.perf_counter()
    # Verify Clifford ladder algebra: Gamma_pm = (Gamma^1 +/- i Gamma^2)/2, Gamma_pm^2 = 0, {Gamma_+, Gamma_-} = I_4,
    # {Gamma^3, Gamma_pm} = 0, and -i Gamma^1 Gamma^2 = sz x I_2.
    Gp_lad = 0.5 * (AXIALS[0] + 1j * AXIALS[1])
    Gm_lad = 0.5 * (AXIALS[0] - 1j * AXIALS[1])
    horiz_spin = -1j * AXIALS[0] @ AXIALS[1]
    _check(opnorm(Gp_lad @ Gp_lad) < 1e-15 and opnorm(Gm_lad @ Gm_lad) < 1e-15, "Gamma_pm^2 != 0")
    _check(opnorm(Gp_lad @ Gm_lad + Gm_lad @ Gp_lad - np.eye(SPIN_DIM)) < 1e-15, "{Gamma_+, Gamma_-} != I_4")
    _check(opnorm(AXIALS[2] @ Gp_lad + Gp_lad @ AXIALS[2]) < 1e-15
           and opnorm(AXIALS[2] @ Gm_lad + Gm_lad @ AXIALS[2]) < 1e-15, "{Gamma^3, Gamma_pm} != 0")
    _check(opnorm(horiz_spin - np.kron(sz, I2)) < 1e-15, "-i Gamma^1 Gamma^2 != sz x I_2")

    bound_out = {}
    ts_all = sorted(set(TS_BOUND + TS_SCALING))
    bound_cfgs = [
        ("fuzzy_S2_6", S2SYS[6], 2),
        ("fuzzy_S2_8", S2SYS[8], 2),
        ("random_noncommuting_N6", DiracSystem(random_herm4(6, 5103)), 0),
    ]
    for label, sysm, ax in bound_cfgs:
        n = sysm.n
        ev, u = la.eigh(herm(sysm.hs[ax]))
        v_top, v_next, v_bot = fix_phase(u[:, -1]), fix_phase(u[:, -2]), fix_phase(u[:, 0])
        _check(abs(np.vdot(v_top, v_next)) < 1e-13 and abs(np.vdot(v_top, v_bot)) < 1e-13, label + ": projectors not orthogonal")
        for v1 in (v_next, v_bot):
            p_a, p_b = proj(v_top), proj(v1)
            _check(opnorm(p_a @ p_b) < 1e-13 and opnorm(p_a @ p_b - p_b @ p_a) < 1e-13, label + ": hypothesis P_0 P_1 = 0 / [P_0, P_1] = 0 violated")
        p0 = proj(v_top)
        l0 = lipschitz(sysm.hs, p0)
        _check(l0 > 1e-8, label + ": L_D(P_0) vanishes")
        t_vac_lip = 1.0 / (2.0 * l0)
        cs = lr_grid(sysm, v_top, [v_next, v_bot], ts_all)
        rows = {}
        for pidx, pname in enumerate(("adjacent", "antipodal")):
            ratios = {}
            for k, t in enumerate(ts_all):
                cval = float(cs[pidx, k])
                _check(cval <= t * l0 + 1e-12, label + " " + pname + ": Lipschitz bound |t| L_D violated at t=%g" % t)
                _check(cval <= 0.5 + 1e-12, label + " " + pname + ": C(t) exceeds 1/2")
                ratios["%g" % t] = {
                    "C": cval,
                    "lipschitz_bound_tL": t * l0,
                    "capped_lipschitz_bound": min(0.5, t * l0),
                    "lipschitz_bound_vacuous": bool(t >= t_vac_lip),
                    "ratio_C_over_tL": cval / (t * l0),
                }
            rows[pname] = ratios
        r_adj_sharp = rows["adjacent"]["%g" % 1e-4]["ratio_C_over_tL"]
        r_anti_sharp = rows["antipodal"]["%g" % 1e-4]["ratio_C_over_tL"]
        _check(r_adj_sharp > 0.02, label + ": adjacent projectors show no first-order turn-on (ratio %.3e)" % r_adj_sharp)
        entry = {
            "N": n,
            "axis_index": ax,
            "L_D_P0": l0,
            "lipschitz_vacuity_threshold_1_over_2L": t_vac_lip,
            "pairs": rows,
            "short_time_ratio_adjacent_vs_tL_t1e-4": r_adj_sharp,
            "short_time_ratio_antipodal_vs_tL_t1e-4": r_anti_sharp,
        }
        if label.startswith("fuzzy"):
            _check(abs(l0 - math.sqrt(n - 1)) < 1e-13, label + ": L_D(|j><j|) != sqrt(N-1)")
            _check(abs(sysm.norm - float(n)) < 1e-12, label + ": ||D_K[S^2_N]|| != N (got %.15g)" % sysm.norm)
            _check(abs(r_adj_sharp - 1.0) < 1e-3,
                   label + ": sharp bound |t| L not saturated by adjacent projectors (ratio %.6f)" % r_adj_sharp)
            _check(r_anti_sharp < 1e-6, label + ": antipodal projectors turn on at first order (ratio %.3e)" % r_anti_sharp)
            # Verify exact ladder decomposition Gamma^1 ad_{J_1} + Gamma^2 ad_{J_2} = Gamma_+ ad_{J_-} + Gamma_- ad_{J_+}
            J_s2 = su2_gens(n)
            Jp_m = J_s2[0] + 1j * J_s2[1]
            Jm_m = J_s2[0] - 1j * J_s2[1]
            lad_lhs = np.kron(AXIALS[0], left_op(J_s2[0]) - right_op(J_s2[0])) + np.kron(AXIALS[1], left_op(J_s2[1]) - right_op(J_s2[1]))
            lad_rhs = np.kron(Gp_lad, left_op(Jm_m) - right_op(Jm_m)) + np.kron(Gm_lad, left_op(Jp_m) - right_op(Jp_m))
            lad_err = opnorm(lad_lhs - lad_rhs)
            _check(lad_err < 1e-13, label + ": ladder decomposition failed (%.2e)" % lad_err)

            # Verify exact (2 Delta_m - 1) nilpotency and Taylor remainder bound across ALL separations Delta_m = 1..N-1.
            # Notice J_3 = diag(j, j-1, ..., -j) so basis vector e_dm has m = j - dm (Delta_m = dm).
            u_j3 = [np.eye(n, dtype=complex)[:, idx] for idx in range(n)]
            iso_0 = isometry(u_j3[0], n)
            k_max = 2 * n - 3
            dk_pow_iso0 = [iso_0]
            cur = iso_0
            for _k in range(1, k_max + 1):
                cur = sysm.D @ cur
                dk_pow_iso0.append(cur)
            cs_all_dm = lr_grid(sysm, u_j3[0], u_j3[1:], ts_all)
            nilp_by_dm = {}
            for dm in range(1, n):
                K_ord = 2 * dm - 1
                max_below = 0.0
                for k_ord in range(0, K_ord):
                    blk = left_contract(dk_pow_iso0[k_ord], u_j3[dm], n)
                    # Scale tolerance by N^{k_ord} to account for fp64 accumulation in D_K^{k_ord}
                    nrm_blk = opnorm(blk)
                    _check(nrm_blk <= 1e-12 * (float(n) ** max(k_ord, 1)),
                           "%s dm=%d k=%d: pi(P_dm) D_K^k pi(P_0) != 0 (%.3e)" % (label, dm, k_ord, nrm_blk))
                    max_below = max(max_below, nrm_blk)
                lead_norm = opnorm(left_contract(dk_pow_iso0[K_ord], u_j3[dm], n))
                _check(lead_norm > 1e-6, "%s dm=%d: leading order K=%d vanishes (%.3e)" % (label, dm, K_ord, lead_norm))
                # Verify C_{0,dm}(t) <= ||pi(P_dm) exp(itD_K) pi(P_0)|| <= (N |t|)^K / K! at all sampled times
                max_ratio_to_bound = 0.0
                for tidx, t in enumerate(ts_all):
                    c_dm_t = float(cs_all_dm[dm - 1, tidx])
                    y_t = sysm.heis_range(iso_0, t)
                    trans_norm = opnorm(left_contract(y_t, u_j3[dm], n))
                    mon_bnd = ((float(n) * t) ** K_ord) / float(math.factorial(K_ord))
                    _check(c_dm_t <= trans_norm + 1e-13, "%s dm=%d t=%g: Halmos C > ||P_dm e^{itD} P_0||" % (label, dm, t))
                    _check(trans_norm <= mon_bnd + 1e-12,
                           "%s dm=%d t=%g: ||P_dm e^{itD} P_0|| = %.4e exceeds (Nt)^K/K! = %.4e" % (label, dm, t, trans_norm, mon_bnd))
                    if mon_bnd >= 1e-10 and t <= 0.6:
                        max_ratio_to_bound = max(max_ratio_to_bound, c_dm_t / mon_bnd)
                t_vac_nilp = ((0.5 * float(math.factorial(K_ord))) ** (1.0 / K_ord)) / float(n)
                nilp_by_dm["Delta_m=%d" % dm] = {
                    "order_K_eq_2Delta_m_minus_1": K_ord,
                    "max_opnorm_k_lt_K": max_below,
                    "leading_opnorm_at_K": lead_norm,
                    "non_vacuity_threshold_t": t_vac_nilp,
                    "max_ratio_C_over_taylor_bound_above_1e-10_t_le_0p6": max_ratio_to_bound,
                }
            # Exact closed-form antipodal leading norm: (N-1)! (N-2)! sqrt(N-1)
            K_anti = 2 * n - 3
            lead_anti_num = nilp_by_dm["Delta_m=%d" % (n - 1)]["leading_opnorm_at_K"]
            lead_anti_exact = float(math.factorial(n - 1) * math.factorial(n - 2)) * math.sqrt(float(n - 1))
            lead_rel_err = abs(lead_anti_num - lead_anti_exact) / lead_anti_exact
            _check(lead_rel_err < 1e-12, "%s: antipodal leading norm %.15g != exact %.15g" % (label, lead_anti_num, lead_anti_exact))

            anti_vals = [float(cs[1, ts_all.index(t)]) for t in TS_SCALING]
            slopes = loglog_slopes(TS_SCALING, anti_vals)
            valid = [s for s in slopes if s["slope"] is not None]
            _check(len(valid) >= 1, label + ": no resolvable antipodal scaling pair")
            _check(valid[0]["slope"] >= (n - 1) and valid[0]["slope"] <= K_anti + 0.2,
                   label + ": antipodal finite-t secant slope %.2f outside [N-1, 2N-3]" % valid[0]["slope"])
            entry["ladder_nilpotency_and_distance_bound"] = {
                "D_K_opnorm_exact_N": sysm.norm,
                "ladder_decomposition_err": lad_err,
                "by_Delta_m": nilp_by_dm,
                "antipodal_order_2N_minus_3": K_anti,
                "antipodal_leading_opnorm_numeric": lead_anti_num,
                "antipodal_leading_opnorm_exact_formula": "(N-1)! (N-2)! sqrt(N-1)",
                "antipodal_leading_opnorm_exact": lead_anti_exact,
                "antipodal_leading_opnorm_rel_err": lead_rel_err,
                "antipodal_non_vacuity_threshold_t": nilp_by_dm["Delta_m=%d" % (n - 1)]["non_vacuity_threshold_t"],
            }
            entry["antipodal_small_t_scaling"] = {
                "t": TS_SCALING,
                "C_t_pi": anti_vals,
                "lipschitz_bound_tL": [t * l0 for t in TS_SCALING],
                "ladder_taylor_bound_Nt_pow_2N_minus_3_over_fact": [
                    ((float(n) * t) ** K_anti) / float(math.factorial(K_anti)) for t in TS_SCALING
                ],
                "loglog_secant_slopes_finite_t": slopes,
                "first_resolved_finite_t_pair": valid[0],
                "first_resolved_slope": valid[0]["slope"],
                "first_resolved_slope_note": "finite-t two-point log-log secant slope (above 1e-10 floor), not an asymptotic fit; proved exact t -> 0 order is 2N - 3",
                "proved_exact_asymptotic_order_2N_minus_3": K_anti,
            }
            print("  %-24s L=%.4f (vacuous t>=%.3f), C/(tL) at 1e-4: adj=%.6f anti=%.1e; proved K=2N-3=%d (lead err %.1e, non-vacuous t<%.3f, finite-t slope %.2f on [%g,%g])" % (
                label, l0, t_vac_lip, r_adj_sharp, r_anti_sharp, K_anti, lead_rel_err,
                nilp_by_dm["Delta_m=%d" % (n - 1)]["non_vacuity_threshold_t"],
                valid[0]["slope"], valid[0]["t1"], valid[0]["t2"]))
        else:
            print("  %-24s L=%.4f (vacuous t>=%.3f), C/(tL) at t=1e-4: adjacent=%.4f antipodal=%.4f" % (
                label, l0, t_vac_lip, r_adj_sharp, r_anti_sharp))
        bound_out[label] = entry
    results["theorem_5_1_causal_freeze_out_and_speed_bound"] = {
        "phase_I_commuting_freeze_out": freeze,
        "phase_I_max_causal_commutator": phase1_cmax_global,
        "short_time_and_nilpotency_bounds": bound_out,
        "bound_hypotheses": "P_0, P_1 orthogonal projectors: P_0 P_1 = 0 (hence [P_0, P_1] = 0 and [pi(P_0), pi(P_1)] = 0); checked numerically",
        "bound_statement": "Universal short-time Lipschitz bound C(t) <= min(1/2, |t| L_D(P_0)) (P_1-independent, vacuous for |t| >= 1/(2 L_D(P_0))); "
                           "on S^2_N for J_3 eigenprojectors with Delta_m = |m - m'| >= 1, pi(P_{m'}) D_K^k pi(P_m) = 0 for k < 2 Delta_m - 1 and "
                           "C_{m,m'}(t) <= min(1/2, (r N |t|)^{2 Delta_m - 1} / (2 Delta_m - 1)!)",
        "sharp_bound_proof": "A(t) = exp(itD) pi(P_0) exp(-itD), B = pi(P_1): [A(0), B] = 0, ||A(t) - A(0)|| <= |t| ||[D, pi(P_0)]|| = |t| L_D(P_0); "
                             "[A(t), B] = [A(t) - A(0), B - I/2] and ||B - I/2|| = 1/2 give C(t) <= 2 (1/2) |t| L_D(P_0)",
        "sharp_bound_saturation": "adjacent J_3 eigenprojectors on S^2_6, S^2_8: C(t)/(|t| L) = 1 within 1e-3 at t = 1e-4",
    }
    timings["theorem_5_1_ii_commutator_bounds"] = time.perf_counter() - sec

    # -----------------------------------------------------------------------
    # Lemma 5.2 & Numerical Result 5.3 (1): fuzzy S^2_N fronts, focusing, Connes
    # -----------------------------------------------------------------------
    print("=== Lemma 5.2 & Numerical Result 5.3(1): fuzzy S^2_N propagation fronts, antipodal focusing, Connes distance ===")
    sec = time.perf_counter()
    s2_out = {}
    s2_store = {}
    for n in (6, 8, 12):
        sysm = S2SYS[n]
        vecs, gaps = coherent_vectors(sysm.hs, 2, 0)
        _check(min(gaps) > TOP_EIGEN_GAP_MIN, "S^2_%d: coherent target projector top_eigen_gap %.3e <= %.1e" % (n, min(gaps), TOP_EIGEN_GAP_MIN))
        ov_err = max(abs(abs(complex(np.vdot(vecs[k], vecs[0]))) ** 2 - math.cos(THETAS[k] / 2.0) ** (2 * (n - 1))) for k in range(len(THETAS)))
        _check(ov_err < 1e-12, "S^2_%d coherent-state overlap formula failed (%.2e)" % (n, ov_err))
        rho0 = proj(vecs[0])
        psi0 = np.kron(s0, rho0.reshape(-1))
        psi = sysm.schrod_grid(psi0, T_GRID)
        norm_err = float(np.max(np.abs(np.linalg.norm(psi, axis=0) - 1.0)))
        _check(norm_err < max(1e-12, eigh_floor(sysm, T_GRID[-1])), "S^2_%d norm not conserved (%.3e)" % (n, norm_err))
        curves = [left_density(psi, v, n) for v in vecs]
        tool_pi = DensityTool(sysm, psi0, vecs[-1])
        mask = np.where(T_GRID <= math.pi + 1e-12)[0]
        k_e = int(mask[np.argmax(curves[-1][mask])])
        lo, hi = grid_bracket(T_GRID, k_e)
        t_e, p_e, meth_e = refine_peak(tool_pi, lo, hi)
        t_l, p_l, meth_l = refine_peak(tool_pi, 2.0 * math.pi - hi, 2.0 * math.pi - lo)
        _check(abs(t_e + t_l - 2.0 * math.pi) < 1e-8 and abs(p_e - p_l) < 1e-10, "S^2_%d time-reflection symmetry of peaks failed" % n)
        tool_0 = DensityTool(sysm, psi0, vecs[0])
        revival = tool_0.value(2.0 * math.pi)
        _check(abs(revival - 1.0) < 1e-10, "S^2_%d exact 2pi revival failed (%.3e)" % (n, revival))
        refl = max(abs(tool_pi.value(float(t)) - tool_pi.value(2.0 * math.pi - float(t))) for t in T_GRID[1::10])
        _check(refl < 1e-10, "S^2_%d chiral time-reflection P(t) = P(2pi - t) failed" % n)
        k_g = int(np.argmax(curves[-1]))
        per_theta = {}
        for k, lab in enumerate(THETA_LABELS):
            kk = int(np.argmax(curves[k][1:])) + 1
            per_theta[lab] = {"P_t0": float(curves[k][0]), "P_max_grid_t_gt_0": float(curves[k][kk]), "t_at_max_grid": float(T_GRID[kk]), "top_eigen_gap": gaps[k]}
        rows, defined, mono = front_analysis(T_GRID, curves, P_FRONT_THRESHOLD)
        _check(len(defined) >= 3 and defined[-1][2] == "pi", "S^2_%d: too few resolved arrival times %s" % (n, defined))
        _check(mono, "S^2_%d: t_rise not strictly increasing in theta: %s" % (n, defined))
        _check(0.0 < p_e <= 1.0 + 1e-12, "S^2_%d: invalid focusing probability" % n)
        if n in (8, 12):
            _check(0.45 <= p_e <= 0.75, "S^2_%d: antipodal P_max=%.4f outside target band [0.45, 0.75]" % (n, p_e))
            _check(3.30 <= t_l <= 3.90, "S^2_%d: antipodal t_peak=%.4f outside target band [3.30, 3.90]" % (n, t_l))
        spin_rows = {}
        spin_curves = []
        for sidx in range(SPIN_DIM):
            sv = np.zeros(SPIN_DIM, dtype=complex)
            sv[sidx] = 1.0
            psi0_s = np.kron(sv, rho0.reshape(-1))
            ps = sysm.schrod_grid(psi0_s, T_GRID)
            cpi = left_density(ps, vecs[-1], n)
            spin_curves.append(cpi)
            kk = int(np.argmax(cpi))
            tool_s = DensityTool(sysm, psi0_s, vecs[-1])
            lo_s, hi_s = grid_bracket(T_GRID, kk)
            t_ref_s, p_ref_s, meth_s = refine_peak(tool_s, lo_s, hi_s)
            spin_rows["e%d" % sidx] = {
                "P_max_grid": float(cpi[kk]),
                "t_at_max_grid": float(T_GRID[kk]),
                "P_max_refined": p_ref_s,
                "t_at_max_refined": t_ref_s,
                "refine_method": meth_s,
                "gamma5_eigenvalue": float(np.real(g5[sidx, sidx])),
                "horiz_spin_minus_i_Gamma1_Gamma2_eigenvalue": float(np.real(horiz_spin[sidx, sidx])),
            }
        avg = np.mean(np.array(spin_curves), axis=0)
        kk = int(np.argmax(avg))
        spin_rows["spin_averaged_I4_over_4"] = {
            "P_max_grid": float(avg[kk]),
            "t_at_max_grid": float(T_GRID[kk]),
            "class_splitting_operator": "-i Gamma^1 Gamma^2 = sz x I_2 (eigenvalues +1,+1,-1,-1 on e0..e3; NOT gamma_5 = +1,-1,-1,+1)",
        }
        spin_spread = float(np.max(np.abs(np.array(spin_curves) - spin_curves[0][None, :])))
        s2_store[n] = {"sys": sysm, "vecs": vecs, "psi0": psi0, "t_e": t_e, "t_l": t_l, "p_e": p_e, "br_e": (lo, hi), "curves": curves}
        entry = {
            "N": n,
            "dim_H": sysm.dim,
            "antipodal_focusing": {
                "P_max_pi": p_e,
                "t_peak_pi_late": t_l,
                "t_peak_pi_early": t_e,
                "P_at_late_peak": p_l,
                "refine_methods": [meth_e, meth_l],
                "note": "P(t; theta) = P(2 pi - t; theta) exactly (integer spectrum + gamma_5 chiral symmetry), so peaks come in mirror pairs about t = pi",
                "P_max_pi_is": "continuous-time refined maximum (root of exact dP/dt)",
                "P_max_pi_sampled_grid": float(curves[-1][k_g]),
                "t_at_P_max_pi_sampled_grid": float(T_GRID[k_g]),
                "P_at_t_pi": tool_pi.value(math.pi),
            },
            "exact_revival_P_2pi_theta0": revival,
            "exact_revival_abs_err": abs(revival - 1.0),
            "time_reflection_max_err": refl,
            "per_theta": per_theta,
            "t_rise_threshold": P_FRONT_THRESHOLD,
            "t_rise": rows,
            "t_rise_monotone": mono,
            "spinor_dependence_theta_pi": spin_rows,
            "spinor_max_abs_curve_spread_vs_e0": spin_spread,
            "P_t_pi_curve_dt0p1": {"t": [float(x) for x in T_GRID[::4]], "P": [float(x) for x in curves[-1][::4]]},
        }
        print("  S^2_%-2d P_max(pi)=%.4f at t=%.4f (mirror %.4f), revival err <= %s, t_rise=%s" % (
            n, p_e, t_l, t_e, fmt_up(abs(revival - 1.0)), ", ".join("%s:%.3f" % (d[2], d[1]) for d in defined)))
        s2_out["N%d" % n] = entry

    # Heisenberg causal commutator on S^2_6, S^2_8
    lr_out = {}
    lr_store = {}
    for n in (6, 8):
        st = s2_store[n]
        sysm, vecs = st["sys"], st["vecs"]
        cs = lr_grid(sysm, vecs[0], vecs[1:], T_GRID)
        curves = [np.zeros(len(T_GRID))] + [cs[k] for k in range(cs.shape[0])]
        c_pi = cs[-1]
        _check(float(np.max(cs)) <= 0.5 + 1e-12, "S^2_%d: C(t) exceeds 1/2" % n)
        _check(float(c_pi[0]) < ZERO_FLOOR, "S^2_%d: C(0; pi) nonzero (%.3e)" % (n, float(c_pi[0])))
        c0_err = max(abs(float(cs[k - 1][0]) - abs(complex(np.vdot(vecs[k], vecs[0]))) * math.sqrt(max(0.0, 1.0 - abs(complex(np.vdot(vecs[k], vecs[0]))) ** 2))) for k in range(1, len(THETAS)))
        _check(c0_err < 1e-12, "S^2_%d: C(0; theta) != c sqrt(1 - c^2)" % n)
        early = float(np.max(c_pi[T_GRID <= 0.8 + 1e-12]))
        cmax = float(np.max(c_pi))
        _check(cmax >= 0.45, "S^2_%d: C_max(pi)=%.4f below 0.45" % (n, cmax))
        rows, defined, mono = front_analysis(T_GRID, curves, C_FRONT_THRESHOLD)
        _check(len(defined) >= 3 and defined[-1][2] == "pi", "S^2_%d: too few resolved t_LR %s" % (n, defined))
        _check(mono, "S^2_%d: t_LR not strictly increasing: %s" % (n, defined))
        lr_store[n] = early
        lr_out["N%d" % n] = {
            "C_0_pi": float(c_pi[0]),
            "C_0_theta_analytic_err": c0_err,
            "max_C_pi_t_le_0p8_sampled_grid": early,
            "C_max_pi_sampled_grid": cmax,
            "t_at_C_max_pi_sampled_grid": float(T_GRID[int(np.argmax(c_pi))]),
            "C_max_by_theta_sampled_grid": {THETA_LABELS[k]: float(np.max(cs[k - 1])) for k in range(1, len(THETAS))},
            "t_LR_threshold": C_FRONT_THRESHOLD,
            "t_LR": rows,
            "t_LR_monotone": mono,
            "C_t_curves_dt0p2": {"t": [float(x) for x in T_GRID[::8]], "by_theta": {THETA_LABELS[k]: [float(x) for x in cs[k - 1][::8]] for k in range(1, len(THETAS))}},
        }
        print("  S^2_%d LR: C(0;pi) <= %s, max_{t<=0.8} C(t;pi) <= %s, C_max(pi)=%.4f (grid), t_LR=%s" % (
            n, fmt_up(float(c_pi[0])), fmt_up(early), cmax, ", ".join("%s:%.3f" % (d[2], d[1]) for d in defined)))
    _check(lr_store[6] < 0.01, "S^2_6: C(t; pi) not suppressed below 0.01 for t <= 0.8 (%.3e)" % lr_store[6])
    _check(lr_store[8] < lr_store[6], "S^2_8 suppression not tighter than S^2_6 (%.3e vs %.3e)" % (lr_store[8], lr_store[6]))

    # Connes spectral distance on S^2_6, S^2_8
    connes_out = {}
    connes_store = {}
    connes_fopt = {}
    for n in (6, 8):
        st = s2_store[n]
        cres, ds, ups, fopts = coherent_connes_scan(st["sys"].hs, st["vecs"], 2, 0)
        connes_store[n] = cres
        connes_fopt[n] = fopts
        rise = s2_out["N%d" % n]["t_rise"]
        pairs = [(cres[lab]["d_D"], rise[lab]["t_cross"]) for lab in THETA_LABELS[1:] if rise[lab]["t_cross"] is not None]
        same_order = all((pairs[i + 1][0] > pairs[i][0]) == (pairs[i + 1][1] > pairs[i][1]) for i in range(len(pairs) - 1))
        _check(same_order, "S^2_%d: Connes distance and t_rise orderings disagree" % n)
        d_exact = closed_form_antipodal_distance(n)
        c_pi_res = cres["pi"]
        _check(c_pi_res["d_D"] <= d_exact + 1e-12 and c_pi_res["d_upper_certified"] >= d_exact - 1e-12,
               "S^2_%d: certified interval [%.15f, %.15f] does not contain closed form %.15f" % (n, c_pi_res["d_D"], c_pi_res["d_upper_certified"], d_exact))
        _check(abs(c_pi_res["d_D"] - d_exact) <= c_pi_res["certified_gap"] + 1e-12, "S^2_%d: |d_D - d_exact| exceeds certified gap" % n)
        connes_out["N%d" % n] = {
            "by_theta": cres,
            "d_D_list": ds,
            "d_upper_certified_list": ups,
            "certified_intervals_strictly_ordered": True,
            "ordering_agrees_with_t_rise": bool(same_order),
            "antipodal_closed_form": {
                "formula": "d(0, pi) = sum_{k=1}^{N-1} 1 / sqrt(k (N - k))",
                "attribution": "recovers D'Andrea-Lizzi-Varilly (2013, Prop. 4.4 / Cor. 4.5) J_3-eigenstate spectral distance via the reduction of [D_K, pi(f)] to the Grosse-Presnajder (1995) / Grosse-Klimcik-Presnajder (1997, hep-th/9507074; DLV eq. (3.6) / Prop. 3.6) fuzzy-sphere Dirac commutator",
                "d_exact_closed_form": d_exact,
                "d_D": c_pi_res["d_D"],
                "d_upper_certified": c_pi_res["d_upper_certified"],
                "abs_diff_vs_closed_form": abs(c_pi_res["d_D"] - d_exact),
                "closed_form_inside_certified_interval": bool(c_pi_res["d_D"] <= d_exact + 1e-12 and c_pi_res["d_upper_certified"] >= d_exact - 1e-12),
            },
        }
        max_gap = max(cres[lab]["certified_gap"] for lab in THETA_LABELS)
        print("  S^2_%d Connes d_D(0,theta) = %s (max certified gap <= %s, target 1e-7 met: %s, max Newton steps %d)" % (
            n, ", ".join("%.5f" % d for d in ds), fmt_up(max_gap),
            "all" if all(cres[lab].get("certified_gap_below_target_1e-7", True) for lab in THETA_LABELS) else "not all",
            max(cres[lab].get("newton_steps", 0) for lab in THETA_LABELS)))
        print("  S^2_%d closed form d(0,pi) = %.12f inside certified [%.12f, %.12f], |d_D - d_exact| <= %s" % (
            n, d_exact, c_pi_res["d_D"], c_pi_res["d_upper_certified"], fmt_up(abs(c_pi_res["d_D"] - d_exact))))
    results["numerical_result_5_3_1_fuzzy_s2_fronts"] = {
        "wavepacket_density": s2_out,
        "heisenberg_causal_commutator": lr_out,
        "connes_distance": connes_out,
        "target_bands": "P_max(pi) in [0.45, 0.75] and t_peak(pi) (late mirror peak) in [3.30, 3.90] for N = 8, 12",
    }
    timings["numerical_result_5_3_1"] = time.perf_counter() - sec

    # -----------------------------------------------------------------------
    # Numerical Result 5.3 (2): emergent Phase III four-axis crystal
    # -----------------------------------------------------------------------
    print("=== Numerical Result 5.3(2): emergent Phase III four-axis crystal (N = 6 seed 11, N = 8 seed 15) ===")
    sec = time.perf_counter()
    p3_out = {}
    p3_store = {}
    for n in (6, 8):
        hs_raw, e_min, opt_info = phase_three_config(n)
        fin = opt_info["final"]
        _check(abs(e_min - PAPER22_E_REF[n]) < 1e-3, "Phase III N=%d energy %.9f does not reproduce Paper XXII %.9f" % (n, e_min, PAPER22_E_REF[n]))
        _check(bool(np.isfinite(e_min)), "Phase III N=%d: non-finite final energy" % n)
        _check(opt_info["converged_by_success_flag"] or opt_info["converged_by_stationarity_grad_inf_lt_1e-6"],
               "Phase III N=%d: L-BFGS-B not converged (success=%s, ||grad||_inf=%.3e, message=%s)" % (
                   n, fin["success"], fin["grad_inf_recomputed"], fin["message"]))
        _check(fin["grad_inf_recomputed"] < P3_GRAD_MAX, "Phase III N=%d: ||grad E||_inf=%.3e not < %.0e" % (n, fin["grad_inf_recomputed"], P3_GRAD_MAX))
        print("  Phase III N=%d optimizer: Paper XXII recipe success=%s nit=%d ||g||_inf <= %s; final success=%s ||g||_inf <= %s ||g||_2 <= %s, polish attempts=%d, E=%.9f" % (
            n, opt_info["paper22_recipe_result"]["success"], opt_info["paper22_recipe_result"]["nit"],
            fmt_up(opt_info["paper22_recipe_result"]["grad_inf_recomputed"]), fin["success"],
            fmt_up(fin["grad_inf_recomputed"]), fmt_up(fin["grad_2_recomputed"]), len(opt_info["polish_attempts"]), e_min))
        hs_c, gram_w, rot, gram_off = principal_axes(hs_raw)
        _check(bool(np.all(gram_w > 1e-6)) and gram_w[-1] / gram_w[0] > 0.3, "Phase III N=%d Gram matrix not rank-4 isotropic-ish: %s" % (n, gram_w))
        _check(gram_off < 1e-12, "Phase III N=%d principal-axis rotation failed" % n)
        kr_cert_raw = kramers_certificate_principal_axes(hs_c)
        _check(kr_cert_raw["UK_unitarity_residual"] < 1e-12
               and kr_cert_raw["UK_skew_symmetry_residual"] < 1e-12
               and kr_cert_raw["K2_plus_I_frobenius_residual"] < 1e-12
               and kr_cert_raw["max_conjugation_residual"] < 1e-6,
               "Phase III N=%d numerical Kramers certificate failed: %s" % (n, kr_cert_raw))
        j = 0.5 * (n - 1)
        cas_mean = float(np.trace(sum(h @ h for h in hs_c)).real) / n
        r_eff = math.sqrt(cas_mean / (j * (j + 1)))
        hs_r = [h / r_eff for h in hs_c]
        kr_cert_rescaled = kramers_certificate_principal_axes(hs_r)
        sysm = DiracSystem(hs_r)
        ker = int(np.sum(np.abs(sysm.E) * r_eff < 1e-4))
        _check(ker == 4, "Phase III N=%d: ker(D_K)=%d != 4" % (n, ker))
        pattern, groups = degeneracy_pattern(gram_w)
        nd_axis = P3_NONDEGEN_AXIS[n]
        _check(pattern == P3_GRAM_PATTERN[n], "Phase III N=%d Gram degeneracy pattern %s != expected %s (eigs %s)" % (n, pattern, P3_GRAM_PATTERN[n], gram_w))
        _check(any(len(g) == 1 and g[0] == nd_axis for g in groups), "Phase III N=%d axis %d is not a non-degenerate Gram axis" % (n, nd_axis))
        print("  Phase III N=%d: Gram/N eigs = %s, degeneracy pattern %s, non-degenerate equatorial axis = %d, r_eff = %.4f" % (
            n, ", ".join("%.5f" % v for v in gram_w), pattern, nd_axis, r_eff))
        psi_cache = {}
        planes = {}
        plane_store = {}
        for (a, b) in P3_PLANES[n]:
            vecs, gaps = coherent_vectors(hs_r, a, b)
            tag = "Phase III N=%d plane (%d,%d)" % (n, a, b)
            # Guard every retained rank-1 target projector by top_eigen_gap > TOP_EIGEN_GAP_MIN.
            # On planes containing the Kramers axis (b == 3), theta = pi/2 (index 3) gives n_theta . h = h_3:
            # for an exactly K-symmetric crystal ([K, h_3] = 0, K^2 = -I), its spectrum consists of exact
            # Kramers doublets; on these independently optimized numerical configs the top splitting is
            # ~1.10e-7 (N=6) / ~1.05e-6 (N=8) << TOP_EIGEN_GAP_MIN, so rank-1 selection is ill-defined and
            # index 3 is excluded from rank-1 front sets while rank-2 doublet observables are recorded.
            excl_idx = ()
            kramers_doublet_info = None
            if b == 3:
                excl_idx = (3,)
                _check(gaps[3] < 1e-4, tag + ": expected numerical Kramers doublet at theta=pi/2 on b=3 plane, got gap=%.3e" % gaps[3])
                for k_idx in range(len(THETAS)):
                    if k_idx != 3:
                        _check(gaps[k_idx] > TOP_EIGEN_GAP_MIN,
                               tag + " theta=%s: rank-1 top_eigen_gap %.3e <= %.1e" % (THETA_LABELS[k_idx], gaps[k_idx], TOP_EIGEN_GAP_MIN))
                # Verify approximate Kramers reflection symmetry K: H(theta) -> H(pi - theta) on top gaps
                for k_sym in (0, 1, 2):
                    _check(abs(gaps[k_sym] - gaps[6 - k_sym]) < 1e-4,
                           tag + ": Kramers theta <-> pi-theta gap symmetry violated at k=%d (%.6f vs %.6f)" % (k_sym, gaps[k_sym], gaps[6 - k_sym]))
                ev_h3, u_h3 = la.eigh(herm(hs_r[3]))
                gap_doublet_to_third = float(ev_h3[-2] - ev_h3[-3])
                _check(gap_doublet_to_third > TOP_EIGEN_GAP_MIN,
                       tag + ": canonical rank-2 Kramers doublet not isolated from 3rd eigenvalue (gap %.3e)" % gap_doublet_to_third)
                p_doublet = u_h3[:, -2:] @ u_h3[:, -2:].conj().T
                _check(abs(float(np.trace(p_doublet).real) - 2.0) < 1e-13
                       and float(la.norm(p_doublet @ p_doublet - p_doublet)) < 1e-13,
                       tag + ": rank-2 Kramers doublet projector failed idempotency/trace")
                kramers_doublet_info = {
                    "theta": "pi/2",
                    "doublet_splitting_rescaled": gaps[3],
                    "gap_below_rank2_doublet": gap_doublet_to_third,
                    "rank1_status": "excluded from rank-1 front sets (numerical Kramers doublet of axis 3; exact in the K-symmetric limit)",
                    "u_doublet_cols": u_h3[:, -2:],
                }
            else:
                for k_idx in range(len(THETAS)):
                    _check(gaps[k_idx] > TOP_EIGEN_GAP_MIN,
                           tag + " theta=%s: rank-1 top_eigen_gap %.3e <= %.1e" % (THETA_LABELS[k_idx], gaps[k_idx], TOP_EIGEN_GAP_MIN))
            if a not in psi_cache:
                psi0_a = np.kron(s0, proj(vecs[0]).reshape(-1))
                psi_cache[a] = (psi0_a, sysm.schrod_grid(psi0_a, T_GRID3))
            psi0_a, psi = psi_cache[a]
            curves = [left_density(psi, v, n) for v in vecs]
            if kramers_doublet_info is not None:
                u2 = kramers_doublet_info.pop("u_doublet_cols")
                c2 = left_density(psi, u2[:, 0], n) + left_density(psi, u2[:, 1], n)
                kramers_doublet_info["canonical_rank2_doublet_P_t0"] = float(c2[0])
                kramers_doublet_info["canonical_rank2_doublet_P_max_grid"] = float(np.max(c2[1:]))
                kramers_doublet_info["canonical_rank2_doublet_t_rise_0p10"] = first_crossing(T_GRID3, c2, P_FRONT_THRESHOLD) if float(c2[0]) < 0.5 * P_FRONT_THRESHOLD else None
            tool = DensityTool(sysm, psi0_a, vecs[-1])
            k_g = int(np.argmax(curves[-1][1:])) + 1
            lo, hi = grid_bracket(T_GRID3, k_g)
            t_pk, p_pk, meth = refine_peak(tool, lo, hi)
            rows, defined, mono = front_analysis(T_GRID3, curves, P_FRONT_THRESHOLD, excluded_indices=excl_idx)
            rel_rows, rel_mono = relative_front_analysis(T_GRID3, curves, 0.2, excluded_indices=excl_idx)
            overlaps = [abs(complex(np.vdot(vecs[k], vecs[k + 1]))) for k in range(len(THETAS) - 1)]
            p0_pi = float(curves[-1][0])
            t_rise_pi = rows["pi"]["t_cross"]
            nondeg = (a == nd_axis)
            retained_gaps = [gaps[k_idx] for k_idx in range(len(THETAS)) if k_idx not in excl_idx]
            _check(min(retained_gaps) > TOP_EIGEN_GAP_MIN, tag + ": retained min gap <= 1e-3")
            _check(p0_pi < 1e-12, tag + ": P(0; pi)=%.3e not zero" % p0_pi)
            _check(p_pk > 2.0 / n, tag + ": antipodal P_max=%.4f not above 2/N=%.4f" % (p_pk, 2.0 / n))
            _check(len(defined) >= 2 and defined[-1][2] == "pi", tag + ": too few arrival times %s" % (defined,))
            _check(t_rise_pi is not None and t_rise_pi > 1.0, tag + ": antipodal arrival t_rise(pi)=%s not delayed beyond 1.0" % (t_rise_pi,))
            if nondeg:
                _check(p_pk > 0.50, tag + ": non-degenerate-axis antipodal P_max=%.4f not > 0.50" % p_pk)
            if P3_MONO_REQUIRED[n]:
                _check(mono, tag + ": t_rise not strictly increasing %s" % (defined,))
            else:
                _check(t_rise_pi > defined[0][1], tag + ": t_rise(pi) not later than first resolved arrival %s" % (defined,))
            avoided_info = None
            if n == 8 and (a, b) == (0, 3):
                verify_avoided_crossing_negative_control()
                avoided_info = avoided_crossing_scan(hs_r[0], hs_r[3], 0.0, math.pi / 6.0)
                _check(1e-6 < avoided_info["min_top_two_gap"] < 1e-4
                       and avoided_info["weyl_subdivision_min_lower_bound_fp64"] > 2e-7,
                       "Phase III N=8 plane (0,3) avoided-crossing check unexpected: %s" % avoided_info)
            planes["plane_%d_%d" % (a, b)] = {
                "start_axis": a,
                "start_axis_is_non_degenerate_gram_axis": bool(nondeg),
                "contains_kramers_axis_3": bool(b == 3),
                "kramers_doublet_at_pi_over_2": kramers_doublet_info,
                "avoided_crossing_0_to_pi_over_6": avoided_info,
                "P_max_pi": p_pk,
                "P_max_pi_is": "continuous-time refined maximum around the sampled-grid argmax",
                "P_max_pi_sampled_grid": float(curves[-1][k_g]),
                "P_max_pi_over_uniform_1_over_N": p_pk * n,
                "P_0_pi": p0_pi,
                "t_peak_pi_rescaled": t_pk,
                "t_peak_pi_raw": t_pk / r_eff,
                "refine_method": meth,
                "per_theta": {
                    THETA_LABELS[k]: {
                        "P_t0": (float(curves[k][0]) if k not in excl_idx else None),
                        "P_max_sampled_grid": (float(np.max(curves[k][1:])) if k not in excl_idx else None),
                        "top_eigen_gap": gaps[k],
                        "rank1_projector_well_defined": bool(k not in excl_idx),
                    }
                    for k in range(len(THETAS))
                },
                "coherent_neighbour_overlaps_abs": {
                    "%s->%s" % (THETA_LABELS[k], THETA_LABELS[k + 1]): (
                        overlaps[k] if (k not in excl_idx and (k + 1) not in excl_idx) else None
                    )
                    for k in range(len(overlaps))
                },
                "min_top_eigen_gap_retained_rank1_angles": float(min(retained_gaps)),
                "min_top_eigen_gap_all_angles_incl_kramers_doublet": float(min(gaps)),
                "t_rise": rows,
                "t_rise_pi": t_rise_pi,
                "t_rise_monotone": mono,
                "t_rise_monotone_required": bool(P3_MONO_REQUIRED[n]),
                "t_rise_relative_20pct": rel_rows,
                "t_rise_relative_20pct_monotone": rel_mono,
                "nonmonotonicity_mechanism": (P3_N8_MECHANISMS.get("plane_%d_%d" % (a, b), "none recorded") if not mono else "not applicable (monotone)"),
                "P_t_pi_curve_dt0p2": {"t": [float(x) for x in T_GRID3[::8]], "P": [float(x) for x in curves[-1][::8]]},
            }
            plane_store[(a, b)] = vecs
            print("  %s%s: P_max(pi)=%.4f at t=%.3f (raw %.3f), monotone=%s (20%%-relative: %s), min retained gap=%.2e, t_rise=%s" % (
                tag, " [non-degenerate axis]" if nondeg else "", p_pk, t_pk, t_pk / r_eff, "yes" if mono else "no",
                "yes" if rel_mono else "no", min(retained_gaps), ", ".join("%s:%.3f" % (d[2], d[1]) for d in defined)))
            if not mono:
                print("    non-monotone t_rise mechanism: %s" % P3_N8_MECHANISMS.get("plane_%d_%d" % (a, b), "none"))
        orient_info = None
        if n == 6:
            # Verify on N=6 plane (2,3) that fixed-spinor s_0 = e_0 wavepacket numbers depend on the
            # orientation of the unused degenerate Gram pair (h_0, h_1), whereas BOTH the spin-averaged
            # initial density (1/4) sum_{s=0}^3 P_{e_s}(t; theta) AND the Heisenberg causal commutator
            # C(t; theta) are O(2)-basis-invariant across arbitrary rotations/reflections of (h_0, h_1).
            vecs_23 = plane_store[(2, 3)]
            p0_vec = proj(vecs_23[0]).reshape(-1)
            hs_flip0 = [-hs_r[0], hs_r[1], hs_r[2], hs_r[3]]
            ang = 0.73
            ca, sa = math.cos(ang), math.sin(ang)
            hs_rot01 = [ca * hs_r[0] + sa * hs_r[1], -sa * hs_r[0] + ca * hs_r[1], hs_r[2], hs_r[3]]
            sys_flip0 = DiracSystem(hs_flip0)
            sys_rot01 = DiracSystem(hs_rot01)

            def _spin_avg_curves(sys_loc):
                acc_c = [np.zeros(len(T_GRID3), dtype=float) for _ in vecs_23]
                for s_idx in range(SPIN_DIM):
                    es = np.zeros(SPIN_DIM, dtype=complex)
                    es[s_idx] = 1.0
                    psi_s = sys_loc.schrod_grid(np.kron(es, p0_vec), T_GRID3)
                    for k_v, vv in enumerate(vecs_23):
                        acc_c[k_v] += 0.25 * left_density(psi_s, vv, n)
                return acc_c

            # Fixed-e0 under flipped h_0 -> -h_0
            psi_e0_flip = sys_flip0.schrod_grid(np.kron(s0, p0_vec), T_GRID3)
            c_pi_flip = left_density(psi_e0_flip, vecs_23[-1], n)
            kg_flip = int(np.argmax(c_pi_flip[1:])) + 1
            lo_f, hi_f = grid_bracket(T_GRID3, kg_flip)
            tpk_flip, ppk_flip, _ = refine_peak(DensityTool(sys_flip0, np.kron(s0, p0_vec), vecs_23[-1]), lo_f, hi_f)
            trise_flip = first_crossing(T_GRID3, c_pi_flip, P_FRONT_THRESHOLD)
            _check(abs(tpk_flip - planes["plane_2_3"]["t_peak_pi_rescaled"]) > 1.0,
                   "Expected fixed-spinor e_0 t_peak sensitivity to h_0 -> -h_0 reflection")

            # Spin-averaged invariance across deposited, reflected, and SO(2)-rotated degenerate pair
            avg_dep = _spin_avg_curves(sysm)
            avg_flip = _spin_avg_curves(sys_flip0)
            avg_rot = _spin_avg_curves(hs_rot_sys := sys_rot01)
            max_avg_diff_flip = max(float(np.max(np.abs(avg_dep[k] - avg_flip[k]))) for k in range(len(vecs_23)))
            max_avg_diff_rot = max(float(np.max(np.abs(avg_dep[k] - avg_rot[k]))) for k in range(len(vecs_23)))
            _check(max_avg_diff_flip < 1e-13 and max_avg_diff_rot < 1e-13,
                   "Spin-averaged density on plane (2,3) failed O(2) invariance: %.3e, %.3e" % (max_avg_diff_flip, max_avg_diff_rot))
            avg_rows, avg_def, avg_mono = front_analysis(T_GRID3, avg_dep, P_FRONT_THRESHOLD, excluded_indices=(3,))
            _check(avg_mono, "Spin-averaged t_rise on N=6 plane (2,3) not monotone: %s" % (avg_def,))
            kg_avg = int(np.argmax(avg_dep[-1][1:])) + 1

            # Heisenberg commutator O(2) invariance across deposited, reflected, and SO(2)-rotated frames
            cs_dep = lr_grid(sysm, vecs_23[0], vecs_23[1:], T_GRID3C)
            cs_flip = lr_grid(sys_flip0, vecs_23[0], vecs_23[1:], T_GRID3C)
            cs_rot = lr_grid(hs_rot_sys, vecs_23[0], vecs_23[1:], T_GRID3C)
            max_c_diff_flip = float(np.max(np.abs(cs_dep - cs_flip)))
            max_c_diff_rot = float(np.max(np.abs(cs_dep - cs_rot)))
            _check(max_c_diff_flip < 1e-13 and max_c_diff_rot < 1e-13,
                   "Heisenberg commutator on plane (2,3) failed O(2) invariance: %.3e, %.3e" % (max_c_diff_flip, max_c_diff_rot))
            orient_info = {
                "note": "Plane (2,3) projectors are basis-independent, but D_K couples all four axes to fixed Clifford matrices. "
                        "A fixed coordinate spinor s_0 = e_0 does not co-transform with O(2) basis changes in the unused degenerate "
                        "Gram pair (h_0, h_1), so fixed-e_0 wavepacket observables are oriented-frame benchmarks. By contrast, "
                        "both the unpolarized spin-averaged density (1/4) sum_s P_{e_s}(t; theta) and the Heisenberg commutator "
                        "C(t; theta) commute with Pin(4) spinor unitaries and are strictly O(2)-invariant.",
                "fixed_e0_deposited_frame": {
                    "P_max_pi_refined": planes["plane_2_3"]["P_max_pi"],
                    "t_peak_pi_rescaled": planes["plane_2_3"]["t_peak_pi_rescaled"],
                    "t_rise_pi": planes["plane_2_3"]["t_rise_pi"],
                },
                "fixed_e0_h0_sign_reversed_frame": {
                    "P_max_pi_refined": ppk_flip,
                    "t_peak_pi_rescaled": tpk_flip,
                    "t_rise_pi": trise_flip,
                },
                "spin_averaged_O2_invariant_benchmark": {
                    "P_max_pi_sampled_grid": float(avg_dep[-1][kg_avg]),
                    "t_at_P_max_pi_sampled_grid": float(T_GRID3[kg_avg]),
                    "t_rise_pi": avg_rows["pi"]["t_cross"],
                    "t_rise_by_theta": {d[2]: d[1] for d in avg_def},
                    "t_rise_monotone": avg_mono,
                    "max_abs_diff_under_h0_reflection": max_avg_diff_flip,
                    "max_abs_diff_under_SO2_rotation_0p73rad": max_avg_diff_rot,
                },
                "heisenberg_commutator_O2_invariance": {
                    "max_abs_diff_under_h0_reflection": max_c_diff_flip,
                    "max_abs_diff_under_SO2_rotation_0p73rad": max_c_diff_rot,
                },
            }

        p3_store[n] = {"sys": sysm, "planes": plane_store}
        p3_out["N%d" % n] = {
            "gram_degeneracy_pattern": pattern,
            "gram_degeneracy_groups_axis_indices": groups,
            "non_degenerate_equatorial_axis": nd_axis,
            "gram_degeneracy_note": P3_GRAM_NOTE[n],
            "gram_eigenvector_sign_convention": "descending Gram eigenvalues; each eigenvector column o[:, k] oriented so its entry of largest |o[mu, k]| (first index on ties) is strictly positive",
            "kramers_numerical_certificate_unscaled": kr_cert_raw,
            "kramers_numerical_certificate_rescaled": kr_cert_rescaled,
            "plane_2_3_frame_orientation_and_spin_average": orient_info,
            "planes_measured": ["plane_%d_%d" % ab for ab in P3_PLANES[n]],
            "check_policy": P3_POLICY_NOTE,
            "nonmonotonicity_mechanisms_N8": P3_N8_MECHANISMS if n == 8 else "not applicable",
            "seed": opt_info["seed"],
            "recipe": opt_info["recipe"],
            "optimization": opt_info,
            "E_min": e_min,
            "E_ref_paper22": PAPER22_E_REF[n],
            "gram_eigs_over_N_desc": [float(v) for v in gram_w],
            "gram_ratio_lam4_over_lam1": float(gram_w[-1] / gram_w[0]),
            "principal_axis_rotation_offdiag_err": gram_off,
            "r_eff": r_eff,
            "ker_DK": ker,
            "D_K_norm_rescaled": sysm.norm,
            "planes": planes,
            "note": "At theta = pi, planes sharing a start axis use the same projector (bottom eigenvector of h_a), so their P(t; pi) coincide",
        }

    # Phase III Heisenberg causal commutator at N = 6 along every measured plane
    sysm6 = p3_store[6]["sys"]
    lr3 = {}
    for (a, b) in P3_PLANES[6]:
        vecs = p3_store[6]["planes"][(a, b)]
        excl_lr = (3,) if b == 3 else ()
        cs = lr_grid(sysm6, vecs[0], vecs[1:], T_GRID3C)
        curves = [np.zeros(len(T_GRID3C))] + [cs[k] for k in range(cs.shape[0])]
        c_pi = cs[-1]
        rows, defined, mono = front_analysis(T_GRID3C, curves, C_FRONT_THRESHOLD, excluded_indices=excl_lr)
        tag = "Phase III N=6 commutator plane (%d,%d)" % (a, b)
        _check(float(c_pi[0]) < ZERO_FLOOR, tag + ": C(0; pi) nonzero (%.3e)" % float(c_pi[0]))
        _check(float(np.max(cs)) <= 0.5 + 1e-12, tag + ": C exceeds 1/2")
        cmax = float(np.max(c_pi))
        _check(cmax >= 0.40, tag + ": C_max(pi)=%.4f below 0.40" % cmax)
        t_lr_pi = rows["pi"]["t_cross"]
        _check(t_lr_pi is not None and t_lr_pi > 0.0, tag + ": no front turn-on at pi")
        outside = float(np.max(c_pi[T_GRID3C <= 0.25 * t_lr_pi + 1e-12]))
        _check(outside < 0.5 * C_FRONT_THRESHOLD, tag + ": C(t; pi) not small before t_C/4 (%.3e)" % outside)
        lr3["plane_%d_%d" % (a, b)] = {
            "outside_front_criterion": "max C(t; pi) for t <= t_C(pi)/4 below half the 0.10 turn-on threshold",
            "C_0_pi": float(c_pi[0]),
            "C_max_pi_sampled_grid": cmax,
            "t_at_C_max_pi_rescaled_sampled_grid": float(T_GRID3C[int(np.argmax(c_pi))]),
            "t_LR_pi_rescaled": t_lr_pi,
            "max_C_pi_for_t_le_quarter_t_LR_sampled_grid": outside,
            "t_LR": rows,
            "t_LR_monotone": mono,
            "C_max_by_theta_sampled_grid": {
                THETA_LABELS[k]: (float(np.max(cs[k - 1])) if k not in excl_lr else None)
                for k in range(1, len(THETAS))
            },
            "contrast_phase_I_max_C": phase1_cmax_global,
        }
        print("  %s: C(0;pi) <= %s, C_max(pi)=%.4f (grid), t_LR(pi)=%.3f, max C before t_LR/4 <= %s (Phase I max <= %s)" % (
            tag, fmt_up(float(c_pi[0])), cmax, t_lr_pi, fmt_up(outside), fmt_up(phase1_cmax_global)))
    results["numerical_result_5_3_2_phase_iii_crystal"] = {"configurations": p3_out, "heisenberg_causal_commutator_N6": lr3}
    timings["numerical_result_5_3_2"] = time.perf_counter() - sec

    # -----------------------------------------------------------------------
    # Halmos two-projection identity: brute-force cross-checks
    # -----------------------------------------------------------------------
    print("=== Halmos two-projection identity vs brute-force full-space commutator norms ===")
    sec = time.perf_counter()
    ph1_hs, ph1_vecs, _ = phase_one_config(6, 5101, True)
    rnd_sys = bound_cfgs[2][1]
    ev_r, u_r = la.eigh(herm(rnd_sys.hs[0]))
    tests = [
        ("S2_6_theta_2pi3_t1p7", s2_store[6]["sys"], s2_store[6]["vecs"][0], s2_store[6]["vecs"][4], 1.7),
        ("S2_8_theta_pi_t2p9", s2_store[8]["sys"], s2_store[8]["vecs"][0], s2_store[8]["vecs"][6], 2.9),
        ("S2_8_theta_pi2_t1p1", s2_store[8]["sys"], s2_store[8]["vecs"][0], s2_store[8]["vecs"][3], 1.1),
        ("random_N6_adjacent_t0p5", rnd_sys, fix_phase(u_r[:, -1]), fix_phase(u_r[:, -2]), 0.5),
        ("phaseIII_N6_plane23_2pi3_t2p0", sysm6, p3_store[6]["planes"][(2, 3)][0], p3_store[6]["planes"][(2, 3)][4], 2.0),
        ("phaseI_rotated_N6_t2p5", DiracSystem(ph1_hs), ph1_vecs[0], ph1_vecs[1], 2.5),
    ]
    halmos_out = {}
    for label, sysm, va, vb, t in tests:
        hc = halmos_crosscheck(sysm, va, vb, t)
        _check(hc["abs_diff_stable_vs_brute"] < 1e-13, label + ": stable Halmos form != brute force (%.2e)" % hc["abs_diff_stable_vs_brute"])
        _check(hc["abs_diff_halmos_vs_brute"] < 1e-13, label + ": cosine Halmos form != brute force (%.2e)" % hc["abs_diff_halmos_vs_brute"])
        _check(hc["top6_singular_values_vs_doubled_cs_err"] < 1e-12, label + ": commutator singular values are not doubled c_k s_k")
        _check(hc["range_basis_invariance_err"] < 1e-12, label + ": commutator norm depends on the basis of the range (%.2e)" % hc["range_basis_invariance_err"])
        _check(hc["nonorthonormal_basis_isometry_defect"] > 1e-3, label + ": range-basis test did not use a non-orthonormal basis")
        halmos_out[label] = hc
        print("  %-30s brute=%.12f stable diff <= %s, cosine diff <= %s, basis-invariance err <= %s" % (
            label, hc["C_brute_force_full_space"], fmt_up(hc["abs_diff_stable_vs_brute"]), fmt_up(hc["abs_diff_halmos_vs_brute"]),
            fmt_up(hc["range_basis_invariance_err"])))
    results["halmos_two_projection_identity"] = {
        "statement": "For isometries Y, U: ||[Y Y^+, U U^+]||_op = max_k c_k sqrt(1 - c_k^2), c_k = svd(U^+ Y); nonzero singular values of the commutator are c_k s_k, each twice; maximum possible value 1/2",
        "crosschecks": halmos_out,
    }
    timings["halmos_crosschecks"] = time.perf_counter() - sec

    # -----------------------------------------------------------------------
    # Theorem 5.1 (iv) & Numerical Result 5.3 (3): geometric probes on S^2_8
    # -----------------------------------------------------------------------
    print("=== Theorem 5.1(iv) & Numerical Result 5.3(3): radial rescaling and l = 2 quadrupole probes on S^2_8 ===")
    sec = time.perf_counter()
    st8 = s2_store[8]
    base_sys, base_vecs, psi0_8 = st8["sys"], st8["vecs"], st8["psi0"]
    t_e0, t_l0, p_e0 = st8["t_e"], st8["t_l"], st8["p_e"]
    lo0, hi0 = st8["br_e"]
    d0 = connes_store[8]["pi"]["d_D"]
    gap0 = connes_store[8]["pi"]["certified_gap"]
    n0_8 = unit_dir(0.0, 2, 0)
    probe1 = {"0": {"t_peak_early": t_e0, "t_peak_late": t_l0, "P_max": p_e0, "d_D_0_pi": d0, "connes_certificate": connes_store[8]["pi"]}}
    for eps in (-0.1, 0.1, 0.2):
        sc = 1.0 + eps
        hs_e = [sc * h for h in base_sys.hs]
        sys_e = DiracSystem(hs_e)
        tool_e = DensityTool(sys_e, psi0_8, base_vecs[-1])
        te, pe, _ = refine_peak(tool_e, lo0 / sc, hi0 / sc)
        tl, pl, _ = refine_peak(tool_e, (2.0 * math.pi - hi0) / sc, (2.0 * math.pi - lo0) / sc)
        _check(abs(te * sc - t_e0) < 1e-8 and abs(tl * sc - t_l0) < 1e-8, "Radial rescaling: t_peak (1+eps) != t_peak(0) at eps=%g" % eps)
        _check(abs(pe - p_e0) < 1e-10, "Radial rescaling: P_max changed at eps=%g" % eps)
        cres = connes_distance(hs_e, proj(base_vecs[0]), proj(base_vecs[-1]), [("linear_n0_dot_h", ndot(n0_8, hs_e))])
        connes_checks("Radial eps=%g" % eps, cres)
        tol_d = max(1e-8, 2.0 * (abs(gap0) + sc * abs(cres["certified_gap"])))
        _check(abs(cres["d_D"] * sc - d0) < tol_d, "Radial rescaling: d_D (1+eps) != d_D(0) at eps=%g" % eps)
        probe1["%g" % eps] = {
            "t_peak_early": te,
            "t_peak_late": tl,
            "P_max": pe,
            "t_peak_late_times_1_plus_eps_minus_t0": tl * sc - t_l0,
            "t_peak_early_times_1_plus_eps_minus_t0": te * sc - t_e0,
            "d_D_0_pi": cres["d_D"],
            "d_D_times_1_plus_eps_minus_d0": cres["d_D"] * sc - d0,
            "certified_gap": cres["certified_gap"],
            "scaling_tolerance": tol_d,
            "connes_certificate": public(cres),
        }
        print("  radial eps=%+.1f: |t_peak*(1+eps)-t0| <= %s, |d_D*(1+eps)-d0| <= %s (tol %.1e)" % (
            eps, fmt_up(tl * sc - t_l0), fmt_up(cres["d_D"] * sc - d0), tol_d))

    hz = base_sys.hs
    y20 = herm(3.0 * hz[2] @ hz[2] - (hz[0] @ hz[0] + hz[1] @ hz[1] + hz[2] @ hz[2]))
    tr_y = float(np.trace(y20).real)
    _check(abs(tr_y) < 1e-10, "Y_20 not traceless")
    y_norm = math.sqrt(float(np.trace(y20 @ y20).real) / 8.0)
    y20 = y20 / y_norm
    probe2 = {}
    base_curve = st8["curves"][-1]
    up0 = connes_store[8]["pi"]["d_upper_certified"]

    # Exact invariance proof ingredients (both halves), checked numerically using unified chi_3 = -i Gamma^1 Gamma^2 Gamma^3.
    chi_3 = -1j * AXIALS[0] @ AXIALS[1] @ AXIALS[2]
    chi3_unitary = opnorm(chi_3 @ chi_3.conj().T - np.eye(SPIN_DIM))
    chi3_comm = max(opnorm(chi_3 @ AXIALS[a] - AXIALS[a] @ chi_3) for a in range(3))
    chi3_anti = opnorm(chi_3 @ AXIALS[3] + AXIALS[3] @ chi_3)
    _check(chi3_unitary < 1e-14 and chi3_comm < 1e-14 and chi3_anti < 1e-14,
           "chi_3 = -i Gamma^1 Gamma^2 Gamma^3 relations failed (%.2e, %.2e, %.2e)" % (chi3_unitary, chi3_comm, chi3_anti))
    s_big = np.kron(chi_3, np.eye(8, dtype=complex))
    f_opt0 = connes_fopt[8]["pi"]
    f_diag = np.diag(np.diag(f_opt0))   # U(1) (rotation about h_3) average = diagonal part in the J_3 basis
    delta_pi = proj(base_vecs[0]) - proj(base_vecs[-1])
    _check(opnorm(delta_pi - np.diag(np.diag(delta_pi))) < 1e-14, "rho_0 - rho_pi not diagonal in the h_3 eigenbasis")
    obj_full = float(np.real(np.trace(delta_pi @ f_opt0)))
    obj_diag = float(np.real(np.trace(delta_pi @ f_diag)))
    l0_full = lipschitz(hz, f_opt0)
    l0_diag = lipschitz(hz, f_diag)
    _check(abs(obj_full - obj_diag) < 1e-13, "U(1) average changed the objective")
    _check(l0_diag <= l0_full + 1e-12, "U(1) average increased the Lipschitz norm (convexity violated)")
    comm_y_fdiag = opnorm(y20 @ f_diag - f_diag @ y20)
    _check(comm_y_fdiag < 1e-13, "[Y_20, f_diag] != 0 (%.2e)" % comm_y_fdiag)
    rng_q = np.random.default_rng(2312900)
    a_rand = rng_q.standard_normal((8, 8)) + 1j * rng_q.standard_normal((8, 8))
    f_rand = herm(a_rand)
    proof_rows = {}
    for eps in (0.1, 0.2, 0.3, 0.4):
        hs_q = [hz[0], hz[1], hz[2], eps * y20]
        h_eps = reduced_commutator(hs_q, f_rand)
        h_0 = reduced_commutator(hz, f_rand)
        avg_err = opnorm(h_0 - 0.5 * (h_eps + s_big @ h_eps @ s_big.conj().T))
        _check(avg_err < 1e-12 * max(1.0, opnorm(h_0)), "averaging identity H_0 = (H_eps + S H_eps S^+)/2 failed at eps=%g" % eps)
        _check(opnorm(h_0) <= opnorm(h_eps) + 1e-12, "L_0(f) <= L_eps(f) violated at eps=%g" % eps)
        l_eps_diag = lipschitz(hs_q, f_diag)
        _check(abs(l_eps_diag - l0_diag) < 1e-12, "L_eps(f_diag) != L_0(f_diag) at eps=%g" % eps)
        proof_rows["%g" % eps] = {
            "averaging_identity_err_random_f": avg_err,
            "L0_random_f": opnorm(h_0),
            "Leps_random_f": opnorm(h_eps),
            "L_eps_f_diag_minus_L0_f_diag": l_eps_diag - l0_diag,
        }
    probe2_proof = {
        "statement": "d_eps(0, pi) = d_0(0, pi) for h_4 = eps Y_20",
        "lower_bound": "an optimal f on S^2_8 may be taken diagonal in the h_3 eigenbasis (U(1) average preserves the objective "
                       "since rho_0 - rho_pi is diagonal, and does not increase L_0 by convexity and rotation covariance); "
                       "[Y_20, f] = 0 then gives L_eps(f) = L_0(f), so d_eps >= d_0",
        "upper_bound": "chi_3 = -i Gamma^1 Gamma^2 Gamma^3 is unitary, commutes with Gamma^1..3, anticommutes with Gamma^4; "
                       "H_0(f) = (H_eps(f) + (chi_3 x I_N) H_eps(f) (chi_3 x I_N)^+)/2 so L_0(f) <= L_eps(f) for all f, hence d_eps <= d_0 for all states",
        "chi_3_unitarity_err": chi3_unitary,
        "chi_3_commutator_with_Gamma123_max": chi3_comm,
        "chi_3_anticommutator_with_Gamma4": chi3_anti,
        "f_opt_objective": obj_full,
        "f_diag_objective": obj_diag,
        "L0_f_opt": l0_full,
        "L0_f_diag": l0_diag,
        "comm_Y20_f_diag": comm_y_fdiag,
        "per_eps": proof_rows,
    }
    for eps in (0.0, 0.1, 0.2, 0.3, 0.4):
        hs_q = [hz[0], hz[1], hz[2], eps * y20]
        sys_q = base_sys if eps == 0.0 else DiracSystem(hs_q)
        tool_q = DensityTool(sys_q, psi0_8, base_vecs[-1])
        curve = base_curve if eps == 0.0 else left_density(sys_q.schrod_grid(psi0_8, T_GRID), base_vecs[-1], 8)
        peaks = {}
        for tag, tc in (("early", t_e0), ("late", t_l0)):
            win = np.where(np.abs(T_GRID - tc) <= 0.4)[0]
            kk = int(win[np.argmax(curve[win])])
            lo, hi = grid_bracket(T_GRID, kk)
            peaks[tag] = refine_peak(tool_q, lo, hi)
        k_g = int(np.argmax(curve))
        if eps == 0.0:
            cq = connes_store[8]["pi"]
            d_q, gap_q, up_q = cq["d_D"], cq["certified_gap"], cq["d_upper_certified"]
            cert_q = cq
            tol_q = 0.0
        else:
            cres = connes_distance(hs_q, proj(base_vecs[0]), proj(base_vecs[-1]),
                                   [("linear_n0_dot_h", ndot(n0_8, hs_q)), ("diag_part_of_eps0_optimum", f_diag)])
            connes_checks("Quadrupole eps=%g" % eps, cres)
            d_q, gap_q, up_q = cres["d_D"], cres["certified_gap"], cres["d_upper_certified"]
            cert_q = public(cres)
            tol_q = max(1e-7, 2.0 * (gap0 + gap_q))
            _check(cres["best_source"] == "log_barrier_sdp", "Quadrupole eps=%g: unexpected best_source %s" % (eps, cres["best_source"]))
            _check(abs(d_q - d0) <= tol_q, "Quadrupole eps=%g: |d_eps - d_0| = %.3e exceeds %.3e" % (eps, abs(d_q - d0), tol_q))
            _check(d_q <= up0 + 1e-12 and d0 <= up_q + 1e-12, "Quadrupole eps=%g: certified intervals do not overlap" % eps)
        if eps == 0.0:
            _check(abs(peaks["late"][0] - t_l0) < 1e-10 and abs(peaks["early"][0] - t_e0) < 1e-10, "Quadrupole eps=0 does not reproduce baseline")
        probe2["%g" % eps] = {
            "t_peak_early": peaks["early"][0],
            "P_early": peaks["early"][1],
            "t_peak_late": peaks["late"][0],
            "P_late": peaks["late"][1],
            "delay_late_vs_eps0": peaks["late"][0] - t_l0,
            "delay_early_vs_eps0": peaks["early"][0] - t_e0,
            "P_max_grid": float(curve[k_g]),
            "t_at_P_max_grid": float(T_GRID[k_g]),
            "d_D_0_pi": d_q,
            "d_upper_certified_0_pi": up_q,
            "d_D_shift_vs_eps0": d_q - d0,
            "certified_gap": gap_q,
            "invariance_tolerance": tol_q,
            "P_max_grid_is": "sampled-grid maximum; P_early / P_late are continuous-time refined",
            "connes_certificate": cert_q,
        }
        print("  quadrupole eps=%.1f: t_peak early/late=%.5f/%.5f (P=%.4f/%.4f), d_D(0,pi)=%.9f, |d_eps - d_0| <= %s" % (
            eps, peaks["early"][0], peaks["late"][0], peaks["early"][1], peaks["late"][1], d_q, fmt_up(d_q - d0)))
    results["numerical_result_5_3_3_geometric_perturbations"] = {
        "probe1_radial_rescaling_S2_8": probe1,
        "probe1_statement": "D_K((1+eps) h) = (1+eps) D_K(h): t_peak (1+eps) = t_peak(0), d_D(0,pi) (1+eps) = d_D(0,pi)",
        "probe2_quadrupole_S2_8": probe2,
        "probe2_fp64_zero_shift_provenance_note": (
            "Every eps > 0 solve selects best_source = log_barrier_sdp, and d_D_shift_vs_eps0 = 0.0 in fp64 arises because "
            "from x = 0 both the diagonal objective rho_0 - rho_pi and the log-barrier -ln det(I - H_eps(x)) preserve the "
            "U(1)-invariant diagonal Gell-Mann subspace where [Y_20, f_diag] = 0 and H_eps(x) == H_0(x), so the central-path "
            "Newton iterates match eps = 0 while the primal-dual SDP enclosure width is certified_gap <= 2.42e-7; "
            "exact invariance d_eps(0, pi) = d_0(0, pi) is analytic (Theorem 5.1(iv))"
        ),
        "probe2_distance_invariance_proof": probe2_proof,
        "probe2_definition": "h_4 = eps Y_20, Y_20 = 3 h_3^2 - sum_a h_a^2 (traceless), normalized so Tr(Y_20^2)/N = 1",
        "probe2_Y20_trace_before_normalization": tr_y,
        "probe2_Y20_normalization_divisor": y_norm,
    }
    timings["proposition_5_3_3"] = time.perf_counter() - sec

    timings["total"] = time.perf_counter() - t_all
    results["n_checks_passed"] = int(_N_CHECKS[0])
    results["all_checks_passed"] = bool(_N_CHECKS[0] > 0)

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), OUT_NAME)
    text = json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with open(out_path, "w", encoding="ascii", newline="\n") as fh:
        fh.write(text)
    print("ALL %d CHECKS PASSED in %.1f s -> %s" % (_N_CHECKS[0], timings["total"], OUT_NAME))


if __name__ == "__main__":
    main()
