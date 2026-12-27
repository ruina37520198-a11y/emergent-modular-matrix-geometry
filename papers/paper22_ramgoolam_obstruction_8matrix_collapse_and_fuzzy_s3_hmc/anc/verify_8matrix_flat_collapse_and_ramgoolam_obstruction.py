#!/usr/bin/env python3
r"""
Paper XXII (Part III, Monograph 2) -- Ancillary Script 1:
Full Eight-Matrix Flat-Spectrum Collapse (No-Go H) and the SO(4) Equivariant
Chiral Zero-Mode Obstruction for arbitrary Spin(4) modules (No-Go I)
Includes label enumeration N=4..12, explicit N=5, exceptional phase lines,
and finite-regulator comparisons at n=1,2.

All numerics sit at (alpha, c_F) = (1, 0.25) with delta^2 = 0.005 unless
stated (part (f) also uses delta^2 = 0.05).  Zero PyTorch; NumPy/SciPy only;
every check is an explicit _check() raising RuntimeError, so all checks stay
active under `python -O -B -W error`.  All matrix norms are Frobenius norms.
Part labels below match the code comments and the JSON keys.

  - Theorem 2.1 (No-Go H -- Full 8-Matrix Barrett Flat-Spectrum Collapse):
      (a) Scalar anticommutator collapse a_1 = (sqrt(x_*)/2) I_N for N = 2, 3, 4:
          ||D^2 - x_* I||_F < 1e-13, dim ker(ad_D) = N^2.
      (b) Traceless involution collapse a_1 = h_1 = (sqrt(x_*)/2) U (U^2 = I,
          Tr U = 0) for even N = 2, 4, 6: ||D^2 - x_* I||_F < 1e-13,
          dim ker(ad_D) = N^2/2, |E - E_min| < 1e-12.
      (c) Two-axis normalized steered collapse for even N = 2, 4, 6: only the
          anticommutator data are tied to normalized steered states,
          a_mu = h'_mu - h_0 (a_1 = cU + bI, a_2 = -cU + bI, b = ln cosh c,
          8(c^2 + b^2) = x_*, Tr e^{-h'_mu} = Tr e^{-h_0} = 1 to 1e-13), while
          the commutator data h_1 = h_2 = cU are free Hermitian matrices:
          ||D^2 - x_* I||_F < 1e-13, dim ker(ad_D) = N^2/2, |E - E_min| < 1e-12.
          Remark check: tying h_2 to the traceless part of h'_2 (h_2 = -cU)
          gives {D_1, D_2} = -8 i b c gamma^1 gamma^2 gamma_5 (x) (L(U) - R(U))
          (formula verified to 1e-13), ||D^2 - x_* I||_F > 1e-3 and
          E - E_min > 1e-6 (flatness broken).
      (d) One-axis normalized steered comparison at N = 4 (a_1 = cA U + ln cosh(cA) I,
          h_1 = cK U, Nelder-Mead from (0.3, 0.3)): E below the fuzzy S^2_4
          reference energy, which is computed here by radial minimisation of
          the pure-D_K action on h_a = r J_a (not hard-coded); dim ker(ad_D) = 8.
      (e) Connected irreducible flat counterexample at N = 2 (a_1 = h_1 = c s_x,
          a_2 = -h_2 = c s_z): ||D^2 - x_* I||_F < 1e-13, dim ker(ad_D) = 1.
      (f) Six-coordinate central finite-difference check of the full 8-matrix
          analytic gradient (relative < 1e-7) and unconstrained L-BFGS-B at
          N = 4 from ONE deterministic random start per delta^2 in
          {0.05, 0.005}: |E_opt - E_flat| < 1e-6 and |D| spread < 1e-3.
  - Theorem 2.2 (No-Go I -- SO(4) Chiral Zero-Mode Obstruction on S^3_F(n),
    n = (n_GR + 1)/2 with n_GR = 2n - 1 the Guralnik-Ramgoolam symmetric power):
      (a) Clebsch-Gordan multiplicity subtraction: lower bound 8 n^2 (n + 2)
          for n = 1..10.
      (b) Parameterised covariant-octet family at n = 1 (N = 4) and n = 2 (N = 12):
          the complex solution space of the SO(4) vector law
          [G_ab, X_c] = i(delta_bc X_a - delta_ac X_b) has dimension exactly 2
          (one copy in each chirality-off-diagonal block), so every Hermitian
          covariant octet is (a_mu, h_mu) = (X_mu(z_A), X_mu(z_K)) with
          X_mu(z) = z P_+ X_mu P_- + conj(z) P_- X_mu P_+, (z_A, z_K) in C^2;
          dim ker D_mod >= 8 n^2 (n + 2) on a deterministic grid plus random
          samples of (z_A, z_K) (zero threshold 1e-8).
      (c) Direct matrices X_mu at n = 1 (N = 4, ker = 24/64) and n = 2 (N = 12,
          R^2 = 12 I_12, ker = 128/576) for pure D_K, pure D_A and 0.5 D_A + D_K.
      (d) Symmetry-breaking control: adding scalar a_1 = I_4 lifts all 24 zero
          modes at N = 4 (ker = 0/64, min |D| > 0.4).

Outputs: `eight_matrix_collapse_and_ramgoolam_obstruction_results.json` (LF, sorted keys).
"""

from collections import Counter
from itertools import combinations_with_replacement, permutations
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


CHECKS = {"passed": 0, "failed": 0}


def _check(cond, msg):
    CHECKS["passed" if cond else "failed"] += 1
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def build_D8(as_, hs_):
    D = sum(
        np.kron(GAMMAS[mu], left_op(as_[mu]) + right_op(as_[mu]))
        + np.kron(AXIALS[mu], left_op(hs_[mu]) - right_op(hs_[mu]))
        for mu in range(4)
    )
    return 0.5 * (D + D.conj().T)


def ker_ad_D(D, N):
    cols = []
    for i in range(N):
        for j in range(N):
            E = np.zeros((N, N), dtype=complex)
            E[i, j] = 1.0
            pa = np.kron(np.eye(4, dtype=complex), left_op(E))
            cols.append((D @ pa - pa @ D).ravel())
    sv = la.svdvals(np.column_stack(cols))
    return int(np.sum(sv < 1e-10))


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


def full8_eg(x, N, alpha, cF, d2):
    as_ = unpack_herm4(x[: 4 * N * N], N)
    hs_ = unpack_herm4(x[4 * N * N :], N)
    D = build_D8(as_, hs_)
    ev, U = la.eigh(D)
    e2 = ev * ev
    ex = np.exp(alpha * e2)
    E = float(np.sum(e2 * ex) / (4.0 * N) - (cF / 4.0) * np.sum(np.log(e2 + d2)))
    Vp = (1.0 + alpha * e2) * ex / (4.0 * N) - (cF / 4.0) / (e2 + d2)
    G_D = (U * (2.0 * ev * Vp)) @ U.conj().T
    G4 = G_D.reshape(4, N, N, 4, N, N)
    g_vec = []
    for mu in range(4):
        M_mu = np.einsum("sabtcd,ts->abcd", G4, GAMMAS[mu])
        G_a = np.einsum("abcb->ac", M_mu) + np.einsum("abad->bd", M_mu).T
        G_a = 0.5 * (G_a + G_a.conj().T)
        for i in range(N):
            g_vec.append(G_a[i, i].real)
        for i in range(N):
            for j in range(i + 1, N):
                g_vec.append(2.0 * G_a[i, j].real)
                g_vec.append(2.0 * G_a[i, j].imag)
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


def su2_gens(N):
    j = 0.5 * (N - 1)
    m = np.arange(j, -j - 1, -1)
    Jp = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), k=1).astype(complex)
    return [0.5 * (Jp + Jp.T), -0.5j * (Jp - Jp.T), np.diag(m).astype(complex)]


def clebsch_prod(irrep_counts, sL, sR):
    out = Counter()
    for (a, b), mult in irrep_counts.items():
        a_list = [abs(a - sL)] if (a == 0 or sL == 0) else [a - sL, a + sL]
        b_list = [abs(b - sR)] if (b == 0 or sR == 0) else [b - sR, b + sR]
        for an in a_list:
            for bn in b_list:
                out[(an, bn)] += mult
    return out


def build_ramgoolam_s3(n_sym):
    """Guralnik-Ramgoolam fuzzy S^3 from Sym^{n_sym}(C^4), n_sym = n_GR = 2n - 1, projected
    to the gamma_5-sym eigenvalue +/-1 subspace.  Returns the four X_mu, the six so(4)
    generators G_ab = P^+ Sym(Sigma_ab) P (Sigma_ab = (i/4)[gamma_a, gamma_b]) and the
    gamma_5-sym eigenvalue (+1 or -1) of each basis vector."""
    basis_tuples = list(combinations_with_replacement(range(4), n_sym))
    dim_full = 4 ** n_sym
    B = np.zeros((dim_full, len(basis_tuples)), dtype=complex)
    for col, tup in enumerate(basis_tuples):
        perms = set(permutations(tup))
        w = 1.0 / np.sqrt(len(perms))
        for p in perms:
            idx = 0
            for x in p:
                idx = idx * 4 + x
            B[idx, col] = w

    def sym_sum(M):
        out = np.zeros((dim_full, dim_full), dtype=complex)
        for r in range(n_sym):
            ops = [np.eye(4, dtype=complex)] * n_sym
            ops[r] = M
            t = ops[0]
            for o in ops[1:]:
                t = np.kron(t, o)
            out += t
        return B.conj().T @ out @ B

    G5_sym = sym_sum(g5)
    ev5, U5 = la.eigh(G5_sym)
    mask = np.abs(np.abs(ev5) - 1.0) < 1e-8
    P = U5[:, mask]
    signs = np.round(ev5[mask]).astype(int)
    Xs = [P.conj().T @ sym_sum(g) @ P for g in GAMMAS]
    Gs = []
    for a in range(4):
        for b in range(a + 1, 4):
            Sig = 0.25j * (GAMMAS[a] @ GAMMAS[b] - GAMMAS[b] @ GAMMAS[a])
            Gs.append((a, b, P.conj().T @ sym_sum(Sig) @ P))
    return Xs, Gs, signs


def covariant_vector_nullity(Gs, N):
    """Complex dimension of {(X_1..X_4) : [G_ab, X_c] = i(delta_bc X_a - delta_ac X_b)}."""
    n2 = N * N
    IN = np.eye(N, dtype=complex)
    In2 = np.eye(n2, dtype=complex)
    rows = []
    for (a, b, G) in Gs:
        adG = np.kron(G, IN) - np.kron(IN, G.T)
        for c in range(4):
            blk = np.zeros((n2, 4 * n2), dtype=complex)
            blk[:, c * n2:(c + 1) * n2] += adG
            if b == c:
                blk[:, a * n2:(a + 1) * n2] -= 1j * In2
            if a == c:
                blk[:, b * n2:(b + 1) * n2] += 1j * In2
            rows.append(blk)
    A = np.vstack(rows)
    ev = la.eigvalsh(A.conj().T @ A)
    nullity = int(np.sum(ev < 1e-9 * float(ev[-1])))
    return A, nullity, float(ev[nullity]) / float(ev[-1]) if nullity < ev.size else 0.0


def adjacent(x, y):
    return abs(x[0]-y[0]) == abs(x[1]-y[1]) == 1


def dim(x):
    # Integer pairs are twice the spins.
    return (x[0]+1)*(x[1]+1)


def schur_bound(rep):
    """Count ordered pairs of summands, including all multiplicity copies."""
    parity = [Counter(), Counter()]
    for a, b in rep:
        for c, d in rep:
            for i in range(abs(a-c), a+c+1, 2):
                for j in range(abs(b-d), b+d+1, 2):
                    parity[i % 2][i, j] += 1
    N = sum(map(dim, rep))
    _check(sum(dim(t)*m for C in parity for t, m in C.items()) == N*N, "End dimension")
    total = 0
    for ch in (0, 1):
        diff = Counter()
        for p, C in enumerate(parity):
            slot = ch ^ p
            for t, count in C.items():
                for delta in (-1, 1):
                    u = list(t)
                    u[slot] += delta
                    if u[slot] >= 0:
                        diff[tuple(u)] += (1-2*p)*count
        total += sum(abs(m)*dim(t) for t, m in diff.items())
    return total


def enumerate_modules():
    labels = [(i, j) for i in range(12) for j in range(12) if dim((i,j)) <= 12]

    def multisets(n, start=0):
        if not n:
            yield ()
        for k in range(start, len(labels)):
            x = labels[k]
            if dim(x) <= n:
                for tail in multisets(n - dim(x), k):
                    yield (x,) + tail

    def connected_mf(rep):
        if len(set(rep)) < len(rep):
            return False
        reached = {rep[0]}
        while True:
            new = {x for x in rep if x not in reached and any(adjacent(x,y) for y in reached)}
            if not new:
                return len(reached) == len(rep)
            reached.update(new)

    S, L, R, V, A, B, C, D = (0,0),(1,0),(0,1),(1,1),(0,2),(2,0),(1,2),(2,1)
    expected = {
        4: (1,24,24,[(R,L)]), 5: (2,36,36,[(S,V)]), 6: (4,52,None,[]),
        7: (10,60,60,[(A,V),(V,B)]), 8: (18,76,76,[(R,C),(L,D)]),
        9: (33,104,None,[]), 10: (59,80,80,[(A,V,B)]),
        11: (105,100,100,[(S,A,V,B)]), 12: (174,116,128,[(C,D)])}
    rows = []
    for N in range(4,13):
        reps = {rep: schur_bound(rep) for rep in multisets(N)
                if any(adjacent(x,y) for x in rep for y in rep)}
        connected = {r: k for r,k in reps.items() if connected_mf(r)}
        low = min(reps.values())
        restricted = min(connected.values(), default=None)
        winners = [r for r,k in connected.items() if k == restricted]
        count, lb, mf, types = expected[N]
        _check(len(reps) == count and low == lb, f"N={N} count {len(reps)} or minimum {low}")
        _check(restricted == mf and set(winners) == set(types), f"N={N} connected {restricted}, {winners}")
        if N == 6:
            _check(set(reps) == {(S,S,V),(R,L,L),(R,R,L),(S,S,R,L)}, "N=6 classification")
        rows.append(dict(N=N, dim_D=4*N*N, count=len(reps), universal=low,
                         connected_mf_min=restricted, connected_mf_winners=winners,
                         modules=[dict(twice_spins=r, bound=k, connected_mf=r in connected)
                                  for r,k in reps.items()]))
    return rows


def scalar_vector_five():
    E = np.eye(5, dtype=complex)
    X = [np.outer(E[0], e) + np.outer(e, E[0]) for e in E[1:]]
    G = [(a,b,1j*(X[a]@X[b]-X[b]@X[a])) for a in range(4) for b in range(a+1,4)]
    M, mult, _ = covariant_vector_nullity(G, 5)
    residual = float(la.norm(M @ np.ravel(X)))
    _check(residual == 0 and mult == 2, "N=5 vector covariance")
    D = build_D8(np.zeros_like(X), X)
    K = [left_op(h)-right_op(h) for h in X]
    lap = sum(k @ k for k in K)
    kd = int(np.sum(abs(la.eigvalsh(D)) < 1e-8))
    kl = int(np.sum(abs(la.eigvalsh(lap)) < 1e-8))
    _check(D.shape == (100,100) and kd == 36 and kl == 1, "N=5 kernels")
    return dict(N=5, tot_dim=len(D), ker_DK=kd, ker_Delta_mod=kl, covariance_residual=residual)


def finite_comparison(X, bound):
    """Strict convexity in r^2. Use the fixed r=1/N sphere for the IR constant."""
    N = len(X[0])
    cf = 0.25
    def V(x, d):
        return x*np.exp(x)/(4*N) - cf/4*np.log(x+d)

    def radial(mats, zeros):
        w = la.eigvalsh(build_D8(np.zeros_like(mats), mats))**2
        _check(np.count_nonzero(w < 1e-16) == zeros, "radial kernel")
        def deriv(u):
            y = u*w
            return float(w @ ((1+y)*np.exp(y)/(4*N)-cf/4/(y+0.005)))
        u = spo.brentq(deriv, 0., 10/max(w), xtol=1e-16)
        _check(abs(deriv(u)) < 1e-8, "radial stationarity")
        return dict(r=float(np.sqrt(u)), E=float(sum(V(w*u,0.005)))), w

    cov, _ = radial(X, bound)
    sphere, ws = radial(su2_gens(N)+[np.zeros_like(X[0])], 4)
    gap = cov["E"] - sphere["E"]
    _check(gap > 0, "finite regulator gap")
    if N == 4:
        _check(round(cov["E"],4) == 12.1647 and round(sphere["E"],4) == 8.3452, "N=4 energies")
    xmin = spo.brentq(lambda x:(1+x)**2*np.exp(x)-N*cf,0,10)
    C = float(np.sum(V(ws[ws>1e-16]/N**2,0)) - (4*N*N-bound)*min(0.,V(xmin,1)))
    _check(C > 0, "IR comparison constant")
    return dict(covariant=cov, sphere=sphere, gap=gap, C_fixed_unit_sphere_scale=C)


def main():
    t_start = time.perf_counter()
    rng = np.random.default_rng(2026121321)
    results = {"script": "verify_8matrix_flat_collapse_and_ramgoolam_obstruction.py",
               "parameter_point": {"alpha": 1.0, "c_F": 0.25, "delta2": 0.005},
               "norm_convention": "Frobenius norm for all matrix residuals"}

    # =====================================================================
    # THEOREM 2.1 (No-Go H): Full 8-Matrix Barrett Flat-Spectrum Collapse
    # =====================================================================
    print("=== Theorem 2.1 (No-Go H): Full 8-Matrix Flat-Spectrum Collapse ===")
    alpha, cF = 1.0, 0.25

    def flat_x_star(N, d2):
        return float(
            spo.brentq(
                lambda x: (1.0 + alpha * x) * np.exp(alpha * x) / (4.0 * N) - (cF / 4.0) / (x + d2),
                1e-9,
                10.0,
                xtol=1e-14,
            )
        )

    def flat_E_min(N, d2):
        xs = flat_x_star(N, d2)
        return xs, float(4 * N * N * (xs * np.exp(alpha * xs) / (4.0 * N) - (cF / 4.0) * np.log(xs + d2)))

    def energy_of(D, N, d2=0.005):
        ev2 = la.eigvalsh(D) ** 2
        return float(np.sum(ev2 * np.exp(alpha * ev2)) / (4.0 * N) - (cF / 4.0) * np.sum(np.log(ev2 + d2)))

    # (a) Scalar collapse at N = 2, 3, 4
    scalar_checks = {}
    for N in [2, 3, 4]:
        xs, E_th = flat_E_min(N, 0.005)
        Z = np.zeros((N, N), dtype=complex)
        a1 = 0.5 * np.sqrt(xs) * np.eye(N, dtype=complex)
        D = build_D8([a1, Z, Z, Z], [Z, Z, Z, Z])
        err_flat = float(la.norm(D @ D - xs * np.eye(4 * N * N)))
        kd = ker_ad_D(D, N)
        _check(err_flat < 1e-13 and kd == N * N, f"(a) Scalar flat collapse failed at N={N}")
        scalar_checks[f"N={N}"] = {"x_star": xs, "E_global_min": E_th, "err_D2_flat": err_flat, "ker_ad_D": kd}
    print("  (a) Scalar anticommutator collapse verified at N = 2, 3, 4.")

    # (b) Traceless involution collapse at even N = 2, 4, 6
    involution_checks = {}
    for N in [2, 4, 6]:
        xs, E_th = flat_E_min(N, 0.005)
        Z = np.zeros((N, N), dtype=complex)
        U = np.diag([1.0] * (N // 2) + [-1.0] * (N // 2)).astype(complex)
        c = 0.5 * np.sqrt(xs)
        D = build_D8([c * U, Z, Z, Z], [c * U, Z, Z, Z])
        err_flat = float(la.norm(D @ D - xs * np.eye(4 * N * N)))
        kd = ker_ad_D(D, N)
        E_val = energy_of(D, N)
        _check(
            err_flat < 1e-13 and kd == (N * N) // 2 and abs(E_val - E_th) < 1e-12,
            f"(b) Traceless involution collapse failed at N={N}",
        )
        involution_checks[f"N={N}"] = {
            "x_star": xs,
            "E_global_min": E_th,
            "err_D2_flat": err_flat,
            "err_E_vs_global_min": abs(E_val - E_th),
            "ker_ad_D": kd,
            "expected_ker_N2_over_2": (N * N) // 2,
        }
        print(f"  (b) Traceless involution N={N}: x*={xs:.6f}, ||D^2-x*I||_F={err_flat:.2e}, dim ker(ad_D)={kd} (=N^2/2)")

    # (c) Two-axis normalized steered collapse (even N = 2, 4, 6) + tied-h remark
    steered_exact_checks = {}
    tied_checks = {}
    for N in [2, 4, 6]:
        xs, E_th = flat_E_min(N, 0.005)
        c_st = float(spo.brentq(lambda c: 8.0 * (c * c + np.log(np.cosh(c)) ** 2) - xs, 1e-9, 5.0, xtol=1e-15))
        b_st_ex = float(np.log(np.cosh(c_st)))
        Z = np.zeros((N, N), dtype=complex)
        U = np.diag([1.0] * (N // 2) + [-1.0] * (N // 2)).astype(complex)
        IN = np.eye(N, dtype=complex)
        # rho_0 = I/N => h_0 = ln(N) I; rho'_1 = e^{-c U}/(N cosh c) => a_1 = h'_1 - h_0 = c U + b I
        # rho'_2 = e^{+c U}/(N cosh c) => a_2 = h'_2 - h_0 = -c U + b I.  Only a_mu is tied to the
        # normalized steered states; the commutator data h_1 = h_2 = c U are free Hermitian matrices.
        a1_s = c_st * U + b_st_ex * IN
        a2_s = -c_st * U + b_st_ex * IN
        tr_rho1 = float(np.trace(la.expm(-(np.log(N) * IN + a1_s))).real)
        tr_rho2 = float(np.trace(la.expm(-(np.log(N) * IN + a2_s))).real)
        D_sx = build_D8([a1_s, a2_s, Z, Z], [c_st * U, c_st * U, Z, Z])
        err_flat = float(la.norm(D_sx @ D_sx - xs * np.eye(4 * N * N)))
        kd_sx = ker_ad_D(D_sx, N)
        E_val = energy_of(D_sx, N)
        _check(
            abs(tr_rho1 - 1.0) < 1e-13
            and abs(tr_rho2 - 1.0) < 1e-13
            and err_flat < 1e-13
            and kd_sx == (N * N) // 2
            and abs(E_val - E_th) < 1e-12,
            f"(c) Two-axis normalized steered collapse failed at N={N}",
        )
        steered_exact_checks[f"N={N}"] = {
            "c": c_st,
            "b_ln_cosh_c": b_st_ex,
            "tr_rho_1": tr_rho1,
            "tr_rho_2": tr_rho2,
            "err_D2_flat": err_flat,
            "err_E_vs_global_min": abs(E_val - E_th),
            "ker_ad_D": kd_sx,
        }
        # Remark: tie h_2 to the traceless part of h'_2 (h_2 = -c U) -> flatness broken
        D1 = build_D8([a1_s, Z, Z, Z], [c_st * U, Z, Z, Z])
        D2t = build_D8([Z, a2_s, Z, Z], [Z, -c_st * U, Z, Z])
        anti = D1 @ D2t + D2t @ D1
        predicted = -8j * b_st_ex * c_st * np.kron(g1 @ g2 @ g5, left_op(U) - right_op(U))
        err_formula = float(la.norm(anti - predicted))
        D_t = D1 + D2t
        viol = float(la.norm(D_t @ D_t - xs * np.eye(4 * N * N)))
        E_t = energy_of(D_t, N)
        _check(err_formula < 1e-13 and viol > 1e-3 and E_t - E_th > 1e-6,
               f"(c) Tied-h remark failed at N={N}: formula {err_formula}, violation {viol}, excess {E_t - E_th}")
        tied_checks[f"N={N}"] = {
            "anticommutator_formula_err": err_formula,
            "predicted_anticommutator_norm": float(la.norm(predicted)),
            "flatness_violation": viol,
            "E_excess_over_flat_min": E_t - E_th,
            "sixteen_bc": 16.0 * b_st_ex * c_st,
        }
        print(f"  (c) 2-axis steered N={N}: c={c_st:.6f}, ||D^2-x*I||_F={err_flat:.2e}, dim ker(ad_D)={kd_sx}; "
              f"tied h_2=-cU: formula err {err_formula:.1e}, ||D^2-x*I||_F={viol:.4f}, dE={E_t - E_th:.2e}")

    # (d) One-axis normalized steered comparison at N = 4 vs computed fuzzy S^2_4 reference
    U4 = np.diag([1.0, 1.0, -1.0, -1.0]).astype(complex)
    Z4 = np.zeros((4, 4), dtype=complex)
    J4 = su2_gens(4)

    def s2_energy(r, d2=0.005):
        return energy_of(build_D8([Z4, Z4, Z4, Z4], [r * J4[0], r * J4[1], r * J4[2], Z4]), 4, d2)

    opt_s2 = spo.minimize_scalar(s2_energy, bounds=(1e-3, 2.0), method="bounded", options={"xatol": 1e-12})
    E_S2_4 = float(opt_s2.fun)

    def steered_pair_E(params, d2=0.005):
        cA, cK = params
        b = float(np.log(np.cosh(cA)))
        a1 = cA * U4 + b * np.eye(4, dtype=complex)
        h1 = cK * U4
        D = build_D8([a1, Z4, Z4, Z4], [h1, Z4, Z4, Z4])
        return energy_of(D, 4, d2)

    res_st = spo.minimize(steered_pair_E, [0.3, 0.3], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
    cA_st, cK_st = float(res_st.x[0]), float(res_st.x[1])
    b_st = float(np.log(np.cosh(cA_st)))
    D_st = build_D8([cA_st * U4 + b_st * np.eye(4, dtype=complex), Z4, Z4, Z4], [cK_st * U4, Z4, Z4, Z4])
    ev_st = np.sort(np.abs(la.eigvalsh(D_st)))
    kd_st = ker_ad_D(D_st, 4)
    _check(res_st.success and opt_s2.success, "guided or radial optimisation failed")
    _check(float(res_st.fun) < E_S2_4 and kd_st == 8, f"(d) One-axis steered comparison failed: E={res_st.fun}, E_S2_4={E_S2_4}, kd={kd_st}")
    steered_check = {
        "start": [0.3, 0.3],
        "cA": cA_st,
        "cK": cK_st,
        "trace_shift_ln_cosh_cA": b_st,
        "E_steered_submanifold": float(res_st.fun),
        "E_flat_unconstrained": flat_E_min(4, 0.005)[1],
        "E_pure_DK_fuzzy_S2_4_computed": E_S2_4,
        "r_star_S2_4": float(opt_s2.x),
        "abs_ev_min": float(ev_st[0]),
        "abs_ev_max": float(ev_st[-1]),
        "ker_ad_D": kd_st,
    }
    print(f"  (d) One-axis steered N=4: E={res_st.fun:.5f} < E(S^2_4)={E_S2_4:.5f} (computed), |ev| in [{ev_st[0]:.4f},{ev_st[-1]:.4f}], dim ker(ad_D)={kd_st}")

    # (e) Connected irreducible flat counterexample at N = 2 (dim ker ad_D = 1)
    xs2, _ = flat_E_min(2, 0.005)
    c_ir = float(np.sqrt(xs2 / 8.0))
    Z2 = np.zeros((2, 2), dtype=complex)
    D_ir = build_D8([c_ir * sx, c_ir * sz, Z2, Z2], [c_ir * sx, -c_ir * sz, Z2, Z2])
    err_ir = float(la.norm(D_ir @ D_ir - xs2 * np.eye(16)))
    kd_ir = ker_ad_D(D_ir, 2)
    _check(err_ir < 1e-13 and kd_ir == 1, f"(e) Irreducible flat N=2 counterexample failed: err={err_ir}, kd={kd_ir}")
    connected_flat_check = {"N": 2, "x_star": xs2, "c": c_ir, "err_D2_flat": err_ir, "ker_ad_D": kd_ir}
    print(f"  (e) Connected irreducible flat counterexample N=2: ||D^2-x*I||_F={err_ir:.2e}, dim ker(ad_D)={kd_ir}")

    # (f) Analytic gradient FD check & unconstrained full 8-matrix L-BFGS-B at N = 4 (one start per delta^2)
    x_fd = rng.standard_normal(8 * 16) * 0.2
    _, g_an = full8_eg(x_fd, 4, alpha, cF, 0.05)
    fd_err = 0.0
    for idx in [0, 7, 31, 64, 95, 120]:
        xp = x_fd.copy()
        xp[idx] += 1e-6
        xm = x_fd.copy()
        xm[idx] -= 1e-6
        gn = (full8_eg(xp, 4, alpha, cF, 0.05)[0] - full8_eg(xm, 4, alpha, cF, 0.05)[0]) / 2e-6
        fd_err = max(fd_err, abs(g_an[idx] - gn) / max(1.0, abs(gn)))
    _check(fd_err < 1e-7, f"(f) Full 8-matrix gradient FD mismatch: {fd_err}")

    opt8_checks = {}
    for d2 in [0.05, 0.005]:
        xs, E_th = flat_E_min(4, d2)
        x0 = rng.standard_normal(8 * 16) * 0.25
        res = spo.minimize(full8_eg, x0, args=(4, alpha, cF, d2), method="L-BFGS-B", jac=True, options={"maxiter": 400})
        as_ = unpack_herm4(res.x[:64], 4)
        hs_ = unpack_herm4(res.x[64:], 4)
        D = build_D8(as_, hs_)
        ev = np.sort(np.abs(la.eigvalsh(D)))
        spread = float(ev[-1] - ev[0])
        _check(abs(res.fun - E_th) < 1e-6 and spread < 1e-3, f"(f) Unconstrained 8-matrix opt did not hit flat min at d2={d2}")
        opt8_checks[f"d2={d2}"] = {
            "n_random_starts": 1,
            "start_scale": 0.25,
            "lbfgs_success": bool(res.success),
            "lbfgs_nit": int(res.nit),
            "E_opt": float(res.fun),
            "E_flat_global_min": E_th,
            "E_diff": abs(float(res.fun) - E_th),
            "sqrt_x_star": float(np.sqrt(xs)),
            "abs_ev_min": float(ev[0]),
            "abs_ev_max": float(ev[-1]),
            "abs_ev_spread": spread,
            "ker_D": int(np.sum(ev < 1e-5)),
        }
        print(f"  (f) Unconstrained 8-matrix opt N=4 d2={d2} (1 start): E={res.fun:.6f} (flat={E_th:.6f}), |ev| in [{ev[0]:.5f},{ev[-1]:.5f}]")

    results["theorem_2_1_nogo_h_8matrix_collapse"] = {
        "a_scalar_collapse": scalar_checks,
        "b_traceless_involution_collapse": involution_checks,
        "c_two_axis_normalized_steered_collapse": steered_exact_checks,
        "c_remark_tied_h_breaks_flatness": tied_checks,
        "d_one_axis_steered_comparison_N4": steered_check,
        "e_connected_irreducible_flat_counterexample_N2": connected_flat_check,
        "f_gradient_fd_max_rel_err": fd_err,
        "f_unconstrained_N4_opt": opt8_checks,
    }

    # =====================================================================
    # THEOREM 2.2 (No-Go I): SO(4) Chiral Zero-Mode Obstruction on Ramgoolam S^3_F(n)
    # =====================================================================
    print("=== Theorem 2.2 (No-Go I): SO(4) Chiral Zero-Mode Obstruction on Ramgoolam S^3_F(n) ===")
    # (a) Clebsch-Gordan multiplicity subtraction, n = 1..10
    schur_table = []
    for n in range(1, 11):
        diag = Counter()
        for a in range(n + 1):
            for b in range(n):
                diag[(a, b)] += 1
        for a in range(n):
            for b in range(n + 1):
                diag[(a, b)] += 1
        off = Counter()
        for a2 in range(1, 2 * n, 2):
            for b2 in range(1, 2 * n, 2):
                off[(a2 / 2.0, b2 / 2.0)] += 2
        sp1 = clebsch_prod(diag, 0.5, 0.0)
        sp2 = clebsch_prod(off, 0.0, 0.5)
        lb_A = 0
        for k in set(sp1.keys()) | set(sp2.keys()):
            diff = abs(sp1[k] - sp2[k])
            if diff > 0:
                lb_A += diff * int(round((2 * k[0] + 1) * (2 * k[1] + 1)))
        total_lb = 2 * lb_A
        formula = 8 * n * n * (n + 2)
        N_ram = 2 * n * (n + 1)
        _check(total_lb == formula, f"(a) Schur formula mismatch at n={n}: {total_lb} != {formula}")
        schur_table.append({"n": n, "n_GR": 2 * n - 1, "N_n": N_ram, "tot_dim_4N2": 4 * N_ram * N_ram, "exact_schur_lb": total_lb})
    print("  (a) Verified exact SO(4) Schur lower bound 8 n^2 (n+2) for all n = 1..10 (n=1:24, n=2:128, n=3:360, n=10:9600).")

    # (b) Parameterised SO(4)-covariant Hermitian octet family (z_A, z_K) at n = 1, 2
    rng_cov = np.random.default_rng(2026121399)
    zA_grid = [0.0, 0.5, 0.5j, 0.5 * np.exp(1j * np.pi / 3), 1.3 * np.exp(2j * np.pi / 3), np.exp(-1j * np.pi / 7)]
    zK_grid = [0.0, 1.0, 1j, 0.7 * np.exp(-1j * np.pi / 5), np.exp(1j * np.pi / 4)]
    family = {}
    ram_data = {}
    for n_val in [1, 2]:
        Xs, Gs, signs = build_ramgoolam_s3(2 * n_val - 1)
        N_r = Xs[0].shape[0]
        ram_data[n_val] = Xs
        Pp = np.diag((signs > 0).astype(float)).astype(complex)
        Pm = np.diag((signs < 0).astype(float)).astype(complex)
        A_cov, nullity, gap_ratio = covariant_vector_nullity(Gs, N_r)
        _check(nullity == 2, f"(b) Covariant vector space at n={n_val} has complex dimension {nullity} != 2")

        def Xz(z, Xs=Xs, Pp=Pp, Pm=Pm):
            return [z * (Pp @ X @ Pm) + np.conj(z) * (Pm @ X @ Pp) for X in Xs]

        res_std = float(la.norm(A_cov @ np.concatenate([X.ravel() for X in Xs])))
        v1 = np.concatenate([X.ravel() for X in Xz(1.0)])
        vi = np.concatenate([X.ravel() for X in Xz(1j)])
        res_fam = max(float(la.norm(A_cov @ v1)), float(la.norm(A_cov @ vi)))
        rank_fam = int(np.sum(la.svdvals(np.column_stack([v1, vi])) > 1e-10))
        herm_err = max(float(la.norm(X - X.conj().T)) for X in Xz(0.5 * np.exp(1j * 0.7)))
        _check(res_std < 1e-10 and res_fam < 1e-10 and rank_fam == 2 and herm_err < 1e-12,
               f"(b) Covariant family check failed at n={n_val}: {res_std}, {res_fam}, rank {rank_fam}, herm {herm_err}")
        bound = 8 * n_val * n_val * (n_val + 2)
        pts = [(za, zk) for za in zA_grid for zk in zK_grid if not (za == 0.0 and zk == 0.0)]
        if n_val == 2:
            pts = [(0.0, 1.0), (1.0, 0.0), (0.5, 1.0), (0.5j, 1.0), (0.5 * np.exp(1j * np.pi / 3), np.exp(1j * np.pi / 4)),
                   (1.3 * np.exp(2j * np.pi / 3), 0.7 * np.exp(-1j * np.pi / 5)), (1j, 1.0), (np.exp(-1j * np.pi / 7), 1j)]
        for _ in range(4):
            zz = rng_cov.standard_normal(4)
            pts.append((complex(zz[0], zz[1]), complex(zz[2], zz[3])))
        kers = []
        for za, zk in pts:
            D_f = build_D8(Xz(za), Xz(zk))
            kz = int(np.sum(np.abs(la.eigvalsh(D_f)) < 1e-8))
            kers.append(kz)
        _check(min(kers) >= bound, f"(b) Covariant octet below bound at n={n_val}: min ker {min(kers)} < {bound}")
        # The complex lines z_A=+/-i z_K require equal magnitudes.
        jump = {}
        for sign in (1,-1):
            z = 0.7+0.4j
            special = build_D8(Xz(sign*1j*z), Xz(z))
            kz = int(np.sum(abs(la.eigvalsh(special)) < 1e-8))
            unequal = build_D8(Xz(sign*0.5j*z), Xz(z))
            control = int(np.sum(abs(la.eigvalsh(unequal)) < 1e-8))
            d = N_r//2
            rank = 2*d*d if sign == 1 else 2*d*d - (2*n_val+2)*n_val**2
            expected = {1: (32,48), 2: (288,384)}[n_val][sign < 0]
            _check(kz == 4*N_r*N_r - 4*rank == expected, f"phase line {sign}: {kz}")
            _check(control == bound, "unequal amplitude control")
            jump[f"{sign:+d}i"] = dict(kernel=kz, unequal_half_amplitude=control, block_rank=rank)
        _check(Counter(kers) == ({24:33} if n_val == 1 else {128:11,288:1}), "sample counts")
        family[f"n={n_val}_N={N_r}"] = {
            "extra_phase_line_tests": jump,
            "complex_dim_covariant_vectors": nullity,
            "normal_matrix_gap_ratio": gap_ratio,
            "standard_X_residual": res_std,
            "family_residual": res_fam,
            "n_samples": len(pts),
            "bound_8n2_np2": bound,
            "ker_min": int(min(kers)),
            "ker_max": int(max(kers)),
            "n_samples_saturating_bound": int(sum(1 for k in kers if k == bound)),
        }
        print(f"  (b) n={n_val} (N={N_r}): covariant vector space dim_C = {nullity}; {len(pts)} octets (z_A, z_K): ker in [{min(kers)}, {max(kers)}] >= {bound}")

    # (c) Direct matrix checks at n = 1 (N = 4) and n = 2 (N = 12)
    X4 = GAMMAS
    X12 = ram_data[2]
    R2_12 = la.eigvalsh(sum(X @ X for X in X12))
    _check(la.norm(R2_12 - 12.0 * np.ones(12)) < 1e-11, f"(c) Ramgoolam N=12 R^2 not constant 12: {R2_12}")
    direct_ram = {}
    for label, Xs, n_val in [("n=1_N=4", X4, 1), ("n=2_N=12", X12, 2)]:
        N_r = Xs[0].shape[0]
        Ks_r = [left_op(X) - right_op(X) for X in Xs]
        Del_r = sum(K @ K for K in Ks_r)
        ker_del = int(np.sum(la.eigvalsh(0.5 * (Del_r + Del_r.conj().T)) < 1e-8))
        _check(ker_del == 1, f"(c) Expected ker(Delta_mod)=1 on Ramgoolam {label}, got {ker_del}")
        expected_z = 8 * n_val * n_val * (n_val + 2)
        sub = {"N": N_r, "tot_dim": 4 * N_r * N_r, "ker_Delta_mod": ker_del, "expected_8n2_np2": expected_z}
        for cname, a_sc, k_sc in [("pure_DK", 0.0, 1.0), ("pure_DA", 1.0, 0.0), ("mixed_0p5A_1K", 0.5, 1.0)]:
            D_r = build_D8([a_sc * X for X in Xs], [k_sc * X for X in Xs])
            ev_r = np.abs(la.eigvalsh(D_r))
            kz = int(np.sum(ev_r < 1e-8))
            _check(kz == expected_z, f"(c) Ramgoolam {label} {cname} ker={kz} != {expected_z}")
            sub[f"ker_{cname}"] = kz
        sub["finite_delta2_comparison"] = finite_comparison(Xs, expected_z)
        direct_ram[label] = sub
        print(f"  (c) Direct matrix check {label}: ker(Del)={ker_del}, ker(DK)=ker(DA)=ker(mixed)={expected_z}/{4 * N_r * N_r}")

    # (d) Symmetry-breaking control: scalar a_1 = I_4 breaks SO(4) vector covariance
    D_break = build_D8([np.eye(4, dtype=complex), Z4, Z4, Z4], X4)
    ev_br = np.sort(np.abs(la.eigvalsh(D_break)))
    ker_br = int(np.sum(ev_br < 1e-8))
    _check(ker_br == 0 and ev_br[0] > 0.4, f"(d) SO(4)-breaking control failed: ker={ker_br}, min={ev_br[0]}")
    print(f"  (d) SO(4)-breaking control (a_1=I_4 + h=g_mu, N=4): ker(D)={ker_br}/64, min|ev|={ev_br[0]:.5f}")

    results["theorem_2_2_nogo_i_ramgoolam_obstruction"] = {
        "all_modules_N4_to_N12_twice_spins": enumerate_modules(),
        "scalar_plus_vector_N5": scalar_vector_five(),
        "index_convention": "n = (n_GR + 1)/2, n_GR = 2n - 1 = symmetric power of C^4 (Guralnik-Ramgoolam)",
        "a_schur_clebsch_gordan_n1_to_n10": schur_table,
        "b_covariant_octet_family_zA_zK": family,
        "c_direct_matrix_checks": direct_ram,
        "d_so4_breaking_scalar_control_N4": {"ker_D": ker_br, "min_abs_ev": float(ev_br[0])},
    }
    results["checks"] = CHECKS.copy()
    print(f"Checks: {CHECKS}")
    results["all_checks_passed"] = CHECKS["failed"] == 0

    out_path = pathlib.Path(__file__).resolve().parent / "eight_matrix_collapse_and_ramgoolam_obstruction_results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(f"ALL CHECKS PASSED -> {out_path.name} ({time.perf_counter() - t_start:.2f} s)")


if __name__ == "__main__":
    main()
