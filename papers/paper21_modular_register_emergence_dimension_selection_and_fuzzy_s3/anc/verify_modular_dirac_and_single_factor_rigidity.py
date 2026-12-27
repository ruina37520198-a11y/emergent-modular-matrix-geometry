#!/usr/bin/env python3
r"""
Paper XXI (Part III, Monograph 1) -- Ancillary Script 1:
Modular-Register Emergence of Barrett Spectral Geometry and Single-Factor Rigidity

Dependencies: NumPy and SciPy only (no PyTorch). Every check uses the
always-on helper _check(), which raises RuntimeError and therefore remains
active under `python -O`. Matrices act on H_GNS = M_N(C) in the row-stacked
basis vec(X)[i*N + j] = X[i, j].

  - Theorem 2.1: direct GNS Tomita-Takesaki construction (matrix M_S built from
    S(a rho_w^{1/2}) = a^dag rho_s^{1/2}) of K_w = -ln(Delta_w) and of the
    antisymmetrized relative generator A_{s|w} = -ln(Delta_{s|w}) + ln(Delta_{w|s})
    on M_N(C) (N = 3, 4); checks the commutator/anticommutator identities, the
    J-parities and Connes' zeroth- and first-order conditions.
  - Theorem 2.2(a): numerical SVD of the real-linear first-order + J-parity
    system on Herm(N^2) (N = 2, 3): solution dimensions N^2 (eps' = +1) and
    N^2 - 1 (eps' = -1). The smallest nonzero singular value 2.000 is the
    nonzero eigenvalue of the J-parity block X -> J X J^-1 - eps' X (an
    involution minus eps' times the identity has singular values 0 or 2).
  - Theorem 2.2(b): dim ker [K_w, pi(.)] = N at N = 4 (disconnected distance).
  - Theorem 2.2(c): N = 200 spectral dimensions for the uniform (hard-edge)
    density on [-1, 1] compared with the exact continuum heat trace of
    g(u) = (2 - |u|)/4 and with the hard-edge rate 1 - 1/(2 sqrt(pi sigma));
    the gapped eps' = +1 example on [1, 2] (d_s(2) > 16); and the gapless-edge
    example rho(v) = 2v on [0, 1] (g(u) = (2/3) u^3 near 0, d_s -> 4).
  - Theorem 2.3(a,b): k = 2 Jordan-Wigner register (KO-dimension 4 signs),
    eight conditional states steered from one pure state |Psi_SE>, the
    (4,0) Barrett operator D_mod, its axioms and the finite diameter bound.
  - Theorem 2.3(c): eight-matrix Lorentzian Krein operator D_Lor^(8) with
    C_imag = i gamma^3 (J^2 = +1, J gamma_M = -gamma_M J, J eta = -eta J),
    uniform J-parity, Krein self-adjointness and first-order condition.
  - Remark (inner modular flow): Delta_{rho_5}^{it} = Ad(exp(-i t h_5)) acts by
    conjugation on A_1 and K_1 (one relative and one self-modular generator
    are tested); this is the standard inner modular automorphism of the single
    state rho_5 and no dynamical relation to D_Lor^(8) is claimed.
  - Remark (sampled d_s contrast): unconstrained random Hermitian Gaussian
    8-matrix operator at N = 16 (not the steered subfamily) on the window
    sigma in [0.005, 1] (d_s still rising at the upper endpoint), versus the
    six-generator fuzzy S^2_100 x S^2_100 comparator Laplacian
    sum_{a=1}^6 [J_a, .]^2 (spectrum l(l+1) + l'(l'+1)); note that
    Delta_mod = sum_{mu=1}^4 K_mu^2 has four generators.

Outputs: `modular_dirac_and_single_factor_rigidity_results.json` (LF, sorted keys).
"""

import json
import os
import pathlib

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import scipy.integrate as spi
import scipy.linalg as la


def _check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def continuum_ds(g_pieces, sigma):
    """Continuum d_s = -2 sigma P'(sigma) / P(sigma) for P(sigma) = int g(u) exp(-sigma u^2) du.

    g_pieces is a list of (callable, a, b) giving g on [a, b] (zero elsewhere).
    """
    P = 0.0
    mP = 0.0
    for fn, a, b in g_pieces:
        p_val, _ = spi.quad(lambda u: fn(u) * np.exp(-sigma * u * u), a, b, epsabs=0.0, epsrel=1e-11, limit=400)
        m_val, _ = spi.quad(lambda u: u * u * fn(u) * np.exp(-sigma * u * u), a, b, epsabs=0.0, epsrel=1e-11, limit=400)
        P += p_val
        mP += m_val
    return float(2.0 * sigma * mP / P)


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def J_swap_matrix(N):
    P = np.zeros((N * N, N * N), dtype=complex)
    for i in range(N):
        for j in range(N):
            P[j * N + i, i * N + j] = 1.0
    return P


def apply_J_conj(M, P):
    return P @ M.conj() @ P


def rand_mat(rng, N):
    return rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))


def rand_faithful_state(rng, N):
    G = rand_mat(rng, N)
    R = G @ G.conj().T + 0.5 * np.eye(N)
    return R / np.trace(R)


def exact_tomita_relative_modular(rho_sigma, rho_omega):
    """Direct GNS Tomita operator S_{sigma|omega}(a rho_omega^{1/2}) = a^dag rho_sigma^{1/2}."""
    N = rho_omega.shape[0]
    d = N * N
    r1_half = la.sqrtm(rho_omega)
    r2_half = la.sqrtm(rho_sigma)
    r1_inv_half = la.inv(r1_half)
    S_lin = np.zeros((d, d), dtype=complex)
    for i in range(N):
        for j in range(N):
            E_ji = np.zeros((N, N), dtype=complex)
            E_ji[j, i] = 1.0
            out = r1_inv_half @ E_ji @ r2_half
            S_lin[:, i * N + j] = out.reshape(-1)
    Delta = S_lin.T @ S_lin.conj()
    Delta = 0.5 * (Delta + Delta.conj().T)
    evals, evecs = la.eigh(Delta)
    _check(np.all(evals > 0.0), f"Non-positive Delta eigenvalues: {evals.min()}")
    K = evecs @ np.diag(-np.log(evals)) @ evecs.conj().T
    return Delta, K


def spectral_dim(e2, sigmas):
    out = []
    for s in sigmas:
        w = np.exp(-s * e2)
        P = float(np.sum(w))
        dP = float(-np.sum(e2 * w))
        out.append(float(-2.0 * s * dP / P))
    return out


def main():
    rng = np.random.default_rng(2026121301)
    results = {"script": "verify_modular_dirac_and_single_factor_rigidity.py"}

    # =====================================================================
    # THEOREM 2.1: Exact Tomita-Takesaki <-> Connes 0th & 1st Order
    # =====================================================================
    print("=== Theorem 2.1: Direct Tomita-Takesaki -> Connes 0th & 1st Order ===")
    thm21 = {}
    for N in [3, 4]:
        P = J_swap_matrix(N)
        rho1 = rand_faithful_state(rng, N)
        rho2 = rand_faithful_state(rng, N)
        h1 = -la.logm(rho1)
        h2 = -la.logm(rho2)

        _, K_self = exact_tomita_relative_modular(rho1, rho1)
        _, K_21 = exact_tomita_relative_modular(rho2, rho1)
        _, K_12 = exact_tomita_relative_modular(rho1, rho2)
        A_21 = K_21 - K_12

        err_K = float(la.norm(K_self - (left_op(h1) - right_op(h1))))
        err_A = float(la.norm(A_21 - (left_op(h2 - h1) + right_op(h2 - h1))))
        err_JK = float(la.norm(apply_J_conj(K_self, P) + K_self))
        err_JA = float(la.norm(apply_J_conj(A_21, P) - A_21))

        max_0 = max_1K = max_1A = 0.0
        for _ in range(12):
            a, b = rand_mat(rng, N), rand_mat(rng, N)
            pa = left_op(a)
            pb_opp = apply_J_conj(left_op(b.conj().T), P)
            max_0 = max(max_0, float(la.norm(pa @ pb_opp - pb_opp @ pa)))
            cK = K_self @ pa - pa @ K_self
            cA = A_21 @ pa - pa @ A_21
            max_1K = max(max_1K, float(la.norm(cK @ pb_opp - pb_opp @ cK)))
            max_1A = max(max_1A, float(la.norm(cA @ pb_opp - pb_opp @ cA)))

        _check(err_K < 1e-11 and err_A < 1e-11, f"Thm 2.1 identity error at N={N}")
        _check(err_JK < 1e-11 and err_JA < 1e-11, f"Thm 2.1 J-parity error at N={N}")
        _check(max_0 < 1e-14 and max_1K < 1e-11 and max_1A < 1e-11, f"Thm 2.1 Connes error at N={N}")
        thm21[f"N={N}"] = {
            "err_K_commutator": err_K,
            "err_A_anticommutator": err_A,
            "err_J_parity_K_odd": err_JK,
            "err_J_parity_A_even": err_JA,
            "err_connes_0th": max_0,
            "err_connes_1st_K": max_1K,
            "err_connes_1st_A": max_1A,
        }
        print(
            f"  N={N}: |K-[h,.]|={err_K:.2e}, |A-{{dh,.}}|={err_A:.2e}, "
            f"0th={max_0:.2e}, 1st(K)={max_1K:.2e}, 1st(A)={max_1A:.2e}"
        )
    results["theorem_2_1_tomita_connes"] = thm21

    # =====================================================================
    # THEOREM 2.2: Exact Single-Factor Modular Rigidity No-Go (k = 0)
    # =====================================================================
    print("=== Theorem 2.2: Single-Factor Modular Rigidity No-Go (k = 0) ===")
    rigidity = {}
    for N in [2, 3]:
        d = N * N
        P = J_swap_matrix(N)
        herm_basis = []
        for i in range(d):
            E = np.zeros((d, d), dtype=complex)
            E[i, i] = 1.0
            herm_basis.append(E)
        for i in range(d):
            for j in range(i + 1, d):
                E1 = np.zeros((d, d), dtype=complex)
                E1[i, j] = E1[j, i] = 1.0 / np.sqrt(2.0)
                E2 = np.zeros((d, d), dtype=complex)
                E2[i, j] = -1j / np.sqrt(2.0)
                E2[j, i] = +1j / np.sqrt(2.0)
                herm_basis.extend([E1, E2])
        n_vars = len(herm_basis)
        _check(n_vars == d * d, "Hermitian basis count mismatch")

        entry = {}
        for eps_p, label in [(+1, "J_even_anticomm"), (-1, "J_odd_comm")]:
            blocks = []
            M_J = np.zeros((2 * d * d, n_vars))
            for col, B in enumerate(herm_basis):
                R = apply_J_conj(B, P) - eps_p * B
                M_J[:, col] = np.concatenate([R.real.ravel(), R.imag.ravel()])
            blocks.append(M_J)
            for _ in range(18):
                pa = left_op(rand_mat(rng, N))
                pb = apply_J_conj(left_op(rand_mat(rng, N).conj().T), P)
                M_1 = np.zeros((2 * d * d, n_vars))
                for col, B in enumerate(herm_basis):
                    c = B @ pa - pa @ B
                    R = c @ pb - pb @ c
                    M_1[:, col] = np.concatenate([R.real.ravel(), R.imag.ravel()])
                blocks.append(M_1)
            svals = la.svdvals(np.vstack(blocks))
            null_dim = int(np.sum(svals < 1e-10))
            expected = N * N if eps_p == +1 else N * N - 1
            min_nz = float(svals[n_vars - null_dim - 1])
            _check(null_dim == expected, f"Rigidity dim mismatch N={N}, eps={eps_p}: {null_dim} != {expected}")
            _check(min_nz > 1.0, f"Small nonzero singular value: {min_nz}")
            entry[label] = {
                "ambient_herm_dim": n_vars,
                "solution_dim_R": null_dim,
                "expected_single_matrix_dim": expected,
                "smallest_nonzero_sv": min_nz,
            }
            print(f"  N={N} ({label}): dim_R = {null_dim} (expected {expected}), min_nz_sv = {min_nz:.3f}")
        rigidity[f"N={N}"] = entry

    # Exact commutant vanishing & 1D spectral dimension at N = 200 (centered vs gapped counterexample)
    N_big = 200
    lam_unif = np.linspace(-1.0, 1.0, N_big)
    diffs2 = ((lam_unif[:, None] - lam_unif[None, :]) ** 2).ravel()
    sums2 = ((lam_unif[:, None] + lam_unif[None, :]) ** 2).ravel()
    sig_1d = [1.0, 5.0, 20.0, 100.0, 400.0]
    ds_comm = spectral_dim(diffs2, sig_1d)
    ds_anti = spectral_dim(sums2, sig_1d)
    _check(0.98 < ds_comm[-1] < 1.00 and 0.98 < ds_anti[-1] < 1.00, f"1D d_s check failed: {ds_comm[-1]}")
    # Gapped counterexample for J-even anticommutator: lam in [1, 2] => (lam_i + lam_j)^2 >= 4 => d_s >= 8*sigma
    lam_gap = np.linspace(1.0, 2.0, N_big)
    sums2_gap = ((lam_gap[:, None] + lam_gap[None, :]) ** 2).ravel()
    ds_anti_gap = spectral_dim(sums2_gap, [0.5, 1.0, 2.0])
    _check(ds_anti_gap[-1] > 16.0, f"Expected gapped anticommutator d_s(2) > 16, got {ds_anti_gap[-1]}")
    # Direct disconnectedness check: N=4 single-matrix K_omega has dim ker([K_omega, pi(.)]) = N = 4
    rho_d = rand_faithful_state(rng, 4)
    _, K_d = exact_tomita_relative_modular(rho_d, rho_d)
    cols_1m = []
    for i in range(4):
        for j in range(4):
            E = np.zeros((4, 4), dtype=complex)
            E[i, j] = 1.0
            pa = left_op(E)
            cols_1m.append((K_d @ pa - pa @ K_d).ravel())
    ker_1m = int(np.sum(la.svdvals(np.column_stack(cols_1m)) < 1e-10))
    _check(ker_1m == 4, f"Expected N=4 kernel for single-matrix K_omega, got {ker_1m}")

    # Theorem 2.2(c), hard-edge rate: the uniform density rho = 1/2 on [-1, 1] has
    # g(u) = (2 - |u|)/4 on [-2, 2] (kink at u = 0, so g is NOT C^2 there) and
    # d_s^cont(sigma) = 1 - 1/(2 sqrt(pi sigma)) + O(1/sigma). g is even, so it
    # suffices to integrate over [0, 2].
    g_unif = [(lambda u: 0.25 * (2.0 - u), 0.0, 2.0)]
    ds_cont_unif = [continuum_ds(g_unif, s) for s in sig_1d]
    ds_hard_edge_leading = [float(1.0 - 1.0 / (2.0 * np.sqrt(np.pi * s))) for s in sig_1d]
    for s, dc, dl, dn in zip(sig_1d, ds_cont_unif, ds_hard_edge_leading, ds_comm):
        _check(abs(dc - dn) < 2e-2, f"N=200 vs continuum d_s mismatch at sigma={s}: {dn} vs {dc}")
        if s >= 20.0:
            _check(abs(dc - dl) < 1.0 / s, f"Hard-edge rate failed at sigma={s}: {dc} vs {dl}")
    # Theorem 2.2(c), gapless-edge case (eps' = +1, I_rho = 0): rho(v) = 2v on [0, 1]
    # gives g(u) = (2/3) u^3 on [0, 1] and d_s^cont -> 2 alpha + 2 = 4 (alpha = 1).
    g_edge = [
        (lambda u: (2.0 / 3.0) * u ** 3, 0.0, 1.0),
        (lambda u: 2.0 * u - 4.0 / 3.0 - 2.0 * u * (u - 1.0) ** 2 + (4.0 / 3.0) * (u - 1.0) ** 3, 1.0, 2.0),
    ]
    sig_edge = [10.0, 100.0, 1000.0]
    ds_cont_edge = [continuum_ds(g_edge, s) for s in sig_edge]
    _check(abs(ds_cont_edge[1] - 4.0) < 1e-6 and abs(ds_cont_edge[2] - 4.0) < 1e-6,
           f"Gapless-edge d_s -> 4 failed: {ds_cont_edge}")

    rigidity["disconnected_ker_dim_N4"] = ker_1m
    rigidity["spectral_dim_N200"] = {
        "sigmas": sig_1d,
        "ds_commutator": [round(x, 6) for x in ds_comm],
        "ds_anticommutator_centered": [round(x, 6) for x in ds_anti],
        "ds_continuum_uniform_hard_edge": [round(x, 6) for x in ds_cont_unif],
        "ds_hard_edge_leading_1_minus_1_over_2sqrt_pi_sigma": [round(x, 6) for x in ds_hard_edge_leading],
        "gapped_anticomm_interval_1_2_sigmas": [0.5, 1.0, 2.0],
        "gapped_anticomm_interval_1_2_ds": [round(x, 6) for x in ds_anti_gap],
    }
    rigidity["gapless_edge_rho_2v_continuum"] = {
        "sigmas": sig_edge,
        "ds_continuum": [round(x, 9) for x in ds_cont_edge],
        "predicted_limit_2alpha_plus_2": 4.0,
    }
    print(f"  Single-matrix N=4 ker([K,pi(.)]) = {ker_1m} (=N => d_D=+infty); N=200 d_s(400) = {ds_comm[-1]:.4f} "
          f"(continuum {ds_cont_unif[-1]:.4f}, hard-edge leading {ds_hard_edge_leading[-1]:.4f}); "
          f"gapped [1,2] d_s(2)={ds_anti_gap[-1]:.3f}; gapless edge d_s(1000)={ds_cont_edge[-1]:.6f}")
    results["theorem_2_2_single_factor_rigidity"] = rigidity

    # =====================================================================
    # THEOREM 2.3: Entanglement-Steered k=2 Register -> Exact (4,0) Barrett D_mod
    #              & eight-matrix Lorentzian (1,3) Krein operator
    # =====================================================================
    print("=== Theorem 2.3: Single |Psi_SE> Steering + k=2 Register & Lorentzian Krein ===")
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    I2 = np.eye(2, dtype=complex)

    g1 = np.kron(sx, I2)
    g2 = np.kron(sy, I2)
    g3 = np.kron(sz, sx)
    g4 = np.kron(sz, sy)
    g5 = np.kron(sz, sz)
    gammas = [g1, g2, g3, g4]
    axials = [1j * g @ g5 for g in gammas]
    C_reg = g2 @ g4

    for mu in range(4):
        for nu in range(4):
            _check(la.norm(gammas[mu] @ gammas[nu] + gammas[nu] @ gammas[mu] - 2 * (mu == nu) * np.eye(4)) < 1e-14,
                   "Clifford anticommutator failed")
        _check(la.norm(C_reg @ gammas[mu].conj() @ la.inv(C_reg) - gammas[mu]) < 1e-14, "gamma J-even failed")
        _check(la.norm(C_reg @ axials[mu].conj() @ la.inv(C_reg) + axials[mu]) < 1e-14, "axial J-odd failed")
    _check(la.norm(C_reg @ C_reg.conj() + np.eye(4)) < 1e-14, "J_reg^2 = -1 failed")
    _check(la.norm(C_reg @ g5.conj() @ la.inv(C_reg) - g5) < 1e-14, "J_reg g5 = +g5 J_reg failed")

    # Single global pure entangled state |Psi_SE> in C^N x C^{dim_E}
    N = 4
    dim_E = 16
    psi_SE = rand_mat(rng, N) if dim_E == N else (
        rng.standard_normal((N, dim_E)) + 1j * rng.standard_normal((N, dim_E))
    )
    psi_SE = psi_SE / la.norm(psi_SE)
    rho_0 = psi_SE @ psi_SE.conj().T

    def steer(psi, E_eff):
        # With |Psi> = sum_{i,a} psi[i, a] |i>|a>, the partial trace gives
        # Tr_E[(1 x E)|Psi><Psi|] = psi E^T psi^dag. We use psi E_eff psi^dag,
        # i.e. the POVM effect is E = E_eff^T; since E_eff >= 0 iff E_eff^T >= 0
        # (and 0 < E_eff <= 1 iff 0 < E_eff^T <= 1 after positive rescaling),
        # the set of steered conditional states is identical.
        R = psi @ E_eff @ psi.conj().T
        R = 0.5 * (R + R.conj().T)
        return R / np.trace(R)

    steered_rhos = []
    for _ in range(8):
        Me = rng.standard_normal((dim_E, dim_E)) + 1j * rng.standard_normal((dim_E, dim_E))
        steered_rhos.append(steer(psi_SE, Me @ Me.conj().T + 0.3 * np.eye(dim_E)))

    D_mod = np.zeros((4 * N * N, 4 * N * N), dtype=complex)
    for mu in range(4):
        _, Ka = exact_tomita_relative_modular(steered_rhos[mu], rho_0)
        _, Kb = exact_tomita_relative_modular(rho_0, steered_rhos[mu])
        A_mu = Ka - Kb
        _, K_mu = exact_tomita_relative_modular(steered_rhos[4 + mu], steered_rhos[4 + mu])
        D_mod += np.kron(gammas[mu], A_mu) + np.kron(axials[mu], K_mu)

    P_gns = J_swap_matrix(N)
    J_tot = np.kron(C_reg, P_gns)
    gamma_tot = np.kron(g5, np.eye(N * N, dtype=complex))

    err_herm = float(la.norm(D_mod - D_mod.conj().T))
    err_chir = float(la.norm(D_mod @ gamma_tot + gamma_tot @ D_mod))
    err_JD = float(la.norm(J_tot @ D_mod.conj() @ la.inv(J_tot) - D_mod))
    err_J2 = float(la.norm(J_tot @ J_tot.conj() + np.eye(4 * N * N)))
    err_Jg = float(la.norm(J_tot @ gamma_tot.conj() @ la.inv(J_tot) - gamma_tot))

    max_0 = max_1 = 0.0
    for _ in range(12):
        a, b = rand_mat(rng, N), rand_mat(rng, N)
        pa = np.kron(np.eye(4), left_op(a))
        pb_opp = J_tot @ np.kron(np.eye(4), left_op(b.conj().T)).conj() @ la.inv(J_tot)
        max_0 = max(max_0, float(la.norm(pa @ pb_opp - pb_opp @ pa)))
        c = D_mod @ pa - pa @ D_mod
        max_1 = max(max_1, float(la.norm(c @ pb_opp - pb_opp @ c)))

    # Connected Connes distance check + explicit finite diameter bound:
    # Since ||[D_mod, pi(a)]||_F >= sigma_min * ||a_traceless||_F and ||a||_op <= ||a||_F,
    # for any two states phi_1, phi_2 and any a with ||[D_mod, pi(a)]||_op <= 1:
    # ||[D_mod, pi(a)]||_F <= sqrt(4 N^2) * 1 = 2N => ||a_traceless||_F <= 2N / sigma_min
    # => |phi_1(a) - phi_2(a)| <= 2 * ||a_traceless||_op <= 4N / sigma_min (explicit finite upper bound).
    cols = []
    for i in range(N):
        for j in range(N):
            E = np.zeros((N, N), dtype=complex)
            E[i, j] = 1.0
            pa = np.kron(np.eye(4), left_op(E))
            cols.append((D_mod @ pa - pa @ D_mod).ravel())
    sv_ad = la.svdvals(np.column_stack(cols))
    ker_dim = int(np.sum(sv_ad < 1e-10))
    sigma_min_nz = float(sv_ad[-2])
    diam_bound = float(4.0 * N / sigma_min_nz)

    _check(err_herm < 1e-12 and err_chir < 1e-12 and err_JD < 1e-11, "Steered D_mod axioms failed")
    _check(err_J2 < 1e-14 and err_Jg < 1e-14 and max_0 < 1e-14 and max_1 < 1e-10, "Steered D_mod Connes failed")
    _check(ker_dim == 1 and sigma_min_nz > 1.0, f"Steered D_mod disconnected: ker={ker_dim}")

    # Sampled spectral-dimension contrast (Remark): UNCONSTRAINED random Hermitian Gaussian
    # 8-matrix operator at N = 16 (not restricted to the normalized steered subfamily).
    N_r = 16
    D_rand = np.zeros((4 * N_r * N_r, 4 * N_r * N_r), dtype=complex)
    for mu in range(4):
        M1 = rand_mat(rng, N_r); M1 = (M1 + M1.conj().T) / (2.0 * np.sqrt(N_r))
        M1 -= np.trace(M1) * np.eye(N_r) / N_r
        M2 = rand_mat(rng, N_r); M2 = (M2 + M2.conj().T) / (2.0 * np.sqrt(N_r))
        M2 -= np.trace(M2) * np.eye(N_r) / N_r
        D_rand += np.kron(gammas[mu], left_op(M1) + right_op(M1))
        D_rand += np.kron(axials[mu], left_op(M2) - right_op(M2))
    e2_rand = la.eigvalsh(D_rand) ** 2
    sig_r = [0.005, 0.02, 0.08, 0.3, 1.0]
    ds_rand = spectral_dim(e2_rand, sig_r)
    _check(max(ds_rand) < 1.2, f"Expected d_s < 1.2 for random 8-matrix on sigma <= 1, got {max(ds_rand)}")
    # d_s is still rising at the upper endpoint sigma = 1 of the sampled window, so we
    # report the endpoint value (not a plateau maximum). An extended diagnostic window
    # is recorded without any assertion (no RNG draws are consumed here).
    rand_still_rising = bool(all(ds_rand[i + 1] > ds_rand[i] for i in range(len(ds_rand) - 1)))
    sig_r_ext = [3.0, 10.0, 30.0]
    ds_rand_ext = spectral_dim(e2_rand, sig_r_ext)
    lam_min_abs_rand = float(np.sqrt(np.min(e2_rand)))

    # Comparator (NOT Delta_mod): fuzzy S^2_n x S^2_n Laplacian with SIX SU(2) generators,
    # Delta_{S2xS2} = sum_{a=1}^3 [J_a, .]^2 + sum_{a=1}^3 [J'_a, .]^2 with spectrum
    # l(l+1) + l'(l'+1), l, l' = 0..n-1 (n = 100), degeneracy (2l+1)(2l'+1).
    # Delta_mod = sum_{mu=1}^4 K_mu^2 has only FOUR generators, so this comparator lies
    # outside the k = 2 four-matrix family.
    l_v = np.arange(0, 100, dtype=float)
    e2_s2 = l_v * (l_v + 1.0)
    deg_s2 = 2.0 * l_v + 1.0
    e2_4d = (e2_s2[:, None] + e2_s2[None, :]).ravel()
    deg_4d = (deg_s2[:, None] * deg_s2[None, :]).ravel()
    sig_4d = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02]
    ds_4d = []
    for s in sig_4d:
        w = deg_4d * np.exp(-s * e2_4d)
        ds_4d.append(float(-2.0 * s * (-np.sum(e2_4d * w)) / np.sum(w)))
    _check(abs(ds_4d[2] - 4.0) < 0.01, f"Expected 4.00 plateau at sigma=0.002 for fuzzy S^2xS^2, got {ds_4d}")
    plateau_window = [s_ for s_ in sig_4d if s_ >= 1e-3]
    plateau_vals = [d_ for s_, d_ in zip(sig_4d, ds_4d) if s_ >= 1e-3]

    # Lorentzian Krein-space 8-matrix modular Dirac operator with uniform J-parity.
    # Signature label (time, space) = (1, 3): gL = (i g1, g2, g3, g4), one generator squaring to -1.
    # Vectors O_mu = i*gL^mu are Krein-SA and J_reg^(L)-odd under C_imag = i*g3 (paired with J_GNS-odd K_mu);
    # axials Otilde_mu = i*gL^mu*g5 are Krein-SA and J_reg^(L)-even (paired with J_GNS-even A_mu).
    # C_imag = i*g3 is purely imaginary (g3 = sz x sx is real) and unitary; J_reg^(L) xi := C_imag xi^*
    # has the KO-6 sign pattern J^2 = +1, J g5 = -g5 J, and anticommutes with eta = g1.
    eta_K = g1
    gL = [1j * g1, g2, g3, g4]
    O_vec = [1j * g for g in gL]
    O_axl = [1j * g @ g5 for g in gL]
    C_imag_L = 1j * g3
    err_JL2_plus1 = float(la.norm(C_imag_L @ C_imag_L.conj() - np.eye(4)))
    err_JL_g5_anti = float(la.norm(C_imag_L @ g5.conj() @ C_imag_L.conj().T + g5))
    err_JL_eta_anti = float(la.norm(C_imag_L @ eta_K.conj() @ C_imag_L.conj().T + eta_K))
    _check(err_JL2_plus1 < 1e-14 and err_JL_g5_anti < 1e-14 and err_JL_eta_anti < 1e-14,
           "J_reg^(L) KO-6 sign pattern (J^2=+1, Jg5=-g5J, J eta=-eta J) failed")
    J_lor_M = np.kron(C_imag_L, P_gns)
    K_lor = []
    A_lor = []
    for mu in range(4):
        _, K_m = exact_tomita_relative_modular(steered_rhos[4 + mu], steered_rhos[4 + mu])
        _, Ka = exact_tomita_relative_modular(steered_rhos[mu], rho_0)
        _, Kb = exact_tomita_relative_modular(rho_0, steered_rhos[mu])
        K_lor.append(K_m)
        A_lor.append(Ka - Kb)
    D_Lor = sum(np.kron(O_vec[mu], K_lor[mu]) + np.kron(O_axl[mu], A_lor[mu]) for mu in range(4))
    eta_tot = np.kron(eta_K, np.eye(N * N, dtype=complex))
    err_krein = float(la.norm(eta_tot @ D_Lor.conj().T @ eta_tot - D_Lor))
    err_J_lor_even = float(la.norm(J_lor_M @ D_Lor.conj() @ J_lor_M.conj().T - D_Lor))
    err_chir_lor = float(la.norm(D_Lor @ gamma_tot + gamma_tot @ D_Lor))

    max_1_lor = 0.0
    for _ in range(10):
        a, b = rand_mat(rng, N), rand_mat(rng, N)
        pa = np.kron(np.eye(4), left_op(a))
        pb_opp = np.kron(np.eye(4), apply_J_conj(left_op(b.conj().T), P_gns))
        c_l = D_Lor @ pa - pa @ D_Lor
        max_1_lor = max(max_1_lor, float(la.norm(c_l @ pb_opp - pb_opp @ c_l)))

    # Remark (inner modular flow of the single state rho_5): Delta_{rho_5}^{it} = exp(-i t K_{rho_5})
    # = Ad(exp(-i t h_5)). Tested on one relative generator (A_1) and one self-modular generator (K_1);
    # this is the standard inner modular automorphism, and no dynamics for D_Lor^(8) is implied.
    t_val = 0.73
    h0 = -la.logm(steered_rhos[4])
    K0 = K_lor[0]
    U_mod = la.expm(-1j * t_val * K0)
    U_left = la.expm(-1j * t_val * h0)
    dh1 = -la.logm(steered_rhos[1]) + la.logm(rho_0)
    A1_ev = U_mod @ A_lor[1] @ U_mod.conj().T
    dh1_ev = U_left @ dh1 @ U_left.conj().T
    err_heis_A = float(la.norm(A1_ev - (left_op(dh1_ev) + right_op(dh1_ev))))
    h1_sp = -la.logm(steered_rhos[5])
    K1_ev = U_mod @ K_lor[1] @ U_mod.conj().T
    h1_ev = U_left @ h1_sp @ U_left.conj().T
    err_heis_K = float(la.norm(K1_ev - (left_op(h1_ev) - right_op(h1_ev))))
    curv_comm = float(la.norm(K0 @ A_lor[1] - A_lor[1] @ K0))

    _check(
        err_krein < 1e-13 and err_J_lor_even < 1e-11 and err_chir_lor < 1e-13
        and max_1_lor < 1e-10 and err_heis_A < 1e-12 and err_heis_K < 1e-12,
        "Lorentzian 8-matrix Krein test failed",
    )

    # Steering surjectivity (Remark before Theorem 2.3): for full Schmidt rank psi (N x d_E, rank N),
    # W := rho_0^{-1/2} psi is a co-isometry (W W^dag = 1_N) and, for ANY faithful target rho,
    # E_eff = c W^dag rho_0^{-1/2} rho rho_0^{-1/2} W + eps (1 - W^dag W) satisfies 0 < E_eff <= 1
    # (for small c, eps > 0) and steers exactly to rho. A separate generator keeps the main
    # random stream (and hence all values above) unchanged.
    rng_sur = np.random.default_rng(2026121311)
    rho_target = rand_faithful_state(rng_sur, N)
    ev0, U0 = la.eigh(rho_0)
    _check(ev0.min() > 0.0, "psi_SE does not have full Schmidt rank")
    r0_mhalf = U0 @ np.diag(ev0 ** -0.5) @ U0.conj().T
    W_co = r0_mhalf @ psi_SE
    X_t = r0_mhalf @ rho_target @ r0_mhalf
    c_sur = 0.5 / float(la.eigvalsh(X_t).max())
    E_sur = c_sur * (W_co.conj().T @ X_t @ W_co) + 0.5 * (np.eye(dim_E) - W_co.conj().T @ W_co)
    E_sur = 0.5 * (E_sur + E_sur.conj().T)
    ev_E = la.eigvalsh(E_sur)
    err_coiso = float(la.norm(W_co @ W_co.conj().T - np.eye(N)))
    err_sur = float(la.norm(steer(psi_SE, E_sur) - rho_target))
    _check(err_coiso < 1e-12 and err_sur < 1e-12 and ev_E.min() > 0.0 and ev_E.max() <= 1.0 + 1e-12,
           f"Steering surjectivity construction failed: coiso={err_coiso}, err={err_sur}, spec=[{ev_E.min()}, {ev_E.max()}]")

    thm21_identity_max = max(
        max(v["err_K_commutator"], v["err_A_anticommutator"], v["err_J_parity_K_odd"], v["err_J_parity_A_even"])
        for v in thm21.values()
    )
    thm21_first_order_max = max(max(v["err_connes_1st_K"], v["err_connes_1st_A"]) for v in thm21.values())
    results["theorem_2_1_tomita_connes"]["max_identity_and_parity_err"] = thm21_identity_max
    results["theorem_2_1_tomita_connes"]["max_first_order_err"] = thm21_first_order_max

    results["theorem_2_3_steered_register_and_lorentzian"] = {
        "steered_N4_euclidean_40": {
            "err_hermitian": err_herm,
            "err_chirality": err_chir,
            "err_JD_minus_DJ": err_JD,
            "err_J2_plus_1": err_J2,
            "err_Jg_minus_gJ": err_Jg,
            "err_connes_0th": max_0,
            "err_connes_1st": max_1,
            "ker_dim_ad_D": ker_dim,
            "min_nonzero_sv_ad_D": sigma_min_nz,
            "connes_diameter_upper_bound": diam_bound,
        },
        "steering_surjectivity_full_schmidt_rank": {
            "err_coisometry_W": err_coiso,
            "err_steered_minus_target": err_sur,
            "effect_spectrum_min": float(ev_E.min()),
            "effect_spectrum_max": float(ev_E.max()),
        },
        "random_unconstrained_8matrix_N16": {
            "sigmas": sig_r,
            "ds_values": [round(x, 6) for x in ds_rand],
            "ds_at_upper_endpoint_sigma_1": round(ds_rand[-1], 6),
            "ds_max_in_window": round(max(ds_rand), 6),
            "ds_still_rising_at_upper_endpoint": rand_still_rising,
            "diagnostic_extended_sigmas_no_assertion": sig_r_ext,
            "diagnostic_extended_ds_no_assertion": [round(x, 6) for x in ds_rand_ext],
            "min_abs_eigenvalue": lam_min_abs_rand,
        },
        "comparator_fuzzy_S2xS2_n100_six_generator_laplacian": {
            "n_generators": 6,
            "n_generators_of_Delta_mod": 4,
            "sigmas": sig_4d,
            "ds_values": [round(x, 6) for x in ds_4d],
            "ds_plateau_sigma_0p002": round(ds_4d[2], 6),
            "plateau_window_sigmas": plateau_window,
            "plateau_window_ds_min": round(min(plateau_vals), 6),
            "plateau_window_ds_max": round(max(plateau_vals), 6),
        },
        "lorentzian_13_krein_8matrix": {
            "err_JL_squared_plus_1": err_JL2_plus1,
            "err_JL_anticommutes_gamma5": err_JL_g5_anti,
            "err_JL_anticommutes_eta": err_JL_eta_anti,
            "err_krein_self_adjoint": err_krein,
            "err_uniform_J_even": err_J_lor_even,
            "err_chirality": err_chir_lor,
            "err_connes_1st_lorentzian": max_1_lor,
        },
        "remark_inner_modular_flow_rho5": {
            "tested_generators": ["A_1", "K_1"],
            "t": t_val,
            "err_conjugation_A1": err_heis_A,
            "err_conjugation_K1": err_heis_K,
            "norm_commutator_K0_A1": curv_comm,
        },
    }
    results["all_checks_passed"] = True

    print(
        f"  Steered (4,0) N=4: ker={ker_dim}, sv_min={sigma_min_nz:.4f}, diam<={diam_bound:.4f}; "
        f"random N=16 d_s(1)={ds_rand[-1]:.4f} (rising={rand_still_rising}); "
        f"S^2xS^2 comparator d_s(0.002)={ds_4d[2]:.4f}"
    )
    print(
        f"  Lorentzian (1,3) 8-mat: Krein={err_krein:.2e}, J_even={err_J_lor_even:.2e}, 1st={max_1_lor:.2e}; "
        f"inner flow of rho_5 on A_1/K_1: {err_heis_A:.2e}/{err_heis_K:.2e}, |[K0,A1]|={curv_comm:.4f}"
    )

    out_path = pathlib.Path(__file__).resolve().parent / "modular_dirac_and_single_factor_rigidity_results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"ALL CHECKS PASSED -> {out_path.name}")


if __name__ == "__main__":
    main()
