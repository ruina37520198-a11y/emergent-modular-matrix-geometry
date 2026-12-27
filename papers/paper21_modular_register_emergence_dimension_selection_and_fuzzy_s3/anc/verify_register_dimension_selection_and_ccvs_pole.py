#!/usr/bin/env python3
r"""
Paper XXI (Part III, Monograph 1) -- Ancillary Script 2:
Bott-Periodic Dimension Constraints (k = 2 mod 4) and the CCvS Entropy Spin-2 Pole

Dependencies: NumPy, SciPy, mpmath (no PyTorch). Every check uses the always-on
helper _check(), which raises RuntimeError and remains active under `python -O`.

  - Theorem 3.1 (Euclidean Pfaffian and Lorentzian Krein admissibility), with
    the standard product real structure J_tot = J_M x J_F (k even) or
    J_M x J_F gamma_F (k odd) and a NONZERO internal operator D_F:
      (a) Euclidean (2k, 0) register x KO-6 internal triple: 8-dimensional
          KO-6 sign-class internal operator for k = 0..3 (closed-form Bott
          table through k = 6) and a random 96-dimensional KO-6 sign-class
          internal operator (matching the three-generation Pati-Salam
          Hilbert-space dimension) at k = 2. Checks |Pf(M_+)| = det(D^2)^{1/8}
          and that the Pfaffian phase is constant RELATIVE to a reference draw
          (the absolute phase is a convention and is not asserted to be +1).
      (b) All 15 signatures (p, q), p + q = 2k, k = 1, 2, 3, with p generators
          squaring to +1 and s_reg = p - q mod 8: s_tot = 2 only for
          (4,0), (0,4) and (5,1), (1,5).
      (c) Lorentzian Krein chiral Weyl sweep for both sign conventions
          (time, space) = (1, 2k-1) [mostly plus] and (2k-1, 1) [mostly minus],
          all 8 choices (C_imag/C_real) x (eps'_M = +/-1) x (J_F / J_F gamma_F),
          k = 1..4: 0 admissible actions at k = 1, 3, 4 and 4 full-rank
          solutions at k = 2, consistent with the transpose sign (-1)^{k/2}.
  - Theorem 3.2 (re-derivation/verification of the CCvS cutoff; the zeta-value
    moments are due to Chamseddine-Connes-van Suijlekom, arXiv:1809.02944):
      (a) M_0 = ln 2, M_2 = (9/2) zeta(3), M_4 = (225/4) zeta(5): closed forms
          evaluated with mpmath and compared with float64 scipy.integrate.quad
          moments (agreement ~1e-11; this is a float64 check, NOT a 50-digit one).
      (b) Jacobi theta_4 identity: the two series for rho_CCvS(t) agree at the
          seam t = 0.1 to < 1e-45 at 50 working digits (the ONLY 50-digit
          check in this script); analytic positivity margins at t_0 = 0.06;
          float64 Laplace reconstruction of f_CCvS.
      (c) float64 nested adaptive quadrature (about 10 significant digits for
          z_+): sign-change bracket [71.97, 71.98], spacelike zero
          z_+ = 71.9724709334, Pi_2'(z_+) from the integral formula and from
          central differences, residue 1/(z_+ Pi_2'(z_+)), and a coarse grid
          of Pi_2 on (0, 71.9] recorded without assertion (uniqueness of the
          zero on (0, 72) is not proved analytically).

Outputs: `register_dimension_selection_and_ccvs_pole_results.json` (LF, sorted keys).
"""

import json
import os
import pathlib

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import mpmath as mp
import numpy as np
import scipy.integrate as spi
import scipy.linalg as la
import scipy.optimize as spo

I2 = np.eye(2, dtype=complex)
sx = np.array([[0, 1], [1, 0]], dtype=complex)
sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
sz = np.array([[1, 0], [0, -1]], dtype=complex)


def _check(cond, msg):
    if not cond:
        raise RuntimeError(f"VERIFICATION FAILED: {msg}")


def kron_list(mats):
    out = np.array([[1.0 + 0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def jw_euclidean_gammas(k):
    if k == 0:
        return [], np.array([[1.0 + 0j]])
    gs = []
    for j in range(k):
        gs.append(kron_list([sz] * j + [sx] + [I2] * (k - 1 - j)))
        gs.append(kron_list([sz] * j + [sy] + [I2] * (k - 1 - j)))
    return gs, kron_list([sz] * k)


def build_charge_conjugations(gs, g_chi, p, q):
    k = (p + q) // 2
    dim = 1 << k
    if k == 0:
        return [], g_chi, [("trivial", np.array([[1.0 + 0j]]), +1, +1, +1, +1)]
    es = [gs[a] if a < p else 1j * gs[a] for a in range(2 * k)]
    for a in range(2 * k):
        for b in range(2 * k):
            eta_ab = (+1 if a < p else -1) if a == b else 0
            _check(la.norm(es[a] @ es[b] + es[b] @ es[a] - 2 * eta_ab * np.eye(dim)) < 1e-13,
                   "Clifford relation failed")
    real_es = [e for e in es if la.norm(e.imag) < 1e-12]
    imag_es = [e for e in es if la.norm(e.real) < 1e-12]
    _check(len(real_es) + len(imag_es) == 2 * k, "Real/imag split mismatch")
    cands = []
    for name, lst in [("imag", imag_es), ("real", real_es)]:
        C = np.eye(dim, dtype=complex)
        for m in lst:
            C = C @ m
        C = C / np.sqrt(la.norm(C @ C.conj().T) / np.sqrt(dim))
        eps = int(np.round((C @ C.conj())[0, 0].real))
        _check(la.norm(C @ C.conj() - eps * np.eye(dim)) < 1e-12, "C C^* mismatch")
        JgJ = C @ g_chi.conj() @ C.conj().T
        eps_pp = int(np.round((JgJ @ g_chi)[0, 0].real))
        _check(la.norm(JgJ - eps_pp * g_chi) < 1e-12, "J g_chi mismatch")
        e_signs = [int(np.round(np.trace((C @ e.conj() @ C.conj().T) @ la.inv(e)).real / dim)) for e in es]
        _check(len(set(e_signs)) == 1, "Non-uniform e_a J-sign")
        cands.append((name, C, eps, +1, eps_pp, e_signs[0]))
    return es, g_chi, cands


def build_KO6_internal_F(rng, n_block=2):
    """
    Random internal operator of KO-dimension 6 sign class, dimension 4 * n_block
    (J_F^2 = +1, J_F D_F = D_F J_F, J_F gamma_F = -gamma_F J_F, D_F != 0):
      n_block = 2  -> 8-dimensional (fast k = 0..4 sweeps)
      n_block = 24 -> random 96-dimensional KO-6 sign-class internal operator
                      (matching the three-generation Pati-Salam Hilbert-space
                      dimension; it is NOT the Pati-Salam Yukawa/Majorana operator)
    """
    Ib = np.eye(n_block, dtype=complex)
    Zb = np.zeros((n_block, n_block), dtype=complex)
    gamma_F = la.block_diag(Ib, -Ib, -Ib, Ib)
    J_F = np.block([[np.zeros((2 * n_block, 2 * n_block)), np.eye(2 * n_block)],
                    [np.eye(2 * n_block), np.zeros((2 * n_block, 2 * n_block))]]).astype(complex)
    Y = rng.standard_normal((n_block, n_block)) + 1j * rng.standard_normal((n_block, n_block))
    M_raw = rng.standard_normal((n_block, n_block)) + 1j * rng.standard_normal((n_block, n_block))
    M = 0.5 * (M_raw + M_raw.T)
    D_F = np.block([
        [Zb,         Y,          Zb,        Zb],
        [Y.conj().T, Zb,         Zb,        M],
        [Zb,         Zb,         Zb,        Y.conj()],
        [Zb,         M.conj().T, Y.T,       Zb],
    ])
    _check(la.norm(D_F - D_F.conj().T) < 1e-13, "D_F not Hermitian")
    _check(la.norm(D_F @ gamma_F + gamma_F @ D_F) < 1e-13, "D_F chirality failed")
    _check(la.norm(J_F @ D_F.conj() @ J_F.T - D_F) < 1e-13, "J_F D_F = D_F J_F failed")
    _check(la.norm(J_F @ gamma_F.conj() @ J_F.T + gamma_F) < 1e-13, "J_F g_F = -g_F J_F failed")
    return D_F, gamma_F, J_F


def pfaffian_skew(A):
    """Exact O(n^3) Parlett-Reid Pfaffian (returning log_abs and unit phase to avoid overflow at dim=96)."""
    n = A.shape[0]
    _check(n % 2 == 0, "Odd Pfaffian dimension")
    _check(la.norm(A + A.T) < 1e-9 * max(1.0, la.norm(A)), f"Not skew-symmetric: {la.norm(A + A.T)}")
    M = A.astype(complex).copy()
    log_abs = 0.0
    phase = 1.0 + 0j
    for k in range(0, n - 1, 2):
        kp = k + 1 + int(np.argmax(np.abs(M[k + 1:, k])))
        if np.abs(M[kp, k]) < 1e-15:
            return -np.inf, 0.0 + 0j
        if kp != k + 1:
            M[[k + 1, kp], :] = M[[kp, k + 1], :]
            M[:, [k + 1, kp]] = M[:, [kp, k + 1]]
            phase = -phase
        piv = M[k, k + 1]
        log_abs += float(np.log(np.abs(piv)))
        phase *= piv / np.abs(piv)
        if k + 2 < n:
            v = M[k, k + 2:] / piv
            w = M[k + 1, k + 2:]
            M[k + 2:, k + 2:] += np.outer(w, v) - np.outer(v, w)
    return log_abs, phase


def left_op(A):
    n = A.shape[0]
    return np.kron(A, np.eye(n, dtype=complex))


def right_op(B):
    n = B.shape[0]
    return np.kron(np.eye(n, dtype=complex), B.T)


def J_swap(N):
    P = np.zeros((N * N, N * N), dtype=complex)
    for i in range(N):
        for j in range(N):
            P[j * N + i, i * N + j] = 1.0
    return P


def build_random_hermitian_DM(rng, g_chi, C_reg, N=2):
    dim_reg = g_chi.shape[0]
    P = J_swap(N)
    D_M = np.zeros((dim_reg * N * N, dim_reg * N * N), dtype=complex)
    for _ in range(max(8, dim_reg)):
        G = rng.standard_normal((dim_reg, dim_reg)) + 1j * rng.standard_normal((dim_reg, dim_reg))
        H_cl = 0.5 * (G + G.conj().T)
        H_odd = 0.5 * (H_cl - g_chi @ H_cl @ g_chi)
        J_H = C_reg @ H_odd.conj() @ C_reg.conj().T
        H_even_J = 0.5 * (H_odd + J_H)
        H_odd_J = 0.5 * (H_odd - J_H)
        Am = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
        Am = 0.5 * (Am + Am.conj().T)
        Bm = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
        Bm = 0.5 * (Bm + Bm.conj().T)
        D_M += np.kron(H_even_J, left_op(Am) + right_op(Am))
        D_M += np.kron(H_odd_J, left_op(Bm) - right_op(Bm))
    J_M = np.kron(C_reg, P)
    g_M = np.kron(g_chi, np.eye(N * N, dtype=complex))
    _check(la.norm(D_M - D_M.conj().T) < 1e-12, "D_M not Hermitian")
    _check(la.norm(D_M @ g_M + g_M @ D_M) < 1e-12, "D_M chirality failed")
    _check(la.norm(J_M @ D_M.conj() @ J_M.conj().T - D_M) < 1e-12, "J_M D_M = D_M J_M failed")
    return D_M, g_M, J_M


def main():
    rng = np.random.default_rng(2026121302)
    results = {"script": "verify_register_dimension_selection_and_ccvs_pole.py"}
    ko_table = {0: (+1, +1, +1), 2: (-1, +1, -1), 4: (-1, +1, +1), 6: (+1, +1, -1)}

    D_F8, gamma_F8, J_F8 = build_KO6_internal_F(rng, n_block=2)

    # =====================================================================
    # THEOREM 3.1(a): Euclidean (2k, 0) x F_(KO=6)
    # =====================================================================
    print("=== Theorem 3.1(a): Euclidean (2k, 0) x F_(KO=6) Admissibility ===")
    eucl_rows = []
    for k in range(0, 7):
        d = 2 * k
        s_reg = (2 * k) % 8
        s_tot = (s_reg + 6) % 8
        eps, eps_p, eps_pp = ko_table[s_tot]
        grass_ok = (eps * eps_p == -1)
        chiral_ok = (eps_pp == -1)
        row = {
            "k": k, "d": d, "dim_reg": 1 << k,
            "s_reg": s_reg, "s_tot": s_tot,
            "eps": eps, "eps_p": eps_p, "eps_pp": eps_pp,
            "grassmann_ok": grass_ok, "chiral_ok": chiral_ok,
            "eucl_pfaffian_allowed": grass_ok and chiral_ok,
        }
        if k <= 3:
            gs, g_chi = jw_euclidean_gammas(k)
            if k == 0:
                C_reg, eps_r_pp = np.array([[1.0 + 0j]]), +1
            else:
                _, _, cands = build_charge_conjugations(gs, g_chi, 2 * k, 0)
                er_t, _, erpp_t = ko_table[s_reg]
                matched = [c for c in cands if c[2] == er_t and c[4] == erpp_t]
                _check(len(matched) >= 1, f"No C_reg at ({2*k},0)")
                C_reg, eps_r_pp = matched[0][1], matched[0][4]
            D_M, g_M, J_M = build_random_hermitian_DM(rng, g_chi, C_reg, N=2)
            D_tot = np.kron(D_M, np.eye(8)) + np.kron(g_M, D_F8)
            g_tot = np.kron(g_M, gamma_F8)
            J_tot = np.kron(J_M, J_F8 if eps_r_pp == +1 else (J_F8 @ gamma_F8))
            idx_p = np.where(np.diag(g_tot).real > 0.5)[0]
            M_plus = (J_tot.conj().T @ D_tot)[np.ix_(idx_p, idx_p)]
            nM = float(la.norm(M_plus))
            if nM < 1e-12:
                row["matrix_test"] = "M_plus_zero_chiral_killed"
                _check(not (grass_ok and chiral_ok), f"Unexpected zero M_+ at k={k}")
            elif la.norm(M_plus - M_plus.T) < 1e-10 * nM:
                row["matrix_test"] = "M_plus_symmetric_grassmann_zero"
                _check(not (grass_ok and chiral_ok), f"Unexpected symmetric M_+ at k={k}")
            else:
                _check(grass_ok and chiral_ok, f"Unexpected valid M_+ at k={k}")
                phases = []
                max_log_err = 0.0
                for _ in range(5):
                    DMt, _, _ = build_random_hermitian_DM(rng, g_chi, C_reg, N=2)
                    DFt, _, _ = build_KO6_internal_F(rng, n_block=2)
                    Dt = np.kron(DMt, np.eye(8)) + np.kron(g_M, DFt)
                    Mp = (J_tot.conj().T @ Dt)[np.ix_(idx_p, idx_p)]
                    la_pf, ph_pf = pfaffian_skew(Mp)
                    la_det8 = 0.125 * float(np.linalg.slogdet(Dt @ Dt)[1])
                    max_log_err = max(max_log_err, abs(la_pf - la_det8))
                    phases.append(ph_pf)
                # Relative phase test: Pf(M_+) / Pf(M_+)_reference == 1 across draws (the absolute
                # phase depends on basis conventions and is not asserted).
                rel_phases = [p / phases[0] for p in phases]
                all_same = all(abs(r.imag) < 1e-9 and r.real > 0.999999999 for r in rel_phases)
                _check(all_same and max_log_err < 1e-11, f"Pfaffian check failed at k={k}: err={max_log_err}")
                row["matrix_test"] = "PASS_nonzero_Pfaffian_constant_relative_phase"
                row["pf_vs_det18_max_log_err"] = max_log_err
                row["all_5_trials_same_relative_phase"] = all_same
        eucl_rows.append(row)
        print(f"  k={k} (d={d:2d}): s_tot={s_tot}, allowed={row['eucl_pfaffian_allowed']}, test={row.get('matrix_test', 'Bott_repeat')}")

    # Role of D_F != 0 in excluding d = 8 (k = 4). With D_F = 0, the alternative real structure
    # J' = J_M x J_F gamma_F (J'^2 = -1, J' D_tot = +D_tot J', J' gamma_tot = -gamma_tot J') gives a
    # NONZERO SKEW form on H_+; with D_F != 0, J' has mixed parity on D_tot = D_M x 1 + gamma_M x D_F
    # (it flips the mass term), so only the standard J_tot = J_M x J_F (symmetric form) is admissible.
    # A separate generator keeps the main random stream unchanged.
    rng_d8 = np.random.default_rng(2026121312)
    gs8, g_chi8 = jw_euclidean_gammas(4)
    _, _, cands8 = build_charge_conjugations(gs8, g_chi8, 8, 0)
    C_reg8 = [c[1] for c in cands8 if c[2] == +1 and c[4] == +1][0]
    D_M8, g_M8, J_M8 = build_random_hermitian_DM(rng_d8, g_chi8, C_reg8, N=2)
    g_tot8 = np.kron(g_M8, gamma_F8)
    idx_p8 = np.where(np.diag(g_tot8).real > 0.5)[0]
    J_alt8 = np.kron(J_M8, J_F8 @ gamma_F8)
    J_std8 = np.kron(J_M8, J_F8)
    D_tot8_DF0 = np.kron(D_M8, np.eye(8))
    M_alt_DF0 = (J_alt8.conj().T @ D_tot8_DF0)[np.ix_(idx_p8, idx_p8)]
    n_alt = float(la.norm(M_alt_DF0))
    skew_alt = float(la.norm(M_alt_DF0 + M_alt_DF0.T)) / n_alt
    D_tot8 = D_tot8_DF0 + np.kron(g_M8, D_F8)
    JD_alt = J_alt8 @ D_tot8.conj() @ J_alt8.conj().T
    nD8 = float(la.norm(D_tot8))
    alt_mixed_parity = bool(la.norm(JD_alt - D_tot8) > 1e-6 * nD8 and la.norm(JD_alt + D_tot8) > 1e-6 * nD8)
    M_std8 = (J_std8.conj().T @ D_tot8)[np.ix_(idx_p8, idx_p8)]
    n_std = float(la.norm(M_std8))
    std_sym = float(la.norm(M_std8 - M_std8.T)) / max(n_std, 1e-300)
    _check(n_alt > 1.0 and skew_alt < 1e-10, f"d=8 D_F=0 alternative J' skew form not found: {n_alt}, {skew_alt}")
    _check(alt_mixed_parity, "d=8 alternative J' unexpectedly has definite parity with D_F != 0")
    _check(n_std < 1e-12 or std_sym < 1e-10, f"d=8 standard J_tot form not Grassmann-symmetric/zero: {n_std}, {std_sym}")
    print(f"  d=8 (k=4): D_F=0 & J'=J_M x J_F g_F -> skew nonzero form (|M|={n_alt:.3f}); "
          f"D_F!=0 -> J' mixed parity={alt_mixed_parity}; standard J_tot form symmetric/zero")
    d8_note = {
        "DF_zero_alt_J_skew_form_norm": n_alt,
        "DF_zero_alt_J_skew_rel_err": skew_alt,
        "DF_nonzero_alt_J_mixed_parity": alt_mixed_parity,
        "DF_nonzero_standard_J_form_norm": n_std,
        "DF_nonzero_standard_J_form_rel_antisym_part": std_sym if n_std >= 1e-12 else 0.0,
    }

    # Random 96-dim KO-6 sign-class internal operator at k = 2 (matching the three-generation
    # Pati-Salam Hilbert-space dimension); with N = 2, dim H_tot = 4*4*96 = 1536 and dim H_+ = 768.
    D_F96, gamma_F96, J_F96 = build_KO6_internal_F(rng, n_block=24)
    gs2, g5_2 = jw_euclidean_gammas(2)
    _, _, cands2 = build_charge_conjugations(gs2, g5_2, 4, 0)
    C_reg2 = [c[1] for c in cands2 if c[2] == -1 and c[4] == +1][0]
    D_M96, g_M96, J_M96 = build_random_hermitian_DM(rng, g5_2, C_reg2, N=2)
    D_tot96 = np.kron(D_M96, np.eye(96)) + np.kron(g_M96, D_F96)
    g_tot96 = np.kron(g_M96, gamma_F96)
    J_tot96 = np.kron(J_M96, J_F96)
    idx_p96 = np.where(np.diag(g_tot96).real > 0.5)[0]
    la_pf96, ph_pf96 = pfaffian_skew((J_tot96.conj().T @ D_tot96)[np.ix_(idx_p96, idx_p96)])
    la_det96 = 0.125 * float(np.linalg.slogdet(D_tot96 @ D_tot96)[1])
    err_96 = abs(la_pf96 - la_det96)
    # Second independent random draw with the same J_tot96: verify identical RELATIVE Pfaffian phase.
    D_M96b, _, _ = build_random_hermitian_DM(rng, g5_2, C_reg2, N=2)
    D_F96b, _, _ = build_KO6_internal_F(rng, n_block=24)
    D_tot96b = np.kron(D_M96b, np.eye(96)) + np.kron(g_M96, D_F96b)
    _, ph_pf96b = pfaffian_skew((J_tot96.conj().T @ D_tot96b)[np.ix_(idx_p96, idx_p96)])
    sign_ratio_96 = ph_pf96b / ph_pf96
    _check(err_96 < 1e-10 and abs(sign_ratio_96 - 1.0) < 1e-9, f"96-dim KO-6 check failed: {err_96}, {sign_ratio_96}")
    print(f"  Random 96-dim KO-6 sign-class internal operator at k=2 (dim H_+=768): "
          f"|ln|Pf|-ln det^(1/8)|={err_96:.2e}, relative phase ratio={sign_ratio_96.real:.12f}")

    # =====================================================================
    # THEOREM 3.1(b): Mixed Signatures (p, q) Audit for k = 1, 2, 3
    # =====================================================================
    print("=== Theorem 3.1(b): Exhaustive Mixed-Signature Audit (k = 1, 2, 3) ===")
    mixed_rows = []
    for k in [1, 2, 3]:
        gs, g_chi = jw_euclidean_gammas(k)
        for p in range(2 * k, -1, -1):
            q = 2 * k - p
            s_reg = (p - q) % 8
            s_tot = (s_reg + 6) % 8
            er_t, _, erpp_t = ko_table[s_reg]
            _, _, cands = build_charge_conjugations(gs, g_chi, p, q)
            matched = [c for c in cands if c[2] == er_t and c[4] == erpp_t]
            _check(len(matched) >= 1, f"Missing C_reg at ({p},{q})")
            row = {
                "k": k, "p": p, "q": q, "s_reg": s_reg, "s_tot": s_tot,
                "eucl_pf_s_tot_2": (s_tot == 2),
                "n_odd_matrices": 1 << (2 * k - 1),
                "n_1forms": 2 * k,
                "n_higher_forms": (1 << (2 * k - 1)) - 2 * k,
            }
            if s_tot == 2:
                C_reg = matched[0][1]
                D_M, g_M, J_M = build_random_hermitian_DM(rng, g_chi, C_reg, N=2)
                g_tot = np.kron(g_M, gamma_F8)
                J_tot = np.kron(J_M, J_F8)
                idx_p = np.where(np.diag(g_tot).real > 0.5)[0]
                phs = []
                for _ in range(3):
                    DMt, _, _ = build_random_hermitian_DM(rng, g_chi, C_reg, N=2)
                    DFt, _, _ = build_KO6_internal_F(rng, n_block=2)
                    Dt = np.kron(DMt, np.eye(8)) + np.kron(g_M, DFt)
                    _, ph = pfaffian_skew((J_tot.conj().T @ Dt)[np.ix_(idx_p, idx_p)])
                    phs.append(ph)
                all_same = all(abs((r / phs[0]) - 1.0) < 1e-9 for r in phs)
                _check(all_same, f"Mixed ({p},{q}) relative Pfaffian phase varied")
                row["pf_constant_relative_phase_verified"] = all_same
            mixed_rows.append(row)
    print(f"  Audited all {len(mixed_rows)} signatures (p,q) for k=1..3; s_tot=2 iff (4,0),(0,4),(5,1),(1,5).")

    # =====================================================================
    # THEOREM 3.1(c): Exhaustive Lorentzian Krein Chiral Weyl Admissibility
    # Labels: "mostly_plus_1_dm1" = (time, space) = (1, d-1), "mostly_minus_dm1_1" = (d-1, 1);
    # these are the two metric sign conventions for one Lorentzian signature.
    # =====================================================================
    print("=== Theorem 3.1(c): Exhaustive Lorentzian Krein Chiral Weyl Check (k = 1..4) ===")
    lor_results = {}
    for sig_name, is_mostly_plus in [("mostly_plus_1_dm1", True), ("mostly_minus_dm1_1", False)]:
        sig_out = {}
        for k in [1, 2, 3, 4]:
            d = 2 * k
            dim_reg = 1 << k
            gs, g_chi = jw_euclidean_gammas(k)
            if is_mostly_plus:
                gL = [1j * gs[0]] + gs[1:]
                ops = [1j * e for e in gL]
            else:
                gL = [gs[0]] + [1j * g for g in gs[1:]]
                ops = list(gL)
            eta = gs[0]
            for op in ops:
                _check(la.norm(eta @ op.conj().T @ eta - op) < 1e-13, "op not Krein-SA")
            real_ops = [o for o in ops if la.norm(o.imag) < 1e-12]
            imag_ops = [o for o in ops if la.norm(o.real) < 1e-12]
            valid = []
            for cname, lst in [("C_imag", imag_ops), ("C_real", real_ops)]:
                C = np.eye(dim_reg, dtype=complex)
                for mm in lst:
                    C = C @ mm
                C = C / np.sqrt(la.norm(C @ C.conj().T) / np.sqrt(dim_reg))
                eps_r = int(np.round((C @ C.conj())[0, 0].real))
                eps_eta = int(np.round((C @ eta.conj() @ C.conj().T @ eta)[0, 0].real))
                sgs = [int(np.round(np.trace((C @ o.conj() @ C.conj().T) @ la.inv(o)).real / dim_reg)) for o in ops]
                _check(len(set(sgs)) == 1, "Non-uniform Lorentzian J-sign")
                sg_op = sgs[0]
                N_l = 2
                P_l = J_swap(N_l)
                for ep_M in [+1, -1]:
                    D_Lor_M = np.zeros((dim_reg * N_l * N_l, dim_reg * N_l * N_l), dtype=complex)
                    for mu in range(d):
                        Mh = rng.standard_normal((N_l, N_l)) + 1j * rng.standard_normal((N_l, N_l))
                        Mh = 0.5 * (Mh + Mh.conj().T)
                        O_mu = (left_op(Mh) + right_op(Mh)) if (ep_M * sg_op == +1) else (left_op(Mh) - right_op(Mh))
                        D_Lor_M += np.kron(ops[mu], O_mu)
                        # At k=2 also include the 4 opposite-J-parity Krein-SA axials ops[mu] @ g_chi!
                        if k == 2:
                            ax_mu = ops[mu] @ g_chi
                            _check(la.norm(eta @ ax_mu.conj().T @ eta - ax_mu) < 1e-13, "axial not Krein-SA")
                            sg_ax = int(np.round(np.trace((C @ ax_mu.conj() @ C.conj().T) @ la.inv(ax_mu)).real / dim_reg))
                            _check(sg_ax == -sg_op, "axial J-sign did not flip")
                            Ma = rng.standard_normal((N_l, N_l)) + 1j * rng.standard_normal((N_l, N_l))
                            Ma = 0.5 * (Ma + Ma.conj().T)
                            O_ax = (left_op(Ma) + right_op(Ma)) if (ep_M * sg_ax == +1) else (left_op(Ma) - right_op(Ma))
                            D_Lor_M += np.kron(ax_mu, O_ax)
                    eta_M = np.kron(eta, np.eye(N_l * N_l, dtype=complex))
                    g_M = np.kron(g_chi, np.eye(N_l * N_l, dtype=complex))
                    J_M = np.kron(C, P_l)
                    _check(la.norm(J_M @ D_Lor_M.conj() @ J_M.conj().T - ep_M * D_Lor_M) < 1e-12, "D_Lor_M uniform J-parity failed")
                    D_tot_L = np.kron(D_Lor_M, np.eye(8)) + np.kron(1j * g_M, D_F8)
                    eta_tot = np.kron(eta_M, np.eye(8))
                    g_tot = np.kron(g_M, gamma_F8)
                    _check(la.norm(eta_tot @ D_tot_L.conj().T @ eta_tot - D_tot_L) < 1e-12, "D_tot_L not Krein-SA")
                    idx_p = np.where(np.diag(g_tot).real > 0.5)[0]
                    for jname, JF_u in [("J_M x J_F", J_F8), ("J_M x J_F g_F", J_F8 @ gamma_F8)]:
                        J_tot = np.kron(J_M, JF_u)
                        JD = J_tot @ D_tot_L.conj() @ J_tot.conj().T
                        if la.norm(JD - D_tot_L) < 1e-11:
                            ep_L = +1
                        elif la.norm(JD + D_tot_L) < 1e-11:
                            ep_L = -1
                        else:
                            continue
                        M_L = (J_tot.conj().T @ eta_tot @ D_tot_L)[np.ix_(idx_p, idx_p)]
                        nM = float(la.norm(M_L))
                        if nM > 1e-10 and la.norm(M_L + M_L.T) < 1e-10 * nM:
                            M_kin = (J_tot.conj().T @ eta_tot @ np.kron(D_Lor_M, np.eye(8)))[np.ix_(idx_p, idx_p)]
                            M_mas = (J_tot.conj().T @ eta_tot @ np.kron(1j * g_M, D_F8))[np.ix_(idx_p, idx_p)]
                            rk = int(np.linalg.matrix_rank(M_L))
                            _check(rk == len(idx_p) and la.norm(M_kin) > 1.0 and la.norm(M_mas) > 1.0,
                                   "Rank/block check failed")
                            valid.append({
                                "C": cname, "ep_M": ep_M, "J_tot": jname, "ep_L": ep_L,
                                "eps_r": eps_r, "eps_eta": eps_eta,
                                "rank": rk, "dim_H_plus": len(idx_p),
                            })
            expected_count = 4 if (k % 4 == 2) else 0
            _check(len(valid) == expected_count, f"Lorentzian count mismatch at {sig_name} k={k}: {len(valid)}")
            sig_out[f"k={k}_d={d}"] = {"valid_count": len(valid), "solutions": valid}
            print(f"  {sig_name} k={k} (d={d}): valid non-vanishing antisymmetric chiral Weyl actions = {len(valid)}")
        lor_results[sig_name] = sig_out

    # Closed-form Bott periodicity verification for k = 1..9
    bott_table = []
    for k in range(1, 10):
        eucl_ok = ((2 * k + 6) % 8 == 2)
        lor_ok = (k % 2 == 0) and ((-1) ** (k // 2) == -1)
        _check(eucl_ok == lor_ok == (k % 4 == 2), f"Bott identity mismatch at k={k}")
        bott_table.append({"k": k, "d": 2 * k, "eucl_ok": eucl_ok, "lor_ok": lor_ok})

    results["theorem_3_1_dimension_selection"] = {
        "euclidean_2k_0_table": eucl_rows,
        "d8_role_of_nonzero_DF": d8_note,
        "random_96dim_ko6_signclass_internal_operator_k2": {
            "description": "random 96-dim KO-6 sign-class internal operator (matching the 3-generation Pati-Salam Hilbert-space dimension)",
            "dim_H_plus": len(idx_p96),
            "log_abs_pf_vs_det18_err": err_96,
            "two_trial_relative_phase_ratio_real": float(sign_ratio_96.real),
        },
        "mixed_signatures_k1_to_k3": mixed_rows,
        "lorentzian_krein_exhaustive": lor_results,
        "bott_periodic_k1_to_k9": bott_table,
    }

    # =====================================================================
    # THEOREM 3.2: CCvS Fermionic Entropy Complete Monotonicity & Ghost Pole
    # =====================================================================
    print("=== Theorem 3.2: CCvS Fermionic Entropy Complete Monotonicity & Ghost Pole ===")
    mp.mp.dps = 50

    def mp_rho_small(t):
        s = mp.mpf(0)
        for n in range(1, 45):
            sgn = 1 if (n % 2 == 1) else -1
            s += sgn * (mp.mpf(n * n) / (4 * mp.sqrt(mp.pi) * (t ** mp.mpf("2.5")))) * mp.exp(-mp.mpf(n * n) / (4 * t))
        return s

    def mp_rho_large(t):
        s = mp.mpf(0)
        for k in range(0, 45):
            m = 2 * k + 1
            s += (2 * (mp.pi ** 2) * (m ** 2) - 1 / t) * mp.exp(-(mp.pi ** 2) * (m ** 2) * t)
        return s

    t_seam = mp.mpf("0.1")
    r_sm = mp_rho_small(t_seam)
    r_lg = mp_rho_large(t_seam)
    seam_rel_err = float(abs(r_sm - r_lg) / r_sm)
    _check(seam_rel_err < 1e-45, f"Jacobi theta4 seam mismatch: {seam_rel_err}")

    # Analytic positivity certificate at split t_0 = 0.06:
    # (1) For t >= 0.06: EVERY term 2*pi^2*(2k+1)^2 - 1/t >= 2*pi^2 - 1/0.06 = +3.07254 > 0!
    # (2) For 0 < t <= 0.06: in small-t alternating sum, a_n = n^2 e^{-n^2/(4t)} is strictly decreasing
    #     for n >= 1 since a_2/a_1 = 4 e^{-3/(4t)} <= 4 e^{-12.5} = 1.49e-5 < 1 and
    #     a_{n+1}/a_n = ((n+1)/n)^2 e^{-(2n+1)/(4t)} <= (9/4) e^{-12.5} < 1,
    #     so by Leibniz alternating series theorem, rho_CCvS(t) > a_1 - a_2 > (1 - 1.5e-5) a_1 > 0!
    t0_split = 0.06
    large_t_margin = float(2.0 * np.pi ** 2 - 1.0 / t0_split)
    small_t_ratio_max = float(4.0 * np.exp(-3.0 / (4.0 * t0_split)))
    _check(large_t_margin > 3.0 and small_t_ratio_max < 2e-5, "Analytic positivity margins failed")

    # Fast float64 wrappers for SciPy quadrature & root-finding
    def f_ccvs(v):
        x = np.sqrt(np.maximum(v, 0.0))
        return np.log1p(np.exp(-x)) + x / (1.0 + np.exp(x))

    def rho_small(t):
        if t <= 0.0:
            return 0.0
        n = np.arange(1, 25, dtype=float)
        return float(np.sum(((-1.0) ** (n - 1)) * (n * n / (4.0 * np.sqrt(np.pi) * (t ** 2.5))) * np.exp(-n * n / (4.0 * t))))

    def rho_large(t):
        k = np.arange(0, 25, dtype=float)
        m = 2.0 * k + 1.0
        return float(np.sum((2.0 * (np.pi ** 2) * (m ** 2) - 1.0 / t) * np.exp(-(np.pi ** 2) * (m ** 2) * t)))

    def int_rho(fn, tol=1e-13):
        i1, _ = spi.quad(lambda t: rho_small(t) * fn(t), 0.0, 0.1, epsabs=tol, epsrel=tol, limit=200)
        i2, _ = spi.quad(lambda t: rho_large(t) * fn(t), 0.1, np.inf, epsabs=tol, epsrel=tol, limit=200)
        return i1 + i2

    lap_max_err = 0.0
    for v_t in [0.0, 0.2, 1.0, 5.0, 20.0]:
        rec = int_rho(lambda t: np.exp(-t * v_t))
        lap_max_err = max(lap_max_err, abs(rec - f_ccvs(v_t)))
    _check(lap_max_err < 1e-13, f"Laplace reconstruction error: {lap_max_err}")

    M0_exact = float(mp.log(2))
    M2_exact = float(mp.mpf(9) / 2 * mp.zeta(3))
    M4_exact = float(mp.mpf(225) / 4 * mp.zeta(5))
    M2_num, _ = spi.quad(f_ccvs, 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    M4_num, _ = spi.quad(lambda v: v * f_ccvs(v), 0.0, np.inf, epsabs=1e-13, epsrel=1e-13)
    _check(abs(M2_num - M2_exact) < 1e-11 and abs(M4_num - M4_exact) < 1e-10, "Exact zeta moments mismatch")

    def F_W(z):
        if z == 0.0:
            return -1.0 / 20.0
        fs, _ = spi.quad(lambda xi: np.exp(-z * xi * (1.0 - xi)), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)
        return 1.0 / (3.0 * z) + 2.0 * (fs - 1.0) / (z * z) + (fs - 1.0) / (2.0 * z)

    def Pi2_ccvs(z, tol=1e-13):
        if z == 0.0:
            return 1.0
        return 1.0 + (6.0 * z / M2_exact) * int_rho(lambda t: F_W(t * z), tol)

    def g_prime(u):
        fs, _ = spi.quad(lambda xi: np.exp(-u * xi * (1.0 - xi)), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)
        fsp, _ = spi.quad(lambda xi: -xi * (1.0 - xi) * np.exp(-u * xi * (1.0 - xi)), 0.0, 1.0, epsabs=1e-12, epsrel=1e-12)
        return 2.0 * fsp / u - 2.0 * (fs - 1.0) / (u * u) + 0.5 * fsp

    pi2_lo = float(Pi2_ccvs(71.97))
    pi2_hi = float(Pi2_ccvs(71.98))
    _check(pi2_lo > 0.0 and pi2_hi < 0.0, f"Root bracket failed: {pi2_lo}, {pi2_hi}")
    z_plus_ccvs = float(spo.brentq(Pi2_ccvs, 71.97, 71.98, xtol=1e-13))
    res_z_plus = float(abs(Pi2_ccvs(z_plus_ccvs)))
    pi2_prime_z_plus = float((6.0 / M2_exact) * int_rho(lambda t: g_prime(t * z_plus_ccvs)))
    pi2_prime_fd = float((Pi2_ccvs(z_plus_ccvs + 1e-4) - Pi2_ccvs(z_plus_ccvs - 1e-4)) / 2e-4)
    pole_residue = float(1.0 / (z_plus_ccvs * pi2_prime_z_plus))
    asym_limit = float(-6.0 * M4_exact / M2_exact)  # = -75 zeta(5) / zeta(3)
    slope_0 = float(-0.3 * M0_exact / M2_exact)
    _check(
        res_z_plus < 1e-12 and 71.97 < z_plus_ccvs < 71.98
        and pi2_prime_z_plus < -1e-3 and abs(pi2_prime_z_plus - pi2_prime_fd) < 1e-10
        and pole_residue < -3.0,
        f"CCvS pole check failed: z={z_plus_ccvs}, dPi={pi2_prime_z_plus}, res={pole_residue}",
    )
    # Coarse grid of Pi_2 on (0, 71.9]: recorded WITHOUT assertion. It probes, but does not prove,
    # uniqueness of the zero on (0, 72); note g(u) = u F_W(u) is not monotone (g -> -1/6 from below).
    z_grid = [5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 65.0, 70.0, 71.9]
    pi2_grid = [float(Pi2_ccvs(zg, 1e-10)) for zg in z_grid]
    grid_all_positive = bool(all(v > 0.0 for v in pi2_grid))

    results["theorem_3_2_ccvs_entropy_nogo"] = {
        "moments_precision_note": "M_2, M_4 compared in float64 (scipy quad); only the theta_4 seam uses 50 digits",
        "M0_ln2": M0_exact,
        "M2_9over2_zeta3": M2_exact,
        "M4_225over4_zeta5": M4_exact,
        "M2_num_err_float64": abs(M2_num - M2_exact),
        "M4_num_err_float64": abs(M4_num - M4_exact),
        "jacobi_theta4_seam_t0p1_rel_err_50dps": seam_rel_err,
        "analytic_positivity_split_t0": t0_split,
        "large_t_min_coeff_2pi2_minus_1overt0": large_t_margin,
        "small_t_leibniz_ratio_max_a2_over_a1": small_t_ratio_max,
        "laplace_reconstruction_max_err": lap_max_err,
        "Pi2_prime_0": slope_0,
        "asymptotic_zPi2_limit_minus_75_zeta5_over_zeta3": asym_limit,
        "bracket_Pi2_71p97": pi2_lo,
        "bracket_Pi2_71p98": pi2_hi,
        # float64 nested adaptive quadrature: z_+ is reliable to about 10 significant digits.
        "spacelike_spin2_zero_z_plus_float64": z_plus_ccvs,
        "Pi2_at_z_plus_residual": res_z_plus,
        "Pi2_prime_at_z_plus": pi2_prime_z_plus,
        "Pi2_prime_fd_err": abs(pi2_prime_z_plus - pi2_prime_fd),
        "euclidean_propagator_residue_at_z_plus": pole_residue,
        "Pi2_grid_z_no_assertion": z_grid,
        "Pi2_grid_values_no_assertion": pi2_grid,
        "Pi2_grid_all_positive": grid_all_positive,
        "Pi2_grid_min": float(min(pi2_grid)),
    }
    results["all_checks_passed"] = True

    print(
        f"  Jacobi theta4 seam err (50 dps) = {seam_rel_err:.2e}, Laplace err = {lap_max_err:.2e}; "
        f"positivity margins: large-t >= +{large_t_margin:.3f}, small-t a2/a1 <= {small_t_ratio_max:.2e}"
    )
    print(
        f"  M_0={M0_exact:.6f}, M_2={M2_exact:.6f}, M_4={M4_exact:.6f}, "
        f"z_+^(CCvS) = {z_plus_ccvs:.10f} (asym -6M4/M2 = {asym_limit:.6f})"
    )

    out_path = pathlib.Path(__file__).resolve().parent / "register_dimension_selection_and_ccvs_pole_results.json"
    out_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"ALL CHECKS PASSED -> {out_path.name}")


if __name__ == "__main__":
    main()
