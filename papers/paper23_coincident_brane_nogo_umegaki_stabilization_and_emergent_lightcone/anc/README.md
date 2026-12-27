# Paper XXIII Ancillary Verification Suite

**Manuscript:** *Coincident-Brane Chiral Repulsion, Local Relative-Entropy Stabilization in a Parameter Window, Exact Fuzzy-Sphere Tachyon Mechanics, and Fixed-Background Dirac Propagation Fronts and Commutator Bounds* (Part III-A, Proof Module 3 of the *Modular Fuzzy-Null Quantum Gravity* series)  
**Author:** ruina37520198-a11y (`Independent Researcher, Taiwan`, ORCID `0009-0005-2916-6121`)

This directory contains three self-contained Python verification scripts and the three deterministic JSON summaries they produce. They reproduce the following calculations. The HMC means and errors are inputs from Paper XXII, Table 6 and its ancillary data. The suite covers the No-Go J coincident-brane curvature and its general four-axis corollary, the N = 12 branch ordering, the exact anticommutator pole cancellation and local Umegaki stabilization in a parameter window, the exact Wigner-6j Daleckii-Krein formula for the transverse S^2_N tachyon, the spontaneous Kramers crystals and the N = 6 soft mode, and the real-time Dirac commutator bounds, operational propagation fronts, and Connes distances.

## Requirements

- Python 3 with NumPy and SciPy (no other third-party packages; no GPU; no network access).
- Reference environment: Python 3.12.10, NumPy 2.5.3 and SciPy 1.18.1 (recorded in the `software` block of `emergent_dirac_lightcone_and_focusing_results.json`).
- All computations are deterministic: fixed seeds via `numpy.random.default_rng`, single-threaded BLAS environment settings, dense LAPACK eigensolvers, and exact rational Racah sums for the Wigner 6j symbols.

## Usage

Run from the manuscript directory (the parent of `anc/`):

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
PYTHONHASHSEED=0 python3 -O -B -W error anc/verify_coincident_brane_nogo_and_umegaki_stabilization.py
PYTHONHASHSEED=0 python3 -O -B -W error anc/verify_daleckii_krein_s2_tachyon_and_soft_mode.py
PYTHONHASHSEED=0 python3 -O -B -W error anc/verify_emergent_dirac_lightcone_and_focusing.py
```

Each script writes its JSON next to itself (the output path is resolved from the script location), so running from inside `anc/` gives the same result. The scripts take no command-line arguments.

**Runtime guards.** Every verification is a `_check` guard that raises `RuntimeError("VERIFICATION FAILED: ...")`, not an `assert`, so all checks stay active under `python -O`. A failed guard aborts the script with a nonzero exit status. With `-W error`, any Python, NumPy or SciPy warning is also fatal. The first script additionally records named expectations (hard and soft) in its JSON; it writes the JSON first and then exits nonzero if any hard expectation failed. A successful run ends with a line containing `CHECKS PASSED` and the name of the JSON written.

**Verification counts.** With the flags above, Scripts 1, 2 and 3 execute 455, 6072 and 1382 calls to `_check`, respectively (7909 total, including repeated calls in loops). The corresponding static call-site counts are 78, 93 and 131. Script 1 also records 73 named expectations (72 hard and 1 soft), all passing. Two runs of each modified script produced byte-identical JSON on the reference stack.

**Runtimes and deterministic JSONs** (reference environment; wall-clock timings are printed only to `stdout` and omitted from the JSON files so reruns on the reference environment are byte-for-byte deterministic):

| Script | Indicative wall time |
|---|---|
| `verify_coincident_brane_nogo_and_umegaki_stabilization.py` | ~24 s (N = 12 multi-start optimizations and N = 4 lambda_ent scan) |
| `verify_daleckii_krein_s2_tachyon_and_soft_mode.py` | ~18 s (full N = 3..50 scan across 1 <= L <= N-1 and N = 6..12 crystal polish) |
| `verify_emergent_dirac_lightcone_and_focusing.py` | ~7 s (ladder-nilpotency bounds, barrier-SDP Connes distances, and wavepackets) |

**Checksum verification.** On the exact reference Python/NumPy/SciPy/BLAS stack, reruns reproduce the JSON files byte-for-byte. On other BLAS builds or Python/NumPy/SciPy versions, floating-point roundoff or recorded version strings may differ at the ulp level, so verify `SHA256SUMS.txt` *before* rerunning, or run on a copy of `anc/`.

### 1. Coincident branes, N = 12 branch ordering, and Umegaki stabilization

`verify_coincident_brane_nogo_and_umegaki_stabilization.py` -> `coincident_brane_nogo_and_umegaki_stabilization_results.json`

- **Self-checks.** Physical-scale chiral-block versus full 4N^2 operator verification (`|dE| <= 1.43e-14`, `|dg|_inf <= 5.47e-14`), including a genuine `c_F * (1 + 1e-5)` recomputation sensitivity check against the unperturbed full reference (and analytic `ln det` shift match), plus exact `S^2_N0` spectra through `N0 = 12`.
- **Theorem 2.1 (No-Go J).** Exact separation curvature `(4k/N0) sum_lambda V'(lambda^2)` versus Richardson finite differences for `2 x S^2_3` (-144.956383), `2 x S^2_4` (-117.540404) and `3 x S^2_2` (-306.972987, including `T = diag(1,1,-2)` independence and the exact finite-`delta^2` radial-stationarity negativity identity). The full 144 x 144 Hessian of `2 x S^2_3` has inertia (21, 39, 84); its 39 zero modes match the explicit symmetry tangent space (`su(2) x I_3` stabilizer inside `su(6)`), and the script gives the Daleckii-Krein block anatomy of the Higgs, tangential and breathing modes.
- **Corollary 2.2 (general four-axis instability).** `2 x PhaseIII_5` (N = 10, seed 205, `n0 = 4`): all four axes are tachyonic (-68.731826, -66.887789, -73.946874, -74.854367), with singular pole -80, full kernel term -79.84 and a vanishing zero-nonzero block. Also verifies `n0 > 4` three-axis (`n0 = 8`, irreducible on `M_2`) and genuine Gram-rank-4 four-axis (`n0 = 12` on `M_4`, min centered Gram eigenvalue `0.0225`, exercising strict `4 < ||P_0(Gamma^mu x I)P_0||_F^2 < n0`).
- **Proposition 2.3 (N = 12 reversal).** Per-seed Kramers tests on unconstrained seeds 212-215 (seeds 213-215 each individually converge to `ker = 1/4` Kramers crystals passing `a_4` doublet splitting `< 1e-5`, `K^2 = -1` conjugation residual `< 1e-4`, and `||U_K U_K^* + I||_F < 1e-12`, whereas seed 212 converges to odd-block `S^2_5 (+) S^2_7` and breaks `a_4` pairing with split `0.5678`), the two-latitude partitions (6,6), (5,7), (4,8) and (3,9), and the hard-enforced reversal `E_Kr - E_{6+6}` = `+0.042299` (`delta^2 = 0.005`) to `-0.345639` (`5e-4`), plus hard-enforced positive intra-sheet `l = 2` curvatures.
- **Theorem 3.1 (pole cancellation).** `delta^2` sweep `5e-2 ... 5e-6` on `S^2_4` (plus axis `mu = 4` cross-check) for scalar and traceless (`U/2, J1, J3`) directions, kernel-block norms, and `delta^2 -> 0` limits.
- **Proposition 3.2 (Umegaki stabilization).** Crossing lower bound `lambda_ent = 44.799015`; local thresholds `9.347861`, `45.808159` and `32292.477632` (Schur complement, with FD-step stability and bracketing); and the `lambda_ent in [0, 1000]` regime scan (Table 2).

- **Parameter window.** `S2_4_window` locates the stationary L = 2 zero at c_F = 0.277276803 (rounded) by direct divided differences. The Schur scan uses Richardson extrapolation at steps 2e-4 and 1e-4. At the crossing the mixed block remains nonzero and the threshold is null in JSON because no finite weight suffices.

### 2. Wigner-6j Daleckii-Krein tachyon formula, Kramers crystals, and soft mode

`verify_daleckii_krein_s2_tachyon_and_soft_mode.py` -> `daleckii_krein_s2_tachyon_and_soft_mode_results.json`

- **Theorem 4.1.** Clifford-spin identities, kernel annihilation, exact parity selection rule, and 6j orbital weights. Closed form versus the full `4N^2` Daleckii-Krein evaluation for `N in {3,4,5,6,7,10}`, `L in {2,3,4}`: maximum discrepancy `<= 2.14e-14`. Exact `L = 1` Goldstone rotation check (`|H_4(1; N)| <= 3.56e-14` for `N = 3..50`). Double-precision evaluation of the exact closed form for `N = 3..50` across `2 <= L <= N-1`: `L = 2, 3, 4` onsets at `N = 5, 7, 9` at the baseline point (Table 3), higher-`L` crossovers (`L = 3 < L = 2` from `N = 14`, `L = 4 < L = 3` from `N = 21`), bosonic/fermionic split, and `r_* N / sqrt(ln N)` and monotone `kappa_N` diagnostics.
- **Proposition 4.2(a).** Four-axis crystals at `N = 6, 8, 10, 12` (seeds 11, 15, 210, 213): the signed `K^2 = -1` Kramers pattern verified to residual < 1e-10 `(-1,-1,-1,+1)`, the rotation-invariant `K^2 = +1` partner `(+1,+1 | -1 | +1)` on `(degenerate Gram pair | singlet | a_4)` at `N = 6, 8, 12` (approx. at `N = 10`), `a_4` doublet splittings, the 32-pattern scan, and the spectral-dimension peaks of `D_K^2` and `Delta_mod` (Table 4).
- **Proposition 4.2(b).** `N = 6` Hessian inertia `(0, 45, 99)`, soft mode 45 (eigenvalue `0.014718`, Lorenz residual, breathing trace, quartic coefficient `c_4 = 11.6172`), the `beta`-matched (`beta = 100, 200, 400`) 1D even-quartic thermal multiplet predictions (`98.4352`, `98.4727`, `98.4952`), and the comparison with the Preprint 2 (Paper XXII, Proposition 4.2 / Table 6, `180`-trajectory `beta = 100, 200, 400` hot/cold) HMC deficits (`1.72 sigma / 2.27 sigma` at `beta = 100`, `1.20 sigma / 0.64 sigma` at `beta = 200`, `0.39 sigma / 0.11 sigma` at `beta = 400`).

- **Fixed couplings.** `fixed_NcF` scans N = 3..9 at N c_F = 1.0, 1.5 and 12. The first negative sizes for L = 2, 3, 4 are (5,7,9), (4,7,9) and (4,7,9). The independent 6j crossing is N c_F = 1.10910721 at N = 4.
- **HMC comparison.** Paper XXII's single-mode Q_beta already includes mode 45. At beta = 200, the six-mode deficit 0.5273 includes 0.4898 from mode 45. Only 0.0375 comes from modes 46..50.

### 3. Real-time Dirac commutator bounds, Connes distance, and operational fronts

`verify_emergent_dirac_lightcone_and_focusing.py` -> `emergent_dirac_lightcone_and_focusing_results.json`

- **Theorem 5.1(i).** Phase I causal freeze-out (diagonal and rotated, `N = 6, 8`).
- **Theorem 5.1(ii).** Universal short-time Lipschitz commutator bound `C(t) <= min(1/2, |t| L_D(P_0))` (with explicit vacuity threshold `1/(2 L_D(P_0))` and adjacent-pair saturation ratio), Halmos two-projection cross-checks, and the exact `S^2_N` separation-dependent ladder-nilpotency bound `C_{m,m'}(t) <= min(1/2, (N|t|)^{2|m-m'|-1} / (2|m-m'|-1)!)` with exact antipodal leading coefficient `(N-1)! (N-2)! sqrt(N-1)`.
- **Theorem 5.1(iii).** Reduction of `[D_K, pi(f)]` on `S^2_N` to the Grosse-Presnajder (1995) / Grosse-Klimcik-Presnajder (1997, `hep-th/9507074`) spinorial Dirac commutator, recovering the D'Andrea-Lizzi-Varilly (2013, Prop. 4.4 / Cor. 4.5) closed form `sum_k (k(N-k))^{-1/2}`, cross-checked against `fp64` primal-dual barrier-SDP enclosures on `S^2_6` and `S^2_8`.
- **Theorem 5.1(iv).** Exact quadrupole Connes-distance invariance via `chi_3 = -i Gamma^1 Gamma^2 Gamma^3`.
- **Lemma 5.2 & Numerical Result 5.3.** Exact `2 pi` revival and chiral time reflection (`Lemma 5.2`), and operational wavepacket / Heisenberg commutator propagation fronts and antipodal focusing for `S^2_6, S^2_8, S^2_12` and Phase III `N = 6, 8` (coverage matrix and Table 5, with `top_eigen_gap > 1e-3` guards, direct numerical `K^2 = -1` certificates and exclusion of the `theta = pi/2` numerical Kramers doublet on Kramers-axis planes, Weyl/Lipschitz avoided-crossing verification on `N = 8` plane `(0,3)`, and oriented-frame fixed-`e_0` vs `O(2)`-invariant spin-averaged / Heisenberg-commutator benchmarks on `N = 6` plane `(2,3)`), `-i Gamma^1 Gamma^2 = sz x I_2` spinor class splitting, radial-rescaling invariance, and the quadrupole probe.

## Verification Digests

SHA-256 checksums for all scripts, reference JSON outputs, and this README are recorded in `anc/SHA256SUMS.txt`. To verify, run from inside `anc/`:

```bash
sha256sum -c SHA256SUMS.txt
```
