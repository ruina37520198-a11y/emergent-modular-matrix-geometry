# Paper XXII verification suite

*Chiral Zero Modes, Fuzzy-Sphere Instabilities, and Finite-Chain Euclidean HMC in Modular Matrix Geometries*  
ruina37520198-a11y, Part III-A, Proof Module 2

## Reproducing the reference files

Run from the manuscript directory. The reference environment uses Python 3.12.10, NumPy 2.5.3 and SciPy 1.18.1. The scripts set OMP, OpenBLAS, MKL and NumExpr thread counts to one before numerical imports.

```powershell
$env:PYTHONHASHSEED = '0'
$env:OMP_NUM_THREADS = '1'
python -O -B -W error anc/verify_8matrix_flat_collapse_and_ramgoolam_obstruction.py
python -O -B -W error anc/verify_ko6_hierarchy_and_s2_dimensional_inflation.py
python -O -B -W error anc/verify_hessian_stability_and_euclidean_hmc.py
```

Each script writes an LF-terminated JSON beside itself, with sorted keys and no timings. All checks use explicit `_check` guards, active under `-O`. A failure raises `RuntimeError`. Check totals include repeated guards such as every leapfrog step in the reversibility test. The reference totals and digests depend on the platform. Different BLAS/LAPACK builds can change optimization paths and HMC trajectories.

| Script | Output in anc/ | Passed | Failed |
|---|---|---:|---:|
| 1 | `eight_matrix_collapse_and_ramgoolam_obstruction_results.json` | 494 | 0 |
| 2 | `ko6_hierarchy_and_s2_dimensional_inflation_results.json` | 528 | 0 |
| 3 | `hessian_stability_and_euclidean_hmc_results.json` | 396 | 0 |

The baseline is (alpha, c_F, delta^2) = (1, 0.25, 0.005). Script numbers follow the command order. Each JSON was reproduced byte for byte in two runs on the reference platform. From `anc/` on a system with GNU coreutils, use `sha256sum -c SHA256SUMS.txt` to check all seven files.

## 1. Flat spectra and covariant zero modes

The first script checks scalar, traceless-involution and normalized steered collapse. Only the anticommutator data are steered in the last construction. Controls include tied h_2, the connected N=2 example, a single guided Nelder-Mead start (0.3, 0.3) at N=4, gradient differences and one eight-matrix start at each of two regulators.

The Spin(4) enumeration stores **twice** the left and right spins. Ordered pairs of summands retain multiplicities. Admissibility means at least one vector edge, and the connected multiplicity-free restriction refers to the graph of labels. The bounds are forced nullities. Explicit covariant matrices are tested only at N=4, 5 and 12.

| N | 4N^2 | Modules | Universal | Connected multiplicity-free |
|---:|---:|---:|---:|---:|
| 4 | 64 | 1 | 24 | 24 |
| 5 | 100 | 2 | 36 | 36 |
| 6 | 144 | 4 | 52 | none |
| 7 | 196 | 10 | 60 | 60 |
| 8 | 256 | 18 | 76 | 76 |
| 9 | 324 | 33 | 104 | none |
| 10 | 400 | 59 | 80 | 80 |
| 11 | 484 | 105 | 100 | 100 |
| 12 | 576 | 174 | 116 | 128 |

The singlet plus vector at N=5 has 36 Dirac zeros out of 100 and a one-dimensional Laplacian kernel. The four admissible N=6 modules all decouple for one Hermitian quadruple. The empty restricted column at N=9 gives no general irreducibility test.

The Guralnik-Ramgoolam label is n_GR = 2n - 1. The Schur sum gives 8 n^2 (n+2) for n=1 through 10. The original 33 sampled rays at n=1 all yield 24 zeros. At n=2 eleven of twelve give 128, one gives 288. The additional z_A = +i z_K and -i z_K tests give 32 and 48 at n=1, 288 and 384 at n=2. Halving the relative magnitude restores the lower bound. The scalar covariance-breaking control at N=4 lifts all zeros.

| N | Covariant minimum | Two-sphere minimum | Difference | IR comparison constant |
|---:|---:|---:|---:|---:|
| 4 | 12.1647 | 8.3452 | +3.8195 | 7.5094 |
| 12 | 81.3849 | 46.0302 | +35.3547 | 51.3603 |

The two finite-regulator energies are optimized separately in the squared scale. The infrared constant uses the fixed sphere scale 1/N.

## 2. Mass sum, transverse curvature and fixed-product scans

The 96-dimensional KO-6 block tests the algebraic Pfaffian identity. Its mass spectrum is synthetic. At N=6 the heavy-only proxy reaches the commuting energy in 18/20 starts. Both proxies with light weights give connected endpoints in 20/20 starts. The script compares the closed two-sphere Dirac spectrum at N=2 through 8 and calculates the full transverse Hessian at N=3 through 7.

Scripts 2 and 3 compare reduced and full evaluations at random configurations and the N=4,6 minima. Script 2 includes the three-scale N=6 minimum. Energy and gradient errors use max(1, reference norm) as denominator. Directional finite differences and the doubled singular spectrum provide separate checks.

The baseline and weighted starts are standard normal draws times 0.25. Fixed-product starts use 0.10. Seeds run from 1 through 20 at N=4,5,6 and 1 through 10 at larger N. Convergence requires L-BFGS-B success and gradient infinity norm below 1e-6. All 360 runs pass, including a directional polish and a final solver test at N*c_F=12, N=4, seed 7. Counts within 1e-6 of the best energy describe these deterministic starts only. They do not estimate basin probabilities. Nullity thresholds are 1e-6 for Delta_mod and 1e-4 for |D_K|.

| N | Baseline E | Baseline hits | N*c_F=1.5 hits | N*c_F=12 hits |
|---:|---:|---:|---:|---:|
| 4 | 8.345179 | 20/20 | 20/20 | 20/20 |
| 5 | 11.684437 | 20/20 | 20/20 | 20/20 |
| 6 | 15.363204 | 19/20 | 19/20 | 20/20 |
| 7 | 19.354638 | 10/10 | 8/10 | 8/10 |
| 8 | 23.634795 | 7/10 | 10/10 | 8/10 |
| 9 | 28.181938 | 8/10 | 9/10 | 9/10 |
| 10 | 32.976302 | 8/10 | 6/10 | 8/10 |

For q = N*c_F/12 the rescaled triple is (alpha*q, c_F/q, delta^2/q). Recover the original action by multiplying the rescaled action by q and subtracting N^2*c_F*ln(q). The restored N=6 energy at (0.125, 2, 0.04) is 15.363204. Script 2 tests energies and gradients at the optimum and a nearby point. The two fixed-product pairs (alpha_m, delta_m^2) are (0.125, 0.04) and (1, 0.005). The N=4 quadrupole is positive at baseline and negative in both scans.

## 3. Full Hessians and finite HMC chains

At N=4 the full Frobenius Hessian has 0 negative, 22 orbit and 42 positive modes. At N=6 the corresponding counts are 0, 45 and 99. The best of 20 runs used seed 13. The JSON includes tangent ranks, projector differences and a seven-point parameter scan.

All HMC samples use baseline couplings. N=4 uses fresh Gaussian configurations of scale 0.15. The N=6 hot sequence starts at scale 0.08 and carries the final state into each next stage. Cold starts reset to the centered N=6 minimum. The first hot step estimate is 0.6/sqrt(beta*largest Hessian eigenvalue). Later hot stages at N=6 use the previous tuned step times sqrt(previous beta / beta). Each cold stage starts tuning at the corresponding hot stage's tuned step. Trajectory seeds govern momenta, jitter and acceptance draws. Initial configuration seeds are separate. The two beta=200 hot reversibility tests use seeds 901 (N=4) and 902 (N=6).

| N | Start | beta | Configuration seed or source | Trajectory seed | Initial step | Tuned step | Leapfrog steps | Adapt / therm / measured |
|---:|---|---:|---|---:|---:|---:|---:|---|
| 4 | hot | 1 | 1501 | 501 | 0.094701 | 0.071432 | 7 | 40 / 20 / 240 |
| 4 | hot | 5 | 1505 | 505 | 0.042352 | 0.044639 | 11 | 40 / 20 / 240 |
| 4 | hot | 20 | 1520 | 520 | 0.021176 | 0.024940 | 20 | 40 / 20 / 240 |
| 4 | hot | 80 | 1580 | 580 | 0.010588 | 0.014121 | 35 | 40 / 20 / 240 |
| 4 | hot | 200 | 1700 | 700 | 0.006696 | 0.008340 | 60 | 40 / 20 / 240 |
| 6 | hot | 1 | 701 | 711 | 0.083336 | 0.053936 | 9 | 30 / 10 / 180 |
| 6 | hot | 5 | previous hot endpoint | 715 | 0.024121 | 0.039087 | 13 | 30 / 10 / 180 |
| 6 | hot | 25 | previous hot endpoint | 735 | 0.017480 | 0.020336 | 25 | 30 / 10 / 180 |
| 6 | hot | 100 | previous hot endpoint | 810 | 0.010168 | 0.010187 | 49 | 30 / 10 / 180 |
| 6 | hot | 200 | previous hot endpoint | 910 | 0.007203 | 0.008993 | 56 | 30 / 10 / 180 |
| 6 | hot | 400 | previous hot endpoint | 1110 | 0.006359 | 0.007071 | 71 | 30 / 10 / 180 |
| 6 | cold | 100 | minimum | 2700 | 0.010187 | 0.010708 | 47 | 30 / 10 / 180 |
| 6 | cold | 200 | minimum | 2800 | 0.008993 | 0.008061 | 62 | 30 / 10 / 180 |
| 6 | cold | 400 | minimum | 3000 | 0.007071 | 0.005164 | 97 | 30 / 10 / 180 |

Each stage adapts log step size toward acceptance 0.78, using gain 1.2/sqrt(t+1) and averaging log steps over the second half. Then the nominal step is frozen. The leap count is round(0.5/step) bounded between 2 and 100 at N=4 or 120 at N=6. Thermalization and measurement use uniform +/-10% step jitter with fixed leap count. Coordinates and momenta are projected to the traceless subspace. All measured endpoints are included. No overflow guard fired during measurement. The unclipped Creutz estimator and observable errors use Sokal windows with a 0.5 floor on the integrated autocorrelation time and a half-series window cap.

The even one-dimensional soft slices have V(t) = lambda*t^2/2 + c4*t^4 in Frobenius units. Two step sizes and extrapolation give c4 = 15.69744 and 11.61727. Numerical quadrature at beta=200 yields predictions of 39.584 and 98.510 for 2*beta*(mean E - minimum E). At N=6 the weighted fits of the residual shortfall to A/beta across beta=100,200,400 give A = 288 +/- 134 hot and 347 +/- 146 cold. The diagonal MCSE weights omit possible interstage correlations. The finite samples cannot determine the exponent or establish mixing.
