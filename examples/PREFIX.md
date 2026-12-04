# Affine scans, QR-iLQR, Recursive-LDL and orbital ATCS

Run the commands from the extracted package root. The Python packages and versions are in `requirements_experiments.txt` and `requirements_reviewer.txt`. The optimized orbital LP adapter uses SciPy 1.17.1 and checks the native HiGHS version.

## Prefix, orbit and recursive factorization

```sh
python -m pip install -r requirements_experiments.txt -r requirements_reviewer.txt
sh third_party/recursive_ldl/prepare.sh
python -m experiments.persson_ldl.native.build
python -m unittest tests.test_prefix_v3 tests.test_prefix_qr_v3 tests.test_orbital_fast_planner experiments.persson_ldl.test_problem experiments.persson_ldl.native.test_native
python examples/verify_prefix_solvers.py
```

The verification script solves the first frozen rotor input in the Recursive-LDL study (`hover-00-w0.05`). The exhaustive sweep covers every horizon from 6 through 60. The three methods visit 55, 38 and 34 candidates and return the same 39-step, four-motor queue at objective 16.4440233868. The full Recursive-LDL design contains 48 rotor requests over horizons 6–60 and 66 Scout requests over horizons 3–60. The native upstream and QDLDL can both be built offline from `third_party/recursive_ldl`.

For the first orbital request, the ATCS and screened planners visit 41 and 6 LPs including queue recovery. Both choose horizon 8 and objective 41.3675666826 with identical 8-by-3 controls. The frozen orbital matrices and disturbance streams are under `experiments/atcs_orbital/inputs/` and `experiments/orbital_fast/inputs/`.

## Inclined figure-eight trajectory

```sh
sh third_party/prepare_hop.sh upstream_hop
python -B experiments/inclined_flight/run.py --hop upstream_hop --out rerun/inclined_flight
```

The first command fetches the upstream HOP baseline (`6efd35e2b468b1e4e07f1c177b15129a9d56516f`). An existing checkout at this revision enables offline use with `sh third_party/prepare_hop.sh upstream_hop /path/to/HOP`. The package includes the project's own QR-iLQR and closed-loop controller sources.

The three trajectories, control outputs, per-release decisions and certificate trace are written under the chosen output directory. `summary.json` records 54 paired replans over 10.8 s. At 5 s the selected horizon is 27 and the suffix is certified at step 29 of 60.
