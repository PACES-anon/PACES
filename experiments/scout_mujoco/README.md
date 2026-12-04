# Closed-loop docking with the standard Scout Mini in MuJoCo

Two independently simulated Scout Minis drove the same 24 starts on a level floor. Full scan and certified prefix use the same five-state prediction model, stage derivatives, optimizer and costs. Each trial lasts 8 s and includes 40 planning releases. The plant executes its previous command until a new plan arrives. We measured complete solver and queue-validation time on the host and applied each accepted plan at the next 2 ms physics tick. Both methods read the simulated base pose and wheel encoders. The repeat reverses solver order on the same starts. [Protocol](PROTOCOL.md) · [Model provenance and calibration](model/README.md)

| Metric, full → prefix | First batch | Reversed-order batch |
| --- | ---: | ---: |
| Same-observation horizons and wheel queues equal | 1,920/1,920 | 1,920/1,920 |
| Same-release horizons equal on independent vehicles | 954/960 | 953/960 |
| Actual stage Jacobian evaluations in closed loop | 227,544 → 19,793 | 227,544 → 19,841 |
| P50 / P95 solve latency, ms | 5.72 / 6.46 → 1.10 / 3.26 | 5.68 / 6.07 → 1.08 / 3.21 |
| P95 latency until queue installation, ms | 8 → 4 | 8 → 4 |
| Mean terminal position error, cm | 2.02 → 1.91 | 1.94 → 1.91 |
| Mean absolute heading error, degrees | 0.0139 → 0.0127 | 0.0149 → 0.0122 |
| Successful starts per method | 24/24 for both | 24/24 for both |

The opposite solver was replayed on every logged observation. Across 3,840 comparisons, attempted and accepted horizons agreed, and the largest absolute difference between issued wheel speeds was zero. Accounting for both arms on these common inputs, the Jacobian reduction was 91.25% and 91.26%. A different delivery time can change the next observation. The 13 horizon disagreements at the same release on different vehicles were all one prediction step. Each method delivered all 960 requests per batch before the 50 ms deadline. Replay of all 96 physical episodes reconstructed the recorded observations and endpoints. These results cover deterministic, flat-floor simulation with a response calibrated against the converted model. [Common-input checks](data/same_observation.csv) · [Online work, latency and errors](data/summary.csv) · [Individual endpoints](data/per_seed.csv) · [Paper figure](../../figures/scout_mujoco.pdf)

## Reproduction

Run from the paper repository root with Python, the pinned HOP checkout documented in the root README, and the following dependencies.

```sh
python -m pip install -r requirements_experiments.txt mujoco==3.10.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B experiments/scout_mujoco/model/prepare.py --source build/scout_source --out build/scout_plant
python -B experiments/scout_mujoco/model/check.py --source build/scout_source --model build/scout_plant --out build/scout_calibration.json
for batch in 1 2; do
  python -B experiments/scout_mujoco/run.py --phase time --batch "$batch" --hop ./upstream_hop --model build/scout_plant --out rerun/scout_mujoco
done
for batch in 1 2; do
  python -B experiments/scout_mujoco/run.py --phase verify --batch "$batch" --hop ./upstream_hop --model build/scout_plant --out rerun/scout_mujoco
done
python -B experiments/scout_mujoco/aggregate.py --data rerun/scout_mujoco --out rerun/scout_mujoco
```

To replay the published physics without repeating the timings, copy the archived data to a working directory and run the two verification commands on that copy. To recompute the tables and figure directly from the archived events:

```sh
python -B experiments/scout_mujoco/aggregate.py --data experiments/scout_mujoco/data --out build/audit/scout-mujoco
python -B figure_source/publication/new_results/plot_scout.py --data-root . --out build/figures
```

The source Xacro and visual meshes are downloaded at pinned hashes during model preparation. The figure's rendered vehicle is also supplied as a PNG. To regenerate it, run `python -B experiments/scout_mujoco/render_vehicle.py --model build/scout_plant --out build/scout_vehicle.png`.
