# Orange Pi 5 Max quadrotor loop

The 4 s hover test runs the registered strict PACES controller on the board, with one request released every 200 ms and a nominal 5 ms queue-consumption period. Only the initial state is taken from the 144-record archive. A four-motor in-memory sink advances the pinned HOP nonlinear software plant. At the next release the planner receives the resulting twelve-component state. The only motor output is written into the experiment log.

From the existing project-owned Orange Pi ARM64 runtime, use the copied driver and a fresh result directory:

```bash
runtime=/home/orangepi/paces-onboard/20261122/runtime
source "$runtime/activate.sh"
export PATH="$runtime/toolchain/cmake/data/bin:$PATH"
cd "$runtime/repo"
PYTHONPATH="$runtime/repo" "$runtime/native-reference/env/bin/python" -B /path/to/quad_board_loop.py \
  --runtime "$runtime" --out /path/to/new-result --planner-cpu 4 --control-cpu 5 --deadline-ms 100
```

The native worker verifies its original numerical runtime before the timed interval. Each request carries the newly computed current state, the clipped previous raw controls from the preceding completed planner call and the number of elapsed 50 ms stages. Native solver time, total RPC time (including independent queue checking and serialization), and actual release-to-first-consumption time are logged separately. The 100 ms deadline covers the release to receipt of the complete response. The consumer installs accepted queues on wake-up and indexes them by age since their originating release. The fallback is the model hover motor vector. On a missed tick the software plant advances with the preceding motor vector over each missed interval, and the gap is recorded. Busy or skipped releases and rejected queues retain their dispositions.

The default `--initial registered` starts from the first original cold archive state. For the separate near-hover operability condition use `--initial near_hover`, which initializes all twelve coordinates at the hover goal plus 0.02 times that same archive state's deviation from the hover goal. The two conditions retain the same model, solver, clocks and 100 ms admission deadline. A successful run requires at least one subsequent real planner request to receive feedback from a previously consumed PACES queue.

`trace.json.gz` contains each release state, numerical result, queue, timestamp and control/feedback sample. `summary.json` gives sample counts and timing distributions on the observed board; `setup.json` and `close.json` contain the native solver attestation. The trace can be verified in a separate process using the experiment dependencies and pinned HOP checkout:

```bash
python -B -m experiments.hardware_closed_loop.quad_board_loop verify trace.json.gz --hop /path/to/pinned/hop
```

The verification recomputes the online states from every consumed motor vector, checks the complete queue hash and selected slot, and checks that the feedback used by a subsequent request precedes that request on the board's monotonic clock.

## Two delivery deadlines and two queue timings

Run the matrix on the Orange Pi using the same native runtime. Use a fresh output directory. Optional additional input traces must each have their original `setup.json` in the same directory. These files add earlier episodes to the offline Full comparison.

```bash
bash quad_board_matrix.sh /home/orangepi/paces-onboard/20261122/runtime \
    /home/orangepi/paces-onboard/quad-matrix-01
```

The driver records one episode per combination of initial condition (registered or near hover), delivery deadline (50 or 100 ms), and queue timing. The 200 ms planning period and 5 ms consumer tick apply throughout. The schedule is written before measurement. Each condition uses a fresh solver process. A software ground exit ends that episode and its trace is retained.

* `release_age` checks each observed state and installs an admissible response upon receipt. Queue age begins at the release tick, so planning latency can shorten or skip the first motor slot.
* `fixed_activation` is a separate delay-compensation experiment. At release, it predicts the state at the scheduled switch using the incumbent queue and the same software dynamics. PACES plans from that prediction. A valid queue arriving by the scheduled switch starts with slot zero at that control tick. A late response or a missed switch leaves the incumbent in use. The release-to-receipt and release-to-use measurements include prediction, planning, validation and handoff. The scheduled wait is part of the latter.

`timing-capture.json` separates actual first-tick use, 5 ms wall-clock use, four-second completion and endpoint capture. The motor output goes to an in-memory sink. `full-check/outputs.jsonl.gz` retains post-run Full results for the actual submitted inputs, including the projected inputs for fixed activation. The returned horizon, objective and complete motor sequence are compared with each saved PACES result. Unreturned requests, missing queues and disagreements remain visible. A single episode per condition does not estimate a repeat-run success rate.

## Forty-eight prospective pairs on the Orange Pi 5 Max

The [registration](data/orangepi_paired_48/registration.json) gives the 24 initial states, all 96 assignments in acquisition order, endpoint thresholds and paired interval formula. Each start is reused across the two deadlines. Each trial initializes the software plant, motor queue and request history. One resident native solver serves all 96 trials and resets and restores the supplied history on each request. Compare the two queue policies within each start and deadline. The eight pilot episodes belong to their original series.

From a directory containing the `quad_*.py` scripts and a copy of the registered JSON, run the commands below on the registered board. The native environment and pinned solver sources are the same ones used for the frozen replay.

```bash
runtime=/home/orangepi/paces-onboard/20261122/runtime
source "$runtime/activate.sh"
export PATH="$runtime/toolchain/cmake/data/bin:$PATH" PYTHONPATH="$runtime/repo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$runtime/native-reference/env/bin/python"
"$python" -B quad_paired_run.py --runtime "$runtime" --registration registration.json --out measure
"$python" -B quad_paired_report.py --registration registration.json --measure measure \
    --hop "$runtime/hop" --out board-report.json
"$python" -B quad_full_audit.py --runtime "$runtime" --out full-check measure/episodes/*/trace.json.gz
```

The last command writes every Full return and the registered checks before setting its exit status. The formal data contain unmatched returns and nonconverged solutions and give exit code 1 for the strict audit. To verify the transferred files independently, run `quad_paired_report.py` on the transferred measurement directory with the pinned HOP checkout, then run `python3 quad_full_transfer_check.py --registration registration.json --audit full-check --out mac-full.json measure/episodes/*/trace.json.gz`. The numerical checks distinguish complete-queue agreement, SQP convergence and solver availability. Release-to-reply latency covers the board's handoff and certification work. The first-tick rate counts an actual new-queue use.

The [formal results](data/orangepi_paired_48/summary.json) retain the four paired tables, confidence intervals, control-output counts, timing strata and evidence hashes. The acquisition directory on the board is `/home/orangepi/paces-onboard/quad-formal48-20261123`.
