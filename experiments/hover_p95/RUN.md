# Reproduce the measured-service P95 comparison

The [protocol](PROTOCOL.md) fixes the aircraft model, numerical conditions, timing boundary, paired starts, and reporting rules. The simulated aircraft executes the queue at 5-ms ticks. Each method plans every 200 ms. The two delivery deadlines are 50 and 100 ms.

## Score the archived measurements

From the checkout root, use Python with NumPy. The local report reads the verified episode and request tables and rejects mismatched registration, manifest or verifier hashes. The second command compares the two second-only policies at matching measured inputs and installation schedules.

```sh
p=experiments/hover_p95
out=$(mktemp -d)
python -Bm experiments.hover_p95.report --data "$p/data" --out "$out/results.json"
python -Bm experiments.hover_p95.paired_outputs --data "$p/data" --out "$out/paired-outputs.json"
cmp "$out/results.json" "$p/data/results.json"
cmp "$out/paired-outputs.json" "$p/data/paired-outputs.json"
```

## Repeat the closed-loop acquisition

Run Bash from the checkout root on `soar` using the [registered AMD deployment](../hover_install_tick/RUN.md). The commands below reproduce the campaign's cache preparation. Each measured arm and each offline reference has a private writable copy of the generated solvers. The optimized workers compile the two additional kernels during initialization. All controllers start each flight with freshly reset planning history. State prediction, policy dispatch, all attempted candidates and certificates, SQP, recovery and queue validation are charged. Workers execute serially with ordinary GC enabled.

```bash
set -e
install=/home/aa/paces-hover-7965wx-20261120.qjHkru/install
campaign="$install/campaigns/soar-hover-7965wx"
source "$install/native-avx/activate.sh"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$install/native-reference/env/bin/python"
out=$(mktemp -d)
prior=/home/aa/paces-free-first-ydirKVm3
mkdir -p "$out/generated" "$out/validation-cache"
for mode in paces second_30 fixed_refined; do
  cp -a --reflink=auto "$prior/generated/$mode" "$out/generated/$mode"
done
cp -a --reflink=auto "$prior/generated/second_30" "$out/generated/optimized"
for mode in full singleton fixed_refined; do
  cp -a --reflink=auto "$prior/validation-cache/$mode" "$out/validation-cache/$mode"
done
for mode in second_30 optimized; do
  cp -a --reflink=auto "$prior/generated/second_30" "$out/validation-cache/peer-$mode"
done
starts=experiments/hover_handoff_value/data/registration.json
p=experiments/hover_p95
common=(--campaign "$campaign" --starts "$starts" --hop "$install/hop")
taskset -c 23 "$py" -Bu -m experiments.hover_p95.acquire measure --smoke \
  "${common[@]}" --protocol "$p/PROTOCOL.md" --generated "$out/generated" --out "$out/smoke"
taskset -c 5 "$py" -Bu -m experiments.hover_p95.verify \
  "${common[@]}" --data "$out/smoke" --generated "$out/validation-cache" --out "$out/smoke-audit"
taskset -c 23 "$py" -Bu -m experiments.hover_p95.acquire measure \
  "${common[@]}" --protocol "$p/PROTOCOL.md" --generated "$out/generated" --out "$out/flights"
taskset -c 5 "$py" -Bu -m experiments.hover_p95.verify \
  "${common[@]}" --data "$out/flights" --generated "$out/validation-cache" --out "$out/audit"
for name in manifest registration setup close; do
  cp "$out/flights/$name.json" "$out/audit/flight-$name.json"
done
"$py" -Bm experiments.hover_p95.report --data "$out/audit" --out "$out/results.json"
"$py" -Bm experiments.hover_p95.paired_outputs --data "$out/audit" --out "$out/paired-outputs.json"
```

The smoke test uses one separate development case, four flights and 80 requests. The formal run has 768 flights. The offline verifier replays the simulated plant at every tick and solves every submitted request independently. For each flight measured with a second-only policy, an additional worker runs the other version on the same predicted states in chronological order. It reconstructs the previous controls from its own returns and compares the input, horizon domain, objective and complete control sequence.

## Recorded native run on `soar`

The archive root is `/home/aa/paces-p95-hVU7EPu7`. Its `flights/` contains 96 compressed shards (322,465,043 bytes), the ordered registration, runtime setup, closing solver options and shard manifest. The independent checks and verified episode/request tables are in `audit/`. The final development check is in `smoke-final-audit/`. The formal flight window on November 21, 2026 was 03:17:09.285693–03:19:44.509820 UTC. The Unix nanosecond endpoints appear in the [flight manifest](data/flight-manifest.json).

The [runtime setup](data/flight-setup.json) has SHA-256 `a70894da952d97bbaa95ed083456c3d0b6f8472e6217fe099ec742e137149e4f`. Its optimized arm records the compiler (Ubuntu GCC 11.4.0), flags, source digests and loaded library digests under `numerical_certificate` and `hover_p95_proposal`. Both builds used AVX2, disabled fast math and disabled floating-point contraction. The interval build also enabled rounding-mode-sensitive arithmetic. The native files below have identical bytes in the timed and independent counterpart caches.

| File under `generated/optimized/` and `validation-cache/peer-optimized/` | SHA-256 |
| --- | --- |
| `hover_p95_interval/four_615c1f8d1a053d048c4a19f3.so` | `b7772b8ad724bac959dadf9eb18100c4018511a2ca9bf4aae85135f8a1a7e2a3` |
| `hover_p95_proposal/ff267b17b49b33cbc95e/proposal.c` | `60e6f3847b472bfd78dff14f385c6be3fb27ebfe13808a0b2378cee4a04471fc` |
| `hover_p95_proposal/ff267b17b49b33cbc95e/proposal.so` | `eff4b92497677683b8decaaca89fb8d6f094c5687c5b60b86d795f20e88c907b` |

## Rebuild the historical diagnosis

The old-run diagnosis is independently reproducible on the workstation. It checks the previous campaign's shards against their manifest, locates the requests bracketing each measured P95 and reconciles their nonoverlapping component times to wall time. Its original cases and repeats are identifiable in the output.

```sh
python -Bm experiments.hover_p95.profile_cost \
  --data /home/aa/paces-free-first-ydirKVm3/flights \
  --verification experiments/hover_free_first/data/verification.json --out "$out/profile.json"
cmp "$out/profile.json" experiments/hover_p95/data/profile.json
```

Data hashes fix one acquisition. Repeating the experiment measures service times again and can change the tick at which the simulated aircraft receives a plan.
