# Development evidence

All timings here are local engineering probes, not soar measurements or
exclusive-host timing evidence. Only the six pre-existing selected-margin
step/turn/stop inputs were used. No retained task test starts were inspected.

* `prototype.py` preserves the original development script byte-for-byte.
  It was executed at `build/scout-actuation/fast_feedback.py`; restore that
  path to rerun its CLI. `paired.json` is its identical-physical-input
  comparison of the frozen baseline, plain warm Jacobian and secant variant.
* `closed_loop.json` retains the baseline/secant independent physical runs,
  six inputs and two reversed method orders. `summary.json` derives their
  exact repeat hashes, physical violations and mean/tail/worst work.
  Filename keys inside its source hashes refer to the original build paths.
* `stagnation_case.json` compares the old fresh-J inverse, preserved secant
  prototype and new stagnation-stop module on exactly the same development
  state and cache. The new result has the same complete command, desired and
  predicted wheel vectors as the secant prototype, but uses 23 instead of
  77 shadow steps. It remains explicitly unconverged and physically feasible.
* `stagnation_census.json` compares the new module against the preserved
  prototype on all six inputs twice. Every four-command/wheel-speed trace
  hash and complete final state matches exactly. All 30,000 new-module
  samples respect the unchanged actual limits. The same single saturated
  inverse per repeat remains unconverged. Mean shadow work is 4.1329,
  P95 is 6, and the observed maximum is 40; the structural maximum is 109.

Reproduce the final admission from the repository root:

```bash
build/multistep/venv/bin/python -B -m experiments.scout_execution_reuse.development \
  --out build/scout-actuation/stagnation_census_reproduction.json --repeat 2
build/multistep/venv/bin/python -B -m unittest discover -s tests \
  -p test_scout_execution_reuse.py -v
```

The output path must be new. Preserve all old results. Same-history replay
requires both cached derivative and previous wheel observation; comparing
controllers only from the same physical state is insufficient once caching
crosses ticks. These results neither assert a hard 2 ms deadline nor justify
discarding violations in the preceding registered campaign.
