# Cross-host frozen-input replay

The original Xeon Gold 6430 release contains 144 retained planner observations from 24 starts under nominal and gust conditions at cycles 0, 7 and 19. Each controller request receives the 12-state vector, the complete preceding motor sequence (or null on the first call) and the elapsed stage count. The 8358 immediate simulation has the same registered cases. Its numerical observations must be compared before the two CPU experiments can be described as using identical planner inputs.

The historical registration and inputs have pinned SHA-256 digests in `frozen_inputs.py`. Transfer `registration.json` and `inputs.json` together from `experiments/gc_lifetime_confirmation/rental/audit/`. The tool checks both archives, every source-plan and controller-input checksum, the case/condition/cycle registry, the numerical configuration and source closure. Clock readings and metadata are intentionally present in the archive identity and excluded from controller-input identity.

From the repository root, use the ordinary target runtime, single-CPU affinity, and environment of the complete target audit. Set `REF` to the directory containing the archived 6430 input and registration, `NEW` to the new six-pass audit, `OUT` to a fresh output directory, `HOP` to the tutorial checkout and `RUNTIMES` to the campaign's runtime JSON. `GENERATED` is a distinct code-generation directory.

```sh
python -m experiments.rental_hover_repeat.frozen_inputs compare \
  --reference "$REF" --current "$NEW" --out "$OUT-comparison.json"
python -m experiments.rental_hover_repeat.frozen_inputs replay \
  --reference "$REF" --current "$NEW" --out "$OUT" \
  --runtimes "$RUNTIMES" --hop "$HOP" --generated "$GENERATED"
python -m experiments.rental_hover_repeat.frozen_inputs verify \
  --reference "$REF" --current "$NEW" --out "$OUT"
```

The replay requires the current complete verified six-pass audit. If all 144 payloads match, it binds that audit's checksums and compares its PACES physical source plans with the corresponding archived 6430 plans. If any payload differs, it passes all 144 historical payloads through Full and both strict PACES workers over all six arm orders. The original complete controller timer includes search, certification, refinement and queue validation. The verifier reconstructs the registered scheduler, reads every raw return, and checks full horizons, objectives, complete raw and recovered motor commands, traces, seeds and independent queue validation. Outcomes are grouped as within-target comparisons and comparison with the historical CPU's outputs. Offline timing is distinct from closed-loop control delivery. GC, constraints, solver limits and tolerances follow the target campaign.

The generated registration binds the comparator, target and historical archives, target audit and ordering. The summary binds per-pass compressed raw output hashes, setup and closure metadata. The final completion record binds the comparison and summary and is checked on re-verification.
