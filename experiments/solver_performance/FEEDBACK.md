# Measured feedback for the two prefix implementations

This supplemental comparison fixes the 50 ms budget and 160-stage cap used in the earlier docking experiments. Each implementation drives a separate disturbed vehicle for 4.8 s on each of the same 12 seeds (100–111). Requests are planned from the current observation. The existing measurement and plant code advances the vehicle until the measured completion instant, discards late requests and applies the original terminal tolerances.

Run two consecutive single-thread batches. Alternate solver order per seed and reverse the initial order for batch two. Both implementations load their dependencies before request timing and cold-start each optimization. Keep all 48 episodes and all 1,152 release slots. Per batch and method report request P95, late and busy counts, successful dockings and mean executed cost. Pair costs by seed within batch. Independent replay reconstructs every state and queue event using the archived timings. This study measures feedback with two implementations of the same prefix rule. The frozen-query benchmark in PROTOCOL.md times both solvers on identical inputs.

Run from the repository root after checking out the pinned HOP tutorial. The destination for new acquisitions must be fresh.

```sh
python experiments/solver_performance/feedback.py --run --hop "$HOP" --data rerun/fast-feedback
python experiments/solver_performance/feedback.py --data experiments/solver_performance/feedback_data --out build/audit/fast-feedback
```
