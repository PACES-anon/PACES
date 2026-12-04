# Hover repeat on a rented Xeon Platinum 8358

This repeat runs the four controllers from the worker-lifetime confirmation on a second x86 processor. The comparison unit for latency is one timed request. A replan uses the state reached with the previously installed motor queue, so identities are checked on a separate restored-input population.

## Execution

The deployment started from commit `500f8f66b74529bc735ad13668f68fa2aaaba472`. The 721 registered numerical sources and the original 24 starts, two disturbances and four method configurations were checked before measurement. The offline build used CPython 3.12.12 and the registered AVX solver setup. Seven deployment tests passed. Normal Python garbage collection is active. The first pass through each episode is a cold planner request with the controller already loaded.

The four arms are Full, strict PACES, strict PACES with worker-reference cleanup, and fixed SQP at horizon 30. Both PACES arms use the same numerical controller. The registration has 192 immediate-delivery control flights and 768 measured-delay flights. Real request wall time, including certification, search, SQP and queue validation, determines when the 5-ms motor clock installs a new plan. The two planning budgets are 50 and 100 ms and each is run in both timing orders on the same CPU. The first-tick metric counts installation of a valid planned queue. The starting equilibrium-thrust command remains part of the simulated plant protocol.

## Platform and interpretation

The OS identifies the host CPU as Intel Xeon Platinum 8358. Inside the rented Linux container the cgroup CPU quota is 1,400,000 microseconds per 100,000 microseconds, the visible CPU set is 0–127, and the experiment pins one thread to logical CPU 23. Its same-core sibling is CPU 87. Numerical libraries use one thread. The cgroup memory limit is 120 GiB. The provider told the user that allocated resources are not overbooked and that renting all eight cards on this host would exclude other tenants. This rental is for one card. Dedicated physical cores, exclusive access to the sibling and a single-tenant host were not verified. The container-quiet snapshot, CPU-clock readings and cgroup throttling counters describe the observed run.

First, later and pooled P50/P95 retain all attempted requests in each group. Effective delivery retains every scheduled release. Success and the full-flight cost comparison follow the original protocol. The paired start bootstrap keeps both disturbances and every request of a sampled start together. It quantifies uncertainty from resampling the retained starts conditional on one recorded campaign. Report the original Xeon Gold 6430 separately. Absolute timing differences between processor models cannot isolate an algorithm change.

The same-input audit restores the state, full previous motor history and elapsed stages before each method call. Across six passes, compare Full with each PACES arm on horizon, objective, full raw and recovered motor sequences and validation results. Compare the newly extracted inputs to the original 6430 fixtures by value. If any differ, replay the archived 144 fixtures in a separate serial audit before making an across-machine same-input claim. Fixed SQP has a different horizon policy and is evaluated on its own closed-loop outcomes.

After the main retest, repeat the smaller registered cold-ordering intervention on four retained starts (one per horizontal quadrant) under both disturbances. Switch only the pre-first-candidate free-proposal dispatch while retaining strict bound checks and cold face eligibility. Keep these timings separate from the main 24-start cohort.
