# Orange Pi 5 Max connection preflight — 22 November 2026

The user connected the 16 GB board by Ethernet and supplied an existing authenticated SSH wrapper. A read-only command returned `orangepi5max`. The checks below made no installation, upload, benchmark, power-mode change or shutdown.

| Observed item | Value |
| --- | --- |
| Board / ISA | Orange Pi 5 Max, RK3588 / aarch64 |
| OS | Ubuntu 20.04.6, OrangePi Focal |
| Kernel | 5.10.160 |
| System Python | 3.8.10 |
| Visible RAM | 15.60 GiB; approximately 14.69 GiB available at the check |
| Allowed CPUs | 0–7 |
| CPU topology / advertised frequency limits | Small cores 0–3, up to 1.8 GHz; large cores 4–7, up to 2.4 GHz |
| Current governor | `ondemand` on all inspected cores; not a registered benchmark setting |
| Snapshot load averages | 0.05 / 0.30 / 0.17 |
| Available filesystem capacity | Approximately 22.84 GiB under `/home` |
| Build tools | GCC/cc, CMake, Make, Git and taskset available |
| Numerical environment | System NumPy 1.20.3; no inspected SciPy, Clarabel, CasADi, OSQP or threadpoolctl installation |
| Network / clock | Direct Ethernet has no Internet default route; reported board date was 2025-10-21 and is stale |

These are configuration observations, not latency or throughput results. Frequency limits are not measured sustained frequencies. No thermal, deadline, equivalence or performance result is claimed.

## Deployment gap

The registered `runtime.py` already supports ARM64 ELF validation (`EM_AARCH64`), HPIPM `GENERIC`, and disabled OpenMP. The registered numerical stack requires an isolated Python 3.12 environment with its locked NumPy 2.4.4, SciPy 1.17.1, CasADi 3.7.2 and Clarabel 0.11.1 dependencies, plus the pinned acados/HPIPM source build. Do not silently substitute the system Python 3.8/NumPy 1.20 environment when comparing GC and numerical behavior.

Next prepare ARM64 offline dependencies on the Mac, install into a project-owned environment without replacing system Python, and build the native modules for this board. Register allowed affinity, BLAS threads, power/frequency/thermal observations and the timing boundary before replay. Correct or explicitly record the stale wall clock; request duration uses the monotonic clock, not wall-clock timestamps. Preserve source/input hashes and every recorded slow request.

No board replay has been run. The 144 registered inputs (48 first, 96 later; 120 unique hashes) and all result fields in the board template remain unchanged and Pending.
