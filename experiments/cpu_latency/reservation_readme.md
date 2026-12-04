# Reservation evidence and reversible user-affinity placement

`reservation.py` is entirely read-only. It records topology, CPU/SMT/L3 plans,
thread comm/effective UID/allowed CPU lists, the inspector's current cpuset and
a short `/proc/stat` interval. It reads no command lines or environments.
Unreadable and vanished entries remain unknown. An idle interval, visible
cpuset flags or a user's reservation confirmation never sets
`exclusive_verified` to true.

```sh
python -m experiments.cpu_latency.reservation \
  --cpu 23 --smt 47 --l3 18-23,42-47 --sample-ms 250 \
  --out build/cpu_latency/reservation_before.json
```

Add `--user-confirmed-reservation --reservation-note '...'` only to record an
actual operator statement; that field is separate from measured evidence.
Output files cannot overwrite earlier manifests. Repeat with a new filename
after any administrator isolation or user-affinity change.

## User-affinity helper

`user_reservation.py` is separate because apply/restore change thread affinity.
It never stops, suspends or kills a task. Root/system-user execution is refused.
Only threads matching the current non-root effective UID are eligible; the
inspector, its ancestors and every ancestor session are excluded. Other UIDs
remain unconstrained and appear in the read-only inventory.

The planned reserved domain is CPUs **18–23 and 42–47**. Each eligible thread
is restricted to its **original mask intersected with 0–17 and 24–41**.
An empty intersection remains unresolved: the helper never widens a mask to
make progress. At most three snapshots handle appearing threads. Current
identity/mask checks occur again immediately before changing an affinity.

Use one persistent **outer shell/session** for apply → profiling/experiment →
verification → restore. Verification deliberately retains the original
journal's ancestor-session exclusions. A new SSH session is not silently
exempted and can fail verification, even if it is another experiment process.
Cross-session execution needs a separately reviewed experiment scope.

Read-only preview (no affinity change):

```sh
python -m experiments.cpu_latency.user_reservation plan \
  --out build/cpu_latency/user_reservation_plan.json
python -m experiments.cpu_latency.user_reservation apply --dry-run \
  --journal build/cpu_latency/user_reservation_dry_run.jsonl
```

Authorized mutation, performed serially by the experiment coordinator:

```sh
python -m experiments.cpu_latency.user_reservation apply \
  --journal build/cpu_latency/user_reservation_apply.jsonl
python -m experiments.cpu_latency.user_reservation verify \
  --journal build/cpu_latency/user_reservation_apply.jsonl
# Run the already authorized experiment in this same outer session.
python -m experiments.cpu_latency.user_reservation restore \
  --journal build/cpu_latency/user_reservation_apply.jsonl \
  --report build/cpu_latency/user_reservation_restore.jsonl
```

The coordinator must arrange restoration in its outer `finally`/exit path.
The commands print complete manifests; redirect them to retained logs for
large process inventories. `apply`, `verify` and non-dry `restore` return a
nonzero status when their declared result is incomplete. A partial apply
still needs restoration using its existing journal.

## Journal and restoration guarantees

The append-only JSONL journal is created exclusively and refuses overwrite.
It contains a hash chain, owner/host, excluded sessions, the initial thread
census and each PID/TID, effective UID, process/thread start time, comm,
original mask and requested intersection. The file is flushed and fsynced
**before every change**; the directory entry is also fsynced. An observed
post-syscall mask is recorded as `applied_mask`.

Restoration checks the original UID, both process/thread start times and
`current_mask == applied_mask`. A reused ID or later administrator/task mask
is marked as a conflict and left unchanged. Every restore has its own durable
report. Gone tasks, failed syscalls, conflicts and unknown pending intents
are explicit. A crash between a syscall and its result journal entry leaves
an uncertain intent, which is not automatically restored or falsely marked
successful. Such an exceptional record needs independent review.

New threads may inherit a housekeeping mask without having an original mask
in the journal. They are listed during restoration but **never widened by
guessing**. The helper claims restoration only for recorded original threads,
not the complete future workload. The identity checks are adjacent to the
syscall, not an atomic kernel compare-and-set; concurrent task changes remain
a recorded limitation.

The experiment's correct scope label is **user-affinity-reserved shared host**.
This is neither cpuset partition isolation nor exclusivity: kernel work,
IRQs, other UIDs and excluded sessions can still contend. The plain inventory
before/after, full journal and verifier output should all be retained.

Public APIs are `reservation.collect(...)`, `user_reservation.plan(...)`,
`apply(journal_path, ...)`, `read_journal(path)`, `verify_applied(path, ...)`
and `restore(journal_path, report_path, ...)`. Both modules support fake-/proc
and injected affinity functions for tests; the tests never change real task
affinity.

```sh
python -m unittest tests.test_cpu_latency_reservation \
  tests.test_cpu_latency_user_reservation -v
```
