"""Read-only CPU reservation evidence; idle and operator claims are not isolation.

Reads topology, thread comm/allowed CPUs, /proc/stat and the inspector's current
cpuset. Never reads command lines or environments, changes affinity/cgroups,
signals processes, or labels a machine exclusive. Unknown reads stay unknown.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import time

DEFAULT_CPU = 23
DEFAULT_SMT = 47
DEFAULT_L3 = "18-23,42-47"
STAT_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "guest", "guest_nice")


def cpu_list(text):
    """Parse Linux list syntax without silently accepting malformed evidence."""
    if not isinstance(text, str):
        raise ValueError("CPU list must be text")
    text = text.strip()
    if not text:
        return []
    result = set()
    for item in text.split(","):
        if not re.fullmatch(r"\d+(?:-\d+)?", item):
            raise ValueError("Malformed CPU list")
        pair = [int(v) for v in item.split("-")]
        first, last = pair[0], pair[-1]
        if first > last or last > 65535:
            raise ValueError("Invalid or unsupported CPU range")
        result.update(range(first, last+1))
    return sorted(result)


def read_text(path, limit=1048576):
    """Keep a failed read distinct from a known empty file/list."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            value = stream.read(limit+1)
        if len(value) > limit:
            raise ValueError("Evidence exceeds read-size limit")
        return {"path": str(path), "known": True, "value": value.strip(), "error": None}
    except (OSError, ValueError) as exc:
        return {"path": str(path), "known": False, "value": None,
                "error": type(exc).__name__+": "+str(exc)}


def list_evidence(path):
    result = read_text(path, 65536)
    result["cpus"] = None
    if result["known"]:
        try:
            result["cpus"] = cpu_list(result["value"])
        except ValueError as exc:
            result.update(known=False, error=str(exc))
    return result


def directory_entries(path, pattern):
    try:
        return sorted((p for p in Path(path).iterdir() if re.fullmatch(pattern, p.name)),
                      key=lambda p: int(re.search(r"\d+", p.name).group())), None
    except OSError as exc:
        return [], type(exc).__name__+": "+str(exc)


def topology(sys_root, planned):
    base = Path(sys_root)/"devices/system/cpu"
    online = list_evidence(base/"online")
    directories, error = directory_entries(base, r"cpu\d+")
    discovered = {int(p.name[3:]): p for p in directories}
    ids = sorted(set(discovered) | set(online["cpus"] or []) | set(planned))
    cpus = {}
    for index in ids:
        directory = base/f"cpu{index}"
        fields = {name: read_text(directory/"topology"/name, 65536)
                  for name in ("physical_package_id", "die_id", "core_id")}
        fields["thread_siblings"] = list_evidence(directory/"topology/thread_siblings_list")
        caches, cache_error = directory_entries(directory/"cache", r"index\d+")
        l3 = []
        for cache in caches:
            level = read_text(cache/"level", 64)
            if level["known"] and level["value"] == "3":
                l3.append({"index": cache.name, "type": read_text(cache/"type", 64),
                           "shared_cpus": list_evidence(cache/"shared_cpu_list")})
            elif not level["known"] or not re.fullmatch(r"\d+",level["value"]):
                # A failed level read might hide an L3 cache; retain it.
                l3.append({"index": cache.name, "level": level, "unknown_cache_level": True})
        cpus[str(index)] = fields | {"l3_caches": l3, "cache_enumeration_error": cache_error}
    return {"online": online, "enumeration_error": error, "cpus": cpus,
            "kernel_isolated": list_evidence(base/"isolated"),
            "kernel_nohz_full": list_evidence(base/"nohz_full")}


def allowed_from_status(status):
    if not status["known"]:
        return {"known": False, "cpus": None, "value": None, "error": status["error"]}
    matches = [line.split(":", 1)[1].strip() for line in status["value"].splitlines()
               if line.startswith("Cpus_allowed_list:")]
    if len(matches) != 1:
        return {"known": False, "cpus": None, "value": None,
                "error": "Missing or duplicate Cpus_allowed_list"}
    try:
        return {"known": True, "cpus": cpu_list(matches[0]), "value": matches[0], "error": None}
    except ValueError as exc:
        return {"known": False, "cpus": None, "value": matches[0], "error": str(exc)}


def uid_from_status(status):
    if not status['known']:
        return dict(known=False,effective_uid=None,error=status['error'])
    rows=[line.split(':',1)[1].split() for line in status['value'].splitlines() if line.startswith('Uid:')]
    try:
        if len(rows)!=1 or len(rows[0])!=4:raise ValueError('Missing or malformed Uid field')
        return dict(known=True,effective_uid=int(rows[0][1]),error=None)
    except ValueError as exc:
        return dict(known=False,effective_uid=None,error=str(exc))


def thread_inventory(proc_root, target, sibling, l3, inspector_pid):
    started = time.monotonic_ns()
    processes, proc_error = directory_entries(proc_root, r"\d+")
    records, enumeration_errors = [], []
    for process in processes:
        tasks, error = directory_entries(process/"task", r"\d+")
        if error:
            enumeration_errors.append({"pid": int(process.name), "error": error})
        for task in tasks:
            comm = read_text(task/"comm", 4096)
            status = read_text(task/"status", 65536)
            allowed = allowed_from_status(status)
            cpus = None if allowed["cpus"] is None else set(allowed["cpus"])
            records.append({"pid": int(process.name), "tid": int(task.name),
                "inspector_process": int(process.name) == inspector_pid,
                "comm": comm, "allowed": allowed, "uid": uid_from_status(status),
                "allowed_on_target": None if cpus is None else target in cpus,
                "allowed_on_smt": None if cpus is None else sibling in cpus,
                "allowed_in_l3": None if cpus is None else bool(cpus & set(l3))})
    return {"started_monotonic_ns": started, "ended_monotonic_ns": time.monotonic_ns(),
            "processes_observed": len(processes), "threads_observed": len(records),
            "proc_enumeration_error": proc_error, "task_enumeration_errors": enumeration_errors,
            "threads": records,
            "scope": "Per-thread allowed sets, not observed execution or an atomic process census; exited/unreadable tasks remain unknown"}


def stat_snapshot(proc_root):
    source = read_text(Path(proc_root)/"stat", 16777216)
    rows, errors = {}, []
    if source["known"]:
        for line in source["value"].splitlines():
            parts = line.split()
            if not parts or not re.fullmatch(r"cpu\d+", parts[0]):
                continue
            try:
                values = [int(value) for value in parts[1:]]
                if len(values) < 4 or any(value < 0 for value in values):
                    raise ValueError("Invalid CPU tick counters")
                name = parts[0][3:]
                if name in rows:
                    raise ValueError("Duplicate CPU counter row")
                rows[name] = dict(zip(STAT_FIELDS, values))
            except ValueError as exc:
                errors.append({"cpu": parts[0], "error": str(exc)})
    # Do not copy unrelated /proc/stat fields into the public manifest.
    return {"path": source["path"], "known": source["known"], "error": source["error"],
            "monotonic_ns": time.monotonic_ns(), "cpus": rows, "parse_errors": errors}


def stat_difference(before, after):
    result = {}
    invalid = {r["cpu"][3:] for sample in (before,after) for r in sample["parse_errors"]}
    ids = sorted(set(before["cpus"]) | set(after["cpus"]) | invalid, key=int)
    for cpu in ids:
        a, b = before["cpus"].get(cpu), after["cpus"].get(cpu)
        error = None
        if cpu in invalid:
            error = "Malformed or duplicate CPU counter row"
        elif a is None or b is None or set(a) != set(b):
            error = "CPU counters unavailable or field census changed"
        delta = None if error else {name: b[name]-a[name] for name in a}
        if delta is not None and any(value < 0 for value in delta.values()):
            error = "Counter decreased; hotplug/wrap/iowait semantics unresolved"
        if error:
            result[cpu] = {"known": False, "error": error, "delta_ticks": delta,
                           "total_ticks": None, "busy_fraction": None}
            continue
        # guest/guest_nice are already included in user/nice; never double count.
        total = sum(delta.get(name, 0) for name in STAT_FIELDS[:8])
        idle = delta.get("idle", 0)+delta.get("iowait", 0)
        result[cpu] = {"known": True, "error": None, "delta_ticks": delta,
                       "total_ticks": total, "idle_including_iowait_ticks": idle,
                       "busy_fraction": (total-idle)/total if total else None}
    return result


def _unescape_mount(value):
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), value)


def current_cpuset(proc_root, sys_root):
    membership = read_text(Path(proc_root)/"self/cgroup", 65536)
    mounts = read_text(Path(proc_root)/"self/mountinfo")
    groups, mount_rows, errors = [], [], []
    if membership["known"]:
        for line in membership["value"].splitlines():
            fields = line.split(":", 2)
            if len(fields) != 3:
                errors.append("Malformed cgroup membership row"); continue
            _, controllers, path = fields
            if controllers == "" or "cpuset" in controllers.split(","):
                groups.append({"version": 2 if controllers == "" else 1, "path": path})
    if mounts["known"]:
        for line in mounts["value"].splitlines():
            fields = line.split()
            try:
                cut = fields.index("-")
                kind = fields[cut+1]
                if kind == "cgroup2" or (kind == "cgroup" and "cpuset" in fields[cut+3].split(",")):
                    mount_rows.append({"version": 2 if kind == "cgroup2" else 1,
                        "root": _unescape_mount(fields[3]), "mountpoint": _unescape_mount(fields[4])})
            except (ValueError, IndexError):
                errors.append("Malformed mountinfo row")
    entries = []
    for group in groups:
        matching = [m for m in mount_rows if m["version"] == group["version"]]
        if not matching:
            errors.append("No visible cpuset mount for membership "+group["path"])
        for mount in matching:
            try:
                group_path, root = PurePosixPath(group["path"]), PurePosixPath(mount["root"])
                if not group_path.is_absolute() or not root.is_absolute() or ".." in group_path.parts or ".." in root.parts:
                    raise ValueError("Invalid cgroup hierarchy path")
                relative = group_path.relative_to(root)
            except ValueError as exc:
                errors.append("Membership outside visible mount root: "+str(exc)); continue
            mountpoint = Path(mount["mountpoint"])
            # Injectable sys root supports read-only fixture tests.
            if mountpoint.is_relative_to("/sys"):
                mountpoint = Path(sys_root)/mountpoint.relative_to("/sys")
            directory = mountpoint/str(relative)
            names = (("cpuset.cpus", "cpuset.cpus.effective", "cpuset.cpus.partition",
                      "cpuset.cpus.exclusive", "cpuset.cpus.exclusive.effective") if group["version"] == 2 else
                     ("cpuset.cpus", "cpuset.effective_cpus", "cpuset.cpu_exclusive", "cpuset.sched_load_balance"))
            files = {name: (list_evidence(directory/name) if name in
                ("cpuset.cpus", "cpuset.cpus.effective", "cpuset.cpus.exclusive", "cpuset.cpus.exclusive.effective", "cpuset.effective_cpus")
                else read_text(directory/name, 65536)) for name in names}
            entries.append(group | {"mount_root": mount["root"], "mountpoint": mount["mountpoint"],
                                     "resolved_directory": str(directory), "files": files})
    return {"membership_source": membership, "mountinfo_read_known": mounts["known"],
            "mountinfo_read_error": mounts["error"], "entries": entries, "errors": errors,
            "scope": "Inspector process current cpuset only; namespace-visible policy is not a proof of host isolation"}


def collect(*, target=DEFAULT_CPU, sibling=DEFAULT_SMT, l3=DEFAULT_L3,
            user_confirmed=False, reservation_note="", sample_seconds=.25,
            proc_root=Path("/proc"), sys_root=Path("/sys"), inspector_pid=None,
            sleeper=time.sleep, affinity_reader=None):
    if type(target) is not int or type(sibling) is not int or min(target,sibling) < 0 or target == sibling:
        raise ValueError("Declare distinct nonnegative target and SMT CPU IDs")
    planned_l3 = cpu_list(l3)
    if target not in planned_l3 or sibling not in planned_l3:
        raise ValueError("Planned L3 domain must contain target and SMT sibling")
    if not 0 < sample_seconds <= 2:
        raise ValueError("Use a short positive sample of at most two seconds")
    inspector_pid = os.getpid() if inspector_pid is None else inspector_pid
    started = datetime.now(timezone.utc).isoformat()
    topo = topology(sys_root, planned_l3)
    threads = thread_inventory(proc_root,target,sibling,planned_l3,inspector_pid)
    allowed = allowed_from_status(read_text(Path(proc_root)/"self/status",65536))
    affinity = {"known": False, "cpus": None, "error": "sched_getaffinity unavailable/not requested"}
    if affinity_reader is not None:
        try:
            affinity = {"known": True, "cpus": sorted(affinity_reader(0)), "error": None}
        except OSError as exc:
            affinity["error"] = type(exc).__name__+": "+str(exc)
    cpuset = current_cpuset(proc_root,sys_root)
    before = stat_snapshot(proc_root)
    sleeper(sample_seconds)
    after = stat_snapshot(proc_root)
    target_topology = topo["cpus"][str(target)]
    siblings = target_topology["thread_siblings"]["cpus"]
    caches = target_topology["l3_caches"]
    l3_sets = [c["shared_cpus"]["cpus"] for c in caches if "shared_cpus" in c and c["shared_cpus"]["known"]]
    l3_unknown = target_topology["cache_enumeration_error"] is not None or not caches or any(
        c.get("unknown_cache_level") or not c.get("shared_cpus",{}).get("known",False) for c in caches)
    unknown_threads = sum(not t["allowed"]["known"] for t in threads["threads"])
    outside = [t for t in threads["threads"] if not t["inspector_process"]]
    summary = {"smt_topology_matches_plan": None if siblings is None else siblings == sorted((target,sibling)),
        "l3_topology_matches_plan": None if l3_unknown else all(cpus == planned_l3 for cpus in l3_sets),
        "known_other_process_threads_allowed_on_target": sum(t["allowed_on_target"] is True for t in outside),
        "known_other_process_threads_allowed_on_smt": sum(t["allowed_on_smt"] is True for t in outside),
        "known_other_process_threads_allowed_in_l3": sum(t["allowed_in_l3"] is True for t in outside),
        "unknown_thread_allowed_sets": unknown_threads,
        "thread_census_incomplete": bool(threads["proc_enumeration_error"] or threads["task_enumeration_errors"] or unknown_threads),
        "exclusive_verified": False,
        "classification": "read_only_snapshot_not_exclusivity_verification"}
    return {"schema":1,"started_utc":started,"completed_utc":datetime.now(timezone.utc).isoformat(),
        "host":{"name":platform.node(),"system":platform.system(),"release":platform.release(),"machine":platform.machine()},
        "helper_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "planned":{"target_cpu":target,"smt_sibling":sibling,"l3_domain":planned_l3},
        "operator_statement":{"reservation_confirmed":bool(user_confirmed),"note":reservation_note,
            "basis":"Explicit CLI/caller declaration only; not inferred from affinity, idle time or cpuset flags"},
        "inspector":{"pid":inspector_pid,"status_allowed":allowed,"sched_affinity":affinity},
        "topology":topo,"threads":threads,"current_cpuset":cpuset,
        "activity":{"requested_sample_seconds":sample_seconds,
            "actual_interval_seconds":(after["monotonic_ns"]-before["monotonic_ns"])/1e9,
            "before":before,"after":after,"delta":stat_difference(before,after),
            "scope":"Short cumulative-tick sample only; iowait is included with idle, guest counters are not double-counted"},
        "assessment":summary,
        "limitations":["One idle sample never establishes reservation or exclusivity.",
            "Allowed CPUs show eligibility, not which thread actually executed.",
            "Proc/cgroup views can be namespace-limited and are not atomic; unreadable or vanished entries remain unknown.",
            "A visible isolated cpuset or user confirmation is evidence to inspect, not proof that IRQs, kernel work and other host tasks cannot interfere.",
            "No command line or environment was read; no affinity, cgroup, task or system setting was changed."]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu',type=int,default=DEFAULT_CPU)
    parser.add_argument('--smt',type=int,default=DEFAULT_SMT)
    parser.add_argument('--l3',default=DEFAULT_L3)
    parser.add_argument('--sample-ms',type=float,default=250.)
    parser.add_argument('--user-confirmed-reservation',action='store_true')
    parser.add_argument('--reservation-note',default='')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    value=collect(target=args.cpu,sibling=args.smt,l3=args.l3,
        user_confirmed=args.user_confirmed_reservation,reservation_note=args.reservation_note,
        sample_seconds=args.sample_ms/1000,affinity_reader=getattr(os,'sched_getaffinity',None))
    encoded=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if args.out is None:
        print(encoded,end='')
    else:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        with args.out.open('x',encoding='utf-8') as stream:stream.write(encoded)


if __name__=='__main__':main()
