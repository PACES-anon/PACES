"""Enrich the Go2 request table with elapsed time since the preceding real consumer tick."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from tempfile import NamedTemporaryFile, SpooledTemporaryFile

import numpy as np

PERIOD_NS = 5_000_000
ADDED = ("ideal_tick_phase_ns", "previous_actual_control_tick_ns",
         "previous_actual_control_model_ns", "elapsed_since_previous_actual_control_tick_ns")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="",encoding="utf-8") as stream:
        reader=csv.DictReader(stream)
        names=reader.fieldnames
        require(names is not None and len(names)==len(set(names)), f"Invalid CSV header in {path}")
        rows=list(reader)
        require(all(None not in r and None not in r.values() for r in rows),f"Malformed CSV row in {path}")
    return names,rows


def ns_or_none(cell):
    return int(cell) if cell not in ("",None) else None


def enrich_trial(stream, run, requests):
    run_id=run["run_id"]
    with np.load(stream,allow_pickle=False) as a:
        clock, model, source = a["control_wall_ns"], a["control_model_ns"], a["control_source_index"]
    require(clock.ndim==model.ndim==1 and len(clock)==len(model) and
            source.shape==(len(clock),2) and all(array.dtype.kind in "iu" for array in (clock,model,source)),
            f"Invalid consumer clock/command-source arrays in {run_id}")
    wall=[int(t) for t in clock]
    require(all(a<=b for a,b in zip(wall,wall[1:])) and
            np.array_equal(model,np.arange(len(model),dtype=np.int64)*PERIOD_NS),
            f"Nonmonotonic or misaligned consumer clocks in {run_id}")
    origin=ns_or_none(run.get("clock_origin_ns"))
    require(origin is not None and (not wall or wall[0]>=origin) and len(wall)==int(run["consumer_ticks"]),
            f"Trial origin or tick count differs in {run_id}")
    first_use={}
    for stamp,(cycle,queue_index) in zip(wall,source):
        if cycle>=0 and queue_index>=0:
            first_use.setdefault(int(cycle),stamp)
    require(set(first_use)<=set(requests), f"An active queue has no request in {run_id}")
    for cycle,row in requests.items():
        rx=ns_or_none(row["t_state_rx"])
        require(first_use.get(cycle)==ns_or_none(row["t_first_use"]),
                f"Different command-use trace in {run_id}, release {cycle}")
        if rx is None:
            require(ns_or_none(row["tick_phase_ns"]) is None, f"Phase without state clock in {run_id}")
            continue
        require(rx>=origin, f"State observation predates the registered origin in {run_id}")
        phase=(rx-origin)%PERIOD_NS
        require(ns_or_none(row["tick_phase_ns"])==phase, f"Ideal phase differs in {run_id}, release {cycle}")
        row["ideal_tick_phase_ns"]=phase
        # Use strict time precedence. A consumer timestamp equal to reception is
        # not an earlier tick. The measured loop receives state before consuming
        # the queue on coincident logical release/control events.
        prior=bisect_left(wall,rx)-1
        if prior>=0:
            row["previous_actual_control_tick_ns"]=wall[prior]
            row["previous_actual_control_model_ns"]=int(model[prior])
            row["elapsed_since_previous_actual_control_tick_ns"]=rx-wall[prior]


def process_archive(raw, archive_root, wanted, consume):
    found=set()
    def matches(name):
        p=PurePosixPath(name)
        return (p.name=="ticks.npz" and p.parent.name in wanted and
                (archive_root is None or p.parent.parent==PurePosixPath(archive_root)))
    if raw.is_dir():
        for path in raw.rglob("ticks.npz"):
            if matches(path.relative_to(raw).as_posix()):
                ident=path.parent.name
                require(ident not in found, f"Duplicate tick record for {ident}")
                with path.open("rb") as source:
                    consume(ident,source)
                found.add(ident)
    else:
        # ZIP members inside the NPZ need seek access. Spool only the current
        # member, deleting it immediately after validating and matching the clocks.
        with tarfile.open(raw,"r|*") as archive:
            for member in archive:
                if not member.isfile() or not matches(member.name):
                    continue
                ident=PurePosixPath(member.name).parent.name
                require(ident not in found, f"Duplicate tick record for {ident}; specify --archive-root")
                with archive.extractfile(member) as source, SpooledTemporaryFile(max_size=8<<20) as spool:
                    shutil.copyfileobj(source,spool,1<<20)
                    require(spool.tell()==member.size, f"Truncated archive member {member.name}")
                    spool.seek(0)
                    consume(ident,spool)
                found.add(ident)
    require(found==wanted, f"Missing tick records: {sorted(wanted-found)}")


def export(report, raw, out, archive_root=None):
    fields,rows=read_csv(report/"requests.csv")
    _,all_runs=read_csv(report/"runs.csv")
    require(not set(fields).intersection(ADDED), "Expected original requests.csv, before phase enrichment")
    runs={r["run_id"]:r for r in all_runs}
    require(len(runs)==len(all_runs),"Duplicate run IDs")
    groups=defaultdict(dict)
    for row in rows:
        run_id=row["run_id"]
        require(run_id in runs and row["method"]==runs[run_id]["method"], "Request belongs to a different trial")
        cycle=int(row["cycle"])
        require(cycle not in groups[run_id], f"Duplicate release {run_id} {cycle}")
        groups[run_id][cycle]=row
    for run_id,run in runs.items():
        count=int(run["observed_requests"])
        require(set(groups[run_id])==set(range(count)), f"Different release census at {run_id}")
    wanted={k for k in runs if groups[k]}
    process_archive(raw,archive_root,wanted,lambda key,src:enrich_trial(src,runs[key],groups[key]))
    out.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=out.parent,delete=False) as f:
            temp=Path(f.name)
            writer=csv.DictWriter(f,fieldnames=fields+list(ADDED))
            writer.writeheader()
            writer.writerows(rows)
        if out.exists():
            require(out.read_bytes()==temp.read_bytes(), f"Existing output differs: {out}")
        else:
            os.link(temp,out)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    counts=Counter()
    for row in rows:
        elapsed=row.get("elapsed_since_previous_actual_control_tick_ns")
        if row["t_state_rx"]=="":
            counts["missing_state_time"]+=1
        elif elapsed is None:
            counts["before_first_observed_consumer_tick"]+=1
        else:
            counts["matched_to_preceding_tick"]+=1
            counts["elapsed_over_5ms"]+=elapsed>PERIOD_NS
    return dict(requests=len(rows),**counts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True,type=Path,help="Directory containing verified requests.csv and runs.csv")
    parser.add_argument("--raw", required=True,type=Path,help="Collected campaign tar(.gz) or raw directory containing the trials")
    parser.add_argument("--archive-root",help="Optional exact prefix directly above run_id directories (to disambiguate copies)")
    parser.add_argument("--out", required=True,type=Path)
    args=parser.parse_args()
    print(export(args.report,args.raw,args.out,args.archive_root))
