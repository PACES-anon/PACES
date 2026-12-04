"""Launch the additive certificate-budget study on the allocated instance.

Resources and native manifests are archived outside request timers. This
preflight observes the container only; it cannot establish host exclusivity.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from experiments.certificate_reuse.rental_retest.campaign import (
    now, quiet_probe, resources, read, write, sha,
)


def run(args):
    root=args.root.resolve()
    repo=Path(__file__).resolve().parents[2]
    spec_path=root/"native-avx/worker_runtimes.json"
    spec=read(spec_path)
    campaign=root/"campaigns"/args.name
    campaign.mkdir(parents=True,exist_ok=False)
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("CPU outside allocated affinity")
    allocation=sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0,{args.cpu})
    before=resources(args.cpu)
    before["allocation_affinity_before_pinning"]=allocation
    before["quiet_probe"]=quiet_probe()
    write(campaign/"resources_before.json",before)
    if before["quiet_probe"]["unexpected_active_processes"]:
        write(campaign/"launch_status.json",{"started":False,"utc":now(),
              "reason":"Other active processes in container; measurements not started"})
        raise RuntimeError("Quiet preflight failed; resource evidence retained")
    runtime=campaign/"runtime"
    runtime.mkdir()
    (runtime/"worker_runtimes.json").write_bytes(spec_path.read_bytes())
    for arm in ("current","previous"):
        for key in ("dependency_manifest","runtime_manifest"):
            path=Path(spec[arm][key])
            (runtime/(arm+"_"+key+".json")).write_bytes(path.read_bytes())
    python=spec["current"]["python"]
    data=campaign/"data"
    plan=campaign/"plan"
    prepare=[python,"-B","-m","experiments.certificate_budget.run","prepare",
             "--out",str(plan)]
    freeze=[python,"-B","-m","experiments.certificate_budget.run","freeze",
            "--out",str(plan)]
    measure=[python,"-B","-m","experiments.certificate_budget.run","measure",
             "--plan",str(plan),"--out",str(data),"--runtimes",str(spec_path),
             "--generated",str(root/"generated/certificate-budget"),
             "--passes",str(args.passes),"--idle-confirmed"]
    if args.cohort=="frozen":
        measure += ["--cohort","retained"]
    addendum={"schema":1,"created_utc":now(),"cpu":args.cpu,
              "condition":"User-reserved container; physical host isolation unverified",
              "cohort":args.cohort,"passes":args.passes,
              "resources_before_sha256":sha(campaign/"resources_before.json"),
              "launcher_sha256":sha(__file__),
              "runtime_files":{p.name:sha(p) for p in sorted(runtime.iterdir())},
              "prepare_command":prepare,"freeze_command":freeze,"measure_command":measure,
              "timing_scope":"All request work; setup, RPC and independent replay outside"}
    write(campaign/"platform_addendum.json",addendum)
    status={"started":True,"started_utc":now()}
    try:
        with (campaign/"launch.log").open("w") as log:
            registered=Path(__file__).resolve().parent/"planned"
            if (registered/"input_registration.json").is_file():
                plan.mkdir()
                for name in ("inputs.json","input_registration.json"):
                    (plan/name).write_bytes((registered/name).read_bytes())
            else:
                subprocess.run(prepare,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(freeze,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(measure,cwd=repo,stdout=log,stderr=subprocess.STDOUT,check=True)
        status["exit_code"]=0
    except subprocess.CalledProcessError as exc:
        status["exit_code"]=exc.returncode
        raise
    finally:
        write(campaign/"resources_after.json",resources(args.cpu))
        status["finished_utc"]=now()
        status["evidence_sha256"]={p.name:sha(p) for p in
             (campaign/"resources_before.json",campaign/"resources_after.json",
              campaign/"platform_addendum.json",campaign/"launch.log")}
        write(campaign/"launch_status.json",status)
    print(str(campaign),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("/root/gpufree-data/paces-strict-20261116"))
    p.add_argument("--name",required=True)
    p.add_argument("--cpu",type=int,default=23)
    p.add_argument("--cohort",choices=("frozen","all"),default="all")
    p.add_argument("--passes",type=int,default=6)
    args=p.parse_args()
    if Path(args.name).name!=args.name or args.name in (".",".."):
        p.error("Name must be a fresh directory component")
    run(args)


if __name__=="__main__":
    main()
