"""Read Jetson power rails, temperatures, clock frequencies and observable throttling."""
import argparse
import csv
from contextlib import ExitStack
import json
from pathlib import Path
import re
import statistics
import subprocess
import time


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def discover():
    hwmon = Path("/sys/class/hwmon")
    sensors = {}
    rails = {}
    for label in sorted(hwmon.glob("hwmon*/in[0-9]*_label")):
        name = read(label)
        if not name:
            continue
        idx = label.name[2:].split("_")[0]
        voltage = label.with_name("in" + idx + "_input")
        current = label.with_name("curr" + idx + "_input")
        if read(voltage) is not None and read(current) is not None:
            key = label.parent.name + "_" + name
            rails[key] = {"label": name, "voltage_mV": str(voltage), "current_mA": str(current)}
    for label in sorted(Path("/sys/bus/iio/devices").glob("iio:device*/rail_name_*")):
        name = read(label)
        if not name:
            continue
        idx = label.name.rsplit("_", 1)[1]
        power = label.with_name("in_power" + idx + "_input")
        if read(power) is not None:
            rails[label.parent.name + "_" + name] = {"label": name, "power_mW": str(power)}
    for path in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        typ = read(path.with_name("type"))
        if typ and read(path) is not None:
            sensors["degC_" + typ + "_" + path.parent.name] = (str(path), .001)
    for path in sorted(Path("/sys/devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq")):
        if read(path) is not None:
            sensors["MHz_" + path.parent.name] = (str(path), .001)
    for path in sorted(hwmon.glob("hwmon*/oc*_event_cnt")):
        if read(path) is not None:
            sensors["count_" + path.parent.name + "_" + path.name] = (str(path), 1.)
    thermal = Path("/sys/devices/system/cpu")
    for path in sorted(thermal.glob("cpu*/thermal_throttle/*throttle_count")):
        if read(path) is not None:
            sensors["count_" + path.parent.parent.name + "_" + path.name] = (str(path), 1.)
    return rails, sensors


def value(path):
    try:
        return float(read(Path(path)))
    except (TypeError, ValueError):
        return None


def rail_watts(rail):
    if "power_mW" in rail:
        power = value(rail["power_mW"])
        return None if power is None else power / 1000.
    v, i = value(rail["voltage_mV"]), value(rail["current_mA"])
    return None if v is None or i is None else v*i/1e6


def messages():
    try:
        p = subprocess.run(["dmesg"], capture_output=True, text=True, errors="replace", timeout=5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"available":False, "reason":str(exc)}
    if p.returncode:
        return {"available":False, "reason":p.stderr.strip()[:300]}
    return {"available":True, "matching_lines":[line for line in p.stdout.splitlines()
            if re.search(r"throttl|over.?current|critical temperature", line, re.I)]}


def collect(a, handles):
    rails, sensors = discover()
    a.out.mkdir(parents=True, exist_ok=False)
    before = messages()
    vin = next((key for key, item in rails.items() if item["label"].upper() == "VDD_IN"), None)
    service = None
    status = "readable VDD_IN sysfs"
    if vin is None:
        try:
            from jtop import jtop
            board = handles.enter_context(jtop(interval=1.0))
            if not board.ok():
                raise RuntimeError("jtop did not supply a monitoring sample")
            service = board
            status = "jtop.power cache read through one local monitoring connection"
        except Exception as exc:
            status = f"VDD_IN unavailable: {type(exc).__name__}: {exc}"
    stop_file = getattr(a, "stop_file", None)
    meta = dict(clock="CLOCK_MONOTONIC", requested_wall_s=a.seconds, sample_hz=1,
                stop_file=str(stop_file) if stop_file is not None else None, rails=rails, sensors=sensors,
                input_rail=vin or ("jtop_VDD_IN" if service is not None else None), power_backend=status,
                service_sampling="Each poll reads the latest local jtop snapshot. Equal values flag equal payloads; source timestamp is blank if the service does not publish one.",
                dmesg_before=before, scopes={"power":"Jetson VDD_IN module input rail, if readable",
                "counters":"OC counters and exposed CPU thermal throttling counters only",
                "frequency":"CPU policy samples; changing governor frequency alone does not prove thermal throttling"})
    (a.out/"metadata.json").write_text(json.dumps(meta, indent=2)+"\n")
    numeric = ["watts_"+k for k in rails] + list(sensors)
    other = []
    if service is not None:
        numeric.append("watts_jtop_VDD_IN")
        other = ["jtop_power_raw", "jtop_source_time", "jtop_equal_previous_payload", "jtop_duplicate_source_time",
                 "jtop_poll_ns", "jtop_error"]
    fields = ["slot", "monotonic_ns"] + numeric + other
    rows = []
    previous_payload = previous_source_time = None
    t0 = time.monotonic_ns()
    slot = 0
    stopped = False
    with (a.out/"telemetry.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        while slot <= a.seconds:
            target = t0 + slot * 1_000_000_000
            time.sleep(max(0., (target-time.monotonic_ns())/1e9))
            now = time.monotonic_ns()
            slot = min(a.seconds, max(slot, (now-t0)//1_000_000_000))
            row = {"slot":slot, "monotonic_ns":now}
            row.update({"watts_"+key:rail_watts(rail) for key,rail in rails.items()})
            if service is not None:
                row["jtop_poll_ns"]=time.monotonic_ns()
                try:
                    payload=service.power
                    raw=json.dumps(payload,sort_keys=True,separators=(",",":"),default=str)
                    primary=payload.get("tot",{})
                    source_time=payload.get("timestamp", primary.get("timestamp"))
                    row.update(jtop_power_raw=raw, jtop_source_time=source_time,
                               jtop_equal_previous_payload=raw==previous_payload if previous_payload is not None else None,
                               jtop_duplicate_source_time=source_time==previous_source_time
                               if source_time is not None and previous_source_time is not None else None)
                    previous_payload,previous_source_time=raw,source_time
                    if (primary.get("name","").upper()=="VDD_IN" and primary.get("online") is not False
                            and primary.get("power") is not None):
                        row["watts_jtop_VDD_IN"]=float(primary["power"])/1000.
                except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
                    row["jtop_error"]=repr(exc)
            for key,(path,scale) in sensors.items():
                current = value(path)
                row[key] = None if current is None else current*scale
            writer.writerow(row)
            stream.flush()
            rows.append(row)
            if stop_file is not None and stop_file.exists():
                stopped=True
                break
            slot += 1
    after = messages()
    stat = {}
    for key in numeric:
        samples = [r[key] for r in rows if r.get(key) is not None]
        if samples:
            stat[key] = dict(samples=len(samples), mean=statistics.mean(samples), minimum=min(samples),
                             maximum=max(samples), first=samples[0], last=samples[-1])
    counters = {k:v["last"]-v["first"] for k,v in stat.items() if k.startswith("count_")}
    logs = None
    if before["available"] and after["available"]:
        recorded = set(before["matching_lines"])
        logs = [line for line in after["matching_lines"] if line not in recorded]
    expected = rows[-1]["slot"]+1
    result = dict(samples=len(rows), expected_slots=expected, missed_slots=expected-len(rows),
                  stop_reason="stop_file" if stopped else "duration",
                  start_monotonic_ns=rows[0]["monotonic_ns"],
                  end_monotonic_ns=rows[-1]["monotonic_ns"], elapsed_s=(rows[-1]["monotonic_ns"]-rows[0]["monotonic_ns"])/1e9,
                  input_power_mean_W=stat.get("watts_"+(vin or "jtop_VDD_IN"),{}).get("mean"),
                  input_power_samples=stat.get("watts_"+(vin or "jtop_VDD_IN"),{}).get("samples",0),
                  equal_jtop_payloads=sum(r.get("jtop_equal_previous_payload") is True for r in rows),
                  peak_device_temperature_C=max((v["maximum"] for k,v in stat.items() if k.startswith("degC_")
                  and any(s in k.lower() for s in ("cpu","gpu","soc","tj","cv0","cv1","cv2"))), default=None),
                  reported_counter_deltas=counters, new_throttle_related_kernel_messages=logs, dmesg_after=after,
                  channel_statistics=stat)
    (a.out/"summary.json").write_text(json.dumps(result, indent=2)+"\n")


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--out", type=Path, required=True, help="New telemetry directory")
    arg.add_argument("--seconds", type=int, default=600)
    arg.add_argument("--stop-file",type=Path,
                     help="Finish after the first sample that observes this campaign-complete marker")
    a = arg.parse_args()
    if a.seconds < 1:
        arg.error("--seconds must be positive")
    with ExitStack() as handles:
        collect(a, handles)


if __name__ == "__main__":
    main()
