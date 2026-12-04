import json, os, platform, subprocess, time
from pathlib import Path

def read(p):
 try: return Path(p).read_text().strip().replace('\x00','')
 except (OSError,UnicodeError): return None
fields={'model':read('/sys/firmware/devicetree/base/model'),'wall_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'wall_clock_stale':True,'monotonic_ns':time.monotonic_ns(),'kernel':platform.release(),'arch':platform.machine(),'cpu_affinity':sorted(os.sched_getaffinity(0)),'loadavg':read('/proc/loadavg'),'meminfo':read('/proc/meminfo'),'cpuinfo':read('/proc/cpuinfo'),'os_release':read('/etc/os-release'),'cpu_stat':read('/proc/stat'),'cgroup_cpu_stat':read('/sys/fs/cgroup/cpu.stat'),'cgroup_cpu_v1_stat':read('/sys/fs/cgroup/cpu/cpu.stat'),'thermal':{},'frequency':{}}
for p in Path('/sys/class/thermal').glob('thermal_zone*'):
 fields['thermal'][p.name]={k:read(p/k) for k in ('type','temp')}
for p in Path('/sys/devices/system/cpu/cpufreq').glob('policy*'):
 fields['frequency'][p.name]={k:read(p/k) for k in ('affected_cpus','scaling_governor','scaling_cur_freq','cpuinfo_cur_freq','scaling_min_freq','scaling_max_freq','cpuinfo_max_freq','stats/time_in_state')}
print(json.dumps(fields,indent=2))
