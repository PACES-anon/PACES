"""Render the Go2 advisor handoff from verified CSV exports and board telemetry."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from math import floor
import os
from pathlib import Path
from statistics import mean
from urllib.parse import quote

METHODS = {"full":"Full", "paces":"PACES", "fixed":"固定 N=10"}
REASONS = {"nonfinite":"状态非有限", "fall":"跌倒", "course_interrupted":"路线执行提前结束",
           "incomplete_route":"未依次通过八个路点", "endpoint_outside_disk":"终点误差超限",
           "missing_model_trace":"缺少模型轨迹", "missing_trial_record":"缺少运行记录"}


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def nums(records, key):
    return [float(r[key]) for r in records if r.get(key) not in ("",None)]


def fmt(v, digits=2):
    return "—" if v is None else f"{v:.{digits}f}"


def pairq(records, field):
    vals=sorted(nums(records,field))
    if not vals:
        return "—"
    qs=[]
    for p in (.5,.95):
        k=(len(vals)-1)*p
        i=floor(k)
        qs.append(vals[i]+(k-i)*(vals[min(i+1,len(vals)-1)]-vals[i]))
    return " / ".join(fmt(v,3) for v in qs)


def ratio(n,d):
    return f"{n:,}/{d:,}（{100*n/d:.1f}%）" if d else "—"


def table(head, records):
    def format_row(values):
        return "| " + " | ".join(str(v).replace("|","／").replace("\n"," ") for v in values) + " |"
    return ["",format_row(head),format_row(["---"]*len(head)),*(format_row(r) for r in records),""]


def thermal_window(folder, intervals):
    meta = read(folder/"metadata.json")
    info = read(folder/"summary.json")
    data = rows(folder/"telemetry.csv")
    filtered=[r for r in data if any(a<=int(r["monotonic_ns"])<=b for a,b in intervals)]
    require(len(data)==info["samples"], "Telemetry CSV and summary disagree")
    watts=nums(filtered,"watts_"+str(meta.get("input_rail")))
    temp=[v for k in data[0] if k.startswith("degC_") and any(
          term in k.lower() for term in ("cpu","gpu","soc","tj","cv0","cv1","cv2"))
          for v in nums(filtered,k)]
    freq={key:nums(filtered,key) for key in data[0] if key.startswith("MHz_")}
    counters = {}
    for name in (k for k in data[0] if k.startswith("count_")):
        samples=nums(filtered,name)
        if len(samples)>=2:
            counters[name]=samples[-1]-samples[0]
    return dict(n=len(filtered),power_n=len(watts),power=mean(watts) if watts else None,
                peak=max(temp) if temp else None,counters=counters,
                frequencies={k:(min(v),max(v)) for k,v in freq.items() if v},
                first=int(filtered[0]["monotonic_ns"]) if filtered else None,
                last=int(filtered[-1]["monotonic_ns"]) if filtered else None, info=info,
                total_records=len(data))


def render(args):
    summary=read(args.report/"summary.json")
    runs=rows(args.report/"runs.csv")
    reqs=rows(args.report/"requests.csv")
    pooled=summary["summaries"]
    require(len(runs)==30 and len({r["run_id"] for r in runs})==30
            and set(pooled)==set(METHODS),"Expected 30 measured trial dispositions from three registered methods")
    by_method={m:[r for r in runs if r["method"]==m] for m in METHODS}
    requests={m:[r for r in reqs if r["method"]==m] for m in METHODS}
    require(all(len(r)==10 for r in by_method.values()) and
            all(len(requests[m])==pooled[m]["observed"] for m in METHODS),"Trial/request census differs")
    cases=defaultdict(dict)
    for trial in sorted(runs,key=lambda r:int(r["trial_idx"])):
        cases[trial["condition"]][trial["method"]]=trial
    require(len(cases)==10 and all(set(r)==set(METHODS) for r in cases.values()),"Incomplete pairing")
    lines=["# Go2 板载实验结果","",
           "Go2-EDU 的 Jetson Orin NX 在机上运行三种规划器。板上单调时钟记录软件状态接收、队列验证、安装和首次取用。"
           "状态由 MuJoCo 的自由基座 Go2 模型反馈，12 路力矩送入本地模型，实体电机输出关闭。","",
           "## 路线完成情况","",
           "10 个起点逐一配对，每种方法各运行一次，共 30 次。每次行走 35 s，按次序通过八个半径 0.20 m 的路点，"
           "终点误差限为 0.20 m。跌倒、模型异常或路线未完成均计入失败。每拍 2 ms 的基座位置与参考折线之间的最短距离用于计算横向 RMS；提前结束的试次计算至停止时刻。"]
    lines+=table(["方法","成功 / 分配","横向 RMS 中位数（cm）","终点误差中位数（cm）","有轨迹的试次"],
        [[label,f'{pooled[m]["successes"]}/10',
          fmt(None if pooled[m]["median_per_run_cross_track_rms_m"] is None else
              100*pooled[m]["median_per_run_cross_track_rms_m"]),
          pairq([{"e":100*v} for v in nums(by_method[m],"final_xy_error_m")],"e").split(" / ")[0],
          f'{len(nums(by_method[m],"rms_cross_track_m"))}/10'] for m,label in METHODS.items()])
    def cell(r):
        state="成功" if r["success"]=="True" else "失败"
        g=r["last_segment_reached"]
        return state+(f"，{g}/8" if g else "，无轨迹")
    lines+=table(["配对起点","Full","PACES","固定 N=10"],
                 [[name,*(cell(case[m]) for m in METHODS)] for name,case in cases.items()])
    for m,label in METHODS.items():
        causes=Counter(k for r in by_method[m] if r["success"]!="True"
                       for k in r["abort_reason"].split("|") if k)
        if causes:
            lines.append(f'{label} 的失败条件包括'+"、".join(f'{REASONS.get(k,k)} {n} 次' for k,n in causes.items())
                         +"。同一次运行可触发多个条件。")
    lines+=["","## 完整请求与控制队列","",
        "每 200 ms 发布一次状态，每种方法计划发布 1,750 次。5 ms 安装达标从状态接收到完成软件队列安装计时，"
        "5 ms 首次取用达标从同一时刻计至控制循环首次读取该队列。两项分母均含未安装、未取用及缺失的发布点。"
        "50 ms 是队列准入期限。"]
    lines+=table(["方法","观测 / 计划发布","安装 P50 / P95（ms）","有效回复 P50 / P95（ms）","50 ms 内安装","5 ms 内安装","5 ms 内首次取用"],
           [[label,f'{pooled[m]["observed"]:,}/{pooled[m]["scheduled"]:,}',pairq(requests[m],"installation_ms"),pairq(requests[m],"delivered_valid_reply_ms"),
             ratio(pooled[m]["installed"],pooled[m]["scheduled"]),ratio(pooled[m]["installation_hits_5ms"],pooled[m]["scheduled"]),
             ratio(pooled[m]["first_use_hits_5ms"],pooled[m]["scheduled"])] for m,label in METHODS.items()])
    lines+=["下表分别统计每次运行的第一条发布与其后各次发布。首条发布时规划进程已经就绪。有效回复耗时包含进程间传输和验证，也计入迟到的有效回复。安装及首次取用的分位数分别由实际发生相应事件的请求计算。"]
    phase=[]
    for m,label in METHODS.items():
        for first in (True,False):
            group=[r for r in requests[m] if (int(r["cycle"])==0)==first]
            total=len(by_method[m]) if first else pooled[m]["scheduled"]-len(by_method[m])
            phase.append([label,"首条" if first else "后续", f'{len(group):,}/{total:,}',
                  f'{len(nums(group,"delivered_valid_reply_ms")):,}/{len(nums(group,"installation_ms")):,}/{len(nums(group,"first_use_ms")):,}',
                  pairq(group,"delivered_valid_reply_ms"),pairq(group,"installation_ms"),pairq(group,"first_use_ms"),
                  ratio(sum(r["met_tick"]=="True" for r in group),total),
                  ratio(sum(r["first_use_within_5ms"]=="True" for r in group),total)])
    lines+=table(["方法","发布","观测 / 计划","有效 / 安装 / 取用样本","有效回复 P50 / P95（ms）",
              "安装 P50 / P95（ms）","取用 P50 / P95（ms）","5 ms 安装达标","5 ms 取用达标"],phase)
    lines+=["状态每 200 ms 发布一次，发布时刻与一个预定的 5 ms 消费拍对齐。该拍先提交状态，随即读取当前队列。异步规划返回后，新队列要等下一次消费拍才会被读取。",""]
    lines+=["## 候选求解与不利结果","",
            "完整扫描的候选时域为 4、6、8、10、12、16、20，固定基线取 10。QP 数指候选问题求解次数；辅助数记录每次实际进行的共享前缀下界计算，包含未导致剪枝的检查。"]
    lines+=table(["方法","有计数的请求","QP 总数 / 每请求","辅助检查总数 / 每请求","认证排除候选","迟到 / 无效 / 忙 / 结束后或未完成"],
         [[label,f'{g["qp_counted_requests"]:,}',f'{g["n_qp"]:,} / {fmt(g["n_qp_per_counted_request"])}',
           f'{g["n_aux"]:,} / {fmt(g["n_aux_per_counted_request"])}',f'{g["certified_omissions"]:,}',
           " / ".join(str(v) for v in [g["dispositions"].get("late",0),g["dispositions"].get("error",0),
               g["dispositions"].get("busy",0),sum(g["dispositions"].get(x,0) for x in ("after_trial","unfinished"))])]
          for m,label in METHODS.items() for g in [pooled[m]]])
    def observed_count(rs,k):
        values=nums(rs,k)
        return f'{int(sum(values)):,}' if values else "—"
    lines+=table(["方法","有控制记录的运行","关节位置越界样本","力矩越界拍","力矩饱和拍","非足部带载触地拍",
                  "5 ms 消费循环迟到 ≥1 周期","无队列 / 队列耗尽 / 沿用上次发布的有效队列（拍）"],
            [[label,f'{len(nums(rs,"n_torque_intervals"))}/10',*(observed_count(rs,k) for k in
                ("joint_limit_violation_samples","torque_limit_violation_ticks","torque_saturation_ticks",
                 "nonfoot_contact_ticks","control_ticks_late_by_period")),
              " / ".join(observed_count(rs,k) for k in ("no_queue_ticks","expired_queue_ticks","active_previous_release_queue_ticks"))]
             for m,label in METHODS.items() for rs in [by_method[m]]])
    lines+=["关节位置按状态样本计数，力矩及触地按 2 ms 模型步计数，队列使用按 5 ms 消费循环计数。力矩达到限值单独列为饱和。持用上次发布的队列表示等待新队列期间继续使用仍有效的旧计划。",""]
    if args.plan_audit:
        a=read(args.plan_audit)
        require(a["passed"],"Numerical audit did not pass")
        c=a["total"]
        require(c["logged_requests"]==len(reqs),"Numerical audit covers a different request population")
        lines.append(f'离线同输入核对通过 {c["numerical_requests"]:,} 个数值请求。独立穷举对照检查了选中时域、精确目标值、全部命令及认证端点，Full 与 PACES 核对了 {c["compared_full_paces_queue_scalars"]:,} 个队列标量。')
    if args.plant_dir:
        archives=[read(p) for p in sorted(args.plant_dir.rglob("verify_plant.json"))]
        require(archives and all(a["passed"] for a in archives),"Plant replay evidence missing or failed")
        pairs={(r["condition"],r["method"]) for r in runs}
        got=[(a["case_id"],a["method"]) for a in archives]
        require(len(set(got))==len(got) and set(got)<=pairs,"Plant replay covers unrelated runs")
        lines.append(f'板上逐步重放通过 {len(archives)}/30 条轨迹，共 {sum(a["model_intervals"] for a in archives):,} 个模型步、{sum(a["torque_values"] for a in archives):,} 个关节力矩标量。')
    lines+=["","## 板载功耗、温度与频率",""]
    load=read(args.load/"summary.json")
    block=thermal_window(args.thermal,[(load["start_ns"],load["end_ns"])])
    window=(block["last"]-block["first"])/1e9 if block["first"] is not None else None
    require(window is not None,"Telemetry clock does not overlap the independent planning load")
    work=rows(args.load/"requests.csv")
    within=[r for r in work if block["first"]<=int(r["started_ns"])<=block["last"]]
    lines.append(f'独立热负载以 {load["period_ms"]} ms 周期循环读取冻结的 Go2 路线状态并运行 PACES。'
                 f'负载与 1 Hz 监测重叠 {window:.2f} s，含 {len(within):,} 次启动的请求、{block["n"]} 个硬件采样时点。')
    lines+=table(["监测窗口","VDD_IN 有效样本","平均模块输入功耗（W）","器件峰温（°C）"],
                 [["独立连续请求",block["power_n"],fmt(block["power"]),fmt(block["peak"],1)]])
    cpus="，".join(f'{k[4:]} {a:.0f}–{b:.0f} MHz' for k,(a,b) in block["frequencies"].items())
    if cpus:
        lines.append("CPU 策略采样频率为"+cpus+"。")
    info=block["info"]
    oc={k:v for k,v in block["counters"].items() if "_oc" in k}
    throttle={k:v for k,v in block["counters"].items() if "thermal_throttle" in k or "throttle_count" in k}
    for title,counts in (("过流事件计数器",oc),("CPU 热降频计数器",throttle)):
        lines.append((title+"的窗口增量为"+"、".join(f'{k[6:]} {v:+g}' for k,v in counts.items())+"。")
                     if counts else "该窗口没有可读的"+title+"。")
    kernel=info.get("new_throttle_related_kernel_messages")
    if kernel is None:
        reason=info.get("dmesg_after",{}).get("reason","读取权限或起点快照不可用")
        lines.append("内核降频事件未能核实。读取 dmesg 的结果为 `"+str(reason).replace("`","'")+"`。")
    else:
        lines.append(f'完整监测窗口内，内核日志新增 {len(kernel)} 条与过流或降频有关的匹配记录。')
    if args.campaign_thermal:
        lines+=["","正式比较另按各次运行的状态释放至最后模型步的单调时钟窗口匹配 1 Hz 监测。方法间包括规划和模型计算在内的整段功耗均计入，覆盖时长以各个方法实际采样为准。"]
        measured=[]
        for m,label in METHODS.items():
            spans=[(int(r["clock_origin_ns"]),int(r["wall_end_ns"])) for r in by_method[m]
                   if r.get("clock_origin_ns") and r.get("wall_end_ns")]
            block_m=thermal_window(args.campaign_thermal,spans)
            measured.append([label,len(spans),block_m["n"],block_m["power_n"],fmt(block_m["power"]),fmt(block_m["peak"],1)])
        lines+=table(["方法","可配对窗口","硬件采样","功率有效样本","平均 VDD_IN（W）","器件峰温（°C）"],measured)
    lines+=["","## 交付文件",""]
    def link(label,path):
        p=os.path.relpath(path.resolve(),args.out.resolve().parent)
        return "["+label+"]("+quote(p,safe='/._-')+")"
    links=[link("逐请求 CSV",args.report/"requests.csv"),link("逐次运行 CSV",args.report/"runs.csv"),
           link("汇总与分母",args.report/"summary.json"),link("独立热采样",args.thermal/"telemetry.csv"),
           link("连续请求负载",args.load/"requests.csv")]
    if args.plan_audit:
        links.append(link("同输入数值核验",args.plan_audit))
    if args.campaign_thermal:
        links.append(link("正式比较的热采样",args.campaign_thermal/"telemetry.csv"))
    phase_file=args.report/"requests_with_tick_phase.csv"
    if phase_file.is_file():
        links.append(link("逐请求 CSV（含实际控制拍相位）",phase_file))
        lines.append("实际控制拍相位取状态接收时刻与此前最近一次软件消费拍之间的时间差。首个消费拍之前的请求留空。理想 5 ms 时钟相位另列。")
        lines.append("")
    lines.extend([" · ".join(links),"",f'注册协议 SHA-256 为 `{summary["protocol_sha256"]}`。',""])
    return "\n".join(lines)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("report","thermal","load","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    for arg in ("campaign-thermal","plan-audit","plant-dir"):
        p.add_argument("--"+arg,type=Path)
    args=p.parse_args()
    result=render(args)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if args.out.exists():
        require(args.out.read_text()==result,"Existing handoff differs; choose a new path")
    else:
        with args.out.open("x") as stream:
            stream.write(result)


if __name__=="__main__":
    main()
