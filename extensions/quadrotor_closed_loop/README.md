# 四旋翼板上闭环与请求回放

三个目录保存当时实际使用的源码和登记文件。它们使用相同的 HOP 软件动力学作为状态反馈，板上的四路电机指令写入内存。闭环的 5 ms 控制时钟计入实测规划延迟。每个目录的 `SHA256SUMS` 覆盖原始实验包的源码和输入。

| 目录 | 用途 | 配对运行 |
|---|---|---|
| `matrix_large_scheduled_50` | 八组基准中的大偏移、50 ms、Scheduled 一组 | 12 起点 × 2 方法 |
| `matrix_other_seven` | 同版八组基准中的其他七组 | 7 条件 × 12 起点 × 2 方法 |
| `large_scheduled_phase4` | 后续针对大偏移、Scheduled 的 PACES 优化与同配置 Fixed N=30 比较 | 2 截止时间 × 12 起点 × 2 方法 |

每套 `design.py` 由相同 `original-registration.json` 生成本套的 `registration.json`。前两套合计覆盖大偏移与近悬停、50 与 100 ms、Release-age 与 Scheduled 的八种组合。后续优化属于单独的两组复测。目录中保留了核验固定 SQP 参数所需的 `expected_fixed.json`。优化目录还包括 478 条参考请求和预期求解结果；它们与项目核心回放的 144 条悬停冻结记录有各自独立的登记。

## 本机检查

从本目录运行以下命令；只需 Python 标准库。

```sh
python3 -B verify_designs.py
```

## 在已配置的 Orange Pi 5 Max 运行

Linux/AArch64、隔离 Python 3.12、原实验的 acados/HPIPM/BLASFEO 环境及 HOP 模型是板载计时的运行依赖。原环境布局、CPU 4/5 亲和性、主机名检查和软件版本均由原始运行入口落实。准备环境可参考项目的 `experiments/onboard_hover_replay/offline_prepare.py`、`experiments/onboard_hover_replay/install_offline.sh` 以及 `experiments/onboard_three_arm/PROTOCOL.md`。各套目录需要在 `PYTHONPATH` 可见的同版项目环境下运行。原入口默认读 `/home/orangepi/paces-onboard/20261122/runtime`，该目录包含 `worker_runtimes.json`、`activate.sh`、`repo`、`hop` 和 `native-reference/env` 等。首次使用的机器须先构建/安装依赖，准备时下载依赖需要网络。

```sh
bash matrix_large_scheduled_50/run_board.sh "$PWD/run-matrix-first"
bash matrix_other_seven/run_board.sh "$PWD/run-matrix-seven"
PACES_REPLAY_ALLOW_PROOF_CHANGES=1 bash large_scheduled_phase4/run_replay.sh "$PWD/run-phase4-replay"
bash large_scheduled_phase4/run_board.sh "$PWD/run-phase4-measure"
```

回放检查七个候选的覆盖、认证端点、目标值、时域、原始与细化后的整段电机指令。上述开关允许两种合法证书路径产生不同的覆盖细节；违反区间分离、跨证书核对或完整控制输出不一致仍会报错。每次独立计时请传入新的输出目录；已有目录由原脚本按登记续跑。
