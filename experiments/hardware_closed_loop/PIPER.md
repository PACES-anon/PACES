# PiPER-L 板端节拍回放

本程序在主机上运行论文中的六轴 PiPER 力矩规划器，读取固定 MuJoCo 转移动作的 400 个原始请求。每个请求包含实测仿真关节角、角速度、冻结的质量矩阵和偏置、约束及 240 毫秒参考预览。300 个请求来自带空夹爪的移动段，100 个来自末端保持段。主进程每 20 毫秒释放一个状态，每 2 毫秒在内存中消费有效队列的六轴力矩行。回放状态由归档给定，不会随此次输出改变。这个实验度量板上控制器的计算与交接。真机机械误差、功耗和任务完成率需要各自的观测。

## 运行与核验

压缩包包含规划源码、驱动、原始输入和 SHA256SUMS，依赖 Python 3.10+、NumPy、SciPy。可复用 AGX 项目的隔离 Python，发布基准原数值库版本为 NumPy 2.4.4、SciPy 1.17.1。下面示例使用新的结果文件。在 Linux 上可用 `taskset -c 4` 固定到 CPU 4，子进程继承亲和性，输出记录实际配置。

```sh
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.hardware_closed_loop.piper_board_driver --input piper-replans.jsonl.gz --method paces --out piper-paces.json.gz
python -B -m experiments.hardware_closed_loop.piper_board_driver --input piper-replans.jsonl.gz --verify piper-paces.json.gz
```

`--method full` 调用穷举规划器，`--method fixed` 调用原实验开发集选定的 N=4。两者采用同样的启动预热、调度和消费方式。各方法分开运行，使用独立结果文件。默认队列安装期限为 50 毫秒，可用 `--budget-ms 100` 复现另一个既有期限。进程间传递冻结状态的索引，规划进程从本地内存读取该索引对应的已校验记录。

## 结果语义

每个正式试次跨 8 秒，有 400 个计划释放点和 4,000 个目标消费时刻。规划进程预热一次。过期、超时、错过释放、规划器忙、末端返回等情况各记一次处置；落后的消费节拍记录为遗漏。已安装队列按原始释放时间选行，首次安装前或队列用尽时消费该 20 毫秒冻结状态的重力／偏置力矩。实际消费的每一行写入原始结果。控制器源码采用原始 `piper_transfer.screening`，对应论文 PiPER 基础证书实现。输入字节 SHA-256 为 `eafa03d280ec2444bcf13448459a2bb3c8d084e411f98fce8d27f2670ff47e6e`。

规划耗时包含求解、关节力矩边界和数值检查、完整队列复制。计划释放至首次消费还包括调度、IPC 和消费等待。原始记录保存二者的单调时钟时间、所有完整队列和消费行。计时结束后重新运行同机 Full，检查 PACES 的时域、目标值、完整队列和所有略过后缀的界。跨机器归档容差为目标值 1e-9、力矩 1e-8 N·m。Fixed 单独对照同机相同时域的规划器。验证同时逐条还原消费者在每一帧应取得的输出。原始文件和解包命令中均无 ROS 或 CAN 通信。
