# 从一行统计到真实闭环

以下命令从仓库根目录执行。统计复算、逐步查验、重新跑模型有不同的成本和证据范围。项目使用 Python 3.12，所有结果目录都可相对仓库根目录定位。

## A　只看计分，Python 标准库即可

在根目录运行 `python3 -B -S -m vla_stall` 即可重算留出集并显示一张对照表。还可以查看一个真实回合，或把所有可用策略的结果按长表导出。下面最后两条命令给出五组主实验的完整汇总。

```bash
python3 -B -S -m vla_stall --split dev --case 2 0
python3 -B -S -m vla_stall --tasks
python3 -B -S -m vla_stall --csv > paired-results.csv
python3 -B -S -m vla_stall.score --split dev
python3 -B -S -m vla_stall.score --split test
```

读取 CSV 台账，校验文件哈希、每个任务的初态覆盖、提前结束与调用计数。重算所有配对结果，对比 JSON 中的摘要。表格中的 `first` 和 `*_diverged` 都是从 0 开始的决策步索引，−1 表示未发生。`*_calls` 是这次实验实际新增的模型生成次数，`*_steps` 是该策略独立执行需要的决策步数。两列之差来自共用轨迹或重放前缀。

标准库模式对附加实验使用 JSON 中的逐起点记录。每个起点每种策略占一行，不能把同一起点的多种策略视为独立试验。长表的 `first_alarm` 对 command 记录首次动作历史告警，其余组记录画面告警，包括不改变动作的贪心组。直接改写数只计被解码器替换的 token。改变裁剪和后续自回归产生的差异不计入。若自建目录仅完成五组实验，工具只显示已完成的结果。下面的深度复核要求正反向、动作告警与传感器分析均完整。若有交叉实验和计时记录，也会核对。

`--tasks` 中的 RGB 为本任务画面告警个数。won 和 lost 分列方向解码相对贪心的救回与误伤，能看见同一任务内的相反变化。想查看单个起点时可用 `--case 3 38` 或 `--case 1 35`，分别展示一次救回和一次误伤。

## B　用 CPU 从原始记录复核

无需安装完整 OpenVLA。已有环境里只需 NumPy、OpenCV 和 pytest。示例使用 [uv](https://docs.astral.sh/uv/) 创建隔离环境。

```bash
uv venv --python 3.12 .venv
uv pip install 'numpy==1.26.4' 'opencv-python-headless==4.11.0.86' pytest
.venv/bin/python -m pytest -q vla_stall/tests
.venv/bin/python -m vla_stall --deep
```

仓库不包含 `experiments/logs/` 下的私有历史日志。干净的 Git 导出包里有一项可选测试 `test_actual_ledger_if_present` 会跳过。其余测试和已发布轨迹的复算都不依赖这些日志。若本地已有同名目录但只包含部分文件，核对会报告缺少的输入。

若需单独检查各项记录，可以按顺序运行以下命令。

```bash
.venv/bin/python -m vla_stall.replay --check
.venv/bin/python -m vla_stall.evidence --split dev
.venv/bin/python -m vla_stall.evidence --split test
.venv/bin/python -m vla_stall.probe --split dev
.venv/bin/python -m vla_stall.probe --split test
.venv/bin/python -m vla_stall.sensors --check
```

- 录像部分使用 [1,100 条历史轨迹的逐帧信号](results/archive.npz)。原始 MP4 和日志没有进入 Git。[可选重建流程](ARCHIVE.md)
- 新实验的 ZIP 内含运行清单与逐回合 gzip 记录，程序直接读取，毋须解压。对每次首次告警保留了截至该步的 21 帧无损 RGB。使用异或差分与压缩保存，解码后逐个比对像素哈希，再算一次分数。
- 其他步骤保留画面指纹和原始分数。可以从分数复算触发时刻、冷却、重放前缀和干预时长，无法从哈希恢复未保存的像素。每个被检查的平移坐标都保留 256 个条件概率，包含放弃改写的情形。程序重算选择、核验七个 token 对应的实际指令和夹爪符号，重建台账与统计。
- CPU 复核可以识别记录不一致，不能验证模型本身是否生成这些概率、模拟器是否真的返回成功。只有下一节会执行模型和物理引擎。运行时代码与清单不匹配时，深度复核会报错。修改算法请保留原始提交并使用新目录。

旧项目还有独立的标准库检查 `python3 -B -S -m reproduction.verify_cpu`，覆盖旧版训练与评估诊断。

## C　重跑 GPU 实验

实测环境为 Ubuntu 26.04.1、Python 3.12.16、RTX 5070 Ti Laptop 12 GB、驱动 595.112.07、PyTorch 2.11.0、CUDA 13.0、MuJoCo 3.2.0、robosuite 1.4.1。需要可用的 NVIDIA EGL、Git、编译 Python 扩展所需的系统工具及足够的空间。四个未量化权重分片合计约 15 GB。预先给权重、依赖和结果留出空间。运行时采用 NF4 权重、BF16 计算、SDPA，关闭双重量化。

### 1　准备独立环境

仅在新目录执行初始化。下载的 LIBERO 代码和依赖保留在本项目的 `cache/progress_lab` 中。路径配置只作用于当前实验进程。

```bash
lab=cache/progress_lab
mkdir -p "$lab"
uv venv --python 3.12.16 "$lab/venv"
py="$lab/venv/bin/python"
uv pip install --python "$py" -r vla_stall/requirements-live.txt
uv pip check --python "$py"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$lab/LIBERO"
git -C "$lab/LIBERO" checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
export PYTHONHASHSEED=7 OMP_NUM_THREADS=2 TF_NUM_INTEROP_THREADS=2 TF_NUM_INTRAOP_THREADS=2 TF_CPP_MIN_LOG_LEVEL=2
```

[依赖快照](requirements-live.txt) 是已运行环境的版本清单。不同地区或时间可能需要替换包索引。避免同时安装多个 OpenCV 发行包。OpenVLA 推理直接导入仓库内的 HF 类，使用上游图像、提示词和动作转换，运行测试不需要安装 RLDS 训练栈。

保留 Transformers 4.40.1、Accelerate 0.30.1 和 bitsandbytes 0.50.2 的组合。这里实测 Accelerate 1.10.1 在单卡分派时调用了量化模型的 `.to(device)`，被该版 Transformers 拒绝。包依赖检查本身发现不了这个运行时冲突。

### 2　先验证环境，再下载权重

```bash
mkdir -p runs/preflight
"$py" -B -m vla_stall.health --out runs/preflight/health.json
"$py" -B -m vla_stall.reenact --out runs/preflight/reenact.json
"$py" -B - <<'PY'
from huggingface_hub import snapshot_download
from vla_stall.libero import PINS, verify_weights
from vla_stall.study import LAB
root = LAB / "checkpoint"
snapshot_download(repo_id=PINS["repo"], revision=PINS["revision"],
                  allow_patterns=list(PINS["sha256"]), local_dir=root)
verify_weights(root, PINS["sha256"])
PY
```

**为什么先检查重建？** 在同一台机器、同一任务、循环使用开发初态，15 次创建环境、静置、读取图像并关闭。[MuJoCo 3.1.6](results/health316.json) 最终残留 1,450 个 .obj 文件描述符。为记录完整增长曲线，仅在原版本的诊断子进程里把软上限由 1,024 调到 4,096。[3.2.0](results/health320.json) 保持系统默认值，全部 15 次关闭后均为 0。版本选择依据包含长评测能否稳定执行和历史动作重放的一致性，不能由此推断其他机器或版本均有此现象。

**为什么不直接比较历史成功率？** [旧动作重放](results/reenact.json) 涵盖任务 0 和 6 的 8 条固定动作流，共 1,620 步。分别在同任务复用环境、每回合新建环境、再次新建环境三种执行中重放。全部终局与旧日志一致。两次全新环境的 RGB 和末端位置序列哈希均一致，末端位置与旧记录的最大差异小于 0.1 微米。然而旧记录中有图像哈希的 880 帧，复用环境有 601 帧完全一致，新建环境只有 355 帧完全一致。固定动作的动力学接近，仍不足以保证视觉模型会产生相同决策。因此所有新比较都使用同一套新环境。此处没有把全部差异归结于单一软件版本。

### 3　只演示一个回合

如果只想观察策略如何决策，在准备好环境和权重后即可启动独立的[控制器](controller.py)。下面的开发样例是把桌子中央的黑碗放到盘子上。第一条命令从零开始生成动作，没有加载已发布的轨迹。第二条在执行结束后将整条结果与发布记录核对。

```bash
"$py" -B -m vla_stall.controller --task 2 --state 0 --out runs/live-example
"$py" -B -m vla_stall.controller --check runs/live-example
```

输出目录必须是新路径，其中 `episode.mp4` 为控制前画面，`episode.json.gz` 为逐步决策记录。默认使用原始生成引擎和画面告警。可在新的输出路径上改用 `--signal command` 或 `--engine graph`。后者的图捕获有启动成本，适合提示词长度稳定的连续决策。验证需要相同的权重和运行时。跨设备不保证复现完全相同的图像与动作。

使用 `--decoder mask` 可直接执行屏蔽近零动作的简单对照。控制器允许组合两种告警和两种解码方式。已经发布参考记录的组合只有 rgb + mass、rgb + mask 和 command + mass，其余组合请作为新实验单独计分。

在同一个仿真进程中，可复用已加载的 `Policy` 或 `GraphPolicy` 实例。每回合开始时重置指令和历史，逐步传入已经按 OpenVLA 方向处理的 224 × 224 RGB 图。传给 `world.step` 的七维动作已经按 LIBERO 协议完成夹爪转换。此接口仅在指定仿真器上验证。

```python
from vla_stall.controller import Controller

controller = Controller(policy, signal="rgb")
controller.reset(task.language)
for _ in range(220):
    rgb, _ = world.observe()
    decision = controller.step(rgb)
    if world.step(decision["action"]):
        break
```

### 4　从两个开发样例开始验证整套评测

先在两个开发起点分别比较直连模型、只记录 token 和原样重跑三种方式。它们的七维动作必须完全相同。[两张起始图像的实测记录](results/parity.json) 中三路一致，进程内 PyTorch 峰值分配量为 4.73 GiB。这个数不包含图形栈和其他进程的全部显存。此检查只验证两个起始图像，整段轨迹的稳定性由后面的 sham 分支评估。

```bash
"$py" -u -B -m vla_stall.parity --out runs/preflight/parity.json
"$py" -u -B -m vla_stall.study --out runs/new-dev --split dev --range 0 2
"$py" -u -B -m vla_stall.study --out runs/new-dev --split dev
"$py" -u -B -m vla_stall.study --out runs/new-test --split test
```

`--range` 对按任务排序的网格做左闭右开切片。完整开发网格有 100 个起点，留出网格 400 个。运行前检查 LIBERO 版本、初态与指令清单哈希、权重字节和动作协议。输出目录首次应为空，日志写到目录外。中断后用相同命令恢复，程序会检查清单和已完成分支后跳过它们。每个目录只运行一个写入进程。上面的命令按冻结方案复算，重新设计策略时只看自己的开发结果。

### 5　生成主实验记录，追加正反向和动作告警对照

循环中的前两条命令生成主实验的 CSV、JSON 和原始轨迹 ZIP。接下来两条命令对画面告警起点运行单次改写和反向对照。最后两条命令对动作告警起点从头运行完全相同的方向解码器。若要分阶段看结果，可先只对 dev 执行循环体。

```bash
for split in dev test
do
    "$py" -B -m vla_stall.score --collect "runs/new-$split" --results runs/recomputed
    "$py" -B -m vla_stall.evidence --split "$split" --pack "runs/new-$split" --results runs/recomputed
    "$py" -u -B -m vla_stall.probe --split "$split" --run "runs/signed-$split" --results runs/recomputed
    "$py" -B -m vla_stall.probe --split "$split" --pack "runs/signed-$split" --results runs/recomputed
    "$py" -u -B -m vla_stall.commands --split "$split" --run "runs/commands-$split" --results runs/recomputed
    "$py" -B -m vla_stall.commands --split "$split" --pack "runs/commands-$split" --results runs/recomputed
done
"$py" -B -m vla_stall.sensors --results runs/recomputed > runs/recomputed/sensors.json
"$py" -B -m vla_stall --results runs/recomputed --deep
```

发布命令拒绝覆盖同名输出。两次独立运行的耗时字段会不同，GPU、驱动和物理引擎版本还可能影响轨迹。应比较起点、方法、结果与逐步分歧，不能要求所有重跑文件哈希相等。动作告警干预始终使用本项目冻结的阈值。单独的检测分析 `sensors` 会从本次开发集重新标定阈值，重跑环境若有差异，请先比较两者再解释覆盖率。

### 6　交叉诊断与性能测试

需要[事后交叉诊断](CROSSOVER.md)和[固定六维的方向检查](AXIS.md)时，在主实验及单次正反向实验完成后执行下面的循环。交叉分支各自从初态重放到第一次分歧指令执行完。固定六维时，从首次画面告警处重新生成完整贪心动作，随后只替换一个平移坐标。这两项分析都不计入主要比较。若需独立性能测量，另按[加速验证指南](PERFORMANCE.md)操作。

```bash
for split in dev test
do
    "$py" -u -B -m vla_stall.crossover --split "$split" --results runs/recomputed --run "runs/crossover-$split"
    "$py" -B -m vla_stall.crossover --split "$split" --results runs/recomputed --pack "runs/crossover-$split"
    "$py" -u -B -m vla_stall.axis --split "$split" --results runs/recomputed --run "runs/axis-$split"
    "$py" -B -m vla_stall.axis --split "$split" --results runs/recomputed --pack "runs/axis-$split"
done
"$py" -B -m vla_stall --results runs/recomputed --deep
```
