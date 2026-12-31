# G1 + Dex1 收杯实验手册

输入为宇树 G1 的收杯示范，模型从原版 `pi05_base` 初始化。一次 LoRA 训练完成后，工作流对最终权重做离线验证；默认还对原版、step 0 和最终权重做闭环仿真，生成 Markdown 和 HTML 报告。

## 用已有 checkpoint 做闭环对比

1. **安装运行环境。** 在支持 RTX 的 Linux 机器上准备 Python 3.12、`uv` 和能使用 NVIDIA GPU 的 Docker。按说明安装 OpenPI 与 tokenizer，准备 Arena 镜像及 G1 + Dex1 USD。同一台机器只需准备一次。[OpenPI 安装](README.md#set-up-openpi) · [仿真环境准备](../../examples/g1_storecups_arena/README.md#准备)
2. **放置权重。** 接收每个模型的完整单步 Orbax 目录，保留 `params/` 与 `assets/g1_dex1_storecups/norm_stats.json`。仿真在线生成相机和关节观测，这一路径无需下载 StoreCups 训练数据或原版 `pi05_base`。
3. **填写 YAML。** 省略 `checkpoints` 时使用 `training_output_root` 下最近完成训练的最终权重，也可填写一个或多个模型的名称和目录，以第一项作为基线。相对路径按仓库根目录解析。所有模型共用一份 `bench`，默认各跑 20 回合（种子 42–61），每回合 60 秒，每执行 5 个动作重新观测。[闭环复评 YAML](../../configs/experiments/g1_storecups_replay.yaml)

在仓库根目录执行：

```bash
uv run python -m scripts.g1_storecups.replay --config configs/experiments/g1_storecups_replay.yaml
```

终端打印 `REPORT.md` 和 `REPORT.html` 的路径。默认输出目录为 `outputs/g1_storecups-replay/<运行编号>/`。报告给出成功率和逐种子结果；多个模型按第一项为基线对比。目录中的 `config.yaml` 保存本次配置，`bench/checkpoint-<序号>/results.json` 对应评测顺序。只评一份权重时，在 YAML 中保留一项即可。

## 一条命令生成报告

在仓库根目录运行：

```bash
uv run python -m scripts.g1_storecups.workflow --config configs/experiments/g1_storecups_pi05.yaml
```

示例配置显式选择全部可见 GPU，从第一次参数更新起就使用这些卡，连续训练 10000 步。每次调用在 `output_root` 下创建新的运行目录，结束时打印 `REPORT.md` 和 `REPORT.html` 的绝对路径。[实验 YAML](../../configs/experiments/g1_storecups_pi05.yaml)

## 选择训练显卡

修改 YAML 的 `training` 部分：

| 目标 | 设置 | 结果 |
|---|---|---|
| 使用全部可见卡 | `gpus: all` | 训练使用本进程可见的全部 GPU |
| 使用一张卡 | 省略 `gpus` 或写 `gpus: 1` | 训练使用第一张可见 GPU |
| 使用指定数量 | 例如 `gpus: 2` | 训练使用前两张可见 GPU |

`CUDA_VISIBLE_DEVICES` 可由作业调度器或启动命令设置，它决定可见设备和顺序。例如，在有多张卡的机器上，用 `CUDA_VISIBLE_DEVICES=2,3` 和 `gpus: all` 可将训练限制到这两张卡。`batch_size` 是全局 batch，须能被实际训练卡数整除。`total_steps` 是从基础模型起的总更新步数；`save_every` 控制保存频率。离线评估读取最终权重。`bench.enabled` 默认为 true；设为 false 可跳过闭环和 step 0 快照。

## 数据、微调与测试

| 步骤 | 脚本与输入 | 输出或判据 |
|---|---|---|
| 导入数据 | [prepare.py](prepare.py) 读取 LeRobot v3 的元数据、Parquet 和三路相机 MP4 | 按完整示范划分 `train/` 和 `val/`，生成视频索引、`prompt.txt` 和 `manifest.json` |
| 微调 | [train.py](train.py) 从基础权重训练 PaliGemma 与动作专家的 LoRA 参数，使用训练集归一化统计 | `run-<步数>/checkpoints/<步数>/` 包含权重和推理用归一化统计，`run.json` 记录实际 GPU 数 |
| 离线测试 | [evaluate.py](evaluate.py) 的 `evaluate` 读取最终 checkpoint 和留出的实拍示范 | `heldout/step-<步数>.json` 包含手臂 MAE（弧度）、夹爪 MAE（数据原单位）、flow loss、逐示范指标和评估协议 |
| 闭环测试 | [策略服务](../../examples/g1_storecups_arena/serve.py) 分别加载无 LoRA 基础权重、同次训练的 step 0 和最终权重，[仿真入口](../../examples/g1_storecups_arena/evaluate.py) 用实时观测请求动作 | `bench/checkpoint-<序号>/results.json` 记录策略模式、逐回合种子、起始布局、步数和成功标记 |
| 报告 | [workflow_report.py](workflow_report.py) 核对离线权重路径、验证帧数和闭环回合 | Markdown 和 HTML 两种格式均与回放共用闭环汇总表和逐场景表，另列训练信息、留出集 flow loss 及动作 MAE，并嵌入从 `run-<步数>/steps.jsonl` 的 `step` 与 `loss` 绘制的训练曲线 |

默认 StoreCups 划分包含 925 条训练示范（549,124 帧）和 100 条验证示范（60,267 帧）。每条观测含左头相机、左右腕相机的 RGB（各缩放补边至 224×224）、任务指令和 16 维实测关节状态。策略输出未来 50 帧的 16 维绝对目标，按左臂 7、左夹爪 1、右臂 7、右夹爪 1 排列。原视频按时间戳读取，准备目录和数据源应保持相对位置。

## 其他可配置项

| YAML 字段 | 用途 |
|---|---|
| `dataset.source`、`prepared`、`download` | 原始数据目录、准备目录及可选的下载来源和 revision。修改 `split_seed` 或 `validation_episodes` 时使用新的准备目录。 |
| `model.base_checkpoint`、`openpi_src`、`download_uri` | 兼容 π0.5 的 Orbax 权重、已安装的 OpenPI checkout 及可选权重地址。 |
| `offline.seed`、`offline.batch_size` | 验证时的采样种子和推理 batch。 |
| `bench.name`、`evaluator`、`image`、`robot` | 基准名称、容器内可用的 Python 评测模块、镜像与机器人 USD。标准场景为固定基座 G1-29 + 双 Dex1 收杯。 |
| `bench.seed`、`episodes`、`seconds`、`replan`、`control_hz` | 默认种子从 42 开始，共 20 个回合，每回合 60 秒，每执行 5 个动作重新观测。G1 环境控制频率为 30 Hz。 |
| `bench.layout.mode`、`cup_xy_range_m`、`rack_xy_range_m` | `fixed` 使用示范 0 布局；`random` 在标定布局周围对每只杯和杯架独立施加 XY 偏移。两个范围都是按轴的正负上限（米），默认均为 [0.02, 0.02]。每次评测的 `layouts.json` 记下所有权重共用的坐标。 |
| `bench.gpu`、`bench.policy_gpu` | 分别覆盖仿真和推理设备。两项均省略时，两者共享第一张可见卡。 |
| `output_root` | 所有运行目录的父目录，默认 `outputs/g1_storecups-workflow`。 |

内置成功判据要求三只杯子在同一杯架中直立套叠、杯架在桌面、指尖撤开，并且连续 15 个控制步保持稳定。自定义 `bench.evaluator` 须能由容器中的 `python -m` 启动，接受 `--robot --host --port --seed --episodes --seconds --replan --output`，与策略服务通信，并写出兼容的 `results.json`。未成功回合应运行到时限。

## 首次安装

使用 Python 3.12，准备好 OpenPI 环境、tokenizer 和支持 RTX 的 Arena 容器。YAML 提供远端来源时，入口会下载缺少的数据与基础模型；首次从 Hugging Face 获取数据需要 `hf` CLI。标准 G1 USD 缺失时由入口下载，其他机器人需提供对应资产。[OpenPI 与本机通信库安装](README.md#set-up-openpi) · [仿真环境准备](../../examples/g1_storecups_arena/README.md#准备)

## 历史实验

此前一次分阶段实验比较了第 300 与第 10000 步的 checkpoint。两者在 20 个配对场景中均为 0 次闭环成功，手臂离线 MAE 从 0.1601 降至 0.0904 rad。开发机保留了该次实验的原始记录，分别位于 `outputs/g1_storecups/heldout/comparison.json` 和 `outputs/storecups-arena/paired-42-61/comparison.json`。
