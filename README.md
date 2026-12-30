# 宇树 G1 + Dex1 收杯训练与闭环评测

本仓库用宇树 G1_Dex1_StoreCups 示范对原版 π0.5 做 LoRA 微调，并在 IsaacLab-Arena 的 G1-29 + Dex1 收杯场景中评测策略。已有两份 StoreCups 权重时，可以直接从闭环对比开始。

## 克隆 dev 并准备环境

使用支持 RTX 渲染的 NVIDIA GPU Linux 主机，准备 Git、Python 3.12、uv 和可使用 GPU 的 Docker。克隆源码并安装仓库的轻量依赖：

```bash
git clone --branch dev --single-branch https://github.com/XiangXiao128/physval-dev.git
cd physval-dev
uv sync --frozen --python 3.12
```

以下命令均从这个目录运行，YAML 中的相对路径也以此为准。训练和回放共用两项环境，每台机器准备一次：

1. 按 [OpenPI 安装步骤](scripts/g1_storecups/README.md#set-up-openpi) 安装固定版本的 OpenPI 到 `artifacts/openpi-src`，下载 tokenizer，并运行该节末尾的 GPU 和 tokenizer 自检。
2. 按 [仿真环境准备](examples/g1_storecups_arena/README.md#准备) 构建 `isaaclab_arena:storecups-01700575` 镜像并下载 G1 + Dex1 机器人 USD。可用 `docker image inspect isaaclab_arena:storecups-01700575` 确认镜像已就绪。

## 从示范数据微调 π0.5

默认配置会下载固定版本的 StoreCups 数据集和原版 `pi05_base`。首次下载数据需要 PATH 中有 `hf` 命令。若尚未安装，在同一终端运行：

```bash
uv tool install huggingface_hub
export PATH="$(uv tool dir --bin):$PATH"
hf download --help
```

已有这两项输入时，可在 YAML 中将 `dataset.source` 指向含 `meta/info.json`、Parquet 和原始 MP4 的完整数据集，将 `model.base_checkpoint` 指向含 `params/_METADATA` 的基础模型目录。默认训练 10000 步，使用全部可见 GPU。省略 `training.gpus` 时使用一张卡，全局 `training.batch_size` 须能被使用的卡数整除。[训练配置](configs/experiments/g1_storecups_pi05.yaml)

```bash
uv run --frozen python -m scripts.g1_storecups.workflow --config configs/experiments/g1_storecups_pi05.yaml
```

命令按完整示范划分训练集和验证集，训练后用最终权重完成离线验证和闭环评测。微调报告内嵌逐步训练 loss 曲线，链接原始日志，并列出留出集的 flow loss、手臂和夹爪 MAE。默认报告在 `outputs/g1_storecups-workflow/<运行编号>/REPORT.md`，最终权重在同一运行目录的 `run-10000/checkpoints/10000/`。默认每 500 步保存一次，并保留最新 checkpoint。若要自行生成两份可对比的权重，可分别用两个训练配置运行，例如将 `training.total_steps` 分别设为 300 和 10000，再使用各自运行目录下的最终权重。

## 用两份已有 checkpoint 做闭环对比

只做回放时，只需上述 OpenPI 和仿真环境，以及两份已微调的 StoreCups 权重。仿真会实时生成观测，可跳过训练数据和基础模型的下载。

从训练输出或权重提供者处取得两个**完整的单步 Orbax 目录**。每个目录都要保留整个 `params/`（含 `_METADATA` 和参数分片）及 `assets/g1_dex1_storecups/norm_stats.json`。新克隆只包含源码，配置中的两条权重路径是示例。把 [回放配置](configs/experiments/g1_storecups_replay.yaml) 中的 `checkpoints` 改成实际位置，保留同一文件中的 `model`、`bench` 和 `output_root`。例如，若已将权重分别放入仓库下的 `checkpoints/300/` 和 `checkpoints/10000/`：

```yaml
checkpoints:
  - name: step-300
    path: checkpoints/300
  - name: step-10000
    path: checkpoints/10000
```

```bash
uv run --frozen python -m scripts.g1_storecups.replay --config configs/experiments/g1_storecups_replay.yaml
```

第一项是基线。两份权重共用示范 0 标定的三杯一架场景及运行目录里的 `layouts.json`。默认使用种子 42–61，各初始物体的 XY 独立扰动 ±2 cm，每回合最多 60 秒。把 `bench.layout.mode` 改为 `fixed` 即可固定到实拍初态；`cup_xy_range_m` 与 `rack_xy_range_m` 分别控制杯和架的扰动范围。[布局配置示例](examples/g1_storecups_arena/README.md#yaml-控制回合布局)终端会打印报告路径，默认是 `outputs/g1_storecups-replay/<运行编号>/REPORT.md`，闭环汇总表和逐场景表与微调报告相同。双权重对比还会给出成功率差（百分点）及各模型独自成功的场景数。[中文操作手册](scripts/g1_storecups/WORKFLOW.zh-CN.md) · [开发与单元测试](CONTRIBUTING.md)

要并排查看某个种子的两个 checkpoint，用评测报告所在目录和一个新输出目录重新录制。生成的 MP4 左右顺序与 YAML 相同，每侧显示头部和双腕视角。原评测和重录的结果分别保存在输出的 `comparison.json` 中。

```bash
uv run --frozen python -m scripts.g1_storecups.replay_video \
  --run 'outputs/g1_storecups-replay/<运行编号>' --seed 42 --output outputs/video-seed-42
```

要把同一条实拍示范和一个 checkpoint 放在相同的第 0 条示范初态下比较，请使用[三路相机标定的固定场景回放](examples/g1_storecups_arena/episode0/README.md)。该入口输出逐步轨迹、相机图像和杯架落点误差。
