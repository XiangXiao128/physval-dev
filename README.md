# 宇树 G1 + Dex1 收杯训练与闭环评测

本仓库用宇树 G1_Dex1_StoreCups 示范对原版 π0.5 做 LoRA 微调，并在 IsaacLab-Arena 的 G1-29 + Dex1 收杯场景中评测策略。已有两份 StoreCups 权重时，可以直接从闭环对比开始。

## 代码结构

```text
physval-dev/
├── configs/experiments/           训练与闭环复评的 YAML 配置
├── scripts/g1_storecups/          数据导入、微调、离线验证、仿真调度与报告
├── examples/g1_storecups_arena/   IsaacLab-Arena 场景、策略服务与闭环执行
│   └── episode0/                 示范 0 的相机标定、桌面与道具几何、初始布局
├── tests/unit/                   数据、训练、仿真判据、报告与录像的单元测试
├── tests/contract/               验证命令行和配置可在无 GPU 环境加载
├── .github/workflows/ci.yml       持续集成
├── pyproject.toml                Python 依赖和工具配置
└── uv.lock                       锁定的依赖版本
```

两个 `evaluate.py` 的输入不同。训练端读取留出的实拍示范，计算动作误差和 flow loss；仿真端读取实时相机图像与关节状态，执行策略动作并记录每回合是否成功。[离线验证](scripts/g1_storecups/evaluate.py) · [闭环执行](examples/g1_storecups_arena/evaluate.py)

本地的 `artifacts/` 用于存放数据集、基础权重、OpenPI 和机器人资产，`outputs/` 用于存放训练出的 checkpoint、评测报告和视频。这两个目录的内容均由下载或运行生成。

## 三个入口的输入与输出

| 入口 | 输入 | 输出 |
|---|---|---|
| [workflow.py](scripts/g1_storecups/workflow.py) · 从示范开始训练 | [训练 YAML](configs/experiments/g1_storecups_pi05.yaml) 指定 StoreCups 数据集、`pi05_base`、训练参数和仿真 bench | 最终 checkpoint、训练 loss 曲线、留出集指标、逐回合闭环结果，以及汇总这些结果的 `REPORT.md` 和 `REPORT.html` |
| [replay.py](scripts/g1_storecups/replay.py) · 评测已有权重 | [回放 YAML](configs/experiments/g1_storecups_replay.yaml) 指定一份或两份 checkpoint 和仿真 bench | 每份权重的 `results.json`、含逐场景结果的 `REPORT.md` 和 `REPORT.html`。内置 StoreCups 评测还生成 `layouts.json`；双权重报告另列成功率差和仅一方成功的场景数 |
| [replay_video.py](scripts/g1_storecups/replay_video.py) · 并排查看一个场景 | 用内置 StoreCups 评测器完成的双权重回放目录（`--run`）及原配置中可读取的两份权重；`--seed` 选该次评测中的种子，`--output` 指定新目录 | `seed-<种子>-checkpoints.mp4` 并排显示两份策略的头部和双腕视角，`comparison.json` 记录原评测与重录结果 |

## 从数据导入到评估报告

```mermaid
flowchart TD
    data["StoreCups 示范：Parquet 与三路相机视频"] --> prepare["prepare.py：按完整示范划分数据"]
    prepare -->|训练集| train["train.py：LoRA 微调"]
    base["原版 π0.5 基础权重"] --> train
    train --> ckpt["最终 checkpoint"]
    prepare -->|验证集| offline["离线验证：flow loss、手臂和夹爪 MAE"]
    ckpt --> offline
    ckpt --> sim["闭环评测：观测 → 策略动作 → 新观测"]
    layout["bench 配置 → 逐种子布局 layouts.json"] --> sim
    train -->|逐步训练日志| report["workflow 报告：REPORT.md 和 REPORT.html"]
    offline -->|留出集指标| report
    sim -->|逐场景结果与成功率| report
```

## 克隆 main 并准备环境

使用支持 RTX 渲染的 NVIDIA GPU Linux 主机，准备 Git、Python 3.12、uv 和可使用 GPU 的 Docker。克隆源码并安装仓库的轻量依赖：

```bash
git clone --branch main --single-branch https://github.com/XiangXiao128/physval-dev.git
cd physval-dev
uv sync --frozen --python 3.12
```

以下命令均从这个目录运行，YAML 中的相对路径也以此为准。训练和回放共用两项环境，每台机器准备一次：

1. 按 [OpenPI 安装步骤](scripts/g1_storecups/README.md#set-up-openpi) 安装固定版本的 OpenPI 到 `artifacts/openpi-src`，下载 tokenizer，并运行该节末尾的 GPU 和 tokenizer 自检。
2. 按 [仿真环境准备](examples/g1_storecups_arena/README.md#准备) 构建 `isaaclab_arena:storecups-01700575` 镜像并下载 G1 + Dex1 机器人 USD。可用 `docker image inspect isaaclab_arena:storecups-01700575` 确认镜像已就绪。

## 从示范数据微调 π0.5

默认配置优先使用本地输入。数据集或基础权重目录缺失时，workflow 分别从配置的固定版本下载 StoreCups 数据集，或从 `model.download_uri` 下载原版 `pi05_base`。首次下载数据需要 PATH 中有 `hf` 命令。若尚未安装，在同一终端运行：

```bash
uv tool install huggingface_hub
export PATH="$(uv tool dir --bin):$PATH"
hf download --help
```

已有这两项输入时，可在 YAML 中将 `dataset.source` 指向含 `meta/info.json`、Parquet 和原始 MP4 的完整数据集，将 `model.base_checkpoint` 指向含 `params/_METADATA` 的基础模型目录。默认训练 10000 步，使用全部可见 GPU。省略 `training.gpus` 时使用一张卡，全局 `training.batch_size` 须能被使用的卡数整除。[训练配置](configs/experiments/g1_storecups_pi05.yaml)

```bash
uv run --frozen python -m scripts.g1_storecups.workflow --config configs/experiments/g1_storecups_pi05.yaml
```

命令按完整示范划分训练集和验证集，训练后用最终权重完成离线验证和闭环评测。两种格式的微调报告都通过相对路径引用训练曲线 `run-<步数>/training-loss.svg`，链接原始日志，并列出留出集的 flow loss、手臂和夹爪 MAE。默认在 `outputs/g1_storecups-workflow/<运行编号>/` 同时生成 `REPORT.md` 和 `REPORT.html`，最终权重在同一运行目录的 `run-10000/checkpoints/10000/`。默认每 500 步保存一次，最后一步也会保存。每次运行的 checkpoint 目录只保留最新的一份。若要自行生成两份可对比的权重，可分别用两个训练配置运行，例如将 `training.total_steps` 分别设为 300 和 10000，再使用各自运行目录下的最终权重。

### 在 TensorBoard 查看实时训练指标

默认训练配置启用 `training.tensorboard: true`。微调开始前，workflow 会打印本次运行专用的启动命令和查看地址，两种格式的报告也会在「TensorBoard」小节保存两者。要同时浏览多次运行，在训练机的仓库根目录另开终端运行以下命令，然后打开 `http://127.0.0.1:6006`，在 Scalars 中按运行编号选择曲线。

```bash
artifacts/openpi-src/.venv/bin/tensorboard --logdir outputs/g1_storecups-workflow --host 127.0.0.1 --port 6006
```

每次更新记录 `train/loss`、`train/grad_norm`、`train/param_norm` 和 `train/seconds`，事件文件写在该次运行的 `run-<步数>/tensorboard/`。设置为 `false` 或省略该字段时，仅保留原有训练日志。已有 OpenPI 环境可用 `uv pip install --python artifacts/openpi-src/.venv/bin/python tensorboard==2.20.0` 补装依赖。若在远程机器训练，可在自己电脑上用 `ssh -L 6006:127.0.0.1:6006 用户名@训练机` 转发页面。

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

第一项是基线。两份权重共用示范 0 标定的三杯一架场景及运行目录里的 `layouts.json`。默认使用种子 42–61，三个杯子和杯架的初始 XY 坐标分别在 ±2 cm 范围内采样，并排除越过桌边或物体重叠的布局。每回合最多 60 秒。把 `bench.layout.mode` 改为 `fixed` 可将四个物体的初始 XY 固定为示范 0 的标定值；`cup_xy_range_m` 与 `rack_xy_range_m` 分别控制杯和架的扰动范围。[布局配置示例](examples/g1_storecups_arena/README.md#yaml-控制回合布局)

终端会打印 `REPORT.md` 和 `REPORT.html` 的路径。两份报告位于 `outputs/g1_storecups-replay/<运行编号>/`，包含相同的闭环汇总表和逐场景表。双权重对比还会给出成功率差（百分点）及各模型独自成功的场景数。[中文操作手册](scripts/g1_storecups/WORKFLOW.zh-CN.md) · [开发与单元测试](CONTRIBUTING.md)

要并排查看某个种子的两个 checkpoint，将原运行目录传给 `--run`，其中需保留 `config.yaml`、`layouts.json` 和 `bench/checkpoint-{1,2}/results.json`。用 `--output` 指定一个尚不存在的目录，程序会在同一布局重新运行两份策略并录制视频。生成的 MP4 左右顺序与 YAML 相同，每侧显示头部和双腕视角。原评测和重录的结果分别保存在输出的 `comparison.json` 中。

```bash
uv run --frozen python -m scripts.g1_storecups.replay_video \
  --run 'outputs/g1_storecups-replay/<运行编号>' --seed 42 --output outputs/video-seed-42
```

要把同一条实拍示范和一个 checkpoint 放在相同的第 0 条示范初态下比较，请使用[三路相机标定的固定场景回放](examples/g1_storecups_arena/episode0/README.md)。该入口输出逐步轨迹、相机图像和杯架落点误差。
