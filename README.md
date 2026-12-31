# 宇树 G1 + Dex1 收杯训练与闭环评测

本仓库用宇树 G1_Dex1_StoreCups 示范对原版 π0.5 做 LoRA 微调，并在 IsaacLab-Arena 的 G1-29 + Dex1 收杯场景中评测策略。已有 StoreCups 权重时，可以直接从闭环评测开始。

## 本机网页工作台

在训练机的仓库根目录运行

```bash
uv run --frozen python -m scripts.g1_storecups.workbench
```

打开[实验工作台](http://127.0.0.1:8765/)或直接进入[报告列表](http://127.0.0.1:8765/#reports)。服务默认监听本机回环地址，可用 `--port` 更换端口。在另一台电脑上查看时，先通过 `ssh -N -L 8765:127.0.0.1:8765 用户名@训练机` 建立转发，再打开同一地址。

- **报告**自动列出 `outputs/` 下已生成 HTML 的 workflow 和 replay 实验，包括训练 loss 曲线、离线指标或闭环逐场景结果。查看已有报告只需仓库的 Python 环境。
- **数据集**默认选中 `G1_Dex1_StoreCups`。可登记训练机已有的数据集目录，或从浏览器上传整个文件夹，须包含兼容的 LeRobot v3 单任务元数据、G1 Dex1 关节数据和三路相机视频。
- **新建任务**可以微调并评测，也可以单独评测最近训练完成的权重或对比两份指定的 checkpoint。训练与仿真复用下文的 OpenPI、GPU 和 IsaacLab-Arena 环境。工作台每次接受一个 GPU 任务，可关闭浏览器，稍后返回「实验」查看日志和报告。

数据登记、上传文件、任务配置及日志保存在 `outputs/workbench-state/`。新实验使用 YAML 配置的输出目录；保留运行目录可一并保留 HTML、曲线及其相对链接。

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
| [workflow.py](scripts/g1_storecups/workflow.py) · 从示范开始训练 | [训练 YAML](configs/experiments/g1_storecups_pi05.yaml) 指定 StoreCups 数据集、`pi05_base`、训练参数和仿真 bench | 最终 checkpoint、训练 loss 曲线、最终权重的留出集指标、可选的三模型闭环结果，以及汇总这些结果的 `REPORT.md` 和 `REPORT.html` |
| [replay.py](scripts/g1_storecups/replay.py) · 评测已有权重 | [回放 YAML](configs/experiments/g1_storecups_replay.yaml) 指定仿真 bench，以及可选的一个或多个 checkpoint | 每份权重的 `results.json`、含逐场景结果的 `REPORT.md` 和 `REPORT.html`。内置 StoreCups 评测还生成 `layouts.json`；多权重报告列出各模型相对第一项的成功率差和仅一方成功的场景数 |
| [replay_video.py](scripts/g1_storecups/replay_video.py) · 并排查看一个场景 | 完成内置 StoreCups 评测的 replay 或新版 workflow 目录（`--run`）及可读取的权重；`--seed` 选该次评测中的种子，`--output` 指定新目录 | `seed-<种子>-checkpoints.mp4` 显示所选策略的头部和双腕视角，`comparison.json` 记录原评测与重录结果 |

## 从数据导入到评估报告

```mermaid
flowchart TD
    data["StoreCups 示范：Parquet 与三路相机视频"] --> prepare["prepare.py：按完整示范划分数据"]
    prepare -->|训练集| train["train.py：LoRA 微调"]
    base["原版 π0.5 基础权重"] --> train
    train --> ckpt["最终 checkpoint"]
    prepare -->|验证集| offline["离线验证"]
    ckpt --> offline
    train --> zero["同次训练的 step 0"]
    zero --> sim["闭环评测"]
    base --> sim
    ckpt --> sim
    layout["仿真环境布局<br/>layouts.json"] --> sim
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

以下命令均从这个目录运行，YAML 中的相对路径也以此为准。训练使用 OpenPI；运行闭环或录像时还需准备仿真环境：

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

命令按完整示范划分训练集和验证集，训练后用最终权重完成离线验证。两种格式的微调报告都通过相对路径引用训练曲线 `run-<步数>/training-loss.svg`，链接原始日志，并列出留出集的 flow loss、手臂和夹爪 MAE。默认在 `outputs/g1_storecups-workflow/<运行编号>/` 同时生成 `REPORT.md` 和 `REPORT.html`，最终权重在同一运行目录的 `run-10000/checkpoints/10000/`。默认每 500 步保存一次，最后一步也会保存。每次运行的 checkpoint 目录只保留最新的一份。开启闭环时，初始化后的权重会另外保存在 `run-<步数>/snapshots/0/`。

训练 YAML 的 `bench.enabled` 默认是 `true`。开启时依次评测无 LoRA 的 **pi05_base**、首次梯度更新前的 **step-0** 和 **step-<最终步数>**，三者共用训练集归一化统计、G1 动作映射及同一组布局。报告列出原版→初始化、初始化→最终、原版→最终的成功率差。默认 20 个布局共运行 60 回合。设为 `false` 可跳过仿真和 step 0 快照，仅运行训练、最终权重的离线验证和报告生成；此模式无需 Docker 或机器人 USD。

### 在 TensorBoard 查看实时训练指标

默认训练配置启用 `training.tensorboard: true`。微调开始前，workflow 会打印本次运行专用的启动命令和查看地址，两种格式的报告也会在「TensorBoard」小节保存两者。要同时浏览多次运行，在训练机的仓库根目录另开终端运行以下命令，然后打开 `http://127.0.0.1:6006`，在 Scalars 中按运行编号选择曲线。

```bash
artifacts/openpi-src/.venv/bin/tensorboard --logdir outputs/g1_storecups-workflow --host 127.0.0.1 --port 6006
```

每次更新记录 `train/loss`、`train/grad_norm`、`train/param_norm` 和 `train/seconds`，事件文件写在该次运行的 `run-<步数>/tensorboard/`。设置为 `false` 或省略该字段时，仅保留原有训练日志。已有 OpenPI 环境可用 `uv pip install --python artifacts/openpi-src/.venv/bin/python tensorboard==2.20.0` 补装依赖。若在远程机器训练，可在自己电脑上用 `ssh -L 6006:127.0.0.1:6006 用户名@训练机` 转发页面。

## 评测一个或多个已有 checkpoint

直接运行示例 replay YAML，程序会在 `training_output_root`（默认 `outputs/g1_storecups-workflow`）中选出最近完成训练、且最终权重完整的一次运行，单独评测它。按训练完成记录 `run-<步数>/timing.json` 中的完成时间选择；旧运行使用该文件的修改时间。跳过闭环的训练也可入选。运行目录的 `config.yaml` 会记录实际选中的 checkpoint。

若权重来自其他机器，或希望对比多个模型，请显式填写一个非空的 `checkpoints` 列表。每份微调权重须包含完整的 `params/` 和 `assets/g1_dex1_storecups/norm_stats.json`。以下示例按列表顺序比较两份权重，可继续添加；名称须唯一。[回放配置](configs/experiments/g1_storecups_replay.yaml)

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

第一项是基线。所有权重共用示范 0 标定的三杯一架场景及运行目录里的 `layouts.json`。默认使用种子 42–61，三个杯子和杯架的初始 XY 坐标分别在 ±2 cm 范围内采样，并排除越过桌边或物体重叠的布局。每回合最多 60 秒。把 `bench.layout.mode` 改为 `fixed` 可将四个物体的初始 XY 固定为示范 0 的标定值；`cup_xy_range_m` 与 `rack_xy_range_m` 分别控制杯和架的扰动范围。[布局配置示例](examples/g1_storecups_arena/README.md#yaml-控制回合布局)

终端会打印 `REPORT.md` 和 `REPORT.html` 的路径。两份报告位于 `outputs/g1_storecups-replay/<运行编号>/`，包含相同的闭环汇总表和逐场景表。多模型对比还会逐一列出相对第一项的成功率差（百分点），以及每一对中仅一方成功的场景数。[中文操作手册](scripts/g1_storecups/WORKFLOW.zh-CN.md) · [开发与单元测试](CONTRIBUTING.md)

### 录制一个或多个模型

`--run` 可指向完成闭环的 workflow 目录（读取 `replay.yaml`），也可指向 replay 目录（读取 `config.yaml`）。保留该次运行的布局清单、所选模型的结果 JSON 和源权重。`--checkpoints` 接受一个或多个配置名称，按给定顺序排列画面；省略时录制全部。程序在所选种子的原布局上重新运行策略，将 MP4 和原评测与重录的 `comparison.json` 写入一个新目录。

```bash
uv run --frozen python -m scripts.g1_storecups.replay_video \
  --run 'outputs/g1_storecups-workflow/<运行编号>' --seed 42 \
  --checkpoints pi05_base step-0 step-10000 --output outputs/video-seed-42
```

只录最终权重时写 `--checkpoints step-10000`。生成的 `replay.yaml` 也可传给 replay 命令复评三份权重；其中 `pi05_base` 项的 `base_norm_stats` 指向本次训练的 G1 统计目录，用于按原版架构加载。

要把同一条实拍示范和一个 checkpoint 放在相同的第 0 条示范初态下比较，请使用[三路相机标定的固定场景回放](examples/g1_storecups_arena/episode0/README.md)。该入口输出逐步轨迹、相机图像和杯架落点误差。

## 协作与提交 PR

`main` 由仓库所有者 `XiangXiao128` 维护。以下以修改 `README.md` 为例，使用 Git 和已登录的 GitHub CLI（`gh auth login`）。提交其他改动时，请替换示例中的分支名、文件名和提交说明。

### 有仓库写权限：在原仓库开分支

在原仓库的本地克隆中，从最新的 `origin/main` 建分支。修改文件后，提交并推送到同一个仓库，再向 `main` 提 PR。

```bash
git fetch origin
git switch -c docs/update-readme origin/main

# 编辑 README.md 后
git add -- README.md
git commit -m "更新使用说明"
git push -u origin docs/update-readme
gh pr create --repo XiangXiao128/physval-dev --base main --head docs/update-readme --web
```

### 没有仓库写权限：从 fork 提 PR

先在 [GitHub 仓库主页](https://github.com/XiangXiao128/physval-dev) 点击 **Fork**，在个人账号下创建同名仓库。以下命令克隆自己的 fork，并将原仓库登记为 `upstream`。从原仓库最新的 `main` 建分支，将改动推到自己的 `origin`。

```bash
fork_owner=$(gh api user --jq .login)
git clone "https://github.com/${fork_owner}/physval-dev.git"
cd physval-dev
git remote add upstream https://github.com/XiangXiao128/physval-dev.git
git fetch upstream
git switch -c docs/update-readme upstream/main

# 编辑 README.md 后
git add -- README.md
git commit -m "更新使用说明"
git push -u origin docs/update-readme
gh pr create --repo XiangXiao128/physval-dev --base main --head "${fork_owner}:docs/update-readme" --web
```

两条路径都会打开 PR 页面。确认目标为 `XiangXiao128/physval-dev` 的 `main`，填写变更说明和测试结果，然后点击 **Create pull request**。如需按评审意见修改，继续向同一开发分支推送，PR 会自动更新。最后由 **XiangXiao128** 审阅并合并到 `main`。
