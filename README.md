# 宇树 G1 + Dex1 收杯训练与闭环评测

本仓库用宇树 StoreCups 示范对原版 π0.5 做 LoRA 微调，并在 IsaacLab-Arena 的 G1-29 + Dex1 收杯场景中评测策略。已有 checkpoint 可以直接做闭环对比。

## 首次使用

在支持 RTX 的 NVIDIA GPU 主机上准备 Python 3.12、uv 和支持 GPU 的 Docker。从仓库根目录运行下面的命令。先按文档安装固定版本的 OpenPI、tokenizer 和 Arena 镜像。[OpenPI 环境](scripts/g1_storecups/README.md#set-up-openpi) · [仿真环境](examples/g1_storecups_arena/README.md#准备)

## 用已有权重对比闭环成功率

在配置的 `checkpoints` 列表填写模型名称和每步 Orbax 权重目录，保留 `params/` 与 `assets/g1_dex1_storecups/norm_stats.json`。保留一项即可单模型评测，两项则按相同种子和初始布局配对，第一项为基线。[闭环配置](configs/experiments/g1_storecups_replay.yaml)

```bash
uv run --frozen python -m scripts.g1_storecups.replay --config configs/experiments/g1_storecups_replay.yaml
```

## 从示范数据微调并评测

在配置中选择数据目录、基础模型、训练总步数和仿真参数。`training.gpus: all` 选用全部可见显卡，省略该字段时使用第一张可见显卡。微调完成后，对最终 checkpoint 做留出集动作预测和闭环仿真评测。[训练配置](configs/experiments/g1_storecups_pi05.yaml)

```bash
uv run --frozen python -m scripts.g1_storecups.workflow --config configs/experiments/g1_storecups_pi05.yaml
```

两个入口均在 YAML 的 `output_root` 下创建独立的运行目录。终端最终打印 `REPORT.md` 路径，报告附带实际配置和逐回合结果。[中文操作手册](scripts/g1_storecups/WORKFLOW.zh-CN.md) · [开发与单元测试](CONTRIBUTING.md)
