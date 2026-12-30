# G1-29 + Dex1 纸杯收纳闭环评测

这个独立示例将 StoreCups 策略接到 IsaacLab-Arena 的 PhysX 环境。运行入口从仓库根目录调用，每次模拟一台机器人。所有尺寸单位为米。仿真频率 120 Hz，动作和相机频率 30 Hz。

已有一份或两份 StoreCups checkpoint 时，可以通过 YAML 一次完成策略服务启动、闭环评测和报告生成。[已有权重的评测命令](../../scripts/g1_storecups/WORKFLOW.zh-CN.md#用已有-checkpoint-做闭环对比)

## 场景构建与初始位置

[场景入口](environment.py)使用 IsaacLab-Arena 加载固定基座 G1-29 + 双 Dex1，将头部和双腕相机挂到机器人对应连杆，用长方体创建桌面和地面，并添加环境光。官方机器人文件由 `bench.robot` 指定，默认在 `artifacts/storecups-arena/robot/g1_29dof_with_dex1_base_fix1.usd`，依赖图层在同级 `configuration/`。两种场景都调用[道具生成器](props.py)，在仿真进程的临时目录写入 `cup.usda`、`rack.usda`；所有纸杯实例共用杯模型，进程正常结束后清理临时文件。

默认 workflow、checkpoint replay 和示范对照使用同一套标定桌面、三只纸杯、杯架、相机、接触材质与关节控制参数。机器人基座固定在 (0, 0, 0.76) m，关节从示范 0 的首帧开始，桌面高约 0.8012 m，杯架初始偏航约 −24.43°。头部与左右腕各提供一路标定 RGB，策略每次接收三张 224 × 224 图、指令和 16 维关节状态。

### YAML 控制回合布局

以下是默认的 `bench` 布局字段。偏移以米为单位，按机器人世界坐标轴定义，+X 向前、+Y 向左。

```yaml
bench:
  seed: 42
  episodes: 20
  layout:
    mode: random
    cup_xy_range_m: [0.02, 0.02]
    rack_xy_range_m: [0.02, 0.02]
```

- `fixed` 使用示范 0 的四个实测初始位置。各回合均从这组坐标开始。示范动作与策略动作的专用对照入口始终采用固定布局。
- `random` 在标定初态周围独立采样每只杯子和杯架的 XY。范围为每轴正负最大偏移，例如 `[0.01, 0.03]` 表示 X 轴 ±1 cm、Y 轴 ±3 cm。放置时检查物体之间的间距及桌面边界。角度、桌面、相机安装和机器人初始姿态保持标定值。
- 每个运行目录包含 `layouts.json`，按杯 A、杯 B、杯 C、杯架的顺序列出每个种子对应的坐标。两个 checkpoint 共用这一份文件；报告会检查实际复位坐标。默认种子为 42–61，每回合最多 60 秒。[布局生成](episode0/layouts.py) · [标定坐标](episode0/layout.json) · [示范对照入口](episode0/README.md)

## 动作与成功条件

每个动作由左右臂各 7 个绝对关节目标和两个夹爪开度组成。腕部顺序为 roll、pitch、yaw。这个顺序在原始 parquet 抽取的 48 帧中经过核对：枚举 6 种腕部顺序并用官方 USD 做双手正向运动学，扣除固定末端偏移后，该顺序的位置残差均方根约 1 mm（左）和 2 mm（右），按数据卡标注顺序约为 7–9 cm。数据开度 5.5 表示张开，0 表示收紧，分别映射到 Dex1 滑动关节的 −0.020 和 +0.024 m。默认执行 5 个动作后重新观测。

评测允许任意收杯顺序。三只杯子须直立套叠在同一架内，底杯落在架底，杯架在桌面，指尖已撤开，杯与架连续 15 个控制步保持低速。稳定性按相邻 30 Hz 观测的实际位姿变化计算，各物体平移速度须低于 0.023 m/s，转动速度须低于 0.22 rad/s。历史两杯报告保留原协议；跨协议的成功率应分别解读。

## 准备

在本机独立 checkout 和 USD 已存在时可跳过获取步骤。新机器使用以下命令。容器需要可以启动带 RTX 渲染的 NVIDIA GPU。

```bash
arena=artifacts/arena-storecups-040
git clone --branch release/0.4.0 https://github.com/isaac-sim/IsaacLab-Arena.git "$arena"
git -C "$arena" checkout 01700575311cc82960e7db3f3ebafed21f3c77e4
git -C "$arena" -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1
bash "$arena/docker/build_docker.sh" -n isaaclab_arena:storecups-01700575
python3 examples/g1_storecups_arena/fetch_robot.py artifacts/storecups-arena/robot
```

Arena 对应的 Isaac Lab 提交为 `e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4`，官方容器基于 Isaac Sim 6.2.0。宇树 USD 来自 Apache-2.0 数据仓库的提交 `7df6282bb9524d1bf2f846636e6e9d2f684bbbed`，入口文件 SHA-256 为 `347bee47bce7b1f983b8aebaf64a2ae147de2b1439199ce461c4d72a51ba4694`。下载器也逐一校验依赖图层。[Arena 固定版本](https://github.com/isaac-sim/IsaacLab-Arena/tree/01700575311cc82960e7db3f3ebafed21f3c77e4) · [宇树机器人 USD](https://huggingface.co/datasets/unitreerobotics/unitree_sim_isaaclab_usds/tree/7df6282bb9524d1bf2f846636e6e9d2f684bbbed/assets/robots/g1-29dof-dex1-base-fix-usd) · [仿真相机参考](https://github.com/unitreerobotics/unitree_sim_isaaclab/blob/e30c25b1dffdf92ada1d6c8c1fe9a47bdde0fecc/tasks/common_config/camera_configs.py) · [实拍数据](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_StoreCups)

## 先检查传感器，再评测策略

从仓库根目录定义以下命令。容器通过主机网络访问本地策略服务，单独的输出挂载用于保存结果。每次传入新的输出子目录。

```bash
mkdir -p outputs/storecups-arena
arena_eval() {
  docker run --rm --gpus device=0 --network host --shm-size=4g \
    --user "$(id -u):$(id -g)" --group-add isaac-sim -e HOME=/tmp -e ACCEPT_EULA=Y \
    -e NVIDIA_DRIVER_CAPABILITIES=all \
    -v "$PWD:/benchmark:ro" -v "$PWD/outputs/storecups-arena:/results" -w /benchmark \
    -e ISAAC_PATH=/isaac-sim -e CARB_APP_PATH=/isaac-sim/kit -e EXP_PATH=/isaac-sim/apps \
    --entrypoint /workspaces/isaaclab_arena/submodules/IsaacLab/isaaclab.sh isaaclab_arena:storecups-01700575 \
    -p -m examples.g1_storecups_arena.evaluate "$@"
}
arena_eval --smoke --seed 42 --output /results/smoke-42
```

烟测保持初始关节目标 2 秒，预期超时、成功率为零。检查输出中的三张重置图，尤其是桌面工作区、杯口和两只夹爪的可见性。每个回合记录起始位置、步数和成功标记至 `results.json`。

在仓库根目录另开一个终端，将 `CKPT` 设置为本次训练生成或单独收到的权重目录。例如，默认训练的最终权重位于 `outputs/g1_storecups-workflow/<运行编号>/run-10000/checkpoints/10000`。沿用训练时的 CUDA 和 tokenizer 环境变量。[训练环境说明](../../scripts/g1_storecups/README.md)

```bash
CUDA_VISIBLE_DEVICES=0 XLA_PYTHON_CLIENT_PREALLOCATE=false OPENPI_DATA_HOME="$PWD/artifacts/openpi-src/.cache" \
  artifacts/openpi-src/.venv/bin/python -m examples.g1_storecups_arena.serve \
  "${CKPT:?请先设置权重目录 CKPT}"
```

在定义了 `arena_eval` 的终端执行：

```bash
arena_eval --seed 42 --episodes 20 --port 8000 --output /results/policy-seed42
```
