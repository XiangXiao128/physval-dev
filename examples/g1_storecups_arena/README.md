# G1-29 + Dex1 纸杯收纳闭环评测

这个独立示例将 StoreCups 策略接到 IsaacLab-Arena 的 PhysX 环境。运行入口从仓库根目录调用，每次模拟一台机器人。所有尺寸单位为米。仿真频率 120 Hz，动作和相机频率 30 Hz。

已有一份或两份 StoreCups checkpoint 时，可以通过 YAML 一次完成策略服务启动、闭环评测和报告生成。[已有权重的评测命令](../../scripts/g1_storecups/WORKFLOW.zh-CN.md#用已有-checkpoint-做闭环对比)

## 场景构建与初始位置

[场景入口](environment.py)使用 IsaacLab-Arena 加载固定基座 G1-29 + 双 Dex1，将头部和双腕相机挂到机器人对应连杆，用长方体创建桌面和地面，并添加环境光。官方机器人文件由 `bench.robot` 指定，默认在 `artifacts/storecups-arena/robot/g1_29dof_with_dex1_base_fix1.usd`，依赖图层在同级 `configuration/`。两种场景都调用[道具生成器](props.py)，在仿真进程的临时目录写入 `cup.usda`、`rack.usda`；所有纸杯实例共用杯模型，进程正常结束后清理临时文件。

| 初态 | 默认 workflow / replay 评测 | 第 0 条示范对照 |
|---|---|---|
| 机器人 | 基座固定在 (0, 0, 0.76) m，每回合使用同一组预设关节角 | 同一基座，关节取原始示范第 0 帧 |
| 桌面与相机 | 桌面高 0.820 m；相机固定安装在头和两腕 | 桌面高 0.8012 m；使用三路标定相机。腕部运动时相机随连杆移动 |
| 杯和杯架 | 两杯一架。每回合只扰动初始 XY，各轴上两杯共享 ±18 mm 平移，再分别叠加 ±4 mm；杯架独立扰动 ±22 mm | 三杯一架，XY 与杯架朝向固定取自[标定布局](episode0/layout.json) |

默认评测从 YAML 的 `bench.seed` 起每回合加 1，同一种子重建同一布局。默认 20 回合使用 42–61，两个 checkpoint 各自从 42 开始。第 0 条示范对照独立复位示范和策略，使用相同起始位置；接触后的物体运动由 PhysX 计算。[默认布局公式](task.py) · [固定示范回放命令](episode0/README.md)

## 默认评测的数据与任务约定

- 使用宇树固定基座 G1-29 加双 Dex1 官方 USD。身体由关节驱动保持姿态，两臂执行绝对关节目标。每侧按肩 pitch、roll、yaw，肘，腕 roll、pitch、yaw，最后夹爪排列。数据卡和 meta/info.json 对腕部的标注与运动学不一致。从第一个 parquet 均匀抽取 48 帧，分别对动作、实测状态和双手枚举 6 种腕部顺序，用官方 USD 正向运动学对齐数据中的末端相对躯干位姿。扣除固定末端偏移，roll、pitch、yaw 的位置残差均方根左手约 1 毫米、右手约 2 毫米，按数据卡顺序为 7–9 厘米。初始四肢与腰部姿态来自本地数据第一段示范的第一帧。腰腿保持初始目标，桌面高度为估计值。
- 头部彩色视角近似数据集的左头相机，另有左右腕相机。相机使用宇树仿真挂点和相对位姿，头相机按示范工作区收窄视场（水平孔径 20、焦距 12），缺少这批实拍设备的精确内外参。每路 640×480 RGB，按训练流程缩放并补黑边到 224×224。
- 输入为三张 RGB 图、16 维实测关节状态和训练指令。服务器返回绝对动作序列，每个动作 16 维。夹爪在数据中 5.5 表示张开、0 表示收紧，分别映射到 USD 两个滑动关节的 −0.020 和 +0.024。默认执行 5 个动作后重新获取图像并推理。
- 参考示范中的两只纸杯和单个立式架，两只空心锥台杯初始在左侧，可移动的带底座杯架在右侧。
- 成功条件为两杯直立套叠于同一杯架、底杯落在架底、杯架在桌面、四个指尖均离开杯子，且三个物体连续 15 步保持低速。回合默认 60 秒。该判据衡量最终收纳结果，允许任意一只杯子先放。几何、摩擦和判定阈值仍需根据 PhysX 回放校准。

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
