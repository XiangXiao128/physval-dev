# 第 0 条示范的固定 StoreCups 场景

这个配置复现第 0 条 G1 + Dex1 示范开始时的桌面、三只纸杯、双 U 形杯架和三路 RGB 相机。固定同一初态后，可用示范动作和策略动作比较移架、抓杯。上一级的 `episode0_replay.py` 运行固定初态诊断，`evaluate.py` 使用相同的三杯道具、标定相机和控制器，按种子布局评测。

| 文件 | 用途 |
|---|---|
| `profile.py` | `load_layout()` 读取初始位姿，`build_props(directory)` 生成已绑定接触材质的杯和架，`configure(cfg)` 配置新建环境，`transform_rgb(name, image)` 生成原始相机像素约定的 RGB。 |
| `layout.json` | 世界 +X 朝机器人前方，+Y 朝左。XY 列表依次为 A、B、杯架；右侧第一个被抓起的杯为 C。桌高 0.8012 m，杯架初始偏航 −24.43°。 |
| `adapter.py`、`calibration.json` | 头部左眼和两腕的挂点、ROS 光学位姿（四元数 XYZW）、原始 640×480 像素内参与镜头畸变。头部为 Brown，腕部为 inverse Brown。先注册传感器，再将其针孔图像通过 `transform_rgb` 重采样。 |
| `calibrated_props.py` | 生成 24 段壁的空心纸杯和两根各 24 段的非对称弯钢丝。钢丝编号从各自正 X 脚开始，终止于负 X 脚；右手最初夹住负 Y 的 U 形丝靠近机器人的负 X 脚，对应 `Wire_0_*` 的后半段。 |
| `scene.json`、`materials.py`、`controls.py` | 冻结的低桌面摩擦、钢丝接触、按材料体积估计的质量（约 0.167 kg）、臂伺服和手增益。2 mm 扭转接触半径与 12 倍夹爪刚度为实验假设。 |

同一套机器人、道具和相机安装可用这组相机与几何参数作为校准初值。`layout.json`、第 0 帧关节状态和第 210 帧实拍终点专属本条示范。拟合使用机器人双指闭合时的几何间隙以及头部、双腕画面。冻结后，初段头部杯架轮廓重投影中位 2.62 px，P90 为 5.17 px；留出帧左右腕钢丝落脚点 RMS 误差分别为 7.47、13.56 px。第 210 帧独立重建的架心 (0.4536, −0.0145) m，偏航 +11.25°。腕部遮挡、杯架轻微倒角和桌面高度估计带来厘米级位置不确定性。

自定义 runner 可直接调用 `environment.build_env`。默认使用 `profile.build_props` 生成带材质的三杯和架，使用 `profile.configure` 设置相机、桌面和伺服，机器人从示范首帧的关节位置启动。传入 `props_builder=` 或 `configure_scene=` 时，对应回调各调用一次。自定义回调可先调用 `profile.configure(cfg)`，再修改需要覆盖的设置并返回 `cfg`。`table_z` 指水平桌面的世界高度（米）。更改桌面形状、杯架几何或叠放任务时，也应检查成功判定是否仍适用。

`layout_for_seed(seed)` 可以返回按 A、B、C、架顺序排列的四行 XY。兼容旧的三行 A、B、架输入，杯 C 使用 `layout.json` 中的 `cup_c_xy`。配对评测的 `--layouts` 清单使用完整四行，各个 checkpoint 的运行结果含有四个物体复位后的实测 XY。

标定源数据为 Apache-2.0 发布的 StoreCups 固定修订版。该版本 `meta/info.json` 的 SHA-256 为 `9c4f5574a73ee119712387ca636c3d53e0ae50963a06a9695cd9ad7b803a1689`。本目录仅保存拟合参数与程序。[示范数据与固定版本](https://huggingface.co/datasets/unitreerobotics/G1_Dex1_StoreCups/tree/164f5260bf1a3c8885fc21304d6162beb98822f8)

## 从仓库根目录复现

按主 README 准备 OpenPI 环境、原始 StoreCups 数据、机器人资产、Arena 镜像和含归一化统计的 checkpoint。以下命令依次运行 400 步示范与 993 步策略，使用同一场景以及三路 RGB。输出目录须为新目录。

```bash
uv run --frozen python -m scripts.g1_storecups.episode0 \
  --source artifacts/unitree/G1_Dex1_StoreCups \
  --checkpoint outputs/g1_storecups/run-10000/checkpoints/10000 \
  --output outputs/episode0-comparison
```

`comparison.json` 记录两次复位的关节状态、物体位姿和三路首帧是否一致，以及第 210 帧杯架的位置、移动向量、转角和相对实拍的误差。`demo/` 和 `policy/` 各含逐步轨迹和第 0、75、210 步的渲染图。第 210 帧实拍参考来自相邻帧插值，移动向量参考来自开始与松手后各六个可见帧。桌面坐标以机器人前方为 +X、左方为 +Y。

可通过 `--config` 选择 replay YAML 中的 OpenPI 路径、Arena 镜像、机器人、GPU 与服务端口。`--checkpoint` 选择本次对照权重，`--demo-steps`、`--policy-steps` 可分别缩短运行。少于 210 步时报告将省略落点指标。
