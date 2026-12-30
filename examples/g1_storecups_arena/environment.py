# SPDX-License-Identifier: Apache-2.0
"""Build one StoreCups PhysX environment after launching the Arena 0.4 simulation app."""

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


from .fetch_robot import ROBOT
from .props import build_props
from .task import BODY_START, CAMERAS, JOINTS, PROMPT, SETTLE_STEPS, START, TABLE_Z, layout, stable_stack, to_robot

OBJECTS = ("cup_a", "cup_b", "rack")
TIPS = tuple(f"{side}_hand_Link{i}_3" for side in ("left", "right") for i in (1, 2))


def build_env(
    robot_path: Path,
    generated: Path,
    seed: int,
    device: str,
    seconds: float,
    *,
    props_builder: Callable[[Path], tuple[Path, Path]] | None = None,
    layout_for_seed: Callable[[int], Any] | None = None,
    start: Sequence[float] | None = None,
    body_start: Mapping[str, float] | None = None,
    table_z: float | None = None,
    configure_scene: Callable[[Any], Any] | None = None,
) -> Any:
    import isaaclab.envs.mdp as mdp
    import isaaclab.sim as sim
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.managers import EventTermCfg, ManagerTermBase, TerminationTermCfg
    from isaaclab.sensors import CameraCfg
    from isaaclab_arena.environments.arena_env_builder import ArenaEnvBuilder
    from isaaclab_arena.environments.arena_env_builder_cfg import ArenaEnvBuilderCfg
    from isaaclab_arena.environments.isaaclab_arena_environment import IsaacLabArenaEnvironment
    from isaaclab_arena.scene.scene import Scene
    from isaaclab_arena.utils.cameras import make_camera_observation_cfg
    from isaaclab_arena.utils.configclass import make_configclass
    from isaaclab_physx.renderers import IsaacRtxRendererCfg

    if robot_path.name != ROBOT or not robot_path.is_file():
        raise FileNotFoundError(f"Expected the official {ROBOT} in {robot_path.parent}")
    layout_for_seed = layout if layout_for_seed is None else layout_for_seed
    props_builder = build_props if props_builder is None else props_builder
    table_z = TABLE_Z if table_z is None else table_z
    start = START if start is None else start
    body_start = BODY_START if body_start is None else body_start
    cup, rack = props_builder(generated.resolve())
    namespace = "{ENV_REGEX_NS}"
    defaults = dict(body_start) | dict(zip(JOINTS, map(float, to_robot(start)), strict=True))

    def reset_layout(env: Any, env_ids: Any) -> None:
        mdp.reset_scene_to_default(env, env_ids, reset_joint_targets=True)
        coords = layout_for_seed(getattr(env, "storecups_seed", seed))
        for name, xy in zip(OBJECTS, coords, strict=True):
            obj = env.scene[name]
            pose = obj.data.default_root_pose.torch.clone()
            pose[0, :2] = torch.as_tensor(xy, device=env.device)
            pose[:, :3] += env.scene.env_origins
            obj.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)

    class SettledStack(ManagerTermBase):
        def __init__(self, cfg: Any, env: Any):
            super().__init__(cfg, env)
            self.tip_ids, _ = env.scene["robot"].find_bodies(list(TIPS), preserve_order=True)
            self.count = 0

        def reset(self, env_ids: Any = None) -> None:
            if env_ids is None or isinstance(env_ids, slice) or len(env_ids):
                self.count = 0

        def __call__(self, env: Any) -> Any:
            bodies = [env.scene[name].data for name in OBJECTS]
            poses = torch.stack([body.root_link_pose_w.torch[0] for body in bodies]).cpu().numpy()
            velocities = torch.stack([body.root_link_vel_w.torch[0] for body in bodies]).cpu().numpy()
            tips = env.scene["robot"].data.body_pos_w.torch[0, self.tip_ids].cpu().numpy()
            self.count = self.count + 1 if stable_stack(poses, velocities, tips) else 0
            return torch.tensor([self.count >= SETTLE_STEPS], device=env.device)

    def configure(cfg: Any) -> Any:
        cfg.sim.dt = 1 / 120
        cfg.decimation = cfg.sim.render_interval = 4
        cfg.episode_length_s = seconds
        cfg.num_rerenders_on_reset = 2
        cfg.scene.robot = ArticulationCfg(
            prim_path=f"{namespace}/Robot",
            spawn=sim.UsdFileCfg(usd_path=str(robot_path.resolve())),
            init_state=ArticulationCfg.InitialStateCfg(pos=(0, 0, 0.76), joint_pos=defaults),
            actuators={
                "body": ImplicitActuatorCfg(
                    joint_names_expr=[".*_(hip|ankle)_.*_joint", ".*_knee_joint", "waist_.*_joint"],
                    stiffness=300,
                    damping=12,
                ),
                "arms": ImplicitActuatorCfg(
                    joint_names_expr=[".*_shoulder_.*", ".*_elbow_joint", ".*_wrist_.*"],
                    stiffness={".*_shoulder_.*": 25, ".*_elbow_joint": 50, ".*_wrist_.*": 40},
                    damping=2,
                ),
                "hands": ImplicitActuatorCfg(joint_names_expr=[".*_hand_Joint[12]_1"], stiffness=800, damping=3),
            },
        )
        cfg.scene.table = AssetBaseCfg(
            prim_path=f"{namespace}/Table",
            spawn=sim.CuboidCfg(
                size=(0.68, 0.97, 0.045),
                collision_props=sim.CollisionPropertiesCfg(),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.74, 0.68, 0.56)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.57, 0, table_z - 0.0225)),
        )
        cfg.scene.light = AssetBaseCfg(prim_path="/World/Light", spawn=sim.DomeLightCfg(intensity=2300))
        cfg.scene.floor = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim.CuboidCfg(
                size=(4, 4, 0.04),
                collision_props=sim.CollisionPropertiesCfg(),
                visual_material=sim.PreviewSurfaceCfg(diffuse_color=(0.53, 0.56, 0.57)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0, 0, -0.02)),
        )
        for name, xy in zip(OBJECTS, layout_for_seed(seed), strict=True):
            setattr(
                cfg.scene,
                name,
                RigidObjectCfg(
                    prim_path=f"{namespace}/{name}",
                    spawn=sim.UsdFileCfg(usd_path=str(rack if name == "rack" else cup)),
                    init_state=RigidObjectCfg.InitialStateCfg(pos=(*xy, table_z + 0.001)),
                ),
            )

        # Unitree ROS-convention camera offsets converted from Isaac Lab 2 WXYZ to Lab 3 XYZW.
        mounts = [
            ("d435_link", (0, 0, 0), (-0.5, 0.5, -0.5, 0.5), 12),
            ("left_hand_base_link", (0.02541028, 0.045, 0.135), (0.93969, 0, 0, -0.34202), 12),
            ("right_hand_base_link", (-0.02541028, 0.045, 0.135), (0.93969, 0, 0, -0.34202), 12),
        ]
        camera_fields = []
        for name, (link, offset, rotation, focal) in zip(CAMERAS, mounts, strict=True):
            camera = CameraCfg(
                prim_path=f"{namespace}/Robot/{link}/{name}",
                height=480,
                width=640,
                data_types=["rgb"],
                update_period=0,
                offset=CameraCfg.OffsetCfg(pos=offset, rot=rotation, convention="ros"),
                spawn=sim.PinholeCameraCfg(focal_length=focal, horizontal_aperture=20, clipping_range=(0.025, 20)),
                renderer_cfg=IsaacRtxRendererCfg(),
            )
            setattr(cfg.scene, name, camera)
            camera_fields.append((name, CameraCfg, camera))
        cfg.observations = make_camera_observation_cfg(make_configclass("StoreCupsCameras", camera_fields)())
        cfg.actions = make_configclass(
            "StoreCupsActions",
            [
                (
                    "joints",
                    mdp.JointPositionActionCfg,
                    mdp.JointPositionActionCfg(
                        asset_name="robot", joint_names=list(JOINTS), preserve_order=True, use_default_offset=False
                    ),
                )
            ],
        )()
        cfg.events = make_configclass(
            "StoreCupsEvents", [("reset_layout", EventTermCfg, EventTermCfg(func=reset_layout, mode="reset"))]
        )()
        cfg.terminations = make_configclass(
            "StoreCupsTerminations",
            [
                ("success", TerminationTermCfg, TerminationTermCfg(func=SettledStack)),
                ("time_out", TerminationTermCfg, TerminationTermCfg(func=mdp.time_out, time_out=True)),
            ],
        )()
        return cfg if configure_scene is None else configure_scene(cfg)

    arena = IsaacLabArenaEnvironment(name="unitree_g1_dex1_storecups", scene=Scene(), env_cfg_callback=configure)
    builder = ArenaEnvBuilder(
        arena,
        ArenaEnvBuilderCfg(num_envs=1, seed=seed, device=device, solve_relations=False, language_instruction=PROMPT),
    )
    return builder.make_registered()
