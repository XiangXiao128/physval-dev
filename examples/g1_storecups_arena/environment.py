# SPDX-License-Identifier: Apache-2.0
"""Build one StoreCups PhysX environment after launching the Arena 0.4 simulation app."""

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from typing import Any

import numpy as np

from . import task
from .episode0 import profile
from .fetch_robot import ROBOT
from .episode0.layouts import DEFAULT_LAYOUT, OBJECTS, make_plan
from .task import BODY_START, CAMERAS, JOINTS, PROMPT, SETTLE_STEPS, to_robot

TIPS = tuple(f"{side}_hand_Link{i}_3" for side in ("left", "right") for i in (1, 2))


def reset_and_refresh(env: Any, ids: list[int], state: np.ndarray, seed: int) -> None:
    import torch

    base = env.unwrapped
    scene = base.scene
    robot = scene["robot"]

    def physical_state() -> tuple:
        return (
            robot.data.joint_pos.torch[0, ids].clone(),
            *(scene[name].data.root_link_pose_w.torch[0].clone() for name in OBJECTS),
        )

    base.storecups_seed = seed
    env.reset(seed=seed)
    initial = physical_state()
    hold = torch.as_tensor(task.to_robot(state)[None], device=base.device)
    _, _, terminated, truncated, _ = env.step(hold)
    if terminated.item() or (truncated.item() and base.max_episode_length > 1):
        raise RuntimeError("Unexpected termination during camera warmup")
    env.reset(seed=seed)
    tick = base.sim.get_physics_step_count()
    scene.write_data_to_sim()
    base.sim.forward()
    for _ in range(4):
        base.sim.render()
        for name in task.CAMERAS:
            scene[name].update(0.0, force_recompute=True)
    if base.sim.get_physics_step_count() != tick or not all(
        torch.equal(a, b) for a, b in zip(initial, physical_state(), strict=True)
    ):
        raise RuntimeError("Camera warmup changed the reset state")


class _StackHistory:
    def __init__(self) -> None:
        self.previous: np.ndarray | None = None
        self.count = 0

    def observe(self, poses: np.ndarray, tips: np.ndarray, dt: float) -> bool:
        stable = task.three_cup_stack(poses, self.previous, tips, dt=dt)
        self.previous = poses.copy()
        self.count = self.count + 1 if stable else 0
        return self.count >= SETTLE_STEPS


def _default_xy(seed: int) -> list:
    return make_plan(DEFAULT_LAYOUT, seed, 1)["episodes"][0]["start_xy"]


def _four_object_xy(xy: Sequence, cup_c_xy: Sequence[float]) -> list:
    coordinates = np.asarray(xy, dtype=float)
    if coordinates.shape == (3, 2):
        coordinates = np.insert(coordinates, 2, cup_c_xy, axis=0)
    if coordinates.shape != (4, 2) or not np.isfinite(coordinates).all():
        raise ValueError("Expected finite XY rows for cup A, B, C and rack, or legacy A, B and rack")
    return coordinates.tolist()


def _finish_scene(
    cfg: Any,
    configure_scene: Callable[[Any], Any],
    cup_c_xy: Sequence[float],
    table_z: float,
    override_table_z: bool,
    terminate_on_success: bool,
) -> Any:
    cfg = configure_scene(cfg)
    if not hasattr(cfg.scene, "cup_c"):
        cfg.scene.cup_c = deepcopy(cfg.scene.cup_a)
        cfg.scene.cup_c.prim_path = "{ENV_REGEX_NS}/cup_c"
    cfg.scene.cup_c.init_state.pos = (*cup_c_xy, table_z + 0.001)
    if override_table_z:
        table = cfg.scene.table
        table.init_state.pos = (*table.init_state.pos[:2], table_z - table.spawn.size[2] / 2)
    for name in OBJECTS:
        getattr(cfg.scene, name).spawn.activate_contact_sensors = True
    if not terminate_on_success:
        cfg.terminations.success = None
    return cfg


@contextmanager
def arena_environment(robot: Path, seed: int, device: str, seconds: float, **scene: Any) -> Iterator[Any]:
    """Own the Kit session, generated assets and environment for one simulator invocation."""
    from isaaclab.app import AppLauncher

    launcher = AppLauncher(headless=True, enable_cameras=True, device=device)
    try:
        with TemporaryDirectory(prefix="storecups-") as generated:
            with closing(build_env(robot, Path(generated), seed, device, seconds, **scene)) as env:
                yield env
    except BaseException:
        # Kit may exit during close; emit the original error and preserve the failure status.
        traceback.print_exc()
        launcher.app.close(exit_code=1)
        raise
    else:
        launcher.app.close()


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
    terminate_on_success: bool = True,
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
    calibration = profile.load_layout()
    layout_for_seed = _default_xy if layout_for_seed is None else layout_for_seed
    props_builder = profile.build_props if props_builder is None else props_builder
    configure_scene = profile.configure if configure_scene is None else configure_scene
    override_table_z = table_z is not None and table_z != calibration["table_z"]
    table_z = calibration["table_z"] if table_z is None else table_z
    if not np.isfinite(table_z):
        raise ValueError("table_z must be finite")
    start = profile.START_STATE if start is None else start
    if body_start is None:
        body_start = dict(zip(BODY_START, profile.START_LOWER, strict=True))
    cup, rack = props_builder(generated.resolve())
    namespace = "{ENV_REGEX_NS}"
    defaults = dict(body_start) | dict(zip(JOINTS, map(float, to_robot(start)), strict=True))

    def coordinates(episode_seed: int) -> list:
        return _four_object_xy(layout_for_seed(episode_seed), calibration["cup_c_xy"])

    def reset_layout(env: Any, env_ids: Any) -> None:
        mdp.reset_scene_to_default(env, env_ids, reset_joint_targets=True)
        coords = coordinates(getattr(env, "storecups_seed", seed))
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
            self.history = _StackHistory()

        def reset(self, env_ids: Any = None) -> None:
            if env_ids is None or isinstance(env_ids, slice) or len(env_ids):
                self.history = _StackHistory()

        def __call__(self, env: Any) -> Any:
            bodies = [env.scene[name].data for name in OBJECTS]
            poses = torch.stack([body.root_link_pose_w.torch[0] for body in bodies]).cpu().numpy()
            tips = env.scene["robot"].data.body_pos_w.torch[0, self.tip_ids].cpu().numpy()
            if override_table_z:
                # Score the custom table in the same vertical frame as the calibrated geometry.
                dz = calibration["table_z"] - table_z
                poses[:, 2] += dz
                tips = tips + [0.0, 0.0, dz]
            success = self.history.observe(poses, tips, env.step_dt)
            return torch.tensor([success], device=env.device)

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
        initial = dict(zip(OBJECTS, coordinates(seed), strict=True))
        # Keep actor creation order identical to the calibrated episode-0 replay.
        for name in ("cup_a", "cup_b", "rack"):
            xy = initial[name]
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
        return _finish_scene(cfg, configure_scene, initial["cup_c"], table_z, override_table_z, terminate_on_success)

    arena = IsaacLabArenaEnvironment(name="unitree_g1_dex1_storecups", scene=Scene(), env_cfg_callback=configure)
    builder = ArenaEnvBuilder(
        arena,
        ArenaEnvBuilderCfg(num_envs=1, seed=seed, device=device, solve_relations=False, language_instruction=PROMPT),
    )
    return builder.make_registered()
