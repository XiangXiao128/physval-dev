# SPDX-License-Identifier: Apache-2.0
"""Original hollow tapered paper cup and wire holder, in metres. No external prop assets."""

from collections.abc import Mapping, Sequence
from itertools import pairwise
import math
from pathlib import Path

from .task import CUP_HEIGHT, RACK_FLOOR

Point = tuple[float, float, float]


def _standard_wire_centerlines() -> dict[int, list[Point]]:
    paths = {}
    for side in (-1, 1):
        y = side * 0.043
        top = RACK_FLOOR + 0.094
        path = [(0.018, y, RACK_FLOOR)]
        for step in range(9):
            angle = math.pi * step / 8
            path.append((0.018 * math.cos(angle), y, top + 0.018 * math.sin(angle)))
        path.append((-0.018, y, RACK_FLOOR))
        paths[side] = path
    return paths


def build_props(
    directory: Path,
    *,
    cup_height: float = CUP_HEIGHT,
    bottom_radius: float = 0.025,
    rim_radius: float = 0.037,
    rack_radius: float = 0.055,
    wire_radius: float = 0.0028,
    wire_centerlines: Mapping[int, Sequence[Point]] | None = None,
) -> tuple[Path, Path]:
    """Write cup.usda and rack.usda; each wire path runs between the two feet of one U."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    def make_stage(name: str, mass: float) -> Usd.Stage:
        stage = Usd.Stage.CreateNew(str(directory / f"{name}.usda"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Prop").GetPrim()
        stage.SetDefaultPrim(root)
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
        return stage

    def finish_shape(shape: object, color: tuple) -> None:
        shape.CreateDisplayColorAttr([color])
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        # Conservative contact margin for the millimetre-scale nesting clearance.
        from pxr import Sdf

        prim.AddAppliedSchema("PhysxCollisionAPI")
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.001)
        prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)

    def disk(stage: object, name: str, radius: float, height: float, xyz: tuple, color: tuple) -> UsdGeom.Cylinder:
        shape = UsdGeom.Cylinder.Define(stage, f"/Prop/{name}")
        shape.CreateAxisAttr("Z")
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(height)
        shape.AddTranslateOp().Set(xyz)
        finish_shape(shape, color)
        return shape

    brown, wire, paper = (0.31, 0.16, 0.08), (0.09, 0.08, 0.07), (0.85, 0.66, 0.40)
    directory.mkdir(parents=True, exist_ok=True)
    cup = make_stage("cup", 0.009)
    disk(cup, "Bottom", bottom_radius, 0.002, (0, 0, 0.001), paper)
    for index in range(24):
        points = []
        for z, radius in [(0, bottom_radius), (cup_height, rim_radius)]:
            for r in (radius - 0.0018, radius):
                for i in (index, index + 1):
                    angle = i * math.tau / 24
                    points.append(Gf.Vec3f(r * math.cos(angle), r * math.sin(angle), z))
        mesh = UsdGeom.Mesh.Define(cup, f"/Prop/Wall_{index}")
        mesh.CreatePointsAttr(points)
        mesh.CreateFaceVertexCountsAttr([4] * 6)
        mesh.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        finish_shape(mesh, paper)
        liner = (0.95, 0.92, 0.84)
        mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.uniform).Set([paper, liner, liner, paper, paper, paper])
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    cup.GetRootLayer().Save()
    rack = make_stage("rack", 0.22)
    disk(rack, "Foot", rack_radius, RACK_FLOOR, (0, 0, RACK_FLOOR / 2), brown)
    if wire_centerlines is None:
        wire_centerlines = _standard_wire_centerlines()
    for side, points in wire_centerlines.items():
        path = [Gf.Vec3d(*point) for point in points]
        for index, (start, end) in enumerate(pairwise(path)):
            direction = end - start
            shape = disk(
                rack, f"Wire_{side + 1}_{index}", wire_radius, direction.GetLength(), tuple((start + end) / 2), wire
            )
            rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction.GetNormalized())
            shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    rack.GetRootLayer().Save()
    return directory / "cup.usda", directory / "rack.usda"
