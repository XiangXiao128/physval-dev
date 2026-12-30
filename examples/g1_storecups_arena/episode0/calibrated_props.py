# SPDX-License-Identifier: Apache-2.0
"""Original hollow tapered paper cup and wire holder, in metres. No external prop assets."""

import math
from pathlib import Path

CUP_HEIGHT = 0.072824880
RACK_FLOOR = 0.008
WIRE_RADIUS = 0.00273316
# Each loop starts at the +X foot and ends at the -X foot, in rack-local metres.
WIRE_CENTERLINES = {
    -1: (
        (0.03904486, -0.03521141, 0.008),
        (0.03625171, -0.03429188, 0.02033943),
        (0.03352722, -0.03341802, 0.0326534),
        (0.03094007, -0.03263553, 0.04491645),
        (0.02855894, -0.03199007, 0.05710313),
        (0.02645247, -0.03152733, 0.06918802),
        (0.02468306, -0.03129229, 0.08120587),
        (0.02329431, -0.03132784, 0.09337093),
        (0.02232634, -0.0316765, 0.10593071),
        (0.02114811, -0.0325603, 0.11832717),
        (0.0164303, -0.0349183, 0.12676016),
        (0.0067565, -0.03876018, 0.12942755),
        (-0.00471038, -0.04213677, 0.1295),
        (-0.01517182, -0.04323458, 0.12942755),
        (-0.02514496, -0.04157761, 0.12676016),
        (-0.0356173, -0.03725516, 0.11832717),
        (-0.04404186, -0.0326332, 0.10593071),
        (-0.04703791, -0.03054947, 0.09337093),
        (-0.04583716, -0.03061398, 0.08120587),
        (-0.04281165, -0.03163906, 0.06918802),
        (-0.04002455, -0.03259053, 0.05710313),
        (-0.03787483, -0.03326117, 0.04491645),
        (-0.03620346, -0.03372103, 0.0326534),
        (-0.03485098, -0.03404038, 0.02033943),
        (-0.03365794, -0.03428947, 0.008),
    ),
    1: (
        (0.03619268, 0.03249005, 0.008),
        (0.03188698, 0.03299651, 0.02029716),
        (0.02784199, 0.03343406, 0.03256787),
        (0.02431842, 0.03373378, 0.04478567),
        (0.02157699, 0.03382676, 0.05692412),
        (0.01987836, 0.03364411, 0.06895679),
        (0.01937335, 0.03315508, 0.08091668),
        (0.01986647, 0.03244926, 0.09302417),
        (0.02109419, 0.0316399, 0.10553643),
        (0.02181032, 0.03124853, 0.11797313),
        (0.01642455, 0.03359315, 0.12658833),
        (0.00244272, 0.0387066, 0.12938922),
        (-0.01435412, 0.04126883, 0.1295),
        (-0.02870045, 0.03751924, 0.12938922),
        (-0.04113592, 0.03235637, 0.12658833),
        (-0.05318811, 0.03196221, 0.11797313),
        (-0.0622873, 0.03472473, 0.10553643),
        (-0.06506128, 0.03616888, 0.09302417),
        (-0.06291104, 0.03610152, 0.08091668),
        (-0.05831215, 0.03529771, 0.06895679),
        (-0.05341285, 0.03442925, 0.05692412),
        (-0.04869601, 0.03364244, 0.04478567),
        (-0.04411619, 0.03291694, 0.03256787),
        (-0.0396277, 0.03223231, 0.02029716),
        (-0.03518488, 0.03156811, 0.008),
    ),
}


def build_props(directory: Path) -> tuple[Path, Path]:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    def make_stage(name: str, mass: float) -> tuple:
        stage = Usd.Stage.CreateNew(str(directory / f"{name}.usda"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Prop").GetPrim()
        stage.SetDefaultPrim(root)
        UsdPhysics.RigidBodyAPI.Apply(root)
        UsdPhysics.MassAPI.Apply(root).CreateMassAttr(mass)
        return stage, root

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
    cup, _ = make_stage("cup", 0.009)
    disk(cup, "Bottom", 0.033718520, 0.002, (0, 0, 0.001), paper)
    for index in range(24):
        points = []
        for z, radius in [(0, 0.033718520), (CUP_HEIGHT, 0.041559118)]:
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
    rack, _ = make_stage("rack", 0.22)
    disk(rack, "Foot", 0.056322741, RACK_FLOOR, (0, 0, RACK_FLOOR / 2), brown)
    for side, points in WIRE_CENTERLINES.items():
        path = [Gf.Vec3d(*point) for point in points]
        for index, (start, end) in enumerate(zip(path[:-1], path[1:], strict=True)):
            direction = end - start
            shape = disk(
                rack, f"Wire_{side + 1}_{index}", WIRE_RADIUS, direction.GetLength(), tuple((start + end) / 2), wire
            )
            rotation = Gf.Rotation(Gf.Vec3d(0, 0, 1), direction.GetNormalized())
            shape.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(rotation.GetQuat())
    rack.GetRootLayer().Save()
    return directory / "cup.usda", directory / "rack.usda"
