# SPDX-License-Identifier: Apache-2.0
"""Bind the episode 0 contact interfaces to the rack's generated collision shapes."""

import math
from pathlib import Path


def apply(path: Path, preset: str = "lowdrag", mass_kg: float = 0, patch_mm: float = 2) -> dict:
    """A zero mass selects the documented wood/steel density estimate."""
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    if preset != "lowdrag" or mass_kg < 0 or patch_mm < 0:
        raise ValueError("Expected lowdrag contact parameters and nonnegative mass and patch radius")
    stage = Usd.Stage.Open(str(path.resolve()))
    rack = stage.GetDefaultPrim()
    foot = rack.GetChild("Foot")
    wires = [prim for prim in rack.GetChildren() if prim.GetName().startswith("Wire_")]
    if not foot or len(wires) != 48:
        raise ValueError("Expected an episode 0 rack with one wood disk and 48 steel segments")

    def volume(prim: Usd.Prim) -> float:
        cylinder = UsdGeom.Cylinder(prim)
        return math.pi * cylinder.GetRadiusAttr().Get() ** 2 * cylinder.GetHeightAttr().Get()

    wood_volume = volume(foot)
    steel_volume = sum(volume(wire) for wire in wires)
    mass = mass_kg or (680 * wood_volume + 7850 * steel_volume)
    original = UsdPhysics.MassAPI(rack).GetMassAttr().Get()
    UsdPhysics.MassAPI.Apply(rack).CreateMassAttr(mass)
    interfaces = [
        ("WoodContact", [foot], 0.16, 0.12, "min"),
        ("WireContact", wires, 1.2, 1.0, "max"),
    ]
    for name, shapes, static, dynamic, combine in interfaces:
        material = UsdShade.Material.Define(stage, rack.GetPath().AppendChild(name))
        prim = material.GetPrim()
        physics = UsdPhysics.MaterialAPI.Apply(prim)
        physics.CreateStaticFrictionAttr(static)
        physics.CreateDynamicFrictionAttr(dynamic)
        prim.AddAppliedSchema("PhysxMaterialAPI")
        prim.CreateAttribute("physxMaterial:frictionCombineMode", Sdf.ValueTypeNames.Token).Set(combine)
        for shape in shapes:
            UsdShade.MaterialBindingAPI.Apply(shape).Bind(material, materialPurpose="physics")
    for wire in wires:
        for attr in ("torsionalPatchRadius", "minTorsionalPatchRadius"):
            wire.CreateAttribute(f"physxCollision:{attr}", Sdf.ValueTypeNames.Float).Set(patch_mm * 0.001)
    stage.GetRootLayer().Save()
    return {
        "profile": preset,
        "patch_mm": patch_mm,
        "mass_kg": mass,
        "original_kg": original,
        "wood_volume": wood_volume,
        "steel_volume": steel_volume,
        "coefficients": [0.16, 0.12, 1.2, 1.0],
    }
