import math
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import bpy
from mathutils import Vector


def coordinates(element: ET.Element, key: str) -> Vector:
    return Vector(tuple(float(v) for v in element.attrib[key].split()))


def mesh_bone(name: str) -> str:
    fields = name.split("_")
    if len(fields) < 3 or fields[1] not in {"fore", "middle", "hind", "outer"}:
        return "Body"
    side, leg, part = fields[:3]
    if part == "coxa":
        return "Body"
    segment = {"femur": "Femur", "knee": "Tibia", "tibia": "Tibia",
               "wrist": "Foot", "foot": "Foot", "palm": "Foot", "talon": "Foot", "pincer": "Foot"}[part]
    return f"{side}_{'middle' if leg == 'outer' else leg}_{segment}"


def main() -> None:
    root = Path(__file__).resolve().parent
    output = root / "crystal_beetle_bonedry"
    with TemporaryDirectory() as tmp:
        mjcf = Path(tmp) / "beetle.mjcf"
        subprocess.run([os.getenv("BONEDRY_BIN", "bonedry"), "eval", "--strict", "--deny-warnings",
                        "--out", str(mjcf), str(root / "crystal_beetle_rig.bd")], check=True)
        world = ET.parse(mjcf).getroot().find("worldbody")
    bpy.ops.wm.open_mainfile(filepath=str(root / "crystal_beetle_low_skinned.blend"))
    scene = bpy.context.scene
    meshes = [o for o in scene.objects if o.type == "MESH" and not any(
        c.name == "Preview studio" for c in o.users_collection)]
    assert len(meshes) == 78
    arm = bpy.data.armatures.new("Crystal beetle FK")
    rig = bpy.data.objects.new("Crystal Beetle Rig", arm)
    scene.collection.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    rig.show_in_front = True
    bpy.ops.object.mode_set(mode="EDIT")
    limits = {}
    def build(element: ET.Element, origin: Vector, parent: str = "") -> None:
        name = element.attrib["name"]
        pos = origin + coordinates(element, "pos")
        bone = arm.edit_bones.new(name)
        bone.head = pos
        children = element.findall("body")
        direction = coordinates(children[0], "pos") if children else Vector((0, -0.20, -0.06))
        joint = element.find("joint")
        if joint is None:
            bone.tail = pos + Vector((0, 0, 0.6))
        else:
            assert joint.attrib["type"] == "hinge" and coordinates(joint, "pos").length < 1e-6
            axis = coordinates(joint, "axis").normalized()
            direction -= direction.dot(axis) * axis
            bone.tail = pos + direction
            bone.align_roll(axis.cross(direction).normalized())
            assert bone.x_axis.dot(axis) > 0.9999
            limits[name] = tuple(float(x) for x in joint.attrib["range"].split())
        if parent:
            bone.parent = arm.edit_bones[parent]
        for child in children:
            build(child, pos, name)
    build(world.find("body"), Vector((0, 0, 0)))
    bpy.ops.object.mode_set(mode="OBJECT")

    for obj in meshes:
        target = mesh_bone(obj.name)
        assert target in arm.bones
        matrix = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = matrix
        if obj.data.users > 1:
            obj.data = obj.data.copy()
        group = obj.vertex_groups.new(name=target)
        group.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = next(o for o in meshes if o.name == "thorax")
    bpy.ops.object.join()
    beetle = bpy.context.object
    beetle.name = "Crystal Beetle"
    beetle.parent = rig
    modifier = beetle.modifiers.new("BoneDry rigid bind", "ARMATURE")
    modifier.object = rig
    assert sum(len(p.vertices)-2 for p in beetle.data.polygons) == 3580
    for name, (lo, hi) in limits.items():
        bone = rig.pose.bones[name]
        bone.rotation_mode = "XYZ"
        bone.lock_location = (True, True, True)
        bone.lock_scale = (True, True, True)
        bone.lock_rotation = (False, True, True)
        limit = bone.constraints.new("LIMIT_ROTATION")
        limit.name = "BoneDry hinge range"
        limit.owner_space = "LOCAL"
        limit.use_limit_x = limit.use_limit_y = limit.use_limit_z = True
        limit.min_x, limit.max_x = lo, hi
        side, leg, segment = name.split("_")
        sign = 1 if side == "R" else -1
        first = (side == "R") != (leg == "middle")
        angle = {"Femur": -sign*28, "Tibia": -30 if leg=="hind" else 35,
                 "Foot": 15 if leg=="hind" else -17}[segment]
        for frame, bend in [(1,0),(13,angle if first else 0),(25,0),(37,0 if first else angle),(49,0)]:
            bone.rotation_euler.x = math.radians(bend)
            bone.keyframe_insert(data_path="rotation_euler", index=0, frame=frame, group=name)
    rig.animation_data.action.name = "Tripod Flex"
    scene.render.fps = 24
    scene.frame_start, scene.frame_end = 1, 49
    scene.frame_set(1)
    bpy.ops.object.select_all(action="DESELECT")
    beetle.select_set(True)
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.gltf(filepath=str(output.with_suffix(".glb")), use_selection=True,
                              export_skins=True, export_animations=True, export_frame_range=True,
                              export_anim_slide_to_zero=True, export_force_sampling=True)
    beetle.select_set(False)
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.overlay.show_overlays = True
                area.spaces.active.overlay.show_floor = False
    bpy.ops.wm.save_as_mainfile(filepath=str(output.with_suffix(".blend")))

if __name__ == "__main__":
    main()
