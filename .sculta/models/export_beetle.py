import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree


def rigid_group(name: str) -> str:
    words = name.split("_")
    if len(words) < 3 or words[1] not in {"fore", "hind", "middle", "outer"}:
        return "body"
    side, leg, part = words[:3]
    if part == "coxa":
        return "body"
    if part in {"foot", "talon", "palm", "pincer"}:
        return f"{side}_{leg}_foot"
    return name


@dataclass(frozen=True)
class Surface:
    obj: bpy.types.Object
    tree: BVHTree
    triangles: list[tuple[Vector, ...]]
    group: str
    lower: Vector
    upper: Vector

    @classmethod
    def read(cls, obj: bpy.types.Object) -> "Surface":
        vertices = [obj.matrix_world @ v.co for v in obj.data.vertices]
        polygons = [tuple(p.vertices) for p in obj.data.polygons]
        if any(len(p) != 3 for p in polygons):
            raise RuntimeError(f"Sculta export contains a non-triangle in {obj.name}")
        tree = BVHTree.FromPolygons(vertices, polygons, all_triangles=True)
        return cls(
            obj, tree, [tuple(vertices[i] for i in p) for p in polygons],
            rigid_group(obj.name),
            Vector(tuple(min(p[i] for p in vertices) for i in range(3))),
            Vector(tuple(max(p[i] for p in vertices) for i in range(3))),
        )

    def contains(self, point: Vector) -> bool:
        # This is queried only for complete triangles disjoint from the boundary.
        if any(point[i] <= self.lower[i] or point[i] >= self.upper[i] for i in range(3)):
            return False
        position, normal, _, distance = self.tree.find_nearest(point)
        return distance > 1e-6 and (point - position).dot(normal) < -1e-7


def hidden_faces(part: Surface, surfaces: list[Surface]) -> set[int]:
    hidden: set[int] = set()
    for host in surfaces:
        if host is part or part.group != host.group:
            continue
        if any(part.upper[i] <= host.lower[i] or part.lower[i] >= host.upper[i] for i in range(3)):
            continue
        crossing = {i for i, _ in part.tree.overlap(host.tree)}
        for i, tri in enumerate(part.triangles):
            if i not in hidden and i not in crossing and host.contains((tri[0] + tri[1] + tri[2]) / 3):
                hidden.add(i)

    # Inside a joint ball's inscribed sphere, end caps stay covered through rotation.
    words = part.obj.name.split("_")
    joints = {"femur": ("coxa", "knee"), "tibia": ("knee", "wrist"),
              "foot": ("wrist",), "palm": ("wrist",)}
    if len(words) == 3 and words[2] in joints:
        prefix = f"{words[0]}_{'middle' if words[1] == 'outer' else words[1]}_"
        for joint in joints[words[2]]:
            ball = next(s for s in surfaces if s.obj.name == prefix + joint)
            center = (ball.lower + ball.upper) / 2
            radius = ball.tree.find_nearest(center)[3] - 1e-5
            hidden.update(i for i, tri in enumerate(part.triangles)
                          if all((v - center).length < radius for v in tri))
    return hidden


def trim(
    obj: bpy.types.Object,
    hidden: set[int],
    variants: dict[tuple[bpy.types.Mesh, frozenset[int]], bpy.types.Mesh],
) -> None:
    original = obj.data
    if len(hidden) == len(original.polygons):
        bpy.data.objects.remove(obj, do_unlink=True)
        return
    key = (original, frozenset(hidden))
    if key in variants:
        obj.data = variants[key]
        return
    faces = [p for p in original.polygons if p.index not in hidden]
    used = sorted({v for p in faces for v in p.vertices})
    indices = {old: new for new, old in enumerate(used)}
    mesh = bpy.data.meshes.new(obj.name + "_trimmed")
    mesh.from_pydata([original.vertices[v].co for v in used], [],
                     [[indices[v] for v in p.vertices] for p in faces])
    for mat in original.materials:
        mesh.materials.append(mat)
    for p, source in zip(mesh.polygons, faces, strict=True):
        p.material_index = source.material_index
        p.use_smooth = True
    mesh.normals_split_custom_set([original.corner_normals[i].vector
                                   for p in faces for i in p.loop_indices])
    variants[key] = mesh
    obj.data = mesh


def main() -> None:
    root = Path(__file__).resolve().parent
    source = root / "crystal_beetle_low.sculta"
    with TemporaryDirectory() as scratch:
        solids = Path(scratch) / "solids.glb"
        subprocess.run([root.parent / "node_modules/.bin/sculta", "eval", "--strict",
                        "--scene", "--out", solids, source], check=True, stdout=subprocess.DEVNULL)
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.gltf(filepath=str(solids))
        surfaces = [Surface.read(o) for o in bpy.context.scene.objects if o.type == "MESH"]
        cuts = [(s.obj, hidden_faces(s, surfaces)) for s in surfaces]
        variants: dict[tuple[bpy.types.Mesh, frozenset[int]], bpy.types.Mesh] = {}
        for obj, hidden in cuts:
            if hidden:
                trim(obj, hidden, variants)
        staged = root / ".crystal_beetle_low.staging.glb"
        bpy.ops.export_scene.gltf(filepath=str(staged), export_animations=False, export_yup=True)
        staged.replace(source.with_suffix(".glb"))
        print("Enclosed triangles trimmed:", sum(len(hidden) for _, hidden in cuts))


if __name__ == "__main__":
    main()
