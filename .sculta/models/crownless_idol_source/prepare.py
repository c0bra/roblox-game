import json
import os
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parents[1]
stage = Path(os.environ["IDOL_STAGE"])
sys.path.insert(0, str(root))
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fragments import fragment
from export_beetle import Surface, hidden_faces, trim

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root/"crownless_idol_solids.glb"),merge_vertices=True)
objects = sorted((o for o in bpy.context.scene.objects if o.type=="MESH"),key=lambda o:o.name)
surfaces = [replace(Surface.read(o), group=fragment(o.name)) for o in objects]
for surface in surfaces:
    edges = Counter()
    volume = 0
    for tri in surface.triangles:
        a,b,c = tri
        volume += a.dot(b.cross(c))/6
        keys=[tuple(round(float(k),6) for k in p) for p in tri]
        edges.update(tuple(sorted((u,v))) for u,v in zip(keys,keys[1:]+keys[:1]))
    assert volume>0 and all(n==2 for n in edges.values()), (surface.obj.name, volume, Counter(edges.values()))
cuts=[(s.obj,hidden_faces(s,surfaces)) for s in surfaces]
variants={}
for obj,hidden in cuts:
    if hidden:
        trim(obj,hidden,variants)
bpy.ops.export_scene.gltf(filepath=str(stage/"clean.glb"),export_animations=False)
parts=sorted((o for o in bpy.context.scene.objects if o.type=="MESH"),key=lambda o:o.name)
names=[]
for index,obj in enumerate(parts):
    names.append(obj.name)
    if obj.data.users>1:
        obj.data=obj.data.copy()
    attr=obj.data.attributes.new("reference_part","INT","FACE")
    attr.data.foreach_set("value",np.full(len(obj.data.polygons),index,dtype=np.int32))
    group=obj.vertex_groups.new(name="Stone_"+fragment(obj.name))
    group.add(list(range(len(obj.data.vertices))),1,"REPLACE")
bpy.ops.object.select_all(action="DESELECT")
for obj in parts:
    obj.select_set(True)
bpy.context.view_layer.objects.active=parts[0]
bpy.ops.object.join()
obj=bpy.context.object
obj.name="Crownless Idol"
bpy.ops.object.transform_apply(location=True,rotation=True,scale=True)
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.smart_project(angle_limit=1.13,island_margin=.0025,margin_method="FRACTION",correct_aspect=False)
bpy.ops.object.mode_set(mode="OBJECT")
mesh=obj.data
mesh.calc_loop_triangles()
triangles=mesh.loop_triangles
uv=mesh.uv_layers.active.data
ids=mesh.attributes["reference_part"].data
np.savez(stage/"surface.npz",names=names,
         xyz=np.array([[mesh.vertices[i].co[:] for i in tri.vertices] for tri in triangles]),
         uv=np.array([[uv[i].uv[:] for i in tri.loops] for tri in triangles]),
         norms=np.array([[mesh.corner_normals[i].vector[:] for i in tri.loops] for tri in triangles]),
         ids=np.array([ids[tri.polygon_index].value for tri in triangles]))
bpy.ops.wm.save_as_mainfile(filepath=str(stage/"layout.blend"))
print("CLOSED SOLIDS",len(surfaces),"TRIMMED",sum(len(mask) for _,mask in cuts),"REMAINING",len(triangles))
