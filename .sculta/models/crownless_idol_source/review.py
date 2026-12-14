import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

root=Path(__file__).resolve().parents[1]
stage=Path(os.environ["IDOL_STAGE"])
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=str(root/"crownless_idol.glb"))
scene=bpy.context.scene
rig=next(o for o in scene.objects if o.type=="ARMATURE")
mesh=next(o for o in scene.objects if o.type=="MESH")
collapse=np.load(stage/"collapse.npz")
assert mesh.find_armature()==rig
assert all("Stone_"+name in rig.data.bones for name in collapse["names"])
assert all(abs(sum(g.weight for g in v.groups)-1)<1e-4 for v in mesh.data.vertices)
ad=rig.animation_data
tracks={t.name:t for t in ad.nla_tracks}
assert set(tracks)=={"Idle","IdolsEdict","HitReact_01","HitReact_02","Death"}
for t in tracks.values():t.mute=True
def play(clip):
    strip=tracks[clip].strips[0]
    ad.action=strip.action
    ad.action_slot=strip.action_slot
    scene.frame_set(0)

def world_points():
    obj=mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
    return [obj.matrix_world@v.co for v in obj.data.vertices]

proof=np.load(stage/"witness.npz")
play("Idle")
rest=np.array(world_points())
foot=np.where(rest[:,2]<.025)[0]
assert len(foot)>0
polygons={}
stone_vertices={}
def stone_for(v):
    owners=set()
    for g in v.groups:
        if g.weight<=0:continue
        b=rig.data.bones[mesh.vertex_groups[g.group].name]
        owners.add(b.parent.name if b.name.startswith("Flex_") else b.name)
    assert len(owners)==1
    return owners.pop()
for v in mesh.data.vertices:
    name=stone_for(v)
    stone_vertices.setdefault(name,[]).append(v.index)
for face in mesh.data.polygons:
    v=mesh.data.vertices[face.vertices[0]]
    name=stone_for(v)
    parent=rig.data.bones[name].parent.name
    polygons.setdefault(parent,[]).append(tuple(face.vertices))
def check_joints(points,clip,frame):
    trees={name:BVHTree.FromPolygons(points,faces,all_triangles=True) for name,faces in polygons.items()}
    for name,tree in trees.items():
        parent=rig.data.bones[name].parent
        if parent:
            assert tree.overlap(trees[parent.name]),(clip,frame,name,"open joint")
max_error=0
leg_seams={}
for side in ("L","R"):
    for limb in ("shin","knee","thigh"):
        for index in stone_vertices[f"Stone_{side}_{limb}"]:
            leg_seams.setdefault(tuple(rest[index].round(5)),{}).setdefault(limb,index)
seam_pairs=[list(indices.values()) for indices in leg_seams.values() if len(indices)>1]
assert len(seam_pairs)>=32
seams=np.asarray(seam_pairs)
for clip,poses in proof.items():
    hit_samples=[]
    play(clip)
    assert abs(ad.action.frame_range[0])<.001
    for frame,source in enumerate(poses):
        scene.frame_set(frame)
        pts=world_points()
        if (clip!="Death" or frame==0) and frame in {0,3,8,20,21,24,27,34,39,44,49,55,65,len(poses)-1}:
            check_joints(pts,clip,frame)
        tree=KDTree(len(pts))
        for k,p in enumerate(pts):tree.insert(p,k)
        tree.balance()
        err=max(tree.find(p)[2] for p in source)
        assert err<.001,(clip,frame,err)
        max_error=max(max_error,err)
        if clip in ("HitReact_01","HitReact_02"):
            actual=np.array(pts)
            for side in ("R","L"):
                indices=stone_vertices[f"Stone_{side}_foot"]
                delta=actual[indices]-rest[indices]
                assert np.ptp(delta,axis=0).max()<.001
                if side=="R" or clip=="HitReact_02":assert abs(delta).max()<.001
            assert np.linalg.norm(actual[seams[:,0]]-actual[seams[:,1]],axis=1).max()<.001
            assert actual[:,2].min()>-.001
            hit_samples.append(actual)
        elif clip!="Death":
            assert np.max(abs(np.array(pts)[foot]-rest[foot]))<.001
        else:
            assert abs(min(p.z for p in pts))<.001
            actual=np.asarray(pts)
            for index,name in enumerate(collapse["names"]):
                subset=stone_vertices["Stone_"+name]
                center=collapse["centers"][index]
                rot=np.array(Quaternion(collapse["rotations"][frame,index]).to_matrix())
                expected=(rest[subset]-center)@rot.T+collapse["positions"][frame,index]
                assert np.max(np.abs(expected-actual[subset]))<.001,(name,frame)
    if clip=="Idle":
        assert np.max(abs(rest-np.array(pts)))<.0001
        for seam in (1,len(poses)-2):
            scene.frame_set(seam)
            assert np.max(abs(rest-np.array(world_points())))<.0001
    if clip in ("HitReact_01","HitReact_02"):
        motion=np.array(hit_samples)-rest
        drop=-motion[:,stone_vertices["Stone_pelvis"],2].mean(axis=1).min()
        if clip=="HitReact_01":
            swing=motion[:,stone_vertices["Stone_L_foot"]].mean(axis=1)
            assert swing[:,2].max()>.28 and swing[:,0].max()>.60
            assert np.max(abs(swing[9:16]-swing[9]))<.001 and abs(swing[9,2])<.001
        else:
            peak=hit_samples[7]
            fault=peak[stone_vertices["Stone_amethyst_fault"]].mean(axis=0)
            hand=stone_vertices["Stone_L_High_Forearm"]
            hand=[j for j in hand if rest[j,0]>1.85]
            closest=np.linalg.norm(peak[hand]-fault,axis=1).min()
            assert drop>.4 and closest<.95,(drop,closest)
            print("GUARD distance to fault",closest,flush=True)
        assert np.max(abs(motion[-1]))<.001
        for side in ("L","R"):
            knee=motion[:,stone_vertices[f"Stone_{side}_knee"]].mean(axis=1)
            assert np.linalg.norm(knee,axis=1).max()>.25
        print(clip,"pelvis drop",drop,flush=True)
    if clip=="Death":
        bounds=actual.max(0)-actual.min(0)
        assert bounds[2]<1.8 and np.linalg.norm(actual.mean(0)[:2]-rest.mean(0)[:2])<1
        scene.frame_set(len(poses)-8)
        assert np.max(np.abs(actual-np.array(world_points())))<.0001
        play("Idle")
        assert np.max(abs(np.array(world_points())-rest))<.0001
        print("RUBBLE width, depth, height",bounds,flush=True)
play("IdolsEdict")
scene.frame_set(21)
play("HitReact_01")
assert np.max(abs(np.array(world_points())-rest))<.0001
scene.frame_set(5)
play("HitReact_02")
assert np.max(abs(np.array(world_points())-rest))<.0001
scene.frame_set(7)
play("Death")
assert np.max(abs(np.array(world_points())-rest))<.0001
print("PLAYBACK matched all frames, max sampled surface error (m)",max_error,flush=True)
if "--check-only" in sys.argv:
    sys.exit(0)

def aim(obj,target):
    obj.rotation_euler=(Vector(target)-obj.location).to_track_quat("-Z","Y").to_euler()
def material(name,color):
    m=bpy.data.materials.new(name)
    m.use_nodes=True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value=(*color,1)
    return m
def block(name,location,size,mat,chamfer=0):
    bpy.ops.mesh.primitive_cube_add(size=1,location=location)
    obj=bpy.context.object
    obj.name=name
    obj.dimensions=size
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    obj.data.materials.append(mat)
    if chamfer:
        b=obj.modifiers.new("Eased edges","BEVEL")
        b.width=chamfer
        b.segments=1
    return obj
def light(location,energy,size,color):
    bpy.ops.object.light_add(type="AREA",location=location)
    obj=bpy.context.object
    obj.data.energy=energy
    obj.data.shape="DISK"
    obj.data.size=size
    obj.data.color=color
    aim(obj,(0,0,3.1))
slate=material("Slate",(.039,.046,.061))
trim=material("Cover coping",(.14,.145,.16))
floor=block("Studio floor",(0,0,-.145),(2000,2000,.28),slate)
scene.world=bpy.data.worlds.new("Studio")
scene.world.use_nodes=True
bg=scene.world.node_tree.nodes["Background"]
bg.inputs[0].default_value=(.22,.24,.31,1)
bg.inputs[1].default_value=.55
light((-4,-5.6,8.4),890,5,(1,.91,.79))
light((4,-4,6.3),510,4,(.79,.87,1))
light((1.4,3.8,8.1),1300,3,(.95,.79,.64))
bpy.ops.object.camera_add()
camera=bpy.context.object
camera.data.clip_end=2400
scene.camera=camera
scene.render.engine="CYCLES"
scene.cycles.samples=18
scene.cycles.use_denoising=True
scene.render.image_settings.file_format="PNG"
scene.render.resolution_percentage=100
def render(name):
    scene.render.filepath=str(stage/(name+".png"))
    repeat_hit="--redo-hit" in sys.argv and name.startswith(("recoil-","guard-","HitReact"))
    if "--resume" in sys.argv and not repeat_hit and Path(scene.render.filepath).is_file():
        return
    bpy.ops.render.render(write_still=True)

play("Idle")
scene.render.resolution_x,scene.render.resolution_y=720,840
camera.data.type="ORTHO"
camera.data.ortho_scale=7.04
for name,pos in [("front",(0,-15,4.1)),("profile",(15,-.4,3.95)),
                 ("three_quarter",(-6,-13,4.65)),("rear",(2.2,14,4.2)),("right",(-15,-.4,3.95))]:
    camera.location=pos
    aim(camera,(0,-.1,3.04))
    render(name)
floor.hide_render=True
camera.location=(-5,-8,-5)
aim(camera,(0,0,3))
render("underside")
floor.hide_render=False
if "--stills" in sys.argv:
    sys.exit(0)
camera.location=(-2.8,-13,4.9)
aim(camera,(.22,0,2.92))
camera.data.ortho_scale=7.65
scene.render.resolution_x,scene.render.resolution_y=504,576
scene.cycles.samples=8
for clip,prefix in [("HitReact_01","recoil"),("HitReact_02","guard")]:
    play(clip)
    for frame in range(len(proof[clip])):
        scene.frame_set(frame)
        render(f"{prefix}-{frame:03}")
camera.location=(-4.5,-12,7.3)
aim(camera,(-.43,0,2.70))
camera.data.ortho_scale=7.7
scene.render.resolution_x,scene.render.resolution_y=688,640
scene.cycles.samples=8
play("Death")
for frame in range(len(proof["Death"])):
    scene.frame_set(frame)
    render(f"collapse-{frame:03}")
for x,w in [(-2.45,3.05),(2.35,2.45)]:
    block("Arena cover",(x,-6,.67),(w,.66,1.34),slate,.055)
    block("Capstone",(x,-6,1.31),(w+.12,.78,.17),trim,.042)
for x in (-5,5):
    for i in range(7):
        block("Courtyard edge",(x,i*2.2-3,.12),(.37,2.12,.24),trim,.026)
temple=material("Distant temple",(.076,.079,.105))
block("Temple wall",(0,13,7.5),(60,1,15),temple)
for x in (-9,-6,-3.8,3.8,6,9):
    block("Pier",(x,11.9,4),(.9,1.4,8),temple,.09)
    block("Plinth",(x,11.7,.48),(1.3,1.8,.96),slate,.09)
    block("Capital",(x,11.8,7.7),(1.25,1.7,.46),temple,.06)
camera.data.type="PERSP"
camera.data.sensor_fit="VERTICAL"
camera.data.lens=camera.data.sensor_height/(2*math.tan(math.radians(40)/2))
camera.location=(-2.7,-14.4,2.35)
aim(camera,(0,-.5,2.77))
scene.render.resolution_x,scene.render.resolution_y=432,576
scene.cycles.samples=5
for clip,poses in proof.items():
    play(clip)
    for frame in range(len(poses)):
        scene.frame_set(frame)
        render(f"{clip}-{frame:03}")
