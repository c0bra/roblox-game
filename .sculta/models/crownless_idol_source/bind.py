import math
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

root=Path(__file__).resolve().parents[1]
stage=Path(os.environ["IDOL_STAGE"])
sys.path.insert(0,str(Path(__file__).resolve().parent))
from fragments import fragment
import hit_reaction
collapse=np.load(stage/"collapse.npz")
pieces=list(collapse["names"])
centers=collapse["centers"]
surface=np.load(stage/"surface.npz")
parents={fragment(part):part.split("__")[0] for part in surface["names"]}
bpy.ops.wm.open_mainfile(filepath=str(stage/"layout.blend"))
scene=bpy.context.scene
mesh=bpy.data.objects["Crownless Idol"]
image=bpy.data.images.load(str(stage/"crownless_idol_albedo.jpg"))
image.colorspace_settings.name="sRGB"
image.pack()
for material in mesh.data.materials:
    shader=next(n for n in material.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
    tex=material.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image=image
    tex.location=shader.location-Vector((310,0))
    material.node_tree.links.new(tex.outputs["Color"],shader.inputs["Base Color"])
    material.node_tree.nodes.active=tex
    shader.inputs["Roughness"].default_value={"bronze":.48,"amethyst":.29,"basalt":.78,"stone":.83}[material.name]
    shader.inputs["Metallic"].default_value=.55 if material.name=="bronze" else .04
    if material.name=="amethyst":
        material.node_tree.links.new(tex.outputs["Color"],shader.inputs["Emission Color"])
        shader.inputs["Emission Strength"].default_value=.30
mesh.data.attributes.remove(mesh.data.attributes["reference_part"])
bpy.ops.export_scene.gltf(filepath=str(stage/"textured.glb"),export_animations=False)
leg_skin=hit_reaction.prepare_leg_skin(mesh)
subprocess.run([os.getenv("BONEDRY_BIN","bonedry"),"eval","--strict","--deny-warnings","--out",
                stage/"idol.mjcf",root/"crownless_idol_rig.bd"],check=True)
doc=ET.parse(stage/"idol.mjcf")
arm=bpy.data.armatures.new("Ceremonial hinges")
rig=bpy.data.objects.new("Crownless Idol Rig",arm)
scene.collection.objects.link(rig)
bpy.ops.object.select_all(action="DESELECT")
rig.select_set(True)
bpy.context.view_layer.objects.active=rig
bpy.ops.object.mode_set(mode="EDIT")
limits={}
def vec(el,key,default):
    return [float(x) for x in el.get(key,default).split()]

def assemble(body,parent=None,world=Matrix.Identity(4)):
    world=world @ Matrix.Translation(Vector(vec(body,"pos","0 0 0"))) @ Quaternion(vec(body,"quat","1 0 0 0")).to_matrix().to_4x4()
    joint=body.find("joint")
    anchor=world @ Vector(vec(joint,"pos","0 0 0") if joint is not None else (0,0,0))
    axis=world.to_3x3() @ Vector(vec(joint,"axis","1 0 0") if joint is not None else (1,0,0))
    bone=arm.edit_bones.new(body.get("name"))
    bone.head=anchor
    direction=Vector((0,0,.29))
    bone.tail=anchor+direction
    bone.align_roll(axis.cross(direction).normalized())
    assert bone.x_axis.dot(axis)>.9999
    if parent:bone.parent=parent
    if joint is not None:
        assert joint.get("type")=="hinge"
        lo,hi=vec(joint,"range","0 0")
        if doc.find("compiler").get("angle","degree")=="radian":
            lo,hi=math.degrees(lo),math.degrees(hi)
        limits[bone.name]=(lo,hi)
    for child in body.findall("body"):
        assemble(child,bone,world)
assemble(doc.find("worldbody/body"))
for name,center in zip(pieces,centers):
    bone=arm.edit_bones.new("Stone_"+name)
    bone.head=Vector(center)
    bone.tail=bone.head+Vector((0,.16,0))
    bone.parent=arm.edit_bones[parents[name]]
for name,(piece,_) in leg_skin.items():
    parent=arm.edit_bones["Stone_"+piece]
    bone=arm.edit_bones.new(name)
    bone.head=parent.head
    bone.tail=parent.tail
    bone.parent=parent
bpy.ops.object.mode_set(mode="OBJECT")
mesh.parent=rig
modifier=mesh.modifiers.new("Carved stone articulation","ARMATURE")
modifier.object=rig
assert all(abs(sum(g.weight for g in v.groups)-1)<1e-5 for v in mesh.data.vertices)
assert all(g.name in arm.bones for g in mesh.vertex_groups)
for name,(lo,hi) in limits.items():
    b=rig.pose.bones[name]
    b.lock_location=(True,True,True)
    b.lock_rotation=(False,True,True)
    constraint=b.constraints.new("LIMIT_ROTATION")
    constraint.name="Carved hinge travel"
    constraint.owner_space="LOCAL"
    constraint.use_limit_x=constraint.use_limit_y=constraint.use_limit_z=True
    constraint.min_x,constraint.max_x=map(math.radians,(lo,hi))
for b in rig.pose.bones:b.rotation_mode="QUATERNION" if b.name.startswith(("Stone_","Flex_")) else "XYZ"
scene.render.fps=24
timing={"Idle":(1,72),"IdolsEdict":(80,52),"HitReact_01":(142,hit_reaction.LAST),
        "HitReact_02":(176,hit_reaction.GUARD_LAST),"Death":(200,len(collapse["positions"])-1)}
attack=[(0,0,0,0,0,0,0),(10,-7,-15,-7,-11,-3,7),(21,-15,-61,-36,-43,-28,17),
        (24,-13,-59,-37,-40,-26,16),(27,23,-28,46,6,-17,-18),
        (34,19,-23,39,5,-14,-13),(43,5,-5,9,2,-3,-3),(52,0,0,0,0,0,0)]
def ease(keys,i):
    for a,b in zip(keys,keys[1:]):
        if i<=b[0]:
            t=(i-a[0])/(b[0]-a[0])
            t=t*t*(3-2*t)
            return [v+(w-v)*t for v,w in zip(a[1:],b[1:])]
    return keys[-1][1:]

rig.animation_data_create()
sample_indices=np.linspace(0,len(mesh.data.vertices)-1,177,dtype=int)
witness={}
observed={b.name:[] for b in rig.pose.bones}
def evaluated():
    bpy.context.view_layer.update()
    return mesh.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.vertices


for clip,(start,last) in timing.items():
    guard=clip=="HitReact_02"
    hit=guard or clip=="HitReact_01"
    action=bpy.data.actions.new(clip)
    rig.animation_data.action=action
    poses=[]
    for i in range(last+1):
        root_angle=0
        if clip=="Idle":
            phase=max(0,min(1,(i-1)/(last-2)))
            breath=.5-.5*math.cos(2*math.pi*phase)
            vals=[-2.8*breath,-7*breath,-5*breath,-4*breath,-3*breath,3.5*breath]
        elif clip=="IdolsEdict":
            vals=ease(attack,i)
        else:
            vals=[0,0,0,0,0,0]
        spine,high,high_elbow,low,low_elbow,head=vals
        angles={"Foundation":root_angle,"Spine":spine,"Reliquary":head}
        for side in ("L","R"):
            angles.update({f"{side}_High_Arm":high,f"{side}_High_Forearm":high_elbow,
                           f"{side}_Low_Arm":low,f"{side}_Low_Forearm":low_elbow})
        if hit:
            angles=hit_reaction.shoulders(i,guard)
        for name,value in angles.items():
            if name in limits:
                lo,hi=limits[name]
                assert lo-.001<=value<=hi+.001
            observed[name].append(value)
            b=rig.pose.bones[name]
            b.rotation_euler.x=math.radians(value)
            b.keyframe_insert(data_path="rotation_euler",index=0,frame=i+1,group=name)
        if hit or i in (0,last):
            body=hit_reaction.foundation(i,guard) if hit else Matrix.Identity(4)
            base=rig.pose.bones["Foundation"]
            bind=base.bone.matrix_local
            base.matrix_basis=bind.inverted() @ body @ bind
            base.keyframe_insert(data_path="location",frame=i+1,group=base.name)
            base.keyframe_insert(data_path="rotation_euler",frame=i+1,group=base.name)
            if hit:
                legs={side:hit_reaction.leg_transforms(side,i,body,guard) for side in ("L","R")}
            for name,(piece,segment) in leg_skin.items():
                helper=rig.pose.bones[name]
                bind=helper.bone.matrix_local
                delta=body.inverted() @ legs[piece[0]][segment] if hit else Matrix.Identity(4)
                helper.matrix_basis=bind.inverted() @ delta @ bind
                helper.keyframe_insert(data_path="location",frame=i+1,group=name)
                helper.keyframe_insert(data_path="rotation_quaternion",frame=i+1,group=name)
        if clip=="Death" or i in (0,last):
            for index,name in enumerate(pieces):
                stone=rig.pose.bones["Stone_"+name]
                stone.location=collapse["positions"][i,index]-centers[index] if clip=="Death" else (0,0,0)
                stone.rotation_quaternion=collapse["rotations"][i,index] if clip=="Death" else (1,0,0,0)
                stone.keyframe_insert(data_path="location",frame=i+1,group=stone.name)
                stone.keyframe_insert(data_path="rotation_quaternion",frame=i+1,group=stone.name)
        if guard:
            for name,delta in hit_reaction.guard_arms(i).items():
                stone=rig.pose.bones["Stone_"+name]
                bind=stone.bone.matrix_local
                stone.matrix_basis=bind.inverted() @ delta @ bind
                stone.keyframe_insert(data_path="location",frame=i+1,group=stone.name)
                stone.keyframe_insert(data_path="rotation_quaternion",frame=i+1,group=stone.name)
        verts=evaluated()
        poses.append([verts[k].co[:] for k in sample_indices])
    witness[clip]=np.array(poses)
    ad=rig.animation_data
    slot=ad.action_slot
    track=ad.nla_tracks.new()
    track.name=clip
    strip=track.strips.new(clip,start,action)
    strip.action_slot=slot
    strip.extrapolation="NOTHING"
    ad.action=None
    track.mute=True
    scene.timeline_markers.new(clip,frame=start)
np.savez(stage/"witness.npz",**witness)
print("AUTHORED DEGREES",{k:(round(min(v),2),round(max(v),2)) for k,v in observed.items() if v})
for track in ad.nla_tracks:track.mute=False
for name,i in [("Commit",21),("Impact",27),("Recovery",34)]:
    scene.timeline_markers.new(name,frame=timing["IdolsEdict"][0]+i)
scene.frame_start,scene.frame_end=1,sum(timing["Death"])
scene.frame_set(1)
rig["IdolsEdict_commit_seconds"]=21/24
rig["IdolsEdict_impact_seconds"]=27/24
rig["IdolsEdict_recovery_seconds"]=34/24
mesh.select_set(True)
bpy.ops.export_scene.gltf(filepath=str(root/"crownless_idol.glb"),use_selection=True,export_extras=True,
    export_skins=True,export_animation_mode="NLA_TRACKS",export_frame_range=False,export_anim_slide_to_zero=True,
    export_force_sampling=True)
for screen in bpy.data.screens:
    for area in screen.areas:
        if area.type=="VIEW_3D":
            space=area.spaces.active
            space.overlay.show_overlays=False
            space.shading.color_type="TEXTURE"
            space.region_3d.view_rotation=Vector((-.16,1,-.05)).to_track_quat("-Z","Y")
            space.region_3d.view_distance=10.6
            space.region_3d.view_location=(0,0,3.05)
bpy.context.preferences.filepaths.save_version=0
bpy.ops.wm.save_as_mainfile(filepath=str(root/"crownless_idol.blend"))
