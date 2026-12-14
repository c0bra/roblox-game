import math
import os
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fragments import fragment

stage=Path(os.environ["IDOL_STAGE"])
surface=np.load(stage/"surface.npz")
labels=np.array([fragment(name) for name in surface["names"]])[surface["ids"]]
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
scene.render.fps=24
scene.gravity=(0,0,-14.8)

def release(name):
    if name=="amethyst_fault":return 5
    if "lintel" in name:return {"R_lintel_outer":8,"R_lintel_inner":14,"L_lintel_base":17,"L_lintel_cap":19}[name]
    if name.startswith("crown_"):return [20,22,18,21,17,16,19][int(name[-2:])]
    if name.endswith("buttress"):return 16 if name.startswith("R") else 19
    if name in ("pelvis","abdomen","chest","jaw"):return {"pelvis":13,"abdomen":14,"chest":17,"jaw":19}[name]
    side,segment,*rest=name.split("_")
    return {"shin":8,"knee":10,"thigh":12,"High":12,"Low":11}[segment]+(3 if side=="L" else 0)+int("Forearm" in rest)

def proxy(name,points):
    hull=bmesh.new()
    for p in points:hull.verts.new(p)
    result=bmesh.ops.convex_hull(hull,input=list(hull.verts))
    bmesh.ops.delete(hull,geom=list(set(result["geom_interior"]+result["geom_unused"])),context="VERTS")
    volume=abs(hull.calc_volume())
    center=sum((v.co for v in hull.verts),Vector())/len(hull.verts)
    for v in hull.verts:v.co=(v.co-center)*.945
    geometry=bpy.data.meshes.new(name)
    hull.to_mesh(geometry)
    hull.free()
    obj=bpy.data.objects.new(name,geometry)
    scene.collection.objects.link(obj)
    obj.location=center
    bpy.context.view_layer.objects.active=obj
    bpy.ops.rigidbody.object_add()
    rb=obj.rigid_body
    rb.collision_shape="CONVEX_HULL"
    rb.use_margin=True
    rb.collision_margin=.004
    rb.friction=.95
    rb.restitution=.035
    rb.linear_damping=.80
    rb.angular_damping=.84
    rb.mass=max(2,min(volume*55,20))
    rb.use_deactivation=True
    rb.deactivate_linear_velocity=.12
    rb.deactivate_angular_velocity=.16
    return obj,center

def opening(name,center,frame,end,index):
    sign=1 if center.x>0 else -1
    t=max(0,(frame-1)/(end-1))
    sag=max(0,frame-9)/24
    translation=Vector((-.10*sag,0,-3.25*sag*sag))
    turn=Vector((.05*sign,.08*sign,-.035*sign))
    if name.endswith(("_shin","_knee","_thigh")):
        spread={"shin":.12,"knee":.16,"thigh":.07}[name.split("_")[1]]
        translation+=Vector((sign*spread,(-1 if "knee" in name else 1)*.095,0))*t*t
        turn=Vector((-.26 if "knee" in name else .15,.26*sign,.06*sign))
    elif "crown" in name:
        radial=Vector((center.x,.22*math.sin(index*2.6),center.z-5.37)).normalized()
        translation+=.15*t*t*radial
        turn=Vector((.12*math.sin(index),-.17*sign,.12*math.cos(index)))
    elif "lintel" in name or "amethyst" in name:
        translation+=Vector((.075*sign,-.035,0))*t*t
        turn=Vector((.07,sign*.16,-sign*.10))
    elif "Arm" in name or "Forearm" in name:
        translation+=Vector((sign*.08,-.07,0))*t*t
        turn=Vector((.14,sign*.11,sign*.12))
    obj_rotation=Euler(tuple(v*t*t for v in turn))
    return center+translation,obj_rotation

bpy.ops.mesh.primitive_cube_add(size=1,location=(0,0,-.126))
floor=bpy.context.object
floor.dimensions=(40,40,.25)
bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
bpy.ops.rigidbody.object_add()
floor.rigid_body.type="PASSIVE"
floor.rigid_body.collision_shape="BOX"
floor.rigid_body.friction=.93
world=scene.rigidbody_world
world.substeps_per_frame=12
world.solver_iterations=30
world.use_split_impulse=True
world.point_cache.frame_start=1
world.point_cache.frame_end=175
names=sorted(set(labels))
objects=[]
centers=[]
rest_points=[]
for i,name in enumerate(names):
    points=np.unique(surface["xyz"][labels==name].reshape(-1,3).round(6),axis=0)
    obj,center=proxy(name,points)
    centers.append(center[:])
    rest_points.append(points-np.array(center))
    objects.append(obj)
    if name.endswith("_foot"):
        obj.rigid_body.type="PASSIVE"
        continue
    end=release(name)
    obj.rigid_body.kinematic=True
    obj.keyframe_insert(data_path="rigid_body.kinematic",frame=1)
    for f in range(1,end+1):
        loc,rot=opening(name,center,f,end,i)
        obj.location=loc
        obj.rotation_euler=rot
        obj.keyframe_insert(data_path="location",frame=f)
        obj.keyframe_insert(data_path="rotation_euler",frame=f)
    obj.rigid_body.kinematic=False
    obj.keyframe_insert(data_path="rigid_body.kinematic",frame=end+1)

positions=[]
rotations=[]
for frame in range(1,176):
    scene.frame_set(frame)
    points=[]
    quats=[]
    for obj,local in zip(objects,rest_points):
        matrix=obj.matrix_world.copy()
        p=matrix.translation
        q=matrix.to_quaternion().normalized()
        low=np.min(local@np.array(q.to_matrix())[2])+p.z
        p.z-=min(0,low)
        points.append(p[:])
        quats.append(q[:])
    positions.append(points)
    rotations.append(quats)
positions=np.array(positions)
rotations=np.array(rotations)
for i in range(1,len(rotations)):
    flip=(rotations[i]*rotations[i-1]).sum(axis=1)<0
    rotations[i,flip]*=-1
maximum_motion=(np.linalg.norm(np.diff(positions,axis=0),axis=2)
                +np.linalg.norm(np.diff(rotations,axis=0),axis=2)).max(axis=1)
moving=np.flatnonzero(maximum_motion>.004)
last_motion=int(moving[-1]+1) if len(moving) else 0
end=min(last_motion+4,len(positions)-1)
settle=np.linspace(0,1,23)[1:]
tail=np.rint(60+(max(61,end)-60)*(.45*settle+.55*settle**2)).astype(int)
indices=list(range(61))+list(tail)+[end]*8
np.savez(stage/"collapse.npz",names=names,centers=centers,positions=positions[indices],rotations=rotations[indices])
print("COLLAPSE",len(names),"pieces;",len(indices),"frames; last movement at",last_motion,
      "frame displacements",[(i,round(float(v),3)) for i,v in enumerate(maximum_motion) if i%12==0],flush=True)
