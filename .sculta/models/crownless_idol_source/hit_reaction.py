import math

from mathutils import Euler, Matrix, Quaternion, Vector


LAST = 26
GUARD_LAST = 18
PELVIS = Vector((0, .045, 2.68))


def sample(keys, frame):
    for first, second in zip(keys, keys[1:]):
        if frame <= second[0]:
            u = (frame-first[0])/(second[0]-first[0])
            u = u*u*(3-2*u)
            return [a+(b-a)*u for a,b in zip(first[1:],second[1:])]
    return keys[-1][1:]


def foundation(frame, guard=False):
    if guard:
        keys=[(0,0,0,0,0,0,0),(2,-.10,.04,-.19,-11,-12,6),
              (5,-.24,.12,-.46,-16,-27,9),(8,-.26,.10,-.50,-12,-25,8),
              (12,-.13,.04,-.24,-5,-11,3),(15,-.04,0,-.08,2,3,-1),
              (GUARD_LAST,0,0,0,0,0,0)]
    else:
        keys=[
        (0,0,0,0,0,0,0),
        (2,.06,.06,-.15,13,14,-5),
        (5,.17,.15,-.39,23,23,-8),
        (9,.38,.22,-.56,12,13,3),
        (12,.41,.23,-.53,8,8,4),
        (16,.25,.12,-.30,-4,-5,1),
        (21,.08,.04,-.13,-2,-3,0),
        (LAST,0,0,0,0,0,0)]
    x,y,z,lean,twist,pitch=sample(keys,frame)
    rot=Euler(tuple(map(math.radians,(pitch,lean,twist)))).to_matrix().to_4x4()
    return Matrix.Translation(PELVIS+Vector((x,y,z))) @ rot @ Matrix.Translation(-PELVIS)


def shoulders(frame, guard=False):
    if guard:
        spine,head,right,elbow_right,low,elbow_low=sample([
            (0,0,0,0,0,0,0),(2,18,-11,13,25,-19,-24),
            (5,32,-16,24,38,-30,-32),(8,29,-9,20,32,-29,-30),
            (12,11,8,7,14,-12,-10),(15,-3,4,-3,-4,2,2),(GUARD_LAST,0,0,0,0,0,0)],frame)
        return {"Foundation":0,"Spine":spine,"Reliquary":head,
                "L_High_Arm":0,"L_High_Forearm":0,"L_Low_Arm":0,"L_Low_Forearm":0,
                "R_High_Arm":right,"R_High_Forearm":elbow_right,
                "R_Low_Arm":low,"R_Low_Forearm":elbow_low}
    spine,head,left,elbow_left,right,elbow_right,lower_left,lower_right=sample([
        (0,0,0,0,0,0,0,0,0),
        (2,-23,5,-43,-19,-13,19,-23,-7),
        (5,-27,-11,-61,-19,-28,39,-55,-19),
        (9,-7,16,-54,-15,-45,23,-63,-23),
        (12,9,-8,-34,-12,-27,13,-40,-8),
        (17,4,-8,3,5,-6,8,-8,4),
        (22,-2,3,-5,-2,3,-3,-3,-1),
        (LAST,0,0,0,0,0,0,0,0)],frame)
    return {"Foundation":0,"Spine":spine,"Reliquary":head,
            "L_High_Arm":left,"L_High_Forearm":elbow_left,
            "R_High_Arm":right,"R_High_Forearm":elbow_right,
            "L_Low_Arm":lower_left,"L_Low_Forearm":.63*elbow_left,
            "R_Low_Arm":lower_right,"R_Low_Forearm":-.52*elbow_right}


def landmarks(side):
    sign=1 if side=="L" else -1
    return (Vector((sign*.30,.045,2.68)),Vector((sign*.41,-.105,1.53)),
            Vector((sign*.435,0,.35)))


def step(frame):
    x,y,z = sample([(0,0,0,0),(2,0,0,0),(5,.24,.14,.30),(7,.52,.26,.22),
                    (9,.66,.31,0),(15,.66,.31,0),(18,.50,.25,.23),
                    (21,.19,.09,.20),(24,0,0,0),(LAST,0,0,0)],frame)
    return Vector((x,y,z))


def leg_transforms(side,frame,body,guard=False):
    hip,knee,ankle=landmarks(side)
    lifted=step(frame) if side=="L" and not guard else Vector((0,0,0))
    h=body @ hip
    a=ankle+lifted
    line=a-h
    d=line.length
    direction=line.normalized()
    upper=(knee-hip).length
    lower=(ankle-knee).length
    assert d<=upper+lower+.001,(side,frame,d,upper+lower)
    along=(upper*upper-lower*lower+d*d)/(2*d)
    rest_line=(ankle-hip).normalized()
    pole=knee-hip-rest_line*(knee-hip).dot(rest_line)
    pole=(pole-direction*pole.dot(direction)).normalized()
    k=h+direction*along+pole*math.sqrt(max(0,upper*upper-along*along))
    def segment(start, end, posed_start, posed_end):
        q=(end-start).rotation_difference(posed_end-posed_start)
        return Matrix.Translation(posed_start) @ q.to_matrix().to_4x4() @ Matrix.Translation(-start)
    return {"thigh":segment(hip,knee,h,k),"calf":segment(knee,ankle,k,a),
            "foot":Matrix.Translation(lifted),"pelvis":body}


def guard_arms(frame):
    reach=sample([(0,0),(2,.38),(5,.98),(7,1),(9,.94),(12,.64),(15,.16),(GUARD_LAST,0)],frame)[0]
    result={}
    for tier,shoulder,elbow,palm,elbow_target,palm_target in [
        ("High",(.9435,.0425,4.0375),(1.2155,-.221,3.434),(1.92,-.98,3.70),
         (.51,-.57,3.87),(-.54,-.70,4.15)),
        ("Low",(.6715,.1785,3.9015),(.8415,0,3.196),(1.0,-.39,2.27),
         (.73,-.38,3.40),(-.14,-.70,3.63))]:
        s,e,p,goal_e,goal_p=map(Vector,(shoulder,elbow,palm,elbow_target,palm_target))
        upper=Quaternion().slerp((e-s).rotation_difference(goal_e-s),reach)
        posed_e=s+upper @ (e-s)
        initial=p-e
        intermediate=Vector((-.12,-1,.08))
        ready=initial.rotation_difference(intermediate)
        closed=intermediate.rotation_difference(goal_p-goal_e) @ ready
        if reach<.46:
            fore=Quaternion().slerp(ready,reach/.46)
        else:
            fore=ready.slerp(closed,(reach-.46)/.54)
        result[f"L_{tier}_Arm"]=Matrix.Translation(s) @ upper.to_matrix().to_4x4() @ Matrix.Translation(-s)
        result[f"L_{tier}_Forearm"]=Matrix.Translation(posed_e) @ fore.to_matrix().to_4x4() @ Matrix.Translation(-e)
    return result


def skin_weights(piece,z):
    side,section=piece.split("_")
    if section=="foot":
        return {"foot":1}
    def blend(low, high, pivot, width):
        t=max(0,min(1,(z-pivot+width)/(2*width)))
        t=t*t*(3-2*t)
        return {key:value for key,value in [(low,1-t),(high,t)] if value>0}
    hip,knee,ankle=landmarks(side)
    if z<.8:
        return blend("foot","calf",ankle.z+.07,.17)
    if z<2.12:
        return blend("calf","thigh",knee.z,.34)
    return blend("thigh","pelvis",hip.z-.02,.22)


def prepare_leg_skin(mesh):
    weights={}
    leg_pieces={f"{side}_{section}" for side in ("L","R") for section in ("foot","shin","knee","thigh")}
    for v in mesh.data.vertices:
        original=mesh.vertex_groups[v.groups[0].group]
        piece=original.name.removeprefix("Stone_")
        if piece not in leg_pieces:
            continue
        original.remove([v.index])
        for segment,weight in skin_weights(piece,v.co.z).items():
            name=f"Flex_{piece}_{segment}"
            group=mesh.vertex_groups.get(name) or mesh.vertex_groups.new(name=name)
            group.add([v.index],weight,"REPLACE")
            weights[name]=(piece,segment)
    return weights
