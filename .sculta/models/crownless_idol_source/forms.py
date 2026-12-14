from math import atan2, cos, degrees, hypot, pi, sin, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCALE = 0.0085
SOLE = 741
lines = ['# Crownless Idol. Metres, Z up, front -Y.', 'units("m")',
         'def oval_section(z,x,y,a,b,n) = (z,[(x+a*cos(2*pi*i/n),y+b*sin(2*pi*i/n)) for i in range(n)])']
materials = {"stone": "(0.64,0.55,0.42)", "basalt": "(0.13,0.12,0.14)",
             "bronze": "(0.52,0.32,0.11)", "amethyst": "(0.46,0.13,0.66)"}
bones = {}


def point(x, y, row):
    return (x*SCALE, y*SCALE, (SOLE-row)*SCALE)


def fmt(seq):
    return "(" + ",".join(f"{v:.6f}" for v in seq) + ")"


def part(name, recipe, mat="stone", angle=55):
    lines.append(f'{name} = {recipe} | smooth(angle={angle}) | mat("{mat}",color={materials[mat]})')


def loft(name, rows, n=14, mat="stone", angle=55, cut=""):
    sections = []
    for row, x, y, a, b in sorted(rows, reverse=True):
        px, py, pz = point(x, y, row)
        sections.append("oval_section" + fmt((pz,px,py,a*SCALE,b*SCALE,n)))
    part(name, "loft([" + ",".join(sections) + f"],segs={n})"+cut, mat, angle)


def shaft(name, start, end, rings, n=12, mat="stone"):
    origin = point(*start)
    direction = [v-u for u,v in zip(origin,point(*end))]
    dx,dy,dz = direction
    length = sqrt(sum(v*v for v in direction))
    sections = ["oval_section"+fmt((t*length,0,0,a*SCALE,b*SCALE,n)) for t,a,b in rings]
    expr = "loft(["+",".join(sections)+f"],segs={n})"
    expr += f" | rot(0,{degrees(atan2(hypot(dx,dy),dz)):.5f},0) | rot(0,0,{degrees(atan2(dy,dx)):.5f}) | move"+fmt(origin)
    part(name,expr,mat,62)


def slab(name, points, front, back, mat="stone", chamfer=0.022):
    points=list(dict.fromkeys(points))
    outline = [((x)*SCALE,(SOLE-row)*SCALE) for x,row in points]
    if sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(outline,outline[1:]+outline[:1])) < 0:
        outline.reverse()
    polygon = "["+",".join(fmt(p) for p in outline)+"]"
    recipe = f"extrude2d({polygon},{-back*SCALE:.6f},{-front*SCALE:.6f})"
    if chamfer:
        recipe += f" | bevel(edges=all,w={chamfer},segs=1)"
    part(name,recipe+" | rot(90,0,0)",mat,24)


def bone(name, parent, anchor, axis=(1,0,0), limits=(-70,70)):
    bones[name] = (parent,point(*anchor),axis,limits)


def fracture_loft(names, planes):
    source=lines.pop().split(" = ",1)[1]
    form,finish=source.split(" | smooth",1)
    for i,name in enumerate(names):
        cuts=[]
        for j,(normal,through) in enumerate(planes):
            if j not in (i-1,i):
                continue
            length=sqrt(sum(v*v for v in normal))
            unit=tuple(v/length for v in normal)
            offset=sum(v*w for v,w in zip(unit,through))
            cuts.append(f" | bisect(normal={fmt(unit)},offset={offset:.7f},clear_inner={'true' if j<i else 'false'})")
        lines.append(name+" = "+form+"".join(cuts)+" | smooth"+finish)


bone("Foundation",None,(0,-40,741))
bone("Spine","Foundation",(0,-2,382),limits=(-28,36))
bone("Reliquary","Spine",(0,0,212),limits=(-26,26))
loft("Foundation__pelvis",[(462,0,4,17,24),(452,0,6,45,37),(428,0,4,62,45),
    (408,0,2,62,43),(384,0,-3,54,40),(375,0,-4,50,36)],20)
loft("Spine__torso",[(391,0,-3,49,36),(360,0,-4,55,40),(344,0,-4,56,42),
    (322,0,-4,67,46),(292,0,-2,80,52),(266,0,0,93,57),(240,0,0,99,51),
    (219,0,0,84,42),(214,0,0,33,33)],24)
fracture_loft(["Spine__abdomen","Spine__chest"],[((.22,-.19,1),point(0,0,313))])
for name,r,a,b in [("girdle",378,56,42),("upper_lip",361,57,43),("lower_lip",391,58,44)]:
    h=14 if name=="girdle" else 3
    loft("Foundation__"+name,[(r+h,0,-4,a-1,b-1),(r+h-.9,0,-4,a,b),
        (r-h+.9,0,-4,a,b),(r-h,0,-4,a-1,b-1)],24,"bronze",28)
loft("Reliquary__neck",[(227,0,2,46,35),(210,0,0,35,28),(197,0,0,24,23),
    (174,0,0,21,22),(158,0,0,20,17)],16)
loft("Reliquary__effigy_jaw",[(201,0,-34,9,8),(197,0,-33,17,14),
    (190,0,-31,22,20),(186,0,-30,24,18),(182,0,-30,25,21),(179,0,-30,25,20),
    (176,0,-30,26,21),(172,0,-27,27,21),(155,0,-24,29,19),(145,0,-23,26,17)],
    18,cut=" | bisect(normal=(-0.24254,0,0.97014),offset=4.775)")
loft("Reliquary__nose",[(174,0,-46,6,5),(171,0,-49,8,6),(167,0,-47,6,6),
    (160,3,-44,4,4)],8)

angles=[-12,15,46,70,81,101,130,153,176,191,218,247,269,291,319,348]
radii=[74,76,73,66,79,78,75,75,72,75,76,73,72,75,74,74]
def polar(a,r):
    t=a*pi/180
    return r*cos(t),109-r*sin(t)

breaks=[0,2,4,6,8,10,12,15]
bends=[4,-5,6,-2,4,-6,3,4]
for i,(start,end) in enumerate(zip(breaks,breaks[1:])):
    a,b=angles[start],angles[end]
    outer=[]
    for k in range(start,end):
        outer.extend([polar(angles[k]+(.16 if k==start else 0),radii[k]),
                      polar((angles[k]+angles[k+1])/2,(radii[k]+radii[k+1])/2+.8)])
    outer.append(polar(b-.16,radii[end]))
    inner=[polar(b-1+(a-b+2)*k/5,38+.8*cos(i+k)) for k in range(6)]
    boundary=outer+[polar(b+bends[i+1]-.15,56)]+inner+[polar(a+bends[i]+.15,56)]
    slab(f"Reliquary__basalt_{i:02}",boundary,-17-(i*3%5),17+(i*2%3),"basalt",.019)

for i,(start,end) in enumerate(zip(breaks,breaks[1:])):
    arc=[angles[start]+(angles[end]-angles[start])*k/8 for k in range(9)]
    profile=[polar(a,65) for a in arc]+[polar(a,41) for a in reversed(arc)]
    slab(f"Reliquary__basalt_infill_{i:02}",profile,-13.5,13.5,"basalt",0)

for sign,side in [(1,"L"),(-1,"R")]:
    def mirror(rows):
        return [(r,sign*x,y,a,b) for r,x,y,a,b in rows]
    def limb(name,start,end,rings,n=12):
        shaft(name,(sign*start[0],*start[1:]),(sign*end[0],*end[1:]),rings,n)
    def panel(name,poly,front,back,mat="stone",ch=.009):
        slab(name,[(sign*x,r) for x,r in poly],front,back,mat,ch)
    loft(f"Foundation__{side}_leg",mirror([(710,51,0,15,16),(693,51,0,18,18),(675,50,-1,15,16),
        (648,50,-1,18,22),(620,49,0,25,30),(599,48,0,26,30),(575,48,-7,22,24),
        (561,49,-12,23,25),(547,48,-9,25,26),(519,46,-5,28,33),
        (488,42,-3,32,37),(455,39,-3,33,38),(425,38,0,29,33),(407,37,2,24,30)]),16)
    fracture_loft([f"Foundation__{side}_{piece}" for piece in ("shin","knee","thigh")],
                  [((sign*.31,.14,1),point(sign*50,0,632)),((-sign*.26,-.22,1),point(sign*48,-8,552))])
    loft(f"Foundation__{side}_patella",mirror([(579,49,-30,8,6),(566,49,-32,14,9),
        (553,49,-31,14,9),(545,49,-28,8,5)]),10)
    loft(f"Foundation__{side}_foot",mirror([(741,57,-20,23,40),(737,57,-21,24,42),
        (730,56,-15,25,40),(719,53,-8,20,29),(707,51,-3,18,21),(687,51,0,14,16)]),16)
    for i in range(5):
        x=45+i*8
        limb(f"Foundation__{side}_toe_{i}",(x,-42,729),(x+2+i*.7,-71+i*3.4,737),
             [(0,5.8-i*.36,7-i*.45),(.52,6-i*.45,6-i*.4),(1,3.6-i*.27,3.1)],8)
    loft(f"Spine__{side}_pectoral",mirror([(294,30,-28,13,10),(288,35,-30,28,17),
        (279,42,-32,39,23),(259,46,-30,45,27),(238,49,-25,46,28),(227,50,-20,38,22)]),16)
    panel(f"Reliquary__{side}_buttress",[(45,149),(56,150),(82,209),(44,213),(43,200),(48,192),(39,168)],-12,16)
    for layer,(inner,outer,top,bottom,front,back) in enumerate([
            (55,179,227,273,-47,54),(54,162,215,235,-38,43),(47,137,204,219,-28,34)]):
        name=f"Spine__{side}_architrave_{layer}"
        if side=="R":
            seam=95+layer*3
            panel(name+"_outer",[(seam+6,top),(outer-5,top),(outer,top+5),(outer,bottom-10),
                  (outer-10,bottom-3),(seam+2,bottom),(seam-1,bottom-8),(seam+12,top+8)],front,back)
            panel(name+"_inner",[(inner,top+3),(seam-4,top),(seam+2,top+8),
                  (seam-5,bottom-8),(seam-3,bottom),(inner+3,bottom)],front,back)
        else:
            panel(name,[(inner,top+4),(inner+9,top),(outer-6,top),(outer,top+5),(outer,bottom-10),
                  (outer-10,bottom-3),(inner+8,bottom),(inner,bottom-9)],front,back)
    if side=="R":
        loft("Spine__amethyst_fault",mirror([(269,95,-1,2,38),(250,97,-1,6,45),
             (229,99,-1,12,47),(213,103,-2,5,32),(208,105,-3,1,17)]),8,"amethyst",20)
    for tier,shoulder,elbow,wrist in [
            ("High",(111,5,266),(143,-26,337),(194,-92,306)),
            ("Low",(79,21,282),(99,0,365),(112,-35,447))]:
        hum=f"{side}_{tier}_Arm"
        fore=f"{side}_{tier}_Forearm"
        bone(hum,"Spine",(sign*shoulder[0],*shoulder[1:]),(0,sign,0),(-75,62))
        bone(fore,hum,(sign*elbow[0],*elbow[1:]),(1,0,0),(-90,65))
        limb(hum+"__brachium",shoulder,elbow,[(-.15,12,14),(0,21,22),(.23,24,24),
             (.47,23,22),(.73,18,19),(.94,14,15),(1.08,12,12)],14)
        limb(fore+"__radius",elbow,wrist,[(-.13,9,10),(0,15,16),(.22,19,19),
             (.45,19,17),(.70,15,14),(1.05,10,11)],14)
        if tier=="High":
            limb(fore+"__open_palm",wrist,(236,-122,301),[(-.10,9,11),(.2,13,13),
                (.56,15,16),(.85,13,15),(1,9,13)])
            for i in range(4):
                dy=(i-1.5)*7
                x=[224,229,234,237][i]
                tip=[238,249,259,265][i]
                row=[287,280,277,281][i]
                loft(fore+f"__finger_{i}",mirror([(306,x,-121+dy,5,5),
                     (302,x+5,-125+dy,6,5),(297,(x+tip)/2,-130+dy,6,4.6),
                     (row+4,tip-2,-134+dy,4.7,4.2),(row,tip,-135+dy,2.1,2.9)]),8)
            limb(fore+"__thumb",(211,-117,295),(237,-111,267),
                 [(0,7.5,8),(.4,7,7),(.78,6,5.5),(1,3,3)],10)
        else:
            limb(fore+"__palm",wrist,(114,-47,481),[(-.17,9,10),(.23,13,13),
                 (.64,13,15),(.89,11.5,14),(1,7,11)])
            for i in range(4):
                dy=(i-1.5)*6
                end=501+[0,7,6,2][i]
                loft(fore+f"__finger_{i}",mirror([(471,110+i*2,-46+dy,4.7,4.4),
                     (481,114+i*1.8,-48+dy,5.1,4.8),(493,111+i*1.8,-50+dy,4.9,4.3),
                     (end-4,100+i*1.8,-54+dy,5,4),(end,97+i*1.8,-55+dy,2.5,3.1)]),8)
            limb(fore+"__thumb",(104,-47,456),(91,-61,487),
                 [(0,6,6),(.52,6,6),(.81,5,4.7),(1,3.4,3.4)],8)

(ROOT/"crownless_idol.sculta").write_text("\n".join(lines)+"\n")
links=['links = assembly()']
joints=['rig = links | rig_from_parts(root="Foundation",name="Crownless_Idol")']
for name,(parent,anchor,axis,limits) in bones.items():
    links.append(f'  | part_box("{name}",size=(0.04,0.04,0.04),at={fmt(anchor)})')
    if parent:
        joints.append(f'  | joint("j_{name}",parent="{parent}",child="{name}",type="hinge",anchor={fmt(anchor)},axis={fmt(axis)},range={fmt(limits)})')
(ROOT/"crownless_idol_rig.bd").write_text("\n".join(links+[""]+joints)+"\n")
