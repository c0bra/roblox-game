import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt, map_coordinates

root=Path(__file__).resolve().parents[1]
stage=Path(os.environ["IDOL_STAGE"])
reference=root.parents[1]/"assets/3d_gen/crownless-idol"
data=np.load(stage/"surface.npz")
vertices,uv,normals,ids,names=(data[k] for k in ("xyz","uv","norms","ids","names"))
size=1024

def raster(tri,size):
    lo=np.maximum(0,np.ceil(tri.min(axis=0)).astype(int))
    hi=np.minimum(size-1,np.floor(tri.max(axis=0)).astype(int))
    if (lo>hi).any():
        return None
    y,x=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    a,b,c=tri
    e=b-a
    f=c-a
    det=e[0]*f[1]-e[1]*f[0]
    if abs(det)<1e-8:
        return None
    s=((x-a[0])*f[1]-(y-a[1])*f[0])/det
    t=(e[0]*(y-a[1])-e[1]*(x-a[0]))/det
    keep=(s>=-1e-7)&(t>=-1e-7)&(s+t<=1.0000001)
    return x[keep],y[keep],np.column_stack([1-s[keep]-t[keep],s[keep],t[keep]])

atlas=np.zeros((size,size,3),np.uint8)
position=np.zeros((size,size,3),np.float32)
normal=np.zeros_like(position)
part_id=np.full((size,size),-1,int)
for tri,v,n,idx in zip(uv,vertices,normals,ids):
    pixels=raster(tri*[size,-size]+[-.5,size-.5],size)
    if pixels is not None:
        x,y,w=pixels
        position[y,x]=w@v
        normal[y,x]=w@n
        part_id[y,x]=idx

views=("front","back","left","right")
plates={v:np.array(Image.open(reference/(v+".png")).convert("RGB"),dtype=float) for v in views}
view_axes={"front":(0,-1,0),"back":(0,1,0),"left":(1,0,0),"right":(-1,0,0)}

def project(points,view):
    x,y,z=np.moveaxis(points,-1,0)/.0085
    row=741-z
    if view=="front": return np.stack([384+x,row],axis=-1)
    if view=="back":
        return np.stack([381-x*.99,np.interp(row,[30,109,227,378,561,741],[31,109,227,368,554,738])],axis=-1)
    if view=="left":
        return np.stack([389+y,np.interp(row,[30,109,165,227,306,361,447,561,741],
                                          [24,108,161,217,294,353,437,548,736])],axis=-1)
    return np.stack([363-y,np.interp(row,[30,109,165,227,306,361,447,561,741],
                                     [31,109,164,227,293,359,442,552,738])],axis=-1)

depths={}
for view in views:
    depth=np.full((768,768),-100.)
    projected=project(vertices,view)
    distances=vertices@view_axes[view]
    for tri,d in zip(projected,distances):
        pixels=raster(tri,768)
        if pixels is not None:
            x,y,w=pixels
            depth[y,x]=np.maximum(depth[y,x],w@d)
    depths[view]=depth

def sample(image,x,y):
    coords=np.array([y,x])*4/3
    return np.column_stack([map_coordinates(image[:,:,c],coords,order=1,mode="nearest") for c in range(3)])

def ingredient(name):
    if "basalt" in name:return "basalt"
    if "amethyst" in name:return "amethyst"
    if "lip" in name or "girdle" in name:return "bronze"
    return "stone"

nearest={}
for view,img in plates.items():
    r,g,b=np.moveaxis(img,2,0)
    yy,xx=np.mgrid[:1024,:1024]*.75
    basalt=(yy<188)&(np.abs(xx-(384 if view in ("front","back") else 377))<85)&(r<135)&(b<140)&(abs(r-b)<25)
    bronze=(yy>345)&(yy<399)&(abs(xx-384)<70)&(r>b*1.30)&(r<200)
    violet=(b>g*1.13)&(b>r*.91)&(r<210)
    stone=(r<235)&(g<225)&(b<217)&(r>=b+3)&~basalt&~bronze&~violet
    for material,mask in [("stone",stone),("basalt",basalt),("bronze",bronze),("amethyst",violet)]:
        mask=binary_erosion(mask,iterations=1)
        if np.any(mask):
            nearest[view,material]=distance_transform_edt(~mask,return_indices=True)

for idx,name in enumerate(names):
    valid=part_id==idx
    p,n=position[valid],normal[valid]
    if not len(p):continue
    material=ingredient(name)
    x,y,z=p.T/.0085
    noise_u=.5+.5*np.sin(x*.091+y*.048)
    noise_v=.5+.5*np.sin(z*.068+y*.062)
    patch={"stone":(329,458,32,64),"bronze":(342,368,73,17),
           "basalt":(442,88,10,30),"amethyst":(284,226,6,12)}[material]
    fallback=sample(plates["front"],patch[0]+patch[2]*noise_u,patch[1]+patch[3]*noise_v)
    total=np.full(len(p),.035)
    color=fallback*total[:,None]
    for view in views:
        if (view,material) not in nearest:continue
        u,v=project(p,view).T
        depth=depths[view][np.clip(v.round().astype(int),0,767),np.clip(u.round().astype(int),0,767)]
        occlusion=np.clip(1-(depth-p@view_axes[view]-.045)/.14,0,1)
        dist,coords=nearest[view,material]
        iy=np.clip((v*4/3).round().astype(int),0,1023)
        ix=np.clip((u*4/3).round().astype(int),0,1023)
        corrected=coords[:,iy,ix]
        swatch=plates[view][corrected[0],corrected[1]]
        weight=np.maximum(n@view_axes[view],0)**2.2
        if view in ("front","back"):
            weight+=.16*np.maximum(n[:,2]**2,0)*np.clip(.5+(-1 if view=="front" else 1)*y/60,0,1)
        if view=="front" and ("jaw" in name or "nose" in name):
            weight*=3
        weight*=occlusion*np.exp(-dist[iy,ix]/6)
        total+=weight
        color+=swatch*weight[:,None]
    color/=total[:,None]
    mean={"stone":[174,160,140],"bronze":[135,102,58],"basalt":[69,66,65],"amethyst":[151,79,184]}[material]
    color=color*.91+np.array(mean)*.09
    if name.endswith(("_shin","_knee","_thigh","__chest","__abdomen")):
        sign=1 if "__L_" in name else -1
        planes=[(.22,-.19,0,0,313)] if name.startswith("Spine") else [
            (sign*.31,.14,sign*50,0,632),(-sign*.26,-.22,sign*48,-8,552)]
        for a,b,cx,cy,row in planes:
            cut=np.abs(a*(x-cx)+b*(y-cy)+z-(741-row))<.008
            color[cut]=fallback[cut]*[.75,.72,.70]
    if material=="basalt":
        color*=.69
    atlas[valid]=np.clip(color,0,255)
covered=part_id>=0
dist,coords=distance_transform_edt(~covered,return_indices=True)
gutter=(~covered)&(dist<9)
atlas[gutter]=atlas[coords[0][gutter],coords[1][gutter]]
atlas[(~covered)&~gutter]=(117,105,92)
image=Image.fromarray(atlas)
image.save(root/"crownless_idol_albedo.png")
image.save(stage/"crownless_idol_albedo.jpg",quality=92,subsampling=0,optimize=True)
