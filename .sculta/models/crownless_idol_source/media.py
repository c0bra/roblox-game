import os
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

root=Path(__file__).resolve().parents[1]
stage=Path(os.environ["IDOL_STAGE"])
references=root.parents[1]/"assets/3d_gen/crownless-idol"
ink=(238,230,215)
muted=(176,171,164)
ground=(28,29,35)
def font(size):
    for face in ["/System/Library/Fonts/Helvetica.ttc","DejaVuSans.ttf"]:
        try:return ImageFont.truetype(face,size)
        except OSError:continue
    return ImageFont.load_default(size=size)

def sheet(items,tile_size,out,background=ground):
    w,h=tile_size
    board=Image.new("RGB",(w*len(items),h+44),background)
    draw=ImageDraw.Draw(board)
    for i,(name,path) in enumerate(items):
        tile=Image.open(path).convert("RGB")
        tile.thumbnail((w,h),Image.Resampling.LANCZOS)
        board.paste(tile,(w*i+(w-tile.width)//2,(h-tile.height)//2))
        draw.text((w*i+16,h+12),name,font=font(17),fill=ink)
    board.save(out,quality=94)

sheet([(n.title(),references/(n+".png")) for n in ("front","left","back","right")],
      (320,320),root/"crownless_idol_references.jpg")
sheet([(name,stage/(file+".png")) for name,file in [("Front","front"),("Three-quarter","three_quarter"),
       ("Profile","profile"),("Back","rear")]],(504,588),root/"crownless_idol_views.jpg")

data=np.load(stage/"surface.npz")
verts=data["xyz"][data["ids"]==list(data["names"]).index("R_High_Arm__brachium")]
direction=np.array([.44,-.88,.17])
direction/=np.linalg.norm(direction)
right=np.cross([0,0,1],direction)
right/=np.linalg.norm(right)
up=np.cross(direction,right)
xy=verts@np.array([right,-up]).T
xy-=xy.min((0,1))
xy*=320/xy.max()
wire=Image.new("RGB",(720,365),ground)
draw=ImageDraw.Draw(wire)
for i in np.argsort((verts@direction).mean(1)):
    normal=np.cross(verts[i,1]-verts[i,0],verts[i,2]-verts[i,0])
    normal/=max(np.linalg.norm(normal),1e-15)
    shade=.42+.55*max(0,normal@[-.27,-.72,.62])
    rgb=tuple(int(v*shade) for v in (211,189,155))
    for dx,outline in [(20,None),(380,(30,31,36))]:
        poly=[(x+dx,y+16) for x,y in xy[i]]
        draw.polygon(poly,fill=rgb,outline=outline)
draw.text((15,340),f"Upper right arm   /   {len(verts)} triangles",font=font(16),fill=ink)
wire.save(stage/"arm_topology.jpg",quality=93)

poses=np.load(stage/"witness.npz")
labels={"Idle":("Idle","Loop"),"IdolsEdict":("Idol’s Edict","Strike"),
        "HitReact_01":("Catch step","HitReact_01"),"HitReact_02":("Shoulder guard","HitReact_02"),
        "Death":("Defeat","Play once")}
out=root/"crownless_idol_preview.mp4"
command=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pixel_format","rgb24",
         "-video_size","432x642","-framerate","24","-i","-","-an","-c:v","libx264","-crf","18",
         "-preset","fast","-pix_fmt","yuv420p","-movflags","+faststart",str(out)]
process=subprocess.Popen(command,stdin=subprocess.PIPE)
for clip,samples in poses.items():
    for frame in range(len(samples)):
        canvas=Image.new("RGB",(432,642),ground)
        canvas.paste(Image.open(stage/f"{clip}-{frame:03}.png").convert("RGB"),(0,0))
        draw=ImageDraw.Draw(canvas)
        title,status=labels[clip]
        if clip=="IdolsEdict":
            status="Windup" if frame<21 else "Commit" if frame<27 else "Impact" if frame<34 else "Recovery"
        if clip=="Death":
            status="Fracture" if frame<18 else "Collapse" if frame<48 else "Settling" if frame<len(samples)-8 else "Settled"
        draw.text((18,586),title,font=font(23),fill=ink)
        draw.text((18,616),status,font=font(15),fill=muted)
        draw.text((413,607),f"{frame/24:.2f} s",font=font(16),fill=muted,anchor="rm")
        draw.rectangle((0,576,431*frame/(len(samples)-1),578),fill=(162,122,186))
        process.stdin.write(canvas.tobytes())
process.stdin.close()
if process.wait():
    raise RuntimeError("ffmpeg could not encode the playback reel")
subprocess.run(["ffmpeg","-hide_banner","-loglevel","error","-y","-framerate","24",
                "-i",str(stage/"collapse-%03d.png"),"-frames:v",str(len(poses["Death"])),"-an",
                "-c:v","libx264","-crf","17","-pix_fmt","yuv420p","-movflags","+faststart",
                str(root/"crownless_idol_death.mp4")],check=True)

hit_path=root/"crownless_idol_hit.mp4"
hit_command=command.copy()
hit_command[hit_command.index("432x642")]="936x620"
hit_command[-1]=str(hit_path)
with subprocess.Popen(hit_command,stdin=subprocess.PIPE) as encoder:
    for repeats,speed in [(1,"Real time"),(2,"Half speed")]:
        for clip,prefix,title in [("HitReact_01","recoil","Catch step"),("HitReact_02","guard","Shoulder guard")]:
            for frame in range(len(poses[clip])):
                canvas=Image.new("RGB",(936,620),ground)
                canvas.paste(Image.open(stage/f"{prefix}-{frame:03}.png").convert("RGB"),(0,0))
                canvas.paste(Image.open(stage/f"{clip}-{frame:03}.png").convert("RGB"),(504,0))
                draw=ImageDraw.Draw(canvas)
                draw.text((16,588),f"{clip}   /   {title}",font=font(18),fill=ink)
                draw.text((520,588),"Arena camera",font=font(18),fill=ink)
                draw.text((918,598),speed,font=font(16),fill=muted,anchor="rm")
                hold=8 if frame==len(poses[clip])-1 else 0
                encoder.stdin.write(canvas.tobytes()*(repeats+hold))
    encoder.stdin.close()
    if encoder.wait():
        raise RuntimeError("ffmpeg could not encode the hit review")
