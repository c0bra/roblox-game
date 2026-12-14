import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

source=Path(__file__).resolve().parent
root=source.parent
sculta=root.parent/"node_modules/.bin/sculta"
blender=os.environ.get("BLENDER_BIN") or shutil.which("blender") or "/Applications/Blender.app/Contents/MacOS/Blender"
with TemporaryDirectory(prefix="crownless-idol-") as scratch:
    stage=Path(os.environ.get("IDOL_STAGE",scratch)).resolve()
    stage.mkdir(parents=True,exist_ok=True)
    env={**os.environ,"IDOL_STAGE":str(stage),"VECLIB_MAXIMUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"}
    subprocess.run([sculta,"eval","--strict","--scene","--out",root/"crownless_idol_solids.glb",
                    "--render",root/"crownless_idol_blockout.png",root/"crownless_idol.sculta"],check=True,env=env)
    for filename in ("prepare.py","paint.py","collapse.py","bind.py","review.py","media.py"):
        command=[sys.executable] if filename in ("paint.py","media.py") else [
            blender,"-b","--factory-startup","--python-exit-code","1","-P"]
        subprocess.run([*command,source/filename],env=env,check=True)
