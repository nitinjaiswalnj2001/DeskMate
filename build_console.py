"""Build the Windows Guide app or fixture client from pinned DeskDive."""
from pathlib import Path
import subprocess,sys,os,shutil,hashlib
ROOT=Path(__file__).resolve().parent
WORK=ROOT/'.work'
SRC=WORK/'deskdive'
REV='629a2292328dca6d7052e32d193662d581e40d87'
EXE=SRC/'target/debug/console_demo.exe'
def run(*args,cwd=ROOT):
    subprocess.run(args,cwd=cwd,check=True)
APP=SRC/'target/debug/deskmate.exe'
def build(product=False):
    if sys.platform!='win32':raise SystemExit('Windows only. Use smoke.py for the tensor check.')
    WORK.mkdir(exist_ok=True)
    archive=WORK/'upstream.tar'
    if not archive.exists():
        repo=os.environ.get('DESKMATE_UPSTREAM','https://github.com/lymvista/DeskDive.git')
        checkout=WORK/'checkout'
        run('git','init','-q',checkout)
        run('git','fetch','--depth=1',repo,'refs/tags/v0.5.2',cwd=checkout)
        if subprocess.check_output(['git','rev-parse','FETCH_HEAD^{commit}'],cwd=checkout).decode().strip()!=REV:
            raise SystemExit('Upstream tag mismatch')
        run('git','archive','--format=tar','-o',archive,REV,cwd=checkout)
    if hashlib.sha256(archive.read_bytes()).hexdigest()!='efdb0ff9baabb696f572d567d839396efa4cf7e1eb5952219a258308ae03c562':
        raise SystemExit('Archive mismatch. Use a clean work directory and the pinned Git archive.')
    SRC.mkdir(exist_ok=True)
    run('tar','-xf',archive,'-C',SRC)
    os.environ['GIT_CEILING_DIRECTORIES']=str(WORK)
    run('git','apply','--whitespace=nowarn',ROOT/'integration/console.patch',cwd=SRC)
    (SRC/'src/bin').mkdir(exist_ok=True)
    name='deskmate' if product else 'console_demo'
    shutil.copyfile(ROOT/'integration'/(name+'.rs'),SRC/'src/bin'/(name+'.rs'))
    os.environ.update(CARGO_PROFILE_DEV_DEBUG='0',CARGO_BUILD_JOBS='3',CARGO_TARGET_DIR=str(SRC/'target'))
    run('cargo','build','--bin',name,'--locked','--no-default-features',cwd=SRC)
    print(APP if product else EXE)
if __name__=='__main__':build('--app' in sys.argv)
