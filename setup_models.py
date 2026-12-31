"""Explicit opt-in model setup. Never overwrite existing model files."""
import argparse,hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
cfg=json.loads((ROOT/'adapter/config.json').read_text())
shards=json.loads((ROOT/'hf.json').read_text())['files']
def prepare(download=False):
    base=Path(os.environ.get('DESKMATE_MODEL_DIR',ROOT/'model'))
    adapter=Path(os.environ.get('DESKMATE_ADAPTER_FILE',ROOT/'adapter/adapter.safetensors'))
    jobs=[(adapter,'nitinjaiswal/DeskMate-4B-Memory','2f2365dd43f531becd18538a6ddfc9d1604c541d',cfg['sha256'])]
    for name in ['config.json','model.safetensors.index.json','tokenizer.json',*shards]:
        jobs.append((base/name,cfg['base'],cfg['revision'],shards.get(name,[None,None])[1]))
    missing=[]
    for path,repo,rev,digest in jobs:
        if not path.is_file():
            if not download:
                missing.append(path.name)
                continue
            if path.parent.resolve() not in [(ROOT/'adapter').resolve(),(ROOT/'model').resolve()]:
                raise ValueError('External paths are read only. Supply the missing file or unset the override.')
            from huggingface_hub import hf_hub_download
            hf_hub_download(repo_id=repo,filename=path.name,revision=rev,local_dir=path.parent,token=False)
        if digest:
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=digest:raise ValueError('Checksum mismatch for '+path.name)
        print('Verified' if digest else 'Present',path.name)
    if missing:raise SystemExit('Missing '+', '.join(missing)+'. Supply existing paths or use --download for the pinned files.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--download',action='store_true',help='Fetch missing public files only, up to 9.4 GB')
    prepare(p.parse_args().download)
