from pathlib import Path
import hashlib,json,os,torch
from safetensors.torch import load_file
from .dual import Dual
root=Path(__file__).resolve().parent
def load(device='cpu'):
    cfg=json.loads((root/'config.json').read_text())
    path=Path(os.environ.get('DESKMATE_ADAPTER_FILE',root/'adapter.safetensors'))
    if hashlib.sha256(path.read_bytes()).hexdigest()!=cfg['sha256']:
        raise ValueError('Adapter checksum mismatch')
    data=load_file(str(path),device='cpu')
    m=Dual(data['basis'],data['mean'])
    m.load_state_dict(data,strict=True)
    return m.eval().requires_grad_(False).to(device)
