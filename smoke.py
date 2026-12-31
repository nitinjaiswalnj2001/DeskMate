"""Offline CPU fixture. No model download or device capture."""
import torch
from adapter import load
torch.set_num_threads(2)
m=load()
torch.manual_seed(17)
a,b=torch.randn(2,144,2560)
q=torch.randn(2560)
def replay(mid):
    s=m.reset(2048)
    for v in [a,a,mid,a,a]:
        s=m(s,m.compress(v))
    assert s.bytes()==2064496 and torch.isfinite(m.project(s,q)).all()
    return m.project(s,q)
one=replay(b)
assert torch.equal(one,replay(b))
assert not torch.equal(one,replay(a))
assert all(not v.any() for v in m.reset(2048))
print('PASS: checksum, strict load, deterministic replay, history sensitivity, reset')
