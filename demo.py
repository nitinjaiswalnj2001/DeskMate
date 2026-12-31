"""Optional local CUDA demo. Run from the release root."""
from base import Base,guard,torch,Image
from adapter import load
from adapter.dual import prompt,question_embedding
from PIL import ImageDraw
@torch.no_grad()
def main():
    if guard('start')['free_MiB']<5000:raise RuntimeError('Insufficient GPU headroom')
    b=Base()
    m=load('cuda')
    q='Which color briefly interrupted the blue screen? A) red B) green C) yellow D) unknown'
    for color in ['red','green']:
        s=m.reset(2048)
        for c in ['blue','blue',color,'blue','blue']:
            guard('frame')
            im=Image.new('RGB',(512,288),'white')
            ImageDraw.Draw(im).rectangle((24,24,488,264),fill=c)
            v=b.vision(im)
            s=m(s,m.compress(v))
        for name,views in [('memory',m.project(s,question_embedding(b,q))),('latest',[v]*3)]:
            guard(name)
            scores,cache,_,_=b.forward(views,prompt(q))
            assert cache is None
            print(color,name,'ABCD'[int(scores.argmax())])
if __name__=='__main__':main()
