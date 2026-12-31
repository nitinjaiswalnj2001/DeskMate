"""Local DeskMate fixture client. Only generated PNGs are accepted."""
import argparse,base64,hashlib,html,io,json,os,secrets,struct,subprocess,threading,time,zlib
from http.server import BaseHTTPRequestHandler,HTTPServer
from build_console import ROOT,EXE,build
HERE=ROOT
DATA=[dict(id=color,q='Which color briefly interrupted the blue screen? A) red B) green C) yellow D) unknown') for color in ('red','green')]

def card(name):
    colors={'blue':(25,75,206),'green':(12,162,65),'red':(219,29,39)}
    def block(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
    margin=bytes([245,246,250])
    def line(y):
        if 24<=y<264:return margin*24+bytes(colors[name])*464+margin*24
        return margin*512
    pixels=b''.join(bytes(1)+line(y) for y in range(288))
    return bytes.fromhex('89504e470d0a1a0a')+block(b'IHDR',struct.pack('>IIBBBBB',512,288,8,2,0,0,0))+block(b'IDAT',zlib.compress(pixels))+block(b'IEND',b'')

class Mock:
    """Deterministic fixture transport test. No model, fixed answer A or D."""
    def __init__(self,latest=False):self.n=0
    def run(self,op,arg):
        if op=='reset':self.n=0
        if op=='observe':self.n+=1
        if op=='query':
            self.last={'mock':True}
            return 'A' if self.n else 'D'

def real():
    from base import Base,guard,torch,Image
    from adapter import load
    from adapter.dual import question_embedding,prompt
    if guard('startup')['free_MiB']<5000:raise RuntimeError('Need at least 5000 MiB free VRAM')
    net=load('cuda')
    b=Base()
    class Engine:
        def __init__(self,latest=False):
            self.latest=latest
            self.s=net.reset(2048)
        @torch.no_grad()
        def run(self,op,arg):
            if op=='reset':
                if hasattr(self,'v'):del self.v
                for v in self.s:v.zero_()
                self.s=net.reset(2048)
            elif op=='observe':
                guard('frame')
                v=b.vision(Image.open(io.BytesIO(arg)).convert('RGB'))
                if self.latest:self.v=v
                else:self.s=net(self.s,net.compress(v))
            elif op=='query':
                guard('question')
                v=[self.v]*3 if self.latest else net.project(self.s,question_embedding(b,arg))
                scores,cache,_,n=b.forward(v,prompt(arg))
                assert cache is None and torch.isfinite(scores).all()
                self.last=dict(logits=scores.tolist(),tokens=n)
                return 'ABCD'[int(scores.argmax())]
    return Engine

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_POST(self):
        s=self.server
        try:
            n=int(self.headers['Content-Length'])
            if not 0<n<300000:raise ValueError
            m=json.loads(self.rfile.read(n))
            if self.path=='/fixture':
                op=m['op']
                if op=='start':
                    if s.key or m['key']!=s.master:raise ValueError
                    s.engine=s.factory(m['latest'])
                    s.key=m['next'];s.t=-1
                elif not s.key or m['key']!=s.key:raise ValueError
                elif op=='frame':
                    x=base64.b64decode(m['png'],validate=True)
                    if type(m['pts'])!=int or m['pts']<=s.t or hashlib.sha256(x).digest() not in s.allowed:raise ValueError
                    s.engine.run('observe',x)
                    s.t=m['pts']
                elif op in ('reset','end'):
                    s.engine.run('reset',None)
                    s.key=m['next'] if op=='reset' else None
                    s.t=-1
                    if not s.key:s.engine=None
                else:raise ValueError
                payload=b'{}'
            elif self.path=='/api/chat':
                if not s.key or m['model']!=s.key or m['stream'] is not True:raise ValueError
                tail=m['messages'][-1]
                if tail['role']!='user' or any('images' in msg for msg in m['messages']):raise ValueError
                q=tail['content']
                if q not in [r['q'] for r in DATA]:raise ValueError
                try:
                    ans=s.engine.run('query',q)
                except Exception as exc:
                    print('Inference failed:',exc,flush=True)
                    return self.send_error(500)
                payload=b''.join((json.dumps(dict(message=dict(role='assistant',content=text),done=done))+'\n').encode() for text,done in [(ans,False),('',True)])
                s.chats+=1
            else:raise ValueError
        except (ValueError,KeyError,IndexError,TypeError):return self.send_error(409)
        self.send_response(200)
        self.send_header('Content-Type','application/x-ndjson')
        self.send_header('Content-Length',str(len(payload)))
        self.end_headers()
        half=payload.find(b'\n')+1
        if half:
            self.wfile.write(payload[:half]);self.wfile.flush();time.sleep(.035)
        self.wfile.write(payload[half:])
class Local(HTTPServer):
    def get_request(self):
        c,a=super().get_request()
        c.settimeout(5)
        return c,a
def report(rows,mode):
    folder=HERE/'outputs'
    folder.mkdir(exist_ok=True)
    (folder/(mode+'.json')).write_text(json.dumps(rows,indent=2),encoding='utf8')
    doc=['<!doctype html><meta charset="utf-8"><title>DeskMate replay</title>',
         '<style>body{max-width:980px;margin:3em auto;background:#101722;color:#f2f5fb;font:17px system-ui;padding:1em}img{width:19%;margin-right:1%}pre{overflow:auto;background:#192537;padding:16px}summary{padding:10px;cursor:pointer}h2{margin-top:2em}</style>',
         '<h1>DeskMate / '+mode+'</h1>', '<p>'+('Simulated answers for testing IPC. No neural model used.' if mode=='mock' else ('Local vision provider with external PNG history.' if mode=='external' else 'Frozen Qwen3.5-4B with generated inputs.'))+'</p>']
    for row in rows:
        doc.extend(['<h2>'+row['id'].title()+' interruption</h2>',html.escape(row['q'])+'<p>'])
        for name in ['blue','blue',row['id'],'blue','blue']:
            doc.append('<img alt="'+name+'" src="data:image/png;base64,'+base64.b64encode(card(name)).decode()+'">')
        doc.append('</p>')
        for arm in ('memory','latest','reset'):
            v=row[arm]
            doc.append(f'<details><summary>{arm} / {v["answer"]} / {v["ms"]:.0f} ms</summary><pre>'+html.escape(v['display'].rstrip())+'</pre></details>')
    dest=folder/(mode+'.html')
    dest.write_text(''.join(doc),encoding='utf8')
    print('Saved',dest)

def replay(mode,choice,provider=None):
    if mode=='external':
        from external import factory as external_factory
        factory=external_factory(provider)
    else:
        factory=Mock if mode=='mock' else real()
    images={n:card(n) for n in ('red','blue','green')}
    rows=[]
    with Local(('127.0.0.1',0),Handler) as s:
        s.factory=factory;s.master=secrets.token_hex(24);s.key=None;s.chats=0
        s.allowed={hashlib.sha256(x).digest() for x in images.values()}
        env={k:v for k,v in os.environ.items() if 'proxy' not in k.lower()}
        env['NO_PROXY']='*'
        sandbox=HERE/'.work/session'
        sandbox.mkdir(exist_ok=True)
        for var in ('USERPROFILE','HOME','APPDATA','LOCALAPPDATA'):env[var]=str(sandbox)
        p=subprocess.Popen([EXE,'--fixture-console'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='utf8',env=env,cwd=sandbox)
        worker=threading.Thread(target=s.serve_forever,daemon=True)
        worker.start()
        def call(op,key,expect=200,**fields):
            print(json.dumps(dict(op=op,key=key,port=s.server_port,**fields)),file=p.stdin,flush=True)
            line=p.stdout.readline()
            if not line:raise RuntimeError('Console stopped. Check local named pipe permissions and the Rust error above.')
            res=json.loads(line)
            if op=='ask':assert res['reply']['finished']
            else:assert res['reply']['status']==expect,res
            return res
        try:
            previous=None
            for item in DATA:
                if choice!='both' and choice!=item['id']:continue
                row=dict(item,updates=[])
                print('\nBlue > blue >',item['id'],'> blue > blue\n'+item['q'],flush=True)
                for arm in ('memory','latest'):
                    key=secrets.token_hex(24)
                    call('start',s.master,next=key,latest=arm=='latest')
                    def frame(key,t,name,status=200):
                        return call('frame',key,status,pts=t,png=base64.b64encode(images[name]).decode())
                    if previous:frame(previous,3000,'blue',409)
                    start=time.monotonic()
                    for i,name in enumerate(['blue','blue',item['id'],'blue','blue']):
                        time.sleep(max(0,start+i*.5-time.monotonic()))
                        x=frame(key,i*500,name)
                        row['updates'].append(dict(arm=arm,pts=i*500,ms=x['ms']))
                    frame(key,2000,'blue',409)
                    frame(key,1500,'blue',409)
                    call('frame',key,409,pts=2500,png='YWJj')
                    def ask(which):
                        print(which,flush=True)
                        a=call('ask',key,q=item['q'])
                        out=dict(answer=a['reply']['text'],display=a['reply']['display'],polls=a['reply']['polls'],ms=a['ms'],**s.engine.last)
                        assert '[1 Live]' in out['display'] and out['answer']+' - ' in out['display']
                        return out
                    row[arm]=ask(arm)
                    if arm=='memory':
                        old=key;key=secrets.token_hex(24)
                        call('reset',old,next=key)
                        frame(old,3000,'blue',409)
                        row['reset']=ask('reset')
                    call('end',key);previous=key
                if mode=='mock':assert [row[m]['answer'] for m in ('memory','latest','reset')]==list('AAD')
                rows.append(row)
            assert s.chats==3*len(rows)
        finally:
            p.stdin.close()
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:p.kill();p.wait()
            s.shutdown();worker.join()
        assert p.returncode==0
    report(rows,mode)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O to keep checks enabled')
    parser=argparse.ArgumentParser(description='Windows DeskMate fixture Console')
    parser.add_argument('mode',nargs='?',default='mock',choices=['mock','external','gpu'])
    parser.add_argument('--scene',choices=['red','green','both'],default='both')
    parser.add_argument('--provider',choices=['ollama','openai'],default='ollama')
    parser.add_argument('--model',help='Installed local vision model identifier')
    parser.add_argument('--port',type=int,help='Loopback provider port')
    parser.add_argument('--vision',action='store_true',help='Confirm multi-image support for a local OpenAI-compatible server')
    args=parser.parse_args()
    os.chdir(HERE)
    provider=None
    if args.mode=='external':
        from external import Provider
        try:
            provider=Provider(args.provider,args.model,args.port,args.vision)
        except (OSError,ValueError,KeyError,IndexError) as e:
            parser.error(f'{e} Check your local vision server. No model is auto-installed.')
    if not EXE.exists():build()
    if provider:
        try:provider.prepare(card('blue'))
        except (OSError,ValueError,KeyError,IndexError) as e:parser.error(f'Local vision check failed: {e}')
    print({'mock':'SIMULATED IPC check, fixed replies. No model loaded.',
           'external':'External memory, local provider '+str(args.model),
           'gpu':'Internal Qwen3.5-4B memory, synthetic cards.'}[args.mode],flush=True)
    replay(args.mode,args.scene,provider)
