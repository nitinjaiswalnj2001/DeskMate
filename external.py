"""Query-independent bounded PNG history and local-only model transports."""
import base64,http.client,json,re

class History:
    def __init__(self,latest=False):
        self.limit=1 if latest else 3
        self.frames=[]

    def observe(self,png):
        if not self.frames or self.frames[-1]!=png:
            self.frames.append(png)
            while len(self.frames)>self.limit or sum(map(len,self.frames))>2097152:
                self.frames.pop(0)

    def clear(self):
        self.frames.clear()

class Provider:
    def __init__(self,kind,model,port,vision=False):
        if not model or 'cloud' in model.lower():
            raise ValueError('Specify an installed local vision model. Cloud models are disabled.')
        self.model=model
        self.port=port or (11434 if kind=='ollama' else 1234)
        if not 1<=self.port<=65535:raise ValueError('Invalid local port')
        self.kind=kind
        if kind=='ollama':
            caps=self.post('/api/show',dict(model=model)).get('capabilities',[])
            if 'vision' not in caps:raise ValueError('Ollama did not report vision support for '+model)
            self.think='thinking' in caps
        elif not vision:
            raise ValueError('Check local server multi-image support first, then add --vision.')

    def post(self,path,obj):
        conn=http.client.HTTPConnection('127.0.0.1',self.port,timeout=90)
        try:
            conn.request('POST',path,json.dumps(obj),{'Content-Type':'application/json'})
            r=conn.getresponse()
            if r.status!=200:raise ValueError(f'Local provider returned HTTP {r.status}. Check server, port and installed model.')
            return json.loads(r.read(1000000))
        finally:conn.close()

    def prepare(self,blue):
        print('Checking local visual input before opening Console IPC...',flush=True)
        self.answer([blue], 'What color is this panel? A) red B) green C) blue D) unknown')

    def answer(self,frames,q):
        images=[base64.b64encode(x).decode('ascii') for x in frames]
        text='Images are chronological. If the interruption cannot be seen, choose D. Return just A, B, C or D. '+q
        if self.kind=='ollama':
            obj=dict(model=self.model,stream=False,messages=[dict(role='user',content=text,images=images)],
                     options=dict(temperature=0,num_predict=24,num_ctx=2048))
            if self.think:obj['think']=False
            raw=self.post('/api/chat',obj)['message']['content']
        else:
            parts=[dict(type='image_url',image_url={'url':'data:image/png;base64,'+im}) for im in images]
            parts.append(dict(type='text',text=text))
            raw=self.post('/v1/chat/completions',dict(model=self.model,stream=False,temperature=0,max_tokens=24,
                messages=[dict(role='user',content=parts)]))['choices'][0]['message']['content']
        if not isinstance(raw,str) or not re.fullmatch(r'\s*[ABCD][.)]?\s*',raw):
            raise ValueError('Expected one choice letter. Check local model vision and thinking settings.')
        return raw.strip()[0]

def factory(provider):
    class External:
        def __init__(self,latest=False):self.history=History(latest)
        def run(self,op,arg):
            if op=='reset':self.history.clear()
            elif op=='observe':self.history.observe(arg)
            else:
                frames=self.history.frames
                self.last=dict(provider=provider.kind,model=provider.model,images=len(frames),stored_bytes=sum(map(len,frames)))
                return provider.answer(frames,arg)
    return External
