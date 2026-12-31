"""DeskMate desktop. Screen acquisition is disabled until explicit session consent."""
import argparse,multiprocessing as mp,os,sys,time,json,queue
from pathlib import Path
from build_console import ROOT,APP,build

def work(config,commands,responses,stop):
    from guide import Session,sample
    session=None
    try:
        session=Session(config)
        responses.put(('ready',session.proc.pid))
        while not stop.is_set():
            try:op,payload=commands.get(timeout=.2)
            except queue.Empty:continue
            if op=='frame':
                if payload=='screen':
                    from PIL import ImageGrab
                    image=ImageGrab.grab(all_screens=False,include_layered_windows=False)
                    image.thumbnail((1280,800))
                else:image=sample(payload)
                if stop.is_set():break
                session.observe(image)
                image.thumbnail((360,203))
                responses.put(('frame',(session.count,image)))
            elif op=='reset':
                session.reset()
                responses.put(('clear',session.count))
            elif op=='ask':
                responses.put(('reply',session.ask(payload)))
    except Exception as e:responses.put(('error',f'{type(e).__name__}: {e}'))
    finally:
        if session:session.close()

def launch(args):
    import tkinter as tk
    from tkinter import ttk,messagebox
    from PIL import ImageTk
    root=tk.Tk()
    root.title('DeskMate  |  Guide')
    root.geometry('970x670')
    root.minsize(855,560)
    if args.check:root.withdraw()
    bg='#f3f5fa';ink='#152843';muted='#50627c';blue='#1e50c6'
    root.configure(bg=bg)
    root.option_add('*Font',('Segoe UI',10))
    style=ttk.Style()
    style.theme_use('clam')
    style.configure('TButton',padding=(13,8),background='#e3e9f4',foreground=ink,borderwidth=0)
    style.configure('Go.TButton',background=blue,foreground='white')
    style.map('Go.TButton',background=[('active','#173ea0'),('disabled','#b1bed1')])
    style.configure('TCombobox',padding=6)
    head=tk.Frame(root,bg=ink,padx=24,pady=14);head.pack(fill='x')
    tk.Label(head,text='DeskMate',bg=ink,fg='white',font=('Segoe UI',19,'bold')).pack(side='left')
    tk.Label(head,text='READ-ONLY GUIDE',bg=ink,fg='#a6c9ff').pack(side='right')
    status=tk.StringVar(value='Stopped  /  No capture')
    foot=tk.Label(root,textvariable=status,bg=bg,fg=muted,anchor='w',padx=22,pady=12,wraplength=810,justify='left')
    foot.pack(side='bottom',fill='x')
    main=tk.Frame(root,bg=bg,padx=20,pady=15);main.pack(fill='both',expand=True)
    side=tk.Frame(main,bg='white',padx=16,pady=10,width=325);side.pack(side='left',fill='y')
    side.pack_propagate(False)
    chat=tk.Frame(main,bg='white',padx=16,pady=15);chat.pack(side='right',fill='both',expand=True,padx=(14,0))
    def label(parent,text):
        tk.Label(parent,text=text,bg='white',fg=muted,anchor='w',font=('Segoe UI',10,'bold')).pack(fill='x',pady=(6,3))
    def combo(items):
        w=ttk.Combobox(side,values=items,state='readonly')
        w.current(0);w.pack(fill='x')
        return w
    label(side,'Source')
    source=combo(['Sample project board','Primary screen'])
    label(side,'Memory and model')
    modes=['External / Ollama','External / local OpenAI API','Internal / Qwen3.5-4B']
    mode=combo(modes)
    mode.current(['ollama','openai','internal'].index(args.mode))
    label(side,'Model ID and local port')
    fields=tk.Frame(side,bg='white');fields.pack(fill='x')
    model=ttk.Entry(fields);port=ttk.Entry(fields,width=7)
    port.pack(side='right',ipady=5);model.pack(side='left',fill='x',expand=True,ipady=5)
    def defaults(event=None):
        for w,v in [(model,args.model or ['qwen3.5:4b','','Qwen3.5-4B'][mode.current()]),(port,['11434','1234',''][mode.current()])]:
            w.configure(state='normal');w.delete(0,'end');w.insert(0,v)
            if mode.current()==2:w.configure(state='disabled')
    defaults();mode.bind('<<ComboboxSelected>>',defaults)
    label(side,'Latest observation')
    preview=tk.Label(side,text='No frames',bg=bg,fg=muted)
    preview.pack(fill='both',expand=True,pady=(2,8))
    controls=tk.Frame(side,bg='white');controls.pack(fill='x')
    label(chat,'Ask about what changed')
    box=tk.Text(chat,wrap='word',bg='white',fg=ink,relief='flat',padx=4,pady=8,state='disabled',width=20,height=8,exportselection=False)
    box.tag_configure('title',foreground=blue,font=('Segoe UI',10,'bold'))
    box.pack(fill='both',expand=True)
    def write(who,text,clear=False):
        box.configure(state='normal')
        if clear:box.delete('1.0','end')
        box.insert('end',who+'\n','title');box.insert('end',text+'\n\n')
        box.see('end');box.configure(state='disabled')
    write('Welcome','Choose a source and memory mode, then press Start. The sample board changes every few seconds. Try asking what changed.\n\nNo screen access on startup. Answers can be wrong. Stop clears the session.')
    entry=ttk.Entry(chat,exportselection=False);entry.pack(fill='x',ipady=8,pady=5)
    class State:
        proc=None
        phase='stopped'
        count=0
        test=[]
        failure=False
        pending=None
        image=None
        next_frame=0
        paused=False
    st=State()
    def phase(v,text):
        st.phase=v;status.set(text)
        idle=v=='stopped'
        for w in (mode,source):w.configure(state='readonly' if idle else 'disabled')
        for w in (model,port):w.configure(state='normal' if idle and mode.current()!=2 else 'disabled')
        for w,enabled in [(startbtn,idle),(stopbtn,not idle),(resetbtn,v in ('watch','frame','reply')),(send,v in ('watch','frame') and st.count>0 and not st.pending)]:
            w.configure(state='normal' if enabled else 'disabled')
    def stop():
        if st.proc:
            st.stop.set();st.proc.join(.5)
            if st.proc.is_alive():st.proc.terminate();st.proc.join(2)
            st.proc=None
        st.count=0;st.pending=None;st.image=None
        preview.configure(image='',text='No frames')
        entry.delete(0,'end')
        write('Stopped','Session closed. No capture.',True)
        phase('stopped','Stopped  /  No capture')
    def fail(msg):
        stop();st.failure=True
        write('Could not continue',msg,True)
        status.set('Check the selected model, local server and available memory.')
        if args.check:print(msg,flush=True);root.quit()
    def start():
        live=source.current()==1
        idx=mode.current()
        if args.check and live:raise RuntimeError('Checks are sample-only')
        if live and not messagebox.askyesno('Share primary screen?', 'Until stopped, DeskMate will read the primary screen about once per second, including other visible windows. Close sensitive content first. This session is read-only. Continue?'):return
        if idx!=2 and not args.check and not messagebox.askyesno('Allow local model requests?',f'On Ask, up to three images and your question will go to 127.0.0.1:{port.get()} using {model.get()}. Confirm this is a trusted local vision server with multi-image support. It may log requests. Continue?'):return
        try:
            config=(['ollama','openai','internal'][idx],model.get().strip(),int(port.get()) if idx!=2 else None,True)
            st.commands=mp.Queue(2);st.responses=mp.Queue();st.stop=mp.Event()
            st.proc=mp.Process(target=work,args=(config,st.commands,st.responses,st.stop),daemon=True)
            st.proc.start();st.next_frame=0;st.live=live;st.paused=False
            write('Starting',source.get()+'  /  '+mode.get(),True)
            phase('loading','Loading local model and Console…')
        except Exception as e:fail(str(e))
    def reset():
        if st.phase=='reply':
            stop();return
        st.pending=None;st.commands.put(('reset',None))
        st.count=0;st.image=None
        entry.delete(0,'end');preview.configure(image='',text='Clearing…')
        phase('clearing','Clearing session…')
    def ask(event=None):
        text=entry.get().strip()
        if not text or st.pending or not st.count or st.phase not in ('watch','frame'):return
        if len(text)>1200:status.set('Use at most 1200 characters.');return
        st.pending=text;entry.delete(0,'end')
        write('You',text)
        phase(st.phase,'Question queued')
    def close():stop();root.quit()
    startbtn=ttk.Button(controls,text='Start',style='Go.TButton',command=start)
    stopbtn=ttk.Button(controls,text='Stop',command=stop)
    resetbtn=ttk.Button(controls,text='Reset',command=reset)
    for btn in (startbtn,resetbtn,stopbtn):btn.pack(side='left',expand=True,fill='x',padx=2)
    send=ttk.Button(chat,text='Ask DeskMate',style='Go.TButton',command=ask)
    send.pack(anchor='e',pady=(5,0))
    entry.bind('<Return>',ask)
    root.protocol('WM_DELETE_WINDOW',close)
    phase('stopped','Stopped  /  No capture')
    def tick():
        try:
            if st.proc:
                try:event,data=st.responses.get_nowait()
                except queue.Empty:
                    if not st.proc.is_alive():raise RuntimeError('Model worker stopped unexpectedly.')
                    event=None
                if event=='error':fail(data)
                elif event=='ready':phase('watch','Ready')
                elif event=='clear':
                    assert data==0
                    write('Guide','Memory cleared. Starting a fresh history.',True)
                    phase('watch','Reset complete')
                    if args.check:
                        assert not st.count and not st.pending and 'Memory cleared' in box.get('1.0','end')
                        stop()
                        print('PASS reset and stop',flush=True)
                        root.quit()
                elif event=='frame' and st.phase!='clearing':
                    st.count,im=data
                    im.thumbnail((288,165))
                    st.image=ImageTk.PhotoImage(im)
                    preview.configure(image=st.image,text='')
                    phase('watch',source.get()+f'  /  {st.count} frames  /  Read only')
                    if args.check and st.count==6:
                        entry.insert(0,'What is the current project status and what was it earlier?')
                        ask()
                elif event=='reply':
                    text=data['text'];write('DeskMate',text)
                    phase('watch','Answer delivered  /  Read only')
                    if args.check:
                        assert text and text in box.get('1.0','end') and 'Assistant' in data['display']
                        assert 'did not complete' not in text and 'No answer available' not in text
                        print(json.dumps(dict(mode=args.mode,answer=text,polls=data['polls'],frames=st.count)),flush=True)
                        reset()
                if st.phase=='watch':
                    if st.pending:
                        st.commands.put(('ask',st.pending));st.pending=None
                        phase('reply','Answering…  /  Sampling paused')
                    elif time.monotonic()>=st.next_frame:
                        st.commands.put(('frame','screen' if st.live else st.count))
                        st.next_frame=time.monotonic()+(0.15 if args.check else 1)
                        phase('frame',source.get()+'  /  Sampling')
        except Exception as e:fail(str(e) or type(e).__name__)
        root.after(65,tick)
    if args.check:
        root.after(50,start)
        root.after(220000,lambda:fail('Test timeout'))
    root.after(80,tick)
    try:root.mainloop()
    finally:stop();root.destroy()
    return int(st.failure)

if __name__=='__main__':
    mp.freeze_support()
    os.chdir(ROOT)
    parser=argparse.ArgumentParser(description='DeskMate read-only desktop')
    parser.add_argument('--mode',choices=['ollama','openai','internal'],default='ollama')
    parser.add_argument('--model')
    parser.add_argument('--check',action='store_true',help='Run hidden window test with generated inputs only. External modes authorize local synthetic requests.')
    args=parser.parse_args()
    if not APP.exists():build(True)
    sys.exit(launch(args))
