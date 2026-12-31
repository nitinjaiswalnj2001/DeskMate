#[path="../../tests/control_support.rs"] mod support;
use deskdive::{control::ExecutionMode,daemon::*,tui::Console,models::{brain,BrainInput,BrainEvent,Ctx,ProfileConfig}};
use futures::{stream,StreamExt,TryStreamExt};
use serde_json::{Value,json};
use std::{io::{self,BufRead,Write},sync::{Arc,Mutex},time::Duration};
use tokio::time::{sleep,Instant};
use uuid::Uuid;
type Job=Option<(Uuid,tokio::task::JoinHandle<String>)>;
fn reject()->IpcResponse{IpcResponse::Error{code:"blocked".into(),message:"fixture only".into()}}
async fn answer(key:String,url:String,q:String)->String{
    let profile=ProfileConfig{adapter:"ollama".into(),model:Some(key),endpoint:Some(url),api_key_env:None,thinking:Some(false),..Default::default()};
    let brain=brain::build(&profile,None).unwrap();
    let ctx=Ctx{budget:None,memory:Default::default(),execution_mode:ExecutionMode::Guide,command_origin:None,
        session_id:Uuid::new_v4().to_string(),generation_id:1,deadline:Instant::now()+Duration::from_secs(45),cancellation_token:Default::default()};
    let mut events=brain.open(ctx,stream::iter([BrainInput::Text(q.clone())]).boxed());
    let mut text=String::new();
    let mut done=false;
    while let Some(e)=events.try_next().await.unwrap(){
        match e{
            BrainEvent::TextDelta(s)=>text.push_str(&s),
            BrainEvent::Finished=>done=true,
            BrainEvent::EpochStarted{..}|BrainEvent::WaitingOnModel{..}=>(),
            _=>panic!("non-text event")
        }
    }
    assert!(done && ["A","B","C","D"].contains(&text.as_str()));
    let marker=format!(" {}) ",text);
    let option=q.split_once(&marker).unwrap().1.split(" B) ").next().unwrap().split(" C) ").next().unwrap().split(" D) ").next().unwrap();
    format!("{text} - {option}")
}
fn draw(c:&Console)->String{
    let mut term=ratatui::Terminal::new(ratatui::backend::TestBackend::new(118,48)).unwrap();
    let f=term.draw(|f|c.render(f)).unwrap();
    f.buffer.content().chunks(118).map(|line|line.iter().map(|c|c.symbol()).collect::<String>().trim_end().to_owned()).collect::<Vec<_>>().join("\n")
}
#[tokio::main(worker_threads=2)]
async fn main(){
    assert_eq!(std::env::args().nth(1).as_deref(),Some("--fixture-console"));
    let fake=Arc::new(support::Harness::default());
    fake.capture_only.store(true,std::sync::atomic::Ordering::SeqCst);
    let mut cfg=support::config();cfg.execution_mode=ExecutionMode::Guide;
    let control=fake.start_with_config(cfg).await;
    let mut app=deskdive::config::AppConfig::default();app.control.execution_mode=ExecutionMode::Guide;
    let server=DaemonServer::new(control,Arc::new(deskdive::overlay::FakeOverlay::new()),std::env::current_dir().unwrap().join("fixture.toml"),&app,
        deskdive::telemetry::JsonlLedger::new(std::env::current_dir().unwrap().join("ledger")).unwrap()).unwrap();
    let path=std::path::PathBuf::from(format!(r"\\.\pipe\desk-fixture-{}",Uuid::new_v4()));
    let mut rx=ipc::recorded_listener(path.clone(),server).unwrap();
    let next=Arc::new(Mutex::new(None::<(Uuid,String,String,String)>));
    let ticket=next.clone();
    tokio::spawn(async move{
        let mut job:Job=None;
        while let Some((req,ch))=rx.recv().await{
            let result=match req{
                ShellRequest::Start{request_id,prompt} if job.is_none()=>{
                    let t=ticket.lock().unwrap().take();
                    if let Some((id,k,u,q))=t && id==request_id && q==prompt {
                        job=Some((id,tokio::spawn(answer(k,u,q))));IpcResponse::Accepted
                    }else{reject()}
                },
                ShellRequest::Read{request_id} if job.as_ref().is_some_and(|x|x.0==request_id)=>{
                    if job.as_ref().unwrap().1.is_finished(){
                        let text=job.take().unwrap().1.await.unwrap();
                        IpcResponse::Shell{outcome:Some(deskdive::control::CommandOutcome::Completed),text:Some(text),error:None}
                    }else{IpcResponse::Shell{outcome:None,text:None,error:None}}
                },
                ShellRequest::Cancel{request_id} if job.as_ref().is_some_and(|x|x.0==request_id)=>{
                    job.take().unwrap().1.abort();IpcResponse::Accepted
                },
                ShellRequest::NewSession=>{if let Some((_,j))=job.take(){j.abort();}IpcResponse::Accepted},
                _=>reject()
            };let _=ch.send(result);
        }
    });
    let http=reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(45)).build().unwrap();
    let mut client=LocalIpcClient::new(path.clone());
    let mut ui=Console::default();
    ui.receive_current(client.current_status().await.unwrap());
    assert_eq!(ui.settings.mode,ExecutionMode::Guide);
    let mut session=String::new();
    for line in io::stdin().lock().lines(){
        let m:Value=serde_json::from_str(&line.unwrap()).unwrap();
        let port=m["port"].as_u64().unwrap();assert!((1024..=65535).contains(&port));
        let url=format!("http://127.0.0.1:{port}");
        let op=m["op"].as_str().unwrap();
        let key=m["key"].as_str().unwrap();
        let t=Instant::now();
        let reply=if op=="ask"||op=="cancel"{
            assert_eq!(key,session);
            let id=Uuid::new_v4();let q=m["q"].as_str().unwrap().to_string();
            *next.lock().unwrap()=Some((id,key.into(),url,q.clone()));
            let start=ui.recorded_start(id,q);
            ui.send(&client,start).await.unwrap();
            client=LocalIpcClient::new(path.clone());
            ui.receive_current(client.current_status().await.unwrap());
            if op=="cancel"{
                sleep(Duration::from_millis(65)).await;
                assert!(matches!(client.request(IpcRequest::Shell(ShellRequest::Cancel{request_id:id})).await.unwrap(),IpcResponse::Accepted));
                assert!(matches!(client.request(IpcRequest::Shell(ShellRequest::Read{request_id:id})).await.unwrap(),IpcResponse::Error{..}));
                ui=Console::default();ui.receive_current(client.current_status().await.unwrap());
                assert!(ui.recorded_text().is_none());
                json!({"cancelled":true})
            }else{
                let mut polls=0;
                while let Some(read)=ui.recorded_poll(){
                    assert!(t.elapsed().as_secs()<50);
                    ui.send(&client,read).await.unwrap();polls+=1;
                    if ui.recorded_text().is_none(){sleep(Duration::from_millis(20)).await;}
                }
                let text=ui.recorded_text().expect("no console reply");
                let display=draw(&ui);
                assert!(display.contains(&text),"{display}");
                eprintln!("Console {text} ({polls} reads)");
                json!({"text":&text[..1],"display":display,"finished":true,"polls":polls})
            }
        }else{
            assert!(["start","frame","reset","end"].contains(&op));
            let response=http.post(format!("{url}/fixture")).json(&m).send().await.unwrap();
            if response.status().is_success() && op!="frame"{
                assert!(matches!(client.request(IpcRequest::Shell(ShellRequest::NewSession)).await.unwrap(),IpcResponse::Accepted));
                session=m["next"].as_str().unwrap_or("").into();
                ui=Console::default();ui.receive_current(client.current_status().await.unwrap());
                assert!(ui.recorded_text().is_none());
            }
            json!({"status":response.status().as_u16()})
        };
        assert!(fake.applied.lock().unwrap().is_empty() && fake.goals.lock().unwrap().is_empty());
        println!("{}",json!({"reply":reply,"ms":t.elapsed().as_secs_f64()*1000.}));io::stdout().flush().unwrap();
    }
}
