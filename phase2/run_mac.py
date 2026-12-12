"""Single-block driver. Run inside an isolated Mac experiment directory."""
import argparse, concurrent.futures, datetime, hashlib, http.client, json, math, os
import pathlib, plistlib, random, re, signal, socket, subprocess, threading, time
Path = pathlib.Path
p = argparse.ArgumentParser()
p.add_argument('name')
p.add_argument('fixture',type=Path)
p.add_argument('--engine',default='build')
p.add_argument('--weights',default='Clef-2-Q8_0.gguf')
p.add_argument('--devices',default='0,1,2,3', help="comma-separated IDs, colon-separated replicas")
p.add_argument('--ngl',default='99')
p.add_argument('--ub',type=int,default=512)
p.add_argument('--ctx',type=int,default=2048)
p.add_argument('--rate',type=float,default=0,help='Open-loop schedule in records/second, queue late arrivals client-side')
p.add_argument('--clients',type=int,default=1)
p.add_argument('--rep',type=int,default=1)
p.add_argument('--limit',type=int)
p.add_argument('--select',default='.')
p.add_argument('--seed',type=int,default=861)
p.add_argument('--ordered',action='store_true')
p.add_argument('--profile',action='store_true')
p.add_argument('--no-trace',action='store_true')
p.add_argument('--no-telemetry',action='store_true')
p.add_argument('--allow-reject',action='store_true')
p.add_argument('--port',type=int,default=19172)
p.add_argument('--warm',type=int,default=2)
p.add_argument('--env',action='append',default=[])
a=p.parse_args()
assert re.fullmatch('[A-Za-z0-9_-]+',a.name)
root=Path('raw')/a.name
root.mkdir(parents=True)
lock=threading.Lock()
stop=threading.Event()
procs=[]
logs=[]
times=time.monotonic
start=times()
def at():return round(times()-start,5)
def emit(obj,f):
    with lock:
        print(json.dumps(obj,separators=(',',':'),allow_nan=False),file=f,flush=True)
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def sha(f):return hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
def run(cmd):return subprocess.check_output(cmd.split(),timeout=5)
def telemetry():
    # IORegistry can list the same accelerator twice. Keep the first entry per registry id.
    with (root/'samples.jsonl').open('w') as f:
        while not stop.is_set():
            try:
                t=at()
                g={}
                for x in plistlib.loads(run('ioreg -a -r -c IOAccelerator -d 1')):
                    s=x.get('PerformanceStatistics',{})
                    g.setdefault(x['IORegistryEntryID'],[s.get(k) for k in ('inUseVidMemoryBytes','Device Utilization %','vramFreeBytes','inUseSysMemoryBytes')])
                rss=[]
                for proc in procs:
                    if proc.poll() is None:
                        rss.append(int(run('ps -p %s -o rss='%proc.pid))*1024)
                emit(dict(t=t,gpu=[g[k] for k in sorted(g)],rss=rss,end=at()),f)
            except Exception as exc:emit(dict(t=at(),error=str(exc)[:125]),f)
            stop.wait(.33)
def conn(idx,timeout=600):
    return http.client.HTTPConnection('127.0.0.1',a.port+idx,timeout=timeout)
def launch(i,devs):
    with socket.socket() as s:s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);s.bind(('127.0.0.1',a.port+i))
    cmd=[str(binary),'-m',str(model),'--alias','clef-2','--host','127.0.0.1','--port',str(a.port+i),'-np','1','-c',str(max(a.ctx,a.ub)),'-b',str(a.ub),'-ub',str(a.ub),'-ngl',a.ngl,'--split-mode','layer','--fit','off','-fa','on','-ctk','f16','-ctv','f16','--no-mmproj','--no-context-shift','--cache-ram','0','--ctx-checkpoints','0','--no-webui','--no-warmup','--timeout','900','-lv','4']
    env=dict(GGML_METAL_DEVICES=str(len(devs.split(','))),GGML_METAL_DEVICE_LIST=devs,TOSH_FA_AMD='1')
    if not a.no_trace:env['CLEF_TRACE']='1'
    if a.profile:env['CLEF_PROFILE']='1'
    env.update(dict(v.split('=',1) for v in a.env))
    log=(root/f'server-{i}.log').open('wb');logs.append(log)
    proc=subprocess.Popen(cmd,stdout=log,stderr=log,env={**os.environ,**env})
    procs.append(proc)
    meta['launches'].append(dict(cmd=[x.replace(str(Path.home()),'~') for x in cmd],env=env))
    (root/'meta.json').write_text(json.dumps(meta,indent=2))
    for _ in range(480):
        if proc.poll()!=None:raise RuntimeError('load failed',proc.returncode)
        c=conn(i,3)
        try:
            c.request('GET','/health');r=c.getresponse();r.read()
            if r.status==200:break
        except OSError:pass
        finally:c.close()
        time.sleep(.5)
    else:raise TimeoutError('model load')
    print(now(),'ready',devs,round(at(),1),flush=True)
def infer(c,i,x,phase,rep,j,client):
    record=x['record']
    due=None
    if phase=='test' and a.rate:
        due=round(meta['zero']+j/a.rate,5)
        time.sleep(max(0,due-at()))
    t=at()
    body=json.dumps(record,ensure_ascii=False,separators=(',',':')).encode()
    c.request('POST','/v1/systemone',body,{'Content-Type':'application/json'})
    r=c.getresponse();raw=r.read();end=at()
    info=dict(index=j,rep=rep,phase=phase,due=due,t=t,end=end,ms=round((end-t)*1000,4),client=client,server=i,
        id=x['id'],condition=x.get('condition',''),status=r.status,body=hashlib.sha256(body).hexdigest())
    reply=json.loads(raw)
    emit(dict(**info,response=reply),out)
    if r.status!=200:
        print('rejected',info['id'],r.status,str(reply)[:230],flush=True)
        if a.allow_reject and 'batch' in str(reply):return
        raise ValueError(r.status,str(reply)[:320])
    assert reply['usage']['output_tokens']==0 and set(reply['answers'])==set(record['questions'])
    n=reply['usage']['input_tokens']
    if 'tokens' in x:assert x['tokens']==n,(x['tokens'],n)
    if not a.no_trace:
        tr=reply['trace']
        assert tr['head_tokens']==tr['total_tokens']==n and tr['head_calls']==1,tr
        assert tr['token_hash']==tr['head_hash'] and tr['questions']==len(record['questions']),tr
    for k,q in record['questions'].items():
        ans=reply['answers'][k]
        assert ans['type']==q['type']
        if q['type']=='noul':assert 0<=ans['noul']<=1
        else:
            ps=ans['probabilities']
            assert len(ps)==len(q['criteria']) and all(0<=v<=1 for v in ps.values()) and abs(sum(ps.values())-1)<1e-4
    if j<5 or j%20==0:print(now(),phase,j,x['id'],x.get('condition'),n,info['ms'],flush=True)
def work(k):
    i=k%len(devices)
    c=conn(i)
    try:
        for w in range(a.warm):
            infer(c,i,warm,'warm',0,w,k)
        barrier.wait(timeout=180)
        for j,rep,x in jobs[k::a.clients]:
            if stop.is_set():break
            infer(c,i,x,'test',rep,j,k)
    except BaseException:
        stop.set();barrier.abort();raise
    finally:c.close()
def quit_run(sig,frame):
    stop.set()
    for proc in procs:
        if proc.poll() is None:proc.terminate()
    raise SystemExit(sig)
signal.signal(signal.SIGTERM,quit_run)
binary=Path(a.engine)/'bin/llama-server'
model=(Path('models') if a.weights.startswith('E') else Path.home()/'models')/a.weights
devices=a.devices.split(':')
assert len(devices)<=a.clients
data=[x for x in map(json.loads,a.fixture.read_text().splitlines()) if re.search(a.select,x['id']+'/'+x.get('condition',''))][:a.limit]
assert data
warm=dict(id='warm',record=json.loads(Path('smoke.json').read_text()))
jobs=[]
rng=random.Random(a.seed)
for rep in range(a.rep):
    order=data.copy()
    if not a.ordered:rng.shuffle(order)
    for row in order:jobs.append((len(jobs),rep,row))
meta=dict(start=now(),args=vars(a)|dict(fixture=str(a.fixture)),engine_sha=sha(binary),input_sha=sha(a.fixture),bytes=model.stat().st_size,launches=[],jobs=len(jobs),swap=run('sysctl -n vm.swapusage').decode().strip())
def start_batch():
    meta['zero']=at()
barrier=threading.Barrier(a.clients,action=start_batch)
monitor=threading.Thread(target=telemetry,daemon=True)
with (root/'rows.jsonl').open('x') as out:
    try:
        for i,devs in enumerate(devices):launch(i,devs)
        if not a.no_telemetry:monitor.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.clients) as pool:
            list(pool.map(work,range(a.clients)))
        meta['complete']=True
    finally:
        stop.set()
        if monitor.is_alive():monitor.join(timeout=6)
        for proc in procs:
            if proc.poll() is None:proc.terminate()
        for proc in procs:
            try:proc.wait(timeout=15)
            except subprocess.TimeoutExpired:proc.kill();proc.wait()
        for log in logs:log.close()
        meta.update(end=now(),seconds=at(),exit_codes=[p.returncode for p in procs])
        (root/'meta.json').write_text(json.dumps(meta,indent=2))
        for path in root.glob('server-*.log'):
            s=path.read_text(errors='replace').replace(str(Path.home()),'~')
            groups={}
            s=re.sub(r'peer group (\d+)',lambda m:'peer group '+groups.setdefault(m[1],chr(65+len(groups))),s)
            path.write_text(s)
        print(now(),a.name,'done',meta.get('complete',False),flush=True)
