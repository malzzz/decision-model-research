"""Mac loopback driver. Only projected request dictionaries enter the HTTP body."""
import argparse,concurrent.futures,datetime,gzip,hashlib,http.client,json,math,os,plistlib,re,signal,socket,subprocess,threading,time,traceback
from pathlib import Path

MODEL='8e078afd7cf9e18c4b646e3934777f781a4ef24825369b18871a4c95e94bb36b'
SERVER='09dc9e3a9366ff0b30781e6fae097864273b19467f859df7e1148cb60df6889f'
model=Path.home()/'models/Clef-2-Q8_0.gguf'
binary=Path.home()/'macpro-llama/phase-ii-clef2/lab/build/bin/llama-server'
lock=threading.Lock()
def dump(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def emit(f,x):
    with lock:print(dump(x),file=f,flush=True)
def sha(s):return hashlib.sha256(s).hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def run(cmd):return subprocess.check_output(cmd.split(),timeout=10)
def swap():return run('sysctl -n vm.swapusage').decode().strip()
def clean(s):
    return re.sub(r'peer group \d+', 'peer group [redacted]', s.replace(str(Path.home()),'~'))

def verify(job,reply,status):
    if job['variant']=='negative':
        assert status in (400,413,500) and re.search('batch|context|too long|exceed',str(reply),re.I),(status,reply)
        return
    assert status==200, (status,str(reply)[:300])
    tr=reply['trace']; n=job['tokens']
    assert reply['model']=='clef-2' and tr['valid'] and tr['head_calls']==1
    assert tr['head_tokens']==tr['total_tokens']==reply['usage']['input_tokens']==n<=4096
    assert reply['usage']['output_tokens']==0
    assert tr['prefix_tokens']==36 and tr['suffix_tokens']==18
    assert tr['state_tokens']==job['state_tokens'] and tr['state_hash']==job['state_hash']
    assert tr['schema_tokens']==n-54-tr['state_tokens']
    assert tr['head_hash']==tr['token_hash']==job['token_hash'] and tr['spans']==job['spans']
    qs=job['record']['questions']
    assert len(qs)==tr['questions']==job['fields']<=95 and len(qs)*4==tr['options']==len(tr['logits'])<=192
    assert all(math.isfinite(x) for x in tr['logits'])
    assert reply['answers'].keys()==qs.keys()
    for field,q in qs.items():
        a=reply['answers'][field]
        p=a['probabilities']
        assert a['type']=='choice' and set(p)==set(q['criteria'])==set('ABCD')
        assert abs(sum(p.values())-1)<1e-5 and all(0<=x<=1 for x in p.values())
        assert p[a['choice']]==max(p.values())

def block(name,port):
    start=time.monotonic()
    def t():return round(time.monotonic()-start,6)
    probe=name in ('four','pairs')
    devices=['0,1,2,3'] if name=='four' else ['0,1','2,3']
    root=Path('raw')/name
    spec=json.loads(Path('in',name+'.json').read_text())
    path=Path('in',name+'.jsonl.gz')
    assert sha(path.read_bytes())==spec['projection'] and spec['block']==name
    assert sha(binary.read_bytes())==SERVER and model.stat().st_size==59182134400
    assert MODEL in Path('mac-hashes.txt').read_text()
    with gzip.open(path,'rt') as f:jobs=list(map(json.loads,f))
    assert len(jobs)==spec['jobs']
    for j in jobs:
        assert sha(dump(j['record']).encode())==j['body']
        assert list(j['record'])==['state','questions']
    root.mkdir(parents=True,exist_ok=True)
    prior=sorted(root.glob('part*'))
    assert not any(json.loads((p/'meta.json').read_text()).get('complete') for p in prior if (p/'meta.json').exists())
    done=set()
    for p in prior:
        for line in (p/'rows.jsonl').open():
            z=json.loads(line)
            if z['phase']=='test' and z['valid']:done.add((z['server'],z['index']))
    folder=root/f'part{len(prior):02d}'
    folder.mkdir()
    stop=threading.Event()
    procs=[];logs=[]
    meta=dict(block=name,start=now(),projection=spec,devices=devices,port=port,model_sha=MODEL,engine_sha=SERVER,
              host_bytes=int(run('sysctl -n hw.memsize')),swap_start=swap(),attempt=len(prior),launches=[])
    def persist():
        (folder/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
    def conn(i,timeout=180):
        return http.client.HTTPConnection('127.0.0.1',port+i,timeout=timeout)
    def launch(i,dev):
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
            s.bind(('127.0.0.1',port+i))
        cmd=[str(binary),'-m',str(model),'--alias','clef-2','--host','127.0.0.1','--port',str(port+i),'-np','1',
             '-c','4096','-b','4096','-ub','4096','-ngl','99','--split-mode','layer','--fit','off','-fa','on',
             '-ctk','f16','-ctv','f16','--no-mmproj','--no-context-shift','--cache-ram','0','--ctx-checkpoints','0',
             '--no-webui','--no-warmup','--timeout','900','-lv','4']
        env=dict(GGML_METAL_DEVICES=str(len(dev.split(','))),GGML_METAL_DEVICE_LIST=dev,TOSH_FA_AMD='1',
                 CLEF_TRACE='1',CLEF_BOUNDED='1')
        log=(folder/f'server-{i}.log').open('wb');logs.append(log)
        proc=subprocess.Popen(cmd,stdout=log,stderr=log,env={**os.environ,**env})
        procs.append(proc)
        meta['launches'].append(dict(cmd=list(map(clean,cmd)),env=env,begin=t()))
        persist()
        for _ in range(480):
            if proc.poll() is not None:raise RuntimeError('model load',proc.returncode)
            c=conn(i,3)
            try:
                c.request('GET','/health');r=c.getresponse();r.read()
                if r.status==200:break
            except OSError:pass
            finally:c.close()
            time.sleep(.5)
        else:raise TimeoutError('server')
        meta['launches'][i]['ready']=t()
        print(now(),name,i,'ready',t(),flush=True)
    def sample():
        with (folder/'samples.jsonl').open('w') as f:
            while not stop.is_set():
                z={'t':t()}
                try:
                    gpu={}
                    for x in plistlib.loads(run('ioreg -a -r -c IOAccelerator -d 1')):
                        s=x.get('PerformanceStatistics',{})
                        gpu.setdefault(x['IORegistryEntryID'],[s.get(k) for k in ('inUseVidMemoryBytes','Device Utilization %','vramFreeBytes','inUseSysMemoryBytes')])
                    z.update(gpu=[gpu[k] for k in sorted(gpu)],rss=[int(run('ps -p %s -o rss='%p.pid))*1024 for p in procs],swap=swap())
                    assert len(gpu)==4
                except Exception as ex:z['error']=clean(str(ex))[:160]
                emit(f,z)
                stop.wait(.5 if probe else 2.0)
    def infer(c,i,j,phase):
        body=dump(j['record']).encode()
        before=t()
        c.request('POST','/v1/systemone',body,{'Content-Type':'application/json'})
        r=c.getresponse();payload=r.read();after=t()
        reply=json.loads(payload)
        x=dict(block=name,attempt=len(prior),server=i,phase=phase,index=j['index'],body=j['body'],
               t=before,end=after,ms=round(1000*(after-before),4),status=r.status,response=reply,valid=False)
        try:
            verify(j,reply,r.status)
            x['valid']=True
        finally:emit(out,x)
        if j['index']%100==0 or probe:print(now(),name,i,phase,j['index'],r.status,j['tokens'],x['ms'],flush=True)
    def work(i):
        c=conn(i)
        try:
            warm=min((j for j in jobs if j['variant']!='negative'),key=lambda j:j['tokens'])
            for _ in range(2):infer(c,i,warm,'warm')
            barrier.wait(timeout=180)
            for k,j in enumerate(jobs if probe else jobs[i::len(devices)]):
                if stop.is_set():raise RuntimeError('interrupted')
                if (i,j['index']) in done:continue
                if not probe and k and k%100==0:infer(c,i,warm,'sentinel')
                infer(c,i,j,'test')
        except BaseException:
            stop.set();barrier.abort();raise
        finally:c.close()
    def shutdown(signum,frame):
        stop.set()
        for p in procs:
            if p.poll() is None:p.terminate()
        raise SystemExit(signum)
    signal.signal(signal.SIGTERM,shutdown)
    monitor=threading.Thread(target=sample,daemon=True)
    barrier=threading.Barrier(len(devices),action=lambda:meta.update(zero=t()))
    with (folder/'rows.jsonl').open('x') as out:
        try:
            for i,dev in enumerate(devices):launch(i,dev)
            monitor.start()
            with concurrent.futures.ThreadPoolExecutor(len(devices)) as pool:
                list(pool.map(work,range(len(devices))))
            meta['complete']=True
        except BaseException:
            meta['error']=clean(traceback.format_exc())[-1500:]
            raise
        finally:
            stop.set()
            if monitor.is_alive():monitor.join(timeout=10)
            for p in procs:
                if p.poll() is None:p.terminate()
            for p in procs:
                try:p.wait(timeout=15)
                except subprocess.TimeoutExpired:p.kill();p.wait()
            for f in logs:f.close()
            meta.update(seconds=t(),end=now(),swap_end=swap(),codes=[p.returncode for p in procs])
            persist()
            for f in folder.glob('server-*.log'):
                raw=clean(f.read_text(errors='replace'))
                with gzip.open(str(f)+'.gz','wt') as dest:dest.write(raw)
                f.unlink()
            print(now(),name,'complete',meta.get('complete',False),flush=True)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    a=argparse.ArgumentParser()
    a.add_argument('names',nargs='+')
    a.add_argument('--port',type=int,default=19440)
    cfg=a.parse_args()
    for i,name in enumerate(cfg.names):block(name,cfg.port+2*i)
