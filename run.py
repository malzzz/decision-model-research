"""Run a single resident Clef model. Only the record is included in requests."""
from pathlib import Path
import datetime, http.client, time, sys, json, os, hashlib, math, subprocess
os.chdir(Path(__file__).resolve().parent)
model=sys.argv[1]
assert model in ('clef','clef-2')
port=int(os.getenv('PORT','18972'))
results=Path(os.environ.get('OUT','results'))
results.mkdir(exist_ok=True)
cases=Path('eval.jsonl')
assert hashlib.sha256(cases.read_bytes()).hexdigest()=='266812e7c33ac1a5fb21e21fb58ddbe745aa6dcd1225c05c08b4855ce305a61d'
rows=list(map(json.loads,cases.read_text().splitlines()))
smoke=json.loads(Path('smoke.json').read_text())
def now(): return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def run(record, key, stage):
    start=time.perf_counter()
    body=json.dumps(record,ensure_ascii=False,separators=(',',':')).encode()
    conn.request('POST','/v1/systemone',body,{'Content-Type':'application/json'})
    r=conn.getresponse()
    raw=r.read()
    ms=1000*(time.perf_counter()-start)
    if r.status!=200: raise RuntimeError(key,r.status,raw[:500])
    response=json.loads(raw)
    assert response['usage']['output_tokens']==0
    assert set(record['questions'])==set(response['answers'])
    probs={}
    for qid,q in record['questions'].items():
        answer=response['answers'][qid]
        assert answer['type']==q['type']
        if q['type']=='noul':
            p=answer['noul']
            probs[qid]={'true':p,'false':1-p}
        else:
            probs[qid]=answer['probabilities']
            keys=set(q['criteria']) if q['type']=='choice' else set(map(str,range(len(q['criteria']))))
            assert set(probs[qid])==keys
        assert all(0<=p<=1 and math.isfinite(p) for p in probs[qid].values())
        assert abs(sum(probs[qid].values())-1)<1.e-4
    pred={qid:max(ps,key=ps.get) for qid,ps in probs.items()}
    t=response['usage']['input_tokens']
    print(now(),stage,key,t,round(ms,2),pred,flush=True)
    print(json.dumps(dict(at=now(),stage=stage,id=key,model=model,
        ms=ms,tokens=t,body_sha256=hashlib.sha256(body).hexdigest(),pred=pred,probs=probs,response=response)),file=out,flush=True)
    return pred
def get(path):
    with_conn=http.client.HTTPConnection('127.0.0.1',port,timeout=3)
    try:
        with_conn.request('GET',path)
        r=with_conn.getresponse()
        return json.loads(r.read()) if r.status==200 else {}
    finally:with_conn.close()
with (results/(model+'.jsonl')).open('x') as out,(results/(model+'-server.log')).open('x') as log:
    t0=time.perf_counter()
    server=subprocess.Popen(['./serve.sh',model],stdout=log,stderr=subprocess.STDOUT)
    (results/(model+'.pid')).write_text(str(server.pid))
    try:
        for _ in range(600):
            if server.poll() is not None: raise RuntimeError('server exited',server.returncode)
            try:
                if get('/health').get('status')=='ok': break
            except OSError: pass
            time.sleep(1)
        else: raise RuntimeError('server loading timeout')
        print(now(),'ready',round(time.perf_counter()-t0,2),flush=True)
        info=get('/v1/models')
        assert info['data'][0]['id']==model,info
        (results/(model+'-info.json')).write_text(json.dumps(info,indent=2))
        conn=http.client.HTTPConnection('127.0.0.1',port,timeout=180)
        for i in range(2):
            pred=run(smoke,'invoice','warmup')
            if pred!={'status':'overdue','large':'true'}: raise ValueError(pred)
        twin=json.loads(json.dumps(smoke))
        twin['state']['invoice'].update(total=350.0,status='paid')
        assert run(twin,'invoice-reversed','warmup')=={'status':'paid','large':'false'}
        for row in rows: run(row['record'],row['id'],'paired')
        for row in rows[:5]:
            run(row['record'],row['id'],'repeat')
            for qid,q in row['record']['questions'].items():
                solo=dict(state=row['record']['state'],questions={qid:q})
                run(solo,row['id'],'single')
        conn.close()
    finally:
        if server.poll() is None:
            server.terminate()
            try:server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        print(now(),'server exit',server.returncode,flush=True)
