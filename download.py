import concurrent.futures,hashlib,json,subprocess,time,sys,os,urllib.request
from pathlib import Path
repo,rev,target=sys.argv[1:4]
target=Path(target)
with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true') as r: d=json.load(r)
assert d["sha"]==rev
target.mkdir(exist_ok=True,parents=True)
def fetch(it):
    f=it['rfilename']
    if repo.startswith("ggml-org"):
        if f!='Clef-Q8_0.gguf':return
    elif not (f.endswith(('.safetensors','.json','.model','.py')) or f=='LICENSE'):return
    dst=target/f
    h=it.get('lfs',{}).get('sha256')
    if dst.exists() and dst.stat().st_size==it['size']:
        if not h or hashlib.file_digest(dst.open('rb'),'sha256').hexdigest()==h: return
        raise RuntimeError(str(dst)+' already exists with different contents')
    tmp=Path(str(dst)+'.part')
    print(time.ctime(),'fetch',f,it['size'],flush=True)
    for n in range(5):
        p=subprocess.run(['curl','--fail','--location','--silent','--show-error','--connect-timeout','30','--speed-time','90','--speed-limit','5000','-C','-','-o',str(tmp),f'https://huggingface.co/{repo}/resolve/{rev}/{f}?download=true&attempt={n}'])
        if tmp.exists() and tmp.stat().st_size==it['size']:break
        time.sleep(3+n*3)
    assert tmp.stat().st_size==it['size'],f
    digest=hashlib.file_digest(tmp.open('rb'),'sha256').hexdigest()
    assert not h or digest==h,f
    tmp.rename(dst)
    print(time.ctime(),'done',f,digest,flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(fetch,d['siblings']))
print(time.ctime(),'download complete',flush=True)
