"""Stream temporary quantized GGUFs to the Mac's isolated scratch directory.

Verify contiguous block hashes read back from disk before atomic promotion.
"""
import argparse,concurrent.futures,hashlib,json,shlex,subprocess
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('remote')
parser.add_argument('folder',type=Path)
parser.add_argument('names',nargs='+',choices=['E2','E3','E4','E5'])
parser.add_argument('--root',default='macpro-llama/phase-ii-clef2')
args=parser.parse_args()
remote=['ssh','-o','Compression=no','-c','aes128-gcm@openssh.com',args.remote]
size=64*1024*1024
def digest(part):
    with path.open('rb') as f:
        f.seek(part*size)
        return hashlib.sha256(f.read(size)).hexdigest()
check="""
import concurrent.futures,sys,os,json,hashlib
p,final,size=sys.argv[1:];size=int(size)
def digest(i):
    with open(p,'rb') as f:
        f.seek(i*size)
        return hashlib.sha256(f.read(size)).hexdigest()
x=json.load(sys.stdin)
assert os.path.getsize(p)==x['bytes']
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    assert list(pool.map(digest,range(len(x['chunks']))))==x['chunks']
if p!=final:
    assert not os.path.exists(final)
    os.rename(p,final)
"""
for name in args.names:
    path=args.folder/(name+'.gguf')
    info=json.loads((args.folder/(name+'.json')).read_text())
    assert path.stat().st_size==info['bytes']
    dst=shlex.quote(args.root)
    tmp='models/'+name+'.part';file='models/'+name+'.gguf'
    exists=subprocess.call(remote+[f'cd {dst} && test -f {file}'])==0
    if not exists:
        print('transfer',name,flush=True)
        with path.open('rb') as data:
            subprocess.run(remote+[f'cd {dst} && mkdir -p models && test ! -e {file} && cat > {tmp}'],stdin=data,check=True)
    print('checking',name,flush=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        chunks=list(pool.map(digest,range((info['bytes']+size-1)//size)))
    subprocess.run(remote+[f'cd {dst} && /usr/local/bin/python3 -c '+shlex.join([check,file if exists else tmp,file,str(size)])],
                   input=json.dumps(dict(chunks=chunks,bytes=info['bytes'])).encode(),check=True)
    Path('derived',name+'.json').write_text(json.dumps(info|dict(verified_block_bytes=size,
        verified_block_count=len(chunks),block_manifest_hash=hashlib.sha256(''.join(chunks).encode()).hexdigest()),indent=2)+'\n')
    print('verified',name,flush=True)
