"""Coarse concurrency diagnostics from deduplicated IORegistry channels."""
from metrics import *
rows=[]
for name in ['count','fixed','b4096','compact_b8192','compact_b16384','d1','d2','d4','d2load','d4load','d22load','d22long','d4long','prefetch_off']:
    b=Block(name)
    samples=[s for s in b.samples if any(r['t']<=s['t']<=r['end'] for r in b.rows)]
    assert samples
    g=np.array([s['gpu'] for s in samples])
    u=g[:,:,1]
    assert u.min()>=0 and u.max()<=100
    n=(u>=50).sum(axis=1)
    row=dict(block=name,samples=len(samples),poll_median_s=med(np.diff([s['t'] for s in b.samples])),
        mean_device_percent=u.mean(),peak_device_percent=u.max(),any_ge50=mean((n>=1).astype(float)),
        two_or_more_ge50=mean((n>=2).astype(float)),three_or_more_ge50=mean((n>=3).astype(float)),
        mean_active_device_equivalents=u.sum(axis=1).mean()/100)
    for i in range(4):row[f'mean_channel_{i}']=u[:,i].mean()
    rows.append(row)
    print(name,len(n),round(row['mean_device_percent'],1),round(100*row['any_ge50'],1),round(100*row['two_or_more_ge50'],1))
csvout('utilization',rows)
