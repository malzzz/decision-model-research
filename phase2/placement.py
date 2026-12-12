"""Match lower precision, single-device trials against their four-GPU counterparts."""
from metrics import *
rows=[]
for name in ('E4','E3'):
    key='one'+name
    if not full(key):continue
    one=Block(key); many=Block(name.lower())
    assert one.meta['args']['weights']==many.meta['args']['weights']
    assert one.meta['engine_sha']==many.meta['engine_sha']
    assert len(one.rows)==len(many.rows)==80
    assert 'offloaded 41/41 layers' in (RAW/key/'server-0.log').read_text()
    diffs=[]; flips=0
    for a,b in zip(one.rows,many.rows):
        assert a['body']==b['body'] and a['tr']['token_hash']==b['tr']['token_hash']
        for k in a['hit']:
            diffs.append(maxdiff(dist(a,k),dist(b,k)))
            flips+=int(predict(dist(a,k))!=predict(dist(b,k)))
    s=one.summarize()
    rows.append(s|dict(four_ms=many.summarize()['median_ms'],fields=len(diffs),flips=flips,max_delta=max(diffs)))
    print(key,s['median_ms'],s['decision_s'],s['vram_peak_device_gib'],s['gpu_low_free_gib'],max(diffs),flips)
csvout('placement',rows)

# Post hoc high-rate, identical 80 arrivals and four clients on four physical GPUs.
rows=[]
reference=Block('e1')
for key in ['E4','E1','E3']:
    name='high'+key
    if not full(name):continue
    b=Block(name)
    counterpart=Block(key.lower())
    assert len(b.rows)==len(reference.rows)==len(counterpart.rows)==80
    assert b.meta['args']['clients']==4 and b.meta['args']['rate']==6.5
    assert b.meta['args']['weights']==counterpart.meta['args']['weights']
    flips=0;deltas=[]
    for t,v,r in zip(b.rows,counterpart.rows,reference.rows):
        assert abs(t['due']-b.meta['zero']-t['index']/6.5)<1e-4
        assert t['body']==v['body']==r['body']
        assert t['tr']['token_hash']==v['tr']['token_hash']==r['tr']['token_hash']
        for k in t['hit']:
            deltas.append(maxdiff(dist(t,k),dist(v,k)))
            flips+=int(predict(dist(t,k))!=predict(dist(v,k)))
    s=b.summarize()
    rows.append(s|dict(max_abs_vs_same_weights=max(deltas),flips_vs_same_weights=flips))
    print(name,[(k,round(s[k],3)) for k in ('scheduled_rate','duration_s','scheduled_p50','scheduled_p95','vram_peak_gib','gpu_low_free_gib','rss_peak_gib','util4_mean')],flips,max(deltas))
csvout('high_load',rows)
if len(rows)==3:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rates={r['block']:r for r in rows}
    names=['highE1','highE3','highE4']
    labels=['Q8, two pairs','Q6, four singles','Q4, four singles']
    colors=['#27568e','#078678','#b45c2c']
    fig,axes=plt.subplots(1,3,figsize=(12.6,4.35))
    for ax,metric,title in zip(axes,['scheduled_rate','scheduled_p95','vram_peak_gib'],['Decisions per second','Scheduled p95 (seconds)','Device-wide peak (GiB)']):
        vals=[rates[n][metric]/(1000 if metric=='scheduled_p95' else 1) for n in names]
        bars=ax.bar(np.arange(3),vals,color=colors,width=.58)
        ax.bar_label(bars,fmt='%.2f',fontsize=9,padding=2)
        ax.set_ylim(0,max(vals)*1.2)
        ax.set_xticks(np.arange(3),['Q8','Q6','Q4'])
        ax.spines[['top','right']].set_visible(False);ax.set_axisbelow(True)
        ax.grid(axis='y',alpha=.2);ax.set_title(title,loc='left',fontsize=11,weight='bold')
    fig.suptitle('Matched burst  /  80 records, 6.5 arrivals per second',weight='bold',size=14)
    fig.text(.5,.035,'Q8 uses two GPU pairs. Q6 and Q4 each use four single-device replicas. Configurations differ in numerical fidelity.',ha='center',size=9)
    fig.tight_layout(rect=(.01,.07,.995,.93));fig.savefig(FIG/'high_load.png',dpi=165)
