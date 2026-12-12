"""Throughput and queue effects by arrival time, using the same wire inputs across deployments."""
from metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors={'d22long':'#047b69','d4long':'#27568c'}
labels={'d22long':'Two independent GPU pairs','d4long':'One four-GPU server'}
source=[Block('d22long'),Block('d4long')]
assert len(source[0].rows)==len(source[1].rows)==160
records=[];stats=[]
for b in source:
    assert b.meta['args']['rate']==2.25
    row=b.summarize()
    for x,y in zip(source[0].rows,b.rows):
        assert x['body']==y['body'] and x['tr']['token_hash']==y['tr']['token_hash']
        assert abs(y['due']-b.meta['zero']-y['index']/2.25)<1e-4
        records.append(dict(block=b.name,index=y['index'],id=y['id'],rep=y['rep'],client=y['client'],server=y['server'],
            send_wait=y['t']-y['due'],request_s=y['ms']/1000,total_s=y['end']-y['due'],
            device_call=y['tr']['decode_us']/1e6,other_wait=(y['tr']['wait_us']-y['tr']['decode_us']-y['tr']['sync_us'])/1e6,
            scheduled=y['due']-b.meta['zero'],finished=y['end']-b.meta['zero']))
    from_order=source[0].rows
    delta=[maxdiff(dist(x,k),dist(y,k)) for x,y in zip(from_order,b.rows) for k in y['hit']]
    row.update(max_abs_vs_pairs=max(delta),
               flips_vs_pairs=sum(predict(dist(x,k))!=predict(dist(y,k)) for x,y in zip(from_order,b.rows) for k in y['hit']))
    stats.append(row)
    print(b.name, {k:round(row[k],3) for k in ('scheduled_rate','scheduled_p50','scheduled_p95','median_ms','non_decode_wait_ms','duration_s','accuracy','flips_vs_pairs','max_abs_vs_pairs')})
csvout('sustained',stats);csvout('arrivals',records)
fig,axes=plt.subplots(1,2,figsize=(11.5,4.45))
for name in labels:
    r=[z for z in records if z['block']==name]
    axes[0].plot([z['index']+1 for z in r],[z['total_s'] for z in r],lw=1.4,label=labels[name],color=colors[name])
    axes[1].step(sorted(z['finished'] for z in r),np.arange(1,len(r)+1),where='post',color=colors[name])
axes[1].plot([0,(len(r)-1)/2.25],[1,len(r)],'--',color='#9f542b',alpha=.9,lw=1.5,label='Scheduled arrivals')
axes[0].set_xlabel('Request in offered sequence');axes[0].set_ylabel('Seconds from scheduled arrival')
axes[1].set_xlabel('Elapsed seconds');axes[1].set_ylabel('Records completed')
for ax in axes:
    ax.grid(axis='y',alpha=.23);ax.spines[['top','right']].set_visible(False)
    ax.set_xlim(left=0);ax.set_ylim(bottom=0);ax.legend(frameon=False,loc='upper left',fontsize=9)
fig.suptitle('160 records at 2.25 arrivals per second on four Vega II devices',fontsize=14,weight='bold')
fig.tight_layout(rect=(0,0,1,.94));fig.savefig(FIG/'sustained.png',dpi=170)
