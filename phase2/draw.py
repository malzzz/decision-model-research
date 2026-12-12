"""Plot measured strata. No predictions for infeasible combinations."""
from metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.edgecolor':'#bdcbd1','axes.labelcolor':'#31465d',
                     'text.color':'#162c42','xtick.color':'#31465d','ytick.color':'#31465d',
                     'axes.axisbelow':True,'axes.titlelocation':'left','axes.titleweight':'bold'})
blue,green,rust,purple='#285a9e','#007c6c','#c45127','#7951a3'
def readcsv(name):
    p=OUT/(name+'.csv')
    if not p.exists():return []
    def num(x):
        try:return float(x)
        except:return x
    return [{k:num(v) for k,v in e.items()} for e in csv.DictReader(p.open())]
def plot(axes,note,path,title):
    fig=axes[0].figure
    for ax in axes:ax.grid(axis='y',alpha=.22)
    fig.suptitle(title,x=.06,y=.965,ha='left',size=15,weight='bold')
    fig.text(.06,.03,note,ha='left',size=9,color='#47566b')
    fig.tight_layout(rect=(.02,.08,.995,.90),pad=1.2)
    fig.savefig(FIG/(path+'.png'),dpi=175)
    plt.close(fig)
def qs(rows):
    count=[r for r in rows if r['block']=='count']
    if not count:return
    fig,axs=plt.subplots(1,3,figsize=(13.3,4.7))
    for prefix,c,l in [('',blue,'Original padding'),('compact_',green,'Bounded padding')]:
        data=[r for r in rows if r['block']==prefix+'count']
        if not data:continue
        xx=[r['q'] for r in data]
        yy=[r['median_ms']/1000 for r in data]
        axs[0].plot(xx,yy,'o-',color=c,label=l)
        axs[0].fill_between(xx,yy,[r['p95_ms']/1000 for r in data],color=c,alpha=.13)
        axs[1].plot(xx,[r['decision_s'] for r in data],'o-',color=c,label=l)
    for seed,name,color in [(0,'Rooms',blue),(1,'Freight',green),(2,'Exhibits',rust)]:
        data=[r for r in readcsv('anchors') if r['block']=='count' and r['seed']==seed and r['rep']==0]
        data.sort(key=lambda r:r["q"])
        axs[2].plot([r['q'] for r in data],[r['p_yes'] for r in data],'o-',color=color,label=name)
    for ax,label in zip(axs,['Median seconds per request','Decisions per second','First field, P(yes)']):
        ax.set_xscale('log',base=2)
        ax.set_xticks([1,2,4,8,16,32,64],['1','2','4','8','16','32','64'])
        ax.set_xlabel('Questions in the same record')
        ax.set_title(label,fontsize=11); ax.set_ylim(bottom=0)
    axs[2].set_ylim(0,1.03);axs[2].legend(frameon=False,fontsize=8)
    axs[0].legend(frameon=False,fontsize=8)
    plot(axs,'Shading extends to empirical p95. Nested fields on three observations. Anchor traces use the first pass with original padding.','question_count','Clef-2  /  Question count and the cost of a larger schema')
def lengths(rows):
    if not rows:return
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.7))
    xx=sorted(set(int(r['mean_tokens']) for r in rows))
    for q,c in zip([1,8,32],[blue,green,rust]):
        for p,ls in [('', '-'),('compact_', '--')]:
            d=sorted([r for r in rows if r['q']==q and r['block'].startswith(p+'b')],key=lambda r:r['mean_tokens'])
            if not d:continue
            x=[r['mean_tokens'] for r in d]
            for ax,k,f in zip(axs,['median_ms','token_s','accuracy'],[.001,1,100]):
                ax.plot(x,[r[k]*f for r in d],ls,marker='o' if not p else 's',ms=5,color=c,
                        label=f'{q} field'+('' if q==1 else 's') if not p else None)
    for ax,label in zip(axs,['Median seconds per request','Input tokens per second','Field accuracy (%)']):
        ax.set_xscale('log',base=2);ax.set_title(label,fontsize=11)
        ax.set_xticks(xx,['512' if v==512 else str(v//1024)+'K' for v in xx])
        ax.set_xlabel('Total encoded input tokens')
    axs[0].set_yscale('log',base=2);axs[0].set_yticks([1,2,4,8,16,32],['1','2','4','8','16','32']);axs[0].legend(frameon=False,fontsize=8)
    axs[2].set_ylim(0,104)
    plot(axs,'Circles show original padding. Squares use bounded padding and forced Flash prefill. Missing combinations were not measured. Only two underlying room tables.','length','Clef-2  /  Full-sequence latency and quality at increasing context')
def topo(rows):
    if not any(r['block'].endswith('load') for r in rows):return
    fig,axs=plt.subplots(1,2,figsize=(11.2,4.3))
    ids={'d4':'Four GPUs','d2':'Two GPUs','d1':'One + CPU','d4load':'Four GPUs','d2load':'Two GPUs','d22load':'Two pairs'}
    for ax,key,title,load in zip(axs,['median_ms','scheduled_rate'],['One client  /  median latency (seconds)','Fixed arrivals  /  decisions per second'],[False,True]):
        d=[r for r in rows if ('load' in r['block'])==load]
        vals=[r[key]/(1 if load else 1000) for r in d]
        x=np.arange(len(d))
        bars=ax.barh(x,vals,color=[blue,green,rust][:len(d)],height=.52)
        ax.set_yticks(x,[ids[r['block']] for r in d]);ax.invert_yaxis()
        ax.bar_label(bars,fmt='%.2f',padding=4)
        ax.set_xlim(0,max(vals)*1.24)
        ax.set_title(title,fontsize=11)
    plot(axs,'Arrival rate 2.5 records/s, three fields each. Scheduled throughput includes the queue drain. Each server has one slot.','topology','Clef-2  /  Latency and aggregate throughput by GPU configuration')
if __name__=='__main__':
    qs(readcsv('question_count'));lengths(readcsv('context'));topo(readcsv('topology'))
