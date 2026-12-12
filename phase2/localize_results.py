"""Relate BF16 counterfactuals to the observed Mac shifts. Selection is outcome-dependent."""
from metrics import *
def main():
    mac={}
    for r in csv.DictReader((OUT/'schema_scores.csv').open()):
        mac[r['id'],r['condition']]=(r['token_hash'],dict((k,float(r['p_'+k])) for k in 'ABCD'))
    for r in read(RAW/'historical/rows.jsonl'):
        if r['phase']=='warm':continue
        key=(r['id'],r['condition'])
        ans=r['response']
        entry=(ans['trace']['token_hash'],prob(ans['answers']['noul']))
        assert key not in mac or mac[key]==entry
        mac[key]=entry
    recs={};summ=[]; stages=[];same_lengths=set()
    for name in ['initial_bf16','localization','check_flips']:
        rows=read(RAW/(name+'.jsonl'))
        for r in rows:
            i,c=r['id'],r['condition']
            k=(i,c); gold=r['gold']; tr=r['full']
            assert mac[k][0]==r['token_hash'],(k,mac[k][0],r['token_hash'])
            for other,info in r['comparisons'].items():
                earlier=recs[i,other]
                if r['tokens']==earlier['tokens']:
                    assert info['stages']['state']['exact']
                    same_lengths.add((i,other,c))
            if k in recs:
                assert recs[k]['full']==tr, (k,'BF16 repeat changed')
                continue
            recs[k]=r
            p=mac[k][1]; fp=tr['probs'];a=r['interventions']
            d=dict(id=i,condition=c,gold=gold,position=r['position']+1,mac=predict(p),bf16=tr['pred'],
                   mac_p_gold=p[gold],bf16_p_gold=fp[gold],maxdiff=maxdiff(p,fp),
                   mask_sham_max=maxdiff(fp,a['mask_sham']['probs']),
                   mask_effect=maxdiff(a['mask_fields']['probs'],a['mask_sham']['probs']),
                   mask_flip=int(a['mask_fields']['pred']!=a['mask_sham']['pred']),
                   mask_vs_solo=maxdiff(a['mask_fields']['probs'],a['solo_full_memory']['probs']))
            for x,y in a.items():d[x]=y['probs'][gold]
            if c!='C0':
                t=r['comparisons']['C0']; feats=t['stages']
                d.update(common_tokens=t['common_tokens'],state_exact=feats['state']['exact'])
                for f in ['state','anchor_mean','terminal','field_input','field_final']:
                    d['rel_l2_'+f]=feats[f]['rel_l2']
                stages.append(dict(id=i,condition=c,pos=r['position']+1,**{key:v['rel_l2'] for key,v in feats.items()}))
            summ.append(d)
    print(len(same_lengths),'unique equal-length pairs with identical state')
    csvout('mechanism',summ);csvout('stage_distances',stages)
    checks=[]
    for r in csv.DictReader((OUT/'schema_effects.csv').open()):
        i,u,v=r['id'],r['before'],r['after']
        if not float(r['flip']) or (u,v) not in [('C0','C3'),('C3','C2'),('C2','C6')]:continue
        base=recs[i,u];alt=recs[i,v];x=base['full'];y=alt['full']
        checks.append(dict(id=i,contrast=u+'-'+v,gold=base['gold'],mac_before=r['before_answer'],mac_after=r['after_answer'],
                           bf_before=x['pred'],bf_after=y['pred'],bf_flip=int(x['pred']!=y['pred']),
                           same_transition=int(x['pred']==r['before_answer'] and y['pred']==r['after_answer']),
                           mac_delta=float(r['max_abs']),bf_delta=maxdiff(x['probs'],y['probs'])))
    csvout('flip_reference',checks)
    for contrast in sorted({r['contrast'] for r in checks}):
        sub=[r for r in checks if r['contrast']==contrast]
        print(contrast,len(sub),'flips retained',sum(r['bf_flip'] for r in sub),'same labels',sum(r['same_transition'] for r in sub))
    two=[r for r in summ if r['id']!='scheduling-02' and r['condition'] not in ('C0','C10')]
    print(len(recs),'unique reference rows;',sum(r['mac']==r['bf16'] for r in summ),'Mac matches')
    print(len(two),'two-field probes; state unchanged',sum(r['state_exact'] for r in two))
    for col in ['mask_sham_max','mask_effect','mask_vs_solo','rel_l2_state','rel_l2_anchor_mean','rel_l2_terminal','rel_l2_field_final']:
        print(col,med(r[col] for r in two),max(r[col] for r in two))
    print('mask changes',sum(r['mask_flip'] for r in two))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,3,figsize=(13.5,4.7),sharey=True)
    groups=[('scheduling-02',['C0','joint','first'],['Solo','Second','First']),('revisions-03',['C0','C2','C6'],['Solo','Second','First']),('precedence-06',['C0','C3','C2'],['Solo','Unrelated','Complement'])]
    for ax,(obs,conditions,labels) in zip(axs,groups):
        series=[next(r for r in summ if r['id']==obs and r['condition']==c) for c in conditions]
        for n,(col,title,color) in enumerate([('mac_p_gold','Mac Q8_0','#2663ae'),('bf16_p_gold','Original BF16','#ee903e'),('mask_fields','BF16, direct field links masked','#008878')]):
            ax.bar(np.arange(len(series))+(n-1)*.24,[100*r[col] for r in series],width=.225,color=color,label=title)
        ax.set_xticks(range(len(series)),labels);ax.set_ylim(0,102)
        ax.set_title(obs,fontsize=11,fontweight='bold');ax.spines[['top','right']].set_visible(False)
        ax.set_axisbelow(True);ax.grid(axis='y',alpha=.22)
    axs[0].set_ylabel('Probability on correct answer (%)')
    fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False)
    fig.suptitle('Selected schema effects with and without direct field-to-field attention',fontsize=14,weight='bold')
    fig.tight_layout(rect=(.01,.10,.99,.95))
    fig.savefig(FIG/'mechanism.png',dpi=160)
if __name__=='__main__':main()
