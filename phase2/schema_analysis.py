#!/usr/bin/env python3
"""Reproduce Phase II-C from the randomized Mac run. No model imports or downloads.

One cluster = one distinct observation with all its interventions. All probability
differences, correctness and transitions are computed after unrotating the C9 keys.
Run from any directory with Python 3.11+, NumPy and Matplotlib.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
SEED, DRAWS = 20261211, 20_000
LABELS = 'ABCD'
NAMES = {
    'C0': 'Solo', 'C1': 'Topical', 'C2': 'Complement', 'C3': 'Unrelated',
    'C4': 'Misleading', 'C5': 'Paraphrase added', 'C6': 'Order reversed',
    'C7': 'Wire order', 'C8': 'IDs renamed', 'C9': 'Slots rotated',
    'C10': 'Solo reworded',
}
# (reference, alternative). The sign for every difference is alternative − reference.
FOCUS = [('C0', f'C{i}') for i in range(1, 6)] + [('C3', 'C2'), ('C3', 'C4')] + [
    ('C2', f'C{i}') for i in range(6, 10)] + [('C0', 'C10'), ('first', 'last')]
PAIRS = FOCUS + [('C0', f'C{i}') for i in range(6, 10)] + [
    ('C1', 'C2'), ('C3', 'C5'), ('C2', 'average')]
# Cluster-level variability of semantic interventions is more useful here than
# treating repeats of one observation as independent.
INK, GRAY, TEAL = '#172d3d', '#667a89', '#087f76'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.titlecolor': INK, 'axes.edgecolor': '#c3cdd5', 'axes.spines.top': False,
    'axes.spines.right': False, 'xtick.color': GRAY, 'ytick.color': GRAY,
    'axes.axisbelow': True, 'savefig.facecolor': 'white', 'figure.dpi': 100})


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def load_corpus(rows):
    """Match each response by wire digest, ID and condition. Refuse partial runs."""
    fixture = ROOT / 'data/c.jsonl'
    fixture_hash = hashlib.sha256(fixture.read_bytes()).hexdigest()
    assert fixture_hash == '575cadaba5ef6499f6951f59bbd9c434d7f2d45b3ce10364cf4566b7f68cc764'
    requests = {(x['id'], x['condition']): x for x in map(json.loads, fixture.read_text().splitlines())}
    ids = sorted({i for i, _ in requests})
    assert len(ids) == 100 and len(requests) == len(NAMES)*len(ids)
    output = {}
    ref_provenance = rows.parent / 'meta.json'
    if ref_provenance.exists():
        provenance=json.loads(ref_provenance.read_text())
        assert provenance['complete'] and provenance['jobs']==len(requests)
        assert provenance['input_sha']==fixture_hash
    server_log = rows.parent / 'server-0.log'
    if server_log.exists():
        text=server_log.read_text()
        assert text.count('cached n_tokens = 0,')==text.count('truncated = 0')==len(rows.read_text().splitlines())
    for raw in map(json.loads, rows.read_text().splitlines()):
        if raw['phase'] == 'warm':
            continue
        pair = raw['id'], raw['condition']
        assert raw['phase'] == 'test' and raw['status'] == 200 and pair not in output, pair
        record = requests[pair]['record']
        body = json.dumps(record, ensure_ascii=False, separators=(',', ':')).encode()
        assert hashlib.sha256(body).hexdigest() == raw['body'], pair
        r = raw['response']
        t = r['trace']
        assert t['valid'] and t['head_calls'] == 1 and t['token_hash'] == t['head_hash'], pair
        assert r['usage']['output_tokens'] == 0
        assert t['head_tokens'] == t['total_tokens'] == r['usage']['input_tokens'], pair
        assert sum(t[k+'_tokens'] for k in ['prefix','state','schema','suffix']) == t['total_tokens']
        assert set(r['answers']) == set(record['questions'])
        q = len(record['questions'])
        assert t['questions'] == q and t['options'] == 4*q and len(t['spans']) == 5*q
        assert all(0 <= a < b <= t['total_tokens'] for a,b in t['spans'])
        assert all(t['spans'][i][1] <= t['spans'][i+1][0] for i in range(5*q-1))
        output[pair] = r
    if output.keys() != requests.keys():
        raise ValueError(f"Expected {len(requests)} distinct requests, got {len(output)}")
    families = np.array([requests[i, 'C0']['family'] for i in ids])
    truth = np.array([LABELS.index(requests[i, 'C0']['gold']) for i in ids])
    blind = json.loads((ROOT / 'data/commitment_blind.json').read_text())
    assert blind == {i: requests[i,'C0']['gold'] for i in ids if requests[i,'C0']['family']=='commitment'}
    p = {c: np.zeros((len(ids), 4)) for c in NAMES}
    tokens = {c: np.empty(len(ids), dtype=int) for c in NAMES}
    positions = np.zeros(len(ids), dtype=bool)
    flat = []
    equal_hash, equal_answer = 0, 0
    for j, i in enumerate(ids):
        anchor = requests[i, 'C0']['record']['questions']['x']
        for c in NAMES:
            req, r = requests[i, c], output[i, c]
            t = r['trace']
            assert req['family'] == families[j] and req['gold'] == LABELS[truth[j]]
            assert req['record']['state'] == requests[i,'C0']['record']['state']
            assert t['state_hash'] == output[i, 'C0']['trace']['state_hash']
            qs = req['record']['questions']
            name = req['anchor']
            q, mapping = qs[name], req['map']
            if c != 'C10':
                assert q['instructions'] == anchor['instructions']
            assert {mapping[k]:v for k,v in q['criteria'].items()} == anchor['criteria']
            pred = r['answers'][name]
            assert set(pred['probabilities']) == set(LABELS)
            for k, prob in pred['probabilities'].items():
                p[c][j, LABELS.index(mapping[k])] = prob
            probs = p[c][j]
            assert np.isfinite(probs).all() and probs.min() >= 0 and probs.max() <= 1
            assert abs(probs.sum()-1) < 1.e-5
            assert np.count_nonzero(probs == probs.max()) == 1, 'Tied top answer'
            assert LABELS[np.argmax(probs)] == mapping[pred['choice']]
            position = list(qs).index(name)
            tokens[c][j] = t['total_tokens']
            if c == 'C2':
                positions[j] = position == 0
            elif c == 'C6':
                assert (position == 0) != positions[j]
            if c in ('C6','C7','C8','C9'):
                assert tokens[c][j] == tokens['C2'][j]
            flat.append(dict(id=i, family=families[j], condition=c, anchor=name, position=position+1,
                             gold=req['gold'], predicted=LABELS[probs.argmax()], confidence=probs.max(),
                             **{f'p_{k}':v for k,v in zip(LABELS,probs)}, total=tokens[c][j],
                             state=t['state_tokens'], schema=t['schema_tokens'], token_hash=t['token_hash']))
        equal_hash += int(output[i,'C2']['trace']['token_hash'] == output[i,'C7']['trace']['token_hash'])
        equal_answer += int(output[i,'C2']['answers'] == output[i,'C7']['answers'])
    for family in set(families):
        assert np.sum(families == family) == 20 and positions[families == family].sum() == 10
    # Re-orient each within-case comparison by the actual presentation.
    p['first'] = np.where(positions[:,None], p['C2'], p['C6'])
    p['last'] = np.where(positions[:,None], p['C6'], p['C2'])
    p['average'] = (p['C2'] + p['C6'])/2
    assert all(np.max((probs == probs.max(axis=1, keepdims=True)).sum(axis=1)) == 1 for probs in p.values())
    for condition in ('first', 'last', 'average'):
        tokens[condition] = tokens['C2']
    audit = dict(n=len(ids), requests=len(output), blind_key_matches=len(blind), c2_c7_same_tokens=equal_hash,
                 c2_c7_same_all_answers=equal_answer, fixture_sha256=fixture_hash,
                 rows_sha256=hashlib.sha256(rows.read_bytes()).hexdigest())
    return ids, families, truth, p, tokens, flat, positions, audit


def score(p, truth):
    ey = np.eye(p.shape[1])[truth]
    pred = p.argmax(axis=1)
    target = (ey*p).sum(axis=1)
    return dict(pred=pred, accuracy=(pred==truth).astype(float), p_gold=target,
                brier=np.square(p-ey).sum(axis=1), nll=-np.log(target.clip(min=1e-15)),
                confidence=p.max(axis=1))


def js(p, q):
    """Jensen–Shannon divergence, natural-log units. A 0 log 0 term contributes zero."""
    m = .5*(p+q)
    def kl(x):
        ratio = np.divide(x, m, out=np.ones_like(x), where=x > 0)
        return np.sum(x*np.log(ratio), axis=1)
    return np.maximum(0., .5*(kl(p)+kl(q)))


def boot_weights(n):
    indices = np.random.default_rng(SEED).integers(n, size=(DRAWS,n))
    weights = np.zeros((DRAWS,n), dtype=np.float64)
    np.add.at(weights, (np.arange(DRAWS)[:,None],indices),1)
    return weights/n,indices


def summarize_means(columns, weights):
    arr = np.column_stack(list(columns.values()))
    boot = np.einsum('ij,jk->ik', weights, arr)
    ci = np.quantile(boot,[.025,.975],axis=0)
    out = {}
    for key,v,lo,hi in zip(columns,arr.mean(axis=0),ci[0],ci[1]):
        out.update({key:v, key+'_lo': lo, key+'_hi': hi})
    return out


def calibration(name, ok, conf):
    # Keep complete score ties together. A threshold accepts all equal scores or none.
    bins, curve = [], []
    ece, aurc, prev = 0., 0., 0.
    bin_id = np.minimum((conf*10).astype(int), 9)
    for k in range(10):
        use=bin_id==k
        if not use.any():
            continue
        x,y=conf[use].mean(),ok[use].mean()
        ece+=abs(x-y)*use.mean()
        bins.append(dict(condition=name, lower=k/10, upper=(k+1)/10, n=int(use.sum()),
                         mean_confidence=x, accuracy=y))
    for value in np.unique(conf)[::-1]:
        use=conf>=value
        risk, coverage = 1-ok[use].mean(),use.mean()
        aurc+=(coverage-prev)*risk
        prev=coverage
        curve.append(dict(condition=name, threshold=value, n=int(use.sum()),
                          coverage=coverage, risk=risk))
    assert prev == 1 and sum(r['n'] for r in bins)==len(ok)
    return bins, curve, ece, aurc


def summarize_conditions(scores, tokens, weights):
    conditions, bins, curves = [],[],[]
    for name,s in scores.items():
        ok = s['accuracy']
        conf = s['confidence']
        cal, curve, ece, aurc = calibration(name,ok,conf)
        bins.extend(cal)
        curves.extend(curve)
        subset = lambda mask: float(conf[mask].mean()) if mask.any() else None
        ts=tokens[name]
        summary = summarize_means({k:v for k,v in s.items() if k!='pred'}, weights)
        conditions.append(dict(condition=name, n=len(ok), correct=int(ok.sum()), **summary,
            confidence_correct=subset(ok==1),confidence_incorrect=subset(ok==0),
            high_n=int((conf>=.90).sum()),high_wrong=int(((conf>=.90)&(ok==0)).sum()),
            ece10=ece, aurc=aurc, mean_tokens=float(ts.mean()), min_tokens=int(ts.min()), max_tokens=int(ts.max())))
    return conditions, bins, curves


def effects(before,after,s0,s1):
    flips = s0['pred']!=s1['pred']
    gain = s1['accuracy']-s0['accuracy']
    return dict(flip=flips.astype(float), wrong_right=(gain==1).astype(float),
        right_wrong=(gain==-1).astype(float), wrong_wrong_flip=(flips&(gain==0)).astype(float),
        delta_accuracy=gain, delta_brier=s1['brier']-s0['brier'],
        delta_nll=s1['nll']-s0['nll'], delta_confidence=s1['confidence']-s0['confidence'],
        delta_gold=s1['p_gold']-s0['p_gold'], max_abs=np.max(abs(after-before),axis=1),
        js_nats=js(before,after))


def summarize_pairs(ids,family,p,tokens,scores,weights,indices):
    comparisons, grouped, cases = [],[],[]
    for a,b in PAIRS:
        metrics = effects(p[a],p[b],scores[a],scores[b])
        maximum = metrics['max_abs']
        sm = summarize_means(metrics,weights)
        median = np.median(maximum[indices],axis=1)
        lo,hi = np.quantile(median,[.025,.975])
        comparisons.append(dict(before=a,after=b,n=len(ids),**sm, median_max_abs=np.median(maximum),
            median_max_abs_lo=lo, median_max_abs_hi=hi,p95_max_abs=np.quantile(maximum,.95),
            worst_max_abs=maximum.max(), worst_id=ids[maximum.argmax()] if maximum.max()>0 else '',
            move_over_10pp=int((maximum>.10).sum()),
            mean_token_difference=(tokens[b]-tokens[a]).mean(),
            max_abs_token_difference=int(np.max(abs(tokens[b]-tokens[a])))))
        for fam in np.unique(family):
            mask=family==fam
            within={k:float(v[mask].mean()) for k,v in metrics.items()}
            grouped.append(dict(before=a,after=b,family=fam,n=int(mask.sum()),**within,
                median_max_abs=np.median(maximum[mask]),worst_max_abs=maximum[mask].max(),
                delta_accuracy_without_family=metrics['delta_accuracy'][~mask].mean(),
                delta_nll_without_family=metrics['delta_nll'][~mask].mean()))
        for i,key in enumerate(ids):
            cases.append(dict(id=key,family=family[i],before=a,after=b,
                before_answer=LABELS[scores[a]['pred'][i]],after_answer=LABELS[scores[b]['pred'][i]],
                **{k:v[i] for k,v in metrics.items()}))
    return comparisons, grouped, cases


def matched_location(p, tokens, scores, anchor_first):
    # C1-C5 use the same within-observation randomized order.
    data=[]
    weights,_=boot_weights(50)
    for a,b in [('C0','C3'),('C3','C2'),('C3','C4'),('C0','C2'),('C3','C5')]:
        metrics=effects(p[a],p[b],scores[a],scores[b])
        for label,use in [('first',anchor_first),('last',~anchor_first)]:
            assert use.sum()==50
            summary=summarize_means({k:v[use] for k,v in metrics.items()},weights)
            data.append(dict(before=a,after=b,position=label,n=50,
                mean_token_difference=float((tokens[b]-tokens[a])[use].mean()),
                median_max_abs=float(np.median(metrics['max_abs'][use])),**summary))
    return data


def screening(ids,family,scores):
    """A label-free flag defined before analyzing results. No threshold fitting."""
    alert = scores['C0']['confidence'] < .90
    changed = {c:scores['C0']['pred']!=scores[c]['pred'] for c in list(NAMES)[1:6]}
    targets = {'any_C1_C5':np.any(list(changed.values()),axis=0),**changed}
    groups = {'all':np.ones(len(ids),bool),
              'held_out':np.array([int(i.rsplit('-',1)[1])>10 for i in ids]),
              **{f:family==f for f in np.unique(family)}}
    data=[]
    for group, mask in groups.items():
        for target,yes in targets.items():
            tp,fp,fn,tn=[int((mask&cond).sum()) for cond in (alert&yes,alert&~yes,~alert&yes,~alert&~yes)]
            data.append(dict(group=group,target=target,n=tp+fp+fn+tn,flagged=tp+fp,
                flagged_flips=tp,unflagged_flips=fn,flagged_flip_rate=tp/(tp+fp) if tp+fp else None,
                unflagged_flip_rate=fn/(tn+fn) if tn+fn else None,
                recall=tp/(tp+fn) if tp+fn else None))
    return data


def finish(fig, out, name):
    fig.savefig(out / f'schema_{name}.png', dpi=160, bbox_inches='tight', pad_inches=.2)
    plt.close(fig)


def curves_plot(out, conditions, bins, curves):
    summaries={r['condition']:r for r in conditions}
    for mode in ('calibration', 'risk_coverage'):
        cal=mode=='calibration'
        fig,axes=plt.subplots(3,4,figsize=(14.3,9),sharex=True,sharey=True)
        fig.subplots_adjust(left=.07,bottom=.09,right=.99,top=.86,wspace=.20,hspace=.48)
        fig.text(.025,.96,'Anchor reliability by schema' if cal else 'Selective risk by schema',
                 fontsize=19,weight='bold',va='top')
        fig.text(.025,.911,'Mean top probability and observed accuracy within fixed 10-point bins. Hollow circles mark fewer than five observations.'
                 if cal else 'Keep the highest-confidence predictions first. Dotted gray lines repeat the solo baseline. All equal scores enter together.',
                 fontsize=11,color=GRAY,va='top')
        for ax,(c,label) in zip(axes.ravel(), NAMES.items()):
            ax.set_title(f'{c}   {label}',fontsize=10,loc='left',weight='bold',pad=8)
            col=TEAL if c!='C0' else INK
            ax.grid(color='#e6eaee',lw=.7)
            if cal:
                ax.plot([0,1],[0,1],ls='--',lw=1.1,color=GRAY)
                for b in bins:
                    if b['condition']==c:
                        ax.scatter(b['mean_confidence'],b['accuracy'],s=16+3*b['n'],
                                   edgecolor=col,facecolor=col if b['n']>=5 else 'white',
                                   alpha=.85,linewidths=1.2,zorder=3)
                ax.set_xticks([.25,.5,.75,1.])
                ax.set_xlim(.19,1.055)
                ax.set_yticks([0.,.25,.5,.75,1.])
                ax.set_ylim(-.065,1.065)
            else:
                for series in (['C0',c] if c!='C0' else [c]):
                    pts=[b for b in curves if b['condition']==series]
                    style={'color':GRAY,'lw':1.5,'ls':':'} if series!=c else {'color':col,'lw':1.8}
                    ax.step([0]+[b['coverage'] for b in pts],[pts[0]['risk']]+[b['risk'] for b in pts],
                            where='pre',**style)
                ax.set_xticks([0,.25,.5,.75,1.])
                ax.set_xlim(-.015,1.02)
                maximum=max(b['risk'] for b in curves if b['condition'] in NAMES)
                ymax=min(1.,max(.1,np.ceil(maximum*10)/10))
                ax.set_yticks(np.arange(0,ymax+.0001,.05 if ymax<=.30 else .10 if ymax<=.6 else .20))
                ax.set_ylim(-.04*ymax,1.08*ymax)
            ax.tick_params(labelsize=8,length=0)
            ax.xaxis.set_major_formatter(PercentFormatter(1,0))
            ax.yaxis.set_major_formatter(PercentFormatter(1,0))
            ax.text(1.0,1.057,
                    ('ECE  ' if cal else 'AURC  ')+f"{summaries[c]['ece10' if cal else 'aurc']:.1%}",
                    ha='right',va='bottom',color=col,fontsize=8.2,transform=ax.transAxes)
        legend=axes[-1,-1]
        legend.axis('off')
        legend.text(0,.94,'Reading the plots',fontsize=11,weight='bold',va='top',transform=legend.transAxes)
        explanation=('Each panel contains 100 anchors.\nCircle area increases with support.\nBelow the diagonal means the\nmodel was overconfident.\n\nECE averages absolute bin gaps,\nweighted by bin population.' if cal else
                     'Each panel contains 100 anchors.\nCoverage is the fraction retained.\nRisk is the error rate among them.\n\nAURC averages risk across\ncoverage, weighting by the fraction\nadded at each threshold.')
        legend.text(0,.78,explanation,fontsize=9.5,va='top',linespacing=1.36,transform=legend.transAxes)
        fig.supxlabel('Mean probability of selected option' if cal else 'Coverage',fontsize=11,y=.02)
        fig.supylabel('Observed accuracy' if cal else 'Error rate among retained predictions',fontsize=11,x=.01)
        finish(fig,out,mode)


def heatmaps(out,ids,families,grouped,cases):
    # Order families and IDs exactly as in the probability table.
    groups = list(np.unique(families))
    short=['Topic','Step','Stamp','Frame','Paraphrase','Step','Frame',
           'Reverse','Wire','IDs','Rotate','Reword','Position']
    pairnames=[(a+'→'+b if a!='first' else '1st→last') for a,b in FOCUS]
    details=list(zip(short,pairnames))
    lookup={(x['family'],x['before'],x['after']):x for x in grouped}
    fig,axes=plt.subplots(2,1,figsize=(15.5,8.2))
    fig.subplots_adjust(left=.105, right=.985, top=.79, bottom=.083, hspace=.49)
    fig.text(.015,.97,'Does a schema change move the decision?',fontsize=18,weight='bold',va='top')
    fig.text(.015,.918,'Each cell summarizes the same 20 observations in a family. Arrows identify the baseline and intervention. One case moves a cell by five points.',
             color=GRAY,fontsize=11,va='top')
    for ax,metric in zip(axes,['flip','delta_accuracy']):
        mat=100*np.array([[lookup[f,a,b][metric] for a,b in FOCUS] for f in groups])
        flip=metric=='flip'
        limit=max(5,np.max(np.abs(mat)))
        im=ax.imshow(mat,aspect='auto',cmap='Blues' if flip else 'BrBG',vmin=0 if flip else -limit,vmax=limit)
        for (i,j),v in np.ndenumerate(mat):
            rgb=im.cmap(im.norm(v))[:3]
            label=f'{v:.0f}%' if flip else f'{v:+.0f}' if v else '0'
            ax.text(j,i,label,va='center',ha='center',fontsize=10.5,weight='bold',
                    color='white' if np.dot(rgb,[.299,.587,.114])<.53 else INK)
        ax.set_title('A   Top-choice flip rate' if flip else 'B   Change in accuracy (percentage points)      •      Brown means harm, green means gain',
                     fontsize=12,weight='bold',loc='left',pad=11)
        ax.set_xticks(range(len(FOCUS)),[x+'\n'+y if flip else y for x,y in details])
        ax.set_yticks(range(len(groups)),[g.title() for g in groups])
        ax.tick_params(length=0,pad=6,labelsize=9)
        for x in [4.5,6.5,10.5]:
            ax.axvline(x,color='white',lw=2.7)
        for sp in ax.spines.values():sp.set_visible(False)
    fig.text(.105,.02,'Step = proposed intermediate question. Stamp = unrelated question. Frame = misleading assumption. Position compares the same pair with the anchor first and last.',
             color=GRAY,fontsize=9.7)
    finish(fig,out,'families')

    values={(r['id'],r['before'],r['after']):r for r in cases}
    move=np.array([[values[i,a,b]['max_abs'] for i in ids] for a,b in FOCUS])
    fig,ax=plt.subplots(figsize=(16.5,7.6))
    fig.subplots_adjust(left=.16,right=.985,bottom=.23,top=.81)
    im=ax.imshow(move,aspect='auto',norm=PowerNorm(.5,vmin=0,vmax=1),cmap='viridis',
                 interpolation='nearest')
    for x,(a,b) in enumerate(FOCUS):
        for y,i in enumerate(ids):
            item=values[i,a,b]
            if item['flip']:
                marker='^' if item['wrong_right'] else 'v' if item['right_wrong'] else 'o'
                ax.scatter(y,x,marker=marker,facecolor='white',edgecolor='#142331',s=28,lw=.65)
    for i,g in enumerate(groups):
        if i:ax.axvline(20*i-.5,color='white',lw=2)
        ax.text(.1+.2*i,1.035,g.title(),ha='center',transform=ax.transAxes,fontsize=11,weight='bold')
    ax.set_xticks([i for i,key in enumerate(ids) if int(key[-2:]) in (1,5,10,15,19)],
                  [key[-2:] for key in ids if int(key[-2:]) in (1,5,10,15,19)])
    ax.set_yticks(range(len(FOCUS)),[desc+'    '+ref for desc,ref in details])
    ax.tick_params(length=0,pad=6,labelsize=9)
    for y in [4.5,6.5,10.5]:ax.axhline(y,color='white',lw=1)
    fig.text(.028,.98,'Changes in the anchor distribution by observation',va='top',fontsize=19,weight='bold')
    fig.text(.028,.925,'Each column tracks one observation. Symbols mark top-choice flips.     ▲  Wrong to right      ▼  Right to wrong      ●  Different wrong answer',
             va='top',fontsize=11,color=GRAY)
    fig.text(.575,.156,'Observation ID within each family',ha='center',color=GRAY,fontsize=10)
    bar=fig.colorbar(im,cax=fig.add_axes([.27,.086,.61,.022]),orientation='horizontal',ticks=[0,.01,.04,.09,.16,.25,.36,.49,.64,.81,1])
    bar.ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    bar.ax.tick_params(labelsize=8)
    bar.set_label('Largest absolute option probability change  •  square-root color scale',fontsize=10)
    finish(fig,out,'interference')


def sensitivity(cases, scores, ids):
    """Exploratory removal of the two largest probability shifts, selected after inspection."""
    rows=sorted((r for r in cases if r['before']=='C3' and r['after']=='C2'),
                key=lambda r:-r['max_abs'])
    gains=[r['id'] for r in rows if r['wrong_right']]
    harms=[r['id'] for r in rows if r['right_wrong']]
    restored=[key for key in gains if scores['C0']['accuracy'][ids.index(key)]==1]
    new=[key for key in gains if key not in restored]
    # Exact two-sided McNemar test, conditioning on the count of discordant correctness outcomes.
    n=len(gains)+len(harms)
    exact=min(1., 2.*sum(math.comb(n,k) for k in range(min(len(gains),len(harms))+1))/2**n)
    return dict(gains=gains,harms=harms,restored=restored,new=new,exact_p=exact,
                omitted=[r['id'] for r in rows[:2]],
                **{k:float(np.mean([r[k] for r in rows[2:]])) for k in
                   ['delta_accuracy','delta_nll','delta_brier']})


def markdown(base, conds, comparisons, grouped, screening_rows, audit, position):
    """Numerical appendix for the fixed corpus. Statistical claims belong in the report."""
    cond={c['condition']:c for c in conds}
    check=audit['complement_vs_unrelated']
    def names(keys):
        return ', '.join('`'+key+'`' for key in keys) or 'none'
    def gain_description():
        if len(check['new'])==1:
            return f"Only {names(check['new'])} improved on the solo result."
        return f"Cases that improved on the solo result include {names(check['new'])}." if check['new'] else "No gains improved on the solo result."
    def interval(x,k,factor=1,digits=3):
        return (f"{factor*x[k]:.{digits}f} "
                f"[{factor*x[k+'_lo']:.{digits}f}, {factor*x[k+'_hi']:.{digits}f}]")
    def percent(v):
        return '—' if v is None else f'{v:.1%}'
    def ratio(x,n):
        return f'{x}/{n}' if n else '—'
    def count(v):
        return int(round(100*v))
    lines=['# Phase II-C • Anchor sensitivity',
        '',
        f"Each of {audit['n']} observations was evaluated under 11 conditions. Every comparison uses the same four answer meanings and one target per observation. [Corpus and controls](corpus_notes.md) describes how to read the questions. Only the anchor is scored here. The blinded [commitment labels](data/commitment_blind.json) agreed with the fixture key on all {audit['blind_key_matches']} cases.",
        '',
        '## How much of the gain was facilitation?', '',
        f"Replacing the unrelated field with a complementary field changed accuracy from {cond['C3']['accuracy']:.0%} to {cond['C2']['accuracy']:.0%}. The solo anchor scored {cond['C0']['accuracy']:.0%}. Of {len(check['gains'])} corrections, {len(check['restored'])} restored answers that were already correct alone ({names(check['restored'])}). {gain_description()} C2 lost {len(check['harms'])} previously correct C3 answers. The small number of discordant correctness outcomes leaves considerable uncertainty (two-sided exact McNemar p = {check['exact_p']:.3f}, supplementary check).",
        '',
        f"To probe concentration after inspecting the results, we omitted the two largest probability shifts for this comparison ({names(check['omitted'])}). Across the other 98 observations the accuracy change was {100*check['delta_accuracy']:+.2f} points, the Brier change was {check['delta_brier']:+.3f} and the NLL change was {check['delta_nll']:+.3f}. This is a post hoc sensitivity check. All main tables retain the full sample.",
        '',
        '## Integrity checks',
        '',
        f"The analysis verified {audit['requests']:,} distinct requests against their serialized body digests. State token hashes matched across variants of each observation. Every head received the same token fingerprint as the encoder in one complete call with valid question and option spans. The C2, C6, C7, C8 and C9 token counts matched within all 100 observations.",
        '',
        f"The server canonicalizes choice keys. Reversing their insertion order (C7) reproduced {audit['c2_c7_same_tokens']}/100 C2 token fingerprints and {audit['c2_c7_same_all_answers']}/100 full answer objects. C9 moves option meanings across sorted letter IDs. The score mapping restores the original meanings. Letter identity and option position remain confounded in that comparison.",
        '',
        '## Metrics by condition',
        '',
        'Confidence is the largest option probability. The API also returns a separate confidence field, which is unused. Brier is the sum of squared errors across four probabilities. Negative log-likelihood (NLL) uses natural logs and floors the true class probability at 10⁻¹⁵. Lower losses are better. Expected calibration error (ECE) uses ten fixed equal-width confidence bins. Area under the risk–coverage curve (AURC) integrates error rate as coverage grows, adding complete ties at each threshold.',
        '',
        '| Condition | Input tokens, mean | Accuracy | Brier | NLL | Confidence if correct | If wrong | Errors ≥90% / predictions ≥90% | ECE | AURC |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for c,label in NAMES.items():
        d=cond[c]
        lines.append(f"| {c} {label} | {d['mean_tokens']:.1f} | {d['accuracy']:.0%} | {d['brier']:.3f} | {d['nll']:.3f} | {percent(d['confidence_correct'])} | {percent(d['confidence_incorrect'])} | {d['high_wrong']}/{d['high_n']} | {d['ece10']:.3f} | {d['aurc']:.3f} |")
    lines += ['','## Paired comparisons','',
        'Rows point from reference to alternative. C2 versus C3 is the primary comparison of complementary and unrelated questions. Each adds one field in the same position. C4 versus C3 isolates the change in framing of the stamp question more closely than comparing to the solo anchor. C6 reverses randomized order. The first → last row reorients each C2 and C6 pair so the anchor consistently moves later. C2 → average evaluates an equal probability average of both orders, which needs two calls.',
        '',
        'Each row contains 100 pairs, so counts also give percentages. W→W means the top choice changed between wrong options. Δ accuracy is in percentage points. A positive loss difference indicates worse predictions. Brackets are pointwise 95% percentile intervals from 20,000 bootstrap resamples of entire observations, using the same resampled IDs across conditions. They cannot represent uncertainty about new task families. No correction for multiple comparisons was applied. Interpret secondary contrasts as exploratory. A bootstrap interval of [0, 0] for no observed events does not establish zero population risk.',
        '',
        '| Pair | Flips | W→R | R→W | W→W | Δ accuracy | Δ Brier | Δ NLL |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in comparisons:
        lines.append(f"| {x['before']} → {x['after']} | {count(x['flip'])} | {count(x['wrong_right'])} | {count(x['right_wrong'])} | {count(x['wrong_wrong_flip'])} | {interval(x,'delta_accuracy',100,1)} | {interval(x,'delta_brier')} | {interval(x,'delta_nll')} |")
    lines += ['','## Distribution changes','',
        'Move is the largest absolute change across corresponding options for one observation, expressed in percentage points. JS is Jensen–Shannon divergence using natural logs. Neither quantity measures whether the answer improved. C0 comparisons against multi-question variants include an increase in prompt length. The mean token difference is signed.',
        '',
        '| Pair | Δ tokens | Median move | 95th pct. | Maximum | Largest case | Moves >10 pp | Mean JS, nats |',
        '|---|---:|---:|---:|---:|---|---:|---:|']
    for x in comparisons:
        lines.append(f"| {x['before']} → {x['after']} | {x['mean_token_difference']:+.1f} | {100*x['median_max_abs']:.2f} | {100*x['p95_max_abs']:.2f} | {100*x['worst_max_abs']:.2f} | {x['worst_id'] or '—'} | {x['move_over_10pp']} | {x['js_nats']:.5f} |")
    lines+=['','![Anchor probability shifts over individual observations](plots/schema_interference.png)',
        '', '## Heterogeneity and sensitivity', '',
        'Each family has 20 observations, so a single changed outcome moves family accuracy by five points. Family rows are descriptive. The final column recalculates the primary contrast after omitting that family entirely.',
        '',
        '| Family | C3 → C2 flips | W→R | R→W | Δ accuracy | Δ NLL | Δ accuracy in other 80 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in grouped:
        if g['before']=='C3' and g['after']=='C2':
            lines.append(f"| {g['family'].title()} | {round(20*g['flip'])} | {round(20*g['wrong_right'])} | {round(20*g['right_wrong'])} | {100*g['delta_accuracy']:+.1f} | {g['delta_nll']:+.3f} | {100*g['delta_accuracy_without_family']:+.2f} |")
    lines+=['','![Flips and accuracy differences by task family](plots/schema_families.png)',
        '', '## Holding the anchor position fixed', '',
        'These 50-pair subsets each contain ten observations per family. The C2 and C3 comparisons keep the target in the same place within an observation. C0 contains a single question, so its position changes when a second question is prepended. These are exploratory comparisons.',
        '', '| Pair | Location in the paired schema | Flips | W→R | R→W | Δ accuracy, pp | Median move, pp | Mean Δ tokens |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in position:
        if (r['before'],r['after']) not in [('C0','C3'),('C3','C2'),('C3','C4')]:
            continue
        lines.append(f"| {r['before']} → {r['after']} | {r['position']} | {round(50*r['flip'])} | {round(50*r['wrong_right'])} | {round(50*r['right_wrong'])} | {interval(r,'delta_accuracy',100,1)} | {100*r['median_max_abs']:.2f} | {r['mean_token_difference']:+.1f} |")
    lines+=['', '## Screening for instability', '',
        'Before computing outcomes we fixed a flag at C0 confidence below 90%. Each observation counts once if any of C1–C5 changes its C0 answer. IDs 11–20 of each family form a designated 50-case check subset. No labels or outcomes were used to fit a threshold. The five smaller rows cover the full 20 cases per family. A confident but wrong decision can remain stable on every intervention. Flagging instability and detecting errors are different tasks.',
        '',
        '| Group | Flagged | Flips among flagged | Flips among unflagged | Share of affected cases caught |',
        '|---|---:|---:|---:|---:|']
    for r in screening_rows:
        if r['target']!='any_C1_C5': continue
        lines.append(f"| {r['group'].replace('_',' ').title()} | {r['flagged']}/{r['n']} | {ratio(r['flagged_flips'],r['flagged'])} | {ratio(r['unflagged_flips'],r['n']-r['flagged'])} | {percent(r['recall'])} |")
    lines+=['','## Calibration and selective risk','',
        'Each plot uses the same 100 states. High threshold bins can be sparse. The risk curves reuse the evaluation set to describe the ranking of predictions. They do not establish deployment error guarantees.',
        '', '![Reliability diagrams](plots/schema_calibration.png)',
        '', '![Risk and coverage curves](plots/schema_risk_coverage.png)',
        '', '## Machine-readable results','',
        '* [Aligned scores](derived/schema_scores.csv), [condition metrics](derived/schema_conditions.csv) and [trace checks](derived/schema_audit.json)',
        '* [Paired differences and confidence intervals](derived/schema_comparisons.csv), [individual effects](derived/schema_effects.csv), [family breakdowns](derived/schema_families.csv) and [position subsets](derived/schema_position.csv)',
        '* [Confidence bins](derived/schema_calibration.csv), [risk curves](derived/schema_risk.csv) and [screening results](derived/schema_screen.csv)',
        '', 'Run `python3 phase2/schema_analysis.py` from the repository root with NumPy and Matplotlib installed. The script requires complete [raw results](raw/c/rows.jsonl) and the frozen [fixture](data/c.jsonl).']
    (base/'schema_results.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',type=Path,default=ROOT/'raw/c/rows.jsonl')
    parser.add_argument('--out',type=Path,default=ROOT)
    a=parser.parse_args()
    ids,families,truth,p,tokens,flat,anchor_first,audit=load_corpus(a.rows)
    weights,indices=boot_weights(len(ids))
    scores={c: score(probs,truth) for c,probs in p.items()}
    conds,bins,curves=summarize_conditions(scores,tokens,weights)
    comparisons,grouped,cases=summarize_pairs(ids,families,p,tokens,scores,weights,indices)
    screen=screening(ids,families,scores)
    position=matched_location(p,tokens,scores,anchor_first)
    audit.update(seed=SEED,resamples=DRAWS,complement_vs_unrelated=sensitivity(cases,scores,ids))
    print(json.dumps(audit,indent=2))
    out=a.out/'derived'
    plots=a.out/'plots'
    out.mkdir(parents=True,exist_ok=True)
    plots.mkdir(parents=True,exist_ok=True)
    for name,rows in [('scores',flat),('conditions',conds),('comparisons',comparisons),('effects',cases),
                      ('families',grouped), ('position',position), ('screen',screen), ('calibration',bins),('risk',curves)]:
        csv_write(out/f'schema_{name}.csv',rows)
    (out/'schema_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    heatmaps(plots,ids,families,grouped,cases)
    curves_plot(plots,conds,bins,curves)
    markdown(a.out,conds,comparisons,grouped,screen,audit,position)


if __name__=='__main__':
    main()
