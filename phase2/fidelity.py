#!/usr/bin/env python3
"""Paired Clef-2 quantization analysis. Run python3 phase2/fidelity.py.

Uses Phase I reference.jsonl, phase2/data/e.jsonl and completed phase2/raw/e*
blocks. No model, network, or GPU needed. Each unique observation contributes
three fields. Score repetition zero, audit any later predictions, and time all
post-warmup measurements. All Jensen-Shannon and cross-entropy values use nats.
"""
import argparse
import csv
import hashlib
import json
import re
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL = {
    'E0': 'BF16 reference',
    'E1': 'Q8 · mixed',
    'E2': 'Q8 · F32',
    'E3': 'Q6 · F32',
    'E4': 'Q4 · F32',
    'E5': 'Q4 · mixed',
}
# Baseline, alternative. Positive delta means a larger value under the alternative.
PAIRS = [('E1', 'E2'), ('E2', 'E3'), ('E2', 'E4'), ('E3', 'E4'),
         ('E4', 'E5'), ('E1', 'E5')]
FIELD = ('choice', 'noul', 'score')
SEED, HIGH, EPS = 20261211, .90, 1e-15
INK, GRAY, TEAL, RUST = '#172d3d', '#667a89', '#087f76', '#b94923'
plt.rcParams.update({'font.size': 10, 'text.color': INK, 'axes.labelcolor': INK,
    'axes.titlecolor': INK, 'axes.edgecolor': '#c3cdd5', 'axes.spines.top': False,
    'axes.spines.right': False, 'xtick.color': GRAY, 'ytick.color': GRAY,
    'axes.axisbelow': True, 'savefig.facecolor': 'white', 'figure.dpi': 100})


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, data):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def probabilities(response):
    out = {}
    for key, answer in response['answers'].items():
        assert key == answer['type']
        if key == 'noul':
            out[key] = {'true': answer['noul'], 'false': 1 - answer['noul']}
        else:
            out[key] = answer['probabilities']
            if key == 'choice':
                assert out[key][answer['choice']] == max(out[key].values())
    return out


def align(raw, items, labels):
    """Align by ID and native option key. Zero padding does not enter the scores."""
    p = np.zeros((len(items), len(FIELD), 4))
    assert set(raw) == {x['id'] for x in items}
    for i, x in enumerate(items):
        answers = raw[x['id']]
        assert set(answers) == set(FIELD)
        for j, key in enumerate(FIELD):
            options = labels[i][j]
            assert set(answers[key]) == set(options)
            p[i, j, :len(options)] = [answers[key][k] for k in options]
    assert np.isfinite(p).all() and 0 <= p.min() and p.max() <= 1
    assert abs(p.sum(-1) - 1).max() < 1e-5
    return p


def memory(folder, start, end):
    log = (folder / 'server-0.log').read_text()
    def size(device, kind):
        matches = re.findall(device + r' +' + kind + r' buffer size = +([0-9.]+) MiB', log)
        return sum(map(float, matches)) / 1024 if matches else None

    # IORegistry counters are device-wide. Sum within each simultaneous sample,
    # then maximize over samples. ps RSS includes host mappings and may overlap VRAM.
    path = folder / 'samples.jsonl'
    samples = [s for s in rows(path) if start <= s['t'] <= end] if path.exists() else []
    rss = [sum(s['rss']) for s in samples if s.get('rss')]
    gpu = [[g[0] for g in s['gpu']] for s in samples
           if len(s.get('gpu', [])) == 4 and all(g[0] is not None for g in s['gpu'])]
    return dict(metal_model_gib=size(r'MTL\d+_Private', 'model'),
                host_mapped_model_gib=size('CPU_Mapped', 'model'),
                metal_compute_gib=size(r'MTL\d+_Private', 'compute'),
                peak_rss_gib=max(rss)/2**30 if rss else None,
                peak_all_gpu_gib=max(map(sum, gpu))/2**30 if gpu else None,
                peak_single_gpu_gib=max(map(max, gpu))/2**30 if gpu else None,
                gpu_samples=len(gpu), rss_samples=len(rss),
                telemetry_errors=sum('error' in s for s in samples))


def load_run(folder, name, fixture_sha, items, labels, hashes):
    meta = json.loads((folder / 'meta.json').read_text())
    args = meta['args']
    assert meta['complete'] and meta['input_sha'] == fixture_sha
    assert args['clients'] == 1 and args['warm'] > 0 and not args.get('rate', 0)
    assert not args['profile'] and not args['allow_reject']
    assert len(meta['launches']) == 1
    if name != 'E1':
        assert Path(args['weights']).name == name + '.gguf'
    else:
        assert Path(args['weights']).name in ('Clef-2-Q8_0.gguf', 'E1.gguf')
    raw = rows(folder / 'rows.jsonl')
    reps = args['rep']
    cases = {r['id']: r for r in items}
    test = [r for r in raw if r['phase'] == 'test']
    assert all(r['status'] == 200 for r in raw)
    assert len(raw) == args['warm'] + len(test)
    assert len(test) == meta['jobs'] == len(items) * reps
    assert sorted(r['index'] for r in test) == list(range(len(test)))
    assert sorted((r['rep'], r['id']) for r in test) == sorted(product(range(reps), cases))
    log = (folder / 'server-0.log').read_text()
    assert log.count('cached n_tokens = 0,') == len(raw)
    assert log.count('truncated = 0') >= len(raw) and 'truncated = 1' not in log
    times = np.zeros((reps, len(items)))
    idx = {x['id']: i for i, x in enumerate(items)}
    probs = [{} for _ in range(reps)]
    for r in test:
        i, rep = r['id'], r['rep']
        x = cases[i]
        payload = json.dumps(x['record'], ensure_ascii=False, separators=(',', ':')).encode()
        assert r['body'] == hashlib.sha256(payload).hexdigest()
        reply = r['response']
        assert reply['usage']['output_tokens'] == 0 and reply['usage']['input_tokens'] == x['tokens']
        if not args['no_trace']:
            tr = reply['trace']
            assert tr['valid'] and tr['head_calls'] == 1 and tr['head_hash'] == tr['token_hash']
            assert tr['head_tokens'] == tr['total_tokens'] == x['tokens']
            assert tr['questions'] == 3 and tr['options'] == 9 and len(tr['spans']) == 12
            assert tr['state_tokens'] == x['state_n']
            assert hashes.setdefault(i, tr['token_hash']) == tr['token_hash']
        probs[rep][i] = probabilities(reply)
        times[rep, idx[i]] = r['ms']
    p = np.stack([align(pr, items, labels) for pr in probs])
    start, end = min(r['t'] for r in test), max(r['end'] for r in test)
    assert end > start and times.min() > 0
    rate = len(test) / (end - start)
    perf = dict(records=len(test), repeats=reps, median_ms=np.median(times),
                mean_ms=times.mean(), p95_ms=np.percentile(times, 95), p99_ms=np.percentile(times, 99),
                elapsed_s=end-start, records_s=rate, decisions_s=3*rate,
                input_tokens_s=rate*np.mean([x['tokens'] for x in items]), file_bytes=meta['bytes'],
                file_gib=meta['bytes']/2**30, **memory(folder, start, end),
                repeat_fields=(reps-1)*len(items)*3,
                repeat_flips=int((p[1:].argmax(-1) != p[0].argmax(-1)).sum()) if reps > 1 else None,
                repeat_max_abs=float(abs(p[1:]-p[0]).max()) if reps > 1 else None)
    details = dict(engine_sha=meta['engine_sha'], rows_sha=sha(folder/'rows.jsonl'),
                   model=args['weights'], settings={k: args[k] for k in
                   ('devices','ngl','ub','ctx','clients','no_trace','no_telemetry','env')},
                   measured_order=[[r['id'] for r in test if r['rep'] == j] for j in range(reps)])
    return p[0], times, perf, details


def js(p, q):
    mid = .5*(p+q)
    def kl(x):
        ratio = np.divide(x, mid, out=np.ones_like(x), where=x > 0)
        return (x*np.log(ratio)).sum(-1)
    return np.maximum(.5*(kl(p)+kl(q)), 0.)


def scores(p, truth, base):
    one_hot = np.eye(4)[truth]
    pred = p.argmax(-1)
    ok = pred == truth
    error = abs(p-base)
    conf = p.max(-1)
    return dict(accuracy=ok.astype(float),
                agreement=(pred == base.argmax(-1)).astype(float),
                brier=np.square(p-one_hot).sum(-1),
                nll=-np.log((p*one_hot).sum(-1).clip(min=EPS)),
                max_abs=error.max(-1), tv=.5*error.sum(-1), js=js(p, base),
                confidence=conf, high_wrong_rate=((conf >= HIGH) & ~ok).astype(float),
                high_flip_rate=((pred != base.argmax(-1)) &
                                (np.maximum(conf, base.max(-1)) >= HIGH)).astype(float))


def sample_weights(n, draws):
    # Resample whole observations. The same draw is used for both sides of every pair.
    indices = np.random.default_rng(SEED).integers(n, size=(draws, n))
    counts = np.zeros((draws, n))
    np.add.at(counts, (np.arange(draws)[:, None], indices), 1)
    return counts/n, indices


def means(metrics, weights):
    values = np.column_stack([v.mean(axis=1) for v in metrics.values()])
    bounds = np.quantile(np.einsum('ij,jk->ik', weights, values), [.025,.975], axis=0)
    result = {}
    for key, v, lo, hi in zip(metrics, values.mean(axis=0), *bounds):
        result.update({key: float(v), key+'_lo': float(lo), key+'_hi': float(hi)})
    return result


def high_stats(p, q, truth, weights):
    """p is the candidate, q its comparator. Include conditional denominators."""
    c, d = p.max(-1), q.max(-1)
    flip = p.argmax(-1) != q.argmax(-1)
    wrong = p.argmax(-1) != truth
    hi, other = c >= HIGH, d >= HIGH
    def ratio(x, y):
        return float((x & y).sum()/y.sum()) if y.any() else None
    def ci(x, y):
        num = np.einsum('ij,j->i', weights, (x & y).sum(axis=1))
        den = np.einsum('ij,j->i', weights, y.sum(axis=1))
        nonempty = den > 0
        if not nonempty.any():
            return None, None
        return np.quantile(num[nonempty]/den[nonempty], [.025, .975])
    v = dict(high_n=int(hi.sum()), high_wrong=int((hi & wrong).sum()),
             high_risk=ratio(wrong, hi), high_fraction_of_errors=ratio(hi, wrong),
             changes_acceptance=int((hi != other).sum()))
    for tag, mask in [('either',hi|other),('both',hi&other),('candidate',hi),('comparator',other)]:
        v['high_'+tag+'_n'] = int(mask.sum())
        v['high_'+tag+'_flips'] = int((mask & flip).sum())
        v['high_'+tag+'_disagreement'] = ratio(flip, mask)
    v['high_risk_lo'],v['high_risk_hi'] = ci(wrong, hi)
    v['high_either_disagreement_lo'],v['high_either_disagreement_hi'] = ci(flip, hi|other)
    return v


def summary(name, p, truth, base, weights):
    s = scores(p, truth, base)
    dev = s['max_abs']
    ok = s['accuracy'] > 0
    conf = s['confidence']
    return dict(model=name, observations=len(p), fields=truth.size,
                correct=int(ok.sum()), all_correct=int(ok.all(-1).sum()),
                matched=int(s['agreement'].sum()), tied=int(((p == conf[...,None]).sum(-1)>1).sum()),
                **means(s, weights), **high_stats(p, base, truth, weights),
                confidence_correct=conf[ok].mean() if ok.any() else None,
                confidence_wrong=conf[~ok].mean() if (~ok).any() else None,
                median_max_abs=np.median(dev), p95_max_abs=np.percentile(dev,95), worst_max_abs=dev.max(),
                median_js=np.median(s['js']), worst_js=s['js'].max(),
                **{f'above_{k}pp':int((dev > k/100).sum()) for k in (1,5,10)})


def contrast(x, y, probs, truth, times, perf, weights, indices):
    """Report both direct pair distances and changes in errors relative to E0."""
    a, b = probs[x], probs[y]
    u, v = (scores(p, truth, probs['E0']) for p in (a,b))
    ok0, ok1 = u['accuracy'] > 0, v['accuracy'] > 0
    change = {'delta_'+key: v[key]-u[key] for key in u}
    change['direct_max_abs'] = abs(b-a).max(-1)
    change['direct_js'] = js(a,b)
    change['direct_flip_rate'] = (b.argmax(-1) != a.argmax(-1)).astype(float)
    # Each sampled ID contributes every repetition, with matched indices for both servers.
    stats = dict(baseline=x, alternative=y, fields=truth.size,
                 wrong_to_right=int((~ok0 & ok1).sum()), right_to_wrong=int((ok0 & ~ok1).sum()),
                 flips=int(change['direct_flip_rate'].sum()),
                 **means(change, weights), **high_stats(b,a,truth,weights),
                 direct_median_max_abs=np.median(change['direct_max_abs']),
                 direct_worst_max_abs=change['direct_max_abs'].max())
    if x == 'E0':
        stats.update(delta_median_ms=None, delta_median_ms_lo=None, delta_median_ms_hi=None,
                     decisions_s_ratio=None, delta_file_bytes=None)
    else:
        a_ms, b_ms = times[x], times[y]
        def med(t):
            return np.median(t[:, indices], axis=(0,2))
        lo,hi = np.quantile(med(b_ms)-med(a_ms), [.025,.975])
        stats.update(delta_median_ms=np.median(b_ms)-np.median(a_ms),
                     delta_median_ms_lo=lo, delta_median_ms_hi=hi,
                     decisions_s_ratio=perf[y]['decisions_s']/perf[x]['decisions_s'],
                     delta_file_bytes=perf[y]['file_bytes']-perf[x]['file_bytes'])
    return stats


def details(name, items, labels, truth, p, base):
    metrics = scores(p, truth, base)
    data = []
    for i, x in enumerate(items):
        for j, key in enumerate(FIELD):
            opts = labels[i][j]
            a, b = base[i,j], p[i,j]
            data.append(dict(model=name,id=x['id'],family=x['family'],field=key,gold=opts[truth[i,j]],
                             original=opts[a.argmax()],candidate=opts[b.argmax()],original_confidence=a.max(),
                             p_gold=b[truth[i,j]], original_p_gold=a[truth[i,j]],
                             **{k:t[i,j] for k,t in metrics.items()}))
    return data


def plot(names, summaries, probs, path):
    palette = ['#64768c',TEAL,'#368ac2', '#7a55a7',RUST,'#d88a1b']
    colors = [palette[int(m[1:])] for m in names]
    labels = [f"{m}   {MODEL[m]}" for m in names]
    n = len(names)
    fig, ax = plt.subplots(2,2,figsize=(12,7.8))
    fig.subplots_adjust(top=.82,left=.155,right=.965,bottom=.16,hspace=.52,wspace=.3)
    fig.text(.025,.95, 'Clef-2   /   Numerical fidelity and serving cost', size=17, weight='bold')
    fig.text(.025,.903, '40 observations  ·  120 fields  ·  E0 is the original BF16 model on CPU  ·  Mac variants use the same server build', color=GRAY)
    y = np.arange(n)
    for axis in ax.flat:
        axis.grid(axis='x',color='#e4e9ec')
        axis.set_yticks(y,labels if axis in ax[:,0] else names)
        axis.set_ylim(n-.45,-.55)
        axis.tick_params(axis='y',length=0,pad=7)
    for axis,k,title in [(ax[0,0],'accuracy','Correct against independent keys'),
                         (ax[0,1],'agreement','Same top option as BF16')]:
        axis.set_title(title,loc='left',fontsize=12,pad=12,weight='bold')
        for j,m in enumerate(names):
            r=summaries[m]
            axis.plot([r[k+'_lo'],r[k+'_hi']], [j,j], color=colors[j],lw=2.2)
            axis.scatter(r[k],j,c=colors[j],s=44,zorder=4)
            axis.text(1.035, j, f"{r[k]:.1%}", va='center',ha='left',color=INK, size=9)
        low=min(summaries[m][k+'_lo'] for m in names)
        axis.set_xlim(max(0,min(.67,low-.025)),1.115)
        axis.set_xticks([.7,.8,.9,1])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
    left,right=ax[1]
    left.set_title('Largest probability change per field',loc='left',fontsize=12,pad=12,weight='bold')
    left.xaxis.set_major_formatter(PercentFormatter(1))
    left.set_xlim(-.025,1.03)
    right.set_title('Median response time per record',loc='left',fontsize=12,pad=12,weight='bold')
    max_ms=max(summaries[m]['median_ms'] for m in names[1:])
    right.set_xlim(0,max_ms*1.32)
    right.set_xlabel('Milliseconds, one request at a time')
    for axis in (left,right):
        axis.text(.015,0,'Reference' if axis is left else 'No Mac measurement',transform=axis.get_yaxis_transform(),
                  va='center',color=GRAY,fontsize=9)
    for j,m in enumerate(names[1:], start=1):
        d=abs(probs[m]-probs['E0']).max(-1).ravel()
        lo,hi=np.median(d),np.percentile(d,95)
        left.plot([lo,hi],[j,j],lw=2.2,color=colors[j])
        left.scatter(lo,j,color=colors[j],s=38,zorder=4)
        left.scatter(hi,j,color=colors[j],s=87,zorder=4,marker='|')
        left.scatter(d.max(),j,color=colors[j],s=38,zorder=4,marker='x')
        ms=summaries[m]['median_ms']
        right.barh(j,ms,color=colors[j],height=.45)
        right.text(ms+.02*max_ms,j,f'{ms:,.0f} ms',va='center',size=9)
    left.set_xlabel('Dot = median     | = 95th percentile     × = maximum')
    fig.text(.025,.059,'Top panels show 95% percentile intervals from resampling entire observations. The same keys and records are used across models.',size=9,color=GRAY)
    fig.text(.025,.030,'Labels give eligible backbone matrix precision and head storage. Three embedding tables remain Q8 across Mac runs. Error includes backend effects.',size=9,color=GRAY)
    fig.savefig(path,dpi=170)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', nargs='+', choices=list(MODEL)[1:], default=list(MODEL)[1:])
    parser.add_argument('--raw', type=Path, default=ROOT/'raw')
    parser.add_argument('--out', type=Path, default=ROOT/'derived')
    parser.add_argument('--plots', type=Path, default=ROOT/'plots')
    parser.add_argument('--draws', type=int, default=20_000)
    args=parser.parse_args()
    names=['E0']+sorted(set(args.models))
    fixture=ROOT/'data/e.jsonl'
    source=ROOT.parent/'reference.jsonl'
    assert sha(source)=='9cc465ec937a38fbf6913e1c9335af16101465d351ae41d724c0886aa80859b3'
    cases=rows(fixture)
    original=rows(ROOT.parent/'eval.jsonl')
    assert len(cases)==len(original)==40
    # Preserve question insertion order when checking the wire records against Phase I.
    original={x['id']:x for x in original}
    ref={x['id']:x for x in rows(source) if x['id']!='smoke'}
    assert len(original)==len(ref)==len(set(x['id'] for x in cases))==40
    labels=[]
    for x in cases:
        o=original[x['id']]
        r=ref[x['id']]
        assert x['gold']==o['gold'] and x['family']==o['category'] and x['tokens']==r['tokens']
        assert json.dumps(x['record'])==json.dumps(o['record'])
        labels.append([list(r['scores'][k]) for k in FIELD])
    truth=np.array([[labs[j].index(x['gold'][k]) for j,k in enumerate(FIELD)]
                    for labs,x in zip(labels,cases)])
    probs={'E0': align({k:r['scores'] for k,r in ref.items()}, cases, labels)}
    hashes, times, perf, inputs = {}, {}, {}, {}
    for name in names[1:]:
        probs[name], times[name], perf[name], inputs[name] = load_run(
            args.raw/name.lower(), name, sha(fixture), cases, labels, hashes)
    assert len({r['engine_sha'] for r in inputs.values()})==1
    assert all(r['settings']==inputs[names[1]]['settings'] for r in inputs.values())
    assert len(hashes) in (0,len(cases))
    weights,indices=sample_weights(len(cases),args.draws)
    headline={}
    slices, fields, worst = [], [], []
    for name,p in probs.items():
        headline[name] = dict(**summary(name,p,truth,probs['E0'],weights), **perf.get(name,{}))
        for j,field in enumerate(FIELD):
            use=slice(j,j+1)
            slices.append(dict(group='field',name=field,**summary(
                name,p[:,use],truth[:,use],probs['E0'][:,use],weights)))
        for family in sorted({x['family'] for x in cases}):
            use=np.array([i for i,x in enumerate(cases) if x['family']==family])
            w,_=sample_weights(len(use),args.draws)
            slices.append(dict(group='family',name=family,**summary(
                name,p[use],truth[use],probs['E0'][use],w)))
        data=details(name,cases,labels,truth,p,probs['E0'])
        fields.extend(data)
        if name!='E0':
            ranked=sorted(data,key=lambda r:-r['max_abs'])
            worst.extend(dict(rank=i,**r) for i,r in enumerate(ranked,1) if i<=5 or not r['agreement'])
    pairs=[('E0',y) for y in names[1:]] + [(x,y) for x,y in PAIRS if x in probs and y in probs]
    # Keep CSV columns identical for E0, whose timing cannot be compared to the Mac.
    headline['E0'].update({k:None for k in perf[names[1]]})
    contrasts=[contrast(x,y,probs,truth,times,perf,weights,indices) for x,y in pairs]
    for name,row in headline.items():
        print(name,'correct',row['correct'],'matched',row['matched'],'Brier',round(row['brier'],5),
              'NLL',round(row['nll'],5),'median max abs',round(row['median_max_abs'],6),
              'high-confidence errors',f"{row['high_wrong']}/{row['high_n']}",'median ms',row['median_ms'])
    args.out.mkdir(parents=True,exist_ok=True)
    args.plots.mkdir(parents=True,exist_ok=True)
    for suffix,data in [('',list(headline.values())),('_slices',slices),('_fields',fields),
                        ('_pairs',contrasts),('_worst',worst)]:
        if data:
            table(args.out/f'fidelity{suffix}.csv',data)
    audit = dict(inputs=inputs,fixture_sha=sha(fixture),reference_sha=sha(source),matching_hashes=len(hashes),
        confidence_threshold=HIGH,seed=SEED,draws=args.draws,models={m:MODEL[m] for m in names},
        methods=[
            'All quality metrics use repetition zero. Timing uses all measured repetitions and excludes warmups.',
            'Unit of resampling is the entire observation, preserving all its fields, repeats and configurations. Intervals are paired 2.5 and 97.5 percentiles.',
            'Top predictions use the first argmax in the BF16 option order. Ordinal scores use the modal class. Brier sums squared errors over options. NLL uses a 1e-15 probability floor. NLL and Jensen-Shannon use natural logs.',
            'max_abs is the mean over fields of each distribution’s largest absolute coordinate change. tv is mean total variation. Reference is E0 except for direct pair statistics.',
            'All rate columns are fractions. high_wrong_rate and high_flip_rate use all fields as denominator. high_risk is error conditional on confidence at least 0.9. high_either_disagreement conditions on either distribution at or above 0.9. Empty denominators are blank. Conditional intervals exclude draws with empty denominators.',
            'Pair deltas are alternative minus baseline in metrics relative to E0 or gold. Direct distances and high-confidence counts in pairs compare alternative with baseline. Speed ratio is alternative divided by baseline.',
            'Timing percentiles use linear interpolation. Throughput uses first test dispatch to last test completion. The median latency contrast resamples all repetitions of each matched observation. It cannot capture confounding by run order or thermal drift.',
            'Model and compute buffers are allocations from the server log. Peak RSS and simultaneous device-wide IORegistry in-use VRAM are sampled during measured requests. Peaks can be missed. The counters are not additive.',
            'The small corpus has multiple items per template. Bootstrap intervals reflect within-corpus uncertainty only. E0 and the Mac differ in runtime and numerical path as well as storage.',
        ])
    (args.out/'fidelity_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    plot(names,headline,probs,args.plots/'fidelity.png')


if __name__=='__main__':
    main()
