#!/usr/bin/env python3
"""Post hoc exact-token control for Phase II-C, separate from the primary analysis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from schema_analysis import (
    DRAWS, LABELS, ROOT, SEED, boot_weights, csv_write, effects, load_corpus,
    score, summarize_means,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def wire(record):
    return json.dumps(record, ensure_ascii=False, separators=(',', ':')).encode()


def collect(path):
    """Pair one fresh stamp control with the original measures for each ID."""
    original = ROOT / 'raw/c/rows.jsonl'
    ids, family, gold, p, lengths, _, first, _ = load_corpus(original)
    req = {(r['id'],r['condition']):r for r in map(json.loads,(ROOT/'data/c.jsonl').read_text().splitlines())}
    base = {(r['id'],r['condition']):r for r in map(json.loads,original.read_text().splitlines()) if r['phase']=='test'}
    fixture = ROOT / 'data/exact.jsonl'
    variants = {r['id']:r for r in map(json.loads, fixture.read_text().splitlines())}
    assert len(variants) == 100 and sorted(variants) == ids
    lines = list(map(json.loads, path.read_text().splitlines()))
    raw = [r for r in lines if r['phase'] != 'warm']
    run = {r['id']:r for r in raw}
    assert len(raw) == 100 and sorted(run) == ids, 'Need one C3T response per ID'
    meta = path.with_name('meta.json')
    engine_match = None
    if meta.exists():
        info = json.loads(meta.read_text())
        assert info['complete'] and info['jobs'] == 100 and info['input_sha'] == digest(fixture.read_bytes())
        engine_match = info['engine_sha'] == json.loads(original.with_name('meta.json').read_text())['engine_sha']
    log = path.with_name('server-0.log')
    if log.exists():
        text = log.read_text()
        assert text.count('cached n_tokens = 0,') == text.count('truncated = 0') == len(lines)
    p['C3T'] = np.empty_like(p['C2'])
    lengths['C3T'] = np.empty_like(lengths['C2'])
    same = np.zeros(len(ids),dtype=bool)
    offsets = []
    for j,i in enumerate(ids):
        x, obs = variants[i], run[i]
        assert obs['condition'] == x['condition'] == 'C3T' and obs['phase']=='test' and obs['status']==200
        body = x['record']
        assert digest(wire(body)) == obs['body'], i
        assert x['anchor']=='x' and x['gold']==LABELS[gold[j]] and x['map']==dict(zip(LABELS,LABELS))
        old = req[i,'C3']['record']
        cmp = req[i,'C2']['record']
        assert body['state'] == old['state'] == cmp['state']
        assert list(body['questions']) == list(old['questions']) == list(cmp['questions'])
        assert body['questions']['x'] == cmp['questions']['x'] == old['questions']['x']
        assert body['questions']['y']['criteria'] == old['questions']['y']['criteria']
        same[j] = wire(body)==wire(old)
        assert same[j] == (obs['body']==base[i,'C3']['body'])
        result = obs['response']
        trace = result['trace']
        two = base[i,'C2']['response']['trace']
        three = base[i,'C3']['response']['trace']
        assert trace['head_calls']==1 and trace['valid'] and trace['token_hash']==trace['head_hash']
        assert trace['head_tokens']==trace['total_tokens']==result['usage']['input_tokens']==x['tokens']
        assert trace['total_tokens']==sum(trace[part+'_tokens'] for part in ('prefix','state','schema','suffix'))
        assert result['usage']['output_tokens']==0 and set(result['answers'])=={'x','y'}
        assert trace['questions']==2 and trace['options']==8 and len(trace['spans'])==10
        assert all(0<=a<b<=trace['total_tokens'] for a,b in trace['spans'])
        assert all(a[1]<=b[0] for a,b in zip(trace['spans'],trace['spans'][1:]))
        assert trace['state_hash']==three['state_hash']==two['state_hash']
        assert all(trace[k]==two[k] for k in ('prefix_tokens','state_tokens','schema_tokens','suffix_tokens','total_tokens'))
        # Span order is the user question order. Each question is followed by its four options.
        ix = list(body['questions']).index('x')*5
        assert (ix==0) == first[j]
        matched = trace['spans'][ix:ix+5]
        assert matched == two['spans'][ix:ix+5], i
        assert same[j] == (trace['token_hash']==three['token_hash']), i
        lengths['C3T'][j] = trace['total_tokens']
        answer = result['answers']['x']
        values = p['C3T'][j]
        values[:] = [answer['probabilities'][k] for k in LABELS]
        assert len(answer['probabilities'])==4 and np.isfinite(values).all() and np.all(values>=0)
        assert abs(values.sum()-1)<1e-5 and np.count_nonzero(values==values.max())==1
        assert LABELS[values.argmax()]==answer['choice']
        offsets.append(dict(id=i, family=family[j], position=ix//5+1,
            identical_to_C3=int(same[j]), full_answer_repeat=int(result['answers']==base[i,'C3']['response']['answers']) if same[j] else '',
            c3_tokens=int(lengths['C3'][j]), matched_tokens=trace['total_tokens'],
            c3_instruction_start=three['spans'][ix][0], matched_instruction_start=matched[0][0],
            matched_instruction_end=matched[0][1], matched_option_end=matched[-1][-1],
            matched_spans=json.dumps(matched,separators=(',',':')), gold=x['gold'], answer=answer['choice'],
            **{'p_'+k:values[t] for t,k in enumerate(LABELS)}))
    assert same.sum()==29 and np.all((lengths['C2']==lengths['C3'])==same)
    audit=dict(identical_c3_requests=int(same.sum()), identical_c3_answers=sum(r['full_answer_repeat'] for r in offsets if r['identical_to_C3']),
               all_anchor_offsets_matched=len(offsets), c3t_sha256=digest(fixture.read_bytes()),
               raw_sha256=digest(path.read_bytes()), engine_match=engine_match, bootstrap_seed=SEED, draws=DRAWS)
    return ids,family,gold,p,lengths,first,same,offsets,audit


def compare(ids,families,gold,p,lengths,first,same):
    scores = {c:score(p[c],gold) for c in ('C0','C2','C3','C3T')}
    groups = {'all':np.ones(len(ids),bool),'changed':~same,'identical':same,
              'anchor first':first,'anchor last':~first}
    weights = {size:boot_weights(size)[0] for size in {int(g.sum()) for g in groups.values()}}
    summaries=[]
    pairs=[]
    for start,end in [('C3T','C2'),('C3','C3T'),('C3','C2'),('C0','C3T')]:
        s,t = scores[start],scores[end]
        effect = effects(p[start],p[end],s,t)
        for label,mask in groups.items():
            n=int(mask.sum())
            fields={k:v[mask] for k,v in effect.items()}
            largest=fields['max_abs']
            summary=summarize_means(fields,weights[n])
            summaries.append(dict(before=start,after=end,subset=label,n=n,
                correct_before=int(s['accuracy'][mask].sum()),correct_after=int(t['accuracy'][mask].sum()),
                mean_delta_tokens=float((lengths[end]-lengths[start])[mask].mean()),
                **summary,median_move=np.median(largest),p95_move=np.quantile(largest,.95),
                max_move=largest.max(),max_id=np.array(ids)[mask][largest.argmax()] if largest.max()>0 else ''))
        for n,i in enumerate(ids):
            pairs.append(dict(id=i,family=families[n],before=start,after=end,
                position=1 if first[n] else 2, identical_to_c3=int(same[n]),gold=LABELS[gold[n]],
                before_answer=LABELS[s['pred'][n]],after_answer=LABELS[t['pred'][n]],
                before_gold_p=s['p_gold'][n],after_gold_p=t['p_gold'][n],
                **{k:v[n] for k,v in effect.items()}))
    return scores,summaries,pairs


def report(base,audit,scores,summaries,pairs):
    def ci(row,field,scale=1.,digits=3):
        return ' '.join([f"{scale*row[field]:.{digits}f}",
                         f"[{scale*row[field+'_lo']:.{digits}f}, {scale*row[field+'_hi']:.{digits}f}]"])
    def n(row,key):
        return int(round(row['n']*row[key]))
    same_build = {True:'The two runs used the same binary digest.',
                  False:'Binary digests differ between blocks. Treat between-run changes as confounded with build differences.',
                  None:'A matching build digest could not be verified.'}[audit['engine_match']]
    out=['# Exact length and anchor placement control', '',
        'This exploratory check follows the [primary analysis](schema_results.md). C2 adds a proposed intermediate question. C3 adds an unrelated question about an archive stamp. C3T rewords only that stamp question to match C2 in total encoded length. The stamp, answer meanings, question order and observation remain fixed. The [control generator](exact_control.py) selects by token count, without optimizing against accuracy.',
        '',f"All {audit['all_anchor_offsets_matched']} C3T requests matched their C2 counterparts in prefix, state, schema and suffix lengths, state fingerprint, anchor instruction and all four anchor option spans. Each reached the decision head in one pass with its complete token fingerprint. {same_build}",
        '',f"Of the 100 C3T runs, {audit['identical_c3_requests']} repeated the original C3 body and token IDs exactly. Of those, {audit['identical_c3_answers']} reproduced both full answer objects. This is a repeatability check. Only 71 requests had altered wording. The full sample includes each observation once, so the changed-only subset is a sensitivity check on the same evidence.",
        '', '## Anchor performance', '',
        '| Schema | Correct / 100 | Brier | NLL, nats |','|---|---:|---:|---:|']
    for k,s in scores.items():
        out.append(f"| {k} | {int(s['accuracy'].sum())} | {s['brier'].mean():.3f} | {s['nll'].mean():.3f} |")
    out+=['','## Paired differences','',
          'Arrows indicate the direction of change. W→R and R→W count corrections and regressions. Other flips switch between two wrong choices. Positive loss differences indicate worse predictions. Intervals use 20,000 paired bootstrap draws of whole observations. Zero event counts can give degenerate intervals. The changed-only subset is selected by the original length difference and has a different mix of tasks.',
          '', '| Comparison | Subset | n | Flips | W→R | R→W | Δ accuracy, pp [95% CI] | Δ Brier [95% CI] | Δ NLL [95% CI] |',
          '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in summaries:
        if row['before']!='C3T' and row['after']!='C3T' and row['subset']!='all':continue
        if row['before']=='C0' and row['subset']!='all':continue
        out.append(f"| {row['before']} → {row['after']} | {row['subset']} | {row['n']} | {n(row,'flip')} | {n(row,'wrong_right')} | {n(row,'right_wrong')} | {ci(row,'delta_accuracy',100,1)} | {ci(row,'delta_brier')} | {ci(row,'delta_nll')} |")
    out+=['','## Individual cases','',
          'The examples below include all top-choice flips and the largest absolute option probability shift for each main contrast. Probabilities refer to the gold answer.', '']
    for a,b in [('C3T','C2'),('C3','C3T')]:
        sub=sorted((case for case in pairs if case['before']==a and case['after']==b),key=lambda x:-x['max_abs'])
        headline=next(r for r in summaries if r['before']==a and r['after']==b and r['subset']=='all')
        out+=[f"### {a} → {b}",'',
              f"Median largest per-option change was {headline['median_move']*100:.2f} pp and the maximum was {headline['max_move']*100:.2f} pp. Mean Jensen–Shannon divergence was {headline['js_nats']:.5f} nats.",
              '', '| Observation | Position | Original C3 repeated | Top choice | Key | Gold probability | Maximum shift, pp |',
              '|---|---:|---|---|---|---:|---:|']
        for j,r in enumerate(sub):
            if j and not r['flip']:continue
            out.append(f"| {r['id']} | {r['position']} | {'yes' if r['identical_to_c3'] else 'no'} | {r['before_answer']} → {r['after_answer']} | {r['gold']} | {r['before_gold_p']:.3f} → {r['after_gold_p']:.3f} | {100*r['max_abs']:.2f} |")
        out.append('')
    out+=['Matching removes the gross length and anchor-offset difference. Changing the auxiliary text can still affect its contextual representations, the terminal state and joint scoring. C3 → C3T changes both wording and length on the 71 amended requests. The same observations appear in the primary experiment, so this follow-up provides no independent replication.',
          '','Run `python3 phase2/exact_analysis.py` from the repository root.',
          '', '[Fixture](data/exact.jsonl) · [Mac responses](raw/exact/rows.jsonl) · [Audit](derived/exact_audit.json) · [Anchor spans and probabilities](derived/exact_scores.csv) · [Paired effects](derived/exact_effects.csv) · [Subsets and intervals](derived/exact_comparisons.csv)']
    (base/'exact_results.md').write_text('\n'.join(out)+'\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',type=Path,default=ROOT/'raw/exact/rows.jsonl')
    parser.add_argument('--out',type=Path,default=ROOT)
    args=parser.parse_args()
    ids,family,gold,p,lengths,first,same,offsets,audit=collect(args.rows)
    scores,summaries,pairs=compare(ids,family,gold,p,lengths,first,same)
    derived=args.out/'derived'
    derived.mkdir(parents=True,exist_ok=True)
    csv_write(derived/'exact_scores.csv',offsets)
    csv_write(derived/'exact_effects.csv',pairs)
    csv_write(derived/'exact_comparisons.csv',summaries)
    (derived/'exact_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    report(args.out,audit,scores,summaries,pairs)
    print(json.dumps(audit,indent=2))


if __name__=='__main__':
    main()
