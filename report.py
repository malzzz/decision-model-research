"""Run after analyze.py. Output is scoped to the paired Mac tests."""
import json,sys
from pathlib import Path
base=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
s=json.loads((base/'summary.json').read_text())
a,b=s['clef'],s['clef-2']
cases={r['id']:r for r in map(json.loads,Path('eval.jsonl').read_text().splitlines())}
answers={m:{r['id']:r for r in map(json.loads,(base/(m+'.jsonl')).read_text().splitlines()) if r['stage']=='paired'} for m in ('clef','clef-2')}
def wp(m):
    high=[r['pred'][q]==cases[i]['gold'][q] for i,r in answers[m].items() for q,p in r['probs'].items() if max(p.values())>=.9]
    return f"{len(high)-sum(high)}/{len(high)}"
def percent(d,n):return f'{d}/{n} ({d/n:.1%})'
def perf(f):return f"{f/1000:.3f} s"
def category(x):return f"| {x.title()} | {a['categories'][x]}/24 | {b['categories'][x]}/24 |"
cats='\n'.join(category(x) for x in ('support','returns','entailment','inventory','scheduling'))
def field(k,label):return f"| {label} | {a['fields'][k]}/40 | {b['fields'][k]}/40 |"
fields='\n'.join(field(k,l) for k,l in [('choice','Four-way choice'),('noul','Yes/no'),('score','Three-level score')])
ref=s['reference']
delta,lo,hi=s['paired_delta_pp']['field']
assert all(answers['clef'][i]['tokens']==answers['clef-2'][i]['tokens'] for i in cases)
assert set(answers['clef-2'])==set(cases)
assert all(d['count']==40 for d in (a,b))
inventory=answers['clef-2']['inventory-04']['probs']['choice']['split']
assert inventory>.50
text=f"""# Clef and Clef-2 on the Mac Pro

Measured December 11, 2026 on macOS 26.6.2 with a Xeon W-3245 and two Radeon Pro Vega II Duo boards. The four 32 GB Metal devices ran the same standalone llama.cpp v1.1.1 binary with ToshLLM 0.89.0 engine patches and a local Clef-2 integration. Both checkpoints used Q8_0 GGUFs with their own trained decision heads. The original generation server is unchanged.

**Clef-2 is the better choice for these records.** It delivered {b['decisions_s']/a['decisions_s']:.2f} times the decision throughput and answered {b['correct']-a['correct']} more fields correctly. Its accuracy lead is less certain than its speed advantage. This is a small, synthetic text and JSON evaluation.

## Paired results

| Metric | Clef | Clef-2 |
|---|---:|---:|
| Correct fields | {percent(a['correct'],120)} | {percent(b['correct'],120)} |
| All three fields correct | {percent(a['perfect'],40)} | {percent(b['perfect'],40)} |
| Median time per record | {perf(a['median_ms'])} | {perf(b['median_ms'])} |
| Mean time per record | {perf(a['mean_ms'])} | {perf(b['mean_ms'])} |
| 95th percentile time | {perf(a['p95_ms'])} | {perf(b['p95_ms'])} |
| Records per second | {a['records_s']:.3f} | {b['records_s']:.3f} |
| Individual decisions per second | {a['decisions_s']:.2f} | {b['decisions_s']:.2f} |
| Effective input tokens per second | {a['input_tps']:.1f} | {b['input_tps']:.1f} |
| Incorrect among predictions at or above 90% probability | {wp('clef')} | {wp('clef-2')} |
| GPU model buffers, sum over four devices | {a['metal_model_gib']:.2f} GiB | {b['metal_model_gib']:.2f} GiB |
| Host-mapped model buffers | {a['mapped_model_gib']:.2f} GiB | {b['mapped_model_gib']:.2f} GiB |

Each model received the same 40 byte-identical requests, one at a time over loopback. Each had {a['min_tokens']}–{a['max_tokens']} input tokens and three typed questions. No output tokens were generated. Server logs showed no cached prompts or truncation. Times include HTTP overhead and exclude loading, three warmups and the separate repeat tests. Buffer sizes are allocations reported by llama.cpp, excluding workspaces and caches. Clef-2 keeps a large n-gram embedding table mapped on the host.

The field accuracy difference was {delta:+.1f} percentage points. A paired 95% bootstrap interval from resampling whole records was {lo:+.1f} to {hi:+.1f} points. Scenarios within a category reuse a template, so the sample provides limited evidence about other workloads.

## Where the decisions differed

| Category | Clef | Clef-2 |
|---|---:|---:|
{cats}

| Question format | Clef | Clef-2 |
|---|---:|---:|
{fields}

For inventory-04 the order requested 14 units. East had 8 units and West had 7, each with one reserved. Only 13 were available. Clef-2 assigned {inventory:.1%} probability to filling the order by combining the sites. Keep arithmetic, cutoffs and calendar overlap checks in code when correctness matters. A high predicted probability alone did not rule out mistakes.

## Independent checks

* Repeating five records reproduced {a['repeat_agreement']}/15 Clef and {b['repeat_agreement']}/15 Clef-2 decisions. For these five, jointly answering all three questions took {a['joint_seconds']:.2f} vs {a['solo_seconds']:.2f} seconds for Clef and {b['joint_seconds']:.2f} vs {b['solo_seconds']:.2f} seconds for Clef-2, compared with sending three separate requests per record.
* A separate Linux CPU run using the original [Cloudflare Clef-2](https://huggingface.co/Cloudflare/clef-2) BF16 checkpoint and Python head matched {ref['match']}/120 Mac top choices. Input counts matched throughout. The median largest absolute option probability difference per field was {ref['median_max_abs_probability_diff']:.4f}. The largest difference was {ref['max_abs_probability_diff']:.3f} on scheduling-05. The BF16 run chose true for room availability after a shift and the Mac chose false, which matched the key. These results do not isolate the effects of quantization, backend or numerical precision.
* The initial [Clef](https://huggingface.co/Cloudflare/clef) pass overlapped a checksum job. Its timings are excluded. The clean run reproduced {s['pilot_check']}/120 initial field choices.

## Files

[Reproduction instructions](REPRODUCE.md) include the local launcher, input format and build provenance. [Field comparisons](results/paired.csv), [metrics](results/summary.json), [fixtures and keys](eval.jsonl), [Clef responses](results/clef.jsonl), [Clef-2 responses](results/clef-2.jsonl) and [reference outputs](reference.jsonl) are included.
"""
Path('REPORT.md').write_text(text)
