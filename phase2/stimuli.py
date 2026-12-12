"""Fixed nested probes, plus state-length controls for a known decision table."""
import json,random,sys,types,hashlib,struct
from pathlib import Path
from tokenizers import Tokenizer
model=Path(sys.argv[1])
sys.path.insert(0,str(model.resolve()))
from joint_schema_model import encode_record,render
tok=Tokenizer.from_file(str(model/'tokenizer-compat/tokenizer.json'))
def ids(s):return tok.encode(s,add_special_tokens=False).ids
def tokenizer(s,add_special_tokens=False):return types.SimpleNamespace(input_ids=ids(s))
def write(name,items):
    dest=Path('data')/name
    rows=list(items)
    with dest.with_suffix('.jsonl').open('w') as f:
        for r in rows:print(json.dumps(r,ensure_ascii=False,separators=(',',':')),file=f)
    print(name,len(rows), sorted(set((len(r['gold']),r['tokens']) for r in rows)))
def encode(name,obs,questions,gold,**fields):
    record=dict(state=obs,questions=questions)
    enc=encode_record(tokenizer,record,max_length=32768)
    return dict(id=name,record=record,gold=gold,tokens=len(enc.input_ids),state_n=len(ids(render(obs))),**fields)
def question(s):return dict(type='choice',instructions=s,criteria={'no':None,'yes':None})
def binary(cond):return 'yes' if cond else 'no'
names='Oak Elm Ash Yew Pine Birch Maple Cedar Hazel'.split()
def table(seed,n=9):
    rng=random.Random(127+seed)
    txt=['CURRENT event rooms. Columns: room, seats, booked, floor, projector, catering, step-free.']
    items=[]
    for i,name in enumerate(names[:n]):
        cap=rng.choice([20,30,40,50,60,70])
        book=cap-rng.choice([0,2,4,8,12,16])
        floor=rng.randint(1,4)
        pr,food,access=[rng.choice([True,False]) for _ in range(3)]
        txt.append(f'{name} {cap} {book} {floor} {binary(pr)} {binary(food)} {binary(access)}')
        items.append([(f'{name}: projector available?',pr),(f'{name}: room for 6 more?',cap-book>=6),
                      (f'{name}: floor above 2?',floor>2),(f'{name}: step-free access?',access),
                      (f'{name}: includes catering?',food),(f'{name}: at least 50 seats?',cap>=50),
                      (f'{name}: over 30 booked?',book>30),(f'{name}: fully booked?',book>=cap)])
    pairs=[items[i][j] for j in [1,0,4,2,3,5,7,6] for i in range(n)]
    return '\n'.join(txt),pairs
def fields(pairs,k):
    qs={str(i):question(x) for i,(x,g) in enumerate(pairs[:k])}
    gold={str(i):binary(g) for i,(x,g) in enumerate(pairs[:k])}
    assert len(qs)==k
    return qs,gold

def other_table(seed):
    rng=random.Random(712+seed)
    rooms='A B C D E F G H I'.split()
    cases=[]
    if seed==1:
        text=['Outbound freight by bay. Columns: bay, pallets, kilos, carrier, sealed, inspected, cold.']
        for i,name in enumerate(rooms):
            n,kg=rng.randint(2,14),rng.randint(60,230)
            co=rng.choice(['Sun','Bay'])
            a,b,c=[rng.choice([True,False]) for _ in range(3)]
            text.append(f'{name} {n} {kg} {co} {binary(a)} {binary(b)} {binary(c)}')
            cases.append([(f'Bay {name}: cleared (sealed and inspected)?',a and b),
              (f'Bay {name}: cold cargo?',c),(f'Bay {name}: Sun carrier?',co=='Sun'),
              (f'Bay {name}: 8 or more pallets?',n>=8),(f'Bay {name}: over 120 kg?',kg>120),
              (f'Bay {name}: inspected?',b),(f'Bay {name}: sealed?',a),(f'Bay {name}: over 15 kg per pallet?',kg>15*n)])
    else:
        text=['Exhibition ledger. Columns: wing, artist, medium, year, works, loan, restored.']
        for i,name in enumerate(rooms):
            artist=rng.choice(['Mai','Joe'])
            medium=rng.choice(['oil','ink'])
            year,n=rng.randint(1940,2020),rng.randint(1,8)
            a,b=[rng.choice([True,False]) for _ in range(2)]
            text.append(f'{name} {artist} {medium} {year} {n} {binary(a)} {binary(b)}')
            cases.append([(f'Wing {name}: loan needing restoration (loan and not restored)?',a and not b),
              (f'Wing {name}: Mai works?',artist=='Mai'),(f'Wing {name}: ink?',medium=='ink'),
              (f'Wing {name}: on loan?',a),(f'Wing {name}: restored?',b),
              (f'Wing {name}: pre-1980?',year<1980),(f'Wing {name}: more than 3 works?',n>3),
              (f'Wing {name}: loan in oil?',a and medium=='oil')])
    return '\n'.join(text), [cases[i][j] for j in range(8) for i in range(9)]
def nested():
    for seed in range(3):
        state,ps=other_table(seed) if seed else table(seed)
        for k in [1,2,4,8,16,32,64,65]:
            yield encode(f'a-{seed}-{k}',state,*fields(ps,k),seed=seed)
def ledger(seed,kind):
    state,ps=table(seed,4)
    records=[r.split() for r in state.splitlines()[1:]]
    for i in range(2400):
        room,seats,booked,floor,projector,food,access=records[(i*7+seed)%4]
        loc=room if kind=='relevant' else ['Quartz','Garnet','Topaz','Marble'][i%4]
        if kind=='noise':
            projector,food,access=['yes' if (i//(k+2))%2 else 'no' for k in range(3)]
            seats=str(20+10*(i%4))
            booked=str(5+i%15)
            floor=str(1+i%4)
        vals=[f'counted {seats} seats in {loc}',f'{loc} booking total {booked}',f'floor {floor} for {loc}',
              f'projector for {loc}: {projector}',f'catering for {loc}: {food}',f'step-free route for {loc}: {access}']
        yield f'Inspection {i+1} confirmed {vals[i%7%6]}.\n'
def contexts():
    for size in [512,1024,2048,4096,8192,16384]:
        for k in [1,8,32]:
            for seed in [0,4]:
                state,ps=table(seed,4)
                questions,gold=fields(ps,k)
                for q in questions.values():
                    q['instructions']=q['instructions'].replace(': ', ' ').removesuffix('?')
                fixed=encode('base',state,questions,gold)['tokens']
                if size==512: print('minimum B before extension',seed,k,fixed)
                if fixed+20>size:continue
                for loc,frac in zip(['start','middle','end'],[0,.5,1]):
                    for kind in ['relevant','noise']:
                        lines=list(ledger(seed,kind)); pieces=[];n=0
                        for line in lines:
                            n+=len(ids(line))
                            if fixed+n>size-4: break
                            pieces.append(line)
                        pos=int(frac*len(pieces))
                        before=''.join(pieces[:pos])
                        content=before+state+'\n' + ''.join(pieces[pos:])
                        rem=size-fixed+len(ids(state))-len(ids(content))
                        content=content.rstrip()+'\n'+' Note'*max(0,rem)
                        name=f'b-{size}-{k}-{seed}-{kind}-{loc}'
                        row=encode(name,content,questions,gold,target=size,seed=seed,kind=kind,position=loc,evidence_offset=len(ids(before)))
                        assert abs(row['tokens']-size)<=4,name
                        yield row
def extras():
    for x in nested():
        k=len(x['gold'])
        if k not in [1,8,32]:continue
        s=x['record']['state']; target=next(y['tokens'] for y in nested() if y['seed']==x['seed'] and len(y['gold'])==64)
        yield encode('match-'+x['id'],s+'\n'+' Note'*(target-x['tokens']-1),x['record']['questions'],x['gold'],seed=x['seed'])
if __name__=='__main__':
    write('a',nested());write('b',contexts());write('match',extras())
    base=list(map(json.loads,open('../eval.jsonl')))
    write('e',(encode(x['id'], x['record']['state'], x['record']['questions'],x['gold'],family=x['category']) for x in base))
    write('d',(encode(x['id'], x['record']['state'], x['record']['questions'],x['gold']) for x in base[:10]))
