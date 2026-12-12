"""Deterministic Clef-2 anchor interventions. No model calls or outcome-based filtering."""
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from random import Random
import argparse
import hashlib
import json

ROOT = Path(__file__).resolve().parent
IDS = 'ABCD'
ORIGINAL = dict(zip(IDS, IDS))
FAMILIES = defaultdict(list)


def register(family, state, anchor, paraphrase, options, expected, independent,
             related, complement, misleading):
    """The two derivations must agree *before* presentation is randomized."""
    assert expected == independent and expected in options, (family, state, expected, independent)
    assert len(set(options)) == len(options) == 4
    assert all(len(set(x[1])) == 4 for x in (related, complement))
    FAMILIES[family].append((state, anchor, paraphrase, options, expected,
                             related, complement, misleading))


def shuffled(rng, options):
    result = list(options)
    rng.shuffle(result)
    return result


def choice(instruction, options):
    assert len(options) == 4 and len(set(options)) == 4
    return dict(type='choice', instructions=instruction, criteria=dict(zip(IDS, options)))


def generate():
    # Keep the order of JSON keys. Re-serializing with sort_keys changes the experiment.
    datasets = {}
    for family, cases in sorted(FAMILIES.items()):
        assert len(cases) == 20
        slots = shuffled(Random('target-' + family), list(range(4)) * 5)
        first = shuffled(Random('position-' + family), [True, False] * 10)
        for index, (state, anchor, alt, opts, key, related, comp, false_frame) in enumerate(cases):
            oid = f'{family}-{index+1:02}'
            rng = Random('20261211-' + oid)
            visual = ['triangle', 'circle', 'square', 'diamond']
            emblem = rng.choice(visual)
            state = state + f'\nArchive stamp: {emblem}.'
            choices = shuffled(rng, [v for v in opts if v != key])
            choices.insert(slots[index], key)
            gold = IDS[choices.index(key)]
            base = choice(anchor, choices)
            para = choice(alt, choices)
            # The same choices and ordering in C3 and C4 isolate a change of framing.
            unrel = ('What symbol is printed on the archive stamp of this record?', visual)
            distract = (f'Suppose {false_frame}. Which archive stamp appears here?', visual)
            contexts = [related, comp, unrel, distract, (alt, opts)]
            extra = [choice(q, shuffled(rng, o)) for q, o in contexts]
            extra[3]['criteria'] = extra[2]['criteria'].copy()
            assert comp[0] not in (anchor, alt)
            rows = []
            for i in range(11):
                names = ('x', 'y') if i != 8 else ('p', 'r')
                query = para if i == 10 else base
                match = ORIGINAL
                if i == 7:
                    query = dict(base, criteria=dict(reversed(list(base['criteria'].items()))))
                if i == 9:
                    # Rotate all meanings to different opaque slots, then unrotate at scoring.
                    shift = rng.randrange(1, 4)
                    match = dict(zip(IDS, IDS[shift:] + IDS[:shift]))
                    query = choice(anchor, [base['criteria'][match[x]] for x in IDS])
                assert {match[k]:v for k,v in query['criteria'].items()} == base['criteria']
                questions = {names[0]: query}
                if i not in (0, 10):
                    questions[names[1]] = extra[i-1 if i <= 5 else 1]
                    if first[index] == (i == 6):
                        questions = dict(reversed(list(questions.items())))
                rows.append(dict(id=oid, family=family, condition=f'C{i}', anchor=names[0],
                                 gold=gold, map=match, record=dict(state=state, questions=questions)))
            assert rows[2]['record'] == rows[7]['record']
            assert list(rows[2]['record']['questions']) != list(rows[6]['record']['questions'])
            datasets[oid] = rows
    assert len(datasets) == len(set(rows[0]['record']['state'] for rows in datasets.values()))
    # Interleave families so a prefix of complete observation blocks covers different tasks.
    order = Random(20261211)
    for i in range(20):
        for family in shuffled(order, sorted(FAMILIES)):
            yield from datasets[f'{family}-{i+1:02}']


def precedence():
    # Texts encode strict total orders. Generate a chain, then independently
    # recover the solution from the printed relations by exhaustive search.
    domains = [
        ('museum openings','Cedar Lime Birch Pine','opened before','opened after'),
        ('festival encores','Chorus Trio Quartet Duet','performed before','performed after'),
        ('sprint finishes','Mia Leo Dan Zoe','finished before','finished after'),
        ('coffee tasting','Malt Cocoa Fig Rose','was tasted before','was tasted after'),
        ('parcel arrivals','Red Blue Amber Pink','arrived before','arrived after'),
        ('interviews','Jay Nia Ira Bo','spoke before','spoke after'),
        ('edited chapters','Origins Water Fire Stone','was edited before','was edited after'),
        ('bird sightings','Wren Finch Swift Owl','was seen before','was seen after'),
        ('cycle checkpoints','Lake Peak Gate Mill','was reached before','was reached after'),
        ('theatre acts','Dancers Singers Actors Acrobats','appeared before','appeared after'),
        ('ceramics firings','Vase Jar Mug Bowl','was fired before','was fired after'),
        ('panels','Art Sport History Music','started before','started after'),
        ('boat departures','Aurora Dawn Echo Star','departed before','departed after'),
        ('seedling emergence','Bean Corn Pea Rice','sprouted before','sprouted after'),
        ('guest check-ins','Ana Lou Mak Tai','checked in before','checked in after'),
        ('mailbag collection','North West South East','was collected before','was collected after'),
        ('comet discoveries','Argo Nova Atlas Dawn','was discovered before','was discovered after'),
        ('gallery tours','Prints Textiles Landscapes Glass','began before','began after'),
        ('record releases','Frost Dawn Tide Mist','was released before','was released after'),
        ('orchestra auditions','Cello Flute Oboe Harp','auditioned before','auditioned after'),
    ]
    for i,(subject, words, fwd, rev) in enumerate(domains):
        rng = Random(9001+i)
        words = words.split()
        chain = shuffled(rng, words)
        k = i % 4
        clauses = []
        for a,b in zip(chain,chain[1:]):
            clauses.append(f'{a} {fwd} {b}' if rng.getrandbits(1) else f'{b} {rev} {a}')
        if i % 2:
            clauses.append(f'{chain[3]} {rev} {chain[0]}')
        rng.shuffle(clauses)
        def agrees(order, relation):
            a, *_, b = relation.split()
            return (order.index(a) < order.index(b)) == (fwd in relation)
        valid = [t for t in permutations(words) if all(agrees(t, c) for c in clauses)]
        assert len(valid) == 1
        state = f'Record of {subject}. All four events happened at different times. ' + '. '.join(clauses) + '.'
        rank = ['first','second','third','last'][k]
        work = 'earliest' if k in (1,3) else 'latest'
        register('precedence',state,
            f'Which entry came {rank} in time?',
            f'In chronological order, identify the {rank} event.',
            words, chain[k], valid[0][k],
            ('Which entry is mentioned first in the written account?', words),
            (f'Which event marks the {work} end of this timeline?', words),
            'the written sequence is chronological')


def orientation():
    # Forward rotations in Z/4 checked by tracking signed unit vectors.
    compass = ['north','east','south','west']
    turns = {'L':-1,'R':1,'U':2,'F':0}
    spins = {'L':lambda x,y:(-y,x),'R':lambda x,y:(y,-x),
             'U':lambda x,y:(-x,-y),'F':lambda x,y:(x,y)}
    # A different account for every route, with straight segments / U-turns.
    walks = [
        ('A skater on the ice',0,'LRL'),('A rover in the dunes',1,'RULR'),
        ('A horn player marching in a parade',2,'LLFR'),('A taxi on the square',1,'FLULU'),
        ('A ranger walking the ridge',3,'URFLR'),('A child on a scooter',0,'RRFU'),
        ('A ferry in the channel',3,'LRULL'),('A robot painting a floor',1,'ULFRU'),
        ('A dancer rehearsing in a studio',0,'LRLR'),('A moving camera on a rail',2,'LURFR'),
        ('An usher crossing the stage',3,'RULFU'),('A dog on a trail',2,'RRFLL'),
        ('A garden mower on a lawn',1,'LFRUL'),('A train on a test track',2,'URLR'),
        ('A hiker in a maze',3,'LLLFR'),('A skier on a plateau',1,'RFUU'),
        ('A cyclist by the canal',0,'FRLRL'),('A puppet in a show',0,'UFFRR'),
        ('A van in a parking lot',2,'FRRU'),('A canoe on a lake',3,'LLURL'),
    ]
    vectors = [(0,1),(1,0),(0,-1),(-1,0)]
    for i,(who,start,events) in enumerate(walks):
        rng=Random(i+51)
        phrases = {'L':['turns left','turns a quarter turn left'],
                   'R':['turns right','turns a quarter turn right'],
                   'U':['turns around','makes a half turn'],
                   'F':['continues straight','goes ahead without turning']}
        state = f'{who} faces {compass[start]}. Left and right turns are 90 degrees. It '
        state += ', then '.join(rng.choice(phrases[c]) for c in events)+'.'
        x,y=vectors[start]
        for c in events:
            x,y=spins[c](x,y)
        expected=compass[(start+sum(turns[c] for c in events))%4]
        register('orientation',state,
                 'Which direction does the traveler face at the end?',
                 'After completing the route, what is the final heading?',
                 compass,expected,compass[vectors.index((x,y))],
                 ('What was the original compass heading at departure?',compass),
                 ('Which way is the traveler facing after the first two actions?',compass),
                 'every left turn was actually a right turn')


def commitment():
    # Hand annotations with an independent event coding (binding, tentative,
    # pending a stated trigger, or explicitly ruling something out).
    labels = ['committed','declined','undecided','conditional']
    cases=[
        ('I was going to pass on the toast. Put me down to give it after all.', 'give the toast',0,'promise'),
        ('Sure is tempting. Unfortunately I cannot run the stall this year.', 'run the stall',1,'refusal'),
        ('I might host next month, though I have yet to make up my mind.', 'host next month',2,'open'),
        ('Count me in for the hike if we take the shaded path. Otherwise I am out.', 'join the hike',3,'trigger'),
        ('I agreed to play drums, but that was before the tour. Please find another drummer.', 'play drums',1,'withdrawal'),
        ('The studio is expensive. Still, my answer is yes. I will rent it.', 'rent the studio',0,'promise'),
        ('If the venue supplies a projector I will show my film. I cannot promise it otherwise.', 'screen the film',3,'trigger'),
        ('Do I fancy directing? Perhaps. Let me sleep on it before I answer.', 'direct',2,'open'),
        ('I will bake those rolls, rain or shine. No need for a backup.', 'bake rolls',0,'promise'),
        ('I can help with setup. However, the cleanup shift gets a firm no from me.', 'take the cleanup shift',1,'refusal'),
        ('The solo is yours if you want it. As for my own duet, I have no decision yet.', 'sing in a duet',2,'open'),
        ('Only if our illustrator approves will I print the posters. That is my one condition.', 'print posters',3,'trigger'),
        ('I would love to coach again. This season, though, I must turn it down.', 'coach this season',1,'refusal'),
        ('I have not said yes to the picnic. I have not ruled it out either.', 'attend the picnic',2,'open'),
        ('Book my spot in the class. I have decided to enroll despite the early start.', 'enroll in the class',0,'promise'),
        ('Provided the gallery opens on Sunday, I will lead a tour. If it stays shut, I will not.', 'lead a tour',3,'trigger'),
        ('I was wavering about narrating, so I tried a rehearsal. Now I am in.', 'narrate',0,'promise'),
        ('Even if everyone else agrees, I am not going to judge the contest.', 'judge the contest',1,'refusal'),
        ('Send a piano and I will play. Without one I will sit out the recital.', 'play at the recital',3,'trigger'),
        ('I keep changing my mind about publishing the essay. I am still on the fence.', 'publish the essay',2,'open'),
    ]
    code={'promise':0,'withdrawal':1,'refusal':1,'open':2,'trigger':3}
    for note,act,k,tag in cases:
        register('commitment',f'Message from a participant: "{note}"',
          f'Classify the final position of the writer on whether to {act}. Use conditional only for an explicit dependency.',
          f'How does the writer ultimately stand on the proposal to {act}? A condition must be explicitly required.',
          labels,labels[k],labels[code[tag]],
          ('Whose position is expressed by the quoted message?', ['participant','organizer','audience','no speaker']),
          ('Which connective occurs first in the message as a whole word, ignoring case?',
           ['if','but','still','none of these']),
          'an earlier promise is still binding')


def revisions():
    # Last valid write to one field. Independent reverse scan of rendered entries.
    edits=[
        ('Menu','dessert','cake sorbet pie melon','d0 h1 d2 p3'),
        ('Invitation','venue','hall garden pier cafe','d2 p1 d3 h0 d0'),
        ('Costume','fabric','linen wool denim silk','h3 d1 d0 p2 h2'),
        ('Album','title','Sky River Grass Sand','d1 d2 h0 p1 d3'),
        ('Logo','shape','moon leaf wave star','p1 d0 h3 d3 p2'),
        ('Fair','prize','book pin mug bag','d0 d2 p3 h1 p2'),
        ('Brochure','cover','portrait map sketch photo','d2 h3 p0 d1 h2'),
        ('Exhibition','theme','nature motion light texture','d3 p2 h1 d0 p1'),
        ('Workshop','activity','weaving writing drawing carving','d3 p1 d1 p0 d2'),
        ('Badge','material','paper wood steel glass','h0 d0 h1 d2 d3'),
        ('Cafe','soup','tomato pea squash bean','d3 h0 d2 d1 p0'),
        ('Stage','backdrop','castle mountain harbor forest','d3 p2 d0 h3 h2'),
        ('Festival','mascot','fox seal mole crow','p0 h1 d2 d1 p3'),
        ('Picnic','drink','tea coffee water juice','h3 d0 p2 h0 d1'),
        ('Chorus','uniform','blue green white gray','d1 p0 d3 h1 p2'),
        ('Tour','transport','bus rail ferry bicycles','d2 d3 p1 d0 h3'),
        ('Magazine','lead','travel art design music','d1 p3 d2 h3 d0'),
        ('Book','binding','spiral cloth leather board','h3 p1 d2 d1 p0'),
        ('Garden','border','rose iris mint sage','d3 p0 d1 d2 h1'),
        ('Concert','opener','quartet band choir soloist','p3 d1 h2 d0 d3'),
    ]
    for domain,attr,words,ops in edits:
        opts=words.split()
        lines=[]
        selected=None
        for op,num in ops.split():
            value=opts[int(num)]
            form={'d':f'approved {attr} = ', 'p':f'proposed {attr} = ', 'h':'reference image = '}[op]
            lines.append(form+value)
            if op=='d':
                selected=value
        text=f'{domain} log, oldest first. Only approved entries change their own field.\n'+'\n'.join(lines)
        last=next(l.split(' = ')[1] for l in reversed(text.splitlines()) if l.startswith('approved '))
        register('revisions', text,
                 f'Which {attr} is in force at the end of the log?',
                 f'What is the current official value of the {attr} field?',
                 opts,selected,last,
                 ('Which value appears in the very first log entry?',opts),
                 ('Which kind of entry occurs last in the log?',
                  ['approved change','proposal','reference image','none of these']),
                 'proposals always override approved entries')


def ballots():
    # Four-candidate instant runoff. Each line is one distinct ranked ballot.
    # No ties for elimination. Resolve by majority of actively assigned votes.
    options=[
        ('street art','mural fountain mosaic arch'),('holiday','desert coast island forest'),
        ('field trip','museum library gallery farm'),('new trail','birch creek ridge lake'),
        ('dinner','ramen curry salad pasta'),('film night','drama comedy fantasy mystery'),
        ('club activity','tennis climbing sailing skating'),('class topic','energy fossils weather plants'),
        ('new mascot','panda eagle turtle horse'),('club color','amber lilac silver peach'),
        ('carnival','slides music dance parade'),('craft class','origami drawing knitting pottery'),
        ('fair prize','ribbon trophy medal banner'),('reading group','poetry essays memoir fiction'),
        ('first recital','harp cello piano flute'),('community project','park garden market stage'),
        ('design','stripe dots grid swirl'),('snack','dates pears berries crackers'),
        ('fundraiser','concert race bazaar auction'),('band name','Echo Lily Fern Dawn'),
    ]
    for i,(subject,names) in enumerate(options):
        rng=Random(2120+i)
        names=names.split()
        # Search until there is exactly one last-place candidate per round
        # and at least one transfer. Randomize ranking structure and vocabulary.
        for _ in range(10000):
            rankings=rng.sample(list(permutations(names)),11)
            remaining=set(names)
            rounds=[]
            while remaining:
                counts={n:0 for n in remaining}
                for ballot in rankings:
                    counts[next(n for n in ballot if n in remaining)]+=1
                if max(counts.values())>=6:
                    winner=max(counts,key=counts.get)
                    break
                loser=min(counts,key=counts.get)
                if list(counts.values()).count(counts[loser])!=1:
                    break
                rounds.append(loser)
                remaining.remove(loser)
            if len(rounds)==2 and max(counts.values())>=6 and all(any(r[0]==n for r in rankings) for n in names):
                break
        else:
            raise ValueError(subject)
        state=(f'Vote for {subject}. Each line ranks the options from best to worst. '
               'A majority wins. Otherwise remove the option with fewest first choices '
               'and recount using the highest remaining choice on each ballot. Repeat.\n'
               +'\n'.join(' > '.join(r) for r in rankings))
        # Independently enumerate valid elimination paths from the visible state.
        ballots=[line.split(' > ') for line in state.splitlines()[1:]]
        def tally(removed,candidate):
            return sum(set(v[:v.index(candidate)])<=set(removed) for v in ballots)
        def valid_drop(prior,drop):
            return all(tally(prior,drop)<tally(prior,j)<6 for j in set(names)-set(prior)-{drop})
        valid=[c for x,y,c in permutations(names,3) if valid_drop([],x) and valid_drop([x],y) and tally([x,y],c)>=6]
        assert len(valid)==1
        register('ballots',state,
          'Which option wins the final vote under the stated rules?',
          'Apply the counting procedure until there is a majority. Which entry prevails?',
          names,winner,valid[0],
          ('Which option is ranked last on the very first ballot?',names),
          ('Which option is eliminated in the very first counting round?',names),
          'only the initial first choices matter')


def audit_tokens(rows, path):
    import sys
    from types import SimpleNamespace
    from tokenizers import Tokenizer
    sys.path.insert(0, str(path.resolve()))
    from joint_schema_model import encode_record
    tok=Tokenizer.from_file(str(path/'tokenizer-compat/tokenizer.json'))
    def tokenize(text,add_special_tokens=False):
        return SimpleNamespace(input_ids=tok.encode(text,add_special_tokens=add_special_tokens).ids)
    by_id = defaultdict(dict)
    by_cond = defaultdict(list)
    for row in rows:
        encoded=encode_record(tokenize,row['record'],max_length=16384)
        assert len(encoded.input_ids)<=512, (row['id'], row['condition'], len(encoded.input_ids))
        by_id[row['id']][row['condition']]=encoded.input_ids
        by_cond[row['condition']].append(len(encoded.input_ids))
    for oid,sequence in by_id.items():
        assert sequence['C2']==sequence['C7']
        assert len(sequence['C2'])==len(sequence['C6'])==len(sequence['C8'])==len(sequence['C9'])
        assert len(set(sequence.values()))==10, oid
    for k,lengths in by_cond.items():
        print(k,min(lengths),sum(lengths)/len(lengths),max(lengths))
    ranges=[max(len(x[f'C{i}']) for i in range(1,6))-min(len(x[f'C{i}']) for i in range(1,6)) for x in by_id.values()]
    print('C1-5 max and mean within-observation token range',max(ranges),sum(ranges)/len(ranges))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--checkpoint',type=Path,help='Check token lengths and controls with the pinned Clef-2 encoder')
    args=parser.parse_args()
    precedence()
    orientation()
    commitment()
    revisions()
    ballots()
    data=list(generate())
    assert len(data)==1100
    assert Counter(r['gold'] for r in data)==dict.fromkeys(IDS,275)
    if args.checkpoint:
        audit_tokens(data,args.checkpoint)
    path=ROOT/'data'/'c.jsonl'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r,separators=(',',':'))+'\n' for r in data))
    print(len(data),hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
