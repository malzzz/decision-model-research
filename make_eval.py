"""Fixed synthetic paired evaluation for the Clef schema head.

Only pass row["record"] to encode_record. For each question compare the argmax
option ID to gold. For score, use the modal level, not a rounded expectation.
"""
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


groups = defaultdict(list)


def add(group, state, decision, options, proposition, scale, levels, answer, check):
    # Require two derivations to agree before writing the fixtures.
    assert answer == check, (group, state, answer, check)
    choice, binary, ordinal = answer
    assert len(options) == 4 and choice in options
    assert type(binary) is bool and len(levels) == 3 and ordinal in range(3)
    questions = {
        "choice": {"type": "choice", "instructions": decision, "criteria": options},
        "noul": {"type": "noul", "instructions": proposition},
        "score": {"type": "score", "instructions": scale, "criteria": levels},
    }
    groups[group].append(dict(
        id=f"{group}-{len(groups[group])+1:02d}",
        category=group,
        record={"state": state, "questions": questions},
        gold=dict(choice=choice, noul=str(binary).lower(), score=str(ordinal)),
    ))


# Each hand key is checked against a direct policy implementation.
for day, flags, key in [
    (14, "opened faulty gift custom", ("exchange", True, 0)),
    (15, "gift member anonymous", ("credit", False, 1)),
    (30, "", ("refund", False, 1)),
    (91, "faulty gift member anonymous", ("decline", False, 2)),
    (90, "faulty opened member", ("exchange", True, 2)),
    (7, "custom member", ("decline", True, 0)),
    (12, "member", ("refund", True, 0)),
    (27, "gift", ("credit", False, 1)),
]:
    tags = set(flags.split())
    if "faulty" in tags and day <= 90:
        act = "exchange"
    elif day > 30 or tags & {"custom", "opened"}:
        act = "decline"
    elif "gift" in tags:
        act = "credit"
    else:
        act = "refund"
    survey = "anonymous" not in tags and ("member" in tags or ("faulty" in tags and day <= 14))
    add("returns", {"days":day, "flags":flags.split()},
        "Unlisted flags are false. Faulty at 90 days or less always wins. Else decline if custom, opened or over 30 days. Else check gift.",
        {"exchange":"Faulty exception","decline":"Ineligible","credit":"Eligible gift","refund":"Eligible regular item"},
        "Send survey? Exclude anonymous. Otherwise send if member or if faulty within 14 days inclusive. Unlisted flags are false.",
        "Days since sale", ["0 to 14", "15 to 30", "Over 30"], key, (act, survey, int(day>14)+int(day>30)))


# Contrast current intent with resolved issues, conditional requests and prior calls.
# The independent annotations use a paraphrased action, contact intent and due day.
for note, action, contact, due, key in [
    ("Yesterday I called about my bill. Sorted. My parcel is still missing. Can you ring me before close today?",
     "track","request",0,("delivery",True,2)),
    ("I can phone you if necessary. I got the replacement, but my receipt still lists two charges. Please reply by Friday.",
     "correct receipt","offer",4,("billing",False,1)),
    ("No call needed. My new address is right on this shipment. Please save it as my default for future orders. No rush.",
     "change default","decline",None,("profile",False,0)),
    ("The courier was late, but that's behind us. The lid won't close. Could someone call me back by Wednesday?",
     "fix lid","request",2,("product",True,1)),
    ("You fixed the spelling on the box. My name on my account still has an extra L. Email me a confirmation today, please.",
     "update account","email",0,("profile",False,2)),
    ("The lamp works again. I still need that duplicate payment reversed. A callback would be great. Next month is fine.",
     "reverse payment","request",30,("billing",True,0)),
    ("I rang the depot. This isn't about my last refund. When will the new parcel get here? Write back by tomorrow, please.",
     "track","past",1,("delivery",False,1)),
    ("Perfect, a zipper that doesn't zip! Your delivery people did fine. Please have someone phone me immediately about a repair.",
     "repair","request",0,("product",True,2)),
]:
    route = {"track":"delivery","correct receipt":"billing","change default":"profile","fix lid":"product",
             "update account":"profile","reverse payment":"billing","repair":"product"}[action]
    deadline = 0 if due is None or due >= 7 else 1 if due else 2
    add("support", note, "Route the current unresolved request.",
        {"profile":"Account details","product":"Product faults","billing":"Charges or receipts","delivery":"Shipment progress"},
        "Does the sender request a phone call from us?",
        "Today is Monday. When must we respond?", ["Later or no deadline","Tuesday through Sunday this week","Today or immediately"],
        key, (route, contact=="request", deadline))


# Exhaustively enumerate valid splits, independently checking the hand keys.
for qty, e, er, w, wr, key in [
    (8,10,2,8,0,("east",True,0)), (11,15,5,13,2,("west",True,2)),
    (12,10,2,5,1,("split",False,1)), (14,8,1,7,1,("defer",False,0)),
    (9,14,5,5,1,("east",False,2)), (10,9,0,13,3,("west",True,1)),
    (15,13,6,13,4,("split",False,2)), (10,4,3,9,1,("defer",True,1)),
]:
    east_qty = [i for i in range(qty+1) if i+er<=e and qty-i+wr<=w]
    action = "east" if qty in east_qty else "west" if 0 in east_qty else "split" if east_qty else "defer"
    add("inventory", {"order":qty, "east":{"stock":e,"reserved":er}, "west":{"stock":w,"reserved":wr}},
        "Stock includes reserves. Use only unreserved stock. Choose first feasible plan in order east, west, split, defer.",
        {"east":"East alone","west":"West alone","split":"Combine both","defer":"Wait"},
        "Could West alone fill this order if West received two extra units? Exclude reserves.",
        "Total units reserved across both sites", ["Up to 2", "3 through 5", "At least 6"],
        key, (action, qty+wr<=w+2, (er+wr)//3 if er+wr<6 else 2))


def occupied(slot):
    start, end = (int(t[:2])*60+int(t[3:]) for t in slot.split("-"))
    assert end > start
    return set(range(start,end))


for wanted, blue, gold, key in [
    ("09:00-09:30","08:30-09:00","09:30-10:00",("both",True,1)),
    ("10:15-10:30","10:00-10:16","10:20-11:00",("neither",True,0)),
    ("12:45-13:45","12:30-12:45","12:00-14:00",("blue",True,2)),
    ("10:50-11:10","11:00-11:40","11:10-11:30",("gold",False,0)),
    ("14:30-15:25","14:30-15:40","14:20-15:55",("neither",False,1)),
    ("13:30-14:30","14:31-15:01","13:05-14:40",("blue",False,2)),
    ("16:55-17:10","17:10-17:50","17:10-18:30",("both",False,0)),
    ("08:50-09:45","08:40-09:55","08:10-08:50",("gold",True,1)),
]:
    req = occupied(wanted)
    rooms = [occupied(t) for t in (blue,gold)]
    action = ["neither","blue","gold","both"][sum(1<<i for i,b in enumerate(rooms) if req.isdisjoint(b))]
    shifted = {t+15 for t in req}
    add("scheduling", {"request":wanted, "bookings":{"blue":blue,"gold":gold}},
        "Which rooms are free for the full request? Back-to-back bookings are allowed.",
        {"blue":"Only Blue","gold":"Only Gold","both":"Both","neither":"Neither"},
        "If the entire request moves 15 minutes later, is at least one room free throughout? Touching endpoints are fine.",
        "Request duration in minutes", ["Under 30","30 to 59","60 or more"],
        key, (action, any(shifted.isdisjoint(b) for b in rooms), min(2,len(req)//30)))


# Check logical conclusions by enumerating every consistent interpretation of
# three predicates on two individuals. A negative index denotes negation.
for roles, names, implications, known, claims, key in [
    ("exhibitor/pass holder/volunteer","Tia Moss",[(1,2),(3,-2)],(1,3),(2,-4,-3,5),("both",True,0)),
    ("poet/writer/reader","Ian Bea",[(1,2),(2,3)],(3,-3),(2,4,5,1),("neither",False,1)),
    ("drummer/singer/performer","Lux Pip",[(1,2),(2,3)],(1,2),(3,4,6,2),("first",True,2)),
    ("swimmer/hiker/cyclist","Emi Luz",[(1,-2),(3,2)],(2,1),(3,-6,5,1),("second",False,0)),
    ("master/member/mentor","Gia Rue",[(1,2),(2,3)],(-3,1),(-1,6,5,2),("both",True,0)),
    ("editor/author/poet","Kai Bo",[(1,2),(3,2)],(1,3),(3,4,-3,5),("neither",False,2)),
    ("owl/bird/beetle","Mo Ax",[(1,2),(2,-3)],(2,3),(1,-4,-3,-5),("second",True,2)),
    ("visitor/guest/guide","Pat Alf",[(1,2),(2,-3)],(-3,1),(-6,2,-2,1),("first",False,1)),
]:
    roles = roles.split("/")
    names = names.split()

    def phrase(role):
        noun = roles[abs(role)-1]
        return ("not " if role<0 else "") + ("an " if noun[0] in "aeiou" else "a ") + noun

    def sentence(lit):
        index, role = divmod(abs(lit)-1, 3)
        return f"{names[index]} is {phrase((role+1) * (1 if lit>0 else -1))}"

    def fact(lit, world):
        return world[abs(lit)-1] == (lit>0)

    def possible(prior):
        return [w for w in itertools.product([False,True],repeat=3)
                if fact(prior,w) and all(not fact(a,w) or fact(b,w) for a,b in implications)]

    worlds = [a+b for a,b in itertools.product(*(possible(p) for p in known))]
    assert worlds
    a,b,n,s = [[fact(x,w) for w in worlds] for x in claims]
    action = ["neither","first","second","both"][int(all(a))+2*int(all(b))]
    rules = [f"Every {roles[i-1]} is {phrase(j)}." if j>0 else f"No {roles[i-1]} is {phrase(-j)}."
             for i,j in implications]
    facts = [f"{name} is {phrase(role)}." for name,role in zip(names,known)]
    add("entailment", " ".join(rules+facts),
        f"Which claims must follow? A: {sentence(claims[0])}. B: {sentence(claims[1])}.",
        {"first":"Only A","second":"Only B","both":"Both","neither":"Neither"},
        f"Must this follow from the facts? {sentence(claims[2])}.",
        f"Evaluate from the facts alone. {sentence(claims[3])}.",
        ["Contradicted","Undetermined","Entailed"], key, (action, all(n), int(any(s))+int(all(s))))


# Interleave categories. The first five records cover all five tasks.
rng = random.Random(70527)
assert len(groups)==5
# Balance the first and last 20 so short tests still have all task families.
def counts(rows):
    return (Counter(sorted(r['record']['questions']['choice']['criteria']).index(r['gold']['choice']) for r in rows),
            Counter(r['gold']['noul'] for r in rows), Counter(r['gold']['score'] for r in rows))


for _ in range(100000):
    for group in groups.values():
        rng.shuffle(group)
    prefix = [r for group in groups.values() for r in group[:4]]
    choice, boolean, score = counts(prefix)
    initial = counts([group[0] for group in groups.values()])
    if (max(choice.values())==5 and boolean['true']==10 and max(score.values())==7
            and len(initial[0])==4 and initial[1]['true'] in (2,3) and len(initial[2])==3):
        break
else:
    raise RuntimeError('Could not find a balanced order')
rows=[]
for i in range(8):
    block=[group[i] for group in groups.values()]
    rng.shuffle(block)
    rows.extend(block)
assert len({r['id'] for r in rows})==40
positions, yes_no, levels = counts(rows)
assert positions=={0:10,1:10,2:10,3:10} and yes_no=={"true":20,"false":20}
assert levels=={"0":13,"1":14,"2":13}
print("Choice positions", positions, "Noul", yes_no, "Score", levels)
out = Path(__file__).with_name("eval.jsonl")
out.write_text("".join(json.dumps(r, separators=(",",":"))+"\n" for r in rows))
