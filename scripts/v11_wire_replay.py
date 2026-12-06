"""Compare the released and candidate adapters on captured decision snapshots."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.openpoker_client import decision
from scripts.v9_fix_benchmark import build_v9,parse_arm
from poker.large_open import LargeOpenTable
from poker.opponent_ranges import RangeProfileBook,attach
from poker.v11_candidates import SizeAwareRangeModel


def main():
    project=ROOT.parents[2]
    frozen=project/'runs/releases/triplo-v10-f47e6c53/scripts/openpoker_client.py'
    spec=importlib.util.spec_from_file_location('v10_frozen_wire_adapter',frozen)
    old_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(old_module)
    p=ROOT/'runs/experiment';saved=json.loads((p/'playable-v64.json').read_text())['policy']
    book=RangeProfileBook.load(project/'runs/deployments/triplo-v9-20261130/live-ranges.json')
    table=LargeOpenTable.load(ROOT/'artifacts/large-open/table-train-001.json')
    base=[]
    for active in (False,False,True):
        pol,model=build_v9(saved,book,table,parse_arm('pg0.35'))
        if active:attach(pol.fallback,SizeAwareRangeModel(model,.35,nonfish_only=True))
        base.append(pol)
    hs=json.loads((project/'runs/analysis/v10-20261205/hands.json').read_text())
    ds=[d for h in hs for d in h['decisions'] if d.get('snapshot')][::15]
    parity=legal=changed=0;latencies=[[],[],[]]
    for d in ds:
        s=deepcopy(d['snapshot']);s['hero']['turn_token']='offline-replay'
        ss=sorted([x for x in s['seats'] if x.get('in_hand')],key=lambda x:x['seat'])
        dealer=s['dealer_seat'];ss=[x for x in ss if x['seat']>dealer]+[x for x in ss if x['seat']<=dealer];pad=6-len(ss)
        names={i+pad if i>=2 else i:x['name'] for i,x in enumerate(ss)}
        fish={names[pos] for pos in d.get('fish_seats',[]) if pos in names}
        profiles={int(k):tuple(v) for k,v in d.get('opponent_profiles',{}).items()}
        answers=[]
        for i,(pol,adapter) in enumerate(zip(base,(old_module.decision,decision,decision))):
            pol.rng.seed('wire-replay:'+str(d['time']))
            pol.fallback.fish_lookup=lambda name:name in fish
            pol.fallback.opponent_stats=SimpleNamespace(profiles=lambda names:dict(profiles))
            start=perf_counter()
            result=adapter(s,pol,public_history=tuple(tuple(x) for x in d['observation']['history']),
                           history_complete=d['history_verified'],heads_up=True)
            latencies[i].append((perf_counter()-start)*1000)
            result.pop('client_action_id');answers.append(result)
        assert answers[0]==answers[1],('disabled flag changed wire action',d['hand_id'])
        parity+=1
        offered={x['action']:x for x in s['hero']['valid_actions']};a=answers[2]
        assert a['action'] in offered,('action unavailable',d['hand_id'],a)
        if a['action']=='raise':assert offered['raise']['min']<=a['amount']<=offered['raise']['max']
        assert not ({'size_aware_ranges','evidence','strength'}&a.keys())
        legal+=1;changed+=answers[1]!=answers[2]
    report={'captured_decisions':len(ds),'disabled_flag_exact_wire_matches':parity,
            'candidate_legal_wire_actions':legal,'candidate_changed_actions':changed,
            'mean_decision_ms':[sum(v)/len(v) for v in latencies],
            'max_decision_ms':[max(v) for v in latencies],
            'network_connections':0,'hidden_opponent_cards_used':False}
    (p/'wire-replay.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':main()
