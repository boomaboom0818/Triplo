"""Independent streaming recomputation and fixed promotion gate for v11 research."""
from collections import defaultdict
import hashlib
import json
from math import sqrt,isfinite
from pathlib import Path

WEIGHTS={'fish5':0.,'fish4_reg1':.178,'fish3_reg2':.447,'fish2_reg3':.375}
HISTORICAL={'fish5':.04,'fish4_reg1':.48,'fish3_reg2':.40,'fish2_reg3':.08}


class Moments:
    def __init__(self):self.n=0;self.total=0.;self.square=0.
    def add(self,x):
        assert isfinite(x), 'Non-finite simulated payoff'
        self.n+=1;self.total+=x;self.square+=x*x
    def result(self):
        mean=self.total/self.n;var=max(0.,(self.square-self.total*self.total/self.n)/max(1,self.n-1));se=sqrt(var/self.n)*100
        return {'n':self.n,'bb100':mean*100,'se100':se,'ci95':[mean*100-1.96*se,mean*100+1.96*se]}


def weighted(fields,weights):
    total=sum(weights.values());mean=sum(weights[f]/total*v['bb100'] for f,v in fields.items())
    se=sqrt(sum((weights[f]/total*v['se100'])**2 for f,v in fields.items()))
    return {'bb100':mean,'ci95':[mean-1.96*se,mean+1.96*se],'se100':se,'weights':weights}


def main():
    p=Path('runs/experiment');directory=p/'confirmation-v2';protocol=json.loads((directory/'protocol.json').read_text())
    baseline_sources=protocol['sources'];expected=262144
    grouped=defaultdict(lambda:{'delta':Moments(),'capped':Moments(),'v10':Moments(),'candidate':Moments(),'seeds':set(),'changed':0,'shards':0})
    verified=illegal=0;raw_hashes={}
    for path in sorted(directory.glob('*.json')):
        if path.name in ('summary.json','protocol.json'):continue
        blob=path.read_bytes();r=json.loads(blob)
        if r['sources']!=baseline_sources:
            differences={k for k in r['sources'].keys()|baseline_sources.keys()
                         if r['sources'].get(k)!=baseline_sources.get(k)}
            proof=protocol.get('harness_equivalence') or {}
            key='scripts/v11_benchmark.py'
            assert differences=={key} and proof.get('identical') and proof.get('comparisons',0)>=1024
            assert r['sources'][key]==proof['old_harness_sha256']
            assert baseline_sources[key]==proof['new_harness_sha256']
        assert r['complete']
        assert r['n']==len(r['rows'])
        key=(r['regs'],r['field']);bucket=grouped[key];bucket['shards']+=1
        verified+=r['verified'];illegal+=r['illegal'];raw_hashes[path.name]=hashlib.sha256(blob).hexdigest()
        for row in r['rows']:
            assert row['seed'] not in bucket['seeds'];bucket['seeds'].add(row['seed'])
            bucket['delta'].add(row['size']-row['v10']);bucket['v10'].add(row['v10']);bucket['candidate'].add(row['size'])
            bucket['capped'].add(max(-50,min(50,row['size']))-max(-50,min(50,row['v10'])))
            bucket['changed']+=row['changed']['size'];assert not row['illegal']
    assert len(grouped)==8 and not illegal
    fields={}
    for (regs,field),bucket in grouped.items():
        assert bucket['delta'].n==expected
        fi=list(WEIGHTS).index(field);ri=('v10','styled').index(regs);start=int(protocol['args']['seed'])+ri*100_000_000+fi*10_000_000
        assert bucket['seeds']==set(range(start,start+expected))
        fields.setdefault(regs,{})[field]={k:bucket[k].result() for k in ('delta','capped','v10','candidate')}|{'changed_hands':bucket['changed'],'shards':bucket['shards']}
    weighted_results={}
    for regs,ff in fields.items():
        weighted_results[regs]={'v9_mix':weighted({f:v['delta'] for f,v in ff.items()},WEIGHTS),
                                'historical_mix':weighted({f:v['delta'] for f,v in ff.items()},HISTORICAL),
                                'capped_v9_mix':weighted({f:v['capped'] for f,v in ff.items()},WEIGHTS)}
    gains_pass=all(v['v9_mix']['bb100']>=2 and v['v9_mix']['ci95'][0]>0 for v in weighted_results.values())
    harmful=[f'{regs}/{f}' for regs,ff in fields.items() for f,v in ff.items() if v['delta']['bb100'] < -2 and v['delta']['ci95'][1]<0]
    stress_buckets=defaultdict(lambda:{'moments':Moments(),'seeds':set(),'changed':0})
    stress_hashes={};stress_illegal=0
    for path in sorted((p/'stress-v2').glob('*.json')):
        if not path.stem.rsplit('-',1)[-1].isdigit():continue
        blob=path.read_bytes();r=json.loads(blob)
        assert r['policy_sha256']==baseline_sources['poker/v11_candidates.py']
        key=f'{r["style"]}/{r["depth"]}/{r["field"]}';bucket=stress_buckets[key]
        stress_hashes[path.name]=hashlib.sha256(blob).hexdigest()
        for row in r['rows']:
            assert row['seed'] not in bucket['seeds'];bucket['seeds'].add(row['seed'])
            bucket['moments'].add(row['size']-row['v10']);bucket['changed']+=row['changed']
            stress_illegal+=row['illegal']
    assert len(stress_buckets)==8 and stress_illegal==0
    for key,bucket in stress_buckets.items():
        style,depth,field=key.split('/')
        si=('value','balanced').index(style);di=('standard','deep').index(depth);fi=('fish3_reg2','fish2_reg3').index(field)
        start=12100000000+si*100_000_000+di*10_000_000+fi*1_000_000
        assert bucket['seeds']==set(range(start,start+16384))
    stress={'pairs':sum(b['moments'].n for b in stress_buckets.values()),'illegal':stress_illegal,
            'cases':{k:{'delta':b['moments'].result(),'changed':b['changed']} for k,b in stress_buckets.items()}}
    assert stress['pairs']==131072
    stress_harm=[k for k,v in stress['cases'].items() if v['delta']['bb100'] < -2 and v['delta']['ci95'][1]<0]
    wire=json.loads((p/'wire-replay.json').read_text())
    assert wire['captured_decisions']==wire['disabled_flag_exact_wire_matches']==wire['candidate_legal_wire_actions']
    out={'baseline':'exact v10 with price cap .35','paired_deals':sum(v['delta'].n for v in grouped.values()),
         'verified_shortcut_deals':verified,'illegal':illegal,'fields':fields,'weighted':weighted_results,
         'equivalent_harness_optimization':protocol.get('harness_equivalence'),
         'promotion_gate':{'gain_and_interval_pass':gains_pass,'material_primary_regressions':harmful,
                           'material_stress_regressions':stress_harm,'eligible':gains_pass and not harmful and not stress_harm},
         'stress':stress,'wire':wire,'raw_shard_hashes':raw_hashes,
         'raw_stress_shard_hashes':stress_hashes,
         'production_adapter_sha256':hashlib.sha256(Path('scripts/openpoker_client.py').read_bytes()).hexdigest(),
         'limits':'Simulated paired profit, not measured incremental live profit. Screening results excluded from confirmation.'}
    (p/'independent-verification.json').write_text(json.dumps(out,indent=2))
    print(json.dumps({k:v for k,v in out.items() if k not in ('raw_shard_hashes','raw_stress_shard_hashes','fields','stress','wire')},indent=2))


if __name__=='__main__':main()
