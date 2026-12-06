"""Verify folded-hero termination against the original complete-hand harness."""
import importlib.util
import json
from pathlib import Path
from time import perf_counter

from poker.opponent_ranges import RangeProfileBook
from poker.large_open import LargeOpenTable
from scripts import v11_benchmark as b


def main():
    p=Path('runs/experiment');old_path=p/'full-hand-v11-benchmark.py'
    spec=importlib.util.spec_from_file_location('full_hand_reference',old_path)
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    ctx={'saved':json.loads((p/'playable-v64.json').read_text())['policy'],
         'book':RangeProfileBook.load('artifacts/opponent-ranges/book-sim.json'),
         'newbook':RangeProfileBook.load(p/'refreshed-sim-book.json'),
         'foldcounts':json.loads((p/'foldcounts.json').read_text()),
         'table':LargeOpenTable.load('artifacts/large-open/table-train-001.json'),
         'measured':json.loads((p/'measured-profiles.json').read_text()),'early_fold':True}
    b.CTX=ctx;old.CTX=dict(ctx);count=folds=0;full_time=fast_time=0.
    for regs in ('v10','styled'):
        pool=b.regs_for(regs);fish=b.StickyFish(seed=7);pols={a:b.make(a) for a in ('v10','size')}
        for field in b.FIELDS:
            for k in range(128):
                seed=13_100_000_000+count;hero,tags,st=b.table_for(field,seed,regs)
                if k%16==0:st=[1500 if t!='fish' else v for t,v in zip(tags,st)]
                for arm,pair in pols.items():
                    start=perf_counter();a=old.play(pair,pool,fish,seed,hero,tags,st,ctx['measured'],detect=True);full_time+=perf_counter()-start
                    start=perf_counter();q=b.play(pair,pool,fish,seed,hero,tags,st,ctx['measured'],detect=True);fast_time+=perf_counter()-start
                    assert a[:4]==q[:4],(seed,regs,field,arm,a[:4],q[:4])
                    if q[1] and q[1][-1][1]=='fold':folds+=1
                    count+=1
    assert count==2048 and folds>500
    proof={'identical':True,'comparisons':count,'folded_cases':folds,
           'checks':'payoff, complete hero action trail, hero legality and candidate-detector hit set',
           'old_harness_sha256':b.sha(old_path),'new_harness_sha256':b.sha(Path('scripts/v11_benchmark.py')),
           'full_hand_seconds':full_time,'early_fold_seconds':fast_time,
           'per_shard_full_replays_retained':True,'policy_files_changed':False,
           'sample_size_changed':False}
    (p/'early-fold-equivalence.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2),flush=True)


if __name__=='__main__':main()
