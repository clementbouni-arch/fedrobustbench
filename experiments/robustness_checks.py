# Usage: python robustness_checks.py <project_root>  (10 seeds, plus sign flip applied to the parameter change)
import sys, numpy as np
sys.path.insert(0, sys.argv[1]+'/src'); sys.path.insert(1, sys.argv[1]+'/experiments')
from fedrobustbench.data import load_dataset, partition_dirichlet
from fedrobustbench.server import *
import fedrobustbench.server as srv
from run_experiment import build_scenarios
res={}
for s in range(42,52):
    (a,b),(c,d)=load_dataset(seed=s); cl=partition_dirichlet(a,b,30,0.5,seed=s)
    cfg=TrainConfig(num_rounds=25,clients_per_round_fraction=.5,local_epochs=3,batch_size=8,lr=.3,seed=s)
    for sc in build_scenarios():
        h,_,_=run_federated_training(cl,c,d,10,sc['aggregator'],cfg,sc['attack'])
        res.setdefault(sc['name'],[]).append(h[-1].metrics['accuracy'])
for k,v in res.items(): print(f'{k:30s} {np.mean(v)*100:6.2f} +/- {np.std(v,ddof=1)*100:5.2f}  min {min(v)*100:.1f} max {max(v)*100:.1f}')
# delta-based sign flip, seed 42
orig_train, orig_att = srv.local_train, srv.apply_model_attack
ref={}
def lt(model,*a,**k):
    ref['g']=model.get_params().copy(); return orig_train(model,*a,**k)
def att(name,rng,h,**k): return ref['g']-5.0*(h-ref['g'])
srv.local_train, srv.apply_model_attack = lt, att
(a,b),(c,d)=load_dataset(seed=42); cl=partition_dirichlet(a,b,30,0.5,seed=42)
cfg=TrainConfig(num_rounds=25,clients_per_round_fraction=.5,local_epochs=3,batch_size=8,lr=.3,seed=42)
print('--- delta sign flip, seed 42')
for sc in build_scenarios():
    if sc['name'].startswith('signflip'):
        h,_,_=run_federated_training(cl,c,d,10,sc['aggregator'],cfg,sc['attack']); print(sc['name'],round(h[-1].metrics['accuracy'],4))
