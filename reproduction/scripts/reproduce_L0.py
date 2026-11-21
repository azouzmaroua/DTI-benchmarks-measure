"""Reproduce L0 and fold identities from the supplied benchmark CSV files.

Requires numpy, pandas and scikit-learn; no torch, RDKit, model weights or GPU.
Run from the repository root, or supply another checkout with --inputs-root.
"""
from pathlib import Path
import argparse,contextlib,hashlib,io,json,runpy,sys
import numpy as np
from sklearn.metrics import roc_auc_score
P=Path(__file__).resolve().parents[1]
SRC=P/'refit_workspace'
sys.path[:0]=[str(SRC/'analysis_v37/scripts'),str(SRC)]
import torchfree
from pharmunit.config import Config
from pharmunit.data import prepare_splits
lookup=runpy.run_path(str(SRC/'scripts/entity_purity.py'),run_name='lookup_functions')
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--inputs-root',type=Path,default=P.parent)
args=parser.parse_args();inputs=args.inputs_root.resolve()
ladder=json.loads((P/'evidence/identity_ladder.json').read_text());checked=0
for ds in ('human','celegans','biosnap','bindingdb'):
    files=inputs/'datasets'/ds/'random'
    for pr in ('random','cold_drug','cold_target','cold_pair'):
        for seed in range(5):
            cfg=Config(dataset=ds,protocol='random',split_mode=pr,seed=seed,
                train_file=str(files/'train.csv'),val_file=str(files/'val.csv'),
                test_file=str(files/'test.csv'),scorer_protein='esm',p2rank_dir='')
            with contextlib.redirect_stdout(io.StringIO()):frames=prepare_splits(cfg,seed=seed)[:3]
            expected=ladder[ds+'/'+pr][str(seed)]
            hashes=[]
            for frame in frames:
                keys=sorted((frame.drug+'\t'+frame.target+'\t'+frame.label.astype(str)).tolist())
                hashes.append(hashlib.sha256('\n'.join(keys).encode()).hexdigest())
            assert hashes==expected['fold_sha256'] and [len(f) for f in frames]==expected['n']
            tr,va,te=frames;prior=float(tr.label.mean())
            sv=lookup['_scores'](tr,va,prior);st=lookup['_scores'](tr,te,prior)
            best,pred=None,None
            for family in ('drug','target','product'):
                a=lookup['_auroc'](va.label.to_numpy(),sv[family])
                if a is None:continue
                value=max(a,1-a)
                if best is None or value>best:best=value;pred=(1 if a>=.5 else -1)*st[family]
            auc=.5 if pred is None else float(roc_auc_score(te.label,pred))
            assert abs(auc-expected['test']['L0'])<1e-12
            assert best is not None and abs(best-expected['val']['L0'])<1e-12
            checked+=1
print(f'PASS: {checked} split identities and all retained L0 validation/test AUROCs; no model fitting or inference.')
