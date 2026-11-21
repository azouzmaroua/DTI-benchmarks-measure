"""Recompute the complete fresh CPU and conditional tables from packed scores.

Run from any directory: python recompute_from_score_pack.py
Requires numpy, pandas and scikit-learn. No network or source archives required.
"""
from pathlib import Path
import hashlib,json
import numpy as np,pandas as pd
from review_score_diagnostics import auroc as roc_auc_score
ROOT=Path(__file__).resolve().parents[1];EV=ROOT/'evidence'
manifest=json.loads((EV/'score_pack_manifest.json').read_text());ladder=json.loads((EV/'identity_ladder.json').read_text());rows=[];pooled=[]
for filename,info in manifest['files'].items():
 path=EV/'scores'/filename;assert hashlib.sha256(path.read_bytes()).hexdigest()==info['packed_sha256']
 stem=path.stem;ds,rest=stem.split('_',1);pr,seed=rest.rsplit('_s',1);seed=int(seed)
 with np.load(path,allow_pickle=False) as z:
  y=z['label'];order=np.argsort(z['drug'],kind='stable');d=z['drug'][order];starts=np.r_[0,np.flatnonzero(d[1:]!=d[:-1])+1];stops=np.r_[starts[1:],len(y)]
  groups=[order[a:b] for a,b in zip(starts,stops) if np.unique(y[order[a:b]]).size==2];eligible=np.concatenate(groups) if groups else np.array([],int)
  for model in ('lr','gbt','esm_mlp'):
   pooled.append({'dataset':ds,'protocol':pr,'seed':seed,'model':model,'auroc':roc_auc_score(y,z[model]),'margin':roc_auc_score(y,z[model])-ladder[ds+'/'+pr][str(seed)]['test']['ceiling']})
  if pr!='cold_target':continue
  for model in ('L2','lr','gbt','esm_mlp','DrugBAN','MolTrans'):
   s=z[model];aucs=[.5 if np.unique(s[g]).size==1 else roc_auc_score(y[g],s[g]) for g in groups];weights=[int(y[g].sum())*(len(g)-int(y[g].sum())) for g in groups]
   rows.append({'dataset':ds,'seed':seed,'model':model,'pooled_auroc':roc_auc_score(y,s),'eligible_pooled_auroc':roc_auc_score(y[eligible],s[eligible]) if groups else np.nan,'within_drug_macro_auroc':np.mean(aucs) if groups else np.nan,'within_drug_pair_weighted_auroc':np.average(aucs,weights=weights) if groups else np.nan})
expected=pd.read_csv(EV/'conditional_seed_results.csv');actual=pd.DataFrame(rows)
both=actual.merge(expected,on=['dataset','seed','model'],suffixes=('_actual','_expected'),validate='one_to_one');assert len(both)==120
for col in ('pooled_auroc','eligible_pooled_auroc','within_drug_macro_auroc','within_drug_pair_weighted_auroc'):
 assert np.allclose(both[col+'_actual'],both[col+'_expected'],rtol=0,atol=1e-12,equal_nan=True),col
expected=pd.read_csv(EV/'fresh_cpu_descriptive_cells.csv');actual=pd.DataFrame(pooled).groupby(['dataset','protocol','model']).agg(auroc=('auroc','mean'),margin=('margin','mean')).reset_index()
both=actual.merge(expected,on=['dataset','protocol','model'],validate='one_to_one');assert len(both)==48
assert np.allclose(both.auroc,both.mean_auroc,rtol=0,atol=1e-12)
assert np.allclose(both.margin,both.mean_margin,rtol=0,atol=1e-12)
print('PASS: all 80 packed-score hashes; all 120 conditional seed records; all 48 fresh CPU pooled AUROC/margin means. No inference or model fitting performed.')
