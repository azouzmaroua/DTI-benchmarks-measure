"""Replay exploratory omission and comparison diagnostics from the portable scores.

Requires NumPy, pandas and scikit-learn. Run from any directory. Reads files only;
performs no model fitting, uncertainty calibration, downloading or extraction.
"""
from pathlib import Path
import hashlib, json, statistics
import numpy as np
import pandas as pd
from review_score_diagnostics import auroc as roc_auc_score

EV=Path(__file__).resolve().parents[1]/'evidence'


def groups(drug):
    order=np.argsort(drug,kind='stable')
    ordered=drug[order]
    start=np.r_[0,np.flatnonzero(ordered[1:]!=ordered[:-1])+1]
    stop=np.r_[start[1:],len(drug)]
    return [order[a:b] for a,b in zip(start,stop)]


def wins(positive,sorted_negative):
    left=np.searchsorted(sorted_negative,positive,side='left')
    right=np.searchsorted(sorted_negative,positive,side='right')
    return float(np.sum(left+.5*(right-left)))


def partition(y,s,drug):
    """Count comparisons, including different-drug pairs, without solving for AUROC."""
    total=int(y.sum())*int((1-y).sum())
    assert total>0
    negatives=np.sort(s[y==0])
    W=0
    same=cross=0.
    for g in groups(drug):
        pos=s[g][y[g]==1]
        neg=np.sort(s[g][y[g]==0])
        own=wins(pos,neg)
        same+=own
        cross+=wins(pos,negatives)-own
        W+=len(pos)*len(neg)
    B=total-W
    full=float(roc_auc_score(y,s))
    residual=abs((same+cross)/total-full)
    assert residual<1e-12
    return dict(full=full,within=same/W if W else np.nan,
        between=cross/B if B else np.nan,W=W,B=B,within_weight=W/total,
        within_excess=(same-.5*W)/total,between_excess=(cross-.5*B)/total,
        residual=residual)


def compare(actual,name,keys):
    expected=pd.read_csv(EV/name).sort_values(keys).reset_index(drop=True)
    actual=actual.sort_values(keys).reset_index(drop=True)
    assert len(actual)==len(expected),(name,len(actual),len(expected))
    assert actual[keys].equals(expected[keys]),name
    for col in expected:
        assert col in actual,(name,col)
        a,b=actual[col],expected[col]
        if pd.api.types.is_numeric_dtype(b):
            assert np.allclose(a,b,atol=1e-12,rtol=0,equal_nan=True),(name,col)
        else:
            assert a.fillna('NA').astype(str).equals(b.fillna('NA').astype(str)),(name,col)


def main():
    # Check ranks against explicit enumeration for ties and empty components.
    for yy,ss,dd in [([1,0],[.9,.1],['a','b']),([1,0],[.9,.1],['a','a']),
        ([1,0,1,0],[.9,.8,.2,.1],['a','a','b','b']),
        ([1,0,1,0],[.4,.4,.7,.7],['a','a','b','b'])]:
        y,s,d=np.array(yy),np.array(ss),np.array(dd)
        p=partition(y,s,d)
        same=[];cross=[]
        for i in np.flatnonzero(y==1):
            for j in np.flatnonzero(y==0):
                (same if d[i]==d[j] else cross).append(float(s[i]>s[j])+.5*float(s[i]==s[j]))
        for k,v in [('within',same),('between',cross)]:
            assert np.isnan(p[k]) if not v else abs(p[k]-np.mean(v))<1e-12
    ladder=json.loads((EV/'identity_ladder.json').read_text())
    manifest=json.loads((EV/'score_pack_manifest.json').read_text())
    runs=[];parts=[]
    for filename,meta in manifest['files'].items():
        path=EV/'scores'/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['packed_sha256'],filename
        ds,rest=path.stem.split('_',1)
        pr,seed=rest.rsplit('_s',1)
        seed=int(seed)
        if pr=='cold_pair':continue
        ref=ladder[ds+'/'+pr][str(seed)]['test']
        with np.load(path,allow_pickle=False) as z:
            y,drug=z['label'],z['drug']
            for model in ('lr','gbt','esm_mlp','DrugBAN','MolTrans'):
                if model not in z:continue
                auc=float(roc_auc_score(y,z[model]))
                a,b=auc-ref['L0'],auc-ref['ceiling']
                runs.append(dict(dataset=ds,protocol=pr,model=model,seed=seed,
                    auc=auc,margin_L0=a,margin_selected=b,seed_sign_change=a*b<0))
            if pr!='cold_target' or ds not in ('biosnap','bindingdb'):continue
            eligible=np.concatenate([g for g in groups(drug) if len(np.unique(y[g]))==2])
            for model in ('L2','lr','gbt','esm_mlp','DrugBAN','MolTrans'):
                for pop,ix in [('full',np.arange(len(y))),('eligible',eligible)]:
                    p=partition(y[ix],z[model][ix],drug[ix])
                    parts.append(dict(dataset=ds,seed=seed,model=model,population=pop,**p))
    runs=pd.DataFrame(runs)
    compare(runs,'sign_stability_seed_records.csv',['dataset','protocol','model','seed'])
    cpu=pd.read_csv(EV/'fresh_cpu_descriptive_cells.csv')
    ext=pd.read_csv(EV/'neural_results_updated.csv')
    cells=pd.concat([cpu[['dataset','protocol','model','mean_auroc']],ext[['dataset','protocol','model','mean_auroc']]])
    cells=cells[cells.protocol!='cold_pair']
    rows=[]
    for r in cells.itertuples():
        group=runs[(runs.dataset==r.dataset)&(runs.protocol==r.protocol)&(runs.model==r.model)].sort_values('seed')
        records=ladder[r.dataset+'/'+r.protocol]
        a=statistics.mean(records[str(s)]['test']['L0'] for s in range(5))
        b=statistics.mean(records[str(s)]['test']['ceiling'] for s in range(5))
        row=dict(dataset=r.dataset,protocol=r.protocol,model=r.model,cohort='CPU' if r.model in ('lr','gbt','esm_mlp') else 'external',
            mean_margin_L0=r.mean_auroc-a,mean_margin_selected=r.mean_auroc-b,
            full_mean_sign_change=(r.mean_auroc-a)*(r.mean_auroc-b)<0,
            available_score_seeds=len(group),reference_shift=b-a)
        if len(group)==5:
            assert abs(group.auc.mean()-r.mean_auroc)<1e-12
            row.update(seed_sign_change_count=int(group.seed_sign_change.sum()),
                seed_sign_change_vector=';'.join(str(int(v)) for v in group.seed_sign_change),
                margin_selected_sd=group.margin_selected.std(ddof=1),
                margin_selected_min=group.margin_selected.min(),margin_selected_max=group.margin_selected.max())
            for omit in range(5):
                kept=group[group.seed!=omit]
                row[f'omit_s{omit}_flip']=bool(kept.margin_L0.mean()*kept.margin_selected.mean()<0)
                row[f'omit_s{omit}_selected_margin']=kept.margin_selected.mean()
        rows.append(row)
    cells=pd.DataFrame(rows)
    compare(cells,'sign_stability_cells.csv',['dataset','protocol','model'])
    primary=cells[cells.cohort=='CPU']
    assert len(primary)==36 and primary.available_score_seeds.eq(5).all()
    assert int(primary.full_mean_sign_change.sum())==6
    assert int(cells.full_mean_sign_change.sum())==10
    assert cells.available_score_seeds.eq(5).sum()==55
    counts=[int(primary[f'omit_s{i}_flip'].sum()) for i in range(5)]
    assert counts==[6,6,5,6,6]
    part=pd.DataFrame(parts)
    compare(part,'model_partition_seeds.csv',['dataset','seed','model','population'])
    means=part.groupby(['dataset','model','population'],sort=False).mean(numeric_only=True).reset_index()
    compare(means,'model_partition_means.csv',['dataset','model','population'])
    assert len(part)==120 and len(means)==24
    weights=means[means.model=='L2'][['dataset','population','within_weight']].copy()
    weights['same_drug_comparisons_percent']=100*weights.within_weight
    weights['different_drug_comparisons_percent']=100*(1-weights.within_weight)
    compare(weights,'comparison_weights.csv',['dataset','population'])
    assert np.allclose(part.within_excess+part.between_excess,part.full-.5,atol=1e-12,rtol=0)
    print(json.dumps(dict(status='PASS',packed_hashes=len(manifest['files']),primary_cells=36,
        primary_sign_changes=6,expanded_sign_changes=10,expanded_cells_with_complete_scores=55,
        leave_one_split_out_counts=counts,partition_seed_records=len(part),partition_mean_rows=len(means),
        max_partition_residual=float(part.residual.max()),new_fit=False,new_inference=False),indent=2))

if __name__=='__main__':main()
