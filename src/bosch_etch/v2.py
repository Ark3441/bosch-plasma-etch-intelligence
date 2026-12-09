"""V2 research workflows. Never interprets statistical alerts as known faults."""
from __future__ import annotations

import hashlib
import itertools
import inspect
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'reports' / 'v2'
TARGETS = ['mean_si_etch_um', 'cv_si_nonuniformity_pct', 'center_minus_edge_si_um',
           'selectivity_ratio_of_means', 'mean_oxide_etch_um',
           'left_minus_right_si_um', 'top_minus_bottom_si_um']
SEED = 42


def save(frame, name):
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / (name + '.csv'), index=False)
    return frame


def load():
    k = pd.read_csv(ROOT / 'data/processed/wafer_kpis.csv').sort_values('wafer_id').reset_index(drop=True)
    assert k.wafer_id.is_unique
    f = pd.read_csv(ROOT / 'data/processed/process_features_phase1.csv.gz')
    cols = [c for c in f if c.endswith('__mean')]
    return k, k[['wafer_id']].merge(f[['wafer_id'] + cols], validate='one_to_one')[cols]


def audit():
    from .process import process_inventory, process_feature_availability
    k, x = load()
    m = pd.read_csv(ROOT / 'data/raw/Si_Oxide_etch_89_points.csv')
    inv = process_inventory()
    save(inv, 'process_inventory')
    save(process_feature_availability(), 'sensor_schema')
    rows = []
    metadata=json.loads((ROOT/'data/raw/zenodo_record_17122442.json').read_text(encoding='utf-8'))
    checksums={item['key']:item['checksum'].replace('md5:','') for item in metadata['files']}
    for path in sorted((ROOT / 'data/raw').glob('*')):
        if path.is_file() and not path.name.startswith('Day_'):
            content=path.read_bytes(); md5=hashlib.md5(content).hexdigest()
            expected=checksums.get(path.name)
            if expected and md5!=expected: raise ValueError(f'Core source checksum mismatch: {path.name}')
            rows.append({'file': path.name, 'bytes': path.stat().st_size,
                         'sha256': hashlib.sha256(content).hexdigest(), 'md5':md5,
                         'matches_zenodo':md5==expected if expected else None})
    save(pd.DataFrame(rows), 'source_hashes')
    save(pd.DataFrame({'column': k.columns, 'dtype': k.dtypes.astype(str).values,
                       'missing': k.isna().sum().values}), 'kpi_schema')
    result = {'wafers': len(k), 'lots': k.lot_number.nunique(), 'measurement_rows': len(m),
              'process_groups': len(inv), 'measurement_orphans': int(m.experiment_key.isna().sum()),
              'missing_process_wafers': sorted(set(k.wafer_id) - set(inv.wafer_id)),
              'specification_limits': 'not supplied', 'fault_labels': 'not supplied',
              'chronology': 'wafer ID date and within-lot wafer number; not verified MES timestamp'}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'audit.json').write_text(json.dumps(result, indent=2, default=int), encoding='utf-8')
    return result


def control_chart(reference, monitoring, lam=.2, allowance=.5, decision=5.):
    """Frozen Phase-I limits; MR does not bridge separate lots (caller separates)."""
    ref = np.asarray(reference, float)
    val = np.asarray(monitoring, float)
    if len(ref) < 5 or not np.isfinite(ref).all() or not np.isfinite(val).all():
        raise ValueError('Need at least five finite reference points and finite monitoring data')
    mean = ref.mean()
    mrbar = np.abs(np.diff(ref)).mean()
    sigma = mrbar / 1.128
    if sigma <= 1e-12:
        raise ValueError('No estimable reference variation')
    z, plus, minus = mean, 0., 0.
    rows = []
    previous = ref[-1]
    for t, value in enumerate(val, 1):
        z = lam * value + (1 - lam) * z
        se = sigma * np.sqrt(lam / (2-lam) * (1-(1-lam)**(2*t)))
        plus = max(0., plus + (value-mean)/sigma - allowance)
        minus = max(0., minus - (value-mean)/sigma - allowance)
        mr = abs(value-previous)
        rows.append(dict(value=value, center=mean, sigma=sigma, lcl=mean-3*sigma,
                         ucl=mean+3*sigma, mr=mr, mr_ucl=3.267*mrbar, ewma=z,
                         ewma_lcl=mean-3*se, ewma_ucl=mean+3*se,
                         cusum_plus=plus, cusum_minus=minus, cusum_limit=decision,
                         i_alert=abs(value-mean)>3*sigma, mr_alert=mr>3.267*mrbar,
                         ewma_alert=abs(z-mean)>3*se, cusum_alert=max(plus,minus)>decision))
        previous = value
    return pd.DataFrame(rows)


def spc():
    k, _ = load()
    rows, status = [], []
    # Conservative grouping: never combine distinct lots/conditioning into one stable population.
    for lot, g in k.groupby('lot_number', sort=True):
        g = g.sort_values('wafer_number')
        nref = 5
        if len(g) <= nref:
            status.append(dict(lot_number=lot, status='insufficient within-lot monitoring points'))
            continue
        for target in TARGETS:
            chart = control_chart(g[target].iloc[:nref], g[target].iloc[nref:])
            chart['wafer_id'] = g.wafer_id.iloc[nref:].values
            chart['lot_number'], chart['target'] = lot, target
            chart['reference_n'] = nref
            chart['reference_ids'] = '|'.join(g.wafer_id.iloc[:nref])
            chart['interpretation'] = 'exploratory: five-point baseline is not certified stable'
            rows.append(chart)
    save(pd.DataFrame(status, columns=['lot_number','status']), 'spc_skipped')
    return save(pd.concat(rows, ignore_index=True), 'spc')


def numeric_fit(train, test):
    """Select available/nonconstant columns using training data only."""
    # Remove floating-point pseudo-variation without consulting held-out values.
    scale_floor = np.maximum(train.abs().max()*1e-8, 1e-8)
    cols = train.columns[train.notna().sum().ge(2) & train.std().gt(scale_floor)].tolist()
    if not cols:
        raise ValueError('No nonconstant training features')
    pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    return pipe.fit_transform(train[cols]), pipe.transform(test[cols]), cols, pipe


def fdc():
    k, x = load()
    phase=pd.read_csv(ROOT/'data/processed/process_phase_profiles.csv.gz')
    phase['feature']=phase.process_sensor+'__'+phase.phase_key
    wide=phase.pivot(index='wafer_id',columns='feature',values=['phase_mean','cycle_to_cycle_std','linear_drift_per_cycle'])
    wide.columns=['__'.join(c) for c in wide.columns]
    x=wide.reindex(k.wafer_id).reset_index(drop=True)
    rows, contributions, injection = [], [], []
    for fold, (tr, te) in enumerate(LeaveOneGroupOut().split(x, groups=k.lot_number)):
        a, b, cols, _ = numeric_fit(x.iloc[tr], x.iloc[te])
        pca = PCA(n_components=.90, svd_solver='full').fit(a)
        forest = IsolationForest(n_estimators=150, random_state=SEED).fit(a)
        def scores(v):
            latent = pca.transform(v)
            residual = v - pca.inverse_transform(latent)
            return np.sum(latent**2 / np.maximum(pca.explained_variance_, 1e-12), axis=1), np.sum(residual**2, axis=1), -forest.score_samples(v), residual**2
        ta, sa, ia, _ = scores(a)
        t, s, iso, c = scores(b)
        limits = np.quantile(ta,.95), np.quantile(sa,.95), np.quantile(ia,.95)
        for j, idx in enumerate(te):
            rows.append(dict(wafer_id=k.wafer_id.iloc[idx], lot_number=k.lot_number.iloc[idx], fold=fold,
                             t2=t[j], spe=s[j], isolation_score=iso[j], t2_limit=limits[0],
                             spe_limit=limits[1], isolation_limit=limits[2], t2_alert=t[j]>limits[0],
                             spe_alert=s[j]>limits[1], isolation_alert=iso[j]>limits[2],
                             training_n=len(tr), training_lots='|'.join(map(str,sorted(k.lot_number.iloc[tr].unique()))),
                             pca_components=pca.n_components_))
            for col, value in zip(cols,c[j]):
                contributions.append(dict(wafer_id=k.wafer_id.iloc[idx], feature=col, spe_contribution=value))
        # Explicit synthetic stress test in standardized sensor space, never fault accuracy.
        shift = b.copy()
        shift[:,0] += 5.
        it, isp, ii, _ = scores(shift)
        injection.append(dict(fold=fold, injected_feature=cols[0], shift_training_sd=5,
                              original_any_rate=np.mean((t>limits[0])|(s>limits[1])|(iso>limits[2])),
                              injected_any_rate=np.mean((it>limits[0])|(isp>limits[1])|(ii>limits[2]))))
    result = save(pd.DataFrame(rows), 'fdc')
    save(pd.DataFrame(contributions), 'fdc_contributions')
    save(pd.DataFrame(injection), 'fdc_synthetic_stress_test')
    flags = result[['t2_alert','spe_alert','isolation_alert']].astype(bool)
    save(pd.DataFrame([dict(a=a,b=b,agreement=float((flags[a]==flags[b]).mean()))
                       for a,b in itertools.combinations(flags,2)]), 'fdc_agreement')
    # Conditioning sensitivity, always excluding the target Lot.
    sensitivity=[]
    condition=k.conditioning_code.str.strip()+'|'+k.conditioning_surface.str.strip()
    for idx in range(len(k)):
        tr=np.flatnonzero((condition==condition.iloc[idx]) & (k.lot_number!=k.lot_number.iloc[idx]))
        record=dict(wafer_id=k.wafer_id.iloc[idx],reference_n=len(tr),reference_lots=k.lot_number.iloc[tr].nunique())
        if len(tr)<5:
            record['status']='insufficient same-conditioning reference outside target lot'
        else:
            a,b,_,_=numeric_fit(x.iloc[tr],x.iloc[[idx]])
            pca=PCA(n_components=.90,svd_solver='full').fit(a)
            s=np.sum((a-pca.inverse_transform(pca.transform(a)))**2,axis=1)
            score=float(np.sum((b-pca.inverse_transform(pca.transform(b)))**2))
            record.update(status='exploratory small reference',spe=score,spe_limit=float(np.quantile(s,.95)),spe_alert=score>np.quantile(s,.95))
        sensitivity.append(record)
    save(pd.DataFrame(sensitivity),'fdc_conditioning_sensitivity')
    return result


def prefix_features(trace, cycles, rf_threshold=100.):
    """Causal origin: first RF >100, then fixed 1s ignition + N*6s window.

    This is a nominal recipe horizon, not retrospective edge-aligned cycle counting.
    Neither thresholds nor origin use full-trace quantiles/end time.
    """
    rf = trace['Stat3_Etch_MV_SourceRFLoadPower'].to_numpy()
    active = np.flatnonzero(rf > rf_threshold)
    if not len(active):
        raise ValueError('No RF ignition detected')
    start = float(trace.time_s.iloc[active[0]]) + 1.
    cutoff = start + 6. * cycles
    if trace.time_s.max() < cutoff - .3:
        raise ValueError(f'Trace does not reach nominal horizon {cycles}')
    window = trace.loc[(trace.time_s >= start) & (trace.time_s < cutoff)]
    if len(window) < 2:
        raise ValueError('Empty prefix')
    result = {}
    for c in window.columns:
        if c == 'time_s':
            continue
        values = window[c].to_numpy(float)
        label = c.replace('Stat3_Etch_MV_', '')
        result[label+'__mean'] = np.mean(values)
        result[label+'__std'] = np.std(values)
        result[label+'__drift'] = np.mean(values[-max(1,len(values)//10):])-np.mean(values[:max(1,len(values)//10)])
    return result, {'origin_s':start,'cutoff_s':cutoff,'last_used_s':float(window.time_s.max()),'samples':len(window)}


def early_features():
    from .process import decode_process_group, process_inventory
    k, _ = load()
    records, qa = [], []
    inventory = process_inventory()
    for entry in inventory.itertuples():
        if entry.wafer_id not in set(k.wafer_id):
            continue
        trace = decode_process_group(entry.group_name)
        for horizon in [10,30,50,100]:
            try:
                values, quality = prefix_features(trace, horizon)
                records.append(dict(wafer_id=entry.wafer_id, horizon=horizon, **values))
                qa.append(dict(wafer_id=entry.wafer_id,horizon=horizon,status='ok',**quality))
            except ValueError as exc:
                qa.append(dict(wafer_id=entry.wafer_id,horizon=horizon,status=str(exc)))
    save(pd.DataFrame(qa), 'early_prefix_qa')
    (OUT/'early_cache_provenance.json').write_text(json.dumps(prefix_provenance(),indent=2),encoding='utf-8')
    return save(pd.DataFrame(records), 'early_features')


def prefix_provenance():
    values={'prefix_implementation':hashlib.sha256(inspect.getsource(prefix_features).encode()).hexdigest()}
    for name in ['Process_data.nc','Dictionary_process.nc']:
        values[name]=hashlib.sha256((ROOT/'data/raw'/name).read_bytes()).hexdigest()
    return values


def benchmark(k, x, targets, label, explain=False):
    predictions, importance, shap_rows = [], [], []
    for fold,(tr,te) in enumerate(LeaveOneGroupOut().split(x,groups=k.lot_number)):
        assert set(k.lot_number.iloc[tr]).isdisjoint(k.lot_number.iloc[te])
        a,b,cols,prep = numeric_fit(x.iloc[tr],x.iloc[te])
        for target in targets:
            y = k[target].to_numpy()
            for model_name in ['Median','Ridge','RandomForest']:
                lower=np.full(len(te),np.nan); upper=lower.copy()
                if model_name == 'Median':
                    pred = np.repeat(np.median(y[tr]),len(te))
                else:
                    # Prespecified settings; no test-set model selection/tuning.
                    model = Ridge(alpha=100.) if model_name=='Ridge' else RandomForestRegressor(n_estimators=100,min_samples_leaf=4,max_features=.7,random_state=SEED,n_jobs=1)
                    model.fit(a,y[tr])
                    pred = model.predict(b)
                    if model_name=='RandomForest':
                        tree_predictions=np.array([tree.predict(b) for tree in model.estimators_])
                        lower,upper=np.quantile(tree_predictions,[.1,.9],axis=0)
                    if explain and model_name=='Ridge' and target==targets[0]:
                        # Exact interventional linear SHAP, background=train only.
                        base = float(model.intercept_ + np.mean(a,axis=0)@model.coef_)
                        phi = (b-np.mean(a,axis=0))*model.coef_
                        np.testing.assert_allclose(base+phi.sum(axis=1),pred,atol=1e-8)
                        rng = np.random.default_rng(SEED+fold)
                        baseline = mean_absolute_error(y[te],pred)
                        for j,c in enumerate(cols):
                            differences=[]
                            for _ in range(5):
                                perm=b.copy(); perm[:,j]=rng.permutation(perm[:,j])
                                differences.append(mean_absolute_error(y[te],model.predict(perm))-baseline)
                            importance.append(dict(fold=fold,feature=c,mae_increase=np.mean(differences)))
                            for i,idx in enumerate(te):
                                shap_rows.append(dict(wafer_id=k.wafer_id.iloc[idx],fold=fold,feature=c,
                                                      shap_value=phi[i,j],base_value=base,prediction=pred[i]))
                for j,(idx,p) in enumerate(zip(te,pred)):
                    predictions.append(dict(wafer_id=k.wafer_id.iloc[idx],lot_number=k.lot_number.iloc[idx],
                                            fold=fold,target=target,model=model_name,feature_set=label,
                                            observed=y[idx],prediction=p,residual=y[idx]-p,
                                            training_lots='|'.join(map(str,sorted(k.lot_number.iloc[tr].unique()))),
                                            max_abs_training_z=float(np.max(np.abs(b[j]))),
                                            tree_spread_p10=lower[j],tree_spread_p90=upper[j]))
    return pd.DataFrame(predictions),pd.DataFrame(importance),pd.DataFrame(shap_rows)


def summarize_predictions(pred):
    return pd.DataFrame([dict(feature_set=key[0],target=key[1],model=key[2],n=len(g),
                              mae=mean_absolute_error(g.observed,g.prediction),r2=r2_score(g.observed,g.prediction),
                              tree_spread_coverage=float(((g.observed>=g.tree_spread_p10)&(g.observed<=g.tree_spread_p90)).mean()) if g.tree_spread_p10.notna().all() else np.nan)
                         for key,g in pred.groupby(['feature_set','target','model'])])


def vm():
    k,_=load()
    path=OUT/'early_features.csv'
    provenance=OUT/'early_cache_provenance.json'
    valid=path.exists() and provenance.exists() and json.loads(provenance.read_text())==prefix_provenance()
    features=pd.read_csv(path) if valid else early_features()
    # Every horizon evaluated on the same eligible wafer intersection.
    common=set.intersection(*(set(g.wafer_id) for _,g in features.groupby('horizon')))
    predictions=[]
    for h,g in features.groupby('horizon'):
        data=k[k.wafer_id.isin(common)].merge(g,on='wafer_id',validate='one_to_one')
        cols=[c for c in g if c not in ['wafer_id','horizon']]
        p,_,_=benchmark(data,data[cols],TARGETS[:2],f'prefix_{h}')
        predictions.append(p)
    pred=save(pd.concat(predictions,ignore_index=True),'vm_oof')
    save(pd.DataFrame({'wafer_id':sorted(set(k.wafer_id)-common)}),'vm_excluded_wafers')
    return save(summarize_predictions(pred),'vm_metrics')


def explainability():
    k,x=load()
    p,importance,phi=benchmark(k,x,TARGETS[:1],'aggregate',explain=True)
    save(p,'explain_oof'); save(importance,'permutation_importance'); save(phi,'linear_shap')
    save(p.groupby(['lot_number','model']).residual.agg(['mean','std','count']).reset_index(),'residual_by_lot')
    return save(summarize_predictions(p),'explain_metrics')


def oes():
    from .oes import oes_manifest, extract_oes_day, OESConfig
    manifest=oes_manifest()
    save(manifest,'oes_manifest')
    frames=[]
    for row in manifest.itertuples():
        if row.local_size_matches:
            path=ROOT/'data/raw'/row.file
            digest=hashlib.md5()
            with path.open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
            if digest.hexdigest()!=row.md5:
                raise ValueError(f'OES checksum mismatch: {row.file}')
            frames.append(extract_oes_day(path, config=OESConfig(spectral_bins=16))[0])
    if frames:
        features=pd.concat(frames,ignore_index=True)
    else:
        features=pd.read_csv(ROOT/'data/processed/oes_features_prototype.csv')
    save(features,'oes_features')
    k,x=load()
    sensors=x.copy(); sensors.insert(0,'wafer_id',k.wafer_id)
    data=k.merge(features,on='wafer_id',validate='one_to_one').merge(sensors,on='wafer_id',validate='one_to_one')
    status={'wafers':len(data),'lots':int(data.lot_number.nunique()),
            'phase_alignment':'not verified; only whole-trace bands are modeled',
            'species_assignment':'not attempted without calibration/reference lines',
            'status':'insufficient lots for comparative VM'}
    if data.lot_number.nunique()>=3:
        o=[c for c in features if c.startswith('oes_band_')]
        s=list(x.columns)
        predictions=[]
        for label,cols in [('sensors',s),('oes',o),('fusion',s+o)]:
            p,_,_=benchmark(data,data[cols],TARGETS[:1],label)
            predictions.append(p)
        pred=save(pd.concat(predictions,ignore_index=True),'oes_oof')
        save(summarize_predictions(pred),'oes_metrics')
        status['status']='matched-cohort leave-one-lot-out comparison executed'
    (OUT/'oes_status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    return status


def spatial():
    m=pd.read_csv(ROOT/'data/raw/Si_Oxide_etch_89_points.csv')
    rows=[]
    for wafer,g in m.groupby('experiment_key'):
        coords=g[['X','Y']].to_numpy(float)/1000
        y=g.si_etch.to_numpy(float); r=np.linalg.norm(coords,axis=1)
        design=np.column_stack([np.ones(len(g)),coords,r,r*r])
        beta=np.linalg.lstsq(design,y,rcond=None)[0]
        residual=y-design@beta
        dist=cdist(coords,coords); np.fill_diagonal(dist,np.inf)
        w=np.zeros_like(dist)
        for i in range(len(g)): w[i,np.argsort(dist[i])[:6]]=1
        w=np.maximum(w,w.T)
        z=y-y.mean()
        def moran(v): return len(v)/w.sum()*(v@w@v)/(v@v) if v@v>0 else np.nan
        observed=moran(z); rng=np.random.default_rng(SEED)
        perm=np.array([moran(rng.permutation(z)) for _ in range(199)])
        rows.append(dict(wafer_id=wafer,n_points=len(g),gradient_x=beta[1],gradient_y=beta[2],
                         radial_linear=beta[3],radial_quadratic=beta[4],
                         local_residual_rms=np.sqrt(np.mean(residual**2)),moran_i=observed,
                         moran_positive_p=(1+np.sum(perm>=observed))/200))
    result=pd.DataFrame(rows)
    result['moran_q']=bh(result.moran_positive_p)
    return save(result,'spatial')


def bh(p):
    p=np.asarray(p,float); order=np.argsort(p); ranked=p[order]
    adjusted=np.minimum.accumulate((ranked*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]
    result=np.empty(len(p)); result[order]=np.minimum(adjusted,1)
    return result


def rca():
    k,x=load()
    # Lot fixed effects absorb conditioning constant within lot, plus within-lot order.
    controls=np.column_stack([np.ones(len(k)),pd.get_dummies(k.lot_number,drop_first=True).to_numpy(float),k.wafer_number])
    residualize=lambda a: a-controls@np.linalg.lstsq(controls,a,rcond=None)[0]
    y=residualize(k.mean_si_etch_um.to_numpy())
    rng=np.random.default_rng(SEED)
    rows=[]
    for c in x:
        if x[c].isna().any() or x[c].nunique()<2: continue
        z=residualize(x[c].to_numpy())
        if np.std(z)<1e-10: continue
        r=float(np.corrcoef(z,y)[0,1]); null=[]
        for _ in range(499):
            perm=y.copy()
            for _,idx in k.groupby('lot_number').groups.items(): perm[idx]=rng.permutation(perm[idx])
            null.append(abs(np.corrcoef(z,perm)[0,1]))
        rows.append(dict(feature=c,partial_r=r,p=(1+np.sum(np.array(null)>=abs(r)))/500,
                         n=len(k),interpretation='observational hypothesis; within-lot exchangeability assumed'))
    result=pd.DataFrame(rows); result['q']=bh(result.p)
    return save(result.sort_values('q'),'rca')


def doe():
    rng=np.random.default_rng(SEED)
    rows=[]
    for block in [1,2]:
        points=list(itertools.product([-1,1],repeat=3))+[(0,0,0)]*3
        for order,idx in enumerate(rng.permutation(len(points)),1):
            a,b,c=points[idx]
            rows.append(dict(block=block,run_order=order,gas_flow_coded=a,rf_power_coded=b,
                             pressure_coded=c,gas_flow_physical=None,rf_power_physical=None,
                             pressure_physical=None,response_si=None,response_uniformity=None,
                             response_selectivity=None,status='PROPOSED_NOT_EXECUTED'))
    return save(pd.DataFrame(rows),'doe_plan')


def sql_pipeline():
    k,_=load(); spatial_table=pd.read_csv(OUT/'spatial.csv'); alerts=pd.read_csv(OUT/'fdc.csv')
    m=pd.read_csv(ROOT/'data/raw/Si_Oxide_etch_89_points.csv')
    path=OUT/'mes.sqlite'
    # Atomic replacement makes reruns idempotent without partially destroying a prior DB.
    temp=OUT/'mes.build.sqlite'
    if temp.exists(): temp.unlink()
    with closing(sqlite3.connect(temp)) as con, con:
        con.execute('PRAGMA foreign_keys=ON')
        con.executescript('''CREATE TABLE lots(lot_number INTEGER PRIMARY KEY, conditioning_code TEXT, conditioning_surface TEXT);
        CREATE TABLE wafers(wafer_id TEXT PRIMARY KEY, lot_number INTEGER NOT NULL REFERENCES lots(lot_number), wafer_number INTEGER NOT NULL);
        CREATE TABLE metrology(wafer_id TEXT REFERENCES wafers(wafer_id), point_number INTEGER, x_um REAL, y_um REAL, si_etch_um REAL, PRIMARY KEY(wafer_id,point_number));
        CREATE TABLE quality(wafer_id TEXT PRIMARY KEY REFERENCES wafers(wafer_id), mean_si_etch_um REAL, cv_si_nonuniformity_pct REAL);
        CREATE TABLE fdc(wafer_id TEXT PRIMARY KEY REFERENCES wafers(wafer_id), t2 REAL, spe REAL, isolation_score REAL);
        CREATE INDEX wafers_lot ON wafers(lot_number);
        CREATE VIEW wafer_diagnostics AS SELECT w.*,q.mean_si_etch_um,q.cv_si_nonuniformity_pct,f.t2,f.spe,f.isolation_score FROM wafers w JOIN quality q USING(wafer_id) JOIN fdc f USING(wafer_id);''')
        con.executemany('INSERT INTO lots VALUES(?,?,?)',k[['lot_number','conditioning_code','conditioning_surface']].drop_duplicates().itertuples(index=False,name=None))
        con.executemany('INSERT INTO wafers VALUES(?,?,?)',k[['wafer_id','lot_number','wafer_number']].itertuples(index=False,name=None))
        m['point_number']=m.groupby('experiment_key').cumcount()+1
        con.executemany('INSERT INTO metrology VALUES(?,?,?,?,?)',m[['experiment_key','point_number','X','Y','si_etch']].itertuples(index=False,name=None))
        con.executemany('INSERT INTO quality VALUES(?,?,?)',k[['wafer_id']+TARGETS[:2]].itertuples(index=False,name=None))
        con.executemany('INSERT INTO fdc VALUES(?,?,?,?)',alerts[['wafer_id','t2','spe','isolation_score']].itertuples(index=False,name=None))
        assert not con.execute('PRAGMA foreign_key_check').fetchall()
        assert con.execute('SELECT COUNT(*) FROM wafer_diagnostics').fetchone()[0]==len(k)
        summary=pd.read_sql_query('SELECT lot_number,COUNT(*) wafers,AVG(mean_si_etch_um) mean_si_etch_um FROM wafer_diagnostics GROUP BY lot_number',con)
    temp.replace(path)
    return save(summary,'sql_lot_summary')


STEPS={14:spc,15:fdc,16:vm,17:explainability,18:oes,19:spatial,20:rca,21:doe,22:sql_pipeline}


def run(step=None):
    audit()
    if step is not None: return STEPS[int(step)]()
    for number,fn in STEPS.items():
        print(f'V2 {number}: {fn.__name__}',flush=True)
        result=fn()
        print(result if isinstance(result,dict) else f'{len(result)} result rows',flush=True)
