"""Small public interface to the recovered analyses and their frozen inputs."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm,chi2
from . import legacy_bayes as bayes
from . import legacy_likelihood as likelihood

ROOT=Path(__file__).resolve().parents[1]
LABELS={'november':'Public ECI: November scores','october':'Public ECI: October scores','all_public':'All public Anthropic releases','metr':'METR report: AECI chart'}


def samples():
    data=pd.read_csv(ROOT/'data/frontier-releases.csv',parse_dates=['public_date'])
    out={}
    for name,panel in [('november','anthropic_metr12_current_2026-11-07'),('october','anthropic_metr12_historical_2026-10-30')]:
        out[name]=data[data.panel.eq(panel)].rename(columns={'model':'Model','public_date':'release','score':'eci'}).sort_values('release').reset_index(drop=True)
    old=pd.read_csv(ROOT/'data/all-public-source.csv',parse_dates=['release'])
    out['all_public']=old[old.public.astype(str).str.lower().eq('true') & old.developer.eq('Anthropic') & (old.release>='2024-10-01')].sort_values(['release','Model']).reset_index(drop=True)
    chart=pd.read_csv(ROOT/'data/metr-chart-points.csv',parse_dates=['date'])
    chart=chart.rename(columns={'date':'release','score':'eci'})
    chart['Model']=['3 Opus','3.5 Sonnet','3.5 Sonnet New','3.7 Sonnet','Opus 4','Sonnet 4.5','Opus 4.5','Opus 4.6','Mythos Preview Early','Mythos Preview','Mythos 5','Model 2 Early','Model 2','Model 3 Early','Model 3','Model 4']
    out['metr']=chart.sort_values('release').reset_index(drop=True)
    return out


def baseline(data):
    m=bayes.Collapsed(data,bayes.PRIORS[0])
    rates,w=bayes.positive_prior_nodes(np.log(2.),20,12.)
    logs=np.array([m.exponential(np.array([0.]),30.,20,12.)[0],
        logsumexp(m.exponential(rates,30.,20,12.),b=w),
        logsumexp(m.exponential(-rates,30.,20,12.),b=w)])
    p=np.exp(logs+np.log([.5,.25,.25])-logsumexp(logs+np.log([.5,.25,.25])))
    bf=np.exp(logs[1]-logs[0])
    null,alt=likelihood.fit_models(likelihood.years(data.release),data.eci.to_numpy())
    D=max(0.,len(data)*np.log(null['rss']/alt['rss']))
    r=np.sign(alt['rho'])*np.sqrt(D)
    row=dict(n=len(data),rho=alt['rho'],BF_accel_linear=bf,P_accel_pair=bf/(1+bf),
        P_linear=p[0],P_accel=p[1],P_decel=p[2],lr=D,p_one_sided=norm.sf(r),p_two_sided=chi2.sf(D,1))
    return row,null,alt


def frontier_weights(panel='anthropic',threshold=(1/3,1/3,1/3),background=(1/3,1/3,1/3),seed=None):
    record=json.loads((ROOT/'data/structural-evidence.json').read_text())[panel]
    evidences=record['logZ_relative'] if seed is None else record['by_seed'][str(seed)]
    keys=list(evidences); regimes='0EF'
    prior=np.array([threshold[regimes.index(k[0])]*background[regimes.index(k[1])] for k in keys])
    logz=np.array(list(evidences.values()))
    p=np.exp(logz+np.log(prior)-logsumexp(logz+np.log(prior)))
    marginal=np.array([sum(x for k,x in zip(keys,p) if k[0]==r) for r in regimes])
    initial=1-threshold[0]; post=1-marginal[0]
    bf=(post/(1-post))/(initial/(1-initial))
    return marginal,float(bf)


def verify_inputs():
    manifest=json.loads((ROOT/'data/MANIFEST.json').read_text())
    for name,expected in manifest.items():
        assert hashlib.sha256((ROOT/'data'/name).read_bytes()).hexdigest()==expected,name
    return len(manifest)


def verify_sde_results():
    record=json.loads((ROOT/'results/sde-fit-manifest.json').read_text())
    for path,sha in record.items():
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f'SDE input or result changed: {path}. Rerun scripts/run_sde.py.')
    return len(record)
