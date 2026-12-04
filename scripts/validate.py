"""Focused numerical and artifact checks for the public notebook."""
from pathlib import Path
import sys,json,hashlib,ast
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import multivariate_normal
import nbformat
from analysis.core import ROOT,samples,baseline,frontier_weights,verify_inputs
from analysis import sde

checks={}
checks['hashed_inputs']=verify_inputs()
data=samples()
expected_b=pd.read_csv(ROOT/'data/reference-bayesian-comparisons.csv')
expected_f=pd.read_csv(ROOT/'data/reference-frequentist-comparisons.csv')
for name,needle in [('november','Nov 7 Bayesian-score'),('october','Oct 30 historical-score'),('all_public','Anthropic all public')]:
    d=data[name]
    assert not d[['release','eci']].isna().any().any()
    assert np.isfinite(d.eci).all()
    current,n,a=baseline(d)
    eb=expected_b[expected_b['sample'].str.contains(needle,regex=False)&expected_b.family.eq('E')].iloc[0]
    ef=expected_f[expected_f['sample'].str.contains(needle,regex=False)].iloc[0]
    np.testing.assert_allclose(current['BF_accel_linear'],eb.BF_accel_linear,rtol=1e-7)
    np.testing.assert_allclose(current['p_one_sided'],ef.p_one_sided_signed,atol=1e-8)
checks['historical_tables']='Three Anthropic samples reproduce.'
p,bf=frontier_weights()
np.testing.assert_allclose([1-p[0],bf],[.5044746979217004,.5090302048282833],atol=1e-8)
checks['structural_reweighting']='Saved marginal likelihoods reproduce the recovered table.'

# Independent continuous-time integration, including the interval across the break.
t=sde.years(data['november'].release)
for rho in [-.7,0.,.8]:
    pre,post,w=sde.clock_parts(t,rho,'clock')
    for i in range(len(t)-1):
        numerical=quad(lambda z:1 if z<0 else np.exp(rho*z),t[i],t[i+1],points=[0] if t[i]<0<t[i+1] else None)[0]
        np.testing.assert_allclose(w[i],numerical,rtol=1e-10,atol=1e-12)
np.testing.assert_allclose(sde.clock_parts(t,0,'clock')[2],np.diff(t),atol=1e-12)

# Exact increment likelihood equals the joint conditional level likelihood.
theta=np.array([15.,25.,4.,.35]); pre,post,w=sde.clock_parts(t,theta[3],'clock')
mu=theta[0]*pre+theta[1]*post; clock=np.cumsum(w)
y=data['november'].eci.to_numpy()
cov=theta[2]**2*np.minimum.outer(clock,clock)
levels=multivariate_normal.logpdf(y[1:]-y[0],mean=np.cumsum(mu),cov=cov)
increments=sde.log_likelihood(theta,t,np.diff(y),'clock',True)
np.testing.assert_allclose(levels,increments,atol=1e-10)

# Simulated persistent shocks have the correct accumulated covariance.
rng=np.random.default_rng(20261204)
shocks=rng.normal(size=(40000,len(w)))*theta[2]*np.sqrt(w)
empirical=np.cov(np.cumsum(shocks,axis=1),rowvar=False)
np.testing.assert_allclose(empirical,cov,rtol=.04,atol=.12)
checks['sde_transition_checks']='Integrated clock, zero-rate limit, joint-level equivalence and simulated covariance pass.'

# Independent, standard-library evidence calculation agrees within Monte Carlo error.
fits=pd.read_csv(ROOT/'results/sde-comparisons.csv')
for record in json.loads((ROOT/'results/sde-quadrature-check.json').read_text()):
    row=fits[(fits.vintage=='november')&(fits.noise==record['noise'])].iloc[0]
    difference=abs(np.log(row.BF_accel_linear/record['BF_accel_linear']))
    assert difference < 3*np.hypot(row.logBF_signed_error,record['logBF_relative_se'])
checks['sde_evidence_check']='Both November Bayes factors agree with independent SciPy quadrature within numerical uncertainty.'

nb=nbformat.read(ROOT/'metr_eci_growth.ipynb',as_version=4); nbformat.validate(nb)
for cell in nb.cells:
    if cell.cell_type=='code':
        assert cell.execution_count is not None
        assert not any(o.output_type=='error' for o in cell.outputs)
for path in (ROOT/'analysis').glob('*.py'): ast.parse(path.read_text())
checks['notebook']='All code cells executed without errors; notebook schema and Python modules validate.'
checks['figures']=len(list((ROOT/'figures').glob('*.png')))
assert checks['figures']==8
(ROOT/'results/validation.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
