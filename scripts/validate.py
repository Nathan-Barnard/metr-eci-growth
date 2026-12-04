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
    row=fits[(fits.vintage==record.get('vintage','november'))&(fits.noise==record['noise'])].iloc[0]
    difference=abs(np.log(row.BF_accel_linear/record['BF_accel_linear']))
    assert difference < 3*np.hypot(row.logBF_signed_error,record['logBF_relative_se'])
checks['sde_evidence_check']='Public ECI and METR AECI Bayes factors agree with independent SciPy quadrature within numerical uncertainty.'


# The chart supplies 16 distinct frontier snapshots on an internal-availability clock.
chart=data['metr']
assert len(chart)==16 and chart.release.is_monotonic_increasing
assert chart.kind.value_counts().to_dict()=={'Anthropic public':9,'Anthropic internal':7}
assert not chart[['release','eci']].isna().any().any()
t=(chart.day.to_numpy()-(pd.Timestamp('2025-10-07')-pd.Timestamp('2025-01-01')).days)/365.25
coef=np.linalg.lstsq(np.column_stack([np.ones(len(t)),t,np.maximum(t,0)]),chart.eci,rcond=None)[0]
np.testing.assert_allclose((coef[1]+coef[2])/coef[1],1.9057990325993477,rtol=1e-10)
checks['metr_chart']='16 extracted frontier markers reproduce the printed 1.90 slope ratio to chart precision.'
precision=json.loads((ROOT/'results/chart-precision.json').read_text())
assert precision['minimum_ESS']['min']>1000
checks['chart_precision']=precision

# Algebra linking Jones idea production, AI assistance and the ECI mapping.
for theta in [.6,1.,1.4]:
    phi=.4; lam=.7; psi=(theta-phi)/lam
    delta=.03; A0=2.; X=3.; kappa=.8; E0=100.
    for E in [99.,100.,101.]:
        A=A0*np.exp(kappa*(E-E0)); R=X*(A/A0)**psi
        e_from_jones=delta*R**lam*A**phi/(kappa*A)
        e_from_mapping=delta*A0**(phi-1)/kappa*X**lam*np.exp(kappa*(theta-1)*(E-E0))
        np.testing.assert_allclose(e_from_jones,e_from_mapping,rtol=1e-12)
checks['jones_mapping']='The ECI expression agrees with the Jones law after substituting the AI research multiplier.'

nb=nbformat.read(ROOT/'metr_eci_growth.ipynb',as_version=4); nbformat.validate(nb)
for cell in nb.cells:
    if cell.cell_type=='code':
        assert cell.execution_count is not None
        assert not any(o.output_type=='error' for o in cell.outputs)
for folder in ['analysis','scripts']:
    for path in (ROOT/folder).glob('*.py'): ast.parse(path.read_text())
prose='\n'.join(c.source for c in nb.cells if c.cell_type=='markdown')
for removed in ['Prepared 4 December', 'Interpretation limits', '30.2%', 'Reading route', 'historical discussion']:
    assert removed not in prose
assert 'Jones model' in prose and 'METR' in prose
checks['notebook']='All code cells executed without errors; notebook schema and Python modules validate.'
checks['figures']=len(list((ROOT/'figures').glob('*.png')))
assert checks['figures']==9
(ROOT/'results/validation.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
