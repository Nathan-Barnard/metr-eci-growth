"""Exact Gaussian transition inference for a time-changed diffusion.

Erdil, Besiroglu & Ho (2024), sections 4.3.1 and 4.4 motivate the
transition-likelihood construction. The ECI drift/clock below are a new,
reduced-form adaptation, not a fitted Jones production function.
SciPy supplies densities, optimization and quadrature; dynesty supplies
nested sampling. There is no discretized SDE solver or custom sampler.
"""
from pathlib import Path
import hashlib, json
import numpy as np
from scipy.special import ndtri, logsumexp
from scipy.stats import norm, chi2
from scipy.optimize import nnls, minimize_scalar, brentq
import dynesty

BREAK = np.datetime64('2025-10-07')
YEAR = 365.2425
RHO_SCALE = np.log(2.)


def years(dates):
    return (np.asarray(dates, dtype='datetime64[D]')-BREAK).astype(float)/YEAR


def phi(h, rho):
    h=np.asarray(h, dtype=float)
    if abs(rho)<1e-7:
        return h + rho*h*h/2 + rho*rho*h**3/6
    return np.expm1(rho*h)/rho


def clock_parts(t, rho, noise='clock'):
    """Interval exposures; handles intervals crossing the fixed break exactly."""
    pre=np.diff(np.minimum(t,0.))
    post=np.diff(phi(np.maximum(t,0.),rho))
    variance=pre+post if noise=='clock' else np.diff(t)
    if noise not in ('clock','constant'):
        raise ValueError('noise must be clock or constant')
    return pre,post,variance


def log_likelihood(theta,t,dy,noise='clock',curved=True):
    b,v,sigma=theta[:3]
    rho=theta[3] if curved else 0.
    pre,post,w=clock_parts(t,rho,noise)
    return float(np.sum(norm.logpdf(dy,loc=b*pre+v*post,scale=sigma*np.sqrt(w))))


def prior_transform(u,curved=True,rho_scale=RHO_SCALE):
    u=np.clip(np.asarray(u),1e-12,1-1e-12)
    vals=[30*ndtri((1+u[0])/2),30*ndtri((1+u[1])/2),10*ndtri((1+u[2])/2)]
    if curved: vals.append(rho_scale*ndtri(u[3]))
    return np.array(vals)


def fingerprint(data,noise,curved,seed,nlive):
    return dict(data_sha256=hashlib.sha256(data[['release','eci']].to_csv(index=False).encode()).hexdigest(),
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        noise=noise,curved=curved,seed=seed,nlive=nlive,dlogz=.025,
        rho_scale=RHO_SCALE,pace_scale=30.,diffusion_scale=10.,dynesty=dynesty.__version__)


def fit_bayes(data,noise,curved,seed,nlive=800,directory=Path('results/sde'),force=False):
    directory=Path(directory); directory.mkdir(parents=True,exist_ok=True)
    meta=fingerprint(data,noise,curved,seed,nlive)
    key=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()[:18]
    target=directory/(key+'.npz')
    if target.exists() and not force:
        z=np.load(target,allow_pickle=False)
        return {k:z[k] for k in ('samples','weights','logz','logzerr','ncall','ess')} | {'meta':meta,'file':str(target)}
    t=years(data.release); dy=np.diff(data.eci.to_numpy())
    sampler=dynesty.NestedSampler(lambda x:log_likelihood(x,t,dy,noise,curved),
        lambda u:prior_transform(u,curved),4 if curved else 3,
        nlive=nlive,bound='multi',sample='rwalk',rstate=np.random.default_rng(seed))
    sampler.run_nested(dlogz=.025,print_progress=False)
    r=sampler.results
    weights=np.exp(r.logwt-logsumexp(r.logwt))
    output=dict(samples=r.samples,weights=weights,logz=np.asarray(r.logz[-1]),
        logzerr=np.asarray(r.logzerr[-1]),ncall=np.asarray(np.sum(r.ncall)),
        ess=np.asarray(1/np.sum(weights**2)))
    np.savez_compressed(target,**output)
    (directory/(key+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
    return output | {'meta':meta,'file':str(target)}


def combine_runs(runs):
    """Average independent evidence estimates and corresponding weighted posteriors."""
    logzs=np.array([float(r['logz']) for r in runs])
    fractions=np.exp(logzs-logsumexp(logzs))
    samples=np.concatenate([r['samples'] for r in runs])
    weights=np.concatenate([f*r['weights'] for f,r in zip(fractions,runs)])
    return dict(logz=float(logsumexp(logzs)-np.log(len(runs))),
        logzerr=float(np.sqrt(sum((f*float(r['logzerr']))**2 for f,r in zip(fractions,runs)))),
        samples=samples,weights=weights,ess=float(1/np.sum(weights**2)),
        individual_logz=logzs.tolist())


def compare(null,curved):
    p=float(np.sum(curved['weights'][curved['samples'][:,3]>0]))
    logs=np.array([null['logz'],curved['logz']+np.log(2*p),curved['logz']+np.log(2*(1-p))])
    probs=np.exp(logs+np.log([.5,.25,.25])-logsumexp(logs+np.log([.5,.25,.25])))
    bf=float(np.exp(logs[1]-logs[0]))
    return dict(BF_accel_linear=bf,BF_accel_decel=p/(1-p),
        BF_accel_other=float(np.exp(logs[1]-logsumexp(logs[[0,2]],b=[2/3,1/3]))),
        P_accel_pair=bf/(1+bf),P_accel_signed=p,
        P_linear=probs[0],P_accel=probs[1],P_decel=probs[2],
        logZ_linear=null['logz'],logZ_signed=curved['logz'],
        logBF_signed_error=float(np.hypot(null['logzerr'],curved['logzerr'])),
        posterior_ESS=curved['ess'])


def weighted_quantile(x,w,q=(.025,.5,.975)):
    order=np.argsort(x); x=np.asarray(x)[order]; w=np.asarray(w)[order]
    return np.interp(q,(np.cumsum(w)-.5*w)/w.sum(),x)


def profile_at(rho,t,dy,noise):
    pre,post,w=clock_parts(t,rho,noise)
    X=np.column_stack([pre,post])/np.sqrt(w)[:,None]
    coef,rnorm=nnls(X,dy/np.sqrt(w))
    variance=rnorm*rnorm/len(dy)
    logl=-.5*(len(dy)*(np.log(2*np.pi*variance)+1)+np.log(w).sum())
    return dict(rho=float(rho),b=float(coef[0]),v=float(coef[1]),sigma=float(np.sqrt(variance)),logl=float(logl))


def fit_likelihood(data,noise='clock'):
    t=years(data.release); dy=np.diff(data.eci.to_numpy())
    null=profile_at(0,t,dy,noise)
    grid=np.linspace(-20,20,161)
    values=np.array([profile_at(x,t,dy,noise)['logl'] for x in grid])
    candidates=[null]
    for j in range(1,len(grid)-1):
        if values[j]>=values[j-1] and values[j]>=values[j+1]:
            res=minimize_scalar(lambda x:-profile_at(x,t,dy,noise)['logl'],
                bounds=(grid[j-1],grid[j+1]),method='bounded',options={'xatol':1e-10})
            candidates.append(profile_at(res.x,t,dy,noise))
    best=max(candidates,key=lambda x:x['logl'])
    assert best['logl']>max(values[0],values[-1]), 'Extend the profile search.'
    D=max(0.,2*(best['logl']-null['logl']))
    r=np.sign(best['rho'])*np.sqrt(D)
    cutoff=chi2.ppf(.95,1)
    def crossing(x): return 2*(best['logl']-profile_at(x,t,dy,noise)['logl'])-cutoff
    ci=[]
    for bound in [-20,20]:
        ci.append(brentq(crossing,min(bound,best['rho']),max(bound,best['rho'])) if crossing(bound)>0 else np.sign(bound)*np.inf)
    return dict(n_transitions=len(dy),rho=best['rho'],lr=D,signed_root=float(r),
        p_one_sided=float(norm.sf(r)),p_two_sided=float(chi2.sf(D,1)),
        rho_ci_low=ci[0],rho_ci_high=ci[1]),null,best


def simulate_paths(data,posterior,noise='clock',n=1000,seed=926):
    rng=np.random.default_rng(seed)
    idx=rng.choice(len(posterior['weights']),n,p=posterior['weights'])
    t=years(data.release); paths=[]; means=[]
    for theta in posterior['samples'][idx]:
        b,v,sigma=theta[:3]; rho=theta[3] if len(theta)==4 else 0.
        pre,post,w=clock_parts(t,rho,noise)
        mu=b*pre+v*post
        means.append(np.r_[data.eci.iloc[0],data.eci.iloc[0]+np.cumsum(mu)])
        paths.append(np.r_[data.eci.iloc[0],data.eci.iloc[0]+np.cumsum(rng.normal(mu,sigma*np.sqrt(w)))])
    return np.array(paths),np.array(means)
