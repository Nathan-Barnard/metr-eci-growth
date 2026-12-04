"""Independent marginal-likelihood check with SciPy randomized QMC quadrature."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.integrate import qmc_quad
from scipy.stats import norm,qmc
from scipy.special import ndtri
from analysis.core import samples,ROOT
from analysis.sde import years,RHO_SCALE

def integral(data,noise,side,seed):
    t=years(data.release); h=np.maximum(t,0); pre=np.diff(np.minimum(t,0))
    dy=np.diff(data.eci.to_numpy()); dt=np.diff(t)
    dim=3 if side==0 else 4
    def integrand(u):
        u=np.asarray(u)
        scalar=u.ndim==1
        if scalar: u=u[:,None]
        u=np.clip(u,1e-12,1-1e-12)
        b,v,sigma=ndtri((1+u[:3])/2)*np.array([30,30,10])[:,None]
        rho=np.zeros(u.shape[1]) if side==0 else side*RHO_SCALE*ndtri((1+u[3])/2)
        rh=rho[:,None]*h
        ph=np.divide(np.expm1(rh),rho[:,None],out=np.broadcast_to(h,rh.shape).copy(),where=(rho[:,None]!=0))
        post=np.diff(ph,axis=1)
        var=pre+post if noise=='clock' else dt
        result=norm.logpdf(dy,loc=b[:,None]*pre+v[:,None]*post,scale=sigma[:,None]*np.sqrt(var)).sum(axis=1)
        return result[0] if scalar else result
    r=qmc_quad(integrand,np.zeros(dim),np.ones(dim),n_points=65536,n_estimates=8,log=True,qrng=qmc.Sobol(dim,seed=seed))
    return dict(logz=float(r.integral),relative_se=float(np.exp(r.standard_error-r.integral)))

rows=[]
for vintage in ('november','metr'):
    for noise in ('clock','constant'):
        fits={side:integral(samples()[vintage],noise,side,926+side) for side in (0,1,-1)}
        logs=np.array([fits[side]['logz'] for side in (0,1,-1)])
        bf=np.exp(logs[1]-logs[0]); se=np.hypot(fits[1]['relative_se'],fits[0]['relative_se'])
        row=dict(vintage=vintage,noise=noise,BF_accel_linear=float(bf),logBF_relative_se=float(se),integrals=fits)
        rows.append(row); print(row,flush=True)
(ROOT/'results/sde-quadrature-check.json').write_text(json.dumps(rows,indent=2)+'\n')
