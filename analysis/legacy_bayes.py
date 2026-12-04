"""Exact post-break linearity, using deterministic integration of the frozen plan."""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import platform

import numpy as np
import pandas as pd
import scipy
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln, logsumexp, roots_legendre
from scipy.stats import halfnorm, invgamma, norm, t

ROOT = Path(__file__).resolve().parent
HASH = "c0456e26584ca4c723a366112d47de955631c32c149b769cd00d8fe187e9f9c6"
KAPPA = np.log(2.)
LENGTH = (.25, 2.)
WIDE_LENGTH = (.125, 4.)
LABS = ("Anthropic", "OpenAI")


@lru_cache(None)
def rule(order):
    return roots_legendre(order)


def nodes(cuts, order):
    """Gauss-Legendre nodes and ordinary integration weights on each interval."""
    x, w = rule(order)
    cuts = np.asarray(cuts)
    mid = (cuts[1:] + cuts[:-1]) / 2
    radius = np.diff(cuts) / 2
    return (mid[:, None]+radius[:, None]*x).ravel(), (radius[:, None]*w).ravel()


def positive_prior_nodes(scale, order, tail):
    x, w = nodes(scale*np.array([0,.25,.5,1,2,4,7,tail]), order)
    return x, w*halfnorm.pdf(x,scale=scale)


def signed_prior_nodes(scale, order, tail):
    p, w = positive_prior_nodes(scale,order,tail)
    return np.r_[-p[::-1],p], .5*np.r_[w[::-1],w]


def phi(rho, h):
    r, h = np.broadcast_arrays(rho,h)
    return np.divide(np.expm1(r*h),r,out=h.copy(),where=(r!=0))


def kernel_raw(x,z,length):
    # For positive time products, k*(1-(1+w)*exp(-w)) is the conditional SE.
    # The polynomial avoids subtraction of nearly equal terms around zero.
    w = np.asarray(x)*np.asarray(z)/length**2
    factor = np.where(w<1e-3, w*w*(.5-w/3+w*w/8-w**3/30),
                      -np.expm1(-w)-w*np.exp(-w))
    return np.exp(-.5*((np.asarray(x)-np.asarray(z))/length)**2)*factor


def kernel(x,z,length):
    return kernel_raw(x,z,length)/kernel_raw(1.,1.,length)


def prior_tables():
    """Summaries evaluated before fitting, with no release scores as inputs."""
    sig95 = np.sqrt(invgamma.ppf([.025,.5,.975],2,scale=100))
    rows = []
    def record(name, values, unit):
        rows.append(dict(parameter=name,q025=values[0],median=values[1],q975=values[2],unit=unit))
    record("Break ECI level a",100+10*np.sqrt(50)*t.ppf([.025,.5,.975],4),"ECI")
    record("Pre-break pace b",20+2*np.sqrt(50)*t.ppf([.025,.5,.975],4),"ECI/year")
    record("Initial post-break pace v",halfnorm.ppf([.025,.5,.975],scale=30),"ECI/year")
    record("Noise sigma",sig95,"ECI")
    record("Exponential annual pace multiplier",np.exp(KAPPA*norm.ppf([.025,.5,.975])),"ratio")
    pd.DataFrame(rows).to_csv(ROOT/"prior-parameters.csv",index=False)
    rho, wr = signed_prior_nodes(KAPPA,48,12)
    tau, wt = positive_prior_nodes(1.,48,12)
    logell, wl = nodes(np.linspace(np.log(.25),np.log(2.),7),24)
    wl /= np.log(8.)
    rows = []
    for h in [.25,.5,1.]:
        slope_factor = phi(rho,h)-h
        def exp_cdf(delta):
            c = np.where(slope_factor>0,halfnorm.cdf(delta/slope_factor,scale=30),
                         halfnorm.sf(delta/slope_factor,scale=30))
            return wr @ c
        gp_sd = np.sqrt(50*kernel(h,h,np.exp(logell)))[:,None]*tau[None,:]
        def gp_cdf(delta):
            return wl @ t.cdf(delta/gp_sd,4) @ wt
        for name,cdf in [("E",exp_cdf),("G",gp_cdf)]:
            quantiles = [brentq(lambda z:cdf(z)-q,-1000,1000,xtol=1e-9)
                         for q in [.025,.5,.975]]
            rows.append(dict(model=name,years=h,departure_q025=quantiles[0],
                             departure_median=quantiles[1],departure_q975=quantiles[2]))
    pd.DataFrame(rows).to_csv(ROOT/"prior-departures.csv",index=False)


@dataclass(frozen=True)
class Prior:
    name: str
    width: float = 1.
    noise: float = 1.
    reference: bool = False


PRIORS = [Prior("primary"),Prior("narrower_coefficients",width=.5),
          Prior("wider_coefficients",width=2),Prior("lower_noise",noise=.5),
          Prior("higher_noise",noise=2),Prior("common_reference",reference=True)]


class Collapsed:
    """Whiten the shared null covariance once. Reference case uses error contrasts."""
    def __init__(self,series,prior):
        s=(series.release-pd.Timestamp("2025-10-07")).dt.days.to_numpy()/365.2425
        self.h=np.maximum(s,0.)
        U=np.column_stack([np.ones_like(s),np.minimum(s,0.)])
        y=series.eci.to_numpy()
        n=len(y)
        if prior.reference:
            Q,R=np.linalg.qr(U,mode="complete")
            self.T=Q[:,2:].T
            self.y=self.T @ y
            self.power=(n-2)/2
            self.beta=0.
            # Integrating da db d(sigma^2)/sigma^2 under the shared unit measure.
            self.constant=(gammaln(self.power)-self.power*np.log(np.pi)
                           -np.log(np.abs(np.diag(R[:2,:]))).sum())
        else:
            scales=prior.width*np.array([10.,2.])
            base=np.eye(n)+(U*scales)@(U*scales).T
            L=cholesky(base,lower=True)
            self.T=solve_triangular(L,np.eye(n),lower=True)
            self.y=self.T @ (y-U @ [100.,20.])
            alpha=2.
            self.beta=100.*prior.noise**2
            self.power=alpha+n/2
            self.constant=(gammaln(self.power)-gammaln(alpha)+alpha*np.log(self.beta)
                           -n/2*np.log(2*np.pi)-np.log(np.diag(L)).sum())
        self.linear=self.T @ self.h
        self.is_reference=prior.reference

    def log_v_integral(self, yy, xy, xx, logdet, scale, order, tail):
        """Integrate directly in initial pace. Split at the peak and its local width."""
        yy,xy,xx,logdet=np.broadcast_arrays(yy,xy,xx,logdet)
        peak=xy/xx
        minimum=yy-xy*peak
        assert np.all(minimum>0) and np.all(xx>0)
        width=np.sqrt((minimum+2*self.beta)/(2*self.power*xx))
        anchors=np.broadcast_to(scale*np.array([0,.25,.5,1,2,4,7,tail]),(len(xx),8))
        adaptive=peak[:,None]+width[:,None]*np.array([-8,-3,-1,0,1,3,8])
        cuts=np.sort(np.concatenate([anchors,np.clip(adaptive,0,tail*scale)],axis=1),axis=1)
        half=np.diff(cuts,axis=1)/2
        mid=(cuts[:,1:]+cuts[:,:-1])/2
        x,w=rule(order)
        v=mid[:,:,None]+half[:,:,None]*x
        rss=minimum[:,None,None]+xx[:,None,None]*(v-peak[:,None,None])**2
        argument=rss if self.is_reference else self.beta+rss/2
        log_density=(self.constant-logdet[:,None,None]/2-self.power*np.log(argument)
                     +.5*np.log(2/np.pi)-np.log(scale)-.5*(v/scale)**2)
        with np.errstate(divide="ignore"):
            return logsumexp(log_density+np.log(half[:,:,None]*w),axis=(1,2))

    def exponential(self,rates,pace,order,tail):
        predictors=phi(rates[:,None],self.h[None,:]) @ self.T.T
        return self.log_v_integral(self.y@self.y,predictors@self.y,
                                   (predictors*predictors).sum(axis=1),0.,pace,order,tail)

    @lru_cache(maxsize=2048)
    def gp_modes(self,log_length):
        K=kernel(self.h[:,None],self.h[None,:],np.exp(log_length))
        whitened=self.T @ K @ self.T.T
        values,vectors=eigh((whitened+whitened.T)/2)
        assert values.min()>-1e-9
        return np.maximum(values,0.),self.y@vectors,self.linear@vectors

    def smooth(self,log_lengths,tau,weights,pace,order,tail):
        rows=[]
        for length in log_lengths:
            modes, y, h=self.gp_modes(float(length))
            increment=tau[:,None]**2*modes
            inverse=1/(1+increment)
            terms=self.log_v_integral(inverse@(y*y),inverse@(y*h),inverse@(h*h),
                                      np.log1p(increment).sum(axis=1),pace,order,tail)
            rows.append(logsumexp(terms,b=weights))
        return np.array(rows)

    def evidence(self,prior,order,tail):
        full=prior.name in ("primary","common_reference")
        paces=[15.,30.,60.] if full else [30.]
        rows=[]
        for pace in paces:
            log_null=self.exponential(np.array([0.]),pace,order,tail)[0]
            for k in ([KAPPA/2,KAPPA,2*KAPPA] if full else [KAPPA]):
                rho,weights=signed_prior_nodes(k,order,tail)
                log_alt=logsumexp(self.exponential(rho,pace,order,tail),b=weights)
                rows.append(dict(prior=prior.name,model="E",pace_scale=pace,kappa=k,
                                 log_m_linear=log_null,log_m_alternative=log_alt))
            for amp in ([.5,1.,2.] if full else [1.]):
                tau,wt=positive_prior_nodes(amp,order,tail)
                for lo,hi in ([LENGTH,WIDE_LENGTH] if full else [LENGTH]):
                    ell,w=nodes(np.linspace(np.log(lo),np.log(hi),5),order)
                    terms=self.smooth(ell,tau,wt,pace,order,tail)
                    log_alt=logsumexp(terms,b=w/np.log(hi/lo))
                    rows.append(dict(prior=prior.name,model="G",pace_scale=pace,tau_scale=amp,
                                     ell_low=lo,ell_high=hi,log_m_linear=log_null,
                                     log_m_alternative=log_alt))
            check=self.smooth([np.log(.5)],np.array([0.]),np.ones(1),pace,order,tail)[0]
            np.testing.assert_allclose(check,log_null,atol=1e-7,rtol=0)
        return pd.DataFrame(rows)


def observed_checksum(series):
    """Re-fit the original likelihood under both models as a data checksum."""
    s=(series.release-pd.Timestamp("2025-10-07")).dt.days.to_numpy()/365.2425
    U=np.c_[np.ones_like(s),np.minimum(s,0.)]
    y=series.eci.to_numpy()
    def rss(rho):
        X=np.column_stack([U,phi(rho,np.maximum(s,0.))])
        coef=np.linalg.lstsq(X,y,rcond=None)[0]
        assert coef[-1]>0
        return np.linalg.norm(y-X@coef)**2
    fit=minimize_scalar(rss,bounds=(-5,5),method="bounded")
    return dict(rho_hat=fit.x,rss_linear=rss(0.),rss_exponential=fit.fun,
                lr=len(y)*np.log(rss(0.)/fit.fun))


def main():
    prior_tables()
    source=ROOT/"inputs/model_audit.csv"
    assert hashlib.sha256(source.read_bytes()).hexdigest()==HASH
    df=pd.read_csv(source,parse_dates=["release"])
    df=df[df.public.astype(str).str.lower().eq("true") & (df.release>="2024-10-01") &
          df.developer.isin(LABS)].sort_values(["developer","release","Model"])
    df.to_csv(ROOT/"observations.csv",index=False)
    tables=[]
    checks={}
    for lab,n,dates,expected in zip(LABS,[20,34],[18,21],[.445372079,.330050864]):
        series=df[df.developer==lab]
        assert len(series)==n and series.release.nunique()==dates
        checks[lab]=observed_checksum(series)
        np.testing.assert_allclose(checks[lab]["lr"],expected,atol=1e-7)
        for ell in [.125,.25,1.,2.,4.]:
            np.testing.assert_allclose(kernel(1.,1.,ell),1.)
            np.testing.assert_allclose(kernel(0.,1.,ell),0.)
            assert abs(kernel(1e-7,1.,ell)/1e-7)<1e-5
        for prior in PRIORS:
            calc=Collapsed(series,prior)
            coarse=calc.evidence(prior,12,10.)
            fine=calc.evidence(prior,20,12.)
            for name in ["log_m_linear","log_m_alternative"]:
                fine["coarse_"+name]=coarse[name]
            fine["log_bf"]=fine.log_m_linear-fine.log_m_alternative
            fine["coarse_log_bf"]=coarse.log_m_linear-coarse.log_m_alternative
            fine["integration_difference"]=(fine.log_bf-fine.coarse_log_bf).abs()
            assert fine.integration_difference.max()<.001, fine.to_string()
            fine["bf_linear"]=np.exp(fine.log_bf)
            for odds in [.25,.5,.75]:
                fine[f"p_linear_prior_{odds:g}"]=odds*fine.bf_linear/(1-odds+odds*fine.bf_linear)
            fine.insert(0,"developer",lab)
            tables.append(fine)
            calc.gp_modes.cache_clear()
            print(lab,prior.name,len(fine),"cases",flush=True)
    all_rows=pd.concat(tables,ignore_index=True)
    all_rows.to_csv(ROOT/"evidence-sensitivity.csv",index=False)
    central=all_rows[(all_rows.prior=="primary") & (all_rows.pace_scale==30) &
                     ((all_rows.kappa==KAPPA) | ((all_rows.tau_scale==1) & (all_rows.ell_low==.25)))]
    assert len(central)==4
    central.to_csv(ROOT/"primary-results.csv",index=False)
    (ROOT/"calculation-checks.json").write_text(json.dumps(dict(input_sha256=HASH,
        original_fits=checks,maximum_log_bf_integration_difference=all_rows.integration_difference.max(),
        python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,
        orders=[12,20],tail_prior_sd=[10,12],checks="kernel anchors, PSD, common null, original fits"),indent=2))
    print(central[["developer","model","log_bf","bf_linear","p_linear_prior_0.5"]].to_string(index=False))


if __name__=="__main__":
    main()
