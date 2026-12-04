"""Fixed-break kink versus exponential onset with signed acceleration.

Run with Python and requirements.txt. No simulation or resampling.
All inference is conditional on iid Gaussian release-level disturbances.
"""
from pathlib import Path
import json
import hashlib
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar, least_squares
from scipy.stats import chi2
import statsmodels
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent
BREAK = pd.Timestamp('2025-10-07')
START = pd.Timestamp('2024-10-01')
LABS = ['Anthropic','OpenAI']
YEAR = 365.2425


def years(d):
    return (pd.to_datetime(d)-BREAK).dt.total_seconds().to_numpy()/(86400*YEAR)


def shape(post, rho, horizon):
    if rho == 0:
        return post/horizon
    if rho == np.inf:
        return (post == horizon).astype(float)
    if rho == -np.inf:
        return (post > 0).astype(float)
    if rho < 0:
        return np.expm1(rho*post)/np.expm1(rho*horizon)
    return np.exp(rho*(post-horizon))*(-np.expm1(-rho*post))/(-np.expm1(-rho*horizon))


def fit_models(s, y):
    h = np.maximum(s,0)
    H = h.max()
    B = np.c_[np.ones(len(s)),np.minimum(s,0)]
    Q,_ = np.linalg.qr(B)
    yr = y-Q@(Q.T@y)
    def at(rho):
        g = shape(h,rho,H)
        gr = g-Q@(Q.T@g)
        amp = max(0.,float(gr@yr/(gr@gr)))
        ab = sm.OLS(y-amp*g,B).fit().params
        pred = B@ab+amp*g
        if rho == 0:
            v = amp/H
        elif rho == np.inf:
            v = 0.
        elif rho == -np.inf:
            v = np.inf
        elif rho < 0:
            v = amp*rho/np.expm1(rho*H)
        else:
            v = amp*rho*np.exp(-rho*H)/(-np.expm1(-rho*H))
        return dict(rho=float(rho),a=float(ab[0]),pre_pace=float(ab[1]),
                    initial_post_pace=float(v),amplitude=amp,horizon=float(H),
                    rss=float(np.sum((y-pred)**2)),fitted=pred)
    grid = np.r_[-np.geomspace(1e-5,1000,401)[::-1],0.,np.geomspace(1e-5,1000,401)]
    values = np.array([at(r)['rss'] for r in grid])
    null = at(0.)
    candidates = [null,at(-np.inf),at(np.inf),at(grid[0]),at(grid[-1])]
    for k in range(1,len(grid)-1):
        if values[k] < values[k-1] and values[k] <= values[k+1]:
            sol = minimize_scalar(lambda r:at(r)['rss'],bounds=(grid[k-1],grid[k+1]),
                                  method='bounded',options={'xatol':1e-11})
            candidates.append(at(sol.x))
    alternative = min(candidates,key=lambda z:z['rss'])
    assert np.isfinite(alternative['rho']), 'No finite MLE; do not use regular chi-square.'
    assert null['initial_post_pace'] > 0
    assert alternative['initial_post_pace'] > 0
    return null,alternative


def verify(s,y,null,alternative):
    h = np.maximum(s,0)
    X = np.c_[np.ones(len(s)),np.minimum(s,0),h]
    f0 = sm.OLS(y,X).fit()
    np.testing.assert_allclose(null['fitted'],f0.fittedvalues,atol=1e-9)
    def residual(theta):
        a,b,v,r = theta
        phi = h+r*h*h/2+r*r*h**3/6 if abs(r)<1e-6 else np.expm1(r*h)/r
        return a+b*np.minimum(s,0)+v*phi-y
    rss = []
    for initial in [-8.,-2.,-.5,0.,.5,2.,8.]:
        sol = least_squares(residual,[null['a'],null['pre_pace'],null['initial_post_pace'],initial],
                            bounds=([-np.inf,-np.inf,0.,-50.],[np.inf,np.inf,np.inf,50.]),
                            x_scale='jac',ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=15000)
        rss.append(float(sol.fun@sol.fun))
    np.testing.assert_allclose(min(rss),alternative['rss'],rtol=1e-8,atol=1e-7)
    for r in [-5.,-1.,-.01,.01,1.,5.]:
        np.testing.assert_allclose(shape(h,r,h.max()),np.expm1(r*h)/np.expm1(r*h.max()),atol=1e-12)
    for r in [-1e-9,1e-9]:
        np.testing.assert_allclose(shape(h,r,h.max()),h/h.max(),atol=1e-8)
    n2,a2 = fit_models(s,2*y+30)
    d1 = len(y)*np.log(null['rss']/alternative['rss'])
    d2 = len(y)*np.log(n2['rss']/a2['rss'])
    np.testing.assert_allclose(d1,d2,rtol=1e-7,atol=1e-8)
    return {'direct_nls_rss':min(rss),'profile_rss':alternative['rss'],
            'signed_shape_checks':True,'zero_rate_limits':True,'positive_affine_invariance':True}


def predict(f,s):
    return f['a']+f['pre_pace']*np.minimum(s,0)+f['amplitude']*shape(np.maximum(s,0),f['rho'],f['horizon'])


def plot(samples,fits,results):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11.5,6.2),sharex=True,sharey=True)
    for ax,lab in zip(axes.flat,LABS):
        d=samples[lab]
        dates=pd.Series(pd.date_range(d.release.min(),d.release.max(),periods=320))
        ss=years(dates)
        n,a=fits[lab]
        ax.scatter(d.release,d.eci,s=25,color='#46596c',alpha=.8,edgecolor='white',linewidth=.4,zorder=3)
        ax.plot(dates,predict(n,ss),color='#bc7133',lw=2,label='Piecewise linear')
        ax.plot(dates,predict(a,ss),color='#6251a6',lw=2,ls='--',label='Exponential onset: either direction')
        ax.axvline(BREAK,color='#9aa2a9',lw=.9,ls=':')
        row=results.loc[results.developer==lab].iloc[0]
        direction='Slowing gains' if row.rho<0 else 'Increasing gains'
        ax.set_title(f'{lab} · {direction}',loc='left',fontsize=11)
        ax.text(.03,.97,f'Two-sided p = {row.p_two_sided:.4f} | Holm p = {row.p_holm:.4f}',
                transform=ax.transAxes,va='top',fontsize=9,color='#46515c')
        ax.grid(axis='y',color='#e4e7ea',lw=.7)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1,7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.tick_params(axis='both',labelsize=9)
        ax.set_ylim(123,175)
    axes[0].set_ylabel('Frequentist ECI')
    handles,labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.085),ncol=2,frameon=False)
    fig.suptitle('Anthropic and OpenAI: acceleration or deceleration?',x=.075,ha='left',fontsize=17,y=.97)
    fig.text(.075,.913,'Two-sided test · Public releases since October 2024 · Break fixed at 7 October 2025',fontsize=10.5,color='#46515c')
    fig.text(.075,.035,'Direction labels describe fitted curves. Both models allow a freely estimated slope change at the break.\nLikelihood p-values assume independent Gaussian errors. Holm adjusts across these two comparisons.',fontsize=9,color='#46515c')
    fig.subplots_adjust(left=.075,right=.985,top=.80,bottom=.24,wspace=.12)
    fig.savefig(ROOT/'fitted-trends.png',dpi=190)
    fig.savefig(ROOT/'fitted-trends.svg')
    plt.close(fig)


def main():
    source=ROOT/'inputs/model_audit.csv'
    df=pd.read_csv(source,parse_dates=['release'])
    d=df[df.public.astype(str).str.lower().eq('true') & (df.release>=START)
         & df.developer.isin(LABS)].copy()
    d=d.sort_values(['developer','release','Model'])
    samples={}
    coverage=[]
    for lab,g in d.groupby('developer'):
        pre=g.loc[g.release<BREAK,'release'].nunique()
        post=g.loc[g.release>BREAK,'release'].nunique()
        keep=pre>=5 and post>=5
        coverage.append(dict(developer=lab,n=len(g),pre_dates=pre,post_dates=post,included=keep))
        if keep:
            samples[lab]=g
    assert set(samples)==set(LABS)
    assert sum(len(g) for g in samples.values())==54
    pd.DataFrame(coverage).to_csv(ROOT/'coverage.csv',index=False)
    pd.concat(samples.values()).to_csv(ROOT/'observations.csv',index=False,date_format='%Y-%m-%d')
    rows,parameters,fits,checks,predictions=[],{},{},{},[]
    for lab in LABS:
        sample=samples[lab]
        s=years(sample.release); y=sample.eci.to_numpy(float)
        null,alt=fit_models(s,y)
        D=max(0.,float(len(y)*np.log(null['rss']/alt['rss'])))
        p=float(chi2.sf(D,1))
        ll0=-len(y)/2*(np.log(2*np.pi)+1+np.log(null['rss']/len(y)))
        ll1=-len(y)/2*(np.log(2*np.pi)+1+np.log(alt['rss']/len(y)))
        rows.append(dict(developer=lab,n=len(y),release_dates=sample.release.nunique(),rho=alt['rho'],
                         direction='deceleration' if alt['rho']<0 else 'acceleration',
                         rss_null=null['rss'],rss_alternative=alt['rss'],loglik_null=ll0,loglik_alternative=ll1,
                         lr=D,p_two_sided=p))
        parameters[lab]={name:{k:v for k,v in obj.items() if k!='fitted'}
                         for name,obj in [('null',null),('alternative',alt)]}
        checks[lab]=verify(s,y,null,alt)
        fits[lab]=(null,alt)
        out=sample[['Model','developer','release','eci']].copy()
        out['null_fitted']=null['fitted']; out['alternative_fitted']=alt['fitted']
        predictions.append(out)
    result=pd.DataFrame(rows)
    result['p_holm']=multipletests(result.p_two_sided,method='holm')[1]
    result.to_csv(ROOT/'results.csv',index=False)
    pd.concat(predictions).to_csv(ROOT/'fitted_values.csv',index=False,date_format='%Y-%m-%d')
    (ROOT/'parameters.json').write_text(json.dumps(parameters,indent=2)+'\n')
    metadata=dict(break_date=str(BREAK.date()),start_date=str(START.date()),
                  latest_date=str(d.release.max().date()),observations=54,tested_developers=LABS,
                  multiple_test_family='Current two-developer scope; exploratory selection after the six-developer analysis',
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  inference='Two-sided LR, ordinary asymptotic chi-square(1), iid Gaussian likelihood',
                  simulations=False,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  statsmodels=statsmodels.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,
                  checks=checks)
    (ROOT/'run_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    plot(samples,fits,result)
    print(result[['developer','n','rho','direction','lr','p_two_sided','p_holm']].to_string(index=False))


if __name__=='__main__':
    main()
