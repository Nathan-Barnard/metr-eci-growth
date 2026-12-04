"""Perturb recovered marker centers to assess chart-reading precision."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logsumexp
from analysis.core import ROOT,samples
from analysis import sde


def loglikes(draws,data):
    t=sde.years(data.release); h=np.maximum(t,0.)
    pre=np.diff(np.minimum(t,0.)); dy=np.diff(data.eci.to_numpy())
    b,v,sigma=draws[:,:3].T
    rho=draws[:,3] if draws.shape[1]==4 else np.zeros(len(draws))
    rh=rho[:,None]*h
    ph=np.divide(np.expm1(rh),rho[:,None],out=np.broadcast_to(h,rh.shape).copy(),where=(rho[:,None]!=0))
    post=np.diff(ph,axis=1); w=pre+post
    return norm.logpdf(dy,loc=b[:,None]*pre+v[:,None]*post,scale=sigma[:,None]*np.sqrt(w)).sum(axis=1)


def main():
    original=samples()['metr']
    calibration=json.loads((ROOT/'data/metr-chart-calibration.json').read_text())['calibration']
    days_per_pixel=365/np.diff(calibration['x_ticks_2025_2026'])[0]
    points_per_pixel=abs(np.polyfit(calibration['y_tick_pixels'],calibration['y_tick_values'],1)[0])
    fits=pd.read_csv(ROOT/'results/sde-comparisons.csv')
    central=fits[(fits.vintage=='metr')&(fits.noise=='clock')].iloc[0]
    post={}
    for kind in ['linear','signed']:
        z=np.load(ROOT/f'results/sde/metr-clock-{kind}.npz',allow_pickle=False)
        post[kind]={'samples':z['samples'],'weights':z['weights']}
        post[kind]['reference']=loglikes(z['samples'],original)
    rng=np.random.default_rng(20261204)
    rows=[]
    for rep in range(64):
        data=original.copy()
        dates=pd.Timestamp('2025-01-01')+pd.to_timedelta(data.day.to_numpy()+rng.uniform(-2,2,len(data))*days_per_pixel,unit='D')
        data['release']=dates.floor('D')
        data['eci']=data.eci+rng.uniform(-2,2,len(data))*points_per_pixel
        assert np.all(np.diff(sde.years(data.release))>0)
        updated={}
        for kind,p in post.items():
            lw=np.log(p['weights'],out=np.full_like(p['weights'],-np.inf),where=p['weights']>0)+loglikes(p['samples'],data)-p['reference']
            increment=logsumexp(lw); w=np.exp(lw-increment)
            updated[kind]=(increment,w,1/np.sum(w*w))
        dz0,_,ess0=updated['linear']; dz1,w,ess1=updated['signed']
        q=w[post['signed']['samples'][:,3]>0].sum()
        bf=np.exp(central.logZ_signed+dz1+np.log(2*q)-central.logZ_linear-dz0)
        freq,_,_=sde.fit_likelihood(data,'clock')
        rows.append(dict(replicate=rep,BF_accel_linear=bf,P_accel_pair=bf/(1+bf),p_one_sided=freq['p_one_sided'],minimum_ESS=min(ess0,ess1)))
    frame=pd.DataFrame(rows)
    assert frame.minimum_ESS.min()>1000
    frame.to_csv(ROOT/'results/chart-precision.csv',index=False)
    summary={name:{'min':float(frame[name].min()),'max':float(frame[name].max())} for name in ['BF_accel_linear','P_accel_pair','p_one_sided','minimum_ESS']}
    summary['fit_sha256']=hashlib.sha256((ROOT/'results/sde-comparisons.csv').read_bytes()).hexdigest()
    summary['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary.update(replicates=64,pixel_half_width=2,day_half_width=2*days_per_pixel,score_half_width=2*points_per_pixel)
    (ROOT/'results/chart-precision.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
