"""Run the complete SDE analysis with standard dynesty nested sampling."""
from pathlib import Path
import sys,json,argparse,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor,as_completed
from analysis.core import samples,ROOT
from analysis.sde import fit_bayes,combine_runs,compare,fit_likelihood,weighted_quantile


def one(job):
    vintage,noise,curved,seed,nlive=job
    out=fit_bayes(samples()[vintage],noise,curved,seed,nlive,directory=ROOT/'results/sde')
    return job,out


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--workers',type=int,default=2); args=parser.parse_args()
    jobs=[]
    for vintage in ('november','october','metr'):
        nlive=4000 if vintage=='metr' else 800
        for seed in (20261204,20261205):
            jobs.append((vintage,'constant',False,seed,nlive))
            for noise in ('clock','constant'): jobs.append((vintage,noise,True,seed,nlive))
    completed={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for job,out in (f.result() for f in as_completed([pool.submit(one,j) for j in jobs])):
            completed[job]=out
            print(job,'logZ',float(out['logz']),'error',float(out['logzerr']),'ESS',float(out['ess']),flush=True)
    rows=[]; diagnostics=[]
    for vintage in ('november','october','metr'):
        null=combine_runs([completed[j] for j in jobs if j[0]==vintage and not j[2]])
        for noise in ('clock','constant'):
            alt=combine_runs([completed[j] for j in jobs if j[0]==vintage and j[1]==noise and j[2]])
            result=compare(null,alt)
            ci=weighted_quantile(alt['samples'][:,3],alt['weights'])
            freq,_,_=fit_likelihood(samples()[vintage],noise)
            row=dict(vintage=vintage,noise=noise,**result,**freq,
                rho_posterior_low=ci[0],rho_posterior_median=ci[1],rho_posterior_high=ci[2])
            rows.append(row)
            for kind,p in [('linear',null),('signed',alt)]:
                np.savez_compressed(ROOT/f'results/sde/{vintage}-{noise}-{kind}.npz',samples=p['samples'],weights=p['weights'])
            diagnostics.append(dict(vintage=vintage,noise=noise,null_logz=null['individual_logz'],curved_logz=alt['individual_logz'],
                null_ess=null['ess'],curved_ess=alt['ess'],logBF_error=result['logBF_signed_error']))
    pd.DataFrame(rows).to_csv(ROOT/'results/sde-comparisons.csv',index=False)
    (ROOT/'results/sde-diagnostics.json').write_text(json.dumps(diagnostics,indent=2)+'\n')
    targets=[ROOT/'analysis/sde.py',ROOT/'data/frontier-releases.csv',ROOT/'data/metr-chart-points.csv',ROOT/'results/sde-comparisons.csv']+list((ROOT/'results/sde').glob('november-*.npz'))+list((ROOT/'results/sde').glob('october-*.npz'))+list((ROOT/'results/sde').glob('metr-*.npz'))
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in targets}
    (ROOT/'results/sde-fit-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(pd.DataFrame(rows)[['vintage','noise','BF_accel_linear','P_accel_pair','P_accel','p_one_sided']].to_string(index=False))

if __name__=='__main__': main()
