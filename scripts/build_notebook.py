"""Build the analysis notebook."""
from pathlib import Path
import textwrap
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]
cells=[]
def md(text): cells.append(nbf.v4.new_markdown_cell(textwrap.dedent(text).strip()))
def code(text): cells.append(nbf.v4.new_code_cell(textwrap.dedent(text).strip()))

md(r'''
# Is Anthropic's capability growth accelerating?

Does Anthropic gain ECI points at an increasing rate, even after allowing one change in its growth rate? This is the distinction between a permanently faster pace of progress and continued acceleration.

We compare public ECI scores with AECI observations recovered from METR's report. Bayesian probabilities and one-sided p-values answer this question under two models of fluctuations: independent errors around a trend and persistent shocks to progress.
''')
md(r'''
## A Jones model of recursive self-improvement

In the [Jones model of idea production](https://web.stanford.edu/~chadj/JonesJPE95.pdf), new ideas depend on effective research effort $R$ and the existing stock of knowledge $A$:

$$\dot A=\delta R^\lambda A^\phi,\qquad \delta>0,\quad\lambda>0.$$

Here $\lambda$ measures returns to research effort, while $\phi$ determines how existing knowledge affects the production of further ideas. Recursive self-improvement adds a feedback channel: better AI makes research more productive. A simple specification is

$$R=X\left(\frac{A}{A_0}\right)^\psi,\qquad \psi\ge0,$$

where $X$ is research input supplied independently of AI capability and $\psi$ measures the strength of AI assistance. Substitution gives $\dot A\propto X^\lambda A^{\phi+\lambda\psi}$. At fixed positive $X$, the proportional growth rate of $A$ rises when $\phi+\lambda\psi>1$, stays constant at equality, and falls below it. Positive AI feedback can therefore coexist with slowing growth if diminishing returns are strong enough.

To connect this model to ECI, assume $A/A_0=\exp\{\kappa(E-E_0)\}$, with $\kappa>0$. Then

$$\dot E=CX^\lambda\exp\!\left\{\kappa(\phi+\lambda\psi-1)(E-E_0)\right\},
\qquad C=\frac{\delta A_0^{\phi-1}}{\kappa}>0.$$

A rising ECI slope corresponds to faster-than-exponential growth in $A$. The estimates below test for that rising slope. They do not separately estimate AI feedback or changes in research inputs.
''')
code('''
from pathlib import Path
import os, sys, json, hashlib, platform
ROOT = Path.cwd()
if not (ROOT / 'analysis').exists():
    raise RuntimeError('Run this notebook from the repository root.')
os.environ['MPLCONFIGDIR'] = str(ROOT / '.cache' / 'matplotlib')
import numpy as np
import pandas as pd
import scipy
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from scipy.stats import norm, gaussian_kde, probplot
from scipy.special import logsumexp
from IPython.display import display, Markdown, HTML
from analysis.core import samples, baseline, frontier_weights, verify_inputs, LABELS
from analysis import legacy_likelihood, sde
%matplotlib inline
REFIT_SDE = False
SEED = 20261204
rng = np.random.default_rng(SEED)
N_INPUTS = verify_inputs()
DATA = samples()
COL = {'ink':'#243746', 'blue':'#246b8e', 'teal':'#167d7f',
       'orange':'#c56b32', 'purple':'#7661a6', 'gray':'#89959d'}
plt.rcParams.update({'figure.dpi':120, 'savefig.dpi':180, 'font.size':11,
    'axes.titlesize':14, 'axes.labelsize':11, 'axes.spines.top':False,
    'axes.spines.right':False, 'axes.titlelocation':'left',
    'axes.grid':True, 'grid.alpha':.16, 'legend.frameon':False,
    'font.family':'DejaVu Sans', 'figure.facecolor':'white'})
(ROOT / 'figures').mkdir(exist_ok=True)
def finish(fig, name):
    fig.savefig(ROOT / 'figures' / (name+'.png'), bbox_inches='tight')
    fig.savefig(ROOT / 'figures' / (name+'.svg'), bbox_inches='tight')
    display(fig)
    plt.close(fig)
def table(frame, formats=None, caption=None):
    styled=frame.style.hide(axis='index').format(formats or {}, na_rep='—')
    styled=styled.set_properties(**{'padding':'10px 14px','text-align':'left'})
    styled=styled.set_table_styles([
      {'selector':'th','props':[('text-align','left'),('background','#edf2f4'),('padding','10px 14px')]},
      {'selector':'td','props':[('border-bottom','1px solid #e0e5e8')]},
      {'selector':'caption','props':[('caption-side','bottom'),('text-align','left'),('padding-top','10px'),('color','#536674')]}])
    if caption: styled=styled.set_caption(caption)
    display(styled)

''')
code('''
BASE, FITS = {}, {}
for name, frame in DATA.items():
    BASE[name], null_fit, curved_fit = baseline(frame)
    FITS[name] = (null_fit, curved_fit)
if REFIT_SDE:
    import subprocess
    subprocess.run([sys.executable, 'scripts/run_sde.py', '--workers', '2'], check=True)
    subprocess.run([sys.executable, 'scripts/check_sde_quadrature.py'], check=True)
    subprocess.run([sys.executable, 'scripts/check_chart_precision.py'], check=True)
from analysis.core import verify_sde_results
verify_sde_results()
SDE = pd.read_csv(ROOT / 'results/sde-comparisons.csv')
regime, structural_bf = frontier_weights()
main_sde = SDE.query("vintage == 'november' and noise == 'clock'").iloc[0]
headline = pd.DataFrame([
    ['METR AECI: independent errors', BASE['metr']['P_accel_pair'], BASE['metr']['BF_accel_linear'], BASE['metr']['p_one_sided'], '50:50 accelerating / constant'],
    ['METR AECI: time-changed diffusion', SDE.query("vintage == 'metr' and noise == 'clock'").iloc[0].P_accel_pair, SDE.query("vintage == 'metr' and noise == 'clock'").iloc[0].BF_accel_linear, SDE.query("vintage == 'metr' and noise == 'clock'").iloc[0].p_one_sided, '50:50 accelerating / constant'],
    ['Public ECI: independent errors', BASE['november']['P_accel_pair'], BASE['november']['BF_accel_linear'], BASE['november']['p_one_sided'], '50:50 accelerating / constant'],
    ['Public ECI: time-changed diffusion', main_sde.P_accel_pair, main_sde.BF_accel_linear, main_sde.p_one_sided, '50:50 accelerating / constant'],
], columns=['Analysis','Posterior probability','Bayes factor','One-sided p','Conditioning'])
table(headline.drop(columns='Conditioning'), {'Posterior probability':'{:.1%}','Bayes factor':'{:.2f}','One-sided p':'{:.3f}'},
      'Null: one slope change, then constant pace. The alternative allows continuing acceleration. The p-values are one-sided asymptotic approximations.')
''')
md(r'''
### Results

The public ECI scores favor constant post-break pace over continued acceleration. For METR's AECI observations, the primary SDE comparison leaves the odds close to their prior, but small shifts in the recovered chart dates materially change that result. The independent-error and constant-diffusion specifications give less support to acceleration.

The posterior probabilities in this table start from equal odds on acceleration and constant pace. A Bayes factor above one favors acceleration. The one-sided p-value measures how unusual an equally or more acceleration-favoring statistic would be under constant pace; it is not the probability that constant pace is true.
''')
md(r'''
## 1. What counts as acceleration?

Under the exponential mapping from ECI to capability, $d\log A/dt=\kappa\dot E$. A straight ECI trend gives a constant exponential growth rate. A one-time increase in its slope raises that growth rate once; continued acceleration requires the slope to keep rising.

The curves illustrate these three cases in arbitrary units. For the stochastic models, the comparison concerns the drift: the expected score gain per unit of time.
''')
code('''
t=np.linspace(0,2,240)
curves={'Constant ECI pace':t, 'One-time pace step':t+np.maximum(t-.7,0),
        'Continuing acceleration':np.expm1(.65*t)/.65}
fig, axes=plt.subplots(1,2,figsize=(11,3.8),layout='constrained')
for (label,e),color in zip(curves.items(),[COL['gray'],COL['orange'],COL['teal']]):
    axes[0].plot(t,e,label=label,color=color,lw=2.5)
    axes[1].plot(t,np.exp(e),label=label,color=color,lw=2.5)
axes[0].set(title='ECI scale',xlabel='Time (illustrative)',ylabel='Change in ECI (arbitrary units)')
axes[1].set(title='Exponential mapping of ECI',xlabel='Time (illustrative)',ylabel='A / A₀ (log scale)',yscale='log')
axes[0].legend(fontsize=9,loc='upper left')
finish(fig,'01-what-acceleration-means')
''')
md(r'''
## 2. Public ECI scores and METR's AECI observations

The public ECI sample contains 12 Anthropic releases from 4 March 2024 to 22 September 2026. October and November score estimates give two calibrations of the same models. November scores are the main comparison. A separate 20-release sample includes same-day model variants and provides a broader public-release comparison.

METR's main AECI chart contains 16 filled frontier markers: nine public models and seven internal snapshots. Its horizontal axis records internal availability, including for public models. We recover these dates and scores from the chart's marker centers and axis ticks. The fitted post/pre slope ratio is about 1.906, close to the printed 1.90. These chart readings have finer precision than the displayed table, but they remain approximate.

We fit the two sources separately. AECI uses a different benchmark calibration and includes internal snapshots; it cannot be pooled with public ECI as additional observations of the same scale. Both comparisons fix the break at 7 October 2025, the date selected in METR's analysis. The tests condition on that choice and on score point estimates: they do not incorporate breakpoint selection or joint score uncertainty.
''')
code('''
roster=DATA['november'][['Model','release','eci']].merge(
    DATA['october'][['Model','eci']],on='Model',suffixes=('_nov','_oct'))
roster['Change']=roster.eci_nov-roster.eci_oct
roster=roster.rename(columns={'Model':'Public model','release':'Release date','eci_oct':'October ECI','eci_nov':'November ECI'})
roster['Release date']=roster['Release date'].dt.strftime('%d %b %Y')
table(roster[['Public model','Release date','October ECI','November ECI','Change']],
      {'October ECI':'{:.2f}','November ECI':'{:.2f}','Change':'{:+.2f}'})
''')
code('''
fig,ax=plt.subplots(figsize=(10.8,4.2),layout='constrained')
for name,color,marker in [('october',COL['orange'],'s'),('november',COL['blue'],'o')]:
    d=DATA[name]
    ax.plot(d.release,d.eci,marker=marker,lw=1.5,ms=5,color=color,label=name.title()+' scores')
ax.axvline(pd.Timestamp('2025-10-07'),ls=':',color=COL['gray'])
ax.text(pd.Timestamp('2025-10-07'),127,' Fixed break',rotation=90,va='bottom',color=COL['gray'],fontsize=9)
ax.set(title='Anthropic’s public frontier: score revisions matter',xlabel='Public release date',ylabel='General ECI')
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.legend(loc='upper left')
finish(fig,'02-raw-frontier-data')
''')
md('''
### Observations recovered from METR

Filled markers define the frontier used in the fit. Hollow non-frontier markers are excluded, matching METR's main trend. Dates below are approximate internal-availability dates.
''')
code('''
d=DATA['metr']
report_roster=d[['Model','release','kind','eci']].copy()
report_roster['release']=report_roster.release.dt.strftime('%d %b %Y')
report_roster['kind']=report_roster.kind.str.replace('Anthropic ','',regex=False)
report_roster.columns=['Model or snapshot','Approximate availability','Type','AECI']
table(report_roster,{'AECI':'{:.1f}'})
fig,ax=plt.subplots(figsize=(10.8,4.2),layout='constrained')
for kind,color in [('Anthropic public',COL['blue']),('Anthropic internal',COL['orange'])]:
    z=d[d.kind.eq(kind)]
    ax.scatter(z.release,z.eci,s=44,color=color,label=kind.replace('Anthropic ','').title(),zorder=3)
grid=pd.Series(pd.date_range(d.release.min(),d.release.max(),periods=250))
ax.plot(grid,legacy_likelihood.predict(FITS['metr'][0],legacy_likelihood.years(grid)),color=COL['ink'],lw=2,label='One slope change')
ax.axvline(pd.Timestamp('2025-10-07'),ls=':',color=COL['gray'])
ax.set(title="METR's AECI frontier, including internal snapshots",xlabel='Internal availability date (approximate)',ylabel='AECI')
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax.legend(loc='upper left')
finish(fig,'09-metr-chart-observations')
''')
md(r'''
## 3. Threshold-related and background growth

A separate Bayesian model distinguishes growth following a capability threshold from background changes. Each component has three regimes: no compounding, exponentially increasing pace, or an increasing compounding rate. Equal prior weight on the nine combinations assigns probability $2/3$ to any threshold-related compounding.

Both compounding regimes imply faster-than-linear ECI for the threshold component. The no-compounding regime can still permit background acceleration, so its meaning differs from constant overall pace.

The probabilities use nine saved marginal likelihoods from a model with joint score uncertainty, background shocks and conditioning on the first threshold crossing. That Anthropic fit has nine outcomes after its cutoff and conditioning; the direct public-ECI fits use 12 releases.
''')
code('''
regime_rows=[['Prior',1/3,1/3,1/3,2/3]]
for panel,label in [('anthropic','Anthropic'),('openai','OpenAI'),('two_lab','Pooled')]:
    p,bf=frontier_weights(panel)
    regime_rows.append([label,*p,1-p[0]])
recovered=pd.DataFrame(regime_rows,columns=['Series','No threshold compounding','Exponential pace','Increasing compounding rate','Any compounding'])
table(recovered,{c:'{:.1%}' for c in recovered.columns[1:]})
fig,ax=plt.subplots(figsize=(10.5,3),layout='constrained')
left=np.zeros(2)
for j,(label,color) in enumerate(zip(['No compounding','Exponential pace','Increasing rate'],[COL['gray'],COL['blue'],COL['teal']])):
    width=np.array([1/3,regime[j]])
    ax.barh(['Prior','Anthropic posterior'],width,left=left,color=color,label=label,height=.48)
    for y,(w,l) in enumerate(zip(width,left)):
        ax.text(l+w/2,y,f'{w:.1%}',ha='center',va='center',color='white',fontweight='bold')
    left+=width
ax.set(xlim=(0,1),xlabel='Probability',title='The data reduce the prior odds of threshold-related compounding')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x,pos:f'{x:.0%}'))
ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,-.48),fontsize=10)
finish(fig,'03-recovered-regime-table')
''')
md(r'''
### How the data change the odds

For acceleration $A$ and the stated alternative $L$, Bayes' rule gives

$$\frac{P(A\mid D)}{P(L\mid D)}=
\underbrace{\frac{p(D\mid A)}{p(D\mid L)}}_{\mathrm{BF}_{A,L}}
\frac{P(A)}{P(L)}.$$

The threshold model's Bayes factor is 0.509, or about 1.96:1 against threshold-related compounding. It takes a $2/3$ prior probability to 50.4%. A 50% prior gives 33.7%, with the same conditional mixtures of models. The curve shows how the posterior depends on the starting probability.
''')
code('''
prior=np.linspace(.001,.999,400)
post=structural_bf*prior/(1-prior+structural_bf*prior)
fig,ax=plt.subplots(figsize=(7.6,4.1),layout='constrained')
ax.plot(prior,prior,ls='--',color=COL['gray'],label='No update')
ax.plot(prior,post,lw=2.5,color=COL['teal'],label=f'Observed update: BF = {structural_bf:.3f}')
for p in [.5,2/3]:
    q=structural_bf*p/(1-p+structural_bf*p)
    ax.scatter([p],[q],color=COL['teal'],s=50,zorder=4)
    ax.annotate(f'{p:.1%} → {q:.1%}',(p,q),xytext=(8,-22),textcoords='offset points',fontsize=10)
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Prior probability of threshold compounding',ylabel='Posterior probability',title='The same evidence, different starting beliefs')
for axis in (ax.xaxis,ax.yaxis): axis.set_major_formatter(plt.FuncFormatter(lambda x,pos:f'{x:.0%}'))
ax.legend(loc='upper left',fontsize=10)
finish(fig,'04-prior-posterior-update')
''')
md(r'''
## 4. Trend estimates allowing one slope change

The null has two connected straight segments, with a break at 7 October 2025. The alternative allows the slope after that break to keep changing. Let $s=t-t_b$ be years since the break and $h=\max(s,0)$. The mean score is

$$m(t)=a+b\min(s,0)+v\phi_\rho(h),\qquad
\phi_\rho(h)=\begin{cases}(e^{\rho h}-1)/\rho,&\rho\ne0,\\h,&\rho=0.\end{cases}$$

The score at the break is $a$. The slope changes from $b$ before the break to $v>0$ immediately afterward, then evolves as $v e^{\rho h}$. Thus $\rho=0$ gives constant post-break pace, $\rho>0$ gives acceleration, and $\rho<0$ gives deceleration. The null allows $b$ and $v$ to differ.

This regression assumes independent Gaussian score errors. Its Bayesian comparison integrates over the following priors:

- $\sigma^2\sim\mathrm{InverseGamma}(2,100)$;
- $a\mid\sigma\sim N(100,(10\sigma)^2)$ and $b\mid\sigma\sim N(20,(2\sigma)^2)$;
- $v\sim\mathrm{HalfNormal}(30)$, in score points per year;
- $\rho\sim N(0,(\log2)^2)$, in inverse years, restricted to the positive half for acceleration and the negative half for deceleration.

The constant-pace model fixes $\rho=0$. The two-model comparison gives acceleration and constant pace equal prior weight. The three-model comparison assigns 50% to constant pace and 25% each to acceleration and deceleration.
''')
code('''
base_table=pd.DataFrame([{'Sample':LABELS[name],**row} for name,row in BASE.items()])
table(base_table[['Sample','n','BF_accel_linear','P_accel_pair','P_accel']].rename(columns={
    'n':'Observations','rho':'Fitted ρ / year','BF_accel_linear':'BF A/L','P_accel_pair':'P(A), A/L only',
    'P_accel':'P(A), three states','p_one_sided':'One-sided p','p_two_sided':'Two-sided p'}),
    {'Observations':'{:.0f}','Fitted ρ / year':'{:+.3f}','BF A/L':'{:.3f}','P(A), A/L only':'{:.1%}',
     'P(A), three states':'{:.1%}','One-sided p':'{:.3f}','Two-sided p':'{:.3f}'},
    'A/L-only probabilities use equal prior odds. Three-state probabilities use 50% linear, 25% accelerating, 25% decelerating.')
''')
code('''
fig,axes=plt.subplots(1,2,figsize=(11,4.2),sharey=True,layout='constrained')
for ax,name in zip(axes,['november','metr']):
    d=DATA[name]; grid=pd.Series(pd.date_range(d.release.min(),d.release.max(),periods=250))
    s=legacy_likelihood.years(grid)
    ax.scatter(d.release,d.eci,s=30,color=COL['ink'],zorder=3,label='Observed scores')
    for f,label,color,style in zip(FITS[name],['Constant post-break pace','Unrestricted curved fit'],[COL['orange'],COL['blue']],['-','--']):
        ax.plot(grid,legacy_likelihood.predict(f,s),label=label,color=color,ls=style,lw=2)
    ax.axvline(pd.Timestamp('2025-10-07'),color=COL['gray'],ls=':',lw=1)
    ax.set(title=('Public ECI' if name=='november' else 'METR AECI')+f" · one-sided p = {BASE[name]['p_one_sided']:.3f}",xlabel='Public release date' if name=='november' else 'Internal availability date')
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
axes[0].set_ylabel('ECI')
axes[0].legend(fontsize=9,loc='upper left')
finish(fig,'05-independent-error-fits')
''')
md(r'''
### One-sided p-values

We test $\rho=0$ against $\rho>0$. Let $\mathrm{RSS}_0$ and $\mathrm{RSS}_1$ be residual sums of squares under constant pace and the unrestricted curved fit. The signed likelihood statistic and its one-sided p-value are

$$D=n\log(\mathrm{RSS}_0/\mathrm{RSS}_1),\qquad
r=\operatorname{sign}(\widehat\rho)\sqrt D,\qquad p_+=1-\Phi(r).$$

A negative curvature estimate gives a large acceleration p-value. The two-sided test instead uses the approximate $\chi^2_1$ distribution of $D$ and detects curvature in either direction. For November public ECI, its $p\approx0.046$ reflects deceleration; the one-sided acceleration p-value is about 0.977. Both tests use first-order asymptotic approximations. Comparisons across samples and score calibrations are exploratory, without a multiple-testing adjustment.
''')
code('''
table(base_table[['Sample','n','rho','p_one_sided','p_two_sided']].rename(columns={
    'n':'Observations','rho':'Fitted ρ / year','p_one_sided':'One-sided p','p_two_sided':'Two-sided p'}),
    {'Observations':'{:.0f}','Fitted ρ / year':'{:+.3f}','One-sided p':'{:.3f}','Two-sided p':'{:.3f}'},
    'Null: one fixed change between constant slopes. The directional alternative is continuing post-break acceleration.')
''')
md(r'''
## 5. An SDE model of persistent shocks

Research breakthroughs can affect all subsequent scores. A stochastic differential equation allows those shocks to accumulate. We use the Gaussian time-change model and transition-density likelihood described in [Erdil, Besiroglu and Ho, §§4.3.1 and 4.4](https://arxiv.org/abs/2405.10494), applied to an ECI time trend.

The mean has the same break as the regression. With $W_t$ denoting standard Brownian motion,

$$dE_t=\begin{cases}
b\,dt+\sigma\,dW_t,&s<0,\\
v e^{\rho s}\,dt+\sigma e^{\rho s/2}\,dW_t,&s\ge0.
\end{cases}$$

After the break, expected progress and cumulative shock variance follow the same clock $\phi_\rho(h)$. An alternative specification holds the diffusion coefficient at $\sigma$ while retaining the same drift. This comparison matters because changing shock variance can affect the estimated acceleration.

For an observation interval, write $u_i=\Delta\min(s_i,0)$ and $z_i(\rho)=\Delta\phi_\rho(\max(s_i,0))$. The exact distribution of its score change is

$$\Delta E_i\mid\theta\sim N\!\left(bu_i+vz_i(\rho),\;\sigma^2[u_i+z_i(\rho)]\right).$$

The constant-diffusion specification uses $\sigma^2\Delta t_i$ for the variance. These transitions handle unequal intervals and intervals crossing the break directly. Conditioning on the first score leaves 11 transitions for public ECI and 15 for METR's AECI. This is a model of score trends; the paper's input-based Jones parameters and Feller specification are not estimated here.
''')
md(r'''
### Priors and inference

The SDE priors are $b,v\sim\mathrm{HalfNormal}(30)$ score points/year, $\sigma\sim\mathrm{HalfNormal}(10)$ score points/$\sqrt{\mathrm{year}}$, and $\rho\sim N(0,(\log2)^2)$ per year. The constant-pace model fixes $\rho=0$. The drift and noise priors differ from the regression, so changes in posterior probabilities reflect both the likelihood and the priors.

SciPy evaluates the Gaussian transitions. dynesty integrates the likelihood against the priors using two independent runs per fit, with 800 live points for public ECI and 4,000 for METR AECI. The remaining-log-evidence tolerance is 0.025. Independent SciPy quadrature checks the Bayes factors.

If the unrestricted curved model has marginal likelihood $Z_C$ and posterior positive mass $q$, its acceleration and deceleration components have $Z_A=2qZ_C$ and $Z_D=2(1-q)Z_C$. The factor of two accounts for restricting the symmetric prior to one sign. Comparing these with the constant-pace likelihood $Z_L$ gives the model probabilities.
''')
code('''
sde_table=SDE[['vintage','noise','BF_accel_linear','P_accel_pair','P_accel']].copy()
sde_table['vintage']=sde_table.vintage.map({'november':'Public ECI: November','october':'Public ECI: October','metr':'METR AECI'})
sde_table['noise']=sde_table.noise.map({'clock':'Time-changed diffusion','constant':'Constant diffusion'})
sde_table.columns=['Scores','Noise model','BF A/L','P(A), A/L only','P(A), three states']
table(sde_table,{'BF A/L':'{:.2f}','P(A), A/L only':'{:.1%}','P(A), three states':'{:.1%}',
    'P(ρ>0), signed model':'{:.1%}','One-sided p':'{:.3f}'},
    'A/L-only: 50:50 prior odds. Three states: 50% linear, 25% accelerating, 25% decelerating. Both comparisons allow one fixed initial slope change; the alternative adds continuing acceleration.')
''')
code('''
def posterior(vintage='november',noise='clock',kind='signed'):
    z=np.load(ROOT / f'results/sde/{vintage}-{noise}-{kind}.npz',allow_pickle=False)
    return {'samples':z['samples'],'weights':z['weights']}
fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
rho_grid=np.linspace(-2.3,2.3,350)
for ax,vintage in zip(axes,['november','october','metr']):
    ax.plot(rho_grid,norm.pdf(rho_grid,scale=np.log(2)),ls='--',color=COL['gray'],label='Prior')
    for noise,color in [('clock',COL['teal']),('constant',COL['purple'])]:
        p=posterior(vintage,noise)
        kde=gaussian_kde(p['samples'][:,3],weights=p['weights'])
        ax.plot(rho_grid,kde(rho_grid),lw=2.5,color=color,label='Time-changed' if noise=='clock' else 'Constant diffusion')
    ax.axvline(0,color=COL['ink'],ls=':',lw=1)
    ax.set(title={'november':'Public ECI: November','october':'Public ECI: October','metr':'METR AECI'}[vintage],xlabel='Compounding rate of ECI pace, ρ / year',ylabel='Posterior density')
    ax.text(.98,.94,'Acceleration →',ha='right',transform=ax.transAxes,color=COL['gray'],fontsize=9)
axes[0].legend(fontsize=9,loc='upper left')
finish(fig,'06-sde-rate-posteriors')
''')
md(r'''
The density curves condition on the unrestricted curved model. The three-model probabilities also allow a point mass at $\rho=0$. The annual multiplier $e^\rho$ translates curvature into the change in pace after one year: a value of 1.5 means 50% more score points per year.
''')
code('''
effects=SDE[['vintage','noise','rho_posterior_median','rho_posterior_low','rho_posterior_high','rho','rho_ci_low','rho_ci_high']].copy()
effects['vintage']=effects.vintage.map({'november':'Public ECI: November','october':'Public ECI: October','metr':'METR AECI'})
effects['noise']=effects.noise.map({'clock':'Time-changed','constant':'Constant'})
effects['Bayesian 95% interval']=effects.apply(lambda r:f'[{r.rho_posterior_low:+.2f}, {r.rho_posterior_high:+.2f}]',axis=1)
effects['Approx. profile 95% interval']=effects.apply(lambda r:f'[{r.rho_ci_low:+.2f}, {r.rho_ci_high:+.2f}]',axis=1)
effects['Median annual pace multiplier']=np.exp(effects.rho_posterior_median)
effects=effects.rename(columns={'vintage':'Scores','noise':'Diffusion','rho_posterior_median':'Posterior median ρ','rho':'MLE ρ'})
table(effects[['Scores','Diffusion','Posterior median ρ','Bayesian 95% interval','Median annual pace multiplier']],
      {'Posterior median ρ':'{:+.2f}','Median annual pace multiplier':'{:.2f}×','MLE ρ':'{:+.2f}'},
      'Bayesian intervals are equal-tailed and conditional on the unrestricted curved model. Rates are per year.')
display(Markdown('### SDE p-values and estimated curvature'))
effects['One-sided p']=SDE.p_one_sided
table(effects[['Scores','Diffusion','MLE ρ','Approx. profile 95% interval','One-sided p']],
      {'MLE ρ':'{:+.2f}','One-sided p':'{:.3f}'},
      'Null: one fixed change between constant slopes. Profile intervals and signed-root p-values are asymptotic, conditional on the SDE model.')
''')
md(r'''
## 6. Sensitivity to the priors

A wider acceleration prior puts more weight on rapidly bending paths and can lower the average likelihood of that model. We halve and double each prior scale, holding the other choices fixed. The calculation reweights posterior draws and both marginal likelihoods. The effective sample size indicates how many draws carry substantial weight after reweighting.
''')
code('''
scenarios=[('Baseline',1.,1.,1.),('Narrower ρ prior',.5,1.,1.),('Wider ρ prior',2.,1.,1.),
           ('Lower diffusion scale',1.,.5,1.),('Higher diffusion scale',1.,2.,1.),
           ('Lower pace scale',1.,1.,.5),('Higher pace scale',1.,1.,2.)]
def reweight_prior(p,rho_scale,noise_scale,pace_scale,curved_model):
    x=p['samples']; ratio=np.zeros(len(x))
    for j,old,new in [(0,30.,30*pace_scale),(1,30.,30*pace_scale),(2,10.,10*noise_scale)]:
        ratio+=norm.logpdf(x[:,j],scale=new)-norm.logpdf(x[:,j],scale=old)
    if curved_model:
        ratio+=norm.logpdf(x[:,3],scale=np.log(2)*rho_scale)-norm.logpdf(x[:,3],scale=np.log(2))
    lw=np.log(p['weights'],out=np.full_like(p['weights'],-np.inf),where=p['weights']>0)+ratio
    increment=logsumexp(lw); w=np.exp(lw-increment)
    return increment,w,1/(w@w)
sensitivity=[]
for name in ['november','metr']:
    null=posterior(name,kind='linear'); curved=posterior(name)
    central=SDE[(SDE.vintage==name)&(SDE.noise=='clock')].iloc[0]
    for label,rs,ns,ps in scenarios:
        dz0,w0,ess0=reweight_prior(null,rs,ns,ps,False)
        dz1,w1,ess1=reweight_prior(curved,rs,ns,ps,True)
        q=w1[curved['samples'][:,3]>0].sum()
        la=central.logZ_signed+dz1+np.log(2*q)
        ll=central.logZ_linear+dz0
        ld=central.logZ_signed+dz1+np.log(2*(1-q))
        bf=np.exp(la-ll)
        pa=np.exp(la+np.log(.25)-logsumexp([ll+np.log(.5),la+np.log(.25),ld+np.log(.25)]))
        sensitivity.append([name,label,bf,bf/(1+bf),pa,min(ess0,ess1)])
sensitivity=pd.DataFrame(sensitivity,columns=['Sample','Prior choice','BF A/L','P(A), A/L only','P(A), three states','Minimum weighted ESS'])
assert sensitivity['Minimum weighted ESS'].min()>500, 'Refit low-overlap prior scenarios.'
sensitivity.to_csv(ROOT/'results/prior-sensitivity.csv',index=False)
for name in ['november','metr']:
    display(Markdown('### '+('Public ECI' if name=='november' else 'METR AECI')))
    table(sensitivity[sensitivity.Sample.eq(name)].drop(columns='Sample'),{'BF A/L':'{:.2f}','P(A), A/L only':'{:.1%}','P(A), three states':'{:.1%}','Minimum weighted ESS':'{:.0f}'})
''')
md('''
### Precision of the METR chart readings

We perturb each marker center independently by up to two pixels in each direction and repeat the primary SDE comparison. The closest late snapshots are about three days apart, making the SDE sensitive to small date shifts. These ranges describe chart-reading sensitivity, not confidence intervals for the underlying scores.
''')
code('''
precision_check=json.loads((ROOT/'results/chart-precision.json').read_text())
for path,key in [('results/sde-comparisons.csv','fit_sha256'),('scripts/check_chart_precision.py','script_sha256')]:
    assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==precision_check[key], 'Rerun scripts/check_chart_precision.py.'
precision=pd.read_csv(ROOT/'results/chart-precision.csv')
precision_rows=[]
for key,label in [('BF_accel_linear','Bayes factor A/L'),('P_accel_pair','Posterior P(A), A/L only'),('p_one_sided','One-sided p')]:
    central=SDE.query("vintage=='metr' and noise=='clock'").iloc[0][key]
    fmt=lambda v:f'{v:.1%}' if key=='P_accel_pair' else f'{v:.3f}'
    precision_rows.append([label,fmt(central),fmt(precision[key].min())+' to '+fmt(precision[key].max())])
table(pd.DataFrame(precision_rows,columns=['Measure','Original readings','Range across 64 perturbations']))
''')
md(r'''
## 7. Model checks

The predictive bands show paths simulated at the observed dates, starting from the first score. The outer band includes process noise and parameter uncertainty; the inner band covers uncertainty in the expected path under the unrestricted curved model. They assess fit to the observed history.
''')
code('''
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for ax,name in zip(axes,['november','metr']):
    d=DATA[name]; p=posterior(name)
    paths,means=sde.simulate_paths(d,p,'clock',n=3000,seed=SEED)
    q=np.quantile(paths,[.05,.5,.95],axis=0)
    m=np.quantile(means,[.05,.5,.95],axis=0)
    ax.fill_between(d.release,q[0],q[2],color=COL['teal'],alpha=.14,label='90% simulated-path interval')
    ax.fill_between(d.release,m[0],m[2],color=COL['teal'],alpha=.30,label='90% expected-path interval')
    ax.plot(d.release,m[1],color=COL['teal'],lw=2,label='Median expected path')
    ax.scatter(d.release,d.eci,color=COL['ink'],s=26,zorder=4,label='Observed scores')
    ax.axvline(pd.Timestamp('2025-10-07'),ls=':',color=COL['gray'])
    ax.set(title='Public ECI' if name=='november' else 'METR AECI',ylabel='ECI' if name=='november' else 'AECI',xlabel='Public release date' if name=='november' else 'Internal availability date')
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
axes[0].legend(fontsize=8,loc='upper left')
finish(fig,'07-sde-predictive-check')
''')

md(r'''
Standardized score changes show the deviations left by the fitted transition model. The normal quantile plots help reveal departures from Gaussian shocks. The samples are too small for these plots to establish that the assumptions hold.
''')
code('''
fig,axes=plt.subplots(2,2,figsize=(11,6.8),layout='constrained')
for row,name in enumerate(['november','metr']):
    d=DATA[name]
    freq,null_mle,mle=sde.fit_likelihood(d,'clock')
    t=sde.years(d.release)
    pre,post,w=sde.clock_parts(t,mle['rho'],'clock')
    innov=(np.diff(d.eci)-mle['b']*pre-mle['v']*post)/(mle['sigma']*np.sqrt(w))
    left,right=axes[row]
    label='Public ECI' if name=='november' else 'METR AECI'
    left.scatter(d.release.iloc[1:],innov,color=COL['teal'],s=32)
    left.axhline(0,color=COL['gray'],lw=1)
    left.set(title=label+': standardized score changes',xlabel='Ending observation date',ylabel='Innovation / fitted SD')
    left.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,7]))
    left.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    (osm,osr),(slope,intercept,r)=probplot(innov,dist='norm')
    right.scatter(osm,osr,color=COL['teal'],s=32)
    right.plot(osm,intercept+slope*osm,color=COL['gray'],ls='--')
    right.set(title=label+': normal quantile plot',xlabel='Theoretical normal quantile',ylabel='Ordered standardized innovation')
finish(fig,'08-innovation-diagnostics')
''')

md(r'''
### Numerical integration

Independent SciPy quadrature and dynesty give similar Bayes factors. Their agreement checks numerical integration, separately from the choice of statistical model.
''')
code('''
diag=json.loads((ROOT/'results/sde-diagnostics.json').read_text())
check=json.loads((ROOT/'results/sde-quadrature-check.json').read_text())
rows=[]
for r in check:
    nested=SDE[(SDE.vintage==r['vintage'])&(SDE.noise==r['noise'])]
    nested=nested.iloc[0]
    rows.append([{'november':'Public ECI','metr':'METR AECI'}[r['vintage']],r['noise'],nested.BF_accel_linear,r['BF_accel_linear'],r['logBF_relative_se'],nested.posterior_ESS])
table(pd.DataFrame(rows,columns=['Data','Diffusion','dynesty BF A/L','SciPy quadrature BF A/L','Quadrature relative SE','Posterior weighted ESS']),
      {'dynesty BF A/L':'{:.3f}','SciPy quadrature BF A/L':'{:.3f}','Quadrature relative SE':'{:.2%}','Posterior weighted ESS':'{:.0f}'})
''')
md(r'''
## References

- Jones, C. I. (1995). [R&D-Based Models of Economic Growth](https://web.stanford.edu/~chadj/JonesJPE95.pdf). *Journal of Political Economy*, 103(4), 759-784.
- Erdil, E., Besiroglu, T., and Ho, A. (2024). [Estimating Idea Production: A Methodological Survey](https://arxiv.org/abs/2405.10494). The SDE analysis applies the time-change and transition-likelihood methods in §§4.3.1 and 4.4.
- METR. [Independent Assessment of AI R&D Acceleration at Anthropic](https://metr.org/blog/2026-11-05-anthropic-ai-rd-acceleration-assessment/). Source of the AECI chart and its internal-availability dates.
- Epoch AI. [Epoch Capabilities Index](https://epoch.ai/eci). Source of public ECI scores.
- Davison, Hinkley and Young (2003). [Recent Developments in Bootstrap Methodology](https://www.math.wustl.edu/~kuffner/AlastairYoung/DavisonHinkleyYoung2003.pdf). Signed likelihood-root approximation.
- Speagle (2020). [dynesty: a dynamic nested sampling package for estimating Bayesian posteriors and evidences](https://doi.org/10.1093/mnras/staa278).

[Data definitions](data/README.md) · [Run the analysis](README.md#run-the-analysis) · [Software attribution](docs/ATTRIBUTION.md)
''')
nb=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'title':"Is Anthropic's capability growth accelerating?"})
nbf.validate(nb)
nbf.write(nb,ROOT/'metr_eci_growth.ipynb')
print(f'Built {len(cells)} cells.')
