# Homework Reflections 9–12
**Calvin Baker · DX702 — Experimental Design and Causality**

Written answers are limited to three paragraphs per assigned reflection. Week 10 is skipped as instructed. All data below are simulated; no supplied CSVs are needed. Run cells in order with Python 3 and NumPy, pandas, SciPy, statsmodels, Matplotlib, and IPython. Fixed seeds make the results reproducible.

## Homework Reflection 9 — Standard errors

**1. Heteroskedasticity.** I generate 2,000 independent datasets of 500 observations using X ~ N(0,1) and Y = 1 + 2X + (0.2 + X²)ε, where ε ~ N(0,1) independently. The empirical SD of the estimated X coefficient is **0.18170**, versus mean conventional OLS SE **0.08202** and mean HC3 SE **0.17624**. A pairs bootstrap with 1,500 resamples of a separate prespecified dataset gives **0.17033**. Conventional OLS substantially understates uncertainty because the outcome noise is largest at influential, extreme X values; HC3 and pairs resampling allow heterogeneous noise. I independently verify the ordinary OLS coefficient and SE against scipy.stats.linregress, a similar regression implementation allowed by the question. The bootstrap is conditional on one observed sample, whereas the full simulation generates fresh samples, so exact equality is not expected.

**2. Correlated errors.** I generate independent groups of 50 observations each, using X = a group predictor + 0.5 times individual noise and Y = 1 + 2X + √0.95 times a group shock + √0.05 times individual noise; all predictor and outcome-shock draws are independent. Within-group error correlation is 0.95. With 8 groups (400 rows), 2,000 full-DGP trials give slope SD **0.29607**, compared with mean OLS SE **0.04340**. Resampling individual rows from a separate dataset gives SE **0.02710**, while resampling whole groups gives **0.19337**. Row resampling destroys the dependence, so it substantially understates uncertainty; group resampling preserves it, but only eight independent groups provide limited information about the distribution of group shocks.

**3. More independent data.** At 200 groups (10,000 rows), the full-DGP SD is **0.05624**, mean OLS SE is **0.00895**, and the separate-sample row and group bootstrap SEs are **0.00985** and **0.06146**. Repeating the group bootstrap on 100 new source datasets shows its finite-sample variability directly. A large dataset helps when it supplies many independent groups and the bootstrap respects the dependence; more rows in the same few groups or more bootstrap resamples do not repair an inappropriate row bootstrap. These results demonstrate both the mismatch with ordinary OLS and the difference between bootstrap uncertainty from limited data and repeated simulation of the full generating process.


```python
from pathlib import Path
import platform
import importlib.metadata
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
from IPython.display import display

pd.set_option('display.precision', 5)
plt.rcParams.update({'figure.figsize': (9, 4.8), 'figure.dpi': 110,
                     'font.size': 11, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True,
                     'grid.alpha': 0.2, 'axes.axisbelow': True})
BLUE, GOLD, DARK = '#2563EB', '#B7791F', '#374151'
R, B = 2000, 1500

def ols(x, y):
    x, y = np.asarray(x), np.asarray(y)
    xc = x - x.mean()
    sxx = xc @ xc
    slope = xc @ (y - y.mean()) / sxx
    intercept = y.mean() - slope * x.mean()
    residual = y - intercept - slope*x
    conventional = np.sqrt((residual @ residual)/(len(x)-2)/sxx)
    leverage = 1/len(x) + xc**2/sxx
    hc3 = np.sqrt(np.sum((xc*residual/(1-leverage))**2))/sxx
    return slope, conventional, hc3

def pairs_bootstrap(x, y, rng, draws=B):
    slopes = []
    for start in range(0, draws, 100):
        idx = rng.integers(0, len(x), size=(min(100, draws-start), len(x)))
        xb, yb = x[idx], y[idx]
        xc, yc = xb-xb.mean(axis=1, keepdims=True), yb-yb.mean(axis=1, keepdims=True)
        slopes.extend(np.sum(xc*yc,axis=1)/np.sum(xc**2,axis=1))
    return np.std(slopes, ddof=1)
```


```python
def hetero_data(rng, n=500):
    x = rng.normal(size=n)
    error = (0.2 + x**2)*rng.normal(size=n)
    return x, 1+2*x+error

rng = np.random.default_rng(9001)
hetero_trials = np.array([ols(*hetero_data(rng)) for _ in range(R)])
xh, yh = hetero_data(np.random.default_rng(9002))
check = stats.linregress(xh, yh)
np.testing.assert_allclose(ols(xh, yh)[:2], [check.slope, check.stderr], rtol=1e-10)
hetero_boot = pairs_bootstrap(xh, yh, np.random.default_rng(9003))
hetero_sd = hetero_trials[:,0].std(ddof=1)
hetero_summary = pd.DataFrame({
    'Method': ['Full DGP: empirical slope SD', 'Mean conventional OLS SE',
               'Mean HC3 robust SE', 'Pairs bootstrap SE: one sample'],
    'Uncertainty': [hetero_sd, hetero_trials[:,1].mean(),
                    hetero_trials[:,2].mean(), hetero_boot]})
hetero_summary['Ratio to empirical SD'] = hetero_summary.Uncertainty/hetero_sd
display(hetero_summary)
# E[X²(0.2+X²)²] = .04 + .4*3 + 15 = 16.24.
print('Large-sample theoretical SD:', np.sqrt(16.24/500))
print('Monte Carlo SD approximate SE:', hetero_sd/np.sqrt(2*(R-1)))
print('Independent scipy OLS coefficient and SE verification passed.')
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Method</th>
      <th>Uncertainty</th>
      <th>Ratio to empirical SD</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Full DGP: empirical slope SD</td>
      <td>0.18170</td>
      <td>1.00000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Mean conventional OLS SE</td>
      <td>0.08202</td>
      <td>0.45138</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Mean HC3 robust SE</td>
      <td>0.17624</td>
      <td>0.96994</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Pairs bootstrap SE: one sample</td>
      <td>0.17033</td>
      <td>0.93745</td>
    </tr>
  </tbody>
</table>
</div>


    Large-sample theoretical SD: 0.18022208521710095
    Monte Carlo SD approximate SE: 0.0028736189194063615
    Independent scipy OLS coefficient and SE verification passed.



```python
fig, axes = plt.subplots(1,2,figsize=(12,4.8))
residual_h = yh-yh.mean()-ols(xh,yh)[0]*(xh-xh.mean())
axes[0].scatter(xh,residual_h,s=13,alpha=0.55,color=BLUE)
axes[0].set(title='Residual spread grows with |X|',xlabel='X',ylabel='OLS residual (outcome units)')
labels = ['Full DGP SD','OLS SE','HC3 SE','Pairs boot SE']
axes[1].bar(labels,hetero_summary.Uncertainty,color=[DARK,GOLD,BLUE,BLUE])
axes[1].set(title='Slope uncertainty: 2,000 trials, n = 500',ylabel='Slope units',ylim=(0,None))
axes[1].tick_params(axis='x',labelsize=10)
fig.tight_layout()
plt.show()
```


    
![png](figures/reflections_9_12/reflections_9_12_5_0.png)
    



```python
def cluster_data(rng, groups, size=50, rho=0.95):
    x = rng.normal(size=(groups,1)) + 0.5*rng.normal(size=(groups,size))
    error = np.sqrt(rho)*rng.normal(size=(groups,1)) + np.sqrt(1-rho)*rng.normal(size=(groups,size))
    return x, 1+2*x+error

def group_bootstrap(x, y, rng, draws=B):
    g, m = x.shape
    sx, sy = x.sum(axis=1), y.sum(axis=1)
    sxx, sxy = (x*x).sum(axis=1), (x*y).sum(axis=1)
    idx = rng.integers(0,g,size=(draws,g))
    sumx, sumy = sx[idx].sum(axis=1), sy[idx].sum(axis=1)
    numerator = sxy[idx].sum(axis=1)-sumx*sumy/(g*m)
    denominator = sxx[idx].sum(axis=1)-sumx**2/(g*m)
    return np.std(numerator/denominator,ddof=1)

rng = np.random.default_rng(9010)
cluster_trials, summaries, examples = {}, [], {}
for groups in [8,200]:
    trials = np.empty((R,3))
    for r in range(R):
        x,y = cluster_data(rng,groups)
        trials[r] = ols(x.ravel(),y.ravel())
    cluster_trials[groups] = trials
    x,y = cluster_data(np.random.default_rng(9100+groups),groups)
    examples[groups] = (x,y)
    empirical = trials[:,0].std(ddof=1)
    row_se = pairs_bootstrap(x.ravel(),y.ravel(),np.random.default_rng(9200+groups))
    group_se = group_bootstrap(x,y,np.random.default_rng(9300+groups))
    summaries.append({'Groups':groups,'Rows':x.size,'Mean slope':trials[:,0].mean(),
                      'Full DGP SD':empirical,'Mean OLS SE':trials[:,1].mean(),
                      'Row bootstrap SE':row_se,'Group bootstrap SE':group_se,
                      'Group boot / DGP SD':group_se/empirical})
cluster_summary = pd.DataFrame(summaries)
display(cluster_summary)
# Check an exact whole-group refit against sufficient statistics.
x,y = examples[8]
idx = np.random.default_rng(999).integers(0,8,size=8)
xf,yf = x[idx].ravel(),y[idx].ravel()
slope_sums = ((x[idx]*y[idx]).sum()-xf.sum()*yf.sum()/len(xf))/((x[idx]**2).sum()-xf.sum()**2/len(xf))
np.testing.assert_allclose(slope_sums,stats.linregress(xf,yf).slope)
print('Exact group-resampling refit verified against scipy.')
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Groups</th>
      <th>Rows</th>
      <th>Mean slope</th>
      <th>Full DGP SD</th>
      <th>Mean OLS SE</th>
      <th>Row bootstrap SE</th>
      <th>Group bootstrap SE</th>
      <th>Group boot / DGP SD</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>8</td>
      <td>400</td>
      <td>1.99998</td>
      <td>0.29607</td>
      <td>0.04340</td>
      <td>0.02710</td>
      <td>0.19337</td>
      <td>0.65310</td>
    </tr>
    <tr>
      <th>1</th>
      <td>200</td>
      <td>10000</td>
      <td>2.00112</td>
      <td>0.05624</td>
      <td>0.00895</td>
      <td>0.00985</td>
      <td>0.06146</td>
      <td>1.09279</td>
    </tr>
  </tbody>
</table>
</div>


    Exact group-resampling refit verified against scipy.



```python
rng = np.random.default_rng(9400)
bootstrap_ratios = {}
for groups in [8,200]:
    reference_sd = cluster_summary.set_index('Groups').loc[groups,'Full DGP SD']
    ratios = []
    for sample in range(100):
        x,y = cluster_data(rng,groups)
        ratios.append(group_bootstrap(x,y,rng)/reference_sd)
    bootstrap_ratios[groups] = np.array(ratios)
ratio_summary = pd.DataFrame([
    {'Groups':g, 'Median ratio':np.median(v), '10th percentile':np.quantile(v,.1),
     '90th percentile':np.quantile(v,.9)} for g,v in bootstrap_ratios.items()])
display(ratio_summary)
fig,axes = plt.subplots(1,2,figsize=(12,4.8))
for index,row in cluster_summary.iterrows():
    vals = row[['Full DGP SD','Mean OLS SE','Row bootstrap SE','Group bootstrap SE']].to_numpy(dtype=float)
    axes[0].bar(np.arange(4)+(index-0.5)*0.36, vals, width=0.36,
                color=[BLUE,GOLD][index],label=f"{int(row.Groups)} groups")
axes[0].set(xticks=range(4),xticklabels=['Full DGP SD','OLS SE','Row boot SE','Group boot SE'],
            title='Error correlation = 0.95 within each group',ylabel='Slope units',ylim=(0,None))
axes[0].tick_params(axis='x',labelsize=9)
axes[0].legend(frameon=False)
axes[1].boxplot([bootstrap_ratios[8],bootstrap_ratios[200]],tick_labels=['8 groups','200 groups'],
                showfliers=True, medianprops={'color': DARK, 'linewidth': 1.5})
axes[1].axhline(1,color=DARK,linestyle='--',label='Bootstrap SE = full DGP SD')
axes[1].set(title='Group bootstrap accuracy across 100 samples',ylabel='Group bootstrap SE / full DGP SD',ylim=(0,None))
axes[1].legend(frameon=False,loc='upper right',fontsize=9)
fig.tight_layout()
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Groups</th>
      <th>Median ratio</th>
      <th>10th percentile</th>
      <th>90th percentile</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>8</td>
      <td>0.78118</td>
      <td>0.44700</td>
      <td>1.16149</td>
    </tr>
    <tr>
      <th>1</th>
      <td>200</td>
      <td>0.98194</td>
      <td>0.85756</td>
      <td>1.06660</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](figures/reflections_9_12/reflections_9_12_7_1.png)
    



```python
print('Python:', platform.python_version())
for package in ['numpy','pandas','scipy','matplotlib','nbformat','nbclient']:
    print(package,importlib.metadata.version(package))
assert np.isfinite(hetero_trials).all()
assert all(np.isfinite(v).all() for v in cluster_trials.values())
assert all(np.isfinite(v).all() for v in bootstrap_ratios.values())
print('All simulation and bootstrap outputs are finite.')
```

    Python: 3.13.5
    numpy 2.4.1
    pandas 3.0.0


    scipy 1.17.0
    matplotlib 3.10.8
    nbformat 5.10.4
    nbclient 0.10.4
    All simulation and bootstrap outputs are finite.


## Homework Reflection 10 — Skipped

The assignment explicitly says to skip this reflection.

## Homework Reflection 11 — Event studies

### 1. Changes in value, slope, and curvature

I simulate 160 equally spaced observations with time t from −1 to 1 and an event at t = 0. The mean is 5 + 0.5t + 0.2t² + D(1 + 2t + 2t²), where D = 1(t ≥ 0), with independent N(0, 0.6²) errors. The event changes the value by 1, the slope by 2, and the second derivative by 4 (twice the quadratic coefficient). Model (a) includes the baseline quadratic trend and D; model (b) also includes D×t and D×t². I test no event with a two-sided test of D in (a) and a joint F-test that all three event coefficients are zero in (b). Time is centered at the event, so the full model's D coefficient represents the immediate jump.


```python
import statsmodels.api as sm
from scipy.stats import t as student_t, f as fisher_f

time11 = np.linspace(-1, 1, 160)
post11 = (time11 >= 0).astype(float)
baseline11 = np.c_[np.ones(len(time11)), time11, time11**2]
level_design = np.c_[baseline11, post11]
full_design = np.c_[baseline11, post11, post11*time11, post11*time11**2]
true_event_parameters = np.array([1., 2., 2.])
event_basis = np.c_[np.ones(len(time11)), time11, time11**2]
effect11 = post11*(event_basis @ true_event_parameters)
baseline_mean11 = 5 + .5*time11 + .2*time11**2
outcome11 = baseline_mean11 + effect11 + np.random.default_rng(11001).normal(0, .6, len(time11))
level_fit = sm.OLS(outcome11, level_design).fit()
full_fit = sm.OLS(outcome11, full_design).fit()
restriction = np.c_[np.zeros((3, 3)), np.eye(3)]
event_test = full_fit.f_test(restriction)
intervals11 = full_fit.conf_int()[3:]
display(pd.DataFrame({'Term': ['Value jump', 'Slope change', 'Quadratic change'],
    'Truth': true_event_parameters, 'Full-model estimate': full_fit.params[3:],
    '95% lower': intervals11[:,0], '95% upper': intervals11[:,1]}))
print(f'One-sample level-only event p: {level_fit.pvalues[3]:.6g}')
print(f'One-sample full-model joint event p: {float(event_test.pvalue):.6g}')

# Compare both methods on identical fresh datasets, under the null and alternative.
trials11 = 2000
noise11 = np.random.default_rng(11002).normal(0, .6, (len(time11), trials11))
comparison11 = []
for label, design in [('Level only', level_design), ('Value, slope, curvature', full_design)]:
    inverse = np.linalg.inv(design.T @ design)
    operator = np.linalg.pinv(design)
    df = len(time11)-design.shape[1]
    row = {'Model': label}
    for scenario, event in [('Null rejection rate', np.zeros(len(time11))),
                            ('Event detection rate', effect11)]:
        outcomes = baseline_mean11[:,None] + event[:,None] + noise11
        estimates = operator @ outcomes
        residuals = outcomes - design @ estimates
        variance = np.sum(residuals**2, axis=0)/df
        if label == 'Level only':
            statistic = estimates[3]/np.sqrt(variance*inverse[3,3])
            pvalues = 2*student_t.sf(np.abs(statistic), df)
        else:
            event_coefficients = estimates[3:]
            quadratic = np.einsum('ir,ij,jr->r', event_coefficients,
                                  np.linalg.inv(inverse[3:,3:]), event_coefficients)
            pvalues = fisher_f.sf(quadratic/(3*variance), 3, df)
        row[scenario] = np.mean(pvalues < .05)
        if scenario == 'Event detection rate':
            event_predictions = (np.ones((post11.sum().astype(int),1)) @ estimates[3:4]
                                 if label == 'Level only'
                                 else event_basis[post11==1] @ estimates[3:])
            row['Post-event effect RMSE'] = np.sqrt(np.mean(
                (event_predictions-effect11[post11==1,None])**2))
            row['Mean jump estimate'] = estimates[3].mean()
            row['Jump RMSE'] = np.sqrt(np.mean((estimates[3]-1)**2))
    comparison11.append(row)
comparison11 = pd.DataFrame(comparison11).set_index('Model')
display(comparison11)
print('Maximum Monte Carlo SE for a rate:', np.sqrt(.25/trials11))
# Verify the vectorized full-model fit and joint test against statsmodels.
test_y = baseline_mean11 + effect11 + noise11[:,0]
check_fit = sm.OLS(test_y, full_design).fit()
np.testing.assert_allclose(np.linalg.pinv(full_design) @ test_y, check_fit.params)
check_var = check_fit.mse_resid
check_beta = check_fit.params[3:]
check_cov = np.linalg.inv(full_design.T @ full_design)[3:,3:]
check_f = check_beta @ np.linalg.solve(check_cov, check_beta)/(3*check_var)
np.testing.assert_allclose(check_f, float(check_fit.f_test(restriction).fvalue))
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Term</th>
      <th>Truth</th>
      <th>Full-model estimate</th>
      <th>95% lower</th>
      <th>95% upper</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Value jump</td>
      <td>1.0</td>
      <td>1.38661</td>
      <td>0.88335</td>
      <td>1.88987</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Slope change</td>
      <td>2.0</td>
      <td>2.82251</td>
      <td>0.51240</td>
      <td>5.13263</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Quadratic change</td>
      <td>2.0</td>
      <td>2.95490</td>
      <td>0.73207</td>
      <td>5.17772</td>
    </tr>
  </tbody>
</table>
</div>


    One-sample level-only event p: 1.17576e-06
    One-sample full-model joint event p: 8.56262e-08



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Null rejection rate</th>
      <th>Event detection rate</th>
      <th>Post-event effect RMSE</th>
      <th>Mean jump estimate</th>
      <th>Jump RMSE</th>
    </tr>
    <tr>
      <th>Model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Level only</th>
      <td>0.045</td>
      <td>0.9355</td>
      <td>2.34435</td>
      <td>0.66138</td>
      <td>0.38626</td>
    </tr>
    <tr>
      <th>Value, slope, curvature</th>
      <td>0.053</td>
      <td>0.9415</td>
      <td>1.05679</td>
      <td>0.99516</td>
      <td>0.27868</td>
    </tr>
  </tbody>
</table>
</div>


    Maximum Monte Carlo SE for a rate: 0.011180339887498949


Across 2,000 fresh datasets, the level-only model detects the event in 93.5% of trials and the full model in 94.2%; their no-event rejection rates are 4.5% and 5.3%, respectively. The full model's post-event effect RMSE is 1.057, versus 2.344 for the level-only model, and its mean immediate-jump estimate is 0.995, versus 0.661 (truth = 1). The detection rates are similar; the main improvement here is effect accuracy. A single sample can still give an inaccurate effect curve because extrapolating the pre-event quadratic trend is uncertain. Here “better” means detecting the actual event while controlling false positives under the simulated null and recovering its changing effect. The level-only specification cannot represent the evolving impact; its D coefficient need not equal the immediate jump. Under the alternative it is misspecified, so its rejection frequency describes this procedure rather than a correctly specified test of all event effects. The full model is better suited to this DGP, but adds parameters and need not win when the true effect is only a level change. These comparisons assume the quadratic baseline is correct and errors are independent.


```python
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].scatter(time11, outcome11, s=12, alpha=.45, color=DARK, label='Simulated observations')
for mask in [time11 < 0, time11 >= 0]:
    axes[0].plot(time11[mask], (baseline_mean11+effect11)[mask], color=DARK,
                 label='True mean' if mask[0] else None)
    axes[0].plot(time11[mask], level_fit.fittedvalues[mask], color=GOLD, linestyle='--',
                 label='Level only' if mask[0] else None)
    axes[0].plot(time11[mask], full_fit.fittedvalues[mask], color=BLUE, linestyle=':',
                 label='Value, slope, curvature' if mask[0] else None)
axes[0].axvline(0, color=DARK, alpha=.4)
axes[0].set(title='Week 11: fitted trends around the event', xlabel='Time relative to event', ylabel='Outcome')
axes[0].legend(frameon=False, fontsize=9)
mask = time11 >= 0
axes[1].plot(time11[mask], effect11[mask], color=DARK, label='True event effect')
axes[1].plot(time11[mask], np.repeat(level_fit.params[3], mask.sum()), color=GOLD,
             linestyle='--', label='Level-only effect')
axes[1].plot(time11[mask], event_basis[mask] @ full_fit.params[3:], color=BLUE,
             linestyle=':', label='Full-model effect')
axes[1].set(title='Estimated effect relative to baseline trend', xlabel='Time since event', ylabel='Event effect')
axes[1].legend(frameon=False, fontsize=9)
fig.tight_layout()
plt.show()
```


    
![png](figures/reflections_9_12/reflections_9_12_13_0.png)
    


### 2. Three groups with different baselines

I give groups A, B, and C baseline values 5, 10, and 15, a shared slope 0.3, and the same event jump of 2 at t = 0; there are 30 independent observations per group at each of 20 times, with independent N(0,1) errors. The model Y ~ C(group) + time + post uses an intercept for A, fixed-effect indicators for B and C to absorb their baseline differences, a common linear time trend, and a post-event indicator to estimate the shared jump. The output below compares each estimate with its known value. Omitting group indicators would leave systematic baseline variation in the residuals. Because all groups experience the event together, its coefficient cannot be separated from an unrelated common shock at the same time; interpreting it causally assumes the baseline trend would continue and no other common change occurred. Full time fixed effects would absorb the shared post indicator, so they cannot identify this common event effect.


```python
import statsmodels.formula.api as smf

groups11 = pd.DataFrame([(g, t) for g in ['A','B','C'] for t in range(-10,10)
                         for _ in range(30)], columns=['group','time'])
groups11['post'] = (groups11.time >= 0).astype(int)
groups11['Y'] = (groups11.group.map({'A':5.,'B':10.,'C':15.}) + .3*groups11.time
                 + 2*groups11.post + np.random.default_rng(11003).normal(size=len(groups11)))
group_fit = smf.ols('Y ~ C(group) + time + post', groups11).fit()
display(pd.DataFrame({'Truth': [5,5,10,.3,2], 'Estimate': group_fit.params,
                      'SE': group_fit.bse,
                      '95% lower': group_fit.conf_int()[0],
                      '95% upper': group_fit.conf_int()[1]}))
fig, ax = plt.subplots()
for group, color, marker in [('A',BLUE,'o'),('B',GOLD,'s'),('C',DARK,'^')]:
    observed = groups11.loc[groups11.group==group].groupby('time').Y.mean()
    prediction_frame = pd.DataFrame({'group':group,'time':observed.index,
                                    'post':(observed.index>=0).astype(int)})
    ax.scatter(observed.index, observed, color=color, marker=marker, s=22, label=f'Group {group} mean')
    prediction = group_fit.predict(prediction_frame).to_numpy()
    for mask in [observed.index<0, observed.index>=0]:
        ax.plot(observed.index[mask], prediction[mask], color=color)
ax.axvline(0, color=DARK, linestyle='--', label='Shared event')
ax.set(title=f'Group fixed effects + shared event: estimated jump {group_fit.params["post"]:.3f}',
       xlabel='Time relative to event', ylabel='Outcome')
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Truth</th>
      <th>Estimate</th>
      <th>SE</th>
      <th>95% lower</th>
      <th>95% upper</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Intercept</th>
      <td>5.0</td>
      <td>4.95785</td>
      <td>0.06496</td>
      <td>4.83044</td>
      <td>5.08526</td>
    </tr>
    <tr>
      <th>C(group)[T.B]</th>
      <td>5.0</td>
      <td>4.99501</td>
      <td>0.05747</td>
      <td>4.88230</td>
      <td>5.10772</td>
    </tr>
    <tr>
      <th>C(group)[T.C]</th>
      <td>10.0</td>
      <td>9.99616</td>
      <td>0.05747</td>
      <td>9.88345</td>
      <td>10.10887</td>
    </tr>
    <tr>
      <th>time</th>
      <td>0.3</td>
      <td>0.30283</td>
      <td>0.00817</td>
      <td>0.28681</td>
      <td>0.31885</td>
    </tr>
    <tr>
      <th>post</th>
      <td>2.0</td>
      <td>1.98478</td>
      <td>0.09420</td>
      <td>1.80003</td>
      <td>2.16954</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](figures/reflections_9_12/reflections_9_12_15_1.png)
    


## Homework Reflection 12 — When parallel prior trends fail

I simulate two groups over times −5 through 4, with treatment beginning at t = 0 and 100 independent observations per group-time cell. The untreated potential outcome is Y(0) = 5 + 3G + 0.2t + 0.3G×t + ε, where G = 1 for the treated group and ε ~ N(0, 0.5²). Observed Y adds 2G×post, so the actual treatment effect is exactly 2. Before treatment, the control trend is 0.2 per period while the treated trend is 0.5; therefore their untreated potential outcomes do not have parallel trends. A regression restricted to pre-event observations estimates this slope difference, and the plot shows both the observed group means and the known treated counterfactual.


```python
did12 = pd.DataFrame([(g,t) for g in [0,1] for t in range(-5,5) for _ in range(100)],
                      columns=['group','time'])
did12['post'] = (did12.time >= 0).astype(int)
did12['Y0'] = (5 + 3*did12.group + .2*did12.time + .3*did12.group*did12.time
               + np.random.default_rng(12001).normal(0,.5,len(did12)))
did12['Y'] = did12.Y0 + 2*did12.group*did12.post
naive12 = smf.ols('Y ~ group * post', did12).fit()
trend12 = smf.ols('Y ~ group * time', did12.loc[did12.time<0]).fit()
adjusted12 = smf.ols('Y ~ group * time + post + group:post', did12).fit()
means12 = did12.groupby(['group','post']).Y.mean().unstack()
manual12 = (means12.loc[1,1]-means12.loc[1,0])-(means12.loc[0,1]-means12.loc[0,0])
time_gap12 = did12.loc[did12.post==1,'time'].mean()-did12.loc[did12.post==0,'time'].mean()
expected_bias12 = .3*time_gap12
display(means12.rename(index={0:'Control',1:'Treated'}, columns={0:'Pre mean',1:'Post mean'}))
display(pd.DataFrame({'Quantity':['True effect','Expected DiD','Estimated DiD',
    'Estimated bias','Pre-event slope difference','Trend-adjusted estimate'],
    'Value':[2,2+expected_bias12,manual12,manual12-2,
             trend12.params['group:time'],adjusted12.params['group:post']]}))
np.testing.assert_allclose(manual12, naive12.params['group:post'])
np.testing.assert_allclose(expected_bias12, 1.5)
# In the noise-free DGP, DiD is exactly 3.5 and the correctly specified model recovers 2.
noisefree12 = did12.assign(Y=5+3*did12.group+.2*did12.time+
                           .3*did12.group*did12.time+2*did12.group*did12.post)
np.testing.assert_allclose(smf.ols('Y ~ group * post', noisefree12).fit().params['group:post'], 3.5)
np.testing.assert_allclose(smf.ols('Y ~ group * time + post + group:post', noisefree12).fit().params['group:post'], 2.)
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>post</th>
      <th>Pre mean</th>
      <th>Post mean</th>
    </tr>
    <tr>
      <th>group</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Control</th>
      <td>4.39081</td>
      <td>5.39728</td>
    </tr>
    <tr>
      <th>Treated</th>
      <td>6.50824</td>
      <td>10.98133</td>
    </tr>
  </tbody>
</table>
</div>



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Quantity</th>
      <th>Value</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>True effect</td>
      <td>2.00000</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Expected DiD</td>
      <td>3.50000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Estimated DiD</td>
      <td>3.46662</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Estimated bias</td>
      <td>1.46662</td>
    </tr>
    <tr>
      <th>4</th>
      <td>Pre-event slope difference</td>
      <td>0.28421</td>
    </tr>
    <tr>
      <th>5</th>
      <td>Trend-adjusted estimate</td>
      <td>2.00123</td>
    </tr>
  </tbody>
</table>
</div>


The average time is −3 before treatment and 2 afterward, a gap of 5. Even without treatment, the treated group would therefore increase by 0.5×5 = 2.5, while the control group increases by 0.2×5 = 1.0. Adding the actual treatment effect gives an expected DiD of (2.5 + 2) − 1.0 = **3.5**, an upward bias of **1.5**. In this simulated sample, DiD is **3.467**, and the pre-event slope difference is **0.284**. DiD incorrectly attributes the treated group's extra underlying growth to treatment. A model that includes group-specific linear trends estimates **2.001** here; it works because those trends really continue after treatment in this DGP, an assumption that would require justification in an actual study.


```python
fig, ax = plt.subplots()
for group, label, color, marker in [(0,'Control observed',BLUE,'o'),(1,'Treated observed',GOLD,'s')]:
    line = did12.loc[did12.group==group].groupby('time').Y.mean()
    ax.plot(line.index, line, color=color, marker=marker, label=label)
grid = np.arange(-5,5)
ax.plot(grid, 8+.5*grid, color=GOLD, linestyle='--', label='True treated mean without treatment')
ax.axvline(-.5, color=DARK, linestyle=':', label='Treatment starts at t = 0')
ax.set(title='Week 12: faster treated trend inflates DiD', xlabel='Time', ylabel='Outcome')
ax.legend(frameon=False, fontsize=9)
fig.tight_layout()
plt.show()
print('All checks passed; simulations use independent draws unless dependence is explicit in Week 9.')
```


    
![png](figures/reflections_9_12/reflections_9_12_19_0.png)
    


    All checks passed; simulations use independent draws unless dependence is explicit in Week 9.

