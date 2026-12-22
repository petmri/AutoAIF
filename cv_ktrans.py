"""
Does the AIF that the model picks change Ktrans and vp? Two steps around the ROCKETSHIP fits (run_cv_ktrans.sh runs all of it).

    cv_ktrans.py select    list the cross-validated scans that have every file the fit needs
    cv_ktrans.py compare   compare GM/WM Ktrans and vp from the model's and production's AIF with the manual AIF

Everything is a ratio to the manual AIF's value on the same scan, summarised on the log scale. The primary question is
whether the model or the production mask is closer to manual, in GM Ktrans, over all scans, with the fitted AIF.
Failures are scans where the model's AIFitness is below 85% of manual. They are chosen by the model's own errors, so
model against production within the failures is biased against the model. Confidence intervals resample participants.
"""
import argparse
import glob
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

FAILURE = 0.85  # of the manual ROI's AIFitness, as in cv_failures.py
GOOD_FIT = 0.8  # adjusted R2 of the AIF fit
REVIEW = 80  # AIFitness below which inference flags the ROI for review
NEEDED = ('dce/*_desc-hmc_DCE.nii.gz', 'dce/*_desc-AIFtopvoxels_mask.nii*', 'anat/*_space-DCEref_T1map.nii*',
          'anat/*_space-DCEref_label-GM_mask.nii*', 'anat/*_space-DCEref_label-WM_mask.nii*', 'anat/*_space-DCEref_desc-brain_mask.nii*')


def read_scores(args):
    s = pd.read_csv(args.scores)
    s = s[(s.recipe == args.recipe) & (s.checkpoint == args.checkpoint) & (s.roi_method == args.roi_method)].copy()
    s[['subject', 'session']] = s.scan.str.extract(r'(sub-[^_]+)_(ses-[^_]+)')
    s['fitness_ratio'] = s.quality / s.manual
    s['failure'] = s.fitness_ratio < FAILURE
    s['review'] = s.quality < REVIEW
    return s[['scan', 'site', 'subject', 'session', 'fitness_ratio', 'failure', 'review']]


def select(args):
    s = read_scores(args)

    def complete(folder):
        return all(len(glob.glob(os.path.join(args.base_run, folder, p))) == 1 for p in NEEDED)
    with ThreadPoolExecutor(16) as pool:  # network lookups
        has = list(pool.map(complete, s.subject + '/' + s.session))
    s = s.assign(has=has)
    assert not s[s.has].duplicated(['subject', 'session']).any(), 'two scans share a session'
    print(s.groupby('site').agg(scans=('has', 'size'), usable=('has', 'sum'), failures=('failure', 'sum'),
                                usable_failures=('failure', lambda f: (f & s.has[f.index]).sum())).to_string())
    print(f'usable: {s.has.sum()} of {len(s)} scans, {s[s.has].subject.nunique()} participants, {(s.has & s.failure).sum()} of {s.failure.sum()} failures')
    s = s[s.has].sort_values(['subject', 'session'])
    os.makedirs(args.out, exist_ok=True)
    s.scan.to_csv(os.path.join(args.out, 'scans.txt'), index=False, header=False)
    (s.subject + '/' + s.session).to_csv(os.path.join(args.out, 'sessions.txt'), index=False, header=False)


def boot(g, column, stat, n=2000):
    """95% interval of stat(column), resampling participants."""
    groups = [v.values for _, v in g.groupby('subject')[column]]
    rng = np.random.default_rng(0)
    return np.percentile([stat(np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])) for _ in range(n)], [2.5, 97.5])


def pct(x):
    return 100 * (np.exp(x) - 1)


def typical(d):
    return pct(np.median(np.abs(d)))


def against_manual(w, arm, name):
    d = w[[f'd_{arm}', 'subject', arm, 'manual']].dropna()
    x = d[f'd_{arm}']
    if len(d) < 5:
        return
    lo, hi = np.exp(boot(d, f'd_{arm}', np.median))
    tlo, thi = boot(d, f'd_{arm}', typical)
    off = (x.abs() > np.log(1.5)).sum()
    print(f'  {arm:10s} {name:9s} n={len(d):3d}  median ratio {np.exp(x.median()):.2f} [{lo:.2f}, {hi:.2f}]  typical difference {typical(x):3.0f}% [{tlo:.0f}, {thi:.0f}]'
          f'  >1.5x off {off:3d} ({100 * off / len(d):.0f}%)  spearman {spearmanr(d[arm], d.manual)[0]:.2f}')


def closer(w, name):
    d = w[['d_model', 'd_production', 'subject']].dropna()
    if len(d) < 5:
        return
    d = d.assign(delta=d.d_model.abs() - d.d_production.abs())
    lo, hi = boot(d, 'delta', np.median)
    # one value per participant, so repeat scans do not count twice
    p = wilcoxon(d.groupby('subject').delta.mean()).pvalue
    print(f'  {name:12s} n={len(d):3d}  |model| - |production| {d.delta.median():+.3f} [{lo:+.3f}, {hi:+.3f}] log units (< 0: model closer)'
          f'  model closer in {(d.delta < 0).sum()}  p={p:.3f}')


def large_errors(g):
    """Who is more than 1.5x off, and does the review flag find those scans?"""
    g = g.dropna(subset=['d_model', 'd_production'])
    model, production = g.d_model.abs() > np.log(1.5), g.d_production.abs() > np.log(1.5)
    print(f'  >1.5x off: both {(model & production).sum()}, only model {(model & ~production).sum()}, only production {(~model & production).sum()};'
          f' the review flag marks {(g.review & model).sum()} of the model\'s {model.sum()}, and {(g.review & ~model).sum()} other scans')


def compare(args):
    t = pd.read_csv(os.path.join(args.tables, 'roi_medians.csv'))
    t = t[t.region.isin(['GM', 'WM']) & t.parameter.isin(['Ktrans', 'vp'])]
    q = pd.read_csv(os.path.join(args.tables, 'session_qc.csv')).pivot(index=['subject', 'session'], columns='pipeline', values='aif_fit_r2_adj')
    r2 = q[['manual', 'model', 'production']].add_prefix('r2_').reset_index()
    s = read_scores(args)
    kept = {}
    for aif, suffix in (('fitted AIF', ''), ('measured AIF', '_raw')):
        arms = {a + suffix: a for a in ('manual', 'model', 'production')}
        v = t[t.pipeline.isin(arms)].assign(pipeline=lambda x: x.pipeline.map(arms))
        if v.empty:
            continue
        w = v.pivot(index=['subject', 'session', 'region', 'parameter'], columns='pipeline', values='value').reset_index()
        w = w.merge(s, on=['subject', 'session'], validate='many_to_one').merge(r2, on=['subject', 'session'], how='left')
        print(f'\n######## {aif}: {w[["subject", "session"]].drop_duplicates().shape[0]} scans, {w.subject.nunique()} participants')
        for a in ('manual', 'model', 'production'):
            unusable = ~(w[a] > 0)
            if unusable.any():
                print(f'  no positive value, left out: {a} {unusable.groupby([w.region, w.parameter]).sum().to_dict()}')
            w[a] = w[a].where(~unusable)
        for a in ('model', 'production'):
            w[f'd_{a}'] = np.log(w[a] / w.manual)
        one = w.drop_duplicates(['subject', 'session'])
        if not suffix:
            print(f'  AIF fit R2 below {GOOD_FIT}: ' + ', '.join(f'{a} {(one[f"r2_{a}"] < GOOD_FIT).sum()}' for a in ('manual', 'model', 'production')) + f' of {len(one)}')
        good = (w.r2_manual >= GOOD_FIT) & (w.r2_model >= GOOD_FIT) & (w.r2_production >= GOOD_FIT)
        for (region, parameter), g in w.groupby(['region', 'parameter']):
            print(f'\n=== {region} {parameter}, {aif}')
            for arm in ('model', 'production'):
                for name, h in (('all', g), ('failures', g[g.failure]), ('others', g[~g.failure])):
                    against_manual(h, arm, name)
            closer(g, 'all')
            closer(g[~g.failure], 'others')
            for site, h in g.groupby('site'):
                closer(h, site)
            if not suffix:
                closer(g[good[g.index]], 'good fits')
            large_errors(g)
            m = g.dropna(subset='d_model')
            print(f'  model, failures against others: p={mannwhitneyu(m[m.failure].d_model.abs(), m[~m.failure].d_model.abs()).pvalue:.4f};'
                  f' |difference| against AIFitness % of manual: spearman {spearmanr(m.fitness_ratio, m.d_model.abs())[0]:+.2f}')
        kept[aif] = w.set_index(['subject', 'session', 'region', 'parameter'])
    if len(kept) == 2:
        print('\n######## does the AIF fit add to the difference from manual? |fitted| - |measured| in log units (> 0: the fit adds)')
        a, b = kept.values()
        for arm in ('model', 'production'):
            x = (a[f'd_{arm}'].abs() - b[f'd_{arm}'].abs()).rename('delta').reset_index().dropna()
            for (region, parameter), g in x.groupby(['region', 'parameter']):
                lo, hi = boot(g, 'delta', np.median)
                print(f'  {arm:10s} {region} {parameter:6s} n={len(g):3d}  {g.delta.median():+.3f} [{lo:+.3f}, {hi:+.3f}]')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='step', required=True)
    for name in ('select', 'compare'):
        p = sub.add_parser(name)
        p.add_argument('--recipe', default='native_base')
        p.add_argument('--checkpoint', default='swa')
        p.add_argument('--roi_method', default='square_fitness')
        p.add_argument('--scores', default='/media/network_mriphysics/USC-PPG/AI_training/results/cv/cv_scores.csv')
        if name == 'select':
            p.add_argument('--base_run', default='/media/network_mriphysics/USC-PPG/bids_ppg/derivatives/dceprep-multihance_fix')
            p.add_argument('--out', required=True, help='folder for scans.txt and sessions.txt')
        else:
            p.add_argument('--tables', required=True, help="folder written by ROCKETSHIP's run_softretest.py collect")
    args = parser.parse_args()
    {'select': select, 'compare': compare}[args.step](args)
