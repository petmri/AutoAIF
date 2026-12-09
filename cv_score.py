"""
Score cross-validation runs: every scan's AIFitness from the fold model that never saw it.

Expects <cv_dir>/<recipe>/fold_<k>/ checkpoints trained with main_vif.py --split_dir <cv_dir>/splits/fold_<k>
(see run_cv.sh). Each fold's test scans go through that fold's checkpoints (best and/or swa), the ROI is
picked as at inference (--roi_methods), and AIFitness is computed from the ROI's curve on the original
scan, as make_mosaics.py does. So all scans are scored, instead of one 38-scan test set.

Per-scan scores are appended to <out_dir>/cv_scores.csv as they're computed; rerunning skips what's
there, so it can be rerun as more folds finish. The summary (cv_summary.txt) compares each recipe with
--baseline on the scans both have scores for: mean difference with a 95% bootstrap CI over scans, the
Wilcoxon signed-rank p, and the difference per fold. Each fold is a separate training run, so
differences that hold in most folds aren't one run's luck.
"""
import argparse
import os

import nibabel as nib
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.stats import wilcoxon

from aif_metric import quality_ultimate_new, get_baseline_from_curve
from model_vif import load_vif_model, model_grid, X_DIM, Y_DIM, Z_DIM, T_DIM
from utils_vif import preprocessing, resize_mask, select_roi, ROI_METHODS

CHECKPOINT_FILES = {'best': 'model_weight_huber1.weights.h5',
                    'worst_site': 'model_weight_huber1_worst_site.weights.h5',
                    'swa': 'model_weight_huber1_swa.weights.h5'}
COLUMNS = ['recipe', 'checkpoint', 'roi_method', 'fold', 'site', 'scan', 'quality', 'manual', 'peak_prob']


def aifitness(curve):
    """AIFitness of a raw ROI curve, normalized by its pre-contrast baseline, as in make_mosaics.py"""
    return float(tf.get_static_value(quality_ultimate_new(curve / get_baseline_from_curve(curve))))


def score(args):
    out_csv = os.path.join(args.out_dir, 'cv_scores.csv')
    done = pd.read_csv(out_csv) if os.path.exists(out_csv) else pd.DataFrame(columns=COLUMNS)
    if list(done.columns) != COLUMNS:
        # scores from before a column was added: keep them, with that column empty
        done = done.reindex(columns=COLUMNS)
        done.to_csv(out_csv, index=False)
    done_keys = set(zip(done.recipe, done.checkpoint, done.roi_method, done.scan))
    folds = sorted(int(d.split('_')[1]) for d in os.listdir(os.path.join(args.cv_dir, 'splits')) if d.startswith('fold_'))

    for k in folds:
        test_set = open(os.path.join(args.cv_dir, 'splits', f'fold_{k}', 'test_set.txt')).read().split()
        # checkpoints of this fold that exist and still have scans to score
        todo = {}
        for recipe in args.recipes:
            fold_dir = os.path.join(args.cv_dir, recipe, f'fold_{k}')
            for checkpoint in args.checkpoints:
                path = os.path.join(fold_dir, CHECKPOINT_FILES[checkpoint])
                if not os.path.exists(path):
                    continue
                # the fold must have been trained on these splits
                trained_test = open(os.path.join(fold_dir, 'test_set.txt')).read().split()
                assert sorted(trained_test) == sorted(test_set), f'{fold_dir} was trained on other splits'
                if any((recipe, checkpoint, m, s) not in done_keys for m in args.roi_methods for s in test_set):
                    todo[(recipe, checkpoint)] = path
        if not todo:
            continue
        print(f'fold {k}: scoring {len(test_set)} scans with', ', '.join(f'{r}/{c}' for r, c in todo))
        models = {key: load_vif_model(path, (X_DIM, Y_DIM, Z_DIM, T_DIM))[0] for key, path in todo.items()}

        for i, scan in enumerate(test_set):
            site, name = scan.split('/')
            img_path = os.path.join(args.dataset_path, site, 'images', name)
            mask_path = os.path.join(args.dataset_path, site, 'masks', name.replace('desc-hmc_DCE', 'label-AIF_mask'))
            volume = nib.load(img_path).get_fdata()
            manual_mask = np.asarray(nib.load(mask_path).dataobj).astype(float)
            if manual_mask.ndim == 4:
                manual_mask = manual_mask[..., 0]
            manual = aifitness((volume * manual_mask[..., None]).sum((0, 1, 2)) / manual_mask.sum())
            inputs = {}
            rows = []
            for (recipe, checkpoint), model in models.items():
                grid = model_grid(model)
                if grid not in inputs:
                    inputs[grid] = preprocessing(volume, grid)
                prob = resize_mask(model.predict(inputs[grid], verbose=0)[0].astype(float), volume, grid).squeeze()
                for method in args.roi_methods:
                    if (recipe, checkpoint, method, scan) in done_keys:
                        continue
                    roi = select_roi(prob, volume, method)
                    rows.append([recipe, checkpoint, method, k, site, scan, aifitness(volume[roi].mean(0)), manual, float(prob.max())])
            if rows:
                pd.DataFrame(rows, columns=COLUMNS).to_csv(out_csv, mode='a', header=not os.path.exists(out_csv), index=False)
            print(f'  {i + 1}/{len(test_set)} {scan}')
        del models
        tf.keras.backend.clear_session()


def bootstrap_ci(x, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, (n, len(x))).mean(1)
    return np.percentile(means, [2.5, 97.5])


def summarize(args):
    scores = pd.read_csv(os.path.join(args.out_dir, 'cv_scores.csv'))
    scores['model'] = scores.recipe + '/' + scores.checkpoint
    lines = []
    for method in args.roi_methods:
        s = scores[scores.roi_method == method]
        if s.empty:
            continue
        lines.append(f'AIFitness, {method} ROI (each scan scored by the fold model that never saw it)')
        lines.append(f'{"model":34s}{"scans":>6s}{"folds":>6s}{"mean":>8s}{"median":>8s}{"% manual":>10s}  per site')
        for model, g in s.groupby('model'):
            per_site = ', '.join(f'{site} {v:.1f}' for site, v in g.groupby('site').quality.mean().items())
            lines.append(f'{model:34s}{len(g):6d}{g.fold.nunique():6d}{g.quality.mean():8.2f}{g.quality.median():8.2f}'
                         f'{100 * (g.quality / g.manual).median():10.1f}  {per_site}')
        manual = s.drop_duplicates('scan')
        lines.append(f'{"Manual":34s}{len(manual):6d}{"":6s}{manual.manual.mean():8.2f}{manual.manual.median():8.2f}')

        wide = s.pivot_table(index=['scan', 'fold'], columns='model', values='quality').reset_index()
        base_models = [m for m in wide.columns if isinstance(m, str) and m.split('/')[0] == args.baseline]
        others = [m for m in wide.columns if isinstance(m, str) and '/' in m and m not in base_models]
        if base_models and (others or len(base_models) > 1):
            lines.append(f'\nPaired differences vs {args.baseline} (same scans; per-fold means show if it holds across training runs)')
            for base in base_models:
                for other in others + [m for m in base_models if m != base]:
                    pair = wide[['fold', base, other]].dropna()
                    if len(pair) < 2:
                        continue
                    d = pair[other] - pair[base]
                    lo, hi = bootstrap_ci(d.values)
                    p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
                    per_fold = ' '.join(f'{v:+.1f}' for v in d.groupby(pair.fold).mean())
                    lines.append(f'{other:>30s} - {base:<24s} {d.mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]  p={p:.3f}  n={len(d)}  '
                                 f'better/worse {int((d > 0.5).sum())}/{int((d < -0.5).sum())}  folds: {per_fold}')
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    with open(os.path.join(args.out_dir, 'cv_summary.txt'), 'w') as f:
        f.write(text + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cv_dir', default='/media/network_mriphysics/USC-PPG/AI_training/weights/cv',
                        help='holds splits/ (make_cv_splits.py) and one folder per recipe (run_cv.sh)')
    parser.add_argument('--recipes', nargs='+', required=True, help='recipe folders under --cv_dir to score')
    parser.add_argument('--baseline', default=None, help='recipe the others are compared with (default: the first)')
    parser.add_argument('--checkpoints', nargs='+', default=['best', 'swa'], choices=list(CHECKPOINT_FILES))
    parser.add_argument('--roi_methods', nargs='+', default=['square_fitness', 'square'], choices=ROI_METHODS)
    parser.add_argument('--dataset_path', default='/media/network_mriphysics/USC-PPG/AI_training/loos_model')
    parser.add_argument('--out_dir', default='/media/network_mriphysics/USC-PPG/AI_training/results/cv')
    parser.add_argument('--summary_only', action='store_true', help='skip scoring, just rewrite the summary')
    args = parser.parse_args()
    args.baseline = args.baseline or args.recipes[0]
    os.makedirs(args.out_dir, exist_ok=True)
    if not args.summary_only:
        score(args)
    summarize(args)


if __name__ == '__main__':
    main()
