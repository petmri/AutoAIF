"""
Mosaic of the cross-validation scans where the model's AIF falls well short of the manual one.

Reads <out_dir>/cv_scores.csv (cv_score.py), takes the scans whose AIFitness is below --threshold % of
the manual ROI's for one recipe/checkpoint/ROI method, reruns that scan's fold model and draws one row
per scan:
  1. contrast-enhancement image (peak frame minus pre-contrast mean) on the manual ROI's slice:
     manual ROI blue, the model's ROI red when it's on this slice
  2. the same on the model ROI's slice, with the other square_fitness candidates in orange
  3. the model's mask map, max over slices, scaled to its own peak, with both ROIs: where it puts its weight
  4. baseline-normalized curves: manual, chosen ROI, other candidates (dotted), with AIFitness
The row title gives the rank of the manual artery among the model's squares (the first of the top 50
within 3 voxels in-plane of the manual ROI, on its slice or the next): rank <= 5 means square_fitness
had it as a candidate and preferred another square; a high or missing rank means the mask map missed it.
Pages of --rows_per_page rows, plus failures.csv with those numbers per scan.
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from aif_metric import get_baseline_from_curve
from cv_score import CHECKPOINT_FILES, aifitness
from model_vif import load_vif_model, model_grid, X_DIM, Y_DIM, Z_DIM, T_DIM
from utils_vif import (preprocessing, resize_mask, roi_fitness, square_candidates, square_roi,
                       EDGE_MARGIN, EDGE_SLICES, EDGE_SLICE_CHOICES)

N_RANKED = 50


def enhancement(volume, manual_curve):
    """peak frame of the manual curve minus the mean of the first 3 frames"""
    return volume[..., int(np.argmax(manual_curve))] - volume[..., :3].mean(-1)


def manual_rank(centers, manual_center):
    """1-based rank of the first candidate within 3 voxels in-plane of the manual ROI, on its slice or the next"""
    for i, c in enumerate(centers):
        if abs(c[2] - manual_center[2]) <= 1 and np.abs(c[:2] - manual_center[:2]).max() <= 3:
            return i + 1
    return None


def show_slice(ax, image, z, title):
    """slice z of an (x, y, z) array, rotated as in make_mosaics.py (x across, y up)"""
    sl = np.rot90(image[:, :, z])
    lo, hi = np.percentile(sl, [1, 99.7])
    ax.imshow(sl, cmap='gray', vmin=lo, vmax=hi)
    ax.set_title(title, fontsize=9)
    ax.axis('off')


def box(ax, center, shape_y, color, lw=1.5, ls='-', pad=3):
    """outline around a 3x3 ROI, padded so it stays visible, in show_slice's rotated coordinates"""
    x, y = center[0], center[1]
    row = shape_y - 1 - y
    ax.add_patch(Rectangle((x - 1.5 - pad, row - 1.5 - pad), 3 + 2 * pad, 3 + 2 * pad, fill=False, ec=color, lw=lw, ls=ls))


def normalized(curve):
    return curve / get_baseline_from_curve(curve)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--recipe', default='native_base')
    parser.add_argument('--checkpoint', default='swa', choices=list(CHECKPOINT_FILES))
    parser.add_argument('--roi_method', default='square_fitness', choices=['square_fitness'], help='the only method the figures can redraw')
    parser.add_argument('--threshold', type=float, default=85, help='scans below this %% of their manual AIFitness')
    parser.add_argument('--n_candidates', type=int, default=5, help='square_fitness candidates (as at inference)')
    parser.add_argument('--rows_per_page', type=int, default=6)
    parser.add_argument('--scans', nargs='+', default=None, help='draw these scans (<site>/<file>) instead of those below --threshold')
    parser.add_argument('--edge_margin', type=int, default=EDGE_MARGIN, help='ROI candidates kept this many voxels from the in-plane border (see utils_vif)')
    parser.add_argument('--edge_slices', default=EDGE_SLICES, choices=EDGE_SLICE_CHOICES, help='end slices of the stack ROI candidates skip')
    parser.add_argument('--name', default=None, help='output folder name (default failures_<recipe>_<checkpoint>)')
    parser.add_argument('--cv_dir', default='/media/network_mriphysics/USC-PPG/AI_training/weights/cv')
    parser.add_argument('--dataset_path', default='/media/network_mriphysics/USC-PPG/AI_training/loos_model')
    parser.add_argument('--out_dir', default='/media/network_mriphysics/USC-PPG/AI_training/results/cv')
    args = parser.parse_args()

    scores = pd.read_csv(os.path.join(args.out_dir, 'cv_scores.csv'))
    s = scores[(scores.recipe == args.recipe) & (scores.checkpoint == args.checkpoint) & (scores.roi_method == args.roi_method)].copy()
    s['pct'] = 100 * s.quality / s.manual
    if args.scans:
        failures = s[s.scan.isin(args.scans)].sort_values('pct')
    else:
        failures = s[~(s.pct >= args.threshold)].sort_values('pct')  # with the scans that have no score
        print(f'{len(failures)} of {len(s)} scans below {args.threshold}% of manual or without a score')
    fig_dir = os.path.join(args.out_dir, args.name or f'failures_{args.recipe}_{args.checkpoint}')
    os.makedirs(fig_dir, exist_ok=True)

    rows = []
    models = {}
    for _, f in failures.iterrows():
        if f.fold not in models:
            path = os.path.join(args.cv_dir, args.recipe, f'fold_{f.fold}', CHECKPOINT_FILES[args.checkpoint])
            models[f.fold] = load_vif_model(path, (X_DIM, Y_DIM, Z_DIM, T_DIM))[0]
        model = models[f.fold]
        site, name = f.scan.split('/')
        volume = nib.load(os.path.join(args.dataset_path, site, 'images', name)).get_fdata()
        mask = np.asarray(nib.load(os.path.join(args.dataset_path, site, 'masks', name.replace('desc-hmc_DCE', 'label-AIF_mask'))).dataobj).astype(float)
        if mask.ndim == 4:
            mask = mask[..., 0]
        grid = model_grid(model)
        prob = resize_mask(model.predict(preprocessing(volume, grid), verbose=0)[0].astype(float), volume, grid).squeeze()

        manual_curve = (volume * mask[..., None]).sum((0, 1, 2)) / mask.sum()
        manual_center = np.round(np.array(np.nonzero(mask)).mean(1)).astype(int)
        ranked = square_candidates(prob, N_RANKED, edge_margin=args.edge_margin, edge_slices=args.edge_slices)
        candidates = ranked[:args.n_candidates]
        cand_curves = [volume[square_roi(prob.shape, c)].mean(0) for c in candidates]
        cand_fitness = [roi_fitness(c) for c in cand_curves]
        chosen = int(np.argmax(cand_fitness))
        rank = manual_rank(ranked, manual_center)
        dist_mm = np.linalg.norm((candidates[chosen] - manual_center) * np.abs(nib.load(os.path.join(args.dataset_path, site, 'images', name)).header.get_zooms()[:3]))
        rows.append(dict(scan=f.scan, fold=f.fold, model=round(f.quality, 1), manual=round(f.manual, 1), pct=round(f.pct, 1),
                         manual_artery_rank=rank if rank else f'>{N_RANKED}', chosen_to_manual_mm=round(float(dist_mm), 1),
                         same_slice=bool(candidates[chosen][2] == manual_center[2]),
                         prob_at_manual=round(float(prob[mask > 0].mean()), 3), prob_at_chosen=round(float(prob[square_roi(prob.shape, candidates[chosen])].mean()), 3),
                         _data=(volume, prob, manual_curve, manual_center, candidates, cand_curves, cand_fitness, chosen)))
        print(f'  {f.scan}: {f.pct:.0f}% of manual, manual artery rank {rank}, chosen ROI {dist_mm:.0f} mm away')

    for page in range(0, len(rows), args.rows_per_page):
        chunk = rows[page:page + args.rows_per_page]
        fig, axes = plt.subplots(len(chunk), 4, figsize=(17, 4.1 * len(chunk)), squeeze=False)
        for axrow, r in zip(axes, chunk):
            volume, prob, manual_curve, manual_center, candidates, cand_curves, cand_fitness, chosen = r['_data']
            enh = enhancement(volume, manual_curve)
            ny = volume.shape[1]
            zm, zc = manual_center[2], candidates[chosen][2]
            show_slice(axrow[0], enh, zm, f'{r["scan"].split("_desc")[0]}  fold {r["fold"]}: {r["pct"]:.0f}% of manual\n'
                       f'manual artery rank {r["manual_artery_rank"]}, model ROI {r["chosen_to_manual_mm"]:.0f} mm away\nmanual slice z={zm}')
            box(axrow[0], manual_center, ny, 'deepskyblue')
            if zc == zm:
                box(axrow[0], candidates[chosen], ny, 'red')
            show_slice(axrow[1], enh, zc, f'model slice z={zc} of {volume.shape[2]}, ROI {min(candidates[chosen][0], volume.shape[0] - 1 - candidates[chosen][0], candidates[chosen][1], volume.shape[1] - 1 - candidates[chosen][1])} voxels from border')
            for i, c in enumerate(candidates):
                if c[2] == zc and i != chosen:
                    box(axrow[1], c, ny, 'orange', lw=1, ls='--')
            box(axrow[1], candidates[chosen], ny, 'red')
            if zc == zm:
                box(axrow[1], manual_center, ny, 'deepskyblue')
            mip = prob.max(2)
            axrow[2].imshow(np.rot90(mip), cmap='magma', vmin=0, vmax=max(mip.max(), 1e-6))
            box(axrow[2], manual_center, ny, 'deepskyblue')
            box(axrow[2], candidates[chosen], ny, 'red')
            axrow[2].set_title(f'mask map, max over slices (peak {prob.max():.2f})\nmean in manual ROI {r["prob_at_manual"]:.3f}, '
                               f'in model ROI {r["prob_at_chosen"]:.3f}', fontsize=9)
            axrow[2].axis('off')
            ax = axrow[3]
            for i, (c, q) in enumerate(zip(cand_curves, cand_fitness)):
                if i != chosen:
                    ax.plot(normalized(c), ':', color='orange', lw=1)
            ax.plot(normalized(manual_curve), color='deepskyblue', lw=2.5, label=f'manual {r["manual"]:.0f}')
            ax.plot(normalized(cand_curves[chosen]), color='red', lw=2, label=f'model {aifitness(cand_curves[chosen]):.0f}')
            ax.legend(fontsize=9, loc='upper right')
            ax.set_xlabel('frame', fontsize=8)
            ax.tick_params(labelsize=8)
        fig.suptitle('blue: manual ROI   red: model ROI   orange dashed: other square_fitness candidates (curves dotted)', fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=1.5)
        out = os.path.join(fig_dir, f'failures_{page // args.rows_per_page + 1}.png')
        fig.savefig(out, dpi=80, bbox_inches='tight')
        plt.close(fig)
        print('wrote', out)

    table = pd.DataFrame([{k: v for k, v in r.items() if k != '_data'} for r in rows])
    table.to_csv(os.path.join(fig_dir, 'failures.csv'), index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
