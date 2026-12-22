"""
Write each cross-validated scan's AIF ROIs as BIDS-style masks, so the same scans can be fitted with either:

    <out_dir>/manual/<sub>/<ses>/dce/<sub>_<ses>_label-AIF_mask.nii.gz   the manual ROI
    <out_dir>/model/<sub>/<ses>/dce/<sub>_<ses>_label-AIF_mask.nii.gz    the ROI of the fold model that never saw the scan

The model ROI is picked as at inference (--roi_method). Its AIFitness must match the one in cv_scores.csv,
otherwise the scan is reported and nothing is written for it. The folder layout is what ROCKETSHIP's
run_softretest_derive_arm.py reads (--mask-root <out_dir>/<arm> --mask-pattern 'dce/*_label-AIF_mask.nii.gz').
"""
import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor

import nibabel as nib
import numpy as np
import pandas as pd

from cv_score import CHECKPOINT_FILES, aifitness
from model_vif import load_vif_model, model_grid, X_DIM, Y_DIM, Z_DIM, T_DIM
from utils_vif import preprocessing, resize_mask, select_roi, ROI_METHODS


def load_scan(dataset_path, scan):
    site, name = scan.split('/')
    image = nib.load(os.path.join(dataset_path, site, 'images', name))
    mask = np.asarray(nib.load(os.path.join(dataset_path, site, 'masks', name.replace('desc-hmc_DCE', 'label-AIF_mask'))).dataobj)
    return image.get_fdata(), (mask[..., 0] if mask.ndim == 4 else mask) > 0, image.affine


def write_mask(out_dir, arm, scan, roi, affine):
    sub, ses = re.search(r'(sub-[^_]+)_(ses-[^_]+)', scan).groups()
    path = os.path.join(out_dir, arm, sub, ses, 'dce', f'{sub}_{ses}_label-AIF_mask.nii.gz')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    nib.save(nib.Nifti1Image(roi.astype(np.uint8), affine), path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scans_file', required=True, help='text file with one <site>/<file> per line, as in cv_scores.csv')
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--recipe', default='native_base')
    parser.add_argument('--checkpoint', default='swa', choices=list(CHECKPOINT_FILES))
    parser.add_argument('--roi_method', default='square_fitness', choices=ROI_METHODS)
    parser.add_argument('--cv_dir', default='/media/network_mriphysics/USC-PPG/AI_training/weights/cv')
    parser.add_argument('--scores', default='/media/network_mriphysics/USC-PPG/AI_training/results/cv/cv_scores.csv')
    parser.add_argument('--dataset_path', default='/media/network_mriphysics/USC-PPG/AI_training/loos_model')
    parser.add_argument('--read_ahead', type=int, default=6, help='scans read in parallel ahead of the model (about 1 GB of memory each)')
    args = parser.parse_args()

    scans = open(args.scans_file).read().split()
    s = pd.read_csv(args.scores)
    s = s[(s.recipe == args.recipe) & (s.checkpoint == args.checkpoint) & (s.roi_method == args.roi_method) & s.scan.isin(scans)]
    assert len(s) == len(set(scans)), f'{len(set(scans)) - len(s)} scans have no cross-validation score'

    written, mismatched = 0, 0
    with ThreadPoolExecutor(args.read_ahead) as pool:
        for fold, group in s.groupby('fold'):
            model = load_vif_model(os.path.join(args.cv_dir, args.recipe, f'fold_{fold}', CHECKPOINT_FILES[args.checkpoint]), (X_DIM, Y_DIM, Z_DIM, T_DIM))[0]
            grid = model_grid(model)
            rows = list(group.itertuples())
            # read ahead: the 4D series come over the network
            pending = [pool.submit(load_scan, args.dataset_path, r.scan) for r in rows[:args.read_ahead]]
            for i, r in enumerate(rows):
                volume, manual, affine = pending.pop(0).result()
                if i + args.read_ahead < len(rows):
                    pending.append(pool.submit(load_scan, args.dataset_path, rows[i + args.read_ahead].scan))
                prob = resize_mask(model.predict(preprocessing(volume, grid), verbose=0)[0].astype(float), volume, grid).squeeze()
                roi = select_roi(prob, volume, args.roi_method)
                fitness = aifitness(volume[roi].mean(0))
                if not abs(fitness - r.quality) <= 0.5:  # also true when either score is NaN
                    mismatched += 1
                    print(f'  MISMATCH {r.scan}: AIFitness {fitness:.2f}, cv_scores.csv has {r.quality:.2f}', flush=True)
                    continue
                write_mask(args.out_dir, 'manual', r.scan, manual, affine)
                write_mask(args.out_dir, 'model', r.scan, roi, affine)
                written += 1
            print(f'fold {fold}: {written} written so far, {mismatched} mismatched', flush=True)
