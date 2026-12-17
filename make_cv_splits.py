"""
Write k-fold cross-validation splits for main_vif.py --split_dir.

Every scan is in exactly one fold's test set, so scoring all folds (cv_score.py) scores every scan, by a
model that never saw it. Folds are drawn per site and per subject: a subject's scans stay in one fold,
and each site is spread evenly over the folds. Within a fold, about --val_fraction of the non-test
subjects of each site are held out for validation (best/worst-site checkpoints, learning curves).

<out_dir>/fold_<k>/{train,val,test}_set.txt, in the '<site>/<file>' format main_vif.py writes.
The splits only depend on the data and --seed, so every recipe compared gets the same folds.
"""
import argparse
import os

import numpy as np


def site_scans(dataset_dir):
    """{site: sorted scan files}; the same site folders main_vif.py trains on"""
    sites = sorted(f for f in os.listdir(dataset_dir)
                   if os.path.isdir(os.path.join(dataset_dir, f)) and not f.startswith('test') and not f.startswith('TF'))
    return {site: sorted(f for f in os.listdir(os.path.join(dataset_dir, site, 'images')) if f.endswith(('.nii', '.nii.gz')))
            for site in sites}


def subject(scan_file):
    return scan_file.split('_')[0]


def make_folds(scans_by_site, n_folds, val_fraction, seed):
    """[(train, val, test)] per fold, each a list of '<site>/<file>'"""
    rng = np.random.default_rng(seed)
    folds = [([], [], []) for _ in range(n_folds)]
    for site, scans in scans_by_site.items():
        subjects = sorted({subject(f) for f in scans})
        rng.shuffle(subjects)
        # deal subjects round robin, starting at a random fold so small sites don't all favor fold 0
        start = rng.integers(n_folds)
        fold_of = {s: (start + i) % n_folds for i, s in enumerate(subjects)}
        for k in range(n_folds):
            rest = [s for s in subjects if fold_of[s] != k]
            n_val = max(1, int(round(val_fraction * len(rest))))
            val_subjects = set(rng.permutation(rest)[:n_val])
            train, val, test = folds[k]
            for f in scans:
                scan = f'{site}/{f}'
                if fold_of[subject(f)] == k:
                    test.append(scan)
                elif subject(f) in val_subjects:
                    val.append(scan)
                else:
                    train.append(scan)
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset_path', required=True, help='same as main_vif.py --dataset_path')
    parser.add_argument('--out_dir', required=True, help='folder for fold_0 ... fold_<k-1>')
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--val_fraction', type=float, default=0.125,
                        help='share of the non-test subjects per site held out for validation (0.125 of 80%% = 10%% of all scans)')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    scans_by_site = site_scans(args.dataset_path)
    folds = make_folds(scans_by_site, args.folds, args.val_fraction, args.seed)
    for k, (train, val, test) in enumerate(folds):
        fold_dir = os.path.join(args.out_dir, f'fold_{k}')
        os.makedirs(fold_dir, exist_ok=True)
        for name, scans in (('train_set.txt', train), ('val_set.txt', val), ('test_set.txt', test)):
            with open(os.path.join(fold_dir, name), 'w') as f:
                f.writelines(scan + '\n' for scan in scans)
        sites = {site: sum(s.startswith(site + '/') for s in test) for site in scans_by_site}
        print(f'fold {k}: train {len(train)}, val {len(val)}, test {len(test)} {sites}')

    # every scan is tested exactly once, and never trained or validated on in its own fold
    all_scans = {f'{site}/{f}' for site, scans in scans_by_site.items() for f in scans}
    tested = [s for _, _, test in folds for s in test]
    assert sorted(tested) == sorted(all_scans), 'every scan must be in exactly one test fold'
    for train, val, test in folds:
        subjects = lambda scans: {(s.split('/')[0], subject(s.split('/')[1])) for s in scans}
        assert not (subjects(test) & subjects(train)) and not (subjects(test) & subjects(val)) and not (subjects(val) & subjects(train))
    print(f'{len(all_scans)} scans, each in one test fold; no subject is in two parts of a fold')


if __name__ == '__main__':
    main()
