#!/bin/bash
# Train one recipe on every cross-validation fold, then score it with cv_score.py.
#
#   ./run_cv.sh <recipe name> [main_vif.py training flags...]
#   ./run_cv.sh native_base --grid native --kernel_ao 3,11,5 --kernel_body 3,7,3
#
# Fold k trains on splits/fold_k (make_cv_splits.py) into $CV_DIR/<recipe>/fold_k. A fold with
# history.npy (written when training ends) is skipped, so rerunning resumes after the last finished fold.
# Records are per scan and shared by all folds and recipes of a grid: set TFRECORDS to a folder for
# resampled records when training with --grid resampled (about 40 GB for all 383 scans).
set -e
cd "$(dirname "$0")"

recipe=$1
shift
if [ -z "$recipe" ]; then
    echo "usage: $0 <recipe name> [main_vif.py training flags...]"
    exit 1
fi

DATASET=${DATASET:-/media/network_mriphysics/USC-PPG/AI_training/loos_model}
CV_DIR=${CV_DIR:-/media/network_mriphysics/USC-PPG/AI_training/weights/cv}
TFRECORDS=${TFRECORDS:-$HOME/AUTOAIF_DATA/TFRecords_native_scans}
EPOCHS=${EPOCHS:-100}
OUT_DIR=${OUT_DIR:-/media/network_mriphysics/USC-PPG/AI_training/results/cv}

for fold_dir in "$CV_DIR"/splits/fold_*; do
    fold=$(basename "$fold_dir")
    out="$CV_DIR/$recipe/$fold"
    if [ -f "$out/history.npy" ]; then
        echo "== $recipe $fold already trained, skipping"
        continue
    fi
    echo "== $recipe $fold"
    python main_vif.py --mode training --dataset_path "$DATASET" --split_dir "$fold_dir" \
        --save_checkpoint_path "$out" --tfrecord_path "$TFRECORDS" --epochs "$EPOCHS" --batch_size 1 "$@"
done

python cv_score.py --dataset_path "$DATASET" --cv_dir "$CV_DIR" --recipes "$recipe" --out_dir "$OUT_DIR"
