#!/bin/bash

# python main_vif.py --mode training --dataset_path ~/AUTOAIF_DATA/loos_model/     --save_checkpoint_path ~/AUTOAIF_DATA/weights/spatial30%  --loss_weights 0.3 0.7 0 --epochs 200 --batch_size 1

# python main_vif.py --mode training --dataset_path ~/AUTOAIF_DATA/loos_model/     --save_checkpoint_path ~/AUTOAIF_DATA/weights/spatial50%  --loss_weights 0.5 0.5 0 --epochs 200 --batch_size 1

# python main_vif.py --mode training --dataset_path /media/network_mriphysics/USC-PPG/AI_training/loos_model --save_checkpoint_path /media/network_mriphysics/USC-PPG/AI_training/weights/native_grid --tfrecord_path ~/AUTOAIF_DATA/TFRecords_native --grid native --epochs 100 --batch_size 1 --kernel_ao 3,11,5 --kernel_body 3,7,3

# cross-validation baseline: native_grid's recipe on all 5 folds (~10 h), then scored on all 383 scans (see README)
# ./run_cv.sh native_base --grid native --kernel_ao 3,11,5 --kernel_body 3,7,3

# final model: the native_base recipe (now the defaults) trained on all 383 scans, ~3 h. Use only the SWA checkpoint
# (model_weight_huber1_swa.weights.h5): the val set (fold_0's) is also in training, so best/worst_site are not
# held-out picks and the val numbers in log.txt are optimistic; the cross-validation scores stand for this model
AI=/media/network_mriphysics/USC-PPG/AI_training
ALL=$AI/weights/cv/splits/all
mkdir -p "$ALL"
cat "$AI"/weights/cv/splits/fold_*/test_set.txt | sort > "$ALL/train_set.txt"   # the 5 test folds = every scan once
cp "$AI/weights/cv/splits/fold_0/val_set.txt" "$AI/weights/cv/splits/fold_0/test_set.txt" "$ALL/"
python main_vif.py --mode training --dataset_path "$AI/loos_model" --split_dir "$ALL" \
    --save_checkpoint_path "$AI/weights/final_native" --tfrecord_path ~/AUTOAIF_DATA/TFRecords_native_scans --epochs 100
