#!/bin/bash

# python main_vif.py --mode training --dataset_path ~/AUTOAIF_DATA/loos_model/     --save_checkpoint_path ~/AUTOAIF_DATA/weights/spatial30%  --loss_weights 0.3 0.7 0 --epochs 200 --batch_size 1

# python main_vif.py --mode training --dataset_path ~/AUTOAIF_DATA/loos_model/     --save_checkpoint_path ~/AUTOAIF_DATA/weights/spatial50%  --loss_weights 0.5 0.5 0 --epochs 200 --batch_size 1

# python main_vif.py --mode training --dataset_path /media/network_mriphysics/USC-PPG/AI_training/loos_model --save_checkpoint_path /media/network_mriphysics/USC-PPG/AI_training/weights/native_grid --tfrecord_path ~/AUTOAIF_DATA/TFRecords_native --grid native --epochs 100 --batch_size 1 --kernel_ao 3,11,5 --kernel_body 3,7,3

# cross-validation baseline: native_grid's recipe on all 5 folds (~10 h), then scored on all 383 scans (see README)
./run_cv.sh native_base --grid native --kernel_ao 3,11,5 --kernel_body 3,7,3
