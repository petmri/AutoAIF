## Automatic detection of arterial input function for brain DCE-MRI in multi-site cohorts

This is the Keras/TensorFlow implementation for automatic detection of the arterial input function in brain DCE-MRI. Pretrained model weights are provided and linked below.

Article to Cite:

Saca, L., et al. [Automatic detection of arterial input function for brain DCE-MRI in multi-site cohorts](https://onlinelibrary.wiley.com/doi/10.1002/mrm.70020). *Magnetic Resonance in Medicine*, 94(6), 2732–2744 (2025). PMID: 40808286

![architecture of the 3D UNet model](architecture.png)

### Requirements

 - TensorFlow 2.21+
 - Keras 3
 - Python 3.12 (tested)
 - Numpy
 - Scipy
 - Pandas

### Installation
Clone the repository. 
```bash
git clone https://github.com/petmri/AutoAIF.git
cd AutoAIF
```

To install the dependencies, either `conda` and `venv` are recommended for managing Python environments.
To use `venv`:
```bash
sudo apt install python3.12-venv
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
`tensorflow[and-cuda]` and `cupy-cuda12x` install the CUDA 12 libraries TensorFlow and CuPy need, so only an NVIDIA driver is required on the system.
If `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"` prints `[]` (e.g. a system CUDA on `LD_LIBRARY_PATH` shadows the pip libraries), put the pip-installed libraries first after activating:
```bash
export LD_LIBRARY_PATH=$(ls -d $VIRTUAL_ENV/lib/python3*/site-packages/nvidia/*/lib | paste -sd:):$LD_LIBRARY_PATH
```

### Preparing the data

Input data should be in gzipped NIfTI format (`.nii.gz`) in radiological orientation. The training/testing data used spans a range of dimensions, from 208×256×40×50 to 320×320×14×64. Images are automatically resampled so input image dimensions should not matter unless they are very far from this size, in which case manual resampling is recommended.

At runtime, the pipeline performs the following steps:
1. The image and mask are normalized using min–max normalization.
2. Both are resampled to 256×256×32×32. Models trained on the native grid (the training default, see `--grid`) keep the scan's own voxels and resample only time, to 32 frames.
3. The data is converted to TFRecords for efficient loading within the TensorFlow pipeline.

### Inference

Download the pretrained weights [here](https://github.com/petmri/AutoAIF/releases/download/v2.0.1/model_weight_huber1.h5), then run:

    python main_vif.py --mode inference --input_path /path/to/data/input_data.nii.gz \
    --model_weight_path /path/to/model_weight/weight.h5  \
    --save_output_path /path/to/folder/output/ \
    --save_image 1

The model predicts a vascular function curve and a 3D mask. The output is automatically resampled back to the original image dimensions, and the predicted mask is applied to extract the vascular function. Figures showing the predicted ROI and the resulting VF curve are also saved.

`<file>_float_mask.nii` is the model's mask map and `<file>_mask.nii` the AIF ROI picked from it with `--roi_method`:
 - `top20`: the 20 highest voxels anywhere in the volume, often spread over 2+ slices.
 - `square`: the 3x3 in-plane square (one slice, like our manual ROIs) with the highest mean value.
 - `square_fitness` (default): of the 5 best, well-separated squares, the one whose curve has the highest AIFitness. On our 38 test scans this raised the mean AIFitness from 97 (`top20`) to 108, against 111 for the manual ROIs, and was better on every scan. It needs no manual label, but it picks by the same metric used to evaluate, so check the ROIs visually.

Squares on the first and last slice of the stack are never picked (`EDGE_SLICES` in `utils_vif.py`). In cross-validation the only end-slice pick was a midline vein whose signal dropped to 0 after frame 37, which AIFitness scored 192 (manual 119) because a tail at 0 looks ideal; no other scan's ROI changed. An in-plane margin from the image border (`EDGE_MARGIN`) exists but is off: the carotids enter at the bottom of the field of view, manual ROIs sit there too, and a 5-voxel margin only moved 3 correct ROIs onto worse vessels.

`<file>_aif_qc.json` records the ROI's AIFitness (`null` if its curve can't be scored) and sets `Review` when it is below 80 (`LOW_AIFITNESS`). In cross-validation that flags 5% of scans, including 5 of the 23 scans whose ROI scored below 85% of the manual one; most other flagged scans are weak scans whose manual ROI scores low too. The mask map's peak (`MaskMapPeak`) is recorded but is not a confidence measure: on some scans the model's raw output is about 0 everywhere and its ranking of squares is still right.

`make_mosaics.py` takes the same methods with `--roi_method` (default `square_fitness`); given more than one, e.g. `--roi_method top20 square_fitness`, each model is scored with each method.

The pretrained model was trained using only the Huber temporal loss. Although a spatial loss term was available, we found that temporal loss alone produced the best results. Checkpoints from before GroupNorm was added to every conv block (including the released weights above) are detected and loaded with the older layout automatically.

### Training
To train a new model, organize your dataset by site as shown below:
```
dataset
├── site1
│   ├──images
│        └── id_x.nii.gz
│   ├── masks
│        └── id_x.nii.gz
├── site2
│   ├──images
│        └── id_x.nii.gz
│   ├── masks
│        └── id_x.nii.gz
├── site3
│   ├──images
│        └── id_x.nii.gz
│   ├── masks
│        └── id_x.nii.gz
```
**Note:** All NIfTI files must be 32-bit.

By default, the data is split 80/10/10 (train/validation/test) per site. The generated splits are saved as text files in the checkpoint directory; if they already exist, they will be reused. Similarly, TFRecords are only written if they are not already present. The random seed is fixed for reproducibility.

To train the model, run:

    python main_vif.py --mode training --dataset_path /path/to/dataset/ \
    --save_checkpoint_path  /path/to/save/save_weight/

Training uses the native grid by default (see `--grid` below). The TFRecords are read in full every epoch (about 22 GB on the native grid, 35 GB with `--grid resampled`), so if the dataset is on a network share, write them to local disk with `--tfrecord_path`. On a 1 GbE share, reading them made training about 6x slower:

    python main_vif.py --mode training --dataset_path /path/to/dataset/ \
    --save_checkpoint_path /path/to/save/save_weight/ --tfrecord_path /local/disk/TFRecords_native

Records written by an older version of the code are detected at startup; rebuild them with `--rebuild_tfrecords 1`.
Every conv in the U-Net is followed by GroupNorm (8 groups) before its LeakyReLU, which keeps activations in range at batch size 1. This also makes the model insensitive to each scan's overall intensity scale.
The curve loss is a Huber loss on the true and predicted curves, each divided by its pre-contrast baseline (the mean of the frames before the contrast arrives, found the same way AIFitness finds it). The first 10 resampled frames count `--early_frame_weight` (default 3) times as much as the rest. Runs before this flag was added effectively used 1, as Keras applied the weights per scan instead of per frame.
The learning rate follows a cosine from 1e-3 down to 1e-6 over `--epochs`, with no early stopping, so set `--epochs` to the run length you want (about 100 is enough here). `--lr_schedule plateau` restores the old behaviour: halve the rate when val loss hasn't improved for `--lr_patience` (default 7) epochs and stop after 40. In the last two runs with patience 7, the rate was 8-16x smaller by epoch 50 and 256x smaller at the end, while val AIFitness had stopped improving by about epoch 30.
`model_weight_huber1_swa.weights.h5` is the average of the weights from the last `--swa_epochs` (default 20) epochs (stochastic weight averaging); it is rewritten after each of those epochs and its val loss is written to `log.txt` at the end. Averaging smooths out how much single checkpoints differ on individual scans. With `--lr_schedule plateau` an early stop can end training before averaging starts.
`--curve_roi` sets how training reads the curve that the loss compares with the manual AIF. `mask` (default, every run before this flag) averages the volume weighted by the whole mask map. `square` matches how the ROI is picked at inference: it scores every 3x3 in-plane square by its mean mask value, divided by the scan's best square, and takes a softmax-weighted average of the squares' curves with temperature `--square_temperature` (default 0.05, which puts nearly all the weight on the top 1-7 squares). The loss then rewards the model for ranking the square with the right curve first, which `--roi_method square` relies on and `square_fitness` otherwise has to fix with AIFitness at test time. The flag changes no weights: any checkpoint loads in either mode.
`--fitness_weight` (default 0, off) adds that many times the AIFitness points the predicted curve scores below the manual curve to the curve loss; there is no reward for scoring above it, which limits how far training can chase the metric away from the manual AIF. The weight was picked on `cosine_lr` with `--curve_roi square` over 24 training scans: the shortfall averaged 7.8 points (nonzero on 15/24 scans) against a Huber loss of 48, and a weight of 6 makes its gradient about half the size of the Huber gradient. On those scans the two gradients point mostly the same way (cosine 0.92), so expect the term to strengthen the pull toward the manual curve more than change its direction. With the term on, `loss`/`val_loss` include it (and checkpoints are picked by it), so they are not comparable with runs without it; `vf_fitness_shortfall` is logged separately.
`--init_weights <checkpoint>` starts training from a checkpoint (fine-tuning) and `--learning_rate` sets the starting rate (default 1e-3).

`--kernel_ao` and `--kernel_body` set the Conv3D kernel sizes of the first/last U-Net blocks and of the rest, as `x,y,z`. Keras applies a kernel to the input's axes in order, and the input is `(x, y, z, time)`, so `3,11,11` and `3,7,7` (every checkpoint before these flags, and still the default with `--grid resampled`) span 3 voxels in x, but 11 (7) in y and through the slices. On the native grid the defaults are `3,11,5` and `3,7,3`, which cover about the same anatomy (11 resampled slices of a 14-slice scan are about 5 native slices). `11,11,3` / `7,7,3` is wide in-plane and thin through the 4-5 mm slices, with the same parameter count and speed. Inference and `make_mosaics.py` read the kernel sizes from the checkpoint, so they need no flag. In-plane kernels (`kernel_inplane`) trained to the same train loss as `cosine_lr` but generalized worse (best val loss 53 vs 40, Public_Axial_Data 128 vs 22), and scored 106.2 vs 108.0 test AIFitness with `square_fitness`.

`--grid native` (the default) trains on each scan's own voxels instead of resampling every scan to 256x256x32; `--grid resampled` with its default kernels is the `cosine_lr` recipe and every run before the flag. The resampling makes 12-14-slice sites (USC, WashU, Banner) into 32 interpolated slices, while Public_Axial_Data (30 slices) and LLU (40) stay close to native, so the same kernel sees a different amount of anatomy per site, and the curve target is read through a blurred, resampled mask. On the native grid each scan is zero padded at the end of x, y and z to a multiple of 8 (12 and 14 slices become 16) and the curve target is the exact manual-mask curve. Time is still resampled to 32 frames. Native records go in their own folder (default `<dataset_path>/TFRecords_native`, or `--tfrecord_path`; about 22 GB, written on the first run), and need `--batch_size 1` and `--model_name best`. Each scan size is compiled once in the first epoch (about 30-40 s per size). The in-plane x/y swap augmentation happens in the dataset for this grid, since scans can be non-square. Inference and `make_mosaics.py` read the grid from the checkpoint (a `native_grid_input` layer) and crop the padding off the mask instead of resizing it.

On the 38-scan test set the native grid tied `cosine_lr` (108.5 vs 108.0 AIFitness with `square_fitness`, SWA vs best checkpoint); it is the default because it trains faster, its curve targets are exact, and it is the recipe cross-validated below (`native_base`).
Training uses bfloat16 mixed precision by default (`--mixed_precision 0` for float32). float16 is not used because this network's activations overflow it.
Runs are not bit-for-bit reproducible by default; `--deterministic 1` makes them reproducible at ~10-30% slower steps.
Training augments each scan on the GPU with random flips, in-plane axis swaps and intensity scaling (`--augment 0` to turn off); this does nothing at inference.
Scans are drawn per site in proportion to (site's scan count)^`--site_balance`: the default 0.5 shifts the mix toward small sites without repeating their few patients as often as equal weighting (0) would; 1 keeps the natural mix.
Each epoch the val loss is also computed per site (`val_loss_<site>` in TensorBoard, the history and `log.txt`). Besides `model_weight_huber1.weights.h5` (best pooled val loss), `model_weight_huber1_worst_site.weights.h5` keeps the epoch whose worst site had the lowest loss. This adds ~10 s per epoch. Checkpoints are saved in the native Keras weights format (`.weights.h5`); older `.h5` checkpoints still load.

To see all available options, run:
```bash
python main_vif.py -h
```

### Cross-validation

The 38-scan test set can't tell recipes apart: per-scan AIFitness differences between two models have an SD of about 8.5, so a mean difference needs to be about 4 points to be detectable, and two identical `cosine_lr` runs already differed by up to 3. Every change tried so far moved the mean by less than 2. Cross-validation scores all 383 scans instead, each by a model that never saw it (about 1.2 points detectable), and every fold is a separate training run, so a difference that holds across folds isn't one run's luck.

```bash
# once: 5 folds, split per site and subject (each site spread evenly, a subject's scans in one fold)
python make_cv_splits.py --dataset_path /media/network_mriphysics/USC-PPG/AI_training/loos_model --out_dir /media/network_mriphysics/USC-PPG/AI_training/weights/cv/splits
# per recipe: train all folds (resumes after the last finished fold), then score
./run_cv.sh native_base --grid native --kernel_ao 3,11,5 --kernel_body 3,7,3
# compare recipes (scores are cached in results/cv/cv_scores.csv)
python cv_score.py --recipes native_base <other recipe> --baseline native_base
```

`cv_failures.py` draws the scans whose ROI scored below `--threshold` % (default 85) of their manual ROI, or any `--scans`: the contrast-enhancement image on the manual and model slices, the mask map and the curves, with the manual artery's rank among the model's squares. Of the 23 such scans for `native_base`, about 7 were wrong picks (a vein, an end-slice dropout, a noise-dominated curve, a diluted segment); the rest were the other carotid or a different segment of the same one, with a slightly lower peak or higher tail.

`run_cv_ktrans.sh` checks what the picks do to the perfusion parameters: it fits the cross-validated scans that have a DCEPrep run with the manual, the model's and the production AIF (ROCKETSHIP, Patlak), and `cv_ktrans.py compare` reports GM/WM Ktrans and vp against the manual AIF. It needs a ROCKETSHIP checkout with the soft test-retest scripts (`ROCKETSHIP=<path>`).

Each fold trains on about 265 scans (70%), validates on about 41 and tests on about 76, so the scores are a little below a model trained on 80%, but the same for every recipe. `main_vif.py --split_dir` reads a fold's splits. Records are written one per scan (`scan_<site>__<file>.tfrecords`) in a folder all folds and recipes of a grid share; older folders with split-position names (`train_000-of-305...`) still work for single runs. A native-grid fold takes about 2 hours, so a recipe about 10. `cv_summary.txt` lists, per recipe and checkpoint (best, swa), the mean and per-site AIFitness, and against `--baseline` the mean paired difference with a 95% bootstrap CI and Wilcoxon p over participants and the difference in each fold.
