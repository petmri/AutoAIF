This is Keras/TensorFlow implementation for the Vascular Function Extraction Model (VFEM), forked from https://github.com/wallaceloos/vascular_function. A pretrained model is also provided.
### Requirements

 - TensorFlow 2.21+
 - Keras 3
 - Python 3.12 (tested)
 - Numpy
 - Scipy
 - Pandas

### Installation
`conda` and `venv` are recommended for managing your Python environments.
The easiest way to set up your environment is to use `venv`. For example:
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

<p align="justify">The data starts saved in gzipped NIFTI format following the radiological orientation. The data we used has a variety of dimensions, ranging from 208x256x40x50 to 320x320x14x64. Using the following methods, your dimensions should not matter unless they are significantly different, in which case you may modify the resample dimensions. At runtime, the image and mask are first normalized using the min-max normalization. Next, the image and mask are resampled to fit into the dimensions 256 x 256 x 32 x 32. The data is then converted into a TFRecord for efficiency with the TensorFlow pipeline.
</div>

### Inference

To use the model you can load the weights provided [here](https://github.com/petmri/AutoAIF/releases/download/v2.0.1/model_weight_huber1.h5) and run:

    python main_vif.py --mode inference --input_path /path/to/data/input_data.nii.gz \
    --model_weight_path /path/to/model_weight/weight.h5  \
    --save_output_path /path/to/folder/output/ \
    --save_image 1

`<file>_float_mask.nii` is the model's mask map and `<file>_mask.nii` the AIF ROI picked from it with `--roi_method`:
 - `top20`: the 20 highest voxels anywhere in the volume, often spread over 2+ slices.
 - `square`: the 3x3 in-plane square (one slice, like our manual ROIs) with the highest mean value.
 - `square_fitness` (default): of the 5 best, well-separated squares, the one whose curve has the highest AIFitness. On our 38 test scans this raised the mean AIFitness from 97 (`top20`) to 108, against 111 for the manual ROIs, and was better on every scan. It needs no manual label, but it picks by the same metric used to evaluate, so check the ROIs visually.

`make_mosaics.py` takes the same methods with `--roi_method` (default `square_fitness`); given more than one, e.g. `--roi_method top20 square_fitness`, each model is scored with each method.

<p align="justify">Checkpoints from before GroupNorm was added to every conv block (including the released weights above) are detected and loaded with the older layout automatically. The model will predict a vascular function and a 3D mask. It will automatically resample and apply the mask to the target image's original dimension, as well as provide figures on the predicted ROI and resulting VF curve. The pretrained model is exclusively using temporal loss (Huber). While spatial loss was available, we found that using only temporal loss gave the best results.

### Training
In order to train the model, please organize your input dataset by site. For example:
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
The data will be split 80:10:10 for each site by default. NIFTIs MUST BE 32-BIT.
The splits generated are recorded as text files in the checkpoint path. The model will read the splits files and use them if they are already there. TFRecords will not be written if they already exist.
The seed is currently fixed for reproducibility through the initial lines of code in all files.
To train the model you can run:

    python main_vif.py --mode training --dataset_path /path/to/dataset/ \
    --save_checkpoint_path  /path/to/save/save_weight/

The TFRecords are read in full every epoch (~35 GB), so if the dataset is on a network share, write them to local disk with `--tfrecord_path`. On a 1 GbE share, reading them made training about 6x slower:

    python main_vif.py --mode training --dataset_path /path/to/dataset/ \
    --save_checkpoint_path /path/to/save/save_weight/ --tfrecord_path /local/disk/TFRecords

Records written by an older version of the code are detected at startup; rebuild them with `--rebuild_tfrecords 1`.
Every conv in the U-Net is followed by GroupNorm (8 groups) before its LeakyReLU, which keeps activations in range at batch size 1. This also makes the model insensitive to each scan's overall intensity scale.
The curve loss is a Huber loss on the true and predicted curves, each divided by its pre-contrast baseline (the mean of the frames before the contrast arrives, found the same way AIFitness finds it). The first 10 resampled frames count `--early_frame_weight` (default 3) times as much as the rest. Runs before this flag was added effectively used 1, as Keras applied the weights per scan instead of per frame.
The learning rate follows a cosine from 1e-3 down to 1e-6 over `--epochs`, with no early stopping, so set `--epochs` to the run length you want (about 100 is enough here). `--lr_schedule plateau` restores the old behaviour: halve the rate when val loss hasn't improved for `--lr_patience` (default 7) epochs and stop after 40. In the last two runs with patience 7, the rate was 8-16x smaller by epoch 50 and 256x smaller at the end, while val AIFitness had stopped improving by about epoch 30.
`model_weight_huber1_swa.weights.h5` is the average of the weights from the last `--swa_epochs` (default 20) epochs (stochastic weight averaging); it is rewritten after each of those epochs and its val loss is written to `log.txt` at the end. Averaging smooths out how much single checkpoints differ on individual scans. With `--lr_schedule plateau` an early stop can end training before averaging starts.
`--curve_roi` sets how training reads the curve that the loss compares with the manual AIF. `mask` (default, every run before this flag) averages the volume weighted by the whole mask map. `square` matches how the ROI is picked at inference: it scores every 3x3 in-plane square by its mean mask value, divided by the scan's best square, and takes a softmax-weighted average of the squares' curves with temperature `--square_temperature` (default 0.05, which puts nearly all the weight on the top 1-7 squares). The loss then rewards the model for ranking the square with the right curve first, which `--roi_method square` relies on and `square_fitness` otherwise has to fix with AIFitness at test time. The flag changes no weights: any checkpoint loads in either mode.
`--fitness_weight` (default 0, off) adds that many times the AIFitness points the predicted curve scores below the manual curve to the curve loss; there is no reward for scoring above it, which limits how far training can chase the metric away from the manual AIF. The weight was picked on `cosine_lr` with `--curve_roi square` over 24 training scans: the shortfall averaged 7.8 points (nonzero on 15/24 scans) against a Huber loss of 48, and a weight of 6 makes its gradient about half the size of the Huber gradient. On those scans the two gradients point mostly the same way (cosine 0.92), so expect the term to strengthen the pull toward the manual curve more than change its direction. With the term on, `loss`/`val_loss` include it (and checkpoints are picked by it), so they are not comparable with runs without it; `vf_fitness_shortfall` is logged separately.
`--init_weights <checkpoint>` starts training from a checkpoint (fine-tuning) and `--learning_rate` sets the starting rate (default 1e-3). `run.sh` fine-tunes `cosine_lr` for 30 epochs from 1e-4 with the AIFitness term.
Training uses bfloat16 mixed precision by default (`--mixed_precision 0` for float32). float16 is not used because this network's activations overflow it.
Runs are not bit-for-bit reproducible by default; `--deterministic 1` makes them reproducible at ~10-30% slower steps.
Training augments each scan on the GPU with random flips, in-plane axis swaps and intensity scaling (`--augment 0` to turn off); this does nothing at inference.
Scans are drawn per site in proportion to (site's scan count)^`--site_balance`: the default 0.5 shifts the mix toward small sites without repeating their few patients as often as equal weighting (0) would; 1 keeps the natural mix.
Each epoch the val loss is also computed per site (`val_loss_<site>` in TensorBoard, the history and `log.txt`). Besides `model_weight_huber1.weights.h5` (best pooled val loss), `model_weight_huber1_worst_site.weights.h5` keeps the epoch whose worst site had the lowest loss. This adds ~10 s per epoch. Checkpoints are saved in the native Keras weights format (`.weights.h5`); older `.h5` checkpoints still load.

To see what other options there are, simply run
```python
python main_vif.py -h
```

### Evaluating Model (DEPRECATED)

To evaluate the model you can run:  
 
    python main_vif.py --mode eval --input_folder /path/to/data/folder/ \
    --model_weight_path  /path/to/model/weight.h5 --save_output_path /path/to/folder/to/save/results/
