#Vascular Input Function (VIF) Extraction deep learning model
import tensorflow as tf
tf.executing_eagerly()
import os
import shutil
import numpy as np
import random

tf.random.set_seed(0)
np.random.seed(0)
random.seed(0)
os.environ['PYTHONHASHSEED'] = str(0)

def seed_worker(worker_id):
    worker_seed = int(tf.random.uniform(shape=[], maxval=2**32, dtype=tf.int64))
    np.random.seed(worker_seed)
    random.seed(worker_seed)
# CODE ABOVE IS FOR REPRODUCIBILITY
# op determinism is opt-in (main_vif.py --deterministic 1) because it slows the Conv3D gradients

import argparse
import json
import datetime
import time
# tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
# import tensorrt
from scipy import ndimage
from tensorboard.plugins.hparams import api as hp
from matplotlib import colors as mcolors
# from tensorflow.keras import mixed_precision
import psutil
import time

# tf.debugging.set_log_device_placement(True)
os.environ["TF_GPU_THREAD_MODE"] = "gpu_private"
# tf.config.optimizer.set_jit(True)
# mixed_precision.set_global_policy('mixed_float16')

# os.environ["CUDA_VISIBLE_DEVICES"]="1"
physical_devices = tf.config.list_physical_devices('GPU')
# print(physical_devices)
# grow GPU memory as needed, so other processes can share the GPU; runs on the CPU when there is none
for device in physical_devices:
    tf.config.experimental.set_memory_growth(device, True)
AUTOTUNE = tf.data.AUTOTUNE

from model_vif import *
from utils_vif import *

X_DIM = 256
Y_DIM = 256
Z_DIM = 32
T_DIM = 32

def inference_mode(args, file):

    print('Loading data')
    volume_img = nib.load(args.input_path)
    print(volume_img.shape)
    volume_data = volume_img.get_fdata()

    print('Loading model')
    model, has_end_ss = load_vif_model(args.model_weight_path, (X_DIM, Y_DIM, Z_DIM, T_DIM))
    grid = model_grid(model)

    print(f'Preprocessing ({grid} grid)')
    vol_pre = preprocessing(volume_data, grid)

    print('Prediction')
    y_pred = model.predict(vol_pre)
    if isinstance(y_pred, dict):
        y_pred_mask = y_pred['cast']
        y_pred_vf = y_pred['vf']
        y_pred_end_ss = y_pred['end_of_steady_state']
    else:
        y_pred_mask, y_pred_vf, _, y_pred_end_ss = y_pred
    if has_end_ss:
        end_ss_frac = float(y_pred_end_ss[0, 0])
        # the model works on T_DIM resampled frames; report the index in the input's own frames
        n_frames = volume_data.shape[3]
        end_ss_idx = int(np.round(end_ss_frac * (n_frames - 1)))
        print(f'Predicted end of baseline: frame {end_ss_idx} of {n_frames} (0-indexed)')
    # y_pred_mask = y_pred_mask > 0.95
    y_pred_mask = y_pred_mask.astype(float)

    # re-apply thresholded mask to volume
    print('Resizing volume (padding)')
    mask = resize_mask(y_pred_mask, volume_data, grid)

    mask = mask.squeeze()
    mask_img = nib.Nifti1Image(mask, volume_img.affine)

    # remove .nii from file
    if file.endswith(".nii"):
        file = file[:-4]
    elif file.endswith(".nii.gz"):
        file = file[:-7]

    # isolate filename if path is included, grab path while we're at it
    if '/' in file:
        file = file.split('/')[-1]
        path = args.input_path[:-len(file)-5]
    nib.save(mask_img, args.save_output_path+ '/' + file + '_float_mask.nii')
    if has_end_ss:
        with open(os.path.join(args.save_output_path, file + '_steady_state.json'), 'w', encoding='utf-8') as f:
            json.dump({'SteadyStateEndTimeIndex': end_ss_idx, 'NumTimePoints': n_frames}, f, indent=2)
    roi = select_roi(mask, volume_data, args.roi_method)
    print(f'AIF ROI ({args.roi_method}): {int(roi.sum())} voxels')
    nib.save(nib.Nifti1Image(roi.astype(float), volume_img.affine), args.save_output_path + '/' + file + '_mask.nii')
    # quality check: flag ROIs whose curve scores low on AIFitness for review (see LOW_AIFITNESS)
    fitness = roi_fitness(volume_data[roi].mean(0))
    review = bool(fitness < LOW_AIFITNESS)
    if review:
        print(f'WARNING: AIF ROI scores {fitness:.1f} AIFitness (< {LOW_AIFITNESS}), review {file}_mask.nii')
    with open(os.path.join(args.save_output_path, file + '_aif_qc.json'), 'w', encoding='utf-8') as f:
        # null when the curve can't be scored (roi_fitness gives -inf, which isn't valid JSON)
        json.dump({'AIFitness': round(fitness, 2) if np.isfinite(fitness) else None, 'Review': review, 'ReviewBelowAIFitness': LOW_AIFITNESS,
                   'MaskMapPeak': float(mask.max()), 'RoiMethod': args.roi_method,
                   'RoiCenterVoxel': [int(round(v)) for v in np.argwhere(roi).mean(0)]}, f, indent=2)

    # remove rest of last file from input_path
    if args.input_path.endswith(".nii"):
        args.input_path = args.input_path[:-len(file)-5]
    elif args.input_path.endswith(".nii.gz"):
        args.input_path = args.input_path[:-len(file)-8]

    # remove last directory from input_path
    mask_dir = args.input_path[:-len(args.input_path.split('/')[-1])-1]
    mask_dir = mask_dir + '/masks'

    vf = y_pred_vf
    # plot vascular function
    if args.save_image == 1:
        plt.figure(figsize=(15,5), dpi=250)
        plt.subplot(1,2,1)
        plt.title('Vascular Function (VF): ' + file)
        # set axis titles
        plt.xlabel('t-slice', fontsize=19)
        plt.ylabel('Intensity:Baseline', fontsize=19)
        x = np.arange(len(vf[0]))
        plt.yticks(fontsize=19)
        plt.xticks(fontsize=19)
        baseline = get_baseline_from_curve(vf[0])
        plt.plot(x, vf[0] / baseline, 'r', label='Auto', lw=3)
        if has_end_ss:
            # x here is the resampled axis, so place the line on it rather than at end_ss_idx
            plt.axvline(end_ss_frac * (T_DIM - 1), color='orange', linestyle='--', lw=2, label='Pred end of baseline')
        # plot manual mask if it exists
        if os.path.isfile(mask_dir + '/' + file + '.nii') or os.path.isfile(path + '/aif.nii'):
            if os.path.isfile(mask_dir + '/' + file + '.nii'):
                img = nib.load(mask_dir + '/' + file + '.nii')
                mask = np.array(img.dataobj)
            elif os.path.isfile(path + '/aif.nii'):
                img = nib.load(path + '/aif.nii')
                mask = np.array(img.dataobj)
                mask = mask.squeeze()
            mask_crop = scipy.ndimage.zoom(mask, (X_DIM / mask.shape[0], Y_DIM / mask.shape[1], Z_DIM / mask.shape[2]), order=1)

            dce = nib.load(args.input_path + '/' + file + '.nii')
            dce_data = np.array(dce.dataobj)
            dce_data = (dce_data - np.min(dce_data)) / ((np.max(dce_data) - np.min(dce_data)))

            dce_crop = scipy.ndimage.zoom(dce_data, (X_DIM / dce_data.shape[0], Y_DIM / dce_data.shape[1], Z_DIM / dce_data.shape[2], T_DIM / dce_data.shape[3]), order=1)
            mask_crop = mask_crop.reshape(X_DIM, Y_DIM, Z_DIM, 1)

            roi_ = mask_crop * dce_crop
            num = np.sum(roi_, axis = (0, 1, 2), keepdims=False)
            den = np.sum(mask_crop, axis = (0, 1, 2), keepdims=False)
            intensities = num/(den+1e-8)
            intensities = np.asarray(intensities)
            baseline = get_baseline_from_curve(intensities)
            plt.plot(x, intensities / baseline, 'b', label='Manual', lw=3)
        plt.legend(loc="upper right", fontsize=16)
        plt.savefig(os.path.join(args.save_output_path, file+'_curve.svg'), bbox_inches="tight")
        plt.close()
        # print('Saved image at:', args.save_output_path)
        print('Vascular Function (VF) of ' + file + ' saved as image in: ', args.save_output_path)
        # overlay mask on image
        try:
            img = nib.load(args.input_path + '/' + file + '.nii')
        except:
            img = nib.load(args.input_path + '/' + file + '.nii.gz')
        img_data = img.get_fdata()
        img_data = img_data.squeeze()
        plt.figure(figsize=(15,5), dpi=250)
        plt.subplot(1,2,1)
        plt.title('Mask: ' + file)
        # find center of mass of mask
        com = ndimage.center_of_mass(mask)
        # round to nearest integer
        z_roi = np.round(com[2]).astype(int)
        # rotate image
        img_data = np.rot90(img_data, axes=(0,1))
        mask = np.rot90(mask, axes=(0,1))
        # remove axes
        plt.axis('off')
        plt.imshow(img_data[:,:,z_roi,3], cmap='gray')
        # overlay mask, values below 0.5 are transparent
        cmap = mcolors.LinearSegmentedColormap.from_list('custom cmap', [(0, 0, 0, 0), 'blue', 'green', 'red'])
        plt.imshow(mask[:,:,z_roi], cmap=cmap, alpha=0.7)
        plt.savefig(os.path.join(args.save_output_path, file + '_mask.svg'), bbox_inches="tight")
        plt.close()
        print('Saved masked image at:', args.save_output_path)

    return y_pred_vf, mask, volume_img

class timecallback(tf.keras.callbacks.Callback):
    def __init__(self):
        # use this value as reference to calculate cumulative time taken
        self.timetaken = time.perf_counter()

    def on_epoch_begin(self, epoch, logs = {}):
        self.epoch_time_start = time.perf_counter()
        
    def on_epoch_end(self, epoch, logs = {}):
        with open(os.path.join(args.save_checkpoint_path,'log.txt'), 'a') as f:
            f.write("\nTime elapsed: " + str((time.perf_counter() - self.timetaken)))
            f.write("\nEpoch time: " + str((time.perf_counter() - self.epoch_time_start)))
            f.write('\n')
        print("\nTime taken:", (time.perf_counter() - self.timetaken))
        print("Percentage of RAM used:", psutil.virtual_memory().percent)
        
# log file callback
class logcallback(tf.keras.callbacks.Callback):
    def __init__(self, log_file):
        self.lowest_loss = 1000000
        self.log_file = log_file
            
    def on_epoch_end(self, epoch, logs = {}):
        with open(self.log_file, 'a') as f:
            f.write(str(logs))
            f.write('\n')
        if logs.get('val_loss') < self.lowest_loss:
            self.lowest_loss = logs.get('val_loss')
            with open(self.log_file, 'a') as f:
                f.write("New lowest loss: " + str(self.lowest_loss))
                f.write('\n')
    
    def on_train_end(self, logs = {}):
        with open(self.log_file, 'a') as f:
            f.write("Lowest loss: " + str(self.lowest_loss))
            f.write('\n')

# per-site validation loss
class SiteValLoss(tf.keras.callbacks.Callback):
    """
    evaluates each site's val records separately at the end of every epoch and adds
    val_loss_<site> and val_loss_worst_site (the highest site loss) to the epoch logs.
    must come first in the callback list so ModelCheckpoint, TensorBoard, History and
    logcallback see the new keys.
    """
    def __init__(self, site_records, batch_size, log_file):
        super().__init__()
        self.site_records = site_records  # {site: [record paths]}
        self.batch_size = batch_size
        self.log_file = log_file
        self.lowest_worst = np.inf

    def on_epoch_end(self, epoch, logs=None):
        site_loss = {}
        for site, records in self.site_records.items():
            result = self.model.evaluate(get_eval_dataset(records, self.batch_size, model_grid(self.model)), verbose=0, return_dict=True)
            site_loss[site] = float(result['loss'])
            logs[f'val_loss_{site}'] = site_loss[site]
        worst_site = max(site_loss, key=site_loss.get)
        logs['val_loss_worst_site'] = site_loss[worst_site]
        summary = ", ".join(f"{s}: {l:.1f}" for s, l in site_loss.items())
        print(f"\nval_loss by site: {summary} (worst: {worst_site})")
        if site_loss[worst_site] < self.lowest_worst:
            self.lowest_worst = site_loss[worst_site]
            with open(self.log_file, 'a') as f:
                f.write(f"New lowest worst-site loss: {self.lowest_worst} ({worst_site})\n")
            
            
class WeightAverage(tf.keras.callbacks.Callback):
    """
    stochastic weight averaging: keeps the mean of the weights at the end of each of the last
    n_epochs epochs and saves it to path after every averaged epoch. the model has no BatchNorm
    (GroupNorm has no running statistics), so the averaged weights need no recalibration.
    at the end of training the averaged weights are also evaluated on val_data (must be finite) and logged.
    """
    def __init__(self, path, n_epochs, total_epochs, val_data, log_file):
        super().__init__()
        self.path = path
        self.start = max(total_epochs - n_epochs, 0)  # 0-based first averaged epoch
        self.val_data = val_data
        self.log_file = log_file
        self.average = None
        self.count = 0

    def on_epoch_end(self, epoch, logs=None):
        if epoch < self.start:
            return
        weights = self.model.get_weights()
        if self.average is None:
            self.average = [w.astype(np.float64) for w in weights]
        else:
            for a, w in zip(self.average, weights):
                a += (w - a) / (self.count + 1)
        self.count += 1
        self._with_average(lambda: self.model.save_weights(self.path), weights)
        print(f"\nSaved the average of the last {self.count} epochs' weights to {self.path}")

    def on_train_end(self, logs=None):
        if self.average is None:
            print("Training ended before weight averaging started; no averaged checkpoint")
            return
        result = self._with_average(lambda: self.model.evaluate(self.val_data, verbose=0, return_dict=True), self.model.get_weights())
        line = f"Averaged weights ({self.count} epochs) val: " + ", ".join(f"{k}: {float(v):.4f}" for k, v in result.items())
        print(line)
        with open(self.log_file, 'a') as f:
            f.write(line + '\n')

    def _with_average(self, fn, current):
        # swap the averaged weights in, run fn, then put the training weights back
        self.model.set_weights([a.astype(w.dtype) for a, w in zip(self.average, current)])
        try:
            return fn()
        finally:
            self.model.set_weights(current)


COSINE_MIN_LR = 1e-6

def cosine_lr(epoch, epochs, initial_lr, min_lr=COSINE_MIN_LR):
    """learning rate for a 0-based epoch: initial_lr at epoch 0, falling along a half cosine to min_lr at the last epoch"""
    progress = min(epoch / max(epochs - 1, 1), 1.0)
    return min_lr + 0.5 * (initial_lr - min_lr) * (1 + np.cos(np.pi * progress))


def get_subject_data(site_path):
    images_path = os.path.join(site_path, 'images')
    masks_path = os.path.join(site_path, 'masks')
    
    image_files = [f for f in os.listdir(images_path) if f.endswith('.nii') or f.endswith('.nii.gz')]
    mask_files = [f for f in os.listdir(masks_path) if f.endswith('.nii') or f.endswith('.nii.gz')]
    
    subject_data = {}
    for img in image_files:
        subject_id = img.split('_')[0] if '_' in img else img.split('.')[0]
        session_id = img.split('_')[1] if '_' in img else 'unknown'
        if subject_id not in subject_data:
            subject_data[subject_id] = {}
        if session_id not in subject_data[subject_id]:
            subject_data[subject_id][session_id] = {'image': None, 'mask': None}
        subject_data[subject_id][session_id]['image'] = os.path.join('images', img)
    
    for mask in mask_files:
        subject_id = mask.split('_')[0] if '_' in mask else mask.split('.')[0]
        session_id = mask.split('_')[1] if '_' in mask else 'unknown'
        if subject_id in subject_data and session_id in subject_data[subject_id]:
            subject_data[subject_id][session_id]['mask'] = os.path.join('masks', mask)
    
    return subject_data
        
def training_model(args, hparams=None):

    print("Tensorflow", tf.__version__)
    print("Keras", keras.__version__)

    DATASET_DIR = args.dataset_path
    # get names of folders in path
    sites = [f for f in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, f)) and not f.startswith('test') and not f.startswith('TF')]

    # randomly split each site into train, val, and test, 80/10/10 each
    train_set = []
    val_set = []
    test_set = []

    # cross-validation: the fold's splits come from --split_dir (see make_cv_splits.py); a copy goes
    # next to the checkpoints, where the code below and the scoring scripts read it
    if args.split_dir.strip():
        os.makedirs(args.save_checkpoint_path, exist_ok=True)
        for name in ('train_set.txt', 'val_set.txt', 'test_set.txt'):
            shutil.copyfile(os.path.join(args.split_dir, name), os.path.join(args.save_checkpoint_path, name))

    # if no splits exist, create them
    if not os.path.exists(os.path.join(args.save_checkpoint_path,'train_set.txt')) and not os.path.exists(os.path.join(args.save_checkpoint_path,'val_set.txt')) and not os.path.exists(os.path.join(args.save_checkpoint_path,'test_set.txt')):
        for site in sites:
            imgs = [f for f in os.listdir(os.path.join(DATASET_DIR, site, 'images')) if f.endswith('.nii') or f.endswith('.nii.gz')]
            subjects = [f.split('_')[0] for f in os.listdir(os.path.join(DATASET_DIR, site, 'images')) if f.endswith('.nii') or f.endswith('.nii.gz')]
            unique_subjects = sorted(list(set(subjects)))
            np.random.shuffle(unique_subjects)

            # Ensure all subjects' images are in the same split
            train_set.extend([site + '/' + img for img in imgs if img.split('_')[0] in unique_subjects[:int(0.8*len(unique_subjects))]])
            val_set.extend([site + '/' + img for img in imgs if img.split('_')[0] in unique_subjects[int(0.8*len(unique_subjects)):int(0.9*len(unique_subjects))]])
            test_set.extend([site + '/' + img for img in imgs if img.split('_')[0] in unique_subjects[int(0.9*len(unique_subjects)):]])

            # make folder for saving checkpoints
            if not os.path.exists(args.save_checkpoint_path):
                os.makedirs(args.save_checkpoint_path)
            # save sets in txt file in checkpoint folder
            if not os.path.exists(os.path.join(DATASET_DIR,'/TFRecords')) or not os.listdir(os.path.join(DATASET_DIR,'/TFRecords')):
                with open(os.path.join(args.save_checkpoint_path,'train_set.txt'), 'w') as f:
                    for item in train_set:
                        f.write("%s\n" % item)
                with open(os.path.join(args.save_checkpoint_path,'val_set.txt'), 'w') as f:
                    for item in val_set:
                        f.write("%s\n" % item)
                with open(os.path.join(args.save_checkpoint_path,'test_set.txt'), 'w') as f:
                    for item in test_set:
                        f.write("%s\n" % item)
    else:
        with open(os.path.join(args.save_checkpoint_path,'train_set.txt'), 'r') as f:
            train_set = f.read().splitlines()
            # reformat from raghav format (site,images/img,masks/img) to (site/img) if ',' is in any entry
            if ',' in train_set[0]:
                train_set = [f.split(',')[0] + '/' + f.split(',')[1].split('/')[1] for f in train_set]
                train_set = [f.replace('images', 'masks') for f in train_set]
                train_set = [f.replace('CMR1OWO','Public_Axial_Data') for f in train_set]

        with open(os.path.join(args.save_checkpoint_path,'val_set.txt'), 'r') as f:
            val_set = f.read().splitlines()
            if ',' in val_set[0]:
                val_set = [f.split(',')[0] + '/' + f.split(',')[1].split('/')[1] for f in val_set]
                val_set = [f.replace('images', 'masks') for f in val_set]
                val_set = [f.replace('CMR1OWO','Public_Axial_Data') for f in val_set]
        with open(os.path.join(args.save_checkpoint_path,'test_set.txt'), 'r') as f:
            test_set = f.read().splitlines()
            if ',' in test_set[0]:
                test_set = [f.split(',')[0] + '/' + f.split(',')[1].split('/')[1] for f in test_set]
                test_set = [f.replace('images', 'masks') for f in test_set]
                test_set = [f.replace('CMR1OWO','Public_Axial_Data') for f in test_set]

    # copy test imgs to test folder
    if not os.path.exists(os.path.join(DATASET_DIR, 'test')):
        os.makedirs(os.path.join(DATASET_DIR, 'test'))
        os.makedirs(os.path.join(DATASET_DIR, 'test', 'images'))
        os.makedirs(os.path.join(DATASET_DIR, 'test', 'masks'))
        for img in test_set:
            img_path = os.path.join(DATASET_DIR, img.replace('/', '/images/'))
            mask_path = os.path.join(DATASET_DIR, img.replace('/', '/masks/').replace('desc-hmc_DCE', 'label-AIF_mask'))
            os.system(f'cp {img_path} {os.path.join(DATASET_DIR, "test", "images")}')
            os.system(f'cp {mask_path} {os.path.join(DATASET_DIR, "test", "masks")}')

    print('Training')
    len1 = len(train_set)
    len2 = len(val_set)
    len3 = len(test_set)

    # log inputs
    with open(os.path.join(args.save_checkpoint_path,'log.txt'), 'w') as f:
        f.write("Train: " + str(len1) + '\n')
        f.write("Val: " + str(len2) + '\n')
        f.write("Test: " + str(len3) + '\n')
        f.write("Batch size: " + str(args.batch_size) + '\n')
        # all command-line settings, so runs can be told apart later
        f.write("Args: " + str(vars(args)) + '\n')
    print("Train:", len1)
    print("Val:", len2)
    print("Test:", len3)

    # how training reads the curve from the mask map; the weights don't depend on it
    curve_kwargs = dict(curve_roi=args.curve_roi, square_temperature=args.square_temperature)
    # U-Net kernel sizes along (x, y, z); inference reads them from the checkpoint
    kernel_kwargs = dict(kernel_size_ao=parse_kernel_size(args.kernel_ao), kernel_size_body=parse_kernel_size(args.kernel_body),
                         native_grid=args.grid == 'native')
    if args.mode == "hp_tuning":
        model = unet3d_best( img_size        = (X_DIM, Y_DIM, Z_DIM, T_DIM),
                        kernel_size_ao  = eval(hparams[HP_KERNEL_SIZE_FIRST_LAST]),
                        kernel_size_body= eval(hparams[HP_KERNEL_SIZE_BODY]),
                        augment=args.augment == 1,
                        early_frame_weight=args.early_frame_weight,
                        **curve_kwargs,
                        )
    elif args.model_name == "attn":
        print("Using attention with lr strategy")
        model = unet3d_attention( img_size        = (X_DIM, Y_DIM, Z_DIM, T_DIM), augment=args.augment == 1, early_frame_weight=args.early_frame_weight, **curve_kwargs, **kernel_kwargs)
    elif args.model_name == "modified_attn":
        print("Using modified attention with lr strategy")
        model = unet3d_modified_attention( img_size        = (X_DIM, Y_DIM, Z_DIM, T_DIM), augment=args.augment == 1, early_frame_weight=args.early_frame_weight, **curve_kwargs, **kernel_kwargs)
    elif args.model_name == "best":
        print("Using best model")
        model = unet3d_best( img_size        = (X_DIM, Y_DIM, Z_DIM, T_DIM), augment=args.augment == 1, early_frame_weight=args.early_frame_weight, **curve_kwargs, **kernel_kwargs)
    
#     keras.utils.plot_model(model, "model.png", show_shapes=True)

    # fine-tuning: start from a checkpoint instead of random weights
    if args.init_weights.strip():
        print('Initializing from', args.init_weights)
        if not load_vif_weights(model, args.init_weights):
            print('WARNING: the end-of-steady-state head starts untrained')
    # recompile for the curve loss's AIFitness term and the starting learning rate
    compile_vif_model(model, args.early_frame_weight, args.fitness_weight, args.learning_rate)

    if args.mode == "hp_tuning":
        # batch_size = hparams[HP_BATCH_SIZE]
        batch_size = args.batch_size
    else:
        batch_size = args.batch_size
    
    # if TFRecords directory does not exist or is empty, write TFRecords
    # records are read every epoch, so keep them on local disk when the dataset is on a network share
    TFRecord_path = args.tfrecord_path if args.tfrecord_path.strip() else os.path.join(DATASET_DIR, 'TFRecords_native' if args.grid == 'native' else 'TFRecords')
    if args.rebuild_tfrecords == 1 and os.path.exists(TFRecord_path):
        print('Rebuilding TFRecords to include updated labels.')
        for tfrecord_file in os.listdir(TFRecord_path):
            if tfrecord_file.endswith('.tfrecords'):
                os.remove(os.path.join(TFRecord_path, tfrecord_file))

    if is_split_record_folder(TFRecord_path):
        # older layout: one record per scan, named by its position in this run's split (train_000 is train_set[0])
        train_records = sorted(os.path.join(TFRecord_path, f) for f in os.listdir(TFRecord_path) if f.startswith('train') and f.endswith('.tfrecords'))
        val_records = sorted(os.path.join(TFRecord_path, f) for f in os.listdir(TFRecord_path) if f.startswith('val') and f.endswith('.tfrecords'))
    else:
        # one record per scan, named after the scan, so any split (e.g. every cross-validation fold) can
        # share the folder; write the ones this split needs that aren't there yet
        os.makedirs(TFRecord_path, exist_ok=True)
        missing = [scan for scan in train_set + val_set if not os.path.exists(scan_record_path(TFRecord_path, scan))]
        if missing:
            print(f'Writing {len(missing)} TFRecords to {TFRecord_path}')
        for i, scan in enumerate(missing):
            print(f'writing record {i + 1} of {len(missing)}: {scan}')
            write_scan_record(DATASET_DIR, scan, scan_record_path(TFRecord_path, scan), args.grid)
        # in split order, which the site balancing and per-site val loss below rely on
        train_records = [scan_record_path(TFRecord_path, scan) for scan in train_set]
        val_records = [scan_record_path(TFRecord_path, scan) for scan in val_set]
    if not tfrecords_are_current(sorted(train_records), args.grid) or not tfrecords_are_current(sorted(val_records), args.grid):
        raise RuntimeError(f'TFRecords in {TFRecord_path} are out of date (written by an older serialize_example) or not on the '
                           f'{args.grid} grid; rerun with --rebuild_tfrecords 1, or point --tfrecord_path at a folder for {args.grid} records')

    # records are in split order (train_records[i] is train_set[i]), so a record's index gives its site
    train_records = list(train_records)
    train_sites = None
    if args.site_balance != 1.0:
        if len(train_records) == len(train_set):
            train_sites = [scan.split('/')[0] for scan in train_set]
            print(f"Site sampling probabilities (site_balance={args.site_balance}):",
                  {site: round(p, 3) for site, p in site_sampling_weights(train_sites, args.site_balance).items()})
        else:
            print(f"WARNING: {len(train_records)} train records but {len(train_set)} train scans; the records are from a different split, "
                  "so site balancing is off (rerun with --rebuild_tfrecords 1)")
    # native-grid scans may not be square in-plane, so their x/y swap happens in the dataset (see random_inplane_swap)
    train_data = get_batched_dataset(train_records, batch_size=batch_size, shuffle_size=50,
                                     file_sites=train_sites, site_balance=args.site_balance, grid=args.grid,
                                     inplane_swap=args.grid == 'native' and args.augment == 1)
    val_data = get_batched_dataset(val_records, batch_size=batch_size, shuffle_size=1, grid=args.grid)

    log_file = os.path.join(args.save_checkpoint_path,'log.txt')
    callbacks_site = []
    if len(val_records) == len(val_set):
        site_records = {}
        for record, scan in zip(val_records, val_set):
            site_records.setdefault(scan.split('/')[0], []).append(record)
        print("Val scans per site:", {site: len(records) for site, records in site_records.items()})
        callbacks_site = [SiteValLoss(site_records, batch_size, log_file)]
    else:
        print(f"WARNING: {len(val_records)} val records but {len(val_set)} val scans; the records are from a different split, "
              "so per-site val loss is off (rerun with --rebuild_tfrecords 1)")

    model_path = os.path.join(args.save_checkpoint_path,'model_weight_huber1.weights.h5')

    if args.lr_schedule == 'cosine':
        # one cosine from the initial LR down to COSINE_MIN_LR over --epochs; no early stop, so the low-LR end is reached
        initial_lr = float(model.optimizer.learning_rate.numpy())
        lr_callbacks = [tf.keras.callbacks.LearningRateScheduler(
            lambda epoch: cosine_lr(epoch, args.epochs, initial_lr, COSINE_MIN_LR))]
    elif args.lr_schedule == 'plateau':
        lr_callbacks = [tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=args.lr_patience, min_lr=1e-15),
                        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=40)]
    else:
        raise ValueError(f"--lr_schedule must be cosine or plateau, not {args.lr_schedule}")
    save_model = tf.keras.callbacks.ModelCheckpoint(model_path, verbose=1, monitor='val_loss', save_best_only=True, save_weights_only=True)
    if callbacks_site:
        # second checkpoint: the epoch whose worst site did best
        worst_site_path = os.path.join(args.save_checkpoint_path,'model_weight_huber1_worst_site.weights.h5')
        callbacks_site.append(tf.keras.callbacks.ModelCheckpoint(worst_site_path, verbose=1, monitor='val_loss_worst_site', mode='min', save_best_only=True, save_weights_only=True))
    swa_callbacks = []
    if args.swa_epochs > 0:
        swa_path = os.path.join(args.save_checkpoint_path, 'model_weight_huber1_swa.weights.h5')
        # one finite pass over val (val_data repeats forever, so evaluate on it would never return)
        swa_callbacks = [WeightAverage(swa_path, args.swa_epochs, args.epochs, get_eval_dataset(sorted(val_records), batch_size, args.grid), log_file)]
    if args.mode == "hp_tuning":
        log_dir = "logs/hp_tuning/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    else:
        log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    tensorboard_callback = tf.keras.callbacks.TensorBoard(log_dir=log_dir, histogram_freq=1, profile_batch="70, 80")

    if args.mode == "hp_tuning":
        callbackscallbac  = callbacks_site + [save_model] + lr_callbacks + swa_callbacks + [tensorboard_callback, hp.KerasCallback(log_dir, hparams), logcallback(log_file)]
    else:
        callbackscallbac  = callbacks_site + [save_model] + lr_callbacks + swa_callbacks + [timecallback(), tensorboard_callback, logcallback(log_file)]

    print('Training')
    history = model.fit(
        train_data,
        validation_data=val_data,
        steps_per_epoch=len1//batch_size,
        epochs=args.epochs,
        validation_steps=len2//batch_size,
        callbacks = callbackscallbac,
    )

    try:
        np.save(os.path.join(args.save_checkpoint_path,'history.npy'), history.history)
        plot_history(os.path.join(args.save_checkpoint_path,'history.npy'), os.path.join(args.save_checkpoint_path,'history.png'))
    except:
        print("plot took a fat L")
    
    print("End")


if __name__== "__main__":

    parser = argparse.ArgumentParser(description="VIF model")
    parser.add_argument("--mode", type=str, default="inference", help="training mode (training) or inference mode (inference) or hyperparameter tuning mode (hp_tuning)")
    parser.add_argument("--dataset_path", type=str, default=" ", help="path to dataset")
    parser.add_argument("--save_output_path", type=str, default=" ", help="path to save model results")
    parser.add_argument("--save_checkpoint_path", type=str, default=" ", help="path to save model's checkpoint")
    parser.add_argument("--model_weight_path", type=str, default=" ", help="file of the model's checkpoint")
    parser.add_argument("--model_name", type=str, default="best", help="best; attn and modified_attn don't build with Keras 3")
    parser.add_argument("--input_path", type=str, default=" ", help="input image path")
    parser.add_argument("--epochs", type=int, default=200, help="number of epochs")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size")
    parser.add_argument("--input_folder", type=str, default=" ", help="path of the folder to be evaluated")
    parser.add_argument("--save_image", type=int, default=0, help="save the vascular function as image")
    parser.add_argument("--rebuild_tfrecords", type=int, default=0, help="set to 1 to delete and rewrite the TFRecords (required after the record format changes)")
    parser.add_argument("--tfrecord_path", type=str, default=" ", help="folder for the TFRecords (default: <dataset_path>/TFRecords_native, or <dataset_path>/TFRecords with --grid resampled); local disk is much faster than a network share")
    parser.add_argument("--deterministic", type=int, default=0, help="set to 1 for bit-reproducible runs (slower Conv3D gradients)")
    parser.add_argument("--augment", type=int, default=1, help="random flips, in-plane transposes and intensity scaling during training (0 to turn off)")
    parser.add_argument("--site_balance", type=float, default=0.5, help="draw training scans per site in proportion to (site's scan count)**site_balance: 1 = natural mix, 0 = every site equally, 0.5 = in between")
    parser.add_argument("--early_frame_weight", type=float, default=3.0, help="weight of the first 10 (resampled) frames relative to the rest in the curve loss; 1 weights all frames equally, which is what runs before this flag got")
    parser.add_argument("--lr_schedule", type=str, default="cosine", help="cosine: decay the learning rate from 1e-3 to 1e-6 over --epochs (no early stop); plateau: halve it when val loss stalls for --lr_patience epochs, early stop after 40 (what runs before this flag got)")
    parser.add_argument("--lr_patience", type=int, default=7, help="epochs without val loss improvement before halving the learning rate (--lr_schedule plateau only)")
    parser.add_argument("--roi_method", type=str, default="square_fitness", choices=ROI_METHODS, help="inference: how the AIF ROI (<file>_mask.nii) is picked from the mask map. top20: 20 highest voxels anywhere; square: best 3x3 square in one slice, like the manual ROIs; square_fitness: of the 5 best squares, the one whose curve has the highest AIFitness")
    parser.add_argument("--swa_epochs", type=int, default=20, help="also save model_weight_huber1_swa.weights.h5, the average of the weights from the last N of --epochs epochs (0 to turn off)")
    parser.add_argument("--curve_roi", type=str, default="mask", choices=CURVE_ROIS, help="training: how the curve that the loss compares to the manual AIF is read from the mask map. mask: mean weighted by the whole map (what runs before this flag got); square: soft pick of the best 3x3 square, matching --roi_method square at inference")
    parser.add_argument("--square_temperature", type=float, default=SQUARE_TEMPERATURE, help="--curve_roi square only: softmax temperature over the squares' mean mask values; lower is closer to a hard pick of the top square")
    parser.add_argument("--fitness_weight", type=float, default=0.0, help="training: add this times the AIFitness points the predicted curve scores below the manual curve to the curve loss (0 = off, what runs before this flag got); see README for how the default suggestion was picked")
    parser.add_argument("--init_weights", type=str, default=" ", help="training: start from this checkpoint instead of random weights (fine-tuning)")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="training: starting learning rate (the cosine schedule decays it to 1e-6)")
    parser.add_argument("--kernel_ao", type=str, default=None, help="training: Conv3D kernel size of the first and last U-Net blocks along x,y,z (the input is x, y, z, time). Default 3,11,5 on the native grid and 3,11,11 on the resampled grid, which cover about the same anatomy. Inference reads it from the checkpoint")
    parser.add_argument("--kernel_body", type=str, default=None, help="training: Conv3D kernel size of the other U-Net blocks along x,y,z. Default 3,7,3 on the native grid and 3,7,7 on the resampled grid; see --kernel_ao")
    parser.add_argument("--split_dir", type=str, default=" ", help="training: read train/val/test_set.txt from this folder (a cross-validation fold from make_cv_splits.py) instead of the checkpoint folder")
    parser.add_argument("--grid", type=str, default="native", choices=GRIDS, help="training: the voxel grid the model sees. native (default): each scan's own voxels, zero padded to a multiple of 8 (needs --batch_size 1 and --model_name best; records default to <dataset_path>/TFRecords_native); resampled: every scan zoomed to 256x256x32 (cosine_lr and every run before this flag). Time is resampled to 32 frames either way. Inference reads it from the checkpoint")
    parser.add_argument("--mixed_precision", type=int, default=1, help="train with bfloat16 compute and float32 outputs/loss (training modes only)")

    args = parser.parse_args()

    if args.mode == 'training' and args.model_name in ('attn', 'modified_attn'):
        parser.error(f"--model_name {args.model_name} can't be built with Keras 3 (its attention blocks call tf.matmul on Keras tensors); use best")
    if args.grid == 'native' and args.mode != 'inference' and (args.batch_size != 1 or args.model_name != 'best'):
        # native-grid scans differ in size, and the attention blocks reshape to a fixed size
        parser.error('--grid native needs --batch_size 1 and --model_name best; use --grid resampled for other settings')
    if args.grid == 'native' and args.mode == 'hp_tuning':
        parser.error('hp_tuning builds fixed-size models; use --grid resampled')
    # kernels not given: the grid's defaults, written back so log.txt records what was trained
    default_ao, default_body = default_kernel_sizes(args.grid)
    args.kernel_ao = args.kernel_ao or ','.join(map(str, default_ao))
    args.kernel_body = args.kernel_body or ','.join(map(str, default_body))
    try:
        parse_kernel_size(args.kernel_ao), parse_kernel_size(args.kernel_body)
    except ValueError as e:
        parser.error(str(e))

    # both must be set before any model is built
    if args.deterministic == 1:
        os.environ['TF_DETERMINISTIC_OPS'] = '1'
        os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
        tf.config.experimental.enable_op_determinism()
    if args.mixed_precision == 1 and args.mode in ("training", "hp_tuning"):
        # bfloat16, not float16: this network's activations exceed float16's range (~6.5e4)
        tf.keras.mixed_precision.set_global_policy('mixed_bfloat16')

    if args.mode == "inference":
        print('Mode:', args.mode)
        # If input_path is a folder, then it will process all the images in the folder
        # If input_path is a file, then it will process the image
        if os.path.isdir(args.input_path):
            files = os.listdir(args.input_path)
            for file in files:
                if file.endswith(".nii") or file.endswith(".nii.gz"):
                    print('Input:', file)
                    args.input_path = os.path.join(args.input_path, file)
                    print(args.input_path)
                    vf, mask, bozo = inference_mode(args, file)
        else:
            print('Input:', args.input_path)
            vf, mask, bozo = inference_mode(args, args.input_path)
    elif args.mode == "training":
        print('Mode:', args.mode)
        training_model(args)
    elif args.mode == "hp_tuning":
        print('Mode:', args.mode)
        # HP_BATCH_SIZE = hp.HParam('batch_size', hp.Discrete([1, 2, 4, 8, 16]))
        # HP_DROPOUT = hp.HParam('dropout', hp.Discrete([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]))
        HP_LR = hp.HParam('learning_rate', hp.Discrete([0.0001, 0.0005, 0.001, 0.005, 0.01]))
        # HP_LOSS_WEIGHTS = hp.HParam('loss_weights', hp.Discrete([[0, 1, 0], [0, 0.7, 0.3], [0.3, 0.7, 0]]))
        # HP_OPTIMIZER = hp.HParam('optimizer', hp.Discrete(['adam', 'sgd', 'rmsprop']))
        HP_KERNEL_SIZE_FIRST_LAST = hp.HParam('kernel_size_ao', hp.Discrete(['(3, 3, 3)', '(5, 5, 5)', '(7, 7, 7)', '(9, 9, 9)', '(11, 11, 11)', '(3, 7, 7)', '(3, 9, 9)', '(3, 11, 11)', '(5, 7, 7)', '(5, 9, 9)', '(5, 11, 11)', '(7, 9, 9)', '(7, 11, 11)', '(9, 11, 11)']))
        HP_KERNEL_SIZE_BODY = hp.HParam('kernel_size_body', hp.Discrete(['(3, 3, 3)', '(5, 5, 5)', '(7, 7, 7)', '(9, 9, 9)', '(3, 7, 7)', '(3, 9, 9)', '(3, 11, 11)', '(5, 7, 7)', '(5, 9, 9)', '(5, 11, 11)', '(7, 9, 9)', '(7, 11, 11)']))
        # HP_VF_LOSS = hp.HParam('vf_loss', hp.Discrete(['mae', 'mse', 'mape', 'msle', 'huber_loss']))
        # METRIC_MAE = 'mean_absolute_error'

        session_num = 0
        # run hyperparameter tuning with dropout and optimizer
        # for loss_weights in HP_LOSS_WEIGHTS.domain.values:
        for kernel_size_body in (HP_KERNEL_SIZE_BODY.domain.values):
            for kernel_size_ao in (HP_KERNEL_SIZE_FIRST_LAST.domain.values):
        # for dropout_rate in (HP_DROPOUT.domain.values):
        #     for optimizer in (HP_OPTIMIZER.domain.values):
                hparams = {
                    # HP_DROPOUT: dropout_rate,
                    # HP_OPTIMIZER: optimizer,
                    HP_KERNEL_SIZE_FIRST_LAST : kernel_size_ao,
                    HP_KERNEL_SIZE_BODY : kernel_size_body
                    # HP_LOSS_WEIGHTS : loss_weights
                }
                run_name = f"run-{session_num}-{kernel_size_ao}-{kernel_size_body}"
                if os.path.exists(os.path.join(args.save_checkpoint_path, run_name)):
                    print('Skipping:', run_name)
                    session_num += 1
                    continue
                print('--- Starting trial: %s' % run_name)
                print({h.name: hparams[h] for h in hparams})
                args.save_checkpoint_path = os.path.join(args.save_checkpoint_path, run_name)
                training_model(args, hparams)
                # remove last directory from save_checkpoint_path
                args.save_checkpoint_path = args.save_checkpoint_path[:-len(run_name)-1]
                session_num += 1

    else:
        print('Error: mode not found!')
