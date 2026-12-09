# This script will take multiple model paths and use each to plot a curve of a single image prediction
import tensorflow as tf
tf.executing_eagerly()
import os
import numpy as np
import random
import csv

tf.random.set_seed(0)
np.random.seed(0)
random.seed(0)
os.environ['PYTHONHASHSEED'] = str(0)

tf.config.experimental.enable_op_determinism()

def seed_worker(worker_id):
    worker_seed = int(tf.random.uniform(shape=[], maxval=2**32, dtype=tf.int64))
    np.random.seed(worker_seed)
    random.seed(worker_seed)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
# CODE ABOVE IS FOR REPRODUCIBILITY

import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
# import tensorrt
import nibabel as nib
from matplotlib import colors as mcolors
from PIL import Image

from model_vif import *
from utils_vif import *
from aif_metric import *

# List of model weight paths
model_paths = ['/media/network_mriphysics/USC-PPG/AI_training/weights/cosine_lr/model_weight_huber1.weights.h5', '/media/network_mriphysics/USC-PPG/AI_training/weights/cosine_lr/model_weight_huber1_worst_site.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/square_roi/model_weight_huber1.weights.h5', '/media/network_mriphysics/USC-PPG/AI_training/weights/square_roi/model_weight_huber1_worst_site.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/square_roi/model_weight_huber1_swa.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/fitness_ft/model_weight_huber1.weights.h5', '/media/network_mriphysics/USC-PPG/AI_training/weights/fitness_ft/model_weight_huber1_worst_site.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/fitness_ft/model_weight_huber1_swa.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/fitness_ft_ctrl/model_weight_huber1.weights.h5', '/media/network_mriphysics/USC-PPG/AI_training/weights/fitness_ft_ctrl/model_weight_huber1_worst_site.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/fitness_ft_ctrl/model_weight_huber1_swa.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/kernel_inplane/model_weight_huber1.weights.h5', '/media/network_mriphysics/USC-PPG/AI_training/weights/kernel_inplane/model_weight_huber1_worst_site.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/kernel_inplane/model_weight_huber1_swa.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/native_grid/model_weight_huber1.weights.h5', '/media/network_mriphysics/USC-PPG/AI_training/weights/native_grid/model_weight_huber1_worst_site.weights.h5',
               '/media/network_mriphysics/USC-PPG/AI_training/weights/native_grid/model_weight_huber1_swa.weights.h5']

def model_label(path):
    """
    name a weight file by its run folder; when one folder has several weight files,
    add the file's suffix (model_weight_huber1[.weights].h5 -> best, ..._worst_site[.weights].h5 -> worst_site)
    """
    run_dir = os.path.dirname(path)
    run = os.path.basename(run_dir)
    if sum(os.path.dirname(p) == run_dir for p in model_paths) == 1:
        return run
    stem = os.path.basename(path).removesuffix('.h5').removesuffix('.weights')
    suffix = stem.replace('model_weight_huber1', '').strip('_') or 'best'
    return f'{run}_{suffix}'

model_names = [model_label(path) for path in model_paths]
assert len(set(model_names)) == len(model_names), f'model names are not unique: {model_names}'
print(model_names)

# ensembles: average the members' (full-size, 0-1) mask maps, then pick the ROI as for a single model
ensembles = {
    'ensemble_best3': ['cosine_lr_best', 'square_roi_best', 'fitness_ft_best'],
    'ensemble_all6': ['cosine_lr_best', 'cosine_lr_worst_site', 'square_roi_best',
                      'square_roi_worst_site', 'fitness_ft_best', 'fitness_ft_worst_site'],
}
for ensemble, members in ensembles.items():
    missing = [m for m in members if m not in model_names]
    assert not missing, f'{ensemble} members not in model_paths: {missing}'

# how each mask map becomes an ROI (see ROI_METHODS in utils_vif.py); with more than one method,
# every model/ensemble is scored with each and its name gets the method appended (e.g. cosine_lr_best_square_fitness)
parser = argparse.ArgumentParser(description="score models (and ensembles) on the test images and make curve/mask mosaics")
parser.add_argument("--roi_method", "--roi_methods", dest="roi_methods", nargs="+", choices=ROI_METHODS, default=['square_fitness'],
                    help="one or more ways to pick the AIF ROI from each mask map, e.g. --roi_method top20 square_fitness")
# unknown flags are an error rather than silently ignored
roi_methods = parser.parse_args().roi_methods
print('ROI methods:', roi_methods)
# everything that gets a curve, a mask and a quality, in plotting order: (output name, mask map name, roi method)
outputs = [(name if len(roi_methods) == 1 else f'{name}_{method}', name, method)
           for method in roi_methods for name in model_names + list(ensembles)]
output_names = [output for output, _, _ in outputs]

# build and load each model once instead of once per image
models = {}
def get_model(i):
    if i not in models:
        # works for checkpoints from before and after GroupNorm was added to every conv block
        models[i] = load_vif_model(model_paths[i], (X_DIM, Y_DIM, Z_DIM, T_DIM))[0]
    return models[i]

# Path to image folder
image_folder = '/media/network_mriphysics/USC-PPG/AI_training/loos_model/test/images'
output_folder = '/media/network_mriphysics/USC-PPG/AI_training/results/native_grid'

def process_image(image_path):
    # Load image
    volume_img = nib.load(image_path)
    volume_data = volume_img.get_fdata()
    # model input per voxel grid (resampled or native, read from each checkpoint)
    vol_pre = {}

    vfs = []
    masks = []
    peak_index = []
    mask_maps = {}
    for i, model_weight in enumerate(model_paths):
        print(i, model_names[i], model_weight)
        model = get_model(i)

        grid = model_grid(model)
        if grid not in vol_pre:
            vol_pre[grid] = preprocessing(volume_data, grid)
        y_pred_mask, y_pred_vf = model.predict(vol_pre[grid])[:2]
        y_pred_mask = y_pred_mask.astype(float)
        mask_maps[model_names[i]] = resize_mask(y_pred_mask, volume_data, grid)
    for ensemble, members in ensembles.items():
        mask_maps[ensemble] = np.mean([mask_maps[m] for m in members], axis=0)

    for name, map_name, method in outputs:
        mask_thresholded = select_roi(mask_maps[map_name].squeeze(), volume_data, method).astype(float)
        mask_img = nib.Nifti1Image(mask_thresholded.astype(float), volume_img.affine)
        if not os.path.exists(output_folder):
            os.makedirs(output_folder)
        nib.save(mask_img, os.path.join(output_folder, image_path.split('/')[-1].split('.')[0] + '_' + name + '_mask.nii'))

        # get new curve from masked volume
        vf = volume_data[mask_thresholded > 0].mean(0)[np.newaxis]
        # vf = y_pred_vf
        vfs.append(vf)
        masks.append(mask_thresholded)
        peak_index.append(np.argmax(vf))

    peak_index = max(set(peak_index), key=peak_index.count)
    # plot prediction
    x = np.arange(len(vfs[0][0]))
    plt.figure(figsize=(15,7), dpi=200)
    colors = ['r', 'g', 'c', 'm', 'y', 'k', 'tab:orange', 'tab:gray', 'tab:brown', 'tab:pink', 'tab:olive', 'tab:purple', 'lime', 'navy']
    quals = {}
    # for model in model_names:
    #     quals[model] = []

    for i, vf in enumerate(vfs):
#         plt.title('Vascular Function (VF): ' + image_path)
        # set axis titles
        plt.xlabel('Frame', fontsize=50)
        plt.ylabel('Signal Intensity', fontsize=50)
        plt.yticks(fontsize=50)
        plt.xticks(fontsize=50)
        # text of ultimate quality
        # get avg baseline (points before peak and change <75% of first point)
        baseline = get_baseline_from_curve(vf[0])
        qual = tf.get_static_value(quality_ultimate_new(vf[0] / baseline))
        quals[output_names[i]] = qual
        # plt.text(10, 1+0.25*(i+1), 'ult: ' + str(round(qual, 2)), fontsize=10, color=colors[i])
        # plt.text(15, 1+0.25*(i+1), 'ptm: ' + str(round(tf.get_static_value(quality_peak_new(vf[0] / baseline)), 2)), fontsize=10, color=colors[i])
        # plt.text(20, 1+0.25*(i+1), 'tail: ' + str(round(tf.get_static_value(quality_tail_new(vf[0] / baseline)), 2)), fontsize=10, color=colors[i])
        # plt.text(25, 1+0.25*(i+1), 'btm: ' + str(round(tf.get_static_value(quality_base_to_mean_new(vf[0] / baseline)), 2)), fontsize=10, color=colors[i])
        # plt.text(30, 1+0.25*(i+1), 'AT: ' + str(round(tf.get_static_value(quality_peak_time_new(vf[0] / baseline)), 2)), fontsize=10, color=colors[i])
        # plt.text(35, 1+0.25*(i+1), 'peak: ' + str(round(np.max(vf[0] / baseline), 2)), fontsize=10, color=colors[i])
        # plt.text(40, 1+0.25*(i+1), 'mean: ' + str(round(np.mean(vf[0] / baseline), 2)), fontsize=10, color=colors[i])
        # plt.text(45, 1+0.25*(i+1), 'first pt: ' + str(round(np.mean((vf[0] / baseline)[0]), 2)), fontsize=10, color=colors[i])
        # plt.text(50, 1+0.25*(i+1), 'last 20%: ' + str(round(np.mean((vf[0] / baseline)[:-20]), 2)), fontsize=10, color=colors[i])
        # plt.text(50, 0.5*(i+1), str(tf.get_static_value(quality_peak())), fontsize=10, color=colors[i])
        # plt.text(50, 0.5*(i+1), str(tf.get_static_value(quality_tail(vf[0] / baseline, vf[0] / baseline))), fontsize=10, color=colors[i])
        # ensembles dashed so they stand out from the single models
        plt.plot(x, vf[0] / baseline, label=output_names[i], lw=2, color=colors[i % len(colors)],
                 ls='--' if output_names[i] in ensembles else '-')
    
    # remove everything after test
    mask_dir = '/'.join(image_path.split('/')[:-2])
    mask_dir = mask_dir + '/masks'
    file = image_path.split('/')[-1].split('.')[0]
    mask_file = image_path.split('/')[-1].split('.')[0]
    mask_file = mask_file.replace('desc-hmc_DCE', 'label-AIF_mask')
    path = image_path[:-len(image_path.split('/')[-1])-1]
    manual = []
    # plot manual curve if it exists
    if os.path.isfile(mask_dir + '/' + mask_file + '.nii.gz') or os.path.isfile(path + '/aif.nii'):
        if os.path.isfile(mask_dir + '/' + mask_file + '.nii.gz'):
            img = nib.load(mask_dir + '/' + mask_file + '.nii.gz')
            mask = np.array(img.dataobj)
            dce = nib.load(path + '/' + file + '.nii.gz')
        elif os.path.isfile(path + '/aif.nii'):
            img = nib.load(path + '/aif.nii')
            mask = np.array(img.dataobj)
            mask = mask.squeeze()
            dce = nib.load(path + '/' + file + '.nii.gz')

        dce_data = np.array(dce.dataobj)

        # add 4th axis to mask
        mask = mask.reshape(mask.shape[0], mask.shape[1], mask.shape[2], 1)

        roi_ = mask * dce_data
        num = np.sum(roi_, axis = (0, 1, 2), keepdims=False)
        den = np.sum(mask, axis = (0, 1, 2), keepdims=False)
        intensities = num/den
        intensities = np.asarray(intensities)
        baseline = get_baseline_from_curve(intensities)
        manual = intensities / baseline
        plt.plot(x, intensities / baseline, 'b', label='Manual', lw=3)
        quals['Manual'] = tf.get_static_value(quality_ultimate_new(intensities / baseline))
        # plt.text(10, 1, 'ult: ' + str(round(tf.get_static_value(quality_ultimate_new(intensities / baseline)), 2)), fontsize=10, color='b')
        # plt.text(15, 1, 'ptm: ' + str(round(tf.get_static_value(quality_peak_new(intensities / baseline)), 2)), fontsize=10, color='b')
        # plt.text(20, 1, 'tail: ' + str(round(tf.get_static_value(quality_tail_new(intensities / baseline)), 2)), fontsize=10, color='b')
        # plt.text(25, 1, 'btm: ' + str(round(tf.get_static_value(quality_base_to_mean_new(intensities / baseline)), 2)), fontsize=10, color='b')
        # plt.text(30, 1, 'AT: ' + str(round(tf.get_static_value(quality_peak_time_new(intensities / baseline)), 2)), fontsize=10, color='b')
        # plt.text(35, 0.5+0.25*(len(vfs)+1), 'peak: ' + str(round(np.max(intensities / baseline), 2)), fontsize=10, color='b')
        # plt.text(40, 0.5+0.25*(len(vfs)+1), 'mean: ' + str(round(np.mean(intensities / baseline), 2)), fontsize=10, color='b')
        # plt.text(45, 0.5+0.25*(len(vfs)+1), 'first pt: ' + str(round(np.mean((intensities / baseline)[0]), 2)), fontsize=10, color='b')
        # plt.text(50, 0.5+0.25*(len(vfs)+1), 'last 20%: ' + str(round(np.mean((intensities / baseline)[:-20]), 2)), fontsize=10, color='b')

    
    plt.legend(loc="upper right", fontsize=20)
    plt.savefig(os.path.join(output_folder, file + '_curve.png'), bbox_inches="tight")
    plt.close()

    # overlay mask on image
    z_rois = []
    try:
        img = nib.load(path + '/' + file + '.nii')
    except:
        img = nib.load(path + '/' + file + '.nii.gz')
    img_data = img.get_fdata()
    img_data = img_data.squeeze()
    img_data = np.rot90(img_data, k=1, axes=(0,1))
    # load manual AIF if it exists
    if os.path.isfile(mask_dir + '/' + mask_file + '.nii.gz'):
        aif_img = nib.load(mask_dir + '/' + mask_file + '.nii.gz')
        aif_mask = np.array(aif_img.dataobj)
        # if starts with 500, rotate clockwise
        aif_mask = np.rot90(aif_mask, k=1, axes=(0,1))
        # Binarize the mask
        aif_mask = (aif_mask > 0).astype(np.uint8)
    mask_names = list(output_names)
    if os.path.isfile(mask_dir + '/' + mask_file + '.nii.gz'):
        # add to first index of masks and mask_names
        masks.insert(0, aif_mask)
        mask_names.insert(0, 'Manual')

    for i, mask in enumerate(masks):

        # find z-slice with most voxels in mask
        z_roi = np.argmax(np.sum(mask, axis=(0,1)))
        if z_roi > img_data.shape[2]:
            z_roi = img_data.shape[2] - 1
        elif z_roi < 0:
            z_roi = 0
        z_rois.append(z_roi)

        # rotate mask 90 degrees counter-clockwise (the manual mask already was)
        if mask_names[i] != 'Manual':
            mask = np.rot90(mask, k=1, axes=(0,1))
        # plot mask from each model
        plt.figure(figsize=(15,5), dpi=125)
        plt.title(file + ' ' + mask_names[i])
        # text top left saying % of voxels in slice
        plt.text(5, 15, str(np.round(np.sum(mask[:,:,z_roi]) / (np.round(np.sum(mask))) * 100, 1)) + '% of ' + str(int(np.round(np.sum(mask)))) + ' voxels in slice ' + str(z_roi), fontsize=14, color='white')
        plt.axis('off')
        # plot image
        if file.startswith('5'):
            # flip image
            img_data = np.flip(img_data, axis=0)
            aif_mask = np.flip(aif_mask, axis=0)
            plt.imshow(img_data[:,:,z_roi,peak_index], cmap='gray', vmax=200)
        else:
            plt.imshow(img_data[:,:,z_roi,peak_index], cmap='gray')
        
        # plot manual mask if it exists
        if os.path.isfile(mask_dir + '/' + mask_file + '.nii.gz'):
            manual_cmap = mcolors.LinearSegmentedColormap.from_list('custom cmap', [(0, 0, 0, 0), 'blue'])
            plt.imshow(aif_mask[:,:,z_roi], cmap=manual_cmap)
        
        if mask_names[i] != 'Manual':
            cmap = mcolors.LinearSegmentedColormap.from_list('custom cmap', [(0, 0, 0, 0), 'red'])
            plt.imshow(mask[:,:,z_roi], cmap=cmap, alpha=1)
        
        # If manual and auto mask overlap, color the overlap yellow
        if os.path.isfile(mask_dir + '/' + mask_file + '.nii.gz') and mask_names[i] != 'Manual':
            overlap = np.logical_and(aif_mask[:,:,z_roi].squeeze(), mask[:,:,z_roi].squeeze())
            overlap_cmap = mcolors.LinearSegmentedColormap.from_list('custom cmap', [(0, 0, 0, 0), 'yellow'])
            plt.imshow(overlap, cmap=overlap_cmap, alpha=1)
        
        plt.savefig(os.path.join(output_folder, file + '_' + mask_names[i] + '_mask.png'), bbox_inches="tight")
        plt.close()
    print('Saved masked image at:', output_folder + '/' + file + '_mask.png')
    return manual, quals


manuals = []
quals_to_process = {}
qual_nans = {}
for image in os.listdir(image_folder):
    # if "1102075" in image:
    image_path = os.path.join(image_folder, image)
    manual, quals = process_image(image_path)
    manuals.append(manual)
    for model in quals.keys():
        if model not in quals_to_process.keys():
            quals_to_process[model] = []
        # append to model's list of quals if not nan
        if model not in qual_nans.keys():
            qual_nans[model] = 0
        if not np.isnan(quals[model]):
            quals_to_process[model].append({'filename': image, 'quality': quals[model]})
        else:
            if model not in qual_nans.keys():
                qual_nans[model] = 0
            qual_nans[model] += 1
    
# get mean of last manual 20%
# manuals = np.array(manuals)
# get mean of manual peaks
manual_ptm = []
manual_tails = []
manual_btm = []
manual_qpt = []
if len(manuals) > 0:
    for manual in manuals:
        # if manual is empty, skip
        if len(manual) == 0:
            continue
        else:
    #         manual_ptm.append(np.argmax(manual))
    #         manual_tails.append(np.mean(manual[-20:]))
    #         manual_btm.append(np.max(manual) / np.mean(manual[-20:]))
    #         manual_qpt.append((len(manual) - np.argmax(manual)) / len(manual))
            manual_ptm.append((1 / (1 + np.exp(-3.5*np.max(manual)/np.mean(manual) + 7.5))))
            # manual_tails.append(np.mean(manual)/(np.mean(manual[-20:]) + np.mean(manual)))
            # manual_tails.append(1 - (np.mean(manual[-20:]) / (1.1*np.mean(manual))) ** 2)
            manual_tails.append(1 - (np.mean(manual[-20:]) / np.mean(manual) ** 2))
            manual_btm.append(1 - (manual[0] / np.mean(manual)) ** 2)
            manual_qpt.append(pow((len(manual) - np.argmax(manual)) / len(manual), 1))

    manual_peak = np.mean(manual_ptm)
    # print('Manual peak:', manual_peak)
    # print(manuals)
    mean_tail = np.mean(manual_tails)
    mean_tail = np.mean(manual_tails, axis=0)
    # print(1 / (mean_tail + 1))
    # print('tail:', mean_tail)
    manual_btm = np.mean(manual_btm)
    # print('btm:', manual_btm)
    manual_qpt = np.mean(manual_qpt)
    # print(manual_qpt)
    # print(quals_to_process)

def summarize(model):
    q = np.array([x['quality'] for x in quals_to_process[model]])
    q1, median, q3 = np.percentile(q, [25, 50, 75])
    summary = {'Model': model,
               'Mean': round(np.mean(q), 2),
               'Standard Deviation': round(np.std(q), 2),
               'Median': round(median, 2),
               'Q1': round(q1, 2),
               'Q3': round(q3, 2),
               'IQR': round(q3 - q1, 2),
               'NaNs': qual_nans[model],
               '5th Percentile': round(np.percentile(q, 5), 2)}
    # the same scan's quality as % of its manual mask's; takes out how much the scans themselves differ
    manual_q = {x['filename']: x['quality'] for x in quals_to_process.get('Manual', [])}
    pct = np.array([100 * x['quality'] / manual_q[x['filename']] for x in quals_to_process[model]
                    if x['filename'] in manual_q]) if model != 'Manual' else np.array([])
    if len(pct):
        p5, p25, p50, p75 = np.percentile(pct, [5, 25, 50, 75])
        summary.update({'% of Manual Mean': round(np.mean(pct), 2), '% of Manual SD': round(np.std(pct), 2),
                        '% of Manual Median': round(p50, 2), '% of Manual Q1': round(p25, 2), '% of Manual Q3': round(p75, 2),
                        '% of Manual IQR': round(p75 - p25, 2), '% of Manual 5th Percentile': round(p5, 2), '% of Manual n': len(pct)})
    else:
        summary.update({k: '' for k in ['% of Manual Mean', '% of Manual SD', '% of Manual Median', '% of Manual Q1',
                                         '% of Manual Q3', '% of Manual IQR', '% of Manual 5th Percentile', '% of Manual n']})
    return summary

summaries = [summarize(model) for model in quals_to_process.keys()]
def summary_table(title, columns, rows):
    """tab-separated table; the model column is padded so the tab stops line up"""
    width = max(len('Model'), *(len(r['Model']) for r in rows))
    lines = [title, 'Model'.ljust(width) + '\t' + '\t'.join(header for header, _ in columns)]
    lines += [r['Model'].ljust(width) + '\t' + '\t'.join(str(r[key]) for _, key in columns) for r in rows]
    return '\n'.join(lines)

tables = [summary_table('AIFitness', [('Mean', 'Mean'), ('SD', 'Standard Deviation'), ('Median', 'Median'), ('Q1', 'Q1'),
                                      ('Q3', 'Q3'), ('IQR', 'IQR'), ('5th%', '5th Percentile'), ('NaNs', 'NaNs')], summaries)]
with_manual = [r for r in summaries if r['% of Manual n'] != '']
if with_manual:
    tables.append(summary_table(f"AIFitness as % of the same scan's Manual (n={with_manual[0]['% of Manual n']})",
                                [('Mean', '% of Manual Mean'), ('SD', '% of Manual SD'), ('Median', '% of Manual Median'),
                                 ('Q1', '% of Manual Q1'), ('Q3', '% of Manual Q3'), ('IQR', '% of Manual IQR'),
                                 ('5th%', '% of Manual 5th Percentile')], with_manual))
text = '\n\n'.join(tables)
print(text)
with open(os.path.join(output_folder, 'model_qualities.txt'), 'w') as f:
    f.write(text + '\n')

# Save the summary per model to a CSV file
csv_path = os.path.join(output_folder, 'model_qualities.csv')
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.DictWriter(csvfile, fieldnames=list(summaries[0].keys()))
    writer.writeheader()
    writer.writerows(summaries)
print("Qualities saved to CSV:", csv_path)

# Save each element of quals_to_process to a CSV file
csv_path = os.path.join(output_folder, 'model_qualities_individual.csv')
with open(csv_path, 'w', newline='') as csvfile:
    fieldnames = ['Model', 'Filename', 'Quality']
    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

    writer.writeheader()
    for model in quals_to_process.keys():
        for quality in quals_to_process[model]:
            writer.writerow({
                'Model': model,
                'Filename': quality['filename'],
                'Quality': quality['quality']
            })
print("Individual qualities saved to CSV:", csv_path)

# Image viewers (e.g. Ubuntu's) refuse very large PNGs; the full-size curve mosaic was ~160 Mpx
MAX_MOSAIC_PIXELS = 60_000_000

def save_mosaic(mosaic, path, max_pixels=MAX_MOSAIC_PIXELS):
    """save a mosaic, scaled down to at most max_pixels"""
    scale = (max_pixels / (mosaic.width * mosaic.height)) ** 0.5
    if scale < 1:
        mosaic = mosaic.resize((int(mosaic.width * scale), int(mosaic.height * scale)), Image.LANCZOS)
    mosaic.save(path)

# Path to the folder containing the individual result images
results_folder = output_folder

# Output path for the final mosaic image
curve_mosaic_path = results_folder + "/curve_mosaic.png"

# subjects processed in this run
subjects = [image.split('.')[0] for image in os.listdir(image_folder)]
# sort by subject number
subjects.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))

# Get a list of all result image file paths
result_curve_paths = [os.path.join(results_folder, subject + '_curve.png') for subject in subjects]

# Determine the number of images per row in the mosaic
images_per_row = 5  # You can adjust this based on your preference

# Open all result curve images and calculate dimensions for the final mosaic
result_images = [Image.open(image_path) for image_path in result_curve_paths]
image_width, image_height = result_images[0].size
mosaic_width = image_width * images_per_row
mosaic_height = image_height * ((len(result_images) - 1) // images_per_row + 1)

# Create a new blank mosaic image
curve_mosaic = Image.new("RGB", (mosaic_width, mosaic_height), (255, 255, 255))

# Paste each result image onto the mosaic
for i, result_image in enumerate(result_images):
    row = i // images_per_row
    col = i % images_per_row
    x_offset = col * image_width
    y_offset = row * image_height
    curve_mosaic.paste(result_image, (x_offset, y_offset))

# Save the final mosaic image
save_mosaic(curve_mosaic, curve_mosaic_path)

print("Curve mosaic image created:", curve_mosaic_path)

# Now do the same for the masked images, but one subject at a time
for subject in subjects:
    # Output path for the mask mosaics
    mosaic_path = results_folder + "/" + subject + "_mosaic.png"

    # Get a list of all result image file paths
    # Manual first (if there is one), then the models in model_paths order
    result_paths = [os.path.join(results_folder, f'{subject}_{name}_mask.png') for name in ['Manual'] + output_names]
    result_paths = [path for path in result_paths if os.path.isfile(path)]

    # Determine the number of images per row in the mosaic
    images_per_row = len(output_names)+1  # You can adjust this based on your preference
    # Open all result images and calculate dimensions for the final mosaic
    result_images = [Image.open(image_path) for image_path in result_paths]
    image_width, image_height = result_images[0].size
    mosaic_width = image_width * images_per_row
    mosaic_height = image_height * ((len(result_images) - 1) // images_per_row + 1)

    # Create a new blank mosaic image
    mosaic = Image.new("RGB", (mosaic_width, mosaic_height), (255, 255, 255))

    # Paste each result image onto the mosaic
    for i, result_image in enumerate(result_images):
        row = i // images_per_row
        col = i % images_per_row
        x_offset = col * image_width
        y_offset = row * image_height
        mosaic.paste(result_image, (x_offset, y_offset))

    # Save the final mosaic image
    mosaic.save(mosaic_path)

    # print("Mosaic image created:", mosaic_path)

# I guess we can unify the mask mosaics
# Output path for the final mosaic image
mosaic_path = results_folder + "/mask_mosaic.png"

# Get a list of all result image file paths
result_paths = [os.path.join(results_folder, subject + '_mosaic.png') for subject in subjects]

# Determine the number of images per row in the mosaic
images_per_row = 3  # You can adjust this based on your preference
# Open all result images and calculate dimensions for the final mosaic
result_images = [Image.open(image_path) for image_path in result_paths]
image_width, image_height = result_images[0].size
mosaic_width = image_width * images_per_row
mosaic_height = image_height * ((len(result_images) - 1) // images_per_row + 1)

# Create a new blank mosaic image
mosaic = Image.new("RGB", (mosaic_width, mosaic_height), (255, 255, 255))

# Paste each result image onto the mosaic
for i, result_image in enumerate(result_images):
    row = i // images_per_row
    col = i % images_per_row
    x_offset = col * image_width
    y_offset = row * image_height
    mosaic.paste(result_image, (x_offset, y_offset))

# Save the final mosaic image
save_mosaic(mosaic, mosaic_path)
print("Mask giga mosaic image created:", mosaic_path)