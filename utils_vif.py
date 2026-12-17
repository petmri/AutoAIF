import os
import json
import numpy as np
import random
import tensorflow as tf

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

import nibabel as nib
import random
import math
import matplotlib.pyplot as plt
import scipy
tf.keras.utils.set_random_seed(100)

X_DIM = 256
Y_DIM = 256
Z_DIM = 32
T_DIM = 32

# label value for scans without a steady-state annotation (masked out of the loss)
STEADY_STATE_MISSING = -1.0
# bump when the TFRecord contents change so stale records are caught before training
TFRECORD_VERSION = 3
# images are stored as float16 (values are min-max normalized to [0, 1]) to halve read time
TFRECORD_IMAGE_DTYPE = tf.float16
TFRECORD_COMPRESSION = "GZIP"
# the voxel grid the model sees. resampled: every scan zoomed to X_DIM x Y_DIM x Z_DIM, so slices are
# interpolated (12-14 -> 32) or merged (40 -> 32) depending on the site. native: each scan's own voxels,
# zero padded at the end of x, y and z to a multiple of GRID_MULTIPLE (the U-Net pools 3 times).
# time is resampled to T_DIM frames either way: the frames are the model's channels.
GRIDS = ('resampled', 'native')
GRID_MULTIPLE = 8

def model_grid_volume(vol, grid='resampled'):
    """a [0, 1]-normalized (x, y, z, t) volume on the model's grid (see GRIDS), float32"""
    if grid == 'resampled':
        out = scipy.ndimage.zoom(vol, (X_DIM / vol.shape[0], Y_DIM / vol.shape[1], Z_DIM / vol.shape[2], T_DIM / vol.shape[3]), order=1)
    elif grid == 'native':
        out = scipy.ndimage.zoom(vol, (1, 1, 1, T_DIM / vol.shape[3]), order=1)
        out = pad_to_grid(out)
    else:
        raise ValueError(f'grid must be one of {GRIDS}, not {grid!r}')
    return out.astype(np.float32)

def pad_to_grid(a):
    """zero pad the first 3 axes at the end to a multiple of GRID_MULTIPLE"""
    pad = [(0, -n % GRID_MULTIPLE) for n in a.shape[:3]] + [(0, 0)] * (a.ndim - 3)
    return np.pad(a, pad)

def preprocessing(vol, grid='resampled'):
    """(1, x, y, z, t) model input: normalized to [0, 1] and put on the model's grid (see GRIDS)"""
    vol = (vol-np.min(vol)) / ((np.max(vol)-np.min(vol)))
    return model_grid_volume(vol, grid)[np.newaxis]


def resize_mask(mask, vol, grid='resampled'):
    """(1, x, y, z, 1) mask from the model's grid back to the volume's own voxels"""
    if grid == 'native':
        # drop the padding
        return mask[:, :vol.shape[0], :vol.shape[1], :vol.shape[2]]

    # restore mask to original size
    mask_rz = scipy.ndimage.zoom(mask, (1, vol.shape[0] / X_DIM, vol.shape[1] / Y_DIM, vol.shape[2] / Z_DIM, 1), order=1)
    
    # mask_rz = np.round(mask_rz)
    # mask_rz = mask_rz.astype(int)
    return mask_rz

def load_data(path):

    filesList = [f for f in os.listdir(path)]
    return np.asarray(filesList)

def shift_vol(vol, mask):
    new_vol = np.zeros(vol.shape)
    new_mask = np.zeros(mask.shape)

    shift_horizontal = np.random.randint(low=10, high=15, size=1)[0]
    direction = np.random.randint(2, size=1)[0]

    if direction:
        new_vol[:,0:vol.shape[1]-shift_horizontal, :, :] = vol[:,shift_horizontal:vol.shape[1], :, :]
        new_mask[:,0:vol.shape[1]-shift_horizontal, :] = mask[:,shift_horizontal:vol.shape[1], :]
    else:
        new_vol[:,shift_horizontal:vol.shape[1], :, :] = vol[:,0:vol.shape[1]-shift_horizontal, :, :]
        new_mask[:,shift_horizontal:vol.shape[1], :] = mask[:,0:vol.shape[1]-shift_horizontal, :]

    shift_vertical = np.random.randint(low=10, high=15, size=1)[0]
    new_vol[0:new_vol.shape[0]-shift_vertical, :, :, :] = new_vol[shift_vertical:vol.shape[0], :, :, :]
    new_mask[0:new_mask.shape[0]-shift_vertical, :, :] = new_mask[shift_vertical:vol.shape[0],: , :]

    return new_vol, new_mask
        
# make TFRecord
# The following functions can be used to convert a value to a type compatible
# with tf.train.Example.
def _bytes_feature(value):
    """Returns a bytes_list from a string / byte."""
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def _float_feature(value):
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))

def _ndarray_feature(array):
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=array))


def _mask_to_json_path(mask_path):
    if mask_path.endswith('.nii.gz'):
        return mask_path[:-7] + '.json'
    if mask_path.endswith('.nii'):
        return mask_path[:-4] + '.json'
    return mask_path + '.json'


def _steady_state_end_norm_from_json(mask_path, original_t_dim):
    json_path = _mask_to_json_path(mask_path)
    if not os.path.exists(json_path):
        print(f"No steady-state label for {mask_path}, excluding it from the steady-state loss")
        return STEADY_STATE_MISSING

    with open(json_path, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    if 'SteadyStateEndTimeIndex' not in metadata:
        print(f"No SteadyStateEndTimeIndex in {json_path}, excluding it from the steady-state loss")
        return STEADY_STATE_MISSING

    end_idx = int(metadata['SteadyStateEndTimeIndex'])
    # the label indexes the image's own time axis, so trust the image over the metadata
    source_t_dim = int(original_t_dim)
    image_shape = metadata.get('ImageShape', [])
    if isinstance(image_shape, list) and len(image_shape) == 4 and int(image_shape[3]) != source_t_dim:
        raise ValueError(f"{json_path} has {image_shape[3]} time points but the image has {source_t_dim}")

    source_t_dim = max(source_t_dim, 2)
    end_idx = int(np.clip(end_idx, 0, source_t_dim - 1))

    # Scale label to the resampled temporal dimension used for training.
    end_idx_resampled = int(np.round(end_idx * (T_DIM - 1) / (source_t_dim - 1)))
    end_idx_resampled = int(np.clip(end_idx_resampled, 0, T_DIM - 1))

    return np.float32(end_idx_resampled / float(T_DIM - 1))

def serialize_example(img: str, mask: str, grid: str = 'resampled') -> tf.train.Example:
    # convert to numpy array
    # nii0 = np.asanyarray(nib.load(img).dataobj)
    # 
    # rescale to 0-1
    # if you want to use tf.image.per_image_standardization(), this would be the place to do so
    # instead of the rescaling
    # nii = (nii0 - nii0.min())/(nii0.max() - nii0.min()).astype(np.float32)
    # mask = np.asanyarray(nib.load(mask).dataobj)

    img = nib.load(img)
    vol = np.array(img.dataobj)
    vol_crop = np.zeros([X_DIM, Y_DIM, Z_DIM, T_DIM])
    #normalization
    vol = (vol - np.min(vol)) / ((np.max(vol) - np.min(vol))).astype(np.float32)
    steady_state_end_norm = _steady_state_end_norm_from_json(mask, vol.shape[3])
    img2 = nib.load(mask)
    mask = np.array(img2.dataobj)

    # there shouldn't be a t-dimension in the mask
    if len(mask.shape) == 4:
        mask = mask[:,:,:,0]

    # volume and mask on the model's grid
    vol_crop = model_grid_volume(vol, grid)
    if grid == 'native':
        mask_crop = pad_to_grid(mask.astype(np.float32))
    else:
        mask_crop = scipy.ndimage.zoom(mask, (X_DIM / mask.shape[0], Y_DIM / mask.shape[1], Z_DIM / mask.shape[2]), order=1)

    #True VF
    mask_train_ = np.expand_dims(mask_crop, axis=3)
    roi_ = vol_crop * mask_train_
    num = np.sum(roi_, axis = (0, 1, 2), keepdims=False)
    den = np.sum(mask_train_, axis = (0, 1, 2), keepdims=False)
    intensities = num/(den+1e-8)
    # dtype otherwise depends on the mask's dtype, and parse_1_example expects float32
    intensities = np.asarray(intensities, dtype=np.float32)
    vol_crop = vol_crop.astype(np.float32)

    #CoM
    ii, jj, kk = np.meshgrid(*[np.arange(n) for n in mask_crop.shape], indexing='ij')
    ii = ii.astype(np.float32)
    jj = jj.astype(np.float32)
    kk = kk.astype(np.float32)

    xx = ii*mask_crop
    yy = jj*mask_crop
    zz = kk*mask_crop

    xx = np.sum(xx).astype(np.float32)
    yy = np.sum(yy).astype(np.float32)
    zz = np.sum(zz).astype(np.float32)

    total = np.sum(mask_crop)
    total = total.astype(np.float32)

    feature = {
        # 'label': _float_feature(label),
        'image_raw': _bytes_feature(tf.io.serialize_tensor(vol_crop.astype(np.float16)).numpy()),
        # 'mask': _bytes_feature(tf.io.serialize_tensor(mask).numpy())
        # 'curve': _ndarray_feature(intensities),
        'curve': _bytes_feature(tf.io.serialize_tensor(intensities).numpy()),
        'steady_state_end': _float_feature(steady_state_end_norm),
        'record_version': _int64_feature(TFRECORD_VERSION),
        'grid': _int64_feature(GRIDS.index(grid)),
    }

    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto

def write_records(niis, masks, n_per_record: int, outfile: str, grid: str = 'resampled') -> None:
    """
    store list of niftis (and associated mask) into tfrecords for use as dataset
    """
    n_niis = len(niis)
    print(f"writing {n_niis} niis to {outfile}")
    n_records = math.ceil(len(niis) / n_per_record)
    print(f"writing {n_records} records")

    for i, shard in enumerate(range(0, n_niis, n_per_record)):
        print(f"writing record {i} of {n_records-1}")
        with tf.io.TFRecordWriter(
                f"{outfile}_{i:0>3}-of-{n_records-1:0>3}.tfrecords", 
            options= tf.io.TFRecordOptions(compression_type=TFRECORD_COMPRESSION)
        ) as writer:
            for nii, mask in zip(niis[shard:shard+n_per_record], masks[shard:shard+n_per_record]):
                example = serialize_example(img=nii, mask=mask, grid=grid)
                writer.write(example.SerializeToString())


def is_split_record_folder(folder) -> bool:
    """whether folder holds records named by split position (train_000-of-305...), the layout before scan_record_path"""
    return os.path.isdir(folder) and any(f.startswith(('train_', 'val_')) and f.endswith('.tfrecords') for f in os.listdir(folder))

def scan_record_path(folder, scan: str) -> str:
    """record of one scan ('<site>/<file>.nii.gz', as in the split files), shared by every split that uses it"""
    site, name = scan.split('/')
    name = name.removesuffix('.gz').removesuffix('.nii')
    return os.path.join(folder, f'scan_{site}__{name}.tfrecords')

def write_scan_record(dataset_dir, scan: str, path: str, grid: str = 'resampled') -> None:
    """write one scan's record; via a temporary file, so an interrupted write never leaves a partial record"""
    img = os.path.join(dataset_dir, scan.replace('/', '/images/'))
    mask = os.path.join(dataset_dir, scan.replace('/', '/masks/').replace('desc-hmc_DCE', 'label-AIF_mask'))
    tmp = path + '.tmp'
    with tf.io.TFRecordWriter(tmp, options=tf.io.TFRecordOptions(compression_type=TFRECORD_COMPRESSION)) as writer:
        writer.write(serialize_example(img=img, mask=mask, grid=grid).SerializeToString())
    os.replace(tmp, path)

def tfrecords_are_current(files, grid: str = 'resampled') -> bool:
    """check the first record was written by the current serialize_example, on this grid"""
    if not files:
        return False
    record = next(iter(tf.data.TFRecordDataset(files[0], compression_type=TFRECORD_COMPRESSION)))
    feature = tf.train.Example.FromString(record.numpy()).features.feature
    # records from before the grid feature are resampled
    record_grid = GRIDS[feature['grid'].int64_list.value[0]] if 'grid' in feature else 'resampled'
    return ('record_version' in feature and feature['record_version'].int64_list.value[0] == TFRECORD_VERSION
            and record_grid == grid)


def parse_1_example(example, grid='resampled') -> tf.Tensor:
    # stays float16 through shuffle/batch to save host memory; get_batched_dataset casts it
    X = tf.io.parse_tensor(example['image_raw'], out_type=TFRECORD_IMAGE_DTYPE)
    curve = tf.io.parse_tensor(example['curve'], out_type=tf.float32)
    # native-grid scans differ in size
    X = tf.ensure_shape(X, (X_DIM, Y_DIM, Z_DIM, T_DIM) if grid == 'resampled' else (None, None, None, T_DIM))
    curve = tf.ensure_shape(curve, (T_DIM,))
    end_ss = tf.cast(example['steady_state_end'], tf.float32)
    end_ss = tf.expand_dims(end_ss, axis=-1)
    end_ss = tf.ensure_shape(end_ss, (1,))

    # placeholder target for the mask output, which has no loss
    dummy_mask = tf.zeros_like(X[..., :1], dtype=tf.float32)
    dummy_vol = tf.zeros((), dtype=tf.float32)

    return X, {
        'cast': dummy_mask,
        'vf': curve,
        'vol': dummy_vol,
        'end_of_steady_state': end_ss,
    }


def decode_example(record_bytes)-> dict:
    example = tf.io.parse_example(
        record_bytes,
        features = {
          'image_raw': tf.io.FixedLenFeature([], dtype=tf.string),
        #   "mask": tf.io.FixedLenFeature([], dtype=tf.string),
          'curve': tf.io.FixedLenFeature([], dtype=tf.string),
          'steady_state_end': tf.io.FixedLenFeature([], dtype=tf.float32),
          }
    )
    return example

def site_sampling_weights(file_sites, site_balance: float) -> dict:
    """
    probability of drawing a scan from each site, proportional to (site's scan count) ** site_balance:
    1 keeps the natural mix, 0 draws every site equally often, 0.5 is in between
    """
    counts = {}
    for site in file_sites:
        counts[site] = counts.get(site, 0) + 1
    weights = {site: n ** site_balance for site, n in counts.items()}
    total = sum(weights.values())
    return {site: w / total for site, w in weights.items()}

def training_file_names(files, file_sites=None, site_balance: float = 1.0) -> tf.data.Dataset:
    """stream of record file names in random order, optionally rebalanced across sites"""
    if file_sites is None or site_balance == 1.0:
        return tf.data.Dataset.list_files(files) # note shuffling is on by default
    # rebalance by drawing file names per site, so there's still only one reader pipeline
    probabilities = site_sampling_weights(file_sites, site_balance)
    sites = sorted(probabilities)
    streams = [tf.data.Dataset.from_tensor_slices([f for f, s in zip(files, file_sites) if s == site])
               .shuffle(len(files)).repeat() for site in sites]
    return tf.data.Dataset.sample_from_datasets(streams, weights=[probabilities[s] for s in sites])

def random_inplane_swap(X, y):
    """
    swap x and y in half the scans. Augment3D does this in the model for the resampled grid, but there
    the two axes are equal; a native-grid scan can be 208 x 256, and the model's XLA graph can't
    take both orientations from one branch, so for native-grid training it's done here
    """
    swap = tf.random.uniform(()) < 0.5
    X = tf.cond(swap, lambda: tf.transpose(X, [1, 0, 2, 3]), lambda: X)
    return X, dict(y, cast=tf.zeros_like(X[..., :1], dtype=tf.float32))

def get_batched_dataset(files, batch_size: int = 32, shuffle_size: int=1024,
                        file_sites=None, site_balance: float = 1.0, grid: str = 'resampled',
                        inplane_swap: bool = False) -> tf.data.Dataset:
    # each example is ~134 MB, so every buffered element is expensive: parallelism and buffers are
    # fixed rather than AUTOTUNE'd, because autotune grows its buffers toward half of host RAM
    # (per dataset) once the pipeline outpaces the GPU, which got training OOM-killed at 27 GB.
    # 2 readers decode ~11 scans/s, well ahead of a ~3 steps/s GPU.
    # each file holds one scan and list_files reshuffles the file order every pass, so the shuffle
    # buffer adds little randomness; each slot costs ~134 MB of host RAM.
    dataset = (
        training_file_names(files, file_sites, site_balance)
        # read and decompress two files at once; flat_map (one at a time) can't keep up with the GPU
        .interleave(lambda x: tf.data.TFRecordDataset(x, compression_type=TFRECORD_COMPRESSION),
                    cycle_length=2, block_length=1, num_parallel_calls=2)
        .map(lambda record: parse_1_example(decode_example(record), grid), num_parallel_calls=2)
    )
    if inplane_swap:
        dataset = dataset.map(random_inplane_swap, num_parallel_calls=2)
    dataset = (
        dataset
        # .cache()  # remove if all examples don't fit in memory (note interaction with shuffling of files, above)
        .shuffle(shuffle_size)
        .repeat()
        .batch(batch_size)
        .map(lambda X, y: (tf.cast(X, tf.float32), y))
        .prefetch(2)
    )
    options = tf.data.Options()
    options.autotune.enabled = False
    options.experimental_optimization.inject_prefetch = False
    return dataset.with_options(options)

def get_eval_dataset(files, batch_size: int = 1, grid: str = 'resampled') -> tf.data.Dataset:
    """one ordered, unshuffled, non-repeating pass over files (for model.evaluate)"""
    dataset = (
        # 4 readers: gzip decoding is single-threaded per file and ~0.4 s per scan
        tf.data.TFRecordDataset(sorted(files), compression_type=TFRECORD_COMPRESSION, num_parallel_reads=4)
        .map(lambda record: parse_1_example(decode_example(record), grid))
        .batch(batch_size)
        .map(lambda X, y: (tf.cast(X, tf.float32), y))
        .prefetch(1)
    )
    options = tf.data.Options()
    options.autotune.enabled = False
    options.experimental_optimization.inject_prefetch = False
    return dataset.with_options(options)

# ways to turn the model's mask map into a binary AIF ROI (--roi_method):
#   top20:          the 20 highest-scoring voxels anywhere (the original method; often spread over 2+ slices)
#   square:         the in-plane 3x3 square (one slice, like the manual ROIs) with the highest mean score
#   square_fitness: of the n_candidates best-scoring, well-separated squares, the one whose curve has the
#                   highest AIFitness. needs no manual label, but picks by the same metric used to evaluate
ROI_METHODS = ('top20', 'square', 'square_fitness')

def roi_fitness(curve):
    """AIFitness of a curve (-inf when it can't be computed, e.g. no baseline frames)"""
    from aif_metric import quality_ultimate_new
    with np.errstate(all='ignore'):
        q = float(np.asarray(quality_ultimate_new(curve / get_baseline_from_curve(curve))))
    return q if np.isfinite(q) else -np.inf

# ROIs aren't picked on the end slices of the stack (edge_slices), where a CV scan's last slice had a
# venous ROI whose signal dropped to 0 halfway through, which AIFitness scored 192 (a tail at 0 looks
# ideal). An in-plane margin (edge_margin voxels from the image border) is available but off: the
# carotids enter at the bottom of the field of view, and manual ROIs sit there too (see README).
EDGE_MARGIN = 0
EDGE_SLICES = 'both'
EDGE_SLICE_CHOICES = ('none', 'last', 'both')
# inference flags an AIF for review when its ROI's AIFitness is below this. On the 383 cross-validation
# scans it flags 5%, including 5 of the 23 scans that scored below 85% of their manual ROI; most of the
# rest are weak scans whose manual ROI scores low too (see README). The mask map's peak is no use for
# this: the model's raw output can be ~0 everywhere while its ranking of squares is still right.
LOW_AIFITNESS = 80

def roi_allowed(shape, edge_margin=EDGE_MARGIN, edge_slices=EDGE_SLICES):
    """bool (x, y, z): where a 3x3 square's center may go"""
    allowed = np.zeros(shape, bool)
    m = edge_margin + 1  # the square reaches 1 voxel past its center
    allowed[m:shape[0] - m, m:shape[1] - m, :] = True
    if edge_slices in ('last', 'both') and shape[2] > 1:
        allowed[:, :, -1] = False
    if edge_slices == 'both' and shape[2] > 2:
        allowed[:, :, 0] = False
    return allowed

def square_candidates(prob, n, min_dist=6, edge_margin=EDGE_MARGIN, edge_slices=EDGE_SLICES):
    """centers (x, y, z) of the n in-plane 3x3 squares with the highest mean prob, at least min_dist voxels apart in-plane when on the same slice, away from the edges (roi_allowed)"""
    score = scipy.ndimage.uniform_filter(prob, size=(3, 3, 1), mode='constant')
    score = np.where(roi_allowed(prob.shape, edge_margin, edge_slices), score, -np.inf)
    centers = []
    for i in np.argsort(score, axis=None)[::-1]:
        c = np.array(np.unravel_index(i, prob.shape))
        if all(c[2] != o[2] or np.abs(c - o)[:2].max() >= min_dist for o in centers):
            centers.append(c)
            if len(centers) == n:
                break
    return centers

def square_roi(shape, center):
    x, y, z = center
    roi = np.zeros(shape, bool)
    roi[max(x - 1, 0):x + 2, max(y - 1, 0):y + 2, z] = True
    return roi

def select_roi(prob, volume, method='top20', n_candidates=5, edge_margin=EDGE_MARGIN, edge_slices=EDGE_SLICES):
    """
    binary AIF ROI (bool, prob's shape) from the model's mask map, both at the input's own size:
    prob is x*y*z, volume is x*y*z*t (only used by square_fitness)
    """
    if method == 'top20':
        roi = np.zeros(prob.shape, bool)
        allowed_prob = np.where(roi_allowed(prob.shape, edge_margin, edge_slices), prob, -np.inf)
        roi[np.unravel_index(np.argsort(allowed_prob, axis=None)[-20:], prob.shape)] = True
        return roi
    if method == 'square':
        return square_roi(prob.shape, square_candidates(prob, 1, edge_margin=edge_margin, edge_slices=edge_slices)[0])
    if method == 'square_fitness':
        rois = [square_roi(prob.shape, c) for c in square_candidates(prob, n_candidates, edge_margin=edge_margin, edge_slices=edge_slices)]
        return rois[int(np.argmax([roi_fitness(volume[roi].mean(0)) for roi in rois]))]
    raise ValueError(f"roi method must be one of {ROI_METHODS}, not {method}")

def get_baseline_from_curve(curve):
    peak_index = np.argmax(curve)
    return np.mean(curve[:peak_index-1][np.where(curve[:peak_index-1] < curve[0] * 1.75)])
    
def plot_history(path, save_path):

    history = np.load(path, allow_pickle=True).item()
    for key in history.keys():
        print (key)

    plt.figure(figsize=(14, 5), dpi=350)
    plt.subplot(1, 3, 1)
    plt.grid('on')
    plt.title('Total loss')
    plt.plot(history['loss'], 'b', lw=2, alpha=0.7, label='Training')
    plt.plot(history['val_loss'], 'r', lw=2, alpha=0.7, label='Val')
    plt.legend(loc="upper right")

    plt.subplot(1, 3, 2)
    plt.title('MAE')
    plt.grid('on')
    plt.plot(history['vf_loss'], 'b', lw=2, alpha=0.7, label='Training')
    plt.plot(history['val_vf_loss'], 'r', lw=2, alpha=0.7, label='Val')
    plt.legend(loc="upper right")

    # plt.subplot(1, 3, 3)
    # plt.title('CoM')
    # plt.grid('on')
    # plt.title('Distance')
    # plt.plot(history['cast_loss'], 'b', lw=2, alpha=0.7, label='Training')
    # plt.plot(history['val_cast_loss'], 'r', lw=2, alpha=0.7, label='Val')
    # plt.legend(loc="upper right")

    # plt.subplot(1, 4, 4)
    # plt.title('# of Voxels')
    # plt.grid('on')
    # plt.title('Volume')
    # plt.plot(history['vol_loss'], 'b', lw=2, alpha=0.7, label='Training')
    # plt.plot(history['val_vol_loss'], 'r', lw=2, alpha=0.7, label='Val')
    # plt.legend(loc="upper right")

    plt.savefig(save_path, bbox_inches="tight")