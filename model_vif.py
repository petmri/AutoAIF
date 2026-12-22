import numpy as np
import tensorflow as tf
import random
import os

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

import aif_metric as aif
from tensorflow import keras
from tensorflow.keras.layers import (Conv3D, Lambda, MaxPool3D, GlobalAveragePooling3D, Reshape, Dense, Activation, Add, Lambda,
                                     UpSampling3D, concatenate, Multiply, Permute, BatchNormalization)
from tensorflow.keras import regularizers
import sys


X_DIM = 256
Y_DIM = 256
Z_DIM = 32
T_DIM = 32

def quality_peak(y_true, y_pred):
    peak_ratio = tf.reduce_max(y_pred, axis=-1) / tf.reduce_mean(y_pred, axis=-1)
    peak_ratio = tf.cast(peak_ratio, tf.float32)

    return (1 / (1 + tf.exp(-3.5 * peak_ratio + 7.5))) * (100 / 0.4499714351078607)

def quality_tail(y_true, y_pred):
    # end is mean of last 20% of curve
    tail_length = tf.maximum(tf.shape(y_pred)[-1] // 5, 1)
    end_ratio = tf.reduce_mean(y_pred[:, -tail_length:], axis=-1)
    end_ratio = tf.cast(end_ratio, tf.float32)
    quality = (1 - (end_ratio / (1.1 * tf.reduce_mean(y_pred, axis=-1))) ** 2)
    return quality * (100 / 0.33436023529043213)

def quality_base_to_mean(y_true, y_pred):
    peak_index = tf.argmax(y_pred, axis=-1, output_type=tf.int32)
    time_index = tf.range(tf.shape(y_pred)[-1])[tf.newaxis, :]
    before_peak = time_index < tf.maximum(peak_index[:, tf.newaxis] - 1, 0)
    below_threshold = y_pred < y_pred[:, :1] * 1.75
    mask = tf.logical_and(before_peak, below_threshold)
    masked_curve = tf.where(mask, y_pred, tf.zeros_like(y_pred))
    baseline = tf.reduce_sum(masked_curve, axis=-1) / tf.maximum(tf.reduce_sum(tf.cast(mask, tf.float32), axis=-1), 1.0)
    quality = (1 - (baseline / tf.reduce_mean(y_pred, axis=-1)) ** 2) * (100 / 0.8831850876454762)
    return quality

def quality_peak_time(y_true, y_pred):
    peak_time = tf.argmax(y_pred, axis=-1)
    peak_time = tf.cast(peak_time, tf.float32)
    num_timeslices = tf.cast(tf.shape(y_pred)[-1], tf.float32)
    qpt = (num_timeslices - peak_time) / num_timeslices
    return qpt*(100/0.9081383928571428)

# @keras.saving.register_keras_serializable(package='Custom', name='quality_ultimate')
def quality_ultimate(y_true, y_pred):
    peak_ratio = quality_peak(y_true, y_pred)
    end_ratio = quality_tail(y_true, y_pred)
    base_to_mean = quality_base_to_mean(y_true, y_pred)
    peak_time = quality_peak_time(y_true, y_pred)

    # take weighted average
    return peak_ratio * 0.3 + end_ratio * 0.3 + base_to_mean * 0.3 + peak_time * 0.1

def baseline_frames(curve):
    """
    1 for the frames that make up each curve's pre-contrast baseline, else 0, shape (batch, T):
    frames before the one preceding the peak and below 1.75x the first frame, the same rule as
    get_baseline_from_curve (which AIFitness is computed with); the first frame always counts
    """
    t = tf.range(tf.shape(curve)[-1])[tf.newaxis, :]
    peak = tf.argmax(curve, axis=-1, output_type=tf.int32)[:, tf.newaxis]
    frames = tf.logical_and(t < peak - 1, curve < 1.75 * curve[:, :1])
    return tf.cast(tf.logical_or(frames, t == 0), curve.dtype)


def baseline_mean(curve, frames):
    """mean of each curve over the given baseline frames, shape (batch, 1)"""
    return tf.reduce_sum(curve * frames, axis=-1, keepdims=True) / tf.reduce_sum(frames, axis=-1, keepdims=True)


EARLY_FRAMES = 10
EARLY_FRAME_WEIGHT = 3.0


def fitness_shortfall(y_true, y_pred):
    """
    how many AIFitness points the predicted curve scores below the manual one, 0 when it scores
    as well or better, shape (batch,). AIFitness is a ratio of the curve to itself (peak, tail and
    baseline over the mean), so neither curve needs normalizing. peak time is an argmax and gives
    no gradient; the other 90% of the score does
    """
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    return tf.nn.relu(tf.stop_gradient(quality_ultimate(None, y_true)) - quality_ultimate(None, y_pred))


def make_loss_huber(early_frame_weight=EARLY_FRAME_WEIGHT, fitness_weight=0.0):
    """
    Huber loss (delta 1) between the true and predicted curves, each divided by its pre-contrast
    baseline; the first EARLY_FRAMES frames (baseline, upslope and usually the peak) count
    early_frame_weight times as much as the rest. with fitness_weight > 0, plus fitness_weight
    times fitness_shortfall. returns one loss per scan
    """
    def loss_huber(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.cast(y_pred, tf.float32)

        # Normalize data to emphasize intensity curve shape over magnitudes: divide each curve by its
        # pre-contrast baseline, using the true curve's baseline frames for both so they are compared
        # over the same frames. averaging those frames is less noisy than the first frame alone
        frames = baseline_frames(y_true)
        y_true_f = y_true / (baseline_mean(y_true, frames) + 1e-8)
        y_pred_f = y_pred / (baseline_mean(y_pred, frames) + 1e-8)

        # per-frame weights; tf.keras.losses.Huber's sample_weight can't do this, it weights whole scans
        t = tf.range(tf.shape(y_true)[-1])
        weights = tf.where(t < EARLY_FRAMES, early_frame_weight, 1.0)
        err = tf.abs(y_true_f - y_pred_f)
        huber = tf.where(err <= 1.0, 0.5 * tf.square(err), err - 0.5)

        loss = 200 * tf.reduce_mean(huber * weights, axis=-1)
        if fitness_weight > 0:
            loss = loss + fitness_weight * fitness_shortfall(y_true, y_pred)
        return loss
    return loss_huber


# @keras.saving.register_keras_serializable(package='Custom', name='loss_huber')
loss_huber = make_loss_huber()

def castTensor(tensor):

    tensor = tf.cast(tensor, tf.float32)

    return tensor

def ROIs(tensor):

    tensor1 = tensor[0]
    tensor2 = tensor[1]
    ans = tf.math.multiply(tensor1, tensor2)
    ans = tf.cast(ans, tf.float32)

    return ans


def computeCurve(tensor):

    mask = tensor[0]
    roi = tensor[1]

    num = tf.keras.backend.sum(roi, axis=(1, 2, 3), keepdims=False)
    den = tf.keras.backend.sum(mask, axis=(1, 2, 3), keepdims=False)
    curve = tf.math.divide(num,den + 1e-8)
    curve = tf.cast(curve, tf.float32)

    return curve

def computeQuality(tensor):
    mask = tensor[0]
    roi = tensor[1]
    # print(mask)
    # print(roi)

    num = tf.keras.backend.sum(roi, axis=(1, 2, 3), keepdims=False)
    den = tf.keras.backend.sum(mask, axis=(1, 2, 3), keepdims=False)
    curve = tf.math.divide(num,den + 1e-8)
    curve = tf.cast(curve, tf.float32)
    # print(curve)
    max = tf.reduce_max(curve)
    # print(max)
    max_base_ratio = max
    max_end_ratio = tf.divide(max, curve[-1])
    # print(max_base_ratio)
    # print(max_end_ratio)
    quality = 1/max_base_ratio + 1/max_end_ratio
    # print(quality)

    return curve
    

# how the training curve (the "vf" output) is read from the mask map:
#   mask:   mean of the volume weighted by the whole mask map (every run before this flag)
#   square: soft version of select_roi's 'square', i.e. the best 3x3 in-plane square, which is how the
#           AIF ROI is picked at inference; trains the model to rank the right square first
CURVE_ROIS = ('mask', 'square')
SQUARE_TEMPERATURE = 0.05


def squareCurve(tensors, temperature=SQUARE_TEMPERATURE):
    """
    differentiable stand-in for picking the best 3x3 in-plane square. every square is scored by its
    mean mask value (as square_candidates in utils_vif does), relative to the scan's top square, a
    softmax over all squares with this temperature turns the scores into weights, and the curve is
    the weighted mean of the squares' mean curves. lower temperature = closer to a hard pick of the
    top square: a square scoring 0.9 of the top one gets exp(-0.1 / 0.05) = 0.14 times its weight.
    on cosine_lr's test-set maps, 0.05 puts nearly all the weight on the top 1-7 squares.
    """
    img, mask = tensors
    # mean over a 3x3x1 box, zero padded at the edges (uniform_filter(mode='constant') in utils_vif)
    box = tf.ones((3, 3, 1, 1, 1), tf.float32) / 9.0
    score = tf.nn.conv3d(mask, box, strides=[1] * 5, padding='SAME')
    # the top square's mean varies a lot between scans (0.44-0.77 for cosine_lr), so make it 1
    # and the temperature means the same on every scan
    score = score / tf.stop_gradient(tf.reduce_max(score, axis=(1, 2, 3, 4), keepdims=True) + 1e-8)
    shape = tf.shape(score)
    weights = tf.reshape(tf.nn.softmax(tf.reshape(score, (shape[0], -1)) / temperature, axis=-1), shape)
    # sum over squares of weight * (box mean of img) = sum over voxels of (box sum of weights) * img,
    # since the box is symmetric; this way the box filter runs on 1 channel instead of every frame
    voxel_weights = tf.nn.conv3d(weights, box, strides=[1] * 5, padding='SAME')
    return tf.reduce_sum(voxel_weights * img, axis=(1, 2, 3))


def normalizeOutput(tensor):

    tensor_norm = (tensor - tf.reduce_min(tensor)) / (tf.reduce_max(tensor) - tf.reduce_min(tensor) + 1e-10)
    return tensor_norm

def getVolume(tensor):
    mask = tensor
    threshold = tf.greater(mask, 0.9)
    mask_thresholded = mask * tf.cast(threshold, dtype=tf.float32)
    
    vol = tf.math.count_nonzero(mask_thresholded)
    return vol


def steadyStateFeatures(curve):
    # stop_gradient keeps the timing loss from reshaping the AIF mask
    curve = tf.stop_gradient(curve)
    # peak-normalize so the head sees curve shape, not each scan's intensity scale
    return curve / (tf.reduce_max(curve, axis=-1, keepdims=True) + 1e-8)


def end_of_steady_state_head(curve):
    # predicts the end of baseline as a fraction of the (resampled) time axis
    features = Lambda(steadyStateFeatures, name='steady_state_features', dtype='float32')(curve)
    features = Dense(64, activation='relu', dtype='float32')(features)
    return Dense(1, activation='sigmoid', name='end_of_steady_state', dtype='float32')(features)


class Augment3D(tf.keras.layers.Layer):
    """
    random training-time augmentation of a (batch, x, y, z, t) volume, one draw per batch:
    flips along x, y and z, a swap of the two in-plane axes (with the flips that's all 8 in-plane
    orientations) and a global intensity scale. the target curve is the mean intensity inside the
    mask, so the flips and swap leave it unchanged, and the intensity scale cancels in loss_huber,
    which divides each curve by its pre-contrast baseline. identity at inference (training=False) or when
    enabled=False. no weights, so checkpoints load the same with or without it.
    """
    def __init__(self, enabled=True, scale_range=(0.8, 1.25), **kwargs):
        kwargs.setdefault('dtype', 'float32')
        super().__init__(**kwargs)
        self.enabled = enabled
        self.scale_range = scale_range

    def call(self, x, training=None):
        if not (self.enabled and training):
            return x
        u = tf.random.uniform((4,))
        for i, axis in enumerate((1, 2, 3)):
            x = tf.cond(u[i] < 0.5, lambda x=x, axis=axis: tf.reverse(x, [axis]), lambda x=x: x)
        # sizes unknown when built for the native grid; random_inplane_swap in utils_vif does it there
        if x.shape[1] is not None and x.shape[1] == x.shape[2]:
            x = tf.cond(u[3] < 0.5, lambda: tf.transpose(x, [0, 2, 1, 3, 4]), lambda: x)
        log_scale = tf.random.uniform((), np.log(self.scale_range[0]), np.log(self.scale_range[1]))
        return x * tf.exp(log_scale)

    def get_config(self):
        config = super().get_config()
        config.update({'enabled': self.enabled, 'scale_range': self.scale_range})
        return config


def vif_outputs(input_img, features, curve_roi='mask', square_temperature=SQUARE_TEMPERATURE):
    """
    output tail shared by the unet3d_* models: mask, curve, mask volume and end of steady state.
    curve_roi (see CURVE_ROIS) only changes how the curve is computed, not any weights, so a
    checkpoint loads the same whichever it was trained with.
    every layer here runs in float32, so the whole-volume sums in computeCurve/getVolume
    don't overflow when the rest of the network runs in mixed precision
    """
    conv8 = Conv3D(1, (1, 1, 1), activation='sigmoid', dtype='float32')(features)
    # normalization
    conv8 = Lambda(normalizeOutput, name='normalization', dtype='float32')(conv8)
    # make binary mask (actually is float, values 0-1)
    binConv = Lambda(castTensor, name="cast", dtype='float32')(conv8)
    # pred AIF = original img SI * "binary mask"
    roiConv = Lambda(ROIs, name="roi", dtype='float32')([input_img, binConv])
    if curve_roi == 'mask':
        # sum of pred AIF / binary mask voxels
        curve = Lambda(computeCurve, name="vf", dtype='float32')([binConv, roiConv])
    elif curve_roi == 'square':
        curve = Lambda(squareCurve, arguments={'temperature': square_temperature}, name="vf", dtype='float32')([input_img, binConv])
    else:
        raise ValueError(f"curve_roi must be one of {CURVE_ROIS}, not {curve_roi!r}")
    # count volume
    mask_vol = Lambda(getVolume, name="vol", dtype='float32')(binConv)

    end_of_steady_state = end_of_steady_state_head(curve)

    return binConv, curve, mask_vol, end_of_steady_state


def loss_steady_state(y_true, y_pred):
    # scans without a label have y_true = -1 and contribute nothing
    labeled = tf.cast(y_true >= 0, tf.float32)
    return tf.reduce_sum(labeled * tf.square(y_true - y_pred), axis=-1)


class SteadyStateFrameError(tf.keras.metrics.Metric):
    """mean absolute error in resampled frames, over labeled scans only"""
    def __init__(self, name='frame_mae', **kwargs):
        super().__init__(name=name, **kwargs)
        self.total = self.add_weight(name='total', shape=(), initializer='zeros')
        self.count = self.add_weight(name='count', shape=(), initializer='zeros')

    def update_state(self, y_true, y_pred, sample_weight=None):
        labeled = tf.cast(y_true >= 0, tf.float32)
        self.total.assign_add(tf.reduce_sum(labeled * tf.abs(y_true - y_pred)) * (T_DIM - 1))
        self.count.assign_add(tf.reduce_sum(labeled))

    def result(self):
        return self.total / tf.maximum(self.count, 1.0)

    def reset_state(self):
        self.total.assign(0.0)
        self.count.assign(0.0)


def compile_vif_model(model, early_frame_weight=EARLY_FRAME_WEIGHT, fitness_weight=0.0, learning_rate=0.001):
    opt = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    vf_metrics = [quality_ultimate] + ([fitness_shortfall] if fitness_weight > 0 else [])
    model.compile(
        optimizer=opt,
        loss={"cast": None, "vf": make_loss_huber(early_frame_weight, fitness_weight), "vol": None, "end_of_steady_state": loss_steady_state},
        loss_weights={"cast": None, "vf": 1.0, "vol": None, "end_of_steady_state": 0.2},
        metrics={"vf": vf_metrics, "end_of_steady_state": [SteadyStateFrameError()]}
    )


def load_vif_weights(model, path):
    """
    load weights into a model built by one of the unet3d_* functions;
    returns False if the checkpoint predates the end-of-steady-state head
    (the mask/curve weights are still loaded, the head stays untrained)
    """
    try:
        model.load_weights(path)
        return True
    except ValueError:
        # older checkpoints only have the cast/vf/vol outputs
        tf.keras.models.Model(inputs=model.inputs, outputs=model.outputs[:3]).load_weights(path)
        print(f'{path} has no end-of-steady-state head, skipping that prediction')
        return False


def attention_block(x, filters):
    # Compute Query (Q), Key (K), and Value (V) using learned linear projections
    Q = Conv3D(filters, (1, 1, 1), padding='same')(x)  # Query
    Q = Reshape((-1, filters))(Q)

    K = Conv3D(filters, (1, 1, 1), padding='same')(x)  # Key
    K = Reshape((-1, filters))(K)
    K = Permute((2, 1))(K)

    V = Conv3D(filters, (1, 1, 1), padding='same')(x)  # Value
    V = Reshape((-1, filters))(V)

    attention_scores = tf.matmul(Q, K)  # Shape: (depth * height * width, depth * height * width)
    scaling_factor = tf.math.sqrt(tf.cast(filters, tf.float32))
    attention_scores = attention_scores / scaling_factor
    attention_weights = Activation('softmax')(attention_scores)

    out = tf.matmul(attention_weights, V)  # Shape: (depth * height * width, filters)

    # Reshape back to original spatial dimensions with updated filters
    out = Reshape((x.shape[1], x.shape[2], x.shape[3], filters))(out)

    return out

def modified_attention_block(x, filters):

    Q = Conv3D(filters // 8, (1, 1, 1), padding='same')(x)
    Q = Reshape((-1, filters // 8))(Q)

    K = Conv3D(filters // 8, (1, 1, 1), padding='same')(x)
    K = Reshape((-1, filters // 8))(K)
    K = Permute((2, 1))(K)

    attention = tf.matmul(Q, K)
    attention = Activation('softmax')(attention)

    V = Conv3D(filters, (1, 1, 1), padding='same')(x)
    V = Reshape((-1, filters))(V)

    out = tf.matmul(attention, V)
    out = Reshape((x.shape[1], x.shape[2], x.shape[3], filters))(out)
    out = Conv3D(filters, (1, 1, 1), padding='same')(out)

    out = Add()([x, out])      # Added learned weights from previous layers
    return out


# default kernel sizes, those of every checkpoint trained before --kernel_ao/--kernel_body. Conv3D kernels
# apply to the input's axes in order and the input is (x, y, z, time), so these span 3 voxels in x,
# 11 (7) in y and 11 (7) through the slices
KERNEL_SIZE_AO = (3, 11, 11)
KERNEL_SIZE_BODY = (3, 7, 7)
# training defaults on the native grid: about the same anatomy as the kernels above cover on the resampled grid
# (resampling stretches the 12-14-slice sites to 32 slices, so 11 resampled slices are about 5 native ones)
NATIVE_KERNEL_SIZE_AO = (3, 11, 5)
NATIVE_KERNEL_SIZE_BODY = (3, 7, 3)


def default_kernel_sizes(grid):
    """(kernel_size_ao, kernel_size_body) that training uses on grid when --kernel_ao/--kernel_body aren't given"""
    return (NATIVE_KERNEL_SIZE_AO, NATIVE_KERNEL_SIZE_BODY) if grid == 'native' else (KERNEL_SIZE_AO, KERNEL_SIZE_BODY)


NORM_GROUPS = 8


def conv_block(x, filters, kernel_size, norm, legacy_norm=False):
    """
    two 3D convs.
    norm='all': conv -> GroupNorm(NORM_GROUPS) -> LeakyReLU for each conv; GroupNorm suits batch size 1
        and keeps activations in range in every block.
    norm='legacy': the layout of checkpoints trained before that, kept so they still load: convs with a
        built-in LeakyReLU and, where legacy_norm is set, a per-channel GroupNorm after the second conv.
    """
    for _ in range(2):
        if norm == 'all':
            x = Conv3D(filters, kernel_size, padding='same', use_bias=False)(x)
            x = tf.keras.layers.GroupNormalization(groups=NORM_GROUPS)(x)
            x = keras.layers.LeakyReLU(negative_slope=0.3)(x)
        else:
            x = Conv3D(filters, kernel_size, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(x)
    if norm == 'legacy' and legacy_norm:
        x = tf.keras.layers.GroupNormalization(groups=-1)(x)
    return x


def unet3d(img_size, kernel_size_ao, kernel_size_body, nchannels, augment, norm, bottleneck_filters, bottleneck_block=None,
           early_frame_weight=EARLY_FRAME_WEIGHT, curve_roi='mask', square_temperature=SQUARE_TEMPERATURE,
           native_grid=False):
    """3-level 3D U-Net shared by the unet3d_* models; bottleneck_block(x, filters) optionally follows the bottleneck"""
    if norm not in ('all', 'legacy'):
        raise ValueError(f"norm must be 'all' or 'legacy', not {norm!r}")

    if native_grid:
        # scans keep their own voxels (see GRIDS in utils_vif), so any size that's a multiple of 8
        img_size = (None, None, None)
    inputs = tf.keras.layers.Input((img_size[0], img_size[1], img_size[2], nchannels))
    # marks native-grid checkpoints (see checkpoint_grid)
    model_input = NativeGridInput()(inputs) if native_grid else inputs
    # training-time augmentation; the curve is computed from the augmented volume so it matches the mask
    input_img = Augment3D(enabled=augment, name='augment')(model_input)

    # encoder
    conv1 = conv_block(input_img, 32, kernel_size_ao, norm, legacy_norm=True)
    pool1 = MaxPool3D(pool_size=(2, 2, 2))(conv1)
    conv2 = conv_block(pool1, 64, kernel_size_body, norm)
    pool2 = MaxPool3D(pool_size=(2, 2, 2))(conv2)
    conv3 = conv_block(pool2, 128, kernel_size_body, norm, legacy_norm=True)
    pool3 = MaxPool3D(pool_size=(2, 2, 2))(conv3)

    # bottleneck
    conv4 = conv_block(pool3, bottleneck_filters, kernel_size_body, norm)
    if bottleneck_block is not None:
        conv4 = bottleneck_block(conv4, bottleneck_filters)

    # decoder
    up1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv4), conv3], axis=-1)
    conv5 = conv_block(up1, 128, kernel_size_body, norm, legacy_norm=True)
    up2 = concatenate([UpSampling3D(size=(2, 2, 2))(conv5), conv2], axis=-1)
    conv6 = conv_block(up2, 64, kernel_size_body, norm)
    up3 = concatenate([UpSampling3D(size=(2, 2, 2))(conv6), conv1], axis=-1)
    conv7 = conv_block(up3, 32, kernel_size_ao, norm, legacy_norm=True)

    binConv, curve, mask_vol, end_of_steady_state = vif_outputs(input_img, conv7, curve_roi, square_temperature)

    model = tf.keras.models.Model(inputs=inputs, outputs=(binConv, curve, mask_vol, end_of_steady_state))

    compile_vif_model(model, early_frame_weight)

    return model


def unet3d_attention(img_size = (None, None, None), kernel_size_ao=KERNEL_SIZE_AO, kernel_size_body=KERNEL_SIZE_BODY, nchannels = T_DIM, augment = False, norm = 'all', early_frame_weight = EARLY_FRAME_WEIGHT, curve_roi = 'mask', square_temperature = SQUARE_TEMPERATURE, native_grid = False):
    return unet3d(img_size, kernel_size_ao, kernel_size_body, nchannels, augment, norm,
                  bottleneck_filters=256, bottleneck_block=attention_block, early_frame_weight=early_frame_weight,
                  curve_roi=curve_roi, square_temperature=square_temperature, native_grid=native_grid)


def unet3d_modified_attention(img_size = (None, None, None), kernel_size_ao=KERNEL_SIZE_AO, kernel_size_body=KERNEL_SIZE_BODY, nchannels = T_DIM, augment = False, norm = 'all', early_frame_weight = EARLY_FRAME_WEIGHT, curve_roi = 'mask', square_temperature = SQUARE_TEMPERATURE, native_grid = False):
    return unet3d(img_size, kernel_size_ao, kernel_size_body, nchannels, augment, norm,
                  bottleneck_filters=256, bottleneck_block=modified_attention_block, early_frame_weight=early_frame_weight,
                  curve_roi=curve_roi, square_temperature=square_temperature, native_grid=native_grid)


def unet3d_best(img_size = (None, None, None), kernel_size_ao=KERNEL_SIZE_AO, kernel_size_body=KERNEL_SIZE_BODY, nchannels = T_DIM, augment = False, norm = 'all', early_frame_weight = EARLY_FRAME_WEIGHT, curve_roi = 'mask', square_temperature = SQUARE_TEMPERATURE, native_grid = False):
    return unet3d(img_size, kernel_size_ao, kernel_size_body, nchannels, augment, norm,
                  bottleneck_filters=320, early_frame_weight=early_frame_weight,
                  curve_roi=curve_roi, square_temperature=square_temperature, native_grid=native_grid)


class NativeGridInput(tf.keras.layers.Layer):
    """identity on the input of a native-grid model. Checkpoints name a layer's group after its class
    (native_grid_input), which is how checkpoint_grid tells native-grid checkpoints apart"""
    def call(self, x):
        return x


def model_grid(model):
    """'native' or 'resampled': the voxel grid a model built by unet3d takes (GRIDS in utils_vif)"""
    return 'native' if any(isinstance(layer, NativeGridInput) for layer in model.layers) else 'resampled'


def checkpoint_grid(path):
    """'native' or 'resampled': the voxel grid the checkpoint at path was trained on"""
    import h5py
    found = []
    try:
        with h5py.File(path, 'r') as f:
            f.visit(lambda name: found.append(name) if name.split('/')[-1] == 'native_grid_input' else None)
    except OSError:
        pass
    return 'native' if found else 'resampled'


def parse_kernel_size(text):
    """'11,11,3' or '(11, 11, 3)' -> (11, 11, 3): Conv3D kernel size along x, y, z"""
    size = tuple(int(v) for v in text.strip().strip('()').split(','))
    if len(size) != 3 or min(size) < 1:
        raise ValueError(f'kernel size needs 3 positive integers (x, y, z), not {text!r}')
    if size == (1, 1, 1):
        raise ValueError("kernel size 1,1,1 isn't supported: checkpoint_kernel_sizes can't read it back from the checkpoint")
    return size


def checkpoint_kernel_sizes(path):
    """
    (kernel_size_ao, kernel_size_body) of the U-Net in a checkpoint, read from its weight shapes: the
    first/last blocks are the 32-filter convs, the body's first block the 64-filter ones.
    falls back to the defaults if the file can't be read that way
    """
    import h5py
    found = {32: set(), 64: set()}
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and len(obj.shape) == 5 and not name.startswith('optimizer'):
            spatial, out_filters = tuple(int(v) for v in obj.shape[:3]), int(obj.shape[4])
            if out_filters in found and spatial != (1, 1, 1):
                found[out_filters].add(spatial)
    try:
        with h5py.File(path, 'r') as f:
            f.visititems(visit)
    except OSError:
        return KERNEL_SIZE_AO, KERNEL_SIZE_BODY
    if len(found[32]) != 1 or len(found[64]) != 1:
        return KERNEL_SIZE_AO, KERNEL_SIZE_BODY
    return found[32].pop(), found[64].pop()


def load_vif_model(path, img_size, builder=unet3d_best):
    """
    build a model whose layout matches the checkpoint at path and load it: its kernel sizes and voxel
    grid (model_grid(model) says which, for preprocessing), and the current layout (norm='all') or,
    for checkpoints trained before it, norm='legacy'.
    returns (model, has_end_of_steady_state_head)
    """
    kernel_size_ao, kernel_size_body = checkpoint_kernel_sizes(path)
    kernels = dict(kernel_size_ao=kernel_size_ao, kernel_size_body=kernel_size_body,
                   native_grid=checkpoint_grid(path) == 'native')
    if (kernel_size_ao, kernel_size_body) != (KERNEL_SIZE_AO, KERNEL_SIZE_BODY):
        print(f'{path}: kernel sizes {kernel_size_ao} / {kernel_size_body}')
    try:
        model = builder(img_size=img_size, norm='all', **kernels)
        has_end_ss = load_vif_weights(model, path)
    except ValueError:
        print(f'{path} predates GroupNorm in every conv block, loading it with the legacy layout')
        model = builder(img_size=img_size, norm='legacy', **kernels)
        has_end_ss = load_vif_weights(model, path)
    model.trainable = False
    return model, has_end_ss
