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

# @keras.saving.register_keras_serializable(package='Custom', name='loss_huber')
def loss_huber(y_true, y_pred):
    flatten = tf.keras.layers.Flatten()
    y_true = tf.cast(y_true, tf.float32)
    y_pred = tf.cast(y_pred, tf.float32)
    
    # Normalize data to emphasize intensity curve shape over magnitudes
    y_true_f = flatten(y_true / (y_true[:, 0]))
    y_pred_f = flatten(y_pred / (y_pred[:, 0]))
    
    huber = tf.keras.losses.Huber(delta=1.0, reduction='sum_over_batch_size', name='huber_loss')
    # Weights should be size [batch_size, T_DIM]
    # weight first 10 points 3:1 to last 22 points
    weights = np.concatenate((np.ones(10)*3, np.ones(22)))
    loss = huber(y_true_f, y_pred_f, weights)
    
    return 200*loss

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
    which divides each curve by its first frame. identity at inference (training=False) or when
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
        if x.shape[1] == x.shape[2]:
            x = tf.cond(u[3] < 0.5, lambda: tf.transpose(x, [0, 2, 1, 3, 4]), lambda: x)
        log_scale = tf.random.uniform((), np.log(self.scale_range[0]), np.log(self.scale_range[1]))
        return x * tf.exp(log_scale)

    def get_config(self):
        config = super().get_config()
        config.update({'enabled': self.enabled, 'scale_range': self.scale_range})
        return config


def vif_outputs(input_img, features):
    """
    output tail shared by the unet3d_* models: mask, curve, mask volume and end of steady state.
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
    # sum of pred AIF / binary mask voxels
    curve = Lambda(computeCurve, name="vf", dtype='float32')([binConv, roiConv])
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


def compile_vif_model(model):
    opt = tf.keras.optimizers.Adam(learning_rate=0.001)
    model.compile(
        optimizer=opt,
        loss={"cast": None, "vf": loss_huber, "vol": None, "end_of_steady_state": loss_steady_state},
        loss_weights={"cast": None, "vf": 1.0, "vol": None, "end_of_steady_state": 0.2},
        metrics={"vf": [quality_ultimate], "end_of_steady_state": [SteadyStateFrameError()]}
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


def unet3d_attention(img_size = (None, None, None), kernel_size_ao=(3, 11, 11), kernel_size_body=(3, 7, 7), nchannels = T_DIM, augment = False):
    
    inputs = tf.keras.layers.Input((img_size[0], img_size[1], img_size[2], nchannels))
    # training-time augmentation; the curve is computed from the augmented volume so it matches the mask
    input_img = Augment3D(enabled=augment, name='augment')(inputs)
    
    # encoder
    conv1_1 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(input_img)
    conv1_2 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv1_1)
    conv1_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv1_2)
    pool1 = MaxPool3D(pool_size=(2, 2, 2))(conv1_2)

    conv2_1 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool1)
    conv2_2 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv2_1)
    pool2 = MaxPool3D(pool_size=(2, 2, 2))(conv2_2)

    conv3_1 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool2)
    conv3_2 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv3_1)
    conv3_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv3_2)
    pool3 = MaxPool3D(pool_size=(2, 2, 2))(conv3_2)

    # botleneck
    conv4_1 = Conv3D(256, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool3)
    conv4_2 = Conv3D(256, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv4_1)
    conv4_2 = attention_block(conv4_2, 256)

    # decoder
    up1_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv4_2), conv3_2],axis=-1)
    conv5_1 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up1_1)
    conv5_2 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv5_1)
    conv5_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv5_2)

    up2_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv5_2), conv2_2],axis=-1)
    conv6_1 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up2_1)
    conv6_2 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv6_1)

    up3_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv6_2), conv1_2],axis=-1)
    conv7_1 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up3_1)
    conv7_2 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv7_1)
    conv7_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv7_2)

    binConv, curve, mask_vol, end_of_steady_state = vif_outputs(input_img, conv7_2)

    model = tf.keras.models.Model(inputs=inputs, outputs=(binConv, curve, mask_vol, end_of_steady_state))

    compile_vif_model(model)

    return model


def unet3d_modified_attention(img_size = (None, None, None), kernel_size_ao=(3, 11, 11), kernel_size_body=(3, 7, 7), nchannels = T_DIM, augment = False):
    
    inputs = tf.keras.layers.Input((img_size[0], img_size[1], img_size[2], nchannels))
    # training-time augmentation; the curve is computed from the augmented volume so it matches the mask
    input_img = Augment3D(enabled=augment, name='augment')(inputs)
    
    # encoder
    conv1_1 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(input_img)
    conv1_2 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv1_1)
    conv1_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv1_2)
    pool1 = MaxPool3D(pool_size=(2, 2, 2))(conv1_2)

    conv2_1 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool1)
    conv2_2 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv2_1)
    pool2 = MaxPool3D(pool_size=(2, 2, 2))(conv2_2)

    conv3_1 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool2)
    conv3_2 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv3_1)
    conv3_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv3_2)
    pool3 = MaxPool3D(pool_size=(2, 2, 2))(conv3_2)

    # botleneck
    conv4_1 = Conv3D(256, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool3)
    conv4_2 = Conv3D(256, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv4_1)
    conv4_2 = modified_attention_block(conv4_2, 256)

    # decoder
    up1_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv4_2), conv3_2],axis=-1)
    conv5_1 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up1_1)
    conv5_2 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv5_1)
    conv5_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv5_2)

    up2_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv5_2), conv2_2],axis=-1)
    conv6_1 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up2_1)
    conv6_2 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv6_1)

    up3_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv6_2), conv1_2],axis=-1)
    conv7_1 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up3_1)
    conv7_2 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv7_1)
    conv7_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv7_2)

    binConv, curve, mask_vol, end_of_steady_state = vif_outputs(input_img, conv7_2)

    model = tf.keras.models.Model(inputs=inputs, outputs=(binConv, curve, mask_vol, end_of_steady_state))

    compile_vif_model(model)

    return model

    
def unet3d_best(img_size = (None, None, None), kernel_size_ao=(3, 11, 11), kernel_size_body=(3, 7, 7), nchannels = T_DIM, augment = False):
    
    inputs = tf.keras.layers.Input((img_size[0], img_size[1], img_size[2], nchannels))
    # training-time augmentation; the curve is computed from the augmented volume so it matches the mask
    input_img = Augment3D(enabled=augment, name='augment')(inputs)
    
    # encoder
    conv1_1 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(input_img)
    conv1_2 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv1_1)
    conv1_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv1_2)
    pool1 = MaxPool3D(pool_size=(2, 2, 2))(conv1_2)

    conv2_1 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool1)
    conv2_2 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv2_1)
    pool2 = MaxPool3D(pool_size=(2, 2, 2))(conv2_2)

    conv3_1 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool2)
    conv3_2 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv3_1)
    conv3_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv3_2)
    pool3 = MaxPool3D(pool_size=(2, 2, 2))(conv3_2)

    # botleneck
    conv4_1 = Conv3D(320, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(pool3)
    conv4_2 = Conv3D(320, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv4_1)

    # decoder
    up1_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv4_2), conv3_2],axis=-1)
    conv5_1 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up1_1)
    conv5_2 = Conv3D(128, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv5_1)
    conv5_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv5_2)

    up2_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv5_2), conv2_2],axis=-1)
    conv6_1 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up2_1)
    conv6_2 = Conv3D(64, kernel_size_body, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv6_1)

    up3_1 = concatenate([UpSampling3D(size=(2, 2, 2))(conv6_2), conv1_2],axis=-1)
    conv7_1 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(up3_1)
    conv7_2 = Conv3D(32, kernel_size_ao, activation=keras.layers.LeakyReLU(alpha=0.3), padding='same')(conv7_1)
    conv7_2 = tf.keras.layers.GroupNormalization(groups=-1)(conv7_2)

    binConv, curve, mask_vol, end_of_steady_state = vif_outputs(input_img, conv7_2)

    model = tf.keras.models.Model(inputs=inputs, outputs=(binConv, curve, mask_vol, end_of_steady_state))

    compile_vif_model(model)

    return model
