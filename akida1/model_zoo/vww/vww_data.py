#!/usr/bin/env python
# Copyright 2025 Brainchip Holdings Ltd.  Apache 2.0 License

import os
import shutil
import tarfile

import numpy as np
import pooch
import tensorflow as tf
from tf_keras.preprocessing.image import ImageDataGenerator
from tf_keras.utils import set_random_seed

# The VWW dataset (derived from MS-COCO 2014, 96x96) is hosted on the BrainChip
# dataset mirror. The archive is split into train/ and val/, but get_data()
# expects one folder per class and makes its own 90/10 split, so the two
# splits are merged after extraction.
DATASET_URL = ('https://data.brainchip.com/dataset-mirror/vww/'
               'vw_coco2014_96_trainval.tar.gz')
DATASET_SHA256 = '19682703492967c1beac3afbc56b72d288d695687a9dd454da0c1c118830ed1b'
CLASSES = ('person', 'non_person')


def ensure_dataset(data_path):
    """ Downloads and lays out the VWW dataset if it is not already present.

    Does nothing if `data_path` already contains one folder per class.

    Args:
        data_path (str): path where the dataset is expected, e.g.
            './data/vw_coco2014_96'
    """
    if all(os.path.isdir(os.path.join(data_path, c)) for c in CLASSES):
        return

    root = os.path.dirname(os.path.abspath(data_path))
    os.makedirs(root, exist_ok=True)
    try:
        archive = pooch.retrieve(url=DATASET_URL,
                                 known_hash=f'sha256:{DATASET_SHA256}',
                                 path=root,
                                 fname='vw_coco2014_96_trainval.tar.gz')
    except Exception as e:
        raise RuntimeError(
            f'Could not download the VWW dataset from {DATASET_URL} ({e}). '
            f'Download it manually and extract it to {data_path} so that it '
            f'contains one folder per class ({", ".join(CLASSES)}). '
            'See README.md.') from e

    with tarfile.open(archive) as tf_archive:
        kwargs = {'filter': 'data'} if hasattr(tarfile, 'data_filter') else {}
        tf_archive.extractall(root, **kwargs)

    # Merge the train/ and val/ splits into one folder per class
    for cls in CLASSES:
        dst = os.path.join(data_path, cls)
        os.makedirs(dst, exist_ok=True)
        for split in ('train', 'val'):
            src = os.path.join(data_path, split, cls)
            if os.path.isdir(src):
                for name in os.listdir(src):
                    shutil.move(os.path.join(src, name), dst)
    for split in ('train', 'val'):
        shutil.rmtree(os.path.join(data_path, split), ignore_errors=True)
    os.remove(archive)


def get_data(data_path, input_shape, batch_size, seed=42):
    """ Loads VWW data.

    Args:
        data_path (str): path to data
        input_shape (tuple): input image shape (height, width, channels)
        batch_size (int): the batch size
        dtype (tf.dtypes.DType, optional): input data type. Defaults to tf.uint8.

    Returns:
        tf_keras.data.Dataset, tf_keras.data.Dataset: training dataset, validation dataset
    """
    ensure_dataset(data_path)
    set_random_seed(seed)

    # Set aside .1 split for validation
    validation_split = 0.1

    # Create a data generator with data augmentation and load files from
    # directory
    train_datagen = ImageDataGenerator(
        rotation_range = 10,
        width_shift_range = 0.05,
        height_shift_range = 0.05,
        zoom_range = 0.1,
        horizontal_flip = True,
        validation_split = validation_split)
    
    train_generator = train_datagen.flow_from_directory(
        data_path,
        target_size=input_shape[:2],
        batch_size=batch_size,
        subset = 'training',
        color_mode='rgb',
        class_mode = 'sparse',
        shuffle=True)

    val_datagen = ImageDataGenerator(
        validation_split = validation_split)
    
    val_generator = val_datagen.flow_from_directory(
        data_path,
        target_size=input_shape[:2],
        batch_size=batch_size,
        subset = 'validation',
        color_mode='rgb',
        class_mode = 'sparse',
        shuffle=False)

    return train_generator, val_generator 

def get_samples(data_path, input_shape, num_samples=1024):
    """ Loads image samples from the train split as a numpy array.

    No augmentation is applied; images are only resized to input_shape.
    Suitable for model calibration and testing.

    Args:
        data_path (str): path to data
        input_shape (tuple): input image shape (height, width, channels)
        num_samples (int): number of samples to return. Defaults to 1024.

    Returns:
        np.ndarray: array of shape (num_samples, height, width, channels), dtype uint8
    """
    ensure_dataset(data_path)
    generator = ImageDataGenerator().flow_from_directory(
        data_path,
        target_size=input_shape[:2],
        batch_size=num_samples,
        shuffle=False)

    images, _ = next(generator)
    return images[:num_samples].astype(np.uint8)
