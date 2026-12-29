# Copyright Niantic 2019. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

from __future__ import absolute_import, division, print_function

import os
import random
import re

import numpy as np
import torch
import torch.utils.data as data
from PIL import Image, ImageFile
from torchvision import transforms
from torchvision.transforms import functional as F

ImageFile.LOAD_TRUNCATED_IMAGES = True


def pil_loader(path):
    with open(path, 'rb') as f:
        with Image.open(f) as img:
            return img.convert('RGB')


class MonoDataset(data.Dataset):
    """Monocular video frames: for every listed frame, returns the frame and its
    neighbours (frame_idxs) at num_scales scales, raw ("color") and colour-jittered
    ("color_aug", same jitter for all frames of an item), plus the intrinsics."""

    def __init__(self, data_path, filenames, height, width, frame_idxs, num_scales, is_train=False, img_ext='.png'):
        super(MonoDataset, self).__init__()
        self.data_path = data_path
        self.filenames = filenames
        self.height = height
        self.width = width
        self.num_scales = num_scales
        self.frame_idxs = frame_idxs
        self.is_train = is_train
        self.img_ext = img_ext
        self.loader = pil_loader
        self.to_tensor = transforms.ToTensor()
        self.frame_range_cache = {}

        self.brightness = (0.8, 1.2)
        self.contrast = (0.8, 1.2)
        self.saturation = (0.8, 1.2)
        self.hue = (-0.1, 0.1)

        self.resize = {}
        for i in range(self.num_scales):
            s = 2 ** i
            self.resize[i] = transforms.Resize((self.height // s, self.width // s), interpolation=Image.ANTIALIAS)

    def preprocess(self, inputs, do_color_aug):
        """Resize colour images to the required scales and augment if required."""
        for k in list(inputs):
            if "color" in k:
                n, im, i = k
                for i in range(self.num_scales):
                    inputs[(n, im, i)] = self.resize[i](inputs[(n, im, i - 1)])

        if do_color_aug:
            fn_idx, brightness_factor, contrast_factor, saturation_factor, hue_factor = \
                transforms.ColorJitter.get_params(self.brightness, self.contrast, self.saturation, self.hue)

        for k in list(inputs):
            f = inputs[k]
            if "color" in k:
                n, im, i = k
                inputs[(n, im, i)] = self.to_tensor(f)
                if do_color_aug:
                    for fn_id in fn_idx:
                        if fn_id == 0:
                            f = F.adjust_brightness(f, brightness_factor)
                        elif fn_id == 1:
                            f = F.adjust_contrast(f, contrast_factor)
                        elif fn_id == 2:
                            f = F.adjust_saturation(f, saturation_factor)
                        elif fn_id == 3:
                            f = F.adjust_hue(f, hue_factor)
                inputs[(n + "_aug", im, i)] = self.to_tensor(f)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, index):
        """Keys: ("color", <frame_id>, <scale>), ("color_aug", <frame_id>, <scale>),
        ("K", <scale>) and ("inv_K", <scale>). Scale 0 is (height, width), scale s is 2**s smaller."""
        inputs = {}
        do_color_aug = self.is_train and random.random() > 0.5

        # split lines: <video>/<frame>.png, relative to data_path
        path = self.filenames[index].split()[0]
        folder = os.path.join(self.data_path, os.path.dirname(path))
        frame_index = int(re.search(r'\d+', os.path.basename(path).split(".")[0]).group())

        # keep the neighbouring frames inside the video
        if folder not in self.frame_range_cache:
            indices = sorted(int(re.search(r'\d+', f).group())
                             for f in os.listdir(folder) if f.endswith(self.img_ext))
            self.frame_range_cache[folder] = (indices[0], indices[-1])
        min_idx, max_idx = self.frame_range_cache[folder]
        frame_index = min(max(frame_index, min_idx - min(self.frame_idxs)), max_idx - max(self.frame_idxs))

        for i in self.frame_idxs:
            inputs[("color", i, -1)] = self.get_color(folder, frame_index + i)

        # intrinsics at every scale
        for scale in range(self.num_scales):
            K = self.K.copy()
            K[0, :] *= self.width // (2 ** scale)
            K[1, :] *= self.height // (2 ** scale)
            inputs[("K", scale)] = torch.from_numpy(K)
            inputs[("inv_K", scale)] = torch.from_numpy(np.linalg.pinv(K))

        self.preprocess(inputs, do_color_aug)
        for i in self.frame_idxs:
            del inputs[("color", i, -1)]
            del inputs[("color_aug", i, -1)]
        return inputs

    def get_color(self, folder, frame_index):
        raise NotImplementedError
