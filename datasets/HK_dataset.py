from __future__ import absolute_import, division, print_function

import os

import numpy as np

from .mono_dataset import MonoDataset


class HKDataset(MonoDataset):
    """Hyper-Kvasir frames, stored as <data_path>/<video>/<frame:05d>.png."""

    def __init__(self, *args, **kwargs):
        super(HKDataset, self).__init__(*args, **kwargs)
        # Hyper-Kvasir provides no intrinsics: mean C3VD intrinsics of the undistorted
        # frames, normalised by the image size (fx, fy, cx, cy)
        fx, fy, cx, cy = 0.6423119966210151, 0.6401273085242651, 0.4824200466376491, 0.5298353978680292
        self.K = np.array([[fx, 0, cx, 0],
                           [0, fy, cy, 0],
                           [0, 0, 1, 0],
                           [0, 0, 0, 1]], dtype=np.float32)

    def get_color(self, folder, frame_index):
        return self.loader(os.path.join(folder, "{:05d}{}".format(frame_index, self.img_ext)))
