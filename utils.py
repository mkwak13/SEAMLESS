from __future__ import absolute_import, division, print_function
import os
import cv2
import numpy as np
import PIL.Image as pil
import torchvision.transforms as T
import matplotlib as mpl
import matplotlib.cm as cm
# from torchvision.utils import flow_to_image

def readlines(filename):
    """Read all the lines in a text file and return as a list
    """
    with open(filename, 'r') as f:
        lines = f.read().splitlines()
    return lines


def normalize_image(x):
    """Rescale image pixels to span range [0, 1]
    """
    ma = float(x.max().cpu().data)
    mi = float(x.min().cpu().data)
    d = ma - mi if ma != mi else 1e5
    result=(x - mi) / d
    return result

def visualize_depth(depth):
    """
    depth: (H, W)
    """
    depth=depth.squeeze()
    x = depth.cpu().detach().numpy()
    vmax = np.percentile(x, 95)

    normalizer = mpl.colors.Normalize(vmin=x.min(), vmax=vmax) # 归一化到0-1
    mapper = cm.ScalarMappable(norm=normalizer, cmap='magma') # colormap
    colormapped_im = (mapper.to_rgba(x)[:, :, :3] * 255).astype(np.uint8)
    colormapped_im=np.transpose(colormapped_im,(2,0,1))
    return colormapped_im

def sec_to_hm(t):
    """Convert time in seconds to time in hours, minutes and seconds
    e.g. 10239 -> (2, 50, 39)
    """
    t = int(t)
    s = t % 60
    t //= 60
    m = t % 60
    t //= 60
    return t, m, s


def sec_to_hm_str(t):
    """Convert time in seconds to a nice string
    e.g. 10239 -> '02h50m39s'
    """
    h, m, s = sec_to_hm(t)
    return "{:02d}h{:02d}m{:02d}s".format(h, m, s)
