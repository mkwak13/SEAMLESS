"""SEAMLESS model loading and single-frame depth inference.

`load_model` loads a checkpoint folder (encoder.pth, depth.pth,
decompose_encoder.pth, decompose.pth). `infer_depth` runs the decomposition
network, suppresses the predicted specular pixels in the image and in the
albedo, and feeds [filtered image, filtered albedo, mask] (7 channels) to the
depth network.
"""
from __future__ import absolute_import, division, print_function

import os

import PIL.Image as pil
import torch
import torch.nn.functional as F
from torchvision import transforms

import networks
from layers import disp_to_depth
from specular import suppress_specular

# specular fill windows at inference (image, albedo), as used for the paper's results
KERNEL_IMG = 7
KERNEL_ALBEDO = 21


class SeamlessModel(object):
    def __init__(self, encoder, depth_decoder, decompose_encoder, decompose_decoder, feed_height, feed_width, device):
        self.encoder = encoder
        self.depth_decoder = depth_decoder
        self.decompose_encoder = decompose_encoder
        self.decompose_decoder = decompose_decoder
        self.feed_height = feed_height
        self.feed_width = feed_width
        self.device = device


def load_model(weights_folder, num_layers=18, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_folder = os.path.expanduser(weights_folder)
    assert os.path.isdir(weights_folder), "Cannot find a folder at {}".format(weights_folder)

    def load(name):
        return torch.load(os.path.join(weights_folder, name + ".pth"), map_location=device)

    encoder_dict = load("encoder")
    encoder = networks.ResnetEncoder(num_layers, False)
    encoder.encoder.conv1 = torch.nn.Conv2d(7, 64, kernel_size=7, stride=2, padding=3, bias=False)
    encoder.load_state_dict({k: v for k, v in encoder_dict.items() if k not in ("height", "width")})
    depth_decoder = networks.DepthDecoder(encoder.num_ch_enc)
    depth_decoder.load_state_dict(load("depth"))
    decompose_encoder = networks.ResnetEncoder(num_layers, False)
    decompose_encoder.load_state_dict(load("decompose_encoder"))
    decompose_decoder = networks.DecomposeDecoder(decompose_encoder.num_ch_enc)
    decompose_decoder.load_state_dict(load("decompose"))
    for m in (encoder, depth_decoder, decompose_encoder, decompose_decoder):
        m.to(device).eval()
    return SeamlessModel(encoder, depth_decoder, decompose_encoder, decompose_decoder,
                         encoder_dict["height"], encoder_dict["width"], device)


def preprocess_image(image, feed_height, feed_width):
    """RGB PIL image -> ((1,3,feed_height,feed_width) tensor in [0,1], (width, height) of the source)."""
    resized = image.resize((feed_width, feed_height), pil.LANCZOS)
    return transforms.ToTensor()(resized).unsqueeze(0), image.size


@torch.no_grad()
def infer_depth(model, input_tensor, min_depth=0.1, max_depth=150.0, original_size=None):
    """One forward pass on a (1,3,feed_H,feed_W) tensor in [0,1].

    Returns a dict of numpy arrays: pred_depth (H,W), spec_mask (H,W),
    albedo (feed_H,feed_W,3, after specular suppression) and shading (feed_H,feed_W).
    H,W = original_size (width, height) if given, else the feed resolution.
    """
    x = input_tensor.to(model.device)
    albedo, shading, mask = model.decompose_decoder(model.decompose_encoder(x))
    filtered, albedo_filtered = suppress_specular(x, albedo, mask, KERNEL_IMG, KERNEL_ALBEDO)
    outputs = model.depth_decoder(model.encoder(torch.cat([filtered, albedo_filtered, mask], dim=1)))
    disp, _ = disp_to_depth(outputs[("disp", 0)], min_depth, max_depth)

    if original_size is not None:
        w, h = original_size
        disp = F.interpolate(disp, (h, w), mode="bilinear", align_corners=False)
        mask = F.interpolate(mask, (h, w), mode="bilinear", align_corners=False)

    return {"pred_depth": 1.0 / disp.squeeze().cpu().numpy(),
            "spec_mask": mask.squeeze().cpu().numpy(),
            "albedo": albedo_filtered.squeeze(0).permute(1, 2, 0).cpu().numpy(),
            "shading": shading.squeeze().cpu().numpy()}
