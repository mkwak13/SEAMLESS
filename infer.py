"""Predict depth for one image or a folder of images with a trained SEAMLESS model.

    python infer.py --weights models/seamless/models/weights_19 --input frame.png --output out/

Writes <name>_depth.npy (relative depth, network output scale) and <name>_depth.png
(colour-mapped, darker = farther) for every input image.
"""
import argparse, glob, os
import numpy as np
import torch
import matplotlib.cm as cm
from PIL import Image
from shades_inference import load_shades_model, preprocess_image, infer_depth

p = argparse.ArgumentParser()
p.add_argument("--weights", required=True, help="checkpoint folder, e.g. models/seamless/models/weights_19")
p.add_argument("--input", required=True, help="image file or folder of images")
p.add_argument("--output", required=True, help="output folder")
a = p.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = load_shades_model(a.weights, device=dev, is_shadespp=True)
files = sorted(f for e in ("png", "jpg", "jpeg") for f in glob.glob(os.path.join(a.input, "*." + e))) \
    if os.path.isdir(a.input) else [a.input]
os.makedirs(a.output, exist_ok=True)
for f in files:
    img = Image.open(f).convert("RGB")
    x, size = preprocess_image(img, model.feed_height, model.feed_width)
    with torch.no_grad():
        d = infer_depth(model, x.to(dev), original_size=size)["pred_depth"]
    name = os.path.splitext(os.path.basename(f))[0]
    np.save(os.path.join(a.output, name + "_depth.npy"), d.astype(np.float32))
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    rgb = (cm.magma_r(np.clip((d - lo) / max(hi - lo, 1e-12), 0, 1))[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).save(os.path.join(a.output, name + "_depth.png"))
    print(f)
