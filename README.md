# SEAMLESS

Code for **SEAMLESS: Specularity-Aware End-to-End Adaptive Masking and Luminance Estimation via Self-Supervision** (IPCAI 2027, IJCARS).

SEAMLESS is a self-supervised monocular depth model for endoscopy. A decomposition network predicts albedo, shading and a soft specular mask; the mask suppresses highlights in the depth input, gates the photometric loss and strengthens depth smoothness inside highlights. The model is trained end to end on real colonoscopy video, without an external specular detector.

This repository contains the training and inference code only.

## Installation

Tested with Python 3.7, PyTorch 1.9.0 and torchvision 0.10.0 (CUDA 11.1).

```bash
conda create -n seamless python=3.7
conda activate seamless
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 -f https://download.pytorch.org/whl/torch_stable.html
pip install numpy pillow matplotlib tensorboardX
```

## Data

SEAMLESS is trained on the Hyper-Kvasir colonoscopy videos with Boston Bowel Preparation Scale 2-3, using the frames and split of [SHADeS](https://github.com/RemaDaher/SHADeS):

1. Prepare the Hyper-Kvasir BBPS 2-3 frames as described in the SHADeS repository: extract frames (at most 926 per video), undistort them with the C3VD intrinsics, centre-crop to a square and resize to 288x288. Frames are stored as `<data_path>/<video_id>/<frame:05d>.png`.
2. Copy the SHADeS Hyper-Kvasir split files (`splits/hk/train_files.txt`, `val_files.txt`) into `splits/hk/` of this repository.
3. Put the frames in `data/hyper-kvasir/frames`, or pass `--data_path <frame folder>`.

## Training

```bash
python train.py --config configs/seamless.json
```

The config holds the paper's settings: 288x288 input, 20 epochs, batch size 8, Adam with learning rate 5e-5 decayed by 0.1 after epoch 10, and the loss weights. Command-line arguments override the config, e.g. `--data_path`, `--log_dir`, `--model_name` or `--seed <n>`; `python train.py --help` lists all options. A checkpoint is written after every epoch to `models/seamless/models/weights_<epoch>`; the paper reports the final epoch, `weights_19`.

## Inference

```bash
python infer.py --weights models/seamless/models/weights_19 --input <image or folder> --output <output folder>
```

For each image this writes `<name>_depth.npy` (relative depth) and `<name>_depth.png` (colour-mapped, darker is farther). Images are resized to the training resolution and the depth is resized back. `inference.py` provides `load_model` and `infer_depth` for use from Python.

## Pretrained weights

The model reported in the paper (final epoch, trained on Hyper-Kvasir) is available [here](https://drive.google.com/drive/folders/1iksvg1v-kE_lvFBM3g6p_1eQtcXiqEla?usp=sharing). Download `seamless_weights_19.zip`, unzip it and run:

```bash
unzip seamless_weights_19.zip
python infer.py --weights seamless_weights_19 --input <image or folder> --output <output folder>
```

## Acknowledgements

This code builds on [Monodepth2](https://github.com/nianticlabs/monodepth2), [IID-SfMLearner](https://github.com/bobo909/IID-SfmLearner) and [SHADeS](https://github.com/RemaDaher/SHADeS).

## License

The code is derived from Monodepth2 and is released under the Monodepth2 licence, which allows non-commercial use only. See [LICENSE](LICENSE).
