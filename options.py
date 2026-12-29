from __future__ import absolute_import, division, print_function

import argparse
import json


class SeamlessOptions:
    def __init__(self):
        p = self.parser = argparse.ArgumentParser(description="SEAMLESS training options")

        p.add_argument("--config", type=str, default=None,
                       help="JSON file of option values; command-line arguments override it")

        # paths
        p.add_argument("--data_path", type=str, help="Hyper-Kvasir frame folder (<video>/<frame:05d>.png)")
        p.add_argument("--split_dir", type=str, default="splits/hk",
                       help="folder with train_files.txt and val_files.txt")
        p.add_argument("--log_dir", type=str, default="models", help="output folder")
        p.add_argument("--model_name", type=str, default="seamless", help="run name (subfolder of log_dir)")

        # input
        p.add_argument("--height", type=int, default=288, help="input image height")
        p.add_argument("--width", type=int, default=288, help="input image width")
        p.add_argument("--frame_ids", nargs="+", type=int, default=[0, -1, 1], help="frames to load")
        p.add_argument("--min_depth", type=float, default=0.1, help="minimum depth")
        p.add_argument("--max_depth", type=float, default=150.0, help="maximum depth")
        p.add_argument("--num_layers", type=int, default=18, choices=[18, 34, 50, 101, 152],
                       help="number of ResNet layers")

        # loss weights
        p.add_argument("--disparity_smoothness", type=float, default=0.01, help="depth smoothness weight")
        p.add_argument("--specular_smooth_beta", type=float, default=0.3,
                       help="depth smoothness boost by the specular mask (weight 1 + beta * M)")
        p.add_argument("--decomp_recon_weight", type=float, default=0.3, help="L1 decomposition loss weight")
        p.add_argument("--mask_bce_weight", type=float, default=0.4, help="mask BCE weight (pseudo-label)")
        p.add_argument("--mask_tv_weight", type=float, default=0.005, help="mask total-variation weight")
        p.add_argument("--mask_ratio_weight", type=float, default=0.02, help="mask coverage weight")
        p.add_argument("--mask_target_ratio", type=float, default=0.15, help="mask coverage target")
        p.add_argument("--light_smooth_weight", type=float, default=0.05, help="shading smoothness weight")
        p.add_argument("--kernel_img", type=int, default=7,
                       help="specular fill window for the image (training)")
        p.add_argument("--kernel_albedo", type=int, default=7,
                       help="specular fill window for the albedo (training)")

        # optimisation
        p.add_argument("--batch_size", type=int, default=8, help="batch size")
        p.add_argument("--learning_rate", type=float, default=5e-5, help="learning rate")
        p.add_argument("--num_epochs", type=int, default=20, help="number of epochs")
        p.add_argument("--scheduler_step_size", type=int, default=10, help="epochs before the 0.1 lr decay")
        p.add_argument("--seed", type=int, default=None, help="seed python, numpy and torch")

        # system and logging
        p.add_argument("--no_cuda", action="store_true", help="train on the CPU")
        p.add_argument("--num_workers", type=int, default=12, help="dataloader workers")
        p.add_argument("--log_frequency", type=int, default=200, help="batches between tensorboard logs")
        p.add_argument("--save_frequency", type=int, default=1, help="epochs between checkpoints")

    def parse(self):
        args, _ = self.parser.parse_known_args()
        if args.config is not None:
            with open(args.config) as f:
                config = json.load(f)
            known = {a.dest for a in self.parser._actions}
            unknown = sorted(set(config) - known)
            if unknown:
                raise ValueError("unknown options in {}: {}".format(args.config, unknown))
            self.parser.set_defaults(**config)
        return self.parser.parse_args()
