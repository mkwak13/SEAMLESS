from __future__ import absolute_import, division, print_function

import json
import os
import random
import time

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tensorboardX import SummaryWriter

import datasets
import networks
from layers import SSIM, BackprojectDepth, Project3D, disp_to_depth, get_smooth_loss, transformation_from_parameters
from specular import pseudo_label_mask, suppress_specular
from utils import readlines, sec_to_hm_str, visualize_depth

random.seed(42)


class Trainer:
    def __init__(self, options):
        self.opt = options
        self.log_path = os.path.join(self.opt.log_dir, self.opt.model_name)
        assert self.opt.height % 32 == 0 and self.opt.width % 32 == 0, "height and width must be multiples of 32"
        assert self.opt.frame_ids[0] == 0, "frame_ids must start with 0"
        self.device = torch.device("cpu" if self.opt.no_cuda else "cuda")

        # networks: depth (7-channel input), decomposition and pose, all from ImageNet ResNet weights
        self.models = {}
        self.models["encoder"] = networks.ResnetEncoder(self.opt.num_layers, True)
        # depth input = [filtered image, filtered albedo, mask]; new, randomly initialised first layer
        self.models["encoder"].encoder.conv1 = torch.nn.Conv2d(7, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.models["depth"] = networks.DepthDecoder(self.models["encoder"].num_ch_enc)
        self.models["decompose_encoder"] = networks.ResnetEncoder(self.opt.num_layers, True)
        self.models["decompose"] = networks.DecomposeDecoder(self.models["decompose_encoder"].num_ch_enc)
        self.models["pose_encoder"] = networks.ResnetEncoder(self.opt.num_layers, True, num_input_images=2)
        self.models["pose"] = networks.PoseDecoder(
            self.models["pose_encoder"].num_ch_enc, num_input_features=1, num_frames_to_predict_for=2)
        parameters = []
        for m in self.models.values():
            m.to(self.device)
            parameters += list(m.parameters())

        self.model_optimizer = optim.Adam(parameters, self.opt.learning_rate)
        self.model_lr_scheduler = optim.lr_scheduler.MultiStepLR(
            self.model_optimizer, [self.opt.scheduler_step_size], 0.1)

        # data
        split_file = os.path.join(self.opt.split_dir, "{}_files.txt")
        for s in ("train", "val"):
            assert os.path.isfile(split_file.format(s)), \
                "{} not found: copy the Hyper-Kvasir split files of SHADeS into {}".format(split_file.format(s), self.opt.split_dir)
        train_filenames = readlines(split_file.format("train"))
        val_filenames = readlines(split_file.format("val"))
        data_path = os.path.abspath(self.opt.data_path)

        train_dataset = datasets.HKDataset(
            data_path, train_filenames, self.opt.height, self.opt.width, self.opt.frame_ids, 4, is_train=True)
        self.train_loader = DataLoader(
            train_dataset, self.opt.batch_size, True,
            num_workers=self.opt.num_workers, pin_memory=True, drop_last=True)
        val_dataset = datasets.HKDataset(
            data_path, val_filenames, self.opt.height, self.opt.width, self.opt.frame_ids, 4, is_train=False)
        self.val_loader = DataLoader(
            val_dataset, self.opt.batch_size, False, num_workers=1, pin_memory=True, drop_last=True)
        self.val_iter = iter(self.val_loader)
        self.num_total_steps = len(train_filenames) // self.opt.batch_size * self.opt.num_epochs

        self.writers = {mode: SummaryWriter(os.path.join(self.log_path, mode)) for mode in ["train", "val"]}

        self.ssim = SSIM().to(self.device)
        self.backproject_depth = BackprojectDepth(self.opt.batch_size, self.opt.height, self.opt.width).to(self.device)
        self.project_3d = Project3D(self.opt.batch_size, self.opt.height, self.opt.width).to(self.device)

        print("Training model named:\n  ", self.opt.model_name)
        print("Models and tensorboard events files are saved to:\n  ", self.opt.log_dir)
        print("Training is using:\n  ", self.device)
        print("There are {:d} training items and {:d} validation items\n".format(
            len(train_dataset), len(val_dataset)))
        self.save_opts()

    def set_train(self):
        for m in self.models.values():
            m.train()

    def set_eval(self):
        for m in self.models.values():
            m.eval()

    def train(self):
        self.epoch = 0
        self.step = 0
        self.start_time = time.time()
        for self.epoch in range(self.opt.num_epochs):
            self.run_epoch()
            if (self.epoch + 1) % self.opt.save_frequency == 0:
                self.save_model()

    def run_epoch(self):
        print("Training")
        print(self.model_optimizer.param_groups[0]['lr'])
        for batch_idx, inputs in enumerate(self.train_loader):
            before_op_time = time.time()
            self.set_train()
            outputs, losses = self.process_batch(inputs)
            self.model_optimizer.zero_grad()
            losses["loss"].backward()
            self.model_optimizer.step()
            duration = time.time() - before_op_time

            if batch_idx % self.opt.log_frequency == 0:
                self.log_time(batch_idx, duration, losses["loss"].cpu().data)
                self.log("train", inputs, outputs, losses)
                self.val()
            self.step += 1
        self.model_lr_scheduler.step()

    def process_batch(self, inputs):
        for key, ipt in inputs.items():
            inputs[key] = ipt.to(self.device)

        outputs = {}
        self.decompose(inputs, outputs)

        # depth from [filtered image, filtered albedo, mask] of the target frame
        mask = outputs[("mask", 0, 0)]
        filtered, albedo_filtered = suppress_specular(
            inputs[("color_aug", 0, 0)], outputs[("reflectance", 0, 0)], mask,
            self.opt.kernel_img, self.opt.kernel_albedo)
        outputs[("filtered", 0, 0)] = filtered
        features = self.models["encoder"](torch.cat([filtered, albedo_filtered, mask], dim=1))
        outputs.update(self.models["depth"](features))

        outputs.update(self.predict_poses(inputs))
        self.warp(inputs, outputs)
        losses = self.compute_losses(inputs, outputs)
        return outputs, losses

    def predict_poses(self, inputs):
        outputs = {}
        for f_i in self.opt.frame_ids[1:]:
            pair = [inputs["color_aug", f_i, 0], inputs["color_aug", 0, 0]] if f_i < 0 else \
                   [inputs["color_aug", 0, 0], inputs["color_aug", f_i, 0]]
            axisangle, translation = self.models["pose"]([self.models["pose_encoder"](torch.cat(pair, 1))])
            outputs[("cam_T_cam", 0, f_i)] = transformation_from_parameters(
                axisangle[:, 0], translation[:, 0], invert=(f_i < 0))
        return outputs

    def decompose(self, inputs, outputs):
        """Albedo, shading and specular mask of every frame; the albedo is
        replaced under the mask by its local (7x7) unmasked mean."""
        for f_i in self.opt.frame_ids:
            reflectance, light, mask = self.models["decompose"](
                self.models["decompose_encoder"](inputs[("color_aug", f_i, 0)]))
            diffuse = reflectance * (1 - mask)
            diffuse = diffuse + mask * F.avg_pool2d(diffuse, 7, stride=1, padding=3)
            outputs[("reflectance", 0, f_i)] = diffuse
            outputs[("light", 0, f_i)] = light
            outputs[("mask", 0, f_i)] = mask

    def warp(self, inputs, outputs):
        """Warp albedo, shading and mask of the source frames into the target view."""
        disp = F.interpolate(outputs[("disp", 0)], [self.opt.height, self.opt.width],
                             mode="bilinear", align_corners=True)
        _, depth = disp_to_depth(disp, self.opt.min_depth, self.opt.max_depth)
        for f_i in self.opt.frame_ids[1:]:
            cam_points = self.backproject_depth(depth, inputs[("inv_K", 0)])
            pix_coords = self.project_3d(cam_points, inputs[("K", 0)], outputs[("cam_T_cam", 0, f_i)])
            outputs[("warp", 0, f_i)] = pix_coords

            def sample(x, padding_mode="border"):
                return F.grid_sample(x, pix_coords, padding_mode=padding_mode, align_corners=True)

            outputs[("mask_warp", 0, f_i)] = sample(outputs[("mask", 0, f_i)])
            in_view = sample(torch.ones_like(inputs[("color_aug", f_i, 0)]), padding_mode="zeros")
            outputs[("valid_mask", 0, f_i)] = (in_view.abs().mean(dim=1, keepdim=True) > 0.0).float()
            outputs[("reprojection_color_warp", 0, f_i)] = \
                sample(outputs[("reflectance", 0, f_i)]) * sample(outputs[("light", 0, f_i)])

    def compute_reprojection_loss(self, pred, target):
        l1_loss = torch.abs(target - pred).mean(1, True)
        ssim_loss = self.ssim(pred, target).mean(1, True)
        return 0.85 * ssim_loss + 0.15 * l1_loss

    def compute_losses(self, inputs, outputs):
        target = inputs[("color", 0, 0)]
        M0 = outputs[("mask", 0, 0)]

        # decomposition: I = A * L for every frame
        loss_decomp = 0
        for f_i in self.opt.frame_ids:
            loss_decomp += torch.abs(inputs[("color_aug", f_i, 0)] -
                                     outputs[("reflectance", 0, f_i)] * outputs[("light", 0, f_i)]).mean()

        # photometric loss of the warped A*L, gated by auto-mask, valid warp and (1-M_t)(1-M_s->t)
        loss_reprojection = 0
        for f_i in self.opt.frame_ids[1:]:
            photo = self.compute_reprojection_loss(target, outputs[("reprojection_color_warp", 0, f_i)])
            identity = self.compute_reprojection_loss(inputs[("color", f_i, 0)], target)
            identity += torch.randn_like(identity) * 1e-5
            automask = outputs[("valid_mask", 0, f_i)] * (photo < identity).float()
            outputs[("automask", 0, f_i)] = automask
            valid = automask * ((1 - M0) * (1 - outputs[("mask_warp", 0, f_i)]))
            loss_reprojection += (photo * valid).sum() / (valid.sum() + 1e-7)

        # mask supervision by the specular pseudo-label
        pseudo = pseudo_label_mask(target).detach()
        outputs["pseudo_label"] = pseudo
        loss_bce = F.binary_cross_entropy(M0, pseudo)

        # edge-aware depth smoothness; get_smooth_loss returns a scalar, so the
        # mask boost scales it by the mean of (1 + beta * M)
        disp = outputs[("disp", 0)]
        smooth_weight = 1.0 + self.opt.specular_smooth_beta * M0.detach()
        loss_disp_smooth = (get_smooth_loss(disp, inputs[("color_aug", 0, 0)]) * smooth_weight).mean()

        loss_light_smooth = get_smooth_loss(outputs[("light", 0, 0)], inputs[("color_aug", 0, 0)])
        loss_mask_tv = (torch.abs(M0[:, :, :, :-1] - M0[:, :, :, 1:]).mean() +
                        torch.abs(M0[:, :, :-1, :] - M0[:, :, 1:, :]).mean())
        loss_mask_ratio = torch.abs(M0.mean() - self.opt.mask_target_ratio)

        n_src = len(self.opt.frame_ids) - 1
        total_loss = loss_reprojection / n_src + self.opt.disparity_smoothness * loss_disp_smooth
        total_loss += self.opt.decomp_recon_weight * (loss_decomp / len(self.opt.frame_ids))
        total_loss += self.opt.mask_bce_weight * loss_bce
        total_loss += self.opt.light_smooth_weight * loss_light_smooth
        total_loss += self.opt.mask_tv_weight * loss_mask_tv
        total_loss += self.opt.mask_ratio_weight * loss_mask_ratio

        return {"loss": total_loss,
                "reprojection": loss_reprojection / n_src,
                "disp_smooth": loss_disp_smooth,
                "decomp": loss_decomp / len(self.opt.frame_ids),
                "mask_bce": loss_bce,
                "light_smooth": loss_light_smooth,
                "mask_tv": loss_mask_tv,
                "mask_ratio": loss_mask_ratio}

    def val(self):
        """Validate the model on a single minibatch"""
        if len(self.val_loader) == 0:
            return
        self.set_eval()
        try:
            inputs = next(self.val_iter)
        except StopIteration:
            self.val_iter = iter(self.val_loader)
            inputs = next(self.val_iter)
        with torch.no_grad():
            outputs, losses = self.process_batch(inputs)
            self.log("val", inputs, outputs, losses)
        self.set_train()

    def log_time(self, batch_idx, duration, loss):
        samples_per_sec = self.opt.batch_size / duration
        time_sofar = time.time() - self.start_time
        time_left = (self.num_total_steps / self.step - 1.0) * time_sofar if self.step > 0 else 0
        print("epoch {:>3} | batch {:>6} | examples/s: {:5.1f} | loss: {:.5f} | time elapsed: {} | time left: {}".format(
            self.epoch, batch_idx, samples_per_sec, loss, sec_to_hm_str(time_sofar), sec_to_hm_str(time_left)))

    def log(self, mode, inputs, outputs, losses):
        writer = self.writers[mode]
        for name, value in losses.items():
            writer.add_scalar(name, value, self.step)
        for j in range(min(4, self.opt.batch_size)):
            writer.add_image("input/{}".format(j), inputs[("color", 0, 0)][j].data, self.step)
            writer.add_image("disp/{}".format(j), visualize_depth(outputs[("disp", 0)][j]), self.step)
            writer.add_image("filtered/{}".format(j), outputs[("filtered", 0, 0)][j].data, self.step)
            writer.add_image("albedo/{}".format(j), outputs[("reflectance", 0, 0)][j].data, self.step)
            writer.add_image("shading/{}".format(j), outputs[("light", 0, 0)][j].data, self.step)
            writer.add_image("mask/{}".format(j), outputs[("mask", 0, 0)][j].data, self.step)
            writer.add_image("pseudo_label/{}".format(j), outputs["pseudo_label"][j].data, self.step)

    def save_opts(self):
        models_dir = os.path.join(self.log_path, "models")
        os.makedirs(models_dir, exist_ok=True)
        with open(os.path.join(models_dir, "opt.json"), "w") as f:
            json.dump(self.opt.__dict__.copy(), f, indent=2)

    def save_model(self):
        save_folder = os.path.join(self.log_path, "models", "weights_{}".format(self.epoch))
        os.makedirs(save_folder, exist_ok=True)
        for model_name, model in self.models.items():
            to_save = model.state_dict()
            if model_name == "encoder":
                # input size, needed at inference
                to_save["height"] = self.opt.height
                to_save["width"] = self.opt.width
            torch.save(to_save, os.path.join(save_folder, "{}.pth".format(model_name)))
        torch.save(self.model_optimizer.state_dict(), os.path.join(save_folder, "adam.pth"))
