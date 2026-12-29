"""Fixed (non-learned) specular masks used by the ablations.

- shades_detector_mask: torch port of SpecularDetectionMeslouhi2011.m + the
  imdilate(strel('diamond', 1)) step of Endo-STTN's createSpecularMasks288.m,
  i.e. the detector that produced SHADeS's specular annotations.
- pseudo_label_mask: the SEAMLESS 3% local-contrast pseudo-label, factored out
  of Trainer.compute_losses (identical computation).
- nonspec_shift: the fixed_nonspec control -- the pseudo-label mask moved to a
  deterministic random position inside the FOV, away from the real highlights.
"""
import numpy as np
import torch
import torch.nn.functional as F


def _srgb_to_linear(c):
    return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def shades_detector_mask(img, dilate=True):
    """img: (B,3,H,W) RGB in [0,1]. Returns (B,1,H,W) float {0,1}.

    MATLAB reference:
        s = min(rgb)/max(rgb); enhanced = s .* img
        xyz = rgb2xyz(enhanced)           % sRGB, D65
        mask = Y >= Y ./ (X+Y+Z)
        mask = imdilate(mask, strel('diamond', 1))
    """
    mn = img.min(1, keepdim=True)[0]
    mx = img.max(1, keepdim=True)[0]
    s = mn / mx  # 0/0 -> nan, as in MATLAB
    enh = s * img
    lin = _srgb_to_linear(enh.clamp(min=0))
    r, g, b = lin[:, 0:1], lin[:, 1:2], lin[:, 2:3]
    X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    y = Y / (X + Y + Z)
    mask = (Y >= y)  # comparisons with nan are False, as in MATLAB
    mask = mask.float()
    if dilate:
        # strel('diamond', 1) == 3x3 cross
        k = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=img.device).view(1, 1, 3, 3)
        mask = (F.conv2d(mask, k, padding=1) > 0).float()
    return mask


def pseudo_label_mask(raw, opt):
    """SEAMLESS pseudo-label (the BCE target). raw: (B,3,H,W) in [0,1].

    Returns (grown_mask, high_freq). Same code path as the original inline
    version in Trainer.compute_losses.
    """
    brightness = raw.mean(1, keepdim=True)
    blur = F.avg_pool2d(brightness, 9, stride=1, padding=4)
    high_freq = torch.clamp(brightness - blur, min=0.0)

    border_frac = opt.specular_border_frac
    if border_frac > 0:
        bh = max(1, int(high_freq.shape[2] * border_frac))
        bw = max(1, int(high_freq.shape[3] * border_frac))
        border_mask = torch.ones_like(high_freq)
        border_mask[:, :, :bh, :] = 0
        border_mask[:, :, -bh:, :] = 0
        border_mask[:, :, :, :bw] = 0
        border_mask[:, :, :, -bw:] = 0
    else:
        border_mask = torch.ones_like(high_freq)

    valid_fov = (brightness > opt.specular_fov_black_threshold).float()
    pad = opt.specular_fov_margin
    fov_mask = -F.max_pool2d(-valid_fov, kernel_size=2 * pad + 1, stride=1, padding=pad)
    border_mask = border_mask * fov_mask
    high_freq = high_freq * border_mask

    core_q = 1.0 - getattr(opt, "specular_core_fraction", 0.03)
    core_threshold = torch.quantile(high_freq.flatten(1), core_q, dim=1, keepdim=True).view(-1, 1, 1, 1)
    core_mask = (high_freq > core_threshold).float()
    local_max_brightness = F.max_pool2d(brightness, kernel_size=7, stride=1, padding=3)
    core_mask = core_mask * (local_max_brightness > opt.specular_core_brightness_floor).float()

    white_component = raw.min(dim=1, keepdim=True).values
    white_mask = (white_component > opt.specular_white_threshold).float() * border_mask
    core_mask = torch.clamp(core_mask + white_mask, max=1.0)

    if opt.specular_core_closing_kernel > 1:
        k = opt.specular_core_closing_kernel
        p = k // 2
        dilated = F.max_pool2d(core_mask, kernel_size=k, stride=1, padding=p)
        core_mask = -F.max_pool2d(-dilated, kernel_size=k, stride=1, padding=p)
        core_mask = core_mask * border_mask

    ref_value = brightness * core_mask
    ref_known = core_mask.clone()
    hop_distance = torch.zeros_like(core_mask)
    for hop_idx in range(opt.specular_grow_iters):
        cand_value = F.max_pool2d(ref_value, kernel_size=3, stride=1, padding=1)
        cand_reach = F.max_pool2d(ref_known, kernel_size=3, stride=1, padding=1)
        candidate = cand_reach * (1 - ref_known)
        close_enough_here = (torch.abs(brightness - cand_value) < opt.specular_grow_tolerance).float()
        newly_known = candidate * close_enough_here
        if newly_known.sum() == 0:
            break
        ref_value = ref_value + cand_value * newly_known
        ref_known = ref_known + newly_known
        hop_distance = hop_distance + newly_known * (hop_idx + 1)

    grown_mask = torch.clamp(ref_known, max=1.0) * border_mask

    unmasked = 1 - grown_mask
    reached = torch.zeros_like(grown_mask)
    reached[:, :, 0, :] = 1
    reached[:, :, -1, :] = 1
    reached[:, :, :, 0] = 1
    reached[:, :, :, -1] = 1
    reached = reached * unmasked
    for _ in range(max(grown_mask.shape[2], grown_mask.shape[3])):
        expanded = F.max_pool2d(reached, kernel_size=3, stride=1, padding=1) * unmasked
        newly_reached = expanded * (1 - reached)
        if newly_reached.sum() == 0:
            break
        reached = reached + newly_reached
    enclosed_holes = unmasked * (1 - reached)
    grown_mask = torch.clamp(grown_mask + enclosed_holes, max=1.0) * border_mask

    if opt.specular_grow_max_coverage < 1.0:
        far_hop = opt.specular_grow_iters + 1
        hop_distance_filled = hop_distance + enclosed_holes * far_hop
        priority_continuous = -hop_distance_filled.float() + 0.1 * high_freq
        sentinel = torch.full_like(hop_distance_filled, -1e9)
        priority = torch.where(grown_mask > 0.5, priority_continuous, sentinel)
        cap_threshold = torch.quantile(
            priority.flatten(1), 1.0 - opt.specular_grow_max_coverage, dim=1, keepdim=True).view(-1, 1, 1, 1)
        grown_mask = ((priority >= cap_threshold) & (grown_mask > 0.5)).float() * border_mask

    return grown_mask, high_freq


def _frame_seed(img):
    """Deterministic per-frame seed from the (un-augmented) image content."""
    q = (img * 255).round().to(torch.int64)
    h, w = q.shape[-2:]
    wts = torch.arange(1, h * w + 1, device=img.device, dtype=torch.int64).view(h, w)
    return [int((q[b].sum(0) * wts).sum().item() % 2147483647) for b in range(q.shape[0])]


def nonspec_shift(mask, raw, opt, block=16, avoid_dilate=2):
    """fixed_nonspec control: same mask content, moved off the highlights.

    The frame is cut into `block` x `block` tiles. Every tile that contains
    mask pixels is moved, with its exact pixel pattern, to a different tile
    chosen by a generator seeded by the frame's own pixels, such that none of
    the moved pixels lands outside the eroded FOV or on the original
    highlights (mask dilated by `avoid_dilate` px) and no two tiles share a
    destination. Coverage is therefore identical to the input mask whenever a
    placement exists (pixels are dropped only in the rare fallback, counted in
    nonspec_shift.stats). Deterministic per frame: the same frame gets the
    same mask as centre or neighbour, in training and at inference.
    A rigid shift of the whole mask is impossible here: the 3%% pseudo-label is
    scattered over the frame, so no single offset avoids all highlights.
    """
    brightness = raw.mean(1, keepdim=True)
    valid_fov = (brightness > opt.specular_fov_black_threshold).float()
    pad = opt.specular_fov_margin
    fov = -F.max_pool2d(-valid_fov, kernel_size=2 * pad + 1, stride=1, padding=pad)
    avoid = F.max_pool2d(mask, kernel_size=2 * avoid_dilate + 1, stride=1, padding=avoid_dilate)
    bad = torch.clamp(avoid + (1 - fov), max=1.0)
    seeds = _frame_seed(raw)
    B, _, H, W = mask.shape
    gh, gw = H // block, W // block
    out = torch.zeros_like(mask)

    def tiles(x):  # (H,W) -> (gh*gw, block, block)
        return x[: gh * block, : gw * block].reshape(gh, block, gw, block).permute(0, 2, 1, 3).reshape(gh * gw, block, block)

    for b in range(B):
        m_t = tiles(mask[b, 0])
        bad_t = tiles(bad[b, 0])
        src = torch.nonzero(m_t.flatten(1).sum(1) > 0).flatten().tolist()
        if not src:
            continue
        g = torch.Generator(device="cpu").manual_seed(seeds[b])
        order = torch.randperm(len(src), generator=g).tolist()
        rank = torch.rand(gh * gw, generator=g).numpy()  # random tie-break between free tiles
        # violations of every source tile at every destination tile, in one op
        viol = torch.einsum("spq,dpq->sd", m_t[src], bad_t).cpu().numpy()
        used = np.zeros(gh * gw, dtype=bool)
        dest = [None] * len(src)
        for i in order:
            cost = viol[i] + used * 1e6
            cost[src[i]] += 1e6  # must move
            ok = cost < 0.5
            if ok.any():
                d = int(np.argmax(np.where(ok, rank, -1.0)))
                nonspec_shift.stats["placed"] += 1
            else:
                d = int(np.argmin(cost + rank * 1e-3))
                nonspec_shift.stats["fallback"] += 1
            used[d] = True
            dest[i] = d
        o_t = torch.zeros_like(m_t)
        o_t[dest] = m_t[src] * (1 - bad_t[dest])
        o = o_t.reshape(gh, gw, block, block).permute(0, 2, 1, 3).reshape(gh * block, gw * block)
        out[b, 0, : gh * block, : gw * block] = o
    return out


nonspec_shift.stats = {"placed": 0, "fallback": 0}


# ---------------------------------------------------------------------------
# inference helpers used by shades_inference.py
# ---------------------------------------------------------------------------
class _Opt(object):
    pass


DEFAULT_TRAIN_OPT = dict(
    mask_source="learned", depth_input="full", specular_fill_iters=40,
    specular_border_frac=0.05, specular_fov_black_threshold=0.03, specular_fov_margin=6,
    specular_core_brightness_floor=0.0, specular_white_threshold=1.01,
    specular_core_closing_kernel=1, specular_grow_iters=0, specular_grow_tolerance=0.01,
    specular_grow_max_coverage=1.0, specular_core_fraction=0.03, trainer="seamless")


def load_train_opt(load_weights_folder):
    """Training options of a checkpoint (weights_N/../opt.json) with the
    ablation switches filled in. Old checkpoints without them map to the
    submitted behaviour (learned mask, 7-channel input, 40 fill iterations)."""
    import json, os
    d = dict(DEFAULT_TRAIN_OPT)
    p = os.path.join(os.path.dirname(os.path.normpath(load_weights_folder)), "opt.json")
    if os.path.isfile(p):
        with open(p) as f:
            saved = json.load(f)
        for k in DEFAULT_TRAIN_OPT:
            if k in saved and k not in ("specular_core_closing_kernel", "specular_grow_max_coverage"):
                d[k] = saved[k]
        # These two only affect the pseudo-label, which inference uses only for
        # mask_source pseudo/nonspec, and those runs save their real values:
        if saved.get("mask_source", "learned") != "learned":
            for k in ("specular_core_closing_kernel", "specular_grow_max_coverage"):
                if k in saved:
                    d[k] = saved[k]
        if saved.get("no_decompose_depth_input", False):
            d["depth_input"] = "raw"
    o = _Opt()
    o.__dict__.update(d)
    return o


def inference_mask(img, learned_mask, topt):
    src = topt.mask_source
    if src == "learned":
        return learned_mask
    if src == "none":
        return torch.zeros_like(learned_mask)
    if src == "shades":
        return shades_detector_mask(img)
    pseudo, _ = pseudo_label_mask(img, topt)
    if src == "pseudo":
        return pseudo
    if src == "nonspec":
        return nonspec_shift(pseudo, img, topt)
    raise ValueError(src)


def seamless_depth_input(img, reflectance, mask, topt, filter_fn, kernel_filtered, kernel_reflectance):
    """Build the depth-encoder input exactly as the variant was trained."""
    if topt.depth_input == "raw":
        return img, img, reflectance
    if topt.depth_input == "raw_albedo":
        return torch.cat([img, reflectance], dim=1), img, reflectance
    filtered, refl_f = filter_fn(img, reflectance, mask, kernel_filtered=kernel_filtered,
                                 kernel_reflectance=kernel_reflectance, fill_iters=topt.specular_fill_iters)
    if topt.depth_input == "filtered":
        return filtered, filtered, refl_f
    return torch.cat([filtered, refl_f, mask], dim=1), filtered, refl_f


DEPTH_IN_CH = {"full": 7, "raw": 3, "raw_albedo": 6, "filtered": 3}
