"""Specular pseudo-label and specular suppression, shared by training and inference."""
import torch
import torch.nn.functional as F

BORDER_FRAC = 0.05       # frame margin excluded from the pseudo-label
FOV_BLACK = 0.03         # brightness below which a pixel is outside the endoscope's field of view
FOV_MARGIN = 6           # pixels the field-of-view boundary is eroded by
CORE_FRACTION = 0.03     # pseudo-label = top 3% of local contrast
BRIGHTNESS_FLOOR = 0.0   # minimum 7x7 local maximum brightness of a pseudo-label pixel
FILL_ITERS = 40          # propagation passes of the specular fill


def pseudo_label_mask(img):
    """Specular pseudo-label (the target of the mask BCE loss).

    img: (B,3,H,W) in [0,1]. Returns a (B,1,H,W) {0,1} mask: the top
    CORE_FRACTION of local contrast (brightness minus its 9x9 mean) inside the
    field of view, with fully enclosed holes filled.
    """
    brightness = img.mean(1, keepdim=True)
    blur = F.avg_pool2d(brightness, 9, stride=1, padding=4)
    high_freq = torch.clamp(brightness - blur, min=0.0)

    bh = max(1, int(high_freq.shape[2] * BORDER_FRAC))
    bw = max(1, int(high_freq.shape[3] * BORDER_FRAC))
    border_mask = torch.ones_like(high_freq)
    border_mask[:, :, :bh, :] = 0
    border_mask[:, :, -bh:, :] = 0
    border_mask[:, :, :, :bw] = 0
    border_mask[:, :, :, -bw:] = 0

    valid_fov = (brightness > FOV_BLACK).float()
    fov_mask = -F.max_pool2d(-valid_fov, kernel_size=2 * FOV_MARGIN + 1, stride=1, padding=FOV_MARGIN)
    border_mask = border_mask * fov_mask
    high_freq = high_freq * border_mask

    threshold = torch.quantile(high_freq.flatten(1), 1.0 - CORE_FRACTION, dim=1, keepdim=True).view(-1, 1, 1, 1)
    mask = (high_freq > threshold).float()
    local_max_brightness = F.max_pool2d(brightness, kernel_size=7, stride=1, padding=3)
    mask = mask * (local_max_brightness > BRIGHTNESS_FLOOR).float()
    mask = torch.clamp(mask, max=1.0) * border_mask

    # fill holes that are fully enclosed by the mask
    unmasked = 1 - mask
    reached = torch.zeros_like(mask)
    reached[:, :, 0, :] = 1
    reached[:, :, -1, :] = 1
    reached[:, :, :, 0] = 1
    reached[:, :, :, -1] = 1
    reached = reached * unmasked
    for _ in range(max(mask.shape[2], mask.shape[3])):
        expanded = F.max_pool2d(reached, kernel_size=3, stride=1, padding=1) * unmasked
        newly_reached = expanded * (1 - reached)
        if newly_reached.sum() == 0:
            break
        reached = reached + newly_reached
    enclosed_holes = unmasked * (1 - reached)
    return torch.clamp(mask + enclosed_holes, max=1.0) * border_mask


def diffusion_fill(source, known, iters, kernel=5):
    """Fill pixels where `known` is 0 by repeatedly averaging already-known
    neighbours; newly filled pixels count as known in the next pass."""
    pad = kernel // 2
    k2 = kernel ** 2
    value = source * known
    weight = known
    for _ in range(iters):
        sum_v = F.avg_pool2d(value, kernel, stride=1, padding=pad) * k2
        sum_w = F.avg_pool2d(weight, kernel, stride=1, padding=pad) * k2
        avg = sum_v / (sum_w + 1e-6)
        newly_known = (sum_w > 0.5).float() * (1 - weight)
        value = torch.where(weight > 0.5, value, torch.where(newly_known > 0.5, avg, value))
        weight = torch.clamp(weight + newly_known, max=1.0)
    return value


def suppress_specular(img, albedo, mask, kernel_img, kernel_albedo):
    """Replace masked pixels of the image and of the albedo with a fill from
    their unmasked neighbours inside the field of view.

    The image fill is the neighbouring albedo rescaled to the neighbouring
    image luminance (kernel_img window); the albedo fill is the plain
    neighbouring albedo (kernel_albedo window). Masked pixels with no valid
    neighbour in the window are filled by propagation from the filled boundary.
    Returns (filtered_img, filtered_albedo).
    """
    valid_fov = (img.mean(1, keepdim=True) > FOV_BLACK).float()
    valid_px = (1 - mask) * valid_fov

    # image
    k, pad = kernel_img, kernel_img // 2
    sum_img = F.avg_pool2d(img * valid_px, k, stride=1, padding=pad) * (k ** 2)
    count_img = F.avg_pool2d(valid_px, k, stride=1, padding=pad) * (k ** 2)
    sum_alb = F.avg_pool2d(albedo * valid_px, k, stride=1, padding=pad) * (k ** 2)
    neigh_alb = sum_alb / (count_img + 1e-6)
    neigh_img = sum_img / (count_img + 1e-6)
    luma = torch.tensor([0.299, 0.587, 0.114], device=img.device).view(1, 3, 1, 1)
    ratio = (neigh_img * luma).sum(dim=1, keepdim=True) / ((neigh_alb * luma).sum(dim=1, keepdim=True) + 1e-6)
    ratio = torch.clamp(ratio, 0.0, 2.0)
    valid_img = count_img > 0.5
    fill_img = torch.clamp(torch.where(valid_img, neigh_alb * ratio, neigh_img), 0.0, 1.0)

    filtered_partial = img * (1 - mask) + fill_img * mask
    known_img = torch.clamp(valid_px + valid_img.float() * mask, max=1.0)
    filtered = torch.where(mask > 0.5, diffusion_fill(filtered_partial, known_img, FILL_ITERS), filtered_partial)

    # albedo
    k, pad = kernel_albedo, kernel_albedo // 2
    sum_alb = F.avg_pool2d(albedo * valid_px, k, stride=1, padding=pad) * (k ** 2)
    count_alb = F.avg_pool2d(valid_px, k, stride=1, padding=pad) * (k ** 2)
    valid_alb = count_alb > 0.5
    fill_alb = torch.clamp(torch.where(valid_alb, sum_alb / (count_alb + 1e-6), albedo), 0.0, 1.0)

    albedo_partial = albedo * (1 - mask) + fill_alb * mask
    known_alb = torch.clamp(valid_px + valid_alb.float() * mask, max=1.0)
    albedo_filtered = torch.where(mask > 0.5, diffusion_fill(albedo_partial, known_alb, FILL_ITERS), albedo_partial)
    return filtered, albedo_filtered
