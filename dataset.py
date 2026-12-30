"""Data loading for mask refinement.

A sample is an image, the initial mask of an upstream model and, for training,
a ground-truth mask. Files in the three folders are matched by file name
(without extension).

    initial mask   8-bit PNG: foreground probability (binary tasks)
                   .npy:      [L, H, W] class probabilities or non-negative class scores (multi-class)
                   8-bit PNG: label ids 0..L-1 (multi-class, hard masks)
    ground truth   8-bit PNG: 0 / 255 (binary tasks)
                   8-bit PNG: label ids 0..L-1, 255 = ignore (multi-class)
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def list_dir(folder):
    """{file name without extension: path} for one folder."""
    return {os.path.splitext(f)[0]: os.path.join(folder, f)
            for f in sorted(os.listdir(folder)) if not f.startswith(".")}


def load_ids(path, num_classes):
    """Label-id PNG as a uint8 array [H, W]. Labels are 0..L-1, and 255 marks ignored pixels."""
    ids = np.array(Image.open(path))
    assert ids.ndim == 2 and ((ids < num_classes) | (ids == 255)).all(), \
        f"{path}: labels must be 0..{num_classes - 1} or 255 (for Cityscapes, use the labelTrainIds maps)"
    return ids.astype(np.uint8)


def load_init(path, num_classes):
    """Initial label distribution as a float tensor [L, H, W]."""
    if path.endswith(".npy"):
        return torch.from_numpy(np.load(path).astype(np.float32))
    if num_classes == 2:
        fg = torch.from_numpy(np.array(Image.open(path).convert("L"))).float() / 255.0
        return torch.stack([1 - fg, fg])
    ids = torch.from_numpy(load_ids(path, num_classes)).long()
    return F.one_hot(ids.clamp(max=num_classes - 1), num_classes).permute(2, 0, 1).float() * (ids < num_classes)


def load_gt(path, num_classes):
    """Ground truth as a uint8 tensor [1, H, W] of label ids."""
    if num_classes == 2:
        return torch.from_numpy(np.array(Image.open(path).convert("L")) > 127).to(torch.uint8)[None]
    return torch.from_numpy(load_ids(path, num_classes))[None]


def to_simplex(p):
    """Class probabilities from a non-negative map [L, H, W], uniform where the map has no mass."""
    p = p.clamp_min(0)
    s = p.sum(0, keepdim=True)
    return torch.where(s > 1e-8, p / s.clamp_min(1e-8), torch.full_like(p, 1.0 / p.shape[0]))


def perturb(p):
    """Synthetic perturbation of a training mask [L, H, W]: blur, grow one class, or shift."""
    kind = int(torch.randint(3, (1,)))
    if kind == 0:
        p = TF.gaussian_blur(p, 2 * int(torch.randint(2, 8, (1,))) + 1)
    elif kind == 1:
        cls, k = int(torch.randint(p.shape[0], (1,))), 2 * int(torch.randint(1, 5, (1,))) + 1
        grown = F.max_pool2d(p[cls][None, None], k, 1, k // 2)[0, 0]
        p = p * ((1 - grown) / (1 - p[cls]).clamp_min(1e-8))        # the other classes give up the mass
        p[cls] = grown
    else:
        dy, dx = (int(v) for v in torch.randint(-8, 9, (2,)))
        p = torch.roll(p, (dy, dx), (1, 2))
    return p


class RefineDataset(Dataset):
    """
    Args:
        image_dir:    folder of RGB images.
        init_dirs:    one folder of initial masks, or a list of folders (one per upstream model).
        gt_dir:       folder of ground-truth masks (training only).
        num_classes:  L.
        size:         (H, W) network input size.
        train:        apply the training augmentation.
        crop_scale, crop_ratio: area and aspect range of the random resized crop.
        perturb_prob: probability of a synthetic perturbation of the initial mask.
    """

    def __init__(self, image_dir, init_dirs, gt_dir=None, num_classes=2, size=(352, 352), train=False,
                 crop_scale=(0.5, 1.0), crop_ratio=(3 / 4, 4 / 3), perturb_prob=0.3):
        images = list_dir(image_dir)
        gts = list_dir(gt_dir) if gt_dir else None
        self.samples = []
        for folder in ([init_dirs] if isinstance(init_dirs, str) else init_dirs):
            for name, init_path in list_dir(folder).items():
                if name in images and (gts is None or name in gts):
                    self.samples.append((name, images[name], init_path, gts[name] if gts else None))
        assert self.samples, "no matching (image, initial mask) files found"
        assert not train or gts is not None, "training needs gt_dir"
        self.num_classes, self.size, self.train = num_classes, list(size), train
        self.crop_scale, self.crop_ratio, self.perturb_prob = list(crop_scale), list(crop_ratio), perturb_prob
        self.jitter = T.ColorJitter(0.4, 0.4, 0.4)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        name, img_path, init_path, gt_path = self.samples[idx]
        img = TF.to_tensor(Image.open(img_path).convert("RGB"))
        H, W = img.shape[-2:]
        init = to_simplex(load_init(init_path, self.num_classes))
        if init.shape[-2:] != (H, W):
            init = TF.resize(init, [H, W], antialias=True)

        if self.train:
            gt = load_gt(gt_path, self.num_classes)
            if gt.shape[-2:] != (H, W):
                gt = TF.resize(gt, [H, W], T.InterpolationMode.NEAREST)
            i, j, h, w = T.RandomResizedCrop.get_params(img, self.crop_scale, self.crop_ratio)
            img = TF.resized_crop(img, i, j, h, w, self.size, antialias=True)
            init = TF.resized_crop(init, i, j, h, w, self.size, antialias=True)
            gt = TF.resized_crop(gt, i, j, h, w, self.size, T.InterpolationMode.NEAREST)
            if torch.rand(1) < 0.5:
                img, init, gt = TF.hflip(img), TF.hflip(init), TF.hflip(gt)
            img = self.jitter(img)
            if torch.rand(1) < self.perturb_prob:
                init = perturb(init)
        else:
            img = TF.resize(img, self.size, antialias=True)
            init = TF.resize(init, self.size, antialias=True)

        sample = {"image": TF.normalize(img, MEAN, STD), "init": to_simplex(init), "name": name,
                  "size": torch.tensor([H, W])}
        if self.train:
            sample["gt"] = gt[0].long()
        return sample
