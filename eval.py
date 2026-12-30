"""Evaluate refined masks.

Binary tasks report M, weighted F-measure, adaptive E-measure and S-measure
(PySODMetrics), together with IoU, boundary IoU and Dice averaged per image.
With --init_dir the initial masks are scored too and the Harm rate is reported:
the share of images whose IoU decreases after refinement.

    python eval.py --pred_dir results/cod_feder/COD10K --gt_dir data/TestDataset/COD10K/GT \
        --init_dir data/TestDataset/COD10K/Init/FEDER

Multi-class tasks (--num_classes L) report mIoU, the boundary F-score at a
3-pixel tolerance and the Harm rate, at the resolution of the ground truth.
Every ground-truth file needs a mask of the same name in --pred_dir and --init_dir.
"""
import argparse
import math

import numpy as np
import py_sod_metrics
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage

from dataset import list_dir, load_ids, to_simplex


def iou(a, b):
    union = (a | b).sum()
    return (a & b).sum() / union if union else 1.0


def boundary(mask, ratio=0.02):
    """Boundary band of a binary mask as in Boundary IoU (Cheng et al., 2021):
    the mask pixels within d of its contour, d = ratio * image diagonal."""
    d = max(1, round(ratio * math.hypot(*mask.shape)))
    return mask & ~ndimage.binary_erosion(mask, np.ones((3, 3), bool), iterations=d)


class BinaryScores:
    def __init__(self):
        self.mae, self.wfm = py_sod_metrics.MAE(), py_sod_metrics.WeightedFmeasure()
        self.em, self.sm = py_sod_metrics.Emeasure(), py_sod_metrics.Smeasure()
        self.iou, self.biou, self.dice = [], [], []

    def add(self, path, gt):
        pred = Image.open(path).convert("L")
        if pred.size != gt.shape[::-1]:
            pred = pred.resize(gt.shape[::-1], Image.BILINEAR)
        pred = np.array(pred)
        for metric in (self.mae, self.wfm, self.em, self.sm):
            metric.step(pred=pred, gt=gt)
        p, g = pred > 127, gt > 127                          # threshold 0.5
        self.iou.append(iou(p, g))
        self.biou.append(iou(boundary(p), boundary(g)))
        self.dice.append(2 * (p & g).sum() / (p.sum() + g.sum()) if p.any() or g.any() else 1.0)

    def row(self):
        return (f"M {self.mae.get_results()['mae']:.3f}  Fw {self.wfm.get_results()['wfm']:.3f}  "
                f"E {self.em.get_results()['em']['adp']:.3f}  S {self.sm.get_results()['sm']:.3f}  "
                f"IoU {100 * np.mean(self.iou):.1f}  BIoU {100 * np.mean(self.biou):.1f}  "
                f"Dice {100 * np.mean(self.dice):.1f}")


def eval_binary(names, preds, gts, inits):
    refined, initial = BinaryScores(), BinaryScores()
    for name in names:
        gt = np.array(Image.open(gts[name]).convert("L"))
        refined.add(preds[name], gt)
        if inits:
            initial.add(inits[name], gt)
    if inits:
        print("initial  " + initial.row())
    print("refined  " + refined.row())
    if inits:
        harm = 100 * np.mean(np.array(refined.iou) < np.array(initial.iou))
        print(f"delta IoU {100 * (np.mean(refined.iou) - np.mean(initial.iou)):+.1f}  "
              f"delta BIoU {100 * (np.mean(refined.biou) - np.mean(initial.biou)):+.1f}  "
              f"Harm {harm:.1f}%  ({len(refined.iou)} images)")


def class_iou(conf):
    """Per-class IoU from a confusion matrix; nan for classes that do not occur."""
    inter = np.diag(conf)
    union = conf.sum(0) + conf.sum(1) - inter
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan)


def load_labels(path, shape):
    """Label map at the ground-truth resolution, from a label-id PNG or from .npy class probabilities.

    Probabilities are resized bilinearly before the argmax, like the refined output in test.py.
    """
    if path.endswith(".npy"):
        prob = to_simplex(torch.from_numpy(np.load(path).astype(np.float32)))[None]
        if prob.shape[-2:] != shape:
            prob = F.interpolate(prob, size=shape, mode="bilinear", align_corners=False)
        return prob[0].argmax(0).numpy()
    lab = Image.open(path)
    if lab.size != shape[::-1]:
        lab = lab.resize(shape[::-1], Image.NEAREST)
    return np.array(lab)


def boundary_f(pred, gt, L, tol=3):
    """Boundary F-score of each class in one image [L], at a tolerance of tol pixels.

    Protocol of Gated-SCNN (Takikawa et al., 2019): for each class, the one-pixel boundaries of the
    predicted and the ground-truth mask are matched within tol pixels. A class absent from both maps scores 1.
    pred, gt: label maps [H, W] in which the ignored pixels carry the label L.
    """
    m = torch.from_numpy(np.stack([pred, gt]))[:, None] == torch.arange(L)[:, None, None]   # class masks [2, L, H, W]
    c, b = m[..., :-1, :-1], torch.zeros_like(m)
    b[..., :-1, :-1] = (c ^ m[..., :-1, 1:]) | (c ^ m[..., 1:, :-1]) | (c ^ m[..., 1:, 1:])   # E, S or SE differs
    b[..., -1, :-1] = m[..., -1, :-1] ^ m[..., -1, 1:]
    b[..., :-1, -1] = m[..., :-1, -1] ^ m[..., 1:, -1]
    r = torch.arange(-tol, tol + 1)
    disk = ((r[:, None] ** 2 + r ** 2) <= tol ** 2).float().expand(L, 1, -1, -1)
    near = F.conv2d(b.float(), disk, padding=tol, groups=L) > 0.5        # pixels within tol of a boundary
    n = b.sum((2, 3))                                                    # boundary pixels [2, L]
    precision = (b[0] & near[1]).sum((1, 2)) / n[0].clamp_min(1)
    recall = (b[1] & near[0]).sum((1, 2)) / n[1].clamp_min(1)
    f = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return torch.where((n == 0).all(0), 1.0, f).numpy()


def eval_multiclass(names, preds, gts, inits, L):
    sources = {"refined": preds, **({"initial": inits} if inits else {})}
    total = {k: np.zeros((L, L)) for k in sources}
    per_image, bf = {k: [] for k in sources}, {k: [] for k in sources}
    for name in names:
        gt = load_ids(gts[name], L)
        valid = gt < L                                       # 255 = ignore
        if not valid.any():
            continue                                         # nothing to score in this image
        for key, files in sources.items():
            lab = load_labels(files[name], gt.shape)
            assert lab[valid].max() < L, f"{files[name]} has labels outside 0..{L - 1}"
            conf = np.bincount(L * gt[valid].astype(int) + lab[valid], minlength=L * L).reshape(L, L)
            total[key] += conf
            per_image[key].append(np.nanmean(class_iou(conf)[conf.sum(1) > 0]))   # classes present in the GT
            bf[key].append(boundary_f(np.where(valid, lab, L), np.where(valid, gt, L), L))
    for key in reversed(sources):
        print(f"{key:8s} mIoU {100 * np.nanmean(class_iou(total[key])):.1f}  "
              f"boundary F {100 * np.mean(bf[key]):.1f}")
    if inits:
        harm = 100 * np.mean(np.array(per_image["refined"]) < np.array(per_image["initial"]))
        print(f"Harm {harm:.1f}%  ({len(per_image['refined'])} images)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True)
    parser.add_argument("--gt_dir", required=True)
    parser.add_argument("--init_dir", default=None)
    parser.add_argument("--num_classes", type=int, default=2)
    args = parser.parse_args()
    preds, gts = list_dir(args.pred_dir), list_dir(args.gt_dir)
    inits = list_dir(args.init_dir) if args.init_dir else None
    names = sorted(gts)
    for arg, files in (("pred_dir", preds), ("init_dir", inits)):
        missing = [n for n in names if files is not None and n not in files]
        assert not missing, f"--{arg} lacks {len(missing)} of {len(names)} masks, e.g. {missing[:3]}"
    if args.num_classes == 2:
        eval_binary(names, preds, gts, inits)
    else:
        eval_multiclass(names, preds, gts, inits, args.num_classes)
