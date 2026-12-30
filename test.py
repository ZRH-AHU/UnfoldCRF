"""Refine the initial masks of a dataset with a trained UnfoldCRF.

Example:
    python test.py --ckpt runs/cod_feder/final.pth --image_dir data/TestDataset/COD10K/Imgs \
        --init_dir data/TestDataset/COD10K/Init/FEDER --save_dir results/cod_feder/COD10K

Binary tasks save the refined foreground probability as an 8-bit PNG.
Multi-class tasks save the refined label map.
"""
import argparse
import os

import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import RefineDataset
from unfoldcrf import UnfoldCRF


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--image_dir", required=True)
    p.add_argument("--init_dir", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--size", type=int, nargs=2, default=None, help="input H W (default: the training size)")
    p.add_argument("--dino_repo", default="facebookresearch/dinov2", help="L only: torch.hub repo or local clone")
    p.add_argument("--dino_weights", default=None, help="L only: local DINOv2-B/14 weights")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


@torch.no_grad()
def main():
    args = get_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu")
    cfg = ckpt["args"]

    model = UnfoldCRF(cfg["num_classes"], cfg["variant"], stages=cfg["stages"],
                      dino_repo=args.dino_repo, dino_weights=args.dino_weights)
    model.load_trainable_state_dict(ckpt["model"])
    model.to(device).eval()

    data = RefineDataset(args.image_dir, args.init_dir, None, cfg["num_classes"], args.size or cfg["size"])
    loader = DataLoader(data, batch_size=1, num_workers=args.workers)
    os.makedirs(args.save_dir, exist_ok=True)
    for batch in loader:
        H, W = batch["size"][0].tolist()
        with torch.autocast(device_type=device.type, enabled=args.amp):
            prob = model(batch["image"].to(device), batch["init"].to(device), out_size=(H, W))[0]   # [L, H, W]
        if cfg["num_classes"] == 2:
            out = (prob[1] * 255).round().byte()
        else:
            out = prob.argmax(0).byte()
        Image.fromarray(out.cpu().numpy()).save(os.path.join(args.save_dir, batch["name"][0] + ".png"))
    print(f"saved {len(data)} refined masks to {args.save_dir}")


if __name__ == "__main__":
    main()
