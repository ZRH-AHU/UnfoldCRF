"""Train UnfoldCRF.

Example (UnfoldCRF-S, concealed object refinement with FEDER masks):
    python train.py --image_dir data/TrainDataset/Imgs --gt_dir data/TrainDataset/GT \
        --init_dir data/TrainDataset/Init/FEDER --save_dir runs/cod_feder
"""
import argparse
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import RefineDataset
from unfoldcrf import UnfoldCRF, refinement_loss


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image_dir", required=True)
    p.add_argument("--init_dir", required=True, nargs="+", help="initial masks, one folder per upstream model")
    p.add_argument("--gt_dir", required=True)
    p.add_argument("--save_dir", required=True)
    p.add_argument("--variant", default="S", choices=["S", "L"])
    p.add_argument("--num_classes", type=int, default=2)
    p.add_argument("--stages", type=int, default=5, help="T")
    p.add_argument("--size", type=int, nargs=2, default=None, help="input H W (default 352 for S, 448 for L)")
    p.add_argument("--batch_size", type=int, default=None, help="default 16 for S, 8 for L")
    p.add_argument("--iters", type=int, default=40000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--crop_scale", type=float, nargs=2, default=[0.5, 1.0])
    p.add_argument("--crop_ratio", type=float, nargs=2, default=[3 / 4, 4 / 3])
    p.add_argument("--perturb_prob", type=float, default=0.3)
    p.add_argument("--init_from", default=None, help="start from the weights of another checkpoint")
    p.add_argument("--dino_repo", default="facebookresearch/dinov2", help="L only: torch.hub repo or local clone")
    p.add_argument("--dino_weights", default=None, help="L only: local DINOv2-B/14 weights")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    args.size = args.size or ([352, 352] if args.variant == "S" else [448, 448])
    args.batch_size = args.batch_size or (16 if args.variant == "S" else 8)
    return args


def main():
    args = get_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    data = RefineDataset(args.image_dir, args.init_dir, args.gt_dir, args.num_classes, args.size, train=True,
                         crop_scale=args.crop_scale, crop_ratio=args.crop_ratio, perturb_prob=args.perturb_prob)
    loader = DataLoader(data, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    assert len(loader) > 0, f"{len(data)} training samples are fewer than the batch size {args.batch_size}"

    model = UnfoldCRF(args.num_classes, args.variant, stages=args.stages,
                      dino_repo=args.dino_repo, dino_weights=args.dino_weights).to(device)
    if args.init_from:
        model.load_trainable_state_dict(torch.load(args.init_from, map_location="cpu")["model"])
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{len(data)} training samples, {sum(p.numel() for p in params) / 1e6:.2f}M trainable parameters")

    # No weight decay on biases, normalization layers and the energy and damping parameters.
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1 and n != "mu_hat"]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and (p.ndim <= 1 or n == "mu_hat")]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                                   {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    def lr_factor(it):                                   # linear warmup, then cosine decay
        return min(1.0, (it + 1) / max(1, args.warmup)) * 0.5 * (1 + math.cos(math.pi * it / args.iters))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(device.type, enabled=args.amp)

    def save(name):
        torch.save({"model": model.trainable_state_dict(), "args": vars(args)}, os.path.join(args.save_dir, name))

    model.train()
    it, tic = 0, time.time()
    while it < args.iters:
        for batch in loader:
            image, init, gt = (batch[k].to(device, non_blocking=True) for k in ("image", "init", "gt"))
            with torch.autocast(device_type=device.type, enabled=args.amp):
                outs = model(image, init, all_stages=True)
            loss = refinement_loss(outs, gt)

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            lr = scheduler.get_last_lr()[0]
            scheduler.step()

            it += 1
            if it % 50 == 0:
                print(f"iter {it}/{args.iters}  loss {loss.item():.4f}  lr {lr:.2e}  "
                      f"{(time.time() - tic) / it:.2f}s/iter", flush=True)
            if it % args.save_every == 0:
                save(f"iter_{it}.pth")
            if it >= args.iters:
                break
    save("final.pth")


if __name__ == "__main__":
    main()
