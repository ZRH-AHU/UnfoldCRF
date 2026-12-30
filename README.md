# UnfoldCRF

**UnfoldCRF: Structured Mask Refinement with Image-Conditioned Latent Regions**

[[Paper](https://arxiv.org/abs/2609.33996)] [[Usage](#usage)] [[Pretrained Models](#6-pretrained-models)]

#### Authors

Chunming He<sup>1,†</sup>, Rihan Zhang<sup>1,†</sup>, Lei Xu<sup>2</sup>, Guanyi Qin<sup>3</sup>, Chengyu Fang<sup>4</sup>, Longxiang Tang<sup>5</sup>, Fengyang Xiao<sup>1,&#42;</sup>, Sina Farsiu<sup>1,&#42;</sup>

<sup>†</sup> Equal contribution. <sup>&#42;</sup> Corresponding author.

#### Affiliations

1. Duke University, Durham, USA
2. EPFL, Lausanne, Switzerland
3. National University of Singapore, Singapore
4. Tsinghua University, Beijing, China
5. Harvard University, Cambridge, USA

---

> **Abstract:** UnfoldCRF refines a segmentation mask using the original image and the initial prediction. It builds a conditional random field over pixel labels and regions inferred from the image. Local interactions sharpen boundaries, while region votes correct errors in object interiors. A region can abstain when its pixels disagree. Each refinement stage updates the mask using the same energy function. On COD10K with FEDER masks, refinement lowered IoU on 8.5% of images with UnfoldCRF and 11.7% with a recurrent model of the same size.

<p align="center">
  <img width="900" src="assets/framework.png" alt="UnfoldCRF builds an energy function from the image and initial mask, then refines the mask through repeated mean-field updates">
</p>

---

## Highlights

- **Two inputs:** the refiner needs only an RGB image and an initial mask from a segmentation model.
- **Region voting:** pixels contribute to regions at several scales. A null state lets regions with weak agreement abstain.
- **Shared energy:** five damped mean-field updates reuse the same unary, pairwise and region terms by default.

## Visual Comparison

<p align="center">
  <img width="1000" src="assets/visual_compare.png" alt="Initial masks, competing refiners, UnfoldCRF and ground truth for general and concealed object segmentation">
</p>

## Usage

### 1. Prerequisites

Use Python 3.11 or newer. For training and full-resolution inference, use Linux with a CUDA-capable GPU.

Create a Conda environment.

```bash
conda create -n unfoldcrf python=3.11
conda activate unfoldcrf
```

Install a CUDA-enabled build of PyTorch 2.3 or newer and the matching torchvision build using the [official PyTorch instructions](https://pytorch.org/get-started/locally/). Then install the remaining dependencies.

```bash
pip install -r requirements.txt
```

UnfoldCRF-S trains from scratch. UnfoldCRF-L loads [DINOv2-B/14](https://github.com/facebookresearch/dinov2#pretrained-models) through `torch.hub`. For offline use, point `--dino_repo` and `--dino_weights` to the local repository and checkpoint.

```text
pretrained/
  dinov2/
  dinov2_vitb14_pretrain.pth
```

### 2. Downloading Training and Testing Datasets

Use the following directory structure for the data.

```text
data/
  TrainDataset/
    Imgs/
    GT/
    Init/FEDER/
  TestDataset/
    COD10K/
      Imgs/
      GT/
      Init/FEDER/
```

Use the CAMO and COD10K training splits listed in [awesome-concealed-object-segmentation](https://github.com/ChunmingHe/awesome-concealed-object-segmentation). Generate initial masks with [FEDER](https://github.com/ChunmingHe/FEDER). Match images, binary ground truth (0 or 255) and probability masks (0–255) by filename stem.

### 3. Training Configuration

Train UnfoldCRF-S on CAMO and COD10K with FEDER masks.

```bash
python train.py --image_dir data/TrainDataset/Imgs --gt_dir data/TrainDataset/GT \
  --init_dir data/TrainDataset/Init/FEDER --save_dir runs/cod_feder
```

### 4. Testing Configuration

Refine the FEDER masks on COD10K and save them at the original resolution.

```bash
python test.py --ckpt runs/cod_feder/final.pth --image_dir data/TestDataset/COD10K/Imgs \
  --init_dir data/TestDataset/COD10K/Init/FEDER --save_dir results/COD10K
```

### 5. Evaluation

Compare the refined masks with the initial masks and measure how often IoU decreases. Run `python eval.py --pred_dir results/COD10K --gt_dir data/TestDataset/COD10K/GT --init_dir data/TestDataset/COD10K/Init/FEDER`.

### 6. Pretrained Models

Pretrained [DINOv2-B/14 weights](https://github.com/facebookresearch/dinov2#pretrained-models) are available for the UnfoldCRF-L backbone. This repository does not include trained refiner weights. The example above saves UnfoldCRF-S to `runs/cod_feder/final.pth`.

## Related Works

1. [UnfoldCRF: Structured Mask Refinement with Image-Conditioned Latent Regions](https://arxiv.org/abs/2609.33996), arXiv 2026.
2. [FEDER: Camouflaged Object Detection with Feature Decomposition and Edge Reconstruction](https://github.com/ChunmingHe/FEDER), CVPR 2023.
3. [DINOv2](https://github.com/facebookresearch/dinov2).

## Acknowledgement

We thank the authors of [FEDER](https://github.com/ChunmingHe/FEDER), [DINOv2](https://github.com/facebookresearch/dinov2), and [PySODMetrics](https://github.com/lartpang/PySODMetrics) for sharing their code.
