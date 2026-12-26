<h1 align="center">InstantGS</h1>

<p align="center"><strong>Redesigning 3D Gaussian Splatting for Subsecond Training</strong></p>

<p align="center">
  <a href="https://jonggul2.github.io/">Jongyoon Kim</a> · <a href="https://sites.google.com/view/jungdam">Jungdam Won</a><br>
  Seoul National University
</p>

<p align="center">
  <a href="https://jonggul2.github.io/instantgs/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.29510"><img src="https://img.shields.io/badge/arXiv-2612.29510-b31b1b" alt="arXiv: 2612.29510"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="License: Apache 2.0"></a>
</p>

<p align="center"><strong>InstantGS trains a scene in under 1 second.</strong></p>

<p align="center">
  <img src="assets/teaser.avif" width="100%" alt="Twelve scenes training in real time on one RTX 5090, with the training-time bar">
</p>

<p align="center"><sub>12 scenes from Mip-NeRF360, Tanks&amp;Temples, and Deep Blending, trained on one RTX 5090.</sub></p>

> **This fork adds native fisheye and panorama support.** Photos with a COLMAP `OPENCV_FISHEYE` (Kannala-Brandt) or
> `EQUIRECTANGULAR` camera are trained and rendered in their own projection, without undistortion or cube maps, also
> beyond 180 degrees. See [Fisheye and panorama images](#fisheye-and-panorama-images). Pinhole scenes behave as
> upstream. Fork by [XU Xinyuan](https://github.com/identxxy); everything else is the work of the InstantGS authors.

This repository contains the official implementation of InstantGS, which redesigns both the 3DGS training
algorithm and its GPU execution.

## Installation

Requires Linux, an NVIDIA GPU of compute capability 8.0 (Ampere) or newer and driver 575 or newer. The conda
environment brings CUDA 12.9, PyTorch 2.8 and the compiler, so no system CUDA toolkit is needed; creating it
compiles the CUDA extensions and the viewer for your GPU.

```bash
git clone https://github.com/identxxy/InstantGS.git
cd InstantGS
conda env create --file environment.yml
conda activate instantgs
```

## Datasets

Download the three benchmark archives and unzip them into `data/`:

```bash
mkdir -p data/mipnerf360
wget https://storage.googleapis.com/gresearch/refraw360/360_v2.zip
wget https://storage.googleapis.com/gresearch/refraw360/360_extra_scenes.zip
wget https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip 360_v2.zip -d data/mipnerf360
unzip 360_extra_scenes.zip -d data/mipnerf360
unzip tandt_db.zip -d data
```

This gives the 13 scenes of the paper:

```
data/
├── mipnerf360/   bicycle bonsai counter flowers garden kitchen room stump treehill
├── tandt/        train truck
└── db/           drjohnson playroom
```

## Training and Evaluation

### All scenes

```bash
python full_eval.py                    # InstantGS
python full_eval.py --preset quality   # InstantGS (Quality)
python full_eval.py --metrics_only --output_path output/metrics  # scores only, no models or renders
```

Per-scene results are saved to `eval/<scene>/results.json` (`eval_quality/<scene>/results.json` for Quality).

### Single scene

```bash
python train.py -s data/mipnerf360/bicycle -m output/bicycle --eval -i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65
python render.py -m output/bicycle
```

The benchmark settings per dataset:

| Scenes | Flags |
|---|---|
| Mip-NeRF360 outdoor: bicycle, flowers, garden, stump, treehill | `-i images_4 --compact_box_mult 0.25 --lambda_dssim 0.65` |
| Mip-NeRF360 indoor: room, counter, kitchen, bonsai | `-i images_2 --compact_box_mult 0.25 --lambda_dssim 0.65` |
| Tanks&Temples: truck, train | `--compact_box_mult 0.7 --lambda_dssim 1` |
| Deep Blending: drjohnson, playroom | `--compact_box_mult 0.25 --lambda_dssim 0.65` |

## Fisheye and panorama images

```bash
python train.py -s SCENE -m output/scene --eval -r 1 --compact_box_mult 0.25 --lambda_dssim 0.65
python render.py -m output/scene
```

`SCENE` is a COLMAP model of the original photos; one scene may mix camera models:

```
SCENE/
├── images/        the photos as taken
├── masks/         optional, <camera_id>.png
└── sparse/0/      cameras.bin images.bin points3D.bin
```

- **Fisheye**: `OPENCV_FISHEYE` with fx, fy, cx, cy, k1..k4. The principal point is used. Other fisheye models are not
  supported.
- **Panorama**: `EQUIRECTANGULAR` as in COLMAP (model 17: width, height). The image centre looks along +z, x points right
  and y down, and the image must cover the full 360 x 180 degrees.
- **Masks**: white (255) marks the pixels that count, everything else is ignored in training and in the PSNR and SSIM of
  `--eval` and `render.py`; for LPIPS it is black in both images. One mask serves all photos of a camera. A fisheye photo
  with black corners needs one, otherwise the black pixels are learned as content.
- `--fisheye_max_angle` (default 110): Gaussians further from the optical axis are dropped for that view, in degrees. Set
  it about 10 degrees above the largest angle with image content. If the distortion polynomial stops growing before, the
  limit is lowered and printed.
- `-r 1` trains at the full size; by default wider photos are reduced to 1600 pixels.
- Depth is ordered by distance instead of z, and the near plane is a sphere.
- The loss of a panorama is weighted by the cosine of the latitude, so every part of the sphere counts by its area. The
  reported metrics are not weighted.

Results with the commands above (every 8th photo held out, means of 3 runs) on one RTX 4090:

| Scene | Photos | Time (s) | PSNR | SSIM | LPIPS |
|---|---|---|---|---|---|
| Kitchen_In (FIORD), fisheye | 467 of 1632 x 1632 | 0.79 | 28.52 | 0.876 | 0.175 |
| Bridge_Out (FIORD), fisheye | 487 of 1632 x 1632 | 0.82 | 28.84 | 0.888 | 0.163 |
| RetroOffice, panorama | 202 of 2048 x 1024 | 1.15 | 30.00 | 0.856 | 0.304 |

[FIORD](https://arxiv.org/abs/2504.01732) photos are at half size with content up to 100 degrees from the axis;
RetroOffice is synthetic ([TartanAir](https://theairlab.org/tartanair-dataset/)). Cutting the FIORD photos into 5 pinhole
faces and training those in about the same time gave 0.9 and 1.2 dB less PSNR on the original photos.

Limits: tested on these three scenes only. A Gaussian is still projected as one ellipse per view, which gets inaccurate for
Gaussians that are large and close. The viewer has pinhole views only, and models trained on wide photos look hazy there
beyond a field of view of about 60 degrees; use `render.py` for the photos' own projection.

The projections are in `instantgs/rasterizer/lens.cuh` (both cameras) and `panorama.cuh` (the seam, and the plane around
the poles in which Gaussians beyond 45 degrees of latitude are projected). Files changed from upstream say so in their
first line.

Fisheye and panorama support was added by [XU Xinyuan](https://github.com/identxxy), working on 3D vision, SLAM and
Gaussian Splatting. Questions and collaborations are welcome, and I am currently looking for an internship:
[xuxinyuan09@outlook.com](mailto:xuxinyuan09@outlook.com).

## Viewer

An interactive Vulkan viewer for exploring trained scenes in real time.

```bash
instantgs-viewer -m output/bicycle
```

Move with `W` `A` `S` `D` `Q` `E` and look around with the right mouse button. See `Controls` in the viewer for the rest.

<p align="center">
  <img src="assets/viewer.webp" width="100%" alt="The viewer showing the bicycle scene">
</p>

## Results

Averages per benchmark on one RTX 5090. Time is the training time and N is the number of Gaussians.

| Method | Dataset | Time (s) | PSNR | SSIM | LPIPS | FPS | N |
|---|---|---|---|---|---|---|---|
| InstantGS | Mip-NeRF360 | 0.60 | 27.32 | 0.822 | 0.217 | 6765 | 1.5M |
| | Tanks&Temples | 0.53 | 23.58 | 0.857 | 0.172 | 6810 | 0.8M |
| | Deep Blending | 0.31 | 30.22 | 0.910 | 0.252 | 11214 | 0.8M |
| InstantGS (Quality) | Mip-NeRF360 | 2.41 | 28.17 | 0.834 | 0.195 | 3683 | 3.3M |
| | Tanks&Temples | 1.91 | 24.66 | 0.874 | 0.146 | 3671 | 1.8M |
| | Deep Blending | 1.07 | 30.45 | 0.914 | 0.233 | 7567 | 1.6M |

## Citation

```bibtex
@misc{kim2026instantgs,
  title  = {{InstantGS}: Redesigning {3D} Gaussian Splatting for Subsecond Training},
  author = {Kim, Jongyoon and Won, Jungdam},
  year   = {2026},
  eprint = {2612.29510},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.29510}
}
```

## Acknowledgements

We thank the authors of [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [SAD-GS](https://github.com/LinjieLyu/SADGS) for their great work.

## License

Code is licensed under [Apache-2.0](LICENSE).
