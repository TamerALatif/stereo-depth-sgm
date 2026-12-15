# stereo-depth-sgm

Dense disparity (depth) estimation from a rectified stereo image pair, implemented from scratch in NumPy/SciPy — no OpenCV stereo matchers.

> Work in progress — the pipeline below is being implemented step by step.

## Pipeline

1. **Cost volume (SSD)** — for every pixel and every candidate disparity in `[-D, D]`, the sum of squared differences between a `k×k` window in the left image and the horizontally shifted window in the right image (zero-padded borders, RGB channels summed). Result: an `H × W × (2D+1)` tensor.
2. **Naive labeling** — winner-takes-all: pick the disparity with the lowest cost per pixel.
3. **Scanline dynamic programming** — smooth each row by minimizing matching cost plus a small penalty `P1` for ±1 disparity changes and a larger penalty `P2` for jumps of 2 or more.
4. **Semi-Global Matching (SGM)** — run the same dynamic program along 8 directions (horizontal, vertical, both diagonals, each way), average the 8 path costs and take the minimum per pixel.

## Running

```bash
conda env create -f environment.yml
conda activate cvapps
python main.py
```

`main.py` computes every stage on `image_left.png` / `image_right.png` and plots the depth maps and the forward-mapped (left→right warped) images used to check them. To run on your own rectified pair, add `my_image_left.png` and `my_image_right.png` (e.g. from the [Middlebury stereo datasets](https://vision.middlebury.edu/stereo/data/)).

## Layout

| File | Contents |
| --- | --- |
| `solution.py` | Cost volume, naive labeling, DP and SGM |
| `main.py` | Driver: runs each stage, prints timings, plots results |
| `environment.yml` | Conda environment (Python 3.11, NumPy, SciPy, Matplotlib, Pillow, OpenCV) |

## Authors

[TamerALatif](https://github.com/TamerALatif) · [odai01](https://github.com/odai01)
