"""Computer Vision Assignment 2: bonus questions 14-16."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.signal import convolve2d
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

from solution import Solution


P1, P2 = 0.5, 3.0
WIN_SIZE = 3
DISPARITY_RANGE = 20

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "bonus_results"


# Q14: Sum of Absolute Differences (SAD).
# Same boundary convention, search range and normalization as SSD.
def sad_distance(left, right, win_size=3, dsp_range=20):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if left.ndim == 2:
        left = left[..., None]
        right = right[..., None]

    h, w = left.shape[:2]
    pad = win_size // 2
    left_pad = np.pad(left, ((pad, pad), (pad, pad), (0, 0)))
    right_pad = np.pad(
        right, ((pad, pad), (pad + dsp_range, pad + dsp_range), (0, 0))
    )
    padded_width = w + 2 * pad
    window = np.ones((win_size, win_size), dtype=np.float64)
    costs = np.zeros((h, w, 2 * dsp_range + 1), dtype=np.float64)

    for label, disparity in enumerate(range(-dsp_range, dsp_range + 1)):
        start = dsp_range + disparity
        right_shifted = right_pad[:, start:start + padded_width, :]
        absolute_diff = np.abs(left_pad - right_shifted).sum(axis=2)
        costs[:, :, label] = convolve2d(absolute_diff, window, mode="valid")

    costs -= costs.min()
    maximum = costs.max()
    if maximum > 0:
        costs *= 255.0 / maximum
    return costs


# Q15: Joint weighted median filtering of the naive disparity labels.
# Weights depend on spatial distance and color similarity in the left image.
# A weighted histogram gives the median without sorting every neighborhood.
def guided_weighted_median(labels, guide, radius=4,
                           sigma_space=2.5, sigma_color=0.15,
                           iterations=2, dsp_range=20):
    current = np.asarray(labels, dtype=np.int32).copy()
    guide = np.asarray(guide, dtype=np.float32)
    if guide.ndim == 2:
        guide = guide[..., None]
    if guide.max() > 1:
        guide = guide / 255.0

    h, w = current.shape
    num_labels = 2 * dsp_range + 1
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]
    gp = np.pad(guide, ((radius, radius), (radius, radius), (0, 0)),
                mode="edge")

    for _ in range(iterations):
        lp = np.pad(current, radius, mode="edge")
        hist = np.zeros((h, w, num_labels), dtype=np.float32)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                y0, x0 = radius + dy, radius + dx
                neighbor = gp[y0:y0 + h, x0:x0 + w]
                shifted_label = lp[y0:y0 + h, x0:x0 + w]
                color_sq = np.sum((neighbor - guide) ** 2, axis=2)
                spatial_sq = dx * dx + dy * dy
                weights = np.exp(
                    -spatial_sq / (2 * sigma_space ** 2)
                    -color_sq / (2 * sigma_color ** 2)
                )
                # Each (row, column, label) occurs once per offset.
                hist[yy, xx, shifted_label] += weights

        cumulative = np.cumsum(hist, axis=2)
        half = cumulative[:, :, -1:] / 2
        current = np.argmax(cumulative >= half, axis=2).astype(np.int32)

    return current


def run_timed(name, function, *args):
    start = perf_counter()
    result = function(*args)
    elapsed = perf_counter() - start
    print(f"{name}: {elapsed:.4f} s", flush=True)
    return result, elapsed


def forward_mapping(left, labels, dsp_range):
    h, w = labels.shape
    result = np.zeros_like(left)
    occupied = np.zeros((h, w), dtype=bool)
    x = np.arange(w)
    for y in range(h):
        dest = x + labels[y].astype(int) - dsp_range
        valid = (dest >= 0) & (dest < w)
        result[y, dest[valid]] = left[y, x[valid]]
        occupied[y, dest[valid]] = True
    return result, occupied


def print_comparison(maps, left, right, dsp_range):
    warped = {}
    common = np.ones(left.shape[:2], dtype=bool)
    for name, labels in maps.items():
        mapped, occupied = forward_mapping(left, labels, dsp_range)
        warped[name] = (mapped, occupied)
        common &= occupied

    print("\nQUALITY COMPARISON (no ground-truth disparities)")
    print(f"Common forward-map coverage: {100 * common.mean():.2f}%")
    print(f"{'Method':<22} {'Noise %':>9} {'H jump %':>10} "
          f"{'V jump %':>10} {'Holes %':>9} {'MAE':>10}")
    for name, labels in maps.items():
        labels = labels.astype(np.int32)
        med = median_filter(labels, size=5, mode="nearest")
        noise = 100 * np.mean(np.abs(labels - med) > 2)
        hj = 100 * np.mean(np.abs(np.diff(labels, axis=1)) > 2)
        vj = 100 * np.mean(np.abs(np.diff(labels, axis=0)) > 2)
        mapped, occupied = warped[name]
        holes = 100 * (1 - occupied.mean())
        mae = (np.abs(mapped[common] - right[common]).mean()
               if common.any() else float("nan"))
        print(f"{name:<22} {noise:9.2f} {hj:10.2f} {vj:10.2f} "
              f"{holes:9.2f} {mae:10.5f}")
    print("Noise: label differs from the 5x5 median by more than 2.")
    print("H/V jumps: adjacent labels differ by more than 2.")
    print("Holes: destination pixels not filled by forward mapping.")
    print("MAE: mean absolute color error on pixels covered by every method.")
    return warped


def plot_maps(maps, dsp_range):
    # Q14: compare the same three labeling methods with SSD and SAD.
    fig, axes = plt.subplots(2, 3, figsize=(12, 7),
                             layout="constrained")
    for row, cost in enumerate(("SSD", "SAD")):
        for col, method in enumerate(("Naive", "DP", "SGM")):
            ax = axes[row, col]
            im = ax.imshow(maps[f"{cost} {method}"], cmap="viridis",
                           vmin=0, vmax=2 * dsp_range)
            ax.set_title(f"{cost} - {method}")
            ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Disparity label")
    fig.savefig(OUT / "bonus_q14.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Q15: all three smoothing algorithms use SSD.
    fig, axes = plt.subplots(1, 3, figsize=(12, 4),
                             layout="constrained")
    names = ("SSD DP", "SSD SGM", "Weighted median")
    titles = ("Row-wise DP", "SGM", "Guided weighted median")
    for ax, name, title in zip(axes, names, titles):
        im = ax.imshow(maps[name], cmap="viridis", vmin=0,
                       vmax=2 * dsp_range)
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(im, ax=axes, shrink=0.85, label="Disparity label")
    fig.savefig(OUT / "bonus_q15.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_warps(warped, right):
    # Q16: compare actual right view and reconstructions.
    fig, axes = plt.subplots(1, 4, figsize=(15, 4),
                             layout="constrained")
    panels = [
        ("Right image (target)", right),
        ("Row-wise DP", warped["SSD DP"][0]),
        ("SGM", warped["SSD SGM"][0]),
        ("Guided weighted median", warped["Weighted median"][0]),
    ]
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(np.clip(img, 0, 1))
        ax.set_title(title)
        ax.axis("off")
    fig.savefig(OUT / "bonus_q16.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    left = mpimg.imread(ROOT / "image_left.png").astype(np.float64)
    right = mpimg.imread(ROOT / "image_right.png").astype(np.float64)
    # Keep all comparisons on the supplied stereo pair.
    if left.max() > 1:
        left /= 255.0
        right /= 255.0
    if left.ndim == 3 and left.shape[2] == 4:
        left, right = left[:, :, :3], right[:, :, :3]

    solution = Solution()
    maps, times = {}, {}
    for name, cost_fn in (("SSD", solution.ssd_distance),
                          ("SAD", sad_distance)):
        costs, times[f"{name} cost"] = run_timed(
            f"{name} cost", cost_fn, left, right, WIN_SIZE, DISPARITY_RANGE)
        maps[f"{name} Naive"], times[f"{name} Naive"] = run_timed(
            f"{name} Naive", solution.naive_labeling, costs)
        maps[f"{name} DP"], times[f"{name} DP"] = run_timed(
            f"{name} DP", solution.dp_labeling, costs, P1, P2)
        maps[f"{name} SGM"], times[f"{name} SGM"] = run_timed(
            f"{name} SGM", solution.sgm_labeling, costs, P1, P2)
        del costs

    maps["Weighted median"], times["Weighted median"] = run_timed(
        "Guided weighted median", guided_weighted_median,
        maps["SSD Naive"], left, 4, 2.5, 0.15, 2, DISPARITY_RANGE
    )

    warped = print_comparison(maps, left, right, DISPARITY_RANGE)
    plot_maps(maps, DISPARITY_RANGE)
    plot_warps(warped, right)
    print(f"\nSaved all three figures to: {OUT}")


if __name__ == "__main__":
    main()
