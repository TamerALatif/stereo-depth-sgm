"""Stereo matching."""
import numpy as np
from scipy.signal import convolve2d

##########################################################
# Don't forget to fill in your IDs!!!
# students' IDs:
ID1 = '212609440'
ID2 = '211798715'
##########################################################


class Solution:
    def __init__(self):
        pass

    @staticmethod
    def ssd_distance(left_image: np.ndarray,
                     right_image: np.ndarray,
                     win_size: int,
                     dsp_range: int) -> np.ndarray:
        """Compute the SSDD distances tensor.

        Args:
            left_image: Left image of shape: HxWx3, and type np.float64.
            right_image: Right image of shape: HxWx3, and type np.float64.
            win_size: Window size odd integer.
            dsp_range: Half of the disparity range. The actual range is
            -dsp_range, -dsp_range + 1, ..., 0, 1, ..., dsp_range.

        Returns:
            A tensor of the sum of squared differences for every pixel in a
            window of size win_size X win_size, for the 2*dsp_range + 1
            possible disparity values. The tensor shape should be:
            HxWx(2*dsp_range+1).
        """
        num_of_rows, num_of_cols = left_image.shape[0], left_image.shape[1]
        disparity_values = range(-dsp_range, dsp_range+1)
        ssdd_tensor = np.zeros((num_of_rows,
                                num_of_cols,
                                len(disparity_values)))
        # Treat single-channel input as an HxWx1 image.
        if left_image.ndim == 2:
            left_image = left_image[..., np.newaxis]
            right_image = right_image[..., np.newaxis]

        # Zero-pad both images so every win_size x win_size window is defined.
        # The right image gets dsp_range extra columns on each side, so that a
        # shift by any disparity d stays inside the padded array. Pixels that
        # fall outside the original image are zeros, as the assignment states.
        pad = win_size // 2
        left_pad = np.pad(left_image,
                          ((pad, pad), (pad, pad), (0, 0)))
        right_pad = np.pad(right_image,
                           ((pad, pad), (pad + dsp_range, pad + dsp_range),
                            (0, 0)))
        padded_width = num_of_cols + 2 * pad
        window = np.ones((win_size, win_size))

        for label, disparity in enumerate(disparity_values):
            # Left pixel at column x is matched to right pixel at column
            # x + disparity (same convention as forward_map in main.py).
            start = dsp_range + disparity
            right_shifted = right_pad[:, start:start + padded_width, :]
            squared_diff = ((left_pad - right_shifted) ** 2).sum(axis=2)
            # Sum the squared differences over each window ('valid' keeps
            # exactly one output per original pixel: HxW).
            ssdd_tensor[:, :, label] = convolve2d(squared_diff, window,
                                                  mode='valid')

        ssdd_tensor -= ssdd_tensor.min()
        if ssdd_tensor.max() > 0:
            ssdd_tensor /= ssdd_tensor.max()
        ssdd_tensor *= 255.0
        return ssdd_tensor

    @staticmethod
    def naive_labeling(ssdd_tensor: np.ndarray) -> np.ndarray:
        """Estimate a naive depth estimation from the SSDD tensor.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for every
            pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.

        Evaluate the labels in a naive approach. Each value in the
        result tensor should contain the disparity matching minimal ssd (sum of
        squared difference).

        Returns:
            Naive labels HxW matrix.
        """
        # Winner-takes-all: for each pixel, the label (index along the
        # disparity axis, 0..2*dsp_range) with the lowest matching cost.
        label_no_smooth = np.argmin(ssdd_tensor, axis=2)
        return label_no_smooth

    @staticmethod
    def dp_grade_slice(c_slice: np.ndarray, p1: float, p2: float) -> np.ndarray:
        """Calculate the scores matrix for slice c_slice.

        Calculate the scores slice which for each column and disparity value
        states the score of the best route. The scores slice is of shape:
        (2*dsp_range + 1)xW.

        Args:
            c_slice: A slice of the ssdd tensor.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value at least 2 offset.
        Returns:
            Scores slice which for each column and disparity value states the
            score of the best route.
        """
        num_labels, num_of_cols = c_slice.shape[0], c_slice.shape[1]
        l_slice = np.zeros((num_labels, num_of_cols))
        # Works for a slice of any length >= 1 (diagonal slices in SGM can be
        # as short as a single pixel) and for any number of labels.
        if num_of_cols == 0:
            return l_slice
        l_slice[:, 0] = c_slice[:, 0]
        inf_1 = np.full(1, np.inf)
        inf_2 = np.full(2, np.inf)
        for col in range(1, num_of_cols):
            prev = l_slice[:, col - 1]
            # (a) same disparity: L(d, col-1)
            same = prev
            # (b) disparity +-1, plus P1. Out-of-range neighbours are +inf.
            padded = np.concatenate((inf_1, prev, inf_1))
            plus_minus_one = p1 + np.minimum(padded[:-2], padded[2:])
            # (c) disparity change of at least 2, plus P2:
            #     min over k <= d-2 and k >= d+2, from running minima.
            prefix_min = np.minimum.accumulate(prev)
            suffix_min = np.minimum.accumulate(prev[::-1])[::-1]
            below = np.concatenate((inf_2, prefix_min))[:num_labels]
            above = np.concatenate((suffix_min, inf_2))[2:]
            far = p2 + np.minimum(below, above)
            m = np.minimum(np.minimum(same, plus_minus_one), far)
            # Subtract the previous column's minimum so scores stay bounded.
            l_slice[:, col] = c_slice[:, col] + m - prev.min()
        return l_slice

    def dp_labeling(self,
                    ssdd_tensor: np.ndarray,
                    p1: float,
                    p2: float) -> np.ndarray:
        """Estimate a depth map using Dynamic Programming.

        (1) Call dp_grade_slice on each row slice of the ssdd tensor.
        (2) Store each slice in a corresponding l tensor (of shape as ssdd).
        (3) Finally, for each pixel in l (along each row and column), choose
        the best disparity value. That is the disparity value which
        corresponds to the lowest l value in that pixel.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for every
            pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value at least 2 offset.
        Returns:
            Dynamic Programming depth estimation matrix of shape HxW.
        """
        l = np.zeros_like(ssdd_tensor)
        for row in range(ssdd_tensor.shape[0]):
            # A row of the tensor is W x nLabels; the slice API is nLabels x W.
            l_slice = self.dp_grade_slice(ssdd_tensor[row].T, p1, p2)
            l[row] = l_slice.T
        return self.naive_labeling(l)
    
    @staticmethod
    def _extract_slices(ssdd_tensor: np.ndarray, direction: int):
        """Extract ordered cost slices for one of four basic directions."""
        height, width, _ = ssdd_tensor.shape

        if direction == 1:
            starts = [(r, 0) for r in range(height)]
            dr, dc = 0, 1

        elif direction == 2:
            starts = [(0, c) for c in range(width)]
            starts += [(r, 0) for r in range(1, height)]
            dr, dc = 1, 1

        elif direction == 3:
            starts = [(0, c) for c in range(width)]
            dr, dc = 1, 0

        elif direction == 4:
            starts = [(0, c) for c in range(width)]
            starts += [(r, width - 1) for r in range(1, height)]
            dr, dc = 1, -1

        else:
            raise ValueError("Direction must be between 1 and 4")

        for r, c in starts:
            rows, cols = [], []

            while 0 <= r < height and 0 <= c < width:
                rows.append(r)
                cols.append(c)
                r += dr
                c += dc

            rows = np.array(rows, dtype=int)
            cols = np.array(cols, dtype=int)

            c_slice = ssdd_tensor[rows, cols, :].T

            yield rows, cols, c_slice

    def dp_labeling_per_direction(self,
                                  ssdd_tensor: np.ndarray,
                                  p1: float,
                                  p2: float) -> dict:
        """Return a dictionary of directions to a Dynamic Programming
        etimation of depth.

        For each direction in 1, ..., 8, calculate scores tensors
        according to dp_grade_slice and the method which allows you to
        extract slices along each direction.

        You may use helper methods (functions) that you write on your own.
        We found `np.diagonal` to be very helpful to extract diagonal slices.
        `np.unravel_index` might be helpful if you're thinking in MATLAB
        notations: it's the ind2sub equivalent.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for
            every pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value at least 2 offset.

        Returns:
            Dictionary int->np.ndarray which maps each direction to the
            corresponding dynamic programming estimation of depth based on
            that direction.
        """
        num_of_directions = 8
        l = np.zeros_like(ssdd_tensor)
        direction_to_slice = {}
        height, width, _ = ssdd_tensor.shape
        half = num_of_directions // 2

        direction_to_slice = {
            k: np.zeros((height, width), dtype=int)
            for k in range(1, num_of_directions + 1)
        }

        for direction in range(1, half + 1):
            for rows, cols, c_slice in self._extract_slices(
                    ssdd_tensor, direction):

                # Forward direction
                forward = self.dp_grade_slice(c_slice, p1, p2)

                direction_to_slice[direction][rows, cols] = (
                    np.argmin(forward, axis=0)
                )

                # Opposite direction
                backward = self.dp_grade_slice(
                    c_slice[:, ::-1], p1, p2
                )

                direction_to_slice[direction + half][rows, cols] = (
                    np.argmin(backward[:, ::-1], axis=0)
                )

        return direction_to_slice

    def sgm_labeling(self, ssdd_tensor: np.ndarray, p1: float, p2: float):
        """Estimate the depth map according to the SGM algorithm.

        For each direction in 1, ..., 8, calculate scores tensors
        according to dp_grade_slice and the method which allows you to
        extract slices along each direction.

        You may use helper methods (functions) that you write on your own.
        We found `np.diagonal` to be very helpful to extract diagonal slices.
        `np.unravel_index` might be helpful if you're thinking in MATLAB
        notations: it's the ind2sub equivalent.

        Args:
            ssdd_tensor: A tensor of the sum of squared differences for
            every pixel in a window of size win_size X win_size, for the
            2*dsp_range + 1 possible disparity values.
            p1: penalty for taking disparity value with 1 offset.
            p2: penalty for taking disparity value at least 2 offset.

        Returns:
            Semi-Global Mapping depth estimation matrix of shape HxW.
        """
        num_of_directions = 8
        l = np.zeros_like(ssdd_tensor)
        for direction in range(1, 5):
            for rows, cols, c_slice in self._extract_slices(
                    ssdd_tensor, direction):

                # Forward direction
                forward = self.dp_grade_slice(c_slice, p1, p2)
                l[rows, cols, :] += forward.T

                # Opposite direction
                backward = self.dp_grade_slice(
                    c_slice[:, ::-1], p1, p2
                )

                l[rows, cols, :] += backward[:, ::-1].T

        # Average the costs from all eight directions
        l /= 8.0

        return self.naive_labeling(l)
