#!/usr/bin/env python3
"""
compute_dataset_stats.py

This script recursively scans a dataset directory for .hdf5 files that contain
CompoSuite expert demonstrations and computes the mean and standard deviation
of
  1. the full action vector (shape: (*, 8))
  2. the observation vector slice observations[:, 61:93] (shape: (*, 32))
across **all** samples in **all** files.

The computed statistics are printed to stdout in NumPy array format.

Example
-------
$ python compute_dataset_stats.py \
    --data-root /abs/path/to/data/expert-iiwa-offline-comp-data

Dependencies: numpy, h5py
"""
import argparse
from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np


def find_hdf5_files(root: Path) -> List[Path]:
    """Return a list of all .hdf5 files under *root* (recursively)."""
    return [p for p in root.rglob("*.hdf5") if p.is_file()]


def update_running_stats(
    data: np.ndarray,
    running_sum: np.ndarray,
    running_sum_sq: np.ndarray,
    sample_count: int,
):
    """Update running sum and sum of squares given a new data batch.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (batch_size, D).
    running_sum : np.ndarray
        Current accumulated sum with shape (D,).
    running_sum_sq : np.ndarray
        Current accumulated element-wise sum of squares with shape (D,).
    sample_count : int
        Current total number of samples **before** adding this batch.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, int]
        Updated (sum, sum_sq, new_sample_count).
    """
    if data.ndim != 2:
        raise ValueError("Expected 2-D array (N, D)")

    running_sum += data.sum(axis=0, dtype=np.float64)
    running_sum_sq += np.square(data, dtype=np.float64).sum(axis=0)
    sample_count += data.shape[0]
    return running_sum, running_sum_sq, sample_count


# -------------------------------------------------------------
# Generic utilities
# -------------------------------------------------------------


def ensure_single_hdf5(dir_path: Path) -> Path:
    """Return the unique .hdf5 file inside *dir_path*.

    Raises if there is not exactly one match.
    """
    matches = list(dir_path.glob("*.hdf5"))
    if len(matches) == 0:
        raise FileNotFoundError(f"No .hdf5 file found in {dir_path}")
    if len(matches) > 1:
        raise RuntimeError(
            f"Expected exactly one .hdf5 file in {dir_path}, found {len(matches)}"
        )
    return matches[0]


# -------------------------------------------------------------
# Statistics helpers
# -------------------------------------------------------------


def compute_stats(files: List[Path]):
    if not files:
        raise RuntimeError("No .hdf5 files found – nothing to do.")

    # Initialize accumulators for actions (8-D) and obs slice (32-D)
    act_sum = np.zeros(8, dtype=np.float64)
    act_sum_sq = np.zeros(8, dtype=np.float64)
    obs_sum = np.zeros(32, dtype=np.float64)
    obs_sum_sq = np.zeros(32, dtype=np.float64)
    act_count = 0
    obs_count = 0

    for file_path in files:
        with h5py.File(file_path, "r") as f:
            actions = f["actions"][:].astype(np.float64)  # (N, 8)
            obs_slice = f["observations"][:, 61:93].astype(np.float64)  # (N, 32)

        act_sum, act_sum_sq, act_count = update_running_stats(
            actions, act_sum, act_sum_sq, act_count
        )
        obs_sum, obs_sum_sq, obs_count = update_running_stats(
            obs_slice, obs_sum, obs_sum_sq, obs_count
        )

    # Compute means and stds
    act_mean = act_sum / act_count
    obs_mean = obs_sum / obs_count

    act_var = act_sum_sq / act_count - np.square(act_mean)
    obs_var = obs_sum_sq / obs_count - np.square(obs_mean)

    act_std = np.sqrt(act_var)
    obs_std = np.sqrt(obs_var)

    return (act_mean, act_std, obs_mean, obs_std, act_count)


def compute_difference_stats(file_a: Path, file_b: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Compute mean/std for the *difference* between two datasets.

    The two datasets must have the same number of samples (or we truncate to the
    smaller of the two). We compute:

    1. actions_diff = actions_b - actions_a  (8-D)
    2. obs_diff    = observations_b[:, 62:93] - observations_a[:, 62:93] (31-D)
    """

    with h5py.File(file_a, "r") as fa, h5py.File(file_b, "r") as fb:
        actions_a = fa["actions"][:].astype(np.float64)
        actions_b = fb["actions"][:].astype(np.float64)

        obs_a = fa["observations"][:, 62:93].astype(np.float64)
        obs_b = fb["observations"][:, 62:93].astype(np.float64)

    # Align lengths
    n = min(actions_a.shape[0], actions_b.shape[0])
    if actions_a.shape[0] != actions_b.shape[0]:
        print(
            f"Warning: datasets have different lengths ({actions_a.shape[0]} vs {actions_b.shape[0]}). "
            f"Truncating to {n} samples."
        )

    actions_diff = actions_b[:n] - actions_a[:n]
    obs_diff = obs_b[:n] - obs_a[:n]

    # Compute mean/std
    act_mean = actions_diff.mean(axis=0)
    act_std = actions_diff.std(axis=0, ddof=0)

    obs_mean = obs_diff.mean(axis=0)
    obs_std = obs_diff.std(axis=0, ddof=0)

    return act_mean, act_std, obs_mean, obs_std, n


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compute statistics for one dataset directory or difference between two.\n"
            "\n"
            "Usage examples:\n"
            "  # Single directory (identical to previous behaviour)\n"
            "  python compute_dataset_stats.py /path/to/dataset_dir\n"
            "\n"
            "  # Difference between two directories\n"
            "  python compute_dataset_stats.py /path/dir_a /path/dir_b\n"
        )
    )

    parser.add_argument(
        "dirs",
        type=Path,
        nargs="+",
        help="One or two directories containing exactly one .hdf5 file each.",
    )
    args = parser.parse_args()

    if len(args.dirs) == 1:
        # Original behaviour: stats within one directory
        data_root: Path = args.dirs[0].expanduser().resolve()
        if not data_root.is_dir():
            raise FileNotFoundError(f"Directory not found: {data_root}")

        hdf5_files = find_hdf5_files(data_root)
        print(f"Found {len(hdf5_files)} .hdf5 files under {data_root}.")

        act_mean, act_std, obs_mean, obs_std, total_samples = compute_stats(hdf5_files)

        print("Total samples across all files:", total_samples)
        np.set_printoptions(precision=6, suppress=True)

        print("\nAction statistics (8-D):")
        print("  mean:", act_mean)
        print("  std: ", act_std)

        print("\nObservation[61:93] statistics (32-D):")
        print("  mean:", obs_mean)
        print("  std: ", obs_std)

    elif len(args.dirs) == 2:
        dir_a, dir_b = (p.expanduser().resolve() for p in args.dirs)
        for d in (dir_a, dir_b):
            if not d.is_dir():
                raise FileNotFoundError(f"Directory not found: {d}")

        file_a = ensure_single_hdf5(dir_a)
        file_b = ensure_single_hdf5(dir_b)

        print(f"Computing difference statistics between:\n  A: {file_a}\n  B: {file_b}")

        act_mean, act_std, obs_mean, obs_std, n = compute_difference_stats(
            file_a, file_b
        )

        print(f"Samples compared: {n}")
        np.set_printoptions(precision=6, suppress=True)

        print("\nAction DIFFERENCE statistics (B - A, 8-D):")
        print("  mean:", act_mean)
        print("  std: ", act_std)

        print("\nObservation[62:93] DIFFERENCE statistics (B - A, 31-D):")
        print("  mean:", obs_mean)
        print("  std: ", obs_std)

    else:
        parser.error("Provide one or two directories only.")


if __name__ == "__main__":
    main() 