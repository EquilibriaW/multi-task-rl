#!/usr/bin/env python3
"""
Script: check_timeouts_terminals.py
----------------------------------
Reads the dataset located at
    data/scripts/IIWA_Box_None_Push/data_prepatched.hdf5
and prints statistics about `timeouts` and `terminals`:
    1. Total number of `True` values for each.
    2. How many of those `True` values occur at indices where index % 500 == 499
       (expected end-of-trajectory transitions).
    3. How many of those `True` values occur at indices where index % 500 != 499
       (unexpected positions).
The script assumes each trajectory contains 500 transitions (0-indexed).
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse `timeouts` and `terminals` arrays in a CompoSuite HDF5 file"
    )
    parser.add_argument(
        "--file",
        "-f",
        type=Path,
        default=Path("data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_prepatched.hdf5"),
        help="Path to the HDF5 file to analyse",
    )
    return parser.parse_args()


def load_boolean_array(group: h5py.File, key: str) -> np.ndarray:
    """Load a dataset and return it as a 1-D boolean numpy array."""
    if key not in group:
        sys.exit(f"Dataset '{key}' not found in the HDF5 file.")
    data = group[key][:]
    # Ensure we end up with shape (N,) and dtype=bool
    return np.asarray(data, dtype=bool).ravel()


def compute_stats(arr: np.ndarray) -> tuple[int, int, int]:
    """Return (total_true, true_at_499_mod, true_not_499_mod)."""
    true_indices = np.flatnonzero(arr)
    total_true = true_indices.size
    at_499_mod = np.count_nonzero(true_indices % 500 == 499)
    not_499_mod = total_true - at_499_mod
    return total_true, at_499_mod, not_499_mod


def main() -> None:
    args = parse_args()

    if not args.file.is_file():
        sys.exit(f"File not found: {args.file}")

    with h5py.File(args.file, "r") as f:
        timeouts = load_boolean_array(f, "timeouts")
        terminals = load_boolean_array(f, "terminals")

        # Load only columns 42:45 (Python slice stop-exclusive → columns 42,43,44)
        obs_subset = f["observations"][:, 42:45]  # shape (N, 3)
        obs_sum = obs_subset.sum(axis=1)  # shape (N,)

    to_total, to_at_499, to_not_499 = compute_stats(timeouts)
    term_total, term_at_499, term_not_499 = compute_stats(terminals)
    # Overlap where both timeouts and terminals are True
    both_total, both_at_499, both_not_499 = compute_stats(timeouts & terminals)

    print("=== Timeouts ===")
    print(f"Total true: {to_total}")
    print(f"True at index % 500 == 499: {to_at_499}")
    print(f"True at index % 500 != 499: {to_not_499}\n")
    first_timeouts = np.flatnonzero(timeouts)[:10]
    print(f"First 10 timeout indices: {first_timeouts.tolist() if first_timeouts.size else 'None'}\n")

    print("=== Terminals ===")
    print(f"Total true: {term_total}")
    print(f"True at index % 500 == 499: {term_at_499}")
    print(f"True at index % 500 != 499: {term_not_499}\n")

    print("=== Overlap (timeouts AND terminals) ===")
    print(f"Total overlap true: {both_total}")
    print(f"Overlap where index % 500 == 499: {both_at_499}")
    print(f"Overlap where index % 500 != 499: {both_not_499}\n")

    # Observation statistics
    if terminals.any():
        avg_term = float(np.mean(obs_sum[terminals]))
        print(
            f"Average sum(obs[42:45]) where terminal == True: {avg_term:.6f}"
        )
    else:
        print("No terminal == True entries to compute average sum(obs[42:45]).")

    end_mask = terminals | timeouts
    if end_mask.any():
        avg_end = float(np.mean(obs_sum[end_mask]))
        print(
            f"Average sum(obs[42:45]) where terminal OR timeout == True: {avg_end:.6f}\n"
        )
    else:
        print("No terminal/timeout entries to compute average sum(obs[42:45]).\n")

    # New check: chunks with no terminal or timeout flags
    n_samples = len(timeouts)
    if n_samples % 500 != 0:
        print(
            f"Warning: Dataset length ({n_samples}) is not a multiple of 500; trailing samples will be ignored."
        )
    n_chunks = n_samples // 500
    empty_chunks = []
    for i in range(n_chunks):
        start = i * 500
        end = start + 500
        if not (timeouts[start:end].any() or terminals[start:end].any()):
            empty_chunks.append(i)

    print("=== Chunks with no timeouts or terminals ===")
    if empty_chunks:
        print(
            f"Found {len(empty_chunks)} chunk(s) (of {n_chunks}) where both arrays are entirely False. "
            f"Chunk indices (first 10 shown): {empty_chunks[:10]}"
        )
    else:
        print("All chunks have at least one timeout or terminal flag as expected.")

    # Trajectory length analysis based on either flag ending a trajectory
    ends = timeouts | terminals
    end_indices = np.flatnonzero(ends)
    if end_indices.size == 0:
        print("\nNo trajectory end flags (timeouts or terminals) found – cannot compute trajectory lengths.")
    else:
        # Compute lengths: distance between successive ends (inclusive)
        lengths = np.diff(np.concatenate(([-1], end_indices)))
        # End reason arrays aligned with lengths (each length corresponds to end_indices[i])
        ended_by_timeout = timeouts[end_indices]
        ended_by_terminal = terminals[end_indices]

        len_eq_500 = np.count_nonzero(lengths == 500)
        short_mask = lengths < 500
        short_total = short_mask.sum()
        short_timeout = np.count_nonzero(short_mask & ended_by_timeout)
        short_terminal = np.count_nonzero(short_mask & ended_by_terminal)

        print("\n=== Trajectory length analysis ===")
        print(f"Total trajectories detected: {len(lengths)}")
        print(f"Trajectories of length 500: {len_eq_500}")
        print(f"Trajectories of length < 500: {short_total}")
        if short_total:
            print(
                f"\tShort trajectories ended by timeout:   {short_timeout}\n"
                f"\tShort trajectories ended by terminal:  {short_terminal}"
            )


if __name__ == "__main__":
    main() 