#!/usr/bin/env python3
"""
remove_timeout_trajectories.py
-----------------------------
Create a filtered copy of a CompoSuite dataset where any trajectory that
terminates via a `timeout` flag is discarded. The resulting HDF5 file
contains only trajectories that ended with a `terminal` flag.

Default input path  : data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_prepatched.hdf5
Default output path : <input_dir>/data_prepatched_no_timeout.hdf5

Usage:
    python remove_timeout_trajectories.py                     # uses defaults
    python remove_timeout_trajectories.py -i input.hdf5 -o output.hdf5

Notes:
    * Trajectories are identified by contiguous sequences of timesteps
      ending at any index where `timeouts` OR `terminals` is True.
    * A trajectory is classified as "timed-out" if `timeouts` is True at
      its final index; such trajectories are removed entirely.
    * All datasets present in the input file are copied over, but with
      the first dimension (time) filtered to keep only the desired
      timesteps.
    * This script loads all datasets into memory, which should be
      acceptable for the default 1M-sample file (a few GB). Adapt to a
      streaming approach if memory becomes an issue.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Remove timeout trajectories from an HDF5 dataset")
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=Path(
            "data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_prepatched.hdf5"
        ),
        help="Path to the source HDF5 file",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_prepatched_no_timeout.hdf5"),
        help="Path for the filtered output file (defaults to <input_dir>/data_prepatched_no_timeout.hdf5)",
    )
    return parser.parse_args()


def compute_trajectory_slices(timeouts: np.ndarray, terminals: np.ndarray) -> List[slice]:
    """Return list of slices, one per trajectory (inclusive of end index)."""
    ends = timeouts | terminals
    end_indices = np.flatnonzero(ends)

    if end_indices.size == 0:
        # Treat entire dataset as single trajectory ending at last index (assumed not timeout)
        return [slice(0, len(timeouts))]

    # Lengths are diff between successive ends (inclusive)
    prev_end = -1
    slices: List[slice] = []
    for end in end_indices:
        slices.append(slice(prev_end + 1, end + 1))
        prev_end = end
    # Ignore trailing samples after last flag (unlikely in CompoSuite)
    return slices


def main() -> None:
    args = parse_args()

    infile = args.input
    outfile = (
        args.output
        if args.output is not None
        else infile.parent / "data_prepatched_no_timeout.hdf5"
    )

    if not infile.is_file():
        sys.exit(f"Input file not found: {infile}")

    # Open input file and load key datasets needed to compute slices
    with h5py.File(infile, "r") as src:
        timeouts = np.asarray(src["timeouts"], dtype=bool).ravel()
        terminals = np.asarray(src["terminals"], dtype=bool).ravel()

        traj_slices = compute_trajectory_slices(timeouts, terminals)

        keep_indices: List[int] = []
        removed_traj = 0
        for sl in traj_slices:
            if timeouts[sl.stop - 1]:
                # Ends with timeout → skip
                removed_traj += 1
                continue
            keep_indices.extend(range(sl.start, sl.stop))

        keep_indices = np.asarray(keep_indices, dtype=np.int64)
        print(
            f"Trajectories total: {len(traj_slices)} | removed (timeout): {removed_traj} | kept: {len(traj_slices) - removed_traj}"
        )
        print(f"Remaining timesteps: {keep_indices.size} (out of {len(timeouts)})")

        # Create output file
        if outfile.exists():
            print(f"Overwriting existing file: {outfile}")
            outfile.unlink()
        with h5py.File(outfile, "w") as dst:
            # Copy all datasets, filtering along axis 0 where shape[0] matches time dimension
            for name, dset in src.items():
                data = dset[:]
                if data.shape[0] == len(timeouts):
                    data = data[keep_indices]
                dst.create_dataset(name, data=data, compression="gzip")

            # Copy attributes
            for key, val in src.attrs.items():
                dst.attrs[key] = val

    print(f"Filtered dataset saved to: {outfile}")


if __name__ == "__main__":
    main() 