#!/usr/bin/env python3
"""Utility to dump the contents of a CompoSuite offline *data.hdf5* file.

Example:
    python scripts/dump_hdf5_to_txt.py \
        --hdf5 data/expert-iiwa-offline-comp-data/IIWA_box_None_lift/data.hdf5 \
        --out dump.txt

The script writes a readable summary of every dataset stored in the HDF5 file
(including their shapes and dtypes) followed by their *numerical contents* to
`dump.txt`.  Large arrays are truncated to the first N rows/columns to avoid
unwieldy output – adjust `--max_rows` / `--max_cols` if needed.
"""

from __future__ import annotations

import argparse
import os
from typing import Sequence

import h5py
import numpy as np


def _format_array(arr: np.ndarray, max_rows: int, max_cols: int) -> str:
    """Return a nicely-formatted string representation of *arr*.

    Large arrays are truncated to at most (*max_rows*, *max_cols*) elements.
    """
    # Ensure 2-D view for consistent formatting.
    if arr.ndim == 1:
        arr_view = arr.reshape(-1, 1)
    else:
        arr_view = arr

    rows, cols = arr_view.shape[0], arr_view.shape[1]
    rows_to_show = min(rows, max_rows)
    cols_to_show = min(cols, max_cols)

    preview = arr_view[:rows_to_show, :cols_to_show]
    with np.printoptions(precision=5, linewidth=120, suppress=True):
        body = np.array2string(preview, separator=", ")

    suffix = ""
    if rows > rows_to_show or cols > cols_to_show:
        suffix = f"\n... (truncated array: full shape = {arr.shape})"

    return body + suffix


def dump_hdf5(hdf5_path: str, out_path: str, max_rows: int, max_cols: int):
    if not os.path.isfile(hdf5_path):
        raise FileNotFoundError(f"HDF5 file not found: {hdf5_path}")

    with h5py.File(hdf5_path, "r") as f, open(out_path, "w") as out:
        out.write(f"# Dump of {hdf5_path}\n\n")
        for key in sorted(f.keys()):
            data = f[key][:]
            out.write(f"Dataset: {key}\n")
            out.write(f"  shape: {data.shape}\n")
            out.write(f"  dtype: {data.dtype}\n")
            out.write(_format_array(data, max_rows, max_cols))
            out.write("\n\n")
    print(f"Wrote dump to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", required=True, help="Path to data.hdf5 file.")
    parser.add_argument("--out", default="dump.txt", help="Output txt file.")
    parser.add_argument("--max_rows", type=int, default=20, help="Max rows per array to write.")
    parser.add_argument("--max_cols", type=int, default=20, help="Max columns per array to write.")
    args = parser.parse_args()

    dump_hdf5(args.hdf5, args.out, args.max_rows, args.max_cols) 