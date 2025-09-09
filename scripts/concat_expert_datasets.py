#!/usr/bin/env python3
"""Concatenate two CompoSuite expert offline datasets end-to-end.

Each input HDF5 file is expected to contain the standard datasets:
``observations``, ``actions``, ``rewards``, ``terminals``, ``timeouts``,
``successes``.  The script appends the second file after the first along the
first (trajectory-time) axis, creating a new output file that preserves
all trajectories in order.

Usage
-----
```bash
python scripts/concat_expert_datasets.py \
    --in1 data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_prepatched.hdf5 \
    --in2 data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_patched.hdf5 \
    --out data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_cat.hdf5
```
"""
from __future__ import annotations

import argparse
import os
from typing import Any, List

import h5py
import numpy as np


DATASET_NAMES: List[str] = [
    "observations",
    "actions",
    "rewards",
    "terminals",
    "timeouts",
    "successes",
]


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _dset_meta(file: h5py.File, name: str) -> dict[str, Any]:
    """Return presence/shape/dtype information for *name* inside *file*."""
    if name in file:
        d = file[name]
        return {
            "present": True,
            "shape": d.shape,
            "dtype": str(d.dtype),
        }
    return {"present": False, "shape": None, "dtype": None}


# Retain attribute copying functionality (accidentally removed earlier)


def _copy_attrs(src_obj: h5py.Dataset | h5py.File, dst_obj: h5py.Dataset | h5py.File):
    """Copy all HDF5 attributes from *src_obj* to *dst_obj*."""
    for k, v in src_obj.attrs.items():
        dst_obj.attrs[k] = v


# -----------------------------------------------------------------------------
# Implementation
# -----------------------------------------------------------------------------

def concat_hdf5(in1: str, in2: str, out_path: str, *, batch_size: int = 50_000, skip_missing: bool = False):
    if os.path.abspath(in1) == os.path.abspath(out_path) or os.path.abspath(in2) == os.path.abspath(out_path):
        raise ValueError("Output file path must differ from both input paths")

    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with h5py.File(in1, "r", libver="latest") as f1, \
            h5py.File(in2, "r", libver="latest") as f2, \
            h5py.File(out_path, "w", libver="latest") as fout:

        # Copy root-level attributes from first file.
        _copy_attrs(f1, fout)

        for dset_name in DATASET_NAMES:
            meta1 = _dset_meta(f1, dset_name)
            meta2 = _dset_meta(f2, dset_name)

            # ------------------------ Presence check -------------------------
            if not meta1["present"] or not meta2["present"]:
                print("\n*** Dataset presence mismatch detected ***")
                print(f"Dataset: '{dset_name}'")
                print(f"  {os.path.basename(in1)} -> present={meta1['present']}")
                print(f"  {os.path.basename(in2)} -> present={meta2['present']}")

                if skip_missing:
                    print(f"[warn] Skipping dataset '{dset_name}' due to missing entry.")
                    continue
                else:
                    raise KeyError(
                        f"Dataset '{dset_name}' missing: {in1 if not meta1['present'] else in2}")

            d1 = f1[dset_name]
            d2 = f2[dset_name]

            if d1.shape[1:] != d2.shape[1:] or d1.dtype != d2.dtype:
                print("\n*** Dataset incompatibility detected ***")
                print(f"Dataset: '{dset_name}'")
                print(
                    f"  {os.path.basename(in1)} -> shape={d1.shape} dtype={d1.dtype}")
                print(
                    f"  {os.path.basename(in2)} -> shape={d2.shape} dtype={d2.dtype}")

                raise ValueError(
                    f"Dataset '{dset_name}' incompatible between input files (see details above)")

            total_rows = d1.shape[0] + d2.shape[0]

            creation_args: dict[str, Any] = {
                "shape": (total_rows, *d1.shape[1:]),
                "dtype": d1.dtype,
                "chunks": d1.chunks,
                "compression": d1.compression,
                "compression_opts": d1.compression_opts,
                "shuffle": d1.shuffle,
                "fletcher32": d1.fletcher32,
            }
            creation_args = {k: v for k, v in creation_args.items() if v is not None}
            d_out = fout.create_dataset(dset_name, **creation_args)
            _copy_attrs(d1, d_out)

            # --- copy from first file ---
            for start in range(0, d1.shape[0], batch_size):
                end = min(start + batch_size, d1.shape[0])
                d_out[start:end] = d1[start:end]

            # --- copy from second file ---
            offset = d1.shape[0]
            for start in range(0, d2.shape[0], batch_size):
                end = min(start + batch_size, d2.shape[0])
                d_out[offset + start: offset + end] = d2[start:end]

            print(f"Concatenated dataset '{dset_name}': {d1.shape[0]} + {d2.shape[0]} → {total_rows}")

        print(f"Wrote concatenated file to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Concatenate two CompoSuite expert HDF5 datasets.")
    parser.add_argument("--in1", required=True, help="First input HDF5 file")
    parser.add_argument("--in2", required=True, help="Second input HDF5 file")
    parser.add_argument("--out", required=True, help="Output concatenated HDF5 file")
    parser.add_argument("--batch-size", type=int, default=50_000,
                        help="Rows to copy per batch (default: 50000)")
    parser.add_argument("--skip-missing", action="store_true",
                        help="Skip datasets that are not present in both input files instead of raising an error.")
    args = parser.parse_args()

    concat_hdf5(args.in1, args.in2, args.out, batch_size=args.batch_size, skip_missing=args.skip_missing) 