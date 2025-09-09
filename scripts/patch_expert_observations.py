#!/usr/bin/env python3
"""Patch the observation vectors of a CompoSuite expert dataset.

This script reads an input HDF5 file that follows the CompoSuite offline
format (observations, actions, rewards, terminals, timeouts, infos) and
creates a *new* HDF5 file where every observation vector has been
modified as follows:

1. Set indices 0..2   (inclusive)   to 0.
2. Copy indices 82..84 (source) into indices 7..9  (target).
3. Copy indices 28..30 (source) into indices 42..44 (target).

All other datasets (actions, rewards, ...) are copied verbatim.

Example usage
-------------

```bash
python scripts/patch_expert_observations.py \
    --in  data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_prepatched.hdf5 \
    --out data/expert-iiwa-offline-comp-data/IIWA_Box_None_Push/data_patched.hdf5
```
"""
from __future__ import annotations

import argparse
import os
from typing import Any

import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R


def obj_to_eef_quat_batch(obj_q_xyzw: np.ndarray,
                          eef_q_xyzw: np.ndarray) -> np.ndarray:
    """
    Vectorised variant of `obj_to_eef_quat`.

    Parameters
    ----------
    obj_q_xyzw : (N, 4) array
        Object quaternions in [x, y, z, w] order.
    eef_q_xyzw : (N, 4) array
        End-effector quaternions in [x, y, z, w] order.

    Returns
    -------
    (N, 4) array
        Relative quaternions (object → EEF) in [x, y, z, w] order,
        unit-length and with w ≥ 0.
    """
    r_rel = R.from_quat(obj_q_xyzw) * R.from_quat(eef_q_xyzw).inv()
    q_rel = r_rel.as_quat()                       # shape (N, 4)

    # canonical sign: make w ≥ 0
    neg = q_rel[:, 3] < 0            # boolean mask
    q_rel[neg] *= -1.0

    # normalise (numerical guard)
    q_rel /= np.linalg.norm(q_rel, axis=1, keepdims=True)
    return q_rel

def _patch_block(block: np.ndarray):
    """Apply in-place modifications to a slice of the observation array."""
    # 1. Set obj_pos to 0
    block[:, 0:3] = 0.0

    # 2. Set obj_to_eef_pos to robot0_eef_pos
    block[:, 7:10] = block[:, 82:85]

    # 3. Set obj_to_goal to goal_pos
    block[:, 42:45] = block[:, 28:31]

    # 4. Set obj_quat to robot0_eef_quat
    block[:, 3:7] = [0.0, 0.0, 0.0, 1.0]

    # 5. Set obj_to_eef_quat to obj_to_eef_quat(obj_quat, robot0_eef_quat)
    block[:, 10:14] = obj_to_eef_quat_batch(block[:, 3:7], block[:, 85:89])

def patch_hdf5(in_path: str, out_path: str, batch_size: int = 50_000):
    """Create a patched copy of *in_path* at *out_path*.

    Only the ``observations`` dataset is modified; everything else is
    copied as-is.  Processing happens in batches to keep memory use low.
    """
    if os.path.abspath(in_path) == os.path.abspath(out_path):
        raise ValueError("Output file must be different from input file")

    # Ensure output directory exists.
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with h5py.File(in_path, "r", libver="latest") as src, \
            h5py.File(out_path, "w", libver="latest") as dst:

        # ------------------------------------------------------------------
        # Copy every top-level object *except* the observations dataset.
        # ------------------------------------------------------------------
        for name, obj in src.items():
            if name != "observations":
                src.copy(obj, dst, name=name)

        obs_in = src["observations"]
        shape: tuple[int, ...] = obs_in.shape
        dtype: Any = obs_in.dtype

        # Create destination dataset.  Reuse chunking/compression settings
        # when available to keep file size reasonable.
        creation_args = {
            "shape": shape,
            "dtype": dtype,
            "chunks": obs_in.chunks,
            "compression": obs_in.compression,
            "compression_opts": obs_in.compression_opts,
            "shuffle": obs_in.shuffle,
            "fletcher32": obs_in.fletcher32,
        }
        # h5py complains if any of these are None; strip them out first.
        creation_args = {k: v for k, v in creation_args.items() if v is not None}
        obs_out = dst.create_dataset("observations", **creation_args)

        # Copy dataset-level attributes
        for k, v in obs_in.attrs.items():
            obs_out.attrs[k] = v

        # ------------------------------------------------------------------
        # Process in batches
        # ------------------------------------------------------------------
        total_rows = shape[0]
        for start in range(0, total_rows, batch_size):
            end = min(start + batch_size, total_rows)
            block = obs_in[start:end].astype(np.float32, copy=True)  # copy to RAM
            _patch_block(block)
            obs_out[start:end] = block

            # Simple progress indicator (prints every ~10 batches)
            if ((start // batch_size) % 10) == 0:
                print(f"Processed rows {start:,}–{end:,} / {total_rows:,}")

        print(f"Patched observations written to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Patch CompoSuite observations and write to a new HDF5 file.")
    parser.add_argument("--in", dest="in_path", required=True, help="Input HDF5 file")
    parser.add_argument("--out", dest="out_path", required=True, help="Output HDF5 file")
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=50_000,
                        help="Number of rows to process at once (default: 50000)")
    args = parser.parse_args()

    patch_hdf5(args.in_path, args.out_path, batch_size=args.batch_size) 