#!/usr/bin/env python
"""Extract and save CompoSuite goal thumbnails.

Usage:
  python save_goal_images.py \
      --pkl_path data/composuite_goals/train_goals.pkl \
      --output_dir data/composuite_goals/train_goal_images

The script expects the pickled file to be a dictionary mapping a task name to a
sub-dictionary with an "image" key containing a flattened RGB image
(`np.uint8`, shape = (H * W * 3,)).  The image is reshaped automatically using
`H = W = int(np.sqrt(len(arr) / 3))` and then saved as PNG using the task name
(e.g. ``MyRobot_MyTask.png``).
"""
from __future__ import annotations

import argparse
import os
import pickle
import math
from typing import Dict

import numpy as np
from PIL import Image


def save_goal_images(pkl_path: str, output_dir: str) -> None:
    """Load `pkl_path` and save each goal image as a PNG in `output_dir`."""
    # ---------------------------------------------------------------------
    if not os.path.isfile(pkl_path):
        raise FileNotFoundError(f"Could not find pkl file at {pkl_path}")

    os.makedirs(output_dir, exist_ok=True)

    # ---------------------------------------------------------------------
    with open(pkl_path, "rb") as f:
        goal_bank: Dict[str, Dict[str, np.ndarray]] = pickle.load(f)

    if not goal_bank:
        raise ValueError(f"No goals found in {pkl_path}")

    for task_key, goal_data in goal_bank.items():
        # -----------------------------------------------------------------
        img_flat = goal_data.get("image")
        if img_flat is None:
            print(f"[WARN] No 'image' key for task {task_key}; skipping.")
            continue

        # Ensure np.ndarray of type uint8.
        img_flat = np.asarray(img_flat, dtype=np.uint8).ravel()

        # Deduce side length assuming square RGB image.
        num_pixels = img_flat.size // 3
        side_len = int(math.sqrt(num_pixels))
        if side_len * side_len * 3 != img_flat.size:
            raise ValueError(
                f"Unexpected flattened size {img_flat.size} for task {task_key}; "
                "cannot reshape into square RGB image."
            )

        img = img_flat.reshape((side_len, side_len, 3))

        # -----------------------------------------------------------------
        out_path = os.path.join(output_dir, f"{task_key}.png")
        Image.fromarray(img).save(out_path)
        print(f"Saved {out_path}")

    print(f"Finished saving {len(goal_bank)} goal images to {output_dir}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pkl_path",
        type=str,
        default="data/composuite_goals/train_goals.pkl",
        help="Path to pickled goal dictionary (train_goals.pkl).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/composuite_goals/train_goal_images",
        help="Directory to store extracted PNGs.",
    )

    args = parser.parse_args()
    save_goal_images(args.pkl_path, args.output_dir)


if __name__ == "__main__":
    main() 