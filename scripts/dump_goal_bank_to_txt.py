#!/usr/bin/env python3
"""Dump a goal-bank `.pkl` file (as produced by extract_success_end_states.py
or generate_composuite_goals.py) to a plain-text file for inspection.

Example:
  python scripts/dump_goal_bank_to_txt.py \
      --pkl data/composuite_extracted_goals/train_goals.pkl \
      --out dump.txt
"""
from __future__ import annotations

import argparse
import os
import pickle
import numpy as np


def _format_vec(vec: np.ndarray, max_elems: int = 100) -> str:
    if vec.ndim != 1:
        vec = vec.ravel()
    elems = ', '.join(f"{x:.4f}" for x in vec[:max_elems])
    if vec.size > max_elems:
        elems += ', ...'
    return f"[{elems}] (len={vec.size})"


def dump_goal_bank(pkl_path: str, out_path: str):
    with open(pkl_path, 'rb') as f:
        bank = pickle.load(f)

    with open(out_path, 'w') as out:
        out.write(f"# Dump of {pkl_path}\n\n")
        for task_key in sorted(bank.keys()):
            entry = bank[task_key]
            out.write(f"Task: {task_key}\n")
            # Single representative goal
            if 'state' in entry:
                out.write("  state:  ")
                out.write(_format_vec(np.asarray(entry['state'])))
                out.write("\n")
            # Optional bank
            if 'state_bank' in entry:
                arr = np.asarray(entry['state_bank'])
                out.write(f"  state_bank: shape={arr.shape}\n")
                for idx, vec in enumerate(arr):
                    out.write(f"    [{idx:4d}] ")
                    out.write(_format_vec(vec))
                    out.write("\n")
            out.write("\n")
    print(f"Wrote dump to {out_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--pkl', required=True, help='Path to goal bank .pkl file')
    parser.add_argument('--out', default='goal_bank_dump.txt', help='Output txt file')
    args = parser.parse_args()

    # Ensure output directory exists
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    dump_goal_bank(args.pkl, args.out) 