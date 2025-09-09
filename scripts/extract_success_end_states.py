#!/usr/bin/env python3
"""Extract successful end-state observations from CompoSuite offline datasets.

This utility can operate in two modes:
  1. Explicit list of ``--hdf5`` paths.
  2. A root directory ``--root`` under which each sub-folder is expected to
     contain a ``data.hdf5``.  When --root is given the script iterates over all
     immediate sub-directories but only keeps those whose index satisfies
     (idx % 2 == 0) – i.e. every other folder.

For every qualifying HDF5 file we identify *successful* states defined as the
first observation in an episode where ``mean(abs(obs[42:45])) < 0.01``.  All
such observations are stored in a single pickle file with structure::

    {
      "<task_key>": {
          "state":       <93-dim vector>,    # representative sample
          "state_bank":  <N×93 float32>,     # all successful states
      },
      ...
    }

The *task_key* is simply the parent directory name of each ``data.hdf5`` – this
matches the naming convention expected by env_utils.py.
"""
from __future__ import annotations

import argparse
import os
import pickle
from typing import Tuple, List

import h5py
import numpy as np

# --------------------------------------------------------------------------- #
# Helper – success criterion
# --------------------------------------------------------------------------- #

def _extract_success_observations(hdf5_path: str) -> Tuple[np.ndarray, int]:
    """Return successful end-state observations and total number of steps."""
    with h5py.File(hdf5_path, "r") as f:
        observations = f["observations"][:]
        rewards = f["rewards"][:].squeeze()
        timeouts = f["timeouts"][:].squeeze().astype(bool)
        terminals = f["terminals"][:].squeeze().astype(bool)

    episode_ends = np.logical_or(timeouts, terminals)
    success_indices: List[int] = []
    seen_success = False

    for idx in range(observations.shape[0]):
        if not seen_success and rewards[idx] == 1:
            success_indices.append(idx)
            seen_success = True
        if episode_ends[idx]:
            seen_success = False

    if success_indices:
        success_obs = observations[success_indices].astype(np.float32)
    else:
        success_obs = np.empty((0, observations.shape[1]), dtype=np.float32)

    return success_obs, observations.shape[0]


# --------------------------------------------------------------------------- #
# Main CLI
# --------------------------------------------------------------------------- #

def _match_filters(name: str, robot: str | None, obj: str | None,
                   obstacle: str | None, tasks: set[str] | None) -> bool:
    """Return True if folder name matches the provided filters."""
    parts = name.split("_", 3)
    if len(parts) != 4:
        return False
    r, o, ob, t = parts
    return ((robot is None or r == robot) and
            (obj is None or o == obj) and
            (obstacle is None or ob == obstacle) and
            (tasks is None or t in tasks))


def _gather_hdf5_paths(root: str,
                       robot: str | None,
                       obj: str | None,
                       obstacle: str | None,
                       tasks: set[str] | None,
                       sample_blocks: bool = True) -> List[str]:
    """Return list of HDF5 paths under *root* matching the filters.

    When *sample_blocks* is True (default) we mimic the original behaviour of
    selecting **2 folders out of every 4**.  When False we return **all**
    matching folders – this is required when we already know which ones belong
    to the training-set and want the full distribution for evaluation.
    """

    rng = np.random.RandomState(0)  # deterministic sampling
    subdirs_all = sorted(
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d)) and _match_filters(d, robot, obj, obstacle, tasks)
    )

    if not sample_blocks:
        blocks_to_use = subdirs_all
    else:
        # Sample 2 out of every consecutive block of 4.
        blocks_to_use = []
        for i in range(0, len(subdirs_all), 4):
            block = subdirs_all[i:i + 4]
            if not block:
                continue
            k = min(2, len(block))
            chosen = rng.choice(block, size=k, replace=False)
            blocks_to_use.extend(chosen)

    paths: List[str] = []
    for d in blocks_to_use:
        cand = os.path.join(root, d, "data.hdf5")
        if os.path.isfile(cand):
            paths.append(cand)
        else:
            print(f"[extract] Warning: data.hdf5 missing in {d}; skipping.")

    return paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdf5", action="append",
                        help="Explicit path(s) to data.hdf5 file(s). May be repeated.")
    parser.add_argument("--root", metavar="DIR",
                        help="Dataset root containing task sub-folders.")
    parser.add_argument("--robot", help="Restrict to a specific robot name (e.g. IIWA).")
    parser.add_argument("--object", dest="obj", help="Restrict to a specific object name.")
    parser.add_argument("--obstacle", help="Restrict to a specific obstacle name.")
    parser.add_argument("--task", action="append",
                        help="Restrict to one or more tasks (e.g. --task Push --task Trashcan).")
    parser.add_argument("--train_goals", help="Existing train_goals.pkl; used to tag membership in training set.")
    parser.add_argument("--all_blocks", action="store_true",
                        help="Use all matching blocks (disable the 2-out-of-4 sampling).")
    parser.add_argument("--out", default="train_goals.pkl",
                        help="Output pickle filename.")
    args = parser.parse_args()

    hdf5_paths: List[str] = []
    if args.root:
        if not os.path.isdir(args.root):
            parser.error(f"--root directory not found: {args.root}")
        # Default behaviour mimics original sampling (2 out of every 4).  We
        # disable this when either --all_blocks is given OR we are tagging with
        # an existing train set (because the latter requires full coverage).
        sample_blocks = (not args.all_blocks) and (args.train_goals is None)

        tasks_set: set[str] | None = set(args.task) if args.task else None

        hdf5_paths.extend(_gather_hdf5_paths(args.root, args.robot, args.obj, args.obstacle, tasks_set, sample_blocks=sample_blocks))

    if args.hdf5:
        hdf5_paths.extend(args.hdf5)

    if not hdf5_paths:
        parser.error("No HDF5 files provided via --hdf5 or discovered via --root.")

    # Deduplicate while preserving order.
    seen = set()
    hdf5_paths = [p for p in hdf5_paths if not (p in seen or seen.add(p))]

    goal_bank = {}
    grand_total = grand_success = 0

    # ------------------------------------------------------------
    # Collect keys present in the *existing* training set (optional).
    # ------------------------------------------------------------
    train_keys: set[str] = set()
    if args.train_goals and os.path.isfile(args.train_goals):
        with open(args.train_goals, "rb") as f:
            try:
                train_keys = set(pickle.load(f).keys())  # type: ignore[arg-type]
            except Exception as err:
                print(f"[extract] Warning: could not read --train_goals ({err}). Ignoring.")

    for path in hdf5_paths:
        if not os.path.isfile(path):
            print(f"[extract] Warning: missing file – {path}; skipping.")
            continue
        successes, total = _extract_success_observations(path)
        grand_total += total
        grand_success += successes.shape[0]

        task_key = os.path.basename(os.path.dirname(path))

        if successes.size == 0:
            print(f"[{task_key}] 0 successes → skipping task.")
            continue

        goal_bank[task_key] = {
            "state": successes[0],
            "state_bank": successes,
            "in_train_set": task_key in train_keys,
        }

        print(f"[{task_key}] {successes.shape[0]} successes out of {total} steps.")

    # Auto-generate output filename when --out not provided.
    if args.out == "train_goals.pkl":
        task_suffix = "allTasks"
        if args.task:
            task_suffix = "+".join(sorted(set(args.task)))
        suffix_parts = [args.robot or "allRobots", args.obj or "allObjects",
                        args.obstacle or "allObstacles", task_suffix]
        suffix = "_".join(suffix_parts)
        args.out = f"train_goals_{suffix}.pkl"

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(args.out, "wb") as f:
        pickle.dump(goal_bank, f)

    print(f"\nAggregated {grand_success} successes from {len(goal_bank)} tasks.\n"
          f"Wrote goal bank to {args.out}.")


if __name__ == "__main__":
    main() 