#!/usr/bin/env python
"""Analyze CompoSuite state vectors stored in a goal-bank pickle.

1. For the first task in the pickle (or a user-specified task), print a table
   showing exactly which slice of the flattened vector corresponds to each
   observation-dict key.
2. Compute the Euclidean distance between the *object* position and the *goal*
   (visual) position for every saved state-vector in the pickle and report
   summary statistics.

Example
-------
python analyze_composuite_state_vectors.py \
    --pkl_path data/composuite_goals/train_goals.pkl
"""
from __future__ import annotations

import argparse
import os
import pickle
import re
from typing import Dict, List, Tuple

import numpy as np

# Attempt to import composuite (look for local checkout first)
import sys, pathlib
root = pathlib.Path(__file__).resolve().parent
if (root / "CompoSuite").exists():
    sys.path.insert(0, str(root / "CompoSuite"))
import composuite  # type: ignore

# -----------------------------------------------------------------------------
# Helpers ----------------------------------------------------------------------
# -----------------------------------------------------------------------------

FlattenMapping = List[Tuple[str, slice, Tuple[int, ...]]]

def flatten_state(obs: Dict[str, np.ndarray]) -> np.ndarray:
    """Return 1-D float32 array (same ordering used by generator)."""
    return np.concatenate([obs[k].ravel() for k in sorted(obs.keys())]).astype(np.float32)


def compute_mapping(obs: Dict[str, np.ndarray]) -> FlattenMapping:
    """Return mapping from dict keys to slices in flattened vector."""
    mapping: FlattenMapping = []
    offset = 0
    for k in sorted(obs.keys()):
        size = obs[k].size
        mapping.append((k, slice(offset, offset + size), obs[k].shape))
        offset += size
    return mapping


def detect_position_keys(keys: List[str]) -> Tuple[str | None, str | None]:
    """Best-effort heuristic to guess object and goal position keys."""
    obj_key = None
    goal_key = None
    for k in keys:
        kl = k.lower()
        if obj_key is None and re.search(r"object.*pos|obj_pos", kl):
            obj_key = k
        if goal_key is None and re.search(r"goal.*pos|goal_pos", kl):
            goal_key = k
    return obj_key, goal_key


# -----------------------------------------------------------------------------
# Main -------------------------------------------------------------------------
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pkl_path", type=str, required=True,
                        help="Path to *goals.pkl* produced by generate_composuite_goals.py")
    parser.add_argument("--task_key", type=str, default=None,
                        help="Optional specific <Robot>_<Obj>_<Obstacle>_<Task> to analyse (default: first in file)")
    args = parser.parse_args()

    if not os.path.isfile(args.pkl_path):
        raise FileNotFoundError(args.pkl_path)

    with open(args.pkl_path, "rb") as f:
        goal_bank: Dict[str, Dict[str, np.ndarray]] = pickle.load(f)

    if not goal_bank:
        raise RuntimeError("Goal bank is empty!")

    # Choose task to inspect mapping
    inspect_key = args.task_key or next(iter(goal_bank.keys()))

    if inspect_key not in goal_bank:
        raise KeyError(f"{inspect_key} not found in goal bank")

    # ------------------------------------------------------------------
    # Build mapping via real env ---------------------------------------
    # ------------------------------------------------------------------
    robot, obj, obstacle, objective = inspect_key.split("_", 3)

    env = composuite.env.main.make(
        robot=robot,
        obj=obj,
        obstacle=obstacle,
        task=objective,
        controller="osc_pose",
        use_task_id_obs=True,
        env_horizon=500,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=False,
    )
    # If this is a GymWrapper, env.reset() returns a flattened array.
    # Instead, access the underlying robosuite environment to obtain the dict.
    base_env = env.env if hasattr(env, "env") else env
    obs_dict = env.reset()
    mapping = compute_mapping(obs_dict)
    env.close()

    print("===== State-vector mapping for task:", inspect_key, "=====")
    for k, sl, shape in mapping:
        print(f"{k:30s} -> slice({sl.start:4d}, {sl.stop:4d})  shape={shape}")
    total_len = mapping[-1][1].stop if mapping else 0
    print(f"Total flattened length: {total_len}\n")

    # Try to guess position keys
    keys = [k for k, _, _ in mapping]
    # Heuristic: prefer exact matches for common names
    obj_key = goal_key = None
    if "object-state" in keys:
        obj_key = "object-state"
    if "goal-state" in keys:
        goal_key = "goal-state"
    if obj_key is None or goal_key is None:
        obj_key_alt, goal_key_alt = detect_position_keys(keys)
        obj_key = obj_key or obj_key_alt
        goal_key = goal_key or goal_key_alt
    if obj_key is None or goal_key is None:
        print("[WARN] Unable to automatically detect object/goal position keys.")
        print("      Please inspect the mapping above and rerun specifying --task_key if needed.")
        return
    print(f"Using '{obj_key}' as object position and '{goal_key}' as goal position.\n")

    obj_slice = next(sl for k, sl, _ in mapping if k == obj_key)
    goal_slice = next(sl for k, sl, _ in mapping if k == goal_key)

    # We assume first 3 numbers in each correspond to XYZ position
    obj_xyz_slice = slice(obj_slice.start, obj_slice.start + 3)
    goal_xyz_slice = slice(goal_slice.start, goal_slice.start + 3)

    # ------------------------------------------------------------------
    # Compute distances over goal vectors ------------------------------
    # ------------------------------------------------------------------
    distances: List[float] = []
    for entry in goal_bank.values():
        vec = entry.get("state", None)
        if vec is None:
            vec = entry.get("goal_state", None)  # backwards-compat
        if vec is None:
            continue
        # vec may be stored as list or already flattened
        v = np.asarray(vec).ravel()
        if len(v) < max(goal_xyz_slice.stop, obj_xyz_slice.stop):
            print("[WARN] vector shorter than expected; skipping one entry")
            continue
        d = np.linalg.norm(v[obj_xyz_slice] - v[goal_xyz_slice])
        distances.append(float(d))

    if distances:
        arr = np.asarray(distances)
        print("Distance statistics for", len(arr), "state vectors in", args.pkl_path)
        print("  mean  :", arr.mean())
        print("  median:", np.median(arr))
        print("  min   :", arr.min())
        print("  max   :", arr.max())
    else:
        print("No distances computed (probably key detection failed).")


if __name__ == "__main__":
    main() 