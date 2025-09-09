#!/usr/bin/env python
"""Contrastive RL – evaluation utility.

Usage (example):
    python -m contrastive_rl.eval_program \
        --checkpoint /exp/run42/learner \
        --goal_pkl data/composuite_extracted_goals/train_goals.pkl \
        --episodes 100 \
        --out_csv eval_results.csv

The script loads `policy_params` from an Acme/Launchpad learner checkpoint,
creates a *separate* CompoSuite environment for every task key present in the
provided goal-bank, runs `episodes` roll-outs, then writes a CSV containing
success-rates / average returns / episode length per goal.

It reuses existing code components (network factory, success observer, etc.)
so the collected metrics match those produced during training.
"""
from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import jax
import numpy as np
from flax.training import checkpoints

# Standard library
import os

import acme.utils as acme_utils

# -----------------------------------------------------------------------------
# Local project imports (all live in the same package).
# -----------------------------------------------------------------------------
from contrastive import networks as contrastive_networks  # type: ignore
from contrastive import utils as contrastive_utils  # SuccessObserver, etc.
from acme import specs as acme_specs  # for typing
from acme.wrappers import gym_wrapper
# Optional TensorFlow helper (present only in some Acme versions).
try:
    from acme.utils import tf_utils as acme_tf_utils  # type: ignore
except ImportError:  # pragma: no cover – older Acme versions.
    acme_tf_utils = None  # type: ignore

import logging
logging.getLogger().setLevel(logging.ERROR)   # or WARNING

# -----------------------------------------------------------------------------
# Helper functions
# -----------------------------------------------------------------------------

def _flatten_np(x):
    """Flatten dict/array observations to 1-D float32."""
    if isinstance(x, dict):
        return np.concatenate([_flatten_np(v) for _, v in sorted(x.items())])
    return np.asarray(x, dtype=np.float32).ravel()


def _task_key_to_tuple(key: str) -> Tuple[str, str, str, str]:
    """'IIWA_box_None_push' → ('IIWA','box','None','push')."""
    return tuple(key.split("_", 3))  # type: ignore[return-value]


# -----------------------------------------------------------------------------
# Fixed-goal CompoSuite wrapper
# -----------------------------------------------------------------------------
class FixedGoalCompoSuiteEnv:
    """Goal-conditioned **state** observation wrapper for a *single* task.

    Observation = concat(current_state, goal_state).
    """

    def __init__(self, task_key: str, goal_pool: np.ndarray, record_video: bool = False, video_subdir: str = ""):
        # Import composuite lazily so that users can import this module on
        # machines without MuJoCo as long as they do not actually *instantiate*
        # the environment.
        import composuite  # noqa: WPS433 – local import (intentional).

        r, obj, obstacle, task = _task_key_to_tuple(task_key)
        base_env = composuite.make(
            r,
            obj,
            obstacle,
            task,
            controller="joint",
            use_task_id_obs=True,
            use_camera_obs=False,
            has_renderer=False,
            has_offscreen_renderer=True,
            ignore_done=False,
        )

        # Optionally wrap with video recorder identical to training logic.
        self._env = base_env

        if record_video:
            from pathlib import Path
            from gym.wrappers.compatibility import EnvCompatibility
            try:
                from gym.wrappers import RecordVideo
                from env_utils import StepAPIBackCompat  # type: ignore

                # ------------------------------------------------------------------
                # Provide a robust RGB-array render identical to training wrappers.
                # ------------------------------------------------------------------

                def _safe_render(mode="rgb_array", camera="frontview"):
                    if mode != "rgb_array":
                        raise NotImplementedError
                    img = base_env.sim.render(128, 128, camera_name=camera)
                    return img[::-1]

                base_env.render = _safe_render  # type: ignore[assignment]

                # Prepare metadata expected by RecordVideo.
                base_env.metadata = {"render_modes": ["rgb_array"], "render.modes": ["rgb_array"]}

                video_dir = Path(__file__).resolve().parent / "data" / "videos" / video_subdir
                video_dir.mkdir(parents=True, exist_ok=True)

                env_new_api = EnvCompatibility(base_env, render_mode="rgb_array")

                env_new_api = RecordVideo(
                    env_new_api,
                    str(video_dir),
                    episode_trigger=lambda ep_id: ep_id % 30 == 0,
                    name_prefix=f"{r}_{obj}_{obstacle}_{task}",
                )

                self._env = StepAPIBackCompat(env_new_api)
            except Exception as err:  # pragma: no cover
                print(f"[eval_program] Video logging disabled ({err})")

        # ------------------------------------------------------------------
        # Prepare bookkeeping.
        # ------------------------------------------------------------------
        self._goal_pool = goal_pool.astype(np.float32)
        if self._goal_pool.ndim == 1:
            self._goal_pool = self._goal_pool[None, :]  # shape (1,D)
        self._rng = np.random.RandomState(0)
        self._current_goal: np.ndarray | None = None
        self.action_space = self._env.action_space  # Gym-style API.
        obs_dim = _flatten_np(self._env.reset()).shape[0]
        self._state_dim = obs_dim
        import gym
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim * 2,),
            dtype=np.float32,
        )

    # ------------------------------------------------------------------
    # Gym-like API.
    # ------------------------------------------------------------------
    def reset(self, **kwargs):  # noqa: D401, ANN001 – keep Gym signature.
        # Sample goal uniformly at every episode start (mirrors env_utils).
        idx = self._rng.randint(self._goal_pool.shape[0])
        self._current_goal = self._goal_pool[idx]
        obs = _flatten_np(self._env.reset(**kwargs))
        return np.concatenate([obs, self._current_goal])

    def step(self, action):  # noqa: D401, ANN001 – Gym signature.
        obs, reward, done, info = self._env.step(action)
        assert self._current_goal is not None
        obs = np.concatenate([_flatten_np(obs), self._current_goal])
        return obs, reward, done, info

    def close(self):
        self._env.close()

    # Convenience pass-through for rendering (e.g. videos).
    def render(self, *args, **kwargs):  # noqa: D401, ANN001
        return self._env.render(*args, **kwargs)

    # Property used later when building networks.
    @property
    def state_dim(self) -> int:  # noqa: D401 – trivial accessor.
        return self._state_dim


# -----------------------------------------------------------------------------
# Policy loading helper
# -----------------------------------------------------------------------------

def _load_policy_network(checkpoint_dir: str, env, obs_dim: int):
    """Return `(apply_fn, params)` for the policy found in *checkpoint_dir*.

    The routine mirrors the logic used by Acme´s ``CheckpointingRunner``:

    1. If the supplied path contains a ``learner`` sub-directory (the default
       layout produced by ``CheckpointingRunner``), that directory is used.
    2. We first try Flax checkpoints via ``flax.training.checkpoints``.
       ``CheckpointingRunner`` stores the *entire* learner state (a
       ``TrainingState`` NamedTuple), so we accept both ``dict`` and objects
       with a ``policy_params`` attribute.
    3. If nothing is found we look for ``ckpt-*`` snapshots (older Flax API).
    4. Finally we fall back to TensorFlow checkpoints that Acme´s TF runner
       might have written.
    """

    # ------------------------------------------------------------------
    # Build the networks first – we need the apply_fn regardless of loading.
    # ------------------------------------------------------------------
    dm_env = gym_wrapper.GymWrapper(env)
    env_spec = acme_specs.make_environment_spec(dm_env)

    nets = contrastive_networks.make_networks(
        env_spec,
        obs_dim=obs_dim,
        repr_dim=64,
        repr_norm=False,
        twin_q=True,
        use_image_obs=False,
        hidden_layer_sizes=(1024, 1024),
    )

    # ------------------------------------------------------------------
    # 1. Resolve the actual directory that contains the checkpoints.
    # ------------------------------------------------------------------
    learner_dir = (
        os.path.join(checkpoint_dir, "learner")
        if os.path.isdir(os.path.join(checkpoint_dir, "learner"))
        else checkpoint_dir
    )

    # ------------------------------------------------------------------
    # 1.5  Prefer Orbax/Acme CheckpointManager (used by CheckpointingRunner).
    # ------------------------------------------------------------------
    # Newer Acme versions wrap the learner with ``savers.CheckpointingRunner``
    # which internally relies on *Orbax* to save checkpoints.  These snapshots
    # are **not** readable by ``flax.training.checkpoints`` and therefore the
    # original fallback logic below silently fails when encountering them.
    #
    # We therefore first attempt to load the latest Orbax checkpoint and
    # extract ``policy_params`` from the restored TrainingState.
    params: Any | None = None
    try:
        import orbax.checkpoint as ocp  # type: ignore
        from etils import epath  # type: ignore

        ckpt_manager = ocp.CheckpointManager(epath.Path(learner_dir))
        latest_step = ckpt_manager.latest_step()
        if latest_step is not None:
            ckpt_state = ckpt_manager.restore(latest_step)
            if hasattr(ckpt_state, "policy_params"):
                return nets.policy_network.apply, ckpt_state.policy_params  # type: ignore[attr-defined]
            if isinstance(ckpt_state, dict) and "policy_params" in ckpt_state:
                return nets.policy_network.apply, ckpt_state["policy_params"]
    except Exception:  # pragma: no cover – Orbax unavailable / incompatible
        # Fall back to legacy Flax / TF restore logic below.
        pass

    # ------------------------------------------------------------------
    # 2. Try Flax checkpoints (new API – Acme/JAX default prior to Orbax).
    # ------------------------------------------------------------------
    ckpt = None
    try:
        ckpt = checkpoints.restore_checkpoint(learner_dir, None)
    except Exception:  # pragma: no cover – incompatible file format
        ckpt = None

    # If still nothing, retry with explicit prefix (older Flax naming).
    if ckpt is None:
        try:
            ckpt = checkpoints.restore_checkpoint(learner_dir, None, prefix="ckpt-")
        except Exception:
            ckpt = None

    # Extract parameters if possible.
    params = None
    if ckpt is not None:
        # Newer Acme returns the TrainingState NamedTuple.
        if hasattr(ckpt, "policy_params"):
            params = ckpt.policy_params
        # Older runner may store a dict.
        elif isinstance(ckpt, dict) and "policy_params" in ckpt:
            params = ckpt["policy_params"]
        # Occasionally experiments checkpoint *only* the policy parameter PyTree
        # directly (i.e. without wrapping it in a TrainingState / dict key).
        # In that case we assume the entire checkpoint *is* the params tree.
        elif isinstance(ckpt, dict):
            params = ckpt

    # ------------------------------------------------------------------
    # 3. Fall back to TensorFlow checkpoints (Acme TF-based runner).
    # ------------------------------------------------------------------
    if params is None and acme_tf_utils is not None:
        import tensorflow as tf  # Local import to avoid heavy dependency unless needed.

        state = tf.train.get_checkpoint_state(learner_dir)
        if state and state.model_checkpoint_path:
            reader = tf.train.load_checkpoint(state.model_checkpoint_path)
            params = acme_tf_utils.tree_from_checkpoint(reader)

    # ------------------------------------------------------------------
    # 4. Fallback to custom TF reader if acme_tf_utils is unavailable.
    # ------------------------------------------------------------------
    if params is None:
        try:
            import tensorflow as tf  # Heavy import but only as last resort.

            state = tf.train.get_checkpoint_state(learner_dir)
            if state and state.model_checkpoint_path:
                reader = tf.train.load_checkpoint(state.model_checkpoint_path)

                # Minimal replica of acme.utils.tf_utils.tree_from_checkpoint.
                var_map = reader.get_variable_to_shape_map()
                tree: Dict[str, Any] = {}

                for full_name in var_map:
                    # Skip optimizer slots etc. if present.
                    if full_name.startswith("global_step"):
                        continue

                    parts = full_name.split("/")
                    curr = tree
                    for part in parts[:-1]:
                        curr = curr.setdefault(part, {})  # type: ignore[index]
                    curr[parts[-1]] = reader.get_tensor(full_name)

                # ------------------------------------------------------------------
                # Special handling for pickled PythonState blobs saved via
                # `SaveableAdapter` (used by CheckpointingRunner for Acme
                # Learners).  These blobs are typically stored under a tensor
                # name that ends with `_state` (e.g. `learner/saveable/_state`).
                # The raw tensor contains a pickled TrainingState; unpickle it
                # and extract policy_params.
                # ------------------------------------------------------------------
                try:
                    for key, value in var_map.items():
                        if key.endswith("_state"):
                            blob = reader.get_tensor(key)
                            try:
                                if isinstance(blob, (bytes, bytearray)):
                                    data_bytes = blob
                                else:
                                    # TF may return an ndarray of dtype=object or uint8.
                                    try:
                                        data_bytes = blob.tobytes()
                                    except Exception:
                                        data_bytes = bytes(blob)
                                unpickled = pickle.loads(data_bytes)  # type: ignore[arg-type]
                                if hasattr(unpickled, "policy_params"):
                                    params = unpickled.policy_params
                                    break
                                if isinstance(unpickled, dict) and "policy_params" in unpickled:
                                    params = unpickled["policy_params"]
                                    break
                            except Exception:
                                # Not a pickled TrainingState – continue.
                                pass
                        if params is not None:
                            break
                except Exception:
                    pass

                # Assume policy params live under key 'policy_params'.
                if "policy_params" in tree:
                    params = tree["policy_params"]  # type: ignore[index]
                else:
                    # In some training setups the TrainingState is nested under
                    # an additional leading key (e.g. "training_state" or
                    # "learner_state").  Search one level deeper for the
                    # expected field.
                    for sub in tree.values():
                        if isinstance(sub, dict) and "policy_params" in sub:
                            params = sub["policy_params"]  # type: ignore[index]
                            break
                # Last resort: recursively walk the tree for a key named
                # "policy_params".  CheckpointingRunner wraps the learner under
                # "learner/saveable/...", so the desired key may be nested
                # further down.
                if params is None:
                    stack = [tree]
                    while stack:
                        curr = stack.pop()
                        if not isinstance(curr, dict):
                            continue
                        if "policy_params" in curr:
                            params = curr["policy_params"]  # type: ignore[index]
                            break
                        stack.extend(v for v in curr.values() if isinstance(v, dict))
        except Exception:
            params = None

    if params is None:
        raise FileNotFoundError(
            f"No readable checkpoint with policy params found in {checkpoint_dir} (looked in {learner_dir})."
        )

    return nets.policy_network.apply, params


# -----------------------------------------------------------------------------
# Single-episode roll-out
# -----------------------------------------------------------------------------

def _run_episode(env: FixedGoalCompoSuiteEnv, apply_fn, params, rng_key, max_steps: int):
    """Roll out a single episode using *stochastic* Gaussian sampling."""
    obs = env.reset()
    total_reward = 0.0
    steps = 0
    success = False

    key = rng_key
    while steps < max_steps:
        key, sub = jax.random.split(key)
        dist = apply_fn(params, obs[None, :])  # (1,*) batch dim
        # Sample from the Gaussian (same behaviour as during training).
        action = dist.sample(seed=sub).squeeze()
        obs, reward, done, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        # A rollout is considered successful if EITHER the underlying
        # environment's ``info`` dict explicitly signals it *or* the sparse
        # reward equals 1.0 at any timestep (CompoSuite convention).
        succ_flag = info.get("success", False)
        # Treat a sparse reward of exactly 1.0 as success (CompoSuite convention).
        success = success or succ_flag or (reward == 1.0)
        if done:
            break

    return {
        "return": total_reward,
        "steps": steps,
        "success": int(success),
    }, key


# -----------------------------------------------------------------------------
# Main CLI entry-point
# -----------------------------------------------------------------------------

def main() -> None:  # noqa: D401 – script style.
    parser = argparse.ArgumentParser("Contrastive RL evaluation utility")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the *learner* checkpoint directory.")
    parser.add_argument("--goal_pkl", required=True,
                        help="train_goals.pkl containing task keys → goal states.")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Episodes per goal/task.")
    parser.add_argument("--max_steps", type=int, default=500,
                        help="Step-limit per episode (overrides env default).")
    parser.add_argument("--out_csv", default="eval_results.csv",
                        help="Where to write aggregated CSV results.")
    parser.add_argument("--video_subdir", default="", help="Optional sub-directory name inside data/videos for storing evaluation videos.")
    parser.add_argument("--train_goals", help="Optional separate pkl whose keys mark the training set. Ignored when the main goal_pkl already contains 'in_train_set' tags.")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load goal bank.
    # ------------------------------------------------------------------
    with open(args.goal_pkl, "rb") as f:
        goal_bank: Dict[str, Dict[str, Any]] = pickle.load(f)

    # Load training-set keys for annotation.
    train_keys: set[str] = set()
    if args.train_goals:
        try:
            with open(args.train_goals, "rb") as f:
                train_keys = set(pickle.load(f).keys())  # type: ignore[arg-type]
        except Exception as err:
            print(f"[eval_program] Warning: could not read --train_goals ({err}). Proceeding without tags.")

    out_path = Path(args.out_csv).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Open CSV and write header.
    with out_path.open("w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["task_key", "success_rate", "avg_return", "avg_len", "in_train"])

        # ------------------------------------------------------------------
        # Iterate over every goal type.
        # ------------------------------------------------------------------
        for task_key, entry in goal_bank.items():
            # Support new "state_bank" (array) alongside legacy "state" (vector).
            if "state_bank" in entry:
                goal_vec = entry["state_bank"][0]
            else:
                goal_vec = entry["state"]

            goal_pool = entry.get("state_bank", np.asarray(entry["state"]))
            env = FixedGoalCompoSuiteEnv(task_key, goal_pool, record_video=True, video_subdir=args.video_subdir)
            apply_fn, params = _load_policy_network(args.checkpoint, env, env.state_dim)

            rng = jax.random.PRNGKey(0)
            metrics: List[Dict[str, Any]] = []
            for _ in range(args.episodes):
                metrics_single, rng = _run_episode(env, apply_fn, params, rng, args.max_steps)
                metrics.append(metrics_single)
            env.close()

            # Aggregate statistics.
            succ_rate = np.mean([m["success"] for m in metrics])
            avg_ret = np.mean([m["return"] for m in metrics])
            avg_len = np.mean([m["steps"] for m in metrics])

            if "in_train_set" in entry:
                in_train = bool(entry["in_train_set"])
            else:
                in_train = task_key in train_keys
            writer.writerow([task_key, f"{succ_rate:.3f}", f"{avg_ret:.2f}", f"{avg_len:.1f}", int(in_train)])
            csv_file.flush()
            print(f"[eval] {task_key:40s}  success={succ_rate*100:6.2f}%  return={avg_ret:8.2f}  len={avg_len:6.1f}")

    print("Saved evaluation results to", out_path)


if __name__ == "__main__":
    main() 