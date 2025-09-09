# coding=utf-8
# Copyright 2025 The Google Research Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Utility for loading the goal-conditioned environments."""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import annotations

import os
from typing import Dict, List, Tuple  # Added typing imports for annotations

# ---------------------------------------------------------------------------
# Configurable robot filter – **single line** so changing the allowed robots
# is trivial.  A blank string means "no filter" (keep all robots).
# Example:   export COMPOSUITE_ALLOWED_ROBOTS="IIWA,Panda"
# ---------------------------------------------------------------------------
# Robot filtering disabled – consider every robot present in the goal bank.
ALLOWED_ROBOTS: set[str] = set()

#import ant_env
#import fetch_envs
import pickle
import composuite
import gym
#import metaworld
import numpy as np
#import point_env

import gym  # Needed for compatibility wrappers later
from gym.wrappers.compatibility import EnvCompatibility

# Ensure headless Mujoco rendering works by default.
os.environ.setdefault("MUJOCO_GL", "egl")

os.environ['SDL_VIDEODRIVER'] = 'dummy'

def _flatten_np(x):
    """Flatten dict/array observations to 1‑D float32."""
    if isinstance(x, dict):
        return np.concatenate([_flatten_np(v) for _, v in sorted(x.items())])
    return np.asarray(x, dtype=np.float32).ravel()

_GOAL_PATH = os.path.join(os.path.dirname(__file__),
                          "data", "composuite_extracted_goals", "train_goals_64_tasks_IIWA_Jaco_only_Push_Trashcan.pkl")
_GOAL_CACHE: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {}

# -----------------------------------------------------------------------------
# Offline dataset helper: locate ``data.hdf5`` for a given task key.
# -----------------------------------------------------------------------------

# Default root can be overridden via env-var so users do not need to touch code
# when datasets live elsewhere.
_DATASET_ROOT = os.environ.get(
    "COMPOSUITE_DATASET_ROOT",
    os.path.join(os.path.dirname(__file__), "data", "expert-iiwa-offline-comp-data"),
)

# Memoise successful look-ups to avoid repeated disk access.
_DATASET_PATH_CACHE: Dict[str, str] = {}


def _find_dataset_path(task_key: str) -> str:
    """Return absolute path to the HDF5 file for *task_key*.

    Expected canonical layout (fast path)::

        <root>/IIWA_{object}_{obstacle}_{task}/data.hdf5

    If that exact file is absent we fall back to an exhaustive glob search
    under *root* so the user can keep datasets in deeper sub-directories while
    iterating.  The result is cached per task-key.
    """

    # ------------------------------------------------------------------
    # Optional: skip offline dataset look-up entirely when the user sets
    #           ``export SKIP_OFFLINE_PREFILL=1`` (or TRUE / YES).
    #           This is handy for online-only experiments that do not rely on
    #           pre-loading demonstration data.  In this mode we simply return
    #           an empty string, allowing the rest of the codebase to proceed
    #           without raising ``FileNotFoundError``.
    # ------------------------------------------------------------------
    if os.environ.get("SKIP_OFFLINE_PREFILL", "").lower() in {"1", "true", "yes"}:
        return ""

    if task_key in _DATASET_PATH_CACHE:
        return _DATASET_PATH_CACHE[task_key]

    # 1. Try canonical location first (fastest).
    candidate = os.path.join(_DATASET_ROOT, task_key, "data.hdf5")
    if os.path.isfile(candidate):
        _DATASET_PATH_CACHE[task_key] = candidate
        return candidate

    # 2. Fallback – recursive glob under the root directory (slower).
    import glob

    pattern = os.path.join(_DATASET_ROOT, "**", task_key, "data.hdf5")
    matches = glob.glob(pattern, recursive=True)

    if len(matches) == 1 and os.path.isfile(matches[0]):
        _DATASET_PATH_CACHE[task_key] = matches[0]
        return matches[0]

    raise FileNotFoundError(
        f"Could not uniquely locate data.hdf5 for task '{task_key}'. "
        f"Looked under '{_DATASET_ROOT}'. Found: {matches}")


def _load_goal_bank(path: str = _GOAL_PATH
                    ) -> Dict[str, Dict[str, np.ndarray]]:
    """Load `{task_key: {'state': vec, 'image': img}}` once and memoise."""
    if path not in _GOAL_CACHE:
        with open(path, "rb") as f:
            _GOAL_CACHE[path] = pickle.load(f)
    return _GOAL_CACHE[path]


def _task_key_to_tuple(key: str) -> Tuple[str, str, str, str]:
    """'IIWA_box_None_lift'  → ('IIWA','box','None','lift')."""
    return tuple(key.split("_", 3))


def _flatten_obs(x):
    """Flatten dict / ndarray observations to 1‑D float32."""
    if isinstance(x, dict):
        return np.concatenate([_flatten_obs(v) for _, v in sorted(x.items())])
    return np.asarray(x, dtype=np.float32).ravel()


class _CompoSuiteBase(gym.Env):
    """Common bookkeeping shared by *state* and *image* wrappers."""

    # Gym >=0.26 expects `render_modes` (underscore), older versions accepted
    # `render.modes` (dot).  We provide both keys to maximise compatibility.
    metadata = {"render_modes": ["rgb_array"], "render.modes": ["rgb_array"]}

    def __init__(self,
                 goal_pkl: str,
                 num_tasks: int,
                 episodes_per_task: int,
                 seed: int | None):
        super().__init__()
        self._goal_bank = _load_goal_bank(goal_pkl)
        self._rng = np.random.RandomState(seed)

        # ------------------------------------------------------------------
        # Apply robot filter (if any) then pick a random subset.
        # ------------------------------------------------------------------
        filtered_keys = [k for k in self._goal_bank.keys()
                         ]  

        # If *num_tasks* <= 0, default to using *all* available tasks.
        if num_tasks <= 0 or num_tasks > len(filtered_keys):
            num_tasks = len(filtered_keys)

        self._task_keys = self._rng.choice(filtered_keys,
                                           size=num_tasks, replace=False).tolist()
        self._episodes_per_task = episodes_per_task
        # Begin with *episodes_per_task* episodes remaining for the first task.
        self._episodes_left = self._episodes_per_task
        # Index of the *current* task in ``self._task_keys``.
        self._current: int = -1

        # We keep **one** CompoSuite env alive at any given time to minimise
        # memory footprint.  A new env is spawned lazily whenever the episode
        # counter reaches zero (see ``reset`` in the child classes).
        self._env: gym.Env | None = None

        # Track all available offline-demonstration file paths so that other
        # parts of the codebase can iterate over the full dataset even though
        # we only instantiate one task-environment at a time.
        self._dataset_paths: List[str] = []  # Path to offline demos per task

        # Pre-compute dataset paths for *all* tasks in the goal bank so that
        # offline-prefill can stream every available demonstration file even if
        # only a subset of tasks is actively sampled by the environment.
        try:
            self._dataset_paths = [_find_dataset_path(k) for k in filtered_keys]
        except FileNotFoundError as err:
            # Ignore missing datasets so training can proceed with partial data.
            print(f"[env_utils] Warning: {err}")


class CompoSuiteStateWrapper(_CompoSuiteBase):
    """
    Goal‑conditioned **state** observation wrapper.

    Observation returned = concat(current_state, goal_state)  (float32).
    """

    def __init__(self,
                 goal_pkl: str = _GOAL_PATH,
                 num_tasks: int = 0,
                 episodes_per_task: int = 1,
                 camera: str = "frontview",
                 seed: int | None = None):
        self._camera = camera
        super().__init__(goal_pkl, num_tasks, episodes_per_task, seed)
        # Each entry may contain either a single goal vector (shape=(D,)) or a
        # pool of goal vectors (shape=(N,D)).  We keep the *pools* intact and
        # sample from them at every environment reset.
        self._goal_pools: List[np.ndarray] = []
        self._current_goal: np.ndarray | None = None

        # Track pool sizes for uniform-goal sampling across tasks.
        self._pool_sizes: List[int] = []

        # ---- gather goal pools (do NOT build envs yet) --------------
        for tk in self._task_keys:
            # Support new "state_bank" (array) alongside legacy "state".
            entry = self._goal_bank[tk]
            if "state_bank" in entry:
                pool = entry["state_bank"].astype(np.float32)
            else:
                pool = entry["state"].astype(np.float32)
                if pool.ndim == 1:
                    pool = pool[None, :]  # (1,D)
            self._goal_pools.append(pool)
            self._pool_sizes.append(pool.shape[0])

            # Cache dataset path for offline demos (may not exist).
            try:
                dataset_path = _find_dataset_path(tk)
                if dataset_path not in self._dataset_paths:
                    self._dataset_paths.append(dataset_path)
            except FileNotFoundError:
                pass

        # ------------------------------------------------------------
        # Lazily create the *first* environment so we can set up the
        # action/observation spaces.  Subsequent task switches will
        # recycle this single slot (see ``reset``).
        # ------------------------------------------------------------

        self._current = 0  # start with first task key
        self._env = self._build_env(self._task_keys[self._current])
        # Begin with *episodes_per_task* episodes remaining for the first task.
        self._episodes_left = self._episodes_per_task

        obs_dim = _flatten_obs(self._env.reset()).shape[0]
        self.action_space = self._env.action_space
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim * 2,), dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal helpers --------------------------------------------------
    # ------------------------------------------------------------------

    def _build_env(self, tk: str) -> gym.Env:
        """Instantiate a single CompoSuite env for *tk*."""
        r, o, ob, objv = _task_key_to_tuple(tk)
        env = composuite.make(r, o, ob, objv,
                              controller="joint",
                              use_task_id_obs=True,
                              use_camera_obs=False,
                              has_renderer=False,
                              has_offscreen_renderer=True,
                              camera_names=[self._camera],
                              camera_heights=[128],
                              camera_widths=[128],
                              ignore_done=False)

        # Attach dataset path attribute if available.
        try:
            env.dataset_path = _find_dataset_path(tk)  # type: ignore[attr-defined]
        except FileNotFoundError:
            env.dataset_path = ""  # type: ignore[attr-defined]
        return env

    def _switch_task(self):
        """Close current env and launch a new one for a random task."""
        if self._env is not None:
            self._env.close()

        self._current = self._rng.randint(len(self._task_keys))
        tk = self._task_keys[self._current]
        self._env = self._build_env(tk)
        self._episodes_left = self._episodes_per_task

    # --------------- helpers & Gym API ----------------------------
    def _augment(self, vec):
        assert self._current_goal is not None, "Goal not initialised. Call reset() first."
        return np.concatenate([vec, self._current_goal])

    def reset(self, **kwargs):
        if self._episodes_left == 0 or self._env is None:
            self._switch_task()
        self._episodes_left -= 1

        # Sample a goal uniformly from the pool associated with the current task.
        pool = self._goal_pools[self._current]
        idx = self._rng.randint(pool.shape[0])
        self._current_goal = pool[idx]

        state = _flatten_obs(self._env.reset(**kwargs))
        return self._augment(state)

    def step(self, action):
        assert self._env is not None, "Environment not initialised. Call reset first."
        state, reward, done, info = self._env.step(action)
        return self._augment(_flatten_obs(state)), reward, done, info

    # --- render required for video logging ------------------------
    def render(self, mode="rgb_array"):
        if mode != "rgb_array":
            raise NotImplementedError
        assert self._env is not None
        img = self._env.sim.render(128, 128, camera_name=self._camera)
        # MuJoCo renders with origin at the bottom-left, whereas most video
        # viewers expect the origin at the top-left.  Flip the image vertically
        # so recorded videos are upright.
        return img[::-1]

    def close(self):
        if self._env is not None:  # pragma: no cover
            self._env.close()

            
class CompoSuiteImageWrapper(_CompoSuiteBase):
    """
    Goal‑conditioned **image** observation wrapper.

    Observation = concat(flat(current_img), flat(goal_img))  (uint8).
    """

    def __init__(self,
                 goal_pkl: str = _GOAL_PATH,
                 num_tasks: int = 32,
                 episodes_per_task: int = 5,
                 camera: str = "frontview",
                 img_size: int = 48,
                 seed: int | None = None):
        self._camera = camera
        self._img_size = (img_size, img_size)
        super().__init__(goal_pkl, num_tasks, episodes_per_task, seed)
        self._goal_imgs: List[np.ndarray] = []
        self._pool_sizes: List[int] = []  # number of goal states per task

        # ---- gather goal images (no envs yet) ---------------------
        for tk in self._task_keys:
            g = self._goal_bank[tk]["image"]
            if g.ndim == 1:
                g = g.reshape(*self._img_size, 3)
            self._goal_imgs.append(g.astype(np.uint8))
            # For images each pool contains a single goal.
            self._pool_sizes.append(1)

            try:
                dataset_path = _find_dataset_path(tk)
                if dataset_path not in self._dataset_paths:
                    self._dataset_paths.append(dataset_path)
            except FileNotFoundError:
                pass

        # Create first environment lazily for space setup.
        self._current = 0
        self._env = self._build_env(self._task_keys[self._current])
        # Begin with *episodes_per_task* episodes remaining for the first task.
        self._episodes_left = self._episodes_per_task

        flat = img_size * img_size * 3
        self.action_space = self._env.action_space
        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(flat * 2,), dtype=np.uint8)

        # ------------------------------------------------------------
        # Internal helpers (env instantiation & task switching)
        # ------------------------------------------------------------

    def _build_env(self, tk: str) -> gym.Env:
        """Instantiate a single image-based CompoSuite environment for *tk*."""
        r, o, ob, objv = _task_key_to_tuple(tk)
        height, width = self._img_size
        env = composuite.make(r, o, ob, objv,
                              use_task_id_obs=False,
                              use_camera_obs=True,
                              has_renderer=False,
                              has_offscreen_renderer=True,
                              camera_names=[self._camera],
                              camera_heights=[height],
                              camera_widths=[width],
                              reward_shaping=False,
                              ignore_done=False)

        try:
            env.dataset_path = _find_dataset_path(tk)  # type: ignore[attr-defined]
        except FileNotFoundError:
            env.dataset_path = ""  # type: ignore[attr-defined]
        return env

    def _switch_task(self):
        """Close the current env and create a new one for a random task."""
        if self._env is not None:
            self._env.close()

        self._current = self._rng.randint(len(self._task_keys))
        tk = self._task_keys[self._current]
        self._env = self._build_env(tk)
        self._episodes_left = self._episodes_per_task

    # helpers -------------------------------------------------------
    def _render_flat(self, env):
        img = env.sim.render(*self._img_size, camera_name=self._camera)
        img = img[::-1]  # flip vertically for correct orientation
        return img.astype(np.uint8).flatten()

    def _augment(self, cur_flat):
        return np.concatenate([cur_flat,
                               self._goal_imgs[self._current].flatten()])

    # Gym API -------------------------------------------------------
    def reset(self, **kwargs):
        if self._episodes_left == 0 or self._env is None:
            self._switch_task()
        self._episodes_left -= 1
        assert self._env is not None
        self._env.reset(**kwargs)
        return self._augment(self._render_flat(self._env))

    def step(self, action):
        assert self._env is not None
        _, reward, done, info = self._env.step(action)
        return self._augment(self._render_flat(self._env)), reward, done, info

    # render for RecordVideo
    def render(self, mode="rgb_array"):
        if mode != "rgb_array":
            raise NotImplementedError
        assert self._env is not None
        img = self._env.sim.render(*self._img_size,
                                                   camera_name=self._camera)
        return img[::-1]

    def close(self):
        if self._env is not None:  # pragma: no cover
            self._env.close()




def euler2quat(euler):
  """Convert Euler angles to quaternions."""
  euler = np.asarray(euler, dtype=np.float64)
  assert euler.shape[-1] == 3, 'Invalid shape euler {}'.format(euler)

  ai, aj, ak = euler[Ellipsis, 2] / 2, -euler[Ellipsis, 1] / 2, euler[Ellipsis, 0] / 2
  si, sj, sk = np.sin(ai), np.sin(aj), np.sin(ak)
  ci, cj, ck = np.cos(ai), np.cos(aj), np.cos(ak)
  cc, cs = ci * ck, ci * sk
  sc, ss = si * ck, si * sk

  quat = np.empty(euler.shape[:-1] + (4,), dtype=np.float64)
  quat[Ellipsis, 0] = cj * cc + sj * ss
  quat[Ellipsis, 3] = cj * sc - sj * cs
  quat[Ellipsis, 2] = -(cj * ss + sj * cc)
  quat[Ellipsis, 1] = cj * cs - sj * sc
  return quat


def load(env_name):
  """
  Returns (gym_env, obs_dim, max_episode_steps).

  New env_names:
      'composuite'        – state observations
      'composuite_image'  – image observations
  """
  """Loads the train and eval environments, as well as the obs_dim."""
  # pylint: disable=invalid-name
  kwargs = {}
  if env_name == 'sawyer_push':
    CLASS = SawyerPush
    max_episode_steps = 150
  elif env_name == 'sawyer_drawer':
    CLASS = SawyerDrawer
    max_episode_steps = 150
  elif env_name == 'sawyer_drawer_image':
    CLASS = SawyerDrawerImage
    max_episode_steps = 50
    kwargs['task'] = 'openclose'
  elif env_name == 'sawyer_window_image':
    CLASS = SawyerWindowImage
    kwargs['task'] = 'openclose'
    max_episode_steps = 50
  elif env_name == 'sawyer_push_image':
    CLASS = SawyerPushImage
    max_episode_steps = 150
    kwargs['start_at_obj'] = True
  elif env_name == 'sawyer_bin':
    CLASS = SawyerBin
    max_episode_steps = 150
  elif env_name == 'sawyer_bin_image':
    CLASS = SawyerBinImage
    max_episode_steps = 150
  elif env_name == 'sawyer_window':
    CLASS = SawyerWindow
    max_episode_steps = 150
  elif env_name == 'fetch_reach':
    CLASS = fetch_envs.FetchReachEnv
    max_episode_steps = 50
  elif env_name == 'fetch_push':
    CLASS = fetch_envs.FetchPushEnv
    max_episode_steps = 50
  elif env_name == 'fetch_reach_image':
    CLASS = fetch_envs.FetchReachImage
    max_episode_steps = 50
  elif env_name == 'fetch_push_image':
    CLASS = fetch_envs.FetchPushImage
    max_episode_steps = 50
    kwargs['rand_y'] = True
  elif env_name.startswith('ant_'):
    _, map_name = env_name.split('_')
    assert map_name in ['umaze', 'medium', 'large']
    CLASS = ant_env.AntMaze
    kwargs['map_name'] = map_name
    kwargs['non_zero_reset'] = True
    if map_name == 'umaze':
      max_episode_steps = 700
    else:
      max_episode_steps = 1000
  elif env_name.startswith('offline_ant'):
    CLASS = lambda: ant_env.make_offline_ant(env_name)
    if 'umaze' in env_name:
      max_episode_steps = 700
    else:
      max_episode_steps = 1000
  elif env_name.startswith('point_image'):
    CLASS = point_env.PointImage
    kwargs['walls'] = env_name.split('_')[-1]
    if '11x11' in env_name:
      max_episode_steps = 100
    else:
      max_episode_steps = 50
  elif env_name.startswith('point_'):
    CLASS = point_env.PointEnv
    kwargs['walls'] = env_name.split('_')[-1]
    if '11x11' in env_name:
      max_episode_steps = 100
    else:
      max_episode_steps = 50
  elif env_name == "composuite":
        CLASS = CompoSuiteStateWrapper
        max_episode_steps = 500

  elif env_name == "composuite_image":
        CLASS = CompoSuiteImageWrapper
        max_episode_steps = 500
  else:
    raise NotImplementedError('Unsupported environment: %s' % env_name)

  # Disable type checking in line below because different environments have
  # different kwargs, which pytype doesn't reason about.
  gym_env = CLASS(**kwargs)  # pytype: disable=wrong-keyword-args

  # ----------------------------------------------------------------
  #  -----------------  Video logging ADDITION  --------------------
  # ----------------------------------------------------------------

  video_dir = os.path.join(os.path.dirname(__file__), "data", "videos")
  os.makedirs(video_dir, exist_ok=True)
  try:
      from gym.wrappers import RecordVideo

      # Proceed only if the environment supports rendering.
      if getattr(gym_env, 'has_offscreen_renderer', False) or getattr(gym_env, 'has_renderer', False):
          # Convert *to* the new step API for compatibility with RecordVideo.
          gym_env_new_api = EnvCompatibility(gym_env, render_mode="rgb_array")

          #  ‑- Some versions of Gym don't propagate the `render_mode` attribute
          # into the compatibility wrapper.  Make sure it is definitely set so
          # that `RecordVideo` does not disable itself.
          gym_env_new_api.render_mode = getattr(gym_env_new_api, "render_mode", "rgb_array") or "rgb_array"

          gym_env_new_api = RecordVideo(
              gym_env_new_api,
              video_dir,
              episode_trigger=lambda ep_id: ep_id % 30 == 0,
              name_prefix=env_name)

          # Convert *back* to the legacy 4-tuple API expected by Acme.
          gym_env = StepAPIBackCompat(gym_env_new_api)
      else:
          raise ImportError("Rendering disabled – skipping video logging.")

  except Exception as err:  # pragma: no cover
      print(f"[env_utils] Warning: video logging disabled ({err})")
  # ----------------- End video logging ADDITION -------------------


  obs_dim = gym_env.observation_space.shape[0] // 2
  return gym_env, obs_dim, max_episode_steps

"""

class SawyerPush(metaworld.envs.mujoco.env_dict.ALL_V2_ENVIRONMENTS['push-v2']):
  #Wrapper for the SawyerPush environment.

  def __init__(self,
               goal_min_x=-0.1,
               goal_min_y=0.5,
               goal_max_x=0.1,
               goal_max_y=0.9):
    super(SawyerPush, self).__init__()
    self._random_reset_space.low[3] = goal_min_x
    self._random_reset_space.low[4] = goal_min_y
    self._random_reset_space.high[3] = goal_max_x
    self._random_reset_space.high[4] = goal_max_y
    self._partially_observable = False
    self._freeze_rand_vec = False
    self._set_task_called = True
    self.reset()
    self._freeze_rand_vec = False  # Set False to randomize the goal position.

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full(14, -np.inf),
        high=np.full(14, np.inf),
        dtype=np.float32)

  def _get_obs(self):
    finger_right, finger_left = (self._get_site_pos('rightEndEffector'),
                                 self._get_site_pos('leftEndEffector'))
    tcp_center = (finger_right + finger_left) / 2.0
    gripper_distance = np.linalg.norm(finger_right - finger_left)
    gripper_distance = np.clip(gripper_distance / 0.1, 0., 1.)
    obj = self._get_pos_objects()
    # Note: we should ignore the target gripper distance. The arm goal is set
    # to be the same as the puck goal.
    state = np.concatenate([tcp_center, obj, [gripper_distance]])
    goal = np.concatenate([self._target_pos, self._target_pos, [0.5]])
    return np.concatenate([state, goal]).astype(np.float32)

  def step(self, action):
    obs = super(SawyerPush, self).step(action)
    dist = np.linalg.norm(self._target_pos - self._get_pos_objects())
    r = float(dist < 0.05)  # Taken from the metaworld code.
    return obs, r, False, {}


class SawyerDrawer(
    metaworld.envs.mujoco.env_dict.ALL_V2_ENVIRONMENTS['drawer-close-v2']):
  #Wrapper for the SawyerDrawer environment.

  def __init__(self):
    super(SawyerDrawer, self).__init__()
    self._random_reset_space.low[0] = 0
    self._random_reset_space.high[0] = 0
    self._partially_observable = False
    self._freeze_rand_vec = False
    self._set_task_called = True
    self._target_pos = np.zeros(0)  # We will overwrite this later.
    self.reset()
    self._freeze_rand_vec = False  # Set False to randomize the goal position.

  def _get_pos_objects(self):
    return self.get_body_com('drawer_link') +  np.array([.0, -.16, 0.0])

  def reset_model(self):
    super(SawyerDrawer, self).reset_model()
    self._set_obj_xyz(np.random.uniform(-0.15, 0.0))
    self._target_pos = self._get_pos_objects().copy()

    self._set_obj_xyz(np.random.uniform(-0.15, 0.0))
    return self._get_obs()

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full(8, -np.inf),
        high=np.full(8, np.inf),
        dtype=np.float32)

  def _get_obs(self):
    finger_right, finger_left = (self._get_site_pos('rightEndEffector'),
                                 self._get_site_pos('leftEndEffector'))
    tcp_center = (finger_right + finger_left) / 2.0
    obj = self._get_pos_objects()
    # Arm position is same as drawer position. We only provide the drawer
    # Y coordinate.
    return np.concatenate([tcp_center, [obj[1]],
                           self._target_pos, [self._target_pos[1]]])

  def step(self, action):
    obs = super(SawyerDrawer, self).step(action)
    return obs, 0.0, False, {}


class SawyerWindow(
    metaworld.envs.mujoco.env_dict.ALL_V2_ENVIRONMENTS['window-open-v2']):
  #Wrapper for the SawyerWindow environment.

  def __init__(self):
    super(SawyerWindow, self).__init__()
    self._random_reset_space.low[:2] = np.array([0.0, 0.8])
    self._random_reset_space.high[:2] = np.array([0.0, 0.8])
    self._partially_observable = False
    self._freeze_rand_vec = False
    self._set_task_called = True
    self._target_pos = np.zeros(3)  # We will overwrite this later.
    self.reset()
    self._freeze_rand_vec = False  # Set False to randomize the goal position.

  def reset_model(self):
    super(SawyerWindow, self).reset_model()
    self.data.set_joint_qpos('window_slide', np.random.uniform(0.0, 0.2))
    self._target_pos = self._get_pos_objects().copy()
    self.data.set_joint_qpos('window_slide', np.random.uniform(0.0, 0.2))
    return self._get_obs()

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full(8, -np.inf),
        high=np.full(8, np.inf),
        dtype=np.float32)

  def _get_obs(self):
    finger_right, finger_left = (self._get_site_pos('rightEndEffector'),
                                 self._get_site_pos('leftEndEffector'))
    tcp_center = (finger_right + finger_left) / 2.0
    obj = self._get_pos_objects()
    # Arm position is same as window position. Only use X position of window.
    return np.concatenate([tcp_center, [obj[0]],
                           self._target_pos,
                           [self._target_pos[0]]]).astype(np.float32)

  def step(self, action):
    obs = super(SawyerWindow, self).step(action)
    return obs, 0.0, False, {}


class SawyerBin(
    metaworld.envs.mujoco.env_dict.ALL_V2_ENVIRONMENTS['bin-picking-v2']):
  #Wrapper for the SawyerBin environment.

  def __init__(self):
    self._goal = np.zeros(3)
    super(SawyerBin, self).__init__()
    self._partially_observable = False
    self._freeze_rand_vec = False
    self._set_task_called = True
    self.reset()
    self._freeze_rand_vec = False  # Set False to randomize the goal position.

  def reset(self):
    super(SawyerBin, self).reset()
    body_id = self.model.body_name2id('bin_goal')
    pos1 = self.sim.data.body_xpos[body_id].copy()
    pos1 += np.random.uniform(-0.05, 0.05, 3)
    pos2 = self._get_pos_objects().copy()
    t = np.random.random()
    self._goal = t * pos1 + (1 - t) * pos2
    self._goal[2] = np.random.uniform(0.03, 0.12)
    return self._get_obs()

  def step(self, action):
    super(SawyerBin, self).step(action)
    dist = np.linalg.norm(self._goal - self._get_pos_objects())
    r = float(dist < 0.05)  # Taken from metaworld
    done = False
    info = {}
    return self._get_obs(), r, done, info

  def _get_obs(self):
    pos_hand = self.get_endeff_pos()
    finger_right, finger_left = (
        self._get_site_pos('rightEndEffector'),
        self._get_site_pos('leftEndEffector')
    )
    gripper_distance_apart = np.linalg.norm(finger_right - finger_left)
    gripper_distance_apart = np.clip(gripper_distance_apart / 0.1, 0., 1.)
    obs = np.concatenate((pos_hand, [gripper_distance_apart],
                          self._get_pos_objects()))
    goal = np.concatenate([self._goal + np.array([0.0, 0.0, 0.03]),
                           [0.4], self._goal])
    return np.concatenate([obs, goal]).astype(np.float32)

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full(2 * 7, -np.inf),
        high=np.full(2 * 7, np.inf),
        dtype=np.float32)


class SawyerDrawerImage(SawyerDrawer):
  #Wrapper for the SawyerDrawer environment with image observations.

  def __init__(self, camera='corner2', task='openclose'):
    self._task = task
    self._camera_name = camera
    self._dist = []
    self._dist_vec = []
    super(SawyerDrawerImage, self).__init__()

  def reset_metrics(self):
    self._dist_vec = []
    self._dist = []

  def step(self, action):
    _, _, done, info = super(SawyerDrawerImage, self).step(action)
    y = self._get_pos_objects()[1]
    # L1 distance between current and target drawer location.
    dist = abs(y - self._goal_y)
    self._dist.append(dist)
    r = float(dist < 0.04)
    img = self._get_img()
    return np.concatenate([img, self._goal_img], axis=-1), r, done, info

  def _move_hand_to_obj(self):
    for _ in range(20):
      self.data.set_mocap_pos(
          'mocap', self._get_pos_objects() + np.array([0.0, 0.0, 0.03]))
      self.data.set_mocap_quat('mocap', np.array([1, 0, 1, 0]))
      self.do_simulation([-1, 1], self.frame_skip)

  def reset(self):
    if self._dist:
      self._dist_vec.append(self._dist)
    self._dist = []

    # reset the cameras
    camera_name = 'behindGripper'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 30.0

    camera_name = 'topview'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 20.0
    self.model.cam_pos[index][1] = 0.7

    camera_name = 'corner2'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 8.0
    self.model.cam_pos[index][0] = 1.5
    self.model.cam_pos[index][1] = -0.2
    self.model.cam_pos[index][2] = 1.1

    camera_name = 'corner3'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 30.0
    self.model.cam_pos[index][0] = 0.3
    self.model.cam_pos[index][1] = 0.45
    self.model.cam_pos[index][2] = 0.7

    # Get the goal image.
    super(SawyerDrawerImage, self).reset()
    self._move_hand_to_obj()
    self._goal_y = self._get_pos_objects()[1]
    self._goal_img = self._get_img()

    # Reset the environment again.
    super(SawyerDrawerImage, self).reset()
    if self._task == 'close':
      self._set_obj_xyz(-0.15)
    elif self._task == 'open':
      self._set_obj_xyz(0.0)
    else:
      assert self._task == 'openclose'
      self._set_obj_xyz(np.random.choice([-0.15, 0.0]))
    self._move_hand_to_obj()
    img = self._get_img()

    # Add the initial distance.
    y = self._get_pos_objects()[1]
    # L1 distance between current and target drawer location.
    dist = abs(y - self._goal_y)
    self._dist.append(dist)
    return np.concatenate([img, self._goal_img], axis=-1)

  def _get_img(self):
    assert self._camera_name in ['behindGripper', 'topview',
                                 'corner2', 'corner3']
    # Hide the goal marker position
    self._set_pos_site('goal', np.inf * self._target_pos)
    # IMPORTANT: Pull the context to the current thread.
    for ctx in self.sim.render_contexts:
      ctx.opengl_context.make_context_current()

    img = self.render(offscreen=True,
                      resolution=(64, 64),
                      camera_name=self._camera_name)
    if self._camera_name in ['behindGripper']:
      img = img[::-1]
    return img.flatten()

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full((64*64*6), 0),
        high=np.full((64*64*6), 255),
        dtype=np.uint8)


class SawyerPushImage(
    metaworld.envs.mujoco.env_dict.ALL_V2_ENVIRONMENTS['push-v2']):
  #Wrapper for the SawyerPush environment with image observations.

  def __init__(self, camera='corner2', rand_y=True, start_at_obj=False):
    self._start_at_obj = start_at_obj
    self._rand_y = rand_y
    self._camera_name = camera
    self._dist = []
    self._dist_vec = []
    super(SawyerPushImage, self).__init__()
    self._partially_observable = False
    self._freeze_rand_vec = False
    self._set_task_called = True
    self.reset()
    self._freeze_rand_vec = False  # Set False to randomize the goal position.

  def reset(self):
    if self._dist:
      self._dist_vec.append(self._dist)
    self._dist = []

    camera_name = 'corner'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 20.0
    self.model.cam_pos[index][2] = 0.5
    self.model.cam_pos[index][0] = -1.0

    camera_name = 'corner2'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 45
    self.model.cam_pos[index][0] = 0.7
    self.model.cam_pos[index][1] = 0.65
    self.model.cam_pos[index][2] = 0.1
    self.model.cam_quat[index] = euler2quat(
        np.array([-np.pi / 2, np.pi / 2, 0.0]))

    # Get the goal image.
    s = super(SawyerPushImage, self).reset()
    self._goal = s[:7][3:6]
    self._goal[1] += np.random.uniform(0.0, 0.25)
    if self._rand_y:
      self._goal[0] += np.random.uniform(-0.1, 0.1)
    self._set_obj_xyz(self._goal)
    for _ in range(200):
      self.data.set_mocap_pos('mocap', self._get_pos_objects())
      self._set_obj_xyz(self._goal)
      self.do_simulation([-1, 1], self.frame_skip)
    self._goal_img = self._get_img()

    # Reset the environment again.
    s = super(SawyerPushImage, self).reset()
    obj = s[:7][3:6] + np.array([0.0, -0.2, 0.0])
    self._set_obj_xyz(obj)
    self.do_simulation([-1, 1], self.frame_skip)
    if self._start_at_obj:
      for _ in range(20):
        self.data.set_mocap_pos('mocap', self._get_pos_objects())
        self.do_simulation([-1, 1], self.frame_skip)
    img = self._get_img()

    # Add the first distances
    obj = self.get_body_com('obj')
    dist = np.linalg.norm(obj - self._goal)
    self._dist.append(dist)
    return np.concatenate([img, self._goal_img], axis=-1)

  def step(self, action):
    super(SawyerPushImage, self).step(action)
    obj = self.get_body_com('obj')
    dist = np.linalg.norm(obj - self._goal)
    r = float(dist < 0.05)  # Taken from the metaworld code.
    self._dist.append(dist)
    img = self._get_img()
    done = False
    info = {}
    return np.concatenate([img, self._goal_img], axis=-1), r, done, info

  def _get_img(self):
    if self._camera_name.startswith('default-'):
      camera_name = self._camera_name.split('default-')[1]
    else:
      camera_name = self._camera_name
    # Hide the goal marker position.
    self._set_pos_site('goal', np.inf * self._target_pos)
    # IMPORTANT: Pull the context to the current thread.
    for ctx in self.sim.render_contexts:
      ctx.opengl_context.make_context_current()
    img = self.render(offscreen=True, resolution=(64, 64),
                      camera_name=camera_name)
    if camera_name in ['behindGripper']:
      img = img[::-1]
    return img.flatten()

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full((64*64*6), 0),
        high=np.full((64*64*6), 255),
        dtype=np.uint8)


class SawyerWindowImage(SawyerWindow):
  #Wrapper for the SawyerWindow environment with image observations.

  def __init__(self, task=None, start_at_obj=True):
    self._start_at_obj = start_at_obj
    self._task = task
    self._camera_name = 'corner2'
    self._dist = []
    self._dist_vec = []
    super(SawyerWindowImage, self).__init__()

  def reset_metrics(self):
    self._dist_vec = []
    self._dist = []

  def step(self, action):
    _, _, done, info = super(SawyerWindowImage, self).step(action)
    x = self.data.get_joint_qpos('window_slide')
    # L1 distance between current and target drawer location.
    dist = abs(x - self._goal_x)
    self._dist.append(dist)
    r = (dist < 0.05)
    img = self._get_img()
    return np.concatenate([img, self._goal_img], axis=-1), r, done, info

  def reset(self):
    if self._dist:
      self._dist_vec.append(self._dist)
    self._dist = []

    # Reset the cameras.
    camera_name = 'corner2'
    index = self.model.camera_name2id(camera_name)
    if self._start_at_obj:
      self.model.cam_fovy[index] = 10.0
      self.model.cam_pos[index][0] = 1.5
      self.model.cam_pos[index][1] = -0.1
      self.model.cam_pos[index][2] = 1.1
    else:
      self.model.cam_fovy[index] = 17.0
      self.model.cam_pos[index][1] = -0.1
      self.model.cam_pos[index][2] = 1.1

    # Get the goal image.
    super(SawyerWindowImage, self).reset()
    goal_slide_pos = np.random.uniform(0, 0.2)
    for _ in range(20):
      self.data.set_mocap_pos('mocap', self._get_pos_objects())
      self.data.set_joint_qpos('window_slide', goal_slide_pos)
      self.do_simulation([-1, 1], self.frame_skip)
    self._goal_x = goal_slide_pos
    self._goal_img = self._get_img()

    # Reset the environment again.
    super(SawyerWindowImage, self).reset()
    if self._task == 'open':
      init_slide_pos = 0.0
    elif self._task == 'close':
      init_slide_pos = 0.2
    else:
      assert self._task == 'openclose'
      init_slide_pos = np.random.choice([0.0, 0.2])

    if self._start_at_obj:
      for _ in range(50):
        self.data.set_mocap_pos('mocap', self._get_pos_objects())
        self.data.set_joint_qpos('window_slide', init_slide_pos)
        self.do_simulation([-1, 1], self.frame_skip)
    else:
      self.data.set_joint_qpos('window_slide', init_slide_pos)
      self.do_simulation([-1, 1], self.frame_skip)
    img = self._get_img()

    # Add the initial distance.
    x = self.data.get_joint_qpos('window_slide')
    # L1 distance between current and target drawer location.
    dist = abs(x - self._goal_x)
    self._dist.append(dist)
    return np.concatenate([img, self._goal_img], axis=-1)

  def _get_img(self):
    assert self._camera_name in ['corner', 'topview', 'corner3',
                                 'behindGripper', 'corner2']
    # Hide the goal marker position.
    self._set_pos_site('goal', np.inf * self._target_pos)
    # IMPORTANT: Pull the context to the current thread.
    for ctx in self.sim.render_contexts:
      ctx.opengl_context.make_context_current()
    img = self.render(offscreen=True,
                      resolution=(64, 64),
                      camera_name=self._camera_name)
    if self._camera_name in ['corner', 'topview', 'behindGripper']:
      img = img[::-1]
    return img.flatten()

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full((64*64*6), 0),
        high=np.full((64*64*6), 255),
        dtype=np.uint8)


class SawyerBinImage(
    metaworld.envs.mujoco.env_dict.ALL_V2_ENVIRONMENTS['bin-picking-v2']):
  #Wrapper for the SawyerBin environment with image observations.

  def __init__(self, camera='corner2', start_at_obj=True, alias=False):
    self._alias = alias
    self._start_at_obj = start_at_obj
    self._dist = []
    self._dist_vec = []
    self._camera_name = camera
    super(SawyerBinImage, self).__init__()
    self._partially_observable = False
    self._freeze_rand_vec = False
    self._set_task_called = True
    self.reset()
    self._freeze_rand_vec = False  # Set False to randomize the goal position.

  def reset_metrics(self):
    self._dist_vec = []
    self._dist = []

  def _hand_obj_dist(self):
    body_id = self.model.body_name2id('hand')
    hand_pos = self.sim.data.body_xpos[body_id]
    obj_pos = self._get_pos_objects()
    return np.linalg.norm(hand_pos - obj_pos)

  def _obj_goal_dist(self):
    obj_pos = self._get_pos_objects()
    return np.linalg.norm(self._goal[:2] - obj_pos[:2])

  def step(self, action):
    super(SawyerBinImage, self).step(action)
    dist = self._obj_goal_dist()
    self._dist.append(dist)
    r = float(dist < 0.05)  # Success if within 5cm of the goal.
    img = self._get_img()
    done = False
    info = {}
    return np.concatenate([img, self._goal_img], axis=-1), r, done, info

  def reset(self):
    if self._dist:
      self._dist_vec.append(self._dist)
    self._dist = []

    # reset the cameras
    camera_name = 'corner2'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_fovy[index] = 14.0
    self.model.cam_pos[index][0] = 1.3
    self.model.cam_pos[index][1] = -0.05
    self.model.cam_pos[index][2] = 0.9

    camera_name = 'topview'
    index = self.model.camera_name2id(camera_name)
    self.model.cam_pos[index][1] = 0.7
    self.model.cam_pos[index][2] = 0.9

    # Get the goal image.
    super(SawyerBinImage, self).reset()
    body_id = self.model.body_name2id('bin_goal')
    obj_pos = self.sim.data.body_xpos[body_id].copy()
    obj_pos[:2] += np.random.uniform(-0.05, 0.05, 2)
    obj_pos[2] = 0.05
    self._set_obj_xyz(obj_pos)
    hand_offset = np.random.uniform([0.0, 0.0, 0.0],
                                    [0.0, 0.0, 0.05])
    for t in range(40):
      self.data.set_mocap_pos('mocap', obj_pos + hand_offset)
      self.do_simulation((t > 20) * np.array([1.0, -1.0]), self.frame_skip)
    self._goal = self._get_pos_objects().copy()
    self._goal_img = self._get_img()

    # Reset the environment again.
    super(SawyerBinImage, self).reset()
    obj_pos = self._get_pos_objects()
    if self._start_at_obj:
      for t in range(40):
        self.data.set_mocap_pos('mocap', obj_pos + np.array([0.0, 0.0, 0.05]))
        self.do_simulation((t > 40) * np.array([1.0, -1.0]), self.frame_skip)
    img = self._get_img()

    # Add the initial distance.
    self._dist.append(self._obj_goal_dist())
    return np.concatenate([img, self._goal_img], axis=-1)

  def _get_img(self):
    if self._camera_name.startswith('default-'):
      camera_name = self._camera_name.split('default-')[1]
    else:
      camera_name = self._camera_name
    assert camera_name in ['corner', 'topview', 'corner3',
                           'behindGripper', 'corner2']
    # IMPORTANT: Pull the context to the current thread.
    for ctx in self.sim.render_contexts:
      ctx.opengl_context.make_context_current()
    resolution = (64, 64)
    img = self.render(offscreen=True, resolution=resolution,
                      camera_name=camera_name)
    if camera_name in ['corner', 'topview', 'behindGripper']:
      img = img[::-1]
    return img.flatten()

  @property
  def observation_space(self):
    return gym.spaces.Box(
        low=np.full((64*64*6), 0),
        high=np.full((64*64*6), 255),
        dtype=np.uint8)
"""

# -----------------------------------------------------------------------------
# Helper wrapper to convert *back* from the **new** (5-tuple) step API expected
# by Gym >=0.26 wrappers to the legacy 4-tuple API still assumed by Acme's
# `GymWrapper`.  This lets us sandwich `RecordVideo` (which requires the new
# API) in between two conversion layers without having to change any external
# libraries.
# -----------------------------------------------------------------------------


class StepAPIBackCompat(gym.Wrapper):
    """Converts (obs, r, terminated, truncated, info) → (obs, r, done, info)."""

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        # New API returns (obs, info)
        if isinstance(result, tuple) and len(result) == 2:
            obs, _info = result
            return obs
        # Fall back if env already in old API.
        return result

    def step(self, action):
        result = self.env.step(action)
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
            done = terminated or truncated
            # Preserve TimeLimit information for Acme's GymWrapper.
            if truncated:
                info = dict(info) if info is not None else {}
                info["TimeLimit.truncated"] = True
            return obs, reward, done, info
        # Already old API → passthrough.
        return result
