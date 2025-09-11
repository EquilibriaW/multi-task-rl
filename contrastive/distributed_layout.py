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

"""Program definition for a distributed layout based on a builder."""

import dataclasses
import logging
from typing import Any, Callable, Optional, Sequence

from acme import core
from acme import environment_loop
from acme import specs
from acme.agents.jax import builders
from acme.jax import networks as networks_lib
from acme.jax import savers
from acme.jax import types
from acme.jax import utils
from acme.utils import counting
from acme.utils import loggers
from acme.utils import lp_utils
from acme.utils import observers as observers_lib
import dm_env
import jax
import launchpad as lp
import numpy as np
import reverb
import tqdm
import os  # Added for custom log directory

# -----------------------------------------------------------------------------
# Offline dataset helper: build (state ⊕ goal) observations where the *goal*
# for every timestep is defined as the **final state of that trajectory**.
# Episodes are delimited by the provided `terminals` OR `timeouts` flags.
# -----------------------------------------------------------------------------


def _append_goal_from_final_state(observations: np.ndarray,
                                  terminals: np.ndarray,
                                  timeouts: np.ndarray) -> np.ndarray:
    """Return observations augmented with per-episode final-state goals.

    Args:
      observations: (T, D) float32 array of robot-state observations without
        any goal appended.
      terminals:    (T,) boolean / int array where a *True* denotes an env-
        provided terminal (done) signal.
      timeouts:     (T,) boolean / int array where a *True* marks the end of an
        episode due to timeout / horizon.

    Returns:
      (T, 2*D) array where the right half corresponds to the goal vector.  The
      goal for timestep *t* is the final observation of the *current episode* –
      i.e. the observation at the last index before either a terminal/timeout
      or the end of the dataset.
    """
    # Ensure shapes are compatible.
    assert observations.ndim == 2, "observations must be 2-D"
    assert terminals.shape[0] == observations.shape[0]
    assert timeouts.shape[0] == observations.shape[0]

    T, D = observations.shape
    goals = np.empty((T, D), dtype=observations.dtype)

    # Iterate over timesteps, fill goal for each episode chunk.
    episode_start = 0
    for t in range(T):
        is_last_step = (t == T - 1)
        done = bool(terminals[t] or timeouts[t] or is_last_step)
        if done:
            final_state = observations[t]
            # Broadcast the final state to all steps in the episode.
            goals[episode_start:t + 1] = final_state
            episode_start = t + 1  # next episode starts after current step

    return np.concatenate([observations, goals], axis=1)


ActorId = int
AgentNetwork = Any
PolicyNetwork = Any
NetworkFactory = Callable[[specs.EnvironmentSpec], AgentNetwork]
PolicyFactory = Callable[[AgentNetwork], PolicyNetwork]
Seed = int
EnvironmentFactory = Callable[[Seed], dm_env.Environment]
MakeActorFn = Callable[[types.PRNGKey, PolicyNetwork, core.VariableSource],
                       core.Actor]
LoggerLabel = str
LoggerStepsKey = str
LoggerFn = Callable[[LoggerLabel, LoggerStepsKey], loggers.Logger]
EvaluatorFactory = Callable[[
    types.PRNGKey,
    core.VariableSource,
    counting.Counter,
    MakeActorFn,
], core.Worker]


def _default_logdir():
    """Return absolute path to shared experiment log directory.

    By default we place Acme/Launchpad scalar logs inside `/workspace/data/logs`
    so they survive restarts on RunPod. If you prefer a different location,
    set the environment variable `ACME_BASE_DIR` accordingly.
    """
    base_dir = os.environ.get('ACME_BASE_DIR', '/workspace/data')
    logdir = os.path.join(base_dir, 'logs')
    os.makedirs(logdir, exist_ok=True)
    return logdir


def _make_default_logger(label: str, *, logdir: str, **kwargs):
    """Create acme default logger, handling API differences across versions.

    Tries (in order):
      1. make_default_logger(label, logdir=...)
      2. make_default_logger(label, directory=...)
      3. make_default_logger(label)  # let Acme choose location
    """
    for param in ('directory', 'logdir', None):
        try:
            if param is None:
                return loggers.make_default_logger(label, **kwargs)
            return loggers.make_default_logger(label, **{param: logdir, **kwargs})
        except TypeError:
            # Parameter not supported in this Acme version; try next.
            continue
    # If we reach here all attempts failed; re-raise last error.
    return loggers.make_default_logger(label, **kwargs)  # pragma: no cover


def get_default_logger_fn(
    log_to_bigtable = False,
    log_every = 10):
  """Creates an actor logger."""

  def create_logger(actor_id):
    logdir = _default_logdir()
    kwargs = dict(
        save_data=(log_to_bigtable and actor_id == 0),
        time_delta=log_every,
        steps_key='actor_steps')
    return _make_default_logger('actor', logdir=logdir, **kwargs)
  return create_logger


def default_evaluator_factory(
    environment_factory,
    network_factory,
    policy_factory,
    observers = (),
    log_to_bigtable = False):
  """Returns a default evaluator process."""
  def evaluator(
      random_key,
      variable_source,
      counter,
      make_actor,
  ):
    """The evaluation process."""

    # Create environment and evaluator networks
    environment_key, actor_key = jax.random.split(random_key)
    # Environments normally require uint32 as a seed.
    environment = environment_factory(utils.sample_uint32(environment_key))
    networks = network_factory(specs.make_environment_spec(environment))

    actor = make_actor(actor_key, policy_factory(networks), variable_source)

    # Create logger and counter.
    counter = counting.Counter(counter, 'evaluator')
    # Initialise evaluator logger in the same shared log directory.
    logdir = _default_logdir()
    logger = _make_default_logger('evaluator', logdir=logdir,
                                  save_data=log_to_bigtable,
                                  steps_key='actor_steps')

    # Create the run loop and return it.
    return environment_loop.EnvironmentLoop(environment, actor, counter,
                                            logger, observers=observers)
  return evaluator


@dataclasses.dataclass
class CheckpointingConfig:
  """Configuration options for learner checkpointer."""
  # The maximum number of checkpoints to keep.
  max_to_keep: int = 1
  # Which directory to put the checkpoint in. We default to
  # `/workspace/data/acme` (or `$ACME_BASE_DIR/acme` if the environment
  # variable is set) so checkpoints are preserved when the pod pauses.
  directory: str = os.path.join(os.environ.get('ACME_BASE_DIR', '/workspace/data'), 'acme')
  # If True adds a UID to the checkpoint path, see
  # `paths.get_unique_id()` for how this UID is generated.
  add_uid: bool = True


class DistributedLayout:
  """Program definition for a distributed agent based on a builder."""

  def __init__(
      self,
      seed,
      environment_factory,
      network_factory,
      builder,
      policy_network,
      num_actors,
      environment_spec = None,
      actor_logger_fn = None,
      evaluator_factories = (),
      device_prefetch = True,
      prefetch_size = 1,
      log_to_bigtable = False,
      max_number_of_steps = None,
      observers = (),
      multithreading_colocate_learner_and_reverb = False,
      checkpointing_config = None):

    if prefetch_size < 0:
      raise ValueError(f'Prefetch size={prefetch_size} should be non negative')

    actor_logger_fn = actor_logger_fn or get_default_logger_fn(log_to_bigtable)

    self._seed = seed
    self._builder = builder
    self._environment_factory = environment_factory
    self._network_factory = network_factory
    self._policy_network = policy_network
    self._environment_spec = environment_spec
    self._num_actors = num_actors
    self._device_prefetch = device_prefetch
    self._log_to_bigtable = log_to_bigtable
    self._prefetch_size = prefetch_size
    self._max_number_of_steps = max_number_of_steps
    self._actor_logger_fn = actor_logger_fn
    self._evaluator_factories = evaluator_factories
    self._observers = observers
    self._multithreading_colocate_learner_and_reverb = (
        multithreading_colocate_learner_and_reverb)
    self._checkpointing_config = checkpointing_config

  def replay(self):
    """The replay storage."""
    dummy_seed = 1
    environment_spec = (
        self._environment_spec or
        specs.make_environment_spec(self._environment_factory(dummy_seed)))
    return self._builder.make_replay_tables(environment_spec)

  def counter(self):
    kwargs = {}
    if self._checkpointing_config:
      kwargs = vars(self._checkpointing_config)
    return savers.CheckpointingRunner(
        counting.Counter(),
        key='counter',
        subdirectory='counter',
        time_delta_minutes=5,
        **kwargs)

  def learner(
      self,
      random_key,
      replay,
      counter,
  ):
    """The Learning part of the agent."""

    if self._builder._config.env_name.startswith('offline_ant'):  # pytype: disable=attribute-error, pylint: disable=protected-access
      adder = self._builder.make_adder(replay)
      env = self._environment_factory(0)
      dataset = env.get_dataset()  # pytype: disable=attribute-error
      for t in tqdm.trange(dataset['observations'].shape[0]):
        discount = 1.0
        if t == 0 or dataset['timeouts'][t - 1]:
          step_type = dm_env.StepType.FIRST
        elif dataset['timeouts'][t]:
          step_type = dm_env.StepType.LAST
          discount = 0.0
        else:
          step_type = dm_env.StepType.MID

        ts = dm_env.TimeStep(
            step_type=step_type,
            reward=dataset['rewards'][t],
            discount=discount,
            observation=np.concatenate([dataset['observations'][t],
                                        dataset['infos/goal'][t]]),
        )
        if t == 0 or dataset['timeouts'][t - 1]:
          adder.add_first(ts)  # pytype: disable=attribute-error
        else:
          adder.add(action=dataset['actions'][t-1], next_timestep=ts)  # pytype: disable=attribute-error

        if self._builder._config.local and t > 2_000_000:  # pytype: disable=attribute-error, pylint: disable=protected-access
          break

    # ------------------------------------------------------------------
    # 2b) User-supplied single-file override (via --prefill_dataset flag)
    # ------------------------------------------------------------------
    if (not self._builder._config.env_name.startswith('composuite') and
        getattr(self._builder._config, 'prefill_dataset', None)):
      hdf5_path = self._builder._config.prefill_dataset  # type: ignore[attr-defined]
      if not os.path.isfile(hdf5_path):
        raise FileNotFoundError(f'prefill_dataset not found: {hdf5_path}')

      import h5py  # Local import to avoid mandatory dependency when unused.

      adder = self._builder.make_adder(replay)

      with h5py.File(hdf5_path, 'r') as f:
        observations = f['observations'][:]
        actions = f['actions'][:]
        rewards = f['rewards'][:].squeeze()
        terminals = f['terminals'][:].squeeze()
        timeouts = f['timeouts'][:].squeeze()

      # --------------------------------------------------------------
      # Ensure observations include the goal vector expected by the
      # environment (state ⊕ goal).  If the offline dataset only stores
      # the robot-state (length == obs_dim) we *derive* the goal for each
      # trajectory from its **final state** rather than relying on a
      # pre-generated goal bank.
      # --------------------------------------------------------------
      obs_dim = getattr(self._builder._config, 'obs_dim', observations.shape[1])

      if observations.shape[1] == obs_dim:
        observations = _append_goal_from_final_state(observations, terminals, timeouts)

      num_steps = observations.shape[0]
      for t in tqdm.trange(num_steps, desc='Prefill replay'):
        # Determine the DM-Env step type and discount.
        first_step = (t == 0) or bool(timeouts[t-1] or terminals[t-1])
        last_step = bool(timeouts[t] or terminals[t])

        if first_step:
          step_type = dm_env.StepType.FIRST
        elif last_step:
          step_type = dm_env.StepType.LAST
        else:
          step_type = dm_env.StepType.MID

        discount = 0.0 if last_step else 1.0
        
        ts = dm_env.TimeStep(
            step_type=step_type,
            reward=float(rewards[t]),
            discount=discount,
            observation=observations[t],
        )

        if first_step:
          adder.add_first(ts)  # pytype: disable=attribute-error
        else:
          adder.add(action=actions[t-1], next_timestep=ts)  # pytype: disable=attribute-error

        # For quick local debugging we can exit early.
        if self._builder._config.local and t > 2_000_000:  # type: ignore[attr-defined]
          break

    # ------------------------------------------------------------------
    # 2c) Automatic prefill for CompoSuite environments – iterate over the
    #     subset of tasks chosen by CompoSuiteStateWrapper and stream each
    #     HDF5 file into the replay buffer.
    # ------------------------------------------------------------------
    if (self._builder._config.env_name.startswith('composuite') and
        not getattr(self._builder._config, 'prefill_dataset', None)):

      # Unwrap Acme/Gym/StepLimit wrappers to reach the underlying
      # CompoSuiteStateWrapper instance created in env_utils.make_environment.
      base_env = self._environment_factory(0)

      inner = base_env
      # Drill down until no further _environment attribute is found.
      while hasattr(inner, '_environment'):
        inner = inner._environment  # type: ignore[attr-defined]

      def _extract_dataset_paths(env):  # search through common wrapper attributes
        visited = set()
        stack = [env]
        while stack:
          cur = stack.pop()
          if id(cur) in visited:
            continue
          visited.add(id(cur))
          if hasattr(cur, '_dataset_paths'):
            return list(getattr(cur, '_dataset_paths'))
          for name in ('_environment', 'environment', 'env', '_env', '_gym_env'):
            if hasattr(cur, name):
              stack.append(getattr(cur, name))
        return []

      dataset_paths = _extract_dataset_paths(base_env)

      # ------------------------------------------------------------------
      # Limit offline prefill per dataset so that the *total* loaded steps do
      # not exceed `min_replay_size`.  Assume each trajectory has 500 steps.
      # ------------------------------------------------------------------
      traj_len = 500  # fixed in CompoSuite datasets
      num_goal_types = max(1, len(dataset_paths))
      max_traj_per_dataset = max(1, self._builder._config.min_replay_size // (num_goal_types * traj_len))
      max_steps_per_dataset = max_traj_per_dataset * traj_len
      # One-liner opt-out: export SKIP_OFFLINE_PREFILL=1 to disable offline loading.
      if os.environ.get('SKIP_OFFLINE_PREFILL') == '1':
        dataset_paths = []

      if not dataset_paths:
        logging.warning('No offline datasets found for CompoSuite prefill.')
      else:
        # Ensure we have an adder for this replay (define once).
        adder = self._builder.make_adder(replay)
        for path in dataset_paths:
          if not os.path.isfile(path):
            logging.warning('Dataset file missing: %s', path)
            continue

          import h5py  # Local import to avoid mandatory dependency when unused.
          task_key = os.path.basename(os.path.dirname(path))

          with h5py.File(path, 'r') as f:
            observations = f['observations'][:]
            actions = f['actions'][:]
            rewards = f['rewards'][:].squeeze()
            terminals = f['terminals'][:].squeeze()
            timeouts = f['timeouts'][:].squeeze()

          # Append per-trajectory final-state goal vector if missing.
          obs_dim = getattr(self._builder._config, 'obs_dim', observations.shape[1])

          if observations.shape[1] == obs_dim:
            observations = _append_goal_from_final_state(observations, terminals, timeouts)

          # Stream *at most* `max_steps_per_dataset` transitions per dataset.
          traj_count = 0
          num_steps = observations.shape[0]
          for t in tqdm.trange(num_steps, desc=f'Prefill {task_key}'):
            first_step = (t == 0) or bool(timeouts[t-1] or terminals[t-1])
            last_step = bool(timeouts[t] or terminals[t])

            if first_step:
              step_type = dm_env.StepType.FIRST
            elif last_step:
              step_type = dm_env.StepType.LAST
            else:
              step_type = dm_env.StepType.MID

            discount = 0.0 if last_step else 1.0

            ts = dm_env.TimeStep(
                step_type=step_type,
                reward=float(rewards[t]),
                discount=discount,
                observation=observations[t],
            )

            if first_step:
              adder.add_first(ts)  # pytype: disable=attribute-error
            else:
              adder.add(action=actions[t-1], next_timestep=ts)  # pytype: disable=attribute-error

            if self._builder._config.local and t > 2_000_000:  # type: ignore[attr-defined]
              break

            if last_step:
              traj_count += 1
              if traj_count >= max_traj_per_dataset:
                break


    iterator = self._builder.make_dataset_iterator(replay)

    dummy_seed = 1
    environment_spec = (
        self._environment_spec or
        specs.make_environment_spec(self._environment_factory(dummy_seed)))

    # Creates the networks to optimize (online) and target networks.
    networks = self._network_factory(environment_spec)

    if self._prefetch_size > 1:
      # When working with single GPU we should prefetch to device for
      # efficiency. If running on TPU this isn't necessary as the computation
      # and input placement can be done automatically. For multi-gpu currently
      # the best solution is to pre-fetch to host although this may change in
      # the future.
      device = jax.devices()[0] if self._device_prefetch else None
      iterator = utils.prefetch(
          iterator, buffer_size=self._prefetch_size, device=device)
    else:
      logging.info('Not prefetching the iterator.')

    counter = counting.Counter(counter, 'learner')

    # Use the original random_key supplied by Launchpad. We rely on XLA
    # environment variables (e.g., XLA_PYTHON_CLIENT_PREALLOCATE, MEM_FRACTION)
    # to control GPU memory growth instead of forcing the PRNG key onto the
    # CPU, which caused a device-placement mismatch during JIT compilation.
    learner = self._builder.make_learner(random_key, networks, iterator, replay,
                                         counter)
    kwargs = {}
    if self._checkpointing_config:
      kwargs = vars(self._checkpointing_config)
    # Return the learning agent.
    return savers.CheckpointingRunner(
        learner,
        key='learner',
        subdirectory='learner',
        time_delta_minutes=5,
        **kwargs)

  def actor(self, random_key, replay,
            variable_source, counter,
            actor_id):
    """The actor process."""
    adder = self._builder.make_adder(replay)

    environment_key, actor_key = jax.random.split(random_key)
    # Create environment and policy core.

    # Environments normally require uint32 as a seed.
    environment = self._environment_factory(
        utils.sample_uint32(environment_key))

    networks = self._network_factory(specs.make_environment_spec(environment))
    policy_network = self._policy_network(networks)
    actor = self._builder.make_actor(actor_key, policy_network, adder,
                                     variable_source)

    # Create logger and counter.
    counter = counting.Counter(counter, 'actor')
    # Only actor #0 will write to bigtable in order not to spam it too much.
    logger = self._actor_logger_fn(actor_id)
    # Create the loop to connect environment and agent.
    return environment_loop.EnvironmentLoop(environment, actor, counter,
                                            logger, observers=self._observers)

  def coordinator(self, counter, max_actor_steps):
    if self._builder._config.env_name.startswith('offline_ant'):  # pytype: disable=attribute-error, pylint: disable=protected-access
      steps_key = 'learner_steps'
    else:
      steps_key = 'actor_steps'
    return lp_utils.StepsLimiter(counter, max_actor_steps, steps_key=steps_key)

  def build(self, name='agent', program = None):
    """Build the distributed agent topology."""
    if not program:
      program = lp.Program(name=name)

    key = jax.random.PRNGKey(self._seed)

    replay_node = lp.ReverbNode(self.replay)
    with program.group('replay'):
      if self._multithreading_colocate_learner_and_reverb:
        replay = replay_node.create_handle()
      else:
        replay = program.add_node(replay_node)

    with program.group('counter'):
      counter = program.add_node(lp.CourierNode(self.counter))
      if self._max_number_of_steps is not None:
        _ = program.add_node(
            lp.CourierNode(self.coordinator, counter,
                           self._max_number_of_steps))

    learner_key, key = jax.random.split(key)
    learner_node = lp.CourierNode(self.learner, learner_key, replay, counter)
    with program.group('learner'):
      if self._multithreading_colocate_learner_and_reverb:
        learner = learner_node.create_handle()
        program.add_node(
            lp.MultiThreadingColocation([learner_node, replay_node]))
      else:
        learner = program.add_node(learner_node)

    def make_actor(random_key,
                   policy_network,
                   variable_source):
      return self._builder.make_actor(
          random_key, policy_network, variable_source=variable_source)

    with program.group('evaluator'):
      for evaluator in self._evaluator_factories:
        evaluator_key, key = jax.random.split(key)
        program.add_node(
            lp.CourierNode(evaluator, evaluator_key, learner, counter,
                           make_actor))

    with program.group('actor'):
      for actor_id in range(self._num_actors):
        actor_key, key = jax.random.split(key)
        program.add_node(
            lp.CourierNode(self.actor, actor_key, replay, learner, counter,
                           actor_id))

    return program
