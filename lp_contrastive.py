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

# python3
r"""Example running contrastive RL in JAX.

Run using multi-processing (required for image-based experiments):
  python lp_contrastive.py --lp_launch_type=local_mp

Run using multi-threading
  python lp_contrastive.py --lp_launch_type=local_mt


"""
import functools
from typing import Any, Dict
import os

from absl import app
from absl import flags
import contrastive
from contrastive import utils as contrastive_utils
import launchpad as lp

FLAGS = flags.FLAGS
flags.DEFINE_bool('debug', False, 'Runs training for just a few steps.')
flags.DEFINE_string('prefill_dataset', None, 'Path to an offline dataset (HDF5) whose trajectories will be loaded into the replay buffer before training starts.')
flags.DEFINE_string('resume_uid', None, 'UID of a previous run to resume training from. When specified, the learner and counter are restored from ~/acme/<uid> and new checkpoints will be written into the same directory.')


@functools.lru_cache()
def get_env(env_name, start_index, end_index):
  return contrastive_utils.make_environment(env_name, start_index, end_index,
                                            seed=0)


def get_program(params):
  """Constructs the program."""

  env_name = params['env_name']
  seed = params.pop('seed')

  if params.get('use_image_obs', False) and not params.get('local', False):
    print('WARNING: overwriting parameters for image-based tasks.')
    params['num_sgd_steps_per_step'] = 16
    params['prefetch_size'] = 16
    params['num_actors'] = 10

  if env_name.startswith('offline_ant'):
    # No actors needed for the offline RL experiments. Evaluation is
    # handled separately.
    params['num_actors'] = 0

  config = contrastive.ContrastiveConfig(**params)

  env_factory = lambda seed: contrastive_utils.make_environment(  # pylint: disable=g-long-lambda
      env_name, config.start_index, config.end_index, seed)

  env_factory_no_extra = lambda seed: env_factory(seed)[0]  # Remove obs_dim.
  environment, obs_dim = get_env(env_name, config.start_index,
                                 config.end_index)
  assert (environment.action_spec().minimum == -1).all()
  assert (environment.action_spec().maximum == 1).all()
  config.obs_dim = obs_dim
  config.max_episode_steps = getattr(environment, '_step_limit') + 1
  if env_name == 'offline_ant_umaze_diverse':
    # This environment terminates after 700 steps, but demos have 1000 steps.
    config.max_episode_steps = 1000

  # -------------------------------------------------------------
  # Set up checkpointing: if the user passed --resume_uid we point the
  # CheckpointingConfig at that directory and disable automatic UID creation.
  # Otherwise we keep the default behaviour (add_uid=True → fresh folder).
  # -------------------------------------------------------------
  from contrastive import distributed_layout  # local import to avoid cycles

  checkpoint_cfg = None
  if FLAGS.resume_uid:
    resume_dir = os.path.expanduser(f'~/acme/{FLAGS.resume_uid}')
    if os.path.isdir(resume_dir):
      checkpoint_cfg = distributed_layout.CheckpointingConfig(
          directory=resume_dir,
          add_uid=False)
    else:
      print(f'WARNING: Resume directory {resume_dir} does not exist; '
            'starting a fresh run.')

  network_factory = functools.partial(
      contrastive.make_networks, obs_dim=obs_dim, repr_dim=config.repr_dim,
      repr_norm=config.repr_norm, twin_q=config.twin_q,
      use_image_obs=config.use_image_obs,
      hidden_layer_sizes=config.hidden_layer_sizes)

  agent = contrastive.DistributedContrastive(
      seed=seed,
      environment_factory=env_factory_no_extra,
      network_factory=network_factory,
      config=config,
      num_actors=config.num_actors,
      log_to_bigtable=True,
      max_number_of_steps=config.max_number_of_steps,
      checkpointing_config=checkpoint_cfg)
  return agent.build()


def main(_):
  # Create experiment description.

  # 1. Select an environment.
  # Supported environments:
  #   Metaworld: sawyer_{push,drawer,bin,window}
  #   OpenAI Gym Fetch: fetch_{reach,push}
  #   D4RL AntMaze: ant_{umaze,,medium,large},
  #   2D nav: point_{Small,Cross,FourRooms,U,Spiral11x11,Maze11x11}
  # Image observation environments:
  #   Metaworld: sawyer_image_{push,drawer,bin,window}
  #   OpenAI Gym Fetch: fetch_{reach,push}_image
  #   2D nav: point_image_{Small,Cross,FourRooms,U,Spiral11x11,Maze11x11}
  # Offline environments:
  #   antmaze: offline_ant_{umaze,umaze_diverse,
  #                             medium_play,medium_diverse,
  #                             large_play,large_diverse}
  env_name = 'composuite'
  params = {
      'seed': 0,
      'use_random_actor': True,
      'entropy_coefficient': None if 'image' in env_name else 0.0,
      'env_name': env_name,
      # For online RL experiments, max_number_of_steps is the number of
      # environment steps. For offline RL experiments, this is the number of
      # gradient steps.
      'max_number_of_steps': 5_000_000,
      'use_image_obs': 'image' in env_name,
      'local': True,
      'num_actors': 1,
      # For the actor update, only use future states as goals.
      'random_goals': 0.0,
      'twin_q': True,  # Learn two critics, and take the minimum.
      'batch_size': 2048,  # Increase the batch size 256 --> 1024.
      # Increase the policy network size (256, 256) --> (1024, 1024)
      'hidden_layer_sizes': (1024, 1024),
      'samples_per_insert': 512,
  }

  # Optional: pre-load trajectories from an offline dataset (e.g. IIWA_*). If
  # the user passed the --prefill_dataset flag we add this path to the
  # parameter dict so that the learner can consume it later.
  if FLAGS.prefill_dataset:
    params['prefill_dataset'] = FLAGS.prefill_dataset
  if 'ant_' in env_name:
    params['end_index'] = 2

  # 2. Select an algorithm. The currently-supported algorithms are:
  # contrastive_nce, contrastive_cpc, c_learning, nce+c_learning, gcbc.
  # Many other algorithms can be implemented by passing other parameters
  # or adding a few lines of code.
  alg = 'contrastive_nce'
  if alg == 'contrastive_nce':
    pass  # Just use the default hyperparameters
  elif alg == 'contrastive_cpc':
    params['use_cpc'] = True
  elif alg == 'c_learning':
    params['use_td'] = True
    params['twin_q'] = True
  elif alg == 'nce+c_learning':
    params['use_td'] = True
    params['twin_q'] = True
    params['add_mc_to_td'] = True
  elif alg == 'gcbc':
    params['use_gcbc'] = True
  else:
    raise NotImplementedError('Unknown method: %s' % alg)

  # For the offline RL experiments, modify some hyperparameters.
  if env_name.startswith('offline_ant'):
    params.update({
        # Effectively remove the rate-limiter by using very large values.
        'samples_per_insert': 1_000_000,
        'samples_per_insert_tolerance_rate': 100_000_000.0,
        # For the actor update, only use future states as goals.
        'random_goals': 0.0,
        'bc_coef': 0.05,  # Add a behavioral cloning term to the actor.
        'twin_q': True,  # Learn two critics, and take the minimum.
        'batch_size': 1024,  # Increase the batch size 256 --> 1024.
        'repr_dim': 16,  # Decrease the representation size 64 --> 16.
        # Increase the policy network size (256, 256) --> (1024, 1024)
        'hidden_layer_sizes': (1024, 1024),
    })

  # 3. Select compute parameters. The default parameters are already tuned, so
  # use this mainly for debugging.
  if FLAGS.debug:
    params.update({
        'min_replay_size': 2_000,
        'local': True,
        'num_sgd_steps_per_step': 1,
        'prefetch_size': 1,
        'num_actors': 1,
        'batch_size': 32,
        'max_number_of_steps': 10_000,
        'hidden_layer_sizes': (32, 32),
    })

  program = get_program(params)
  # Set terminal='tmux' if you want different components in different windows.
  lp.launch(program, terminal='current_terminal')

if __name__ == '__main__':
  app.run(main)
