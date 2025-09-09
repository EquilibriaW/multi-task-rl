# file: inspect_action_dim.py
"""
Print the length of the action vector for a CompoSuite environment that uses
the OSC-POSE controller.

Run:
    python inspect_action_dim.py                           # default task
    python inspect_action_dim.py Panda Cube None Lift      # custom task
"""

import sys
import composuite
from composuite.env.gym_wrapper import GymWrapper as CSGymWrapper


def build_env(robot, obj, obstacle, objective):
    """Utility that builds the raw CompoSuite env and wraps it as Gym."""
    return composuite.env.main.make(
        robot=robot,
        obj=obj,
        obstacle=obstacle,
        task=objective,
        controller="joint",          # ← the controller of interest
        env_horizon=1,
        has_renderer=False,
        has_offscreen_renderer=False,
        use_task_id_obs=True,
        use_camera_obs=False,
        reward_shaping=False,
    )


def main():
    # Default task if none given on the command line
    task = ('IIWA', 'Box', None, 'Push')
    if len(sys.argv) == 5:
        task = tuple(sys.argv[1:5])

    env = build_env(*task)
    act_space = env.action_space

    print(f"Task: {task}")
    print(f"Action space: {act_space}")
    print(f"Action dimension (length): {act_space.shape[0]}")

    env.close()


if __name__ == "__main__":
    main()