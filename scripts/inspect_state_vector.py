from __future__ import annotations

import numpy as np
import textwrap

import composuite

import numpy as np
from scipy.spatial.transform import Rotation as R

def obj_to_eef_quat(obj_q_xyzw, eef_q_xyzw):
    """
    Quaternion that rotates a vector in the *object* frame so it is
    expressed in the *end-effector* frame (CompoSuite’s `obj_to_eef_quat`).

    All quaternions are [x, y, z, w].
    """
    r_rel = R.from_quat(obj_q_xyzw) * R.from_quat(eef_q_xyzw).inv()
    q_rel = r_rel.as_quat()          # still [x y z w]

    # canonicalise: make w ≥ 0
    if q_rel[3] < 0:
        q_rel *= -1.0

    return q_rel / np.linalg.norm(q_rel)

if __name__ == "__main__":

    env = composuite.make(
        robot="Panda",          
        obj="Box",
        obstacle=None,
        task="Shelf",
        use_camera_obs=False,
        use_task_id_obs=True,
        has_renderer=False,
        has_offscreen_renderer=False,
    )

    flat_obs = env.reset()
    print(env.keys)
    print(env.observation_positions)
    print(flat_obs)
    low_level_env = env.unwrapped

    print(low_level_env._observables["obj_quat"].obs)
    print(low_level_env._observables["robot0_eef_quat"].obs)
    print(low_level_env._observables["obj_to_eef_quat"].obs)

    q_rel = obj_to_eef_quat(low_level_env._observables["obj_quat"].obs, low_level_env._observables["robot0_eef_quat"].obs)
    print(q_rel)


    env.close()