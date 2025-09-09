import composuite
import numpy as np

env = composuite.env.main.make(
        robot="IIWA", obj="Box", obstacle=None, task="PickPlace",
        use_camera_obs=False)

obs = env.reset()

obj_pos  = env.sim.data.get_body_xpos(env.object.root_body)      # or body_xpos[env.obj_body_id]
goal_pos = env.sim.data.get_body_xpos(env.visual_object.root_body)

print("object position :", env.sim.data.get_body_xpos(env.object.root_body))
print("goal position   :", env.sim.data.get_body_xpos(env.visual_object.root_body))      # or env.goal_body_pos
print("distance object→goal :", np.linalg.norm(obj_pos - goal_pos))
