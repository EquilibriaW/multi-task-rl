import composuite

def main():
    robot = "Panda"
    obj = "Box"
    obstacle = "None"
    objective = "Push"

    env = composuite.env.main.make(
        robot=robot,
        obj=obj,
        obstacle=obstacle,
        task=objective,
    )
    obs = env.reset()
    print(len(obs))
    print(env.obs_dim)

if __name__ == "__main__":
    main() 