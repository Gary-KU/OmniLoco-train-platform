"""CUDA-only actuator/reset checks; the CPU mj_step recorder was removed."""

def check(config):
    from omniloco.workflows.check_mujoco_gpu import check
    return check(config)

if __name__ == '__main__':
    from omniloco.workflows.check_mujoco_gpu import main
    main()
