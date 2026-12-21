"""Compatibility entry point for CUDA-only MuJoCo evaluation."""
from functools import partial
from wheelleg.workflows.evaluate import evaluate as _evaluate, main

evaluate = partial(_evaluate, 'mujoco_warp')

if __name__ == '__main__':
    import sys
    if '--backend' not in sys.argv:
        sys.argv[1:1] = ['--backend', 'mujoco_warp']
    main()
