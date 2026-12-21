"""Validate physical ranges shared by GPU simulators."""
import math

DOMAIN_FIELDS = frozenset({
    'base_com_x_range_m', 'base_com_y_range_m', 'base_com_z_range_m',
    'base_mass_scale_range', 'base_inertia_scale_range', 'randomize_env0',
})
FRICTION_FIELDS = frozenset({'wheel_frictionloss_nm', 'hip_frictionloss_nm', 'wheel_ground_friction'})


def validate_model_randomization(config):
    """Validate supported keys and finite ranges before allocating GPU models."""
    domain = dict(config.get('domain_randomization') or {})
    friction = dict(config.get('friction_randomization') or {})
    for name, values, allowed in (('domain', domain, DOMAIN_FIELDS),
                                  ('friction', friction, FRICTION_FIELDS)):
        if values.keys() - allowed:
            raise NotImplementedError('Unsupported GPU %s randomization: %s' %
                                      (name, sorted(values.keys() - allowed)))
        for key, bounds in values.items():
            if key == 'randomize_env0':
                if not isinstance(bounds, bool):
                    raise ValueError('randomize_env0 must be boolean')
                continue
            if (not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) for v in bounds)
                    or bounds[0] > bounds[1]
                    or (name == 'friction' and bounds[0] < 0)
                    or ('scale' in key and bounds[0] <= 0)):
                raise ValueError('Invalid GPU %s randomization range: %s' % (name, key))
    return domain, friction
