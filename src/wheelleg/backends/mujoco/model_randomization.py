"""Reset-time MuJoCo model randomization, independent of simulation stepping.

Only explicitly supported physical parameters are accepted.  In particular a
PhysX restitution coefficient is not a MuJoCo ``solref`` damping ratio: silently
copying that range would randomize a different contact model.  Execution gains,
motor strength and encoder zero errors belong to the execution/sensor model,
not to ``MjModel``.
"""
from __future__ import annotations


import numpy as np


from wheelleg.backends.randomization import validate_model_randomization, DOMAIN_FIELDS, FRICTION_FIELDS


class HostModelRandomizer:
    """Apply reproducible samples to selected, independently owned host models.

    The caller must upload the fields with ``WarpPhysics.sync_models`` and use
    its returned ``recompute_constants`` flag.  Sampling changes no equality
    sites, geometry, contact solver settings or body inertial frame rotation.
    A single positive inertia multiplier preserves the principal-moment
    triangle inequalities; independent per-axis multipliers need not do so.
    Inertia is scaled by both mass scale and the independent inertia multiplier.
    """

    def __init__(self, model, robot, vi, base, config, seed):
        self.domain, self.friction = validate_model_randomization(config)
        self.zero_half = config.get('damping_experiment', {}).get('zero_friction_fraction', 0.)
        if self.zero_half not in (0., .5):
            raise ValueError("Only a fixed half-cohort (0.0 or 0.5) is supported")
        self.base, self.vi = int(base), np.asarray(vi, dtype=np.int64)
        self.nominal_base_ipos = model.body_ipos[self.base].copy()
        self.nominal_base_mass = float(model.body_mass[self.base])
        self.nominal_base_inertia = model.body_inertia[self.base].copy()
        self.nominal_wheel_frictionloss = model.dof_frictionloss[self.vi[4:]].copy()
        contact = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        wheels = [model.body(name).id for name in robot.wheel_bodies]
        self.contact_geoms = np.flatnonzero(contact &
            (np.isin(model.geom_bodyid, wheels) | (model.geom_bodyid == 0)))
        self.nominal_contact_friction = model.geom_friction[self.contact_geoms].copy()
        if 'wheel_ground_friction' in self.friction:
            if not self.contact_geoms.size:
                raise ValueError('No wheel/ground contact geoms for friction randomization')
            # An explicit pair overrides geom mixing even when only one side
            # belongs to this set (e.g. a wheel paired with a custom obstacle).
            if (np.isin(model.pair_geom1, self.contact_geoms)
                    | np.isin(model.pair_geom2, self.contact_geoms)).any():
                raise ValueError('Explicit contact pairs override randomized geom friction')
        seeds = np.random.SeedSequence(seed).spawn(2)
        self.friction_rng, self.domain_rng = [np.random.default_rng(s) for s in seeds]

    @property
    def recompute_constants(self):
        return bool(self.domain.keys() - {'randomize_env0'})

    def randomize(self, models, ids):
        """Reset nominal values before sampling; partial resets preserve others."""
        selected = [int(i) for i in ids]
        if len(selected) != len(set(selected)) or any(i < 0 or i >= len(models) for i in selected):
            raise IndexError('Randomization world indices must be unique and in range')
        if (self.domain or self.friction) and len({id(m) for m in models}) != len(models):
            raise ValueError('Per-world randomization requires independent host models')
        for i in selected:
            model = models[i]
            if 'wheel_frictionloss_nm' in self.friction:
                model.dof_frictionloss[self.vi[4:]] = self.friction_rng.uniform(
                    *self.friction['wheel_frictionloss_nm'], size=2)
                # Consume both draws for every world to retain the other randomization streams.
                if self.zero_half and i % 2 == 0:
                    model.dof_frictionloss[self.vi[4:]] = 0.
            if 'hip_frictionloss_nm' in self.friction:
                model.dof_frictionloss[self.vi[:4]] = self.friction_rng.uniform(
                    *self.friction['hip_frictionloss_nm'], size=4)
            if 'wheel_ground_friction' in self.friction:
                # Coupled wheel/floor coefficient gives the requested effective
                # sliding coefficient under MuJoCo's same-priority max mixing.
                model.geom_friction[self.contact_geoms, 0] = self.friction_rng.uniform(
                    *self.friction['wheel_ground_friction'])
            if self.domain:
                model.body_ipos[self.base] = self.nominal_base_ipos
                model.body_mass[self.base] = self.nominal_base_mass
                model.body_inertia[self.base] = self.nominal_base_inertia
                if i == 0 and not self.domain.get('randomize_env0', False):
                    continue
                for axis, label in enumerate(('x', 'y', 'z')):
                    key = 'base_com_' + label + '_range_m'
                    if key in self.domain:
                        model.body_ipos[self.base, axis] += self.domain_rng.uniform(*self.domain[key])
                mass = self.domain_rng.uniform(*self.domain['base_mass_scale_range']) \
                    if 'base_mass_scale_range' in self.domain else 1.
                inertia = self.domain_rng.uniform(*self.domain['base_inertia_scale_range']) \
                    if 'base_inertia_scale_range' in self.domain else 1.
                model.body_mass[self.base] = self.nominal_base_mass * mass
                model.body_inertia[self.base] = self.nominal_base_inertia * mass * inertia
        return self.recompute_constants

    def sampled_friction(self, models):
        samples = {}
        if 'wheel_frictionloss_nm' in self.friction:
            samples['wheel_frictionloss_nm'] = [m.dof_frictionloss[self.vi[4:]].tolist() for m in models]
        if 'wheel_ground_friction' in self.friction:
            geom = self.contact_geoms[0]
            samples['wheel_ground_friction'] = [float(m.geom_friction[geom, 0]) for m in models]
        return samples

    def sampled_domain(self, models):
        """Diagnostic/critic data; must never be added to the deployed Actor."""
        return dict(base_mass_scale=[float(m.body_mass[self.base] / self.nominal_base_mass) for m in models],
            base_com_offset_m=[(m.body_ipos[self.base] - self.nominal_base_ipos).tolist() for m in models],
            base_inertia_scale=[(m.body_inertia[self.base] / self.nominal_base_inertia).tolist() for m in models])

    privileged_feature_names = ('base_mass_scale', 'base_com_x_m', 'base_com_y_m', 'base_com_z_m',
        'base_inertia_multiplier', 'wheel_ground_friction', 'wheel_left_frictionloss_nm',
        'wheel_right_frictionloss_nm')

    def privileged_features(self, models):
        """Fixed [N,8] diagnostic/critic features, including nominal worlds."""
        result = []
        for model in models:
            mass = float(model.body_mass[self.base] / self.nominal_base_mass)
            inertia = float(np.mean(model.body_inertia[self.base] / self.nominal_base_inertia) / mass)
            friction = float(model.geom_friction[self.contact_geoms[0], 0]) if self.contact_geoms.size else 0.
            result.append([mass, *(model.body_ipos[self.base] - self.nominal_base_ipos), inertia,
                           friction, *model.dof_frictionloss[self.vi[4:]]])
        return np.asarray(result, dtype=np.float32).reshape(len(models), 8)
