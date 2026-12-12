"""Adapter shim for the frozen `stochastic_fk_loss` (agents/fk_loss.py).

The FK loss expects:
  - self.network.select('value')(obs, goal_reps, params=...)
  - self.network.select('rep_value')(batch['value_goals'])
  - batch['observations'], batch['value_goals'], batch['speed']

This codebase uses `high_value` / `high_value_goals`, has no separate goal
encoder, and the dataset has no per-state speed. The proxies below remap the
names so the FK function runs unchanged.
"""
import jax.numpy as jnp


class _FKNetProxy:
    def __init__(self, real_network, anchor=None, scales=None):
        self._real = real_network
        self._anchor, self._scales = anchor, scales

    def select(self, name):
        if name == 'value' and self._anchor is not None:
            # Body-frame ellipse: the FK loss perturbs a 2-D z, mapped to xy as R(psi) diag(scales) z around the
            # anchor observation (Spot layout: x, y, cos psi, sin psi, ...); heading and velocity stay fixed.
            def _value(z, goals, **kw):
                a = jnp.repeat(self._anchor, z.shape[0] // self._anchor.shape[0], axis=0)
                d = z * self._scales
                dx = a[:, 2] * d[:, 0] - a[:, 3] * d[:, 1]
                dy = a[:, 3] * d[:, 0] + a[:, 2] * d[:, 1]
                return self._real.select('high_value')(a.at[:, 0].add(dx).at[:, 1].add(dy), goals, **kw)
            return _value
        if name == 'value':
            return self._real.select('high_value')
        if name == 'rep_value':
            def _identity(x, **_kw):
                return x
            return _identity
        return self._real.select(name)


class FKAgentProxy:
    """Stand-in for `self` inside stochastic_fk_loss."""
    def __init__(self, agent, anchor=None):
        scales = jnp.array([1.0, agent.config.get('fk_lat', 1.0)])
        self.network = _FKNetProxy(agent.network, anchor, scales)
        self.config = agent.config


def make_fk_batch(batch, speed_source='constant', aniso=False):
    """Build the small batch dict the FK loss reads.

    `speed` defaults to ones — no per-state speed in the dataset yet, so the
    Riemannian speed limit is effectively flat (q_s = kappa).

    `speed_source='observation'` instead reads the measured body speed from
    observation dims 4:6, which is where the Spot maze env puts (vx, vy). Only
    valid for that observation layout; every OGBench run uses 'constant'.
    """
    obs = batch['observations']
    if speed_source == 'observation':
        speed = jnp.linalg.norm(obs[:, 4:6], axis=-1)
    elif speed_source == 'constant':
        speed = batch.get(
            'speed',
            jnp.ones((obs.shape[0],), dtype=obs.dtype),
        )
    else:
        raise ValueError(f"unknown fk_speed_source: {speed_source}")
    return {
        'observations': jnp.zeros((obs.shape[0], 2), obs.dtype) if aniso else obs,  # aniso: z = 0 is the anchor
        'value_goals': batch['high_value_goals'],
        'speed': speed,
    }
