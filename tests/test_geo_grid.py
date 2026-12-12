"""Shortest-path grid cost for the geodesic agent (`geo_grid=True`)."""
import os

os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import jax
import numpy as np

from agents.sharsa_geodesic import SHARSAGeodesicAgent, build_grid_distance, get_config


def u_maze_xy():
    """Dense samples of a U: two 1-wide arms at x in [0, 1) and [4, 5), joined along y in [0, 1)."""
    rng = np.random.RandomState(0)
    pts = np.concatenate([
        rng.uniform([0, 0], [1, 6], (3000, 2)),
        rng.uniform([4, 0], [5, 6], (3000, 2)),
        rng.uniform([0, 0], [5, 1], (3000, 2)),
    ]).astype(np.float32)
    return pts, pts + 0.05


def cell(meta, x, y):
    xmin, ymin, res, nx, ny = meta
    return int((x - xmin) // res) * ny + int((y - ymin) // res)


def test_distance_goes_around_the_wall():
    xy, nxt = u_maze_xy()
    table, meta, step = build_grid_distance(xy, nxt, 1.0)
    across = table[cell(meta, 0.5, 5.5), cell(meta, 4.5, 5.5)]
    assert 13.0 <= across < 1e4  # 4 straight across, about 14 around the U
    assert table[cell(meta, 0.5, 5.5), cell(meta, 0.5, 4.5)] == 1.0
    assert table[cell(meta, 2.5, 3.5), cell(meta, 0.5, 0.5)] == 1e4  # the wall itself is unreachable
    np.testing.assert_allclose(step, np.hypot(0.05, 0.05), rtol=1e-4)


def test_update_with_grid_is_finite():
    xy, nxt = u_maze_xy()
    table, meta, _ = build_grid_distance(xy, nxt, 1.0)
    cfg = get_config()
    cfg['value_hidden_dims'] = (16, 16)
    cfg['actor_hidden_dims'] = (16, 16)
    cfg['metric_hidden_dims'] = (16, 16)
    cfg['geo_grid'] = True
    cfg['kappa_grid'] = 0.05
    B, rng = 8, np.random.RandomState(1)
    obs = np.concatenate([xy[rng.choice(len(xy), B)], rng.randn(B, 2)], -1).astype(np.float32)
    f = lambda *s: rng.randn(*s).astype(np.float32)
    batch = {
        'observations': obs, 'next_observations': obs + 0.05, 'actions': f(B, 3),
        'rewards': np.zeros(B, np.float32), 'masks': np.ones(B, np.float32),
        'high_actor_actions': f(B, 4), 'high_actor_goals': f(B, 4), 'high_value_goals': f(B, 4),
        'high_value_actions': f(B, 4), 'high_value_next_observations': obs + 0.5,
        'high_value_subgoal_steps': np.full(B, 25, np.float32), 'high_value_masks': np.ones(B, np.float32),
        'high_value_rewards': np.zeros(B, np.float32), 'low_actor_goals': f(B, 4),
        'high_value_goal_type': rng.randint(0, 3, B),
    }
    agent = SHARSAGeodesicAgent.create(0, batch, cfg, grid=(table, meta))
    agent, info = agent.update(batch)
    assert np.isfinite(float(info['geodesic/loss_grid']))
    assert float(info['geodesic/grid_dist_mean']) > 0
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(agent.network.params))
    cfg['grid_target'], cfg['grid_steps_per_m'], cfg['gc_negative'] = True, 20.0, True
    tgt, info = SHARSAGeodesicAgent.create(0, batch, cfg, grid=(table, meta)).update(batch)
    assert float(info['geodesic/loss_grid']) > 0
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(tgt.network.params))
    cfg['geo_grid'] = False
    plain = SHARSAGeodesicAgent.create(0, batch, cfg)
    assert float(plain.update(batch)[1]['geodesic/loss_grid']) == 0.0


def test_exact_bound_update_is_finite():
    xy, nxt = u_maze_xy()
    table, meta, _ = build_grid_distance(xy, nxt, 1.0)
    cfg = get_config()
    cfg['value_hidden_dims'] = cfg['actor_hidden_dims'] = cfg['metric_hidden_dims'] = (16, 16)
    cfg['geo_grid'], cfg['grid_exact'], cfg['grid_steps_per_m'] = True, True, 20.0
    B, rng = 8, np.random.RandomState(1)
    obs = np.concatenate([xy[rng.choice(len(xy), B)], rng.randn(B, 2)], -1).astype(np.float32)
    f = lambda *s: rng.randn(*s).astype(np.float32)
    batch = {
        'observations': obs, 'next_observations': obs + 0.05, 'actions': f(B, 3),
        'rewards': np.zeros(B, np.float32), 'masks': np.ones(B, np.float32),
        'high_actor_actions': f(B, 4), 'high_actor_goals': f(B, 4), 'high_value_goals': f(B, 4),
        'high_value_actions': f(B, 4), 'high_value_next_observations': obs + 0.5,
        'high_value_subgoal_steps': np.full(B, 25, np.float32), 'high_value_masks': np.ones(B, np.float32),
        'high_value_rewards': np.zeros(B, np.float32), 'low_actor_goals': f(B, 4),
        'high_value_goal_type': rng.randint(0, 3, B),
    }
    for gc_negative, loss_type in ((False, 'bce'), (True, 'squared')):
        cfg['gc_negative'], cfg['value_loss_type'] = gc_negative, loss_type
        agent, info = SHARSAGeodesicAgent.create(0, batch, cfg, grid=(table, meta)).update(batch)
        assert np.isfinite(float(info['geodesic/loss_grid']))
        assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(agent.network.params))
