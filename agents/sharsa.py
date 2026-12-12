import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, GCValue
from agents.fk_loss import stochastic_fk_loss
from agents._fk_wiring import FKAgentProxy, make_fk_batch


class SHARSAAgent(flax.struct.PyTreeNode):
    """SHARSA agent."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def bce_loss(pred_logit, target):
        """Compute the BCE loss."""
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        loss = -(log_pred * target + log_not_pred * (1 - target))
        return loss

    def high_value_loss(self, batch, grad_params):
        """Compute the high-level SARSA value loss."""
        q1, q2 = self.network.select('target_high_critic')(
            batch['observations'], goals=batch['high_value_goals'], actions=batch['high_value_actions']
        )
        if self.config['value_loss_type'] == 'bce':
            q1, q2 = jax.nn.sigmoid(q1), jax.nn.sigmoid(q2)

        if self.config['q_agg'] == 'min':
            q = jnp.minimum(q1, q2)
        elif self.config['q_agg'] == 'mean':
            q = (q1 + q2) / 2

        v = self.network.select('high_value')(batch['observations'], batch['high_value_goals'], params=grad_params)
        if self.config['value_loss_type'] == 'bce':
            v_logit = v
            v = jax.nn.sigmoid(v_logit)

        if self.config['value_loss_type'] == 'squared':
            value_loss = ((v - q) ** 2).mean()
        elif self.config['value_loss_type'] == 'bce':
            value_loss = (self.bce_loss(v_logit, q)).mean()

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def high_critic_loss(self, batch, grad_params):
        """Compute the high-level SARSA critic loss."""
        next_v = self.network.select('high_value')(batch['high_value_next_observations'], batch['high_value_goals'])
        if self.config['value_loss_type'] == 'bce':
            next_v = jax.nn.sigmoid(next_v)
        q = (
            batch['high_value_rewards']
            + (self.config['discount'] ** batch['high_value_subgoal_steps']) * batch['high_value_masks'] * next_v
        )

        q1, q2 = self.network.select('high_critic')(
            batch['observations'], batch['high_value_goals'], batch['high_value_actions'], params=grad_params
        )

        if self.config['value_loss_type'] == 'squared':
            critic_loss = ((q1 - q) ** 2 + (q2 - q) ** 2).mean()
        elif self.config['value_loss_type'] == 'bce':
            q1_logit, q2_logit = q1, q2
            critic_loss = self.bce_loss(q1_logit, q).mean() + self.bce_loss(q2_logit, q).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def physics_loss(self, batch, grad_params, rng):
        """Physics-informed value regularization (HJB / Feynman-Kac, paper Eq. 7).

        L_phy = E_s [ max(0, V(s,g; theta) - E_eps[V(s + nu*eps, g; theta_bar)] - q(s,g)*dt/nu)^2 ]

        - target_high_value supplies V(s'; theta_bar); gradient is naturally cut.
        - eps ~ N(0, I), no kinematic-boundary clipping (no d_dX in offline GCRL).
        - q(s, g) selectable via phy_q_mode in {'constant', 'reward', 'distance'}.
        """
        obs = batch['observations']
        goals = batch['high_value_goals']
        B, D = obs.shape
        n = self.config['phy_n_samples']
        nu = self.config['phy_nu']
        dt = self.config['phy_dt']

        v_s_raw = self.network.select('high_value')(obs, goals, params=grad_params)
        if self.config['value_loss_type'] == 'bce':
            v_s = jax.nn.sigmoid(v_s_raw)
        else:
            v_s = v_s_raw

        eps = jax.random.normal(rng, (n, B, D))
        s_prime = obs[None, ...] + nu * eps
        goals_b = jnp.broadcast_to(goals[None, ...], (n,) + goals.shape)
        s_prime_flat = s_prime.reshape(n * B, D)
        goals_flat = goals_b.reshape(n * B, goals.shape[-1])

        v_sp_raw = self.network.select('target_high_value')(s_prime_flat, goals_flat)
        if self.config['value_loss_type'] == 'bce':
            v_sp = jax.nn.sigmoid(v_sp_raw)
        else:
            v_sp = v_sp_raw
        v_sp = v_sp.reshape(n, B)
        v_sp_mean = v_sp.mean(axis=0)

        q_mode = self.config['phy_q_mode']
        if q_mode == 'constant':
            q = jnp.full((B,), float(self.config['phy_kappa']))
        elif q_mode == 'reward':
            q = jnp.clip(1.0 - batch['high_value_rewards'], 0.0, None)
        elif q_mode == 'distance':
            reps = batch.get('high_value_reps', obs)
            q = jnp.linalg.norm(reps - goals, axis=-1)
        else:
            raise ValueError(f"unknown phy_q_mode: {q_mode}")

        slack = q * dt / nu
        residual = v_s - v_sp_mean - slack
        violation = jnp.maximum(0.0, residual)
        loss = jnp.mean(violation ** 2)

        info = {
            'phy_loss': loss,
            'phy_residual_mean': residual.mean(),
            'phy_residual_max': residual.max(),
            'phy_violation_frac': (residual > 0.0).astype(jnp.float32).mean(),
            'phy_violation_mag_mean': violation.mean(),
            'phy_v_s_mean': v_s.mean(),
            'phy_v_sp_mean': v_sp.mean(),
            'phy_slack_mean': slack.mean(),
            'phy_q_mean': q.mean(),
        }
        return loss, info

    def high_actor_loss(self, batch, grad_params, rng=None):
        """Compute the high-level flow BC actor loss."""
        batch_size, action_dim = batch['high_actor_actions'].shape
        x_rng, t_rng = jax.random.split(rng, 2)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['high_actor_actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        y = x_1 - x_0

        pred = self.network.select('high_actor_flow')(
            batch['observations'], batch['high_actor_goals'], x_t, t, params=grad_params
        )

        actor_loss = jnp.mean((pred - y) ** 2)

        actor_info = {
            'actor_loss': actor_loss,
        }

        return actor_loss, actor_info

    def low_actor_loss(self, batch, grad_params, rng):
        """Compute the low-level flow BC actor loss."""
        batch_size, action_dim = batch['actions'].shape
        x_rng, t_rng = jax.random.split(rng, 2)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        y = x_1 - x_0

        pred = self.network.select('low_actor_flow')(
            batch['observations'], batch['low_actor_goals'], x_t, t, params=grad_params
        )

        actor_loss = jnp.mean((pred - y) ** 2)

        actor_info = {
            'actor_loss': actor_loss,
        }

        return actor_loss, actor_info

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, high_value_rng, high_critic_rng, high_actor_rng, low_actor_rng, phy_rng, fk_rng = jax.random.split(rng, 7)

        high_value_loss, high_value_info = self.high_value_loss(batch, grad_params)
        for k, v in high_value_info.items():
            info[f'high_value/{k}'] = v

        high_critic_loss, high_critic_info = self.high_critic_loss(batch, grad_params)
        for k, v in high_critic_info.items():
            info[f'high_critic/{k}'] = v

        high_actor_loss, high_actor_info = self.high_actor_loss(batch, grad_params, high_actor_rng)
        for k, v in high_actor_info.items():
            info[f'high_actor/{k}'] = v

        low_actor_loss, low_actor_info = self.low_actor_loss(batch, grad_params, low_actor_rng)
        if self.config['freeze_low_actor']:  # warm-started walking skill: logged, never updated
            low_actor_loss = jax.lax.stop_gradient(low_actor_loss)
        for k, v in low_actor_info.items():
            info[f'low_actor/{k}'] = v

        phy_loss, phy_info = self.physics_loss(batch, grad_params, phy_rng)
        for k, v in phy_info.items():
            info[f'physics/{k}'] = v
        phy_contrib = self.config['phy_w'] * phy_loss
        info['physics/phy_contrib'] = phy_contrib

        # Stochastic Feynman-Kac viscous regularizer (agents/fk_loss.py — frozen).
        # Skipped at trace time when w_fk = 0 to keep the pure baseline cheap.
        if self.config['w_fk'] > 0:
            fk_loss_val, fk_info = stochastic_fk_loss(
                FKAgentProxy(self, batch['observations'] if self.config['fk_aniso'] else None),
                make_fk_batch(batch, self.config['fk_speed_source'], self.config['fk_aniso']), grad_params, fk_rng
            )
            for k, v in fk_info.items():
                info[f'fk/{k}'] = v
            fk_contrib = self.config['w_fk'] * fk_loss_val
            info['fk/fk_contrib'] = fk_contrib
        else:
            fk_contrib = 0.0

        # Shortest-path target, as sharsa_geodesic's grid_target: fit V(s, g) to the discounted step count of the
        # shortest path from s to g. main.py's online loop puts that path's length in the batch.
        if self.config['grid_target']:
            v = self.network.select('high_value')(batch['observations'], batch['high_value_goals'], params=grad_params)
            if self.config['value_loss_type'] == 'bce':
                v = jax.nn.sigmoid(v)
            grid_dist = batch['high_value_grid_dist']
            n = grid_dist * self.config['grid_steps_per_m']
            gamma = self.config['discount']
            target = -(1 - gamma**n) / (1 - gamma) if self.config['gc_negative'] else gamma**n
            reachable = grid_dist < 1e4
            loss_grid = jnp.where(reachable, jnp.square(v - target), 0.0).mean()
            w_grid = self.config['w_grid']
            if self.config['grid_decay'] > 0:  # linear to 0.1 x w_grid over grid_decay updates, then held
                w_grid = w_grid * jnp.maximum(0.1, 1.0 - self.network.step / self.config['grid_decay'])
            grid_contrib = w_grid * loss_grid
            info['grid/loss_grid'] = loss_grid
            info['grid/grid_contrib'] = grid_contrib
            info['grid/reachable_frac'] = reachable.mean()
        else:
            grid_contrib = 0.0

        loss = (
            high_value_loss + high_critic_loss + high_actor_loss + low_actor_loss + phy_contrib + fk_contrib
            + grid_contrib
        )
        return loss, info

    def target_update(self, network, module_name):
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'high_critic')
        self.target_update(new_network, 'high_value')

        return self.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def sample_actions(
        self,
        observations,
        goals=None,
        seed=None,
        temperature=1.0,
        walls=None,
    ):
        """Sample actions from the actor. `walls`: (G, G) bool grid from `wall_origin` at `grid_res`, for `wall_filter`."""
        high_seed, low_seed = jax.random.split(seed)

        # High-level: rejection sampling.
        orig_observations = observations
        n_subgoals = jax.random.normal(
            high_seed,
            (
                self.config['num_samples'],
                *observations.shape[:-1],
                self.config['goal_dim'],
            ),
        )
        n_observations = jnp.repeat(jnp.expand_dims(observations, 0), self.config['num_samples'], axis=0)
        n_goals = jnp.repeat(jnp.expand_dims(goals, 0), self.config['num_samples'], axis=0)
        n_orig_observations = jnp.repeat(jnp.expand_dims(orig_observations, 0), self.config['num_samples'], axis=0)

        for i in range(self.config['flow_steps']):
            t = jnp.full((self.config['num_samples'], *observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('high_actor_flow')(n_observations, n_goals, n_subgoals, t)
            n_subgoals = n_subgoals + vels / self.config['flow_steps']

        q = self.network.select('high_critic')(n_orig_observations, goals=n_goals, actions=n_subgoals).min(axis=0)
        subgoals = n_subgoals[jnp.argmax(q)]

        if self.config['subgoal_ring'] > 0:
            # Lookahead: xy candidates on rings of r/2 and r around the robot, scored V(s, w) + V(w, g),
            # replace the flow samples. Needs xy goals (goal_dim=2), as on Spot.
            ring = self.config['subgoal_ring']
            angles = jnp.linspace(0.0, 2.0 * jnp.pi, 32, endpoint=False)
            unit = jnp.stack([jnp.cos(angles), jnp.sin(angles)], -1)
            offsets = jnp.concatenate([0.5 * ring * unit, ring * unit])
            k, batch = offsets.shape[0], observations.shape[:-1]
            cands = observations[..., :2] + offsets.reshape(k, *([1] * len(batch)), 2)
            k_states = jnp.repeat(observations[None], k, axis=0)
            k_cands = k_states.at[..., :2].set(cands)
            k_goals = jnp.repeat(goals[None], k, axis=0)
            score = self.network.select('high_value')(k_states, cands) + self.network.select('high_value')(k_cands, k_goals)
            if walls is not None:  # drop candidates whose straight line from the robot crosses a known wall cell
                frac = jnp.linspace(0.1, 1.0, 10).reshape(10, *([1] * (len(batch) + 2)))
                pts = observations[..., :2] + frac * (cands - observations[..., :2])
                idx = jnp.floor((pts - self.config['wall_origin']) / self.config['grid_res']).astype(jnp.int32)
                inside = ((idx >= 0) & (idx < walls.shape[0])).all(-1)
                hit = walls[jnp.clip(idx[..., 0], 0, walls.shape[0] - 1), jnp.clip(idx[..., 1], 0, walls.shape[1] - 1)]
                score = jnp.where((hit & inside).any(0), score - 1e6, score)
            best = jnp.argmax(score, axis=0)
            subgoals = jnp.take_along_axis(cands, best[None, ..., None], axis=0)[0]

        # Low-level: behavioral cloning.
        actions = jax.random.normal(low_seed, (*observations.shape[:-1], self.config['action_dim']))
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('low_actor_flow')(observations, subgoals, actions, t)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)

        return actions

    @classmethod
    def create(
        cls,
        seed,
        example_batch,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            example_batch: Example batch.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch['observations']
        ex_actions = example_batch['actions']
        ex_goals = example_batch['high_actor_goals']
        ex_times = ex_actions[..., :1]
        action_dim = ex_actions.shape[-1]
        goal_dim = ex_goals.shape[-1]

        # Define networks.
        high_value_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=1,
        )
        high_critic_def = GCValue(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=2,
        )

        high_actor_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=goal_dim,
            layer_norm=config['layer_norm'],
        )
        low_actor_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['layer_norm'],
        )

        network_info = dict(
            high_value=(high_value_def, (ex_observations, ex_goals)),
            target_high_value=(copy.deepcopy(high_value_def), (ex_observations, ex_goals)),
            high_critic=(high_critic_def, (ex_observations, ex_goals, ex_goals)),
            target_high_critic=(copy.deepcopy(high_critic_def), (ex_observations, ex_goals, ex_goals)),
            high_actor_flow=(high_actor_flow_def, (ex_observations, ex_goals, ex_goals, ex_times)),
            low_actor_flow=(low_actor_flow_def, (ex_observations, ex_goals, ex_actions, ex_times)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_high_critic'] = params['modules_high_critic']
        params['modules_target_high_value'] = params['modules_high_value']

        config['action_dim'] = action_dim
        config['goal_dim'] = goal_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            # Agent hyperparameters.
            agent_name='sharsa',  # Agent name.
            lr=3e-4,  # Learning rate.
            batch_size=1024,  # Batch size.
            actor_hidden_dims=(1024, 1024, 1024, 1024),  # Actor network hidden dimensions.
            value_hidden_dims=(1024, 1024, 1024, 1024),  # Value network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization.
            discount=0.999,  # Discount factor.
            tau=0.005,  # Target network update rate.
            q_agg='min',  # Aggregation function for Q values.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension (set automatically).
            goal_dim=ml_collections.config_dict.placeholder(int),  # Goal dimension (set automatically).
            value_loss_type='bce',  # Value loss type ('squared' or 'bce').
            flow_steps=10,  # Number of flow steps.
            freeze_low_actor=False,  # Zero the low-level actor loss, keeping a warm-started actor fixed.
            num_samples=32,  # Number of samples for the actor.
            subgoal_ring=0.0,  # >0: pick the subgoal on rings of this radius (m) by V(s, w) + V(w, g).
            wall_filter=False,  # With subgoal_ring: skip candidates behind cells the contact rule marked blocked.
            wall_origin=-10.0,  # xy (m) of the wall grid's lower corner; main.py builds an 80 x 80 grid at grid_res
            # Dataset hyperparameters.
            dataset_class='HGCDataset',  # Dataset class name.
            subgoal_steps=25,  # Subgoal steps.
            value_p_curgoal=0.2,  # Probability of using the current state as the value goal.
            value_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the value goal.
            value_p_randomgoal=0.3,  # Probability of using a random state as the value goal.
            value_geom_sample=False,  # Whether to use geometric sampling for future value goals.
            actor_p_curgoal=0.0,  # Probability of using the current state as the actor goal.
            actor_p_trajgoal=0.5,  # Probability of using a future state in the same trajectory as the actor goal.
            actor_p_randomgoal=0.5,  # Probability of using a random state as the actor goal.
            actor_geom_sample=True,  # Whether to use geometric sampling for future actor goals.
            gc_negative=False,  # Whether to use '0 if s == g else -1' (True) or '1 if s == g else 0' (False) as reward.

            # Physics-informed value regularization (paper Eq. 7). phy_w=0 leaves it inert.
            phy_w=0.0,
            phy_q_mode='constant',  # 'constant' | 'reward' | 'distance'
            phy_kappa=0.01,
            phy_nu=0.1,
            phy_dt=1.0,
            phy_n_samples=1,

            # Stochastic Feynman-Kac viscous regularization (agents/fk_loss.py).
            # w_fk=0 leaves it inert (matches upstream baseline behavior).
            w_fk=0.0,
            fk_kappa=0.1,  # FK slope cap. Rescale with V: ~15 under squared+gc_negative, 0.1 under bce.
            viscous_scale=0.01,
            num_walks=10,
            enable_viscous_metric=True,
            use_metric_only=False,
            fk_speed_source='constant',  # 'constant' | 'observation' (Spot: measured body speed)
            fk_aniso=False,  # Spot: sample FK neighbours in xy only, on a body-frame ellipse (forward sigma 1, lateral fk_lat)
            fk_lat=1.0,  # lateral / forward noise ratio under fk_aniso

            # Shortest-path target on the visited grid (online only: main.py:train_online builds the grid).
            grid_target=False,
            w_grid=1.0,
            grid_res=0.25,  # cell size in metres
            grid_steps_per_m=ml_collections.config_dict.placeholder(float),  # None: control_hz / forward limit
            grid_stuck_cost=0.0,  # metres added to grid edges per stuck episode ending in a cell (counts capped at 3)
            grid_decay=0,  # >0: w_grid falls linearly to 0.1 x over this many updates
        )
    )
    return config
