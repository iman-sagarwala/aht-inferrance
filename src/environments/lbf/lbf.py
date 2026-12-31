from enum import Enum
from itertools import product
from typing import Optional, Tuple, Union, Dict, Any

import chex
from flax import struct
import jax
import jax.numpy as jnp
from gymnax.environments import spaces
from jax.experimental import checkify

from ..environment import EnvState, EnvParams, Environment


# Type IDs match the simulator icon order. Levels only set the loading threshold.
MIN_EPISODE_STEPS = 100
FRUIT_REWARDS = (1, 2, 3, 4, 6)  # apple, orange, pear, mango, plum


def fruit_rewards(types):
    return jnp.asarray(FRUIT_REWARDS)[types]


class Action(Enum):
    NONE = 0
    NORTH = 1
    SOUTH = 2
    WEST = 3
    EAST = 4
    LOAD = 5


ACTION_TO_DIRECTION = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1], [0, 0]])


def get_prefs_support(n_fruit_types: int) -> chex.Array:
    return jnp.array(list(product([0.0, 1.0], repeat=n_fruit_types)))


@struct.dataclass
class LBFEnvState(EnvState):
    agent_locs: chex.Array
    agent_levels: chex.Array
    agent_types: chex.Array
    agent_features: chex.ArrayNumpy
    fruit_locs: chex.Array
    fruit_levels: chex.Array
    fruit_types: chex.Array
    fruit_consumed: chex.Array
    goals_attempted: chex.Array
    max_available_reward: float
    blocks: Optional[chex.Array] = None
    time: int


@struct.dataclass
class NPCPolicyParams:
    from_centre: bool = True
    aware_of_level: bool = False
    aware_of_prefs: bool = True


@struct.dataclass
class LBFEnvParams(EnvParams):
    learner_agent_type: int = 6
    npc_policy_params: NPCPolicyParams = NPCPolicyParams()
    npc_type_dist: chex.Array = jnp.array(-1.0)
    feature_noise: float = 0.05
    max_steps_in_episode: int = MIN_EPISODE_STEPS
    move_penalty: float = 0.03
    load_penalty: float = 0.5
    team_reward: bool = False


class LBFEnv(Environment):
    def __init__(
        self,
        grid_size: int,
        n_players: int,
        n_fruits: int,
        n_fruit_types: int,
        max_player_level: int,
        include_agent_features: bool = True,
    ):
        super().__init__()

        self.grid_size = grid_size
        self.n_players = n_players
        self.n_fruits = n_fruits
        if not 1 <= n_fruit_types <= len(FRUIT_REWARDS):
            raise ValueError("Expected 1 to 5 fruit types")
        self.n_fruit_types = n_fruit_types
        self.max_player_level = max_player_level
        self.include_agent_features = include_agent_features

        if self.include_agent_features:
            self.get_obs = self.get_obs_with_agent_features
            self.observation_space = self.observation_space_with_agent_features
        else:
            self.get_obs = self.get_obs_without_agent_features
            self.observation_space = self.observation_space_without_agent_features

        self.prefs_support = get_prefs_support(self.n_fruit_types)
        self.n_agent_types = len(self.prefs_support)
        self.default_type_dist = jnp.ones((self.n_agent_types,))
        self.default_type_dist /= self.default_type_dist.sum()

        self.rendering_initialized = False
        self.viewer = None

    def reset_env(
        self, key: chex.PRNGKey, params: LBFEnvParams
    ) -> Tuple[chex.Array, LBFEnvState]:
        """Reset environment state"""
        agent_locs, agent_levels, agent_types = self.spawn_agents(key, params)
        fruit_locs, fruit_levels, fruit_types, fruit_consumed = self.spawn_fruits(
            key, agent_locs, agent_levels
        )

        agent_features = []
        for i in range(self.n_players):
            agent_features.append(
                jax.random.multivariate_normal(
                    key,
                    self.prefs_support[agent_types[i]],
                    params.feature_noise * jnp.eye(self.n_fruit_types),
                )
            )

        state = LBFEnvState(
            agent_locs=agent_locs,
            agent_levels=agent_levels,
            agent_types=agent_types,
            agent_features=jnp.stack(agent_features, axis=0),
            fruit_locs=fruit_locs,
            fruit_levels=fruit_levels,
            fruit_types=fruit_types,
            fruit_consumed=fruit_consumed,
            goals_attempted=jnp.zeros((self.n_players, self.n_fruits), dtype=jnp.int32),
            max_available_reward=1.0,
            time=0,
        )
        max_reward = self.compute_max_available_reward(state)
        state = state.replace(max_available_reward=max_reward)
        return self.get_obs(state, 0, params), state

    def step_env(
        self,
        key: chex.PRNGKey,
        state: LBFEnvState,
        action: Union[int, float, chex.Array],
        params: LBFEnvParams,
    ) -> Tuple[chex.Array, LBFEnvState, chex.Array, chex.Array, Dict[Any, Any]]:
        """Perform single timestep state transition."""
        # A joint action is supplied by the comparison runner. The scalar
        # interface remains available for the original single-learner trainers.
        action = jnp.asarray(action, dtype=jnp.int32)
        if action.ndim:
            if action.shape != (self.n_players,):
                raise ValueError("Expected one action per player")
            actions = action
            npc_actions = actions[1:]
        else:
            npc_actions = jax.vmap(
                lambda k, i: self.oracle_policy(k, state, i)
            )(jax.random.split(key, self.n_players - 1), jnp.arange(1, self.n_players))
            actions = jnp.concatenate([action[None], npc_actions], dtype=jnp.int32)
        npc_goals = jnp.full_like(npc_actions, 5)
        penalty = jnp.where(actions[0] == Action.LOAD.value, params.load_penalty, params.move_penalty)
        r = -jnp.where(actions[0] == Action.NONE.value, 0.0, penalty)

        # check valid actions
        valid_actions = jax.vmap(
            self.is_valid_action, in_axes=(0, 0, None), out_axes=0
        )(actions, jnp.arange(self.n_players), state)
        actions = jnp.where(valid_actions, actions, Action.NONE.value)

        # PROCESS MOVEMENTS
        new_locs = jnp.copy(state.agent_locs)
        for i in range(self.n_players):
            maybe_new_loc = state.agent_locs[i] + ACTION_TO_DIRECTION[actions[i]]
            occupied_by_agent = jnp.any(jnp.all(new_locs == maybe_new_loc, axis=-1))
            occupied_by_fruit = jnp.any(
                jnp.logical_and(
                    jnp.all(state.fruit_locs == maybe_new_loc, axis=-1),
                    jnp.logical_not(state.fruit_consumed),
                )
            )
            occupied = occupied_by_agent | occupied_by_fruit
            # All starting cells stay blocked through this simultaneous step.
            occupied |= jnp.any(jnp.all(state.agent_locs == maybe_new_loc, axis=-1))
            if state.blocks is not None:
                occupied |= jnp.any(jnp.all(state.blocks == maybe_new_loc, axis=-1))
            new_locs = new_locs.at[i].set(
                jnp.where(occupied, state.agent_locs[i], maybe_new_loc)
            )

        # PROCESS FRUIT COLLECTION
        trying_to_load = (actions == Action.LOAD.value).astype(int)
        consumed = state.fruit_consumed.copy()
        goals_attempted = jnp.zeros_like(state.goals_attempted)
        for i in range(self.n_fruits):
            # determine if fruit is successfully collected
            attempting = self.adjacent_agents(i, state) * trying_to_load
            goals_attempted = goals_attempted.at[:, i].add(attempting)
            level_sum = (state.agent_levels * attempting).sum()
            success = ((level_sum >= state.fruit_levels[i]) & (~consumed[i])).astype(
                int
            )

            # increment reward
            r_ = self.compute_reward(
                state.agent_types[0],
                state.fruit_types[i],
                state.fruit_levels[i],
            )
            r_ += jnp.where(r_ > 0, params.load_penalty, 0.0)
            r += r_ * success * jnp.where(params.team_reward, 1, attempting[0])
            # remove fruit (mark as consumed)
            consumed = consumed.at[i].set(consumed[i] | (success > 0))

        # Update state dict and evaluate termination conditions
        new_state = LBFEnvState(
            agent_locs=new_locs,
            blocks=state.blocks,
            agent_levels=state.agent_levels,
            agent_types=state.agent_types,
            agent_features=state.agent_features,
            fruit_locs=state.fruit_locs,
            fruit_levels=state.fruit_levels,
            fruit_types=state.fruit_types,
            fruit_consumed=consumed,
            goals_attempted=state.goals_attempted | goals_attempted,
            max_available_reward=state.max_available_reward,
            time=state.time + 1,
        )
        new_obs = self.get_obs(new_state, 0, params)
        done = self.is_terminal(new_state, params)

        return (  # type: ignore
            jax.lax.stop_gradient(new_obs),
            jax.lax.stop_gradient(new_state),
            r,
            done,
            {
                "attempted": new_state.goals_attempted[0],
                "teammate_obs": self.get_obs(new_state, 1, params),
                "teammate_action": npc_actions[0],
                "teammate_current_goal": npc_goals[0],
            },
        )

    def compute_reward(
        self, agent_type: int, fruit_type: int, fruit_level: int
    ) -> chex.Array:
        return fruit_rewards(fruit_type)

    def compute_max_available_reward(self, state: LBFEnvState) -> chex.Array:
        attainable = state.fruit_levels <= state.agent_levels.sum()
        return jnp.sum(fruit_rewards(state.fruit_types) * attainable)

    def is_valid_action(
        self,
        action: chex.Array,
        agent_idx: chex.Array,
        state: LBFEnvState,
    ) -> chex.Array:
        """Check if action is valid for agent at agent_idx."""
        new_pos = state.agent_locs[agent_idx] + ACTION_TO_DIRECTION[action]
        out_of_bounds = jnp.logical_or(
            jnp.any(new_pos < 0), jnp.any(new_pos >= self.grid_size)
        )
        return jnp.logical_not(out_of_bounds)

    def adjacent_fruit(self, agent_idx: chex.Array, state: LBFEnvState) -> chex.Array:
        """return index of first adjacent fruit or -1 if no adjacent fruit"""
        agent_pos = state.agent_locs[agent_idx]
        is_adjacent = jnp.logical_and(
            jnp.abs(state.fruit_locs - agent_pos).sum(axis=-1) == 1,
            jnp.logical_not(state.fruit_consumed),
        )
        return jnp.where(is_adjacent, size=1, fill_value=-1)[0][0]

    def adjacent_agents(self, fruit_idx: int, state: LBFEnvState) -> chex.Array:
        agent_dists = jnp.abs(state.agent_locs - state.fruit_locs[fruit_idx]).sum(
            axis=-1
        )
        return (agent_dists == 1.0).astype(int)

    def spawn_agents(
        self, key: chex.PRNGKey, params: LBFEnvParams
    ) -> Tuple[chex.Array, chex.Array, chex.Array]:
        # sample types
        type_dist: chex.Array = jnp.where(  # type: ignore
            params.npc_type_dist == -1.0, self.default_type_dist, params.npc_type_dist
        )
        type_dist /= type_dist.sum()
        npc_types = jax.random.choice(
            key, jnp.arange(self.n_agent_types), (self.n_players - 1,), p=type_dist
        )
        types = jnp.concatenate([jnp.array([params.learner_agent_type]), npc_types])

        # sample levels
        levels = jnp.ones((self.n_players,), dtype=jnp.int32)
        levels = jax.random.randint(
             key, (self.n_players,), 1, self.max_player_level + 1
         )

        # sample positions
        positions = jax.random.permutation(key, jnp.arange(self.grid_size**2))[
            : self.n_players
        ]
        positions = jnp.unravel_index(positions, (self.grid_size, self.grid_size))
        positions = jnp.stack(positions, axis=-1)

        return positions, levels, types

    def spawn_fruits(
        self, key: chex.PRNGKey, agent_locs: chex.Array, agent_levels: chex.Array
    ) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        # sample types
        key, type_key, level_key = jax.random.split(key, 3)
        types = jax.random.randint(type_key, (self.n_fruits,), 0, self.n_fruit_types)

        # sample levels
        max_level = agent_levels.sum()
        levels = jax.random.randint(level_key, (self.n_fruits,), 1, max_level + 1)

        # initialize positions array with -1s
        positions = jnp.full((self.n_fruits, 2), -1, dtype=jnp.int32)

        def cond_fn(state):
            i, _, _, _ = state
            return i < self.n_fruits

        def body_fn(state):
            i, positions, key, valid_mask = state
            key, subkey = jax.random.split(key)

            # update valid_mask based on previously placed fruits
            def update_mask(j, mask):
                fruit_pos = positions[j]
                valid_update = (fruit_pos != jnp.array([-1, -1])).all()

                # calculate taxicab distances from this fruit to all grid positions
                y_coords = jnp.arange(self.grid_size)[:, None]
                x_coords = jnp.arange(self.grid_size)[None, :]
                y_dists = jnp.abs(y_coords - fruit_pos[0])
                x_dists = jnp.abs(x_coords - fruit_pos[1])
                taxicab_dists = y_dists + x_dists

                # mark positions with taxicab distance < 3 as invalid
                invalid_positions = taxicab_dists < 3
                updated_mask = jnp.where(invalid_positions, 0.0, mask)

                return jnp.where(valid_update, updated_mask, mask)

            # apply mask updates from all previously placed fruits
            updated_mask = jax.lax.fori_loop(0, i, update_mask, valid_mask)
            probs = updated_mask.reshape(-1)
            sum_probs = probs.sum()

            # handle case where there are no valid positions left
            has_valid_positions = sum_probs > 0
            normalized_probs = jnp.where(
                has_valid_positions,
                probs / sum_probs,
                jnp.ones_like(probs) / probs.shape[0],
            )

            # select position for this fruit
            pos_idx = jax.random.choice(
                subkey, jnp.arange(self.grid_size**2), (1,), p=normalized_probs
            )[0]
            pos = jnp.unravel_index(pos_idx, (self.grid_size, self.grid_size))

            # update positions array
            new_positions = positions.at[i].set(jnp.array(pos))
            positions_to_use = jnp.where(has_valid_positions, new_positions, positions)
            return i + 1, positions_to_use, key, valid_mask

        # place fruits one by one
        valid_mask = jnp.ones((self.grid_size, self.grid_size), dtype=jnp.float32)
        valid_mask = valid_mask.at[agent_locs].set(0.0)
        _, positions, _, _ = jax.lax.while_loop(
            cond_fn, body_fn, (0, positions, key, valid_mask)
        )

        return positions, levels, types, jnp.zeros((self.n_fruits,), dtype=jnp.int32)

    def get_obs_without_agent_features(
        self, state: LBFEnvState, agent_idx: int, params: LBFEnvParams, key=None
    ) -> chex.Array:
        fruit_chunk_len, agent_chunk_len = 3 + self.n_fruit_types, 3

        def get_fruit_chunk(idx):
            feats = jax.nn.one_hot(state.fruit_types[idx], self.n_fruit_types)
            chunk = jnp.array([*state.fruit_locs[idx], state.fruit_levels[idx], *feats])
            # if fruit is consumed, set all values to -1
            return jnp.where(state.fruit_consumed[idx], -1, chunk)

        def get_agent_chunk(idx):
            return jnp.array([*state.agent_locs[idx], state.agent_levels[idx]])

        # initialize observation vector
        obs = jnp.zeros(
            ((fruit_chunk_len * self.n_fruits) + (agent_chunk_len * self.n_players)),
            dtype=jnp.float32,
        )

        # fruits
        for i in range(self.n_fruits):
            chunk = get_fruit_chunk(i)
            start, end = fruit_chunk_len * i, fruit_chunk_len * (i + 1)
            obs = obs.at[start:end].set(chunk)

        # agents
        agent_chunks = [get_agent_chunk(agent_idx)]
        idx_list = list(range(self.n_players))
        for i in idx_list[:agent_idx] + idx_list[agent_idx + 1 :]:
            agent_chunks.append(get_agent_chunk(i))
        agent_chunks = jnp.concatenate(agent_chunks, axis=0)
        obs = obs.at[(fruit_chunk_len * self.n_fruits) :].set(agent_chunks)

        return obs

    def get_obs_with_agent_features(self, state: LBFEnvState, agent_idx: int, params: LBFEnvParams, key=None) -> chex.Array:  # type: ignore
        """Applies observation function to state."""
        chunk_len = 3 + self.n_fruit_types

        def get_fruit_chunk(idx):
            feats = jax.nn.one_hot(state.fruit_types[idx], self.n_fruit_types)
            chunk = jnp.array([*state.fruit_locs[idx], state.fruit_levels[idx], *feats])
            # if fruit is consumed, set all values to -1
            return jnp.where(state.fruit_consumed[idx], -1, chunk)

        def get_agent_chunk(idx):
            return jnp.array(
                [
                    *state.agent_locs[idx],
                    state.agent_levels[idx],
                    *state.agent_features[idx],
                ]
            )

        # initialize observation vector
        agent_chunks_len = (chunk_len * self.n_players) - self.n_fruit_types
        obs = jnp.zeros(
            ((chunk_len * self.n_fruits) + agent_chunks_len), dtype=jnp.float32
        )

        # fruits
        for i in range(self.n_fruits):
            chunk = get_fruit_chunk(i)
            start, end = chunk_len * i, chunk_len * (i + 1)
            obs = obs.at[start:end].set(chunk)

        # agents
        agent_chunks = [
            get_agent_chunk(agent_idx)[:3]
        ]  # only include loc and level for agent_idx
        idx_list = list(range(self.n_players))
        for i in idx_list[:agent_idx] + idx_list[agent_idx + 1 :]:
            agent_chunks.append(get_agent_chunk(i))
        agent_chunks = jnp.concatenate(agent_chunks, axis=0)
        obs = obs.at[(chunk_len * self.n_fruits) :].set(agent_chunks)

        return obs

    def is_terminal(self, state: LBFEnvState, params: LBFEnvParams) -> chex.Array:  # type: ignore
        """Check whether state is terminal."""
        max_steps_reached = state.time >= params.max_steps_in_episode
        all_fruits_consumed = state.fruit_consumed.all()
        return (state.time >= MIN_EPISODE_STEPS) & (max_steps_reached | all_fruits_consumed)

    def action_space(self, params: Optional[LBFEnvParams] = None) -> spaces.Discrete:
        """Action space of the environment."""
        return spaces.Discrete(len(Action))

    def observation_space_without_agent_features(
        self, params: Optional[LBFEnvParams]
    ) -> spaces.Box:
        """Observation space of the environment."""
        fruit_chunk_len, agent_chunk_len = 3 + self.n_fruit_types, 3
        obs_len = (fruit_chunk_len * self.n_fruits) + (agent_chunk_len * self.n_players)

        min_obs = -1.0 * jnp.ones((obs_len,), dtype=jnp.float32)

        max_loc = self.grid_size - 1
        max_fruit_level = 2 + self.max_player_level
        max_fruit_chunk = jnp.array(
            [max_loc, max_loc, max_fruit_level, *jnp.ones(self.n_fruit_types)]
        )
        max_agent_chunk = jnp.array([max_loc, max_loc, self.max_player_level])

        max_obs = jnp.concatenate(
            ([max_fruit_chunk] * self.n_fruits) + ([max_agent_chunk] * self.n_players)
        )

        return spaces.Box(min_obs, max_obs, shape=(obs_len,), dtype=jnp.float32)

    def observation_space_with_agent_features(
        self, params: Optional[LBFEnvParams]
    ) -> spaces.Box:
        """Observation space of the environment."""
        chunk_len = 3 + self.n_fruit_types
        obs_len = (chunk_len * self.n_fruits) + (chunk_len * self.n_players) - self.n_fruit_types

        min_obs = -1.0 * jnp.ones((obs_len,), dtype=jnp.float32)

        max_loc = self.grid_size - 1
        max_fruit_level = self.n_fruits * self.max_player_level
        max_fruit_chunk = jnp.array(
            [
                max_loc,
                max_loc,
                max_fruit_level,
                *jnp.ones(self.n_fruit_types),
            ]
        )
        max_features = 2 * jnp.ones(self.n_fruit_types)
        max_agent_chunk = jnp.array(
            [
                max_loc,
                max_loc,
                self.max_player_level,
                *max_features,
            ]
        )

        max_obs = jnp.concatenate(
            ([max_fruit_chunk] * self.n_fruits)
            + [max_agent_chunk[:3]]
            + [max_agent_chunk] * (self.n_players - 1)
        )

        return spaces.Box(min_obs, max_obs, shape=(obs_len,), dtype=jnp.float32)

    def get_type(self, obs: chex.Array) -> chex.Array:
        type_vec = obs[-self.n_agent_types :]
        return jnp.argmax(type_vec)

    def get_setting(self, obs: chex.Array) -> chex.Array:
        type = self.get_type(obs)
        return jnp.array([0, 0, 1, 1, 1, 1, 2, 2])[type]

    @property
    def name(self) -> str:
        """Environment name."""
        return "lbf"

    @property
    def num_actions(self) -> int:
        """Number of actions possible in environment."""
        return len(Action)

    @property
    def default_params(self) -> LBFEnvParams:
        return LBFEnvParams()

    def _init_render(self):
        from .rendering import Viewer

        self.viewer = Viewer((self.grid_size, self.grid_size))
        self.rendering_initialized = True

    def render(self, state: LBFEnvState, mode="human"):
        if not self.rendering_initialized:
            self._init_render()
        if self.viewer is None:
            return
        return_rgb = mode == "rgb_array"
        return self.viewer.render(state, return_rgb_array=return_rgb)

    def close(self):
        if self.viewer:
            self.viewer.close()

    def centre_of_players(self, state: LBFEnvState) -> chex.Array:
        return jnp.round(state.agent_locs.mean(axis=0)).astype(int)

    def _astar_to_fruit(self, start, fruit, state):
        """Return shortest walking distance and first action to a loading tile."""
        n = self.grid_size
        ids = jnp.arange(n * n, dtype=jnp.int32)
        cells = jnp.stack((ids // n, ids % n), axis=1)
        source = start[0] * n + start[1]
        occupied = jnp.all(cells[:, None] == state.agent_locs, axis=-1).any(axis=1)
        fruits = jnp.all(cells[:, None] == state.fruit_locs, axis=-1)
        blocked = occupied | (fruits & ~state.fruit_consumed).any(axis=1)
        if state.blocks is not None:
            blocked |= jnp.all(cells[:, None] == state.blocks, axis=-1).any(axis=1)
        # The goal is any free square one step from the fruit.
        h = jnp.abs(cells - fruit).sum(axis=1) - 1
        g = jnp.full(ids.shape, jnp.inf).at[source].set(0)
        first = jnp.full(ids.shape, Action.NONE.value, dtype=jnp.int32)
        first = first.at[source].set(Action.LOAD.value)
        closed = blocked.at[source].set(False)

        def next_cell(g, closed):
            return jnp.argmin(jnp.where(closed, jnp.inf, g + h))

        def searching(carry):
            g, closed, _ = carry
            u = next_cell(g, closed)
            return ~closed[u] & jnp.isfinite(g[u]) & (h[u] != 0)

        def expand(carry):
            g, closed, first = carry
            u = next_cell(g, closed)
            delta = cells - cells[u]
            adjacent = jnp.abs(delta).sum(axis=1) == 1
            improve = adjacent & ~closed & (g[u] + 1 < g)
            # Action IDs 1..4 correspond to north, south, west, east.
            direction = jnp.where(delta[:, 0] != 0,
                                  jnp.where(delta[:, 0] < 0, 1, 2),
                                  jnp.where(delta[:, 1] < 0, 3, 4))
            step = jnp.where(u == source, direction, first[u])
            return (jnp.where(improve, g[u] + 1, g),
                    closed.at[u].set(True),
                    jnp.where(improve, step, first).astype(jnp.int32))

        g, closed, first = jax.lax.while_loop(searching, expand, (g, closed, first))
        u = next_cell(g, closed)
        found = ~closed[u] & jnp.isfinite(g[u]) & (h[u] == 0)
        return (jnp.where(found, g[u], jnp.inf),
                jnp.where(found, first[u], Action.NONE.value))

    # Archived five-cell visibility and random exploration experiment.
    # The local midpoint snippet below belongs inside oracle_policy,
    # replacing centre_of_players, not inside original_oracle_policy.
    # def oracle_policy(
    # self, key: chex.PRNGKey, state: LBFEnvState,
    # agent_idx: int, visibility_radius: int = 5
    # ) -> chex.Array:
    #     start = state.agent_locs[agent_idx]
    #         # Identify agents within visibility radius
    #     visible = jnp.max(
    #         jnp.abs(state.agent_locs - start),
    #         axis=-1
    #     ) <= visibility_radius
    #         # Identify fruits within visibility radius
    #     visible_fruits = jnp.max(
    #         jnp.abs(state.fruit_locs - start),
    #         axis=-1
    #     ) <= visibility_radius
    #     distances, actions = jax.vmap(
    #         lambda fruit: self._astar_to_fruit(start, fruit, state)
    #     )(state.fruit_locs)
    #
    #
    #     # Assume full team support for valuation. Only adjacent loaders contribute in step_env.
    #     # Assume cooperation with visible teammates
    #     available_ability = jnp.sum(
    #         jnp.where(visible, state.agent_levels, 0)
    #     )
    #     attainable = state.fruit_levels <= available_ability
    #    #restrict available fruits to what is within the radius and visible and nonconsumed
    #     valid = (
    #         ~state.fruit_consumed
    #         & visible_fruits
    #         & attainable
    #         & jnp.isfinite(distances)
    #     )
    #     values = jnp.where(valid, fruit_rewards(state.fruit_types), 0)
    #     # Shared ranking ignores temporary player occupancy, unlike real movement.
    #     centre = self.centre_of_players(state)
    #     terrain = state.replace(agent_locs=state.agent_locs[:0])
    #     mid_dist = self.fruit_distances(terrain, centre) + 1
    #     mid_dist = jnp.where(jnp.all(state.fruit_locs == centre, axis=1), 0, mid_dist)
    #     # If the virtual centre is isolated, retain reachable candidates in index order.
    #     mid_dist = jnp.minimum(mid_dist, self.grid_size ** 2 + 1)
    #     best = jnp.argmin(
    #         jnp.where(valid & (values == values.max()), mid_dist, jnp.inf)
    #     )
    #     has_target = valid.any()
    #     # Explore when no attainable target is visible
    #     move_actions = jnp.array([
    #         Action.NORTH.value,
    #         Action.SOUTH.value,
    #         Action.WEST.value,
    #         Action.EAST.value,
    #     ])
    #
    #     legal = jax.vmap(
    #         lambda a: self.is_valid_action(a, agent_idx, state)
    #     )(move_actions)
    #
    #     explore_key = jax.random.fold_in(key, state.time)
    #     explore_key = jax.random.fold_in(explore_key, agent_idx)
    #
    #     scores = jax.random.uniform(explore_key, (4,))
    #
    #     explore_action = jnp.where(
    #         legal.any(),
    #         move_actions[jnp.argmax(jnp.where(legal, scores, -1.0))],
    #         Action.NONE.value
    #     )
    #
    #     action = jnp.where(
    #         has_target,
    #         actions[best],
    #         explore_action
    #     )
    #     jax.debug.print(
    #         "t={t} agent={i} "
    #         "visible={visible} ability={ability} "
    #         "midpoint={centre} "
    #         "visible_fruits={fruits} "
    #         "distances={distances} values={values} "
    #         "target={target} action={action}",
    #
    #         t=state.time,
    #         i=agent_idx,
    #         visible=visible,
    #         ability=available_ability,
    #         centre=centre,
    #         fruits=visible_fruits,
    #         distances=distances,
    #         values=values,
    #         target=jnp.where(has_target, best, -1),
    #         action=action,
    #     )
    #     return action
    #     # Calculate midpoint using visible agents only
    #     centre = jnp.round(
    #         jnp.sum(
    #             state.agent_locs * visible[:, None],
    #             axis=0
    #         ) / jnp.sum(visible)
    #     ).astype(jnp.int32)

    def oracle_policy(
        self, key: chex.PRNGKey, state: LBFEnvState, agent_idx: int
    ) -> chex.Array:
        start = state.agent_locs[agent_idx]
        distances, actions = jax.vmap(
            lambda fruit: self._astar_to_fruit(start, fruit, state)
        )(state.fruit_locs)

        # Assume full team support for valuation. Only adjacent loaders contribute in step_env.
        available_ability = state.agent_levels.sum()
        attainable = state.fruit_levels <= available_ability
        valid = ~state.fruit_consumed & attainable & jnp.isfinite(distances)
        values = jnp.where(valid, fruit_rewards(state.fruit_types), 0)
        # Shared ranking ignores temporary player occupancy, unlike real movement.
        centre = self.centre_of_players(state)
        terrain = state.replace(agent_locs=state.agent_locs[:0])
        mid_dist = self.fruit_distances(terrain, centre) + 1
        mid_dist = jnp.where(jnp.all(state.fruit_locs == centre, axis=1), 0, mid_dist)
        # If the virtual centre is isolated, retain reachable candidates in index order.
        mid_dist = jnp.minimum(mid_dist, self.grid_size ** 2 + 1)
        best = jnp.argmin(
            jnp.where(valid & (values == values.max()), mid_dist, jnp.inf)
        )
        has_target = valid.any()
        action = jnp.where(has_target, actions[best], Action.NONE.value)
        jax.debug.print(
            "t={t} agent={i} team_ability={ability} "
            "midpoint_cost={mid} distances={distances} values={values} target={target} action={action}",
            t=state.time, i=agent_idx, ability=available_ability,
            mid=mid_dist, distances=distances, values=values,
            target=jnp.where(has_target, best, -1), action=action,
        )
        return action

    # Max Taylor-Davies, 11d3c12. Inline the original Manhattan distance
    # because fruit_distances() now uses A*. Every player contributes to the midpoint.
    def original_oracle_policy(
        self, key: chex.PRNGKey, state: LBFEnvState, agent_idx: int, axis_choice=None
    ) -> chex.Array:
        self_idx = agent_idx
        own_fruit_vals = self.fruit_values(state, self_idx)

        attainable = state.fruit_levels <= state.agent_levels.sum()

        own_fruit_vals *= attainable.astype(int)

        centre = self.centre_of_players(state)
        distances = jnp.abs(state.fruit_locs - centre).sum(axis=-1)
        distances = jnp.where(
            own_fruit_vals == own_fruit_vals.max(), distances, jnp.inf
        )
        best = jnp.argmin(distances)

        action = self.load_or_move_towards(
            key, state.agent_locs[self_idx], state.fruit_locs[best], state, axis_choice
        )

        return jnp.where(own_fruit_vals.max() == 0, Action.NONE.value, action)

    def fruit_distances(self, state: LBFEnvState, pos: chex.Array):

        def distance_to_fruit(fruit):
            distance, _ = self._astar_to_fruit(pos, fruit, state)
            return distance

        return jax.vmap(distance_to_fruit)(state.fruit_locs)

    def fruit_values(
        self, state: LBFEnvState, agent_idx, include_consumed=False
    ) -> chex.Array:
        vals = fruit_rewards(state.fruit_types)
        consumed_val = jnp.where(include_consumed, 1, 0)
        return vals * jnp.where(state.fruit_consumed, consumed_val, 1)

    def load_or_move_towards(
        self,
        key: chex.PRNGKey,
        agent_pos: chex.Array,
        fruit_pos: chex.Array,
        state: LBFEnvState,
        axis_choice=None,
    ) -> chex.Array:
        distance = jnp.abs(fruit_pos - agent_pos).sum()

        # first get the locations of tiles adjacent to fruit_pos
        adjacents = jnp.array(
            [
                [fruit_pos[0] - 1, fruit_pos[1]],
                [fruit_pos[0] + 1, fruit_pos[1]],
                [fruit_pos[0], fruit_pos[1] - 1],
                [fruit_pos[0], fruit_pos[1] + 1],
            ]
        )

        # then check which adjacent locations are valid targets
        # i.e. not out of bounds and not occupied by another agent or fruit
        valid = jnp.zeros((4,), dtype=jnp.int32)
        for i in range(4):
            out_of_bounds = jnp.logical_or(
                jnp.any(adjacents[i] < 0), jnp.any(adjacents[i] >= self.grid_size)
            )
            occupied_by_agent = jnp.any(
                jnp.all(state.agent_locs == adjacents[i], axis=-1)
            )
            occupied_by_fruit = jnp.any(
                jnp.all(state.fruit_locs == adjacents[i], axis=-1)
            )
            occupied = jnp.logical_or(occupied_by_agent, occupied_by_fruit)
            if state.blocks is not None:
                occupied |= jnp.any(jnp.all(state.blocks == adjacents[i], axis=-1))
            valid = valid.at[i].set(
                jnp.logical_not(jnp.logical_or(out_of_bounds, occupied))
            )

        # find the closest valid adjacent location
        distances = jnp.abs(adjacents - agent_pos).sum(axis=-1)
        distances = jnp.where(valid, distances, jnp.inf)
        closest = adjacents[distances.argmin()]

        # get the direction to move in
        direction = jnp.sign(closest - agent_pos)
        vertical_action = (Action.NORTH.value * (direction[0] == -1)) + (
            Action.SOUTH.value * (direction[0] == 1)
        )
        horizontal_action = (Action.WEST.value * (direction[1] == -1)) + (
            Action.EAST.value * (direction[1] == 1)
        )

        # randomly choose between vertical and horizontal movement if both are valid
        choice = jax.random.randint(key, (), 0, 2) if axis_choice is None else axis_choice
        move_action = jnp.where(choice == 0, vertical_action, horizontal_action)

        # if move action is 0, set move action to the maximum of the two
        move_action = jnp.where(
            move_action == 0,
            jnp.maximum(vertical_action, horizontal_action),
            move_action,
        )

        # if we're adjacent to the fruit, load it, otherwise return move action
        return jnp.where(distance == 1, Action.LOAD.value, move_action)

    def heuristic_policy(
        self,
        key: chex.PRNGKey,
        state: LBFEnvState,
        agent_idx: int,
        params: NPCPolicyParams,
    ) -> Tuple[chex.Array, chex.Array]:
        agent_pos = state.agent_locs[agent_idx]
        centre = self.centre_of_players(state)
        start = jnp.where(params.from_centre, centre, agent_pos)

        values = self.fruit_values(state, agent_idx)
        min_value = jnp.where(params.aware_of_prefs, values.max(), values.min())
        max_level = jnp.where(
            params.aware_of_level, state.agent_levels[agent_idx], jnp.inf
        )

        dists = self.fruit_distances(state, start)
        dists = jnp.where(
            (values < min_value)
            | (values == 0)
            | (state.fruit_levels > max_level)
            | state.fruit_consumed,
            jnp.inf,
            dists,
        )

        best = jnp.argmin(dists)
        action = self.load_or_move_towards(
            key, state.agent_locs[agent_idx], state.fruit_locs[best], state
        )
        action = jnp.where(dists[best] == jnp.inf, Action.NONE.value, action)
        goal = jnp.where(dists[best] == jnp.inf, 5, best)
        return action, goal


def make(
    grid_size=8,
    n_players=2,
    n_fruits=5,
    n_fruit_types=5,
    max_player_level=2,
    include_agent_features=True,
) -> Tuple[LBFEnv, LBFEnvParams]:
    env = LBFEnv(
        grid_size=grid_size,
        n_players=n_players,
        n_fruits=n_fruits,
        n_fruit_types=n_fruit_types,
        max_player_level=max_player_level,
        include_agent_features=include_agent_features,
    )
    return env, env.default_params
