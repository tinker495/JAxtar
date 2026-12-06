import math
from functools import partial
from typing import Annotated, Any, Callable

import chex
import jax
import jax.numpy as jnp
import xtructure.numpy as xnp
from puxle import Puzzle
from xtructure import FieldDescriptor, Xtructurable

from neural_util.basemodel import DistanceModel
from train_util.sampling import (
    build_trajectory_consistency_edges,
    compute_diffusion_targets,
    make_diffusion_step_selector,
    prepare_shuffled_path_sampling,
    wrap_dataset_runner,
)
from train_util.trajectory_dataset_adapter import (
    create_hindsight_target_shuffled_path,
    create_hindsight_target_triangular_shuffled_path,
    create_target_shuffled_path,
)
from train_util.util import boltzmann_action_selection


def _get_datasets_with_policy(
    puzzle: Puzzle,
    preproc_fn: Callable,
    SolveConfigsAndStatesAndActions: type[Xtructurable],
    SolveConfigsAndStates: type[Xtructurable],
    q_model: DistanceModel,
    minibatch_size: int,
    target_q_params: Any,
    q_params: Any,
    shuffled_path: dict[str, chex.Array],
    key: chex.PRNGKey,
    k_max: int,
    temperature: float = 1.0 / 3.0,
    use_double_dqn: bool = False,
    diffusion_cap_slack: float = 0.2,
    include_consistency_edges: bool = False,
):
    solve_configs = shuffled_path["solve_configs"]
    states = shuffled_path["states"]

    minibatched_solve_configs = solve_configs.reshape((-1, minibatch_size))
    minibatched_states = states.reshape((-1, minibatch_size))

    def get_minibatched_datasets(key, vals):
        key, subkey, model_key = jax.random.split(key, 3)
        policy_key, target_key, online_key = jax.random.split(model_key, 3)
        solve_configs, states = vals
        # Check if the current states are already in a solved configuration.
        solved = puzzle.batched_is_solved(solve_configs, states, multi_solve_config=True)

        # Preprocess the states to be suitable for neural network input.
        preproc = jax.vmap(preproc_fn)(solve_configs, states)
        # Get the Q-values Q(s,a) for all actions 'a' in the current state 's' using the online Q-network.
        q_values = q_model.apply(q_params, preproc, training=False, rngs={"params": policy_key})
        q_values = jnp.nan_to_num(q_values, posinf=1e6, neginf=-1e6)
        # Get all possible neighbor states (s') and the costs c(s,a,s') to move to them.
        neighbors, cost = puzzle.batched_get_neighbours(
            solve_configs, states, filleds=jnp.ones(minibatch_size), multi_solve_config=True
        )  # [action_size, batch_size] [action_size, batch_size]
        cost = jnp.transpose(cost, (1, 0))
        valid_action_mask = jnp.isfinite(cost)
        has_valid_action = jnp.any(valid_action_mask, axis=1)
        q_sum_cost = jnp.where(jnp.isfinite(cost), q_values, jnp.inf)

        # Select an action 'a' probabilistically using a Boltzmann (softmax) exploration policy.
        # Actions with lower Q-values (lower cost-to-go) are more likely to be chosen.
        # Epsilon-greedy exploration is also mixed in.
        probs = boltzmann_action_selection(q_sum_cost, temperature=temperature)
        probs = jnp.where(valid_action_mask, probs, 0.0)
        probs_sum = jnp.sum(probs, axis=1, keepdims=True)
        probs = jnp.where(probs_sum > 0.0, probs / (probs_sum + 1e-8), probs)
        uniform_all = jnp.ones_like(probs) / jnp.maximum(probs.shape[1], 1)
        probs = jnp.where(has_valid_action[:, jnp.newaxis], probs, uniform_all)

        idxs = jnp.arange(q_values.shape[1])  # action_size
        actions = jax.vmap(lambda key, p: jax.random.choice(key, idxs, p=p), in_axes=(0, 0))(
            jax.random.split(subkey, q_values.shape[0]), probs
        )
        batch_size = actions.shape[0]
        # Determine the next state (s') by applying the selected action 'a'.
        selected_neighbors = jax.tree_util.tree_map(
            lambda x: x[actions, jnp.arange(batch_size), :],
            neighbors,
        )
        # Get all possible actions (a') and their costs c(s',a',s'') from the next state (s').
        _, neighbor_cost = puzzle.batched_get_neighbours(
            solve_configs,
            selected_neighbors,
            filleds=jnp.ones(minibatch_size),
            multi_solve_config=True,
        )  # [action_size, batch_size] [action_size, batch_size]
        neighbor_cost = jnp.transpose(neighbor_cost, (1, 0))  # [batch_size, action_size]
        neighbor_valid_mask = jnp.isfinite(neighbor_cost)
        has_valid_neighbor = jnp.any(neighbor_valid_mask, axis=1)
        # Check if the next state (s') is a solved state.
        selected_neighbors_solved = puzzle.batched_is_solved(
            solve_configs, selected_neighbors, multi_solve_config=True
        )
        selected_neighbors_solved = jnp.logical_or(
            selected_neighbors_solved, jnp.logical_not(has_valid_action)
        )

        # Preprocess the next states (s') for neural network input.
        preproc_neighbors = jax.vmap(preproc_fn, in_axes=(0, 0))(solve_configs, selected_neighbors)

        # --- Target Q-Value Calculation (Bellman Optimality Equation) ---
        # Use the target Q-network (with frozen parameters `target_q_params`)
        # to get the Q-values for the next state, Q_target(s', a').
        # Using a separate target network stabilizes training.
        q = q_model.apply(
            target_q_params, preproc_neighbors, training=False, rngs={"params": target_key}
        )  # [minibatch_size, action_shape]
        q = jnp.nan_to_num(q, posinf=1e6, neginf=-1e6)
        # Invalidate actions that are not reachable from the next state.
        valid_neighbor_cost = jnp.where(neighbor_valid_mask, neighbor_cost, jnp.inf)

        # Modified for Q(s,a) = c(s,a) + min_a'(Q(s',a'))
        q_next = jnp.where(neighbor_valid_mask, q, jnp.inf)

        if use_double_dqn:
            q_online = q_model.apply(
                q_params, preproc_neighbors, training=False, rngs={"params": online_key}
            )
            q_online = jnp.nan_to_num(q_online, posinf=1e6, neginf=-1e6)
            q_online = jnp.where(jnp.isfinite(valid_neighbor_cost), q_online, jnp.inf)
            best_actions = jnp.argmin(q_online, axis=1)
            min_next_q = jnp.take_along_axis(q_next, best_actions[:, jnp.newaxis], axis=1).squeeze(
                1
            )
        else:
            min_next_q = jnp.min(q_next, axis=1)

        # Ensure non-negative future cost
        min_next_q = jnp.maximum(min_next_q, 0.0)
        min_next_q = jnp.where(has_valid_neighbor, min_next_q, 0.0)

        # Base case: If the next state (s') is the solution, the future cost is 0.
        # Q(s,a) = c(s,a) + (0 if solved else min Q(s',a'))
        selected_cost = jnp.take_along_axis(cost, actions[:, jnp.newaxis], axis=1).squeeze(1)
        selected_cost = jnp.where(has_valid_action, selected_cost, 0.0)
        target_q = selected_cost + jnp.where(selected_neighbors_solved, 0.0, min_next_q)
        # If the current state (s) was already solved, its Q-value should also be 0.
        target_q = jnp.where(solved, 0.0, target_q)
        target_q = jnp.where(has_valid_action, target_q, 0.0)

        if include_consistency_edges:
            return key, (
                solve_configs,
                states,
                target_q,
                actions,
                solved,
                valid_action_mask,
            )

        return key, (
            solve_configs,
            states,
            target_q,
            actions,
            solved,
        )

    _, scanned = jax.lax.scan(
        get_minibatched_datasets,
        key,
        (minibatched_solve_configs, minibatched_states),
    )
    if include_consistency_edges:
        solve_configs, states, target_q, actions, solved, valid_action_mask = scanned
    else:
        solve_configs, states, target_q, actions, solved = scanned
        valid_action_mask = None

    solve_configs = solve_configs.reshape((-1,))
    states = states.reshape((-1,))
    target_q = target_q.reshape((-1, 1))
    actions = actions.reshape((-1, 1))
    is_solved = solved.reshape((-1,))

    trajectory_actions = shuffled_path["actions"].reshape((-1, 1))
    diffusion_q = _compute_diffusion_q(
        solve_configs,
        states,
        is_solved,
        trajectory_actions,
        shuffled_path["move_costs"],
        shuffled_path["action_costs"].reshape((-1, 1)),
        shuffled_path["parent_indices"],
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        k_max,
    )
    # Diffusion Q values describe the trajectory action; cap only rows where the
    # sampled action matches it, with optional slack to avoid one-sided noise truncation.
    same_action = actions == trajectory_actions
    target_q = jnp.where(
        same_action, jnp.minimum(target_q, diffusion_q + diffusion_cap_slack), target_q
    )

    dataset: dict[str, Any] = {
        "solve_config": solve_configs,
        "state": states,
        "distance": target_q,
        "action": actions,
    }
    if include_consistency_edges:
        edge_cost, edge_is_prev = build_trajectory_consistency_edges(
            shuffled_path["parent_indices"],
            shuffled_path["action_costs"],
            shuffled_path["move_costs"],
        )
        dataset["edge_cost"] = edge_cost
        dataset["edge_is_prev"] = edge_is_prev
        assert valid_action_mask is not None
        dataset["valid_action_mask"] = valid_action_mask.reshape((-1, puzzle.action_size))
    return dataset


def _compute_diffusion_q(
    solve_configs: chex.Array,
    states: chex.Array,
    is_solved: chex.Array,
    trajectory_actions: chex.Array,
    move_costs: chex.Array,
    action_costs: chex.Array,
    parent_indices: chex.Array,
    SolveConfigsAndStatesAndActions: type[Xtructurable],
    SolveConfigsAndStates: type[Xtructurable],
    k_max: int,
):
    raw_move_costs = move_costs.reshape((-1,))
    solve_configs_and_states_and_actions = SolveConfigsAndStatesAndActions(
        solveconfigs=solve_configs,
        states=states,
        actions=trajectory_actions.astype(jnp.int32),
    )

    # 1. Unique state-action pairs
    _, unique_state_action_idx, inverse_indices = xnp.unique_mask(
        val=solve_configs_and_states_and_actions,
        key=raw_move_costs,
        return_index=True,
        return_inverse=True,
    )
    num_unique_state_actions = unique_state_action_idx.shape[0]

    # 2. Unique states (for state-min-over-actions propagation)
    solve_configs_and_states = SolveConfigsAndStates(
        solveconfigs=solve_configs,
        states=states,
    )
    _, unique_state_idx, inverse_state_indices = xnp.unique_mask(
        val=solve_configs_and_states,
        key=raw_move_costs,
        return_index=True,
        return_inverse=True,
    )
    num_unique_states = unique_state_idx.shape[0]

    # 3. Compute diffusion using common utility
    return compute_diffusion_targets(
        initial_values=raw_move_costs[:, jnp.newaxis],
        is_solved=is_solved,
        parent_indices=parent_indices,
        action_costs=action_costs,
        raw_move_costs=raw_move_costs,
        k_max=k_max,
        inverse_indices=inverse_indices,
        num_unique=num_unique_state_actions,
        inverse_state_indices=inverse_state_indices,
        num_unique_states=num_unique_states,
    )


def _get_datasets_with_diffusion_distance(
    puzzle: Puzzle,
    preproc_fn: Callable,
    SolveConfigsAndStatesAndActions: type[Xtructurable],
    SolveConfigsAndStates: type[Xtructurable],
    q_model: DistanceModel,
    minibatch_size: int,
    target_q_params: Any,
    q_params: Any,
    shuffled_path: dict[str, chex.Array],
    key: chex.PRNGKey,
    k_max: int,
    temperature: float = 1.0 / 3.0,
    use_double_dqn: bool = False,
    include_consistency_edges: bool = False,
):
    trajectory_actions = shuffled_path["actions"].reshape((-1, 1))
    solve_configs = shuffled_path["solve_configs"]
    states = shuffled_path["states"]
    move_costs = shuffled_path["move_costs"]
    action_costs = shuffled_path["action_costs"].reshape((-1, 1))
    parent_indices = shuffled_path["parent_indices"]

    # Flatten strictly for compute_diffusion logic inside
    solve_configs_flat = solve_configs.reshape((-1,))
    states_flat = states.reshape((-1,))

    is_solved = puzzle.batched_is_solved(
        solve_configs_flat, states_flat, multi_solve_config=True
    ).reshape((-1,))

    target_q = _compute_diffusion_q(
        solve_configs_flat,
        states_flat,
        is_solved,
        trajectory_actions,
        move_costs,
        action_costs,
        parent_indices,
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        k_max,
    )

    dataset: dict[str, Any] = {
        "solve_config": solve_configs_flat,
        "state": states_flat,
        "distance": target_q,
        "action": trajectory_actions,
    }
    if include_consistency_edges:
        edge_cost, edge_is_prev = build_trajectory_consistency_edges(
            parent_indices,
            action_costs,
            move_costs,
        )
        minibatched_sc = solve_configs.reshape((-1, minibatch_size))
        minibatched_st = states.reshape((-1, minibatch_size))

        def _valid_mask_scan(_, pair):
            sc_b, st_b = pair
            _, cost_b = puzzle.batched_get_neighbours(
                sc_b, st_b, filleds=jnp.ones(minibatch_size), multi_solve_config=True
            )
            return None, jnp.isfinite(jnp.transpose(cost_b, (1, 0)))

        _, valid_masks = jax.lax.scan(_valid_mask_scan, None, (minibatched_sc, minibatched_st))
        dataset["edge_cost"] = edge_cost
        dataset["edge_is_prev"] = edge_is_prev
        dataset["valid_action_mask"] = valid_masks.reshape((-1, puzzle.action_size))
    return dataset


def get_qfunction_dataset_builder(
    puzzle: Puzzle,
    preproc_fn: Callable,
    q_model: DistanceModel,
    dataset_size: int,
    k_max: int,
    dataset_minibatch_size: int,
    using_hindsight_target: bool = True,
    using_triangular_sampling: bool = False,
    n_devices: int = 1,
    temperature: float = 1.0 / 3.0,
    use_double_dqn: bool = False,
    label: str = "td",
    diffusion_warmup_steps: int = 0,
    non_backtracking_steps: int = 3,
    diffusion_cap_slack: float = 0.2,
    include_consistency_edges: bool = False,
):
    if label not in ("td", "diffusion", "warmup_td"):
        raise ValueError(f"Unknown training label: {label!r}")
    if label == "warmup_td" and diffusion_warmup_steps <= 0:
        raise ValueError("label='warmup_td' requires diffusion_warmup_steps > 0")
    if not math.isfinite(diffusion_cap_slack) or diffusion_cap_slack < 0.0:
        raise ValueError(
            f"diffusion_cap_slack must be finite and non-negative, got {diffusion_cap_slack!r}"
        )
    (
        nn_minibatch_size,
        _,
        steps,
        jited_create_shuffled_path,
    ) = prepare_shuffled_path_sampling(
        puzzle=puzzle,
        dataset_size=dataset_size,
        k_max=k_max,
        max_batch_size=262144,
        using_hindsight_target=using_hindsight_target,
        using_triangular_sampling=using_triangular_sampling,
        include_action_costs=False,
        non_backtracking_steps=non_backtracking_steps,
        create_hindsight_target_shuffled_path=create_hindsight_target_shuffled_path,
        create_hindsight_target_triangular_shuffled_path=(
            create_hindsight_target_triangular_shuffled_path
        ),
        create_target_shuffled_path=create_target_shuffled_path,
    )

    class SolveConfigsAndStatesAndActions(Xtructurable):
        solveconfigs: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.SolveConfig)]
        states: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.State)]
        actions: Annotated[jax.Array, FieldDescriptor.tensor(dtype=jnp.int32, shape=(1,))]

    class SolveConfigsAndStates(Xtructurable):
        solveconfigs: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.SolveConfig)]
        states: Annotated[Xtructurable, FieldDescriptor.scalar(dtype=puzzle.State)]

    base_get_datasets = partial(
        _get_datasets_with_policy,
        puzzle,
        preproc_fn,
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        q_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
        use_double_dqn=use_double_dqn,
        diffusion_cap_slack=float(diffusion_cap_slack),
        include_consistency_edges=include_consistency_edges,
    )
    diffusion_get_datasets = partial(
        _get_datasets_with_diffusion_distance,
        puzzle,
        preproc_fn,
        SolveConfigsAndStatesAndActions,
        SolveConfigsAndStates,
        q_model,
        nn_minibatch_size,
        k_max=k_max,
        temperature=temperature,
        use_double_dqn=use_double_dqn,
        include_consistency_edges=include_consistency_edges,
    )

    return wrap_dataset_runner(
        dataset_size=dataset_size,
        steps=steps,
        jited_create_shuffled_path=jited_create_shuffled_path,
        base_get_datasets=base_get_datasets,
        diffusion_get_datasets=diffusion_get_datasets,
        should_use_diffusion_fn=make_diffusion_step_selector(
            label=label,
            diffusion_warmup_steps=diffusion_warmup_steps,
        ),
        n_devices=n_devices,
    )
