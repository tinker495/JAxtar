"""Stage 1 unified neural model accuracy evaluator over a frozen DistanceEvalSet."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from puxle import Puzzle

from helpers.eval_set import DistanceEvalSet
from helpers.metrics import (
    AccuracyReport,
    build_accuracy_bins,
    compute_distance_accuracy_metrics,
)
from neural_util.neural_distance_base import NeuralDistanceBase
from qfunction.neuralq.neuralq_base import NeuralQFunction


@partial(jax.jit, static_argnums=2)
def _pad_pairs(solve_configs: Any, states: Any, size: int) -> tuple[Any, Any]:
    # Share one index vector across leaves and avoid materializing the tail twice.
    rows = jnp.minimum(jnp.arange(size, dtype=jnp.int32), states.shape[0] - 1)
    return solve_configs[rows], states[rows]


def _pad_and_chunk_pairs(
    solve_configs: Any,
    states: Any,
    chunk_size: int,
) -> tuple[Any, Any, int]:
    """Repeat-last-row pad and reshape ``(solve_configs, states)`` into scan chunks."""
    n_valid = int(states.shape[0])
    num_chunks = (n_valid + chunk_size - 1) // chunk_size
    padded_total = num_chunks * chunk_size
    if padded_total > n_valid:
        solve_configs, states = _pad_pairs(solve_configs, states, padded_total)

    return (
        solve_configs.reshape((num_chunks, chunk_size)),
        states.reshape((num_chunks, chunk_size)),
        padded_total,
    )


def _compute_valid_action_mask(
    puzzle: Puzzle,
    solve_configs: Any,
    states: Any,
) -> np.ndarray:
    """Compute `(N, action_size)` valid-action mask in action-bounded chunks."""
    n_valid = int(states.shape[0])
    action_size = int(puzzle.action_size)
    chunk_size = max(1, min(n_valid, 16384 // max(1, action_size)))
    sc_chunks, st_chunks, padded_total = _pad_and_chunk_pairs(solve_configs, states, chunk_size)
    filleds = jnp.ones((chunk_size,), dtype=jnp.bool_)

    @jax.jit
    def _chunk_valid_mask() -> jax.Array:
        def _body(_carry: None, chunk: tuple[Any, Any]) -> tuple[None, jax.Array]:
            sc_c, st_c = chunk
            _, costs = puzzle.batched_get_neighbours(sc_c, st_c, filleds, multi_solve_config=True)
            return None, jnp.isfinite(costs).T

        _, masks = jax.lax.scan(_body, None, (sc_chunks, st_chunks))
        return masks.reshape((padded_total, action_size))[:n_valid]

    valid_mask = np.asarray(jax.device_get(_chunk_valid_mask()), dtype=bool)
    empty_rows = np.flatnonzero(~np.any(valid_mask, axis=1))
    if empty_rows.size > 0:
        raise ValueError(
            f"Detected {empty_rows.size} positive-distance eval state(s) with 0 valid actions "
            f"for puzzle '{type(puzzle).__name__}' (first index={int(empty_rows[0])})."
        )
    return valid_mask


class ModelAccuracyEvaluator:
    """Single-scan JIT accuracy evaluator for ``NeuralHeuristic`` and ``NeuralQFunction``.

    Construct strictly after ``to_inference(...)`` when evaluating inference checkpoints so
    the compiled ``lax.scan`` captures the serving Flax module.
    """

    def __init__(
        self,
        search_model: NeuralDistanceBase,
        eval_set: DistanceEvalSet,
        *,
        batch_size: int = 8192,
    ) -> None:
        if not isinstance(search_model, NeuralDistanceBase):
            raise TypeError(
                f"ModelAccuracyEvaluator requires NeuralDistanceBase, got {type(search_model).__name__}."
            )
        n_valid = int(eval_set.distances.shape[0])
        if n_valid == 0:
            raise ValueError("DistanceEvalSet must contain at least one state.")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")

        self.search_model = search_model
        self.eval_set = eval_set
        self.is_qfunction = isinstance(search_model, NeuralQFunction)
        self.model_role = search_model.role
        self.estimator_label = "min_a Q(s, a)" if self.is_qfunction else "h(s)"
        self._n_valid = n_valid

        chunk_size = max(1, min(int(batch_size), n_valid))
        sc_chunks, st_chunks, padded_total = _pad_and_chunk_pairs(
            eval_set.solve_configs, eval_set.states, chunk_size
        )
        model = search_model.model
        pre_process = search_model.pre_process
        post_process = search_model.post_process

        @jax.jit
        def _predict(eval_params: dict[str, Any]) -> jax.Array:
            def _scan_body(_carry: None, chunk: tuple[Any, Any]) -> tuple[None, jax.Array]:
                sc_chunk, st_chunk = chunk
                x_chunk = jax.vmap(pre_process)(sc_chunk, st_chunk)
                raw = model.apply(
                    eval_params,
                    x_chunk,
                    training=False,
                    rngs={"params": jax.random.PRNGKey(0)},
                )
                return None, jnp.asarray(post_process(raw), dtype=jnp.float32)

            _, chunk_preds = jax.lax.scan(_scan_body, None, (sc_chunks, st_chunks))
            return chunk_preds.reshape((padded_total, *chunk_preds.shape[2:]))[:n_valid]

        self._predict = _predict
        self._valid_action_mask: np.ndarray | None = (
            _compute_valid_action_mask(search_model.puzzle, eval_set.solve_configs, eval_set.states)
            if self.is_qfunction
            else None
        )

    def evaluate(self, eval_params: dict[str, Any] | None = None) -> AccuracyReport:
        """Evaluate ``eval_params`` (defaulting to ``search_model.params``) in one scan."""
        params = self.search_model.params if eval_params is None else eval_params
        raw_preds = np.asarray(jax.device_get(self._predict(params)), dtype=np.float64)

        q_action_regret: float | None = None
        if self.is_qfunction:
            assert self._valid_action_mask is not None
            masked_q = np.where(self._valid_action_mask, raw_preds, np.inf)
            d_hat = np.min(masked_q, axis=-1)
            edge_actions = self.eval_set.edge_action
            action_size = masked_q.shape[1]
            clipped_actions = np.clip(edge_actions, 0, action_size - 1)
            row_idx = np.arange(self._n_valid)
            action_valid = (
                (edge_actions >= 0)
                & (edge_actions < action_size)
                & self._valid_action_mask[row_idx, clipped_actions]
            )
            chosen_q = masked_q[row_idx, clipped_actions]
            regret_mask = action_valid & np.isfinite(chosen_q) & np.isfinite(d_hat)
            if np.any(regret_mask):
                q_action_regret = float(
                    np.mean(np.maximum(0.0, chosen_q[regret_mask] - d_hat[regret_mask]))
                )
        else:
            d_hat = raw_preds.reshape((-1,))

        nonfinite_count = int(np.sum(~np.isfinite(d_hat)))
        if nonfinite_count > 0:
            print(
                f"Warning: ModelAccuracyEvaluator observed {nonfinite_count}/{self._n_valid} "
                f"non-finite distance predictions."
            )

        y_true = np.asarray(self.eval_set.distances, dtype=np.float64)
        metrics = (
            compute_distance_accuracy_metrics(
                y_true,
                d_hat,
                edge_dst_idx=self.eval_set.edge_dst_idx,
                edge_step_cost=self.eval_set.edge_step_cost,
                q_action_regret=q_action_regret,
            )
            or {}
        )
        bins = build_accuracy_bins(y_true, d_hat)
        return AccuracyReport(
            metrics=metrics,
            y_true=y_true,
            y_pred=d_hat,
            bins=bins,
            model_role=self.model_role,
            estimator_label=self.estimator_label,
            eval_set_meta=self.eval_set.summary_metadata(),
        )
