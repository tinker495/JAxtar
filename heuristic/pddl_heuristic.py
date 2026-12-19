import jax
import jax.numpy as jnp
from puxle import PDDL

from heuristic.heuristic_base import Heuristic


class PDDLHeuristic(Heuristic):
    def __init__(self, puzzle: PDDL):
        super().__init__(puzzle)

    def distance(self, solve_config: PDDL.SolveConfig, current: PDDL.State) -> jax.Array:
        """
        Simple admissible heuristic for PDDL: number of goal atoms not yet satisfied.
        h(s) = |{ g in GoalMask | g is False in s }|
        """
        missing_bytes = solve_config.GoalSpec.GoalMask & ~current.atoms
        return jnp.sum(jax.lax.population_count(missing_bytes)).astype(jnp.float32)
