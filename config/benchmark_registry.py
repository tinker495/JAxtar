from collections.abc import Callable

from puxle.benchmark import (
    LightsOutDeepCubeABenchmark,
    RubiksCubeDeepCubeABenchmark,
    RubiksCubeDeepCubeAHardBenchmark,
    RubiksCubeSanta333Benchmark,
    RubiksCubeSanta444Benchmark,
    RubiksCubeSanta555Benchmark,
    RubiksCubeSanta666Benchmark,
    SlidePuzzleDeepCubeA15HardBenchmark,
    SlidePuzzleDeepCubeA24Benchmark,
    SlidePuzzleDeepCubeA35Benchmark,
    SlidePuzzleDeepCubeA48Benchmark,
    SlidePuzzleDeepCubeABenchmark,
)


from .puzzle_registry import puzzle_bundles
from .pydantic_models import BenchmarkBundle, NeuralModelConfig


def _rubikscube_benchmark(benchmark: Callable, puzzle_name: str, size: int) -> BenchmarkBundle:
    puzzle = puzzle_bundles[puzzle_name]

    def bind_size(
        configs: dict[str, NeuralModelConfig] | None,
    ) -> dict[str, NeuralModelConfig]:
        if configs is None:
            raise ValueError(f"Missing neural model configs for {puzzle_name}")
        bound = {}
        for name in ("default", "4M"):
            config = configs[name]
            if config.param_path is None:
                raise ValueError(f"Missing checkpoint path for {puzzle_name}/{name}")
            bound[name] = config.model_copy(
                update={"param_path": config.param_path.format(size=size)}
            )
        return bound

    return BenchmarkBundle(
        benchmark=benchmark,
        heuristic_nn_configs=bind_size(puzzle.heuristic_nn_configs),
        q_function_nn_configs=bind_size(puzzle.q_function_nn_configs),
    )


benchmark_bundles: dict[str, BenchmarkBundle] = {
    "rubikscube-deepcubea": _rubikscube_benchmark(RubiksCubeDeepCubeABenchmark, "rubikscube", 3),
    "rubikscube-hard-deepcubea": _rubikscube_benchmark(
        RubiksCubeDeepCubeAHardBenchmark, "rubikscube", 3
    ),
    "rubikscube-santa333": _rubikscube_benchmark(RubiksCubeSanta333Benchmark, "rubikscube-uqtm", 3),
    "rubikscube-santa444": _rubikscube_benchmark(RubiksCubeSanta444Benchmark, "rubikscube-uqtm", 4),
    "rubikscube-santa555": _rubikscube_benchmark(RubiksCubeSanta555Benchmark, "rubikscube-uqtm", 5),
    "rubikscube-santa666": _rubikscube_benchmark(RubiksCubeSanta666Benchmark, "rubikscube-uqtm", 6),
    "slide15-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeABenchmark,
        heuristic_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/conv",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle-conv_4.pkl",
            ),
            "conv": NeuralModelConfig(
                blueprint="slidepuzzle/conv",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle-conv_4.pkl",
            ),
        },
        q_function_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="qfunction/neuralq/model/params/n-puzzle_4_v2.pkl",
            ),
            "conv": NeuralModelConfig(
                blueprint="slidepuzzle/conv",
                param_path="qfunction/neuralq/model/params/n-puzzle-conv_4_v2.pkl",
            ),
        },
    ),
    "slide15-hard-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA15HardBenchmark,
        heuristic_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/conv",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle-conv_4.pkl",
            ),
            "conv": NeuralModelConfig(
                blueprint="slidepuzzle/conv",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle-conv_4.pkl",
            ),
        },
        q_function_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="qfunction/neuralq/model/params/n-puzzle_4_v2.pkl",
            ),
            "conv": NeuralModelConfig(
                blueprint="slidepuzzle/conv",
                param_path="qfunction/neuralq/model/params/n-puzzle-conv_4_v2.pkl",
            ),
        },
    ),
    "slide24-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA24Benchmark,
        heuristic_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle_5_v2.pkl",
            ),
        },
        q_function_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="qfunction/neuralq/model/params/n-puzzle_5_v2.pkl",
            ),
        },
    ),
    "slide35-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA35Benchmark,
        heuristic_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle_6_v2.pkl",
            ),
        },
        q_function_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="qfunction/neuralq/model/params/n-puzzle_6_v2.pkl",
            ),
        },
    ),
    "slide48-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA48Benchmark,
        heuristic_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="heuristic/neuralheuristic/model/params/n-puzzle_7_v2.pkl",
            ),
        },
        q_function_nn_configs={
            "default": NeuralModelConfig(
                blueprint="slidepuzzle/resmlp",
                param_path="qfunction/neuralq/model/params/n-puzzle_7_v2.pkl",
            ),
        },
    ),
    "lightsout-deepcubea": BenchmarkBundle(
        benchmark=LightsOutDeepCubeABenchmark,
        heuristic_nn_configs={
            "default": NeuralModelConfig(
                blueprint="lightsout/resmlp",
                param_path="heuristic/neuralheuristic/model/params/lightsout_7_v2.pkl",
            ),
            "conv": NeuralModelConfig(
                blueprint="lightsout/conv",
                param_path="heuristic/neuralheuristic/model/params/lightsout-conv_7_v2.pkl",
            ),
        },
        q_function_nn_configs={
            "default": NeuralModelConfig(
                blueprint="lightsout/resmlp",
                param_path="qfunction/neuralq/model/params/lightsout_7_v2.pkl",
            ),
            "conv": NeuralModelConfig(
                blueprint="lightsout/conv",
                overrides=("backbone.dense_dim=1024",),
                param_path="qfunction/neuralq/model/params/lightsout-conv_7_v2.pkl",
            ),
        },
    ),
}
