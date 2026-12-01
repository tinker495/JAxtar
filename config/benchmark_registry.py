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

from .pydantic_models import BenchmarkBundle

benchmark_bundles: dict[str, BenchmarkBundle] = {
    "rubikscube-deepcubea": BenchmarkBundle(
        benchmark=RubiksCubeDeepCubeABenchmark,
        puzzle_name="rubikscube",
    ),
    "rubikscube-hard-deepcubea": BenchmarkBundle(
        benchmark=RubiksCubeDeepCubeAHardBenchmark,
        puzzle_name="rubikscube",
    ),
    "rubikscube-santa333": BenchmarkBundle(
        benchmark=RubiksCubeSanta333Benchmark,
        puzzle_name="rubikscube-uqtm",
    ),
    "rubikscube-santa444": BenchmarkBundle(
        benchmark=RubiksCubeSanta444Benchmark,
        puzzle_name="rubikscube-uqtm",
    ),
    "rubikscube-santa555": BenchmarkBundle(
        benchmark=RubiksCubeSanta555Benchmark,
        puzzle_name="rubikscube-uqtm",
    ),
    "rubikscube-santa666": BenchmarkBundle(
        benchmark=RubiksCubeSanta666Benchmark,
        puzzle_name="rubikscube-uqtm",
    ),
    "slide15-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeABenchmark,
        puzzle_name="n-puzzle",
        default_heuristic_model="conv",
    ),
    "slide15-hard-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA15HardBenchmark,
        puzzle_name="n-puzzle",
        default_heuristic_model="conv",
    ),
    "slide24-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA24Benchmark,
        puzzle_name="n-puzzle",
    ),
    "slide35-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA35Benchmark,
        puzzle_name="n-puzzle",
    ),
    "slide48-deepcubea": BenchmarkBundle(
        benchmark=SlidePuzzleDeepCubeA48Benchmark,
        puzzle_name="n-puzzle",
    ),
    "lightsout-deepcubea": BenchmarkBundle(
        benchmark=LightsOutDeepCubeABenchmark,
        puzzle_name="lightsout",
    ),
}
