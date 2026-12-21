<div align="center">
  <img src="images/JAxtar.svg" alt="JAxtar logo" width="400"></img>
</div>

# JA<sup>xtar</sup>: GPU-accelerated Batched parallel A\* & Q\* solver in pure JAX!

JA<sup>xtar</sup> is a project with a JAX-native implementation of parallelizable a A\* & Q\* solver for neural heuristic search research.
This project is inspired by [mctx](https://github.com/google-deepmind/mctx) from Google DeepMind. If MCTS can be implemented entirely in pure JAX, why not A\*?

This project provides the following algorithms:
- **A\***: Standard A* Search
- **A\* Deferred**: A* Search with deferred node expansion (for heavy expansion costs)
- **Bi-A\***: Bidirectional A* Search
- **Bi-A\* Deferred**: Bidirectional A* Search with deferred node expansion
- **ID-A\***: Iterative Deepening A* Search
- **Beam Search**: Standard Beam Search
- **Q\***: Q* Search (A* with learned Q-values)
- **Bi-Q\***: Bidirectional Q* Search
- **ID-Q\***: Iterative Deepening Q* Search (Experimental)
- **Q-Beam**: Beam Search with learned Q-values

MCTS, or tree search, is used in many RL algorithmic techniques, starting with AlphaGo, but graph search (not tree search) doesn't seem to have received much attention. Nevertheless, there are puzzle‐solving algorithms that use neural heuristics like [DeepcubeA](https://github.com/forestagostinelli/DeepCubeA) with A\* or [Q\*](https://arxiv.org/abs/2102.04518)(graph search).

However, the most frustrating aspect of [my brief research (MSc)](https://drive.google.com/file/d/1clo8OmuXvIHhJzOUhH__0ZWzAamgVK84/view?usp=drive_link) in this area is the time it takes to pass information back and forth between the GPU and CPU.
When using a neural heuristic to evaluate a single node, the communication between the CPU and GPU, rather than the computation itself, can consume between 50% and 80% of the total processing time. Because of this communication overhead, DeepcubeA batches multiple nodes concurrently, which appears to work quite well.

However, these issues indicate that a more fundamental solution is needed. This led me to search for ways to perform A\* directly on the GPU, but I discovered that most implementations suffer from the following problems.

- Many are written in pure C and CUDA, which is not well-suited for machine learning research.
- Some are written in JAX or PyTorch, but these are often limited to 2D grid environments or connectivity matrices, and cannot scale to an infinite number of different states that cannot all be held in memory.
- The implementation itself is often dependent on the specific definition of the state or problem.

To address these challenges, I decided to develop code based on the following principles:

- Pure JAX implementation
  - Specifically for machine learning research.
- JAX-native priority queue
  - The A\* algorithm necessitates a priority queue to process nodes based on the lowest combined cost and heuristic estimate.
  - However, standard Python heaps use lists, which are not JIT-compilable in JAX. Thus, a JAX-iterable heap is necessary.
- Hashable state representation and a hashtable for JAX operations.
  - This is crucial for tracking node status (open/closed) in A\* and efficiently retrieving parent state information.
  - Hashing is optional for simple, indexable states. But for complex or infinite state spaces, hashing becomes essential for efficient indexing and retrieval of unique states.
- Fully batched and parallelized operations
  - GPUs provide massive parallelism but have slower cores than CPUs. Therefore, algorithms for GPUs must be highly parallelized to leverage their architecture.
- Puzzle-agnostic implementation
  - The implementation should be general enough to handle any puzzle with a defined state and action space.
  - This generality enables wider research and allows for formalizing 'strict' behaviors in future implementations.

This project features specially written components, including:

- [`Xtructure`](https://github.com/tinker495/Xtructure): A library providing JAX-compatible hash and priority queue implementations, originally developed as part of this project and later separated. This package includes:
  - a hashtable for parallel lookup and insertion operations
  - a priority queue that supports batching, push, and pop operations
- [`PuXle`](https://github.com/tinker495/PuXle): All puzzle implementations have been moved to this separate high-performance library for parallelized puzzle environments built on JAX
- PuXle world models registered for latent-space heuristic search
- Network heuristics and Q-functions designed for JIT-compilable integration with A\* & Q\* algorithm
- a fully JIT-compiled A\* & Q\* algorithm for puzzles

This project was quite challenging to develop, and it felt like performing acrobatics with JAX. However, I managed to create a fully functional version, and hopefully it will inspire you to discover something amazing as you delve into JAX.

## Installation

Clone the repository and sync its environment (recommended default setup):

```bash
git clone https://github.com/tinker495/JAxtar.git
cd JAxtar
uv sync
```

Local `uv sync` installs the `dev` group and Linux `jax[cuda]` by default via
`[tool.uv].default-groups = ["dev", "cuda"]`, alongside evaluation tools and all training/logging
backends (`aim`, `tensorboardX`, `wandb`). Accelerator plugins are separated from base package
dependencies so CPU-only and TPU environments never pull `jax-cuda*` or `nvidia-*` wheels:

- **CPU-only dev/CI:** `uv sync --no-default-groups --group dev` (pass `--no-sync` to `uv run` so
  default groups are not re-synced).
- **TPU:** `uv sync --no-group cuda --extra tpu` (never combine `cuda` and `tpu`; pass
  `--no-sync` or `--no-group cuda --extra tpu` to `uv run` so the default `cuda` group is not
  re-synced).

PuXle and Xtructure Git dependencies track `@main`, and `uv.lock` records the resolved commits.

From the synced checkout:

```bash
uv run jaxtar --help
uv run jaxtar test --help
uv run astar_d --help
```

For neural inference, pass `-nn` (shorthand for `--model default`) on `test` or `--model <alias|path.pkl>` on `test`/`benchmark`, and use `-bp`/`-bo` or `--checkpoint <path.pkl>` on `distance_train`. See [Model Blueprints](./docs/blueprint.md) for details.


## Usage and Documentation

The CLI uses **tyro** with typed options. Existing flat flags, short aliases, and
`10M` / `2^20` numeric notation are supported. Both `--batch-size` and
`--batch_size` work. Use `--help` for help; `-h` retains its `--hard` meaning.
Omitted options inherit puzzle and training preset defaults.

For detailed information on all available commands and their options, please refer to the official documentation.

[**Go to Documentation**](./docs/README.md)

## Result

We can find the optimal path using a jittable, batched A\* search as shown below. This is not a super blazingly fast result, but it can be well integrated with heuristics using neural networks.

All benchmarks below were measured on an NVIDIA RTX 5090 hosted at vast.ai.
The single-run examples report search time and throughput for seed 0.

You can easily test it yourself with the colab link below.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1TJUazlkm9miP4sIKCXShExaRcT6oGD4K?usp=sharing)

### Test Run

```bash
$ uv run astar
╭─────────────── Seed 0 ────────────────╮
│    Start State            Goal        │
│ ┏━━━┳━━━┳━━━┳━━━┓   ┏━━━┳━━━┳━━━┳━━━┓ │
│ ┃ 9 ┃ E ┃ 6 ┃ 8 ┃   ┃ 1 ┃ 2 ┃ 3 ┃ 4 ┃ │
│ ┣━━━╋━━━╋━━━╋━━━┫   ┣━━━╋━━━╋━━━╋━━━┫ │
│ ┃ D ┃ 4 ┃ 7 ┃   ┃   ┃ 5 ┃ 6 ┃ 7 ┃ 8 ┃ │
│ ┣━━━╋━━━╋━━━╋━━━┫ → ┣━━━╋━━━╋━━━╋━━━┫ │
│ ┃ B ┃ 1 ┃ A ┃ C ┃   ┃ 9 ┃ A ┃ B ┃ C ┃ │
│ ┣━━━╋━━━╋━━━╋━━━┫   ┣━━━╋━━━╋━━━╋━━━┫ │
│ ┃ 5 ┃ 3 ┃ F ┃ 2 ┃   ┃ D ┃ E ┃ F ┃   ┃ │
│ ┗━━━┻━━━┻━━━┻━━━┛   ┗━━━┻━━━┻━━━┻━━━┛ │
│              Dist: 34.00              │
╰───────────────────────────────────────╯
     Search Result for Seed 0
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Metric        ┃          Value ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ Status        │ Solution Found │
│ Cost          │           50.0 │
│ Search Time   │         0.04 s │
│ Search States │           737K │
│ States/s      │          16.7M │
└───────────────┴────────────────┘
```

### Test vmapped run

```bash
$ uv run astar --vmap_size 20
╭──────────────────────────────── Vmapped Search Setup ─────────────────────────────────╮
│ ╭────────────────────────────────── Batched State ──────────────────────────────────╮ │
│ │  ┏━━━┳━━━┳━━━┳━━━┓  ┏━━━┳━━━┳━━━┳━━━┓       ┏━━━┳━━━┳━━━┳━━━┓  ┏━━━┳━━━┳━━━┳━━━┓  │ │
│ │  ┃ 9 ┃ E ┃ 6 ┃ 8 ┃  ┃ 9 ┃ E ┃ 6 ┃ 8 ┃       ┃ 9 ┃ E ┃ 6 ┃ 8 ┃  ┃ 9 ┃ E ┃ 6 ┃ 8 ┃  │ │
│ │  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫       ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  │ │
│ │  ┃ D ┃ 4 ┃ 7 ┃   ┃  ┃ D ┃ 4 ┃ 7 ┃   ┃       ┃ D ┃ 4 ┃ 7 ┃   ┃  ┃ D ┃ 4 ┃ 7 ┃   ┃  │ │
│ │  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  ...  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  │ │
│ │  ┃ B ┃ 1 ┃ A ┃ C ┃  ┃ B ┃ 1 ┃ A ┃ C ┃       ┃ B ┃ 1 ┃ A ┃ C ┃  ┃ B ┃ 1 ┃ A ┃ C ┃  │ │
│ │  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫       ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  │ │
│ │  ┃ 5 ┃ 3 ┃ F ┃ 2 ┃  ┃ 5 ┃ 3 ┃ F ┃ 2 ┃       ┃ 5 ┃ 3 ┃ F ┃ 2 ┃  ┃ 5 ┃ 3 ┃ F ┃ 2 ┃  │ │
│ │  ┗━━━┻━━━┻━━━┻━━━┛  ┗━━━┻━━━┻━━━┻━━━┛       ┗━━━┻━━━┻━━━┻━━━┛  ┗━━━┻━━━┻━━━┻━━━┛  │ │
│ ╰────────────────────────────────── shape: (20,) ───────────────────────────────────╯ │
│                                                                                       │
│                                           ↓                                           │
│                                                                                       │
│ ╭─────────────────────────────── Batched SolveConfig ───────────────────────────────╮ │
│ │  ┏━━━┳━━━┳━━━┳━━━┓  ┏━━━┳━━━┳━━━┳━━━┓       ┏━━━┳━━━┳━━━┳━━━┓  ┏━━━┳━━━┳━━━┳━━━┓  │ │
│ │  ┃ 1 ┃ 2 ┃ 3 ┃ 4 ┃  ┃ 1 ┃ 2 ┃ 3 ┃ 4 ┃       ┃ 1 ┃ 2 ┃ 3 ┃ 4 ┃  ┃ 1 ┃ 2 ┃ 3 ┃ 4 ┃  │ │
│ │  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫       ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  │ │
│ │  ┃ 5 ┃ 6 ┃ 7 ┃ 8 ┃  ┃ 5 ┃ 6 ┃ 7 ┃ 8 ┃       ┃ 5 ┃ 6 ┃ 7 ┃ 8 ┃  ┃ 5 ┃ 6 ┃ 7 ┃ 8 ┃  │ │
│ │  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  ...  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  │ │
│ │  ┃ 9 ┃ A ┃ B ┃ C ┃  ┃ 9 ┃ A ┃ B ┃ C ┃       ┃ 9 ┃ A ┃ B ┃ C ┃  ┃ 9 ┃ A ┃ B ┃ C ┃  │ │
│ │  ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫       ┣━━━╋━━━╋━━━╋━━━┫  ┣━━━╋━━━╋━━━╋━━━┫  │ │
│ │  ┃ D ┃ E ┃ F ┃   ┃  ┃ D ┃ E ┃ F ┃   ┃       ┃ D ┃ E ┃ F ┃   ┃  ┃ D ┃ E ┃ F ┃   ┃  │ │
│ │  ┗━━━┻━━━┻━━━┻━━━┛  ┗━━━┻━━━┻━━━┻━━━┛       ┗━━━┻━━━┻━━━┻━━━┛  ┗━━━┻━━━┻━━━┻━━━┛  │ │
│ ╰────────────────────────────────── shape: (20,) ───────────────────────────────────╯ │
│                                                                                       │
╰───────────────────────────────────────────────────────────────────────────────────────╯
           Vmapped Search Result
┏━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━┓
┃ Metric          ┃                  Value ┃
┡━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━┩
│ Search Time     │       0.76s (x17.3/20) │
│ Search States   │ 14.7M (19.3M states/s) │
│ Speedup         │                   x1.2 │
│ Solutions Found │                100.00% │
└─────────────────┴────────────────────────┘
```

### A\* with neural heuristic model

```bash
$ uv run astar -nn -h -p rubikscube -w 0.2

...

         Seed 0 (default)                     Seed 0 (int8, -q)
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓    ┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Metric        ┃          Value ┃    ┃ Metric        ┃          Value ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩    ┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ Status        │ Solution Found │    │ Status        │ Solution Found │
│ Cost          │           22.0 │    │ Cost          │           22.0 │
│ Search Time   │         0.37 s │    │ Search Time   │         0.31 s │
│ Search States │          1.85M │    │ Search States │          1.85M │
│ States/s      │             5M │    │ States/s      │          5.91M │
└───────────────┴────────────────┘    └───────────────┴────────────────┘
```

### Q\* with neural Q model

```bash
$ uv run qstar -nn -h -p rubikscube -w 0.2

...

         Seed 0 (default)                     Seed 0 (int8, -q)
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓    ┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Metric        ┃          Value ┃    ┃ Metric        ┃          Value ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩    ┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ Status        │ Solution Found │    │ Status        │ Solution Found │
│ Cost          │           20.0 │    │ Cost          │           20.0 │
│ Search Time   │         0.06 s │    │ Search Time   │         0.05 s │
│ Search States │          1.88M │    │ Search States │          1.88M │
│ States/s      │          33.3M │    │ States/s      │          37.5M │
└───────────────┴────────────────┘    └───────────────┴────────────────┘
```

### World Model Puzzle with A\* & Q\*

```bash
$ uv run qstar -p rubikscube_world_model_optimized -nn -w 0.6

...

     Search Result for Seed 0
┏━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━┓
┃ Metric        ┃          Value ┃
┡━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━┩
│ Status        │ Solution Found │
│ Cost          │           22.0 │
│ Search Time   │         0.07 s │
│ Search States │          2.09M │
│ States/s      │          28.2M │
└───────────────┴────────────────┘
```

## Puzzles

### Target available puzzle

| Rubikscube                                              | Slidepuzzle                                               | Lightsout                                             | Sokoban                                          |
| ------------------------------------------------------- | --------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------ |
| ![Rubiks cube solve](images/rubikscubesolve.png)        | ![Slide puzzle solve](images/slidepuzzlesolve.png)        | ![Lights out solve](images/lightsoutsolve.png)        | ![Sokoban solve](images/sokobansolve.png)        |
| ![Rubiks cube animate](images/rubikscube_animation.gif) | ![Slide puzzle animate](images/slidepuzzle_animation.gif) | ![Lights out animate](images/lightsout_animation.gif) | ![Sokoban animate](images/sokoban_animation.gif) |


| Maze                                       | Pancake Sorting                                          | Hanoi                                        |  TopSpin |
| ------------------------------------------ | -------------------------------------------------------- | -------------------------------------------- | ------------------------------ |
| ![Maze solve](images/mazesolve.png)        | ![Pancake Sorting solve](images/pancakesolve.png)        | ![Hanoi solve](images/hanoisolve.png)        | ![TopSpin Solve](images/topspinsolve.png) |
| ![Maze animate](images/maze_animation.gif) | ![Pancake Sorting animate](images/pancake_animation.gif) | ![Hanoi animate](images/hanoi_animation.gif) | ![TopSpin Solve](images/topsplin_animation.gif) |

### Target not available puzzle

These types of puzzles are not strictly the kind that are typically solved with A\*, but after some simple testing, it turns out that, depending on how the problem is defined, they can be solved. Furthermore, this approach can be extended to TSP and countless other COP problems, provided that with a good heuristic. The training method will need to be investigated further.

| Dotknot                                          | TSP                                      |
| ------------------------------------------------ | ---------------------------------------- |
| ![dotknot solve](images/dotknotsolve.png)        | ![tsp solve](images/tspsolve.png)        |
| ![dotknot animate](images/dotknot_animation.gif) | ![tsp animate](images/tsp_animation.gif) |

### World Model Puzzle

The world-model implementation and training APIs live in PuXle. JAxtar registers those models to perform A\* & Q\* search in the learned latent space, following ["Learning Discrete World Models for Heuristic Search"](https://rlj.cs.umass.edu/2024/papers/RLJ_RLC_2024_225.pdf).

<!-- Currently, this implementation achieves node search speeds that are basically more than 10 times faster than those presented in the paper. -->

| Terminal View                                | Rubiks Cube                                                |   Rubiks Cube Reversed | Sokoban                                             |
| -------------------------------------------- | ---------------------------------------------------------- | ---------------------------------------------------------- | --------------------------------------------------- |
| ![terminal view](images/worldmodelsolve.png) | ![rubiks cube](images/worldmodel_rubikscube_animation.gif) | ![rubiks cube rev](images/worldmodel_rubikscube_rev_animation.gif) |![sokoban](images/worldmodel_sokoban_animation.gif) |

## Citation

Please use this citation to reference this project.

```bibtex
@software{kyuseokjung2024jaxtar,
  title = {JA^{xtar}: GPU-accelerated Batched parallel A* & Q* solver in pure JAX!},
  author = {Kyuseok Jung},
  url = {https://github.com/tinker495/JAxtar},
  year = {2024},
}
```
