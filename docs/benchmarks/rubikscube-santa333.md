# Rubik's Cube
- Size: 3x3x3
- Test Set: Santa333 Test Set (82 instances)
- `(int8)` rows: AQT int8 post-training quantization via `--use-quantize` (see Model Configurations in `rubikscube-deepcubea.md`)

# DeepCubeA Configuration
- Batch Size: 10K / Max Node Size: 20M / Cost Weight: 0.6 / Expansion Margin: inf
- Hardware: NVIDIA GeForce RTX 4080 SUPER
- Software: JAX 0.12.1 / JAxtar v0.1.2 (`2db26ceb`) / PuXle v0.2.1 (`7b09c09`) / Xtructure v0.1.5 (`1048571`)
- Avg Nodes is `generated_size`: hash-table usage for eager A* / Beam slots for Beam Search & Q-Beam Search, and expansions × branching factor for the deferred family (A* Deferred, Q*), so the column is comparable across both families
- Accuracy metrics (`MAE`, `Spearman ρ`, `R²`, `CCC`) are evaluated in Stage 1 on the frozen `trajectory_upper_bound` eval set (`n=18,555`; `h(s)` for heuristic models, `min_a Q(s, a)` for Q-functions)

| Algorithm | Model | Success Rate | Avg Time (s) | Avg Nodes | Avg Path Cost | MAE | Spearman ρ | R² | CCC | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A* | Diffusion Distance - 14.7M params | 100% | 1.206s | 2.61M | 20.32 | 2.074 | 0.902 | 0.830 | 0.905 | - |
| A* | Diffusion Distance - 14.7M params(int8) | 100% | 0.945s | 2.6M | 20.27 | 2.097 | 0.902 | 0.829 | 0.904 | - |
| A* | Diffusion Distance - 4M params | 100% | 0.377s | 2.67M | 20.68 | 2.154 | 0.897 | 0.819 | 0.898 | - |
| A* | Diffusion Distance - 4M params(int8) | 100% | 0.306s | 2.66M | 20.59 | 2.173 | 0.896 | 0.818 | 0.897 | - |
| A* Deferred | Diffusion Distance - 14.7M params | 100% | 1.244s | 3.01M | 20.32 | 2.074 | 0.902 | 0.830 | 0.905 | - |
| A* Deferred | Diffusion Distance - 14.7M params(int8) | 100% | 0.918s | 3M | 20.27 | 2.097 | 0.902 | 0.829 | 0.904 | - |
| A* Deferred | Diffusion Distance - 4M params | 100% | 0.380s | 3.06M | 20.66 | 2.154 | 0.897 | 0.819 | 0.898 | - |
| A* Deferred | Diffusion Distance - 4M params(int8) | 100% | 0.276s | 3.05M | 20.59 | 2.173 | 0.896 | 0.818 | 0.897 | - |
| Q* | Diffusion Distance warmup - 14.7M params | 100% | 0.130s | 3.03M | 20.46 | 2.148 | 0.901 | 0.810 | 0.893 | - |
| Q* | Diffusion Distance warmup - 14.7M params(int8) | 100% | 0.111s | 3.03M | 20.44 | 2.151 | 0.901 | 0.810 | 0.892 | - |
| Q* | Diffusion Distance warmup - 4M params | 100% | 0.080s | 3.11M | 20.90 | 2.253 | 0.892 | 0.794 | 0.883 | - |
| Q* | Diffusion Distance warmup - 4M params(int8) | 100% | 0.075s | 3.12M | 20.98 | 2.262 | 0.891 | 0.793 | 0.882 | - |
| Beam Search | Diffusion Distance - 14.7M params | 100% | 1.219s | 177K | 20.32 | 2.074 | 0.902 | 0.830 | 0.905 | - |
| Beam Search | Diffusion Distance - 14.7M params(int8) | 100% | 0.893s | 177K | 20.27 | 2.097 | 0.902 | 0.829 | 0.904 | - |
| Beam Search | Diffusion Distance - 4M params | 100% | 0.340s | 181K | 20.68 | 2.154 | 0.897 | 0.819 | 0.898 | - |
| Beam Search | Diffusion Distance - 4M params(int8) | 100% | 0.236s | 180K | 20.59 | 2.173 | 0.896 | 0.818 | 0.897 | - |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params | 100% | 0.088s | 180K | 20.61 | 2.148 | 0.901 | 0.810 | 0.893 | - |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params(int8) | 100% | 0.087s | 180K | 20.59 | 2.151 | 0.901 | 0.810 | 0.892 | - |
| Q-Beam Search | Diffusion Distance warmup - 4M params | 100% | 0.036s | 185K | 21.05 | 2.253 | 0.892 | 0.794 | 0.883 | - |
| Q-Beam Search | Diffusion Distance warmup - 4M params(int8) | 100% | 0.033s | 185K | 21.15 | 2.262 | 0.891 | 0.793 | 0.882 | - |

# CayleyPy Batch Size Configuration
- Batch Size: 2^18 / Max Node Size: 20M / Cost Weight: 0.9 / Expansion Margin: inf
- Hardware: NVIDIA RTX 5090 GPU
- Software: JAX 0.8.1
- `(int8)` rows require the unquantized-head AQT fix: cuBLASLt has no int8 kernel for the non-4-aligned action-head GEMM on this GPU, crashing compilation otherwise

| Algorithm | Model | Success Rate | Avg Time (s) | Avg Nodes | Avg Path Cost | R² (Heuristic) | CCC (Heuristic) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A* | - | Mostly OOM | - | - | - | - | - | - |
| A* Deferred | Diffusion Distance - 14.7M params | 100% | 11.868s | 4.14M | 19.61 | 0.844 | 0.940 | - |
| A* Deferred | Diffusion Distance - 14.7M params(int8) | 100% | 9.835s | 4.14M | 19.61 | 0.848 | 0.941 | - |
| A* Deferred | Diffusion Distance - 4M params | 100% | 4.308s | 4.18M | 19.76 | 0.873 | 0.949 | - |
| A* Deferred | Diffusion Distance - 4M params(int8) | 100% | 3.424s | 4.17M | 19.71 | 0.864 | 0.946 | - |
| Q* | Diffusion Distance warmup - 14.7M params | 100% | 1.281s | 4.16M | 19.68 | 0.860 | 0.945 | - |
| Q* | Diffusion Distance warmup - 14.7M params(int8) | 100% | 1.156s | 4.16M | 19.68 | 0.847 | 0.940 | - |
| Q* | Diffusion Distance warmup - 4M params | 100% | 0.836s | 4.24M | 20.00 | 0.897 | 0.957 | - |
| Q* | Diffusion Distance warmup - 4M params(int8) | 100% | 0.787s | 4.23M | 19.98 | 0.891 | 0.954 | - |
| Beam Search | Diffusion Distance - 14.7M params | 100% | 11.487s | 4.15M | 19.61 | 0.860 | 0.945 | - |
| Beam Search | Diffusion Distance - 14.7M params(int8) | 100% | 9.464s | 4.15M | 19.61 | 0.863 | 0.945 | - |
| Beam Search | Diffusion Distance - 4M params | 100% | 3.921s | 4.19M | 19.76 | 0.885 | 0.953 | - |
| Beam Search | Diffusion Distance - 4M params(int8) | 100% | 3.041s | 4.17M | 19.71 | 0.879 | 0.950 | - |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params | 100% | 0.732s | 3.20M | 19.68 | 0.361 | 0.736 | - |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params(int8) | 100% | 0.608s | 3.22M | 19.73 | 0.369 | 0.736 | - |
| Q-Beam Search | Diffusion Distance warmup - 4M params | 100% | 0.266s | 3.28M | 20.02 | 0.404 | 0.739 | - |
| Q-Beam Search | Diffusion Distance warmup - 4M params(int8) | 100% | 0.217s | 3.30M | 20.07 | 0.411 | 0.740 | - |
