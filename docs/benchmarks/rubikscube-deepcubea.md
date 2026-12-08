# Rubik's Cube
- Size: 3x3x3
- Test Set: DeepCubeA Test Set (1000 instances)

### Model Configurations

The following model configurations are used throughout the benchmark results. Each model represents a different training approach and parameter scale, with specific optimizations for Rubik's Cube solving:

- **14.7M params**: Standard DeepCubeA Model Parameters
  The baseline model trained using the original DeepCubeA methodology, containing approximately 14.7 million parameters. This high-capacity neural network architecture is specifically designed for accurate Rubik's Cube state evaluation and provides a strong foundation for comparison with more advanced training techniques.

- **4M params**: 4M CayleyPy Model Parameters
  A more compact version of the CayleyPy Paper's model with approximately 4 million parameters. This reduced-parameter model maintains competitive performance while requiring less memory and computational resources, making it more suitable for deployment on resource-constrained hardware.

- **davi_lt01**: DAVI loss thresholded(0.1) - 14.7M params
  A 14.7M parameter model trained using the DAVI (Deep Approximate Value Iteration) algorithm with a loss threshold of 0.1. This technique selectively targets training updates on samples where the prediction error exceeds the threshold, effectively concentrating learning on more challenging states. The DAVI framework adapts value iteration principles to neural distance estimation, providing robust heuristic guidance for search algorithms.

- **qlearning_lt01**: Q-learning loss thresholded(0.1) - 14.7M params
  A 14.7M parameter Q-learning model trained with loss thresholding at 0.1. By filtering training samples based on temporal difference error magnitude, this approach prioritizes learning from high-uncertainty states, enhancing the model's ability to generalize across the Rubik's Cube state space. The Q-function representation enables direct action-value estimation, making it particularly effective for action-selection algorithms such as Q* and Q-Beam search that depend on precise Q-value predictions for optimal decision making.

- **(int8)**: AQT int8 post-training quantization
  Rows marked with `(int8)` use the same trained checkpoint as their base row, served with AQT int8 quantization (`--use-quantize`). The pretrained weights are converted to int8 once at load time (no retraining), and dense layers run as int8 GEMMs with quantized activations. This roughly halves model memory and speeds up large-batch heuristic evaluation, at the cost of a small heuristic accuracy loss (slightly lower R²/CCC and optimal rate).

# DeepCubeA Configuration
- Batch Size: 10K / Max Node Size: 20M / Cost Weight: 0.6 / Expansion Margin: inf
- Hardware: NVIDIA GeForce RTX 4080 SUPER
- Software: JAX 0.12.1 / JAxtar v0.1.2 (`2db26ceb`) / PuXle v0.2.1 (`7b09c09`) / Xtructure v0.1.5 (`1048571`)
- Avg Nodes is `generated_size`: hash-table usage for eager A* / Beam slots for Beam Search & Q-Beam Search, and expansions × branching factor for the deferred family (A* Deferred, Q*), so the column is comparable across both families
- Accuracy metrics (`MAE`, `Spearman ρ`, `R²`, `CCC`) are evaluated in Stage 1 on the frozen `benchmark_optimal` eval set (`n=18,344`; `h(s)` for heuristic models, `min_a Q(s, a)` for Q-functions)
- DAVI / Q-learning rows are from the previous run (JAxtar `97d1bc72` / PuXle `b522d057` / Xtructure `b1844d4c`); timings and path-based R²/CCC are not directly comparable to the Stage 1 diffusion rows.

| Algorithm | Model | Success Rate / Optimal Rate | Avg Time (s) | Avg Nodes | Avg Path Cost | MAE | Spearman ρ | R² | CCC | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A* | DAVI loss thresholded(0.1) - 14.7M params | 99.80% / 70.24% | 6.812s | 7.67M | 21.23 | - | - | 0.797 | 0.872 | Use 50M max nodes |
| A* | Diffusion Distance - 14.7M params | 100% / 58.30% | 0.865s | 1.81M | 21.52 | 1.434 | 0.944 | 0.834 | 0.927 | |
| A* | Diffusion Distance - 14.7M params(int8) | 100% / 57.40% | 0.613s | 1.81M | 21.55 | 1.470 | 0.944 | 0.830 | 0.925 | |
| A* | Diffusion Distance - 4M params | 100% / 47.70% | 0.268s | 1.84M | 21.78 | 1.545 | 0.936 | 0.815 | 0.919 | |
| A* | Diffusion Distance - 4M params(int8) | 100% / 46.40% | 0.218s | 1.84M | 21.80 | 1.550 | 0.936 | 0.817 | 0.919 | |
| A* Deferred | DAVI loss thresholded(0.1) - 14.7M params | 100.00% / 70.20% | 7.362s | 764K | 21.24 | - | - | 0.797 | 0.872 | |
| A* Deferred | Diffusion Distance - 14.7M params | 100% / 58.40% | 0.879s | 2.04M | 21.52 | 1.434 | 0.944 | 0.834 | 0.927 | |
| A* Deferred | Diffusion Distance - 14.7M params(int8) | 100% / 57.70% | 0.623s | 2.04M | 21.54 | 1.470 | 0.944 | 0.830 | 0.925 | |
| A* Deferred | Diffusion Distance - 4M params | 100% / 47.70% | 0.273s | 2.07M | 21.78 | 1.545 | 0.936 | 0.815 | 0.919 | |
| A* Deferred | Diffusion Distance - 4M params(int8) | 100% / 46.30% | 0.211s | 2.07M | 21.81 | 1.550 | 0.936 | 0.817 | 0.919 | |
| Q* | Q-learning loss thresholded(0.1) - 14.7M params | 100% / 28.60% | 1.236s | 264K | 22.39 | - | - | 0.871 | 0.923 | |
| Q* | Diffusion Distance warmup - 14.7M params | 100% / 52.20% | 0.122s | 2.06M | 21.65 | 1.286 | 0.945 | 0.866 | 0.939 | |
| Q* | Diffusion Distance warmup - 14.7M params(int8) | 100% / 51.70% | 0.101s | 2.06M | 21.66 | 1.300 | 0.945 | 0.865 | 0.938 | |
| Q* | Diffusion Distance warmup - 4M params | 100% / 42.50% | 0.070s | 2.09M | 21.91 | 1.367 | 0.938 | 0.855 | 0.933 | |
| Q* | Diffusion Distance warmup - 4M params(int8) | 100% / 40.20% | 0.069s | 2.09M | 21.97 | 1.384 | 0.938 | 0.853 | 0.932 | |
| Beam Search | Diffusion Distance - 14.7M params | 100% / 57.90% | 0.829s | 187K | 21.53 | 1.434 | 0.944 | 0.834 | 0.927 | |
| Beam Search | Diffusion Distance - 14.7M params(int8) | 100% / 56.90% | 0.580s | 187K | 21.55 | 1.470 | 0.944 | 0.830 | 0.925 | |
| Beam Search | Diffusion Distance - 4M params | 100% / 47.20% | 0.232s | 189K | 21.79 | 1.545 | 0.936 | 0.815 | 0.919 | |
| Beam Search | Diffusion Distance - 4M params(int8) | 100% / 46.20% | 0.165s | 189K | 21.81 | 1.550 | 0.936 | 0.817 | 0.919 | |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params | 100% / 51.70% | 0.081s | 188K | 21.66 | 1.286 | 0.945 | 0.866 | 0.939 | |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params(int8) | 100% / 51.40% | 0.064s | 188K | 21.67 | 1.300 | 0.945 | 0.865 | 0.938 | |
| Q-Beam Search | Diffusion Distance warmup - 4M params | 100% / 41.40% | 0.040s | 191K | 21.95 | 1.367 | 0.938 | 0.855 | 0.933 | |
| Q-Beam Search | Diffusion Distance warmup - 4M params(int8) | 100% / 40.00% | 0.037s | 191K | 21.99 | 1.384 | 0.938 | 0.853 | 0.932 | |

# CayleyPy Batch Size Configuration
- Batch Size: 2^18 / Max Node Size: 20M / Cost Weight: 0.9 / Expansion Margin: inf
- Hardware: NVIDIA RTX 5090 GPU

| Algorithm | Model | Success Rate / Optimal Rate | Avg Time (s) | Avg Nodes | Avg Path Cost | R² (Heuristic) | CCC (Heuristic) | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| A* | - | Mostly OOM | - | - | - | - | - | - |
| A* Deferred | Diffusion Distance - 14.7M params | 100% / 87.40% | 7.903s | 4.26M | 20.89 | 0.898 | 0.954 | |
| A* Deferred | Diffusion Distance - 4M params | 100% / 80.50% | 3.941s | 4.3M | 21.03 | 0.883 | 0.948 | |
| Q* | Diffusion Distance warmup - 14.7M params | 100% / 84.20% | 1.254s | 4.28M | 20.95 | 0.941 | 0.970 | |
| Q* | Diffusion Distance warmup - 4M params | 100% / 76.90% | 0.850s | 4.32M | 21.10 | 0.932 | 0.965 | |
| Beam Search | Diffusion Distance - 14.7M params | 100% / 85.50% | 8.052s | 4.28M | 20.93 | 0.894 | 0.953 | |
| Beam Search | Diffusion Distance - 4M params | 100% / 80.00% | 3.649s | 4.31M | 21.04 | 0.883 | 0.948 | |
| Q-Beam Search | Diffusion Distance warmup - 14.7M params | 100% / 81.30% | 0.851s | 2.98M | 21.01 | 0.941 | 0.970 | |
| Q-Beam Search | Diffusion Distance warmup - 4M params | 100% / 72.30% | 0.452s | 3.07M | 21.20 | 0.932 | 0.965 | |
