# CS133 Lab 3 — CUDA-Accelerated CNN Layer

A GPU implementation of a single convolutional-neural-network layer's forward
pass, written in CUDA for **UCLA CS133 (Parallel and Distributed Computing)**.
The kernel fuses **convolution → ReLU → 2×2 max-pooling** into one pass and is
tuned through four incremental optimization stages, reaching **~1648 GFLOPS** on
an NVIDIA Tesla T4.

## The computation

For each of `kNum = 256` output channels, the layer computes a full
256-input-channel `5×5` convolution, adds a per-channel bias, applies ReLU, then
2×2 max-pools the result:

```
output[i] = maxpool2x2( ReLU( bias[i] + Σ_j conv5x5( input[j], weight[i,j] ) ) )
```

| Symbol        | Value | Meaning                                  |
| ------------- | ----- | ---------------------------------------- |
| `kNum`        | 256   | input & output channels                  |
| `kInImSize`   | 228   | padded input edge (224 + 5 − 1)          |
| `kImSize`     | 224   | convolution-output edge                  |
| `kOutImSize`  | 112   | pooled-output edge (224 / 2)             |
| `kKernel`     | 5     | convolution filter edge                  |

Total work per layer: `256 × 256 × 224² × 5² × 2 ≈ 164.4 GFLOP`.

A reference scalar implementation (`lib/cnn_seq.cu`) computes the same result on
the CPU and is used to verify GPU correctness (`PASS`/`FAIL`).

## The GPU kernel

The production kernel (`cnn_gpu.cu`) uses **shared-memory tiling** over both
operands:

- **One thread per pooled output pixel.** Each thread keeps four register
  accumulators (`a00..a11`) — one per 2×2 pool position — so every weight load is
  reused 4× and the four FMAs are independent (4-way ILP).
- **Tiling.** A `16×16` block produces a `16×16` pooled-output tile. Because the
  2× pool stride doubles the convolution footprint, each block stages a
  `36×36` input halo (`IN_TILE = 2·OUT_TILE + kKernel − 1`) plus the `5×5`
  weight slice into shared memory, once per input channel `j`.
- **Reuse.** Inside the `j` loop every FMA reads both operands from shared
  memory, eliminating redundant global-memory traffic across the 256 threads
  that share output channel `i = blockIdx.z`.

Launch configuration (`params.sh`): block `16×16×1`, grid `7×7×256`.

## Optimization journey

The kernel was developed in four drop-in stages, kept in `versions/`:

| Ver | Optimization                                              | Idea                                                                 |
| --- | -------------------------------------------------------- | ------------------------------------------------------------------- |
| v0  | flat-stride baseline                                     | one thread / output pixel, all loads from global memory, no fusion   |
| v1  | register pool fusion + base-pointer hoist                | 4 register accumulators → 4-way ILP, weights reused across pool window |
| v2  | shared-memory weight broadcast                           | stage the `5×5` weight slice in `__shared__` once per `j`            |
| v3  | full shared-memory tiling                                | also stage the `36×36` input halo per `j` — every FMA reads shared mem |

`benchmark.sh` swaps each version into place, rebuilds, runs it, and tabulates
`Time / GFLOPS / Speedup` (restoring your working kernel on exit).

## Results

Measured on an **NVIDIA Tesla T4** (Turing, `sm_75`, CUDA 13.0):

```
Time: 0.099751 s
Perf: 1648.27 GFlops
PASS
```

## Build & run

Requires the CUDA toolkit (`nvcc`) and an `sm_75`-capable GPU (edit the
`-gencode` flag in the `makefile` for other architectures).

```bash
make test        # build + run the GPU kernel, log to run.log
make test-seq    # run the sequential CPU reference instead
make clean       # remove binaries and logs
bash benchmark.sh   # sweep all four optimization versions
```

`make test` sources `params.sh` for the launch dimensions, runs `./cnn`, and
appends `nvidia-smi` output to `run.log`.

## Repository layout

```
cnn_gpu.cu        # the optimized GPU kernel (final, tiled version)
cnn_gpu.cuh       # kernel declaration
makefile          # nvcc build + test/test-seq/benchmark targets
params.sh         # BLOCK / GRID launch dimensions
benchmark.sh      # optimization-sweep harness
versions/         # v0–v3 incremental kernel implementations
lib/              # provided harness:
  cnn.cuh           #   layer dimensions & indexing macros
  cnn_seq.cu/.cuh   #   sequential CPU reference
  main.cu           #   driver: load data, run, time, verify
  utils.cu/.cuh     #   data loading / verification helpers
  data/             #   input / weight / golden-output tensors
lab3-report.pdf   # writeup
```
