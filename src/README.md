# Source Code & Build Instructions (`/src`)

This directory contains the complete source code of the hybrid CPU/GPU segmented prime sieve ("Wave Theory" engine) used to compute $p_{10^{24} + 10^{12}}$.

## File Overview

* **`WindowPrime6.py`** — Main interactive runner and shard manager. Handles 128-bit range partitioning, automatic management/verification of binary prime shards (`waves_shard_*.bin`) and `.idx` index files, super-window batching, and progress logging.
* **`FindNthPrime.py`** — $N$-th prime finder. Uses a 5-point Gauss-Legendre logarithmic integral ($\operatorname{Li}(X)$) Newton solver to estimate the target position from known anchors, runs a multi-block wave bridge (`Stage 1`), and finishes with a multi-process deterministic Miller-Rabin exact scan (`Stage 2`).
* **`wave_sieve.c`** — High-performance C/OpenMP core (`wave_sieve.dll` / `wave_sieve.so`). Implements:
  * 128-bit arithmetic with x86-64 hardware `divq` remainder instructions;
  * Modulo-30 wheel factorization (8 coprime residues per byte);
  * 4-level sieving hierarchy: L2-tiled small waves ($7 \le p \le 393\,216$), 2-stage bucketed medium waves ($393\,216 < p \le 3.5 \times 10^8$), AVX2-pipelined shard streaming with `.idx` tail pruning, and on-the-fly tail generation;
  * Multi-block "Super-Window" engine (`SW04` 2-byte macro-stripe compression) and dynamic CPU/GPU workload auto-balancing.
* **`gpu_tail.c`** — Standalone OpenCL GPU accelerator (`gpu_tail.dll` / `gpu_tail.so`). Dynamically loads the system `OpenCL.dll` at runtime (no external SDK required) and executes L2-resident 960 KiB tile sieving with quadratic Taylor expansion for the upper prime tail ($p > p^*$).

---

## Compilation (Windows / MinGW-w64)

Build both shared libraries in the `/src` directory:

```powershell
# 1. Build the C/OpenMP CPU core
gcc -O3 -shared -static -fopenmp -march=znver2 -mavx2 wave_sieve.c -o wave_sieve.dll

# 2. Build the OpenCL GPU tail module (no OpenCL SDK headers/libs needed)
gcc -O3 -shared -static -march=znver2 gpu_tail.c -o gpu_tail.dll
```

*(For non-Ryzen x86-64 CPUs, replace `-march=znver2` with `-march=native`.)*

---

## Running

```powershell
# Interval / checkpoint sieving:
python WindowPrime6.py

# Finding the N-th prime (e.g. N = 10^24 + 10^12):
python FindNthPrime.py
```

### Binary Formats Used by the Engine
* **`WSHD0002` (`waves_shard_*.bin`):** 64-byte header followed by delta-encoded half-gaps `(p_i - p_{i-1}) / 2` (1 byte if `< 255`, or `0xFF` + 16-bit little-endian integer).
* **`WIDX0001` (`*.bin.idx`):** 64-byte header + array of `(file_offset, base_p)` checkpoints every 64 KiB for binary-search tail cutoff and lock-free OpenMP task slicing.
* **`SW04` / `SW05` (Super-Window temp buckets):** 256 macro-stripes (32 MiB each) subdivided into 4,096 sub-buckets (512 $\times$ 64 KiB tiles $\times$ 8 mod-30 rays) storing 16-bit relative offsets (~2.12 bytes per hit).
