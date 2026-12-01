# Low-Level Pipeline Details: Mod-30 Wheel, GPU Kernels & v5.1 Dataflow

This document covers the internal mechanics of the **v5.1** hybrid engine (`wave_sieve.c` and `gpu_tail.c`), including bidirectional (forward/backward) range sieving, modulo-30 wheel symmetry, and the 3-stage OpenCL GPU pipeline.

---

## 1. Modulo-30 Wheel & 8-Ray Symmetry (`wave_sieve.c` / `gpu_tail.c`)

![Modulo-30 8-Ray Wheel Scheme](docs/mod30_wheel_rays.png)

1. **1 Byte = 30 Integers Packing:**
   Each byte `win_bits[B]` encodes the 8 residues coprime to 30: $R = \{1, 7, 11, 13, 17, 19, 23, 29\}$ (representing integers $N = 30B + R_r$). All 22 multiples of `2, 3, 5` per 30 integers (73.3%) are eliminated by the byte layout itself, and the step of every ray for a prime $p \ge 7$ is exactly $p$ bytes.

2. **Single Remainder & Division-Free Wheel Step:**
   Instead of performing 8 divisions per prime wave $p$, a single remainder `rem = cur_b mod p` is computed (vectorized 4 waves at a time on CPU via AVX2 `vdivpd`, or via linear/quadratic Taylor expansion on GPU). From `rem`, the base shift `u0 = (p - rem) mod p` and inverse wheel step `neg_inv30 = ((c30 * p - 1) >> 1) * 0xEEEEEEEEEEEEEEEFULL` (where $c_{30}p \equiv 1 \pmod{30}$ from `C30_LUT`) are obtained without division.

3. **4 Additions + 4 Mirror Subtractions (Mod-30 Symmetry):**
   * Using residue differences (`+6, +4, +2`), the lower 4 ray offsets are computed first: `j0` (`+1`), `j1` (`+7`), `j2` (`+11`), and `j3` (`+13`).
   * Exploiting pairwise residue symmetry ($1+29 = 7+23 = 11+19 = 13+17 = 30$) around the axis `sym = (2 * u0 - 1) mod p`, the upper 4 rays `j4..j7` are computed simultaneously across ALU ports as `(sym - j_{7-r}) mod p`.

4. **Branchless Dormant Pruning & Bit Clearing:**
   * A single expression `any_hit = ((j0 - W) | ... | (j7 - W)) >> 63` tests all 8 rays at once. For 94%–99% of long waves `any_hit == 0`—the counter increments `sleep += 8` without touching the 6.21 GB DRAM array.
   * When `any_hit == 1`, active rays ($j_r < W$) clear their corresponding bit (`win_bits[j_r] &= ~(1 << r)`) via the 64-slot `HitPrefetchRing` buffer (or spill into 2-byte `SW04` buckets on disk `K:`), preserving the exact invariant $8 \cdot N_{\text{short}} + N_{\text{active\_long}} + N_{\text{sleeping}} = 8 \cdot N_{\text{waves}}$.

---

## 2. Internal GPU Pipeline: `K1 → K2 → K3` (GTX 1060 6GB, OpenCL)

![GPU Internal Pipeline](docs/gpu_pipeline_k1_k2_k3.png)

The `gpu_tail.dll` module is built around an L2-resident tile `d_sieve` of `960 KiB` (`30 × 32 KiB`) with zero `double` (FP64) math and zero hardware integer divisions in hot loops. Each batch processes up to `16` L2 tiles (`480` segments) across four stages:

1. **Kernel `K1` (`sieve_small_local_k` — Fast SM Local Memory):**
   Launches `30` workgroups of `256` threads (`1` segment of `32 KiB` per workgroup, `3 WG` per SM across `10 SM`). Copies the precomputed `{7, 11, 13, 17, 19}` template (`323 KiB`) into `__local uint seg[8192]`, marks all small root primes $23 \le q \le 131\,072$ via 64-bit `mul_hi` and `atomic_and` in local memory, and writes the resulting segment to `d_sieve` (`960 KiB` resident in GPU L2 cache).

2. **Kernel `K2` (`sieve_large_l2_k` — Large Root Primes in L2):**
   Each thread processes a compressed Structure-of-Arrays (SoA) group of `16` large root primes ($q > 131\,072$, up to $5.62\text{M}$ at the $10^{27}$ scale; total table size `~460 KiB`). The remainder `tile_b mod q` is computed in 2 steps using hardware `native_recip((float)q)`, and all 8 rays are cleared via `atomic_and` directly in L2-resident `d_sieve`—accelerating `K2` by `22.3×`.

3. **Kernel `K3` (`eval_rays_taylor_k` — Division-Free 8-Ray Evaluation):**
   `30 WG × 256` threads extract surviving primes $p_k$ from `d_sieve` via `ctz32` and evaluate the quotient $q_k = \lfloor B / p_k \rfloor$ using the precomputed Taylor table `d_taylor` (fast linear variant `SH = 32` without `mul_hi` in Pass 1; quadratic variant `SH = 24` with `mul_hi(d^2, S2)` in Pass 2 for `200B..1T`). Active hits ($j_r < bl$) are appended via `atomic_inc` into `d_hits` (up to `8,388,608` hits / `64 MiB` VRAM), and wave/ray counters are reduced into `d_wg_stats`.

4. **PCIe + Host Overlap (`clFlush`):**
   Immediately after enqueuing batch `N + 1`, `clFlush` starts GPU execution while the CPU concurrently processes `h_hits` from batch `N` (routing Block 0 to RAM and Blocks `1..K-1` to 2-byte disk buckets in Pass 1, or applying hits via 2-thread `apply_gpu_hits_atomic_2t` with `HitPrefetchRing` in Pass 2). At $10^{27}$, this pipeline sustains **1.16–1.36 billion waves/sec** (`K1: 287s | K2: 177s | K3: 259s` in Pass 1; `13s / 6s / 15s` per block in Pass 2).

---

## 3. End-to-End Engine Dataflow (`v5.1`, Super-Window $K = 5\text{–}10$)

![v5.1 Engine Dataflow](docs/super_window_v51_flow.png)

1. **Input & Control (`WindowPrime6.py` / `FindNthPrime.py`):**
   Accepts forward or backward range bounds $(X_1 ; X_2]$ or a target prime index $N$ (with 5-point Gauss-Legendre $\operatorname{Li}(X)$ Newton estimation), verifies binary shards and `.idx` files, partitions the span into $L = 2 \cdot 10^{11}$ blocks (`6.21 GB` RAM in mod-30 layout), and invokes `wave_sieve.dll`.

2. **Pass 1 — Heavy Waves ($p > 10^{12}$) Across All $K$ Blocks Simultaneously:**
   * Initializes Block 0 in `win_bits` (`L1 + L2` up to $10^9$).
   * The auto-balancer computes the optimal split point $p^*$ ($\approx 7.68\text{T}$ at $10^{27}$; $\approx 3.05\text{T}$ at $5.83 \cdot 10^{25}$) and runs two workers in parallel: **`CPU L3` (AVX2 `vdivpd`)** streams shards `1e25–1e26` from SSD `D:`, while **`GPU L4` (GTX 1060 OpenCL)** sieves the tail $p > p^*$ on the fly.
   * Hits in Block 0 directly update `win_bits` (RAM), while hits for future blocks `1..K-1` are compressed into 2-byte `SW04` packets (`2.13 B/hit`) and written asynchronously to disk **`K:`** (`sw_blk_XX.bin`).

3. **Pass 2 — Hybrid Per-Block Assembly ($b = 1 \dots K$):**
   * Executes **`L1` (384 KiB tiles)** and **2-stage `L2` up to $10^9$** in RAM with zero disk I/O.
   * Runs three overlapping branches concurrently on `win_bits` using atomic bit clearing: **`CPU L3` (9 threads)** reads light shards `1e19–1e22` from SSD `C:` ($10^9 < p \le 200\text{B}$), **`GPU` (GTX 1060)** sieves $200\text{B} < p \le 10^{12}$ with 2-thread hit application, and **`apply.tmp` (2 threads)** streams and applies `sw_blk_XX.bin` from disk `K:` (deleting each temporary bucket file immediately after use).

4. **Finalization & Logging:**
   Applies boundary bitmasks, counts primes via hardware `popcnt64` (`0.2s`), extracts boundary primes, verifies the 8-ray accounting balance, and appends the checkpoint to `prime_intervals_log.txt` along with `high_range_cursor.txt` / `backward_range_cursor.txt`.
