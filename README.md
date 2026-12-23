
# Exact Calculation of the (10<sup>24</sup> + 10<sup>12</sup>)-th Prime Number
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24648778.svg)](https://doi.org/10.5281/zenodo.24648778)

**Result:**

```text
p(10^24 + 10^12) = 58 310 039 994 895 911 933 558 227
```

* **Previous prime (p<sub>n-1</sub>):** `58 310 039 994 895 911 933 558 209`
* **Next prime (p<sub>n+1</sub>):** `58 310 039 994 895 911 933 558 257`
* **Reference starting point (p<sub>10^24</sub>):** `58 310 039 994 836 584 070 534 263` (verified via [OEIS A119780](https://oeis.org) / [OEIS A006988](https://oeis.org))
* **Total integers sieved (ΔX):** `59 327 863 023 964` (≈ 5.93 × 10<sup>13</sup>)
* **Computation period:** November 16 – November 27, 2026 (~8 days of active runtime including iterative engine optimizations)

---

## Overview & Methodology

This repository contains the source code, architecture overview, and verification logs for finding the exact (10<sup>24</sup> + 10<sup>12</sup>)-th prime number using a custom segmented prime sieve ("Wave Theory" model) accelerated by hybrid CPU/GPU execution on a standard consumer desktop PC.
- Detailed technical specification: [ARCHITECTURE.md](ARCHITECTURE.md) | [ARCHITECTURE_RU.md](ARCHITECTURE_RU.md)
- Build, configuration & deployment guide (v5.5): [DEPLOYMENT.md](DEPLOYMENT.md) | [DEPLOYMENT_RU.md](DEPLOYMENT_RU.md)

### Key Architectural Features
1. **Modulo-30 Wheel Factorization ("30-blocks"):**
   Candidates are packed into 30-number blocks (8 coprime residues per 30 integers), drastically reducing memory bandwidth and bit-level operations.
2. **Sharded Exclusion Waves (`waves_shard_*.bin` + `.idx`):**
   Precomputed prime divisors up to √X ≈ 7.636 × 10<sup>12</sup> are partitioned into range-based binary shards (`1e18` through `1e26`) stored across NVMe/SSD and high-capacity HDD storage.
3. **Dormant Ray Pruning ("Sleeping Waves" Filtering):**
   Using `.idx` metadata, inactive prime rays ("dormant waves") that do not hit the current segment of length L = 2 × 10<sup>11</sup> are skipped prior to sieving. On a typical window, over **99.3%** of the 2.134 × 10<sup>12</sup> stored waves are pruned, leaving only ~1.445 × 10<sup>10</sup> active rays.
4. **Hybrid C/OpenMP + GPU OpenCL Engine (v5.6.4):**
   Workload is dynamically auto-balanced between CPU threads (11–12 OpenMP worker threads) and GPU (OpenCL) using `R0 < L` piecewise Taylor evaluation, an L1d-resident `CRT 7..29` filter (29.7 KiB), and Golomb-Rice compressed Super-Window buckets (`SW06`). While the initial Nov 2026 run at $5.83 \times 10^{25}$ ran at **720M – 810M integers/sec**, the latest **v5.6.4** engine achieves **1.15B – 1.25B integers/sec** sustained (**1.58B integers/sec** on RAM-resident blocks) even at the $6.065 \times 10^{26}$ scale.
 810M integers/sec** at the 5.83 × 10<sup>25</sup> scale.
5. **Bidirectional Sieving & $N$-th Prime Search:**
   Supports both forward and backward interval traversal (`backward_range_cursor.txt`) as well as left- or right-anchored $N$-th prime search (`FindNthPrime.py`) using a 5-point Gauss-Legendre solver.


---

## Hardware & Environment

* **CPU:** AMD Ryzen 5 3600 (6 cores / 12 threads, 4.2 GHz; 11 OpenMP threads allocated to compute)
* **GPU:** NVIDIA GeForce GTX 1060 6GB (OpenCL)
* **RAM:** 16 GB DDR4-3000 (G.Skill Aegis, dual-channel; peak window memory usage: ~6.21 GB)
* **Storage:** Samsung SSD 970 EVO 1TB (NVMe), Samsung SSD 850 EVO 500GB, Samsung SSD 860 QVO 1TB, Toshiba MG08ACA16TE 16TB
* **OS & Runtime:** Windows 10 Enterprise x64, C DLL (OpenMP) + OpenCL

---

## Repository Structure

* `/src/en` — English-interface release: C/OpenMP core DLL, OpenCL kernels, and Python runners (`WindowPrime6.py`, `FindNthPrime.py`).
* `/src/ru` — Russian-interface release: full Russian UI & console output version of the v5.5 engine.
* `/logs` — Calculation logs with intermediate checkpoints π(X) every 2 × 10<sup>11</sup> integers.
* `/docs` — Architectural diagrams and pipeline flowcharts.
* `README_RU.md` — Описание проекта на русском языке.
---

## Independent Verification

Any interval from the `/logs` directory can be independently verified using standard fast segmented sieves (such as Kim Walisch's `primesieve`):
1. Pick any checkpoint interval `(X_a ; X_b]` from the log.
2. Run `primesieve X_a X_b --count` to confirm that the exact prime count matches `Найдено простых` in the log, as well as the boundary primes (`Первое простое` and `Последнее простое`).
3. Verify the primality of `58 310 039 994 895 911 933 558 227` and its neighbors (`...209` and `...257`) using deterministic primality tests.

---

## Author

* **Author:** Leonid Heraskin
* **Date:** November 2026
