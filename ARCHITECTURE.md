# System Architecture: Sharded Storage & Dormant Ray Pruning (v5.1)

![Architecture Overview](docs/architecture_ru.png)

At the $10^{27}$ scale (segment length $L = 2 \cdot 10^{11}$, window width $bl = 6\,666\,666\,670$ mod-30 blocks), out of $1.052 \times 10^{12}$ live mod-30 waves ($7 \le p \le \lfloor\sqrt{X_2}\rfloor$), the vast majority have a period $p$ larger than the window width. Out of $8.419 \times 10^{12}$ rays per block, **99.77%** ($8.400 \times 10^{12}$) jump right over the window without marking a single composite. The entire architecture of `wave_sieve.c` and `gpu_tail.c` is designed to prune these dormant rays inside CPU/GPU registers without ever touching the 6.21 GB DRAM array (`win_bits`).

---

## Part I. Dormant Ray Pruning Pipeline

### 1. Pre-Read Volume & Tail Pruning (`.idx` & `ShardHeader`)
Before launching worker threads, `sieve_from_shards_mod30_c` and `sieve_super_window_mod30_c` read the 64-byte `ShardHeader` structures and load the `WIDX0001` index tables (`file_offset`, `base_p` checkpoints every 64 KiB):

* **Lower-bound pruning:** Short waves in L1 ($7 \le p \le 393\,216$) and L2 ($393\,216 < p \le 3.5 \cdot 10^8$, `MED_MAX_P`) are sieved directly in RAM and produce zero dormant rays. In **Pass 1** of the Super-Window mode, all shards below `SUPER_WINDOW_SPLIT_P` ($10^{12}$) are skipped completely—files `1e18` through `1e24` are not even opened during Pass 1.
* **Upper-bound pruning (CPU/GPU Auto-Balancer):** `choose_cpu_gpu_split_p` computes the optimal split boundary $p^*$ ($\approx 6.29\text{T}$ for 1 block, or $\approx 7.68\text{T}$ for $K = 10$ at $10^{27}$). A binary search (`idx_upper_bound_p`) in the last disk shard (`waves_shard_1e26.bin`) locates the exact stop offset `stop_file_offset`—the tail above $p^*$ is never read from SSD and is computed on-the-fly by the GPU.

### 2. Asynchronous Double-Buffered SSD Streaming (`AsyncShardReader`)
A dedicated background I/O thread (`async_reader_worker`) opens shards using WinAPI `CreateFileW` with `FILE_FLAG_SEQUENTIAL_SCAN` and reads chunks of `RBUF_CAP = 8.25 MiB` (`132 * 65536 + 4096` bytes) alternately into two slots (`rbuf0` and `rbuf1`):

* Before each read, the chunk end is aligned via binary search on `.idx` strictly to a 64 KiB checkpoint boundary. This prevents splitting 3-byte escape markers (`0xFF`, `uint16`) across buffer boundaries and eliminates an extra pre-scan pass.
* While the reader thread fills the free slot from SSD, 11 OpenMP worker threads (or 9 in hybrid Pass 2) process the loaded slot concurrently.

### 3. Lock-Free OpenMP Task Slicing & Division-Free Unpacking
The main thread slices each 8.25 MiB chunk along `.idx` entries into an array of up to 2,048 independent `ChunkTask` descriptors, each pre-populated with exact `start_off`, `end_off`, and `base_p`:

* OpenMP workers pull tasks via `schedule(dynamic, 1)`. For every half-gap byte `b_raw` (`< 255` in >99.99% of cases), the prime is updated via `p += (b_raw << 1)`, and its residue modulo 30 (`p_mod30`) is updated via lookup table `HG2_MOD30[b_raw]` with a single conditional subtraction of 30.
* `__builtin_prefetch(p_cur + 256, 0, 1)` brings upcoming delta bytes into L1 cache ahead of execution.

### 4. Single Remainder `cur_b mod p` per Wave (AVX2 + GPU Taylor)
Determining whether a wave is dormant requires computing `rem = B_cur mod p` once per prime wave (rather than 8 times per ray):

* **CPU L3 (`p_avx_min <= p <= p_avx_max`):** Setting `p_avx_min = floor(B_cur / 2^50) + 1024` guarantees FP64 quotient accuracy within $\pm 1$. The next batch of 4 primes `pv_next[0..3]` is dispatched into `_mm256_div_pd(vb, vp_next)` *before* integer processing of `pv_curr[0..3]` begins, overlapping FPU division with ALU execution. The exact remainder is recovered from the low 64 bits `cur_b_lo - qk * pk` with a single $\pm p_k$ correction.
* **GPU L4 (`gpu_tail.c`, K1 → K2 → K3):** The GPU generates primes $p$ on the fly inside a 960 KiB L2-resident tile (`K1` in `__local` memory up to 131K, `K2` via compressed SoA roots), and kernel `K3` (`eval_rays_taylor_k`) replaces 128-bit division with a quadratic Taylor expansion around the segment midpoint `p_mid` using fixed-point `SH = 24` (`mul_hi(d*d, S2)`)—completely avoiding FP64 and hardware integer division.

### 5. Computing All 8 Mod-30 Offsets via Modular Inverse & Symmetry
Using `rem`, the base offset `u0 = (rem == 0) ? 0 : (p - rem)` (first mod-30 block divisible by $p$) is computed in registers with zero divisions:

* `C30_LUT[p_mod30]` provides $c_{30}$ such that $c_{30} \cdot p \equiv 1 \pmod{30}$, and the inverse wheel step $\text{neg\_inv30} = \frac{c_{30} p - 1}{30}$ is obtained via a single multiplication by `0xEEEEEEEEEEEEEEEFULL` (the modular inverse of $15 \pmod{2^{64}}$).
* **Lower 4 rays (`j0..j3` for residues 1, 7, 11, 13):** Computed with three modular additions using steps `d6`, `d4`, `d2`.
* **Upper 4 rays (`j4..j7` for residues 17, 19, 23, 29):** Derived in parallel via mirror symmetry ($1+29 = 7+23 = 11+19 = 13+17 = 30$) around `sym = (2 * u0 - 1) mod p`: `j4 = (sym - j3) mod p`, ..., `j7 = (sym - j0) mod p`.

### 6. Branchless Dormant Ray Pruning (`any_hit`)
All 8 offsets $j_0 \dots j_7 \in [0 ; p - 1]$ are tested against the window width $W$ ($bl$ for a single block, or $W_{\text{super}} = K \cdot bl$ in Pass 1) using a single unsigned MSB check:

```c
uint64_t any_hit = ((j0 - W) | (j1 - W) | (j2 - W) | (j3 - W) |
                    (j4 - W) | (j5 - W) | (j6 - W) | (j7 - W)) >> 63;
```

* In unsigned 64-bit arithmetic, `j_r - W` underflows (setting bit 63 to `1`) if and only if $j_r < W$.
* When `any_hit == 0` (hinted via `__builtin_expect(..., 1)`—true for 93.8%–99.4% of long waves), only a register increment `l_sleep += 8` executes before advancing to the next prime. Neither the 6.21 GB `win_bits` array, DRAM cache lines, nor temporary files are touched.

### 7. Rare Active Ray Path & Root Boundary Protection
Only for the 0.6%–6.2% of waves where `any_hit == 1`:

* **Single Block / Pass 2:** `(j_r, bit_mask)` pairs enter a 64-slot `HitPrefetchRing` (`__builtin_prefetch` for write on `win_bits`) to hide random DRAM latency, clearing bits via `__atomic_fetch_and` (on GPU, hits are buffered in `d_hits` and applied by a 2-thread host helper `apply_gpu_hits_atomic_2t` overlapped with the next GPU batch).
* **Super-Window Pass 1:** `super_divmod_bl` converts $j < W_{\text{super}}$ into `(b_id, off)` without division. Hits in Block 0 go straight to `win_bits`, while hits for blocks `1..K-1` are buffered in `SuperThreadLocalBuf`, compressed into the 2-byte `SW04` format (512 sub-stripes of 64 KiB per 32 MiB macro-stripe), and written asynchronously to disk. In Pass 2, blocks `1..K-1` skip all heavy waves $p > 10^{12}$.
* **Root Boundary Guard ($p > p_{\text{safe}}$, near $\sqrt{X_2}$):** For the final $\approx 32$ primes where $p^2$ may fall inside the window, a dedicated guard verifies $30(B_{\text{cur}} + j) + R_r \ge p^2$ so the prime $p$ itself is never cleared.

### Performance Benchmark Evolution (v5.1 → v5.6.4, 20-Block Super-Window at $6.065 \times 10^{26}$)

With the **v5.6.4** upgrades (`R0 < L` piecewise Taylor filtering on CPU/GPU, `RA16` lock-free L2 atomics, `SW06` Golomb-Rice bucket compression with `CRT 7..67`, and the 29.7 KiB L1d-resident `BlockCrtFilterL1`), engine throughput increased significantly:

| Metric | v5.1 / v5.5 Baseline | v5.6.4 (Current) | Gain |
| :--- | :---: | :---: | :---: |
| **CPU / GPU Calibration** | `0.59B waves/s` / `51.05 s/T` | **`2.77–2.95B waves/s`** / **`26.8 s/T`** | **4.7–5.0×** CPU / **1.9×** GPU |
| **Super-Window Pass 1 (20 blocks)** | ~2,025 s (`101 s/blk`) | **~840–935 s** (`42–47 s/blk`) | **~2.2× faster** |
| **Temp Bucket Footprint (20 blocks)** | ~220 GiB (`SW04`, 2.13 B/hit) | **85.2 GiB** (`SW06`, **1.69 B/hit**) | **−61% disk I/O** |
| **Super-Window Pass 2 (blocks 2..20)** | ~185 s/blk | **~125–130 s/blk** | **~1.45× faster** |
| **Sustained Throughput** | ~0.70B – 0.81B integers/s | **~1.15B – 1.25B integers/s** (RAM: **1.58B/s**) | **~1.7× faster** |

---

## Part II. Sharded Storage Architecture (`WSHD0002` & `WIDX0001`)

### 1. Two-Tier Storage Strategy
Above `RAM_WAVE_LIMIT_X = 10^18`, storing explicit 128-bit ray coordinates (`WV128`, 40 bytes/wave) would require ~10.67 TB at $5.83 \cdot 10^{25}$ and ~42.1 TB at $10^{27}$. Instead, for $X > 10^{18}$, the engine uses **stateless delta-compressed prime shards** (`WSHD0002`) at **~1.00 byte/wave**, computing `cur_b mod p` dynamically for any target interval.

### 2. Shard Inventory (`SHARD_SPECS`)
With `MAX_DISK_SHARD_EXP = 26`, disk shards cover all primes up to $10^{13}$ (~351 GB total across two SSDs, storing $346\,065\,536\,836$ mod-30 waves):

| Shard Filename | Scale $10^k$ | Prime Range $p$ | Mod-30 Waves | Disk Size | Placement & Runtime Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `waves_shard_1e18.bin` | $10^{18}$ | $[5 ; 10^9]$ | $50\,847\,532$ | ~48.5 MB | C: (skipped; covered in RAM by L1+L2) |
| `waves_shard_1e19.bin` | $10^{19}$ | $(10^9 ; 3\,162\,277\,660]$ | $101\,029\,398$ | ~96.3 MB | C: (read in Pass 2) |
| `waves_shard_1e20.bin` | $10^{20}$ | $(3.16 \cdot 10^9 ; 10^{10}]$ | $303\,175\,579$ | ~289.1 MB | C: (read in Pass 2) |
| `waves_shard_1e21.bin` | $10^{21}$ | $(10^{10} ; 31\,622\,776\,601]$ | $912\,147\,300$ | ~869.9 MB | C: (read in Pass 2) |
| `waves_shard_1e22.bin` | $10^{22}$ | $(3.16 \cdot 10^{10} ; 10^{11}]$ | $2\,750\,855\,002$ | ~2.56 GB | C: (read in Pass 2) |
| `waves_shard_1e23.bin` | $10^{23}$ | $(10^{11} ; 316\,227\,766\,016]$ | $8\,313\,825\,647$ | ~7.72 GB | C: (read up to ~215B; remainder on GPU) |
| `waves_shard_1e24.bin` | $10^{24}$ | $(3.16 \cdot 10^{11} ; 10^{12}]$ | $25\,176\,031\,558$ | ~23.47 GB | C: (offloaded to GPU in Pass 2) |
| `waves_shard_1e25.bin` | $10^{25}$ | $(10^{12} ; 3\,162\,277\,660\,168]$ | $76\,375\,623\,757$ | ~71.1 GB | D: (`SHARD_CUSTOM_PATHS`, Pass 1) |
| `waves_shard_1e26.bin` | $10^{26}$ | $(3.16 \cdot 10^{12} ; 10^{13}]$ | $232\,082\,001\,065$ | ~245 GB | D: (`SHARD_CUSTOM_PATHS`, Pass 1 up to $p^*$) |
| `waves_shard_1e27.bin` | $10^{27}$ | $(10^{13} ; 31\,622\,776\,601\,683]$ | $706\,304\,629\,714$ | ~710 GB | Disabled (`MAX_DISK_SHARD_EXP = 26`); GPU L4 |

### 3. Binary Format (`WSHD0002`) & Index Files (`WIDX0001`)

* **`ShardHeader` (64 bytes):** `magic = "WSHD0002"`, `min_p_start`, `max_p_covered`, `last_prime`, `wave_count`, `data_bytes` (validated against `file_size == 64 + data_bytes`), and 16 reserved bytes.
* **Delta Stream (`0x40+`):** Half-gaps $hg_k = (p_k - p_{k-1}) / 2$ encoded as 1 byte (`uint8`) when $hg_k \le 254$ (gaps $\le 508$), or 3 bytes (`0xFF` + `uint16` little-endian) when $hg_k \ge 255$ (gaps up to $131\,070$).
* **Companion Index (`<shard>.bin.idx`, `WIDX0001`):** 64-byte `IdxHeader` (bound to `shard_data_bytes` and `shard_last_prime`) + array of 16-byte `(file_offset, base_p)` checkpoints every `STRIDE = 65536` bytes (~15–16 KB per 1 GB of shard data). Enables $O(\log N)$ tail cutoff, chunk boundary alignment, and lock-free OpenMP task slicing.
* **Crash-Safe Generation (`build_or_append_shard_c`):** Syncs `ShardHeader` every 256 MiB and uses `truncate_file_64` on disk-full (`-7`) or `Ctrl+C` (`-99`) to guarantee zero corruption.
