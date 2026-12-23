#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <cpuid.h>
#define WAVE_X86_RUNTIME_DISPATCH 1
#else
#define WAVE_X86_RUNTIME_DISPATCH 0
#endif

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#define EXPORT __declspec(dllexport)

static FILE *open_file_utf8(const char *utf8_path, const char *mode) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, NULL, 0);
    if (wlen <= 0) return fopen(utf8_path, mode);
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wpath) return NULL;
    MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, wpath, wlen);

    wchar_t wmode[16];
    int mlen = MultiByteToWideChar(CP_UTF8, 0, mode, -1, wmode, 16);
    FILE *fp = NULL;
    if (mlen > 0) {
        fp = _wfopen(wpath, wmode);
    }
    free(wpath);
    return fp;
}

static int64_t get_file_size_64(FILE *fp) {
    if (_fseeki64(fp, 0LL, SEEK_END) != 0) return -1;
    __int64 sz = _ftelli64(fp);
    return (int64_t)sz;
}

static int seek_file_64(FILE *fp, uint64_t offset) {
    return _fseeki64(fp, (__int64)offset, SEEK_SET);
}

static int truncate_file_64(FILE *fp, uint64_t new_size) {
    fflush(fp);
    return _chsize_s(_fileno(fp), (__int64)new_size);
}

static int remove_file_utf8(const char *utf8_path) {
    if (!utf8_path) return 0;
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, NULL, 0);
    if (wlen <= 0) return remove(utf8_path);
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wpath) return remove(utf8_path);
    MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, wpath, wlen);
    int rc = _wremove(wpath);
    free(wpath);
    return rc;
}
#else
#include <pthread.h>
#include <unistd.h>
#include <dlfcn.h>
#define EXPORT

static FILE *open_file_utf8(const char *utf8_path, const char *mode) {
    return fopen(utf8_path, mode);
}

static int64_t get_file_size_64(FILE *fp) {
    if (fseeko(fp, 0, SEEK_END) != 0) return -1;
    off_t sz = ftello(fp);
    return (int64_t)sz;
}

static int seek_file_64(FILE *fp, uint64_t offset) {
    return fseeko(fp, (off_t)offset, SEEK_SET);
}

static int truncate_file_64(FILE *fp, uint64_t new_size) {
    fflush(fp);
    return ftruncate(fileno(fp), (off_t)new_size);
}

static int remove_file_utf8(const char *utf8_path) {
    if (!utf8_path) return 0;
    return remove(utf8_path);
}
#endif

/* ============================================================================
 * ГЛОБАЛЬНЫЙ МЕХАНИЗМ ПРЕРЫВАНИЯ ПО CTRL+C (WAVE_ERR_CANCELLED = -99)
 * ============================================================================ */
#define WAVE_ERR_CANCELLED (-99)

typedef void (*PFN_gpu_tail_cancel_fn)(void);
static PFN_gpu_tail_cancel_fn g_gpu_request_cancel = NULL;
static PFN_gpu_tail_cancel_fn g_gpu_reset_cancel   = NULL;

static volatile int g_cancel_requested = 0;
static volatile int g_in_c_work        = 0;

static inline int is_cancel_req(void) {
    return __atomic_load_n(&g_cancel_requested, __ATOMIC_RELAXED) != 0;
}

static inline void enter_c_work(void) {
    __atomic_store_n(&g_in_c_work, 1, __ATOMIC_RELEASE);
}

static inline void leave_c_work(void) {
    __atomic_store_n(&g_in_c_work, 0, __ATOMIC_RELEASE);
}

#ifdef _WIN32
static volatile LONG g_ctrl_handler_installed = 0;

static void print_utf8_stderr_win(const char *utf8_msg) {
    HANDLE h_err = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    if (h_err != INVALID_HANDLE_VALUE && h_err != NULL && GetConsoleMode(h_err, &mode)) {
        wchar_t wbuf[256];
        int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_msg, -1, wbuf, (int)(sizeof(wbuf) / sizeof(wbuf[0])));
        if (wlen > 1) {
            DWORD written = 0;
            WriteConsoleW(h_err, wbuf, (DWORD)(wlen - 1), &written, NULL);
            return;
        }
    }
    fprintf(stderr, "%s", utf8_msg);
    fflush(stderr);
}

static BOOL WINAPI wave_console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) {
        if (__atomic_load_n(&g_in_c_work, __ATOMIC_ACQUIRE) != 0) {
            if (__atomic_exchange_n(&g_cancel_requested, 1, __ATOMIC_SEQ_CST) == 0) {
                if (g_gpu_request_cancel) g_gpu_request_cancel();
                print_utf8_stderr_win("\n[Ctrl+C] Получен запрос прерывания — корректная остановка и очистка...\n");
            }
            return TRUE;
        }
        /* Вне C-расчётов (например, при вводе input()) отдаём Ctrl+C обратно в Python */
        return FALSE;
    }
    return FALSE;
}

static void ensure_ctrl_handler_installed(void) {
    if (InterlockedCompareExchange(&g_ctrl_handler_installed, 1, 0) == 0) {
        SetConsoleCtrlHandler(wave_console_ctrl_handler, TRUE);
    }
}
#else
static void ensure_ctrl_handler_installed(void) {}
#endif

EXPORT void reset_cancel_c(void) {
    ensure_ctrl_handler_installed();
    __atomic_store_n(&g_cancel_requested, 0, __ATOMIC_SEQ_CST);
    if (g_gpu_reset_cancel) g_gpu_reset_cancel();
}

EXPORT void request_cancel_c(void) {
    __atomic_store_n(&g_cancel_requested, 1, __ATOMIC_SEQ_CST);
    if (g_gpu_request_cancel) g_gpu_request_cancel();
}

EXPORT int is_cancelled_c(void) {
    return is_cancel_req();
}

/* ============================================================================
 * АВТООПРЕДЕЛЕНИЕ НАБОРА ИНСТРУКЦИЙ CPU В РАНТАЙМЕ (CPUID + XGETBV: AVX2 / POPCNT)
 * Позволяет собирать единый переносимый wave_sieve.dll с -march=x86-64:
 * на современных CPU (2013+) автоматически включаются AVX2 + POPCNT,
 * на старых CPU без AVX2 — безопасный скалярный путь без Illegal Instruction.
 * ============================================================================ */
static volatile int g_cpu_caps_inited = 0;
static int g_cpu_has_avx2   = 0;
static int g_cpu_has_popcnt = 0;

static void detect_cpu_caps_once(void) {
    if (__atomic_load_n(&g_cpu_caps_inited, __ATOMIC_ACQUIRE)) return;
    int has_avx2 = 0;
    int has_popcnt = 0;
#if WAVE_X86_RUNTIME_DISPATCH
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        if ((ecx & (1U << 23)) != 0U) has_popcnt = 1;
        int has_osxsave = ((ecx & (1U << 27)) != 0U);
        int has_avx     = ((ecx & (1U << 28)) != 0U);
        if (has_osxsave && has_avx) {
            uint32_t xcr0_lo = 0U, xcr0_hi = 0U;
            __asm__ volatile ("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0U));
            if ((xcr0_lo & 0x6U) == 0x6U) {
                if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
                    if ((ebx & (1U << 5)) != 0U) has_avx2 = 1;
                }
            }
        }
    }
#elif defined(__AVX2__)
    has_avx2 = 1;
#endif
    g_cpu_has_avx2   = has_avx2;
    g_cpu_has_popcnt = has_popcnt;
    __atomic_store_n(&g_cpu_caps_inited, 1, __ATOMIC_RELEASE);
}

static inline int cpu_has_avx2(void) {
    if (__builtin_expect(!__atomic_load_n(&g_cpu_caps_inited, __ATOMIC_ACQUIRE), 0)) {
        detect_cpu_caps_once();
    }
    return g_cpu_has_avx2;
}

static inline int cpu_has_popcnt(void) {
    if (__builtin_expect(!__atomic_load_n(&g_cpu_caps_inited, __ATOMIC_ACQUIRE), 0)) {
        detect_cpu_caps_once();
    }
    return g_cpu_has_popcnt;
}

EXPORT void get_cpu_caps_c(int *out_has_avx2, int *out_has_popcnt) {
    detect_cpu_caps_once();
    if (out_has_avx2)   *out_has_avx2   = g_cpu_has_avx2;
    if (out_has_popcnt) *out_has_popcnt = g_cpu_has_popcnt;
}

/* ============================================================================
 * 128-БИТНАЯ АРИФМЕТИКА + АППАРАТНЫЙ 64-БИТНЫЙ ОСТАТОК НА x86-64 (DIVQ)
 * ============================================================================ */
#if defined(__SIZEOF_INT128__) && !defined(FORCE_PORTABLE_U128)
typedef unsigned __int128 u128;

static inline u128 u128_make(uint64_t hi, uint64_t lo) {
    return ((u128)hi << 64) | (u128)lo;
}
static inline u128 u128_from_u64(uint64_t lo) { return (u128)lo; }
static inline uint64_t u128_hi(u128 x) { return (uint64_t)(x >> 64); }
static inline uint64_t u128_lo(u128 x) { return (uint64_t)x; }
static inline int u128_lt(u128 a, u128 b) { return a < b; }
static inline int u128_le(u128 a, u128 b) { return a <= b; }
static inline int u128_gt(u128 a, u128 b) { return a > b; }
static inline u128 u128_add(u128 a, u128 b) { return a + b; }
static inline u128 u128_sub(u128 a, u128 b) { return a - b; }
static inline u128 u128_mul_u64(uint64_t a, uint64_t b) { return (u128)a * (u128)b; }
static inline u128 u128_shr1(u128 a) { return a >> 1; }
static inline uint64_t u128_mod_u64(u128 a, uint64_t d) { return (uint64_t)(a % (u128)d); }
static inline u128 u128_div_u64(u128 a, uint64_t d) { return a / (u128)d; }

#else
typedef struct {
    uint64_t hi;
    uint64_t lo;
} u128;

static inline u128 u128_make(uint64_t hi, uint64_t lo) {
    u128 r = {hi, lo};
    return r;
}
static inline u128 u128_from_u64(uint64_t lo) {
    u128 r = {0ULL, lo};
    return r;
}
static inline uint64_t u128_hi(u128 x) { return x.hi; }
static inline uint64_t u128_lo(u128 x) { return x.lo; }

static inline int u128_lt(u128 a, u128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo < b.lo);
}
static inline int u128_le(u128 a, u128 b) {
    return (a.hi < b.hi) || (a.hi == b.hi && a.lo <= b.lo);
}
static inline int u128_gt(u128 a, u128 b) {
    return (a.hi > b.hi) || (a.hi == b.hi && a.lo > b.lo);
}
static inline u128 u128_add(u128 a, u128 b) {
    u128 r;
    r.lo = a.lo + b.lo;
    r.hi = a.hi + b.hi + (r.lo < a.lo ? 1ULL : 0ULL);
    return r;
}
static inline u128 u128_sub(u128 a, u128 b) {
    u128 r;
    r.lo = a.lo - b.lo;
    r.hi = a.hi - b.hi - (a.lo < b.lo ? 1ULL : 0ULL);
    return r;
}
static inline u128 u128_mul_u64(uint64_t a, uint64_t b) {
    uint64_t a_lo = (uint32_t)a, a_hi = a >> 32;
    uint64_t b_lo = (uint32_t)b, b_hi = b >> 32;
    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;
    uint64_t mid = (p0 >> 32) + (uint32_t)p1 + (uint32_t)p2;
    u128 r;
    r.lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
    r.hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
    return r;
}
static inline u128 u128_shr1(u128 a) {
    u128 r;
    r.lo = (a.lo >> 1) | (a.hi << 63);
    r.hi = a.hi >> 1;
    return r;
}
static inline u128 u128_divmod_u64(u128 a, uint64_t d, uint64_t *rem_out) {
    if (a.hi == 0) {
        if (rem_out) *rem_out = a.lo % d;
        return u128_from_u64(a.lo / d);
    }
    u128 q = {0ULL, 0ULL};
    uint64_t r = 0ULL;
    for (int bit = 127; bit >= 0; bit--) {
        uint64_t carry = r >> 63;
        r = (r << 1) | ((bit >= 64) ? ((a.hi >> (bit - 64)) & 1ULL) : ((a.lo >> bit) & 1ULL));
        if (carry || r >= d) {
            r -= d;
            if (bit >= 64) q.hi |= (1ULL << (bit - 64));
            else q.lo |= (1ULL << bit);
        }
    }
    if (rem_out) *rem_out = r;
    return q;
}
static inline uint64_t u128_mod_u64(u128 a, uint64_t d) {
    uint64_t r = 0;
    u128_divmod_u64(a, d, &r);
    return r;
}
static inline u128 u128_div_u64(u128 a, uint64_t d) {
    return u128_divmod_u64(a, d, NULL);
}
#endif

static inline uint64_t u128_shr50_checked(u128 a, int *out_ok) {
    uint64_t hi = u128_hi(a);
    if (hi >= (1ULL << 50)) {
        *out_ok = 0;
        return 0ULL;
    }
    *out_ok = 1;
    return (hi << 14) | (u128_lo(a) >> 50);
}

static inline uint64_t mod128_u64_hw(uint64_t hi, uint64_t lo, uint64_t d) {
    if (hi == 0ULL) {
        return lo % d;
    }
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__)
    if (hi < d) {
        uint64_t rem, quot;
        __asm__ ("divq %4" : "=a"(quot), "=d"(rem) : "0"(lo), "1"(hi), "rm"(d));
        return rem;
    }
#endif
    return u128_mod_u64(u128_make(hi, lo), d);
}

static inline u128 first_hit_ge(u128 m0, u128 m_start, uint64_t step) {
    if (u128_le(m_start, m0)) {
        return m0;
    }
    u128 diff = u128_sub(m_start, m0);
    uint64_t rem = mod128_u64_hw(u128_hi(diff), u128_lo(diff), step);
    if (rem == 0ULL) {
        return m_start;
    }
    return u128_add(m_start, u128_from_u64(step - rem));
}

/* Порог p_safe для Mod-30: при p <= p_safe выполнено p^2 < 30 * B_cur + 1 */
static uint64_t compute_p_safe_mod30(u128 cur_b) {
    u128 x_min = u128_add(u128_mul_u64(u128_lo(cur_b), 30ULL), u128_from_u64(1ULL));
    if (u128_hi(cur_b) != 0ULL) {
        u128 hi_part = u128_mul_u64(u128_hi(cur_b), 30ULL);
        x_min = u128_add(u128_make(u128_lo(hi_part), 0ULL), x_min);
    }
    if (u128_hi(x_min) >= 0xFFFFFFFFULL) {
        return UINT64_MAX - 16ULL;
    }
    double approx = sqrt((double)u128_hi(x_min) * 18446744073709551616.0 + (double)u128_lo(x_min));
    uint64_t root = (uint64_t)approx;
    return (root > 32ULL) ? (root - 32ULL) : 0ULL;
}

/* ============================================================================
 * КОНСТАНТЫ КОЛЕСА MOD-30 + БУФЕР УПРЕЖДАЮЩЕЙ ПОДКАЧКИ (HIT PREFETCH RING)
 * ============================================================================ */
static const uint64_t R30[8] = { 1ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL };

static const uint8_t INV_MASK_MOD30[8] = {
    (uint8_t)~0x01U, (uint8_t)~0x02U, (uint8_t)~0x04U, (uint8_t)~0x08U,
    (uint8_t)~0x10U, (uint8_t)~0x20U, (uint8_t)~0x40U, (uint8_t)~0x80U
};

/* Множитель c для (p % 30) такой, что c * p == 1 (mod 30) */
static const uint8_t C30_LUT[30] = {
    0,  1, 0, 0, 0, 0, 0, 13, 0, 0,
    0, 11, 0, 7, 0, 0, 0, 23, 0, 19,
    0,  0, 0, 17, 0, 0, 0, 0, 0, 29
};

static inline void clear_byte_mask_atomic(uint8_t *win_bits, uint64_t byte_idx, uint8_t bit_mask) {
    uint8_t *byte_ptr = &win_bits[byte_idx];
    if (__builtin_expect((*byte_ptr & bit_mask) != 0, 0)) {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_fetch_and(byte_ptr, (uint8_t)~bit_mask, __ATOMIC_RELAXED);
#else
        *byte_ptr &= (uint8_t)~bit_mask;
#endif
    }
}

#define HIT_RING_SIZE 64U
#define HIT_RING_MASK (HIT_RING_SIZE - 1U)

typedef struct {
    uint64_t idx[HIT_RING_SIZE];
    uint8_t  mask[HIT_RING_SIZE];
    uint32_t head;
    uint32_t count;
} HitPrefetchRing;

static inline void hit_ring_push(HitPrefetchRing *r, uint8_t *win_bits, uint64_t byte_idx, uint8_t bit_mask) {
    __builtin_prefetch(&win_bits[byte_idx], 1, 0);
    if (__builtin_expect(r->count == HIT_RING_SIZE, 1)) {
        uint32_t pos = r->head;
        clear_byte_mask_atomic(win_bits, r->idx[pos], r->mask[pos]);
        r->idx[pos]  = byte_idx;
        r->mask[pos] = bit_mask;
        r->head      = (pos + 1U) & HIT_RING_MASK;
    } else {
        uint32_t pos = (r->head + r->count) & HIT_RING_MASK;
        r->idx[pos]  = byte_idx;
        r->mask[pos] = bit_mask;
        r->count++;
    }
}

static inline void hit_ring_flush(HitPrefetchRing *r, uint8_t *win_bits) {
    while (r->count > 0U) {
        uint32_t pos = r->head;
        clear_byte_mask_atomic(win_bits, r->idx[pos], r->mask[pos]);
        r->head = (pos + 1U) & HIT_RING_MASK;
        r->count--;
    }
}

/* ============================================================================
 * ОБЩИЕ CRT-ШАБЛОНЫ МАЛЫХ ПРОСТЫХ 7..67 И БЫСТРЫЙ 2-ШАГОВЫЙ ОСТАТОК MOD128
 * ============================================================================ */
#define SUPER_CRT_M0 17017U   /* 7*11*13*17 */
#define SUPER_CRT_M1 12673U   /* 19*23*29   */
#define SUPER_CRT_M2 47027U   /* 31*37*41   */
#define SUPER_CRT_M3 107113U  /* 43*47*53   */
#define SUPER_CRT_M4 241133U  /* 59*61*67   */

static uint8_t *build_super_crt_tpl(uint32_t mod_len, const uint32_t *ps, int n_p) {
    uint8_t *tpl = (uint8_t *)malloc((size_t)mod_len);
    if (!tpl) return NULL;
    memset(tpl, 0xFF, (size_t)mod_len);
    for (int pi = 0; pi < n_p; pi++) {
        uint64_t q    = (uint64_t)ps[pi];
        uint64_t c30  = (uint64_t)C30_LUT[q % 30ULL];
        uint64_t ninv = ((c30 * q - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
        uint64_t d2   = ninv << 1; if (d2 >= q) d2 -= q;
        uint64_t d4   = d2 << 1;   if (d4 >= q) d4 -= q;
        uint64_t d6   = d4 + d2;   if (d6 >= q) d6 -= q;
        uint64_t j0 = ninv;
        uint64_t j1 = j0 + d6; if (j1 >= q) j1 -= q;
        uint64_t j2 = j1 + d4; if (j2 >= q) j2 -= q;
        uint64_t j3 = j2 + d2; if (j3 >= q) j3 -= q;
        uint64_t j4 = j3 + d4; if (j4 >= q) j4 -= q;
        uint64_t j5 = j4 + d2; if (j5 >= q) j5 -= q;
        uint64_t j6 = j5 + d4; if (j6 >= q) j6 -= q;
        uint64_t j7 = j6 + d6; if (j7 >= q) j7 -= q;
        for (uint64_t j = j0; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x01U;
        for (uint64_t j = j1; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x02U;
        for (uint64_t j = j2; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x04U;
        for (uint64_t j = j3; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x08U;
        for (uint64_t j = j4; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x10U;
        for (uint64_t j = j5; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x20U;
        for (uint64_t j = j6; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x40U;
        for (uint64_t j = j7; j < (uint64_t)mod_len; j += q) tpl[j] &= (uint8_t)~0x80U;
    }
    return tpl;
}

/* Быстрый точный 2-шаговый остаток (hi:lo) % p через double (в 1.46x быстрее 128-битного divq) */
static inline uint64_t mod128_u64_fast(uint64_t hi, uint64_t lo, double b_dbl, uint64_t p) {
    if (__builtin_expect(hi == 0ULL, 0)) {
        return lo % p;
    }
    if (__builtin_expect(b_dbl < 1e29 && b_dbl < (double)p * 1.8e19, 1)) {
        double inv_p = 1.0 / (double)p;
        uint64_t q1  = (uint64_t)(b_dbl * inv_p);
        int64_t  r1  = (int64_t)(lo - q1 * p);
        int64_t  q2  = (int64_t)((double)r1 * inv_p);
        int64_t  r2  = r1 - q2 * (int64_t)p;
        if (r2 < 0) r2 += (int64_t)p;
        else if ((uint64_t)r2 >= p) r2 -= (int64_t)p;
        if (r2 < 0) r2 += (int64_t)p;
        else if ((uint64_t)r2 >= p) r2 -= (int64_t)p;
        return (uint64_t)r2;
    }
    return mod128_u64_hw(hi, lo, p);
}

/* L1d-резидентный CRT-предфильтр 7..29 (29.7 КиБ, целиком в 32 КиБ L1d каждого ядра):
 * отсекает 40.8% случайных промахов DRAM в L3-CPU без вытеснения L2-кэша */
typedef struct {
    int      enabled;
    uint8_t *t0;
    uint8_t *t1;
    uint32_t m0;
    uint32_t m1;
} BlockCrtFilterL1;

static void block_crt_l1_alloc(BlockCrtFilterL1 *crt) {
    memset(crt, 0, sizeof(*crt));
    static const uint32_t P0[4] = { 7U, 11U, 13U, 17U };
    static const uint32_t P1[3] = { 19U, 23U, 29U };
    crt->t0 = build_super_crt_tpl(SUPER_CRT_M0, P0, 4);
    crt->t1 = build_super_crt_tpl(SUPER_CRT_M1, P1, 3);
    if (!crt->t0 || !crt->t1) {
        free(crt->t0); free(crt->t1);
        memset(crt, 0, sizeof(*crt));
    }
}

static void block_crt_l1_free(BlockCrtFilterL1 *crt) {
    if (!crt) return;
    free(crt->t0); free(crt->t1);
    memset(crt, 0, sizeof(*crt));
}

static void block_crt_l1_set_block(BlockCrtFilterL1 *crt, uint64_t b_hi, uint64_t b_lo, uint64_t sm_max_p) {
    if (!crt || !crt->t0 || !crt->t1 || sm_max_p < 29ULL || (b_hi == 0ULL && b_lo < 40ULL)) {
        if (crt) crt->enabled = 0;
        return;
    }
    crt->m0      = (uint32_t)mod128_u64_hw(b_hi, b_lo, (uint64_t)SUPER_CRT_M0);
    crt->m1      = (uint32_t)mod128_u64_hw(b_hi, b_lo, (uint64_t)SUPER_CRT_M1);
    crt->enabled = 1;
}

static inline int block_crt_l1_survives(const BlockCrtFilterL1 *crt, uint64_t j, uint8_t mask) {
    if ((crt->t0[(crt->m0 + j) % (uint64_t)SUPER_CRT_M0] & mask) == 0U) return 0;
    if ((crt->t1[(crt->m1 + j) % (uint64_t)SUPER_CRT_M1] & mask) == 0U) return 0;
    return 1;
}

static inline void hit_ring_push_crt(
    HitPrefetchRing *r,
    uint8_t *win_bits,
    const BlockCrtFilterL1 *crt,
    uint64_t byte_idx,
    uint8_t bit_mask
) {
    if (crt && crt->enabled && !block_crt_l1_survives(crt, byte_idx, bit_mask)) return;
    hit_ring_push(r, win_bits, byte_idx, bit_mask);
}



static inline void clear_bit_atomic(uint8_t *win_bits, uint64_t idx) {
    uint8_t bit = (uint8_t)(1U << (idx & 7ULL));
    uint8_t *byte_ptr = &win_bits[idx >> 3];
    if (__builtin_expect((*byte_ptr & bit) != 0, 0)) {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_fetch_and(byte_ptr, (uint8_t)~bit, __ATOMIC_RELAXED);
#else
        *byte_ptr &= (uint8_t)~bit;
#endif
    }
}

static inline int get_bit(const uint8_t *win_bits, uint64_t idx) {
    return (win_bits[idx >> 3] >> (idx & 7ULL)) & 1U;
}

static inline uint64_t popcount64_swar(uint64_t x) {
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56;
}

#if WAVE_X86_RUNTIME_DISPATCH
__attribute__((target("popcnt")))
static uint64_t popcnt_words_hw_popcnt(const uint64_t *win64, uint64_t n_words, int n_threads) {
    uint64_t acc = 0ULL;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:acc) schedule(static) num_threads(n_threads) if(n_threads > 1 && n_words > 100000)
#else
    (void)n_threads;
#endif
    for (int64_t w = 0; w < (int64_t)n_words; w++) {
        uint64_t v = win64[(uint64_t)w];
        if (v) acc += (uint64_t)__builtin_popcountll(v);
    }
    return acc;
}
#endif

static uint64_t popcnt_words_portable(const uint64_t *win64, uint64_t n_words, int n_threads) {
#if WAVE_X86_RUNTIME_DISPATCH
    if (cpu_has_popcnt()) {
        return popcnt_words_hw_popcnt(win64, n_words, n_threads);
    }
#endif
    uint64_t acc = 0ULL;
#ifdef _OPENMP
    #pragma omp parallel for reduction(+:acc) schedule(static) num_threads(n_threads) if(n_threads > 1 && n_words > 100000)
#else
    (void)n_threads;
#endif
    for (int64_t w = 0; w < (int64_t)n_words; w++) {
        uint64_t v = win64[(uint64_t)w];
        if (v) acc += popcount64_swar(v);
    }
    return acc;
}

static uint64_t *build_root_primes(uint64_t max_p, uint64_t *out_n_rp) {
    uint64_t root_p = (uint64_t)sqrt((double)max_p);
    while ((root_p + 1ULL) * (root_p + 1ULL) <= max_p) root_p++;
    while (root_p * root_p > max_p) root_p--;

    uint8_t *small_sieve = (uint8_t *)malloc((size_t)(root_p + 1ULL));
    if (!small_sieve) return NULL;
    memset(small_sieve, 1, (size_t)(root_p + 1ULL));
    small_sieve[0] = 0;
    if (root_p >= 1) small_sieve[1] = 0;

    uint64_t r_root = (uint64_t)sqrt((double)root_p);
    for (uint64_t i = 2; i <= r_root; i++) {
        if (small_sieve[i]) {
            for (uint64_t j = i * i; j <= root_p; j += i) {
                small_sieve[j] = 0;
            }
        }
    }

    uint64_t n_rp = 0;
    for (uint64_t i = 3; i <= root_p; i += 2) {
        if (small_sieve[i]) n_rp++;
    }
    uint64_t *rp_arr = (uint64_t *)malloc((size_t)(n_rp > 0 ? n_rp : 1) * sizeof(uint64_t));
    if (!rp_arr) {
        free(small_sieve);
        return NULL;
    }
    uint64_t idx = 0;
    for (uint64_t i = 3; i <= root_p; i += 2) {
        if (small_sieve[i]) rp_arr[idx++] = i;
    }
    free(small_sieve);
    *out_n_rp = n_rp;
    return rp_arr;
}

/* ============================================================================
 * L2-КЭШ ТАЙЛИНГ (384 КиБ) ДЛЯ МАЛЫХ ВОЛН MOD-30 (7 <= p <= 393 216)
 * ============================================================================ */
#define L2_TILE_BYTES 393216ULL

typedef struct {
    uint32_t *p;
    uint32_t *neg_inv30;
    uint32_t *d2;
    uint32_t *d4;
    uint32_t *d6;
    uint8_t  *crt_t0;
    uint8_t  *crt_t1;
    uint8_t  *crt_t2;
    uint64_t  idx_43;
    uint64_t  idx_4x;
    uint64_t  idx_2x;
    uint64_t  count;
    uint64_t  max_p;
} SmallWavePoolMod30;

static void free_small_wave_pool_mod30(SmallWavePoolMod30 *pool) {
    if (!pool) return;
    free(pool->p);
    free(pool->neg_inv30);
    free(pool->d2);
    free(pool->d4);
    free(pool->d6);
    free(pool->crt_t0);
    free(pool->crt_t1);
    free(pool->crt_t2);
    memset(pool, 0, sizeof(SmallWavePoolMod30));
}

static void fill_l1_tile_crt3(
    uint8_t *dst, uint32_t len,
    const uint8_t *t0, uint32_t o0,
    const uint8_t *t1, uint32_t o1,
    const uint8_t *t2, uint32_t o2
) {
    uint32_t pos = 0U;
    while (pos < len) {
        uint32_t c  = len - pos;
        uint32_t r0 = SUPER_CRT_M0 - o0; if (r0 < c) c = r0;
        uint32_t r1 = SUPER_CRT_M1 - o1; if (r1 < c) c = r1;
        uint32_t r2 = SUPER_CRT_M2 - o2; if (r2 < c) c = r2;
        const uint8_t *p0 = t0 + o0;
        const uint8_t *p1 = t1 + o1;
        const uint8_t *p2 = t2 + o2;
        uint8_t *d = dst + pos;
        uint32_t i = 0U;
        for (; i + 8U <= c; i += 8U) {
            uint64_t v0, v1, v2;
            memcpy(&v0, p0 + i, 8);
            memcpy(&v1, p1 + i, 8);
            memcpy(&v2, p2 + i, 8);
            uint64_t v = v0 & v1 & v2;
            memcpy(d + i, &v, 8);
        }
        for (; i < c; i++) d[i] = p0[i] & p1[i] & p2[i];
        pos += c;
        o0 += c; if (o0 == SUPER_CRT_M0) o0 = 0U;
        o1 += c; if (o1 == SUPER_CRT_M1) o1 = 0U;
        o2 += c; if (o2 == SUPER_CRT_M2) o2 = 0U;
    }
}

static void build_small_wave_pool_mod30(uint64_t max_small_p, SmallWavePoolMod30 *pool) {
    memset(pool, 0, sizeof(SmallWavePoolMod30));
    if (max_small_p < 7ULL) return;

    uint8_t *ps = (uint8_t *)malloc((size_t)(max_small_p + 1ULL));
    if (!ps) return;

    memset(ps, 1, (size_t)(max_small_p + 1ULL));
    ps[0] = 0;
    ps[1] = 0;
    uint64_t r_lim = (uint64_t)sqrt((double)max_small_p);
    for (uint64_t i = 2; i <= r_lim; i++) {
        if (ps[i]) {
            for (uint64_t j = i * i; j <= max_small_p; j += i) {
                ps[j] = 0;
            }
        }
    }

    uint64_t n_small = 0;
    for (uint64_t p = 7; p <= max_small_p; p += 2) {
        if (ps[p]) n_small++;
    }
    if (n_small == 0ULL) {
        free(ps);
        return;
    }

    uint32_t *arr_p   = (uint32_t *)malloc((size_t)n_small * sizeof(uint32_t));
    uint32_t *arr_inv = (uint32_t *)malloc((size_t)n_small * sizeof(uint32_t));
    uint32_t *arr_d2  = (uint32_t *)malloc((size_t)n_small * sizeof(uint32_t));
    uint32_t *arr_d4  = (uint32_t *)malloc((size_t)n_small * sizeof(uint32_t));
    uint32_t *arr_d6  = (uint32_t *)malloc((size_t)n_small * sizeof(uint32_t));
    if (!arr_p || !arr_inv || !arr_d2 || !arr_d4 || !arr_d6) {
        free(ps); free(arr_p); free(arr_inv); free(arr_d2); free(arr_d4); free(arr_d6);
        return;
    }

    uint64_t idx = 0;
    for (uint64_t p = 7; p <= max_small_p; p += 2) {
        if (ps[p]) {
            uint32_t p32   = (uint32_t)p;
            uint32_t c30   = (uint32_t)C30_LUT[p % 30ULL];
            uint32_t ninv  = (uint32_t)(((uint64_t)c30 * p - 1ULL) / 30ULL);
            uint32_t d2    = ninv << 1;
            if (d2 >= p32) d2 -= p32;
            uint32_t d4    = d2 << 1;
            if (d4 >= p32) d4 -= p32;
            uint32_t d6    = d4 + d2;
            if (d6 >= p32) d6 -= p32;

            arr_p[idx]   = p32;
            arr_inv[idx] = ninv;
            arr_d2[idx]  = d2;
            arr_d4[idx]  = d4;
            arr_d6[idx]  = d6;
            idx++;
        }
    }
    free(ps);

    pool->p         = arr_p;
    pool->neg_inv30 = arr_inv;
    pool->d2        = arr_d2;
    pool->d4        = arr_d4;
    pool->d6        = arr_d6;
    pool->count     = n_small;
    pool->max_p     = max_small_p;

    uint64_t i43 = 0ULL; while (i43 < n_small && arr_p[i43] <= 41U) i43++;
    uint64_t i4x = i43;  while (i4x < n_small && arr_p[i4x] <= 16384U) i4x++;
    uint64_t i2x = i4x;  while (i2x < n_small && arr_p[i2x] <= 196608U) i2x++;
    pool->idx_43 = i43;
    pool->idx_4x = i4x;
    pool->idx_2x = i2x;

    if (max_small_p >= 41ULL) {
        static const uint32_t P0[4] = { 7U, 11U, 13U, 17U };
        static const uint32_t P1[3] = { 19U, 23U, 29U };
        static const uint32_t P2[3] = { 31U, 37U, 41U };
        pool->crt_t0 = build_super_crt_tpl(SUPER_CRT_M0, P0, 4);
        pool->crt_t1 = build_super_crt_tpl(SUPER_CRT_M1, P1, 3);
        pool->crt_t2 = build_super_crt_tpl(SUPER_CRT_M2, P2, 3);
        if (!pool->crt_t0 || !pool->crt_t1 || !pool->crt_t2) {
            free(pool->crt_t0); free(pool->crt_t1); free(pool->crt_t2);
            pool->crt_t0 = pool->crt_t1 = pool->crt_t2 = NULL;
        }
    }
}

static void sieve_small_waves_l2_tiled_mod30(
    uint8_t *win_bits,
    u128 cur_b,
    uint64_t bl,
    const SmallWavePoolMod30 *pool,
    int n_threads
) {
    if (!pool || pool->count == 0ULL) {
        memset(win_bits, 0xFF, (size_t)bl);
        return;
    }

    const uint32_t *sm_p   = pool->p;
    const uint32_t *sm_inv = pool->neg_inv30;
    const uint32_t *sm_d2  = pool->d2;
    const uint32_t *sm_d4  = pool->d4;
    const uint32_t *sm_d6  = pool->d6;
    const uint64_t  n_small = pool->count;

    uint64_t num_tiles = (bl + L2_TILE_BYTES - 1ULL) / L2_TILE_BYTES;

    /* Быстрый путь L1 для X >= 1.56*10^11: CRT-шаблоны 7..41 + перенос фаз без divq + разворот 4x/2x/1-2 */
    if (pool->crt_t0 && pool->crt_t1 && pool->crt_t2 &&
        (u128_hi(cur_b) != 0ULL || u128_lo(cur_b) >= 5200000000ULL)) {
        const uint8_t *t0  = pool->crt_t0;
        const uint8_t *t1  = pool->crt_t1;
        const uint8_t *t2  = pool->crt_t2;
        const uint64_t i43 = pool->idx_43;
        const uint64_t i4x = pool->idx_4x;
        const uint64_t i2x = pool->idx_2x;

        int eff_t = (n_threads > 1 && num_tiles > 2ULL) ? n_threads : 1;
        if ((uint64_t)eff_t > num_tiles) eff_t = (int)num_tiles;
        uint64_t tiles_per_t = (num_tiles + (uint64_t)eff_t - 1ULL) / (uint64_t)eff_t;

#ifdef _OPENMP
        #pragma omp parallel num_threads(eff_t) if(eff_t > 1)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            uint64_t t_begin = (uint64_t)tid * tiles_per_t;
            uint64_t t_end   = t_begin + tiles_per_t;
            if (t_end > num_tiles) t_end = num_tiles;

            if (t_begin < t_end) {
                uint8_t  *local_tile = (uint8_t *)malloc((size_t)L2_TILE_BYTES);
                uint32_t *sm_offs    = (uint32_t *)malloc((size_t)(n_small > 0ULL ? n_small * 8ULL : 8ULL) * sizeof(uint32_t));

                if (local_tile && sm_offs) {
                    u128 strip_b = u128_add(cur_b, u128_from_u64(t_begin * L2_TILE_BYTES));
                    uint64_t sb_hi = u128_hi(strip_b);
                    uint64_t sb_lo = u128_lo(strip_b);

                    for (uint64_t i = i43; i < n_small; i++) {
                        uint32_t p    = sm_p[i];
                        uint32_t ninv = sm_inv[i];
                        uint32_t d2   = sm_d2[i];
                        uint32_t d4   = sm_d4[i];
                        uint32_t d6   = sm_d6[i];
                        uint32_t rb   = (uint32_t)mod128_u64_hw(sb_hi, sb_lo, (uint64_t)p);
                        uint32_t u0   = (rb == 0U) ? 0U : (p - rb);
                        uint32_t j0 = u0 + ninv; if (j0 >= p) j0 -= p;
                        uint32_t j1 = j0 + d6;   if (j1 >= p) j1 -= p;
                        uint32_t j2 = j1 + d4;   if (j2 >= p) j2 -= p;
                        uint32_t j3 = j2 + d2;   if (j3 >= p) j3 -= p;
                        uint32_t j4 = j3 + d4;   if (j4 >= p) j4 -= p;
                        uint32_t j5 = j4 + d2;   if (j5 >= p) j5 -= p;
                        uint32_t j6 = j5 + d4;   if (j6 >= p) j6 -= p;
                        uint32_t j7 = j6 + d6;   if (j7 >= p) j7 -= p;
                        uint32_t *st = &sm_offs[i << 3];
                        st[0] = j0; st[1] = j1; st[2] = j2; st[3] = j3;
                        st[4] = j4; st[5] = j5; st[6] = j6; st[7] = j7;
                    }

                    uint32_t o0 = (uint32_t)mod128_u64_hw(sb_hi, sb_lo, (uint64_t)SUPER_CRT_M0);
                    uint32_t o1 = (uint32_t)mod128_u64_hw(sb_hi, sb_lo, (uint64_t)SUPER_CRT_M1);
                    uint32_t o2 = (uint32_t)mod128_u64_hw(sb_hi, sb_lo, (uint64_t)SUPER_CRT_M2);

                    for (uint64_t t_idx = t_begin; t_idx < t_end; t_idx++) {
                        if (__builtin_expect((t_idx & 7ULL) == 0ULL && is_cancel_req(), 0)) break;
                        uint64_t tile_start = t_idx * L2_TILE_BYTES;
                        uint64_t tile_len   = bl - tile_start;
                        if (tile_len > L2_TILE_BYTES) tile_len = L2_TILE_BYTES;
                        uint32_t tlen32 = (uint32_t)tile_len;

                        fill_l1_tile_crt3(local_tile, tlen32, t0, o0, t1, o1, t2, o2);
                        o0 = (o0 + tlen32) % SUPER_CRT_M0;
                        o1 = (o1 + tlen32) % SUPER_CRT_M1;
                        o2 = (o2 + tlen32) % SUPER_CRT_M2;

                        if (__builtin_expect(tlen32 == (uint32_t)L2_TILE_BYTES, 1)) {
                            const uint32_t S = (uint32_t)L2_TILE_BYTES;
                            for (uint64_t i = i43; i < i4x; i++) {
                                uint32_t p    = sm_p[i];
                                uint32_t p2   = p + p;
                                uint32_t p3   = p2 + p;
                                uint32_t p4   = p2 + p2;
                                uint32_t lim4 = S - p3;
                                uint32_t *st  = &sm_offs[i << 3];
#define L1_U4(R, MASK) do {     uint32_t j = st[R];     while (j < lim4) {         local_tile[j]      &= (uint8_t)(MASK);         local_tile[j + p]  &= (uint8_t)(MASK);         local_tile[j + p2] &= (uint8_t)(MASK);         local_tile[j + p3] &= (uint8_t)(MASK);         j += p4;     }     while (j < S) { local_tile[j] &= (uint8_t)(MASK); j += p; }     st[R] = j - S; } while (0)
                                L1_U4(0, ~0x01U); L1_U4(1, ~0x02U); L1_U4(2, ~0x04U); L1_U4(3, ~0x08U);
                                L1_U4(4, ~0x10U); L1_U4(5, ~0x20U); L1_U4(6, ~0x40U); L1_U4(7, ~0x80U);
#undef L1_U4
                            }
                            for (uint64_t i = i4x; i < i2x; i++) {
                                uint32_t p    = sm_p[i];
                                uint32_t p2   = p + p;
                                uint32_t lim2 = S - p;
                                uint32_t *st  = &sm_offs[i << 3];
#define L1_U2(R, MASK) do {     uint32_t j = st[R];     while (j < lim2) {         local_tile[j]     &= (uint8_t)(MASK);         local_tile[j + p] &= (uint8_t)(MASK);         j += p2;     }     if (j < S) { local_tile[j] &= (uint8_t)(MASK); j += p; }     st[R] = j - S; } while (0)
                                L1_U2(0, ~0x01U); L1_U2(1, ~0x02U); L1_U2(2, ~0x04U); L1_U2(3, ~0x08U);
                                L1_U2(4, ~0x10U); L1_U2(5, ~0x20U); L1_U2(6, ~0x40U); L1_U2(7, ~0x80U);
#undef L1_U2
                            }
                            for (uint64_t i = i2x; i < n_small; i++) {
                                uint32_t p   = sm_p[i];
                                uint32_t *st = &sm_offs[i << 3];
#define L1_U12(R, MASK) do {     uint32_t j = st[R];     local_tile[j] &= (uint8_t)(MASK);     j += p;     if (j < S) { local_tile[j] &= (uint8_t)(MASK); j += p; }     st[R] = j - S; } while (0)
                                L1_U12(0, ~0x01U); L1_U12(1, ~0x02U); L1_U12(2, ~0x04U); L1_U12(3, ~0x08U);
                                L1_U12(4, ~0x10U); L1_U12(5, ~0x20U); L1_U12(6, ~0x40U); L1_U12(7, ~0x80U);
#undef L1_U12
                            }
                        } else {
                            for (uint64_t i = i43; i < n_small; i++) {
                                uint32_t p   = sm_p[i];
                                uint32_t *st = &sm_offs[i << 3];
                                uint32_t j;
                                j = st[0]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x01U; j += p; } st[0] = j - tlen32;
                                j = st[1]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x02U; j += p; } st[1] = j - tlen32;
                                j = st[2]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x04U; j += p; } st[2] = j - tlen32;
                                j = st[3]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x08U; j += p; } st[3] = j - tlen32;
                                j = st[4]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x10U; j += p; } st[4] = j - tlen32;
                                j = st[5]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x20U; j += p; } st[5] = j - tlen32;
                                j = st[6]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x40U; j += p; } st[6] = j - tlen32;
                                j = st[7]; while (j < tlen32) { local_tile[j] &= (uint8_t)~0x80U; j += p; } st[7] = j - tlen32;
                            }
                        }

                        memcpy(win_bits + tile_start, local_tile, (size_t)tile_len);
                    }
                }
                free(local_tile);
                free(sm_offs);
            }
        }
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && num_tiles > 2)
#endif
    {
        uint8_t *local_tile = (uint8_t *)malloc((size_t)L2_TILE_BYTES);

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t t_idx = 0; t_idx < (int64_t)num_tiles; t_idx++) {
            if (__builtin_expect(is_cancel_req(), 0)) continue;
            uint64_t tile_start = (uint64_t)t_idx * L2_TILE_BYTES;
            uint64_t tile_len   = bl - tile_start;
            if (tile_len > L2_TILE_BYTES) tile_len = L2_TILE_BYTES;

            if (local_tile) {
                memset(local_tile, 0xFF, (size_t)tile_len);
                u128 tile_b = u128_add(cur_b, u128_from_u64(tile_start));
                uint64_t tb_hi = u128_hi(tile_b);
                uint64_t tb_lo = u128_lo(tile_b);
                uint32_t tlen32 = (uint32_t)tile_len;

                if (__builtin_expect(tb_hi != 0ULL || tb_lo >= 5200000000ULL, 1)) {
                    /* Быстрый путь для X >= 1.56*10^11: все p <= 393 216 имеют p^2 < 30*tile_b */
                    for (uint64_t i = 0; i < n_small; i++) {
                        uint32_t p    = sm_p[i];
                        uint32_t ninv = sm_inv[i];
                        uint32_t d2   = sm_d2[i];
                        uint32_t d4   = sm_d4[i];
                        uint32_t d6   = sm_d6[i];

                        uint32_t rb = (uint32_t)mod128_u64_hw(tb_hi, tb_lo, (uint64_t)p);
                        uint32_t u0 = (rb == 0U) ? 0U : (p - rb);

                        uint32_t j0 = u0 + ninv; if (j0 >= p) j0 -= p;
                        uint32_t j1 = j0 + d6;   if (j1 >= p) j1 -= p;
                        uint32_t j2 = j1 + d4;   if (j2 >= p) j2 -= p;
                        uint32_t j3 = j2 + d2;   if (j3 >= p) j3 -= p;
                        uint32_t j4 = j3 + d4;   if (j4 >= p) j4 -= p;
                        uint32_t j5 = j4 + d2;   if (j5 >= p) j5 -= p;
                        uint32_t j6 = j5 + d4;   if (j6 >= p) j6 -= p;
                        uint32_t j7 = j6 + d6;   if (j7 >= p) j7 -= p;

                        for (uint32_t j = j0; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x01U;
                        for (uint32_t j = j1; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x02U;
                        for (uint32_t j = j2; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x04U;
                        for (uint32_t j = j3; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x08U;
                        for (uint32_t j = j4; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x10U;
                        for (uint32_t j = j5; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x20U;
                        for (uint32_t j = j6; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x40U;
                        for (uint32_t j = j7; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x80U;
                    }
                } else {
                    /* Точный путь для малых тайлов (X < 1.56*10^11): не вычёркиваем числа < p^2 */
                    uint64_t tile_end_b = tb_lo + (uint64_t)tlen32;
                    for (uint64_t i = 0; i < n_small; i++) {
                        uint64_t p64  = (uint64_t)sm_p[i];
                        uint64_t p2   = p64 * p64;
                        uint64_t b_p2 = p2 / 30ULL;
                        if (b_p2 >= tile_end_b) break;

                        uint32_t p    = sm_p[i];
                        uint32_t ninv = sm_inv[i];
                        uint32_t d2   = sm_d2[i];
                        uint32_t d4   = sm_d4[i];
                        uint32_t d6   = sm_d6[i];

                        uint32_t rb = (uint32_t)(tb_lo % p64);
                        uint32_t u0 = (rb == 0U) ? 0U : (p - rb);

                        uint32_t js[8];
                        js[0] = u0 + ninv; if (js[0] >= p) js[0] -= p;
                        js[1] = js[0] + d6; if (js[1] >= p) js[1] -= p;
                        js[2] = js[1] + d4; if (js[2] >= p) js[2] -= p;
                        js[3] = js[2] + d2; if (js[3] >= p) js[3] -= p;
                        js[4] = js[3] + d4; if (js[4] >= p) js[4] -= p;
                        js[5] = js[4] + d2; if (js[5] >= p) js[5] -= p;
                        js[6] = js[5] + d4; if (js[6] >= p) js[6] -= p;
                        js[7] = js[6] + d6; if (js[7] >= p) js[7] -= p;

                        if (b_p2 >= tb_lo) {
                            uint64_t rem_p2 = p2 - b_p2 * 30ULL;
                            uint64_t j_base = b_p2 - tb_lo;
                            for (int r = 0; r < 8; r++) {
                                uint64_t need = j_base + ((R30[r] < rem_p2) ? 1ULL : 0ULL);
                                uint64_t j = (uint64_t)js[r];
                                if (j < need) {
                                    j += ((need - j + p64 - 1ULL) / p64) * p64;
                                }
                                uint8_t imask = INV_MASK_MOD30[r];
                                for (; j < (uint64_t)tlen32; j += p64) local_tile[j] &= imask;
                            }
                        } else {
                            for (uint32_t j = js[0]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x01U;
                            for (uint32_t j = js[1]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x02U;
                            for (uint32_t j = js[2]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x04U;
                            for (uint32_t j = js[3]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x08U;
                            for (uint32_t j = js[4]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x10U;
                            for (uint32_t j = js[5]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x20U;
                            for (uint32_t j = js[6]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x40U;
                            for (uint32_t j = js[7]; j < tlen32; j += p) local_tile[j] &= (uint8_t)~0x80U;
                        }
                    }
                }

                memcpy(win_bits + tile_start, local_tile, (size_t)tile_len);
            }
        }

        free(local_tile);
    }
}

/* ============================================================================
 * КОРЗИННОЕ L2-РЕШЕТО ДЛЯ СРЕДНИХ ВОЛН (393 216 < p <= 10^9):
 *   - Ступень 2а (393 216 < p <= 10^8): скользящее 512-корзинное кольцо (256 КиБ тайлы)
 *   - Ступень 2б (10^8 < p <= 10^9): плоский 2-Stage Macro-Scatter (32 МиБ -> 128 x 256 КиБ),
 *     1 деление divq на волну, 4 байта/удар, 0 атомиков, пропуск waves_shard_1e18.bin
 * ============================================================================ */
#define MED_TILE_SHIFT       18U
#define MED_TILE_BYTES       (1ULL << MED_TILE_SHIFT)      /* 262 144 байта (256 КиБ) */
#define MED_TILE_MASK        ((uint32_t)(MED_TILE_BYTES - 1ULL))
#define MED_RING_SIZE        512U
#define MED_RING_MASK        (MED_RING_SIZE - 1U)
#define MED_RING_MAX_P       100000000ULL                  /* Порог ступени 2а (512 корзин в L2 DTLB) */
#define MED_MAX_P            350000000ULL                 /* Порог ступени 2б (10^9, весь том 1e18) */
#define MED_BATCH_PRIMES     1200000ULL
#define BUCKET_BLOCK_CAP     510U

#define MED_HI_MACRO_SHIFT   25U                           /* 32 МиБ (2^25 байт) на макро-полосу */
#define MED_HI_MACRO_BYTES   (1ULL << MED_HI_MACRO_SHIFT)
#define MED_HI_MACRO_MASK    ((uint32_t)(MED_HI_MACRO_BYTES - 1ULL))
#define MED_HI_TILES_PER_MAC (1U << (MED_HI_MACRO_SHIFT - MED_TILE_SHIFT)) /* 128 тайлов x 256 КиБ */
#define MED_HI_MAX_STREAMS   24U                           /* Потолок 768 МиБ на проход потока */
#define MED_HI_BUF_CAP       262144U                       /* 1 МиБ буфер на макро-полосу (~20 МиБ/поток) */

typedef struct {
    uint32_t *primes;
    uint8_t  *crt_t0;
    uint8_t  *crt_t1;
    uint64_t  count;
    uint64_t  min_p_excl;
    uint64_t  max_p;
} MediumWavePoolMod30;

typedef struct {
    uint32_t p;       /* само простое p (поддерживает p до 4 294 967 295) */
    uint32_t off_ray; /* (off << 3) | ray_bit: off [0..262143] (18 бит) + ray [0..7] (3 бита) */
} BucketHit;

typedef struct BucketBlock {
    struct BucketBlock *next;
    uint32_t count;
    uint32_t pad;
    BucketHit hits[BUCKET_BLOCK_CAP];
} BucketBlock;

typedef struct BucketSlab {
    struct BucketSlab *next;
    BucketBlock blocks[1024]; /* 4 МиБ непрерывной памяти на плиту */
} BucketSlab;

typedef struct {
    BucketSlab  *slabs;
    BucketBlock *free_list;
} BucketPool;

static inline BucketBlock *bucket_pool_alloc(BucketPool *pool) {
    if (__builtin_expect(pool->free_list != NULL, 1)) {
        BucketBlock *blk = pool->free_list;
        pool->free_list = blk->next;
        blk->next  = NULL;
        blk->count = 0U;
        return blk;
    }
    BucketSlab *slab = (BucketSlab *)malloc(sizeof(BucketSlab));
    if (!slab) return NULL;
    slab->next = pool->slabs;
    pool->slabs = slab;
    for (int i = 1; i < 1023; i++) {
        slab->blocks[i].next = &slab->blocks[i + 1];
    }
    slab->blocks[1023].next = pool->free_list;
    pool->free_list = &slab->blocks[1];
    BucketBlock *blk = &slab->blocks[0];
    blk->next  = NULL;
    blk->count = 0U;
    return blk;
}

static void bucket_pool_destroy(BucketPool *pool) {
    BucketSlab *s = pool->slabs;
    while (s != NULL) {
        BucketSlab *nxt = s->next;
        free(s);
        s = nxt;
    }
    pool->slabs = NULL;
    pool->free_list = NULL;
}

static inline void bucket_ring_push(
    BucketBlock **ring,
    BucketPool *pool,
    uint32_t slot,
    uint32_t p,
    uint32_t off_ray
) {
    BucketBlock *blk = ring[slot];
    if (__builtin_expect(blk == NULL || blk->count == BUCKET_BLOCK_CAP, 0)) {
        BucketBlock *nb = bucket_pool_alloc(pool);
        if (__builtin_expect(nb == NULL, 0)) return;
        nb->next = blk;
        ring[slot] = nb;
        blk = nb;
    }
    uint32_t c = blk->count++;
    blk->hits[c].p       = p;
    blk->hits[c].off_ray = off_ray;
}

static void free_medium_wave_pool_mod30(MediumWavePoolMod30 *pool) {
    if (!pool) return;
    free(pool->primes);
    free(pool->crt_t0);
    free(pool->crt_t1);
    memset(pool, 0, sizeof(MediumWavePoolMod30));
}

/* Многопоточная сборка пула средних волн (393 216 < p <= 5*10^8) за ~0.1 с */
static void build_medium_wave_pool_mod30(
    uint64_t min_p_excl,
    uint64_t max_med_p,
    int n_threads,
    MediumWavePoolMod30 *pool
) {
    memset(pool, 0, sizeof(MediumWavePoolMod30));
    if (max_med_p <= min_p_excl || max_med_p > MED_MAX_P) return;

    uint64_t low = (min_p_excl + 1ULL) | 1ULL;
    uint64_t high_lim = max_med_p;
    if ((high_lim & 1ULL) == 0ULL) high_lim--;
    if (low > high_lim) return;

    uint64_t n_rp = 0;
    uint64_t *rp_arr = build_root_primes(high_lim, &n_rp);
    if (!rp_arr) return;

    uint64_t total_odd = ((high_lim - low) >> 1) + 1ULL;
    int eff_t = (n_threads > 1 && total_odd > 200000ULL) ? n_threads : 1;
    uint64_t odd_per_t = (total_odd + (uint64_t)eff_t - 1ULL) / (uint64_t)eff_t;

    uint32_t **t_bufs = (uint32_t **)calloc((size_t)eff_t, sizeof(uint32_t *));
    uint64_t  *t_cnts = (uint64_t  *)calloc((size_t)eff_t, sizeof(uint64_t));
    int alloc_err = 0;

    if (!t_bufs || !t_cnts) {
        free(rp_arr); free(t_bufs); free(t_cnts);
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_t) if(eff_t > 1)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        uint64_t idx_start = (uint64_t)tid * odd_per_t;
        uint64_t idx_end   = idx_start + odd_per_t;
        if (idx_end > total_odd) idx_end = total_odd;

        if (idx_start < idx_end) {
            uint64_t t_low  = low + (idx_start << 1);
            uint64_t t_high = low + ((idx_end - 1ULL) << 1);

            const uint64_t SEG_ODD = 262144ULL;
            uint8_t *seg = (uint8_t *)malloc((size_t)SEG_ODD);
            double denom = log((double)t_high) - 1.6;
            if (denom < 1.0) denom = 1.0;
            uint64_t cap = (uint64_t)((double)(t_high - t_low + 2ULL) / denom) + 16384ULL;
            uint32_t *out = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));

            if (!seg || !out) {
                free(seg); free(out);
#ifdef _OPENMP
                #pragma omp atomic write
#endif
                alloc_err = 1;
            } else {
                uint64_t cnt = 0ULL;
                uint64_t cur = t_low;
                while (cur <= t_high) {
                    uint64_t high = cur + (SEG_ODD << 1) - 2ULL;
                    if (high > t_high) high = t_high;
                    uint64_t slen = ((high - cur) >> 1) + 1ULL;

                    memset(seg, 1, (size_t)slen);
                    for (uint64_t r_i = 0; r_i < n_rp; r_i++) {
                        uint64_t rp  = rp_arr[r_i];
                        uint64_t rp2 = rp * rp;
                        if (rp2 > high) break;
                        uint64_t st_p = (rp2 > cur) ? rp2 : cur;
                        uint64_t rem  = st_p % rp;
                        if (rem != 0ULL) st_p += (rp - rem);
                        if ((st_p & 1ULL) == 0ULL) st_p += rp;
                        for (uint64_t k = (st_p - cur) >> 1; k < slen; k += rp) {
                            seg[k] = 0;
                        }
                    }

                    for (uint64_t k = 0; k < slen; k++) {
                        if (seg[k]) {
                            if (__builtin_expect(cnt >= cap, 0)) {
                                cap = cap + (cap >> 2) + 16384ULL;
                                uint32_t *tmp = (uint32_t *)realloc(out, (size_t)cap * sizeof(uint32_t));
                                if (!tmp) {
                                    free(out); out = NULL;
#ifdef _OPENMP
                                    #pragma omp atomic write
#endif
                                    alloc_err = 1;
                                    break;
                                }
                                out = tmp;
                            }
                            out[cnt++] = (uint32_t)(cur + (k << 1));
                        }
                    }
                    if (!out || high == t_high) break;
                    cur = high + 2ULL;
                }
                free(seg);
                t_bufs[tid] = out;
                t_cnts[tid] = out ? cnt : 0ULL;
            }
        }
    }

    free(rp_arr);

    uint64_t total_cnt = 0ULL;
    for (int t = 0; t < eff_t; t++) total_cnt += t_cnts[t];

    if (alloc_err || total_cnt == 0ULL) {
        for (int t = 0; t < eff_t; t++) free(t_bufs[t]);
        free(t_bufs); free(t_cnts);
        return;
    }

    uint32_t *primes = (uint32_t *)malloc((size_t)total_cnt * sizeof(uint32_t));
    if (!primes) {
        for (int t = 0; t < eff_t; t++) free(t_bufs[t]);
        free(t_bufs); free(t_cnts);
        return;
    }

    uint64_t off = 0ULL;
    for (int t = 0; t < eff_t; t++) {
        if (t_cnts[t] > 0ULL) {
            memcpy(primes + off, t_bufs[t], (size_t)t_cnts[t] * sizeof(uint32_t));
            off += t_cnts[t];
        }
        free(t_bufs[t]);
    }
    free(t_bufs);
    free(t_cnts);

    pool->primes     = primes;
    pool->count      = total_cnt;
    pool->min_p_excl = min_p_excl;
    pool->max_p      = max_med_p;
    {
        static const uint32_t P0[4] = { 7U, 11U, 13U, 17U };
        static const uint32_t P1[3] = { 19U, 23U, 29U };
        pool->crt_t0 = build_super_crt_tpl(SUPER_CRT_M0, P0, 4);
        pool->crt_t1 = build_super_crt_tpl(SUPER_CRT_M1, P1, 3);
        if (!pool->crt_t0 || !pool->crt_t1) {
            free(pool->crt_t0); free(pool->crt_t1);
            pool->crt_t0 = pool->crt_t1 = NULL;
        }
    }
}

static inline void flush_med_hi_macro(
    uint8_t *macro_dst,
    const uint32_t *mbuf,
    uint32_t cnt,
    uint32_t *sorted
) {
    if (cnt == 0U) return;
    uint32_t t_cnt[MED_HI_TILES_PER_MAC];
    uint32_t t_off[MED_HI_TILES_PER_MAC];
    memset(t_cnt, 0, sizeof(t_cnt));

    for (uint32_t i = 0U; i < cnt; i++) {
        t_cnt[mbuf[i] >> 21]++;
    }
    uint32_t sum = 0U;
    for (uint32_t t = 0U; t < MED_HI_TILES_PER_MAC; t++) {
        t_off[t] = sum;
        sum += t_cnt[t];
    }
    for (uint32_t i = 0U; i < cnt; i++) {
        uint32_t pk = mbuf[i];
        sorted[t_off[pk >> 21]++] = pk & 0x1FFFFFU;
    }

    uint32_t pos = 0U;
    for (uint32_t t = 0U; t < MED_HI_TILES_PER_MAC; t++) {
        uint32_t c = t_cnt[t];
        if (c == 0U) continue;
        uint8_t *tile_dst = macro_dst + ((uint64_t)t << MED_TILE_SHIFT);
        const uint32_t *src = sorted + pos;
        for (uint32_t k = 0U; k < c; k++) {
            uint32_t v = src[k];
            tile_dst[v >> 3] &= INV_MASK_MOD30[v & 7U];
        }
        pos += c;
    }
}

static inline void push_med_hi_hit(
    uint8_t *sub_dst,
    uint32_t *mbufs,
    uint32_t *mcnts,
    uint32_t *sorted,
    uint64_t j,
    uint32_t ray
) {
    uint32_t ms = (uint32_t)(j >> MED_HI_MACRO_SHIFT);
    uint32_t pk = ((uint32_t)(j & MED_HI_MACRO_MASK) << 3) | ray;
    uint32_t *dst_b = mbufs + (size_t)ms * MED_HI_BUF_CAP;
    uint32_t c = mcnts[ms];
    dst_b[c++] = pk;
    if (__builtin_expect(c == MED_HI_BUF_CAP, 0)) {
        flush_med_hi_macro(sub_dst + ((uint64_t)ms << MED_HI_MACRO_SHIFT), dst_b, c, sorted);
        mcnts[ms] = 0U;
    } else {
        mcnts[ms] = c;
    }
}

static void sieve_medium_waves_bucket_mod30(
    uint8_t *win_bits,
    u128 cur_b,
    uint64_t bl,
    const MediumWavePoolMod30 *pool,
    int n_threads
) {
    if (!pool || pool->count == 0ULL || bl == 0ULL) return;

    const uint32_t *med_p = pool->primes;
    const uint64_t  n_med = pool->count;

    /* Разделяем пул на Ступень 2а (<= 10^8) и Ступень 2б (10^8 < p <= 10^9) */
    uint64_t n_low = 0ULL;
    {
        uint64_t lo = 0ULL, hi = n_med;
        while (lo < hi) {
            uint64_t mid = lo + ((hi - lo) >> 1);
            if ((uint64_t)med_p[mid] <= MED_RING_MAX_P) lo = mid + 1ULL;
            else hi = mid;
        }
        n_low = lo;
    }

    uint64_t num_tiles = (bl + MED_TILE_BYTES - 1ULL) >> MED_TILE_SHIFT;
    int eff_threads = (n_threads > 1 && num_tiles >= 4ULL) ? n_threads : 1;
    if ((uint64_t)eff_threads > num_tiles) eff_threads = (int)num_tiles;
    uint64_t tiles_per_thr = (num_tiles + (uint64_t)eff_threads - 1ULL) / (uint64_t)eff_threads;

#ifdef _OPENMP
    #pragma omp parallel num_threads(eff_threads) if(eff_threads > 1)
#endif
    {
#ifdef _OPENMP
        int tid = omp_get_thread_num();
#else
        int tid = 0;
#endif
        uint64_t t_begin = (uint64_t)tid * tiles_per_thr;
        uint64_t t_end   = t_begin + tiles_per_thr;
        if (t_end > num_tiles) t_end = num_tiles;

        if (t_begin < t_end) {
            uint64_t strip_start = t_begin << MED_TILE_SHIFT;
            uint64_t strip_end   = t_end << MED_TILE_SHIFT;
            if (strip_end > bl) strip_end = bl;
            uint64_t strip_len   = strip_end - strip_start;
            uint64_t strip_tiles = t_end - t_begin;

            u128 strip_b = u128_add(cur_b, u128_from_u64(strip_start));
            uint64_t sb_hi = u128_hi(strip_b);
            uint64_t sb_lo = u128_lo(strip_b);

            uint64_t strip_p_safe = compute_p_safe_mod30(strip_b);

            /* ----------------------------------------------------------------
             * СТУПЕНЬ 2а: 393 216 < p <= 10^8 (512-корзинное скользящее кольцо)
             * При X < 10^16 (strip_p_safe < max_low_p) идём подокнами <= 512 тайлов (128 МиБ),
             * чтобы сдвинутые старты j >= p^2/30 гарантированно попадали в ring[512].
             * ---------------------------------------------------------------- */
            if (n_low > 0ULL) {
                BucketBlock *ring[MED_RING_SIZE];
                memset(ring, 0, sizeof(ring));

                BucketPool bpool;
                bpool.slabs     = NULL;
                bpool.free_list = NULL;

                uint64_t max_low_p = (uint64_t)med_p[n_low - 1ULL];
                int need_p2_guard_2a = (strip_p_safe < max_low_p) ? 1 : 0;
                uint64_t sub_tile_cap = need_p2_guard_2a ? (uint64_t)MED_RING_SIZE : strip_tiles;
                if (sub_tile_cap == 0ULL) sub_tile_cap = 1ULL;

                for (uint64_t st0 = 0ULL; st0 < strip_tiles; st0 += sub_tile_cap) {
                    if (__builtin_expect(is_cancel_req(), 0)) break;
                    uint64_t sub_tiles = strip_tiles - st0;
                    if (sub_tiles > sub_tile_cap) sub_tiles = sub_tile_cap;

                    uint64_t sub_start = strip_start + (st0 << MED_TILE_SHIFT);
                    uint64_t sub_end   = strip_start + ((st0 + sub_tiles) << MED_TILE_SHIFT);
                    if (sub_end > strip_end) sub_end = strip_end;
                    uint64_t sub_len   = sub_end - sub_start;

                    u128 sub_b = u128_add(cur_b, u128_from_u64(sub_start));
                    uint64_t s_hi = u128_hi(sub_b);
                    uint64_t s_lo = u128_lo(sub_b);
                    double   s_dbl = (double)s_hi * 18446744073709551616.0 + (double)s_lo;
                    uint64_t sub_p_safe = need_p2_guard_2a ? compute_p_safe_mod30(sub_b) : strip_p_safe;

                    for (uint64_t batch_start = 0ULL; batch_start < n_low; batch_start += MED_BATCH_PRIMES) {
                        if (__builtin_expect(is_cancel_req(), 0)) break;
                        uint64_t batch_end = batch_start + MED_BATCH_PRIMES;
                        if (batch_end > n_low) batch_end = n_low;

                        if (need_p2_guard_2a && s_hi == 0ULL) {
                            uint64_t p_first = (uint64_t)med_p[batch_start];
                            if ((p_first * p_first) / 30ULL >= s_lo + sub_len) break;
                        }

                        for (uint64_t idx = batch_start; idx < batch_end; idx++) {
                            uint64_t p = (uint64_t)med_p[idx];
                            if (__builtin_expect(need_p2_guard_2a && p > sub_p_safe && s_hi == 0ULL, 0)) {
                                uint64_t p2   = p * p;
                                uint64_t b_p2 = p2 / 30ULL;
                                if (b_p2 >= s_lo + sub_len) break;

                                uint64_t rem = s_lo % p;
                                uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);
                                uint64_t c30 = (uint64_t)C30_LUT[p % 30ULL];
                                uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                                uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                                uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                                uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;

                                uint64_t js[8];
                                js[0] = u0 + neg_inv30; if (js[0] >= p) js[0] -= p;
                                js[1] = js[0] + d6;     if (js[1] >= p) js[1] -= p;
                                js[2] = js[1] + d4;     if (js[2] >= p) js[2] -= p;
                                js[3] = js[2] + d2;     if (js[3] >= p) js[3] -= p;
                                uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
                                uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                                js[4] = (sym >= js[3]) ? (sym - js[3]) : (p + sym - js[3]);
                                js[5] = (sym >= js[2]) ? (sym - js[2]) : (p + sym - js[2]);
                                js[6] = (sym >= js[1]) ? (sym - js[1]) : (p + sym - js[1]);
                                js[7] = (sym >= js[0]) ? (sym - js[0]) : (p + sym - js[0]);

                                uint32_t p32 = (uint32_t)p;
                                if (b_p2 >= s_lo) {
                                    uint64_t rem_p2 = p2 - b_p2 * 30ULL;
                                    uint64_t j_base = b_p2 - s_lo;
                                    for (uint32_t r = 0U; r < 8U; r++) {
                                        uint64_t need = j_base + ((R30[r] < rem_p2) ? 1ULL : 0ULL);
                                        uint64_t j = js[r];
                                        if (j < need) j += ((need - j + p - 1ULL) / p) * p;
                                        if (j < sub_len) {
                                            bucket_ring_push(ring, &bpool, (uint32_t)(j >> MED_TILE_SHIFT), p32, ((uint32_t)(j & MED_TILE_MASK) << 3) | r);
                                        }
                                    }
                                } else {
                                    for (uint32_t r = 0U; r < 8U; r++) {
                                        if (js[r] < sub_len) {
                                            bucket_ring_push(ring, &bpool, (uint32_t)(js[r] >> MED_TILE_SHIFT), p32, ((uint32_t)(js[r] & MED_TILE_MASK) << 3) | r);
                                        }
                                    }
                                }
                                continue;
                            }

                            uint64_t rem = mod128_u64_fast(s_hi, s_lo, s_dbl, p);
                            uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);

                            uint64_t c30       = (uint64_t)C30_LUT[p % 30ULL];
                            uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

                            uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                            uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                            uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;

                            uint64_t j0 = u0 + neg_inv30; if (j0 >= p) j0 -= p;
                            uint64_t j1 = j0 + d6;        if (j1 >= p) j1 -= p;
                            uint64_t j2 = j1 + d4;        if (j2 >= p) j2 -= p;
                            uint64_t j3 = j2 + d2;        if (j3 >= p) j3 -= p;

                            uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
                            uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                            uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
                            uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
                            uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
                            uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);

                            uint32_t p32 = (uint32_t)p;
                            if (j0 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j0 >> MED_TILE_SHIFT), p32, ((uint32_t)(j0 & MED_TILE_MASK) << 3) | 0U);
                            if (j1 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j1 >> MED_TILE_SHIFT), p32, ((uint32_t)(j1 & MED_TILE_MASK) << 3) | 1U);
                            if (j2 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j2 >> MED_TILE_SHIFT), p32, ((uint32_t)(j2 & MED_TILE_MASK) << 3) | 2U);
                            if (j3 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j3 >> MED_TILE_SHIFT), p32, ((uint32_t)(j3 & MED_TILE_MASK) << 3) | 3U);
                            if (j4 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j4 >> MED_TILE_SHIFT), p32, ((uint32_t)(j4 & MED_TILE_MASK) << 3) | 4U);
                            if (j5 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j5 >> MED_TILE_SHIFT), p32, ((uint32_t)(j5 & MED_TILE_MASK) << 3) | 5U);
                            if (j6 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j6 >> MED_TILE_SHIFT), p32, ((uint32_t)(j6 & MED_TILE_MASK) << 3) | 6U);
                            if (j7 < sub_len) bucket_ring_push(ring, &bpool, (uint32_t)(j7 >> MED_TILE_SHIFT), p32, ((uint32_t)(j7 & MED_TILE_MASK) << 3) | 7U);
                        }

                        for (uint64_t t = 0ULL; t < sub_tiles; t++) {
                            if (__builtin_expect((t & 31ULL) == 0ULL && is_cancel_req(), 0)) break;
                            uint32_t cur_slot = (uint32_t)(t & MED_RING_MASK);
                            BucketBlock *blk = ring[cur_slot];
                            if (__builtin_expect(blk == NULL, 0)) continue;
                            ring[cur_slot] = NULL;

                            uint8_t *tile_dst = win_bits + sub_start + (t << MED_TILE_SHIFT);

                            while (blk != NULL) {
                                BucketBlock *nxt_blk = blk->next;
                                uint32_t cnt = blk->count;
                                const BucketHit *hits = blk->hits;
                                for (uint32_t h = 0U; h < cnt; h++) {
                                    uint32_t p       = hits[h].p;
                                    uint32_t off_ray = hits[h].off_ray;
                                    uint32_t off     = off_ray >> 3;
                                    uint32_t ray     = off_ray & 7U;
                                    tile_dst[off] &= INV_MASK_MOD30[ray];

                                    uint32_t next_pos  = off + p;
                                    uint64_t next_tile = t + (uint64_t)(next_pos >> MED_TILE_SHIFT);
                                    uint32_t next_off  = next_pos & MED_TILE_MASK;
                                    if (((next_tile << MED_TILE_SHIFT) | (uint64_t)next_off) < sub_len) {
                                        bucket_ring_push(ring, &bpool, (uint32_t)(next_tile & MED_RING_MASK), p, (next_off << 3) | ray);
                                    }
                                }
                                blk->next = bpool.free_list;
                                bpool.free_list = blk;
                                blk = nxt_blk;
                            }
                        }
                    }
                }

                bucket_pool_destroy(&bpool);
            }

            /* ----------------------------------------------------------------
             * СТУПЕНЬ 2б: 10^8 < p <= 3.5*10^8 (плоский 2-Stage Macro-Scatter)
             * ---------------------------------------------------------------- */
            if (n_low < n_med && !is_cancel_req()) {
                uint64_t total_mac = (strip_len + MED_HI_MACRO_BYTES - 1ULL) >> MED_HI_MACRO_SHIFT;
                uint32_t n_streams = (total_mac < MED_HI_MAX_STREAMS) ? (uint32_t)total_mac : MED_HI_MAX_STREAMS;

                uint32_t *mbufs  = (uint32_t *)malloc((size_t)n_streams * MED_HI_BUF_CAP * sizeof(uint32_t));
                uint32_t *mcnts  = (uint32_t *)calloc((size_t)n_streams, sizeof(uint32_t));
                uint32_t *sorted = (uint32_t *)malloc((size_t)MED_HI_BUF_CAP * sizeof(uint32_t));

                if (mbufs && mcnts && sorted) {
                    for (uint64_t m0 = 0ULL; m0 < total_mac; m0 += MED_HI_MAX_STREAMS) {
                        if (__builtin_expect(is_cancel_req(), 0)) break;
                        uint64_t m_cnt = total_mac - m0;
                        if (m_cnt > MED_HI_MAX_STREAMS) m_cnt = MED_HI_MAX_STREAMS;

                        uint64_t sub_start = strip_start + (m0 << MED_HI_MACRO_SHIFT);
                        uint64_t sub_end   = strip_start + ((m0 + m_cnt) << MED_HI_MACRO_SHIFT);
                        if (sub_end > strip_end) sub_end = strip_end;
                        uint64_t sub_len   = sub_end - sub_start;
                        uint8_t *sub_dst   = win_bits + sub_start;

                        u128 sub_b = u128_add(cur_b, u128_from_u64(sub_start));
                        uint64_t sub_hi = u128_hi(sub_b);
                        uint64_t sub_lo = u128_lo(sub_b);
                        double   sub_dbl = (double)sub_hi * 18446744073709551616.0 + (double)sub_lo;
                        uint64_t sub_p_safe = compute_p_safe_mod30(sub_b);
                        int use_med_crt = (pool->crt_t0 != NULL && pool->crt_t1 != NULL && (sub_hi != 0ULL || sub_lo >= 200ULL)) ? 1 : 0;
                        const uint8_t *mc_t0 = pool->crt_t0;
                        const uint8_t *mc_t1 = pool->crt_t1;
                        uint32_t mc_m0 = use_med_crt ? (uint32_t)mod128_u64_hw(sub_hi, sub_lo, (uint64_t)SUPER_CRT_M0) : 0U;
                        uint32_t mc_m1 = use_med_crt ? (uint32_t)mod128_u64_hw(sub_hi, sub_lo, (uint64_t)SUPER_CRT_M1) : 0U;

                        for (uint64_t idx = n_low; idx < n_med; idx++) {
                            if (__builtin_expect((idx & 4095ULL) == 0ULL && is_cancel_req(), 0)) break;
                            uint64_t p   = (uint64_t)med_p[idx];
                            if (__builtin_expect(p > sub_p_safe && sub_hi == 0ULL, 0)) {
                                uint64_t p2   = p * p;
                                uint64_t b_p2 = p2 / 30ULL;
                                if (b_p2 >= sub_lo + sub_len) break;

                                uint64_t rem = sub_lo % p;
                                uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);
                                uint64_t c30 = (uint64_t)C30_LUT[p % 30ULL];
                                uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                                uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                                uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                                uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;
                                uint64_t js[8];
                                js[0] = u0 + neg_inv30; if (js[0] >= p) js[0] -= p;
                                js[1] = js[0] + d6;     if (js[1] >= p) js[1] -= p;
                                js[2] = js[1] + d4;     if (js[2] >= p) js[2] -= p;
                                js[3] = js[2] + d2;     if (js[3] >= p) js[3] -= p;
                                uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
                                uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                                js[4] = (sym >= js[3]) ? (sym - js[3]) : (p + sym - js[3]);
                                js[5] = (sym >= js[2]) ? (sym - js[2]) : (p + sym - js[2]);
                                js[6] = (sym >= js[1]) ? (sym - js[1]) : (p + sym - js[1]);
                                js[7] = (sym >= js[0]) ? (sym - js[0]) : (p + sym - js[0]);

                                if (b_p2 >= sub_lo) {
                                    uint64_t rem_p2 = p2 - b_p2 * 30ULL;
                                    uint64_t j_base = b_p2 - sub_lo;
                                    for (uint32_t r = 0U; r < 8U; r++) {
                                        uint64_t need = j_base + ((R30[r] < rem_p2) ? 1ULL : 0ULL);
                                        uint64_t j = js[r];
                                        if (j < need) j += ((need - j + p - 1ULL) / p) * p;
                                        for (; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, r);
                                    }
                                } else {
                                    for (uint32_t r = 0U; r < 8U; r++) {
                                        for (uint64_t j = js[r]; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, r);
                                    }
                                }
                                continue;
                            }

                            uint64_t rem = mod128_u64_fast(sub_hi, sub_lo, sub_dbl, p);
                            uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);

                            uint64_t c30       = (uint64_t)C30_LUT[p % 30ULL];
                            uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

                            uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                            uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                            uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;

                            uint64_t j0 = u0 + neg_inv30; if (j0 >= p) j0 -= p;
                            uint64_t j1 = j0 + d6;        if (j1 >= p) j1 -= p;
                            uint64_t j2 = j1 + d4;        if (j2 >= p) j2 -= p;
                            uint64_t j3 = j2 + d2;        if (j3 >= p) j3 -= p;

                            uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
                            uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                            uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
                            uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
                            uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
                            uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);

                            if (__builtin_expect(use_med_crt, 1)) {
#define MED_PUSH_CRT(J0, R, MASK) do {     for (uint64_t j = (J0); j < sub_len; j += p) {         if ((mc_t0[(mc_m0 + j) % (uint64_t)SUPER_CRT_M0] & (MASK)) &&             (mc_t1[(mc_m1 + j) % (uint64_t)SUPER_CRT_M1] & (MASK))) {             push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, (R));         }     } } while (0)
                                MED_PUSH_CRT(j0, 0U, 0x01U);
                                MED_PUSH_CRT(j1, 1U, 0x02U);
                                MED_PUSH_CRT(j2, 2U, 0x04U);
                                MED_PUSH_CRT(j3, 3U, 0x08U);
                                MED_PUSH_CRT(j4, 4U, 0x10U);
                                MED_PUSH_CRT(j5, 5U, 0x20U);
                                MED_PUSH_CRT(j6, 6U, 0x40U);
                                MED_PUSH_CRT(j7, 7U, 0x80U);
#undef MED_PUSH_CRT
                            } else {
                                for (uint64_t j = j0; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 0U);
                                for (uint64_t j = j1; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 1U);
                                for (uint64_t j = j2; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 2U);
                                for (uint64_t j = j3; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 3U);
                                for (uint64_t j = j4; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 4U);
                                for (uint64_t j = j5; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 5U);
                                for (uint64_t j = j6; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 6U);
                                for (uint64_t j = j7; j < sub_len; j += p) push_med_hi_hit(sub_dst, mbufs, mcnts, sorted, j, 7U);
                            }
                        }

                        if (!is_cancel_req()) {
                            for (uint32_t ms = 0U; ms < (uint32_t)m_cnt; ms++) {
                                if (mcnts[ms] > 0U) {
                                    flush_med_hi_macro(sub_dst + ((uint64_t)ms << MED_HI_MACRO_SHIFT),
                                                       mbufs + (size_t)ms * MED_HI_BUF_CAP, mcnts[ms], sorted);
                                    mcnts[ms] = 0U;
                                }
                            }
                        }
                    }
                } else {
                    /* Безопасный резерв без атомиков при нехватке временной памяти */
                    uint8_t *strip_dst = win_bits + strip_start;
                    for (uint64_t idx = n_low; idx < n_med; idx++) {
                        if (__builtin_expect((idx & 4095ULL) == 0ULL && is_cancel_req(), 0)) break;
                        uint64_t p   = (uint64_t)med_p[idx];
                        if (__builtin_expect(p > strip_p_safe && sb_hi == 0ULL, 0)) {
                            uint64_t p2 = p * p;
                            uint64_t b_p2 = p2 / 30ULL;
                            if (b_p2 >= sb_lo + strip_len) break;
                            uint64_t rem = sb_lo % p;
                            uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);
                            uint64_t c30 = (uint64_t)C30_LUT[p % 30ULL];
                            uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                            uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                            uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                            uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;
                            uint64_t js[8];
                            js[0] = u0 + neg_inv30; if (js[0] >= p) js[0] -= p;
                            js[1] = js[0] + d6;     if (js[1] >= p) js[1] -= p;
                            js[2] = js[1] + d4;     if (js[2] >= p) js[2] -= p;
                            js[3] = js[2] + d2;     if (js[3] >= p) js[3] -= p;
                            uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
                            uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                            js[4] = (sym >= js[3]) ? (sym - js[3]) : (p + sym - js[3]);
                            js[5] = (sym >= js[2]) ? (sym - js[2]) : (p + sym - js[2]);
                            js[6] = (sym >= js[1]) ? (sym - js[1]) : (p + sym - js[1]);
                            js[7] = (sym >= js[0]) ? (sym - js[0]) : (p + sym - js[0]);
                            if (b_p2 >= sb_lo) {
                                uint64_t rem_p2 = p2 - b_p2 * 30ULL;
                                uint64_t j_base = b_p2 - sb_lo;
                                for (uint32_t r = 0U; r < 8U; r++) {
                                    uint64_t need = j_base + ((R30[r] < rem_p2) ? 1ULL : 0ULL);
                                    uint64_t j = js[r];
                                    if (j < need) j += ((need - j + p - 1ULL) / p) * p;
                                    for (; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[r];
                                }
                            } else {
                                for (uint32_t r = 0U; r < 8U; r++) {
                                    for (uint64_t j = js[r]; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[r];
                                }
                            }
                            continue;
                        }
                        uint64_t rem = mod128_u64_hw(sb_hi, sb_lo, p);
                        uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);
                        uint64_t c30 = (uint64_t)C30_LUT[p % 30ULL];
                        uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                        uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                        uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                        uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;
                        uint64_t j0 = u0 + neg_inv30; if (j0 >= p) j0 -= p;
                        uint64_t j1 = j0 + d6;        if (j1 >= p) j1 -= p;
                        uint64_t j2 = j1 + d4;        if (j2 >= p) j2 -= p;
                        uint64_t j3 = j2 + d2;        if (j3 >= p) j3 -= p;
                        uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
                        uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                        uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
                        uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
                        uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
                        uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);
                        for (uint64_t j = j0; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[0];
                        for (uint64_t j = j1; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[1];
                        for (uint64_t j = j2; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[2];
                        for (uint64_t j = j3; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[3];
                        for (uint64_t j = j4; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[4];
                        for (uint64_t j = j5; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[5];
                        for (uint64_t j = j6; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[6];
                        for (uint64_t j = j7; j < strip_len; j += p) strip_dst[j] &= INV_MASK_MOD30[7];
                    }
                }
                free(mbufs);
                free(mcnts);
                free(sorted);
            }
        }
    }
}

typedef void (*SieveProgressCb)(
    uint64_t block_idx,
    uint64_t total_blocks,
    uint64_t bytes_done,
    uint64_t bytes_total,
    uint64_t waves_done,
    double   elapsed_sec
);

typedef struct __attribute__((aligned(64))) {
    size_t   start_off;
    size_t   end_off;
    uint64_t base_p;
    uint64_t pad[5];
} ChunkTask;

EXPORT int get_openmp_info_c(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

/* ============================================================================
 * 1. ГЕНЕРАТОР БАЗОВЫХ ПРОСТЫХ [min_p, max_p] (для X <= 10^18)
 * ============================================================================ */
EXPORT uint64_t generate_base_primes_c(
    uint64_t min_p,
    uint64_t max_p,
    uint64_t *out_primes,
    uint64_t max_capacity
) {
    if (max_p < 5ULL || max_p < min_p) return 0ULL;
    if (min_p < 5ULL) min_p = 5ULL;
    if ((min_p & 1ULL) == 0ULL) min_p++;
    if ((max_p & 1ULL) == 0ULL) max_p--;
    if (max_p < min_p) return 0ULL;

    uint64_t n_rp = 0;
    uint64_t *rp_arr = build_root_primes(max_p, &n_rp);
    if (!rp_arr) return UINT64_MAX;

    const uint64_t SEG_ODD = 4ULL * 1024ULL * 1024ULL;
    uint8_t *seg = (uint8_t *)malloc((size_t)SEG_ODD);
    if (!seg) { free(rp_arr); return UINT64_MAX; }

    uint64_t count = 0;
    uint64_t low = min_p;
    while (low <= max_p) {
        uint64_t high = low + 2ULL * SEG_ODD - 2ULL;
        if (high > max_p) high = max_p;
        uint64_t seg_len = (high - low) / 2ULL + 1ULL;

        memset(seg, 1, (size_t)seg_len);
        for (uint64_t r_i = 0; r_i < n_rp; r_i++) {
            uint64_t rp = rp_arr[r_i];
            uint64_t rp2 = rp * rp;
            if (rp2 > high) break;
            uint64_t st_p = (rp2 > low) ? rp2 : low;
            uint64_t rem = st_p % rp;
            if (rem != 0) st_p += (rp - rem);
            if ((st_p & 1ULL) == 0) st_p += rp;
            for (uint64_t k = (st_p - low) >> 1; k < seg_len; k += rp) {
                seg[k] = 0;
            }
        }

        for (uint64_t k = 0; k < seg_len; k++) {
            if (seg[k]) {
                if (count < max_capacity) {
                    out_primes[count] = low + 2ULL * k;
                }
                count++;
            }
        }

        if (high == max_p) break;
        low = high + 2ULL;
    }

    free(rp_arr);
    free(seg);
    return count;
}

/* ============================================================================
 * 2. ИНИЦИАЛИЗАЦИЯ НАЧАЛЬНЫХ ФАЗ ВОЛН (128-БИТ, ДЛЯ X <= 10^18)
 * ============================================================================ */
EXPORT void init_waves_c(
    uint64_t m_start_hi, uint64_t m_start_lo,
    uint64_t n_waves,
    const uint64_t *primes,
    uint64_t *h1_hi, uint64_t *h1_lo,
    uint64_t *h2_hi, uint64_t *h2_lo,
    int n_threads
) {
    u128 m_start = u128_make(m_start_hi, m_start_lo);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && n_waves > 10000)
#endif
    for (int64_t idx = 0; idx < (int64_t)n_waves; idx++) {
        uint64_t i = (uint64_t)idx;
        uint64_t p = primes[i];
        uint64_t step = 3ULL * p;

        u128 p2 = u128_mul_u64(p, p);
        u128 m0_1 = u128_shr1(u128_sub(p2, u128_from_u64(1ULL)));

        uint64_t q_next = (p % 6ULL == 5ULL) ? (p + 2ULL) : (p + 4ULL);
        u128 pq = u128_mul_u64(p, q_next);
        u128 m0_2 = u128_shr1(u128_sub(pq, u128_from_u64(1ULL)));

        u128 h1 = first_hit_ge(m0_1, m_start, step);
        u128 h2 = first_hit_ge(m0_2, m_start, step);

        h1_hi[i] = u128_hi(h1);
        h1_lo[i] = u128_lo(h1);
        h2_hi[i] = u128_hi(h2);
        h2_lo[i] = u128_lo(h2);
    }
}

/* ============================================================================
 * 3. БЫСТРОЕ ОКОННОЕ РЕШЕТО С БАЗОЙ ВОЛН В ОЗУ (ДО 10^18, БИТОВАЯ УПАКОВКА)
 * ============================================================================ */
EXPORT int64_t sieve_wave_range_c(
    uint64_t m_start_hi, uint64_t m_start_lo,
    uint64_t m_end_hi,   uint64_t m_end_lo,
    uint64_t n_waves,
    const uint64_t *primes,
    uint64_t *h1_hi, uint64_t *h1_lo,
    uint64_t *h2_hi, uint64_t *h2_lo,
    uint64_t block_indices,
    int n_threads,
    uint64_t *out_found,
    uint64_t *out_first_m_hi, uint64_t *out_first_m_lo,
    uint64_t *out_last_m_hi,  uint64_t *out_last_m_lo,
    int *out_has_prime,
    uint64_t *out_num_blocks,
    uint64_t *out_short_waves,
    uint64_t *out_active_long_rays,
    uint64_t *out_sleeping_rays
) {
    if (n_threads < 1) n_threads = 1;
    u128 m_start = u128_make(m_start_hi, m_start_lo);
    u128 m_end   = u128_make(m_end_hi, m_end_lo);

    if (u128_lt(m_end, m_start)) {
        *out_found = 0;
        *out_has_prime = 0;
        *out_num_blocks = 0;
        *out_short_waves = 0;
        *out_active_long_rays = 0;
        *out_sleeping_rays = 0;
        return 0;
    }

    u128 total_idx_128 = u128_add(u128_sub(m_end, m_start), u128_from_u64(1ULL));
    uint64_t blk_len = block_indices;
    if (u128_lt(total_idx_128, u128_from_u64(blk_len))) {
        blk_len = u128_lo(total_idx_128);
    }
    if (blk_len == 0) blk_len = 1;

    u128 num_blocks_128 = u128_div_u64(
        u128_sub(u128_add(total_idx_128, u128_from_u64(blk_len)), u128_from_u64(1ULL)),
        blk_len
    );
    uint64_t num_blocks = u128_lo(num_blocks_128);

    uint64_t max_win_bytes = ((blk_len + 63ULL) >> 6) << 3;
    uint8_t *win_bits = (uint8_t *)malloc((size_t)max_win_bytes);
    if (!win_bits) return -1;

    uint64_t *short_idx = (uint64_t *)malloc((size_t)(n_waves > 0 ? n_waves : 1) * sizeof(uint64_t));
    int64_t *bucket_head = (int64_t *)malloc((size_t)num_blocks * sizeof(int64_t));
    uint64_t total_rays = 2ULL * n_waves;
    int64_t *ray_next = (int64_t *)malloc((size_t)(total_rays > 0 ? total_rays : 1) * sizeof(int64_t));
    uint64_t *ray_offset = (uint64_t *)malloc((size_t)(total_rays > 0 ? total_rays : 1) * sizeof(uint64_t));

    if (!short_idx || !bucket_head || !ray_next || !ray_offset) {
        free(win_bits); free(short_idx); free(bucket_head); free(ray_next); free(ray_offset);
        return -2;
    }

    for (uint64_t b = 0; b < num_blocks; b++) {
        bucket_head[b] = -1;
    }

    uint64_t n_short = 0;
    uint64_t active_long = 0;
    uint64_t sleeping = 0;

    for (uint64_t i = 0; i < n_waves; i++) {
        uint64_t step = 3ULL * primes[i];
        if (step <= blk_len) {
            short_idx[n_short++] = i;
        } else {
            u128 h1 = u128_make(h1_hi[i], h1_lo[i]);
            if (u128_le(h1, m_end)) {
                u128 rel1 = u128_sub(h1, m_start);
                uint64_t b1 = u128_lo(u128_div_u64(rel1, blk_len));
                uint64_t off1 = u128_lo(u128_mod_u64(rel1, blk_len));
                uint64_t r1 = 2ULL * i;
                ray_offset[r1] = off1;
                ray_next[r1] = bucket_head[b1];
                bucket_head[b1] = (int64_t)r1;
                active_long++;
            } else {
                sleeping++;
            }

            u128 h2 = u128_make(h2_hi[i], h2_lo[i]);
            if (u128_le(h2, m_end)) {
                u128 rel2 = u128_sub(h2, m_start);
                uint64_t b2 = u128_lo(u128_div_u64(rel2, blk_len));
                uint64_t off2 = u128_lo(u128_mod_u64(rel2, blk_len));
                uint64_t r2 = 2ULL * i + 1ULL;
                ray_offset[r2] = off2;
                ray_next[r2] = bucket_head[b2];
                bucket_head[b2] = (int64_t)r2;
                active_long++;
            } else {
                sleeping++;
            }
        }
    }

    uint64_t total_found = 0;
    int has_prime = 0;
    u128 first_m = u128_from_u64(0);
    u128 last_m  = u128_from_u64(0);

    static const uint64_t PAT[3][3] = {
        { 0xDB6DB6DB6DB6DB6DULL, 0x6DB6DB6DB6DB6DB6ULL, 0xB6DB6DB6DB6DB6DBULL },
        { 0x6DB6DB6DB6DB6DB6ULL, 0xB6DB6DB6DB6DB6DBULL, 0xDB6DB6DB6DB6DB6DULL },
        { 0xB6DB6DB6DB6DB6DBULL, 0xDB6DB6DB6DB6DB6DULL, 0x6DB6DB6DB6DB6DB6ULL }
    };

    enter_c_work();
    int swr_cancelled = 0;
    for (uint64_t b = 0; b < num_blocks; b++) {
        if (is_cancel_req()) { swr_cancelled = 1; break; }
        u128 cur_m = u128_add(m_start, u128_mul_u64(b, blk_len));
        u128 blk_end = u128_sub(u128_add(cur_m, u128_from_u64(blk_len)), u128_from_u64(1ULL));
        if (u128_gt(blk_end, m_end)) blk_end = m_end;
        uint64_t bl = u128_lo(u128_add(u128_sub(blk_end, cur_m), u128_from_u64(1ULL)));

        uint64_t n_bytes = (bl + 7ULL) >> 3;
        uint64_t n_words = (bl + 63ULL) >> 6;
        uint64_t *win64_mut = (uint64_t *)win_bits;
        uint64_t rem3 = mod128_u64_hw(u128_hi(cur_m), u128_lo(cur_m), 3ULL);
        const uint64_t *p3 = PAT[rem3 % 3ULL];
        uint64_t p0 = p3[0], p1 = p3[1], p2 = p3[2];

#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(n_threads) if(n_threads > 1 && n_words > 100000)
#endif
        for (int64_t w = 0; w < (int64_t)n_words; w++) {
            uint64_t rem = (uint64_t)w % 3ULL;
            win64_mut[(uint64_t)w] = (rem == 0ULL) ? p0 : ((rem == 1ULL) ? p1 : p2);
        }
        uint64_t tail_bits = bl & 7ULL;
        if (tail_bits != 0ULL) {
            win_bits[n_bytes - 1ULL] &= (uint8_t)((1U << tail_bits) - 1U);
        }
        for (uint64_t b_pad = n_bytes; b_pad < (n_words << 3); b_pad++) {
            win_bits[b_pad] = 0;
        }

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 512) num_threads(n_threads) if(n_threads > 1 && n_short > 2000)
#endif
        for (int64_t s = 0; s < (int64_t)n_short; s++) {
            uint64_t i = short_idx[(uint64_t)s];
            uint64_t step = 3ULL * primes[i];

            u128 h1 = u128_make(h1_hi[i], h1_lo[i]);
            if (u128_le(h1, blk_end)) {
                uint64_t off1 = u128_lo(u128_sub(h1, cur_m));
                uint64_t j = off1;
                for (; j < bl; j += step) {
                    clear_bit_atomic(win_bits, j);
                }
                u128 next_h1 = u128_add(cur_m, u128_from_u64(j));
                h1_hi[i] = u128_hi(next_h1);
                h1_lo[i] = u128_lo(next_h1);
            }

            u128 h2 = u128_make(h2_hi[i], h2_lo[i]);
            if (u128_le(h2, blk_end)) {
                uint64_t off2 = u128_lo(u128_sub(h2, cur_m));
                uint64_t j = off2;
                for (; j < bl; j += step) {
                    clear_bit_atomic(win_bits, j);
                }
                u128 next_h2 = u128_add(cur_m, u128_from_u64(j));
                h2_hi[i] = u128_hi(next_h2);
                h2_lo[i] = u128_lo(next_h2);
            }
        }

        int64_t r = bucket_head[b];
        while (r != -1) {
            int64_t nxt_r = ray_next[r];
            uint64_t off = ray_offset[r];
            win_bits[off >> 3] &= (uint8_t)~(1U << (off & 7ULL));

            uint64_t w_idx = (uint64_t)r >> 1;
            uint64_t step = 3ULL * primes[w_idx];
            u128 next_h = u128_add(u128_add(cur_m, u128_from_u64(off)), u128_from_u64(step));

            if (u128_le(next_h, m_end)) {
                u128 rel = u128_sub(next_h, m_start);
                uint64_t nb = u128_lo(u128_div_u64(rel, blk_len));
                uint64_t noff = u128_lo(u128_mod_u64(rel, blk_len));
                ray_offset[r] = noff;
                ray_next[r] = bucket_head[nb];
                bucket_head[nb] = r;
            } else {
                if (((uint64_t)r & 1ULL) == 0) {
                    h1_hi[w_idx] = u128_hi(next_h);
                    h1_lo[w_idx] = u128_lo(next_h);
                } else {
                    h2_hi[w_idx] = u128_hi(next_h);
                    h2_lo[w_idx] = u128_lo(next_h);
                }
            }
            r = nxt_r;
        }

        uint64_t blk_found = popcnt_words_portable((const uint64_t *)win_bits, n_words, n_threads);

        if (blk_found > 0) {
            if (!has_prime) {
                for (uint64_t k = 0; k < bl; k++) {
                    if (get_bit(win_bits, k)) {
                        first_m = u128_add(cur_m, u128_from_u64(k));
                        has_prime = 1;
                        break;
                    }
                }
            }
            for (uint64_t k = bl; k > 0; k--) {
                if (get_bit(win_bits, k - 1ULL)) {
                    last_m = u128_add(cur_m, u128_from_u64(k - 1ULL));
                    break;
                }
            }
            total_found += blk_found;
        }
    }

    leave_c_work();
    free(win_bits);
    free(short_idx);
    free(bucket_head);
    free(ray_next);
    free(ray_offset);
    if (swr_cancelled) return WAVE_ERR_CANCELLED;

    *out_found = total_found;
    *out_first_m_hi = u128_hi(first_m);
    *out_first_m_lo = u128_lo(first_m);
    *out_last_m_hi  = u128_hi(last_m);
    *out_last_m_lo  = u128_lo(last_m);
    *out_has_prime  = has_prime;
    *out_num_blocks = num_blocks;
    *out_short_waves = n_short;
    *out_active_long_rays = active_long;
    *out_sleeping_rays = sleeping;
    return 0;
}

/* ============================================================================
 * 4. РАЗДЕЛЬНЫЕ ТОМА БАЗЫ ВОЛН (WSHD0002) И ИНДЕКСНЫЕ ФАЙЛЫ .IDX (WIDX0001)
 * ============================================================================ */
typedef struct {
    char     magic[8];
    uint64_t min_p_start;
    uint64_t max_p_covered;
    uint64_t last_prime;
    uint64_t wave_count;
    uint64_t data_bytes;
    uint64_t reserved[2];
} ShardHeader;

typedef struct {
    char     magic[8];         /* "WIDX0001" */
    uint64_t shard_data_bytes; /* Должно совпадать с ShardHeader.data_bytes */
    uint64_t shard_last_prime; /* Должно совпадать с ShardHeader.last_prime */
    uint64_t entry_count;      /* Число записей IdxEntry */
    uint64_t stride_bytes;     /* Шаг индекса (~65536 байт) */
    uint64_t reserved[3];
} IdxHeader;

typedef struct {
    uint64_t file_offset;      /* Смещение от начала файла тома (>= 64) */
    uint64_t base_p;           /* Значение p непосредственно перед дельтой в file_offset */
} IdxEntry;

#ifdef _WIN32
typedef HANDLE ShardFile;
#define SHARD_INVALID INVALID_HANDLE_VALUE

static ShardFile shard_open_read(const char *utf8_path) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, NULL, 0);
    if (wlen <= 0) return INVALID_HANDLE_VALUE;
    wchar_t *wpath = (wchar_t *)malloc((size_t)wlen * sizeof(wchar_t));
    if (!wpath) return INVALID_HANDLE_VALUE;
    MultiByteToWideChar(CP_UTF8, 0, utf8_path, -1, wpath, wlen);
    HANDLE h = CreateFileW(
        wpath, GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, NULL
    );
    free(wpath);
    return h;
}

static int64_t shard_get_size(ShardFile h) {
    LARGE_INTEGER sz;
    return GetFileSizeEx(h, &sz) ? (int64_t)sz.QuadPart : -1;
}

static int shard_seek_pos(ShardFile h, uint64_t offset) {
    LARGE_INTEGER pos;
    pos.QuadPart = (LONGLONG)offset;
    return SetFilePointerEx(h, pos, NULL, FILE_BEGIN) ? 0 : -1;
}

static size_t shard_read_bytes(ShardFile h, void *buf, size_t len) {
    size_t total = 0;
    uint8_t *dst = (uint8_t *)buf;
    while (total < len) {
        DWORD to_read = (len - total > 0x7FFFFFFFULL) ? 0x7FFFFFFFU : (DWORD)(len - total);
        DWORD got = 0;
        if (!ReadFile(h, dst + total, to_read, &got, NULL) || got == 0) break;
        total += (size_t)got;
    }
    return total;
}

static void shard_close(ShardFile h) {
    if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
}
#else
typedef FILE *ShardFile;
#define SHARD_INVALID NULL

static ShardFile shard_open_read(const char *p) { return fopen(p, "rb"); }
static int64_t shard_get_size(ShardFile f) { return get_file_size_64(f); }
static int shard_seek_pos(ShardFile f, uint64_t offset) { return seek_file_64(f, offset); }
static size_t shard_read_bytes(ShardFile f, void *b, size_t l) { return fread(b, 1, l, f); }
static void shard_close(ShardFile f) { if (f) fclose(f); }
#endif

static int load_shard_index(
    const char *idx_path,
    uint64_t expected_data_bytes,
    uint64_t expected_last_prime,
    IdxEntry **out_entries,
    uint64_t *out_count
) {
    *out_entries = NULL;
    *out_count = 0ULL;

    FILE *fp = open_file_utf8(idx_path, "rb");
    if (!fp) return -1;

    int64_t fsz = get_file_size_64(fp);
    if (fsz < (int64_t)sizeof(IdxHeader) || seek_file_64(fp, 0ULL) != 0) {
        fclose(fp);
        return -2;
    }

    IdxHeader ih;
    if (fread(&ih, sizeof(IdxHeader), 1, fp) != 1 || memcmp(ih.magic, "WIDX0001", 8) != 0) {
        fclose(fp);
        return -3;
    }
    if (ih.shard_data_bytes != expected_data_bytes || ih.shard_last_prime != expected_last_prime || ih.entry_count == 0ULL) {
        fclose(fp);
        return -4;
    }
    if ((uint64_t)fsz != sizeof(IdxHeader) + ih.entry_count * sizeof(IdxEntry)) {
        fclose(fp);
        return -5;
    }

    IdxEntry *entries = (IdxEntry *)malloc((size_t)ih.entry_count * sizeof(IdxEntry));
    if (!entries) {
        fclose(fp);
        return -6;
    }
    if (fread(entries, sizeof(IdxEntry), (size_t)ih.entry_count, fp) != (size_t)ih.entry_count) {
        free(entries);
        fclose(fp);
        return -7;
    }
    fclose(fp);

    *out_entries = entries;
    *out_count = ih.entry_count;
    return 0;
}

/* Проверяет или автоматически строит индексный файл <shard_path>.idx с шагом 64 КиБ */
EXPORT int64_t ensure_shard_index_c(
    const char *shard_path,
    const char *idx_path,
    uint64_t *out_entry_count,
    int *out_was_rebuilt
) {
    *out_entry_count = 0ULL;
    *out_was_rebuilt = 0;

    ShardFile sfp = shard_open_read(shard_path);
    if (sfp == SHARD_INVALID) return -1;

    int64_t actual_sz = shard_get_size(sfp);
    if (actual_sz < (int64_t)sizeof(ShardHeader) || shard_seek_pos(sfp, 0ULL) != 0) {
        shard_close(sfp);
        return -2;
    }

    ShardHeader hdr;
    if (shard_read_bytes(sfp, &hdr, sizeof(ShardHeader)) != sizeof(ShardHeader) ||
        memcmp(hdr.magic, "WSHD0002", 8) != 0) {
        shard_close(sfp);
        return -3;
    }
    if ((uint64_t)actual_sz != sizeof(ShardHeader) + hdr.data_bytes) {
        shard_close(sfp);
        return -4;
    }

    IdxEntry *existing = NULL;
    uint64_t ex_cnt = 0ULL;
    if (load_shard_index(idx_path, hdr.data_bytes, hdr.last_prime, &existing, &ex_cnt) == 0) {
        free(existing);
        shard_close(sfp);
        *out_entry_count = ex_cnt;
        *out_was_rebuilt = 0;
        return 0;
    }

    const uint64_t STRIDE = 65536ULL;
    uint64_t cap = hdr.data_bytes / STRIDE + 16ULL;
    IdxEntry *entries = (IdxEntry *)malloc((size_t)cap * sizeof(IdxEntry));
    const size_t RBUF_SZ = 8ULL * 1024ULL * 1024ULL;
    uint8_t *buf = (uint8_t *)malloc(RBUF_SZ + 16);
    if (!entries || !buf) {
        free(entries);
        free(buf);
        shard_close(sfp);
        return -5;
    }

    uint64_t cnt = 0ULL;
    uint64_t cur_off = sizeof(ShardHeader);
    uint64_t cur_p   = hdr.min_p_start;
    uint64_t last_idx_off = cur_off;

    entries[cnt].file_offset = cur_off;
    entries[cnt].base_p      = cur_p;
    cnt++;

    enter_c_work();
    int idx_cancelled = 0;
    while (1) {
        if (is_cancel_req()) { idx_cancelled = 1; break; }
        size_t nread = shard_read_bytes(sfp, buf, RBUF_SZ);
        if (nread == 0) break;

        if (buf[nread - 1] == 255) {
            nread += shard_read_bytes(sfp, buf + nread, 2);
        } else if (nread >= 2 && buf[nread - 2] == 255) {
            nread += shard_read_bytes(sfp, buf + nread, 1);
        }

        size_t pos = 0;
        while (pos < nread) {
            if ((cur_off + (uint64_t)pos) - last_idx_off >= STRIDE) {
                if (cnt >= cap) {
                    cap *= 2ULL;
                    IdxEntry *tmp = (IdxEntry *)realloc(entries, (size_t)cap * sizeof(IdxEntry));
                    if (!tmp) {
                        free(entries); free(buf); shard_close(sfp);
                        return -5;
                    }
                    entries = tmp;
                }
                last_idx_off = cur_off + (uint64_t)pos;
                entries[cnt].file_offset = last_idx_off;
                entries[cnt].base_p      = cur_p;
                cnt++;
            }

            uint8_t b = buf[pos++];
            uint64_t hg;
            if (__builtin_expect(b < 255, 1)) {
                hg = b;
            } else {
                hg = (uint64_t)buf[pos] | ((uint64_t)buf[pos + 1] << 8);
                pos += 2;
            }
            cur_p += (hg << 1);
        }

        cur_off += (uint64_t)nread;
    }

    leave_c_work();
    shard_close(sfp);
    free(buf);
    if (idx_cancelled) {
        free(entries);
        return WAVE_ERR_CANCELLED;
    }

    FILE *ifp = open_file_utf8(idx_path, "wb");
    if (!ifp) {
        free(entries);
        return -6;
    }

    IdxHeader ih;
    memset(&ih, 0, sizeof(IdxHeader));
    memcpy(ih.magic, "WIDX0001", 8);
    ih.shard_data_bytes = hdr.data_bytes;
    ih.shard_last_prime = hdr.last_prime;
    ih.entry_count      = cnt;
    ih.stride_bytes     = STRIDE;

    int ok = (fwrite(&ih, sizeof(IdxHeader), 1, ifp) == 1) &&
             (fwrite(entries, sizeof(IdxEntry), (size_t)cnt, ifp) == (size_t)cnt) &&
             (fflush(ifp) == 0);
    fclose(ifp);
    free(entries);

    if (!ok) return -7;
    *out_entry_count = cnt;
    *out_was_rebuilt = 1;
    return 0;
}

static inline size_t encode_half_gap(uint8_t *dst, uint64_t half_gap) {
    if (half_gap < 255ULL) {
        dst[0] = (uint8_t)half_gap;
        return 1;
    } else {
        dst[0] = 255;
        dst[1] = (uint8_t)(half_gap & 0xFFULL);
        dst[2] = (uint8_t)((half_gap >> 8) & 0xFFULL);
        return 3;
    }
}

EXPORT int64_t build_or_append_shard_c(
    const char *filename,
    uint64_t prev_prime_baseline,
    uint64_t target_max_p,
    int n_threads,
    uint64_t *out_total_waves_in_shard,
    uint64_t *out_added_waves,
    uint64_t *out_last_prime,
    uint64_t *out_file_bytes
) {
    if (n_threads < 1) n_threads = 1;
    if ((target_max_p & 1ULL) == 0ULL && target_max_p > 0) target_max_p--;

    ShardHeader hdr;
    FILE *fp = open_file_utf8(filename, "r+b");
    int file_existed = 0;

    if (fp != NULL) {
        int64_t actual_size = get_file_size_64(fp);
        if (actual_size < (int64_t)sizeof(ShardHeader)) {
            fclose(fp);
            return -6;
        }
        if (seek_file_64(fp, 0ULL) != 0 || fread(&hdr, sizeof(ShardHeader), 1, fp) != 1) {
            fclose(fp);
            return -6;
        }
        if (memcmp(hdr.magic, "WSHD0002", 8) != 0) {
            fclose(fp);
            return -6;
        }
        uint64_t expected_size = sizeof(ShardHeader) + hdr.data_bytes;
        if ((uint64_t)actual_size != expected_size) {
            *out_total_waves_in_shard = hdr.wave_count;
            *out_added_waves = 0ULL;
            *out_last_prime = hdr.last_prime;
            *out_file_bytes = (uint64_t)actual_size;
            fclose(fp);
            return -6;
        }
        if (hdr.min_p_start != prev_prime_baseline) {
            fclose(fp);
            return -6;
        }
        file_existed = 1;
    }

    if (!file_existed) {
        fp = open_file_utf8(filename, "w+b");
        if (!fp) return -1;
        memset(&hdr, 0, sizeof(ShardHeader));
        memcpy(hdr.magic, "WSHD0002", 8);
        hdr.min_p_start   = prev_prime_baseline;
        hdr.max_p_covered = prev_prime_baseline;
        hdr.last_prime    = prev_prime_baseline;
        hdr.wave_count    = 0ULL;
        hdr.data_bytes    = 0ULL;
        if (fwrite(&hdr, sizeof(ShardHeader), 1, fp) != 1 || fflush(fp) != 0) {
            fclose(fp);
            return -2;
        }
    }

    if (target_max_p <= hdr.max_p_covered) {
        *out_total_waves_in_shard = hdr.wave_count;
        *out_added_waves = 0ULL;
        *out_last_prime = hdr.last_prime;
        *out_file_bytes = sizeof(ShardHeader) + hdr.data_bytes;
        fclose(fp);
        return 0;
    }

    if (seek_file_64(fp, sizeof(ShardHeader) + hdr.data_bytes) != 0) {
        fclose(fp);
        return -6;
    }

    uint64_t n_rp = 0;
    uint64_t *rp_arr = build_root_primes(target_max_p, &n_rp);
    if (!rp_arr) {
        fclose(fp);
        return -3;
    }

    uint64_t start_odd = hdr.max_p_covered + 2ULL;
    uint64_t prev_p = hdr.last_prime;
    uint64_t added_waves = 0ULL;

    const uint64_t ODD_PER_THREAD = 2ULL * 1024ULL * 1024ULL;
    uint64_t macro_odd = ODD_PER_THREAD * (uint64_t)n_threads;

    uint8_t **t_seg = (uint8_t **)calloc((size_t)n_threads, sizeof(uint8_t *));
    uint8_t **t_out = (uint8_t **)calloc((size_t)n_threads, sizeof(uint8_t *));
    uint64_t *t_bytes   = (uint64_t *)calloc((size_t)n_threads, sizeof(uint64_t));
    uint64_t *t_cnt     = (uint64_t *)calloc((size_t)n_threads, sizeof(uint64_t));
    uint64_t *t_first_p = (uint64_t *)calloc((size_t)n_threads, sizeof(uint64_t));
    uint64_t *t_last_p  = (uint64_t *)calloc((size_t)n_threads, sizeof(uint64_t));

    if (!t_seg || !t_out || !t_bytes || !t_cnt || !t_first_p || !t_last_p) {
        free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);
        fclose(fp);
        return -4;
    }

    for (int t = 0; t < n_threads; t++) {
        t_seg[t] = (uint8_t *)malloc((size_t)ODD_PER_THREAD);
        t_out[t] = (uint8_t *)malloc((size_t)(ODD_PER_THREAD + 4096ULL));
        if (!t_seg[t] || !t_out[t]) {
            for (int k = 0; k <= t; k++) { free(t_seg[k]); free(t_out[k]); }
            free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);
            fclose(fp);
            return -5;
        }
    }

    uint64_t low = start_odd;
    uint64_t bytes_since_hdr_sync = 0ULL;
    int bld_cancelled = 0;
    enter_c_work();

    while (low <= target_max_p) {
        if (is_cancel_req()) { bld_cancelled = 1; break; }
        uint64_t high = low + 2ULL * macro_odd - 2ULL;
        if (high > target_max_p) high = target_max_p;
        uint64_t total_odd = (high - low) / 2ULL + 1ULL;
        uint64_t chunk_odd = (total_odd + (uint64_t)n_threads - 1ULL) / (uint64_t)n_threads;

#ifdef _OPENMP
        #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && total_odd > 50000)
#endif
        {
#ifdef _OPENMP
            int tid = omp_get_thread_num();
#else
            int tid = 0;
#endif
            uint64_t idx_start = (uint64_t)tid * chunk_odd;
            uint64_t idx_end   = idx_start + chunk_odd;
            if (idx_end > total_odd) idx_end = total_odd;

            if (idx_start < idx_end) {
                uint64_t slen  = idx_end - idx_start;
                uint64_t s_low = low + 2ULL * idx_start;
                uint64_t s_high = s_low + 2ULL * slen - 2ULL;

                uint8_t *seg = t_seg[tid];
                uint8_t *out = t_out[tid];
                memset(seg, 1, (size_t)slen);

                for (uint64_t r_i = 0; r_i < n_rp; r_i++) {
                    uint64_t rp = rp_arr[r_i];
                    uint64_t rp2 = rp * rp;
                    if (rp2 > s_high) break;
                    uint64_t st_p = (rp2 > s_low) ? rp2 : s_low;
                    uint64_t rem = st_p % rp;
                    if (rem != 0) st_p += (rp - rem);
                    if ((st_p & 1ULL) == 0) st_p += rp;
                    for (uint64_t k = (st_p - s_low) >> 1; k < slen; k += rp) {
                        seg[k] = 0;
                    }
                }

                uint64_t bpos = 0;
                uint64_t cnt = 0;
                uint64_t first_p = 0;
                uint64_t local_prev = 0;

                for (uint64_t k = 0; k < slen; k++) {
                    if (seg[k]) {
                        uint64_t p = s_low + 2ULL * k;
                        if (cnt == 0) {
                            first_p = p;
                        } else {
                            bpos += encode_half_gap(out + bpos, (p - local_prev) >> 1);
                        }
                        local_prev = p;
                        cnt++;
                    }
                }

                t_cnt[tid]     = cnt;
                t_bytes[tid]   = bpos;
                t_first_p[tid] = first_p;
                t_last_p[tid]  = local_prev;
            } else {
                t_cnt[tid]   = 0;
                t_bytes[tid] = 0;
            }
        }

        uint64_t saved_data_bytes = hdr.data_bytes;
        uint64_t saved_wave_count = hdr.wave_count;
        uint64_t saved_prev_p     = prev_p;
        uint64_t saved_added      = added_waves;
        int write_failed = 0;

        for (int t = 0; t < n_threads; t++) {
            if (t_cnt[t] > 0) {
                uint8_t bridge[4];
                size_t blen = encode_half_gap(bridge, (t_first_p[t] - prev_p) >> 1);
                if (fwrite(bridge, 1, blen, fp) != blen) {
                    write_failed = 1;
                    break;
                }
                if (t_bytes[t] > 0) {
                    size_t written = fwrite(t_out[t], 1, (size_t)t_bytes[t], fp);
                    if (written != (size_t)t_bytes[t]) {
                        write_failed = 1;
                        break;
                    }
                }
                hdr.data_bytes += (uint64_t)blen + t_bytes[t];
                hdr.wave_count += t_cnt[t];
                added_waves    += t_cnt[t];
                prev_p          = t_last_p[t];
            }
        }

        if (!write_failed && (ferror(fp) || fflush(fp) != 0)) {
            write_failed = 1;
        }

        if (write_failed) {
            clearerr(fp);
            hdr.data_bytes = saved_data_bytes;
            hdr.wave_count = saved_wave_count;
            hdr.last_prime = saved_prev_p;
            added_waves    = saved_added;

            uint64_t valid_file_bytes = sizeof(ShardHeader) + hdr.data_bytes;
            truncate_file_64(fp, valid_file_bytes);
            if (seek_file_64(fp, 0ULL) == 0) {
                fwrite(&hdr, sizeof(ShardHeader), 1, fp);
                fflush(fp);
            }
            fclose(fp);

            for (int t = 0; t < n_threads; t++) {
                free(t_seg[t]);
                free(t_out[t]);
            }
            free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);

            *out_total_waves_in_shard = hdr.wave_count;
            *out_added_waves = added_waves;
            *out_last_prime = hdr.last_prime;
            *out_file_bytes = valid_file_bytes;
            return -7;
        }

        hdr.max_p_covered = high;
        hdr.last_prime    = prev_p;
        bytes_since_hdr_sync += (hdr.data_bytes - saved_data_bytes);

        if (bytes_since_hdr_sync >= (256ULL * 1024ULL * 1024ULL) && high < target_max_p) {
            leave_c_work();
    if (seek_file_64(fp, 0ULL) != 0 || fwrite(&hdr, sizeof(ShardHeader), 1, fp) != 1 || fflush(fp) != 0) {
                fclose(fp);
                for (int t = 0; t < n_threads; t++) { free(t_seg[t]); free(t_out[t]); }
                free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);
                return -7;
            }
            if (seek_file_64(fp, sizeof(ShardHeader) + hdr.data_bytes) != 0) {
                fclose(fp);
                for (int t = 0; t < n_threads; t++) { free(t_seg[t]); free(t_out[t]); }
                free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);
                return -7;
            }
            bytes_since_hdr_sync = 0ULL;
        }

        if (high == target_max_p) break;
        low = high + 2ULL;
    }

    if (seek_file_64(fp, 0ULL) != 0 || fwrite(&hdr, sizeof(ShardHeader), 1, fp) != 1 || fflush(fp) != 0) {
        fclose(fp);
        for (int t = 0; t < n_threads; t++) { free(t_seg[t]); free(t_out[t]); }
        free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);
        return -7;
    }

    int64_t final_disk_size = get_file_size_64(fp);
    fclose(fp);

    for (int t = 0; t < n_threads; t++) {
        free(t_seg[t]);
        free(t_out[t]);
    }
    free(rp_arr); free(t_seg); free(t_out); free(t_bytes); free(t_cnt); free(t_first_p); free(t_last_p);

    uint64_t expected_final_bytes = sizeof(ShardHeader) + hdr.data_bytes;
    *out_total_waves_in_shard = hdr.wave_count;
    *out_added_waves = added_waves;
    *out_last_prime = hdr.last_prime;
    *out_file_bytes = (final_disk_size >= 0) ? (uint64_t)final_disk_size : expected_final_bytes;

    if (final_disk_size < 0 || (uint64_t)final_disk_size != expected_final_bytes) {
        return -7;
    }
    return bld_cancelled ? WAVE_ERR_CANCELLED : 0;
}

/* ============================================================================
 * ДВОЙНАЯ БУФЕРИЗАЦИЯ + ИНДЕКСНОЕ ОТСЕЧЕНИЕ ХВОСТА ПРИ ЧТЕНИИ С SSD
 * ============================================================================ */
typedef struct {
    IdxEntry *entries;
    uint64_t  count;
    uint64_t  stop_file_offset;
} LoadedShardIndex;

typedef struct {
    uint8_t *data;
    size_t   nread;
    int      shard_idx;
    uint64_t file_start_off;
    uint64_t chunk_base_p;
    int      is_eof;
} DoubleBufSlot;

typedef struct {
    int                     num_shards;
    const char            **shard_paths;
    const LoadedShardIndex *shard_indices;
    uint64_t                max_base_p;
    size_t                  rbuf_cap;

    DoubleBufSlot slots[2];
    int           head;
    int           tail;
    int           count;
    int           stop_flag;
    int           error_code;

#ifdef _WIN32
    CRITICAL_SECTION   mtx;
    CONDITION_VARIABLE cv_not_full;
    CONDITION_VARIABLE cv_not_empty;
    HANDLE             thread_handle;
#else
    pthread_mutex_t mtx;
    pthread_cond_t  cv_not_full;
    pthread_cond_t  cv_not_empty;
    pthread_t       thread_handle;
#endif
} AsyncShardReader;

static void reader_push_slot(AsyncShardReader *ctx, size_t nread, int shard_idx, uint64_t file_start_off, uint64_t chunk_base_p, int is_eof, int err) {
#ifdef _WIN32
    EnterCriticalSection(&ctx->mtx);
    while (ctx->count == 2 && !ctx->stop_flag) {
        SleepConditionVariableCS(&ctx->cv_not_full, &ctx->mtx, INFINITE);
    }
    if (!ctx->stop_flag || is_eof || err != 0) {
        DoubleBufSlot *s  = &ctx->slots[ctx->head];
        s->nread          = nread;
        s->shard_idx      = shard_idx;
        s->file_start_off = file_start_off;
        s->chunk_base_p   = chunk_base_p;
        s->is_eof         = is_eof;
        if (err != 0) ctx->error_code = err;
        ctx->head = (ctx->head + 1) & 1;
        ctx->count++;
        WakeConditionVariable(&ctx->cv_not_empty);
    }
    LeaveCriticalSection(&ctx->mtx);
#else
    pthread_mutex_lock(&ctx->mtx);
    while (ctx->count == 2 && !ctx->stop_flag) {
        pthread_cond_wait(&ctx->cv_not_full, &ctx->mtx);
    }
    if (!ctx->stop_flag || is_eof || err != 0) {
        DoubleBufSlot *s  = &ctx->slots[ctx->head];
        s->nread          = nread;
        s->shard_idx      = shard_idx;
        s->file_start_off = file_start_off;
        s->chunk_base_p   = chunk_base_p;
        s->is_eof         = is_eof;
        if (err != 0) ctx->error_code = err;
        ctx->head = (ctx->head + 1) & 1;
        ctx->count++;
        pthread_cond_signal(&ctx->cv_not_empty);
    }
    pthread_mutex_unlock(&ctx->mtx);
#endif
}

static int reader_wait_free_slot(AsyncShardReader *ctx, uint8_t **out_buf) {
#ifdef _WIN32
    EnterCriticalSection(&ctx->mtx);
    while (ctx->count == 2 && !ctx->stop_flag) {
        SleepConditionVariableCS(&ctx->cv_not_full, &ctx->mtx, INFINITE);
    }
    int stopped = ctx->stop_flag;
    *out_buf = ctx->slots[ctx->head].data;
    LeaveCriticalSection(&ctx->mtx);
    return stopped;
#else
    pthread_mutex_lock(&ctx->mtx);
    while (ctx->count == 2 && !ctx->stop_flag) {
        pthread_cond_wait(&ctx->cv_not_full, &ctx->mtx);
    }
    int stopped = ctx->stop_flag;
    *out_buf = ctx->slots[ctx->head].data;
    pthread_mutex_unlock(&ctx->mtx);
    return stopped;
#endif
}

static void reader_commit_slot(AsyncShardReader *ctx, size_t nread, int shard_idx, uint64_t file_start_off, uint64_t chunk_base_p, int is_eof, int err) {
#ifdef _WIN32
    EnterCriticalSection(&ctx->mtx);
    DoubleBufSlot *s  = &ctx->slots[ctx->head];
    s->nread          = nread;
    s->shard_idx      = shard_idx;
    s->file_start_off = file_start_off;
    s->chunk_base_p   = chunk_base_p;
    s->is_eof         = is_eof;
    if (err != 0) ctx->error_code = err;
    ctx->head = (ctx->head + 1) & 1;
    ctx->count++;
    WakeConditionVariable(&ctx->cv_not_empty);
    LeaveCriticalSection(&ctx->mtx);
#else
    pthread_mutex_lock(&ctx->mtx);
    DoubleBufSlot *s  = &ctx->slots[ctx->head];
    s->nread          = nread;
    s->shard_idx      = shard_idx;
    s->file_start_off = file_start_off;
    s->chunk_base_p   = chunk_base_p;
    s->is_eof         = is_eof;
    if (err != 0) ctx->error_code = err;
    ctx->head = (ctx->head + 1) & 1;
    ctx->count++;
    pthread_cond_signal(&ctx->cv_not_empty);
    pthread_mutex_unlock(&ctx->mtx);
#endif
}

static void async_reader_worker(AsyncShardReader *ctx) {
    for (int s_idx = 0; s_idx < ctx->num_shards; s_idx++) {
        uint8_t *dst_buf = NULL;
        if (reader_wait_free_slot(ctx, &dst_buf)) {
            break;
        }

        ShardFile fp = shard_open_read(ctx->shard_paths[s_idx]);
        if (fp == SHARD_INVALID) {
            reader_commit_slot(ctx, 0, s_idx, 0, 0, 1, -3);
            return;
        }
        int64_t actual_sz = shard_get_size(fp);
        if (actual_sz < (int64_t)sizeof(ShardHeader) || shard_seek_pos(fp, 0ULL) != 0) {
            shard_close(fp);
            reader_commit_slot(ctx, 0, s_idx, 0, 0, 1, -6);
            return;
        }
        ShardHeader hdr;
        if (shard_read_bytes(fp, &hdr, sizeof(ShardHeader)) != sizeof(ShardHeader) ||
            memcmp(hdr.magic, "WSHD0002", 8) != 0) {
            shard_close(fp);
            reader_commit_slot(ctx, 0, s_idx, 0, 0, 1, -4);
            return;
        }
        if ((uint64_t)actual_sz != sizeof(ShardHeader) + hdr.data_bytes) {
            shard_close(fp);
            reader_commit_slot(ctx, 0, s_idx, 0, 0, 1, -6);
            return;
        }
        if (hdr.min_p_start >= ctx->max_base_p) {
            shard_close(fp);
            break;
        }

        uint64_t cur_off  = sizeof(ShardHeader);
        uint64_t stop_off = (uint64_t)actual_sz;
        const LoadedShardIndex *sidx = (ctx->shard_indices) ? &ctx->shard_indices[s_idx] : NULL;
        if (sidx && sidx->stop_file_offset > cur_off && sidx->stop_file_offset < stop_off) {
            stop_off = sidx->stop_file_offset;
        }

        uint64_t cur_idx_pos = 0ULL;
        int has_valid_idx = (sidx && sidx->entries != NULL && sidx->count > 0ULL &&
                             sidx->entries[0].file_offset == cur_off);

        int first_chunk = 1;
        while (cur_off < stop_off) {
            if (!first_chunk) {
                if (reader_wait_free_slot(ctx, &dst_buf)) {
                    shard_close(fp);
                    goto done;
                }
            }
            uint64_t rem_bytes = stop_off - cur_off;
            size_t to_read = (rem_bytes < (uint64_t)ctx->rbuf_cap) ? (size_t)rem_bytes : ctx->rbuf_cap;
            int idx_aligned = 0;

            /* Выравниваем конец чанка точно по записи .idx (исключает сдвиг и конфликт [255,255,0]) */
            if (has_valid_idx && rem_bytes > (uint64_t)ctx->rbuf_cap) {
                uint64_t limit_off = cur_off + (uint64_t)ctx->rbuf_cap;
                uint64_t lo = cur_idx_pos + 1ULL;
                uint64_t hi = sidx->count;
                while (lo < hi) {
                    uint64_t mid = lo + ((hi - lo) >> 1);
                    if (sidx->entries[mid].file_offset <= limit_off) lo = mid + 1ULL;
                    else hi = mid;
                }
                if (lo > cur_idx_pos + 1ULL) {
                    uint64_t end_idx  = lo - 1ULL;
                    uint64_t next_off = sidx->entries[end_idx].file_offset;
                    if (next_off > cur_off && next_off <= stop_off) {
                        to_read     = (size_t)(next_off - cur_off);
                        cur_idx_pos = end_idx;
                        idx_aligned = 1;
                    }
                }
            }

            size_t nread = shard_read_bytes(fp, dst_buf, to_read);
            if (nread == 0) {
                break;
            }
            if (!idx_aligned && (cur_off + (uint64_t)nread) < stop_off) {
                if (dst_buf[nread - 1] == 255) {
                    nread += shard_read_bytes(fp, dst_buf + nread, 2);
                } else if (nread >= 2 && dst_buf[nread - 2] == 255) {
                    nread += shard_read_bytes(fp, dst_buf + nread, 1);
                }
            }
            reader_commit_slot(ctx, nread, s_idx, cur_off, first_chunk ? hdr.min_p_start : 0ULL, 0, 0);
            cur_off += (uint64_t)nread;
            first_chunk = 0;
        }
        shard_close(fp);
    }
done:
    reader_push_slot(ctx, 0, -1, 0, 0, 1, 0);
}

#ifdef _WIN32
static DWORD WINAPI win_reader_proc(LPVOID arg) {
    async_reader_worker((AsyncShardReader *)arg);
    return 0;
}
#else
static void *posix_reader_proc(void *arg) {
    async_reader_worker((AsyncShardReader *)arg);
    return NULL;
}
#endif

static void async_reader_start(AsyncShardReader *ctx) {
    ctx->head = 0;
    ctx->tail = 0;
    ctx->count = 0;
    ctx->stop_flag = 0;
    ctx->error_code = 0;
#ifdef _WIN32
    InitializeCriticalSection(&ctx->mtx);
    InitializeConditionVariable(&ctx->cv_not_full);
    InitializeConditionVariable(&ctx->cv_not_empty);
    ctx->thread_handle = CreateThread(NULL, 0, win_reader_proc, ctx, 0, NULL);
#else
    pthread_mutex_init(&ctx->mtx, NULL);
    pthread_cond_init(&ctx->cv_not_full, NULL);
    pthread_cond_init(&ctx->cv_not_empty, NULL);
    pthread_create(&ctx->thread_handle, NULL, posix_reader_proc, ctx);
#endif
}

static DoubleBufSlot *async_reader_acquire(AsyncShardReader *ctx) {
#ifdef _WIN32
    EnterCriticalSection(&ctx->mtx);
    while (ctx->count == 0) {
        SleepConditionVariableCS(&ctx->cv_not_empty, &ctx->mtx, INFINITE);
    }
    DoubleBufSlot *s = &ctx->slots[ctx->tail];
    LeaveCriticalSection(&ctx->mtx);
    return s;
#else
    pthread_mutex_lock(&ctx->mtx);
    while (ctx->count == 0) {
        pthread_cond_wait(&ctx->cv_not_empty, &ctx->mtx);
    }
    DoubleBufSlot *s = &ctx->slots[ctx->tail];
    pthread_mutex_unlock(&ctx->mtx);
    return s;
#endif
}

static void async_reader_release(AsyncShardReader *ctx, int request_stop) {
#ifdef _WIN32
    EnterCriticalSection(&ctx->mtx);
    if (request_stop) ctx->stop_flag = 1;
    ctx->tail = (ctx->tail + 1) & 1;
    ctx->count--;
    WakeConditionVariable(&ctx->cv_not_full);
    LeaveCriticalSection(&ctx->mtx);
#else
    pthread_mutex_lock(&ctx->mtx);
    if (request_stop) ctx->stop_flag = 1;
    ctx->tail = (ctx->tail + 1) & 1;
    ctx->count--;
    pthread_cond_signal(&ctx->cv_not_full);
    pthread_mutex_unlock(&ctx->mtx);
#endif
}

static void async_reader_join_and_destroy(AsyncShardReader *ctx) {
#ifdef _WIN32
    EnterCriticalSection(&ctx->mtx);
    ctx->stop_flag = 1;
    WakeConditionVariable(&ctx->cv_not_full);
    LeaveCriticalSection(&ctx->mtx);
    WaitForSingleObject(ctx->thread_handle, INFINITE);
    CloseHandle(ctx->thread_handle);
    DeleteCriticalSection(&ctx->mtx);
#else
    pthread_mutex_lock(&ctx->mtx);
    ctx->stop_flag = 1;
    pthread_cond_signal(&ctx->cv_not_full);
    pthread_mutex_unlock(&ctx->mtx);
    pthread_join(ctx->thread_handle, NULL);
    pthread_mutex_destroy(&ctx->mtx);
    pthread_cond_destroy(&ctx->cv_not_full);
    pthread_cond_destroy(&ctx->cv_not_empty);
#endif
}

/* Бинарный поиск первой записи индекса с file_offset >= target_off */
static uint64_t idx_lower_bound_off(const IdxEntry *entries, uint64_t count, uint64_t target_off) {
    uint64_t lo = 0ULL, hi = count;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (entries[mid].file_offset < target_off) lo = mid + 1ULL;
        else hi = mid;
    }
    return lo;
}

/* Бинарный поиск первой записи индекса с base_p > max_p */
static uint64_t idx_upper_bound_p(const IdxEntry *entries, uint64_t count, uint64_t max_p) {
    uint64_t lo = 0ULL, hi = count;
    while (lo < hi) {
        uint64_t mid = lo + ((hi - lo) >> 1);
        if (entries[mid].base_p <= max_p) lo = mid + 1ULL;
        else hi = mid;
    }
    return lo;
}

/* Маскировка граничных битов в первом и последнем байте Mod-30 окна [eff_start, x_end] */
static void mask_mod30_boundaries(
    uint8_t *win_bits,
    u128 cur_b,
    uint64_t bl,
    u128 b_start_global,
    u128 b_end_global,
    u128 eff_start,
    u128 x_end
) {
    if (bl == 0ULL) return;
    if (cur_b == b_start_global) {
        u128 base_x = u128_mul_u64(u128_lo(cur_b), 30ULL);
        if (u128_hi(cur_b) != 0ULL) {
            u128 hi_p = u128_mul_u64(u128_hi(cur_b), 30ULL);
            base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
        }
        uint8_t mask = 0xFFU;
        for (int b = 0; b < 8; b++) {
            u128 cand = u128_add(base_x, u128_from_u64(R30[b]));
            if (u128_lt(cand, eff_start)) {
                mask &= (uint8_t)~(1U << b);
            }
        }
        win_bits[0] &= mask;
    }
    u128 blk_end_b = u128_add(cur_b, u128_from_u64(bl - 1ULL));
    if (blk_end_b == b_end_global) {
        u128 base_x = u128_mul_u64(u128_lo(blk_end_b), 30ULL);
        if (u128_hi(blk_end_b) != 0ULL) {
            u128 hi_p = u128_mul_u64(u128_hi(blk_end_b), 30ULL);
            base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
        }
        uint8_t mask = 0xFFU;
        for (int b = 0; b < 8; b++) {
            u128 cand = u128_add(base_x, u128_from_u64(R30[b]));
            if (u128_gt(cand, x_end)) {
                mask &= (uint8_t)~(1U << b);
            }
        }
        win_bits[bl - 1ULL] &= mask;
    }
}

/* ============================================================================
 * УРОВЕНЬ 4 (ГИБРИДНЫЙ РЕЖИМ): ГЕНЕРАЦИЯ ХВОСТА ВОЛН (tail_min_p ; max_base_p]
 * НА ЛЕТУ В L2-КЭШЕ (MOD-30, 64 КиБ СЕГМЕНТ + 256-СЛОТОВАЯ КОРЗИНА + AVX2)
 * ============================================================================ */
#define TAIL_SEG_SHIFT    16U
#define TAIL_SEG_BYTES    (1ULL << TAIL_SEG_SHIFT) /* 65 536 байт = 1 966 080 чисел */
#define TAIL_SEG_MASK     ((uint32_t)(TAIL_SEG_BYTES - 1ULL))
#define TAIL_RING_SIZE    256U                     /* Покрывает корневые q <= 16.71 млн (X до 7.8*10^28) */
#define TAIL_RING_MASK    (TAIL_RING_SIZE - 1U)
#define TAIL_MACRO_SEGS   1024ULL                  /* 64 МиБ 30-блоков = ~2.01 млрд чисел на задачу */
#define TAIL_PBUF_CAP     256

static const int8_t MOD30_TO_BIT[30] = {
    -1,  0, -1, -1, -1, -1, -1,  1, -1, -1,
    -1,  2, -1,  3, -1, -1, -1,  4, -1,  5,
    -1, -1, -1,  6, -1, -1, -1, -1, -1,  7
};

/* ============================================================================
 * v5.6: УСКОРЕНИЕ R0 < L + КУСОЧНЫЙ ТЕЙЛОР ПО X0 = 30*B (БЕЗ ДЕЛЕНИЙ И 8 ЛУЧЕЙ)
 * Для p > L = 30*bl на отрезке [X0, X0 + L) не более 1 кратного p.
 * Сдвинутое частное q_mid_p1 = floor(X0 / p_mid) + 1 даёт r0 = qk*pk - X0 in [1, pk];
 * попадание происходит тогда и только тогда, когда r0 < L и (r0 % 30) взаимно просто с 30.
 * ============================================================================ */
#if defined(__SIZEOF_INT128__) && !defined(FORCE_PORTABLE_U128)
#define WAVE_HAS_R0_TAYLOR 1
#define CPU_TAYLOR_HALF_W  491520ULL
#define CPU_TAYLOR_GUARD   16384ULL

static inline uint64_t mulhi_u64_cpu(uint64_t a, uint64_t b) {
    return (uint64_t)(((u128)a * (u128)b) >> 64);
}

static inline uint64_t compute_taylor_s2_sh24_cpu(u128 cur_x, uint64_t p_mid) {
    u128 pm   = (u128)p_mid;
    u128 num1 = cur_x << 24;
    u128 q1   = num1 / pm;
    u128 r1   = num1 - q1 * pm;
    u128 num2 = (q1 << 32) + ((r1 << 32) / pm);
    u128 q2   = num2 / pm;
    u128 r2   = num2 - q2 * pm;
    u128 num3 = (q2 << 32) + ((r2 << 32) / pm);
    return (uint64_t)(num3 / pm);
}

static void compute_r0_taylor_bounds_cpu(
    uint64_t cur_b_hi,
    uint64_t cur_b_lo,
    double   b_double,
    uint64_t bl,
    uint64_t min_p_excl,
    uint64_t p_safe,
    uint64_t p_limit,
    int      allow_multi,
    uint64_t *out_p_quad_min,
    uint64_t *out_p_lin_min,
    uint64_t *out_p_r0_max
) {
    *out_p_quad_min = UINT64_MAX;
    *out_p_lin_min  = UINT64_MAX;
    *out_p_r0_max   = 0ULL;

    if (cur_b_hi >= (1ULL << 58) || bl == 0ULL || bl > (UINT64_MAX / 30ULL)) return;
    u128 cur_x0 = u128_make(cur_b_hi, cur_b_lo) * (u128)30ULL;
    if (cur_x0 >= ((u128)1ULL << 104)) return;

    uint64_t p_max = (p_safe < p_limit) ? p_safe : p_limit;
    if (p_max > (1ULL << 50)) p_max = (1ULL << 50);

    uint64_t L_span = bl * 30ULL;
    uint64_t geo_min = allow_multi ? (bl * 5ULL + 1ULL) : (L_span + 1ULL);
    if (geo_min <= min_p_excl) geo_min = min_p_excl + 1ULL;
    if (geo_min < 2000000ULL)  geo_min = 2000000ULL;
    if (geo_min >= p_max) return;

    double x0_dbl  = b_double * 30.0;
    double hw      = (double)CPU_TAYLOR_HALF_W;
    double p_q_lim = x0_dbl / 1.8e19;

    /* Квадратичный Тейлор (SH=24): ошибка < 0.25, S2 < 0.85*2^64, |d*S1| < 10^18 */
    double p_q1 = pow(x0_dbl * hw * hw * hw / 0.25, 0.25);
    double p_q2 = cbrt(x0_dbl * 16777216.0 / 0.85);
    double p_q3 = sqrt(hw * x0_dbl * 16777216.0 / 1e18);
    double pq_d = (double)geo_min;
    if (p_q_lim > pq_d) pq_d = p_q_lim;
    if (p_q1 > pq_d)    pq_d = p_q1;
    if (p_q2 > pq_d)    pq_d = p_q2;
    if (p_q3 > pq_d)    pq_d = p_q3;
    uint64_t p_quad_min = (uint64_t)pq_d + 4096ULL;
    if (p_quad_min < geo_min) p_quad_min = geo_min;

    /* Линейный Тейлор (SH=32): ошибка < 0.25, X0 < 2^96, |d*S1| < 10^18 */
    uint64_t p_lin_min = UINT64_MAX;
    if (cur_x0 < ((u128)1ULL << 96)) {
        double p_l1 = cbrt(x0_dbl * hw * hw / 0.25);
        double p_l2 = sqrt(hw * x0_dbl * 4294967296.0 / 1e18);
        double pl_d = (double)geo_min;
        if (p_q_lim > pl_d) pl_d = p_q_lim;
        if (p_l1 > pl_d)    pl_d = p_l1;
        if (p_l2 > pl_d)    pl_d = p_l2;
        p_lin_min = (uint64_t)pl_d + 4096ULL;
        if (p_lin_min < p_quad_min) p_lin_min = p_quad_min;
    }

    if (p_quad_min < p_max) {
        *out_p_quad_min = p_quad_min;
        *out_p_lin_min  = p_lin_min;
        *out_p_r0_max   = p_max;
    }
}

/* Ускоренная обработка дельта-чанка одиночного блока через R0 < L + кусочный Тейлор по X0 */
static void sieve_chunk_r0_taylor_mod30(
    const uint8_t **io_p_cur,
    const uint8_t *p_end,
    uint64_t *io_p,
    uint8_t *win_bits,
    const BlockCrtFilterL1 *crt,
    uint64_t cur_b_hi,
    uint64_t cur_b_lo,
    uint64_t bl,
    uint64_t p_lin_min,
    uint64_t p_r0_max,
    HitPrefetchRing *hring,
    uint64_t *io_waves,
    uint64_t *io_act_long,
    uint64_t *io_sleep
) {
    const uint8_t *p_cur = *io_p_cur;
    uint64_t p = *io_p;
    uint64_t l_waves = 0ULL, l_act = 0ULL;

    const u128 cur_x0    = u128_make(cur_b_hi, cur_b_lo) * (u128)30ULL;
    const uint64_t x0_lo = (uint64_t)cur_x0;
    const uint64_t L_sp  = bl * 30ULL;
    const u128 X_SH24    = cur_x0 << 24;
    const u128 X_SH32    = (cur_x0 < ((u128)1ULL << 96)) ? (cur_x0 << 32) : (u128)0;

    uint64_t p_mid = 0ULL, p_lim = 0ULL;
    uint64_t q_mid_p1 = 0ULL, f_mid = 0ULL, S1 = 0ULL, S2 = 0ULL;
    int mode_lin = 0;

    while (p_cur + 12 <= p_end) {
        if (__builtin_expect(p >= p_lim, 0)) {
            if (p >= p_r0_max) break;
            p_mid = p + CPU_TAYLOR_HALF_W;
            p_lim = p_mid + CPU_TAYLOR_HALF_W - CPU_TAYLOR_GUARD;
            u128 pm = (u128)p_mid;
            u128 qm = cur_x0 / pm;
            u128 rm = cur_x0 - qm * pm;
            q_mid_p1 = (uint64_t)qm + 1ULL;
            if (p >= p_lin_min) {
                mode_lin = 1;
                f_mid    = (uint64_t)((rm << 32) / pm);
                S1       = (uint64_t)(X_SH32 / (pm * pm));
                S2       = 0ULL;
            } else {
                mode_lin = 0;
                f_mid    = (uint64_t)((rm << 24) / pm);
                S1       = (uint64_t)(X_SH24 / (pm * pm));
                S2       = compute_taylor_s2_sh24_cpu(cur_x0, p_mid);
            }
        }

        const uint8_t *save_cur = p_cur;
        uint64_t save_p = p;
        uint64_t pv[4];
        for (int k = 0; k < 4; k++) {
            uint8_t b_raw = *p_cur++;
            if (__builtin_expect(b_raw < 255, 1)) {
                p += ((uint64_t)b_raw << 1);
            } else {
                uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                p_cur += 2;
                p += (hg << 1);
            }
            pv[k] = p;
        }
        if (__builtin_expect(pv[3] > p_r0_max, 0)) {
            p_cur = save_cur;
            p     = save_p;
            break;
        }

        __builtin_prefetch(p_cur + 256, 0, 1);
        l_waves += 4ULL;

        if (mode_lin) {
            for (int k = 0; k < 4; k++) {
                uint64_t pk  = pv[k];
                int64_t  d   = (int64_t)(pk - p_mid);
                int64_t  num = (int64_t)f_mid - d * (int64_t)S1;
                uint64_t qk  = q_mid_p1 + (uint64_t)(num >> 32);
                int64_t  r0  = (int64_t)(qk * pk - x0_lo);
                if (r0 <= 0) r0 += (int64_t)pk;
                else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
                if (__builtin_expect((uint64_t)r0 < L_sp, 0)) {
                    uint64_t r = (uint64_t)r0;
                    if (r & 1ULL) {
                        uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                        int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                        if (ray >= 0) {
                            l_act++;
                            hit_ring_push_crt(hring, win_bits, crt, j, (uint8_t)(1U << ray));
                        }
                    }
                }
            }
        } else {
            for (int k = 0; k < 4; k++) {
                uint64_t pk   = pv[k];
                int64_t  d    = (int64_t)(pk - p_mid);
                uint64_t quad = mulhi_u64_cpu((uint64_t)(d * d), S2);
                int64_t  num  = (int64_t)f_mid - d * (int64_t)S1 + (int64_t)quad;
                uint64_t qk   = q_mid_p1 + (uint64_t)(num >> 24);
                int64_t  r0   = (int64_t)(qk * pk - x0_lo);
                if (r0 <= 0) r0 += (int64_t)pk;
                else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
                if (__builtin_expect((uint64_t)r0 < L_sp, 0)) {
                    uint64_t r = (uint64_t)r0;
                    if (r & 1ULL) {
                        uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                        int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                        if (ray >= 0) {
                            l_act++;
                            hit_ring_push_crt(hring, win_bits, crt, j, (uint8_t)(1U << ray));
                        }
                    }
                }
            }
        }
    }

    *io_p_cur    = p_cur;
    *io_p        = p;
    *io_waves   += l_waves;
    *io_act_long += l_act;
    *io_sleep   += (l_waves << 3) - l_act;
}

/* Пакетный R0 < L + Тейлор для CPU L4 (sieve_tail_on_the_fly_mod30, до 256 простых за 1 расчёт) */
static int process_tail_batch_r0_taylor_mod30(
    const uint64_t *p_buf,
    int cnt,
    uint8_t *win_bits,
    uint64_t cur_b_hi,
    uint64_t cur_b_lo,
    uint64_t bl,
    uint64_t p_lin_min,
    HitPrefetchRing *hring,
    uint64_t *l_waves,
    uint64_t *l_act_long,
    uint64_t *l_sleep
) {
    const u128 cur_x0    = u128_make(cur_b_hi, cur_b_lo) * (u128)30ULL;
    const uint64_t x0_lo = (uint64_t)cur_x0;
    const uint64_t L_sp  = bl * 30ULL;
    uint64_t p_mid       = (p_buf[0] + p_buf[cnt - 1]) >> 1;
    if (p_buf[cnt - 1] - p_buf[0] > 2ULL * CPU_TAYLOR_HALF_W) return 0;

    u128 pm = (u128)p_mid;
    u128 qm = cur_x0 / pm;
    u128 rm = cur_x0 - qm * pm;
    uint64_t q_mid_p1 = (uint64_t)qm + 1ULL;
    uint64_t l_act = 0ULL;

    if (p_buf[0] >= p_lin_min && cur_x0 < ((u128)1ULL << 96)) {
        uint64_t f_mid = (uint64_t)((rm << 32) / pm);
        uint64_t S1    = (uint64_t)((cur_x0 << 32) / (pm * pm));
        for (int k = 0; k < cnt; k++) {
            uint64_t pk  = p_buf[k];
            int64_t  d   = (int64_t)(pk - p_mid);
            int64_t  num = (int64_t)f_mid - d * (int64_t)S1;
            uint64_t qk  = q_mid_p1 + (uint64_t)(num >> 32);
            int64_t  r0  = (int64_t)(qk * pk - x0_lo);
            if (r0 <= 0) r0 += (int64_t)pk;
            else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
            if (__builtin_expect((uint64_t)r0 < L_sp, 0)) {
                uint64_t r = (uint64_t)r0;
                if (r & 1ULL) {
                    uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                    int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                    if (ray >= 0) {
                        l_act++;
                        hit_ring_push(hring, win_bits, j, (uint8_t)(1U << ray));
                    }
                }
            }
        }
    } else {
        uint64_t f_mid = (uint64_t)((rm << 24) / pm);
        uint64_t S1    = (uint64_t)((cur_x0 << 24) / (pm * pm));
        uint64_t S2    = compute_taylor_s2_sh24_cpu(cur_x0, p_mid);
        for (int k = 0; k < cnt; k++) {
            uint64_t pk   = p_buf[k];
            int64_t  d    = (int64_t)(pk - p_mid);
            uint64_t quad = mulhi_u64_cpu((uint64_t)(d * d), S2);
            int64_t  num  = (int64_t)f_mid - d * (int64_t)S1 + (int64_t)quad;
            uint64_t qk   = q_mid_p1 + (uint64_t)(num >> 24);
            int64_t  r0   = (int64_t)(qk * pk - x0_lo);
            if (r0 <= 0) r0 += (int64_t)pk;
            else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
            if (__builtin_expect((uint64_t)r0 < L_sp, 0)) {
                uint64_t r = (uint64_t)r0;
                if (r & 1ULL) {
                    uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                    int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                    if (ray >= 0) {
                        l_act++;
                        hit_ring_push(hring, win_bits, j, (uint8_t)(1U << ray));
                    }
                }
            }
        }
    }

    *l_waves    += (uint64_t)cnt;
    *l_act_long += l_act;
    *l_sleep    += ((uint64_t)cnt << 3) - l_act;
    return cnt;
}
#else
#define WAVE_HAS_R0_TAYLOR 0
#endif

#if WAVE_X86_RUNTIME_DISPATCH
__attribute__((target("avx2")))
static int process_tail_batch_mod30_avx2(
    const uint64_t *p_buf,
    const uint32_t *m_buf,
    int cnt,
    uint8_t *win_bits,
    uint64_t cur_b_lo,
    double b_double,
    uint64_t bl,
    HitPrefetchRing *hring,
    uint64_t *l_waves,
    uint64_t *l_act_long,
    uint64_t *l_sleep
) {
    __m256d vb = _mm256_set1_pd(b_double);
    int limit4 = cnt & ~3;

    __m256d vp0 = _mm256_set_pd(
        (double)(int64_t)p_buf[3], (double)(int64_t)p_buf[2],
        (double)(int64_t)p_buf[1], (double)(int64_t)p_buf[0]
    );
    __m256d vq_curr = _mm256_div_pd(vb, vp0);

    for (int base = 0; base < limit4; base += 4) {
        __m256d vq_next = _mm256_setzero_pd();
        if (__builtin_expect(base + 4 < limit4, 1)) {
            __m256d vpn = _mm256_set_pd(
                (double)(int64_t)p_buf[base + 7], (double)(int64_t)p_buf[base + 6],
                (double)(int64_t)p_buf[base + 5], (double)(int64_t)p_buf[base + 4]
            );
            vq_next = _mm256_div_pd(vb, vpn);
        }

        double qd[4] __attribute__((aligned(32)));
        _mm256_store_pd(qd, vq_curr);
        *l_waves += 4ULL;

        for (int k = 0; k < 4; k++) {
            uint64_t pk = p_buf[base + k];
            uint64_t qk = (uint64_t)(int64_t)qd[k];
            int64_t  rk = (int64_t)(cur_b_lo - qk * pk);
            if (rk < 0) rk += (int64_t)pk;
            else if ((uint64_t)rk >= pk) rk -= (int64_t)pk;
            uint64_t rem = (uint64_t)rk;

            uint64_t u0  = (rem == 0ULL) ? 0ULL : (pk - rem);
            uint64_t c30 = (uint64_t)C30_LUT[m_buf[base + k]];
            uint64_t neg_inv30 = ((c30 * pk - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

            uint64_t d2 = neg_inv30 << 1; if (d2 >= pk) d2 -= pk;
            uint64_t d4 = d2 << 1;        if (d4 >= pk) d4 -= pk;
            uint64_t d6 = d4 + d2;        if (d6 >= pk) d6 -= pk;

            uint64_t j0 = u0 + neg_inv30; if (j0 >= pk) j0 -= pk;
            uint64_t j1 = j0 + d6;        if (j1 >= pk) j1 -= pk;
            uint64_t j2 = j1 + d4;        if (j2 >= pk) j2 -= pk;
            uint64_t j3 = j2 + d2;        if (j3 >= pk) j3 -= pk;

            uint64_t s2  = u0 << 1; if (s2 >= pk) s2 -= pk;
            uint64_t sym = (s2 == 0ULL) ? (pk - 1ULL) : (s2 - 1ULL);
            uint64_t j4 = (sym >= j3) ? (sym - j3) : (pk + sym - j3);
            uint64_t j5 = (sym >= j2) ? (sym - j2) : (pk + sym - j2);
            uint64_t j6 = (sym >= j1) ? (sym - j1) : (pk + sym - j1);
            uint64_t j7 = (sym >= j0) ? (sym - j0) : (pk + sym - j0);

            uint64_t any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |
                                (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;
            if (__builtin_expect(any_hit == 0ULL, 1)) {
                *l_sleep += 8ULL;
            } else {
                uint64_t h0 = (j0 < bl), h1 = (j1 < bl), h2 = (j2 < bl), h3 = (j3 < bl);
                uint64_t h4 = (j4 < bl), h5 = (j5 < bl), h6 = (j6 < bl), h7 = (j7 < bl);
                uint64_t hits = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
                *l_act_long += hits;
                *l_sleep    += 8ULL - hits;
                if (h0) hit_ring_push(hring, win_bits, j0, 0x01U);
                if (h1) hit_ring_push(hring, win_bits, j1, 0x02U);
                if (h2) hit_ring_push(hring, win_bits, j2, 0x04U);
                if (h3) hit_ring_push(hring, win_bits, j3, 0x08U);
                if (h4) hit_ring_push(hring, win_bits, j4, 0x10U);
                if (h5) hit_ring_push(hring, win_bits, j5, 0x20U);
                if (h6) hit_ring_push(hring, win_bits, j6, 0x40U);
                if (h7) hit_ring_push(hring, win_bits, j7, 0x80U);
            }
        }
        vq_curr = vq_next;
    }
    return limit4;
}
#endif

static inline void process_tail_batch_mod30(
    const uint64_t *p_buf,
    const uint32_t *m_buf,
    int cnt,
    uint8_t *win_bits,
    uint64_t cur_b_hi,
    uint64_t cur_b_lo,
    double b_double,
    uint64_t bl,
    uint64_t p_safe,
    uint64_t p_avx_min,
    uint64_t p_avx_max,
    uint64_t p_r0_quad_min,
    uint64_t p_r0_lin_min,
    uint64_t p_r0_max,
    HitPrefetchRing *hring,
    uint64_t *l_waves,
    uint64_t *l_short,
    uint64_t *l_act_long,
    uint64_t *l_sleep
) {
    int idx = 0;

#if WAVE_HAS_R0_TAYLOR
    if (__builtin_expect(cnt >= 1 && p_buf[0] >= p_r0_quad_min && p_buf[cnt - 1] <= p_r0_max, 1)) {
        idx = process_tail_batch_r0_taylor_mod30(
            p_buf, cnt, win_bits, cur_b_hi, cur_b_lo, bl, p_r0_lin_min, hring, l_waves, l_act_long, l_sleep
        );
    }
#else
    (void)p_r0_quad_min; (void)p_r0_lin_min; (void)p_r0_max;
#endif

#if WAVE_X86_RUNTIME_DISPATCH
    if (__builtin_expect(idx == 0 && cpu_has_avx2() && cnt >= 4 && p_buf[0] >= p_avx_min && p_buf[cnt - 1] <= p_avx_max, 1)) {
        idx = process_tail_batch_mod30_avx2(
            p_buf, m_buf, cnt, win_bits, cur_b_lo, b_double, bl, hring, l_waves, l_act_long, l_sleep
        );
    }
#else
    (void)b_double; (void)p_avx_min; (void)p_avx_max;
#endif

    for (; idx < cnt; idx++) {
        uint64_t p = p_buf[idx];
        uint32_t p_mod30 = m_buf[idx];
        (*l_waves)++;

        uint64_t rem = mod128_u64_hw(cur_b_hi, cur_b_lo, p);
        uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);

        uint64_t c30       = (uint64_t)C30_LUT[p_mod30];
        uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

        uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
        uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
        uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;

        uint64_t j0 = u0 + neg_inv30; if (j0 >= p) j0 -= p;
        uint64_t j1 = j0 + d6;        if (j1 >= p) j1 -= p;
        uint64_t j2 = j1 + d4;        if (j2 >= p) j2 -= p;
        uint64_t j3 = j2 + d2;        if (j3 >= p) j3 -= p;

        uint64_t s2  = u0 << 1; if (s2 >= p) s2 -= p;
        uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
        uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
        uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
        uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
        uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);

        if (__builtin_expect(p <= p_safe && p > bl, 1)) {
            uint64_t any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |
                                (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;
            if (__builtin_expect(any_hit == 0ULL, 1)) {
                *l_sleep += 8ULL;
            } else {
                uint64_t h0 = (j0 < bl), h1 = (j1 < bl), h2 = (j2 < bl), h3 = (j3 < bl);
                uint64_t h4 = (j4 < bl), h5 = (j5 < bl), h6 = (j6 < bl), h7 = (j7 < bl);
                uint64_t hits = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
                *l_act_long += hits;
                *l_sleep    += 8ULL - hits;
                if (h0) hit_ring_push(hring, win_bits, j0, 0x01U);
                if (h1) hit_ring_push(hring, win_bits, j1, 0x02U);
                if (h2) hit_ring_push(hring, win_bits, j2, 0x04U);
                if (h3) hit_ring_push(hring, win_bits, j3, 0x08U);
                if (h4) hit_ring_push(hring, win_bits, j4, 0x10U);
                if (h5) hit_ring_push(hring, win_bits, j5, 0x20U);
                if (h6) hit_ring_push(hring, win_bits, j6, 0x40U);
                if (h7) hit_ring_push(hring, win_bits, j7, 0x80U);
            }
        } else if (p <= p_safe) {
            (*l_short)++;
            for (uint64_t j = j0; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x01U);
            for (uint64_t j = j1; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x02U);
            for (uint64_t j = j2; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x04U);
            for (uint64_t j = j3; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x08U);
            for (uint64_t j = j4; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x10U);
            for (uint64_t j = j5; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x20U);
            for (uint64_t j = j6; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x40U);
            for (uint64_t j = j7; j < bl; j += p) hit_ring_push(hring, win_bits, j, 0x80U);
        } else {
            int is_short = (p <= bl);
            if (is_short) (*l_short)++;

            u128 p2 = u128_mul_u64(p, p);
            u128 base_x = u128_mul_u64(cur_b_lo, 30ULL);
            if (cur_b_hi != 0ULL) {
                u128 hi_p = u128_mul_u64(cur_b_hi, 30ULL);
                base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
            }

            uint64_t js[8] = { j0, j1, j2, j3, j4, j5, j6, j7 };
            for (int ray = 0; ray < 8; ray++) {
                uint64_t j = js[ray];
                uint8_t mask = (uint8_t)(1U << ray);
                while (j < bl) {
                    u128 cand = u128_add(base_x, u128_add(u128_mul_u64(j, 30ULL), u128_from_u64(R30[ray])));
                    if (!u128_lt(cand, p2)) break;
                    j += p;
                }
                if (j < bl) {
                    if (!is_short) (*l_act_long)++;
                    for (; j < bl; j += p) hit_ring_push(hring, win_bits, j, mask);
                } else {
                    if (!is_short) (*l_sleep)++;
                }
            }
        }
    }
}

static int64_t sieve_tail_on_the_fly_mod30(
    uint8_t *win_bits,
    uint64_t cur_b_hi,
    uint64_t cur_b_lo,
    double b_double,
    uint64_t bl,
    uint64_t p_safe,
    uint64_t p_avx_min,
    uint64_t p_avx_max,
    uint64_t tail_min_p,
    uint64_t max_base_p,
    int n_threads,
    uint64_t block_idx,
    uint64_t total_blocks_est,
    uint64_t waves_before_tail,
    SieveProgressCb progress_cb,
    uint64_t *out_waves,
    uint64_t *out_short,
    uint64_t *out_act_long,
    uint64_t *out_sleep
) {
    *out_waves = *out_short = *out_act_long = *out_sleep = 0ULL;
    uint64_t p_lo = tail_min_p + 1ULL;
    if (p_lo < 7ULL) p_lo = 7ULL;
    uint64_t p_hi = max_base_p;
    if (p_lo > p_hi) return 0;

    uint64_t n_rp = 0ULL;
    uint64_t *rp_arr = build_root_primes(p_hi, &n_rp);
    if (!rp_arr) return -1;

    uint64_t root_max = (n_rp > 0ULL) ? rp_arr[n_rp - 1ULL] : 0ULL;
    if (root_max > (uint64_t)(TAIL_RING_SIZE - 1U) * TAIL_SEG_BYTES) {
        free(rp_arr);
        return -8;
    }

    int use_tpl = (p_lo > 19ULL) ? 1 : 0;
    uint64_t min_sm_q = use_tpl ? 23ULL : 7ULL;

    /* Предпросчитанный шаблон Mod-30 для {7, 11, 13, 17, 19} длиной 323 323 байта (+ 64 КиБ хвост для 1 memcpy) */
    const uint64_t TPL_LEN = 323323ULL;
    uint8_t *tpl = NULL;
    if (use_tpl) {
        tpl = (uint8_t *)malloc((size_t)(TPL_LEN + TAIL_SEG_BYTES));
        if (!tpl) {
            free(rp_arr);
            return -1;
        }
        memset(tpl, 0xFF, (size_t)TPL_LEN);
        static const uint64_t TPL_P[5] = { 7ULL, 11ULL, 13ULL, 17ULL, 19ULL };
        for (int pi = 0; pi < 5; pi++) {
            uint64_t q = TPL_P[pi];
            uint64_t c30 = (uint64_t)C30_LUT[q % 30ULL];
            uint64_t ninv = ((c30 * q - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
            uint64_t d2 = ninv << 1; if (d2 >= q) d2 -= q;
            uint64_t d4 = d2 << 1;   if (d4 >= q) d4 -= q;
            uint64_t d6 = d4 + d2;   if (d6 >= q) d6 -= q;
            uint64_t j0 = ninv;
            uint64_t j1 = j0 + d6; if (j1 >= q) j1 -= q;
            uint64_t j2 = j1 + d4; if (j2 >= q) j2 -= q;
            uint64_t j3 = j2 + d2; if (j3 >= q) j3 -= q;
            uint64_t j4 = j3 + d4; if (j4 >= q) j4 -= q;
            uint64_t j5 = j4 + d2; if (j5 >= q) j5 -= q;
            uint64_t j6 = j5 + d4; if (j6 >= q) j6 -= q;
            uint64_t j7 = j6 + d6; if (j7 >= q) j7 -= q;
            for (uint64_t j = j0; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x01U;
            for (uint64_t j = j1; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x02U;
            for (uint64_t j = j2; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x04U;
            for (uint64_t j = j3; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x08U;
            for (uint64_t j = j4; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x10U;
            for (uint64_t j = j5; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x20U;
            for (uint64_t j = j6; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x40U;
            for (uint64_t j = j7; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x80U;
        }
        memcpy(tpl + TPL_LEN, tpl, (size_t)TAIL_SEG_BYTES);
    }

    uint8_t BIT64_OFF30[64];
    uint8_t BIT64_MOD30[64];
    for (int i = 0; i < 64; i++) {
        BIT64_OFF30[i] = (uint8_t)((i >> 3) * 30 + (int)R30[i & 7]);
        BIT64_MOD30[i] = (uint8_t)R30[i & 7];
    }

    /* Делим корневые простые на малые (<= 65 536) и корзиночные (> 65 536) */
    uint64_t n_sm = 0ULL, n_lg = 0ULL;
    for (uint64_t i = 0ULL; i < n_rp; i++) {
        uint64_t q = rp_arr[i];
        if (q < min_sm_q) continue;
        if (q <= TAIL_SEG_BYTES) n_sm++;
        else n_lg++;
    }

    uint32_t *sm_q   = (uint32_t *)malloc((size_t)(n_sm > 0 ? n_sm : 1) * sizeof(uint32_t));
    uint32_t *sm_inv = (uint32_t *)malloc((size_t)(n_sm > 0 ? n_sm : 1) * sizeof(uint32_t));
    uint32_t *sm_d2  = (uint32_t *)malloc((size_t)(n_sm > 0 ? n_sm : 1) * sizeof(uint32_t));
    uint32_t *sm_d4  = (uint32_t *)malloc((size_t)(n_sm > 0 ? n_sm : 1) * sizeof(uint32_t));
    uint32_t *sm_d6  = (uint32_t *)malloc((size_t)(n_sm > 0 ? n_sm : 1) * sizeof(uint32_t));
    uint32_t *lg_q   = (uint32_t *)malloc((size_t)(n_lg > 0 ? n_lg : 1) * sizeof(uint32_t));
    if (!sm_q || !sm_inv || !sm_d2 || !sm_d4 || !sm_d6 || !lg_q) {
        free(sm_q); free(sm_inv); free(sm_d2); free(sm_d4); free(sm_d6); free(lg_q); free(rp_arr); free(tpl);
        return -1;
    }

    uint64_t ism = 0ULL, ilg = 0ULL;
    for (uint64_t i = 0ULL; i < n_rp; i++) {
        uint64_t q = rp_arr[i];
        if (q < min_sm_q) continue;
        if (q <= TAIL_SEG_BYTES) {
            uint32_t q32  = (uint32_t)q;
            uint32_t c30  = (uint32_t)C30_LUT[q % 30ULL];
            uint32_t ninv = (uint32_t)(((uint64_t)c30 * q - 1ULL) / 30ULL);
            uint32_t d2   = ninv << 1; if (d2 >= q32) d2 -= q32;
            uint32_t d4   = d2 << 1;   if (d4 >= q32) d4 -= q32;
            uint32_t d6   = d4 + d2;   if (d6 >= q32) d6 -= q32;
            sm_q[ism]   = q32;
            sm_inv[ism] = ninv;
            sm_d2[ism]  = d2;
            sm_d4[ism]  = d4;
            sm_d6[ism]  = d6;
            ism++;
        } else {
            lg_q[ilg++] = (uint32_t)q;
        }
    }

    uint64_t n_sm_4x = 0ULL;
    while (n_sm_4x < n_sm && sm_q[n_sm_4x] <= 4096U) n_sm_4x++;
    uint64_t n_sm_2x = n_sm_4x;
    while (n_sm_2x < n_sm && sm_q[n_sm_2x] <= 32768U) n_sm_2x++;

    uint64_t t_r0_quad_min = UINT64_MAX, t_r0_lin_min = UINT64_MAX, t_r0_max = 0ULL;
#if WAVE_HAS_R0_TAYLOR
    compute_r0_taylor_bounds_cpu(
        cur_b_hi, cur_b_lo, b_double, bl, tail_min_p, p_safe, p_hi, 0,
        &t_r0_quad_min, &t_r0_lin_min, &t_r0_max
    );
#endif
    uint64_t tb_start   = p_lo / 30ULL;
    uint64_t tb_end     = p_hi / 30ULL;
    uint64_t total_tb   = tb_end - tb_start + 1ULL;
    uint64_t macro_tb   = TAIL_MACRO_SEGS * TAIL_SEG_BYTES;
    uint64_t num_macro  = (total_tb + macro_tb - 1ULL) / macro_tb;

    uint64_t t_waves = 0ULL, t_short = 0ULL, t_act = 0ULL, t_sleep = 0ULL;
    uint64_t chunks_done = 0ULL;
    uint64_t waves_live  = 0ULL;
    int alloc_err = 0;

#ifdef _OPENMP
    double t_tail_start = omp_get_wtime();
    double t_last_rep   = t_tail_start;
    if (progress_cb) {
        printf("\n[Tail blk.%llu] On-the-fly sieving (%llu ; %llu] ...\n",
               (unsigned long long)block_idx, (unsigned long long)tail_min_p, (unsigned long long)p_hi);
        fflush(stdout);
    }
    #pragma omp parallel num_threads(n_threads) if(n_threads > 1 && num_macro > 1)
#else
    (void)n_threads; (void)block_idx; (void)total_blocks_est; (void)waves_before_tail; (void)progress_cb;
    (void)chunks_done; (void)waves_live;
#endif
    {
        uint8_t  *seg    = (uint8_t  *)malloc((size_t)(TAIL_SEG_BYTES + 8ULL));
        uint32_t *sm_off = (uint32_t *)malloc((size_t)(n_sm > 0 ? n_sm * 8ULL : 8ULL) * sizeof(uint32_t));

        BucketBlock *ring[TAIL_RING_SIZE];
        memset(ring, 0, sizeof(ring));
        BucketPool bpool;
        bpool.slabs     = NULL;
        bpool.free_list = NULL;

        HitPrefetchRing hring;
        hring.head  = 0U;
        hring.count = 0U;

        uint64_t p_buf[TAIL_PBUF_CAP];
        uint32_t m_buf[TAIL_PBUF_CAP];
        int p_cnt = 0;

        uint64_t l_waves = 0ULL, l_short = 0ULL, l_act_long = 0ULL, l_sleep = 0ULL;
        uint64_t prev_l_waves = 0ULL;

        if (!seg || !sm_off) {
#ifdef _OPENMP
            #pragma omp atomic write
#endif
            alloc_err = 1;
        } else {
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int64_t m_idx = 0; m_idx < (int64_t)num_macro; m_idx++) {
                if (__builtin_expect(is_cancel_req(), 0)) continue;
                uint64_t strip_b   = tb_start + (uint64_t)m_idx * macro_tb;
                uint64_t strip_len = (tb_end - strip_b) + 1ULL;
                if (strip_len > macro_tb) strip_len = macro_tb;
                uint64_t strip_segs = (strip_len + TAIL_SEG_BYTES - 1ULL) >> TAIL_SEG_SHIFT;

                /* 1. Инициализация смещений малых корневых простых (<= 65 536) на макро-полосу */
                for (uint64_t i = 0ULL; i < n_sm; i++) {
                    uint32_t q    = sm_q[i];
                    uint32_t rem  = (uint32_t)(strip_b % (uint64_t)q);
                    uint32_t u0   = (rem == 0U) ? 0U : (q - rem);
                    uint32_t j0 = u0 + sm_inv[i]; if (j0 >= q) j0 -= q;
                    uint32_t j1 = j0 + sm_d6[i];  if (j1 >= q) j1 -= q;
                    uint32_t j2 = j1 + sm_d4[i];  if (j2 >= q) j2 -= q;
                    uint32_t j3 = j2 + sm_d2[i];  if (j3 >= q) j3 -= q;
                    uint32_t j4 = j3 + sm_d4[i];  if (j4 >= q) j4 -= q;
                    uint32_t j5 = j4 + sm_d2[i];  if (j5 >= q) j5 -= q;
                    uint32_t j6 = j5 + sm_d4[i];  if (j6 >= q) j6 -= q;
                    uint32_t j7 = j6 + sm_d6[i];  if (j7 >= q) j7 -= q;
                    uint32_t *dst = &sm_off[i << 3];
                    dst[0] = j0; dst[1] = j1; dst[2] = j2; dst[3] = j3;
                    dst[4] = j4; dst[5] = j5; dst[6] = j6; dst[7] = j7;
                }

                /* 2. Раскладка первых ударов крупных корневых простых (> 65 536) по 256-слотовому кольцу */
                for (uint64_t i = 0ULL; i < n_lg; i++) {
                    uint64_t q   = (uint64_t)lg_q[i];
                    uint64_t rem = strip_b % q;
                    uint64_t u0  = (rem == 0ULL) ? 0ULL : (q - rem);

                    uint64_t c30       = (uint64_t)C30_LUT[q % 30ULL];
                    uint64_t neg_inv30 = ((c30 * q - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

                    uint64_t d2 = neg_inv30 << 1; if (d2 >= q) d2 -= q;
                    uint64_t d4 = d2 << 1;        if (d4 >= q) d4 -= q;
                    uint64_t d6 = d4 + d2;        if (d6 >= q) d6 -= q;

                    uint64_t j0 = u0 + neg_inv30; if (j0 >= q) j0 -= q;
                    uint64_t j1 = j0 + d6;        if (j1 >= q) j1 -= q;
                    uint64_t j2 = j1 + d4;        if (j2 >= q) j2 -= q;
                    uint64_t j3 = j2 + d2;        if (j3 >= q) j3 -= q;

                    uint64_t s2  = u0 << 1; if (s2 >= q) s2 -= q;
                    uint64_t sym = (s2 == 0ULL) ? (q - 1ULL) : (s2 - 1ULL);
                    uint64_t j4 = (sym >= j3) ? (sym - j3) : (q + sym - j3);
                    uint64_t j5 = (sym >= j2) ? (sym - j2) : (q + sym - j2);
                    uint64_t j6 = (sym >= j1) ? (sym - j1) : (q + sym - j1);
                    uint64_t j7 = (sym >= j0) ? (sym - j0) : (q + sym - j0);

                    uint32_t q32 = (uint32_t)q;
                    if (j0 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j0 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j0 & TAIL_SEG_MASK) << 3) | 0U);
                    if (j1 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j1 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j1 & TAIL_SEG_MASK) << 3) | 1U);
                    if (j2 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j2 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j2 & TAIL_SEG_MASK) << 3) | 2U);
                    if (j3 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j3 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j3 & TAIL_SEG_MASK) << 3) | 3U);
                    if (j4 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j4 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j4 & TAIL_SEG_MASK) << 3) | 4U);
                    if (j5 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j5 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j5 & TAIL_SEG_MASK) << 3) | 5U);
                    if (j6 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j6 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j6 & TAIL_SEG_MASK) << 3) | 6U);
                    if (j7 < strip_len) bucket_ring_push(ring, &bpool, (uint32_t)(j7 >> TAIL_SEG_SHIFT), q32, ((uint32_t)(j7 & TAIL_SEG_MASK) << 3) | 7U);
                }

                /* 3. Проход по 64-КиБ сегментам внутри L2-кэша */
                uint64_t tpl_off = use_tpl ? (strip_b % TPL_LEN) : 0ULL;
                for (uint64_t s = 0ULL; s < strip_segs; s++) {
                    if (__builtin_expect((s & 15ULL) == 0ULL && is_cancel_req(), 0)) break;
                    uint64_t seg_b   = strip_b + (s << TAIL_SEG_SHIFT);
                    uint64_t seg_len = strip_len - (s << TAIL_SEG_SHIFT);
                    if (seg_len > TAIL_SEG_BYTES) seg_len = TAIL_SEG_BYTES;
                    uint32_t slen32 = (uint32_t)seg_len;

                    if (use_tpl) {
                        memcpy(seg, tpl + tpl_off, (size_t)seg_len);
                        tpl_off += TAIL_SEG_BYTES;
                        if (tpl_off >= TPL_LEN) tpl_off -= TPL_LEN;
                    } else {
                        memset(seg, 0xFF, (size_t)seg_len);
                    }

                    /* Малые корневые простые (развёрнутые циклы 4x / 2x / 1-2 удара для полных 64-КиБ сегментов) */
                    if (__builtin_expect(slen32 == (uint32_t)TAIL_SEG_BYTES, 1)) {
                        const uint32_t S = (uint32_t)TAIL_SEG_BYTES;
                        /* 3а. Самые частые (23 <= q <= 4096): разворот 4x */
                        for (uint64_t i = 0ULL; i < n_sm_4x; i++) {
                            uint32_t q    = sm_q[i];
                            uint32_t q2   = q + q;
                            uint32_t q3   = q2 + q;
                            uint32_t q4   = q2 + q2;
                            uint32_t lim4 = S - q3;
                            uint32_t *st  = &sm_off[i << 3];
#define TAIL_UNROLL4(R, MASK) do { \
    uint32_t j = st[R]; \
    while (j < lim4) { \
        seg[j]      &= (uint8_t)(MASK); \
        seg[j + q]  &= (uint8_t)(MASK); \
        seg[j + q2] &= (uint8_t)(MASK); \
        seg[j + q3] &= (uint8_t)(MASK); \
        j += q4; \
    } \
    while (j < S) { seg[j] &= (uint8_t)(MASK); j += q; } \
    st[R] = j - S; \
} while (0)
                            TAIL_UNROLL4(0, ~0x01U);
                            TAIL_UNROLL4(1, ~0x02U);
                            TAIL_UNROLL4(2, ~0x04U);
                            TAIL_UNROLL4(3, ~0x08U);
                            TAIL_UNROLL4(4, ~0x10U);
                            TAIL_UNROLL4(5, ~0x20U);
                            TAIL_UNROLL4(6, ~0x40U);
                            TAIL_UNROLL4(7, ~0x80U);
#undef TAIL_UNROLL4
                        }
                        /* 3б. Средне-малые (4096 < q <= 32 768): разворот 2x */
                        for (uint64_t i = n_sm_4x; i < n_sm_2x; i++) {
                            uint32_t q    = sm_q[i];
                            uint32_t q2   = q + q;
                            uint32_t lim2 = S - q;
                            uint32_t *st  = &sm_off[i << 3];
#define TAIL_UNROLL2(R, MASK) do { \
    uint32_t j = st[R]; \
    while (j < lim2) { \
        seg[j]     &= (uint8_t)(MASK); \
        seg[j + q] &= (uint8_t)(MASK); \
        j += q2; \
    } \
    if (j < S) { seg[j] &= (uint8_t)(MASK); j += q; } \
    st[R] = j - S; \
} while (0)
                            TAIL_UNROLL2(0, ~0x01U);
                            TAIL_UNROLL2(1, ~0x02U);
                            TAIL_UNROLL2(2, ~0x04U);
                            TAIL_UNROLL2(3, ~0x08U);
                            TAIL_UNROLL2(4, ~0x10U);
                            TAIL_UNROLL2(5, ~0x20U);
                            TAIL_UNROLL2(6, ~0x40U);
                            TAIL_UNROLL2(7, ~0x80U);
#undef TAIL_UNROLL2
                        }
                        /* 3в. Граничные (32 768 < q <= 65 536): ровно 1 или 2 удара без цикла while */
                        for (uint64_t i = n_sm_2x; i < n_sm; i++) {
                            uint32_t q   = sm_q[i];
                            uint32_t *st = &sm_off[i << 3];
#define TAIL_HIT12(R, MASK) do { \
    uint32_t j = st[R]; \
    seg[j] &= (uint8_t)(MASK); \
    j += q; \
    if (j < S) { seg[j] &= (uint8_t)(MASK); j += q; } \
    st[R] = j - S; \
} while (0)
                            TAIL_HIT12(0, ~0x01U);
                            TAIL_HIT12(1, ~0x02U);
                            TAIL_HIT12(2, ~0x04U);
                            TAIL_HIT12(3, ~0x08U);
                            TAIL_HIT12(4, ~0x10U);
                            TAIL_HIT12(5, ~0x20U);
                            TAIL_HIT12(6, ~0x40U);
                            TAIL_HIT12(7, ~0x80U);
#undef TAIL_HIT12
                        }
                    } else {
                        for (uint64_t i = 0ULL; i < n_sm; i++) {
                            uint32_t q = sm_q[i];
                            uint32_t *st = &sm_off[i << 3];
                            uint32_t j;
                            j = st[0]; while (j < slen32) { seg[j] &= (uint8_t)~0x01U; j += q; } st[0] = j - slen32;
                            j = st[1]; while (j < slen32) { seg[j] &= (uint8_t)~0x02U; j += q; } st[1] = j - slen32;
                            j = st[2]; while (j < slen32) { seg[j] &= (uint8_t)~0x04U; j += q; } st[2] = j - slen32;
                            j = st[3]; while (j < slen32) { seg[j] &= (uint8_t)~0x08U; j += q; } st[3] = j - slen32;
                            j = st[4]; while (j < slen32) { seg[j] &= (uint8_t)~0x10U; j += q; } st[4] = j - slen32;
                            j = st[5]; while (j < slen32) { seg[j] &= (uint8_t)~0x20U; j += q; } st[5] = j - slen32;
                            j = st[6]; while (j < slen32) { seg[j] &= (uint8_t)~0x40U; j += q; } st[6] = j - slen32;
                            j = st[7]; while (j < slen32) { seg[j] &= (uint8_t)~0x80U; j += q; } st[7] = j - slen32;
                        }
                    }

                    /* Крупные корневые простые из текущей корзины */
                    uint32_t cur_slot = (uint32_t)(s & TAIL_RING_MASK);
                    BucketBlock *blk = ring[cur_slot];
                    ring[cur_slot] = NULL;
                    while (blk != NULL) {
                        BucketBlock *nxt_blk = blk->next;
                        uint32_t cnt_h = blk->count;
                        const BucketHit *hits = blk->hits;
                        for (uint32_t h = 0U; h < cnt_h; h++) {
                            uint32_t q       = hits[h].p;
                            uint32_t off_ray = hits[h].off_ray;
                            uint32_t off     = off_ray >> 3;
                            uint32_t ray     = off_ray & 7U;
                            seg[off] &= INV_MASK_MOD30[ray];

                            uint32_t next_pos = off + q;
                            uint64_t next_seg = s + (uint64_t)(next_pos >> TAIL_SEG_SHIFT);
                            uint32_t next_off = next_pos & TAIL_SEG_MASK;
                            if (((next_seg << TAIL_SEG_SHIFT) | (uint64_t)next_off) < strip_len) {
                                bucket_ring_push(ring, &bpool, (uint32_t)(next_seg & TAIL_RING_MASK), q, (next_off << 3) | ray);
                            }
                        }
                        blk->next = bpool.free_list;
                        bpool.free_list = blk;
                        blk = nxt_blk;
                    }

                    /* Защита самих корневых простых (на случай запуска с малым tail_min_p <= root_max) */
                    if (__builtin_expect(p_lo <= root_max && seg_b * 30ULL <= root_max, 0)) {
                        uint64_t smin = seg_b * 30ULL;
                        uint64_t smax = (seg_b + seg_len) * 30ULL - 1ULL;
                        uint64_t lo_r = 0ULL, hi_r = n_rp;
                        while (lo_r < hi_r) {
                            uint64_t mid = lo_r + ((hi_r - lo_r) >> 1);
                            if (rp_arr[mid] < smin) lo_r = mid + 1ULL;
                            else hi_r = mid;
                        }
                        for (uint64_t ri = lo_r; ri < n_rp && rp_arr[ri] <= smax; ri++) {
                            uint64_t rq = rp_arr[ri];
                            int8_t rb = MOD30_TO_BIT[rq % 30ULL];
                            if (rb >= 0) seg[(rq / 30ULL) - seg_b] |= (uint8_t)(1U << rb);
                        }
                    }

                    /* Маскировка границ [p_lo ; p_hi] и обнуление хвостовых байт до кратности 8 */
                    if (__builtin_expect(seg_b == tb_start, 0)) {
                        uint64_t bx = seg_b * 30ULL;
                        uint8_t m = 0xFFU;
                        for (int r = 0; r < 8; r++) {
                            if (bx + R30[r] < p_lo) m &= (uint8_t)~(1U << r);
                        }
                        seg[0] &= m;
                    }
                    if (__builtin_expect(seg_b + seg_len - 1ULL == tb_end, 0)) {
                        uint64_t bx = tb_end * 30ULL;
                        uint8_t m = 0xFFU;
                        for (int r = 0; r < 8; r++) {
                            if (bx + R30[r] > p_hi) m &= (uint8_t)~(1U << r);
                        }
                        seg[seg_len - 1ULL] &= m;
                    }
                    uint64_t pad_end = (seg_len + 7ULL) & ~7ULL;
                    for (uint64_t pad = seg_len; pad < pad_end; pad++) seg[pad] = 0U;

                    /* Извлечение простых из сегмента и прогон через AVX2-пакеты */
                    const uint64_t *seg64 = (const uint64_t *)seg;
                    uint64_t n_w = pad_end >> 3;
                    uint64_t base_x = seg_b * 30ULL;
                    for (uint64_t w = 0ULL; w < n_w; w++) {
                        uint64_t word = seg64[w];
                        while (word != 0ULL) {
                            unsigned int bit = (unsigned int)__builtin_ctzll(word);
                            word &= word - 1ULL;
                            p_buf[p_cnt] = base_x + (uint64_t)BIT64_OFF30[bit];
                            m_buf[p_cnt] = (uint32_t)BIT64_MOD30[bit];
                            p_cnt++;
                            if (__builtin_expect(p_cnt == TAIL_PBUF_CAP, 0)) {
                                process_tail_batch_mod30(
                                    p_buf, m_buf, p_cnt,
                                    win_bits, cur_b_hi, cur_b_lo, b_double, bl, p_safe, p_avx_min, p_avx_max,
                                    t_r0_quad_min, t_r0_lin_min, t_r0_max,
                                    &hring, &l_waves, &l_short, &l_act_long, &l_sleep
                                );
                                p_cnt = 0;
                            }
                        }
                        base_x += 240ULL;
                    }
                }

                uint64_t dw = l_waves - prev_l_waves;
                prev_l_waves = l_waves;
#ifdef _OPENMP
                #pragma omp atomic
                chunks_done++;
                #pragma omp atomic
                waves_live += dw;

                if (progress_cb && omp_get_thread_num() == 0) {
                    double now = omp_get_wtime();
                    if (now - t_last_rep >= 0.5) {
                        t_last_rep = now;
                        uint64_t cd = __atomic_load_n(&chunks_done, __ATOMIC_RELAXED);
                        uint64_t wl = __atomic_load_n(&waves_live, __ATOMIC_RELAXED);
                        progress_cb(block_idx, total_blocks_est, cd, num_macro, waves_before_tail + wl, now - t_tail_start);
                    }
                }
#else
                (void)dw;
#endif
            }

            if (p_cnt > 0) {
                process_tail_batch_mod30(
                    p_buf, m_buf, p_cnt,
                    win_bits, cur_b_hi, cur_b_lo, b_double, bl, p_safe, p_avx_min, p_avx_max,
                    t_r0_quad_min, t_r0_lin_min, t_r0_max,
                    &hring, &l_waves, &l_short, &l_act_long, &l_sleep
                );
            }
            hit_ring_flush(&hring, win_bits);
        }

        bucket_pool_destroy(&bpool);
        free(seg);
        free(sm_off);

#ifdef _OPENMP
        #pragma omp critical
#endif
        {
            t_waves += l_waves;
            t_short += l_short;
            t_act   += l_act_long;
            t_sleep += l_sleep;
        }
    }

    free(sm_q); free(sm_inv); free(sm_d2); free(sm_d4); free(sm_d6); free(lg_q); free(rp_arr); free(tpl);
    if (is_cancel_req()) return WAVE_ERR_CANCELLED;
    if (alloc_err) return -1;

    *out_waves    = t_waves;
    *out_short    = t_short;
    *out_act_long = t_act;
    *out_sleep    = t_sleep;
    return 0;
}

/* ============================================================================
 * ДИНАМИЧЕСКИЙ МОСТ К ВНЕШНЕМУ МОДУЛЮ gpu_tail.dll (ПАРАЛЛЕЛЬНЫЙ CPU L3 || GPU L4)
 * ============================================================================ */
typedef int (*PFN_gpu_tail_get_info_c)(char *out_buf, int buf_len);
typedef int (*GpuHitBatchCb)(const uint64_t *packed_hits, uint32_t count, void *user_ctx);
typedef int64_t (*PFN_gpu_tail_run_mod30_c)(
    uint8_t  *win_bits,
    uint64_t  cur_b_hi,
    uint64_t  cur_b_lo,
    uint64_t  bl,
    uint64_t  tail_min_p,
    uint64_t  max_base_p,
    uint64_t *out_waves,
    uint64_t *out_short,
    uint64_t *out_act_long,
    uint64_t *out_sleep,
    volatile uint64_t *live_waves_ptr,
    volatile uint32_t *live_pct_x10_ptr,
    double   *out_k1_sec,
    double   *out_k2_sec,
    double   *out_k3_sec
);
typedef int64_t (*PFN_gpu_tail_run_super_mod30_c)(
    GpuHitBatchCb hit_cb,
    void     *hit_cb_ctx,
    uint64_t  cur_b_hi,
    uint64_t  cur_b_lo,
    uint64_t  super_bl,
    uint64_t  tail_min_p,
    uint64_t  max_base_p,
    uint64_t *out_waves,
    uint64_t *out_short,
    uint64_t *out_act_long,
    uint64_t *out_sleep,
    volatile uint64_t *live_waves_ptr,
    volatile uint32_t *live_pct_x10_ptr,
    double   *out_k1_sec,
    double   *out_k2_sec,
    double   *out_k3_sec
);

static int                            g_gpu_dll_state     = 0; /* 0 = не пробовали, 1 = загружен, -1 = недоступен */
static PFN_gpu_tail_get_info_c        g_gpu_get_info      = NULL;
static PFN_gpu_tail_run_mod30_c       g_gpu_run_mod30     = NULL;
static PFN_gpu_tail_run_super_mod30_c g_gpu_run_super_m30 = NULL;

static int is_gpu_tail_env_enabled(void) {
#ifdef _WIN32
    char buf[16];
    DWORD n = GetEnvironmentVariableA("WAVE_USE_GPU_TAIL", buf, (DWORD)sizeof(buf));
    if (n > 0 && buf[0] == '0') return 0;
    return 1;
#else
    const char *env = getenv("WAVE_USE_GPU_TAIL");
    if (env && env[0] == '0') return 0;
    return 1;
#endif
}

static int try_load_gpu_tail_dll(void) {
    if (g_gpu_dll_state != 0) return (g_gpu_dll_state == 1) ? 0 : -1;

#ifdef _WIN32
    HMODULE h_gpu = NULL;
    HMODULE h_self = NULL;
    if (GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            (LPCWSTR)(void *)&try_load_gpu_tail_dll, &h_self)) {
        wchar_t path_buf[MAX_PATH * 2];
        DWORD len = GetModuleFileNameW(h_self, path_buf, (DWORD)(sizeof(path_buf) / sizeof(path_buf[0])));
        if (len > 0 && len < (DWORD)(sizeof(path_buf) / sizeof(path_buf[0]) - 20)) {
            wchar_t *slash = wcsrchr(path_buf, L'\\');
            wchar_t *fslash = wcsrchr(path_buf, L'/');
            if (fslash && (!slash || fslash > slash)) slash = fslash;
            if (slash) {
                wcscpy(slash + 1, L"gpu_tail.dll");
                h_gpu = LoadLibraryW(path_buf);
            }
        }
    }
    if (!h_gpu) h_gpu = LoadLibraryA("gpu_tail.dll");
    if (!h_gpu) {
        g_gpu_dll_state = -1;
        return -1;
    }
    g_gpu_get_info       = (PFN_gpu_tail_get_info_c)(void *)GetProcAddress(h_gpu, "gpu_tail_get_info_c");
    g_gpu_run_mod30      = (PFN_gpu_tail_run_mod30_c)(void *)GetProcAddress(h_gpu, "gpu_tail_run_mod30_c");
    g_gpu_run_super_m30  = (PFN_gpu_tail_run_super_mod30_c)(void *)GetProcAddress(h_gpu, "gpu_tail_run_super_mod30_c");
    g_gpu_request_cancel = (PFN_gpu_tail_cancel_fn)(void *)GetProcAddress(h_gpu, "gpu_tail_request_cancel_c");
    g_gpu_reset_cancel   = (PFN_gpu_tail_cancel_fn)(void *)GetProcAddress(h_gpu, "gpu_tail_reset_cancel_c");
#else
    void *h_gpu = dlopen("./gpu_tail.so", RTLD_LAZY);
    if (!h_gpu) h_gpu = dlopen("gpu_tail.so", RTLD_LAZY);
    if (!h_gpu) {
        g_gpu_dll_state = -1;
        return -1;
    }
    g_gpu_get_info       = (PFN_gpu_tail_get_info_c)dlsym(h_gpu, "gpu_tail_get_info_c");
    g_gpu_run_mod30      = (PFN_gpu_tail_run_mod30_c)dlsym(h_gpu, "gpu_tail_run_mod30_c");
    g_gpu_run_super_m30  = (PFN_gpu_tail_run_super_mod30_c)dlsym(h_gpu, "gpu_tail_run_super_mod30_c");
    g_gpu_request_cancel = (PFN_gpu_tail_cancel_fn)dlsym(h_gpu, "gpu_tail_request_cancel_c");
    g_gpu_reset_cancel   = (PFN_gpu_tail_cancel_fn)dlsym(h_gpu, "gpu_tail_reset_cancel_c");
#endif

    if (!g_gpu_get_info || !g_gpu_run_mod30) {
        g_gpu_dll_state = -1;
        return -1;
    }
    char probe_info[128] = {0};
    if (g_gpu_get_info(probe_info, (int)sizeof(probe_info)) != 0) {
        g_gpu_dll_state = -1;
        return -1;
    }
    g_gpu_dll_state = 1;
    return 0;
}

EXPORT int get_gpu_tail_info_c(char *out_buf, int buf_len) {
    if (!is_gpu_tail_env_enabled()) return -2;
    if (try_load_gpu_tail_dll() != 0) return -1;
    return g_gpu_get_info(out_buf, buf_len);
}

typedef struct {
    uint8_t  *win_bits;
    uint64_t  cur_b_hi;
    uint64_t  cur_b_lo;
    uint64_t  bl;
    uint64_t  tail_min_p;
    uint64_t  max_base_odd;
    int64_t   rc;
    uint64_t  waves;
    uint64_t  short_w;
    uint64_t  act_long;
    uint64_t  sleep_r;
    double    elapsed_sec;
    double    k1_sec;
    double    k2_sec;
    double    k3_sec;
    volatile uint64_t live_waves;
    volatile uint32_t live_pct_x10;
    volatile int      done;
#ifdef _WIN32
    HANDLE    thread_handle;
#else
    pthread_t thread_handle;
#endif
} GpuTailJob;

static void gpu_tail_job_exec(GpuTailJob *job) {
#ifdef _OPENMP
    double t0 = omp_get_wtime();
#endif
    job->rc = g_gpu_run_mod30(
        job->win_bits, job->cur_b_hi, job->cur_b_lo, job->bl,
        job->tail_min_p, job->max_base_odd,
        &job->waves, &job->short_w, &job->act_long, &job->sleep_r,
        &job->live_waves, &job->live_pct_x10,
        &job->k1_sec, &job->k2_sec, &job->k3_sec
    );
#ifdef _OPENMP
    job->elapsed_sec = omp_get_wtime() - t0;
#endif
    __atomic_store_n(&job->done, 1, __ATOMIC_RELEASE);
}

#ifdef _WIN32
static DWORD WINAPI win_gpu_tail_proc(LPVOID arg) {
    gpu_tail_job_exec((GpuTailJob *)arg);
    return 0;
}
#else
static void *posix_gpu_tail_proc(void *arg) {
    gpu_tail_job_exec((GpuTailJob *)arg);
    return NULL;
}
#endif

static int gpu_tail_job_can_run(uint64_t tail_min_p, uint64_t max_base_odd, uint64_t bl, double b_double) {
    if (!is_gpu_tail_env_enabled()) return 0;
    if (tail_min_p >= max_base_odd) return 0;
    uint64_t p_lo = tail_min_p + 1ULL;
    if (p_lo <= 19ULL || p_lo <= bl || max_base_odd > (1ULL << 50) || (max_base_odd / 30ULL) >= (1ULL << 44)) return 0;
    uint64_t root_p_hi = (uint64_t)sqrt((double)max_base_odd) + 2ULL;
    if (p_lo <= root_p_hi) return 0;
    double half_w   = 15.0 * 32768.0;
    double plo_d    = (double)p_lo;
    double plo_2    = plo_d * plo_d;
    double plo_3    = plo_2 * plo_d;
    double plo_4    = plo_2 * plo_2;
    /* Квадратичный Тейлор (SH=24) в gpu_tail.dll v5: кубический остаток < 0.35, S2 < 0.90*2^64, |d*S1| < 10^18 */
    double max_err  = b_double * half_w * half_w * half_w / plo_4;
    double s2_ratio = b_double * 16777216.0 / plo_3;
    double ds1_max  = half_w * b_double * 16777216.0 / plo_2;
    if (max_err >= 0.35 || s2_ratio >= 0.90 || ds1_max >= 1e18) return 0;
    /* Проверка 4-кратного запаса буфера попаданий (GPU_MAX_HITS = 8 388 608) */
    double log_plo = log(plo_d);
    if (log_plo < 2.0) log_plo = 2.0;
    double est_hits_tile = (29491200.0 / log_plo) * 8.0 * ((double)bl / plo_d);
    if (4.0 * est_hits_tile > 8388608.0) return 0;
    return (try_load_gpu_tail_dll() == 0) ? 1 : 0;
}

static inline double est_waves_between(double a, double b) {
    if (b <= a || b < 16.0) return 0.0;
    double lb = log(b) - 1.0; if (lb < 1.5) lb = 1.5;
    double wb = b / lb;
    double wa = 0.0;
    if (a >= 16.0) {
        double la = log(a) - 1.0; if (la < 1.5) la = 1.5;
        wa = a / la;
    }
    return (wb > wa) ? (wb - wa) : 0.0;
}

static inline double est_hits_between(double a, double b, double win_b30) {
    if (b <= a || a < 16.0 || win_b30 <= 0.0) return 0.0;
    double d = log(log(b)) - log(log(a));
    return (d > 0.0) ? (8.0 * win_b30 * d) : 0.0;
}

/* ============================================================================
 * АВТОКАЛИБРОВАННЫЙ ПРОФИЛЬ БАЛАНСА CPU / GPU (hw_profile.json, Шаг 3 v5.5)
 * ============================================================================ */
typedef struct {
    int    valid;
    double cpu_bwaves_s;   /* Измеренный темп CPU L3 (млрд волн/с) на текущих потоках */
    double gpu_bwaves_s;   /* Измеренный темп GPU L4 (млрд волн/с); 0 если GPU нет */
    double gpu_sec_per_t;  /* Измеренное время GPU на 1 трлн диапазона p (с/T); 0 если GPU нет */
} HwBalanceProfile;

static HwBalanceProfile g_hw_profile = { 0, 0.0, 0.0, 0.0 };

EXPORT void set_hw_profile_c(double cpu_bwaves_s, double gpu_bwaves_s, double gpu_sec_per_t) {
    if (cpu_bwaves_s > 0.005) {
        g_hw_profile.valid         = 1;
        g_hw_profile.cpu_bwaves_s  = cpu_bwaves_s;
        g_hw_profile.gpu_bwaves_s  = (gpu_bwaves_s > 0.0) ? gpu_bwaves_s : 0.0;
        g_hw_profile.gpu_sec_per_t = (gpu_sec_per_t > 0.0) ? gpu_sec_per_t : 0.0;
    } else {
        g_hw_profile.valid         = 0;
        g_hw_profile.cpu_bwaves_s  = 0.0;
        g_hw_profile.gpu_bwaves_s  = 0.0;
        g_hw_profile.gpu_sec_per_t = 0.0;
    }
}

/* Автобалансировка границы p* между CPU (чтение томов с SSD) и GPU (OpenCL-хвост):
 * выравнивает время финиша CPU и GPU с учётом измеренного профиля hw_profile.json. */
static uint64_t choose_cpu_gpu_split_p(
    double b_double,
    uint64_t win_b30,
    uint64_t p_cpu_start,
    uint64_t disk_covered_p,
    uint64_t max_base_odd,
    int is_super
) {
    uint64_t p_cap = (disk_covered_p < max_base_odd) ? disk_covered_p : max_base_odd;
    if (p_cap <= p_cpu_start || max_base_odd <= 10000000000ULL) return p_cap;
    if (max_base_odd > (1ULL << 50) || (max_base_odd / 30ULL) >= (1ULL << 44)) return p_cap;

    /* Гарантированный нижний предел для GPU (квадратичный Тейлор, S2 < 0.90*2^64, 8M буфер попаданий) */
    double half_w       = 15.0 * 32768.0;
    double p_quad_min   = pow(b_double * half_w * half_w * half_w / 0.35, 0.25);
    double p_s2_min     = cbrt(b_double * 16777216.0 / 0.90);
    double p_root_min   = sqrt((double)max_base_odd) + 1024.0;
    double p_hitbuf_min = 6.0 * (double)win_b30;

    double p_lo_min = (double)p_cpu_start;
    if ((double)win_b30 + 1024.0 > p_lo_min) p_lo_min = (double)win_b30 + 1024.0;
    if (p_quad_min > p_lo_min)               p_lo_min = p_quad_min;
    if (p_s2_min > p_lo_min)                 p_lo_min = p_s2_min;
    if (p_root_min > p_lo_min)               p_lo_min = p_root_min;
    if (p_hitbuf_min > p_lo_min)             p_lo_min = p_hitbuf_min;
    if (1e10 > p_lo_min)                     p_lo_min = 1e10;

    double p_hi_cap = (double)p_cap;
    if (p_lo_min >= p_hi_cap) return p_cap;

    /* Коэффициенты модели: из измеренного hw_profile.json (если откалиброван) или базовый профиль */
    double cpu_w_c = is_super ? 3.40 : 2.60;
    double cpu_h_c = is_super ? 9.50 : 9.00;
    double gpu_sp  = is_super ? 18.8 : 20.5;
    double gpu_w_c = is_super ? 0.25 : 0.28;
    double gpu_h_c = is_super ? 25.5 : 6.00;
    if (g_hw_profile.valid && g_hw_profile.cpu_bwaves_s > 0.01 && g_hw_profile.gpu_sec_per_t > 0.1) {
        double cpu_bw      = g_hw_profile.cpu_bwaves_s;
        double gpu_spt     = g_hw_profile.gpu_sec_per_t;
        double cpu_scale_h = sqrt(0.50 / cpu_bw);
        if (cpu_scale_h < 0.5) cpu_scale_h = 0.5;
        if (cpu_scale_h > 2.5) cpu_scale_h = 2.5;
        cpu_w_c = is_super ? (0.45 + 1.40 / cpu_bw) : (1.30 / cpu_bw);
        cpu_h_c = (is_super ? 15.4 : 9.00) * cpu_scale_h;
        gpu_sp  = gpu_spt * 0.78;
        gpu_w_c = (gpu_spt * 0.32) / 33.4;
        gpu_h_c = (is_super ? 18.8 : 6.00) * cpu_scale_h;
    }
    double w_d     = (double)win_b30;
    double p_st_d  = (double)p_cpu_start;
    double p_max_d = (double)max_base_odd;

    /* Проверяем граничные точки */
    double tc_hi = cpu_w_c * (est_waves_between(p_st_d, p_hi_cap) * 1e-9) +
                   cpu_h_c * (est_hits_between(p_st_d, p_hi_cap, w_d) * 1e-9);
    double tg_hi = gpu_sp  * ((p_max_d - p_hi_cap) * 1e-12) +
                   gpu_w_c * (est_waves_between(p_hi_cap, p_max_d) * 1e-9) +
                   gpu_h_c * (est_hits_between(p_hi_cap, p_max_d, w_d) * 1e-9);
    if (tg_hi >= tc_hi) {
        return p_cap;
    }

    double tc_lo = cpu_w_c * (est_waves_between(p_st_d, p_lo_min) * 1e-9) +
                   cpu_h_c * (est_hits_between(p_st_d, p_lo_min, w_d) * 1e-9);
    double tg_lo = gpu_sp  * ((p_max_d - p_lo_min) * 1e-12) +
                   gpu_w_c * (est_waves_between(p_lo_min, p_max_d) * 1e-9) +
                   gpu_h_c * (est_hits_between(p_lo_min, p_max_d, w_d) * 1e-9);
    if (tc_lo >= tg_lo) {
        uint64_t r = ((uint64_t)p_lo_min) | 1ULL;
        return (r < p_cap) ? r : p_cap;
    }

    double lo = p_lo_min, hi = p_hi_cap;
    for (int it = 0; it < 50; it++) {
        double mid = 0.5 * (lo + hi);
        double tc = cpu_w_c * (est_waves_between(p_st_d, mid) * 1e-9) +
                    cpu_h_c * (est_hits_between(p_st_d, mid, w_d) * 1e-9);
        double tg = gpu_sp  * ((p_max_d - mid) * 1e-12) +
                    gpu_w_c * (est_waves_between(mid, p_max_d) * 1e-9) +
                    gpu_h_c * (est_hits_between(mid, p_max_d, w_d) * 1e-9);
        if (tc < tg) lo = mid;
        else hi = mid;
    }

    uint64_t p_star = (uint64_t)(0.5 * (lo + hi));
    if ((p_star & 1ULL) == 0ULL && p_star > 0ULL) p_star--;
    if (p_star < (uint64_t)p_lo_min) p_star = ((uint64_t)p_lo_min) | 1ULL;
    if (p_star > p_cap) p_star = p_cap;
    return p_star;
}

/* Выбор границы раздела для гибридного Прохода 2:
 * CPU читает лёгкие тома (<= p2_gpu_min, напр. 1e19..1e22 = 3.82 ГБ),
 * а GTX 1060 параллельно просеивает (p2_gpu_min ; eff_split_p] (1e23 + 1e24 = 33.5 млрд волн). */
static uint64_t choose_pass2_gpu_split_p(
    double b_double,
    uint64_t bl,
    uint64_t min_sp,
    uint64_t eff_split_odd,
    int n_threads
) {
    if (eff_split_odd <= min_sp || eff_split_odd <= 100000000000ULL) return eff_split_odd;
    if (eff_split_odd > (1ULL << 50) || (eff_split_odd / 30ULL) >= (1ULL << 44)) return eff_split_odd;

    double half_w = 15.0 * 32768.0;
    double p_quad = pow(b_double * half_w * half_w * half_w / 0.35, 0.25);
    double p_s2   = cbrt(b_double * 16777216.0 / 0.90);
    double p_root = sqrt((double)eff_split_odd) + 1024.0;
    double p_hbuf = 6.0 * (double)bl;

    /* Нижний безопасный предел для GPU в Проходе 2 + порог быстрого одноударного ядра K3 R0 (p > 30*bl) */
    double p_min = (bl >= 5000000000ULL) ? 214999999999.0 : 100000000001.0;
    if ((double)min_sp + 1024.0 > p_min) p_min = (double)min_sp + 1024.0;
    if ((double)bl + 1024.0 > p_min)     p_min = (double)bl + 1024.0;
    if (p_quad > p_min) p_min = p_quad;
    if (p_s2   > p_min) p_min = p_s2;
    if (p_root > p_min) p_min = p_root;
    if (p_hbuf > p_min) p_min = p_hbuf;

    /* Гарантируем попадание GPU в быстрый режим K3 R0 (в 3x быстрее 8-лучевого), если остаётся >= 100B */
    double x0_dbl    = b_double * 30.0;
    double p_r0_quad = pow(x0_dbl * half_w * half_w * half_w / 0.35, 0.25);
    double p_r0_s2   = cbrt(x0_dbl * 16777216.0 / 0.85);
    double p_r0_min  = 30.0 * (double)bl + 1.0;
    if (p_r0_quad > p_r0_min) p_r0_min = p_r0_quad;
    if (p_r0_s2   > p_r0_min) p_r0_min = p_r0_s2;
    p_r0_min += 4096.0;
    if (p_r0_min > p_min && p_r0_min + 100000000000.0 < (double)eff_split_odd) {
        p_min = p_r0_min;
    }

    if (p_min + 100000000000.0 >= (double)eff_split_odd) return eff_split_odd;

    double chosen = p_min;
    if (g_hw_profile.valid && g_hw_profile.cpu_bwaves_s > 0.01 && g_hw_profile.gpu_sec_per_t > 0.1) {
        double thr_ratio   = (n_threads >= 6) ? ((double)(n_threads - 2) / (double)n_threads) : 1.0;
        double cpu_eff     = g_hw_profile.cpu_bwaves_s * thr_ratio;
        if (cpu_eff < 0.02) cpu_eff = 0.02;
        double cpu_scale_h = sqrt(0.50 / g_hw_profile.cpu_bwaves_s);
        if (cpu_scale_h < 0.5) cpu_scale_h = 0.5;
        if (cpu_scale_h > 2.5) cpu_scale_h = 2.5;

        double cpu_w_c = 1.35 / cpu_eff;
        double cpu_h_c = 5.80 * cpu_scale_h;
        double gpu_sp  = g_hw_profile.gpu_sec_per_t * 1.25;
        double gpu_w_c = (g_hw_profile.gpu_sec_per_t * 0.35) / 33.4;
        double gpu_h_c = 22.0 * cpu_scale_h;

        double w_d    = (double)bl;
        double p_st_d = (double)min_sp;
        double p_hi_d = (double)eff_split_odd;
        double tc_all = cpu_w_c * (est_waves_between(p_st_d, p_hi_d) * 1e-9) +
                        cpu_h_c * (est_hits_between(p_st_d, p_hi_d, w_d) * 1e-9);

        double lo = p_min, hi = p_hi_d;
        for (int it = 0; it < 40; it++) {
            double mid = 0.5 * (lo + hi);
            double tc = cpu_w_c * (est_waves_between(p_st_d, mid) * 1e-9) +
                        cpu_h_c * (est_hits_between(p_st_d, mid, w_d) * 1e-9);
            double tg = gpu_sp * ((p_hi_d - mid) * 1e-12) +
                        gpu_w_c * (est_waves_between(mid, p_hi_d) * 1e-9) +
                        gpu_h_c * (est_hits_between(mid, p_hi_d, w_d) * 1e-9);
            if (tc < tg) lo = mid;
            else hi = mid;
        }
        chosen = 0.5 * (lo + hi);
        double tc_c = cpu_w_c * (est_waves_between(p_st_d, chosen) * 1e-9) +
                      cpu_h_c * (est_hits_between(p_st_d, chosen, w_d) * 1e-9);
        double tg_c = gpu_sp * ((p_hi_d - chosen) * 1e-12) +
                      gpu_w_c * (est_waves_between(chosen, p_hi_d) * 1e-9) +
                      gpu_h_c * (est_hits_between(chosen, p_hi_d, w_d) * 1e-9);
        double t_par = (tc_c > tg_c) ? tc_c : tg_c;
        /* Если GPU слишком слабый (даёт < 8% выигрыша в Проходе 2), оставляем Проход 2 на CPU */
        if (chosen + 100000000000.0 >= p_hi_d || t_par > 0.92 * tc_all) {
            return eff_split_odd;
        }
    }

    uint64_t p_cut = (uint64_t)chosen;
    if ((p_cut & 1ULL) == 0ULL) p_cut++;
    if (p_cut >= eff_split_odd) return eff_split_odd;
    return p_cut;
}

static int gpu_tail_job_start(GpuTailJob *job) {
    if (g_gpu_reset_cancel && !is_cancel_req()) g_gpu_reset_cancel();
    job->rc = -1;
    job->waves = job->short_w = job->act_long = job->sleep_r = 0ULL;
    job->elapsed_sec = job->k1_sec = job->k2_sec = job->k3_sec = 0.0;
    job->live_waves = 0ULL;
    job->live_pct_x10 = 0U;
    job->done = 0;
#ifdef _WIN32
    job->thread_handle = CreateThread(NULL, 0, win_gpu_tail_proc, job, 0, NULL);
    return (job->thread_handle != NULL) ? 0 : -1;
#else
    return (pthread_create(&job->thread_handle, NULL, posix_gpu_tail_proc, job) == 0) ? 0 : -1;
#endif
}

static void gpu_tail_job_join(GpuTailJob *job) {
#ifdef _WIN32
    WaitForSingleObject(job->thread_handle, INFINITE);
    CloseHandle(job->thread_handle);
    job->thread_handle = NULL;
#else
    pthread_join(job->thread_handle, NULL);
#endif
}

/* ============================================================================
 * 5. ПРОХОД ПО ТОМАМ: MOD-30 + КОРЗИННОЕ РЕШЕТО (ДО 10^8) + HIT PREFETCH + .IDX
 * ============================================================================ */
#if WAVE_X86_RUNTIME_DISPATCH
__attribute__((target("avx2")))
static void sieve_chunk_avx2_mod30(
    const uint8_t **io_p_cur,
    const uint8_t *p_end,
    uint64_t *io_p,
    uint32_t *io_p_mod30,
    const uint8_t *hg2_mod30,
    uint8_t *win_bits,
    const BlockCrtFilterL1 *crt,
    uint64_t cur_b_lo,
    double b_double,
    uint64_t bl,
    uint64_t p_avx_max,
    HitPrefetchRing *hring,
    uint64_t *io_waves,
    uint64_t *io_act_long,
    uint64_t *io_sleep
) {
    const uint8_t *p_cur = *io_p_cur;
    uint64_t p = *io_p;
    uint32_t p_mod30 = *io_p_mod30;
    uint64_t l_waves = *io_waves, l_act_long = *io_act_long, l_sleep = *io_sleep;

    __m256d vb = _mm256_set1_pd(b_double);
    uint64_t pv_curr[4] = {0}, pv_next[4] = {0};
    uint32_t mv_curr[4] = {0}, mv_next[4] = {0};

    const uint8_t *save_cur = p_cur;
    uint64_t save_p = p;
    uint32_t save_m = p_mod30;

    for (int k = 0; k < 4; k++) {
        uint8_t b_raw = *p_cur++;
        if (__builtin_expect(b_raw < 255, 1)) {
            p += ((uint64_t)b_raw << 1);
            p_mod30 += hg2_mod30[b_raw];
            if (p_mod30 >= 30U) p_mod30 -= 30U;
        } else {
            uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
            p_cur += 2;
            p += (hg << 1);
            p_mod30 = (uint32_t)(p % 30ULL);
        }
        pv_curr[k] = p;
        mv_curr[k] = p_mod30;
    }

    if (__builtin_expect(pv_curr[3] > p_avx_max, 0)) {
        p_cur   = save_cur;
        p       = save_p;
        p_mod30 = save_m;
    } else {
        __m256d vp_curr = _mm256_set_pd(
            (double)(int64_t)pv_curr[3],
            (double)(int64_t)pv_curr[2],
            (double)(int64_t)pv_curr[1],
            (double)(int64_t)pv_curr[0]
        );
        __m256d vq_curr = _mm256_div_pd(vb, vp_curr);

        while (1) {
            int has_next = 0;
            __m256d vq_next = _mm256_setzero_pd();

            if (__builtin_expect(p_cur + 12 <= p_end, 1)) {
                save_cur = p_cur;
                save_p   = p;
                save_m   = p_mod30;

                for (int k = 0; k < 4; k++) {
                    uint8_t b_raw = *p_cur++;
                    if (__builtin_expect(b_raw < 255, 1)) {
                        p += ((uint64_t)b_raw << 1);
                        p_mod30 += hg2_mod30[b_raw];
                        if (p_mod30 >= 30U) p_mod30 -= 30U;
                    } else {
                        uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                        p_cur += 2;
                        p += (hg << 1);
                        p_mod30 = (uint32_t)(p % 30ULL);
                    }
                    pv_next[k] = p;
                    mv_next[k] = p_mod30;
                }

                if (__builtin_expect(pv_next[3] <= p_avx_max, 1)) {
                    __builtin_prefetch(p_cur + 256, 0, 1);
                    __m256d vp_next = _mm256_set_pd(
                        (double)(int64_t)pv_next[3],
                        (double)(int64_t)pv_next[2],
                        (double)(int64_t)pv_next[1],
                        (double)(int64_t)pv_next[0]
                    );
                    vq_next  = _mm256_div_pd(vb, vp_next);
                    has_next = 1;
                } else {
                    p_cur   = save_cur;
                    p       = save_p;
                    p_mod30 = save_m;
                }
            }

            double qd[4] __attribute__((aligned(32)));
            _mm256_store_pd(qd, vq_curr);
            l_waves += 4ULL;

            for (int k = 0; k < 4; k++) {
                uint64_t pk = pv_curr[k];
                uint64_t qk = (uint64_t)(int64_t)qd[k];
                int64_t  rk = (int64_t)(cur_b_lo - qk * pk);
                if (rk < 0) rk += (int64_t)pk;
                else if ((uint64_t)rk >= pk) rk -= (int64_t)pk;
                uint64_t rem = (uint64_t)rk;

                uint64_t u0  = (rem == 0ULL) ? 0ULL : (pk - rem);
                uint64_t c30 = (uint64_t)C30_LUT[mv_curr[k]];
                uint64_t neg_inv30 = ((c30 * pk - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

                uint64_t d2 = neg_inv30 << 1; if (d2 >= pk) d2 -= pk;
                uint64_t d4 = d2 << 1;        if (d4 >= pk) d4 -= pk;
                uint64_t d6 = d4 + d2;        if (d6 >= pk) d6 -= pk;

                uint64_t j0 = u0 + neg_inv30; if (j0 >= pk) j0 -= pk;
                uint64_t j1 = j0 + d6;        if (j1 >= pk) j1 -= pk;
                uint64_t j2 = j1 + d4;        if (j2 >= pk) j2 -= pk;
                uint64_t j3 = j2 + d2;        if (j3 >= pk) j3 -= pk;

                uint64_t s2  = u0 << 1; if (s2 >= pk) s2 -= pk;
                uint64_t sym = (s2 == 0ULL) ? (pk - 1ULL) : (s2 - 1ULL);
                uint64_t j4 = (sym >= j3) ? (sym - j3) : (pk + sym - j3);
                uint64_t j5 = (sym >= j2) ? (sym - j2) : (pk + sym - j2);
                uint64_t j6 = (sym >= j1) ? (sym - j1) : (pk + sym - j1);
                uint64_t j7 = (sym >= j0) ? (sym - j0) : (pk + sym - j0);

                uint64_t any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |
                                    (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;
                if (__builtin_expect(any_hit == 0ULL, 1)) {
                    l_sleep += 8ULL;
                } else {
                    uint64_t h0 = (j0 < bl), h1 = (j1 < bl), h2 = (j2 < bl), h3 = (j3 < bl);
                    uint64_t h4 = (j4 < bl), h5 = (j5 < bl), h6 = (j6 < bl), h7 = (j7 < bl);
                    uint64_t hits = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
                    l_act_long += hits;
                    l_sleep    += 8ULL - hits;
                    if (h0) hit_ring_push_crt(hring, win_bits, crt, j0, 0x01U);
                    if (h1) hit_ring_push_crt(hring, win_bits, crt, j1, 0x02U);
                    if (h2) hit_ring_push_crt(hring, win_bits, crt, j2, 0x04U);
                    if (h3) hit_ring_push_crt(hring, win_bits, crt, j3, 0x08U);
                    if (h4) hit_ring_push_crt(hring, win_bits, crt, j4, 0x10U);
                    if (h5) hit_ring_push_crt(hring, win_bits, crt, j5, 0x20U);
                    if (h6) hit_ring_push_crt(hring, win_bits, crt, j6, 0x40U);
                    if (h7) hit_ring_push_crt(hring, win_bits, crt, j7, 0x80U);
                }
            }

            if (__builtin_expect(!has_next, 0)) break;
            pv_curr[0] = pv_next[0]; mv_curr[0] = mv_next[0];
            pv_curr[1] = pv_next[1]; mv_curr[1] = mv_next[1];
            pv_curr[2] = pv_next[2]; mv_curr[2] = mv_next[2];
            pv_curr[3] = pv_next[3]; mv_curr[3] = mv_next[3];
            vq_curr    = vq_next;
        }
    }

    *io_p_cur    = p_cur;
    *io_p        = p;
    *io_p_mod30  = p_mod30;
    *io_waves    = l_waves;
    *io_act_long = l_act_long;
    *io_sleep    = l_sleep;
}
#endif

EXPORT int64_t sieve_from_shards_mod30_c(
    uint64_t x_start_hi, uint64_t x_start_lo,
    uint64_t x_end_hi,   uint64_t x_end_lo,
    uint64_t max_base_p,
    uint64_t block_b30,
    int n_threads,
    int num_shards,
    const char **shard_paths,
    const char **idx_paths,
    uint64_t *out_found,
    uint64_t *out_first_x_hi, uint64_t *out_first_x_lo,
    uint64_t *out_last_x_hi,  uint64_t *out_last_x_lo,
    int *out_has_prime,
    uint64_t *out_total_base_waves,
    uint64_t *out_num_blocks,
    uint64_t *out_short_waves,
    uint64_t *out_active_long_rays,
    uint64_t *out_sleeping_rays,
    SieveProgressCb progress_cb
) {
    if (n_threads < 1) n_threads = 1;
    u128 eff_start = u128_make(x_start_hi, x_start_lo);
    u128 x_end     = u128_make(x_end_hi, x_end_lo);

    if (u128_lt(x_end, eff_start) || max_base_p < 7ULL || num_shards < 0) {
        *out_found = 0;
        *out_has_prime = 0;
        *out_total_base_waves = 0;
        *out_num_blocks = 0;
        *out_short_waves = 0;
        *out_active_long_rays = 0;
        *out_sleeping_rays = 0;
        return 0;
    }

    u128 b_start_global = u128_div_u64(eff_start, 30ULL);
    u128 b_end_global   = u128_div_u64(x_end, 30ULL);
    u128 total_b_128    = u128_add(u128_sub(b_end_global, b_start_global), u128_from_u64(1ULL));

    uint64_t blk_len = block_b30;
    if (u128_lt(total_b_128, u128_from_u64(blk_len))) {
        blk_len = u128_lo(total_b_128);
    }
    if (blk_len == 0ULL) blk_len = 1ULL;

    uint64_t max_win_bytes = ((blk_len + 7ULL) >> 3) << 3;
    uint8_t *win_bits = (uint8_t *)malloc((size_t)max_win_bytes);
    const size_t RBUF_CAP = 132ULL * 65536ULL + 4096ULL;
    uint8_t *rbuf0 = (uint8_t *)malloc(RBUF_CAP + 16);
    uint8_t *rbuf1 = (uint8_t *)malloc(RBUF_CAP + 16);
    if (!win_bits || !rbuf0 || !rbuf1) {
        free(win_bits); free(rbuf0); free(rbuf1);
        return -1;
    }

    const int MAX_CHUNK_TASKS = 2048;
#ifdef _WIN32
    ChunkTask *tasks = (ChunkTask *)_aligned_malloc((size_t)MAX_CHUNK_TASKS * sizeof(ChunkTask), 64);
#else
    ChunkTask *tasks = NULL;
    if (posix_memalign((void **)&tasks, 64, (size_t)MAX_CHUNK_TASKS * sizeof(ChunkTask)) != 0) tasks = NULL;
#endif
    if (!tasks) {
        free(win_bits); free(rbuf0); free(rbuf1);
        return -2;
    }

    /* Загрузка индексных таблиц .idx всех подключённых томов */
    size_t sh_alloc_n = (num_shards > 0) ? (size_t)num_shards : 1ULL;
    LoadedShardIndex *s_indices = (LoadedShardIndex *)calloc(sh_alloc_n, sizeof(LoadedShardIndex));
    uint64_t *sh_min_p  = (uint64_t *)calloc(sh_alloc_n, sizeof(uint64_t));
    uint64_t *sh_max_p  = (uint64_t *)calloc(sh_alloc_n, sizeof(uint64_t));
    uint64_t *sh_fsz    = (uint64_t *)calloc(sh_alloc_n, sizeof(uint64_t));
    uint64_t *sh_bytes  = (uint64_t *)calloc(sh_alloc_n, sizeof(uint64_t));
    const char **blk_paths = (const char **)calloc(sh_alloc_n, sizeof(const char *));
    LoadedShardIndex *blk_indices = (LoadedShardIndex *)calloc(sh_alloc_n, sizeof(LoadedShardIndex));
    if (!s_indices || !sh_min_p || !sh_max_p || !sh_fsz || !sh_bytes || !blk_paths || !blk_indices) {
        free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz); free(sh_bytes); free(blk_paths); free(blk_indices);
        free(win_bits); free(rbuf0); free(rbuf1);
#ifdef _WIN32
        _aligned_free(tasks);
#else
        free(tasks);
#endif
        return -2;
    }

    uint64_t total_shard_bytes = 0ULL;
    uint64_t disk_covered_p = 5ULL;
    for (int s = 0; s < num_shards; s++) {
        FILE *tfp = open_file_utf8(shard_paths[s], "rb");
        if (tfp) {
            int64_t sz = get_file_size_64(tfp);
            ShardHeader th;
            if (sz > (int64_t)sizeof(ShardHeader) && seek_file_64(tfp, 0ULL) == 0 &&
                fread(&th, sizeof(ShardHeader), 1, tfp) == 1 &&
                memcmp(th.magic, "WSHD0002", 8) == 0 && th.min_p_start < max_base_p) {
                sh_min_p[s] = th.min_p_start;
                sh_max_p[s] = th.max_p_covered;
                sh_fsz[s]   = (uint64_t)sz;
                if (th.max_p_covered > disk_covered_p) {
                    disk_covered_p = th.max_p_covered;
                }
                uint64_t stop_off = (uint64_t)sz;
                if (idx_paths && idx_paths[s]) {
                    IdxEntry *ent = NULL;
                    uint64_t cnt = 0ULL;
                    if (load_shard_index(idx_paths[s], th.data_bytes, th.last_prime, &ent, &cnt) == 0) {
                        s_indices[s].entries = ent;
                        s_indices[s].count   = cnt;
                        if (th.max_p_covered > max_base_p) {
                            uint64_t ub = idx_upper_bound_p(ent, cnt, max_base_p);
                            if (ub < cnt) {
                                stop_off = ent[ub].file_offset;
                            }
                        }
                        s_indices[s].stop_file_offset = stop_off;
                    }
                }
                if (stop_off > sizeof(ShardHeader)) {
                    sh_bytes[s] = stop_off - sizeof(ShardHeader);
                    total_shard_bytes += sh_bytes[s];
                }
            }
            fclose(tfp);
        }
    }

    /* Предварительная сборка пулов малых (<= 393 216) и средних (393 216 < p <= 3.5*10^8) волн.
     * С версии v5.5 оба пула безопасно отсекают числа < p^2, поэтому работают на всём диапазоне X >= 0
     * без отката в медленный атомарный L3-CPU и без чтения дисковых томов до X <= 1.225*10^17! */
    SmallWavePoolMod30 sm_pool;
    memset(&sm_pool, 0, sizeof(SmallWavePoolMod30));
    if (max_base_p >= 7ULL) {
        uint64_t small_cap = L2_TILE_BYTES;
        if (max_base_p < small_cap) small_cap = max_base_p;
        build_small_wave_pool_mod30(small_cap, &sm_pool);
    }

    MediumWavePoolMod30 med_pool;
    memset(&med_pool, 0, sizeof(MediumWavePoolMod30));
    if (sm_pool.count > 0ULL && max_base_p > sm_pool.max_p &&
        (blk_len >= 2ULL * MED_TILE_BYTES || max_base_p <= MED_MAX_P || num_shards == 0)) {
        uint64_t med_cap = MED_MAX_P;
        if (max_base_p < med_cap) med_cap = max_base_p;
        if (med_cap > sm_pool.max_p) {
            build_medium_wave_pool_mod30(sm_pool.max_p, med_cap, n_threads, &med_pool);
        }
    }

    BlockCrtFilterL1 blk_crt;
    block_crt_l1_alloc(&blk_crt);


    uint64_t total_blocks_est = u128_lo(u128_div_u64(
        u128_sub(u128_add(total_b_128, u128_from_u64(blk_len)), u128_from_u64(1ULL)),
        blk_len
    ));

#ifdef _OPENMP
    double t_sieve_start = omp_get_wtime();
    double t_last_report = t_sieve_start;
#endif

    uint64_t total_found = 0ULL;
    int has_prime = 0;
    u128 first_x = u128_from_u64(0);
    u128 last_x  = u128_from_u64(0);
    uint64_t num_blocks = 0ULL;

    uint64_t total_waves_used = 0ULL;
    uint64_t short_waves_cnt  = 0ULL;
    uint64_t active_long_cnt  = 0ULL;
    uint64_t sleeping_cnt     = 0ULL;

    enter_c_work();
    int m30_cancelled = 0;
    u128 cur_b = b_start_global;
    while (u128_le(cur_b, b_end_global)) {
        if (is_cancel_req()) { m30_cancelled = 1; break; }
        num_blocks++;
        u128 blk_end_b = u128_sub(u128_add(cur_b, u128_from_u64(blk_len)), u128_from_u64(1ULL));
        if (u128_gt(blk_end_b, b_end_global)) blk_end_b = b_end_global;
        uint64_t bl = u128_lo(u128_add(u128_sub(blk_end_b, cur_b), u128_from_u64(1ULL)));

        uint64_t n_words = (bl + 7ULL) >> 3;
        uint64_t tail_pad = (n_words << 3) - bl;
        if (tail_pad > 0ULL) {
            memset(win_bits + bl, 0, (size_t)tail_pad);
        }

        uint64_t cur_b_hi = u128_hi(cur_b);
        uint64_t cur_b_lo = u128_lo(cur_b);
        uint64_t p_safe   = compute_p_safe_mod30(cur_b);
        block_crt_l1_set_block(&blk_crt, cur_b_hi, cur_b_lo, sm_pool.max_p);

        uint64_t blk_waves_used  = 0ULL;
        uint64_t blk_short_waves = 0ULL;
        uint64_t blk_active_long = 0ULL;
        uint64_t blk_sleeping    = 0ULL;
        uint64_t bytes_done_in_block = 0ULL;
        uint64_t min_shard_p = 5ULL; /* Пропускаем p = 5 в первом томе: Mod-30 уже исключает кратные 5 */

        double t_l1_sec = 0.0, t_l2_sec = 0.0, t_io_wait = 0.0, t_fb_scan = 0.0, t_l3_omp = 0.0, t_l4_sec = 0.0, t_gpu_wait = 0.0, t_pop_sec = 0.0;
        int gpu_used_in_block = 0;
        uint64_t n_chunks = 0ULL, n_fb_chunks = 0ULL;
#ifdef _OPENMP
        double t_stage = omp_get_wtime();
#else
        (void)t_l1_sec; (void)t_l2_sec; (void)t_io_wait; (void)t_fb_scan; (void)t_l3_omp; (void)t_l4_sec; (void)t_gpu_wait; (void)t_pop_sec; (void)gpu_used_in_block;
        (void)n_chunks; (void)n_fb_chunks;
#endif

        /* Уровень 1: L2-тайлинг малых волн (7 <= p <= 393 216) */
        if (sm_pool.count > 0ULL) {
            sieve_small_waves_l2_tiled_mod30(win_bits, cur_b, bl, &sm_pool, n_threads);
            min_shard_p      = sm_pool.max_p;
            blk_waves_used  += sm_pool.count;
            blk_short_waves += sm_pool.count;
        } else {
            memset(win_bits, 0xFF, (size_t)bl);
        }

#ifdef _OPENMP
        if (progress_cb) {
            double now = omp_get_wtime();
            t_last_report = now;
            uint64_t b_tot = (total_shard_bytes > 0) ? total_shard_bytes : 1ULL;
            progress_cb(num_blocks, total_blocks_est, 0ULL, b_tot, blk_waves_used, now - t_sieve_start);
        }
#endif

#ifdef _OPENMP
        { double now = omp_get_wtime(); t_l1_sec = now - t_stage; t_stage = now; }
#endif

        /* Уровень 2: Двухступенчатое L2-решето средних волн (393 216 < p <= 3.5*10^8) */
        if (med_pool.count > 0ULL && min_shard_p == med_pool.min_p_excl) {
            sieve_medium_waves_bucket_mod30(win_bits, cur_b, bl, &med_pool, n_threads);
            min_shard_p      = med_pool.max_p;
            blk_waves_used  += med_pool.count;
            blk_short_waves += med_pool.count;
        }

        mask_mod30_boundaries(win_bits, cur_b, bl, b_start_global, b_end_global, eff_start, x_end);
#ifdef _OPENMP
        { double now = omp_get_wtime(); t_l2_sec = now - t_stage; t_stage = now; }
#endif

#ifdef _OPENMP
        if (progress_cb) {
            double now = omp_get_wtime();
            t_last_report = now;
            uint64_t b_tot = (total_shard_bytes > 0) ? total_shard_bytes : 1ULL;
            progress_cb(num_blocks, total_blocks_est, 0ULL, b_tot, blk_waves_used, now - t_sieve_start);
        }
#endif

        /* Уровень 3 + автобалансировка CPU/GPU (p*): делим волны (min_shard_p ; max_base_odd] */
        double b_double = (double)cur_b_hi * 18446744073709551616.0 + (double)cur_b_lo;
        uint64_t max_base_odd = (max_base_p & 1ULL) ? max_base_p : (max_base_p > 0ULL ? max_base_p - 1ULL : 0ULL);
        uint64_t tail_min_p   = (disk_covered_p > min_shard_p) ? disk_covered_p : min_shard_p;
        uint64_t cpu_p_limit  = max_base_p;

        GpuTailJob gpu_job;
        memset(&gpu_job, 0, sizeof(gpu_job));
        int gpu_started = 0;
        if (is_gpu_tail_env_enabled() && try_load_gpu_tail_dll() == 0) {
            uint64_t cand_tail_p = choose_cpu_gpu_split_p(b_double, bl, min_shard_p, disk_covered_p, max_base_odd, 0);
            if (gpu_tail_job_can_run(cand_tail_p, max_base_odd, bl, b_double)) {
                gpu_job.win_bits     = win_bits;
                gpu_job.cur_b_hi     = cur_b_hi;
                gpu_job.cur_b_lo     = cur_b_lo;
                gpu_job.bl           = bl;
                gpu_job.tail_min_p   = cand_tail_p;
                gpu_job.max_base_odd = max_base_odd;
                if (gpu_tail_job_start(&gpu_job) == 0) {
                    gpu_started = 1;
                    tail_min_p  = cand_tail_p;
                    cpu_p_limit = cand_tail_p;
                }
            }
        }

        uint64_t p_avx_min = (uint64_t)(b_double / 1125899906842624.0) + 1024ULL; /* 2^50: погрешность частного < 0.25 (запас 4x) */
        if (p_avx_min <= bl)          p_avx_min = bl + 1ULL;
        if (p_avx_min <= min_shard_p) p_avx_min = min_shard_p + 1ULL;
        uint64_t p_avx_max = (p_safe < cpu_p_limit) ? p_safe : cpu_p_limit;
        if (p_avx_max > (1ULL << 50)) p_avx_max = (1ULL << 50);
        uint64_t p_r0_quad_min = UINT64_MAX, p_r0_lin_min = UINT64_MAX, p_r0_max = 0ULL;
#if WAVE_HAS_R0_TAYLOR
        compute_r0_taylor_bounds_cpu(
            cur_b_hi, cur_b_lo, b_double, bl, min_shard_p, p_safe, cpu_p_limit, 0,
            &p_r0_quad_min, &p_r0_lin_min, &p_r0_max
        );
#endif

        /* Отбрасываем тома, покрытые L1+L2 (<= min_shard_p) или отданные GPU (>= cpu_p_limit) */
        int blk_num_shards = 0;
        uint64_t blk_shard_bytes = 0ULL;
        for (int s = 0; s < num_shards; s++) {
            if (sh_fsz[s] <= sizeof(ShardHeader)) continue;
            if (sh_max_p[s] <= min_shard_p || sh_min_p[s] >= cpu_p_limit) continue;
            uint64_t stop_off = (s_indices[s].stop_file_offset > sizeof(ShardHeader)) ? s_indices[s].stop_file_offset : sh_fsz[s];
            if (sh_max_p[s] > cpu_p_limit && s_indices[s].entries != NULL && s_indices[s].count > 0ULL) {
                uint64_t ub = idx_upper_bound_p(s_indices[s].entries, s_indices[s].count, cpu_p_limit);
                if (ub < s_indices[s].count && s_indices[s].entries[ub].file_offset < stop_off) {
                    stop_off = s_indices[s].entries[ub].file_offset;
                }
            }
            blk_paths[blk_num_shards]                    = shard_paths[s];
            blk_indices[blk_num_shards].entries          = s_indices[s].entries;
            blk_indices[blk_num_shards].count            = s_indices[s].count;
            blk_indices[blk_num_shards].stop_file_offset = stop_off;
            if (stop_off > sizeof(ShardHeader)) {
                blk_shard_bytes += (stop_off - sizeof(ShardHeader));
            }
            blk_num_shards++;
        }

        int reader_err = 0;
        if (blk_num_shards > 0 && min_shard_p < cpu_p_limit) {
        AsyncShardReader reader;
        reader.num_shards    = blk_num_shards;
        reader.shard_paths   = blk_paths;
        reader.shard_indices = blk_indices;
        reader.max_base_p    = cpu_p_limit;
        reader.rbuf_cap      = RBUF_CAP;
        reader.slots[0].data = rbuf0;
        reader.slots[1].data = rbuf1;
        async_reader_start(&reader);

        uint64_t cur_p_base = 3ULL;

        while (1) {
#ifdef _OPENMP
            double t_io0 = omp_get_wtime();
#endif
            DoubleBufSlot *slot = async_reader_acquire(&reader);
#ifdef _OPENMP
            t_io_wait += omp_get_wtime() - t_io0;
#endif
            if (slot->is_eof) {
                reader_err = reader.error_code;
                async_reader_release(&reader, 1);
                break;
            }
            n_chunks++;

            if (slot->chunk_base_p > 0ULL) {
                cur_p_base = slot->chunk_base_p;
            }

            const uint8_t *rbuf = slot->data;
            size_t nread = slot->nread;
            int s_idx = slot->shard_idx;
            uint64_t f_start = slot->file_start_off;
            uint64_t f_end   = f_start + (uint64_t)nread;

            int active_threads = (nread < 65536) ? 1 : n_threads;
            int num_tasks = 0;
            uint64_t next_chunk_base_p = cur_p_base;

            /* Однопроходная нарезка задач по .idx */
            const LoadedShardIndex *sidx_ptr = &blk_indices[s_idx];
            if (sidx_ptr->entries != NULL && sidx_ptr->count > 0ULL && nread >= 65536) {
                uint64_t i_lo = idx_lower_bound_off(sidx_ptr->entries, sidx_ptr->count, f_start);
                uint64_t i_hi = idx_lower_bound_off(sidx_ptr->entries, sidx_ptr->count, f_end);

                if (i_lo < i_hi && sidx_ptr->entries[i_lo].file_offset == f_start) {
                    uint64_t avail = i_hi - i_lo;
                    uint64_t step_idx = (avail + (uint64_t)MAX_CHUNK_TASKS - 1ULL) / (uint64_t)MAX_CHUNK_TASKS;
                    if (step_idx < 1ULL) step_idx = 1ULL;

                    for (uint64_t k = i_lo; k < i_hi && num_tasks < MAX_CHUNK_TASKS; k += step_idx) {
                        tasks[num_tasks].start_off = (size_t)(sidx_ptr->entries[k].file_offset - f_start);
                        tasks[num_tasks].base_p    = sidx_ptr->entries[k].base_p;
                        if (num_tasks > 0) {
                            tasks[num_tasks - 1].end_off = tasks[num_tasks].start_off;
                        }
                        num_tasks++;
                    }
                    tasks[num_tasks - 1].end_off = nread;

                    if (i_hi < sidx_ptr->count && sidx_ptr->entries[i_hi].file_offset == f_end) {
                        next_chunk_base_p = sidx_ptr->entries[i_hi].base_p;
                    } else {
                        const uint8_t *p_cur = rbuf + tasks[num_tasks - 1].start_off;
                        const uint8_t *p_end = rbuf + nread;
                        uint64_t p_tmp = tasks[num_tasks - 1].base_p;
                        while (p_cur < p_end) {
                            uint8_t b = *p_cur++;
                            uint64_t hg = __builtin_expect(b < 255, 1) ? b : ((uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8));
                            if (b == 255) p_cur += 2;
                            p_tmp += (hg << 1);
                        }
                        next_chunk_base_p = p_tmp;
                    }
                }
            }

            /* Резервный путь (если .idx отсутствует или чанк < 64 КиБ) */
            if (num_tasks == 0) {
                n_fb_chunks++;
#ifdef _OPENMP
                double t_fb0 = omp_get_wtime();
#endif
                int target_tasks = (cur_p_base < 1000000000ULL) ? 1024 : 256;
                num_tasks = (nread < 65536) ? 1 : target_tasks;
                if (num_tasks > (int)(nread / 512)) {
                    num_tasks = (int)(nread / 512);
                    if (num_tasks < 1) num_tasks = 1;
                }

                tasks[0].start_off = 0;
                for (int t = 1; t < num_tasks; t++) {
                    size_t pos = (nread * (size_t)t) / (size_t)num_tasks;
                    if (pos < tasks[t - 1].start_off) pos = tasks[t - 1].start_off;
                    while (pos < nread) {
                        if (rbuf[pos - 1] != 255 && (pos < 2 || rbuf[pos - 2] != 255)) break;
                        pos++;
                    }
                    tasks[t - 1].end_off = pos;
                    tasks[t].start_off   = pos;
                }
                tasks[num_tasks - 1].end_off = nread;

                uint64_t running_p = cur_p_base;
                for (int t = 0; t < num_tasks; t++) {
                    tasks[t].base_p = running_p;
                    const uint8_t *p_cur = rbuf + tasks[t].start_off;
                    const uint8_t *p_end = rbuf + tasks[t].end_off;
                    uint64_t dsum = 0;
                    while (p_cur < p_end) {
                        uint8_t b = *p_cur++;
                        if (__builtin_expect(b < 255, 1)) {
                            dsum += ((uint64_t)b << 1);
                        } else {
                            uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                            p_cur += 2;
                            dsum += (hg << 1);
                        }
                    }
                    running_p += dsum;
                }
                next_chunk_base_p = running_p;
#ifdef _OPENMP
                t_fb_scan += omp_get_wtime() - t_fb0;
#endif
            }

            uint64_t c_waves = 0, c_short = 0, c_act_long = 0, c_sleep = 0;
            uint64_t tasks_completed = 0;

            static const uint8_t HG2_MOD30[256] = {
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                 0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 0
            };

#ifdef _OPENMP
            double t_omp0 = omp_get_wtime();
            #pragma omp parallel for schedule(dynamic, 1) reduction(+:c_waves,c_short,c_act_long,c_sleep) num_threads(active_threads) if(active_threads > 1)
#endif
            for (int t = 0; t < num_tasks; t++) {
                if (__builtin_expect(is_cancel_req(), 0)) continue;
                const uint8_t *p_cur = rbuf + tasks[t].start_off;
                const uint8_t *p_end = rbuf + tasks[t].end_off;
                uint64_t p = tasks[t].base_p;
                uint32_t p_mod30 = (uint32_t)(p % 30ULL);

                uint64_t l_waves = 0, l_short = 0, l_act_long = 0, l_sleep = 0;
                HitPrefetchRing hring;
                hring.head  = 0U;
                hring.count = 0U;
				
#if WAVE_HAS_R0_TAYLOR
                if (__builtin_expect(p >= p_r0_quad_min && p < p_r0_max && (p_cur + 12 <= p_end), 1)) {
                    sieve_chunk_r0_taylor_mod30(
                        &p_cur, p_end, &p,
                        win_bits, &blk_crt, cur_b_hi, cur_b_lo, bl, p_r0_lin_min, p_r0_max,
                        &hring, &l_waves, &l_act_long, &l_sleep
                    );
                    p_mod30 = (uint32_t)(p % 30ULL);
                }
#endif
#if WAVE_X86_RUNTIME_DISPATCH
                if (__builtin_expect(cpu_has_avx2() && p >= p_avx_min && p < p_avx_max && (p_cur + 12 <= p_end), 1)) {
                    sieve_chunk_avx2_mod30(
                        &p_cur, p_end, &p, &p_mod30, HG2_MOD30,
                        win_bits, &blk_crt, cur_b_lo, b_double, bl, p_avx_max,
                        &hring, &l_waves, &l_act_long, &l_sleep
                    );
                }
#endif

                while (p_cur < p_end) {
                    uint8_t b = *p_cur++;
                    if (__builtin_expect(b < 255, 1)) {
                        p += ((uint64_t)b << 1);
                        p_mod30 += HG2_MOD30[b];
                        if (p_mod30 >= 30U) p_mod30 -= 30U;
                    } else {
                        uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                        p_cur += 2;
                        p += (hg << 1);
                        p_mod30 = (uint32_t)(p % 30ULL);
                    }

                    if (__builtin_expect(p <= min_shard_p, 0)) {
                        continue;
                    }
                    if (__builtin_expect(p > cpu_p_limit, 0)) {
                        break;
                    }

                    __builtin_prefetch(p_cur + 256, 0, 1);
                    l_waves++;

                    uint64_t rem = mod128_u64_fast(cur_b_hi, cur_b_lo, b_double, p);
                    uint64_t u0  = (rem == 0ULL) ? 0ULL : (p - rem);

                    uint64_t c30       = (uint64_t)C30_LUT[p_mod30];
                    uint64_t neg_inv30 = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;

                    uint64_t d2 = neg_inv30 << 1; if (d2 >= p) d2 -= p;
                    uint64_t d4 = d2 << 1;        if (d4 >= p) d4 -= p;
                    uint64_t d6 = d4 + d2;        if (d6 >= p) d6 -= p;

                    uint64_t j0 = u0 + neg_inv30; if (j0 >= p) j0 -= p;
                    uint64_t j1 = j0 + d6;        if (j1 >= p) j1 -= p;
                    uint64_t j2 = j1 + d4;        if (j2 >= p) j2 -= p;
                    uint64_t j3 = j2 + d2;        if (j3 >= p) j3 -= p;

                    uint64_t s2 = u0 << 1; if (s2 >= p) s2 -= p;
                    uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                    uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
                    uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
                    uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
                    uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);

                    if (__builtin_expect(p <= p_safe && p > bl, 1)) {
                        uint64_t any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |
                                            (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;
                        if (__builtin_expect(any_hit == 0ULL, 1)) {
                            l_sleep += 8ULL;
                        } else {
                            uint64_t h0 = (j0 < bl), h1 = (j1 < bl), h2 = (j2 < bl), h3 = (j3 < bl);
                            uint64_t h4 = (j4 < bl), h5 = (j5 < bl), h6 = (j6 < bl), h7 = (j7 < bl);
                            uint64_t hits = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
                            l_act_long += hits;
                            l_sleep    += 8ULL - hits;
                            if (h0) hit_ring_push_crt(&hring, win_bits, &blk_crt, j0, 0x01U);
                            if (h1) hit_ring_push_crt(&hring, win_bits, &blk_crt, j1, 0x02U);
                            if (h2) hit_ring_push_crt(&hring, win_bits, &blk_crt, j2, 0x04U);
                            if (h3) hit_ring_push_crt(&hring, win_bits, &blk_crt, j3, 0x08U);
                            if (h4) hit_ring_push_crt(&hring, win_bits, &blk_crt, j4, 0x10U);
                            if (h5) hit_ring_push_crt(&hring, win_bits, &blk_crt, j5, 0x20U);
                            if (h6) hit_ring_push_crt(&hring, win_bits, &blk_crt, j6, 0x40U);
                            if (h7) hit_ring_push_crt(&hring, win_bits, &blk_crt, j7, 0x80U);
                        }
                    } else if (p <= p_safe) {
                        l_short++;
                        for (uint64_t j = j0; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x01U);
                        for (uint64_t j = j1; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x02U);
                        for (uint64_t j = j2; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x04U);
                        for (uint64_t j = j3; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x08U);
                        for (uint64_t j = j4; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x10U);
                        for (uint64_t j = j5; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x20U);
                        for (uint64_t j = j6; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x40U);
                        for (uint64_t j = j7; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &blk_crt, j, 0x80U);
                    } else {
                        int is_short = (p <= bl);
                        if (is_short) l_short++;

                        u128 p2 = u128_mul_u64(p, p);
                        u128 base_x = u128_mul_u64(cur_b_lo, 30ULL);
                        if (cur_b_hi != 0ULL) {
                            u128 hi_p = u128_mul_u64(cur_b_hi, 30ULL);
                            base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
                        }

                        uint64_t js[8] = { j0, j1, j2, j3, j4, j5, j6, j7 };
                        for (int ray = 0; ray < 8; ray++) {
                            uint64_t j = js[ray];
                            uint8_t mask = (uint8_t)(1U << ray);
                            while (j < bl) {
                                u128 cand = u128_add(base_x, u128_add(u128_mul_u64(j, 30ULL), u128_from_u64(R30[ray])));
                                if (!u128_lt(cand, p2)) break;
                                j += p;
                            }
                            if (j < bl) {
                                if (!is_short) l_act_long++;
                                for (; j < bl; j += p) hit_ring_push(&hring, win_bits, j, mask);
                            } else {
                                if (!is_short) l_sleep++;
                            }
                        }
                    }
                }

                hit_ring_flush(&hring, win_bits);

                c_waves    += l_waves;
                c_short    += l_short;
                c_act_long += l_act_long;
                c_sleep    += l_sleep;

#ifdef _OPENMP
                #pragma omp atomic
                tasks_completed++;

                if (progress_cb && omp_get_thread_num() == 0) {
                    double now = omp_get_wtime();
                    if (now - t_last_report >= 0.5) {
                        t_last_report = now;
                        uint64_t done_now = bytes_done_in_block + ((uint64_t)nread * tasks_completed) / (uint64_t)num_tasks;
                        uint64_t b_tot = (blk_shard_bytes >= done_now) ? blk_shard_bytes : done_now;
                        progress_cb(num_blocks, total_blocks_est, done_now, b_tot, blk_waves_used + (gpu_started ? __atomic_load_n(&gpu_job.live_waves, __ATOMIC_RELAXED) : 0ULL), now - t_sieve_start);
                    }
                }
#endif
            }

#ifdef _OPENMP
            t_l3_omp += omp_get_wtime() - t_omp0;
#endif

            blk_waves_used  += c_waves;
            blk_short_waves += c_short;
            blk_active_long += c_act_long;
            blk_sleeping    += c_sleep;
            bytes_done_in_block += nread;

#ifdef _OPENMP
            if (progress_cb) {
                double now = omp_get_wtime();
                if (now - t_last_report >= 0.5) {
                    t_last_report = now;
                    uint64_t b_tot = (blk_shard_bytes >= bytes_done_in_block) ? blk_shard_bytes : bytes_done_in_block;
                    progress_cb(num_blocks, total_blocks_est, bytes_done_in_block, b_tot, blk_waves_used + (gpu_started ? __atomic_load_n(&gpu_job.live_waves, __ATOMIC_RELAXED) : 0ULL), now - t_sieve_start);
                }
            }
#endif

            cur_p_base = next_chunk_base_p;
            int stop_now = (cur_p_base >= cpu_p_limit || is_cancel_req()) ? 1 : 0;
            async_reader_release(&reader, stop_now);
            if (stop_now) {
                while (1) {
                    DoubleBufSlot *rem_slot = async_reader_acquire(&reader);
                    int done = rem_slot->is_eof;
                    async_reader_release(&reader, 1);
                    if (done) break;
                }
                break;
            }
        }

        async_reader_join_and_destroy(&reader);
        }
        if (is_cancel_req()) {
            if (gpu_started) {
                if (g_gpu_request_cancel) g_gpu_request_cancel();
                gpu_tail_job_join(&gpu_job);
            }
            m30_cancelled = 1;
            break;
        }
        if (reader_err != 0) {
            leave_c_work();
            if (gpu_started) gpu_tail_job_join(&gpu_job);
            for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
            free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz); free(sh_bytes); free(blk_paths); free(blk_indices);
            block_crt_l1_free(&blk_crt); free_medium_wave_pool_mod30(&med_pool);
            free_small_wave_pool_mod30(&sm_pool);
            free(win_bits); free(rbuf0); free(rbuf1);
#ifdef _WIN32
            _aligned_free(tasks);
#else
            free(tasks);
#endif
            return reader_err;
        }

        /* Ожидание завершения фонового GPU-потока (если был запущен параллельно с L3) */
        int tail_done_by_gpu = 0;
        if (gpu_started) {
#ifdef _OPENMP
            double t_gw0 = omp_get_wtime();
#endif
            while (!__atomic_load_n(&gpu_job.done, __ATOMIC_ACQUIRE)) {
#ifdef _WIN32
                Sleep(200);
#else
                usleep(200000);
#endif
#ifdef _OPENMP
                if (progress_cb) {
                    double now = omp_get_wtime();
                    if (now - t_last_report >= 0.5) {
                        t_last_report = now;
                        uint32_t pct10 = __atomic_load_n(&gpu_job.live_pct_x10, __ATOMIC_RELAXED);
                        uint64_t gw    = __atomic_load_n(&gpu_job.live_waves, __ATOMIC_RELAXED);
                        progress_cb(num_blocks, total_blocks_est, (uint64_t)pct10, 1000ULL, blk_waves_used + gw, now - t_sieve_start);
                    }
                }
#endif
            }
            gpu_tail_job_join(&gpu_job);
#ifdef _OPENMP
            t_gpu_wait = omp_get_wtime() - t_gw0;
#endif
            if (gpu_job.rc == 0) {
                t_l4_sec         = gpu_job.elapsed_sec;
                blk_waves_used  += gpu_job.waves;
                blk_short_waves += gpu_job.short_w;
                blk_active_long += gpu_job.act_long;
                blk_sleeping    += gpu_job.sleep_r;
                tail_done_by_gpu = 1;
                gpu_used_in_block = 1;
            } else if (gpu_job.rc == WAVE_ERR_CANCELLED || is_cancel_req()) {
                m30_cancelled = 1;
                break;
            } else {
                printf("\n[GPU fallback rc=%lld -> CPU L4]\n", (long long)gpu_job.rc);
                fflush(stdout);
            }
        }

        /* Уровень 4 (CPU fallback): генерация хвоста волн (disk_covered_p ; max_base_p] на лету */
        if (!tail_done_by_gpu && tail_min_p < max_base_odd) {
#ifdef _OPENMP
            double t_l4_0 = omp_get_wtime();
#endif
            uint64_t tw = 0ULL, ts = 0ULL, ta = 0ULL, tsl = 0ULL;
            uint64_t p_avx_max_fb = (p_safe < max_base_odd) ? p_safe : max_base_odd;
            if (p_avx_max_fb > (1ULL << 50)) p_avx_max_fb = (1ULL << 50);
            int64_t tail_rc = sieve_tail_on_the_fly_mod30(
                win_bits, cur_b_hi, cur_b_lo, b_double, bl, p_safe, p_avx_min, p_avx_max_fb,
                tail_min_p, max_base_odd, n_threads,
                num_blocks, total_blocks_est, blk_waves_used, progress_cb,
                &tw, &ts, &ta, &tsl
            );
#ifdef _OPENMP
            t_l4_sec = omp_get_wtime() - t_l4_0;
#endif
            if (tail_rc != 0) {
                leave_c_work();
                for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
                free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz); free(sh_bytes); free(blk_paths); free(blk_indices);
                block_crt_l1_free(&blk_crt); free_medium_wave_pool_mod30(&med_pool);
                free_small_wave_pool_mod30(&sm_pool);
                free(win_bits); free(rbuf0); free(rbuf1);
#ifdef _WIN32
                _aligned_free(tasks);
#else
                free(tasks);
#endif
                return tail_rc;
            }
            blk_waves_used  += tw;
            blk_short_waves += ts;
            blk_active_long += ta;
            blk_sleeping    += tsl;
        }

        if (num_blocks == 1) {
            total_waves_used = blk_waves_used;
            short_waves_cnt  = blk_short_waves;
            active_long_cnt  = blk_active_long;
            sleeping_cnt     = blk_sleeping;
        } else {
            total_waves_used = blk_waves_used;
            short_waves_cnt  += blk_short_waves;
            active_long_cnt  += blk_active_long;
            sleeping_cnt     += blk_sleeping;
        }

#ifdef _OPENMP
        double t_pop0 = omp_get_wtime();
#endif
        uint64_t blk_found = popcnt_words_portable((const uint64_t *)win_bits, n_words, n_threads);

        if (blk_found > 0ULL) {
            u128 base_x = u128_mul_u64(cur_b_lo, 30ULL);
            if (cur_b_hi != 0ULL) {
                u128 hi_p = u128_mul_u64(cur_b_hi, 30ULL);
                base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
            }

            if (!has_prime) {
                for (uint64_t k = 0; k < bl; k++) {
                    uint8_t v = win_bits[k];
                    if (v) {
                        int b = __builtin_ctz((unsigned int)v);
                        u128 px = u128_add(base_x, u128_add(u128_mul_u64(k, 30ULL), u128_from_u64(R30[b])));
                        first_x = px;
                        has_prime = 1;
                        break;
                    }
                }
            }
            for (uint64_t k = bl; k > 0; k--) {
                uint8_t v = win_bits[k - 1ULL];
                if (v) {
                    int b = 7;
                    while (b > 0 && ((v >> b) & 1U) == 0U) b--;
                    u128 px = u128_add(base_x, u128_add(u128_mul_u64(k - 1ULL, 30ULL), u128_from_u64(R30[b])));
                    last_x = px;
                    break;
                }
            }
            total_found += blk_found;
        }

#ifdef _OPENMP
        t_pop_sec = omp_get_wtime() - t_pop0;
        if (gpu_used_in_block) {
            printf("\n[Profile blk.%llu] L1: %.1fs | L2: %.1fs | L3-CPU(p<=%.2fT): %.1fs | L4-GPU(p>%.2fT): %.1fs (K1:%.1f K2:%.1f K3:%.1f | wait:%.1fs) | wait.SSD: %.1fs | fallback: %llu/%llu (%.1fs) | popcnt: %.1fs\n",
                   (unsigned long long)num_blocks, t_l1_sec, t_l2_sec,
                   (double)tail_min_p * 1e-12, t_l3_omp,
                   (double)tail_min_p * 1e-12, t_l4_sec,
                   gpu_job.k1_sec, gpu_job.k2_sec, gpu_job.k3_sec, t_gpu_wait,
                   t_io_wait, (unsigned long long)n_fb_chunks, (unsigned long long)n_chunks, t_fb_scan, t_pop_sec);
        } else {
            printf("\n[Profile blk.%llu] L1: %.1fs | L2: %.1fs | L3-CPU: %.1fs | L4-tail: %.1fs | wait.SSD: %.1fs | fallback: %llu/%llu (%.1fs) | popcnt: %.1fs\n",
                   (unsigned long long)num_blocks, t_l1_sec, t_l2_sec, t_l3_omp, t_l4_sec, t_io_wait,
                   (unsigned long long)n_fb_chunks, (unsigned long long)n_chunks, t_fb_scan, t_pop_sec);
        }
        fflush(stdout);
#endif

        cur_b = u128_add(blk_end_b, u128_from_u64(1ULL));
    }

    leave_c_work();
#ifdef _OPENMP
    if (progress_cb && !m30_cancelled) {
        uint64_t b_tot = (total_shard_bytes > 0) ? total_shard_bytes : 1ULL;
        progress_cb(num_blocks, num_blocks, b_tot, b_tot, total_waves_used, omp_get_wtime() - t_sieve_start);
    }
#endif

    for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
    free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz); free(sh_bytes); free(blk_paths); free(blk_indices);
    block_crt_l1_free(&blk_crt); free_medium_wave_pool_mod30(&med_pool);
    free_small_wave_pool_mod30(&sm_pool);
    free(win_bits);
    free(rbuf0);
    free(rbuf1);
#ifdef _WIN32
    _aligned_free(tasks);
#else
    free(tasks);
#endif

    *out_found = total_found;
    *out_first_x_hi = u128_hi(first_x);
    *out_first_x_lo = u128_lo(first_x);
    *out_last_x_hi  = u128_hi(last_x);
    *out_last_x_lo  = u128_lo(last_x);
    *out_has_prime  = has_prime;
    *out_total_base_waves = total_waves_used;
    *out_num_blocks = num_blocks;
    *out_short_waves = short_waves_cnt;
    *out_active_long_rays = active_long_cnt;
    *out_sleeping_rays = sleeping_cnt;
    return m30_cancelled ? WAVE_ERR_CANCELLED : 0;
}
/* ============================================================================
 * 6. МНОГОБЛОЧНОЕ «СУПЕР-ОКНО» v4 (2-БАЙТОВОЕ СЖАТИЕ ПОЛОС + НЕБЛОКИРУЮЩИЙ GPU)
 * Оптимизации v4:
 *   - 2x сжатие временных корзин (2.12 байта/удар вместо 4 байт):
 *     Каждый блок (до 8 ГиБ) делится на 256 макро-полос по 32 МиБ (2^25 байт).
 *     Внутри макро-полосы 512 подполос по 64 КиБ x 8 лучей = 4096 бакетов.
 *     Накопитель макро-полосы (65 535 ударов = 256 КиБ) за 1 проход подсчётом
 *     раскладывает 16-битные смещения (uint16_t) по 4096 бакетам напрямую в 32-МиБ
 *     буфер записи (93.8 ГиБ -> ~49.8 ГиБ, укладывается в SLC-кэш NVMe).
 *   - Полное отделение очереди GPU от блокировки диска C:
 *     Поток GPU при пустом пуле свободных буферов мгновенно выделяет временный
 *     резервный 32-МиБ буфер (до 1.5 ГиБ) и НИКОГДА не ждёт диск (gpu.stall = 0.0s);
 *     фоновый писатель сразу освобождает временный буфер после fwrite.
 *   - 2-поточный SuperApplyJob в Проходе 2 с кэш-локальным накатом 64-КиБ подполос.
 * ============================================================================ */
#define SUPER_MACRO_SHIFT     25U                              /* 32 МиБ (2^25 байт) на макро-полосу */
#define SUPER_MACRO_MASK      ((1ULL << SUPER_MACRO_SHIFT) - 1ULL)
#define SUPER_MACRO_STRIPES   256U                             /* Покрывает блоки до 8 ГиБ */
#define SUPER_SUB_BUCKETS     4096U                            /* 512 подполос (64 КиБ) x 8 лучей */
#define SUPER_ACC_CAP         65535U                           /* 256 КиБ накопитель на (блок, макро-полоса); <= 65535 гарантирует отсутствие переполнения uint16_t */
#define SUPER_TL_CAP          1024U                            /* 4 КиБ на (блок, макро-полоса) в потоке */
#define SUPER_REC_MAGIC_DENSE  0x53573034U                     /* "SW04": старый 2-байтовый формат (совместимость) */
#define SUPER_REC_MAGIC_SPARSE 0x53573035U                     /* "SW05": хвостовой 4-байтовый формат (< 512 ударов) */
#define SUPER_REC_MAGIC_RICE   0x53573036U                     /* "SW06": сортировка + дельта Голомба — Райса (~1.69 Б/удар) */
#define SUPER_RICE_TMP_BYTES   262144U                         /* 256 КиБ рабочий буфер кодирования на блок */

/* Константы SUPER_CRT_M0..M4 и build_super_crt_tpl определены выше в общем разделе CRT */
#define SUPER_WR_BUF_BYTES    (32ULL * 1024ULL * 1024ULL)      /* 32 МиБ на буфер записи */
#define SUPER_WR_CPU_SOFT_MB  768ULL                           /* Потолок без ожидания для CPU-потоков */
#define SUPER_WR_MAX_POOL_MB  1536ULL                          /* Потолок пула (GPU никогда не ждёт диск до 1.5 ГиБ) */

static inline void super_divmod_bl(
    uint64_t j, uint64_t bl, uint64_t inv_bl,
    uint64_t *out_b, uint64_t *out_off
) {
    if (__builtin_expect(bl <= 1ULL, 0)) {
        *out_b   = j;
        *out_off = 0ULL;
        return;
    }
    uint64_t b   = (uint64_t)(((u128)j * (u128)inv_bl) >> 64);
    uint64_t off = j - b * bl;
    if (off >= bl) {
        off -= bl;
        b++;
    }
    *out_b   = b;
    *out_off = off;
}

typedef struct {
    uint32_t magic;      /* SUPER_REC_MAGIC_RICE / DENSE / SPARSE */
    uint32_t macro_s;    /* 0 .. 255 */
    uint32_t hit_count;  /* число попаданий в записи */
} SuperRecHeader;

typedef struct {
    uint32_t payload_bytes; /* размер битового потока в байтах (кратен 8, включая 8-байтный guard) */
    uint32_t rice_k;        /* параметр Райса k в [4..20] */
} SuperRiceHeader;

typedef struct {
    uint32_t *buf;       /* [SUPER_ACC_CAP] упакованные 28-битные удары внутри 32-МиБ полосы */
    uint32_t  count;
    uint32_t  pad;
} SuperStripeAcc;

typedef struct SuperBufNode {
    uint8_t             *buf;
    int                  is_overflow;
    struct SuperBufNode *next;
} SuperBufNode;

typedef struct SuperWriteNode {
    int                    blk;
    uint8_t               *buf;
    size_t                 bytes;
    int                    is_overflow;
    struct SuperWriteNode *next;
} SuperWriteNode;

typedef struct {
    int              num_blocks;
    int              ram_blk;
    uint64_t         blk_len;
    size_t           buf_cap_bytes;
    char           **file_paths;
    FILE           **fps;
    uint8_t        **blk_bufs;       /* [b] -> текущий активный 32-МиБ буфер блока b */
    size_t          *blk_bytes;      /* [b] -> текущее заполнение blk_bufs[b] в байтах */
    int             *blk_is_ovf;     /* [b] -> является ли blk_bufs[b] временным резервным */
    SuperStripeAcc  *acc;            /* [b * 256 + macro_s] -> накопитель перед сжатием Голомба — Райса */
    uint16_t       **blk_sort_tmp;   /* [b] -> [SUPER_ACC_CAP] буфер сортировки (128 КиБ/блок) */
    uint8_t        **blk_rice_tmp;   /* [b] -> [SUPER_RICE_TMP_BYTES] буфер кодирования (256 КиБ/блок) */

    /* CRT-предфильтр малых простых 7..67 (read-only в Проходе 1) */
    int              crt_enabled;
    uint8_t         *crt_t0;
    uint8_t         *crt_t1;
    uint8_t         *crt_t2;
    uint8_t         *crt_t3;
    uint8_t         *crt_t4;
    uint32_t        *blk_crt_mod;    /* [b * 5 + 0..4]: b_start_blk[b] % M_i */

    /* Список свободных буферов и неограниченная очередь на фоновую запись */
    SuperBufNode    *free_head;
    int              free_cnt;
    int              base_free_target;

    SuperWriteNode  *wr_head;
    SuperWriteNode  *wr_tail;
    int              wr_cnt;
    int              wr_stop;
    int              wr_thread_started;

    uint64_t         cur_alloc_bytes;
    uint64_t         cpu_soft_bytes;
    uint64_t         max_pool_bytes;
    uint64_t         overflow_allocs;
    uint64_t         bytes_written;
    uint64_t         hits_written;
    double           disk_write_sec;
    double           cpu_stall_sec;
    double           gpu_stall_sec;
    volatile int     write_err;

#ifdef _WIN32
    CRITICAL_SECTION  *blk_mtx;
    CRITICAL_SECTION   q_mtx;
    CONDITION_VARIABLE cv_free;
    CONDITION_VARIABLE cv_wr;
    HANDLE             wr_thread;
#else
    pthread_mutex_t   *blk_mtx;
    pthread_mutex_t    q_mtx;
    pthread_cond_t     cv_free;
    pthread_cond_t     cv_wr;
    pthread_t          wr_thread;
#endif
} SuperHitWriter;

typedef struct {
    uint32_t *buf;           /* [b * 256 + macro_s][SUPER_TL_CAP] */
    uint32_t *cnt;           /* [b * 256 + macro_s] */
    uint32_t *spare_acc_buf; /* [SUPER_ACC_CAP] сменный 256-КиБ накопитель для lock-free кодирования Райса */
    uint16_t *sort_tmp;      /* [SUPER_ACC_CAP] 128-КиБ рабочий буфер сортировки потока */
    uint8_t  *rice_tmp;      /* [SUPER_RICE_TMP_BYTES] 256-КиБ рабочий буфер кодирования потока */
    int       num_blocks;
} SuperThreadLocalBuf;

static int super_tl_alloc(SuperThreadLocalBuf *tl, int num_blocks) {
    memset(tl, 0, sizeof(*tl));
    tl->num_blocks = num_blocks;
    if (num_blocks <= 1) return 0;
    size_t slots = (size_t)num_blocks * SUPER_MACRO_STRIPES;
    tl->buf = (uint32_t *)malloc(slots * SUPER_TL_CAP * sizeof(uint32_t));
    tl->cnt = (uint32_t *)calloc(slots, sizeof(uint32_t));
    if (!tl->buf || !tl->cnt) {
        free(tl->buf); free(tl->cnt);
        memset(tl, 0, sizeof(*tl));
        return -1;
    }
    tl->spare_acc_buf = (uint32_t *)malloc((size_t)SUPER_ACC_CAP * sizeof(uint32_t));
    tl->sort_tmp      = (uint16_t *)malloc((size_t)SUPER_ACC_CAP * sizeof(uint16_t));
    tl->rice_tmp      = (uint8_t  *)malloc((size_t)SUPER_RICE_TMP_BYTES);
    if (!tl->spare_acc_buf || !tl->sort_tmp || !tl->rice_tmp) {
        free(tl->spare_acc_buf); free(tl->sort_tmp); free(tl->rice_tmp);
        tl->spare_acc_buf = NULL; tl->sort_tmp = NULL; tl->rice_tmp = NULL;
    }
    return 0;
}

static void super_tl_free(SuperThreadLocalBuf *tl) {
    if (!tl) return;
    free(tl->buf);
    free(tl->cnt);
    free(tl->spare_acc_buf);
    free(tl->sort_tmp);
    free(tl->rice_tmp);
    memset(tl, 0, sizeof(*tl));
}

static void super_writer_bg_loop(SuperHitWriter *w) {
    while (1) {
        SuperWriteNode *wnode = NULL;
#ifdef _WIN32
        EnterCriticalSection(&w->q_mtx);
        while (w->wr_head == NULL && !w->wr_stop) {
            SleepConditionVariableCS(&w->cv_wr, &w->q_mtx, INFINITE);
        }
        if (w->wr_head == NULL && w->wr_stop) {
            LeaveCriticalSection(&w->q_mtx);
            break;
        }
        wnode = w->wr_head;
        w->wr_head = wnode->next;
        if (w->wr_head == NULL) w->wr_tail = NULL;
        w->wr_cnt--;
        LeaveCriticalSection(&w->q_mtx);
#else
        pthread_mutex_lock(&w->q_mtx);
        while (w->wr_head == NULL && !w->wr_stop) {
            pthread_cond_wait(&w->cv_wr, &w->q_mtx);
        }
        if (w->wr_head == NULL && w->wr_stop) {
            pthread_mutex_unlock(&w->q_mtx);
            break;
        }
        wnode = w->wr_head;
        w->wr_head = wnode->next;
        if (w->wr_head == NULL) w->wr_tail = NULL;
        w->wr_cnt--;
        pthread_mutex_unlock(&w->q_mtx);
#endif

        if (wnode->bytes > 0 && __atomic_load_n(&w->write_err, __ATOMIC_RELAXED) == 0 && !is_cancel_req()) {
#ifdef _OPENMP
            double t0 = omp_get_wtime();
#endif
            size_t wrote = fwrite(wnode->buf, 1, wnode->bytes, w->fps[wnode->blk]);
#ifdef _OPENMP
            w->disk_write_sec += omp_get_wtime() - t0;
#endif
            if (wrote != wnode->bytes) {
                __atomic_store_n(&w->write_err, 1, __ATOMIC_RELAXED);
            } else {
                w->bytes_written += (uint64_t)wnode->bytes;
            }
        }

        uint8_t *done_buf = wnode->buf;
        int      was_ovf  = wnode->is_overflow;
        free(wnode);

        /* Возвращаем буфер в пул свободных или освобождаем лишний резервный буфер */
        int free_now = 0;
#ifdef _WIN32
        EnterCriticalSection(&w->q_mtx);
        if (was_ovf && w->free_cnt >= w->base_free_target) {
            w->cur_alloc_bytes -= (uint64_t)w->buf_cap_bytes;
            free_now = 1;
        } else {
            SuperBufNode *bnode = (SuperBufNode *)malloc(sizeof(SuperBufNode));
            if (bnode) {
                bnode->buf         = done_buf;
                bnode->is_overflow = was_ovf;
                bnode->next        = w->free_head;
                w->free_head       = bnode;
                w->free_cnt++;
                WakeConditionVariable(&w->cv_free);
            } else {
                w->cur_alloc_bytes -= (uint64_t)w->buf_cap_bytes;
                free_now = 1;
            }
        }
        LeaveCriticalSection(&w->q_mtx);
#else
        pthread_mutex_lock(&w->q_mtx);
        if (was_ovf && w->free_cnt >= w->base_free_target) {
            w->cur_alloc_bytes -= (uint64_t)w->buf_cap_bytes;
            free_now = 1;
        } else {
            SuperBufNode *bnode = (SuperBufNode *)malloc(sizeof(SuperBufNode));
            if (bnode) {
                bnode->buf         = done_buf;
                bnode->is_overflow = was_ovf;
                bnode->next        = w->free_head;
                w->free_head       = bnode;
                w->free_cnt++;
                pthread_cond_signal(&w->cv_free);
            } else {
                w->cur_alloc_bytes -= (uint64_t)w->buf_cap_bytes;
                free_now = 1;
            }
        }
        pthread_mutex_unlock(&w->q_mtx);
#endif
        if (free_now) {
            free(done_buf);
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI win_super_writer_proc(LPVOID arg) { super_writer_bg_loop((SuperHitWriter *)arg); return 0; }
#else
static void *posix_super_writer_proc(void *arg) { super_writer_bg_loop((SuperHitWriter *)arg); return NULL; }
#endif

static uint8_t *super_writer_swap_buffer(
    SuperHitWriter *w,
    int b,
    uint8_t *full_buf,
    size_t full_bytes,
    int full_is_ovf,
    int is_gpu_caller,
    int *out_new_is_ovf
) {
#ifdef _OPENMP
    double t0 = omp_get_wtime();
#endif
    uint8_t *fresh = NULL;
    int new_ovf = 0;

    SuperWriteNode *wnode = NULL;
    if (full_bytes > 0) {
        wnode = (SuperWriteNode *)malloc(sizeof(SuperWriteNode));
        if (wnode) {
            wnode->blk         = b;
            wnode->buf         = full_buf;
            wnode->bytes       = full_bytes;
            wnode->is_overflow = full_is_ovf;
            wnode->next        = NULL;
        }
    }

#ifdef _WIN32
    EnterCriticalSection(&w->q_mtx);
    if (wnode) {
        if (w->wr_tail) w->wr_tail->next = wnode;
        else w->wr_head = wnode;
        w->wr_tail = wnode;
        w->wr_cnt++;
        WakeConditionVariable(&w->cv_wr);
    } else if (full_bytes > 0) {
        __atomic_store_n(&w->write_err, 1, __ATOMIC_RELAXED);
        free(full_buf);
    } else {
        free(full_buf);
    }

    if (w->free_head != NULL) {
        SuperBufNode *bnode = w->free_head;
        w->free_head = bnode->next;
        w->free_cnt--;
        fresh   = bnode->buf;
        new_ovf = bnode->is_overflow;
        free(bnode);
        LeaveCriticalSection(&w->q_mtx);
    } else {
        uint64_t limit = is_gpu_caller ? w->max_pool_bytes : w->cpu_soft_bytes;
        int can_grow = (w->cur_alloc_bytes + (uint64_t)w->buf_cap_bytes <= limit) ? 1 : 0;
        if (can_grow) {
            w->cur_alloc_bytes += (uint64_t)w->buf_cap_bytes;
            w->overflow_allocs++;
            LeaveCriticalSection(&w->q_mtx);

            fresh = (uint8_t *)malloc(w->buf_cap_bytes);
            if (fresh != NULL) {
                new_ovf = 1;
            } else {
                EnterCriticalSection(&w->q_mtx);
                w->cur_alloc_bytes -= (uint64_t)w->buf_cap_bytes;
                while (w->free_head == NULL) {
                    SleepConditionVariableCS(&w->cv_free, &w->q_mtx, INFINITE);
                }
                SuperBufNode *bnode = w->free_head;
                w->free_head = bnode->next;
                w->free_cnt--;
                fresh   = bnode->buf;
                new_ovf = bnode->is_overflow;
                free(bnode);
                LeaveCriticalSection(&w->q_mtx);
            }
        } else {
            while (w->free_head == NULL) {
                SleepConditionVariableCS(&w->cv_free, &w->q_mtx, INFINITE);
            }
            SuperBufNode *bnode = w->free_head;
            w->free_head = bnode->next;
            w->free_cnt--;
            fresh   = bnode->buf;
            new_ovf = bnode->is_overflow;
            free(bnode);
            LeaveCriticalSection(&w->q_mtx);
        }
    }
#else
    pthread_mutex_lock(&w->q_mtx);
    if (wnode) {
        if (w->wr_tail) w->wr_tail->next = wnode;
        else w->wr_head = wnode;
        w->wr_tail = wnode;
        w->wr_cnt++;
        pthread_cond_signal(&w->cv_wr);
    } else if (full_bytes > 0) {
        __atomic_store_n(&w->write_err, 1, __ATOMIC_RELAXED);
        free(full_buf);
    } else {
        free(full_buf);
    }

    if (w->free_head != NULL) {
        SuperBufNode *bnode = w->free_head;
        w->free_head = bnode->next;
        w->free_cnt--;
        fresh   = bnode->buf;
        new_ovf = bnode->is_overflow;
        free(bnode);
        pthread_mutex_unlock(&w->q_mtx);
    } else {
        uint64_t limit = is_gpu_caller ? w->max_pool_bytes : w->cpu_soft_bytes;
        int can_grow = (w->cur_alloc_bytes + (uint64_t)w->buf_cap_bytes <= limit) ? 1 : 0;
        if (can_grow) {
            w->cur_alloc_bytes += (uint64_t)w->buf_cap_bytes;
            w->overflow_allocs++;
            pthread_mutex_unlock(&w->q_mtx);

            fresh = (uint8_t *)malloc(w->buf_cap_bytes);
            if (fresh != NULL) {
                new_ovf = 1;
            } else {
                pthread_mutex_lock(&w->q_mtx);
                w->cur_alloc_bytes -= (uint64_t)w->buf_cap_bytes;
                while (w->free_head == NULL) {
                    pthread_cond_wait(&w->cv_free, &w->q_mtx);
                }
                SuperBufNode *bnode = w->free_head;
                w->free_head = bnode->next;
                w->free_cnt--;
                fresh   = bnode->buf;
                new_ovf = bnode->is_overflow;
                free(bnode);
                pthread_mutex_unlock(&w->q_mtx);
            }
        } else {
            while (w->free_head == NULL) {
                pthread_cond_wait(&w->cv_free, &w->q_mtx);
            }
            SuperBufNode *bnode = w->free_head;
            w->free_head = bnode->next;
            w->free_cnt--;
            fresh   = bnode->buf;
            new_ovf = bnode->is_overflow;
            free(bnode);
            pthread_mutex_unlock(&w->q_mtx);
        }
    }
#endif

#ifdef _OPENMP
    double dt = omp_get_wtime() - t0;
    if (dt > 0.0005) {
        if (is_gpu_caller) {
            #pragma omp atomic
            w->gpu_stall_sec += dt;
        } else {
            #pragma omp atomic
            w->cpu_stall_sec += dt;
        }
    }
#endif
    *out_new_is_ovf = new_ovf;
    return fresh;
}



static inline int super_crt_survives(
    const SuperHitWriter *w,
    int b,
    uint64_t off_in_blk,
    uint8_t bit_mask
) {
    const uint32_t *bm = w->blk_crt_mod + (size_t)b * 5ULL;
    if ((w->crt_t0[(bm[0] + off_in_blk) % (uint64_t)SUPER_CRT_M0] & bit_mask) == 0U) return 0;
    if ((w->crt_t1[(bm[1] + off_in_blk) % (uint64_t)SUPER_CRT_M1] & bit_mask) == 0U) return 0;
    if ((w->crt_t2[(bm[2] + off_in_blk) % (uint64_t)SUPER_CRT_M2] & bit_mask) == 0U) return 0;
    if ((w->crt_t3[(bm[3] + off_in_blk) % (uint64_t)SUPER_CRT_M3] & bit_mask) == 0U) return 0;
    if ((w->crt_t4[(bm[4] + off_in_blk) % (uint64_t)SUPER_CRT_M4] & bit_mask) == 0U) return 0;
    return 1;
}

static inline uint64_t super_load_u64_unaligned(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, sizeof(uint64_t));
    return v;
}

/* Быстрое кодирование Голомба — Райса для отсортированных 28-битных попаданий с дедупликацией */
static uint32_t super_rice_encode_28(
    const uint32_t *src,
    uint32_t cnt,
    uint16_t *sorted_lo,
    uint8_t  *out_buf,
    uint32_t *out_unique_cnt,
    uint32_t *out_rice_k
) {
    uint16_t b_cnt[4096];
    uint32_t b_off[4096];
    memset(b_cnt, 0, sizeof(b_cnt));
    for (uint32_t i = 0U; i < cnt; i++) {
        b_cnt[src[i] >> 16]++;
    }
    uint32_t sum = 0U;
    for (uint32_t b = 0U; b < 4096U; b++) {
        b_off[b] = sum;
        sum += (uint32_t)b_cnt[b];
    }
    for (uint32_t i = 0U; i < cnt; i++) {
        uint32_t v = src[i];
        sorted_lo[b_off[v >> 16]++] = (uint16_t)(v & 0xFFFFU);
    }

    uint32_t k = 11U;
    if (cnt < 40960U) {
        uint32_t target = 186065279U / (cnt > 0U ? cnt : 1U);
        k = (target > 1U) ? (31U - (uint32_t)__builtin_clz(target)) : 4U;
        if (k < 4U)  k = 4U;
        if (k > 20U) k = 20U;
    }
    const uint32_t r_mask     = (1U << k) - 1U;
    const uint32_t q_fast_lim = 52U - k;

    uint64_t *out64 = (uint64_t *)out_buf;
    size_t   wpos   = 0;
    uint64_t bitbuf = 0ULL;
    uint32_t bitcnt = 0U;

    uint32_t prev_v = 0U;
    uint32_t u_cnt  = 0U;
    uint32_t pos    = 0U;

    for (uint32_t b = 0U; b < 4096U; b++) {
        uint32_t c = (uint32_t)b_cnt[b];
        if (c == 0U) continue;
        uint16_t *arr = sorted_lo + pos;
        pos += c;

        for (uint32_t i = 1U; i < c; i++) {
            uint16_t key = arr[i];
            uint32_t j = i;
            while (j > 0U && arr[j - 1U] > key) {
                arr[j] = arr[j - 1U];
                j--;
            }
            arr[j] = key;
        }

        uint32_t hi = b << 16;
        for (uint32_t i = 0U; i < c; i++) {
            uint32_t v = hi | (uint32_t)arr[i];
            uint32_t delta;
            if (__builtin_expect(u_cnt == 0U, 0)) {
                delta = v;
            } else {
                if (__builtin_expect(v == prev_v, 0)) continue;
                delta = v - prev_v - 1U;
            }
            prev_v = v;
            u_cnt++;

            uint32_t q = delta >> k;
            uint32_t r = delta & r_mask;

            if (__builtin_expect(q < q_fast_lim, 1)) {
                uint64_t code = (1ULL << q) | ((uint64_t)r << (q + 1U));
                uint32_t len  = q + 1U + k;
                bitbuf |= (code << bitcnt);
                bitcnt += len;
                if (bitcnt >= 64U) {
                    out64[wpos++] = bitbuf;
                    bitcnt -= 64U;
                    bitbuf = code >> (len - bitcnt);
                }
            } else {
                while (q >= 32U) {
                    uint32_t space = 64U - bitcnt;
                    if (q >= space) {
                        out64[wpos++] = bitbuf;
                        bitbuf = 0ULL;
                        q -= space;
                        bitcnt = 0U;
                    } else {
                        bitcnt += q;
                        q = 0U;
                    }
                }
                if (bitcnt + q >= 64U) {
                    out64[wpos++] = bitbuf;
                    bitbuf = 0ULL;
                    bitcnt = (bitcnt + q) - 64U;
                } else {
                    bitcnt += q;
                }
                bitbuf |= (1ULL << bitcnt);
                bitcnt++;
                if (bitcnt == 64U) {
                    out64[wpos++] = bitbuf;
                    bitbuf = 0ULL;
                    bitcnt = 0U;
                }
                bitbuf |= ((uint64_t)r << bitcnt);
                if (bitcnt + k >= 64U) {
                    out64[wpos++] = bitbuf;
                    uint32_t used = 64U - bitcnt;
                    bitbuf = (used < 64U) ? ((uint64_t)r >> used) : 0ULL;
                    bitcnt = (bitcnt + k) - 64U;
                } else {
                    bitcnt += k;
                }
            }
        }
    }

    if (bitcnt > 0U) {
        out64[wpos++] = bitbuf;
    }
    out64[wpos++] = 0ULL; /* 8-байтный guard для быстрого 64-битного декодера */

    *out_unique_cnt = u_cnt;
    *out_rice_k     = k;
    return (uint32_t)(wpos * sizeof(uint64_t));
}

static void super_writer_commit_rice_locked(
    SuperHitWriter *w,
    int b,
    uint32_t macro_s,
    uint32_t u_cnt,
    uint32_t rice_k,
    uint32_t enc_bytes,
    const uint8_t *rice_buf,
    int is_gpu_caller
) {
    size_t rec_bytes = sizeof(SuperRecHeader) + sizeof(SuperRiceHeader) + (size_t)enc_bytes;
    if (w->blk_bytes[b] + rec_bytes > w->buf_cap_bytes) {
        int new_ovf = 0;
        w->blk_bufs[b]   = super_writer_swap_buffer(w, b, w->blk_bufs[b], w->blk_bytes[b], w->blk_is_ovf[b], is_gpu_caller, &new_ovf);
        w->blk_bytes[b]  = 0;
        w->blk_is_ovf[b] = new_ovf;
    }
    uint8_t *dst = w->blk_bufs[b] + w->blk_bytes[b];
    SuperRecHeader hdr;
    hdr.magic     = SUPER_REC_MAGIC_RICE;
    hdr.macro_s   = macro_s;
    hdr.hit_count = u_cnt;
    SuperRiceHeader rh;
    rh.payload_bytes = enc_bytes;
    rh.rice_k        = rice_k;
    memcpy(dst, &hdr, sizeof(SuperRecHeader));
    memcpy(dst + sizeof(SuperRecHeader), &rh, sizeof(SuperRiceHeader));
    memcpy(dst + sizeof(SuperRecHeader) + sizeof(SuperRiceHeader), rice_buf, (size_t)enc_bytes);
    w->blk_bytes[b] += rec_bytes;

    #pragma omp atomic
    w->hits_written += (uint64_t)u_cnt;
}

/* Сжатие накопителя макро-полосы (финальный слив в конце Прохода 1 или резерв без lock-free буфера) */
static void super_writer_flush_acc_locked(
    SuperHitWriter *w,
    int b,
    uint32_t macro_s,
    int is_gpu_caller
) {
    size_t slot = (size_t)b * SUPER_MACRO_STRIPES + (size_t)macro_s;
    SuperStripeAcc *acc = &w->acc[slot];
    uint32_t cnt = acc->count;
    if (cnt == 0U) return;

    if (cnt >= 512U && w->blk_sort_tmp && w->blk_sort_tmp[b] && w->blk_rice_tmp && w->blk_rice_tmp[b]) {
        uint32_t u_cnt = 0U, rice_k = 11U;
        uint32_t enc_bytes = super_rice_encode_28(
            acc->buf, cnt, w->blk_sort_tmp[b], w->blk_rice_tmp[b], &u_cnt, &rice_k
        );
        super_writer_commit_rice_locked(w, b, macro_s, u_cnt, rice_k, enc_bytes, w->blk_rice_tmp[b], is_gpu_caller);
    } else {
        size_t rec_bytes = sizeof(SuperRecHeader) + (size_t)cnt * sizeof(uint32_t);
        if (w->blk_bytes[b] + rec_bytes > w->buf_cap_bytes) {
            int new_ovf = 0;
            w->blk_bufs[b]   = super_writer_swap_buffer(w, b, w->blk_bufs[b], w->blk_bytes[b], w->blk_is_ovf[b], is_gpu_caller, &new_ovf);
            w->blk_bytes[b]  = 0;
            w->blk_is_ovf[b] = new_ovf;
        }
        uint8_t *dst = w->blk_bufs[b] + w->blk_bytes[b];
        SuperRecHeader hdr;
        hdr.magic     = SUPER_REC_MAGIC_SPARSE;
        hdr.macro_s   = macro_s;
        hdr.hit_count = cnt;
        memcpy(dst, &hdr, sizeof(SuperRecHeader));
        memcpy(dst + sizeof(SuperRecHeader), acc->buf, (size_t)cnt * sizeof(uint32_t));
        w->blk_bytes[b] += rec_bytes;

        #pragma omp atomic
        w->hits_written += (uint64_t)cnt;
    }

    acc->count = 0U;
}

/* Lock-free кодирование Райса: под мьютексом blk_mtx[b] делаем лишь обмен указателями (~10 нс),
 * сортировка и битовое кодирование 65 535 ударов (~1.8 мс) выполняются полностью без блокировки! */
static void super_writer_append_hits(
    SuperHitWriter *w,
    SuperThreadLocalBuf *tl,
    int b,
    uint32_t macro_s,
    const uint32_t *src,
    uint32_t n,
    int is_gpu_caller
) {
    if (n == 0U || b < 0 || b >= w->num_blocks || b == w->ram_blk || macro_s >= SUPER_MACRO_STRIPES || is_cancel_req()) return;
    int can_lockfree = (tl && tl->spare_acc_buf && tl->sort_tmp && tl->rice_tmp) ? 1 : 0;
    size_t slot = (size_t)b * SUPER_MACRO_STRIPES + (size_t)macro_s;
    SuperStripeAcc *acc = &w->acc[slot];
    uint32_t pos = 0U;

    while (pos < n) {
        int need_encode = 0;
#ifdef _WIN32
        EnterCriticalSection(&w->blk_mtx[b]);
#else
        pthread_mutex_lock(&w->blk_mtx[b]);
#endif
        uint32_t space = SUPER_ACC_CAP - acc->count;
        uint32_t take  = (n - pos < space) ? (n - pos) : space;
        memcpy(acc->buf + acc->count, src + pos, (size_t)take * sizeof(uint32_t));
        acc->count += take;
        pos        += take;
        if (acc->count == SUPER_ACC_CAP) {
            if (can_lockfree) {
                uint32_t *full_buf = acc->buf;
                acc->buf           = tl->spare_acc_buf;
                tl->spare_acc_buf  = full_buf;
                acc->count         = 0U;
                need_encode        = 1;
            } else {
                super_writer_flush_acc_locked(w, b, macro_s, is_gpu_caller);
            }
        }
#ifdef _WIN32
        LeaveCriticalSection(&w->blk_mtx[b]);
#else
        pthread_mutex_unlock(&w->blk_mtx[b]);
#endif

        if (__builtin_expect(need_encode, 0)) {
            uint32_t u_cnt = 0U, rice_k = 11U;
            uint32_t enc_bytes = super_rice_encode_28(
                tl->spare_acc_buf, SUPER_ACC_CAP, tl->sort_tmp, tl->rice_tmp, &u_cnt, &rice_k
            );
            if (!is_cancel_req()) {
#ifdef _WIN32
                EnterCriticalSection(&w->blk_mtx[b]);
#else
                pthread_mutex_lock(&w->blk_mtx[b]);
#endif
                super_writer_commit_rice_locked(w, b, macro_s, u_cnt, rice_k, enc_bytes, tl->rice_tmp, is_gpu_caller);
#ifdef _WIN32
                LeaveCriticalSection(&w->blk_mtx[b]);
#else
                pthread_mutex_unlock(&w->blk_mtx[b]);
#endif
            }
        }
    }
}

static inline void super_tl_push(
    SuperThreadLocalBuf *tl,
    SuperHitWriter *w,
    int b,
    uint64_t off_in_blk,
    uint32_t ray,
    int is_gpu_caller
) {
    if (w->crt_enabled && !super_crt_survives(w, b, off_in_blk, (uint8_t)(1U << (ray & 7U)))) {
        return;
    }
    uint32_t macro_s   = (uint32_t)(off_in_blk >> SUPER_MACRO_SHIFT);
    uint32_t local_off = (uint32_t)(off_in_blk & SUPER_MACRO_MASK);
    uint32_t packed28  = (local_off << 3) | (ray & 7U);

    size_t slot   = (size_t)b * SUPER_MACRO_STRIPES + (size_t)macro_s;
    uint32_t c    = tl->cnt[slot];
    uint32_t *arr = tl->buf + slot * SUPER_TL_CAP;
    arr[c++] = packed28;
    if (__builtin_expect(c == SUPER_TL_CAP, 0)) {
        super_writer_append_hits(w, tl, b, macro_s, arr, c, is_gpu_caller);
        tl->cnt[slot] = 0U;
    } else {
        tl->cnt[slot] = c;
    }
}

static void super_tl_flush_all(SuperThreadLocalBuf *tl, SuperHitWriter *w, int is_gpu_caller) {
    if (!tl->buf || !tl->cnt) return;
    for (int b = 0; b < tl->num_blocks; b++) {
        if (b == w->ram_blk) continue;
        for (uint32_t ms = 0U; ms < SUPER_MACRO_STRIPES; ms++) {
            size_t slot = (size_t)b * SUPER_MACRO_STRIPES + (size_t)ms;
            uint32_t c  = tl->cnt[slot];
            if (c > 0U) {
                super_writer_append_hits(w, tl, b, ms, tl->buf + slot * SUPER_TL_CAP, c, is_gpu_caller);
                tl->cnt[slot] = 0U;
            }
        }
    }
}

static void super_writer_stop_bg(SuperHitWriter *w) {
    if (!w || !w->wr_thread_started) return;
#ifdef _WIN32
    EnterCriticalSection(&w->q_mtx);
    w->wr_stop = 1;
    WakeConditionVariable(&w->cv_wr);
    LeaveCriticalSection(&w->q_mtx);
    WaitForSingleObject(w->wr_thread, INFINITE);
    CloseHandle(w->wr_thread);
    w->wr_thread = NULL;
#else
    pthread_mutex_lock(&w->q_mtx);
    w->wr_stop = 1;
    pthread_cond_signal(&w->cv_wr);
    pthread_mutex_unlock(&w->q_mtx);
    pthread_join(w->wr_thread, NULL);
#endif
    w->wr_thread_started = 0;
}

static void super_writer_free_all_mem(SuperHitWriter *w) {
    if (!w) return;
    if (w->acc) {
        size_t total_acc = (size_t)w->num_blocks * SUPER_MACRO_STRIPES;
        for (size_t i = 0; i < total_acc; i++) {
            free(w->acc[i].buf);
            w->acc[i].buf = NULL;
        }
        free(w->acc);
        w->acc = NULL;
    }
    if (w->blk_bufs) {
        for (int b = 0; b < w->num_blocks; b++) {
            free(w->blk_bufs[b]);
            w->blk_bufs[b] = NULL;
        }
    }
    if (w->blk_sort_tmp) {
        for (int b = 0; b < w->num_blocks; b++) {
            free(w->blk_sort_tmp[b]);
            w->blk_sort_tmp[b] = NULL;
        }
        free(w->blk_sort_tmp);
        w->blk_sort_tmp = NULL;
    }
    if (w->blk_rice_tmp) {
        for (int b = 0; b < w->num_blocks; b++) {
            free(w->blk_rice_tmp[b]);
            w->blk_rice_tmp[b] = NULL;
        }
        free(w->blk_rice_tmp);
        w->blk_rice_tmp = NULL;
    }
    free(w->crt_t0); w->crt_t0 = NULL;
    free(w->crt_t1); w->crt_t1 = NULL;
    free(w->crt_t2); w->crt_t2 = NULL;
    free(w->crt_t3); w->crt_t3 = NULL;
    free(w->crt_t4); w->crt_t4 = NULL;
    free(w->blk_crt_mod); w->blk_crt_mod = NULL;
    w->crt_enabled = 0;
    while (w->free_head != NULL) {
        SuperBufNode *bn = w->free_head;
        w->free_head = bn->next;
        free(bn->buf);
        free(bn);
    }
    w->free_cnt = 0;
    while (w->wr_head != NULL) {
        SuperWriteNode *wn = w->wr_head;
        w->wr_head = wn->next;
        free(wn->buf);
        free(wn);
    }
    w->wr_tail = NULL;
    w->wr_cnt  = 0;
}

static void super_writer_cleanup(SuperHitWriter *w, int delete_files) {
    if (!w) return;
    super_writer_stop_bg(w);
    super_writer_free_all_mem(w);

    for (int b = 0; b < w->num_blocks; b++) {
        if (b == w->ram_blk) continue;
        if (w->fps && w->fps[b]) {
            fclose(w->fps[b]);
            w->fps[b] = NULL;
        }
        if (delete_files && w->file_paths && w->file_paths[b]) {
            remove_file_utf8(w->file_paths[b]);
        }
        if (w->file_paths) {
            free(w->file_paths[b]);
            w->file_paths[b] = NULL;
        }
#ifdef _WIN32
        if (w->blk_mtx) DeleteCriticalSection(&w->blk_mtx[b]);
#else
        if (w->blk_mtx) pthread_mutex_destroy(&w->blk_mtx[b]);
#endif
    }
    if (w->num_blocks > 1) {
#ifdef _WIN32
        DeleteCriticalSection(&w->q_mtx);
#else
        pthread_mutex_destroy(&w->q_mtx);
        pthread_cond_destroy(&w->cv_free);
        pthread_cond_destroy(&w->cv_wr);
#endif
    }
    free(w->blk_bufs);
    free(w->blk_bytes);
    free(w->blk_is_ovf);
    free(w->fps);
    free(w->file_paths);
    free(w->blk_mtx);
    memset(w, 0, sizeof(*w));
}

static int super_writer_init(
    SuperHitWriter *w,
    const char *temp_dir,
    int num_blocks,
    int ram_blk,
    uint64_t blk_len,
    uint64_t run_tag,
    const uint64_t *blk_b_start_hi,
    const uint64_t *blk_b_start_lo,
    int enable_crt
) {
    memset(w, 0, sizeof(*w));
    w->num_blocks     = num_blocks;
    w->ram_blk        = ram_blk;
    w->blk_len        = blk_len;
    w->buf_cap_bytes  = (size_t)SUPER_WR_BUF_BYTES;
    w->cpu_soft_bytes = SUPER_WR_CPU_SOFT_MB * 1024ULL * 1024ULL;
    w->max_pool_bytes = SUPER_WR_MAX_POOL_MB * 1024ULL * 1024ULL;
    if (num_blocks <= 1) return 0;

    int future_blks = num_blocks - 1;
    int extra_bufs  = (future_blks <= 6) ? 6 : 8;
    int tot_bufs    = future_blks + extra_bufs;

    w->file_paths = (char **)calloc((size_t)num_blocks, sizeof(char *));
    w->fps        = (FILE **)calloc((size_t)num_blocks, sizeof(FILE *));
    w->blk_bufs   = (uint8_t **)calloc((size_t)num_blocks, sizeof(uint8_t *));
    w->blk_bytes  = (size_t *)calloc((size_t)num_blocks, sizeof(size_t));
    w->blk_is_ovf = (int *)calloc((size_t)num_blocks, sizeof(int));
    w->acc          = (SuperStripeAcc *)calloc((size_t)num_blocks * SUPER_MACRO_STRIPES, sizeof(SuperStripeAcc));
    w->blk_sort_tmp = (uint16_t **)calloc((size_t)num_blocks, sizeof(uint16_t *));
    w->blk_rice_tmp = (uint8_t **)calloc((size_t)num_blocks, sizeof(uint8_t *));
#ifdef _WIN32
    w->blk_mtx    = (CRITICAL_SECTION *)calloc((size_t)num_blocks, sizeof(CRITICAL_SECTION));
    InitializeCriticalSection(&w->q_mtx);
    InitializeConditionVariable(&w->cv_free);
    InitializeConditionVariable(&w->cv_wr);
#else
    w->blk_mtx    = (pthread_mutex_t *)calloc((size_t)num_blocks, sizeof(pthread_mutex_t));
    pthread_mutex_init(&w->q_mtx, NULL);
    pthread_cond_init(&w->cv_free, NULL);
    pthread_cond_init(&w->cv_wr, NULL);
#endif

    if (!w->file_paths || !w->fps || !w->blk_bufs || !w->blk_bytes || !w->blk_is_ovf || !w->acc || !w->blk_sort_tmp || !w->blk_rice_tmp || !w->blk_mtx) {
        super_writer_cleanup(w, 1);
        return -2;
    }

    const char *dir = (temp_dir && temp_dir[0] != '\0') ? temp_dir : ".";
    size_t dlen = strlen(dir);
    int has_sep = (dlen > 0 && (dir[dlen - 1] == '/' || dir[dlen - 1] == '\\'));

    for (int b = 0; b < num_blocks; b++) {
        if (b == ram_blk) continue;
#ifdef _WIN32
        InitializeCriticalSection(&w->blk_mtx[b]);
#else
        pthread_mutex_init(&w->blk_mtx[b], NULL);
#endif
        w->file_paths[b] = (char *)malloc(dlen + 96);
        if (!w->file_paths[b]) { super_writer_cleanup(w, 1); return -2; }
        snprintf(w->file_paths[b], dlen + 96, "%s%ssw_blk_%02d_%llu.bin",
                 dir, has_sep ? "" : "/", b, (unsigned long long)run_tag);
        w->fps[b] = open_file_utf8(w->file_paths[b], "w+b");
        if (!w->fps[b]) { super_writer_cleanup(w, 1); return -7; }
        setvbuf(w->fps[b], NULL, _IONBF, 0);

        w->blk_sort_tmp[b] = (uint16_t *)malloc((size_t)SUPER_ACC_CAP * sizeof(uint16_t));
        w->blk_rice_tmp[b] = (uint8_t *)malloc((size_t)SUPER_RICE_TMP_BYTES);
        if (!w->blk_sort_tmp[b] || !w->blk_rice_tmp[b]) { super_writer_cleanup(w, 1); return -2; }

        for (uint32_t ms = 0U; ms < SUPER_MACRO_STRIPES; ms++) {
            size_t slot = (size_t)b * SUPER_MACRO_STRIPES + (size_t)ms;
            w->acc[slot].buf = (uint32_t *)malloc((size_t)SUPER_ACC_CAP * sizeof(uint32_t));
            if (!w->acc[slot].buf) { super_writer_cleanup(w, 1); return -2; }
        }
    }

    if (enable_crt && blk_b_start_hi && blk_b_start_lo) {
        static const uint32_t P0[4] = { 7U, 11U, 13U, 17U };
        static const uint32_t P1[3] = { 19U, 23U, 29U };
        static const uint32_t P2[3] = { 31U, 37U, 41U };
        static const uint32_t P3[3] = { 43U, 47U, 53U };
        static const uint32_t P4[3] = { 59U, 61U, 67U };
        w->crt_t0      = build_super_crt_tpl(SUPER_CRT_M0, P0, 4);
        w->crt_t1      = build_super_crt_tpl(SUPER_CRT_M1, P1, 3);
        w->crt_t2      = build_super_crt_tpl(SUPER_CRT_M2, P2, 3);
        w->crt_t3      = build_super_crt_tpl(SUPER_CRT_M3, P3, 3);
        w->crt_t4      = build_super_crt_tpl(SUPER_CRT_M4, P4, 3);
        w->blk_crt_mod = (uint32_t *)malloc((size_t)num_blocks * 5ULL * sizeof(uint32_t));
        if (w->crt_t0 && w->crt_t1 && w->crt_t2 && w->crt_t3 && w->crt_t4 && w->blk_crt_mod) {
            for (int b = 0; b < num_blocks; b++) {
                uint64_t bhi = blk_b_start_hi[b];
                uint64_t blo = blk_b_start_lo[b];
                uint32_t *bm = w->blk_crt_mod + (size_t)b * 5ULL;
                bm[0] = (uint32_t)mod128_u64_hw(bhi, blo, (uint64_t)SUPER_CRT_M0);
                bm[1] = (uint32_t)mod128_u64_hw(bhi, blo, (uint64_t)SUPER_CRT_M1);
                bm[2] = (uint32_t)mod128_u64_hw(bhi, blo, (uint64_t)SUPER_CRT_M2);
                bm[3] = (uint32_t)mod128_u64_hw(bhi, blo, (uint64_t)SUPER_CRT_M3);
                bm[4] = (uint32_t)mod128_u64_hw(bhi, blo, (uint64_t)SUPER_CRT_M4);
            }
            w->crt_enabled = 1;
        } else {
            free(w->crt_t0); free(w->crt_t1); free(w->crt_t2); free(w->crt_t3); free(w->crt_t4);
            free(w->blk_crt_mod);
            w->crt_t0 = w->crt_t1 = w->crt_t2 = w->crt_t3 = w->crt_t4 = NULL;
            w->blk_crt_mod = NULL;
            w->crt_enabled = 0;
        }
    }

    for (int b = 0; b < num_blocks; b++) {
        if (b == ram_blk) continue;
        w->blk_bufs[b] = (uint8_t *)malloc(w->buf_cap_bytes);
        if (!w->blk_bufs[b]) { super_writer_cleanup(w, 1); return -2; }
        w->cur_alloc_bytes += (uint64_t)w->buf_cap_bytes;
    }
    w->base_free_target = extra_bufs;
    for (int i = future_blks; i < tot_bufs; i++) {
        uint8_t *fbuf = (uint8_t *)malloc(w->buf_cap_bytes);
        SuperBufNode *bnode = (SuperBufNode *)malloc(sizeof(SuperBufNode));
        if (!fbuf || !bnode) {
            free(fbuf); free(bnode);
            super_writer_cleanup(w, 1);
            return -2;
        }
        bnode->buf         = fbuf;
        bnode->is_overflow = 0;
        bnode->next        = w->free_head;
        w->free_head       = bnode;
        w->free_cnt++;
        w->cur_alloc_bytes += (uint64_t)w->buf_cap_bytes;
    }

#ifdef _WIN32
    w->wr_thread = CreateThread(NULL, 0, win_super_writer_proc, w, 0, NULL);
    if (!w->wr_thread) { super_writer_cleanup(w, 1); return -2; }
#else
    if (pthread_create(&w->wr_thread, NULL, posix_super_writer_proc, w) != 0) {
        super_writer_cleanup(w, 1); return -2;
    }
#endif
    w->wr_thread_started = 1;
    return 0;
}

static int super_writer_flush_and_close(SuperHitWriter *w) {
    if (!w || w->num_blocks <= 1) return 0;
    if (!is_cancel_req()) {
        for (int b = 0; b < w->num_blocks; b++) {
            if (b == w->ram_blk) continue;
            for (uint32_t ms = 0U; ms < SUPER_MACRO_STRIPES; ms++) {
                super_writer_flush_acc_locked(w, b, ms, 0);
            }
            if (w->blk_bytes[b] > 0) {
                SuperWriteNode *wnode = (SuperWriteNode *)malloc(sizeof(SuperWriteNode));
                if (wnode) {
                    wnode->blk         = b;
                    wnode->buf         = w->blk_bufs[b];
                    wnode->bytes       = w->blk_bytes[b];
                    wnode->is_overflow = w->blk_is_ovf[b];
                    wnode->next        = NULL;
                    w->blk_bufs[b]     = NULL;
                    w->blk_bytes[b]    = 0;
#ifdef _WIN32
                    EnterCriticalSection(&w->q_mtx);
                    if (w->wr_tail) w->wr_tail->next = wnode;
                    else w->wr_head = wnode;
                    w->wr_tail = wnode;
                    w->wr_cnt++;
                    WakeConditionVariable(&w->cv_wr);
                    LeaveCriticalSection(&w->q_mtx);
#else
                    pthread_mutex_lock(&w->q_mtx);
                    if (w->wr_tail) w->wr_tail->next = wnode;
                    else w->wr_head = wnode;
                    w->wr_tail = wnode;
                    w->wr_cnt++;
                    pthread_cond_signal(&w->cv_wr);
                    pthread_mutex_unlock(&w->q_mtx);
#endif
                } else {
                    __atomic_store_n(&w->write_err, 1, __ATOMIC_RELAXED);
                }
            }
        }
    }
    super_writer_stop_bg(w);
    super_writer_free_all_mem(w);

    for (int b = 0; b < w->num_blocks; b++) {
        if (b == w->ram_blk) continue;
        if (w->fps[b]) {
            if (!is_cancel_req() && fflush(w->fps[b]) != 0) {
                __atomic_store_n(&w->write_err, 1, __ATOMIC_RELAXED);
            }
            fclose(w->fps[b]);
            w->fps[b] = NULL;
        }
    }
    if (is_cancel_req()) return WAVE_ERR_CANCELLED;
    return (__atomic_load_n(&w->write_err, __ATOMIC_RELAXED) != 0) ? -7 : 0;
}

/* ============================================================================
 * 2-ПОТОЧНЫЙ ФОНОВЫЙ НАКАТ КОРЗИН (SuperApplyJob) ПАРАЛЛЕЛЬНО С CPU L3
 * ============================================================================ */
typedef struct {
    uint32_t       magic;
    uint32_t       macro_s;
    uint32_t       hit_count;
    uint32_t       rice_k;
    const uint8_t *payload;
} ApplyPacket;

typedef struct {
    const char *file_path;
    uint8_t    *win_bits;
    uint64_t    bl_actual;
    int         rc;
    double      elapsed_sec;

    /* Синхронизация со вторым рабочим потоком-помощником */
    const ApplyPacket *pkts;
    size_t             help_start;
    size_t             help_end;
    int                help_has_work;
    int                help_stop;
#ifdef _WIN32
    CRITICAL_SECTION   help_mtx;
    CONDITION_VARIABLE help_cv_start;
    CONDITION_VARIABLE help_cv_done;
    HANDLE             thread_handle;
    HANDLE             helper_handle;
#else
    pthread_mutex_t    help_mtx;
    pthread_cond_t     help_cv_start;
    pthread_cond_t     help_cv_done;
    pthread_t          thread_handle;
    pthread_t          helper_handle;
#endif
} SuperApplyJob;

static void apply_packet_range(
    const ApplyPacket *pkts,
    size_t p_begin,
    size_t p_end,
    uint8_t *win_bits,
    uint64_t bl_actual
) {
    HitPrefetchRing hring;
    hring.head  = 0U;
    hring.count = 0U;
    for (size_t pi = p_begin; pi < p_end; pi++) {
        if (__builtin_expect((pi & 7U) == 0U && is_cancel_req(), 0)) break;
        uint32_t magic      = pkts[pi].magic;
        uint64_t macro_base = (uint64_t)pkts[pi].macro_s << SUPER_MACRO_SHIFT;
        uint32_t hit_cnt    = pkts[pi].hit_count;
        const uint8_t *pay  = pkts[pi].payload;

        if (__builtin_expect(magic == SUPER_REC_MAGIC_RICE, 1)) {
            uint32_t rk           = pkts[pi].rice_k;
            const uint32_t r_mask = (1U << rk) - 1U;
            size_t rpos           = 8;
            uint64_t bitbuf       = super_load_u64_unaligned(pay);
            uint32_t avail        = 64U;
            uint32_t prev_v       = 0U;

            for (uint32_t k = 0U; k < hit_cnt; k++) {
                uint32_t q = 0U;
                while (__builtin_expect(bitbuf == 0ULL, 0)) {
                    q     += avail;
                    bitbuf = super_load_u64_unaligned(pay + rpos);
                    rpos  += 8;
                    avail  = 64U;
                }
                uint32_t tz = (uint32_t)__builtin_ctzll(bitbuf);
                q += tz;
                uint32_t sh1 = tz + 1U;
                if (__builtin_expect(sh1 < 64U, 1)) {
                    bitbuf >>= sh1;
                    avail   -= sh1;
                } else {
                    bitbuf = super_load_u64_unaligned(pay + rpos);
                    rpos  += 8;
                    avail  = 64U;
                }
                uint32_t r;
                if (__builtin_expect(avail >= rk, 1)) {
                    r       = (uint32_t)bitbuf & r_mask;
                    bitbuf >>= rk;
                    avail   -= rk;
                } else {
                    uint64_t next_w = super_load_u64_unaligned(pay + rpos);
                    rpos += 8;
                    uint32_t rem_k = rk - avail;
                    r      = (uint32_t)(bitbuf | (next_w << avail)) & r_mask;
                    bitbuf = next_w >> rem_k;
                    avail  = 64U - rem_k;
                }
                uint32_t delta   = (q << rk) | r;
                uint32_t v       = (k == 0U) ? delta : (prev_v + delta + 1U);
                prev_v           = v;
                uint64_t byte_id = macro_base | (uint64_t)(v >> 3);
                uint8_t  mask    = (uint8_t)(1U << (v & 7U));
                if (__builtin_expect(byte_id < bl_actual, 1)) {
                    hit_ring_push(&hring, win_bits, byte_id, mask);
                }
            }
        } else if (magic == SUPER_REC_MAGIC_DENSE) {
            const uint16_t *bcnts = (const uint16_t *)pay;
            const uint16_t *rels  = (const uint16_t *)(pay + (size_t)SUPER_SUB_BUCKETS * sizeof(uint16_t));
            uint32_t pos = 0U;
            for (uint32_t bkt = 0U; bkt < SUPER_SUB_BUCKETS; bkt++) {
                uint32_t c = (uint32_t)bcnts[bkt];
                if (c == 0U) continue;
                uint64_t sub_base = macro_base | ((uint64_t)(bkt >> 3) << 16);
                uint8_t  mask     = (uint8_t)(1U << (bkt & 7U));
                for (uint32_t k = 0U; k < c; k++) {
                    uint64_t byte_id = sub_base | (uint64_t)rels[pos++];
                    if (__builtin_expect(byte_id < bl_actual, 1)) {
                        hit_ring_push(&hring, win_bits, byte_id, mask);
                    }
                }
            }
        } else {
            const uint32_t *raw = (const uint32_t *)pay;
            for (uint32_t k = 0U; k < hit_cnt; k++) {
                uint32_t pk      = raw[k];
                uint64_t byte_id = macro_base | (uint64_t)(pk >> 3);
                uint8_t  mask    = (uint8_t)(1U << (pk & 7U));
                if (__builtin_expect(byte_id < bl_actual, 1)) {
                    hit_ring_push(&hring, win_bits, byte_id, mask);
                }
            }
        }
    }
    hit_ring_flush(&hring, win_bits);
}

static void super_apply_helper_loop(SuperApplyJob *job) {
    while (1) {
#ifdef _WIN32
        EnterCriticalSection(&job->help_mtx);
        while (!job->help_has_work && !job->help_stop) {
            SleepConditionVariableCS(&job->help_cv_start, &job->help_mtx, INFINITE);
        }
        int stop = job->help_stop;
        size_t s = job->help_start;
        size_t e = job->help_end;
        LeaveCriticalSection(&job->help_mtx);
        if (stop) break;
        apply_packet_range(job->pkts, s, e, job->win_bits, job->bl_actual);
        EnterCriticalSection(&job->help_mtx);
        job->help_has_work = 0;
        WakeConditionVariable(&job->help_cv_done);
        LeaveCriticalSection(&job->help_mtx);
#else
        pthread_mutex_lock(&job->help_mtx);
        while (!job->help_has_work && !job->help_stop) {
            pthread_cond_wait(&job->help_cv_start, &job->help_mtx);
        }
        int stop = job->help_stop;
        size_t s = job->help_start;
        size_t e = job->help_end;
        pthread_mutex_unlock(&job->help_mtx);
        if (stop) break;
        apply_packet_range(job->pkts, s, e, job->win_bits, job->bl_actual);
        pthread_mutex_lock(&job->help_mtx);
        job->help_has_work = 0;
        pthread_cond_signal(&job->help_cv_done);
        pthread_mutex_unlock(&job->help_mtx);
#endif
    }
}

#ifdef _WIN32
static DWORD WINAPI win_apply_helper_proc(LPVOID arg) { super_apply_helper_loop((SuperApplyJob *)arg); return 0; }
#else
static void *posix_apply_helper_proc(void *arg) { super_apply_helper_loop((SuperApplyJob *)arg); return NULL; }
#endif

static void super_apply_job_exec(SuperApplyJob *job) {
#ifdef _OPENMP
    double t0 = omp_get_wtime();
#endif
    job->rc = 0;
    if (!job->file_path) {
#ifdef _OPENMP
        job->elapsed_sec = omp_get_wtime() - t0;
#endif
        return;
    }

    FILE *fp = open_file_utf8(job->file_path, "rb");
    if (!fp) {
        job->rc = -8;
#ifdef _OPENMP
        job->elapsed_sec = omp_get_wtime() - t0;
#endif
        return;
    }
    setvbuf(fp, NULL, _IONBF, 0);

    const size_t IN_CAP_BYTES = 16ULL * 1024ULL * 1024ULL; /* 16 МиБ за 1 fread */
    const size_t MAX_PKTS_CAP = 65536ULL;
    uint8_t     *buf  = (uint8_t *)malloc(IN_CAP_BYTES);
    ApplyPacket *pkts = (ApplyPacket *)malloc(MAX_PKTS_CAP * sizeof(ApplyPacket));
    if (!buf || !pkts) {
        free(buf); free(pkts);
        fclose(fp);
        job->rc = -2;
#ifdef _OPENMP
        job->elapsed_sec = omp_get_wtime() - t0;
#endif
        return;
    }

    job->pkts          = pkts;
    job->help_has_work = 0;
    job->help_stop     = 0;
    int helper_ok      = 0;
#ifdef _WIN32
    InitializeCriticalSection(&job->help_mtx);
    InitializeConditionVariable(&job->help_cv_start);
    InitializeConditionVariable(&job->help_cv_done);
    job->helper_handle = CreateThread(NULL, 0, win_apply_helper_proc, job, 0, NULL);
    if (job->helper_handle != NULL) helper_ok = 1;
#else
    pthread_mutex_init(&job->help_mtx, NULL);
    pthread_cond_init(&job->help_cv_start, NULL);
    pthread_cond_init(&job->help_cv_done, NULL);
    if (pthread_create(&job->helper_handle, NULL, posix_apply_helper_proc, job) == 0) helper_ok = 1;
#endif

    int err = 0;
    size_t filled = 0;
    while (1) {
        if (is_cancel_req()) { err = WAVE_ERR_CANCELLED; break; }
        size_t got = fread(buf + filled, 1, IN_CAP_BYTES - filled, fp);
        filled += got;
        if (filled == 0) break;

        size_t pos = 0;
        size_t n_pkts = 0;
        uint64_t total_hits = 0ULL;
        while (pos + sizeof(SuperRecHeader) <= filled && n_pkts < MAX_PKTS_CAP) {
            SuperRecHeader hdr;
            memcpy(&hdr, buf + pos, sizeof(SuperRecHeader));
            if (hdr.macro_s >= SUPER_MACRO_STRIPES || hdr.hit_count > SUPER_ACC_CAP) {
                err = -8;
                break;
            }
            size_t hdr_extra     = 0;
            size_t payload_bytes = 0;
            uint32_t rice_k      = 0U;
            if (hdr.magic == SUPER_REC_MAGIC_RICE) {
                if (pos + sizeof(SuperRecHeader) + sizeof(SuperRiceHeader) > filled) break;
                SuperRiceHeader rh;
                memcpy(&rh, buf + pos + sizeof(SuperRecHeader), sizeof(SuperRiceHeader));
                if (rh.rice_k < 4U || rh.rice_k > 20U || rh.payload_bytes < 8U ||
                    rh.payload_bytes > SUPER_RICE_TMP_BYTES || (rh.payload_bytes & 7U) != 0U) {
                    err = -8;
                    break;
                }
                hdr_extra     = sizeof(SuperRiceHeader);
                payload_bytes = (size_t)rh.payload_bytes;
                rice_k        = rh.rice_k;
            } else if (hdr.magic == SUPER_REC_MAGIC_DENSE) {
                payload_bytes = (size_t)SUPER_SUB_BUCKETS * sizeof(uint16_t) + (size_t)hdr.hit_count * sizeof(uint16_t);
            } else if (hdr.magic == SUPER_REC_MAGIC_SPARSE) {
                payload_bytes = (size_t)hdr.hit_count * sizeof(uint32_t);
            } else {
                err = -8;
                break;
            }
            size_t rec_total = sizeof(SuperRecHeader) + hdr_extra + payload_bytes;
            if (pos + rec_total > filled) break;

            pkts[n_pkts].magic     = hdr.magic;
            pkts[n_pkts].macro_s   = hdr.macro_s;
            pkts[n_pkts].hit_count = hdr.hit_count;
            pkts[n_pkts].rice_k    = rice_k;
            pkts[n_pkts].payload   = buf + pos + sizeof(SuperRecHeader) + hdr_extra;
            total_hits += (uint64_t)hdr.hit_count;
            n_pkts++;
            pos += rec_total;
        }
        if (err != 0) break;

        if (n_pkts > 0) {
            if (helper_ok && n_pkts >= 2 && total_hits >= 16384ULL) {
                uint64_t half_h = total_hits >> 1;
                uint64_t acc = 0ULL;
                size_t mid = 0;
                while (mid < n_pkts && acc < half_h) {
                    acc += (uint64_t)pkts[mid].hit_count;
                    mid++;
                }
                if (mid > 0 && mid < n_pkts) {
#ifdef _WIN32
                    EnterCriticalSection(&job->help_mtx);
                    job->help_start    = mid;
                    job->help_end      = n_pkts;
                    job->help_has_work = 1;
                    WakeConditionVariable(&job->help_cv_start);
                    LeaveCriticalSection(&job->help_mtx);

                    apply_packet_range(pkts, 0, mid, job->win_bits, job->bl_actual);

                    EnterCriticalSection(&job->help_mtx);
                    while (job->help_has_work) {
                        SleepConditionVariableCS(&job->help_cv_done, &job->help_mtx, INFINITE);
                    }
                    LeaveCriticalSection(&job->help_mtx);
#else
                    pthread_mutex_lock(&job->help_mtx);
                    job->help_start    = mid;
                    job->help_end      = n_pkts;
                    job->help_has_work = 1;
                    pthread_cond_signal(&job->help_cv_start);
                    pthread_mutex_unlock(&job->help_mtx);

                    apply_packet_range(pkts, 0, mid, job->win_bits, job->bl_actual);

                    pthread_mutex_lock(&job->help_mtx);
                    while (job->help_has_work) {
                        pthread_cond_wait(&job->help_cv_done, &job->help_mtx);
                    }
                    pthread_mutex_unlock(&job->help_mtx);
#endif
                } else {
                    apply_packet_range(pkts, 0, n_pkts, job->win_bits, job->bl_actual);
                }
            } else {
                apply_packet_range(pkts, 0, n_pkts, job->win_bits, job->bl_actual);
            }
        }

        size_t leftover = filled - pos;
        if (got == 0) {
            if (leftover != 0 && n_pkts == 0) err = -8;
            else if (leftover == 0) break;
        }
        if (leftover > 0) {
            memmove(buf, buf + pos, leftover);
        }
        filled = leftover;
    }

    if (helper_ok) {
#ifdef _WIN32
        EnterCriticalSection(&job->help_mtx);
        job->help_stop = 1;
        WakeConditionVariable(&job->help_cv_start);
        LeaveCriticalSection(&job->help_mtx);
        WaitForSingleObject(job->helper_handle, INFINITE);
        CloseHandle(job->helper_handle);
        job->helper_handle = NULL;
#else
        pthread_mutex_lock(&job->help_mtx);
        job->help_stop = 1;
        pthread_cond_signal(&job->help_cv_start);
        pthread_mutex_unlock(&job->help_mtx);
        pthread_join(job->helper_handle, NULL);
#endif
    }
#ifdef _WIN32
    DeleteCriticalSection(&job->help_mtx);
#else
    pthread_mutex_destroy(&job->help_mtx);
    pthread_cond_destroy(&job->help_cv_start);
    pthread_cond_destroy(&job->help_cv_done);
#endif

    free(buf);
    free(pkts);
    fclose(fp);

    job->rc = is_cancel_req() ? WAVE_ERR_CANCELLED : err;
#ifdef _OPENMP
    job->elapsed_sec = omp_get_wtime() - t0;
#endif
}

#ifdef _WIN32
static DWORD WINAPI win_super_apply_proc(LPVOID arg) { super_apply_job_exec((SuperApplyJob *)arg); return 0; }
#else
static void *posix_super_apply_proc(void *arg) { super_apply_job_exec((SuperApplyJob *)arg); return NULL; }
#endif

static int super_apply_job_start(SuperApplyJob *job) {
    job->rc = 0;
    job->elapsed_sec = 0.0;
#ifdef _WIN32
    job->thread_handle = CreateThread(NULL, 0, win_super_apply_proc, job, 0, NULL);
    return (job->thread_handle != NULL) ? 0 : -1;
#else
    return (pthread_create(&job->thread_handle, NULL, posix_super_apply_proc, job) == 0) ? 0 : -1;
#endif
}

static void super_apply_job_join(SuperApplyJob *job) {
#ifdef _WIN32
    WaitForSingleObject(job->thread_handle, INFINITE);
    CloseHandle(job->thread_handle);
    job->thread_handle = NULL;
#else
    pthread_join(job->thread_handle, NULL);
#endif
}

/* Фоновая задача GPU для Прохода 1 Супер-окна (3-поточный обработчик попаданий + неблокирующая очередь) */
#define SUPER_GPU_CB_WORKERS 3

struct SuperGpuJob_s;
typedef struct {
    struct SuperGpuJob_s *job;
    int                   wid;
} SuperGpuHelperArg;

typedef struct SuperGpuJob_s {
    uint8_t             *win_bits0;
    SuperHitWriter      *writer;
    SuperThreadLocalBuf  tl_bufs[SUPER_GPU_CB_WORKERS];
    HitPrefetchRing      hrings[SUPER_GPU_CB_WORKERS];
    uint64_t            *act_blks[SUPER_GPU_CB_WORKERS];
    uint64_t             bl_single;
    uint64_t             inv_bl;
    const uint64_t      *blk_lens;
    int                  num_blocks;
    int                  ram_blk;
    uint64_t             cur_b_hi;
    uint64_t             cur_b_lo;
    uint64_t             super_bl;
    uint64_t             tail_min_p;
    uint64_t             max_base_odd;
    int64_t              rc;
    uint64_t             waves;
    uint64_t             act_total;
    uint64_t             sleep_total;
    double               elapsed_sec;
    double               k1_sec;
    double               k2_sec;
    double               k3_sec;
    volatile uint64_t    live_waves;
    volatile uint32_t    live_pct_x10;
    volatile int         done;

    /* 2 постоянных потока-помощника для параллельной обработки пакетов попаданий с GPU */
    const uint64_t      *cb_hits;
    uint32_t             cb_start[SUPER_GPU_CB_WORKERS];
    uint32_t             cb_end[SUPER_GPU_CB_WORKERS];
    uint64_t             cb_epoch;
    int                  cb_done_cnt;
    int                  cb_stop;
    int                  n_helpers;
    SuperGpuHelperArg    helper_args[SUPER_GPU_CB_WORKERS - 1];
#ifdef _WIN32
    CRITICAL_SECTION     cb_mtx;
    CONDITION_VARIABLE   cb_cv_work;
    CONDITION_VARIABLE   cb_cv_done;
    HANDLE               helper_handles[SUPER_GPU_CB_WORKERS - 1];
    HANDLE               thread_handle;
#else
    pthread_mutex_t      cb_mtx;
    pthread_cond_t       cb_cv_work;
    pthread_cond_t       cb_cv_done;
    pthread_t            helper_handles[SUPER_GPU_CB_WORKERS - 1];
    pthread_t            thread_handle;
#endif
} SuperGpuJob;

static void super_gpu_process_hit_slice(
    SuperGpuJob *job,
    int wid,
    const uint64_t *packed_hits,
    uint32_t s_begin,
    uint32_t s_end
) {
    uint64_t bl                = job->bl_single;
    uint64_t inv_bl            = job->inv_bl;
    int      n_blk             = job->num_blocks;
    int      ram_blk           = job->ram_blk;
    const uint64_t *blens      = job->blk_lens;
    uint64_t *act_blk          = job->act_blks[wid];
    SuperThreadLocalBuf *tl    = &job->tl_bufs[wid];
    HitPrefetchRing     *hring = &job->hrings[wid];
    SuperHitWriter      *wr    = job->writer;
    uint8_t             *wbits = job->win_bits0;
    int crt_on                 = wr->crt_enabled;

    for (uint32_t i = s_begin; i < s_end; i++) {
        uint64_t pk  = packed_hits[i];
        uint64_t j   = pk >> 3;
        uint32_t ray = (uint32_t)(pk & 7ULL);
        uint64_t b, off;
        super_divmod_bl(j, bl, inv_bl, &b, &off);
        if (__builtin_expect((int)b >= n_blk || off >= blens[b], 0)) continue;

        act_blk[b]++;
        if ((int)b == ram_blk) {
            uint8_t m = (uint8_t)(1U << ray);
            if (!crt_on || super_crt_survives(wr, (int)b, off, m)) {
                hit_ring_push(hring, wbits, off, m);
            }
        } else {
            super_tl_push(tl, wr, (int)b, off, ray, 1);
        }
    }
}

static void super_gpu_helper_loop(SuperGpuHelperArg *arg) {
    SuperGpuJob *job = arg->job;
    int wid          = arg->wid;
    uint64_t my_ep   = 0ULL;

    while (1) {
#ifdef _WIN32
        EnterCriticalSection(&job->cb_mtx);
        while (job->cb_epoch == my_ep && !job->cb_stop) {
            SleepConditionVariableCS(&job->cb_cv_work, &job->cb_mtx, INFINITE);
        }
        if (job->cb_stop) {
            LeaveCriticalSection(&job->cb_mtx);
            break;
        }
        my_ep = job->cb_epoch;
        const uint64_t *hits = job->cb_hits;
        uint32_t s_beg = job->cb_start[wid];
        uint32_t s_end = job->cb_end[wid];
        LeaveCriticalSection(&job->cb_mtx);

        if (s_beg < s_end && !is_cancel_req()) {
            super_gpu_process_hit_slice(job, wid, hits, s_beg, s_end);
        }

        EnterCriticalSection(&job->cb_mtx);
        job->cb_done_cnt++;
        if (job->cb_done_cnt >= job->n_helpers) {
            WakeConditionVariable(&job->cb_cv_done);
        }
        LeaveCriticalSection(&job->cb_mtx);
#else
        pthread_mutex_lock(&job->cb_mtx);
        while (job->cb_epoch == my_ep && !job->cb_stop) {
            pthread_cond_wait(&job->cb_cv_work, &job->cb_mtx);
        }
        if (job->cb_stop) {
            pthread_mutex_unlock(&job->cb_mtx);
            break;
        }
        my_ep = job->cb_epoch;
        const uint64_t *hits = job->cb_hits;
        uint32_t s_beg = job->cb_start[wid];
        uint32_t s_end = job->cb_end[wid];
        pthread_mutex_unlock(&job->cb_mtx);

        if (s_beg < s_end && !is_cancel_req()) {
            super_gpu_process_hit_slice(job, wid, hits, s_beg, s_end);
        }

        pthread_mutex_lock(&job->cb_mtx);
        job->cb_done_cnt++;
        if (job->cb_done_cnt >= job->n_helpers) {
            pthread_cond_signal(&job->cb_cv_done);
        }
        pthread_mutex_unlock(&job->cb_mtx);
#endif
    }
}

#ifdef _WIN32
static DWORD WINAPI win_super_gpu_helper_proc(LPVOID arg) { super_gpu_helper_loop((SuperGpuHelperArg *)arg); return 0; }
#else
static void *posix_super_gpu_helper_proc(void *arg) { super_gpu_helper_loop((SuperGpuHelperArg *)arg); return NULL; }
#endif

static int super_gpu_hit_callback(const uint64_t *packed_hits, uint32_t count, void *user_ctx) {
    if (is_cancel_req()) return WAVE_ERR_CANCELLED;
    SuperGpuJob *job = (SuperGpuJob *)user_ctx;

    if (job->n_helpers > 0 && count >= 24576U) {
        int tot_w      = 1 + job->n_helpers;
        uint32_t chunk = (count + (uint32_t)tot_w - 1U) / (uint32_t)tot_w;
        uint32_t s0_end = chunk;
        if (s0_end > count) s0_end = count;

#ifdef _WIN32
        EnterCriticalSection(&job->cb_mtx);
        job->cb_hits     = packed_hits;
        job->cb_done_cnt = 0;
        for (int h = 0; h < job->n_helpers; h++) {
            uint32_t sb = (uint32_t)(h + 1) * chunk;
            uint32_t se = sb + chunk;
            if (sb > count) sb = count;
            if (se > count) se = count;
            job->cb_start[h + 1] = sb;
            job->cb_end[h + 1]   = se;
        }
        job->cb_epoch++;
        WakeAllConditionVariable(&job->cb_cv_work);
        LeaveCriticalSection(&job->cb_mtx);

        super_gpu_process_hit_slice(job, 0, packed_hits, 0U, s0_end);

        EnterCriticalSection(&job->cb_mtx);
        while (job->cb_done_cnt < job->n_helpers) {
            SleepConditionVariableCS(&job->cb_cv_done, &job->cb_mtx, INFINITE);
        }
        LeaveCriticalSection(&job->cb_mtx);
#else
        pthread_mutex_lock(&job->cb_mtx);
        job->cb_hits     = packed_hits;
        job->cb_done_cnt = 0;
        for (int h = 0; h < job->n_helpers; h++) {
            uint32_t sb = (uint32_t)(h + 1) * chunk;
            uint32_t se = sb + chunk;
            if (sb > count) sb = count;
            if (se > count) se = count;
            job->cb_start[h + 1] = sb;
            job->cb_end[h + 1]   = se;
        }
        job->cb_epoch++;
        pthread_cond_broadcast(&job->cb_cv_work);
        pthread_mutex_unlock(&job->cb_mtx);

        super_gpu_process_hit_slice(job, 0, packed_hits, 0U, s0_end);

        pthread_mutex_lock(&job->cb_mtx);
        while (job->cb_done_cnt < job->n_helpers) {
            pthread_cond_wait(&job->cb_cv_done, &job->cb_mtx);
        }
        pthread_mutex_unlock(&job->cb_mtx);
#endif
    } else {
        super_gpu_process_hit_slice(job, 0, packed_hits, 0U, count);
    }

    if (is_cancel_req()) return WAVE_ERR_CANCELLED;
    return (__atomic_load_n(&job->writer->write_err, __ATOMIC_RELAXED) != 0) ? -1 : 0;
}

static void super_gpu_job_exec(SuperGpuJob *job) {
#ifdef _OPENMP
    double t0 = omp_get_wtime();
#endif
    job->cb_epoch    = 0ULL;
    job->cb_done_cnt = 0;
    job->cb_stop     = 0;
    job->n_helpers   = 0;
#ifdef _WIN32
    InitializeCriticalSection(&job->cb_mtx);
    InitializeConditionVariable(&job->cb_cv_work);
    InitializeConditionVariable(&job->cb_cv_done);
#else
    pthread_mutex_init(&job->cb_mtx, NULL);
    pthread_cond_init(&job->cb_cv_work, NULL);
    pthread_cond_init(&job->cb_cv_done, NULL);
#endif

    for (int h = 0; h < SUPER_GPU_CB_WORKERS - 1; h++) {
        int wid = h + 1;
        job->act_blks[wid] = (uint64_t *)calloc((size_t)job->num_blocks, sizeof(uint64_t));
        if (!job->act_blks[wid] || super_tl_alloc(&job->tl_bufs[wid], job->num_blocks) != 0) {
            free(job->act_blks[wid]); job->act_blks[wid] = NULL;
            super_tl_free(&job->tl_bufs[wid]);
            break;
        }
        job->helper_args[h].job = job;
        job->helper_args[h].wid = wid;
#ifdef _WIN32
        job->helper_handles[h] = CreateThread(NULL, 0, win_super_gpu_helper_proc, &job->helper_args[h], 0, NULL);
        if (job->helper_handles[h] != NULL) {
            job->n_helpers++;
        } else {
            free(job->act_blks[wid]); job->act_blks[wid] = NULL;
            super_tl_free(&job->tl_bufs[wid]);
            break;
        }
#else
        if (pthread_create(&job->helper_handles[h], NULL, posix_super_gpu_helper_proc, &job->helper_args[h]) == 0) {
            job->n_helpers++;
        } else {
            free(job->act_blks[wid]); job->act_blks[wid] = NULL;
            super_tl_free(&job->tl_bufs[wid]);
            break;
        }
#endif
    }

    if (g_gpu_reset_cancel && !is_cancel_req()) g_gpu_reset_cancel();
    job->rc = g_gpu_run_super_m30(
        super_gpu_hit_callback, job,
        job->cur_b_hi, job->cur_b_lo, job->super_bl,
        job->tail_min_p, job->max_base_odd,
        &job->waves, NULL, &job->act_total, &job->sleep_total,
        &job->live_waves, &job->live_pct_x10,
        &job->k1_sec, &job->k2_sec, &job->k3_sec
    );

    if (job->n_helpers > 0) {
#ifdef _WIN32
        EnterCriticalSection(&job->cb_mtx);
        job->cb_stop = 1;
        WakeAllConditionVariable(&job->cb_cv_work);
        LeaveCriticalSection(&job->cb_mtx);
        for (int h = 0; h < job->n_helpers; h++) {
            WaitForSingleObject(job->helper_handles[h], INFINITE);
            CloseHandle(job->helper_handles[h]);
            job->helper_handles[h] = NULL;
        }
#else
        pthread_mutex_lock(&job->cb_mtx);
        job->cb_stop = 1;
        pthread_cond_broadcast(&job->cb_cv_work);
        pthread_mutex_unlock(&job->cb_mtx);
        for (int h = 0; h < job->n_helpers; h++) {
            pthread_join(job->helper_handles[h], NULL);
        }
#endif
    }

    int tot_w = 1 + job->n_helpers;
    for (int wid = 0; wid < tot_w; wid++) {
        if (!is_cancel_req()) {
            hit_ring_flush(&job->hrings[wid], job->win_bits0);
            super_tl_flush_all(&job->tl_bufs[wid], job->writer, 1);
        }
        super_tl_free(&job->tl_bufs[wid]);
        if (wid > 0 && job->act_blks[wid]) {
            for (int b = 0; b < job->num_blocks; b++) {
                job->act_blks[0][b] += job->act_blks[wid][b];
            }
            free(job->act_blks[wid]);
            job->act_blks[wid] = NULL;
        }
    }

#ifdef _WIN32
    DeleteCriticalSection(&job->cb_mtx);
#else
    pthread_mutex_destroy(&job->cb_mtx);
    pthread_cond_destroy(&job->cb_cv_work);
    pthread_cond_destroy(&job->cb_cv_done);
#endif

#ifdef _OPENMP
    job->elapsed_sec = omp_get_wtime() - t0;
#endif
    __atomic_store_n(&job->done, 1, __ATOMIC_RELEASE);
}

#ifdef _WIN32
static DWORD WINAPI win_super_gpu_proc(LPVOID arg) { super_gpu_job_exec((SuperGpuJob *)arg); return 0; }
#else
static void *posix_super_gpu_proc(void *arg) { super_gpu_job_exec((SuperGpuJob *)arg); return NULL; }
#endif

typedef void (*SuperBlockDoneCb)(
    int      blk_idx,
    uint64_t found,
    uint64_t first_x_hi, uint64_t first_x_lo,
    uint64_t last_x_hi,  uint64_t last_x_lo,
    int      has_prime,
    uint64_t short_waves,
    uint64_t active_long,
    uint64_t sleeping,
    uint64_t total_waves,
    double   blk_sec,
    double   pass1_sec
);

#if WAVE_HAS_R0_TAYLOR
/* Ускоренный Проход 1 Супер-окна через R0 < L_super + кусочный Тейлор по X0:
 *   - p > L_super (одиночное попадание): 1 сравнение r0 < L_super (4x-8x быстрее AVX2)
 *   - 5*W_super <= p <= L_super (мульти-хит): шаг 2*p только по нечётным (~1.3x быстрее AVX2) */
static void sieve_super_p1_r0_taylor_mod30(
    const uint8_t **io_p_cur,
    const uint8_t *p_end,
    uint64_t *io_p,
    uint8_t *win_bits,
    SuperThreadLocalBuf *tl_buf,
    SuperHitWriter *writer,
    HitPrefetchRing *hring0,
    uint64_t *l_act_blk,
    uint64_t b0_hi,
    uint64_t b0_lo,
    uint64_t W_super,
    uint64_t blk_len,
    uint64_t inv_bl,
    const uint64_t *blk_lens,
    int K,
    int ram_blk,
    uint64_t p_lin_min,
    uint64_t p_r0_max,
    uint64_t *io_sw
) {
    const uint8_t *p_cur = *io_p_cur;
    uint64_t p = *io_p;
    uint64_t l_sw = 0ULL;

    const u128 cur_x0     = u128_make(b0_hi, b0_lo) * (u128)30ULL;
    const uint64_t x0_lo  = (uint64_t)cur_x0;
    const uint64_t L_sup  = W_super * 30ULL;
    const u128 X_SH24     = cur_x0 << 24;
    const u128 X_SH32     = (cur_x0 < ((u128)1ULL << 96)) ? (cur_x0 << 32) : (u128)0;

    uint64_t p_mid = 0ULL, p_lim = 0ULL;
    uint64_t q_mid_p1 = 0ULL, f_mid = 0ULL, S1 = 0ULL, S2 = 0ULL;
    int mode_lin = 0;
    int mode_single = 0;

    while (p_cur + 12 <= p_end) {
        if (__builtin_expect(p >= p_lim, 0)) {
            if (p >= p_r0_max) break;
            p_mid = p + CPU_TAYLOR_HALF_W;
            p_lim = p_mid + CPU_TAYLOR_HALF_W - CPU_TAYLOR_GUARD;
            u128 pm = (u128)p_mid;
            u128 qm = cur_x0 / pm;
            u128 rm = cur_x0 - qm * pm;
            q_mid_p1    = (uint64_t)qm + 1ULL;
            mode_single = (p > L_sup) ? 1 : 0;
            if (p >= p_lin_min) {
                mode_lin = 1;
                f_mid    = (uint64_t)((rm << 32) / pm);
                S1       = (uint64_t)(X_SH32 / (pm * pm));
                S2       = 0ULL;
            } else {
                mode_lin = 0;
                f_mid    = (uint64_t)((rm << 24) / pm);
                S1       = (uint64_t)(X_SH24 / (pm * pm));
                S2       = compute_taylor_s2_sh24_cpu(cur_x0, p_mid);
            }
        }

        const uint8_t *save_cur = p_cur;
        uint64_t save_p = p;
        uint64_t pv[4];
        for (int k = 0; k < 4; k++) {
            uint8_t b_raw = *p_cur++;
            if (__builtin_expect(b_raw < 255, 1)) {
                p += ((uint64_t)b_raw << 1);
            } else {
                uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                p_cur += 2;
                p += (hg << 1);
            }
            pv[k] = p;
        }
        if (__builtin_expect(pv[3] > p_r0_max, 0)) {
            p_cur = save_cur;
            p     = save_p;
            break;
        }

        __builtin_prefetch(p_cur + 256, 0, 1);
        l_sw += 4ULL;

        if (mode_single) {
            if (mode_lin) {
                for (int k = 0; k < 4; k++) {
                    uint64_t pk  = pv[k];
                    int64_t  d   = (int64_t)(pk - p_mid);
                    int64_t  num = (int64_t)f_mid - d * (int64_t)S1;
                    uint64_t qk  = q_mid_p1 + (uint64_t)(num >> 32);
                    int64_t  r0  = (int64_t)(qk * pk - x0_lo);
                    if (r0 <= 0) r0 += (int64_t)pk;
                    else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
                    if (__builtin_expect((uint64_t)r0 < L_sup, 0)) {
                        uint64_t r = (uint64_t)r0;
                        if (r & 1ULL) {
                            uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                            int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                            if (ray >= 0) {
                                uint64_t b_id, off;
                                super_divmod_bl(j, blk_len, inv_bl, &b_id, &off);
                                if ((int)b_id < K && off < blk_lens[b_id]) {
                                    if (l_act_blk) l_act_blk[b_id]++;
                                    if ((int)b_id == ram_blk) { uint8_t _m = (uint8_t)(1U << ray); if (!writer->crt_enabled || super_crt_survives(writer, (int)b_id, off, _m)) hit_ring_push(hring0, win_bits, off, _m); }
                                    else if (tl_buf && tl_buf->buf) super_tl_push(tl_buf, writer, (int)b_id, off, (uint32_t)ray, 0);
                                }
                            }
                        }
                    }
                }
            } else {
                for (int k = 0; k < 4; k++) {
                    uint64_t pk   = pv[k];
                    int64_t  d    = (int64_t)(pk - p_mid);
                    uint64_t quad = mulhi_u64_cpu((uint64_t)(d * d), S2);
                    int64_t  num  = (int64_t)f_mid - d * (int64_t)S1 + (int64_t)quad;
                    uint64_t qk   = q_mid_p1 + (uint64_t)(num >> 24);
                    int64_t  r0   = (int64_t)(qk * pk - x0_lo);
                    if (r0 <= 0) r0 += (int64_t)pk;
                    else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
                    if (__builtin_expect((uint64_t)r0 < L_sup, 0)) {
                        uint64_t r = (uint64_t)r0;
                        if (r & 1ULL) {
                            uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                            int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                            if (ray >= 0) {
                                uint64_t b_id, off;
                                super_divmod_bl(j, blk_len, inv_bl, &b_id, &off);
                                if ((int)b_id < K && off < blk_lens[b_id]) {
                                    if (l_act_blk) l_act_blk[b_id]++;
                                    if ((int)b_id == ram_blk) { uint8_t _m = (uint8_t)(1U << ray); if (!writer->crt_enabled || super_crt_survives(writer, (int)b_id, off, _m)) hit_ring_push(hring0, win_bits, off, _m); }
                                    else if (tl_buf && tl_buf->buf) super_tl_push(tl_buf, writer, (int)b_id, off, (uint32_t)ray, 0);
                                }
                            }
                        }
                    }
                }
            }
        } else {
            for (int k = 0; k < 4; k++) {
                uint64_t pk = pv[k];
                int64_t  d  = (int64_t)(pk - p_mid);
                uint64_t qk;
                if (mode_lin) {
                    int64_t num = (int64_t)f_mid - d * (int64_t)S1;
                    qk = q_mid_p1 + (uint64_t)(num >> 32);
                } else {
                    uint64_t quad = mulhi_u64_cpu((uint64_t)(d * d), S2);
                    int64_t  num  = (int64_t)f_mid - d * (int64_t)S1 + (int64_t)quad;
                    qk = q_mid_p1 + (uint64_t)(num >> 24);
                }
                int64_t r0 = (int64_t)(qk * pk - x0_lo);
                if (r0 <= 0) r0 += (int64_t)pk;
                else if ((uint64_t)r0 > pk) r0 -= (int64_t)pk;
                uint64_t r = (uint64_t)r0;
                if ((r & 1ULL) == 0ULL) r += pk;
                uint64_t p2 = pk << 1;
                for (; r < L_sup; r += p2) {
                    uint64_t j = mulhi_u64_cpu(r, 0x8888888888888889ULL) >> 4;
                    int ray = (int)MOD30_TO_BIT[r - j * 30ULL];
                    if (ray >= 0) {
                        uint64_t b_id, off;
                        super_divmod_bl(j, blk_len, inv_bl, &b_id, &off);
                        if ((int)b_id < K && off < blk_lens[b_id]) {
                            if (l_act_blk) l_act_blk[b_id]++;
                            if ((int)b_id == ram_blk) { uint8_t _m = (uint8_t)(1U << ray); if (!writer->crt_enabled || super_crt_survives(writer, (int)b_id, off, _m)) hit_ring_push(hring0, win_bits, off, _m); }
                            else if (tl_buf && tl_buf->buf) super_tl_push(tl_buf, writer, (int)b_id, off, (uint32_t)ray, 0);
                        }
                    }
                }
            }
        }
    }

    *io_p_cur = p_cur;
    *io_p     = p;
    *io_sw   += l_sw;
}
#endif

#if WAVE_X86_RUNTIME_DISPATCH
__attribute__((target("avx2")))
static void sieve_super_p1_avx2_mod30(
    const uint8_t **io_p_cur,
    const uint8_t *p_end,
    uint64_t *io_p,
    uint32_t *io_p_mod30,
    const uint8_t *hg2_mod30,
    uint8_t *win_bits,
    SuperThreadLocalBuf *tl_buf,
    SuperHitWriter *writer,
    HitPrefetchRing *hring0,
    uint64_t *l_act_blk,
    uint64_t b0_lo,
    double b0_double,
    uint64_t W_super,
    uint64_t blk_len,
    uint64_t inv_bl,
    const uint64_t *blk_lens,
    int K,
    int ram_blk,
    uint64_t p_avx_max0,
    uint64_t *io_sw
) {
    const uint8_t *p_cur = *io_p_cur;
    uint64_t p = *io_p;
    uint32_t p_mod30 = *io_p_mod30;
    uint64_t l_sw = *io_sw;

    __m256d vb = _mm256_set1_pd(b0_double);
    uint64_t pv_curr[4] = {0}, pv_next[4] = {0};
    uint32_t mv_curr[4] = {0}, mv_next[4] = {0};
    const uint8_t *save_cur = p_cur;
    uint64_t save_p = p;
    uint32_t save_m = p_mod30;

    for (int k = 0; k < 4; k++) {
        uint8_t b_raw = *p_cur++;
        if (__builtin_expect(b_raw < 255, 1)) {
            p += ((uint64_t)b_raw << 1);
            p_mod30 += hg2_mod30[b_raw];
            if (p_mod30 >= 30U) p_mod30 -= 30U;
        } else {
            uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
            p_cur += 2; p += (hg << 1); p_mod30 = (uint32_t)(p % 30ULL);
        }
        pv_curr[k] = p; mv_curr[k] = p_mod30;
    }

    if (__builtin_expect(pv_curr[3] > p_avx_max0, 0)) {
        p_cur = save_cur; p = save_p; p_mod30 = save_m;
    } else {
        __m256d vp_curr = _mm256_set_pd((double)(int64_t)pv_curr[3], (double)(int64_t)pv_curr[2], (double)(int64_t)pv_curr[1], (double)(int64_t)pv_curr[0]);
        __m256d vq_curr = _mm256_div_pd(vb, vp_curr);
        while (1) {
            int has_next = 0;
            __m256d vq_next = _mm256_setzero_pd();
            if (__builtin_expect(p_cur + 12 <= p_end, 1)) {
                save_cur = p_cur; save_p = p; save_m = p_mod30;
                for (int k = 0; k < 4; k++) {
                    uint8_t b_raw = *p_cur++;
                    if (__builtin_expect(b_raw < 255, 1)) {
                        p += ((uint64_t)b_raw << 1);
                        p_mod30 += hg2_mod30[b_raw];
                        if (p_mod30 >= 30U) p_mod30 -= 30U;
                    } else {
                        uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                        p_cur += 2; p += (hg << 1); p_mod30 = (uint32_t)(p % 30ULL);
                    }
                    pv_next[k] = p; mv_next[k] = p_mod30;
                }
                if (__builtin_expect(pv_next[3] <= p_avx_max0, 1)) {
                    __builtin_prefetch(p_cur + 256, 0, 1);
                    __m256d vp_next = _mm256_set_pd((double)(int64_t)pv_next[3], (double)(int64_t)pv_next[2], (double)(int64_t)pv_next[1], (double)(int64_t)pv_next[0]);
                    vq_next = _mm256_div_pd(vb, vp_next);
                    has_next = 1;
                } else {
                    p_cur = save_cur; p = save_p; p_mod30 = save_m;
                }
            }
            double qd[4] __attribute__((aligned(32)));
            _mm256_store_pd(qd, vq_curr);
            l_sw += 4ULL;
            for (int k = 0; k < 4; k++) {
                uint64_t pk = pv_curr[k];
                uint64_t qk = (uint64_t)(int64_t)qd[k];
                int64_t  rk = (int64_t)(b0_lo - qk * pk);
                if (rk < 0) rk += (int64_t)pk;
                else if ((uint64_t)rk >= pk) rk -= (int64_t)pk;
                uint64_t rem = (uint64_t)rk;
                uint64_t u0  = (rem == 0ULL) ? 0ULL : (pk - rem);
                uint64_t c30 = (uint64_t)C30_LUT[mv_curr[k]];
                uint64_t ninv = ((c30 * pk - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                uint64_t d2 = ninv << 1; if (d2 >= pk) d2 -= pk;
                uint64_t d4 = d2 << 1;   if (d4 >= pk) d4 -= pk;
                uint64_t d6 = d4 + d2;   if (d6 >= pk) d6 -= pk;
                uint64_t j0 = u0 + ninv; if (j0 >= pk) j0 -= pk;
                uint64_t j1 = j0 + d6;   if (j1 >= pk) j1 -= pk;
                uint64_t j2 = j1 + d4;   if (j2 >= pk) j2 -= pk;
                uint64_t j3 = j2 + d2;   if (j3 >= pk) j3 -= pk;
                uint64_t s2 = u0 << 1;   if (s2 >= pk) s2 -= pk;
                uint64_t sym = (s2 == 0ULL) ? (pk - 1ULL) : (s2 - 1ULL);
                uint64_t j4 = (sym >= j3) ? (sym - j3) : (pk + sym - j3);
                uint64_t j5 = (sym >= j2) ? (sym - j2) : (pk + sym - j2);
                uint64_t j6 = (sym >= j1) ? (sym - j1) : (pk + sym - j1);
                uint64_t j7 = (sym >= j0) ? (sym - j0) : (pk + sym - j0);

                uint64_t any_hit = ((j0 - W_super) | (j1 - W_super) | (j2 - W_super) | (j3 - W_super) |
                                    (j4 - W_super) | (j5 - W_super) | (j6 - W_super) | (j7 - W_super)) >> 63;
                if (__builtin_expect(any_hit != 0ULL, 0)) {
                    uint64_t js[8] = { j0, j1, j2, j3, j4, j5, j6, j7 };
                    for (int r = 0; r < 8; r++) {
                        uint64_t j = js[r];
                        if (j < W_super) {
                            uint64_t b_id, off;
                            super_divmod_bl(j, blk_len, inv_bl, &b_id, &off);
                            if ((int)b_id < K && off < blk_lens[b_id]) {
                                if (l_act_blk) l_act_blk[b_id]++;
                                if ((int)b_id == ram_blk) { uint8_t _m = (uint8_t)(1U << r); if (!writer->crt_enabled || super_crt_survives(writer, (int)b_id, off, _m)) hit_ring_push(hring0, win_bits, off, _m); }
                                else if (tl_buf && tl_buf->buf) super_tl_push(tl_buf, writer, (int)b_id, off, (uint32_t)r, 0);
                            }
                        }
                    }
                }
            }
            if (__builtin_expect(!has_next, 0)) break;
            pv_curr[0] = pv_next[0]; mv_curr[0] = mv_next[0];
            pv_curr[1] = pv_next[1]; mv_curr[1] = mv_next[1];
            pv_curr[2] = pv_next[2]; mv_curr[2] = mv_next[2];
            pv_curr[3] = pv_next[3]; mv_curr[3] = mv_next[3];
            vq_curr    = vq_next;
        }
    }

    *io_p_cur   = p_cur;
    *io_p       = p;
    *io_p_mod30 = p_mod30;
    *io_sw      = l_sw;
}
#endif

EXPORT int64_t sieve_super_window_ex_c(
    uint64_t x_start_hi, uint64_t x_start_lo,
    uint64_t x_end_hi,   uint64_t x_end_lo,
    uint64_t max_base_p,
    uint64_t block_b30,
    uint64_t split_p,
    const char *temp_dir,
    int n_threads,
    int num_shards,
    const char **shard_paths,
    const char **idx_paths,
    int max_out_blocks,
    int reverse_order,
    int resume_mode,
    uint64_t run_tag_in,
    const uint8_t *skip_block_mask,
    uint64_t *io_super_waves_total,
    uint64_t *io_super_act_by_blk,
    int      *io_need_cpu_tail,
    uint64_t *io_tail_min_p,
    uint64_t *out_blk_found,
    uint64_t *out_blk_first_x_hi, uint64_t *out_blk_first_x_lo,
    uint64_t *out_blk_last_x_hi,  uint64_t *out_blk_last_x_lo,
    int      *out_blk_has_prime,
    uint64_t *out_blk_short_waves,
    uint64_t *out_blk_active_long,
    uint64_t *out_blk_sleeping,
    uint64_t *out_blk_b_start_hi, uint64_t *out_blk_b_start_lo,
    uint64_t *out_blk_b_end_hi,   uint64_t *out_blk_b_end_lo,
    uint64_t *out_blk_len,
    uint64_t *out_total_base_waves,
    uint64_t *out_actual_blocks,
    SieveProgressCb  progress_cb,
    SuperBlockDoneCb block_done_cb
) {
    if (n_threads < 1) n_threads = 1;
    u128 eff_start = u128_make(x_start_hi, x_start_lo);
    u128 x_end     = u128_make(x_end_hi, x_end_lo);

    if (u128_lt(x_end, eff_start) || max_base_p < 7ULL || num_shards <= 0 || max_out_blocks < 1) {
        *out_total_base_waves = 0ULL;
        *out_actual_blocks    = 0ULL;
        return 0;
    }

    u128 b_start_global = u128_div_u64(eff_start, 30ULL);
    u128 b_end_global   = u128_div_u64(x_end, 30ULL);
    u128 total_b_128    = u128_add(u128_sub(b_end_global, b_start_global), u128_from_u64(1ULL));

    uint64_t blk_len = block_b30;
    if (u128_lt(total_b_128, u128_from_u64(blk_len))) {
        blk_len = u128_lo(total_b_128);
    }
    if (blk_len == 0ULL) blk_len = 1ULL;
    if (blk_len > ((uint64_t)SUPER_MACRO_STRIPES << SUPER_MACRO_SHIFT)) {
        return -9;
    }
    uint64_t inv_bl = (blk_len >= 2ULL) ? (uint64_t)((((u128)1ULL << 64) / (u128)blk_len)) : 0ULL;

    u128 n_blk_128 = u128_div_u64(
        u128_sub(u128_add(total_b_128, u128_from_u64(blk_len)), u128_from_u64(1ULL)),
        blk_len
    );
    int K = (int)u128_lo(n_blk_128);
    if (K > max_out_blocks) return -9;

    uint64_t *blk_lens = (uint64_t *)calloc((size_t)K, sizeof(uint64_t));
    if (!blk_lens) return -1;

    u128 cur_b = b_start_global;
    for (int b = 0; b < K; b++) {
        u128 bend = u128_sub(u128_add(cur_b, u128_from_u64(blk_len)), u128_from_u64(1ULL));
        if (u128_gt(bend, b_end_global)) bend = b_end_global;
        uint64_t bl = u128_lo(u128_add(u128_sub(bend, cur_b), u128_from_u64(1ULL)));
        blk_lens[b]           = bl;
        out_blk_b_start_hi[b] = u128_hi(cur_b);
        out_blk_b_start_lo[b] = u128_lo(cur_b);
        out_blk_b_end_hi[b]   = u128_hi(bend);
        out_blk_b_end_lo[b]   = u128_lo(bend);
        out_blk_len[b]        = bl;
        out_blk_found[b]      = 0ULL;
        out_blk_has_prime[b]  = 0;
        out_blk_short_waves[b]= 0ULL;
        out_blk_active_long[b]= 0ULL;
        out_blk_sleeping[b]   = 0ULL;
        cur_b = u128_add(bend, u128_from_u64(1ULL));
    }
    uint64_t W_super = u128_lo(total_b_128);

    uint64_t max_win_bytes = ((blk_len + 7ULL) >> 3) << 3;
    uint8_t *win_bits = (uint8_t *)malloc((size_t)max_win_bytes);
    const size_t RBUF_CAP = 132ULL * 65536ULL + 4096ULL;
    uint8_t *rbuf0 = (uint8_t *)malloc(RBUF_CAP + 16);
    uint8_t *rbuf1 = (uint8_t *)malloc(RBUF_CAP + 16);
    if (!win_bits || !rbuf0 || !rbuf1) {
        free(win_bits); free(rbuf0); free(rbuf1); free(blk_lens);
        return -1;
    }

    const int MAX_CHUNK_TASKS = 2048;
#ifdef _WIN32
    ChunkTask *tasks = (ChunkTask *)_aligned_malloc((size_t)MAX_CHUNK_TASKS * sizeof(ChunkTask), 64);
#else
    ChunkTask *tasks = NULL;
    if (posix_memalign((void **)&tasks, 64, (size_t)MAX_CHUNK_TASKS * sizeof(ChunkTask)) != 0) tasks = NULL;
#endif
    LoadedShardIndex *s_indices = (LoadedShardIndex *)calloc((size_t)num_shards, sizeof(LoadedShardIndex));
    uint64_t *sh_min_p = (uint64_t *)calloc((size_t)num_shards, sizeof(uint64_t));
    uint64_t *sh_max_p = (uint64_t *)calloc((size_t)num_shards, sizeof(uint64_t));
    uint64_t *sh_fsz   = (uint64_t *)calloc((size_t)num_shards, sizeof(uint64_t));
    const char **p1_paths = (const char **)calloc((size_t)num_shards, sizeof(const char *));
    LoadedShardIndex *p1_indices = (LoadedShardIndex *)calloc((size_t)num_shards, sizeof(LoadedShardIndex));
    const char **p2_paths = (const char **)calloc((size_t)num_shards, sizeof(const char *));
    LoadedShardIndex *p2_indices = (LoadedShardIndex *)calloc((size_t)num_shards, sizeof(LoadedShardIndex));
    uint64_t *p2_min_p = (uint64_t *)calloc((size_t)num_shards, sizeof(uint64_t));
    uint64_t *p2_max_p = (uint64_t *)calloc((size_t)num_shards, sizeof(uint64_t));
    uint64_t *p2_bytes = (uint64_t *)calloc((size_t)num_shards, sizeof(uint64_t));
    const char **blk_p2_paths = (const char **)calloc((size_t)num_shards, sizeof(const char *));
    LoadedShardIndex *blk_p2_indices = (LoadedShardIndex *)calloc((size_t)num_shards, sizeof(LoadedShardIndex));

    if (!tasks || !s_indices || !sh_min_p || !sh_max_p || !sh_fsz || !p1_paths || !p1_indices ||
        !p2_paths || !p2_indices || !p2_min_p || !p2_max_p || !p2_bytes || !blk_p2_paths || !blk_p2_indices) {
        free(win_bits); free(rbuf0); free(rbuf1); free(blk_lens);
        free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz);
        free(p1_paths); free(p1_indices); free(p2_paths); free(p2_indices);
        free(p2_min_p); free(p2_max_p); free(p2_bytes); free(blk_p2_paths); free(blk_p2_indices);
#ifdef _WIN32
        _aligned_free(tasks);
#else
        free(tasks);
#endif
        return -2;
    }

    enter_c_work();

    uint64_t disk_covered_p = 5ULL;
    for (int s = 0; s < num_shards; s++) {
        FILE *tfp = open_file_utf8(shard_paths[s], "rb");
        if (tfp) {
            int64_t sz = get_file_size_64(tfp);
            ShardHeader th;
            if (sz > (int64_t)sizeof(ShardHeader) && seek_file_64(tfp, 0ULL) == 0 &&
                fread(&th, sizeof(ShardHeader), 1, tfp) == 1 &&
                memcmp(th.magic, "WSHD0002", 8) == 0 && th.min_p_start < max_base_p) {
                sh_min_p[s] = th.min_p_start;
                sh_max_p[s] = th.max_p_covered;
                sh_fsz[s]   = (uint64_t)sz;
                if (th.max_p_covered > disk_covered_p) disk_covered_p = th.max_p_covered;
                uint64_t stop_off = (uint64_t)sz;
                if (idx_paths && idx_paths[s]) {
                    IdxEntry *ent = NULL;
                    uint64_t cnt = 0ULL;
                    if (load_shard_index(idx_paths[s], th.data_bytes, th.last_prime, &ent, &cnt) == 0) {
                        s_indices[s].entries = ent;
                        s_indices[s].count   = cnt;
                        if (th.max_p_covered > max_base_p) {
                            uint64_t ub = idx_upper_bound_p(ent, cnt, max_base_p);
                            if (ub < cnt) stop_off = ent[ub].file_offset;
                        }
                        s_indices[s].stop_file_offset = stop_off;
                    }
                }
            }
            fclose(tfp);
        }
    }

    SmallWavePoolMod30 sm_pool;
    memset(&sm_pool, 0, sizeof(SmallWavePoolMod30));
    if (max_base_p >= 7ULL) {
        uint64_t small_cap = (max_base_p < L2_TILE_BYTES) ? max_base_p : L2_TILE_BYTES;
        build_small_wave_pool_mod30(small_cap, &sm_pool);
    }

    MediumWavePoolMod30 med_pool;
    memset(&med_pool, 0, sizeof(MediumWavePoolMod30));
    if (sm_pool.count > 0ULL && max_base_p > sm_pool.max_p &&
        (blk_len >= 2ULL * MED_TILE_BYTES || max_base_p <= MED_MAX_P)) {
        uint64_t med_cap = MED_MAX_P;
        if (max_base_p < med_cap) med_cap = max_base_p;
        if (med_cap > sm_pool.max_p) {
            build_medium_wave_pool_mod30(sm_pool.max_p, med_cap, n_threads, &med_pool);
        }
    }

    uint64_t eff_split_p = split_p;
    if (eff_split_p < med_pool.max_p) eff_split_p = med_pool.max_p;
    if (eff_split_p < sm_pool.max_p)  eff_split_p = sm_pool.max_p;
    if (eff_split_p > max_base_p)     eff_split_p = max_base_p;

    int p1_num_shards = 0, p2_num_shards = 0;
    uint64_t pass1_shard_bytes = 0ULL, pass2_shard_bytes = 0ULL;
    for (int s = 0; s < num_shards; s++) {
        if (sh_fsz[s] <= sizeof(ShardHeader)) continue;
        if (sh_min_p[s] < eff_split_p) {
            uint64_t stop_off2 = sh_fsz[s];
            if (sh_max_p[s] > eff_split_p && s_indices[s].entries != NULL && s_indices[s].count > 0ULL) {
                uint64_t ub = idx_upper_bound_p(s_indices[s].entries, s_indices[s].count, eff_split_p);
                if (ub < s_indices[s].count) stop_off2 = s_indices[s].entries[ub].file_offset;
            }
            p2_paths[p2_num_shards]                    = shard_paths[s];
            p2_indices[p2_num_shards].entries          = s_indices[s].entries;
            p2_indices[p2_num_shards].count            = s_indices[s].count;
            p2_indices[p2_num_shards].stop_file_offset = stop_off2;
            p2_min_p[p2_num_shards]                    = sh_min_p[s];
            p2_max_p[p2_num_shards]                    = sh_max_p[s];
            p2_bytes[p2_num_shards]                    = (stop_off2 > sizeof(ShardHeader)) ? (stop_off2 - sizeof(ShardHeader)) : 0ULL;
            pass2_shard_bytes                         += p2_bytes[p2_num_shards];
            p2_num_shards++;
        }
    }

#ifdef _OPENMP
    double t_super_start = omp_get_wtime();
    double t_last_report = t_super_start;
    double t_p1_start    = t_super_start;
#endif

    int ram_blk = resume_mode ? -1 : (reverse_order ? (K - 1) : 0);

    u128 b0 = b_start_global;
    uint64_t b0_hi = u128_hi(b0), b0_lo = u128_lo(b0);
    uint64_t p_safe0 = compute_p_safe_mod30(b0);
    uint64_t min_shard_p0 = 5ULL;
    uint64_t blk0_waves = 0ULL, blk0_short = 0ULL;

    double b0_double = (double)b0_hi * 18446744073709551616.0 + (double)b0_lo;
    uint64_t max_base_odd = (max_base_p & 1ULL) ? max_base_p : (max_base_p > 0ULL ? max_base_p - 1ULL : 0ULL);
    uint64_t tail_min_p   = (disk_covered_p > eff_split_p) ? disk_covered_p : eff_split_p;
    uint64_t cpu_p1_limit = max_base_p;

    uint64_t *super_act_by_blk = (uint64_t *)calloc((size_t)K, sizeof(uint64_t));
    uint64_t *gpu_act_by_blk   = (uint64_t *)calloc((size_t)K, sizeof(uint64_t));
    uint64_t super_waves_total = 0ULL;
    int need_cpu_tail_in_p2    = 0;
    double t_pass1_elapsed     = 0.0;
    int reader_err             = 0;

    SuperHitWriter writer;
    memset(&writer, 0, sizeof(writer));
    char **resume_paths = NULL;

    uint64_t run_tag = run_tag_in;
    if (run_tag == 0ULL) {
#ifdef _WIN32
        run_tag = (uint64_t)GetCurrentProcessId() ^ (uint64_t)GetTickCount64();
#else
        run_tag = (uint64_t)getpid() ^ (uint64_t)b0_lo;
#endif
    }

    if (resume_mode) {
        /* Режим возобновления: пропускаем Проход 1, берём готовые корзины sw_blk_XX_<run_tag>.bin */
        if (io_super_waves_total) super_waves_total = *io_super_waves_total;
        if (io_super_act_by_blk) {
            for (int b = 0; b < K; b++) super_act_by_blk[b] = io_super_act_by_blk[b];
        }
        if (io_need_cpu_tail) need_cpu_tail_in_p2 = *io_need_cpu_tail;
        if (io_tail_min_p)    tail_min_p          = *io_tail_min_p;

        resume_paths = (char **)calloc((size_t)K, sizeof(char *));
        if (!resume_paths || !super_act_by_blk || !gpu_act_by_blk) {
            reader_err = -2;
        } else {
            const char *dir = (temp_dir && temp_dir[0] != '\0') ? temp_dir : ".";
            size_t dlen = strlen(dir);
            int has_sep = (dlen > 0 && (dir[dlen - 1] == '/' || dir[dlen - 1] == '\\'));
            for (int b = 0; b < K; b++) {
                if (skip_block_mask && skip_block_mask[b]) continue;
                resume_paths[b] = (char *)malloc(dlen + 96);
                if (!resume_paths[b]) { reader_err = -2; break; }
                snprintf(resume_paths[b], dlen + 96, "%s%ssw_blk_%02d_%llu.bin",
                         dir, has_sep ? "" : "/", b, (unsigned long long)run_tag);
            }
        }
    } else {
    /* ========================================================================
     * ШАГ А: Инициализация стартового блока ram_blk (L1 + L2) в win_bits перед Проходом 1
     * ======================================================================== */
    u128 b_ram = u128_make(out_blk_b_start_hi[ram_blk], out_blk_b_start_lo[ram_blk]);
    uint64_t bl_ram = blk_lens[ram_blk];
    uint64_t n_words_ram = (bl_ram + 7ULL) >> 3;
    if ((n_words_ram << 3) > bl_ram) memset(win_bits + bl_ram, 0, (size_t)((n_words_ram << 3) - bl_ram));
    if (sm_pool.count > 0ULL) {
        sieve_small_waves_l2_tiled_mod30(win_bits, b_ram, bl_ram, &sm_pool, n_threads);
        min_shard_p0 = sm_pool.max_p;
        blk0_waves  += sm_pool.count;
        blk0_short  += sm_pool.count;
    } else {
        memset(win_bits, 0xFF, (size_t)bl_ram);
    }
    if (!is_cancel_req() && med_pool.count > 0ULL && min_shard_p0 == med_pool.min_p_excl) {
        sieve_medium_waves_bucket_mod30(win_bits, b_ram, bl_ram, &med_pool, n_threads);
        min_shard_p0 = med_pool.max_p;
        blk0_waves  += med_pool.count;
        blk0_short  += med_pool.count;
    }
#ifdef _OPENMP
    double t_p1_l12 = omp_get_wtime() - t_p1_start;
#endif

    if (is_cancel_req()) {
        leave_c_work();
        free(super_act_by_blk); free(gpu_act_by_blk);
        for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
        free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz);
        free(p1_paths); free(p1_indices); free(p2_paths); free(p2_indices);
        free(p2_min_p); free(p2_max_p); free(p2_bytes); free(blk_p2_paths); free(blk_p2_indices);
        free_medium_wave_pool_mod30(&med_pool); free_small_wave_pool_mod30(&sm_pool);
        free(win_bits); free(rbuf0); free(rbuf1); free(blk_lens);
#ifdef _WIN32
        _aligned_free(tasks);
#else
        free(tasks);
#endif
        return WAVE_ERR_CANCELLED;
    }

    /* ========================================================================
     * ПРОХОД 1: Единый прогон волн p > eff_split_p (CPU L3 || GPU L4 || 2B Writer)
     * ======================================================================== */
    int use_crt_prefilter = (sm_pool.max_p >= 67ULL && (b0_hi != 0ULL || b0_lo >= 200ULL)) ? 1 : 0;
    int w_rc = super_writer_init(&writer, temp_dir, K, ram_blk, blk_len, run_tag, out_blk_b_start_hi, out_blk_b_start_lo, use_crt_prefilter);
    if (w_rc != 0) {
        leave_c_work();
        free(super_act_by_blk); free(gpu_act_by_blk);
        for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
        free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz);
        free(p1_paths); free(p1_indices); free(p2_paths); free(p2_indices);
        free(p2_min_p); free(p2_max_p); free(p2_bytes); free(blk_p2_paths); free(blk_p2_indices);
        free_medium_wave_pool_mod30(&med_pool); free_small_wave_pool_mod30(&sm_pool);
        free(win_bits); free(rbuf0); free(rbuf1); free(blk_lens);
#ifdef _WIN32
        _aligned_free(tasks);
#else
        free(tasks);
#endif
        return w_rc;
    }

    SuperGpuJob sgpu;
    memset(&sgpu, 0, sizeof(sgpu));
    int sgpu_started = 0;
    int sgpu_done_ok = 0;
    if (is_gpu_tail_env_enabled() && try_load_gpu_tail_dll() == 0 && g_gpu_run_super_m30 != NULL) {
        uint64_t cand_tail_p = choose_cpu_gpu_split_p(b0_double, W_super, eff_split_p, disk_covered_p, max_base_odd, 1);
        if (cand_tail_p < max_base_odd &&
            (cand_tail_p + 1ULL) > 19ULL && (cand_tail_p + 1ULL) > W_super &&
            max_base_odd <= (1ULL << 50) && (max_base_odd / 30ULL) < (1ULL << 44) &&
            (cand_tail_p + 1ULL) > ((uint64_t)sqrt((double)max_base_odd) + 2ULL)) {
            double half_w   = 15.0 * 32768.0;
            double p_lo_d   = (double)(cand_tail_p + 1ULL);
            double p_lo_2   = p_lo_d * p_lo_d;
            double p_lo_3   = p_lo_2 * p_lo_d;
            double p_lo_4   = p_lo_2 * p_lo_2;
            double max_err  = b0_double * half_w * half_w * half_w / p_lo_4;
            double s2_ratio = b0_double * 16777216.0 / p_lo_3;
            double ds1_max  = half_w * b0_double * 16777216.0 / p_lo_2;
            if (max_err < 0.35 && s2_ratio < 0.90 && ds1_max < 1e18 && super_tl_alloc(&sgpu.tl_bufs[0], K) == 0) {
                sgpu.win_bits0    = win_bits;
                sgpu.writer       = &writer;
                sgpu.bl_single    = blk_len;
                sgpu.inv_bl       = inv_bl;
                sgpu.blk_lens     = blk_lens;
                sgpu.num_blocks   = K;
                sgpu.ram_blk      = ram_blk;
                sgpu.act_blks[0]  = gpu_act_by_blk;
                sgpu.cur_b_hi     = b0_hi;
                sgpu.cur_b_lo     = b0_lo;
                sgpu.super_bl     = W_super;
                sgpu.tail_min_p   = cand_tail_p;
                sgpu.max_base_odd = max_base_odd;
                sgpu.rc           = -1;
#ifdef _WIN32
                sgpu.thread_handle = CreateThread(NULL, 0, win_super_gpu_proc, &sgpu, 0, NULL);
                if (sgpu.thread_handle != NULL) sgpu_started = 1;
                else super_tl_free(&sgpu.tl_bufs[0]);
#else
                if (pthread_create(&sgpu.thread_handle, NULL, posix_super_gpu_proc, &sgpu) == 0) sgpu_started = 1;
                else super_tl_free(&sgpu.tl_bufs[0]);
#endif
                if (sgpu_started) {
                    tail_min_p   = cand_tail_p;
                    cpu_p1_limit = cand_tail_p;
                }
            }
        }
    }

    /* Формируем список томов Прохода 1 с точным отсечением по cpu_p1_limit через .idx */
    p1_num_shards = 0;
    pass1_shard_bytes = 0ULL;
    for (int s = 0; s < num_shards; s++) {
        if (sh_fsz[s] <= sizeof(ShardHeader)) continue;
        if (sh_max_p[s] > eff_split_p && sh_min_p[s] < cpu_p1_limit) {
            uint64_t stop_off = (s_indices[s].stop_file_offset > sizeof(ShardHeader)) ? s_indices[s].stop_file_offset : sh_fsz[s];
            if (sh_max_p[s] > cpu_p1_limit && s_indices[s].entries != NULL && s_indices[s].count > 0ULL) {
                uint64_t ub = idx_upper_bound_p(s_indices[s].entries, s_indices[s].count, cpu_p1_limit);
                if (ub < s_indices[s].count && s_indices[s].entries[ub].file_offset < stop_off) {
                    stop_off = s_indices[s].entries[ub].file_offset;
                }
            }
            p1_paths[p1_num_shards]                    = shard_paths[s];
            p1_indices[p1_num_shards].entries          = s_indices[s].entries;
            p1_indices[p1_num_shards].count            = s_indices[s].count;
            p1_indices[p1_num_shards].stop_file_offset = stop_off;
            if (stop_off > sizeof(ShardHeader)) {
                pass1_shard_bytes += (stop_off - sizeof(ShardHeader));
            }
            p1_num_shards++;
        }
    }

    uint64_t p_avx_min0 = (uint64_t)(b0_double / 1125899906842624.0) + 1024ULL;
    if (p_avx_min0 <= W_super)     p_avx_min0 = W_super + 1ULL;
    if (p_avx_min0 <= eff_split_p) p_avx_min0 = eff_split_p + 1ULL;
    uint64_t p_avx_max0 = (p_safe0 < cpu_p1_limit) ? p_safe0 : cpu_p1_limit;
    if (p_avx_max0 > (1ULL << 50)) p_avx_max0 = (1ULL << 50);
    uint64_t p1_r0_quad_min = UINT64_MAX, p1_r0_lin_min = UINT64_MAX, p1_r0_max = 0ULL;
#if WAVE_HAS_R0_TAYLOR
    compute_r0_taylor_bounds_cpu(
        b0_hi, b0_lo, b0_double, W_super, eff_split_p, p_safe0, cpu_p1_limit, 1,
        &p1_r0_quad_min, &p1_r0_lin_min, &p1_r0_max
    );
#endif

    uint64_t p1_last_pct10 = 0ULL;
    (void)p1_last_pct10;
    double t_p1_l3_cpu = 0.0, t_p1_ssd_wait = 0.0, t_p1_gpu_wait = 0.0;
#ifndef _OPENMP
    (void)t_p1_l3_cpu; (void)t_p1_ssd_wait; (void)t_p1_gpu_wait;
#endif

    if (p1_num_shards > 0 && eff_split_p < disk_covered_p && eff_split_p < cpu_p1_limit) {
#ifdef _OPENMP
        double t_p1_l3_0 = omp_get_wtime();
#endif
        AsyncShardReader reader;
        reader.num_shards    = p1_num_shards;
        reader.shard_paths   = p1_paths;
        reader.shard_indices = p1_indices;
        reader.max_base_p    = cpu_p1_limit;
        reader.rbuf_cap      = RBUF_CAP;
        reader.slots[0].data = rbuf0;
        reader.slots[1].data = rbuf1;
        async_reader_start(&reader);

        /* Выделяем потоковые буферы 1 раз на весь Проход 1 (вместо 36 500 аллокаций по 20 МиБ!) */
        SuperThreadLocalBuf *p1_tl_bufs = (SuperThreadLocalBuf *)calloc((size_t)n_threads, sizeof(SuperThreadLocalBuf));
        uint64_t            *p1_act_all = (uint64_t *)calloc((size_t)n_threads * (size_t)K, sizeof(uint64_t));
        if (p1_tl_bufs) {
            for (int ti = 0; ti < n_threads; ti++) {
                super_tl_alloc(&p1_tl_bufs[ti], K);
            }
        }

        uint64_t cur_p_base = 3ULL;
        uint64_t p1_bytes_done = 0ULL;

        while (1) {
#ifdef _OPENMP
            double t_io0 = omp_get_wtime();
#endif
            DoubleBufSlot *slot = async_reader_acquire(&reader);
#ifdef _OPENMP
            t_p1_ssd_wait += omp_get_wtime() - t_io0;
#endif
            if (slot->is_eof) {
                reader_err = reader.error_code;
                async_reader_release(&reader, 1);
                break;
            }
            if (slot->chunk_base_p > 0ULL) cur_p_base = slot->chunk_base_p;

            const uint8_t *rbuf = slot->data;
            size_t nread = slot->nread;
            int s_idx = slot->shard_idx;
            uint64_t f_start = slot->file_start_off;
            uint64_t f_end   = f_start + (uint64_t)nread;

            int active_threads = (nread < 65536) ? 1 : n_threads;
            int num_tasks = 0;
            uint64_t next_chunk_base_p = cur_p_base;

            const LoadedShardIndex *sidx_ptr = &p1_indices[s_idx];
            if (sidx_ptr->entries != NULL && sidx_ptr->count > 0ULL && nread >= 65536) {
                uint64_t i_lo = idx_lower_bound_off(sidx_ptr->entries, sidx_ptr->count, f_start);
                uint64_t i_hi = idx_lower_bound_off(sidx_ptr->entries, sidx_ptr->count, f_end);
                if (i_lo < i_hi && sidx_ptr->entries[i_lo].file_offset == f_start) {
                    uint64_t avail = i_hi - i_lo;
                    uint64_t step_idx = (avail + (uint64_t)MAX_CHUNK_TASKS - 1ULL) / (uint64_t)MAX_CHUNK_TASKS;
                    if (step_idx < 1ULL) step_idx = 1ULL;
                    for (uint64_t k = i_lo; k < i_hi && num_tasks < MAX_CHUNK_TASKS; k += step_idx) {
                        tasks[num_tasks].start_off = (size_t)(sidx_ptr->entries[k].file_offset - f_start);
                        tasks[num_tasks].base_p    = sidx_ptr->entries[k].base_p;
                        if (num_tasks > 0) tasks[num_tasks - 1].end_off = tasks[num_tasks].start_off;
                        num_tasks++;
                    }
                    tasks[num_tasks - 1].end_off = nread;
                    if (i_hi < sidx_ptr->count && sidx_ptr->entries[i_hi].file_offset == f_end) {
                        next_chunk_base_p = sidx_ptr->entries[i_hi].base_p;
                    } else {
                        const uint8_t *p_cur = rbuf + tasks[num_tasks - 1].start_off;
                        const uint8_t *p_end = rbuf + nread;
                        uint64_t p_tmp = tasks[num_tasks - 1].base_p;
                        while (p_cur < p_end) {
                            uint8_t b = *p_cur++;
                            uint64_t hg = __builtin_expect(b < 255, 1) ? b : ((uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8));
                            if (b == 255) p_cur += 2;
                            p_tmp += (hg << 1);
                        }
                        next_chunk_base_p = p_tmp;
                    }
                }
            }
            if (num_tasks == 0) {
                num_tasks = (nread < 65536) ? 1 : 256;
                if (num_tasks > (int)(nread / 512)) num_tasks = (nread / 512 > 0) ? (int)(nread / 512) : 1;
                tasks[0].start_off = 0;
                for (int t = 1; t < num_tasks; t++) {
                    size_t pos = (nread * (size_t)t) / (size_t)num_tasks;
                    if (pos < tasks[t - 1].start_off) pos = tasks[t - 1].start_off;
                    while (pos < nread && (rbuf[pos - 1] == 255 || (pos >= 2 && rbuf[pos - 2] == 255))) pos++;
                    tasks[t - 1].end_off = pos;
                    tasks[t].start_off   = pos;
                }
                tasks[num_tasks - 1].end_off = nread;
                uint64_t rp_tmp = cur_p_base;
                for (int t = 0; t < num_tasks; t++) {
                    tasks[t].base_p = rp_tmp;
                    const uint8_t *p_cur = rbuf + tasks[t].start_off;
                    const uint8_t *p_end = rbuf + tasks[t].end_off;
                    while (p_cur < p_end) {
                        uint8_t b = *p_cur++;
                        uint64_t hg = (b < 255) ? b : ((uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8));
                        if (b == 255) p_cur += 2;
                        rp_tmp += (hg << 1);
                    }
                }
                next_chunk_base_p = rp_tmp;
            }

            if (next_chunk_base_p > eff_split_p && !is_cancel_req()) {
                static const uint8_t HG2_MOD30[256] = {
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 0
                };
                uint64_t c_sw = 0ULL;
#ifdef _OPENMP
                #pragma omp parallel num_threads(active_threads) reduction(+:c_sw) if(active_threads > 1)
#endif
                {
#ifdef _OPENMP
                    int tid = omp_get_thread_num();
#else
                    int tid = 0;
#endif
                    SuperThreadLocalBuf *tl_ptr = (p1_tl_bufs && tid < n_threads) ? &p1_tl_bufs[tid] : NULL;
                    HitPrefetchRing hring0;
                    hring0.head = 0U; hring0.count = 0U;
                    uint64_t *l_act_blk = (p1_act_all && tid < n_threads) ? (p1_act_all + (size_t)tid * (size_t)K) : NULL;
                    uint64_t l_sw = 0ULL;

#ifdef _OPENMP
                    #pragma omp for schedule(dynamic, 1)
#endif
                    for (int t = 0; t < num_tasks; t++) {
                        if (__builtin_expect(is_cancel_req(), 0)) continue;
                        const uint8_t *p_cur = rbuf + tasks[t].start_off;
                        const uint8_t *p_end = rbuf + tasks[t].end_off;
                        uint64_t p = tasks[t].base_p;
                        uint32_t p_mod30 = (uint32_t)(p % 30ULL);

#if WAVE_HAS_R0_TAYLOR
                        if (__builtin_expect(p >= p1_r0_quad_min && p < p1_r0_max && (p_cur + 12 <= p_end), 1)) {
                            sieve_super_p1_r0_taylor_mod30(
                                &p_cur, p_end, &p,
                                win_bits, tl_ptr, &writer, &hring0, l_act_blk,
                                b0_hi, b0_lo, W_super, blk_len, inv_bl, blk_lens,
                                K, ram_blk, p1_r0_lin_min, p1_r0_max, &l_sw
                            );
                            p_mod30 = (uint32_t)(p % 30ULL);
                        }
#endif
#if WAVE_X86_RUNTIME_DISPATCH
                        if (__builtin_expect(cpu_has_avx2() && p >= p_avx_min0 && p < p_avx_max0 && (p_cur + 12 <= p_end), 1)) {
                            sieve_super_p1_avx2_mod30(
                                &p_cur, p_end, &p, &p_mod30, HG2_MOD30,
                                win_bits, tl_ptr, &writer, &hring0, l_act_blk,
                                b0_lo, b0_double, W_super, blk_len, inv_bl, blk_lens,
                                K, ram_blk, p_avx_max0, &l_sw
                            );
                        }
#endif
                        while (p_cur < p_end) {
                            uint8_t b_raw = *p_cur++;
                            if (__builtin_expect(b_raw < 255, 1)) {
                                p += ((uint64_t)b_raw << 1);
                                p_mod30 += HG2_MOD30[b_raw];
                                if (p_mod30 >= 30U) p_mod30 -= 30U;
                            } else {
                                uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                                p_cur += 2; p += (hg << 1); p_mod30 = (uint32_t)(p % 30ULL);
                            }
                            if (__builtin_expect(p <= eff_split_p, 0)) continue;
                            if (__builtin_expect(p > cpu_p1_limit, 0)) break;

                            l_sw++;
                            uint64_t rem  = mod128_u64_hw(b0_hi, b0_lo, p);
                            uint64_t u0   = (rem == 0ULL) ? 0ULL : (p - rem);
                            uint64_t c30  = (uint64_t)C30_LUT[p_mod30];
                            uint64_t ninv = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                            uint64_t d2 = ninv << 1; if (d2 >= p) d2 -= p;
                            uint64_t d4 = d2 << 1;   if (d4 >= p) d4 -= p;
                            uint64_t d6 = d4 + d2;   if (d6 >= p) d6 -= p;
                            uint64_t j0 = u0 + ninv; if (j0 >= p) j0 -= p;
                            uint64_t j1 = j0 + d6;   if (j1 >= p) j1 -= p;
                            uint64_t j2 = j1 + d4;   if (j2 >= p) j2 -= p;
                            uint64_t j3 = j2 + d2;   if (j3 >= p) j3 -= p;
                            uint64_t s2 = u0 << 1;   if (s2 >= p) s2 -= p;
                            uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                            uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
                            uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
                            uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
                            uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);
                            uint64_t js[8] = { j0, j1, j2, j3, j4, j5, j6, j7 };

                            if (__builtin_expect(p <= p_safe0, 1)) {
                                for (int r = 0; r < 8; r++) {
                                    for (uint64_t j = js[r]; j < W_super; j += p) {
                                        uint64_t b_id, off;
                                        super_divmod_bl(j, blk_len, inv_bl, &b_id, &off);
                                        if ((int)b_id < K && off < blk_lens[b_id]) {
                                            if (l_act_blk) l_act_blk[b_id]++;
                                            if ((int)b_id == ram_blk) { uint8_t _m = (uint8_t)(1U << r); if (!writer.crt_enabled || super_crt_survives(&writer, (int)b_id, off, _m)) hit_ring_push(&hring0, win_bits, off, _m); }
                                            else if (tl_ptr && tl_ptr->buf) super_tl_push(tl_ptr, &writer, (int)b_id, off, (uint32_t)r, 0);
                                        }
                                    }
                                }
                            } else {
                                u128 p2 = u128_mul_u64(p, p);
                                u128 base_x = u128_mul_u64(b0_lo, 30ULL);
                                if (b0_hi != 0ULL) {
                                    u128 hi_p = u128_mul_u64(b0_hi, 30ULL);
                                    base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
                                }
                                for (int r = 0; r < 8; r++) {
                                    uint64_t j = js[r];
                                    while (j < W_super) {
                                        u128 cand = u128_add(base_x, u128_add(u128_mul_u64(j, 30ULL), u128_from_u64(R30[r])));
                                        if (!u128_lt(cand, p2)) break;
                                        j += p;
                                    }
                                    for (; j < W_super; j += p) {
                                        uint64_t b_id, off;
                                        super_divmod_bl(j, blk_len, inv_bl, &b_id, &off);
                                        if ((int)b_id < K && off < blk_lens[b_id]) {
                                            if (l_act_blk) l_act_blk[b_id]++;
                                            if ((int)b_id == ram_blk) { uint8_t _m = (uint8_t)(1U << r); if (!writer.crt_enabled || super_crt_survives(&writer, (int)b_id, off, _m)) hit_ring_push(&hring0, win_bits, off, _m); }
                                            else if (tl_ptr && tl_ptr->buf) super_tl_push(tl_ptr, &writer, (int)b_id, off, (uint32_t)r, 0);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (!is_cancel_req()) {
                        hit_ring_flush(&hring0, win_bits);
                    }
                    c_sw += l_sw;
                }
                super_waves_total += c_sw;
            }

            p1_bytes_done += nread;
#ifdef _OPENMP
            if (progress_cb && !is_cancel_req()) {
                double now = omp_get_wtime();
                if (now - t_last_report >= 0.5) {
                    t_last_report = now;
                    uint64_t b_tot = (pass1_shard_bytes >= p1_bytes_done) ? pass1_shard_bytes : p1_bytes_done;
                    if (sgpu_started) {
                        uint64_t gw    = __atomic_load_n(&sgpu.live_waves, __ATOMIC_RELAXED);
                        uint32_t gpct  = __atomic_load_n(&sgpu.live_pct_x10, __ATOMIC_RELAXED);
                        if (gpct > 1000U) gpct = 1000U;
                        double f_cpu   = (b_tot > 0ULL) ? ((double)p1_bytes_done / (double)b_tot) : 1.0;
                        if (f_cpu > 1.0) f_cpu = 1.0;
                        uint64_t pct10 = (uint64_t)(500.0 * f_cpu + 0.5 * (double)gpct);
                        if (pct10 < p1_last_pct10) pct10 = p1_last_pct10;
                        if (pct10 > 1000ULL) pct10 = 1000ULL;
                        p1_last_pct10 = pct10;
                        progress_cb(0ULL, (uint64_t)K, pct10, 1000ULL, blk0_waves + super_waves_total + gw, now - t_super_start);
                    } else {
                        progress_cb(0ULL, (uint64_t)K, p1_bytes_done, b_tot, blk0_waves + super_waves_total, now - t_super_start);
                    }
                }
            }
#endif

            cur_p_base = next_chunk_base_p;
            int stop_now = (cur_p_base >= cpu_p1_limit || is_cancel_req() ||
                            __atomic_load_n(&writer.write_err, __ATOMIC_RELAXED) != 0) ? 1 : 0;
            async_reader_release(&reader, stop_now);
            if (stop_now) {
                while (1) {
                    DoubleBufSlot *rem_slot = async_reader_acquire(&reader);
                    int done = rem_slot->is_eof;
                    async_reader_release(&reader, 1);
                    if (done) break;
                }
                break;
            }
        }
        async_reader_join_and_destroy(&reader);
        if (p1_tl_bufs) {
            for (int ti = 0; ti < n_threads; ti++) {
                if (!is_cancel_req()) {
                    super_tl_flush_all(&p1_tl_bufs[ti], &writer, 0);
                }
                super_tl_free(&p1_tl_bufs[ti]);
            }
            free(p1_tl_bufs);
        }
        if (p1_act_all) {
            for (int ti = 0; ti < n_threads; ti++) {
                const uint64_t *src_a = p1_act_all + (size_t)ti * (size_t)K;
                for (int b = 0; b < K; b++) super_act_by_blk[b] += src_a[b];
            }
            free(p1_act_all);
        }
#ifdef _OPENMP
        t_p1_l3_cpu = omp_get_wtime() - t_p1_l3_0;
#endif
    }

    if (sgpu_started) {
        if (is_cancel_req() && g_gpu_request_cancel) g_gpu_request_cancel();
#ifdef _OPENMP
        double t_gw0 = omp_get_wtime();
#endif
        while (!__atomic_load_n(&sgpu.done, __ATOMIC_ACQUIRE)) {
            if (is_cancel_req() && g_gpu_request_cancel) g_gpu_request_cancel();
#ifdef _WIN32
            Sleep(150);
#else
            usleep(150000);
#endif
#ifdef _OPENMP
            if (progress_cb && !is_cancel_req()) {
                double now = omp_get_wtime();
                if (now - t_last_report >= 0.5) {
                    t_last_report = now;
                    uint32_t gpct  = __atomic_load_n(&sgpu.live_pct_x10, __ATOMIC_RELAXED);
                    if (gpct > 1000U) gpct = 1000U;
                    uint64_t gw    = __atomic_load_n(&sgpu.live_waves, __ATOMIC_RELAXED);
                    uint64_t pct10 = (p1_num_shards > 0 && eff_split_p < disk_covered_p && eff_split_p < cpu_p1_limit)
                                     ? (500ULL + ((uint64_t)gpct >> 1)) : (uint64_t)gpct;
                    if (pct10 < p1_last_pct10) pct10 = p1_last_pct10;
                    if (pct10 > 1000ULL) pct10 = 1000ULL;
                    p1_last_pct10 = pct10;
                    progress_cb(0ULL, (uint64_t)K, pct10, 1000ULL, blk0_waves + super_waves_total + gw, now - t_super_start);
                }
            }
#endif
        }
#ifdef _WIN32
        WaitForSingleObject(sgpu.thread_handle, INFINITE);
        CloseHandle(sgpu.thread_handle);
#else
        pthread_join(sgpu.thread_handle, NULL);
#endif
#ifdef _OPENMP
        t_p1_gpu_wait = omp_get_wtime() - t_gw0;
#endif
        if (sgpu.rc == 0) {
            super_waves_total += sgpu.waves;
            for (int b = 0; b < K; b++) super_act_by_blk[b] += gpu_act_by_blk[b];
            sgpu_done_ok = 1;
        } else if (sgpu.rc != WAVE_ERR_CANCELLED && !is_cancel_req()) {
            printf("\n[Super GPU fallback rc=%lld -> CPU L4 in Pass 2]\n", (long long)sgpu.rc);
            fflush(stdout);
        }
    }

    need_cpu_tail_in_p2 = (tail_min_p < max_base_odd && !sgpu_done_ok) ? 1 : 0;

    int flush_err = super_writer_flush_and_close(&writer);
    if (is_cancel_req()) reader_err = WAVE_ERR_CANCELLED;

#ifdef _OPENMP
    if (reader_err == 0 && flush_err == 0) {
        t_pass1_elapsed = omp_get_wtime() - t_p1_start;
        double wr_gb    = (double)writer.bytes_written / (1024.0 * 1024.0 * 1024.0);
        double b_per_h  = (writer.hits_written > 0ULL) ? ((double)writer.bytes_written / (double)writer.hits_written) : 0.0;
        if (sgpu_done_ok) {
            printf("\n[Profile Super Pass1] L1+L2(blk%d): %.1fs | L3-CPU(split..%.2fT): %.1fs (wait.SSD:%.1fs) | L4-GPU(p>%.2fT): %.1fs (K1:%.1f K2:%.1f K3:%.1f | wait.GPU:%.1fs) | tmp.wr(CRT+Rice): %.1f GiB (%.2f B/hit, disk:%.1fs cpu.stall:%.1fs gpu.stall:%.1fs ovf:%llu) | total: %.1fs\n",
                   ram_blk + 1, t_p1_l12, (double)tail_min_p * 1e-12, t_p1_l3_cpu, t_p1_ssd_wait,
                   (double)tail_min_p * 1e-12, sgpu.elapsed_sec,
                   sgpu.k1_sec, sgpu.k2_sec, sgpu.k3_sec, t_p1_gpu_wait,
                   wr_gb, b_per_h, writer.disk_write_sec, writer.cpu_stall_sec, writer.gpu_stall_sec,
                   (unsigned long long)writer.overflow_allocs, t_pass1_elapsed);
        } else {
            printf("\n[Profile Super Pass1] L1+L2(blk%d): %.1fs | L3-CPU(p>split): %.1fs (wait.SSD:%.1fs) | tmp.wr(CRT+Rice): %.1f GiB (%.2f B/hit, disk:%.1fs cpu.stall:%.1fs ovf:%llu) | total: %.1fs\n",
                   ram_blk + 1, t_p1_l12, t_p1_l3_cpu, t_p1_ssd_wait, wr_gb, b_per_h,
                   writer.disk_write_sec, writer.cpu_stall_sec,
                   (unsigned long long)writer.overflow_allocs, t_pass1_elapsed);
        }
        fflush(stdout);
    }
#endif

    if (reader_err != 0 || flush_err != 0) {
        leave_c_work();
        super_writer_cleanup(&writer, 1);
        free(super_act_by_blk); free(gpu_act_by_blk);
        for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
        free(s_indices); free(sh_min_p); free(sh_max_p); free(sh_fsz);
        free(p1_paths); free(p1_indices); free(p2_paths); free(p2_indices);
        free(p2_min_p); free(p2_max_p); free(p2_bytes); free(blk_p2_paths); free(blk_p2_indices);
        free_medium_wave_pool_mod30(&med_pool); free_small_wave_pool_mod30(&sm_pool);
        free(win_bits); free(rbuf0); free(rbuf1); free(blk_lens);
#ifdef _WIN32
        _aligned_free(tasks);
#else
        free(tasks);
#endif
        return (reader_err != 0) ? reader_err : flush_err;
    }

    if (io_super_waves_total) *io_super_waves_total = super_waves_total;
    if (io_super_act_by_blk) {
        for (int b = 0; b < K; b++) io_super_act_by_blk[b] = super_act_by_blk[b];
    }
    if (io_need_cpu_tail) *io_need_cpu_tail = need_cpu_tail_in_p2;
    if (io_tail_min_p)    *io_tail_min_p    = tail_min_p;
    } /* end if (!resume_mode) */

    /* ========================================================================
     * ПРОХОД 2: Поблочный прогон лёгких волн (p <= eff_split_p) || 2-поточный накат
     * ======================================================================== */
    BlockCrtFilterL1 p2_crt;
    block_crt_l1_alloc(&p2_crt);
    uint64_t final_waves_per_block = 0ULL;
    int blocks_done_this_call = 0;

    for (int step_i = 0; step_i < K && reader_err == 0; step_i++) {
        int b = reverse_order ? (K - 1 - step_i) : step_i;
        if (skip_block_mask && skip_block_mask[b]) continue;
        if (is_cancel_req()) { reader_err = WAVE_ERR_CANCELLED; break; }
#ifdef _OPENMP
        double t_b_start = omp_get_wtime();
        double t_b_stage = t_b_start;
#endif
        double t_b_l1 = 0.0, t_b_l2 = 0.0, t_b_l3 = 0.0, t_b_ssd_w = 0.0, t_b_app_w = 0.0, t_b_gpu_w = 0.0, t_b_pop = 0.0;
#ifndef _OPENMP
        (void)t_b_l1; (void)t_b_l2; (void)t_b_l3; (void)t_b_ssd_w; (void)t_b_app_w; (void)t_b_gpu_w; (void)t_b_pop;
#endif

        u128 cur_blk_b = u128_make(out_blk_b_start_hi[b], out_blk_b_start_lo[b]);
        uint64_t bl    = blk_lens[b];
        uint64_t cb_hi = out_blk_b_start_hi[b];
        uint64_t cb_lo = out_blk_b_start_lo[b];
        uint64_t p_safe = compute_p_safe_mod30(cur_blk_b);
        block_crt_l1_set_block(&p2_crt, cb_hi, cb_lo, sm_pool.max_p);

        uint64_t n_words = (bl + 7ULL) >> 3;
        if ((n_words << 3) > bl) memset(win_bits + bl, 0, (size_t)((n_words << 3) - bl));

        uint64_t blk_waves = 0ULL;
        uint64_t blk_short = 0ULL;
        uint64_t blk_act   = super_act_by_blk[b];
        uint64_t blk_sleep = 8ULL * super_waves_total - super_act_by_blk[b];
        uint64_t min_sp    = 5ULL;

        SuperApplyJob apply_job;
        memset(&apply_job, 0, sizeof(apply_job));
        int apply_started = 0;

        const char *cur_bin_path = (resume_mode && resume_paths) ? resume_paths[b] : (writer.file_paths ? writer.file_paths[b] : NULL);

        if (!resume_mode && b == ram_blk) {
            blk_waves += blk0_waves;
            blk_short += blk0_short;
            min_sp     = min_shard_p0;
        } else {
            if (sm_pool.count > 0ULL) {
                sieve_small_waves_l2_tiled_mod30(win_bits, cur_blk_b, bl, &sm_pool, n_threads);
                min_sp     = sm_pool.max_p;
                blk_waves += sm_pool.count;
                blk_short += sm_pool.count;
            } else {
                memset(win_bits, 0xFF, (size_t)bl);
            }
#ifdef _OPENMP
            { double now = omp_get_wtime(); t_b_l1 = now - t_b_stage; t_b_stage = now; }
#endif
            if (!is_cancel_req() && med_pool.count > 0ULL && min_sp == med_pool.min_p_excl) {
                sieve_medium_waves_bucket_mod30(win_bits, cur_blk_b, bl, &med_pool, n_threads);
                min_sp     = med_pool.max_p;
                blk_waves += med_pool.count;
                blk_short += med_pool.count;
            }
#ifdef _OPENMP
            { double now = omp_get_wtime(); t_b_l2 = now - t_b_stage; t_b_stage = now; }
#endif
            if (is_cancel_req()) { reader_err = WAVE_ERR_CANCELLED; break; }

            apply_job.file_path = cur_bin_path;
            apply_job.win_bits  = win_bits;
            apply_job.bl_actual = bl;
            if (super_apply_job_start(&apply_job) == 0) {
                apply_started = 1;
            } else {
                super_apply_job_exec(&apply_job);
                if (apply_job.rc != 0) reader_err = apply_job.rc;
            }
        }

        double b_dbl = (double)cb_hi * 18446744073709551616.0 + (double)cb_lo;
        uint64_t eff_split_odd = (eff_split_p & 1ULL) ? eff_split_p : (eff_split_p > 0ULL ? eff_split_p - 1ULL : 0ULL);
        uint64_t p2_cpu_limit  = eff_split_p;
        uint64_t p2_gpu_min_p  = eff_split_odd;

        /* Гибридный Проход 2: отдаём (p2_gpu_min_p ; eff_split_odd] (1e23 + 1e24) на GTX 1060 параллельно с CPU и apply.tmp */
        GpuTailJob p2_gpu_job;
        memset(&p2_gpu_job, 0, sizeof(p2_gpu_job));
        int p2_gpu_started = 0;
        int p2_gpu_done_ok = 0;
        if (reader_err == 0 && !need_cpu_tail_in_p2 && !is_cancel_req() &&
            is_gpu_tail_env_enabled() && try_load_gpu_tail_dll() == 0) {
            uint64_t cand_p2 = choose_pass2_gpu_split_p(b_dbl, bl, min_sp, eff_split_odd, n_threads);
            if (cand_p2 < eff_split_odd && gpu_tail_job_can_run(cand_p2, eff_split_odd, bl, b_dbl)) {
                p2_gpu_job.win_bits     = win_bits;
                p2_gpu_job.cur_b_hi     = cb_hi;
                p2_gpu_job.cur_b_lo     = cb_lo;
                p2_gpu_job.bl           = bl;
                p2_gpu_job.tail_min_p   = cand_p2;
                p2_gpu_job.max_base_odd = eff_split_odd;
                if (gpu_tail_job_start(&p2_gpu_job) == 0) {
                    p2_gpu_started = 1;
                    p2_gpu_min_p   = cand_p2;
                    p2_cpu_limit   = cand_p2;
                }
            }
        }

        uint64_t p_avx_min = (uint64_t)(b_dbl / 1125899906842624.0) + 1024ULL;
        if (p_avx_min <= bl)     p_avx_min = bl + 1ULL;
        if (p_avx_min <= min_sp) p_avx_min = min_sp + 1ULL;
        uint64_t p_avx_max = (p_safe < p2_cpu_limit) ? p_safe : p2_cpu_limit;
        if (p_avx_max > (1ULL << 50)) p_avx_max = (1ULL << 50);
        uint64_t p2_r0_quad_min = UINT64_MAX, p2_r0_lin_min = UINT64_MAX, p2_r0_max = 0ULL;
#if WAVE_HAS_R0_TAYLOR
        compute_r0_taylor_bounds_cpu(
            cb_hi, cb_lo, b_dbl, bl, min_sp, p_safe, p2_cpu_limit, 0,
            &p2_r0_quad_min, &p2_r0_lin_min, &p2_r0_max
        );
#endif

        /* Отбрасываем тома, покрытые L1+L2 (<= min_sp) или переданные GPU (>= p2_cpu_limit) */
        int blk_p2_num = 0;
        uint64_t blk_p2_bytes = 0ULL;
        for (int s = 0; s < p2_num_shards; s++) {
            if (p2_max_p[s] <= min_sp || p2_min_p[s] >= p2_cpu_limit) continue;
            if (s > 0 && p2_max_p[s - 1] >= p2_cpu_limit) continue; /* Предыдущий том уже полностью покрыл p2_cpu_limit */
            uint64_t stop_off_b = p2_indices[s].stop_file_offset;
            if (p2_max_p[s] > p2_cpu_limit && p2_indices[s].entries != NULL && p2_indices[s].count > 0ULL) {
                uint64_t ub = idx_upper_bound_p(p2_indices[s].entries, p2_indices[s].count, p2_cpu_limit);
                if (ub < p2_indices[s].count && p2_indices[s].entries[ub].file_offset < stop_off_b) {
                    stop_off_b = p2_indices[s].entries[ub].file_offset;
                }
            }
            blk_p2_paths[blk_p2_num]                    = p2_paths[s];
            blk_p2_indices[blk_p2_num].entries          = p2_indices[s].entries;
            blk_p2_indices[blk_p2_num].count            = p2_indices[s].count;
            blk_p2_indices[blk_p2_num].stop_file_offset = stop_off_b;
            if (stop_off_b > sizeof(ShardHeader)) {
                blk_p2_bytes += (stop_off_b - sizeof(ShardHeader));
            }
            blk_p2_num++;
        }

        /* В гибридном Проходе 2 оставляем 2 логических потока под 2-поточный накат GPU и apply.tmp,
         * чтобы хост-потоки GPU не голодали при 11 потоках OpenMP (убирает wait: 50s). */
        int p2_cpu_threads = (p2_gpu_started && n_threads >= 6) ? (n_threads - 2) : n_threads;
        uint64_t p2_last_pct10 = 0ULL;
        int p2_ran_cpu = 0;
        (void)p2_last_pct10; (void)p2_ran_cpu;

        if (reader_err == 0 && blk_p2_num > 0 && min_sp < p2_cpu_limit && !is_cancel_req()) {
            p2_ran_cpu = 1;
#ifdef _OPENMP
            double t_l3_0 = omp_get_wtime();
#endif
            AsyncShardReader reader;
            reader.num_shards    = blk_p2_num;
            reader.shard_paths   = blk_p2_paths;
            reader.shard_indices = blk_p2_indices;
            reader.max_base_p    = p2_cpu_limit;
            reader.rbuf_cap      = RBUF_CAP;
            reader.slots[0].data = rbuf0;
            reader.slots[1].data = rbuf1;
            async_reader_start(&reader);

            uint64_t cur_p_base = 3ULL;
            uint64_t b_bytes_done = 0ULL;

            while (1) {
#ifdef _OPENMP
                double t_io0 = omp_get_wtime();
#endif
                DoubleBufSlot *slot = async_reader_acquire(&reader);
#ifdef _OPENMP
                t_b_ssd_w += omp_get_wtime() - t_io0;
#endif
                if (slot->is_eof) {
                    reader_err = reader.error_code;
                    async_reader_release(&reader, 1);
                    break;
                }
                if (slot->chunk_base_p > 0ULL) cur_p_base = slot->chunk_base_p;

                const uint8_t *rbuf = slot->data;
                size_t nread = slot->nread;
                int s_idx = slot->shard_idx;
                uint64_t f_start = slot->file_start_off;
                uint64_t f_end   = f_start + (uint64_t)nread;

                int active_threads = (nread < 65536) ? 1 : p2_cpu_threads;
                int num_tasks = 0;
                uint64_t next_chunk_base_p = cur_p_base;

                const LoadedShardIndex *sidx_ptr = &blk_p2_indices[s_idx];
                if (sidx_ptr->entries != NULL && sidx_ptr->count > 0ULL && nread >= 65536) {
                    uint64_t i_lo = idx_lower_bound_off(sidx_ptr->entries, sidx_ptr->count, f_start);
                    uint64_t i_hi = idx_lower_bound_off(sidx_ptr->entries, sidx_ptr->count, f_end);
                    if (i_lo < i_hi && sidx_ptr->entries[i_lo].file_offset == f_start) {
                        uint64_t avail = i_hi - i_lo;
                        uint64_t step_idx = (avail + (uint64_t)MAX_CHUNK_TASKS - 1ULL) / (uint64_t)MAX_CHUNK_TASKS;
                        if (step_idx < 1ULL) step_idx = 1ULL;
                        for (uint64_t k = i_lo; k < i_hi && num_tasks < MAX_CHUNK_TASKS; k += step_idx) {
                            tasks[num_tasks].start_off = (size_t)(sidx_ptr->entries[k].file_offset - f_start);
                            tasks[num_tasks].base_p    = sidx_ptr->entries[k].base_p;
                            if (num_tasks > 0) tasks[num_tasks - 1].end_off = tasks[num_tasks].start_off;
                            num_tasks++;
                        }
                        tasks[num_tasks - 1].end_off = nread;
                        if (i_hi < sidx_ptr->count && sidx_ptr->entries[i_hi].file_offset == f_end) {
                            next_chunk_base_p = sidx_ptr->entries[i_hi].base_p;
                        } else {
                            const uint8_t *p_cur = rbuf + tasks[num_tasks - 1].start_off;
                            const uint8_t *p_end = rbuf + nread;
                            uint64_t p_tmp = tasks[num_tasks - 1].base_p;
                            while (p_cur < p_end) {
                                uint8_t b_raw = *p_cur++;
                                uint64_t hg = __builtin_expect(b_raw < 255, 1) ? b_raw : ((uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8));
                                if (b_raw == 255) p_cur += 2;
                                p_tmp += (hg << 1);
                            }
                            next_chunk_base_p = p_tmp;
                        }
                    }
                }
                if (num_tasks == 0) {
                    int target_tasks = (cur_p_base < 1000000000ULL) ? 1024 : 256;
                    num_tasks = (nread < 65536) ? 1 : target_tasks;
                    if (num_tasks > (int)(nread / 512)) num_tasks = (nread / 512 > 0) ? (int)(nread / 512) : 1;
                    tasks[0].start_off = 0;
                    for (int t = 1; t < num_tasks; t++) {
                        size_t pos = (nread * (size_t)t) / (size_t)num_tasks;
                        if (pos < tasks[t - 1].start_off) pos = tasks[t - 1].start_off;
                        while (pos < nread && (rbuf[pos - 1] == 255 || (pos >= 2 && rbuf[pos - 2] == 255))) pos++;
                        tasks[t - 1].end_off = pos;
                        tasks[t].start_off   = pos;
                    }
                    tasks[num_tasks - 1].end_off = nread;
                    uint64_t rp_tmp = cur_p_base;
                    for (int t = 0; t < num_tasks; t++) {
                        tasks[t].base_p = rp_tmp;
                        const uint8_t *p_cur = rbuf + tasks[t].start_off;
                        const uint8_t *p_end = rbuf + tasks[t].end_off;
                        while (p_cur < p_end) {
                            uint8_t b_raw = *p_cur++;
                            uint64_t hg = (b_raw < 255) ? b_raw : ((uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8));
                            if (b_raw == 255) p_cur += 2;
                            rp_tmp += (hg << 1);
                        }
                    }
                    next_chunk_base_p = rp_tmp;
                }

                uint64_t c_w = 0, c_sh = 0, c_al = 0, c_sl = 0;
                static const uint8_t HG2_MOD30[256] = {
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
                     0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 0
                };

#ifdef _OPENMP
                #pragma omp parallel for schedule(dynamic, 1) reduction(+:c_w,c_sh,c_al,c_sl) num_threads(active_threads) if(active_threads > 1)
#endif
                for (int t = 0; t < num_tasks; t++) {
                    if (__builtin_expect(is_cancel_req(), 0)) continue;
                    const uint8_t *p_cur = rbuf + tasks[t].start_off;
                    const uint8_t *p_end = rbuf + tasks[t].end_off;
                    uint64_t p = tasks[t].base_p;
                    uint32_t p_mod30 = (uint32_t)(p % 30ULL);
                    uint64_t l_w = 0, l_sh = 0, l_al = 0, l_sl = 0;
                    HitPrefetchRing hring;
                    hring.head = 0U; hring.count = 0U;

#if WAVE_HAS_R0_TAYLOR
                    if (__builtin_expect(p >= p2_r0_quad_min && p < p2_r0_max && (p_cur + 12 <= p_end), 1)) {
                        sieve_chunk_r0_taylor_mod30(
                            &p_cur, p_end, &p,
                            win_bits, &p2_crt, cb_hi, cb_lo, bl, p2_r0_lin_min, p2_r0_max,
                            &hring, &l_w, &l_al, &l_sl
                        );
                        p_mod30 = (uint32_t)(p % 30ULL);
                    }
#endif
#if WAVE_X86_RUNTIME_DISPATCH
                    if (__builtin_expect(cpu_has_avx2() && p >= p_avx_min && p < p_avx_max && (p_cur + 12 <= p_end), 1)) {
                        sieve_chunk_avx2_mod30(
                            &p_cur, p_end, &p, &p_mod30, HG2_MOD30,
                            win_bits, &p2_crt, cb_lo, b_dbl, bl, p_avx_max,
                            &hring, &l_w, &l_al, &l_sl
                        );
                    }
#endif
                    while (p_cur < p_end) {
                        uint8_t b_raw = *p_cur++;
                        if (__builtin_expect(b_raw < 255, 1)) {
                            p += ((uint64_t)b_raw << 1);
                            p_mod30 += HG2_MOD30[b_raw];
                            if (p_mod30 >= 30U) p_mod30 -= 30U;
                        } else {
                            uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                            p_cur += 2; p += (hg << 1); p_mod30 = (uint32_t)(p % 30ULL);
                        }
                        if (__builtin_expect(p <= min_sp, 0)) continue;
                        if (__builtin_expect(p > p2_cpu_limit, 0)) break;

                        l_w++;
                        uint64_t rem  = mod128_u64_fast(cb_hi, cb_lo, b_dbl, p);
                        uint64_t u0   = (rem == 0ULL) ? 0ULL : (p - rem);
                        uint64_t c30  = (uint64_t)C30_LUT[p_mod30];
                        uint64_t ninv = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
                        uint64_t d2 = ninv << 1; if (d2 >= p) d2 -= p;
                        uint64_t d4 = d2 << 1;   if (d4 >= p) d4 -= p;
                        uint64_t d6 = d4 + d2;   if (d6 >= p) d6 -= p;
                        uint64_t j0 = u0 + ninv; if (j0 >= p) j0 -= p;
                        uint64_t j1 = j0 + d6;   if (j1 >= p) j1 -= p;
                        uint64_t j2 = j1 + d4;   if (j2 >= p) j2 -= p;
                        uint64_t j3 = j2 + d2;   if (j3 >= p) j3 -= p;
                        uint64_t s2 = u0 << 1;   if (s2 >= p) s2 -= p;
                        uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
                        uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
                        uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
                        uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
                        uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);

                        if (__builtin_expect(p <= p_safe && p > bl, 1)) {
                            uint64_t any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |
                                                (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;
                            if (__builtin_expect(any_hit == 0ULL, 1)) {
                                l_sl += 8ULL;
                            } else {
                                uint64_t h0 = (j0 < bl), h1 = (j1 < bl), h2 = (j2 < bl), h3 = (j3 < bl);
                                uint64_t h4 = (j4 < bl), h5 = (j5 < bl), h6 = (j6 < bl), h7 = (j7 < bl);
                                uint64_t hits = h0 + h1 + h2 + h3 + h4 + h5 + h6 + h7;
                                l_al += hits; l_sl += 8ULL - hits;
                                if (h0) hit_ring_push_crt(&hring, win_bits, &p2_crt, j0, 0x01U);
                                if (h1) hit_ring_push_crt(&hring, win_bits, &p2_crt, j1, 0x02U);
                                if (h2) hit_ring_push_crt(&hring, win_bits, &p2_crt, j2, 0x04U);
                                if (h3) hit_ring_push_crt(&hring, win_bits, &p2_crt, j3, 0x08U);
                                if (h4) hit_ring_push_crt(&hring, win_bits, &p2_crt, j4, 0x10U);
                                if (h5) hit_ring_push_crt(&hring, win_bits, &p2_crt, j5, 0x20U);
                                if (h6) hit_ring_push_crt(&hring, win_bits, &p2_crt, j6, 0x40U);
                                if (h7) hit_ring_push_crt(&hring, win_bits, &p2_crt, j7, 0x80U);
                            }
                        } else if (p <= p_safe) {
                            l_sh++;
                            for (uint64_t j = j0; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x01U);
                            for (uint64_t j = j1; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x02U);
                            for (uint64_t j = j2; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x04U);
                            for (uint64_t j = j3; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x08U);
                            for (uint64_t j = j4; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x10U);
                            for (uint64_t j = j5; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x20U);
                            for (uint64_t j = j6; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x40U);
                            for (uint64_t j = j7; j < bl; j += p) hit_ring_push_crt(&hring, win_bits, &p2_crt, j, 0x80U);
                        } else {
                            int is_short = (p <= bl);
                            if (is_short) l_sh++;
                            u128 p2 = u128_mul_u64(p, p);
                            u128 base_x = u128_mul_u64(cb_lo, 30ULL);
                            if (cb_hi != 0ULL) {
                                u128 hi_p = u128_mul_u64(cb_hi, 30ULL);
                                base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
                            }
                            uint64_t js[8] = { j0, j1, j2, j3, j4, j5, j6, j7 };
                            for (int ray = 0; ray < 8; ray++) {
                                uint64_t j = js[ray];
                                uint8_t mask = (uint8_t)(1U << ray);
                                while (j < bl) {
                                    u128 cand = u128_add(base_x, u128_add(u128_mul_u64(j, 30ULL), u128_from_u64(R30[ray])));
                                    if (!u128_lt(cand, p2)) break;
                                    j += p;
                                }
                                if (j < bl) {
                                    if (!is_short) l_al++;
                                    for (; j < bl; j += p) hit_ring_push(&hring, win_bits, j, mask);
                                } else {
                                    if (!is_short) l_sl++;
                                }
                            }
                        }
                    }
                    hit_ring_flush(&hring, win_bits);
                    c_w += l_w; c_sh += l_sh; c_al += l_al; c_sl += l_sl;
                }

                blk_waves += c_w; blk_short += c_sh; blk_act += c_al; blk_sleep += c_sl;
                b_bytes_done += nread;
#ifdef _OPENMP
                if (progress_cb && !is_cancel_req()) {
                    double now = omp_get_wtime();
                    if (now - t_last_report >= 0.5) {
                        t_last_report = now;
                        uint64_t b_tot = (blk_p2_bytes >= b_bytes_done) ? blk_p2_bytes : b_bytes_done;
                        if (p2_gpu_started) {
                            uint64_t gw2   = __atomic_load_n(&p2_gpu_job.live_waves, __ATOMIC_RELAXED);
                            uint32_t gpct2 = __atomic_load_n(&p2_gpu_job.live_pct_x10, __ATOMIC_RELAXED);
                            if (gpct2 > 1000U) gpct2 = 1000U;
                            double f_cpu   = (b_tot > 0ULL) ? ((double)b_bytes_done / (double)b_tot) : 1.0;
                            if (f_cpu > 1.0) f_cpu = 1.0;
                            uint64_t pct10 = (uint64_t)(500.0 * f_cpu + 0.5 * (double)gpct2);
                            if (pct10 < p2_last_pct10) pct10 = p2_last_pct10;
                            if (pct10 > 1000ULL) pct10 = 1000ULL;
                            p2_last_pct10 = pct10;
                            progress_cb((uint64_t)(step_i + 1), (uint64_t)K, pct10, 1000ULL, blk_waves + super_waves_total + gw2, now - t_super_start);
                        } else {
                            progress_cb((uint64_t)(step_i + 1), (uint64_t)K, b_bytes_done, b_tot, blk_waves + super_waves_total, now - t_super_start);
                        }
                    }
                }
#endif
                cur_p_base = next_chunk_base_p;
                int stop_now = (cur_p_base >= p2_cpu_limit || is_cancel_req()) ? 1 : 0;
                async_reader_release(&reader, stop_now);
                if (stop_now) {
                    while (1) {
                        DoubleBufSlot *rem_slot = async_reader_acquire(&reader);
                        int done = rem_slot->is_eof;
                        async_reader_release(&reader, 1);
                        if (done) break;
                    }
                    break;
                }
            }
            async_reader_join_and_destroy(&reader);
#ifdef _OPENMP
            t_b_l3 = omp_get_wtime() - t_l3_0;
#endif
        }

        if (p2_gpu_started) {
            if (is_cancel_req() && g_gpu_request_cancel) g_gpu_request_cancel();
#ifdef _OPENMP
            double t_gw2_0 = omp_get_wtime();
#endif
            while (!__atomic_load_n(&p2_gpu_job.done, __ATOMIC_ACQUIRE)) {
                if (is_cancel_req() && g_gpu_request_cancel) g_gpu_request_cancel();
#ifdef _WIN32
                Sleep(100);
#else
                usleep(100000);
#endif
#ifdef _OPENMP
                if (progress_cb && !is_cancel_req()) {
                    double now = omp_get_wtime();
                    if (now - t_last_report >= 0.5) {
                        t_last_report = now;
                        uint32_t gpct2 = __atomic_load_n(&p2_gpu_job.live_pct_x10, __ATOMIC_RELAXED);
                        if (gpct2 > 1000U) gpct2 = 1000U;
                        uint64_t gw2   = __atomic_load_n(&p2_gpu_job.live_waves, __ATOMIC_RELAXED);
                        uint64_t pct10 = p2_ran_cpu ? (500ULL + ((uint64_t)gpct2 >> 1)) : (uint64_t)gpct2;
                        if (pct10 < p2_last_pct10) pct10 = p2_last_pct10;
                        if (pct10 > 1000ULL) pct10 = 1000ULL;
                        p2_last_pct10 = pct10;
                        progress_cb((uint64_t)(step_i + 1), (uint64_t)K, pct10, 1000ULL, blk_waves + super_waves_total + gw2, now - t_super_start);
                    }
                }
#endif
            }
            gpu_tail_job_join(&p2_gpu_job);
#ifdef _OPENMP
            t_b_gpu_w = omp_get_wtime() - t_gw2_0;
#endif
            if (p2_gpu_job.rc == 0) {
                blk_waves += p2_gpu_job.waves;
                blk_short += p2_gpu_job.short_w;
                blk_act   += p2_gpu_job.act_long;
                blk_sleep += p2_gpu_job.sleep_r;
                p2_gpu_done_ok = 1;
            } else if (p2_gpu_job.rc == WAVE_ERR_CANCELLED || is_cancel_req()) {
                if (reader_err == 0) reader_err = WAVE_ERR_CANCELLED;
            } else {
                printf("\n[Pass2 GPU fallback rc=%lld -> CPU L4]\n", (long long)p2_gpu_job.rc);
                fflush(stdout);
            }
        }

        if (apply_started) {
#ifdef _OPENMP
            double t_aw0 = omp_get_wtime();
#endif
            super_apply_job_join(&apply_job);
#ifdef _OPENMP
            t_b_app_w = omp_get_wtime() - t_aw0;
#endif
            if (apply_job.rc != 0 && reader_err == 0) reader_err = apply_job.rc;
        }

        if (is_cancel_req()) reader_err = WAVE_ERR_CANCELLED;
        if (reader_err != 0) break;

        /* Если GPU в Проходе 2 вернул ошибку, безопасно добираем (p2_gpu_min_p ; eff_split_odd] на CPU */
        if (p2_gpu_started && !p2_gpu_done_ok && p2_gpu_min_p < eff_split_odd) {
            uint64_t tw2 = 0ULL, ts2 = 0ULL, ta2 = 0ULL, tsl2 = 0ULL;
            uint64_t p_avx_max_fb2 = (p_safe < eff_split_odd) ? p_safe : eff_split_odd;
            if (p_avx_max_fb2 > (1ULL << 50)) p_avx_max_fb2 = (1ULL << 50);
            int64_t trc2 = sieve_tail_on_the_fly_mod30(
                win_bits, cb_hi, cb_lo, b_dbl, bl, p_safe, p_avx_min, p_avx_max_fb2,
                p2_gpu_min_p, eff_split_odd, n_threads,
                (uint64_t)(b + 1), (uint64_t)K, blk_waves + super_waves_total, progress_cb,
                &tw2, &ts2, &ta2, &tsl2
            );
            if (trc2 != 0) {
                reader_err = (int)trc2;
                break;
            }
            blk_waves += tw2;
            blk_short += ts2;
            blk_act   += ta2;
            blk_sleep += tsl2;
        }

        if (need_cpu_tail_in_p2) {
            uint64_t tw = 0ULL, ts = 0ULL, ta = 0ULL, tsl = 0ULL;
            uint64_t p_avx_max_t = (p_safe < max_base_odd) ? p_safe : max_base_odd;
            if (p_avx_max_t > (1ULL << 50)) p_avx_max_t = (1ULL << 50);
            int64_t trc = sieve_tail_on_the_fly_mod30(
                win_bits, cb_hi, cb_lo, b_dbl, bl, p_safe, p_avx_min, p_avx_max_t,
                tail_min_p, max_base_odd, n_threads,
                (uint64_t)(b + 1), (uint64_t)K, blk_waves + super_waves_total, progress_cb,
                &tw, &ts, &ta, &tsl
            );
            if (trc != 0) {
                reader_err = (int)trc;
                break;
            }
            blk_waves += tw;
            blk_short += ts;
            blk_act   += ta;
            blk_sleep += tsl;
        }

        mask_mod30_boundaries(win_bits, cur_blk_b, bl, b_start_global, b_end_global, eff_start, x_end);

#ifdef _OPENMP
        double t_pop0 = omp_get_wtime();
#endif
        uint64_t blk_found = popcnt_words_portable((const uint64_t *)win_bits, n_words, n_threads);

        u128 fx = u128_from_u64(0), lx = u128_from_u64(0);
        int hp = 0;
        if (blk_found > 0ULL) {
            u128 base_x = u128_mul_u64(cb_lo, 30ULL);
            if (cb_hi != 0ULL) {
                u128 hi_p = u128_mul_u64(cb_hi, 30ULL);
                base_x = u128_add(u128_make(u128_lo(hi_p), 0ULL), base_x);
            }
            for (uint64_t k = 0; k < bl; k++) {
                uint8_t v = win_bits[k];
                if (v) {
                    int bit = __builtin_ctz((unsigned int)v);
                    fx = u128_add(base_x, u128_add(u128_mul_u64(k, 30ULL), u128_from_u64(R30[bit])));
                    hp = 1;
                    break;
                }
            }
            for (uint64_t k = bl; k > 0; k--) {
                uint8_t v = win_bits[k - 1ULL];
                if (v) {
                    int bit = 7;
                    while (bit > 0 && ((v >> bit) & 1U) == 0U) bit--;
                    lx = u128_add(base_x, u128_add(u128_mul_u64(k - 1ULL, 30ULL), u128_from_u64(R30[bit])));
                    break;
                }
            }
        }
#ifdef _OPENMP
        t_b_pop = omp_get_wtime() - t_pop0;
        if (p2_gpu_done_ok) {
            printf("\n[Profile Super blk.%d/%d] L1: %.1fs | L2: %.1fs | L3-CPU(<=%.0fB): %.1fs (wait.SSD:%.1fs) | GPU(%.0fB..%.0fB): %.1fs (K1:%.1f K2:%.1f K3:%.1f | wait:%.1fs) | apply.tmp(2T): %.1fs (wait:%.1fs) | popcnt: %.1fs | total: %.1fs\n",
                   b + 1, K, t_b_l1, t_b_l2,
                   (double)p2_cpu_limit * 1e-9, t_b_l3, t_b_ssd_w,
                   (double)p2_gpu_min_p * 1e-9, (double)eff_split_p * 1e-9,
                   p2_gpu_job.elapsed_sec, p2_gpu_job.k1_sec, p2_gpu_job.k2_sec, p2_gpu_job.k3_sec, t_b_gpu_w,
                   apply_job.elapsed_sec, t_b_app_w, t_b_pop, omp_get_wtime() - t_b_start);
        } else {
            printf("\n[Profile Super blk.%d/%d] L1: %.1fs | L2: %.1fs | L3-CPU(p<=split): %.1fs (wait.SSD:%.1fs) | apply.tmp(2T): %.1fs (wait:%.1fs) | popcnt: %.1fs | total: %.1fs\n",
                   b + 1, K, t_b_l1, t_b_l2, t_b_l3, t_b_ssd_w, apply_job.elapsed_sec, t_b_app_w, t_b_pop, omp_get_wtime() - t_b_start);
        }
        fflush(stdout);
#endif

        out_blk_found[b]       = blk_found;
        out_blk_first_x_hi[b]  = u128_hi(fx);
        out_blk_first_x_lo[b]  = u128_lo(fx);
        out_blk_last_x_hi[b]   = u128_hi(lx);
        out_blk_last_x_lo[b]   = u128_lo(lx);
        out_blk_has_prime[b]   = hp;
        out_blk_short_waves[b] = blk_short;
        out_blk_active_long[b] = blk_act;
        out_blk_sleeping[b]    = blk_sleep;
        final_waves_per_block  = blk_waves + super_waves_total;
        blocks_done_this_call++;

#ifdef _OPENMP
        double blk_wall_sec = omp_get_wtime() - t_b_start;
        if (progress_cb) {
            uint64_t b_tot = (pass2_shard_bytes > 0) ? pass2_shard_bytes : 1ULL;
            progress_cb((uint64_t)(step_i + 1), (uint64_t)K, b_tot, b_tot, final_waves_per_block, omp_get_wtime() - t_super_start);
        }
#else
        double blk_wall_sec = 0.0;
#endif

        /* Сначала фиксируем результат блока в логе/курсоре/resume.json, и только затем удаляем корзину */
        if (block_done_cb) {
            block_done_cb(
                b, blk_found,
                u128_hi(fx), u128_lo(fx),
                u128_hi(lx), u128_lo(lx),
                hp, blk_short, blk_act, blk_sleep,
                final_waves_per_block, blk_wall_sec, t_pass1_elapsed
            );
        }
        if (cur_bin_path != NULL) {
            remove_file_utf8(cur_bin_path);
        }
    }

    block_crt_l1_free(&p2_crt);
    leave_c_work();
    /* При прерывании по Ctrl+C после завершения >= 1 блока (или в режиме resume) сохраняем оставшиеся корзины на диске! */
    int preserve_bins = (reader_err == WAVE_ERR_CANCELLED && (resume_mode || blocks_done_this_call > 0)) ? 1 : 0;
    if (!resume_mode) {
        super_writer_cleanup(&writer, preserve_bins ? 0 : 1);
    }
    if (resume_paths) {
        for (int b = 0; b < K; b++) {
            if (!preserve_bins && reader_err == 0 && resume_paths[b]) {
                remove_file_utf8(resume_paths[b]);
            }
            free(resume_paths[b]);
        }
        free(resume_paths);
    }
    free(super_act_by_blk);
    free(gpu_act_by_blk);
    for (int s = 0; s < num_shards; s++) free(s_indices[s].entries);
    free(s_indices);
    free(sh_min_p);
    free(sh_max_p);
    free(sh_fsz);
    free(p1_paths);
    free(p1_indices);
    free(p2_paths);
    free(p2_indices);
    free(p2_min_p);
    free(p2_max_p);
    free(p2_bytes);
    free(blk_p2_paths);
    free(blk_p2_indices);
    free_medium_wave_pool_mod30(&med_pool);
    free_small_wave_pool_mod30(&sm_pool);
    free(win_bits);
    free(rbuf0);
    free(rbuf1);
    free(blk_lens);
#ifdef _WIN32
    _aligned_free(tasks);
#else
    free(tasks);
#endif

    if (reader_err != 0) return reader_err;

    *out_total_base_waves = final_waves_per_block;
    *out_actual_blocks    = (uint64_t)K;
    return 0;
}

EXPORT int64_t sieve_super_window_mod30_c(
    uint64_t x_start_hi, uint64_t x_start_lo,
    uint64_t x_end_hi,   uint64_t x_end_lo,
    uint64_t max_base_p,
    uint64_t block_b30,
    uint64_t split_p,
    const char *temp_dir,
    int n_threads,
    int num_shards,
    const char **shard_paths,
    const char **idx_paths,
    int max_out_blocks,
    uint64_t *out_blk_found,
    uint64_t *out_blk_first_x_hi, uint64_t *out_blk_first_x_lo,
    uint64_t *out_blk_last_x_hi,  uint64_t *out_blk_last_x_lo,
    int      *out_blk_has_prime,
    uint64_t *out_blk_short_waves,
    uint64_t *out_blk_active_long,
    uint64_t *out_blk_sleeping,
    uint64_t *out_blk_b_start_hi, uint64_t *out_blk_b_start_lo,
    uint64_t *out_blk_b_end_hi,   uint64_t *out_blk_b_end_lo,
    uint64_t *out_blk_len,
    uint64_t *out_total_base_waves,
    uint64_t *out_actual_blocks,
    SieveProgressCb progress_cb
) {
    return sieve_super_window_ex_c(
        x_start_hi, x_start_lo, x_end_hi, x_end_lo,
        max_base_p, block_b30, split_p, temp_dir,
        n_threads, num_shards, shard_paths, idx_paths,
        max_out_blocks,
        0, 0, 0ULL, NULL,
        NULL, NULL, NULL, NULL,
        out_blk_found,
        out_blk_first_x_hi, out_blk_first_x_lo,
        out_blk_last_x_hi, out_blk_last_x_lo,
        out_blk_has_prime,
        out_blk_short_waves, out_blk_active_long, out_blk_sleeping,
        out_blk_b_start_hi, out_blk_b_start_lo,
        out_blk_b_end_hi, out_blk_b_end_lo,
        out_blk_len, out_total_base_waves, out_actual_blocks,
        progress_cb, NULL
    );
}

/* ============================================================================
 * 7. АВТОКАЛИБРОВКА БАЛАНСА CPU / GPU (~2.5-3.0 С, БЕЗ ДИСКОВЫХ ТОМОВ)
 * Замеряет реальный темп CPU L3 (AVX2 или скаляр) и GPU L4 (OpenCL) на текущем ПК
 * и сразу применяет измеренный профиль через set_hw_profile_c().
 * ============================================================================ */
static double get_wall_sec_bench(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#elif defined(_WIN32)
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart / (double)freq.QuadPart;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC;
#endif
}

static uint64_t run_cpu_delta_bench_pass(
    const uint8_t *delta_buf,
    const ChunkTask *tasks,
    int num_tasks,
    uint8_t *win_bits,
    uint64_t cur_b_hi,
    uint64_t cur_b_lo,
    double b_double,
    uint64_t bl,
    uint64_t p_avx_min,
    uint64_t p_avx_max,
    int n_threads
) {
    static const uint8_t HG2_MOD30[256] = {
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28,
         0,  2,  4,  6,  8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 0
    };
    uint64_t b_r0_quad_min = UINT64_MAX, b_r0_lin_min = UINT64_MAX, b_r0_max = 0ULL;
#if WAVE_HAS_R0_TAYLOR
    compute_r0_taylor_bounds_cpu(
        cur_b_hi, cur_b_lo, b_double, bl, 5ULL, p_avx_max, p_avx_max, 0,
        &b_r0_quad_min, &b_r0_lin_min, &b_r0_max
    );
#endif
    uint64_t total_w = 0ULL;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:total_w) num_threads(n_threads) if(n_threads > 1)
#endif
    for (int t = 0; t < num_tasks; t++) {
        if (__builtin_expect(is_cancel_req(), 0)) continue;
        const uint8_t *p_cur = delta_buf + tasks[t].start_off;
        const uint8_t *p_end = delta_buf + tasks[t].end_off;
        uint64_t p = tasks[t].base_p;
        uint32_t p_mod30 = (uint32_t)(p % 30ULL);
        uint64_t l_w = 0ULL, l_act = 0ULL, l_slp = 0ULL;
        HitPrefetchRing hring;
        hring.head = 0U; hring.count = 0U;

#if WAVE_HAS_R0_TAYLOR
        if (__builtin_expect(p >= b_r0_quad_min && p < b_r0_max && (p_cur + 12 <= p_end), 1)) {
            sieve_chunk_r0_taylor_mod30(
                &p_cur, p_end, &p,
                win_bits, NULL, cur_b_hi, cur_b_lo, bl, b_r0_lin_min, b_r0_max,
                &hring, &l_w, &l_act, &l_slp
            );
            p_mod30 = (uint32_t)(p % 30ULL);
        }
#endif
#if WAVE_X86_RUNTIME_DISPATCH
        if (__builtin_expect(cpu_has_avx2() && p >= p_avx_min && p < p_avx_max && (p_cur + 12 <= p_end), 1)) {
            sieve_chunk_avx2_mod30(
                &p_cur, p_end, &p, &p_mod30, HG2_MOD30,
                win_bits, NULL, cur_b_lo, b_double, bl, p_avx_max,
                &hring, &l_w, &l_act, &l_slp
            );
        }
#endif
        while (p_cur < p_end) {
            uint8_t b = *p_cur++;
            if (__builtin_expect(b < 255, 1)) {
                p += ((uint64_t)b << 1);
                p_mod30 += HG2_MOD30[b];
                if (p_mod30 >= 30U) p_mod30 -= 30U;
            } else {
                uint64_t hg = (uint64_t)p_cur[0] | ((uint64_t)p_cur[1] << 8);
                p_cur += 2;
                p += (hg << 1);
                p_mod30 = (uint32_t)(p % 30ULL);
            }
            l_w++;
            uint64_t rem  = mod128_u64_hw(cur_b_hi, cur_b_lo, p);
            uint64_t u0   = (rem == 0ULL) ? 0ULL : (p - rem);
            uint64_t c30  = (uint64_t)C30_LUT[p_mod30];
            uint64_t ninv = ((c30 * p - 1ULL) >> 1) * 0xEEEEEEEEEEEEEEEFULL;
            uint64_t d2 = ninv << 1; if (d2 >= p) d2 -= p;
            uint64_t d4 = d2 << 1;   if (d4 >= p) d4 -= p;
            uint64_t d6 = d4 + d2;   if (d6 >= p) d6 -= p;
            uint64_t j0 = u0 + ninv; if (j0 >= p) j0 -= p;
            uint64_t j1 = j0 + d6;   if (j1 >= p) j1 -= p;
            uint64_t j2 = j1 + d4;   if (j2 >= p) j2 -= p;
            uint64_t j3 = j2 + d2;   if (j3 >= p) j3 -= p;
            uint64_t s2 = u0 << 1;   if (s2 >= p) s2 -= p;
            uint64_t sym = (s2 == 0ULL) ? (p - 1ULL) : (s2 - 1ULL);
            uint64_t j4 = (sym >= j3) ? (sym - j3) : (p + sym - j3);
            uint64_t j5 = (sym >= j2) ? (sym - j2) : (p + sym - j2);
            uint64_t j6 = (sym >= j1) ? (sym - j1) : (p + sym - j1);
            uint64_t j7 = (sym >= j0) ? (sym - j0) : (p + sym - j0);
            uint64_t any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |
                                (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;
            if (__builtin_expect(any_hit != 0ULL, 0)) {
                if (j0 < bl) hit_ring_push(&hring, win_bits, j0, 0x01U);
                if (j1 < bl) hit_ring_push(&hring, win_bits, j1, 0x02U);
                if (j2 < bl) hit_ring_push(&hring, win_bits, j2, 0x04U);
                if (j3 < bl) hit_ring_push(&hring, win_bits, j3, 0x08U);
                if (j4 < bl) hit_ring_push(&hring, win_bits, j4, 0x10U);
                if (j5 < bl) hit_ring_push(&hring, win_bits, j5, 0x20U);
                if (j6 < bl) hit_ring_push(&hring, win_bits, j6, 0x40U);
                if (j7 < bl) hit_ring_push(&hring, win_bits, j7, 0x80U);
            }
        }
        hit_ring_flush(&hring, win_bits);
        total_w += l_w;
    }
    return total_w;
}

EXPORT int benchmark_cpu_gpu_balance_c(
    int n_threads,
    double *out_cpu_bwaves_s,
    double *out_gpu_bwaves_s,
    double *out_gpu_sec_per_t,
    double *out_cpu_bench_sec,
    double *out_gpu_bench_sec
) {
    if (n_threads < 1) n_threads = 1;
    if (out_cpu_bwaves_s)  *out_cpu_bwaves_s  = 0.0;
    if (out_gpu_bwaves_s)  *out_gpu_bwaves_s  = 0.0;
    if (out_gpu_sec_per_t) *out_gpu_sec_per_t = 0.0;
    if (out_cpu_bench_sec) *out_cpu_bench_sec = 0.0;
    if (out_gpu_bench_sec) *out_gpu_bench_sec = 0.0;

    detect_cpu_caps_once();
    reset_cancel_c();

    /* 1. Подготовка компактного реального дельта-буфера (~2.1 млн простых около 2*10^12 в ОЗУ, ~20 мс) */
    const uint64_t B_P_LO = 2000000000001ULL;
    const uint64_t B_P_HI = 2000060000001ULL;
    const uint64_t ODD_N  = ((B_P_HI - B_P_LO) >> 1) + 1ULL;

    uint64_t n_rp = 0ULL;
    uint64_t *rp_arr = build_root_primes(B_P_HI, &n_rp);
    uint8_t *seg = (uint8_t *)malloc((size_t)ODD_N);
    const uint64_t BL_BENCH = 16777216ULL; /* 16 МиБ рабочее окно Mod-30 */
    uint8_t *win_bits = (uint8_t *)malloc((size_t)BL_BENCH);
    if (!rp_arr || !seg || !win_bits) {
        free(rp_arr); free(seg); free(win_bits);
        return -1;
    }
    memset(seg, 1, (size_t)ODD_N);
    memset(win_bits, 0xFF, (size_t)BL_BENCH);

    for (uint64_t i = 0ULL; i < n_rp; i++) {
        uint64_t rp = rp_arr[i];
        uint64_t rem = B_P_LO % rp;
        uint64_t st  = (rem == 0ULL) ? B_P_LO : (B_P_LO + rp - rem);
        if ((st & 1ULL) == 0ULL) st += rp;
        for (uint64_t k = (st - B_P_LO) >> 1; k < ODD_N; k += rp) {
            seg[k] = 0;
        }
    }
    free(rp_arr);

    size_t delta_cap = (size_t)(ODD_N / 8ULL) + 65536ULL;
    uint8_t *delta_buf = (uint8_t *)malloc(delta_cap);
    if (!delta_buf) {
        free(seg); free(win_bits);
        return -1;
    }

    uint64_t first_p = 0ULL, prev_p = 0ULL;
    size_t delta_len = 0;
    for (uint64_t k = 0ULL; k < ODD_N; k++) {
        if (seg[k]) {
            uint64_t p = B_P_LO + (k << 1);
            if (first_p == 0ULL) {
                first_p = p;
                prev_p  = p;
            } else {
                if (delta_len + 4 >= delta_cap) break;
                delta_len += encode_half_gap(delta_buf + delta_len, (p - prev_p) >> 1);
                prev_p = p;
            }
        }
    }
    free(seg);

    int num_tasks = n_threads * 8;
    if (num_tasks < 64)  num_tasks = 64;
    if (num_tasks > 512) num_tasks = 512;
    ChunkTask *tasks = (ChunkTask *)calloc((size_t)num_tasks, sizeof(ChunkTask));
    if (!tasks || delta_len < 4096) {
        free(tasks); free(delta_buf); free(win_bits);
        return -2;
    }

    tasks[0].start_off = 0;
    for (int t = 1; t < num_tasks; t++) {
        size_t pos = (delta_len * (size_t)t) / (size_t)num_tasks;
        if (pos < tasks[t - 1].start_off) pos = tasks[t - 1].start_off;
        while (pos < delta_len && (delta_buf[pos - 1] == 255 || (pos >= 2 && delta_buf[pos - 2] == 255))) pos++;
        tasks[t - 1].end_off = pos;
        tasks[t].start_off   = pos;
    }
    tasks[num_tasks - 1].end_off = delta_len;

    uint64_t run_p = first_p;
    for (int t = 0; t < num_tasks; t++) {
        tasks[t].base_p = run_p;
        const uint8_t *c = delta_buf + tasks[t].start_off;
        const uint8_t *e = delta_buf + tasks[t].end_off;
        while (c < e) {
            uint8_t b = *c++;
            uint64_t hg = (b < 255) ? b : ((uint64_t)c[0] | ((uint64_t)c[1] << 8));
            if (b == 255) c += 2;
            run_p += (hg << 1);
        }
    }

    /* Координата cur_b для X = 10^27 */
    u128 x27    = u128_mul_u64(1000000000000000ULL, 1000000000000ULL);
    u128 cur_b  = u128_div_u64(x27, 30ULL);
    uint64_t cb_hi = u128_hi(cur_b);
    uint64_t cb_lo = u128_lo(cur_b);
    double b_dbl   = (double)cb_hi * 18446744073709551616.0 + (double)cb_lo;
    uint64_t p_avx_min = (uint64_t)(b_dbl / 1125899906842624.0) + 1024ULL;
    uint64_t p_avx_max = 31622776601683ULL;

    enter_c_work();

    /* 2. Прогрев и замер CPU (~1.0 с) */
    run_cpu_delta_bench_pass(delta_buf, tasks, num_tasks, win_bits, cb_hi, cb_lo, b_dbl, BL_BENCH, p_avx_min, p_avx_max, n_threads);
    double tp0 = get_wall_sec_bench();
    for (int it = 0; it < 12 && !is_cancel_req(); it++) {
        run_cpu_delta_bench_pass(delta_buf, tasks, num_tasks, win_bits, cb_hi, cb_lo, b_dbl, BL_BENCH, p_avx_min, p_avx_max, n_threads);
    }
    double dt_probe = get_wall_sec_bench() - tp0;
    if (dt_probe < 1e-4) dt_probe = 1e-4;
    int target_passes = (int)((1.0 / dt_probe) * 12.0);
    if (target_passes < 12)   target_passes = 12;
    if (target_passes > 4000) target_passes = 4000;

    uint64_t cpu_waves = 0ULL;
    double tc0 = get_wall_sec_bench();
    for (int it = 0; it < target_passes && !is_cancel_req(); it++) {
        cpu_waves += run_cpu_delta_bench_pass(delta_buf, tasks, num_tasks, win_bits, cb_hi, cb_lo, b_dbl, BL_BENCH, p_avx_min, p_avx_max, n_threads);
    }
    double dt_cpu = get_wall_sec_bench() - tc0;
    if (dt_cpu < 1e-5) dt_cpu = 1e-5;
    double cpu_bwaves_s = ((double)cpu_waves * 1e-9) / dt_cpu;

    free(tasks);
    free(delta_buf);

    /* 3. Прогрев и замер GPU (~1.0-1.4 с), если gpu_tail.dll доступен */
    double gpu_bwaves_s  = 0.0;
    double gpu_sec_per_t = 0.0;
    double dt_gpu_tot    = 0.0;

    if (!is_cancel_req() && is_gpu_tail_env_enabled() && try_load_gpu_tail_dll() == 0 && g_gpu_run_mod30 != NULL) {
        const uint64_t GPU_P0 = 10000000000000ULL;
        uint64_t gw = 0ULL, gsh = 0ULL, gac = 0ULL, gsl = 0ULL;
        volatile uint64_t glw = 0ULL;
        volatile uint32_t glp = 0U;
        double k1 = 0.0, k2 = 0.0, k3 = 0.0;

        /* Прогрев контекста OpenCL и кэша корневых простых (200M чисел) */
        int64_t wrc = g_gpu_run_mod30(
            win_bits, cb_hi, cb_lo, BL_BENCH, GPU_P0, GPU_P0 + 200000000ULL,
            &gw, &gsh, &gac, &gsl, &glw, &glp, &k1, &k2, &k3
        );
        if (wrc == 0 && !is_cancel_req()) {
            /* Быстрая оценка скорости GPU (2 млрд чисел) */
            const uint64_t PROBE_SPAN = 2000000000ULL;
            double gp0 = get_wall_sec_bench();
            int64_t prc = g_gpu_run_mod30(
                win_bits, cb_hi, cb_lo, BL_BENCH, GPU_P0, GPU_P0 + PROBE_SPAN,
                &gw, &gsh, &gac, &gsl, &glw, &glp, &k1, &k2, &k3
            );
            double dt_gp = get_wall_sec_bench() - gp0;
            if (prc == 0 && !is_cancel_req()) {
                if (dt_gp < 0.005) dt_gp = 0.005;
                /* Подбираем диапазон на ~1.2 с работы GPU (от 4 млрд до 200 млрд) */
                double raw_span = ((double)PROBE_SPAN / dt_gp) * 1.2;
                uint64_t meas_span = (uint64_t)raw_span;
                if (meas_span < 4000000000ULL)   meas_span = 4000000000ULL;
                if (meas_span > 200000000000ULL) meas_span = 200000000000ULL;

                double gm0 = get_wall_sec_bench();
                int64_t mrc = g_gpu_run_mod30(
                    win_bits, cb_hi, cb_lo, BL_BENCH, GPU_P0, GPU_P0 + meas_span,
                    &gw, &gsh, &gac, &gsl, &glw, &glp, &k1, &k2, &k3
                );
                double dt_gm = get_wall_sec_bench() - gm0;
                if (mrc == 0 && dt_gm > 1e-4 && gw > 0ULL) {
                    dt_gpu_tot    = dt_gm;
                    gpu_bwaves_s  = ((double)gw * 1e-9) / dt_gm;
                    gpu_sec_per_t = dt_gm / ((double)meas_span * 1e-12);
                }
            }
        }
    }

    leave_c_work();
    free(win_bits);

    if (is_cancel_req()) return WAVE_ERR_CANCELLED;

    set_hw_profile_c(cpu_bwaves_s, gpu_bwaves_s, gpu_sec_per_t);
    if (out_cpu_bwaves_s)  *out_cpu_bwaves_s  = cpu_bwaves_s;
    if (out_gpu_bwaves_s)  *out_gpu_bwaves_s  = gpu_bwaves_s;
    if (out_gpu_sec_per_t) *out_gpu_sec_per_t = gpu_sec_per_t;
    if (out_cpu_bench_sec) *out_cpu_bench_sec = dt_cpu;
    if (out_gpu_bench_sec) *out_gpu_bench_sec = dt_gpu_tot;
    return 0;
}

EXPORT uint64_t preview_split_p_c(
    double b_double,
    uint64_t win_b30,
    uint64_t p_cpu_start,
    uint64_t disk_covered_p,
    uint64_t max_base_odd,
    int is_super
) {
    return choose_cpu_gpu_split_p(b_double, win_b30, p_cpu_start, disk_covered_p, max_base_odd, is_super);
}
