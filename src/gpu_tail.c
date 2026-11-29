/* ============================================================================
 * gpu_tail.c — Отдельный модуль OpenCL-ускорения хвоста L4 (gpu_tail.dll)
 * ============================================================================
 * Сборка в PowerShell (MinGW-w64, БЕЗ установки OpenCL SDK / CUDA / MSVC):
 *   & "C:\mingw64\bin\gcc.exe" -O3 -shared -static -march=znver2 gpu_tail.c -o gpu_tail.dll
 *
 * Особенности реализации:
 *   - Динамически загружает системную OpenCL.dll из драйвера видеокарты.
 *   - L2-резидентный тайл d_sieve = 960 КиБ (30 x 32 КиБ) + сжатые корни SoA (~460 КиБ).
 *   - Без FP64 и без делений в горячих циклах (mul_hi, 2-шаговый native_recip, Тейлор).
 *   - Перекрытие CPU/GPU: пока GPU считает пакет N+1, хост-поток применяет попадания
 *     пакета N к win_bits через HitPrefetchRing + __atomic_fetch_and (потокобезопасно
 *     для одновременной работы параллельно с Уровнем 3 на CPU!).
 *   - Постоянный контекст GPU: OpenCL-ядра и пул корней кешируются между блоками.
 * ============================================================================ */

#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#define CL_API_CALL __stdcall
#define EXPORT __declspec(dllexport)
#else
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#define CL_API_CALL
#define EXPORT
#endif

/* ============================================================================
 * МИНИМАЛЬНЫЕ ОБЪЯВЛЕНИЯ OPENCL 1.2 (ДИНАМИЧЕСКАЯ ЗАГРУЗКА OpenCL.dll)
 * ============================================================================ */
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_ulong cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint  cl_platform_info;
typedef cl_uint  cl_device_info;
typedef cl_uint  cl_program_build_info;
typedef cl_uint  cl_profiling_info;
typedef cl_uint  cl_bool;

typedef void *cl_platform_id;
typedef void *cl_device_id;
typedef void *cl_context;
typedef void *cl_command_queue;
typedef void *cl_mem;
typedef void *cl_program;
typedef void *cl_kernel;
typedef void *cl_event;
typedef intptr_t cl_context_properties;

#define CL_SUCCESS                      0
#define CL_FALSE                        0
#define CL_TRUE                         1
#define CL_DEVICE_TYPE_GPU              (1ULL << 2)
#define CL_MEM_READ_WRITE               (1ULL << 0)
#define CL_MEM_WRITE_ONLY               (1ULL << 1)
#define CL_MEM_READ_ONLY                (1ULL << 2)
#define CL_MEM_COPY_HOST_PTR            (1ULL << 5)
#define CL_PLATFORM_NAME                0x0902
#define CL_DEVICE_MAX_COMPUTE_UNITS     0x1002
#define CL_DEVICE_MAX_CLOCK_FREQUENCY   0x100C
#define CL_DEVICE_GLOBAL_MEM_SIZE       0x101F
#define CL_DEVICE_LOCAL_MEM_SIZE        0x1023
#define CL_DEVICE_NAME                  0x102B
#define CL_DRIVER_VERSION               0x102D
#define CL_PROGRAM_BUILD_LOG            0x1183
#define CL_QUEUE_PROFILING_ENABLE       (1ULL << 1)
#define CL_PROFILING_COMMAND_START      0x1282
#define CL_PROFILING_COMMAND_END        0x1283

typedef cl_int           (CL_API_CALL *PFN_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int           (CL_API_CALL *PFN_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void *, size_t *);
typedef cl_int           (CL_API_CALL *PFN_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int           (CL_API_CALL *PFN_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *);
typedef cl_context       (CL_API_CALL *PFN_clCreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *, void *, void *, cl_int *);
typedef cl_command_queue (CL_API_CALL *PFN_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
typedef cl_program       (CL_API_CALL *PFN_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int           (CL_API_CALL *PFN_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void *, void *);
typedef cl_int           (CL_API_CALL *PFN_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
typedef cl_kernel        (CL_API_CALL *PFN_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_mem           (CL_API_CALL *PFN_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
typedef cl_int           (CL_API_CALL *PFN_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int           (CL_API_CALL *PFN_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int           (CL_API_CALL *PFN_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int           (CL_API_CALL *PFN_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int           (CL_API_CALL *PFN_clFlush)(cl_command_queue);
typedef cl_int           (CL_API_CALL *PFN_clFinish)(cl_command_queue);
typedef cl_int           (CL_API_CALL *PFN_clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void *, size_t *);
typedef cl_int           (CL_API_CALL *PFN_clReleaseEvent)(cl_event);
typedef cl_int           (CL_API_CALL *PFN_clReleaseMemObject)(cl_mem);
typedef cl_int           (CL_API_CALL *PFN_clReleaseKernel)(cl_kernel);
typedef cl_int           (CL_API_CALL *PFN_clReleaseProgram)(cl_program);
typedef cl_int           (CL_API_CALL *PFN_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int           (CL_API_CALL *PFN_clReleaseContext)(cl_context);

typedef struct {
#ifdef _WIN32
    HMODULE lib;
#else
    void *lib;
#endif
    PFN_clGetPlatformIDs          clGetPlatformIDs;
    PFN_clGetPlatformInfo         clGetPlatformInfo;
    PFN_clGetDeviceIDs            clGetDeviceIDs;
    PFN_clGetDeviceInfo           clGetDeviceInfo;
    PFN_clCreateContext           clCreateContext;
    PFN_clCreateCommandQueue      clCreateCommandQueue;
    PFN_clCreateProgramWithSource clCreateProgramWithSource;
    PFN_clBuildProgram            clBuildProgram;
    PFN_clGetProgramBuildInfo     clGetProgramBuildInfo;
    PFN_clCreateKernel            clCreateKernel;
    PFN_clCreateBuffer            clCreateBuffer;
    PFN_clSetKernelArg            clSetKernelArg;
    PFN_clEnqueueWriteBuffer      clEnqueueWriteBuffer;
    PFN_clEnqueueReadBuffer       clEnqueueReadBuffer;
    PFN_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel;
    PFN_clFlush                   clFlush;
    PFN_clFinish                  clFinish;
    PFN_clGetEventProfilingInfo   clGetEventProfilingInfo;
    PFN_clReleaseEvent            clReleaseEvent;
    PFN_clReleaseMemObject        clReleaseMemObject;
    PFN_clReleaseKernel           clReleaseKernel;
    PFN_clReleaseProgram          clReleaseProgram;
    PFN_clReleaseCommandQueue     clReleaseCommandQueue;
    PFN_clReleaseContext          clReleaseContext;
} OpenCLAPI;

static int load_opencl_api(OpenCLAPI *api) {
    memset(api, 0, sizeof(*api));
#ifdef _WIN32
    api->lib = LoadLibraryA("OpenCL.dll");
    if (!api->lib) return -1;
    #define LOAD_SYM(name) do { api->name = (PFN_##name)(void *)GetProcAddress(api->lib, #name); if (!api->name) return -2; } while (0)
#else
    api->lib = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!api->lib) api->lib = dlopen("libOpenCL.so", RTLD_LAZY);
    if (!api->lib) return -1;
    #define LOAD_SYM(name) do { api->name = (PFN_##name)dlsym(api->lib, #name); if (!api->name) return -2; } while (0)
#endif
    LOAD_SYM(clGetPlatformIDs);
    LOAD_SYM(clGetPlatformInfo);
    LOAD_SYM(clGetDeviceIDs);
    LOAD_SYM(clGetDeviceInfo);
    LOAD_SYM(clCreateContext);
    LOAD_SYM(clCreateCommandQueue);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clCreateBuffer);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueWriteBuffer);
    LOAD_SYM(clEnqueueReadBuffer);
    LOAD_SYM(clEnqueueNDRangeKernel);
    LOAD_SYM(clFlush);
    LOAD_SYM(clFinish);
    LOAD_SYM(clGetEventProfilingInfo);
    LOAD_SYM(clReleaseEvent);
    LOAD_SYM(clReleaseMemObject);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clReleaseCommandQueue);
    LOAD_SYM(clReleaseContext);
    #undef LOAD_SYM
    return 0;
}

static void unload_opencl_api(OpenCLAPI *api) {
    if (!api || !api->lib) return;
#ifdef _WIN32
    FreeLibrary(api->lib);
#else
    dlclose(api->lib);
#endif
    api->lib = NULL;
}

/* ============================================================================
 * 128-БИТНАЯ АРИФМЕТИКА + АТОМАРНАЯ ЗАПИСЬ С HIT PREFETCH RING
 * ============================================================================ */
typedef unsigned __int128 u128;

static const uint64_t R30[8] = { 1ULL, 7ULL, 11ULL, 13ULL, 17ULL, 19ULL, 23ULL, 29ULL };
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

#define GPU_HIT_RING_SIZE 64U
#define GPU_HIT_RING_MASK (GPU_HIT_RING_SIZE - 1U)

typedef struct {
    uint64_t idx[GPU_HIT_RING_SIZE];
    uint8_t  mask[GPU_HIT_RING_SIZE];
    uint32_t head;
    uint32_t count;
} GpuHitRing;

static inline void gpu_hit_ring_push(GpuHitRing *r, uint8_t *win_bits, uint64_t byte_idx, uint8_t bit_mask) {
    __builtin_prefetch(&win_bits[byte_idx], 1, 0);
    if (__builtin_expect(r->count == GPU_HIT_RING_SIZE, 1)) {
        uint32_t pos = r->head;
        clear_byte_mask_atomic(win_bits, r->idx[pos], r->mask[pos]);
        r->idx[pos]  = byte_idx;
        r->mask[pos] = bit_mask;
        r->head      = (pos + 1U) & GPU_HIT_RING_MASK;
    } else {
        uint32_t pos = (r->head + r->count) & GPU_HIT_RING_MASK;
        r->idx[pos]  = byte_idx;
        r->mask[pos] = bit_mask;
        r->count++;
    }
}

static inline void gpu_hit_ring_flush(GpuHitRing *r, uint8_t *win_bits) {
    while (r->count > 0U) {
        uint32_t pos = r->head;
        clear_byte_mask_atomic(win_bits, r->idx[pos], r->mask[pos]);
        r->head = (pos + 1U) & GPU_HIT_RING_MASK;
        r->count--;
    }
}

static inline void apply_gpu_hits_atomic(uint8_t *win_bits, const uint64_t *hits, uint32_t hit_cnt) {
    if (!win_bits || hit_cnt == 0U) return;
    GpuHitRing ring;
    ring.head  = 0U;
    ring.count = 0U;
    for (uint32_t h = 0U; h < hit_cnt; h++) {
        uint64_t packed = hits[h];
        gpu_hit_ring_push(&ring, win_bits, packed >> 3, (uint8_t)(1U << (packed & 7ULL)));
    }
    gpu_hit_ring_flush(&ring, win_bits);
}

static uint64_t compute_p_safe_mod30(u128 cur_b) {
    u128 x_min = cur_b * (u128)30ULL + (u128)1ULL;
    double approx = sqrt((double)(uint64_t)(x_min >> 64) * 18446744073709551616.0 + (double)(uint64_t)x_min);
    uint64_t root = (uint64_t)approx;
    return (root > 32ULL) ? (root - 32ULL) : 0ULL;
}

static uint64_t *build_root_primes(uint64_t max_p, uint64_t *out_n_rp) {
    uint64_t root_p = (uint64_t)sqrt((double)max_p);
    while ((root_p + 1ULL) * (root_p + 1ULL) <= max_p) root_p++;
    while (root_p * root_p > max_p) root_p--;

    uint8_t *s = (uint8_t *)malloc((size_t)(root_p + 1ULL));
    if (!s) return NULL;
    memset(s, 1, (size_t)(root_p + 1ULL));
    s[0] = 0;
    if (root_p >= 1) s[1] = 0;
    uint64_t r_root = (uint64_t)sqrt((double)root_p);
    for (uint64_t i = 2; i <= r_root; i++) {
        if (s[i]) {
            for (uint64_t j = i * i; j <= root_p; j += i) s[j] = 0;
        }
    }
    uint64_t n_rp = 0;
    for (uint64_t i = 3; i <= root_p; i += 2) {
        if (s[i]) n_rp++;
    }
    uint64_t *rp = (uint64_t *)malloc((size_t)(n_rp > 0 ? n_rp : 1) * sizeof(uint64_t));
    if (!rp) { free(s); return NULL; }
    uint64_t idx = 0;
    for (uint64_t i = 3; i <= root_p; i += 2) {
        if (s[i]) rp[idx++] = i;
    }
    free(s);
    *out_n_rp = n_rp;
    return rp;
}

static int is_prime_u64_simple(uint64_t n, const uint64_t *rp, uint64_t n_rp) {
    if (n < 2ULL) return 0;
    if ((n & 1ULL) == 0ULL) return n == 2ULL;
    for (uint64_t i = 0; i < n_rp; i++) {
        uint64_t q = rp[i];
        if (q * q > n) break;
        if (n % q == 0ULL) return n == q;
    }
    return 1;
}

/* ============================================================================
 * ПАРАМЕТРЫ GPU-ПАКЕТА (L2-РЕЗИДЕНТНЫЙ ТАЙЛ 960 КиБ + СЖАТЫЕ КОРНИ SoA)
 * ============================================================================ */
#define GPU_SEG_SHIFT       15U
#define GPU_SEG_BYTES       (1U << GPU_SEG_SHIFT)           /* 32 768 байт = 983 040 чисел */
#define GPU_L2_TILE_SEGS    30U                             /* 30 x 32 КиБ = 960 КиБ (3 WG x 10 SM) */
#define GPU_L2_TILE_BYTES   (GPU_L2_TILE_SEGS * GPU_SEG_BYTES)
#define GPU_TILES_PER_BATCH 16U                             /* До 16 тайлов = 15 МиБ на 1 sync */
#define GPU_BATCH_SEGS      (GPU_TILES_PER_BATCH * GPU_L2_TILE_SEGS) /* 480 сегментов */

#define GPU_TINY_Q_MAX      256U                            /* 23..256: по лучам в __local */
#define GPU_SMALL_Q_MAX     131072U                         /* 257..131 072: 1 mul_hi/простое в __local */
#define GPU_LG_GROUP_SIZE   16U                             /* 16 корней на поток (base_q + 15 uchar) */
#define GPU_TPL_LEN         323323U                         /* Шаблон {7, 11, 13, 17, 19} */
#define GPU_MAX_HITS        8388608U                        /* 64 МиБ буфер активных попаданий (для 1e23..1e24 и хвоста L4) */

typedef struct {
    uint64_t p_mid;
    uint64_t q_mid;
    uint64_t f_mid; /* floor((r_mid << 24) / p_mid) */
    uint64_t S1;    /* round(((q_mid << 24) + f_mid) / p_mid) */
    uint64_t S2;    /* round((cur_b << 88) / p_mid^3) -> mul_hi(d^2, S2) = (d^2 * B / p^3) * 2^24 */
    uint64_t pad;
} SegTaylor;

/* ============================================================================
 * OPENCL C ЯДРА (K1 local + K2 L2-960K SoA + K3 Taylor)
 * ============================================================================ */
static const char *GPU_OPENCL_SOURCE =
"typedef struct {\n"
"    ulong p_mid;\n"
"    ulong q_mid;\n"
"    ulong f_mid;\n"
"    ulong S1;\n"
"    ulong S2;\n"
"    ulong pad;\n"
"} SegTaylor;\n"
"\n"
"__constant uchar C30_CL[30] = {\n"
"    0,  1, 0, 0, 0, 0, 0, 13, 0, 0,\n"
"    0, 11, 0, 7, 0, 0, 0, 23, 0, 19,\n"
"    0,  0, 0, 17, 0, 0, 0, 0, 0, 29\n"
"};\n"
"\n"
"__constant uchar BIT32_OFF30[32] = {\n"
"      1,   7,  11,  13,  17,  19,  23,  29,\n"
"     31,  37,  41,  43,  47,  49,  53,  59,\n"
"     61,  67,  71,  73,  77,  79,  83,  89,\n"
"     91,  97, 101, 103, 107, 109, 113, 119\n"
"};\n"
"\n"
"__constant uchar BIT32_MOD30[32] = {\n"
"     1,  7, 11, 13, 17, 19, 23, 29,\n"
"     1,  7, 11, 13, 17, 19, 23, 29,\n"
"     1,  7, 11, 13, 17, 19, 23, 29,\n"
"     1,  7, 11, 13, 17, 19, 23, 29\n"
"};\n"
"\n"
"inline uint ctz32(uint x) {\n"
"    return 31U - clz(x & (uint)(-(int)x));\n"
"}\n"
"\n"
"inline uint mod30_u32(uint q) {\n"
"    uint quot = mul_hi(q, 0x88888889U) >> 4;\n"
"    return q - quot * 30U;\n"
"}\n"
"\n"
"__kernel void sieve_small_local_k(\n"
"    __global uint        *d_sieve,\n"
"    __global const uchar *d_tpl,\n"
"    __global const uint  *d_tiny_q,\n"
"    __global const ulong *d_tiny_inv_q,\n"
"    __global const uint  *d_tiny_off,\n"
"    uint                  n_tiny_rays,\n"
"    __global const uint  *d_sm_q,\n"
"    __global const ulong *d_sm_inv_q,\n"
"    __global const uint  *d_sm_ninv,\n"
"    uint                  n_sm_loop,\n"
"    uint                  n_sm_total,\n"
"    ulong                 tile_b,\n"
"    uint                  num_segs\n"
") {\n"
"    uint wg  = (uint)get_group_id(0);\n"
"    uint lid = (uint)get_local_id(0);\n"
"    if (wg >= num_segs) return;\n"
"\n"
"    __local uint seg[8192];\n"
"    ulong seg_b = tile_b + ((ulong)wg << 15);\n"
"    uint tpl_off = (uint)(seg_b % 323323UL);\n"
"    __global const uchar *tbase = d_tpl + tpl_off;\n"
"\n"
"    for (uint w = lid; w < 8192U; w += 256U) {\n"
"        uint bo = w << 2;\n"
"        seg[w] = (uint)tbase[bo] | ((uint)tbase[bo + 1U] << 8) |\n"
"                 ((uint)tbase[bo + 2U] << 16) | ((uint)tbase[bo + 3U] << 24);\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    for (uint idx = lid; idx < n_tiny_rays; idx += 256U) {\n"
"        uint  i     = idx >> 3;\n"
"        uint  r     = idx & 7U;\n"
"        uint  q     = d_tiny_q[i];\n"
"        ulong inv_q = d_tiny_inv_q[i];\n"
"        uint  off_r = d_tiny_off[idx];\n"
"\n"
"        ulong est = mul_hi(seg_b, inv_q);\n"
"        ulong rem = seg_b - est * (ulong)q;\n"
"        if (rem >= (ulong)q) rem -= (ulong)q;\n"
"        uint u0 = (rem == 0UL) ? 0U : (q - (uint)rem);\n"
"        uint j  = u0 + off_r;\n"
"        if (j >= q) j -= q;\n"
"\n"
"        for (; j < 32768U; j += q) {\n"
"            atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | r)));\n"
"        }\n"
"    }\n"
"\n"
"    for (uint i = lid; i < n_sm_loop; i += 256U) {\n"
"        uint  q     = d_sm_q[i];\n"
"        ulong inv_q = d_sm_inv_q[i];\n"
"        uint  ninv  = d_sm_ninv[i];\n"
"\n"
"        ulong est = mul_hi(seg_b, inv_q);\n"
"        ulong rem = seg_b - est * (ulong)q;\n"
"        if (rem >= (ulong)q) rem -= (ulong)q;\n"
"        uint u0 = (rem == 0UL) ? 0U : (q - (uint)rem);\n"
"\n"
"        uint d2 = ninv << 1; if (d2 >= q) d2 -= q;\n"
"        uint d4 = d2 << 1;   if (d4 >= q) d4 -= q;\n"
"        uint d6 = d4 + d2;   if (d6 >= q) d6 -= q;\n"
"\n"
"        uint j0 = u0 + ninv; if (j0 >= q) j0 -= q;\n"
"        uint j1 = j0 + d6;   if (j1 >= q) j1 -= q;\n"
"        uint j2 = j1 + d4;   if (j2 >= q) j2 -= q;\n"
"        uint j3 = j2 + d2;   if (j3 >= q) j3 -= q;\n"
"\n"
"        uint s2  = u0 << 1; if (s2 >= q) s2 -= q;\n"
"        uint sym = (s2 == 0U) ? (q - 1U) : (s2 - 1U);\n"
"        uint j4 = (sym >= j3) ? (sym - j3) : (q + sym - j3);\n"
"        uint j5 = (sym >= j2) ? (sym - j2) : (q + sym - j2);\n"
"        uint j6 = (sym >= j1) ? (sym - j1) : (q + sym - j1);\n"
"        uint j7 = (sym >= j0) ? (sym - j0) : (q + sym - j0);\n"
"\n"
"        for (uint j = j0; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 0U)));\n"
"        for (uint j = j1; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 1U)));\n"
"        for (uint j = j2; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 2U)));\n"
"        for (uint j = j3; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 3U)));\n"
"        for (uint j = j4; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 4U)));\n"
"        for (uint j = j5; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 5U)));\n"
"        for (uint j = j6; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 6U)));\n"
"        for (uint j = j7; j < 32768U; j += q) atomic_and(&seg[j >> 2], ~(1U << (((j & 3U) << 3) | 7U)));\n"
"    }\n"
"\n"
"    for (uint i = n_sm_loop + lid; i < n_sm_total; i += 256U) {\n"
"        uint  q     = d_sm_q[i];\n"
"        ulong inv_q = d_sm_inv_q[i];\n"
"        uint  ninv  = d_sm_ninv[i];\n"
"\n"
"        ulong est = mul_hi(seg_b, inv_q);\n"
"        ulong rem = seg_b - est * (ulong)q;\n"
"        if (rem >= (ulong)q) rem -= (ulong)q;\n"
"        uint u0 = (rem == 0UL) ? 0U : (q - (uint)rem);\n"
"\n"
"        uint d2 = ninv << 1; if (d2 >= q) d2 -= q;\n"
"        uint d4 = d2 << 1;   if (d4 >= q) d4 -= q;\n"
"        uint d6 = d4 + d2;   if (d6 >= q) d6 -= q;\n"
"\n"
"        uint j0 = u0 + ninv; if (j0 >= q) j0 -= q;\n"
"        uint j1 = j0 + d6;   if (j1 >= q) j1 -= q;\n"
"        uint j2 = j1 + d4;   if (j2 >= q) j2 -= q;\n"
"        uint j3 = j2 + d2;   if (j3 >= q) j3 -= q;\n"
"\n"
"        uint s2  = u0 << 1; if (s2 >= q) s2 -= q;\n"
"        uint sym = (s2 == 0U) ? (q - 1U) : (s2 - 1U);\n"
"        uint j4 = (sym >= j3) ? (sym - j3) : (q + sym - j3);\n"
"        uint j5 = (sym >= j2) ? (sym - j2) : (q + sym - j2);\n"
"        uint j6 = (sym >= j1) ? (sym - j1) : (q + sym - j1);\n"
"        uint j7 = (sym >= j0) ? (sym - j0) : (q + sym - j0);\n"
"\n"
"        if (j0 < 32768U) atomic_and(&seg[j0 >> 2], ~(1U << (((j0 & 3U) << 3) | 0U)));\n"
"        if (j1 < 32768U) atomic_and(&seg[j1 >> 2], ~(1U << (((j1 & 3U) << 3) | 1U)));\n"
"        if (j2 < 32768U) atomic_and(&seg[j2 >> 2], ~(1U << (((j2 & 3U) << 3) | 2U)));\n"
"        if (j3 < 32768U) atomic_and(&seg[j3 >> 2], ~(1U << (((j3 & 3U) << 3) | 3U)));\n"
"        if (j4 < 32768U) atomic_and(&seg[j4 >> 2], ~(1U << (((j4 & 3U) << 3) | 4U)));\n"
"        if (j5 < 32768U) atomic_and(&seg[j5 >> 2], ~(1U << (((j5 & 3U) << 3) | 5U)));\n"
"        if (j6 < 32768U) atomic_and(&seg[j6 >> 2], ~(1U << (((j6 & 3U) << 3) | 6U)));\n"
"        if (j7 < 32768U) atomic_and(&seg[j7 >> 2], ~(1U << (((j7 & 3U) << 3) | 7U)));\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    __global uint *dst = d_sieve + ((ulong)wg << 13);\n"
"    for (uint w = lid; w < 8192U; w += 256U) {\n"
"        dst[w] = seg[w];\n"
"    }\n"
"}\n"
"\n"
"__kernel void sieve_large_l2_k(\n"
"    __global uint        *d_sieve,\n"
"    __global const uint  *d_lg_base,\n"
"    __global const uchar *d_lg_gaps,\n"
"    uint                  n_groups,\n"
"    ulong                 tile_b,\n"
"    uint                  tile_bytes\n"
") {\n"
"    uint gid = (uint)get_global_id(0);\n"
"    if (gid >= n_groups) return;\n"
"\n"
"    uint  q = d_lg_base[gid];\n"
"    float tile_bf = (float)tile_b;\n"
"\n"
"    for (uint step = 0U; step < 16U; step++) {\n"
"        if (step > 0U) {\n"
"            uint hg = (uint)d_lg_gaps[(step - 1U) * n_groups + gid];\n"
"            if (hg == 0U) break;\n"
"            q += (hg << 1);\n"
"        }\n"
"\n"
"        float inv_qf = native_recip((float)q);\n"
"        ulong q1     = (ulong)(tile_bf * inv_qf);\n"
"        long  r      = (long)(tile_b - q1 * (ulong)q);\n"
"        long  dq     = (long)((float)r * inv_qf);\n"
"        r           -= dq * (long)q;\n"
"        if (r < 0L) r += (long)q;\n"
"        else if (r >= (long)q) r -= (long)q;\n"
"        if (r < 0L) r += (long)q;\n"
"        else if (r >= (long)q) r -= (long)q;\n"
"        uint u0 = (r == 0L) ? 0U : (q - (uint)r);\n"
"\n"
"        uint  c30  = (uint)C30_CL[mod30_u32(q)];\n"
"        uint  ninv = (uint)((((ulong)c30 * (ulong)q - 1UL) >> 1) * 0xEEEEEEEEEEEEEEEFUL);\n"
"\n"
"        uint d2 = ninv << 1; if (d2 >= q) d2 -= q;\n"
"        uint d4 = d2 << 1;   if (d4 >= q) d4 -= q;\n"
"        uint d6 = d4 + d2;   if (d6 >= q) d6 -= q;\n"
"\n"
"        uint j0 = u0 + ninv; if (j0 >= q) j0 -= q;\n"
"        uint j1 = j0 + d6;   if (j1 >= q) j1 -= q;\n"
"        uint j2 = j1 + d4;   if (j2 >= q) j2 -= q;\n"
"        uint j3 = j2 + d2;   if (j3 >= q) j3 -= q;\n"
"\n"
"        uint s2  = u0 << 1; if (s2 >= q) s2 -= q;\n"
"        uint sym = (s2 == 0U) ? (q - 1U) : (s2 - 1U);\n"
"        uint j4 = (sym >= j3) ? (sym - j3) : (q + sym - j3);\n"
"        uint j5 = (sym >= j2) ? (sym - j2) : (q + sym - j2);\n"
"        uint j6 = (sym >= j1) ? (sym - j1) : (q + sym - j1);\n"
"        uint j7 = (sym >= j0) ? (sym - j0) : (q + sym - j0);\n"
"\n"
"        if (q >= tile_bytes) {\n"
"            if (j0 < tile_bytes) atomic_and(&d_sieve[j0 >> 2], ~(1U << (((j0 & 3U) << 3) | 0U)));\n"
"            if (j1 < tile_bytes) atomic_and(&d_sieve[j1 >> 2], ~(1U << (((j1 & 3U) << 3) | 1U)));\n"
"            if (j2 < tile_bytes) atomic_and(&d_sieve[j2 >> 2], ~(1U << (((j2 & 3U) << 3) | 2U)));\n"
"            if (j3 < tile_bytes) atomic_and(&d_sieve[j3 >> 2], ~(1U << (((j3 & 3U) << 3) | 3U)));\n"
"            if (j4 < tile_bytes) atomic_and(&d_sieve[j4 >> 2], ~(1U << (((j4 & 3U) << 3) | 4U)));\n"
"            if (j5 < tile_bytes) atomic_and(&d_sieve[j5 >> 2], ~(1U << (((j5 & 3U) << 3) | 5U)));\n"
"            if (j6 < tile_bytes) atomic_and(&d_sieve[j6 >> 2], ~(1U << (((j6 & 3U) << 3) | 6U)));\n"
"            if (j7 < tile_bytes) atomic_and(&d_sieve[j7 >> 2], ~(1U << (((j7 & 3U) << 3) | 7U)));\n"
"        } else {\n"
"            for (uint j = j0; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 0U)));\n"
"            for (uint j = j1; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 1U)));\n"
"            for (uint j = j2; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 2U)));\n"
"            for (uint j = j3; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 3U)));\n"
"            for (uint j = j4; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 4U)));\n"
"            for (uint j = j5; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 5U)));\n"
"            for (uint j = j6; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 6U)));\n"
"            for (uint j = j7; j < tile_bytes; j += q) atomic_and(&d_sieve[j >> 2], ~(1U << (((j & 3U) << 3) | 7U)));\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void eval_rays_taylor_k(\n"
"    __global const uint      *d_sieve,\n"
"    __global const SegTaylor *d_taylor,\n"
"    __global ulong           *d_hits,\n"
"    __global uint            *d_hit_count,\n"
"    __global ulong           *d_wg_stats,\n"
"    ulong                     tile_b,\n"
"    uint                      tile_bytes,\n"
"    uint                      num_segs,\n"
"    uint                      seg_offset,\n"
"    ulong                     p_lo,\n"
"    ulong                     p_hi,\n"
"    ulong                     cur_b_lo,\n"
"    ulong                     bl,\n"
"    uint                      max_hits\n"
") {\n"
"    uint wg  = (uint)get_group_id(0);\n"
"    uint lid = (uint)get_local_id(0);\n"
"    if (wg >= num_segs) return;\n"
"\n"
"    uint g_seg   = seg_offset + wg;\n"
"    SegTaylor st = d_taylor[g_seg];\n"
"    ulong p_mid  = st.p_mid;\n"
"    ulong q_mid  = st.q_mid;\n"
"    long  f_mid  = (long)st.f_mid;\n"
"    long  S1     = (long)st.S1;\n"
"    ulong S2     = st.S2;\n"
"\n"
"    ulong seg_b = tile_b + ((ulong)wg << 15);\n"
"    __global const uint *src = d_sieve + ((ulong)wg << 13);\n"
"    uint seg_byte_base = wg << 15;\n"
"\n"
"    ulong l_waves = 0UL;\n"
"    ulong l_act   = 0UL;\n"
"    ulong l_sleep = 0UL;\n"
"\n"
"    for (uint w = lid; w < 8192U; w += 256U) {\n"
"        uint bo_tile = seg_byte_base + (w << 2);\n"
"        if (bo_tile >= tile_bytes) break;\n"
"        uint word = src[w];\n"
"        if (word == 0U) continue;\n"
"\n"
"        ulong word_base_x = (seg_b + ((ulong)w << 2)) * 30UL;\n"
"        while (word != 0U) {\n"
"            uint b = ctz32(word);\n"
"            word &= word - 1U;\n"
"            if (bo_tile + (b >> 3) >= tile_bytes) break;\n"
"\n"
"            ulong pk = word_base_x + (ulong)BIT32_OFF30[b];\n"
"            if (pk < p_lo || pk > p_hi) continue;\n"
"\n"
"            l_waves++;\n"
"\n"
"            long  d       = (long)(pk - p_mid);\n"
"            ulong sq_d    = (ulong)(d * d);\n"
"            ulong quad_sh = mul_hi(sq_d, S2);\n"
"            long  num     = f_mid - d * S1 + (long)quad_sh;\n"
"            long  shifted = (long)(((ulong)(num + (1L << 61)) >> 24) - (1UL << 37));\n"
"            ulong qk      = (ulong)((long)q_mid + shifted);\n"
"            long  rk      = (long)(cur_b_lo - qk * pk);\n"
"            if (rk < 0L) rk += (long)pk;\n"
"            else if ((ulong)rk >= pk) rk -= (long)pk;\n"
"            ulong rem = (ulong)rk;\n"
"\n"
"            ulong u0  = (rem == 0UL) ? 0UL : (pk - rem);\n"
"            ulong c30 = (ulong)C30_CL[BIT32_MOD30[b]];\n"
"            ulong neg_inv30 = ((c30 * pk - 1UL) >> 1) * 0xEEEEEEEEEEEEEEEFUL;\n"
"\n"
"            ulong d2 = neg_inv30 << 1; if (d2 >= pk) d2 -= pk;\n"
"            ulong d4 = d2 << 1;        if (d4 >= pk) d4 -= pk;\n"
"            ulong d6 = d4 + d2;        if (d6 >= pk) d6 -= pk;\n"
"\n"
"            ulong j0 = u0 + neg_inv30; if (j0 >= pk) j0 -= pk;\n"
"            ulong j1 = j0 + d6;        if (j1 >= pk) j1 -= pk;\n"
"            ulong j2 = j1 + d4;        if (j2 >= pk) j2 -= pk;\n"
"            ulong j3 = j2 + d2;        if (j3 >= pk) j3 -= pk;\n"
"\n"
"            ulong s2  = u0 << 1; if (s2 >= pk) s2 -= pk;\n"
"            ulong sym = (s2 == 0UL) ? (pk - 1UL) : (s2 - 1UL);\n"
"            ulong j4 = (sym >= j3) ? (sym - j3) : (pk + sym - j3);\n"
"            ulong j5 = (sym >= j2) ? (sym - j2) : (pk + sym - j2);\n"
"            ulong j6 = (sym >= j1) ? (sym - j1) : (pk + sym - j1);\n"
"            ulong j7 = (sym >= j0) ? (sym - j0) : (pk + sym - j0);\n"
"\n"
"            ulong any_hit = ((j0 - bl) | (j1 - bl) | (j2 - bl) | (j3 - bl) |\n"
"                             (j4 - bl) | (j5 - bl) | (j6 - bl) | (j7 - bl)) >> 63;\n"
"            if (any_hit == 0UL) {\n"
"                l_sleep += 8UL;\n"
"            } else {\n"
"                ulong hits = (ulong)(j0 < bl) + (ulong)(j1 < bl) + (ulong)(j2 < bl) + (ulong)(j3 < bl) +\n"
"                             (ulong)(j4 < bl) + (ulong)(j5 < bl) + (ulong)(j6 < bl) + (ulong)(j7 < bl);\n"
"                l_act   += hits;\n"
"                l_sleep += 8UL - hits;\n"
"                if (j0 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j0 << 3) | 0UL; }\n"
"                if (j1 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j1 << 3) | 1UL; }\n"
"                if (j2 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j2 << 3) | 2UL; }\n"
"                if (j3 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j3 << 3) | 3UL; }\n"
"                if (j4 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j4 << 3) | 4UL; }\n"
"                if (j5 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j5 << 3) | 5UL; }\n"
"                if (j6 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j6 << 3) | 6UL; }\n"
"                if (j7 < bl) { uint pos = atomic_inc(d_hit_count); if (pos < max_hits) d_hits[pos] = (j7 << 3) | 7UL; }\n"
"            }\n"
"        }\n"
"    }\n"
"\n"
"    __local ulong red_w[256];\n"
"    __local ulong red_a[256];\n"
"    __local ulong red_s[256];\n"
"    red_w[lid] = l_waves;\n"
"    red_a[lid] = l_act;\n"
"    red_s[lid] = l_sleep;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    for (uint stride = 128U; stride > 0U; stride >>= 1) {\n"
"        if (lid < stride) {\n"
"            red_w[lid] += red_w[lid + stride];\n"
"            red_a[lid] += red_a[lid + stride];\n"
"            red_s[lid] += red_s[lid + stride];\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0U) {\n"
"        d_wg_stats[g_seg * 3U + 0U] = red_w[0];\n"
"        d_wg_stats[g_seg * 3U + 1U] = red_a[0];\n"
"        d_wg_stats[g_seg * 3U + 2U] = red_s[0];\n"
"    }\n"
"}\n";

/* ============================================================================
 * ПОСТОЯННЫЙ КОНТЕКСТ GPU-ДВИЖКА ВНУТРИ DLL
 * ============================================================================ */
typedef struct {
    int              initialized;
    char             device_info[256];
    OpenCLAPI        cl;
    cl_platform_id   platform;
    cl_device_id     device;
    cl_context       ctx;
    cl_command_queue queue;
    cl_program       prog;
    cl_kernel        k_small;
    cl_kernel        k_large;
    cl_kernel        k_rays;

    cl_mem           d_tpl;
    cl_mem           d_sieve;
    cl_mem           d_taylor;
    cl_mem           d_hits;
    cl_mem           d_hit_count;
    cl_mem           d_wg_stats;

    uint64_t         rp_max_p;
    uint32_t         n_tiny_rays;
    uint32_t         n_sm_loop;
    uint32_t         n_sm_total;
    uint32_t         n_lg_groups;

    cl_mem           d_tiny_q;
    cl_mem           d_tiny_inv_q;
    cl_mem           d_tiny_off;
    cl_mem           d_sm_q;
    cl_mem           d_sm_inv_q;
    cl_mem           d_sm_ninv;
    cl_mem           d_lg_base;
    cl_mem           d_lg_gaps;

    SegTaylor       *h_taylor;
    uint64_t        *h_hits;
    uint64_t        *h_wg_stats;

    /* Постоянный поток-помощник для 2-поточного наката попаданий в win_bits */
    uint8_t         *app_win;
    const uint64_t  *app_hits;
    uint32_t         app_cnt;
    int              app_has_work;
    int              app_stop;
    int              app_helper_ok;
#ifdef _WIN32
    CRITICAL_SECTION   app_mtx;
    CONDITION_VARIABLE app_cv_start;
    CONDITION_VARIABLE app_cv_done;
    HANDLE             app_thread;
#else
    pthread_mutex_t    app_mtx;
    pthread_cond_t     app_cv_start;
    pthread_cond_t     app_cv_done;
    pthread_t          app_thread;
#endif
} GpuTailEngine;

static GpuTailEngine g_eng;

static double event_sec(OpenCLAPI *cl, cl_event ev) {
    cl_ulong t0 = 0, t1 = 0;
    if (cl->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL) != CL_SUCCESS) return 0.0;
    if (cl->clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END,   sizeof(t1), &t1, NULL) != CL_SUCCESS) return 0.0;
    return (t1 >= t0) ? ((double)(t1 - t0) * 1e-9) : 0.0;
}

static void release_root_buffers(GpuTailEngine *eng) {
    if (eng->d_tiny_q)     { eng->cl.clReleaseMemObject(eng->d_tiny_q);     eng->d_tiny_q = NULL; }
    if (eng->d_tiny_inv_q) { eng->cl.clReleaseMemObject(eng->d_tiny_inv_q); eng->d_tiny_inv_q = NULL; }
    if (eng->d_tiny_off)   { eng->cl.clReleaseMemObject(eng->d_tiny_off);   eng->d_tiny_off = NULL; }
    if (eng->d_sm_q)       { eng->cl.clReleaseMemObject(eng->d_sm_q);       eng->d_sm_q = NULL; }
    if (eng->d_sm_inv_q)   { eng->cl.clReleaseMemObject(eng->d_sm_inv_q);   eng->d_sm_inv_q = NULL; }
    if (eng->d_sm_ninv)    { eng->cl.clReleaseMemObject(eng->d_sm_ninv);    eng->d_sm_ninv = NULL; }
    if (eng->d_lg_base)    { eng->cl.clReleaseMemObject(eng->d_lg_base);    eng->d_lg_base = NULL; }
    if (eng->d_lg_gaps)    { eng->cl.clReleaseMemObject(eng->d_lg_gaps);    eng->d_lg_gaps = NULL; }
    eng->rp_max_p = 0ULL;
}

static void gpu_apply_helper_loop(GpuTailEngine *eng) {
    while (1) {
#ifdef _WIN32
        EnterCriticalSection(&eng->app_mtx);
        while (!eng->app_has_work && !eng->app_stop) {
            SleepConditionVariableCS(&eng->app_cv_start, &eng->app_mtx, INFINITE);
        }
        int stop            = eng->app_stop;
        uint8_t *w          = eng->app_win;
        const uint64_t *h   = eng->app_hits;
        uint32_t cnt        = eng->app_cnt;
        LeaveCriticalSection(&eng->app_mtx);
        if (stop) break;
        apply_gpu_hits_atomic(w, h, cnt);
        EnterCriticalSection(&eng->app_mtx);
        eng->app_has_work = 0;
        WakeConditionVariable(&eng->app_cv_done);
        LeaveCriticalSection(&eng->app_mtx);
#else
        pthread_mutex_lock(&eng->app_mtx);
        while (!eng->app_has_work && !eng->app_stop) {
            pthread_cond_wait(&eng->app_cv_start, &eng->app_mtx);
        }
        int stop            = eng->app_stop;
        uint8_t *w          = eng->app_win;
        const uint64_t *h   = eng->app_hits;
        uint32_t cnt        = eng->app_cnt;
        pthread_mutex_unlock(&eng->app_mtx);
        if (stop) break;
        apply_gpu_hits_atomic(w, h, cnt);
        pthread_mutex_lock(&eng->app_mtx);
        eng->app_has_work = 0;
        pthread_cond_signal(&eng->app_cv_done);
        pthread_mutex_unlock(&eng->app_mtx);
#endif
    }
}

#ifdef _WIN32
static DWORD WINAPI win_gpu_apply_helper_proc(LPVOID arg) { gpu_apply_helper_loop((GpuTailEngine *)arg); return 0; }
#else
static void *posix_gpu_apply_helper_proc(void *arg) { gpu_apply_helper_loop((GpuTailEngine *)arg); return NULL; }
#endif

static void apply_gpu_hits_atomic_2t(GpuTailEngine *eng, uint8_t *win_bits, const uint64_t *hits, uint32_t hit_cnt) {
    if (!win_bits || hit_cnt == 0U) return;
    if (!eng || !eng->app_helper_ok || hit_cnt < 65536U) {
        apply_gpu_hits_atomic(win_bits, hits, hit_cnt);
        return;
    }
    uint32_t mid = hit_cnt >> 1;
#ifdef _WIN32
    EnterCriticalSection(&eng->app_mtx);
    eng->app_win      = win_bits;
    eng->app_hits     = hits + mid;
    eng->app_cnt      = hit_cnt - mid;
    eng->app_has_work = 1;
    WakeConditionVariable(&eng->app_cv_start);
    LeaveCriticalSection(&eng->app_mtx);

    apply_gpu_hits_atomic(win_bits, hits, mid);

    EnterCriticalSection(&eng->app_mtx);
    while (eng->app_has_work) {
        SleepConditionVariableCS(&eng->app_cv_done, &eng->app_mtx, INFINITE);
    }
    LeaveCriticalSection(&eng->app_mtx);
#else
    pthread_mutex_lock(&eng->app_mtx);
    eng->app_win      = win_bits;
    eng->app_hits     = hits + mid;
    eng->app_cnt      = hit_cnt - mid;
    eng->app_has_work = 1;
    pthread_cond_signal(&eng->app_cv_start);
    pthread_mutex_unlock(&eng->app_mtx);

    apply_gpu_hits_atomic(win_bits, hits, mid);

    pthread_mutex_lock(&eng->app_mtx);
    while (eng->app_has_work) {
        pthread_cond_wait(&eng->app_cv_done, &eng->app_mtx);
    }
    pthread_mutex_unlock(&eng->app_mtx);
#endif
}

static void gpu_tail_destroy_internal(GpuTailEngine *eng) {
    if (!eng) return;
    if (eng->app_helper_ok) {
#ifdef _WIN32
        EnterCriticalSection(&eng->app_mtx);
        eng->app_stop = 1;
        WakeConditionVariable(&eng->app_cv_start);
        LeaveCriticalSection(&eng->app_mtx);
        WaitForSingleObject(eng->app_thread, INFINITE);
        CloseHandle(eng->app_thread);
        DeleteCriticalSection(&eng->app_mtx);
#else
        pthread_mutex_lock(&eng->app_mtx);
        eng->app_stop = 1;
        pthread_cond_signal(&eng->app_cv_start);
        pthread_mutex_unlock(&eng->app_mtx);
        pthread_join(eng->app_thread, NULL);
        pthread_mutex_destroy(&eng->app_mtx);
        pthread_cond_destroy(&eng->app_cv_start);
        pthread_cond_destroy(&eng->app_cv_done);
#endif
        eng->app_helper_ok = 0;
    }
    if (eng->cl.lib) {
        release_root_buffers(eng);
        if (eng->d_tpl)       eng->cl.clReleaseMemObject(eng->d_tpl);
        if (eng->d_sieve)     eng->cl.clReleaseMemObject(eng->d_sieve);
        if (eng->d_taylor)    eng->cl.clReleaseMemObject(eng->d_taylor);
        if (eng->d_hits)      eng->cl.clReleaseMemObject(eng->d_hits);
        if (eng->d_hit_count) eng->cl.clReleaseMemObject(eng->d_hit_count);
        if (eng->d_wg_stats)  eng->cl.clReleaseMemObject(eng->d_wg_stats);
        if (eng->k_small)     eng->cl.clReleaseKernel(eng->k_small);
        if (eng->k_large)     eng->cl.clReleaseKernel(eng->k_large);
        if (eng->k_rays)      eng->cl.clReleaseKernel(eng->k_rays);
        if (eng->prog)        eng->cl.clReleaseProgram(eng->prog);
        if (eng->queue)       eng->cl.clReleaseCommandQueue(eng->queue);
        if (eng->ctx)         eng->cl.clReleaseContext(eng->ctx);
        unload_opencl_api(&eng->cl);
    }
    free(eng->h_taylor);
    free(eng->h_hits);
    free(eng->h_wg_stats);
    memset(eng, 0, sizeof(*eng));
}

static int gpu_tail_ensure_init(GpuTailEngine *eng) {
    if (eng->initialized) return 0;
    memset(eng, 0, sizeof(*eng));

    int rc = load_opencl_api(&eng->cl);
    if (rc != 0) return rc;

    cl_uint n_plat = 0;
    if (eng->cl.clGetPlatformIDs(0, NULL, &n_plat) != CL_SUCCESS || n_plat == 0) {
        gpu_tail_destroy_internal(eng);
        return -10;
    }
    cl_platform_id *plats = (cl_platform_id *)malloc(n_plat * sizeof(cl_platform_id));
    if (!plats) { gpu_tail_destroy_internal(eng); return -10; }
    eng->cl.clGetPlatformIDs(n_plat, plats, NULL);

    int found_dev = 0;
    for (cl_uint i = 0; i < n_plat; i++) {
        cl_uint n_dev = 0;
        if (eng->cl.clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &eng->device, &n_dev) == CL_SUCCESS && n_dev > 0) {
            eng->platform = plats[i];
            found_dev = 1;
            break;
        }
    }
    free(plats);
    if (!found_dev) {
        gpu_tail_destroy_internal(eng);
        return -11;
    }

    char dname[128] = {0};
    cl_uint cu = 0, mhz = 0;
    cl_ulong gmem = 0;
    eng->cl.clGetDeviceInfo(eng->device, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    eng->cl.clGetDeviceInfo(eng->device, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    eng->cl.clGetDeviceInfo(eng->device, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);
    eng->cl.clGetDeviceInfo(eng->device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(gmem), &gmem, NULL);
    snprintf(eng->device_info, sizeof(eng->device_info), "%s (%u SM, %u MHz, %.2f GB VRAM)",
             dname, cu, mhz, (double)gmem / (1024.0 * 1024.0 * 1024.0));

    cl_int err = CL_SUCCESS;
    eng->ctx = eng->cl.clCreateContext(NULL, 1, &eng->device, NULL, NULL, &err);
    if (!eng->ctx || err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -12; }

    eng->queue = eng->cl.clCreateCommandQueue(eng->ctx, eng->device, CL_QUEUE_PROFILING_ENABLE, &err);
    if (!eng->queue || err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -13; }

    const char *src_arr[1] = { GPU_OPENCL_SOURCE };
    eng->prog = eng->cl.clCreateProgramWithSource(eng->ctx, 1, src_arr, NULL, &err);
    if (!eng->prog || err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -14; }

    err = eng->cl.clBuildProgram(eng->prog, 1, &eng->device, "-cl-std=CL1.2", NULL, NULL);
    if (err != CL_SUCCESS) {
        gpu_tail_destroy_internal(eng);
        return -15;
    }

    eng->k_small = eng->cl.clCreateKernel(eng->prog, "sieve_small_local_k", &err);
    if (!eng->k_small || err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -16; }
    eng->k_large = eng->cl.clCreateKernel(eng->prog, "sieve_large_l2_k", &err);
    if (!eng->k_large || err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -17; }
    eng->k_rays  = eng->cl.clCreateKernel(eng->prog, "eval_rays_taylor_k", &err);
    if (!eng->k_rays  || err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -18; }

    /* Предпросчёт шаблона Mod-30 {7, 11, 13, 17, 19} (+ 32 КиБ хвост) */
    uint8_t *h_tpl = (uint8_t *)malloc((size_t)(GPU_TPL_LEN + GPU_SEG_BYTES));
    if (!h_tpl) { gpu_tail_destroy_internal(eng); return -19; }
    memset(h_tpl, 0xFF, (size_t)GPU_TPL_LEN);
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
        for (uint64_t j = j0; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x01U;
        for (uint64_t j = j1; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x02U;
        for (uint64_t j = j2; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x04U;
        for (uint64_t j = j3; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x08U;
        for (uint64_t j = j4; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x10U;
        for (uint64_t j = j5; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x20U;
        for (uint64_t j = j6; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x40U;
        for (uint64_t j = j7; j < GPU_TPL_LEN; j += q) h_tpl[j] &= (uint8_t)~0x80U;
    }
    memcpy(h_tpl + GPU_TPL_LEN, h_tpl, (size_t)GPU_SEG_BYTES);

    eng->d_tpl       = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, GPU_TPL_LEN + GPU_SEG_BYTES, h_tpl, &err);
    free(h_tpl);
    if (err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -20; }

    eng->d_sieve     = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_WRITE, GPU_L2_TILE_BYTES, NULL, &err);
    if (err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -21; }
    eng->d_taylor    = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY,  GPU_BATCH_SEGS * sizeof(SegTaylor), NULL, &err);
    if (err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -22; }
    eng->d_hits      = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_WRITE_ONLY, GPU_MAX_HITS * sizeof(uint64_t), NULL, &err);
    if (err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -23; }
    eng->d_hit_count = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &err);
    if (err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -24; }
    eng->d_wg_stats  = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_WRITE_ONLY, GPU_BATCH_SEGS * 3U * sizeof(uint64_t), NULL, &err);
    if (err != CL_SUCCESS) { gpu_tail_destroy_internal(eng); return -25; }

    eng->h_taylor   = (SegTaylor *)malloc(GPU_BATCH_SEGS * sizeof(SegTaylor));
    eng->h_hits     = (uint64_t  *)malloc(GPU_MAX_HITS * sizeof(uint64_t));
    eng->h_wg_stats = (uint64_t  *)malloc(GPU_BATCH_SEGS * 3U * sizeof(uint64_t));
    if (!eng->h_taylor || !eng->h_hits || !eng->h_wg_stats) {
        gpu_tail_destroy_internal(eng);
        return -26;
    }

    eng->app_has_work  = 0;
    eng->app_stop      = 0;
    eng->app_helper_ok = 0;
#ifdef _WIN32
    InitializeCriticalSection(&eng->app_mtx);
    InitializeConditionVariable(&eng->app_cv_start);
    InitializeConditionVariable(&eng->app_cv_done);
    eng->app_thread = CreateThread(NULL, 0, win_gpu_apply_helper_proc, eng, 0, NULL);
    if (eng->app_thread != NULL) eng->app_helper_ok = 1;
    else DeleteCriticalSection(&eng->app_mtx);
#else
    pthread_mutex_init(&eng->app_mtx, NULL);
    pthread_cond_init(&eng->app_cv_start, NULL);
    pthread_cond_init(&eng->app_cv_done, NULL);
    if (pthread_create(&eng->app_thread, NULL, posix_gpu_apply_helper_proc, eng) == 0) eng->app_helper_ok = 1;
    else {
        pthread_mutex_destroy(&eng->app_mtx);
        pthread_cond_destroy(&eng->app_cv_start);
        pthread_cond_destroy(&eng->app_cv_done);
    }
#endif

    eng->initialized = 1;
    return 0;
}

static int gpu_tail_prepare_roots(GpuTailEngine *eng, uint64_t root_limit_p) {
    /* Пересобираем пул корней, только если нужный предел вырос или сильно изменился */
    if (eng->rp_max_p >= root_limit_p && eng->rp_max_p <= root_limit_p * 2ULL && eng->d_sm_q != NULL) {
        return 0;
    }
    release_root_buffers(eng);

    uint64_t n_rp = 0;
    uint64_t *rp = build_root_primes(root_limit_p, &n_rp);
    if (!rp) return -30;

    uint32_t n_tiny = 0, n_sm_loop = 0, n_sm_tot = 0, n_lg = 0;
    for (uint64_t i = 0; i < n_rp; i++) {
        uint64_t q = rp[i];
        if (q < 23ULL) continue;
        if (q <= GPU_TINY_Q_MAX) n_tiny++;
        else if (q <= GPU_SMALL_Q_MAX) {
            if (q <= GPU_SEG_BYTES) n_sm_loop++;
            n_sm_tot++;
        } else {
            n_lg++;
        }
    }

    uint32_t n_groups = (n_lg + GPU_LG_GROUP_SIZE - 1U) / GPU_LG_GROUP_SIZE;

    uint32_t *h_tiny_q     = (uint32_t *)malloc((size_t)(n_tiny ? n_tiny : 1) * sizeof(uint32_t));
    uint64_t *h_tiny_inv_q = (uint64_t *)malloc((size_t)(n_tiny ? n_tiny : 1) * sizeof(uint64_t));
    uint32_t *h_tiny_off   = (uint32_t *)malloc((size_t)(n_tiny ? n_tiny * 8U : 8U) * sizeof(uint32_t));
    uint32_t *h_sm_q       = (uint32_t *)malloc((size_t)(n_sm_tot ? n_sm_tot : 1) * sizeof(uint32_t));
    uint64_t *h_sm_inv_q   = (uint64_t *)malloc((size_t)(n_sm_tot ? n_sm_tot : 1) * sizeof(uint64_t));
    uint32_t *h_sm_ninv    = (uint32_t *)malloc((size_t)(n_sm_tot ? n_sm_tot : 1) * sizeof(uint32_t));
    uint32_t *h_lg_base    = (uint32_t *)calloc((size_t)(n_groups ? n_groups : 1), sizeof(uint32_t));
    uint8_t  *h_lg_gaps    = (uint8_t  *)calloc((size_t)(n_groups ? n_groups * (GPU_LG_GROUP_SIZE - 1U) : 16U), sizeof(uint8_t));

    if (!h_tiny_q || !h_tiny_inv_q || !h_tiny_off || !h_sm_q || !h_sm_inv_q || !h_sm_ninv || !h_lg_base || !h_lg_gaps) {
        free(rp); free(h_tiny_q); free(h_tiny_inv_q); free(h_tiny_off);
        free(h_sm_q); free(h_sm_inv_q); free(h_sm_ninv); free(h_lg_base); free(h_lg_gaps);
        return -31;
    }

    uint32_t itiny = 0, ism = 0, ilg = 0;
    uint64_t prev_lg_q = 0ULL;
    const u128 TWO64 = ((u128)1ULL << 64);

    for (uint64_t i = 0; i < n_rp; i++) {
        uint64_t q = rp[i];
        if (q < 23ULL) continue;
        uint64_t inv_q = (uint64_t)(TWO64 / (u128)q);
        uint64_t c30   = (uint64_t)C30_LUT[q % 30ULL];

        if (q <= GPU_TINY_Q_MAX) {
            h_tiny_q[itiny]     = (uint32_t)q;
            h_tiny_inv_q[itiny] = inv_q;
            for (int r = 0; r < 8; r++) {
                uint64_t kr = (R30[r] * c30) % 30ULL;
                h_tiny_off[itiny * 8U + (uint32_t)r] = (uint32_t)((kr * q - R30[r]) / 30ULL);
            }
            itiny++;
        } else if (q <= GPU_SMALL_Q_MAX) {
            h_sm_q[ism]     = (uint32_t)q;
            h_sm_inv_q[ism] = inv_q;
            h_sm_ninv[ism]  = (uint32_t)((c30 * q - 1ULL) / 30ULL);
            ism++;
        } else {
            uint32_t g = ilg / GPU_LG_GROUP_SIZE;
            uint32_t s = ilg % GPU_LG_GROUP_SIZE;
            if (s == 0U) {
                h_lg_base[g] = (uint32_t)q;
            } else {
                uint64_t hg = (q - prev_lg_q) >> 1;
                if (hg == 0ULL || hg > 255ULL) {
                    free(rp); free(h_tiny_q); free(h_tiny_inv_q); free(h_tiny_off);
                    free(h_sm_q); free(h_sm_inv_q); free(h_sm_ninv); free(h_lg_base); free(h_lg_gaps);
                    return -33;
                }
                h_lg_gaps[(size_t)(s - 1U) * n_groups + g] = (uint8_t)hg;
            }
            prev_lg_q = q;
            ilg++;
        }
    }
    free(rp);

    cl_int err = CL_SUCCESS;
    eng->d_tiny_q     = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_tiny ? n_tiny : 1) * sizeof(uint32_t), h_tiny_q, &err);
    eng->d_tiny_inv_q = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_tiny ? n_tiny : 1) * sizeof(uint64_t), h_tiny_inv_q, &err);
    eng->d_tiny_off   = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_tiny ? n_tiny * 8U : 8U) * sizeof(uint32_t), h_tiny_off, &err);
    eng->d_sm_q       = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_sm_tot ? n_sm_tot : 1) * sizeof(uint32_t), h_sm_q, &err);
    eng->d_sm_inv_q   = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_sm_tot ? n_sm_tot : 1) * sizeof(uint64_t), h_sm_inv_q, &err);
    eng->d_sm_ninv    = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_sm_tot ? n_sm_tot : 1) * sizeof(uint32_t), h_sm_ninv, &err);
    eng->d_lg_base    = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_groups ? n_groups : 1) * sizeof(uint32_t), h_lg_base, &err);
    eng->d_lg_gaps    = eng->cl.clCreateBuffer(eng->ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(n_groups ? n_groups * (GPU_LG_GROUP_SIZE - 1U) : 16U) * sizeof(uint8_t), h_lg_gaps, &err);

    free(h_tiny_q); free(h_tiny_inv_q); free(h_tiny_off);
    free(h_sm_q); free(h_sm_inv_q); free(h_sm_ninv);
    free(h_lg_base); free(h_lg_gaps);
    if (err != CL_SUCCESS) {
        release_root_buffers(eng);
        return -32;
    }

    eng->n_tiny_rays = n_tiny * 8U;
    eng->n_sm_loop   = n_sm_loop;
    eng->n_sm_total  = n_sm_tot;
    eng->n_lg_groups = n_groups;
    eng->rp_max_p    = root_limit_p;
    return 0;
}

/* ============================================================================
 * ЭКСПОРТИРУЕМЫЙ API gpu_tail.dll
 * ============================================================================ */
#define GPU_ERR_CANCELLED (-99)
static volatile int g_gpu_cancel = 0;

EXPORT void gpu_tail_request_cancel_c(void) {
    __atomic_store_n(&g_gpu_cancel, 1, __ATOMIC_SEQ_CST);
}

EXPORT void gpu_tail_reset_cancel_c(void) {
    __atomic_store_n(&g_gpu_cancel, 0, __ATOMIC_SEQ_CST);
}

EXPORT int gpu_tail_get_info_c(char *out_buf, int buf_len) {
    int rc = gpu_tail_ensure_init(&g_eng);
    if (rc != 0) return rc;
    if (out_buf && buf_len > 0) {
        snprintf(out_buf, (size_t)buf_len, "%s", g_eng.device_info);
    }
    return 0;
}

EXPORT void gpu_tail_shutdown_c(void) {
    gpu_tail_destroy_internal(&g_eng);
}

typedef int (*GpuHitBatchCb)(const uint64_t *packed_hits, uint32_t count, void *user_ctx);

static int64_t gpu_tail_run_internal(
    uint8_t  *win_bits,
    GpuHitBatchCb hit_cb,
    void     *hit_cb_ctx,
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
) {
    if (out_waves)    *out_waves    = 0ULL;
    if (out_short)    *out_short    = 0ULL;
    if (out_act_long) *out_act_long = 0ULL;
    if (out_sleep)    *out_sleep    = 0ULL;
    if (out_k1_sec)   *out_k1_sec   = 0.0;
    if (out_k2_sec)   *out_k2_sec   = 0.0;
    if (out_k3_sec)   *out_k3_sec   = 0.0;

    uint64_t p_lo = tail_min_p + 1ULL;
    uint64_t p_hi = (max_base_p & 1ULL) ? max_base_p : (max_base_p > 0ULL ? max_base_p - 1ULL : 0ULL);
    if (p_lo > p_hi) return 0;

    /* Проверка области применимости GPU-движка (иначе -50 -> бесшовный откат на CPU L4) */
    if (p_lo <= 19ULL || p_lo <= bl || p_hi > (1ULL << 50) || (p_hi / 30ULL) >= (1ULL << 44)) {
        return -50;
    }
    u128 cur_b = ((u128)cur_b_hi << 64) | (u128)cur_b_lo;
    double b_dbl   = (double)cur_b_hi * 18446744073709551616.0 + (double)cur_b_lo;
    double half_w  = 15.0 * (double)GPU_SEG_BYTES;
    double plo_d   = (double)p_lo;
    double plo_2   = plo_d * plo_d;
    double plo_3   = plo_2 * plo_d;
    double plo_4   = plo_2 * plo_2;
    /* Проверка квадратичного Тейлора (кубический остаток < 0.35, S2 < 0.90 * 2^64, |d*S1| < 10^18) */
    double max_err  = b_dbl * half_w * half_w * half_w / plo_4;
    double s2_ratio = b_dbl * 16777216.0 / plo_3;
    double ds1_max  = half_w * b_dbl * 16777216.0 / plo_2;
    if (max_err >= 0.35 || s2_ratio >= 0.90 || ds1_max >= 1e18) {
        return -50;
    }
    /* Гарантируем, что p_lo > sqrt(p_hi), иначе корневые простые попадут в сам хвост */
    uint64_t root_p_hi = (uint64_t)sqrt((double)p_hi) + 2ULL;
    if (p_lo <= root_p_hi) {
        return -50;
    }

    int rc = gpu_tail_ensure_init(&g_eng);
    if (rc != 0) return rc;

    rc = gpu_tail_prepare_roots(&g_eng, p_hi);
    if (rc != 0) return rc;

    GpuTailEngine *eng = &g_eng;
    uint64_t p_safe   = compute_p_safe_mod30(cur_b);
    uint64_t gpu_p_hi = (p_hi <= p_safe) ? p_hi : p_safe;

    /* Динамический выбор числа L2-тайлов в пакете (1..16) с 4-кратным запасом от переполнения буфера попаданий */
    double log_plo = log((double)p_lo);
    if (log_plo < 2.0) log_plo = 2.0;
    double tile_nums = (double)GPU_L2_TILE_BYTES * 30.0;
    double est_hits_per_tile = (tile_nums / log_plo) * 8.0 * ((double)bl / (double)p_lo);
    uint32_t max_tiles_batch = GPU_TILES_PER_BATCH;
    if (est_hits_per_tile > 1.0) {
        double safe_tiles = (double)GPU_MAX_HITS / (4.0 * est_hits_per_tile);
        if (safe_tiles < 1.0) return -50;
        if (safe_tiles < (double)max_tiles_batch) max_tiles_batch = (uint32_t)safe_tiles;
    }
    uint32_t batch_cap_bytes = max_tiles_batch * GPU_L2_TILE_BYTES;

    /* Установка инвариантных аргументов ядер */
    cl_int err = CL_SUCCESS;
    cl_uint cl_n_tiny_r = eng->n_tiny_rays;
    cl_uint cl_n_sm_lp  = eng->n_sm_loop;
    cl_uint cl_n_sm_tot = eng->n_sm_total;
    err |= eng->cl.clSetKernelArg(eng->k_small, 0, sizeof(cl_mem),  &eng->d_sieve);
    err |= eng->cl.clSetKernelArg(eng->k_small, 1, sizeof(cl_mem),  &eng->d_tpl);
    err |= eng->cl.clSetKernelArg(eng->k_small, 2, sizeof(cl_mem),  &eng->d_tiny_q);
    err |= eng->cl.clSetKernelArg(eng->k_small, 3, sizeof(cl_mem),  &eng->d_tiny_inv_q);
    err |= eng->cl.clSetKernelArg(eng->k_small, 4, sizeof(cl_mem),  &eng->d_tiny_off);
    err |= eng->cl.clSetKernelArg(eng->k_small, 5, sizeof(cl_uint), &cl_n_tiny_r);
    err |= eng->cl.clSetKernelArg(eng->k_small, 6, sizeof(cl_mem),  &eng->d_sm_q);
    err |= eng->cl.clSetKernelArg(eng->k_small, 7, sizeof(cl_mem),  &eng->d_sm_inv_q);
    err |= eng->cl.clSetKernelArg(eng->k_small, 8, sizeof(cl_mem),  &eng->d_sm_ninv);
    err |= eng->cl.clSetKernelArg(eng->k_small, 9, sizeof(cl_uint), &cl_n_sm_lp);
    err |= eng->cl.clSetKernelArg(eng->k_small, 10, sizeof(cl_uint), &cl_n_sm_tot);

    cl_uint cl_n_grp = eng->n_lg_groups;
    err |= eng->cl.clSetKernelArg(eng->k_large, 0, sizeof(cl_mem),  &eng->d_sieve);
    err |= eng->cl.clSetKernelArg(eng->k_large, 1, sizeof(cl_mem),  &eng->d_lg_base);
    err |= eng->cl.clSetKernelArg(eng->k_large, 2, sizeof(cl_mem),  &eng->d_lg_gaps);
    err |= eng->cl.clSetKernelArg(eng->k_large, 3, sizeof(cl_uint), &cl_n_grp);

    cl_ulong cl_p_lo     = p_lo;
    cl_ulong cl_p_hi     = gpu_p_hi;
    cl_ulong cl_b_lo     = cur_b_lo;
    cl_ulong cl_bl       = bl;
    cl_uint  cl_max_hits = GPU_MAX_HITS;
    err |= eng->cl.clSetKernelArg(eng->k_rays,  0, sizeof(cl_mem),   &eng->d_sieve);
    err |= eng->cl.clSetKernelArg(eng->k_rays,  1, sizeof(cl_mem),   &eng->d_taylor);
    err |= eng->cl.clSetKernelArg(eng->k_rays,  2, sizeof(cl_mem),   &eng->d_hits);
    err |= eng->cl.clSetKernelArg(eng->k_rays,  3, sizeof(cl_mem),   &eng->d_hit_count);
    err |= eng->cl.clSetKernelArg(eng->k_rays,  4, sizeof(cl_mem),   &eng->d_wg_stats);
    err |= eng->cl.clSetKernelArg(eng->k_rays,  9, sizeof(cl_ulong), &cl_p_lo);
    err |= eng->cl.clSetKernelArg(eng->k_rays, 10, sizeof(cl_ulong), &cl_p_hi);
    err |= eng->cl.clSetKernelArg(eng->k_rays, 11, sizeof(cl_ulong), &cl_b_lo);
    err |= eng->cl.clSetKernelArg(eng->k_rays, 12, sizeof(cl_ulong), &cl_bl);
    err |= eng->cl.clSetKernelArg(eng->k_rays, 13, sizeof(cl_uint),  &cl_max_hits);
    if (err != CL_SUCCESS) return -41;

    uint64_t tb_start = p_lo / 30ULL;
    uint64_t tb_end   = gpu_p_hi / 30ULL;
    uint64_t total_tb = (tb_end >= tb_start) ? (tb_end - tb_start + 1ULL) : 0ULL;
    uint64_t done_tb  = 0ULL;

    uint64_t tot_waves = 0ULL, tot_act = 0ULL, tot_sleep = 0ULL;
    double k1_sec = 0.0, k2_sec = 0.0, k3_sec = 0.0;
    uint32_t pending_hits = 0U;

    uint64_t batch_b = tb_start;
    while (batch_b <= tb_end) {
        if (__atomic_load_n(&g_gpu_cancel, __ATOMIC_RELAXED) != 0) {
            return GPU_ERR_CANCELLED;
        }
        uint64_t rem_tb      = (tb_end - batch_b) + 1ULL;
        uint32_t batch_bytes = (rem_tb >= (uint64_t)batch_cap_bytes) ? batch_cap_bytes : (uint32_t)rem_tb;
        uint32_t total_segs  = (batch_bytes + GPU_SEG_BYTES - 1U) >> GPU_SEG_SHIFT;

        for (uint32_t s = 0; s < total_segs; s++) {
            uint64_t seg_b = batch_b + ((uint64_t)s << GPU_SEG_SHIFT);
            uint64_t p_mid = seg_b * 30ULL + 15ULL * (uint64_t)GPU_SEG_BYTES;
            uint64_t q_mid = (uint64_t)(cur_b / (u128)p_mid);
            uint64_t r_mid = (uint64_t)(cur_b % (u128)p_mid);
            uint64_t f_mid = (uint64_t)(((u128)r_mid << 24) / (u128)p_mid);
            uint64_t S1    = (uint64_t)((((u128)q_mid << 24) + (u128)f_mid + (u128)(p_mid >> 1)) / (u128)p_mid);
            u128 num1      = ((u128)q_mid << 44) + (((u128)r_mid << 44) / (u128)p_mid);
            u128 q2        = num1 / (u128)p_mid;
            u128 r2        = num1 % (u128)p_mid;
            u128 num2      = (q2 << 44) + ((r2 << 44) / (u128)p_mid) + (u128)(p_mid >> 1);
            uint64_t S2    = (uint64_t)(num2 / (u128)p_mid);
            eng->h_taylor[s].p_mid = p_mid;
            eng->h_taylor[s].q_mid = q_mid;
            eng->h_taylor[s].f_mid = f_mid;
            eng->h_taylor[s].S1    = S1;
            eng->h_taylor[s].S2    = S2;
            eng->h_taylor[s].pad   = 0ULL;
        }

        uint32_t zero = 0U;
        err  = eng->cl.clEnqueueWriteBuffer(eng->queue, eng->d_taylor, CL_FALSE, 0, total_segs * sizeof(SegTaylor), eng->h_taylor, 0, NULL, NULL);
        err |= eng->cl.clEnqueueWriteBuffer(eng->queue, eng->d_hit_count, CL_FALSE, 0, sizeof(uint32_t), &zero, 0, NULL, NULL);

        cl_event ev1[GPU_TILES_PER_BATCH] = {0};
        cl_event ev2[GPU_TILES_PER_BATCH] = {0};
        cl_event ev3[GPU_TILES_PER_BATCH] = {0};
        uint32_t n_tiles = 0U;

        uint32_t byte_off = 0U;
        uint32_t seg_off  = 0U;
        while (byte_off < batch_bytes) {
            uint32_t t_bytes = batch_bytes - byte_off;
            if (t_bytes > GPU_L2_TILE_BYTES) t_bytes = GPU_L2_TILE_BYTES;
            uint32_t t_segs  = (t_bytes + GPU_SEG_BYTES - 1U) >> GPU_SEG_SHIFT;
            cl_ulong cl_tile_b  = batch_b + (uint64_t)byte_off;
            cl_uint  cl_t_segs  = t_segs;
            cl_uint  cl_t_bytes = t_bytes;
            cl_uint  cl_seg_off = seg_off;

            err |= eng->cl.clSetKernelArg(eng->k_small, 11, sizeof(cl_ulong), &cl_tile_b);
            err |= eng->cl.clSetKernelArg(eng->k_small, 12, sizeof(cl_uint),  &cl_t_segs);
            size_t lsz1 = 256, gsz1 = (size_t)t_segs * lsz1;
            err |= eng->cl.clEnqueueNDRangeKernel(eng->queue, eng->k_small, 1, NULL, &gsz1, &lsz1, 0, NULL, &ev1[n_tiles]);

            if (eng->n_lg_groups > 0U) {
                err |= eng->cl.clSetKernelArg(eng->k_large, 4, sizeof(cl_ulong), &cl_tile_b);
                err |= eng->cl.clSetKernelArg(eng->k_large, 5, sizeof(cl_uint),  &cl_t_bytes);
                size_t lsz2 = 256, gsz2 = ((size_t)(eng->n_lg_groups + 255U) / 256U) * 256U;
                err |= eng->cl.clEnqueueNDRangeKernel(eng->queue, eng->k_large, 1, NULL, &gsz2, &lsz2, 0, NULL, &ev2[n_tiles]);
            }

            err |= eng->cl.clSetKernelArg(eng->k_rays, 5, sizeof(cl_ulong), &cl_tile_b);
            err |= eng->cl.clSetKernelArg(eng->k_rays, 6, sizeof(cl_uint),  &cl_t_bytes);
            err |= eng->cl.clSetKernelArg(eng->k_rays, 7, sizeof(cl_uint),  &cl_t_segs);
            err |= eng->cl.clSetKernelArg(eng->k_rays, 8, sizeof(cl_uint),  &cl_seg_off);
            size_t lsz3 = 256, gsz3 = (size_t)t_segs * lsz3;
            err |= eng->cl.clEnqueueNDRangeKernel(eng->queue, eng->k_rays, 1, NULL, &gsz3, &lsz3, 0, NULL, &ev3[n_tiles]);

            byte_off += t_bytes;
            seg_off  += t_segs;
            n_tiles++;
        }

        /* Отправляем новый пакет на GPU немедленно и параллельно применяем попадания ПРЕДЫДУЩЕГО пакета */
        err |= eng->cl.clFlush(eng->queue);
        if (pending_hits > 0U) {
            if (hit_cb) {
                int cb_rc = hit_cb(eng->h_hits, pending_hits, hit_cb_ctx);
                if (cb_rc != 0) {
                    eng->cl.clFinish(eng->queue);
                    for (uint32_t t = 0; t < n_tiles; t++) {
                        if (ev1[t]) eng->cl.clReleaseEvent(ev1[t]);
                        if (ev2[t]) eng->cl.clReleaseEvent(ev2[t]);
                        if (ev3[t]) eng->cl.clReleaseEvent(ev3[t]);
                    }
                    return (cb_rc == GPU_ERR_CANCELLED || __atomic_load_n(&g_gpu_cancel, __ATOMIC_RELAXED) != 0) ? GPU_ERR_CANCELLED : -46;
                }
            } else {
                apply_gpu_hits_atomic_2t(eng, win_bits, eng->h_hits, pending_hits);
            }
            pending_hits = 0U;
        }

        uint32_t hit_cnt = 0U;
        err |= eng->cl.clEnqueueReadBuffer(eng->queue, eng->d_hit_count, CL_FALSE, 0, sizeof(uint32_t), &hit_cnt, 0, NULL, NULL);
        err |= eng->cl.clEnqueueReadBuffer(eng->queue, eng->d_wg_stats,  CL_TRUE,  0, total_segs * 3U * sizeof(uint64_t), eng->h_wg_stats, 0, NULL, NULL);

        for (uint32_t t = 0; t < n_tiles; t++) {
            if (ev1[t]) { k1_sec += event_sec(&eng->cl, ev1[t]); eng->cl.clReleaseEvent(ev1[t]); }
            if (ev2[t]) { k2_sec += event_sec(&eng->cl, ev2[t]); eng->cl.clReleaseEvent(ev2[t]); }
            if (ev3[t]) { k3_sec += event_sec(&eng->cl, ev3[t]); eng->cl.clReleaseEvent(ev3[t]); }
        }
        if (err != CL_SUCCESS) return -42;

        if (hit_cnt > GPU_MAX_HITS) {
            return -43;
        }
        if (hit_cnt > 0U) {
            err = eng->cl.clEnqueueReadBuffer(eng->queue, eng->d_hits, CL_TRUE, 0, hit_cnt * sizeof(uint64_t), eng->h_hits, 0, NULL, NULL);
            if (err != CL_SUCCESS) return -44;
            pending_hits = hit_cnt;
        }

        for (uint32_t s = 0; s < total_segs; s++) {
            tot_waves += eng->h_wg_stats[s * 3U + 0U];
            tot_act   += eng->h_wg_stats[s * 3U + 1U];
            tot_sleep += eng->h_wg_stats[s * 3U + 2U];
        }

        done_tb += batch_bytes;
        if (live_waves_ptr) {
            __atomic_store_n(live_waves_ptr, tot_waves, __ATOMIC_RELAXED);
        }
        if (live_pct_x10_ptr && total_tb > 0ULL) {
            uint32_t pct10 = (uint32_t)((done_tb * 1000ULL) / total_tb);
            if (pct10 > 1000U) pct10 = 1000U;
            __atomic_store_n(live_pct_x10_ptr, pct10, __ATOMIC_RELAXED);
        }

        if (batch_b + batch_bytes > tb_end) break;
        batch_b += batch_bytes;
    }

    /* Применяем попадания последнего пакета */
    if (__atomic_load_n(&g_gpu_cancel, __ATOMIC_RELAXED) != 0) {
        return GPU_ERR_CANCELLED;
    }
    if (pending_hits > 0U) {
        if (hit_cb) {
            int cb_rc = hit_cb(eng->h_hits, pending_hits, hit_cb_ctx);
            if (cb_rc != 0) {
                return (cb_rc == GPU_ERR_CANCELLED || __atomic_load_n(&g_gpu_cancel, __ATOMIC_RELAXED) != 0) ? GPU_ERR_CANCELLED : -46;
            }
        } else {
            apply_gpu_hits_atomic_2t(eng, win_bits, eng->h_hits, pending_hits);
        }
        pending_hits = 0U;
    }

    /* Пограничный хвостик (p_safe ; p_hi] (~до 32 чисел около sqrt(X)) */
    if (p_hi > gpu_p_hi) {
        uint64_t n_rp = 0;
        uint64_t *rp = build_root_primes(p_hi, &n_rp);
        if (!rp) return -45;
        uint64_t start_odd = (gpu_p_hi + 1ULL) | 1ULL;
        u128 base_x = cur_b * (u128)30ULL;
        for (uint64_t p = start_odd; p <= p_hi; p += 2ULL) {
            if (__atomic_load_n(&g_gpu_cancel, __ATOMIC_RELAXED) != 0) {
                free(rp);
                return GPU_ERR_CANCELLED;
            }
            if (!is_prime_u64_simple(p, rp, n_rp)) continue;
            tot_waves++;
            uint64_t rem  = (uint64_t)(cur_b % (u128)p);
            uint64_t u0   = (rem == 0ULL) ? 0ULL : (p - rem);
            uint64_t c30  = (uint64_t)C30_LUT[p % 30ULL];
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
            u128 p2 = (u128)p * (u128)p;
            for (int r = 0; r < 8; r++) {
                uint64_t j = js[r];
                while (j < bl) {
                    u128 cand = base_x + (u128)j * (u128)30ULL + (u128)R30[r];
                    if (cand >= p2) break;
                    j += p;
                }
                if (j < bl) {
                    tot_act++;
                    for (; j < bl; j += p) {
                        if (hit_cb) {
                            uint64_t pk_hit = (j << 3) | (uint64_t)r;
                            if (hit_cb(&pk_hit, 1U, hit_cb_ctx) != 0) {
                                free(rp);
                                return -46;
                            }
                        } else if (win_bits) {
                            clear_byte_mask_atomic(win_bits, j, (uint8_t)(1U << r));
                        }
                    }
                } else {
                    tot_sleep++;
                }
            }
        }
        free(rp);
    }

    if (out_waves)    *out_waves    = tot_waves;
    if (out_short)    *out_short    = 0ULL;
    if (out_act_long) *out_act_long = tot_act;
    if (out_sleep)    *out_sleep    = tot_sleep;
    if (out_k1_sec)   *out_k1_sec   = k1_sec;
    if (out_k2_sec)   *out_k2_sec   = k2_sec;
    if (out_k3_sec)   *out_k3_sec   = k3_sec;
    if (live_pct_x10_ptr) __atomic_store_n(live_pct_x10_ptr, 1000U, __ATOMIC_RELAXED);
    return 0;
}

EXPORT int64_t gpu_tail_run_mod30_c(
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
) {
    return gpu_tail_run_internal(
        win_bits, NULL, NULL, cur_b_hi, cur_b_lo, bl, tail_min_p, max_base_p,
        out_waves, out_short, out_act_long, out_sleep,
        live_waves_ptr, live_pct_x10_ptr, out_k1_sec, out_k2_sec, out_k3_sec
    );
}

EXPORT int64_t gpu_tail_run_super_mod30_c(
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
) {
    return gpu_tail_run_internal(
        NULL, hit_cb, hit_cb_ctx, cur_b_hi, cur_b_lo, super_bl, tail_min_p, max_base_p,
        out_waves, out_short, out_act_long, out_sleep,
        live_waves_ptr, live_pct_x10_ptr, out_k1_sec, out_k2_sec, out_k3_sec
    );
}
