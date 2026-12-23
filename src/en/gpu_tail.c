/* ============================================================================
 * gpu_tail.c — Универсальный скоростной OpenCL 1.2 ускоритель Mod-30 (v5.6.0 — R0 < L + Тейлор по X0)
 *
 * Совместим с любыми видеокартами OpenCL 1.2+ (NVIDIA, AMD Radeon, Intel Arc/Xe/UHD):
 *  - Динамическая загрузка системного OpenCL.dll / libOpenCL.so без CUDA/OpenCL SDK.
 *  - Автоматический выбор лучшего GPU (ручной выбор через WAVE_GPU_DEVICE).
 *  - Адаптивная геометрия тайлов (SEG_BYTES = 32 КиБ или 16 КиБ, tile_segs = 3*CU,
 *    автоподстройка WG_SIZE = 256/128/64 и буфера попаданий под VRAM).
 *  - Оптимизации v5.5.4 (доведение K1/K2/K3 до аппаратного потолка GPU):
 *      1) Убран блокирующий pre-check перед atomic_and в K1 и K2: на GPU (без MESI L1)
 *         чистый atomic_and без возврата компилируется в неблокирующий RED.E.AND в L2
 *         (0 циклов ожидания LDG вместо ~200 циклов на каждый удар).
 *      2) K2 с произвольным доступом 1 поток = 1 простое (16 корней = 4 Б base_q +
 *         16 Б uint8 half_off = 1.25 Б/простое -> 95 КиБ на 10^24, 473 КиБ на 10^27;
 *         100% в L2-кэше + 300+ рабочих групп без перекоса нагрузки + mul_hi для % 30).
 *      3) Порог K1/K2 = SEG_BYTES / 4 (8192 для 32 КиБ = 1020 корней, 4 прохода на WG;
 *         безатомарная фаза K1 для 11 самых горячих корней q <= 64).
 *      4) Безбарьерный K3 с 4 КиБ LDS (уже подтверждён на уровне 6.0 с / 9.5 с/T).
 *
 * Сборка DLL (Windows, MinGW-w64 GCC):
 *   & "C:\mingw64\bin\gcc.exe" -O3 -shared -static -fopenmp -march=x86-64 -mtune=generic gpu_tail.c -o gpu_tail.dll
 * ============================================================================ */

#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#define EXPORT __declspec(dllexport)
#define CL_API_CALL __stdcall
#else
#include <pthread.h>
#include <dlfcn.h>
#include <unistd.h>
#define EXPORT
#define CL_API_CALL
#endif

#define WAVE_ERR_CANCELLED (-99)
#define GPU_MAX_TILES_PER_BATCH 16U
#define K1_LF_MAX_Q 64ULL

/* ============================================================================
 * МИНИМАЛЬНЫЕ ОБЪЯВЛЕНИЯ OPENCL 1.2 (БЕЗ ВНЕШНИХ ЗАГОЛОВКОВ SDK)
 * ============================================================================ */
typedef int32_t  cl_int;
typedef uint32_t cl_uint;
typedef uint64_t cl_ulong;
typedef cl_uint  cl_bitfield;
typedef cl_bitfield cl_device_type;
typedef cl_bitfield cl_platform_info;
typedef cl_bitfield cl_device_info;
typedef cl_bitfield cl_mem_flags;
typedef cl_bitfield cl_command_queue_properties;
typedef cl_uint  cl_program_build_info;
typedef cl_uint  cl_kernel_work_group_info;
typedef cl_uint  cl_profiling_info;
typedef intptr_t cl_context_properties;

typedef struct _cl_platform_id   *cl_platform_id;
typedef struct _cl_device_id     *cl_device_id;
typedef struct _cl_context       *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem           *cl_mem;
typedef struct _cl_program       *cl_program;
typedef struct _cl_kernel        *cl_kernel;
typedef struct _cl_event         *cl_event;

#define CL_SUCCESS                        0
#define CL_TRUE                           1
#define CL_FALSE                          0

#define CL_DEVICE_TYPE_GPU                (1 << 2)
#define CL_DEVICE_VENDOR_ID               0x1001
#define CL_DEVICE_MAX_COMPUTE_UNITS       0x1002
#define CL_DEVICE_MAX_WORK_GROUP_SIZE     0x1004
#define CL_DEVICE_MAX_CLOCK_FREQUENCY     0x100C
#define CL_DEVICE_MAX_MEM_ALLOC_SIZE      0x1010
#define CL_DEVICE_GLOBAL_MEM_SIZE         0x101F
#define CL_DEVICE_LOCAL_MEM_TYPE          0x1022
#define CL_DEVICE_LOCAL_MEM_SIZE          0x1023
#define CL_DEVICE_AVAILABLE               0x1027
#define CL_DEVICE_COMPILER_AVAILABLE      0x1028
#define CL_DEVICE_NAME                    0x102B
#define CL_DEVICE_VENDOR                  0x102C
#define CL_DRIVER_VERSION                 0x102D
#define CL_DEVICE_HOST_UNIFIED_MEMORY     0x1035

#define CL_LOCAL                          0x1
#define CL_QUEUE_PROFILING_ENABLE         (1 << 1)

#define CL_MEM_READ_WRITE                 (1 << 0)
#define CL_MEM_WRITE_ONLY                 (1 << 1)
#define CL_MEM_READ_ONLY                  (1 << 2)
#define CL_MEM_COPY_HOST_PTR              (1 << 5)

#define CL_PROGRAM_BUILD_LOG              0x1183
#define CL_KERNEL_WORK_GROUP_SIZE         0x11B0

#define CL_PROFILING_COMMAND_START        0x1282
#define CL_PROFILING_COMMAND_END          0x1283

typedef cl_int (CL_API_CALL *PFN_clGetPlatformIDs)(cl_uint, cl_platform_id *, cl_uint *);
typedef cl_int (CL_API_CALL *PFN_clGetPlatformInfo)(cl_platform_id, cl_platform_info, size_t, void *, size_t *);
typedef cl_int (CL_API_CALL *PFN_clGetDeviceIDs)(cl_platform_id, cl_device_type, cl_uint, cl_device_id *, cl_uint *);
typedef cl_int (CL_API_CALL *PFN_clGetDeviceInfo)(cl_device_id, cl_device_info, size_t, void *, size_t *);
typedef cl_context (CL_API_CALL *PFN_clCreateContext)(const cl_context_properties *, cl_uint, const cl_device_id *, void (CL_API_CALL *)(const char *, const void *, size_t, void *), void *, cl_int *);
typedef cl_command_queue (CL_API_CALL *PFN_clCreateCommandQueue)(cl_context, cl_device_id, cl_command_queue_properties, cl_int *);
typedef cl_mem (CL_API_CALL *PFN_clCreateBuffer)(cl_context, cl_mem_flags, size_t, void *, cl_int *);
typedef cl_program (CL_API_CALL *PFN_clCreateProgramWithSource)(cl_context, cl_uint, const char **, const size_t *, cl_int *);
typedef cl_int (CL_API_CALL *PFN_clBuildProgram)(cl_program, cl_uint, const cl_device_id *, const char *, void (CL_API_CALL *)(cl_program, void *), void *);
typedef cl_int (CL_API_CALL *PFN_clGetProgramBuildInfo)(cl_program, cl_device_id, cl_program_build_info, size_t, void *, size_t *);
typedef cl_kernel (CL_API_CALL *PFN_clCreateKernel)(cl_program, const char *, cl_int *);
typedef cl_int (CL_API_CALL *PFN_clGetKernelWorkGroupInfo)(cl_kernel, cl_device_id, cl_kernel_work_group_info, size_t, void *, size_t *);
typedef cl_int (CL_API_CALL *PFN_clSetKernelArg)(cl_kernel, cl_uint, size_t, const void *);
typedef cl_int (CL_API_CALL *PFN_clEnqueueNDRangeKernel)(cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *PFN_clEnqueueReadBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *PFN_clEnqueueWriteBuffer)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *);
typedef cl_int (CL_API_CALL *PFN_clFlush)(cl_command_queue);
typedef cl_int (CL_API_CALL *PFN_clFinish)(cl_command_queue);
typedef cl_int (CL_API_CALL *PFN_clGetEventProfilingInfo)(cl_event, cl_profiling_info, size_t, void *, size_t *);
typedef cl_int (CL_API_CALL *PFN_clReleaseEvent)(cl_event);
typedef cl_int (CL_API_CALL *PFN_clReleaseMemObject)(cl_mem);
typedef cl_int (CL_API_CALL *PFN_clReleaseKernel)(cl_kernel);
typedef cl_int (CL_API_CALL *PFN_clReleaseProgram)(cl_program);
typedef cl_int (CL_API_CALL *PFN_clReleaseCommandQueue)(cl_command_queue);
typedef cl_int (CL_API_CALL *PFN_clReleaseContext)(cl_context);

typedef struct {
    int loaded;
    PFN_clGetPlatformIDs          clGetPlatformIDs;
    PFN_clGetPlatformInfo         clGetPlatformInfo;
    PFN_clGetDeviceIDs            clGetDeviceIDs;
    PFN_clGetDeviceInfo           clGetDeviceInfo;
    PFN_clCreateContext           clCreateContext;
    PFN_clCreateCommandQueue      clCreateCommandQueue;
    PFN_clCreateBuffer            clCreateBuffer;
    PFN_clCreateProgramWithSource clCreateProgramWithSource;
    PFN_clBuildProgram            clBuildProgram;
    PFN_clGetProgramBuildInfo     clGetProgramBuildInfo;
    PFN_clCreateKernel            clCreateKernel;
    PFN_clGetKernelWorkGroupInfo  clGetKernelWorkGroupInfo;
    PFN_clSetKernelArg            clSetKernelArg;
    PFN_clEnqueueNDRangeKernel    clEnqueueNDRangeKernel;
    PFN_clEnqueueReadBuffer       clEnqueueReadBuffer;
    PFN_clEnqueueWriteBuffer      clEnqueueWriteBuffer;
    PFN_clFlush                   clFlush;
    PFN_clFinish                  clFinish;
    PFN_clGetEventProfilingInfo   clGetEventProfilingInfo;
    PFN_clReleaseEvent            clReleaseEvent;
    PFN_clReleaseMemObject        clReleaseMemObject;
    PFN_clReleaseKernel           clReleaseKernel;
    PFN_clReleaseProgram          clReleaseProgram;
    PFN_clReleaseCommandQueue     clReleaseCommandQueue;
    PFN_clReleaseContext          clReleaseContext;
} OclApi;

static OclApi g_cl;

static int load_opencl_api(void) {
    if (g_cl.loaded != 0) return (g_cl.loaded == 1) ? 0 : -1;

#ifdef _WIN32
    HMODULE h = LoadLibraryA("OpenCL.dll");
    if (!h) { g_cl.loaded = -1; return -1; }
#define LOAD_SYM(name) do { \
    g_cl.name = (PFN_##name)(void *)GetProcAddress(h, #name); \
    if (!g_cl.name) { g_cl.loaded = -1; return -1; } \
} while (0)
#define LOAD_OPT(name) do { \
    g_cl.name = (PFN_##name)(void *)GetProcAddress(h, #name); \
} while (0)
#else
    void *h = dlopen("libOpenCL.so.1", RTLD_LAZY);
    if (!h) h = dlopen("libOpenCL.so", RTLD_LAZY);
    if (!h) { g_cl.loaded = -1; return -1; }
#define LOAD_SYM(name) do { \
    g_cl.name = (PFN_##name)dlsym(h, #name); \
    if (!g_cl.name) { g_cl.loaded = -1; return -1; } \
} while (0)
#define LOAD_OPT(name) do { \
    g_cl.name = (PFN_##name)dlsym(h, #name); \
} while (0)
#endif

    LOAD_SYM(clGetPlatformIDs);
    LOAD_SYM(clGetPlatformInfo);
    LOAD_SYM(clGetDeviceIDs);
    LOAD_SYM(clGetDeviceInfo);
    LOAD_SYM(clCreateContext);
    LOAD_SYM(clCreateCommandQueue);
    LOAD_SYM(clCreateBuffer);
    LOAD_SYM(clCreateProgramWithSource);
    LOAD_SYM(clBuildProgram);
    LOAD_SYM(clGetProgramBuildInfo);
    LOAD_SYM(clCreateKernel);
    LOAD_SYM(clGetKernelWorkGroupInfo);
    LOAD_SYM(clSetKernelArg);
    LOAD_SYM(clEnqueueNDRangeKernel);
    LOAD_SYM(clEnqueueReadBuffer);
    LOAD_SYM(clEnqueueWriteBuffer);
    LOAD_SYM(clFlush);
    LOAD_SYM(clFinish);
    LOAD_OPT(clGetEventProfilingInfo);
    LOAD_OPT(clReleaseEvent);
    LOAD_SYM(clReleaseMemObject);
    LOAD_SYM(clReleaseKernel);
    LOAD_SYM(clReleaseProgram);
    LOAD_SYM(clReleaseCommandQueue);
    LOAD_SYM(clReleaseContext);
#undef LOAD_SYM
#undef LOAD_OPT

    g_cl.loaded = 1;
    return 0;
}

/* ============================================================================
 * УПРАВЛЕНИЕ ОТМЕНОЙ (CTRL+C)
 * ============================================================================ */
static volatile int g_gpu_cancel = 0;

EXPORT void gpu_tail_request_cancel_c(void) {
    __atomic_store_n(&g_gpu_cancel, 1, __ATOMIC_SEQ_CST);
}

EXPORT void gpu_tail_reset_cancel_c(void) {
    __atomic_store_n(&g_gpu_cancel, 0, __ATOMIC_SEQ_CST);
}

static inline int gpu_is_cancelled(void) {
    return __atomic_load_n(&g_gpu_cancel, __ATOMIC_RELAXED) != 0;
}

/* ============================================================================
 * 128-БИТНАЯ АРИФМЕТИКА И ПРЕДВЫЧИСЛЕНИЕ ТАБЛИЦ НА ХОСТЕ
 * ============================================================================ */
typedef unsigned __int128 u128;

static inline u128 u128_make(uint64_t hi, uint64_t lo) {
    return ((u128)hi << 64) | (u128)lo;
}

static const uint8_t C30_LUT[30] = {
    0,  1, 0, 0, 0, 0, 0, 13, 0, 0,
    0, 11, 0, 7, 0, 0, 0, 23, 0, 19,
    0,  0, 0, 17, 0, 0, 0, 0, 0, 29
};

/* Предвычисленный шаблон для {7, 11, 13, 17, 19}: 7*11*13*17*19 = 323 323 байта */
#define TPL_LEN 323323ULL

/* Компактная структура малого корня (24 байта; для <= 8192 всего ~24 КиБ в L2) */
typedef struct __attribute__((aligned(8))) {
    uint32_t q;
    float    inv_qf;
    uint32_t ninv;
    uint32_t d2;
    uint32_t d4;
    uint32_t d6;
} SmRootGpu;

typedef struct __attribute__((aligned(32))) {
    uint64_t q_mid; /* floor(B / p_mid) */
    uint64_t f_mid; /* floor(((B % p_mid) << SH) / p_mid) */
    uint64_t S1;    /* floor((B << SH) / p_mid^2) */
    uint64_t S2;    /* floor((B << (SH + 64)) / p_mid^3) — только для SH=24 */
} TaylorSegGpu;

typedef struct __attribute__((aligned(16))) {
    uint64_t waves;
    uint64_t short_w;
    uint64_t act_long;
    uint64_t sleep_r;
} WgStatsGpu;

static uint64_t *build_root_primes_host(uint64_t max_p, uint64_t *out_n_rp) {
    uint64_t root_p = (uint64_t)sqrt((double)max_p);
    while ((root_p + 1ULL) * (root_p + 1ULL) <= max_p) root_p++;
    while (root_p * root_p > max_p) root_p--;

    uint8_t *sieve = (uint8_t *)malloc((size_t)(root_p + 1ULL));
    if (!sieve) return NULL;
    memset(sieve, 1, (size_t)(root_p + 1ULL));
    sieve[0] = 0;
    if (root_p >= 1ULL) sieve[1] = 0;

    uint64_t r_lim = (uint64_t)sqrt((double)root_p);
    for (uint64_t i = 2ULL; i <= r_lim; i++) {
        if (sieve[i]) {
            for (uint64_t j = i * i; j <= root_p; j += i) {
                sieve[j] = 0;
            }
        }
    }

    uint64_t cnt = 0ULL;
    for (uint64_t i = 3ULL; i <= root_p; i += 2ULL) {
        if (sieve[i]) cnt++;
    }
    uint64_t *rp = (uint64_t *)malloc((size_t)(cnt > 0ULL ? cnt : 1ULL) * sizeof(uint64_t));
    if (!rp) {
        free(sieve);
        return NULL;
    }
    uint64_t idx = 0ULL;
    for (uint64_t i = 3ULL; i <= root_p; i += 2ULL) {
        if (sieve[i]) rp[idx++] = i;
    }
    free(sieve);
    *out_n_rp = cnt;
    return rp;
}

static uint8_t *build_mod30_template_host(uint64_t pad_bytes) {
    uint8_t *tpl = (uint8_t *)malloc((size_t)(TPL_LEN + pad_bytes));
    if (!tpl) return NULL;
    memset(tpl, 0xFF, (size_t)TPL_LEN);

    static const uint64_t TPL_P[5] = { 7ULL, 11ULL, 13ULL, 17ULL, 19ULL };
    for (int pi = 0; pi < 5; pi++) {
        uint64_t q    = TPL_P[pi];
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

        for (uint64_t j = j0; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x01U;
        for (uint64_t j = j1; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x02U;
        for (uint64_t j = j2; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x04U;
        for (uint64_t j = j3; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x08U;
        for (uint64_t j = j4; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x10U;
        for (uint64_t j = j5; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x20U;
        for (uint64_t j = j6; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x40U;
        for (uint64_t j = j7; j < TPL_LEN; j += q) tpl[j] &= (uint8_t)~0x80U;
    }

    uint64_t copied = 0ULL;
    while (copied < pad_bytes) {
        uint64_t chunk = (pad_bytes - copied < TPL_LEN) ? (pad_bytes - copied) : TPL_LEN;
        memcpy(tpl + TPL_LEN + copied, tpl, (size_t)chunk);
        copied += chunk;
    }
    return tpl;
}

static inline uint64_t compute_taylor_s2_sh24(u128 cur_b, uint64_t p_mid) {
    u128 pm   = (u128)p_mid;
    u128 num1 = cur_b << 24;
    u128 q1   = num1 / pm;
    u128 r1   = num1 - q1 * pm;
    u128 num2 = (q1 << 32) + ((r1 << 32) / pm);
    u128 q2   = num2 / pm;
    u128 r2   = num2 - q2 * pm;
    u128 num3 = (q2 << 32) + ((r2 << 32) / pm);
    return (uint64_t)(num3 / pm);
}

/* ============================================================================
 * OPENCL C 1.2 ЯДРА (НЕБЛОКИРУЮЩИЙ RED.E.AND В K1/K2 + 1 ПОТОК = 1 КОРЕНЬ В K2)
 * ============================================================================ */
static const char *OPENCL_KERNEL_SRC =
"#define TPL_LEN 323323U\n"
"#define INV_TPL_F (3.092882349848294e-6f)\n"
"#define SLICE_BYTES (SEG_BYTES / WG_SIZE)\n"
"\n"
"__constant ulong R30_CL[8] = { 1UL, 7UL, 11UL, 13UL, 17UL, 19UL, 23UL, 29UL };\n"
"__constant uchar INV_U8_CL[8] = {\n"
"    (uchar)~0x01U, (uchar)~0x02U, (uchar)~0x04U, (uchar)~0x08U,\n"
"    (uchar)~0x10U, (uchar)~0x20U, (uchar)~0x40U, (uchar)~0x80U\n"
"};\n"
"__constant uchar C30_U8[30] = {\n"
"    0,  1, 0, 0, 0, 0, 0, 13, 0, 0,\n"
"    0, 11, 0, 7, 0, 0, 0, 23, 0, 19,\n"
"    0,  0, 0, 17, 0, 0, 0, 0, 0, 29\n"
"};\n"
"__constant ulong C30_BIT8[8] = { 1UL, 13UL, 11UL, 7UL, 23UL, 19UL, 17UL, 29UL };\n"
"__constant char MOD30_BIT_CL[30] = {\n"
"    -1,  0, -1, -1, -1, -1, -1,  1, -1, -1,\n"
"    -1,  2, -1,  3, -1, -1, -1,  4, -1,  5,\n"
"    -1, -1, -1,  6, -1, -1, -1, -1, -1,  7\n"
"};\n"
"__constant uchar BIT64_OFF30[64] = {\n"
"      1,   7,  11,  13,  17,  19,  23,  29,\n"
"     31,  37,  41,  43,  47,  49,  53,  59,\n"
"     61,  67,  71,  73,  77,  79,  83,  89,\n"
"     91,  97, 101, 103, 107, 109, 113, 119,\n"
"    121, 127, 131, 133, 137, 139, 143, 149,\n"
"    151, 157, 161, 163, 167, 169, 173, 179,\n"
"    181, 187, 191, 193, 197, 199, 203, 209,\n"
"    211, 217, 221, 223, 227, 229, 233, 239\n"
"};\n"
"\n"
"typedef struct {\n"
"    uint  q;\n"
"    float inv_qf;\n"
"    uint  ninv;\n"
"    uint  d2;\n"
"    uint  d4;\n"
"    uint  d6;\n"
"} SmRootGpu;\n"
"\n"
"typedef struct {\n"
"    ulong q_mid;\n"
"    ulong f_mid;\n"
"    ulong S1;\n"
"    ulong S2;\n"
"} TaylorSegGpu;\n"
"\n"
"typedef struct {\n"
"    ulong waves;\n"
"    ulong short_w;\n"
"    ulong act_long;\n"
"    ulong sleep_r;\n"
"} WgStatsGpu;\n"
"\n"
"/* Точный бесцикловый 32-битный остаток b % q для b < 2^44, q < 2^25 */\n"
"inline uint fast_mod_b44_u32(ulong b, uint q, float inv_qf) {\n"
"    ulong q1 = (ulong)((float)b * inv_qf);\n"
"    int   r1 = (int)((uint)b - (uint)q1 * q);\n"
"    int   q2 = (int)((float)r1 * inv_qf);\n"
"    int   r2 = r1 - q2 * (int)q;\n"
"    if (r2 < 0) r2 += (int)q;\n"
"    else if (r2 >= (int)q) r2 -= (int)q;\n"
"    return (uint)r2;\n"
"}\n"
"\n"
"/* Прямой неблокирующий atomic_and без pre-check (RED.E.AND в L2, 0 циклов ожидания LDG!) */\n"
"inline void clear_local_bit_fast(__local volatile uint *seg_u32, uint byte_pos, uint bit_val) {\n"
"    uint mask = ~(bit_val << ((byte_pos & 3U) << 3));\n"
"    atomic_and(&seg_u32[byte_pos >> 2], mask);\n"
"}\n"
"\n"
"inline void clear_local_byte_mask(__local volatile uint *seg_u32, uint byte_pos, uint keep_mask) {\n"
"    uint w_idx = byte_pos >> 2;\n"
"    uint sh    = (byte_pos & 3U) << 3;\n"
"    uint mask  = ~((~keep_mask & 0xFFU) << sh);\n"
"    atomic_and(&seg_u32[w_idx], mask);\n"
"}\n"
"\n"
"inline void clear_global_bit_fast(__global volatile uint *sieve_u32, uint byte_pos, uint bit_val) {\n"
"    uint mask = ~(bit_val << ((byte_pos & 3U) << 3));\n"
"    atomic_and(&sieve_u32[byte_pos >> 2], mask);\n"
"}\n"
"\n"
"/* ==========================================================================\n"
" * ЯДРО K1: Быстрое локальное просеивание (23 <= q <= SEG_BYTES / 4)\n"
" *   Фаза 1 (q <= 64, 11 самых плотных корней): 100% без атомиков\n"
" *   Фаза 2 (64 < q <= 8192, ~1009 корней = 4 итерации на WG): прямой atomic_and\n"
" * ========================================================================== */\n"
"__kernel void sieve_small_local_k(\n"
"    __global uint *d_sieve,\n"
"    __global const uchar *d_tpl,\n"
"    __global const SmRootGpu *d_sm,\n"
"    uint n_lf,\n"
"    uint n_sm,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    ulong p_lo,\n"
"    ulong p_hi\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    if (seg_id >= total_segs) return;\n"
"\n"
"    uint lid = (uint)get_local_id(0);\n"
"    __local uint seg[SEG_WORDS];\n"
"#if USE_LOCKFREE_K1\n"
"    __local ushort lf_q[16];\n"
"    __local float  lf_inv[16];\n"
"    __local ushort lf_j[128];\n"
"#endif\n"
"\n"
"    ulong seg_b = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"    uint tpl_off = fast_mod_b44_u32(seg_b, TPL_LEN, INV_TPL_F);\n"
"    __global const uchar *tpl_src = d_tpl + tpl_off;\n"
"\n"
"    for (uint w = lid; w < SEG_WORDS; w += (uint)WG_SIZE) {\n"
"        uint off = w << 2;\n"
"        uint v = (uint)tpl_src[off] |\n"
"                 ((uint)tpl_src[off + 1U] << 8) |\n"
"                 ((uint)tpl_src[off + 2U] << 16) |\n"
"                 ((uint)tpl_src[off + 3U] << 24);\n"
"        seg[w] = v;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    uint sm_start = 0U;\n"
"#if USE_LOCKFREE_K1\n"
"    if (n_lf > 0U && n_lf <= 16U) {\n"
"        if (lid < n_lf) {\n"
"            SmRootGpu r = d_sm[lid];\n"
"            uint q   = r.q;\n"
"            uint rem = fast_mod_b44_u32(seg_b, q, r.inv_qf);\n"
"            uint u0  = (rem == 0U) ? 0U : (q - rem);\n"
"            uint j0 = u0 + r.ninv; if (j0 >= q) j0 -= q;\n"
"            uint j1 = j0 + r.d6;   if (j1 >= q) j1 -= q;\n"
"            uint j2 = j1 + r.d4;   if (j2 >= q) j2 -= q;\n"
"            uint j3 = j2 + r.d2;   if (j3 >= q) j3 -= q;\n"
"            uint j4 = j3 + r.d4;   if (j4 >= q) j4 -= q;\n"
"            uint j5 = j4 + r.d2;   if (j5 >= q) j5 -= q;\n"
"            uint j6 = j5 + r.d4;   if (j6 >= q) j6 -= q;\n"
"            uint j7 = j6 + r.d6;   if (j7 >= q) j7 -= q;\n"
"            lf_q[lid]   = (ushort)q;\n"
"            lf_inv[lid] = r.inv_qf;\n"
"            uint base8  = lid << 3;\n"
"            lf_j[base8 + 0U] = (ushort)j0; lf_j[base8 + 1U] = (ushort)j1;\n"
"            lf_j[base8 + 2U] = (ushort)j2; lf_j[base8 + 3U] = (ushort)j3;\n"
"            lf_j[base8 + 4U] = (ushort)j4; lf_j[base8 + 5U] = (ushort)j5;\n"
"            lf_j[base8 + 6U] = (ushort)j6; lf_j[base8 + 7U] = (ushort)j7;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"        __local uchar *seg_u8 = (__local uchar *)seg;\n"
"        uint my_start = lid * (uint)SLICE_BYTES;\n"
"        uint my_end   = my_start + (uint)SLICE_BYTES;\n"
"\n"
"        for (uint k = 0U; k < n_lf; k++) {\n"
"            uint  q      = (uint)lf_q[k];\n"
"            float inv_qf = lf_inv[k];\n"
"            uint  base8  = k << 3;\n"
"            for (uint r = 0U; r < 8U; r++) {\n"
"                uint j = (uint)lf_j[base8 + r];\n"
"                if (j < my_start) {\n"
"                    uint diff  = my_start - j;\n"
"                    uint steps = (uint)((float)diff * inv_qf);\n"
"                    j += steps * q;\n"
"                    if (j < my_start) j += q;\n"
"                }\n"
"                uchar imask = INV_U8_CL[r];\n"
"                for (; j < my_end; j += q) {\n"
"                    seg_u8[j] &= imask;\n"
"                }\n"
"            }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        sm_start = n_lf;\n"
"    }\n"
"#endif\n"
"\n"
"    __local volatile uint *seg_v = (__local volatile uint *)seg;\n"
"    for (uint i = sm_start + lid; i < n_sm; i += (uint)WG_SIZE) {\n"
"        SmRootGpu r = d_sm[i];\n"
"        uint q   = r.q;\n"
"        uint rem = fast_mod_b44_u32(seg_b, q, r.inv_qf);\n"
"        uint u0  = (rem == 0U) ? 0U : (q - rem);\n"
"\n"
"        uint j0 = u0 + r.ninv; if (j0 >= q) j0 -= q;\n"
"        uint j1 = j0 + r.d6;   if (j1 >= q) j1 -= q;\n"
"        uint j2 = j1 + r.d4;   if (j2 >= q) j2 -= q;\n"
"        uint j3 = j2 + r.d2;   if (j3 >= q) j3 -= q;\n"
"        uint j4 = j3 + r.d4;   if (j4 >= q) j4 -= q;\n"
"        uint j5 = j4 + r.d2;   if (j5 >= q) j5 -= q;\n"
"        uint j6 = j5 + r.d4;   if (j6 >= q) j6 -= q;\n"
"        uint j7 = j6 + r.d6;   if (j7 >= q) j7 -= q;\n"
"\n"
"        for (uint j = j0; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x01U);\n"
"        for (uint j = j1; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x02U);\n"
"        for (uint j = j2; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x04U);\n"
"        for (uint j = j3; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x08U);\n"
"        for (uint j = j4; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x10U);\n"
"        for (uint j = j5; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x20U);\n"
"        for (uint j = j6; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x40U);\n"
"        for (uint j = j7; j < SEG_BYTES; j += q) clear_local_bit_fast(seg_v, j, 0x80U);\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    if (lid == 0U) {\n"
"        ulong b_first = p_lo / 30UL;\n"
"        ulong b_last  = p_hi / 30UL;\n"
"        if (b_first >= seg_b && b_first < seg_b + (ulong)SEG_BYTES) {\n"
"            uint pos = (uint)(b_first - seg_b);\n"
"            ulong bx = b_first * 30UL;\n"
"            uint m = 0xFFU;\n"
"            for (uint r = 0U; r < 8U; r++) {\n"
"                if (bx + R30_CL[r] < p_lo) m &= ~(1U << r);\n"
"            }\n"
"            clear_local_byte_mask(seg_v, pos, m);\n"
"        }\n"
"        if (b_last >= seg_b && b_last < seg_b + (ulong)SEG_BYTES) {\n"
"            uint pos = (uint)(b_last - seg_b);\n"
"            ulong bx = b_last * 30UL;\n"
"            uint m = 0xFFU;\n"
"            for (uint r = 0U; r < 8U; r++) {\n"
"                if (bx + R30_CL[r] > p_hi) m &= ~(1U << r);\n"
"            }\n"
"            clear_local_byte_mask(seg_v, pos, m);\n"
"        }\n"
"        if (b_last < seg_b + (ulong)SEG_BYTES) {\n"
"            uint start_zero = (b_last < seg_b) ? 0U : ((uint)(b_last - seg_b) + 1U);\n"
"            for (uint pos = start_zero; pos < SEG_BYTES; pos++) {\n"
"                clear_local_byte_mask(seg_v, pos, 0x00U);\n"
"            }\n"
"        }\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    __global uint *dst = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"    for (uint w = lid; w < SEG_WORDS; w += (uint)WG_SIZE) {\n"
"        dst[w] = seg[w];\n"
"    }\n"
"}\n"
"\n"
"/* ==========================================================================\n"
" * ЯДРО K2: 1 поток = 1 крупный корень (q > SEG_BYTES / 4) в L2-тайле!\n"
" * 16 корней упакованы в 20 байт (base_q + 16 x uchar half_off = 1.25 Б/корень:\n"
" * ~95 КиБ на 10^24, ~473 КиБ на 10^27 -> 100% L2-резидентно), 0 % 30U, RED.E.AND!\n"
" * ========================================================================== */\n"
"__kernel void sieve_large_l2_ra16_k(\n"
"    __global volatile uint *d_sieve,\n"
"    __global const uint *d_lg_base,\n"
"    __global const uchar *d_lg_off,\n"
"    uint n_lanes,\n"
"    ulong tile_b0,\n"
"    uint tile_bytes\n"
") {\n"
"    uint gid = (uint)get_global_id(0);\n"
"    if (gid >= n_lanes) return;\n"
"\n"
"    uint lane = gid & 15U;\n"
"    uint ho   = (uint)d_lg_off[gid];\n"
"    if (lane != 0U && ho == 255U) return;\n"
"\n"
"    uint  q      = d_lg_base[gid >> 4] + (ho << 1);\n"
"    float inv_qf = native_recip((float)q);\n"
"    uint  rem    = fast_mod_b44_u32(tile_b0, q, inv_qf);\n"
"    uint  u0     = (rem == 0U) ? 0U : (q - rem);\n"
"\n"
"    uint q30  = mul_hi(q, 0x88888889U) >> 4;\n"
"    uint c30  = (uint)C30_U8[q - q30 * 30U];\n"
"    uint ninv = ((c30 * q - 1U) >> 1) * 0xEEEEEEEFU;\n"
"    uint d2   = ninv << 1; if (d2 >= q) d2 -= q;\n"
"    uint d4   = d2 << 1;   if (d4 >= q) d4 -= q;\n"
"    uint d6   = d4 + d2;   if (d6 >= q) d6 -= q;\n"
"\n"
"    uint j0 = u0 + ninv; if (j0 >= q) j0 -= q;\n"
"    uint j1 = j0 + d6;   if (j1 >= q) j1 -= q;\n"
"    uint j2 = j1 + d4;   if (j2 >= q) j2 -= q;\n"
"    uint j3 = j2 + d2;   if (j3 >= q) j3 -= q;\n"
"    uint j4 = j3 + d4;   if (j4 >= q) j4 -= q;\n"
"    uint j5 = j4 + d2;   if (j5 >= q) j5 -= q;\n"
"    uint j6 = j5 + d4;   if (j6 >= q) j6 -= q;\n"
"    uint j7 = j6 + d6;   if (j7 >= q) j7 -= q;\n"
"\n"
"    for (uint j = j0; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x01U);\n"
"    for (uint j = j1; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x02U);\n"
"    for (uint j = j2; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x04U);\n"
"    for (uint j = j3; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x08U);\n"
"    for (uint j = j4; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x10U);\n"
"    for (uint j = j5; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x20U);\n"
"    for (uint j = j6; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x40U);\n"
"    for (uint j = j7; j < tile_bytes; j += q) clear_global_bit_fast(d_sieve, j, 0x80U);\n"
"}\n"
"\n"
"/* Безбарьерная запись попаданий в локальный буфер wg_hits (резерв -> d_hits при переполнении) */\n"
"#define EMIT_8_RAYS_LOCAL(pk, bit8, rem, bl, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act, l_slp) do { \\\n"
"    ulong u0   = (rem == 0UL) ? 0UL : ((pk) - rem); \\\n"
"    ulong c30  = C30_BIT8[(bit8)]; \\\n"
"    ulong ninv = ((c30 * (pk) - 1UL) >> 1) * 0xEEEEEEEEEEEEEEEFUL; \\\n"
"    ulong d2 = ninv << 1; if (d2 >= (pk)) d2 -= (pk); \\\n"
"    ulong d4 = d2 << 1;   if (d4 >= (pk)) d4 -= (pk); \\\n"
"    ulong d6 = d4 + d2;   if (d6 >= (pk)) d6 -= (pk); \\\n"
"    ulong j0 = u0 + ninv; if (j0 >= (pk)) j0 -= (pk); \\\n"
"    ulong j1 = j0 + d6;   if (j1 >= (pk)) j1 -= (pk); \\\n"
"    ulong j2 = j1 + d4;   if (j2 >= (pk)) j2 -= (pk); \\\n"
"    ulong j3 = j2 + d2;   if (j3 >= (pk)) j3 -= (pk); \\\n"
"    ulong s2 = u0 << 1;   if (s2 >= (pk)) s2 -= (pk); \\\n"
"    ulong sym = (s2 == 0UL) ? ((pk) - 1UL) : (s2 - 1UL); \\\n"
"    ulong j4 = (sym >= j3) ? (sym - j3) : ((pk) + sym - j3); \\\n"
"    ulong j5 = (sym >= j2) ? (sym - j2) : ((pk) + sym - j2); \\\n"
"    ulong j6 = (sym >= j1) ? (sym - j1) : ((pk) + sym - j1); \\\n"
"    ulong j7 = (sym >= j0) ? (sym - j0) : ((pk) + sym - j0); \\\n"
"    ulong any_hit = ((j0 - (bl)) | (j1 - (bl)) | (j2 - (bl)) | (j3 - (bl)) | \\\n"
"                     (j4 - (bl)) | (j5 - (bl)) | (j6 - (bl)) | (j7 - (bl))) >> 63; \\\n"
"    if (any_hit == 0UL) { \\\n"
"        (l_slp) += 8UL; \\\n"
"    } else { \\\n"
"        ulong tmp[8]; \\\n"
"        uint hits = 0U; \\\n"
"        if (j0 < (bl)) tmp[hits++] = (j0 << 3) | 0UL; \\\n"
"        if (j1 < (bl)) tmp[hits++] = (j1 << 3) | 1UL; \\\n"
"        if (j2 < (bl)) tmp[hits++] = (j2 << 3) | 2UL; \\\n"
"        if (j3 < (bl)) tmp[hits++] = (j3 << 3) | 3UL; \\\n"
"        if (j4 < (bl)) tmp[hits++] = (j4 << 3) | 4UL; \\\n"
"        if (j5 < (bl)) tmp[hits++] = (j5 << 3) | 5UL; \\\n"
"        if (j6 < (bl)) tmp[hits++] = (j6 << 3) | 6UL; \\\n"
"        if (j7 < (bl)) tmp[hits++] = (j7 << 3) | 7UL; \\\n"
"        (l_act) += (ulong)hits; \\\n"
"        (l_slp) += (ulong)(8U - hits); \\\n"
"        uint lpos = atomic_add(&(wg_cnt), hits); \\\n"
"        uint take_loc = (lpos < (uint)WG_HIT_CAP) ? min(hits, (uint)WG_HIT_CAP - lpos) : 0U; \\\n"
"        for (uint k = 0U; k < take_loc; k++) { \\\n"
"            (wg_hits)[lpos + k] = tmp[k]; \\\n"
"        } \\\n"
"        uint rem_glob = hits - take_loc; \\\n"
"        if (rem_glob > 0U) { \\\n"
"            uint gb = atomic_add((d_hit_cnt), rem_glob); \\\n"
"            if (gb + rem_glob <= (max_hits)) { \\\n"
"                for (uint k = 0U; k < rem_glob; k++) { \\\n"
"                    (d_hits)[gb + k] = tmp[take_loc + k]; \\\n"
"                } \\\n"
"            } \\\n"
"        } \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"#define FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp) do { \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    uint _cur_c = (wg_cnt); \\\n"
"    if (_cur_c > 0U) { \\\n"
"        uint _clmp = (_cur_c <= (uint)WG_HIT_CAP) ? _cur_c : (uint)WG_HIT_CAP; \\\n"
"        if ((lid) == 0U) { \\\n"
"            (wg_gbase) = atomic_add((d_hit_cnt), _clmp); \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        uint _gb = (wg_gbase); \\\n"
"        if (_gb + _clmp <= (max_hits)) { \\\n"
"            for (uint _idx = (lid); _idx < _clmp; _idx += (uint)WG_SIZE) { \\\n"
"                (d_hits)[_gb + _idx] = (wg_hits)[_idx]; \\\n"
"            } \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    (wg_hits)[(lid)] = (l_waves); \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    for (uint _off = (uint)WG_SIZE >> 1; _off > 0U; _off >>= 1) { \\\n"
"        if ((lid) < _off) (wg_hits)[(lid)] += (wg_hits)[(lid) + _off]; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    ulong _tot_w = (wg_hits)[0]; \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    (wg_hits)[(lid)] = (l_act); \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    for (uint _off = (uint)WG_SIZE >> 1; _off > 0U; _off >>= 1) { \\\n"
"        if ((lid) < _off) (wg_hits)[(lid)] += (wg_hits)[(lid) + _off]; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    ulong _tot_a = (wg_hits)[0]; \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    (wg_hits)[(lid)] = (l_slp); \\\n"
"    barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    for (uint _off = (uint)WG_SIZE >> 1; _off > 0U; _off >>= 1) { \\\n"
"        if ((lid) < _off) (wg_hits)[(lid)] += (wg_hits)[(lid) + _off]; \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    if ((lid) == 0U && (valid_seg)) { \\\n"
"        (d_wg_stats)[(seg_base_idx) + (seg_id)].waves    = _tot_w; \\\n"
"        (d_wg_stats)[(seg_base_idx) + (seg_id)].short_w  = 0UL; \\\n"
"        (d_wg_stats)[(seg_base_idx) + (seg_id)].act_long = _tot_a; \\\n"
"        (d_wg_stats)[(seg_base_idx) + (seg_id)].sleep_r  = (wg_hits)[0]; \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"/* ==========================================================================\n"
" * ЯДРО K3a: Линейный Тейлор (SH = 32) — 0 барьеров в цикле, 4 КиБ LDS\n"
" * ========================================================================== */\n"
"__kernel void eval_rays_taylor_lin_k(\n"
"    __global const uint *d_sieve,\n"
"    __global const TaylorSegGpu *d_taylor,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    uint seg_base_idx,\n"
"    ulong cur_b_lo,\n"
"    ulong bl,\n"
"    __global ulong *d_hits,\n"
"    __global volatile uint *d_hit_cnt,\n"
"    uint max_hits,\n"
"    __global WgStatsGpu *d_wg_stats\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    uint lid    = (uint)get_local_id(0);\n"
"\n"
"    __local ulong wg_hits[WG_HIT_CAP];\n"
"    __local volatile uint wg_cnt;\n"
"    __local uint wg_gbase;\n"
"    if (lid == 0U) wg_cnt = 0U;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    ulong l_waves = 0UL, l_act = 0UL, l_slp = 0UL;\n"
"    int valid_seg = (seg_id < total_segs) ? 1 : 0;\n"
"    if (valid_seg) {\n"
"        TaylorSegGpu ts = d_taylor[seg_base_idx + seg_id];\n"
"        ulong seg_b   = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"        ulong seg_x0  = seg_b * 30UL;\n"
"        ulong p_mid   = seg_x0 + 15UL * (ulong)SEG_BYTES;\n"
"        __global const uint *src = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"\n"
"        for (uint w2 = lid; w2 < (SEG_WORDS >> 1); w2 += (uint)WG_SIZE) {\n"
"            uint w_lo = src[w2 << 1];\n"
"            uint w_hi = src[(w2 << 1) + 1U];\n"
"            ulong base_x = seg_x0 + (ulong)w2 * 240UL;\n"
"\n"
"            while (w_lo != 0U) {\n"
"                uint bit = (uint)ctz(w_lo);\n"
"                w_lo &= (w_lo - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit];\n"
"                l_waves++;\n"
"\n"
"                long d   = (long)(pk - p_mid);\n"
"                long num = (long)ts.f_mid - d * (long)ts.S1;\n"
"                ulong qk = (ulong)((long)ts.q_mid + (num >> 32));\n"
"                long rk  = (long)(cur_b_lo - qk * pk);\n"
"                if (rk < 0L) rk += (long)pk;\n"
"                else if ((ulong)rk >= pk) rk -= (long)pk;\n"
"                ulong rem = (ulong)rk;\n"
"\n"
"                EMIT_8_RAYS_LOCAL(pk, bit & 7U, rem, bl, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act, l_slp);\n"
"            }\n"
"            while (w_hi != 0U) {\n"
"                uint bit = (uint)ctz(w_hi);\n"
"                w_hi &= (w_hi - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit + 32U];\n"
"                l_waves++;\n"
"\n"
"                long d   = (long)(pk - p_mid);\n"
"                long num = (long)ts.f_mid - d * (long)ts.S1;\n"
"                ulong qk = (ulong)((long)ts.q_mid + (num >> 32));\n"
"                long rk  = (long)(cur_b_lo - qk * pk);\n"
"                if (rk < 0L) rk += (long)pk;\n"
"                else if ((ulong)rk >= pk) rk -= (long)pk;\n"
"                ulong rem = (ulong)rk;\n"
"\n"
"                EMIT_8_RAYS_LOCAL(pk, bit & 7U, rem, bl, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act, l_slp);\n"
"            }\n"
"        }\n"
"    }\n"
"    FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp);\n"
"}\n"
"\n"
"/* ==========================================================================\n"
" * ЯДРО K3b: Квадратичный Тейлор (SH = 24) — 0 барьеров в цикле, 4 КиБ LDS\n"
" * ========================================================================== */\n"
"__kernel void eval_rays_taylor_quad_k(\n"
"    __global const uint *d_sieve,\n"
"    __global const TaylorSegGpu *d_taylor,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    uint seg_base_idx,\n"
"    ulong cur_b_lo,\n"
"    ulong bl,\n"
"    __global ulong *d_hits,\n"
"    __global volatile uint *d_hit_cnt,\n"
"    uint max_hits,\n"
"    __global WgStatsGpu *d_wg_stats\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    uint lid    = (uint)get_local_id(0);\n"
"\n"
"    __local ulong wg_hits[WG_HIT_CAP];\n"
"    __local volatile uint wg_cnt;\n"
"    __local uint wg_gbase;\n"
"    if (lid == 0U) wg_cnt = 0U;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"\n"
"    ulong l_waves = 0UL, l_act = 0UL, l_slp = 0UL;\n"
"    int valid_seg = (seg_id < total_segs) ? 1 : 0;\n"
"    if (valid_seg) {\n"
"        TaylorSegGpu ts = d_taylor[seg_base_idx + seg_id];\n"
"        ulong seg_b   = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"        ulong seg_x0  = seg_b * 30UL;\n"
"        ulong p_mid   = seg_x0 + 15UL * (ulong)SEG_BYTES;\n"
"        __global const uint *src = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"\n"
"        for (uint w2 = lid; w2 < (SEG_WORDS >> 1); w2 += (uint)WG_SIZE) {\n"
"            uint w_lo = src[w2 << 1];\n"
"            uint w_hi = src[(w2 << 1) + 1U];\n"
"            ulong base_x = seg_x0 + (ulong)w2 * 240UL;\n"
"\n"
"            while (w_lo != 0U) {\n"
"                uint bit = (uint)ctz(w_lo);\n"
"                w_lo &= (w_lo - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit];\n"
"                l_waves++;\n"
"\n"
"                long d     = (long)(pk - p_mid);\n"
"                ulong sq_d = (ulong)(d * d);\n"
"                ulong quad = mul_hi(sq_d, ts.S2);\n"
"                long num   = (long)ts.f_mid - d * (long)ts.S1 + (long)quad;\n"
"                ulong qk   = (ulong)((long)ts.q_mid + (num >> 24));\n"
"                long rk    = (long)(cur_b_lo - qk * pk);\n"
"                if (rk < 0L) rk += (long)pk;\n"
"                else if ((ulong)rk >= pk) rk -= (long)pk;\n"
"                ulong rem = (ulong)rk;\n"
"\n"
"                EMIT_8_RAYS_LOCAL(pk, bit & 7U, rem, bl, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act, l_slp);\n"
"            }\n"
"            while (w_hi != 0U) {\n"
"                uint bit = (uint)ctz(w_hi);\n"
"                w_hi &= (w_hi - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit + 32U];\n"
"                l_waves++;\n"
"\n"
"                long d     = (long)(pk - p_mid);\n"
"                ulong sq_d = (ulong)(d * d);\n"
"                ulong quad = mul_hi(sq_d, ts.S2);\n"
"                long num   = (long)ts.f_mid - d * (long)ts.S1 + (long)quad;\n"
"                ulong qk   = (ulong)((long)ts.q_mid + (num >> 24));\n"
"                long rk    = (long)(cur_b_lo - qk * pk);\n"
"                if (rk < 0L) rk += (long)pk;\n"
"                else if ((ulong)rk >= pk) rk -= (long)pk;\n"
"                ulong rem = (ulong)rk;\n"
"\n"
"                EMIT_8_RAYS_LOCAL(pk, bit & 7U, rem, bl, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act, l_slp);\n"
"            }\n"
"        }\n"
"    }\n"
"    FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp);\n"
"}\n"
"\n"
"/* ==========================================================================\n"
" * v5.6: Ускоренные ядра K3 по теореме единственного попадания R0 < L (X0 = 30*B)\n"
" *   - Убраны C30_BIT8, neg_inv30, d2/d4/d6, j0..j7, sym, any_hit и tmp[8].\n"
" *   - Сдвинутое на хосте q_mid = floor(X0/p_mid)+1 даёт r0 = qk*pk - X0 in [1, pk].\n"
" *   - l_slp = (l_waves << 3) - l_act считается один раз после цикла.\n"
" * ========================================================================== */\n"
"#define EMIT_R0_SINGLE_LOCAL(r0, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act) do { \\\n"
"    if ((r0) < (L_span)) { \\\n"
"        if (((r0) & 1UL) != 0UL) { \\\n"
"            ulong _j   = mul_hi((r0), 0x8888888888888889UL) >> 4; \\\n"
"            int   _ray = (int)MOD30_BIT_CL[(uint)((r0) - _j * 30UL)]; \\\n"
"            if (_ray >= 0) { \\\n"
"                ulong _pk = (_j << 3) | (ulong)_ray; \\\n"
"                (l_act)++; \\\n"
"                uint _lpos = atomic_add(&(wg_cnt), 1U); \\\n"
"                if (_lpos < (uint)WG_HIT_CAP) { \\\n"
"                    (wg_hits)[_lpos] = _pk; \\\n"
"                } else { \\\n"
"                    uint _gb = atomic_add((d_hit_cnt), 1U); \\\n"
"                    if (_gb < (max_hits)) (d_hits)[_gb] = _pk; \\\n"
"                } \\\n"
"            } \\\n"
"        } \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"#define EMIT_R0_MULTI_LOCAL(pk, r0, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act) do { \\\n"
"    ulong _r = (r0); \\\n"
"    if ((_r & 1UL) == 0UL) _r += (pk); \\\n"
"    if (_r < (L_span)) { \\\n"
"        ulong _p2 = (pk) << 1; \\\n"
"        ulong _tmp[8]; \\\n"
"        uint  _hits = 0U; \\\n"
"        for (; _r < (L_span); _r += _p2) { \\\n"
"            ulong _j   = mul_hi(_r, 0x8888888888888889UL) >> 4; \\\n"
"            int   _ray = (int)MOD30_BIT_CL[(uint)(_r - _j * 30UL)]; \\\n"
"            if (_ray >= 0) _tmp[_hits++] = (_j << 3) | (ulong)_ray; \\\n"
"        } \\\n"
"        if (_hits > 0U) { \\\n"
"            (l_act) += (ulong)_hits; \\\n"
"            uint _lpos = atomic_add(&(wg_cnt), _hits); \\\n"
"            uint _take = (_lpos < (uint)WG_HIT_CAP) ? min(_hits, (uint)WG_HIT_CAP - _lpos) : 0U; \\\n"
"            for (uint _k = 0U; _k < _take; _k++) (wg_hits)[_lpos + _k] = _tmp[_k]; \\\n"
"            uint _rem = _hits - _take; \\\n"
"            if (_rem > 0U) { \\\n"
"                uint _gb = atomic_add((d_hit_cnt), _rem); \\\n"
"                if (_gb + _rem <= (max_hits)) { \\\n"
"                    for (uint _k = 0U; _k < _rem; _k++) (d_hits)[_gb + _k] = _tmp[_take + _k]; \\\n"
"                } \\\n"
"            } \\\n"
"        } \\\n"
"    } \\\n"
"} while (0)\n"
"\n"
"__kernel void eval_rays_taylor_lin_r0_k(\n"
"    __global const uint *d_sieve,\n"
"    __global const TaylorSegGpu *d_taylor,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    uint seg_base_idx,\n"
"    ulong cur_x0_lo,\n"
"    ulong L_span,\n"
"    __global ulong *d_hits,\n"
"    __global volatile uint *d_hit_cnt,\n"
"    uint max_hits,\n"
"    __global WgStatsGpu *d_wg_stats\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    uint lid    = (uint)get_local_id(0);\n"
"    __local ulong wg_hits[WG_HIT_CAP];\n"
"    __local volatile uint wg_cnt;\n"
"    __local uint wg_gbase;\n"
"    if (lid == 0U) wg_cnt = 0U;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    ulong l_waves = 0UL, l_act = 0UL;\n"
"    int valid_seg = (seg_id < total_segs) ? 1 : 0;\n"
"    if (valid_seg) {\n"
"        TaylorSegGpu ts = d_taylor[seg_base_idx + seg_id];\n"
"        ulong seg_b   = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"        ulong seg_x0  = seg_b * 30UL;\n"
"        ulong p_mid   = seg_x0 + 15UL * (ulong)SEG_BYTES;\n"
"        __global const uint *src = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"        for (uint w2 = lid; w2 < (SEG_WORDS >> 1); w2 += (uint)WG_SIZE) {\n"
"            uint w_lo = src[w2 << 1];\n"
"            uint w_hi = src[(w2 << 1) + 1U];\n"
"            ulong base_x = seg_x0 + (ulong)w2 * 240UL;\n"
"            while (w_lo != 0U) {\n"
"                uint bit = (uint)ctz(w_lo);\n"
"                w_lo &= (w_lo - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit];\n"
"                l_waves++;\n"
"                long d   = (long)(pk - p_mid);\n"
"                long num = (long)ts.f_mid - d * (long)ts.S1;\n"
"                ulong qk = (ulong)((long)ts.q_mid + (num >> 32));\n"
"                long rk  = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_SINGLE_LOCAL((ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"            while (w_hi != 0U) {\n"
"                uint bit = (uint)ctz(w_hi);\n"
"                w_hi &= (w_hi - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit + 32U];\n"
"                l_waves++;\n"
"                long d   = (long)(pk - p_mid);\n"
"                long num = (long)ts.f_mid - d * (long)ts.S1;\n"
"                ulong qk = (ulong)((long)ts.q_mid + (num >> 32));\n"
"                long rk  = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_SINGLE_LOCAL((ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"        }\n"
"    }\n"
"    ulong l_slp = (l_waves << 3) - l_act;\n"
"    FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp);\n"
"}\n"
"\n"
"__kernel void eval_rays_taylor_quad_r0_k(\n"
"    __global const uint *d_sieve,\n"
"    __global const TaylorSegGpu *d_taylor,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    uint seg_base_idx,\n"
"    ulong cur_x0_lo,\n"
"    ulong L_span,\n"
"    __global ulong *d_hits,\n"
"    __global volatile uint *d_hit_cnt,\n"
"    uint max_hits,\n"
"    __global WgStatsGpu *d_wg_stats\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    uint lid    = (uint)get_local_id(0);\n"
"    __local ulong wg_hits[WG_HIT_CAP];\n"
"    __local volatile uint wg_cnt;\n"
"    __local uint wg_gbase;\n"
"    if (lid == 0U) wg_cnt = 0U;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    ulong l_waves = 0UL, l_act = 0UL;\n"
"    int valid_seg = (seg_id < total_segs) ? 1 : 0;\n"
"    if (valid_seg) {\n"
"        TaylorSegGpu ts = d_taylor[seg_base_idx + seg_id];\n"
"        ulong seg_b   = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"        ulong seg_x0  = seg_b * 30UL;\n"
"        ulong p_mid   = seg_x0 + 15UL * (ulong)SEG_BYTES;\n"
"        __global const uint *src = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"        for (uint w2 = lid; w2 < (SEG_WORDS >> 1); w2 += (uint)WG_SIZE) {\n"
"            uint w_lo = src[w2 << 1];\n"
"            uint w_hi = src[(w2 << 1) + 1U];\n"
"            ulong base_x = seg_x0 + (ulong)w2 * 240UL;\n"
"            while (w_lo != 0U) {\n"
"                uint bit = (uint)ctz(w_lo);\n"
"                w_lo &= (w_lo - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit];\n"
"                l_waves++;\n"
"                long d     = (long)(pk - p_mid);\n"
"                ulong sq_d = (ulong)(d * d);\n"
"                ulong quad = mul_hi(sq_d, ts.S2);\n"
"                long num   = (long)ts.f_mid - d * (long)ts.S1 + (long)quad;\n"
"                ulong qk   = (ulong)((long)ts.q_mid + (num >> 24));\n"
"                long rk    = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_SINGLE_LOCAL((ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"            while (w_hi != 0U) {\n"
"                uint bit = (uint)ctz(w_hi);\n"
"                w_hi &= (w_hi - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit + 32U];\n"
"                l_waves++;\n"
"                long d     = (long)(pk - p_mid);\n"
"                ulong sq_d = (ulong)(d * d);\n"
"                ulong quad = mul_hi(sq_d, ts.S2);\n"
"                long num   = (long)ts.f_mid - d * (long)ts.S1 + (long)quad;\n"
"                ulong qk   = (ulong)((long)ts.q_mid + (num >> 24));\n"
"                long rk    = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_SINGLE_LOCAL((ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"        }\n"
"    }\n"
"    ulong l_slp = (l_waves << 3) - l_act;\n"
"    FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp);\n"
"}\n"
"\n"
"__kernel void eval_rays_taylor_lin_r0m_k(\n"
"    __global const uint *d_sieve,\n"
"    __global const TaylorSegGpu *d_taylor,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    uint seg_base_idx,\n"
"    ulong cur_x0_lo,\n"
"    ulong L_span,\n"
"    __global ulong *d_hits,\n"
"    __global volatile uint *d_hit_cnt,\n"
"    uint max_hits,\n"
"    __global WgStatsGpu *d_wg_stats\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    uint lid    = (uint)get_local_id(0);\n"
"    __local ulong wg_hits[WG_HIT_CAP];\n"
"    __local volatile uint wg_cnt;\n"
"    __local uint wg_gbase;\n"
"    if (lid == 0U) wg_cnt = 0U;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    ulong l_waves = 0UL, l_act = 0UL;\n"
"    int valid_seg = (seg_id < total_segs) ? 1 : 0;\n"
"    if (valid_seg) {\n"
"        TaylorSegGpu ts = d_taylor[seg_base_idx + seg_id];\n"
"        ulong seg_b   = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"        ulong seg_x0  = seg_b * 30UL;\n"
"        ulong p_mid   = seg_x0 + 15UL * (ulong)SEG_BYTES;\n"
"        __global const uint *src = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"        for (uint w2 = lid; w2 < (SEG_WORDS >> 1); w2 += (uint)WG_SIZE) {\n"
"            uint w_lo = src[w2 << 1];\n"
"            uint w_hi = src[(w2 << 1) + 1U];\n"
"            ulong base_x = seg_x0 + (ulong)w2 * 240UL;\n"
"            while (w_lo != 0U) {\n"
"                uint bit = (uint)ctz(w_lo);\n"
"                w_lo &= (w_lo - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit];\n"
"                l_waves++;\n"
"                long d   = (long)(pk - p_mid);\n"
"                long num = (long)ts.f_mid - d * (long)ts.S1;\n"
"                ulong qk = (ulong)((long)ts.q_mid + (num >> 32));\n"
"                long rk  = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_MULTI_LOCAL(pk, (ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"            while (w_hi != 0U) {\n"
"                uint bit = (uint)ctz(w_hi);\n"
"                w_hi &= (w_hi - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit + 32U];\n"
"                l_waves++;\n"
"                long d   = (long)(pk - p_mid);\n"
"                long num = (long)ts.f_mid - d * (long)ts.S1;\n"
"                ulong qk = (ulong)((long)ts.q_mid + (num >> 32));\n"
"                long rk  = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_MULTI_LOCAL(pk, (ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"        }\n"
"    }\n"
"    ulong l_slp = (l_waves << 3) - l_act;\n"
"    FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp);\n"
"}\n"
"\n"
"__kernel void eval_rays_taylor_quad_r0m_k(\n"
"    __global const uint *d_sieve,\n"
"    __global const TaylorSegGpu *d_taylor,\n"
"    ulong tile_b0,\n"
"    uint total_segs,\n"
"    uint seg_base_idx,\n"
"    ulong cur_x0_lo,\n"
"    ulong L_span,\n"
"    __global ulong *d_hits,\n"
"    __global volatile uint *d_hit_cnt,\n"
"    uint max_hits,\n"
"    __global WgStatsGpu *d_wg_stats\n"
") {\n"
"    uint seg_id = (uint)get_group_id(0);\n"
"    uint lid    = (uint)get_local_id(0);\n"
"    __local ulong wg_hits[WG_HIT_CAP];\n"
"    __local volatile uint wg_cnt;\n"
"    __local uint wg_gbase;\n"
"    if (lid == 0U) wg_cnt = 0U;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    ulong l_waves = 0UL, l_act = 0UL;\n"
"    int valid_seg = (seg_id < total_segs) ? 1 : 0;\n"
"    if (valid_seg) {\n"
"        TaylorSegGpu ts = d_taylor[seg_base_idx + seg_id];\n"
"        ulong seg_b   = tile_b0 + (ulong)seg_id * (ulong)SEG_BYTES;\n"
"        ulong seg_x0  = seg_b * 30UL;\n"
"        ulong p_mid   = seg_x0 + 15UL * (ulong)SEG_BYTES;\n"
"        __global const uint *src = d_sieve + (size_t)seg_id * (size_t)SEG_WORDS;\n"
"        for (uint w2 = lid; w2 < (SEG_WORDS >> 1); w2 += (uint)WG_SIZE) {\n"
"            uint w_lo = src[w2 << 1];\n"
"            uint w_hi = src[(w2 << 1) + 1U];\n"
"            ulong base_x = seg_x0 + (ulong)w2 * 240UL;\n"
"            while (w_lo != 0U) {\n"
"                uint bit = (uint)ctz(w_lo);\n"
"                w_lo &= (w_lo - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit];\n"
"                l_waves++;\n"
"                long d     = (long)(pk - p_mid);\n"
"                ulong sq_d = (ulong)(d * d);\n"
"                ulong quad = mul_hi(sq_d, ts.S2);\n"
"                long num   = (long)ts.f_mid - d * (long)ts.S1 + (long)quad;\n"
"                ulong qk   = (ulong)((long)ts.q_mid + (num >> 24));\n"
"                long rk    = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_MULTI_LOCAL(pk, (ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"            while (w_hi != 0U) {\n"
"                uint bit = (uint)ctz(w_hi);\n"
"                w_hi &= (w_hi - 1U);\n"
"                ulong pk = base_x + (ulong)BIT64_OFF30[bit + 32U];\n"
"                l_waves++;\n"
"                long d     = (long)(pk - p_mid);\n"
"                ulong sq_d = (ulong)(d * d);\n"
"                ulong quad = mul_hi(sq_d, ts.S2);\n"
"                long num   = (long)ts.f_mid - d * (long)ts.S1 + (long)quad;\n"
"                ulong qk   = (ulong)((long)ts.q_mid + (num >> 24));\n"
"                long rk    = (long)(qk * pk - cur_x0_lo);\n"
"                if (rk <= 0L) rk += (long)pk;\n"
"                else if ((ulong)rk > pk) rk -= (long)pk;\n"
"                EMIT_R0_MULTI_LOCAL(pk, (ulong)rk, L_span, wg_hits, wg_cnt, d_hits, d_hit_cnt, max_hits, l_act);\n"
"            }\n"
"        }\n"
"    }\n"
"    ulong l_slp = (l_waves << 3) - l_act;\n"
"    FLUSH_AND_REDUCE_K3(lid, valid_seg, seg_base_idx, seg_id, wg_hits, wg_cnt, wg_gbase, d_hits, d_hit_cnt, max_hits, d_wg_stats, l_waves, l_act, l_slp);\n"
"}\n";

/* ============================================================================
 * ГЛОБАЛЬНЫЙ КОНТЕКСТ OPENCL И АВТОАДАПТАЦИЯ ПОД ЛЮБУЮ ВИДЕОКАРТУ
 * ============================================================================ */
typedef struct {
    int              inited;       /* 0 = не пробовали, 1 = готов, -1 = недоступен */
    int              profiling_ok;
    cl_platform_id   platform;
    cl_device_id     device;
    cl_context       context;
    cl_command_queue queue;
    cl_program       program;
    cl_kernel        k1_small;
    cl_kernel        k2_large;
    cl_kernel        k3_lin;
    cl_kernel        k3_quad;
    cl_kernel        k3_lin_r0;
    cl_kernel        k3_quad_r0;
    cl_kernel        k3_lin_r0m;
    cl_kernel        k3_quad_r0m;

    char             info_str[256];
    uint32_t         vendor_id;
    uint32_t         compute_units;
    uint32_t         max_clock_mhz;
    uint64_t         global_mem_bytes;
    uint64_t         local_mem_bytes;
    uint32_t         wg_size;       /* 256, 128 или 64 */
    uint32_t         seg_bytes;     /* 32768 (при >= 34 КиБ LDS) или 16384 */
    uint32_t         seg_words;     /* seg_bytes / 4 */
    uint32_t         use_lockfree;  /* 1 если LDS вмещает seg + 0.4 КиБ lock-free буфера */
    uint32_t         wg_hit_cap;    /* 512 (4 КиБ LDS -> макс. occupancy) */
    uint32_t         tile_segs;     /* число сегментов в одном L2-тайле (напр. 30 на GTX 1060 = 960 КиБ) */
    uint32_t         max_batch_segs;/* GPU_MAX_TILES_PER_BATCH * tile_segs */
    uint32_t         gpu_max_hits;  /* 8 388 608 (64 МиБ) при VRAM >= 4 ГБ или 4M / 2M */

    cl_mem           d_tpl;
    cl_mem           d_sieve;
    cl_mem           d_taylor;
    cl_mem           d_hits;
    cl_mem           d_hit_cnt;
    cl_mem           d_wg_stats;

    uint64_t         cached_root_cap;
    cl_mem           d_sm;
    uint32_t         n_lf;
    uint32_t         n_sm;
    cl_mem           d_lg_base;
    cl_mem           d_lg_off;
    uint32_t         n_lg_lanes;

#ifdef _WIN32
    CRITICAL_SECTION run_mtx;
#else
    pthread_mutex_t  run_mtx;
#endif
} GpuTailCtx;

static GpuTailCtx g_ctx;
static volatile int g_ctx_lock_inited = 0;

static void ensure_ctx_mutex(void) {
    if (__atomic_load_n(&g_ctx_lock_inited, __ATOMIC_ACQUIRE)) return;
#ifdef _WIN32
    InitializeCriticalSection(&g_ctx.run_mtx);
#else
    pthread_mutex_init(&g_ctx.run_mtx, NULL);
#endif
    __atomic_store_n(&g_ctx_lock_inited, 1, __ATOMIC_RELEASE);
}

static void lock_ctx(void) {
    ensure_ctx_mutex();
#ifdef _WIN32
    EnterCriticalSection(&g_ctx.run_mtx);
#else
    pthread_mutex_lock(&g_ctx.run_mtx);
#endif
}

static void unlock_ctx(void) {
#ifdef _WIN32
    LeaveCriticalSection(&g_ctx.run_mtx);
#else
    pthread_mutex_unlock(&g_ctx.run_mtx);
#endif
}

static void trim_spaces(char *s) {
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) {
        s[--len] = '\0';
    }
    size_t st = 0;
    while (s[st] == ' ' || s[st] == '\t') st++;
    if (st > 0) memmove(s, s + st, len - st + 1);
}

static size_t query_kernel_max_wg(cl_kernel kern, cl_device_id dev) {
    size_t kwg = 0;
    if (g_cl.clGetKernelWorkGroupInfo(kern, dev, CL_KERNEL_WORK_GROUP_SIZE, sizeof(kwg), &kwg, NULL) == CL_SUCCESS && kwg > 0) {
        return kwg;
    }
    return 256;
}

static double event_elapsed_sec(cl_event ev) {
    if (!ev || !g_cl.clGetEventProfilingInfo) return 0.0;
    cl_ulong t0 = 0ULL, t1 = 0ULL;
    if (g_cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL) == CL_SUCCESS &&
        g_cl.clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL) == CL_SUCCESS &&
        t1 > t0) {
        return (double)(t1 - t0) * 1e-9;
    }
    return 0.0;
}

static int init_gpu_context_locked(void) {
    if (g_ctx.inited != 0) return (g_ctx.inited == 1) ? 0 : -1;
    if (load_opencl_api() != 0) {
        g_ctx.inited = -1;
        return -1;
    }

    cl_uint num_platforms = 0;
    if (g_cl.clGetPlatformIDs(0, NULL, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        g_ctx.inited = -1;
        return -1;
    }
    cl_platform_id *platforms = (cl_platform_id *)calloc(num_platforms, sizeof(cl_platform_id));
    if (!platforms) { g_ctx.inited = -1; return -1; }
    if (g_cl.clGetPlatformIDs(num_platforms, platforms, NULL) != CL_SUCCESS) {
        free(platforms);
        g_ctx.inited = -1;
        return -1;
    }

    const char *env_dev = getenv("WAVE_GPU_DEVICE");
    int forced_idx = -1;
    if (env_dev && env_dev[0] != '\0') {
        char *endp = NULL;
        long v = strtol(env_dev, &endp, 10);
        if (endp != env_dev && *endp == '\0' && v >= 0) forced_idx = (int)v;
    }

    int global_dev_idx = 0;
    double best_score = -1.0;
    cl_platform_id best_plat = NULL;
    cl_device_id   best_dev  = NULL;

    for (cl_uint p = 0; p < num_platforms; p++) {
        cl_uint num_devs = 0;
        if (g_cl.clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, 0, NULL, &num_devs) != CL_SUCCESS || num_devs == 0) {
            continue;
        }
        cl_device_id *devs = (cl_device_id *)calloc(num_devs, sizeof(cl_device_id));
        if (!devs) continue;
        if (g_cl.clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_GPU, num_devs, devs, NULL) != CL_SUCCESS) {
            free(devs);
            continue;
        }

        for (cl_uint d = 0; d < num_devs; d++, global_dev_idx++) {
            cl_device_id dev = devs[d];
            cl_uint avail = 0, comp = 0;
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_AVAILABLE, sizeof(avail), &avail, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_COMPILER_AVAILABLE, sizeof(comp), &comp, NULL);
            if (!avail || !comp) continue;

            cl_uint cu = 0, mhz = 0, vid = 0, lmem_type = 0, unified = 0;
            cl_ulong vram = 0, max_alloc = 0, lmem = 0;
            size_t max_wg = 0;
            char dname[128] = {0}, dvendor[128] = {0};

            g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_VENDOR_ID, sizeof(vid), &vid, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_TYPE, sizeof(lmem_type), &lmem_type, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname) - 1, dname, NULL);
            g_cl.clGetDeviceInfo(dev, CL_DEVICE_VENDOR, sizeof(dvendor) - 1, dvendor, NULL);

            if (cu == 0 || lmem < 16384ULL || max_wg < 64 || vram < (256ULL << 20) || max_alloc < (64ULL << 20)) {
                continue;
            }

            if (mhz == 0) mhz = 1000;
            double score = (double)cu * (double)mhz;
            if (!unified) score *= 3.0;
            if (lmem_type == CL_LOCAL && lmem >= 32768ULL) score *= 1.5;
            if (vram >= (1536ULL << 20)) score *= 1.2;

            if (env_dev && env_dev[0] != '\0') {
                if (forced_idx >= 0) {
                    if (global_dev_idx == forced_idx) score += 1e15;
                    else continue;
                } else if (strstr(dname, env_dev) != NULL || strstr(dvendor, env_dev) != NULL) {
                    score += 1e15;
                }
            }

            if (score > best_score) {
                best_score = score;
                best_plat  = platforms[p];
                best_dev   = dev;
            }
        }
        free(devs);
    }
    free(platforms);

    if (!best_dev) {
        g_ctx.inited = -1;
        return -1;
    }

    g_ctx.platform = best_plat;
    g_ctx.device   = best_dev;

    cl_uint cu = 0, mhz = 0, vid = 0;
    cl_ulong vram = 0, max_alloc = 0, lmem = 0;
    size_t max_wg = 0;
    char dname[128] = {0}, ddrv[64] = {0};

    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_VENDOR_ID, sizeof(vid), &vid, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DEVICE_NAME, sizeof(dname) - 1, dname, NULL);
    g_cl.clGetDeviceInfo(best_dev, CL_DRIVER_VERSION, sizeof(ddrv) - 1, ddrv, NULL);
    trim_spaces(dname);
    trim_spaces(ddrv);

    g_ctx.vendor_id        = vid;
    g_ctx.compute_units    = cu;
    g_ctx.max_clock_mhz    = mhz;
    g_ctx.global_mem_bytes = vram;
    g_ctx.local_mem_bytes  = lmem;

    if (lmem >= 36864ULL) {
        g_ctx.seg_bytes    = 32768U;
        g_ctx.use_lockfree = 1U;
    } else if (lmem >= 34816ULL) {
        g_ctx.seg_bytes    = 32768U;
        g_ctx.use_lockfree = 0U;
    } else if (lmem >= 18432ULL) {
        g_ctx.seg_bytes    = 16384U;
        g_ctx.use_lockfree = 1U;
    } else {
        g_ctx.seg_bytes    = 16384U;
        g_ctx.use_lockfree = 0U;
    }
    g_ctx.seg_words  = g_ctx.seg_bytes >> 2;
    g_ctx.wg_hit_cap = 512U;

    uint32_t t_segs = cu * 3U;
    if (t_segs < 8U)   t_segs = 8U;
    if (t_segs > 128U) t_segs = 128U;
    while (t_segs > 8U && ((uint64_t)t_segs * (uint64_t)g_ctx.seg_bytes > (4ULL << 20))) {
        t_segs--;
    }
    g_ctx.tile_segs      = t_segs;
    g_ctx.max_batch_segs = GPU_MAX_TILES_PER_BATCH * t_segs;

    if (vram >= (3800ULL << 20) && max_alloc >= (128ULL << 20)) {
        g_ctx.gpu_max_hits = 8388608U;
    } else if (vram >= (1800ULL << 20) && max_alloc >= (64ULL << 20)) {
        g_ctx.gpu_max_hits = 4194304U;
    } else {
        g_ctx.gpu_max_hits = 2097152U;
    }

    uint32_t wg_cand = 256U;
    while (wg_cand > 64U && (size_t)wg_cand > max_wg) wg_cand >>= 1;

    cl_int err = CL_SUCCESS;
    cl_context_properties cprops[3] = { 0x1084 /* CL_CONTEXT_PLATFORM */, (cl_context_properties)best_plat, 0 };
    g_ctx.context = g_cl.clCreateContext(cprops, 1, &best_dev, NULL, NULL, &err);
    if (!g_ctx.context || err != CL_SUCCESS) {
        g_ctx.inited = -1;
        return -1;
    }

    g_ctx.profiling_ok = 0;
    if (g_cl.clGetEventProfilingInfo && g_cl.clReleaseEvent) {
        g_ctx.queue = g_cl.clCreateCommandQueue(g_ctx.context, best_dev, CL_QUEUE_PROFILING_ENABLE, &err);
        if (g_ctx.queue && err == CL_SUCCESS) {
            g_ctx.profiling_ok = 1;
        }
    }
    if (!g_ctx.queue) {
        g_ctx.queue = g_cl.clCreateCommandQueue(g_ctx.context, best_dev, 0, &err);
    }
    if (!g_ctx.queue || err != CL_SUCCESS) {
        g_cl.clReleaseContext(g_ctx.context);
        g_ctx.inited = -1;
        return -1;
    }

    while (wg_cand >= 64U) {
        char build_opts[256];
        snprintf(
            build_opts, sizeof(build_opts),
            "-cl-mad-enable -DWG_SIZE=%uU -DSEG_BYTES=%uU -DSEG_WORDS=%uU -DUSE_LOCKFREE_K1=%u -DWG_HIT_CAP=%uU",
            wg_cand, g_ctx.seg_bytes, g_ctx.seg_words, g_ctx.use_lockfree, g_ctx.wg_hit_cap
        );

        cl_program prog = g_cl.clCreateProgramWithSource(g_ctx.context, 1, &OPENCL_KERNEL_SRC, NULL, &err);
        if (!prog || err != CL_SUCCESS) break;

        if (g_cl.clBuildProgram(prog, 1, &best_dev, build_opts, NULL, NULL) != CL_SUCCESS) {
            size_t log_sz = 0;
            g_cl.clGetProgramBuildInfo(prog, best_dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_sz);
            if (log_sz > 1 && log_sz < 16384) {
                char *blog = (char *)malloc(log_sz + 1);
                if (blog) {
                    g_cl.clGetProgramBuildInfo(prog, best_dev, CL_PROGRAM_BUILD_LOG, log_sz, blog, NULL);
                    blog[log_sz] = '\0';
                    fprintf(stderr, "[gpu_tail OpenCL build log]\n%s\n", blog);
                    free(blog);
                }
            }
            g_cl.clReleaseProgram(prog);
            break;
        }

        cl_kernel k1    = g_cl.clCreateKernel(prog, "sieve_small_local_k", &err);
        cl_kernel k2    = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "sieve_large_l2_ra16_k", &err) : NULL;
        cl_kernel k3l   = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "eval_rays_taylor_lin_k", &err) : NULL;
        cl_kernel k3q   = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "eval_rays_taylor_quad_k", &err) : NULL;
        cl_kernel k3lr0 = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "eval_rays_taylor_lin_r0_k", &err) : NULL;
        cl_kernel k3qr0 = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "eval_rays_taylor_quad_r0_k", &err) : NULL;
        cl_kernel k3lrm = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "eval_rays_taylor_lin_r0m_k", &err) : NULL;
        cl_kernel k3qrm = (err == CL_SUCCESS) ? g_cl.clCreateKernel(prog, "eval_rays_taylor_quad_r0m_k", &err) : NULL;

        if (!k1 || !k2 || !k3l || !k3q || !k3lr0 || !k3qr0 || !k3lrm || !k3qrm || err != CL_SUCCESS) {
            if (k1)    g_cl.clReleaseKernel(k1);
            if (k2)    g_cl.clReleaseKernel(k2);
            if (k3l)   g_cl.clReleaseKernel(k3l);
            if (k3q)   g_cl.clReleaseKernel(k3q);
            if (k3lr0) g_cl.clReleaseKernel(k3lr0);
            if (k3qr0) g_cl.clReleaseKernel(k3qr0);
            if (k3lrm) g_cl.clReleaseKernel(k3lrm);
            if (k3qrm) g_cl.clReleaseKernel(k3qrm);
            g_cl.clReleaseProgram(prog);
            break;
        }

        size_t m_arr[8] = {
            query_kernel_max_wg(k1, best_dev),
            query_kernel_max_wg(k2, best_dev),
            query_kernel_max_wg(k3l, best_dev),
            query_kernel_max_wg(k3q, best_dev),
            query_kernel_max_wg(k3lr0, best_dev),
            query_kernel_max_wg(k3qr0, best_dev),
            query_kernel_max_wg(k3lrm, best_dev),
            query_kernel_max_wg(k3qrm, best_dev)
        };
        size_t min_k_wg = m_arr[0];
        for (int ki = 1; ki < 8; ki++) {
            if (m_arr[ki] < min_k_wg) min_k_wg = m_arr[ki];
        }

        if ((size_t)wg_cand <= min_k_wg) {
            g_ctx.program     = prog;
            g_ctx.k1_small    = k1;
            g_ctx.k2_large    = k2;
            g_ctx.k3_lin      = k3l;
            g_ctx.k3_quad     = k3q;
            g_ctx.k3_lin_r0   = k3lr0;
            g_ctx.k3_quad_r0  = k3qr0;
            g_ctx.k3_lin_r0m  = k3lrm;
            g_ctx.k3_quad_r0m = k3qrm;
            g_ctx.wg_size     = wg_cand;
            break;
        }

        g_cl.clReleaseKernel(k1);
        g_cl.clReleaseKernel(k2);
        g_cl.clReleaseKernel(k3l);
        g_cl.clReleaseKernel(k3q);
        g_cl.clReleaseKernel(k3lr0);
        g_cl.clReleaseKernel(k3qr0);
        g_cl.clReleaseKernel(k3lrm);
        g_cl.clReleaseKernel(k3qrm);
        g_cl.clReleaseProgram(prog);
        if (wg_cand == 64U) break;
        wg_cand >>= 1;
    }

    if (!g_ctx.program) {
        g_cl.clReleaseCommandQueue(g_ctx.queue);
        g_cl.clReleaseContext(g_ctx.context);
        g_ctx.inited = -1;
        return -1;
    }

    uint8_t *h_tpl = build_mod30_template_host((uint64_t)g_ctx.seg_bytes);
    if (!h_tpl) {
        g_ctx.inited = -1;
        return -1;
    }

    size_t tile_bytes = (size_t)g_ctx.tile_segs * (size_t)g_ctx.seg_bytes;
    g_ctx.d_tpl      = g_cl.clCreateBuffer(g_ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, (size_t)(TPL_LEN + g_ctx.seg_bytes), h_tpl, &err);
    free(h_tpl);
    if (err == CL_SUCCESS) g_ctx.d_sieve    = g_cl.clCreateBuffer(g_ctx.context, CL_MEM_READ_WRITE, tile_bytes, NULL, &err);
    if (err == CL_SUCCESS) g_ctx.d_taylor   = g_cl.clCreateBuffer(g_ctx.context, CL_MEM_READ_ONLY, (size_t)g_ctx.max_batch_segs * sizeof(TaylorSegGpu), NULL, &err);
    if (err == CL_SUCCESS) g_ctx.d_hits     = g_cl.clCreateBuffer(g_ctx.context, CL_MEM_WRITE_ONLY, (size_t)g_ctx.gpu_max_hits * sizeof(uint64_t), NULL, &err);
    if (err == CL_SUCCESS) g_ctx.d_hit_cnt  = g_cl.clCreateBuffer(g_ctx.context, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &err);
    if (err == CL_SUCCESS) g_ctx.d_wg_stats = g_cl.clCreateBuffer(g_ctx.context, CL_MEM_WRITE_ONLY, (size_t)g_ctx.max_batch_segs * sizeof(WgStatsGpu), NULL, &err);

    if (err != CL_SUCCESS || !g_ctx.d_tpl || !g_ctx.d_sieve || !g_ctx.d_taylor ||
        !g_ctx.d_hits || !g_ctx.d_hit_cnt || !g_ctx.d_wg_stats) {
        g_ctx.inited = -1;
        return -1;
    }

    const char *cu_label = (vid == 0x10DE) ? "SM" : ((vid == 0x8086) ? "EU" : "CU");
    snprintf(
        g_ctx.info_str, sizeof(g_ctx.info_str),
        "%s (%u %s, %u MHz, %.2f GB VRAM, WG=%u, L2=%ux%uK, RA16+R0)",
        dname, cu, cu_label, mhz, (double)vram / (1024.0 * 1024.0 * 1024.0),
        g_ctx.wg_size, g_ctx.tile_segs, g_ctx.seg_bytes >> 10
    );

    g_ctx.inited = 1;
    return 0;
}

static int ensure_gpu_root_tables_locked(uint64_t max_base_p) {
    uint64_t need_cap = (uint64_t)sqrt((double)max_base_p) + 4ULL;
    if (need_cap <= g_ctx.cached_root_cap && g_ctx.d_sm != NULL) {
        return 0;
    }

    uint64_t n_rp = 0ULL;
    uint64_t *rp_arr = build_root_primes_host(max_base_p, &n_rp);
    if (!rp_arr) return -2;

    /* Оптимальная граница K1/K2 = SEG_BYTES / 4 (8192 для 32 КиБ -> 1020 корней в K1,
     * остальные корни в 1.25 Б/корень RA16-пуле L2-резидентного K2 с 1 поток = 1 корень). */
    uint64_t sm_cap = (uint64_t)(g_ctx.seg_bytes >> 2);
    uint32_t n_lf = 0U, n_sm = 0U, n_lg = 0U;
    for (uint64_t i = 0ULL; i < n_rp; i++) {
        uint64_t q = rp_arr[i];
        if (q < 23ULL) continue;
        if (q <= sm_cap) {
            if (q <= K1_LF_MAX_Q) n_lf++;
            n_sm++;
        } else {
            n_lg++;
        }
    }

    SmRootGpu *h_sm = (SmRootGpu *)calloc((size_t)(n_sm > 0U ? n_sm : 1U), sizeof(SmRootGpu));
    uint32_t   grp_cap = (n_lg / 16U) + 64U;
    uint32_t  *h_lg_base = (uint32_t *)malloc((size_t)grp_cap * sizeof(uint32_t));
    uint8_t   *h_lg_off  = (uint8_t  *)malloc((size_t)grp_cap * 16ULL);
    if (!h_sm || !h_lg_base || !h_lg_off) {
        free(h_sm); free(h_lg_base); free(h_lg_off); free(rp_arr);
        return -2;
    }

    uint32_t ism = 0U;
    uint32_t n_grp = 0U;
    uint32_t cur_lane = 0U;
    uint32_t cur_base = 0U;

    for (uint64_t i = 0ULL; i < n_rp; i++) {
        uint64_t q64 = rp_arr[i];
        if (q64 < 23ULL) continue;
        uint32_t q = (uint32_t)q64;
        if (q64 <= sm_cap) {
            uint32_t c30  = (uint32_t)C30_LUT[q64 % 30ULL];
            uint32_t ninv = (uint32_t)(((uint64_t)c30 * q64 - 1ULL) / 30ULL);
            uint32_t d2   = ninv << 1; if (d2 >= q) d2 -= q;
            uint32_t d4   = d2 << 1;   if (d4 >= q) d4 -= q;
            uint32_t d6   = d4 + d2;   if (d6 >= q) d6 -= q;
            h_sm[ism].q      = q;
            h_sm[ism].inv_qf = (float)(1.0 / (double)q64);
            h_sm[ism].ninv   = ninv;
            h_sm[ism].d2     = d2;
            h_sm[ism].d4     = d4;
            h_sm[ism].d6     = d6;
            ism++;
        } else {
            uint32_t half_off = (cur_lane > 0U) ? ((q - cur_base) >> 1) : 0U;
            if (cur_lane == 16U || (cur_lane > 0U && half_off >= 255U)) {
                while (cur_lane < 16U) {
                    h_lg_off[(size_t)(n_grp - 1U) * 16ULL + cur_lane] = 255U;
                    cur_lane++;
                }
                cur_lane = 0U;
            }
            if (cur_lane == 0U) {
                if (n_grp >= grp_cap) {
                    grp_cap *= 2U;
                    uint32_t *nb = (uint32_t *)realloc(h_lg_base, (size_t)grp_cap * sizeof(uint32_t));
                    uint8_t  *no = (uint8_t  *)realloc(h_lg_off,  (size_t)grp_cap * 16ULL);
                    if (!nb || !no) {
                        free(nb ? nb : h_lg_base); free(no ? no : h_lg_off); free(h_sm); free(rp_arr);
                        return -2;
                    }
                    h_lg_base = nb;
                    h_lg_off  = no;
                }
                cur_base = q;
                h_lg_base[n_grp] = q;
                h_lg_off[(size_t)n_grp * 16ULL] = 0U;
                n_grp++;
                cur_lane = 1U;
            } else {
                h_lg_off[(size_t)(n_grp - 1U) * 16ULL + cur_lane] = (uint8_t)half_off;
                cur_lane++;
            }
        }
    }
    if (cur_lane > 0U && cur_lane < 16U) {
        while (cur_lane < 16U) {
            h_lg_off[(size_t)(n_grp - 1U) * 16ULL + cur_lane] = 255U;
            cur_lane++;
        }
    }
    free(rp_arr);

    uint32_t n_lg_lanes = n_grp * 16U;

    if (g_ctx.d_sm)      { g_cl.clReleaseMemObject(g_ctx.d_sm);      g_ctx.d_sm      = NULL; }
    if (g_ctx.d_lg_base) { g_cl.clReleaseMemObject(g_ctx.d_lg_base); g_ctx.d_lg_base = NULL; }
    if (g_ctx.d_lg_off)  { g_cl.clReleaseMemObject(g_ctx.d_lg_off);  g_ctx.d_lg_off  = NULL; }

    cl_int err = CL_SUCCESS;
    g_ctx.d_sm = g_cl.clCreateBuffer(
        g_ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
        (size_t)(n_sm > 0U ? n_sm : 1U) * sizeof(SmRootGpu), h_sm, &err
    );
    if (err == CL_SUCCESS && n_grp > 0U) {
        g_ctx.d_lg_base = g_cl.clCreateBuffer(
            g_ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            (size_t)n_grp * sizeof(uint32_t), h_lg_base, &err
        );
    }
    if (err == CL_SUCCESS && n_grp > 0U) {
        g_ctx.d_lg_off = g_cl.clCreateBuffer(
            g_ctx.context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
            (size_t)n_lg_lanes, h_lg_off, &err
        );
    }

    free(h_sm);
    free(h_lg_base);
    free(h_lg_off);

    if (err != CL_SUCCESS || !g_ctx.d_sm || (n_grp > 0U && (!g_ctx.d_lg_base || !g_ctx.d_lg_off))) {
        return -3;
    }

    g_ctx.n_lf            = n_lf;
    g_ctx.n_sm            = n_sm;
    g_ctx.n_lg_lanes      = n_lg_lanes;
    g_ctx.cached_root_cap = need_cap;
    return 0;
}

EXPORT int gpu_tail_get_info_c(char *out_buf, int buf_len) {
    lock_ctx();
    int rc = init_gpu_context_locked();
    if (rc == 0 && out_buf && buf_len > 0) {
        snprintf(out_buf, (size_t)buf_len, "%s", g_ctx.info_str);
    }
    unlock_ctx();
    return rc;
}

EXPORT int gpu_tail_list_devices_c(char *out_buf, int buf_len) {
    if (!out_buf || buf_len <= 0) return -1;
    out_buf[0] = '\0';
    if (load_opencl_api() != 0) {
        snprintf(out_buf, (size_t)buf_len, "OpenCL runtime not found");
        return -1;
    }
    cl_uint n_plat = 0;
    if (g_cl.clGetPlatformIDs(0, NULL, &n_plat) != CL_SUCCESS || n_plat == 0) {
        snprintf(out_buf, (size_t)buf_len, "No OpenCL platforms");
        return -1;
    }
    cl_platform_id *plats = (cl_platform_id *)calloc(n_plat, sizeof(cl_platform_id));
    if (!plats) return -2;
    g_cl.clGetPlatformIDs(n_plat, plats, NULL);

    size_t pos = 0;
    int idx = 0;
    for (cl_uint p = 0; p < n_plat; p++) {
        cl_uint n_dev = 0;
        if (g_cl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, 0, NULL, &n_dev) != CL_SUCCESS || n_dev == 0) continue;
        cl_device_id *devs = (cl_device_id *)calloc(n_dev, sizeof(cl_device_id));
        if (!devs) continue;
        g_cl.clGetDeviceIDs(plats[p], CL_DEVICE_TYPE_GPU, n_dev, devs, NULL);
        for (cl_uint d = 0; d < n_dev; d++, idx++) {
            cl_uint cu = 0, mhz = 0, unified = 0;
            cl_ulong vram = 0, lmem = 0;
            char dname[128] = {0};
            g_cl.clGetDeviceInfo(devs[d], CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
            g_cl.clGetDeviceInfo(devs[d], CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);
            g_cl.clGetDeviceInfo(devs[d], CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(vram), &vram, NULL);
            g_cl.clGetDeviceInfo(devs[d], CL_DEVICE_LOCAL_MEM_SIZE, sizeof(lmem), &lmem, NULL);
            g_cl.clGetDeviceInfo(devs[d], CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, NULL);
            g_cl.clGetDeviceInfo(devs[d], CL_DEVICE_NAME, sizeof(dname) - 1, dname, NULL);
            trim_spaces(dname);
            if (pos + 160 < (size_t)buf_len) {
                pos += (size_t)snprintf(
                    out_buf + pos, (size_t)buf_len - pos,
                    "[%d] %s | %s | CU=%u | %u MHz | VRAM=%.2f GB | LDS=%u KB\n",
                    idx, unified ? "iGPU" : "dGPU", dname, cu, mhz,
                    (double)vram / (1024.0 * 1024.0 * 1024.0), (unsigned)(lmem >> 10)
                );
            }
        }
        free(devs);
    }
    free(plats);
    return idx;
}

/* ============================================================================
 * 2-ПОТОЧНЫЙ АТОМАРНЫЙ НАКАТ ПОПАДАНИЙ В СИСТЕМНУЮ ОЗУ (HitPrefetchRing)
 * ============================================================================ */
#define GPU_HOST_RING_SIZE 64U
#define GPU_HOST_RING_MASK (GPU_HOST_RING_SIZE - 1U)

typedef struct {
    uint64_t idx[GPU_HOST_RING_SIZE];
    uint8_t  mask[GPU_HOST_RING_SIZE];
    uint32_t head;
    uint32_t count;
} GpuHostPrefetchRing;

static inline void gpu_host_clear_byte(uint8_t *win_bits, uint64_t byte_idx, uint8_t bit_mask) {
    uint8_t *ptr = &win_bits[byte_idx];
    if (__builtin_expect((*ptr & bit_mask) != 0U, 0)) {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_fetch_and(ptr, (uint8_t)~bit_mask, __ATOMIC_RELAXED);
#else
        *ptr &= (uint8_t)~bit_mask;
#endif
    }
}

static inline void gpu_host_ring_push(GpuHostPrefetchRing *r, uint8_t *win_bits, uint64_t byte_idx, uint8_t bit_mask) {
    __builtin_prefetch(&win_bits[byte_idx], 1, 0);
    if (__builtin_expect(r->count == GPU_HOST_RING_SIZE, 1)) {
        uint32_t pos = r->head;
        gpu_host_clear_byte(win_bits, r->idx[pos], r->mask[pos]);
        r->idx[pos]  = byte_idx;
        r->mask[pos] = bit_mask;
        r->head      = (pos + 1U) & GPU_HOST_RING_MASK;
    } else {
        uint32_t pos = (r->head + r->count) & GPU_HOST_RING_MASK;
        r->idx[pos]  = byte_idx;
        r->mask[pos] = bit_mask;
        r->count++;
    }
}

static inline void gpu_host_ring_flush(GpuHostPrefetchRing *r, uint8_t *win_bits) {
    while (r->count > 0U) {
        uint32_t pos = r->head;
        gpu_host_clear_byte(win_bits, r->idx[pos], r->mask[pos]);
        r->head = (pos + 1U) & GPU_HOST_RING_MASK;
        r->count--;
    }
}

static void apply_gpu_hits_range(uint8_t *win_bits, uint64_t bl, const uint64_t *hits, uint32_t start_i, uint32_t end_i) {
    GpuHostPrefetchRing ring;
    ring.head  = 0U;
    ring.count = 0U;
    for (uint32_t i = start_i; i < end_i; i++) {
        uint64_t pk  = hits[i];
        uint64_t j   = pk >> 3;
        uint8_t  msk = (uint8_t)(1U << (pk & 7ULL));
        if (__builtin_expect(j < bl, 1)) {
            gpu_host_ring_push(&ring, win_bits, j, msk);
        }
    }
    gpu_host_ring_flush(&ring, win_bits);
}

static void apply_gpu_hits_atomic_2t(uint8_t *win_bits, uint64_t bl, const uint64_t *hits, uint32_t count) {
    if (count == 0U) return;
#ifdef _OPENMP
    if (count >= 8192U) {
        uint32_t mid = count >> 1;
        #pragma omp parallel num_threads(2)
        {
            int tid = omp_get_thread_num();
            if (tid == 0) apply_gpu_hits_range(win_bits, bl, hits, 0U, mid);
            else          apply_gpu_hits_range(win_bits, bl, hits, mid, count);
        }
        return;
    }
#endif
    apply_gpu_hits_range(win_bits, bl, hits, 0U, count);
}

/* ============================================================================
 * ЯДРО ВЫПОЛНЕНИЯ МНОГОТАЙЛОВОГО КОНВЕЙЕРА GPU (ОДИНОЧНОЕ И СУПЕР-ОКНО)
 * ============================================================================ */
typedef int (*GpuHitBatchCb)(const uint64_t *packed_hits, uint32_t count, void *user_ctx);

static int64_t gpu_tail_execute_core(
    uint8_t       *win_bits,
    GpuHitBatchCb  hit_cb,
    void          *hit_cb_ctx,
    uint64_t       cur_b_hi,
    uint64_t       cur_b_lo,
    uint64_t       bl,
    uint64_t       tail_min_p,
    uint64_t       max_base_p,
    uint64_t      *out_waves,
    uint64_t      *out_short,
    uint64_t      *out_act_long,
    uint64_t      *out_sleep,
    volatile uint64_t *live_waves_ptr,
    volatile uint32_t *live_pct_x10_ptr,
    double        *out_k1_sec,
    double        *out_k2_sec,
    double        *out_k3_sec
) {
    if (out_waves)    *out_waves    = 0ULL;
    if (out_short)    *out_short    = 0ULL;
    if (out_act_long) *out_act_long = 0ULL;
    if (out_sleep)    *out_sleep    = 0ULL;
    if (out_k1_sec)   *out_k1_sec   = 0.0;
    if (out_k2_sec)   *out_k2_sec   = 0.0;
    if (out_k3_sec)   *out_k3_sec   = 0.0;

    uint64_t p_lo = tail_min_p + 1ULL;
    if ((p_lo & 1ULL) == 0ULL) p_lo++;
    uint64_t p_hi = max_base_p;
    if ((p_hi & 1ULL) == 0ULL && p_hi > 0ULL) p_hi--;
    if (p_lo > p_hi) return 0;

    if (p_lo <= 19ULL || p_lo <= bl || p_hi > (1ULL << 50) || (p_hi / 30ULL) >= (1ULL << 44)) {
        return -50;
    }

    u128 cur_b   = u128_make(cur_b_hi, cur_b_lo);
    double b_dbl = (double)cur_b_hi * 18446744073709551616.0 + (double)cur_b_lo;

    lock_ctx();
    if (init_gpu_context_locked() != 0) {
        unlock_ctx();
        return -10;
    }

    uint32_t seg_bytes    = g_ctx.seg_bytes;
    uint32_t wg_size      = g_ctx.wg_size;
    uint32_t tile_segs    = g_ctx.tile_segs;
    uint32_t gpu_max_hits = g_ctx.gpu_max_hits;

    double half_w       = 15.0 * (double)seg_bytes;
    double plo_d        = (double)p_lo;
    double plo_2        = plo_d * plo_d;
    double plo_3        = plo_2 * plo_d;
    double plo_4        = plo_2 * plo_2;

    /* Проверяем возможность быстрого режима R0 < L по X0 = 30 * cur_b:
     *   - k3_mode 1/2: одиночное попадание R0 < L_span (p_lo > 30*bl)
     *   - k3_mode 3/4: мульти-хит R0 с шагом 2*p по нечётным (5*bl <= p_lo <= 30*bl)
     *   - k3_mode 0  : классический 8-лучевой резерв по B */
    int use_r0 = 0;
    int r0_multi = 0;
    int use_quad = 0;
    u128 cur_x0 = (u128)0;
    uint64_t cur_x0_lo = 0ULL;
    uint64_t L_span = 0ULL;

    if (cur_b_hi < (1ULL << 58) && bl <= (UINT64_MAX / 30ULL)) {
        cur_x0    = cur_b * (u128)30ULL;
        cur_x0_lo = (uint64_t)cur_x0;
        L_span    = bl * 30ULL;
        double x0_dbl = b_dbl * 30.0;
        int x0_q_ok   = (x0_dbl / plo_d < 1.8e19) ? 1 : 0;
        int x0_sh32   = (cur_x0 < ((u128)1ULL << 96)) ? 1 : 0;
        int x0_sh24   = (cur_x0 < ((u128)1ULL << 104)) ? 1 : 0;
        int r0_geo_ok = (p_lo > L_span) ? 1 : ((p_lo >= bl * 5ULL) ? 2 : 0);

        if (x0_q_ok && r0_geo_ok > 0) {
            double lin_err_x  = x0_dbl * half_w * half_w / plo_3;
            double quad_err_x = x0_dbl * half_w * half_w * half_w / plo_4;
            double s2_rat_x   = x0_dbl * 16777216.0 / plo_3;
            double ds1_lin_x  = half_w * x0_dbl * 4294967296.0 / plo_2;
            double ds1_quad_x = half_w * x0_dbl * 16777216.0 / plo_2;
            if (x0_sh32 && lin_err_x < 0.35 && ds1_lin_x < 1e18) {
                use_r0   = 1;
                use_quad = 0;
                r0_multi = (r0_geo_ok == 2) ? 1 : 0;
            } else if (x0_sh24 && quad_err_x < 0.35 && s2_rat_x < 0.90 && ds1_quad_x < 1e18) {
                use_r0   = 1;
                use_quad = 1;
                r0_multi = (r0_geo_ok == 2) ? 1 : 0;
            }
        }
    }

    if (!use_r0) {
        double lin_err      = b_dbl * half_w * half_w / plo_3;
        double quad_err     = b_dbl * half_w * half_w * half_w / plo_4;
        double s2_ratio     = b_dbl * 16777216.0 / plo_3;
        double ds1_lin_max  = half_w * b_dbl * 4294967296.0 / plo_2;
        double ds1_quad_max = half_w * b_dbl * 16777216.0 / plo_2;

        if (lin_err < 0.35 && ds1_lin_max < 1e18) {
            use_quad = 0;
        } else if (quad_err < 0.35 && s2_ratio < 0.90 && ds1_quad_max < 1e18) {
            use_quad = 1;
        } else {
            unlock_ctx();
            return -50;
        }
    }

    uint64_t root_max = (uint64_t)sqrt((double)p_hi);
    while ((root_max + 1ULL) * (root_max + 1ULL) <= p_hi) root_max++;
    while (root_max * root_max > p_hi) root_max--;
    if (p_lo <= root_max) {
        unlock_ctx();
        return -50;
    }

    if (ensure_gpu_root_tables_locked(p_hi) != 0) {
        unlock_ctx();
        return -11;
    }

    double log_plo = log(plo_d);
    if (log_plo < 2.0) log_plo = 2.0;
    double est_hits_per_seg = ((30.0 * (double)seg_bytes) / log_plo) * 8.0 * ((double)bl / plo_d);
    uint32_t max_segs_batch = g_ctx.max_batch_segs;
    if (est_hits_per_seg > 1.0) {
        uint64_t max_safe = (uint64_t)(((double)gpu_max_hits * 0.25) / est_hits_per_seg);
        if (max_safe < 1ULL) {
            unlock_ctx();
            return -51;
        }
        if (max_safe < (uint64_t)max_segs_batch) max_segs_batch = (uint32_t)max_safe;
    }
    if (max_segs_batch > tile_segs) {
        max_segs_batch = (max_segs_batch / tile_segs) * tile_segs;
    }

    TaylorSegGpu *h_taylor    = (TaylorSegGpu *)malloc((size_t)max_segs_batch * sizeof(TaylorSegGpu));
    WgStatsGpu   *h_stats[2]  = {
        (WgStatsGpu *)malloc((size_t)max_segs_batch * sizeof(WgStatsGpu)),
        (WgStatsGpu *)malloc((size_t)max_segs_batch * sizeof(WgStatsGpu))
    };
    uint64_t     *h_hits[2]   = {
        (uint64_t *)malloc((size_t)gpu_max_hits * sizeof(uint64_t)),
        (uint64_t *)malloc((size_t)gpu_max_hits * sizeof(uint64_t))
    };
    if (!h_taylor || !h_stats[0] || !h_stats[1] || !h_hits[0] || !h_hits[1]) {
        free(h_taylor); free(h_stats[0]); free(h_stats[1]); free(h_hits[0]); free(h_hits[1]);
        unlock_ctx();
        return -12;
    }

    uint64_t tb_start    = p_lo / 30ULL;
    uint64_t tb_end      = p_hi / 30ULL;
    uint64_t total_tb    = tb_end - tb_start + 1ULL;
    uint64_t batch_step  = (uint64_t)max_segs_batch * (uint64_t)seg_bytes;
    uint64_t num_batches = (total_tb + batch_step - 1ULL) / batch_step;

    cl_kernel k3_active;
    if (use_r0) {
        if (!r0_multi) k3_active = use_quad ? g_ctx.k3_quad_r0  : g_ctx.k3_lin_r0;
        else           k3_active = use_quad ? g_ctx.k3_quad_r0m : g_ctx.k3_lin_r0m;
    } else {
        k3_active = use_quad ? g_ctx.k3_quad : g_ctx.k3_lin;
    }
    const u128 T_BASE   = use_r0 ? cur_x0 : cur_b;
    const u128 T_SH32   = use_quad ? (u128)0 : (T_BASE << 32);
    const u128 T_SH24   = use_quad ? (T_BASE << 24) : (u128)0;
    uint64_t k3_arg_lo  = use_r0 ? cur_x0_lo : cur_b_lo;
    uint64_t k3_arg_len = use_r0 ? L_span : bl;

    uint64_t tot_waves = 0ULL, tot_act = 0ULL, tot_sleep = 0ULL;
    double acc_k1 = 0.0, acc_k2 = 0.0, acc_k3 = 0.0;
    int64_t err_code = 0;

    int      prev_valid   = 0;
    int      prev_slot    = 0;
    uint32_t prev_segs    = 0U;
    uint32_t prev_hit_cnt = 0U;

    size_t lws = (size_t)wg_size;
    size_t gws_k2 = 0;
    if (g_ctx.n_lg_lanes > 0U && g_ctx.d_lg_base != NULL && g_ctx.d_lg_off != NULL) {
        gws_k2 = (size_t)g_ctx.n_lg_lanes;
        size_t rem_k2 = gws_k2 % lws;
        if (rem_k2 != 0) gws_k2 += (lws - rem_k2);
    }

    g_cl.clSetKernelArg(g_ctx.k1_small, 0, sizeof(cl_mem), &g_ctx.d_sieve);
    g_cl.clSetKernelArg(g_ctx.k1_small, 1, sizeof(cl_mem), &g_ctx.d_tpl);
    g_cl.clSetKernelArg(g_ctx.k1_small, 2, sizeof(cl_mem), &g_ctx.d_sm);
    g_cl.clSetKernelArg(g_ctx.k1_small, 3, sizeof(cl_uint), &g_ctx.n_lf);
    g_cl.clSetKernelArg(g_ctx.k1_small, 4, sizeof(cl_uint), &g_ctx.n_sm);
    g_cl.clSetKernelArg(g_ctx.k1_small, 7, sizeof(cl_ulong), &p_lo);
    g_cl.clSetKernelArg(g_ctx.k1_small, 8, sizeof(cl_ulong), &p_hi);

    if (gws_k2 > 0) {
        g_cl.clSetKernelArg(g_ctx.k2_large, 0, sizeof(cl_mem), &g_ctx.d_sieve);
        g_cl.clSetKernelArg(g_ctx.k2_large, 1, sizeof(cl_mem), &g_ctx.d_lg_base);
        g_cl.clSetKernelArg(g_ctx.k2_large, 2, sizeof(cl_mem), &g_ctx.d_lg_off);
        g_cl.clSetKernelArg(g_ctx.k2_large, 3, sizeof(cl_uint), &g_ctx.n_lg_lanes);
    }

    g_cl.clSetKernelArg(k3_active, 0, sizeof(cl_mem), &g_ctx.d_sieve);
    g_cl.clSetKernelArg(k3_active, 1, sizeof(cl_mem), &g_ctx.d_taylor);
    g_cl.clSetKernelArg(k3_active, 5, sizeof(cl_ulong), &k3_arg_lo);
    g_cl.clSetKernelArg(k3_active, 6, sizeof(cl_ulong), &k3_arg_len);
    g_cl.clSetKernelArg(k3_active, 7, sizeof(cl_mem), &g_ctx.d_hits);
    g_cl.clSetKernelArg(k3_active, 8, sizeof(cl_mem), &g_ctx.d_hit_cnt);
    g_cl.clSetKernelArg(k3_active, 9, sizeof(cl_uint), &gpu_max_hits);
    g_cl.clSetKernelArg(k3_active, 10, sizeof(cl_mem), &g_ctx.d_wg_stats);

    for (uint64_t bi = 0ULL; bi < num_batches; bi++) {
        if (gpu_is_cancelled()) {
            err_code = WAVE_ERR_CANCELLED;
            break;
        }

        int cur_slot      = (int)(bi & 1ULL);
        uint64_t batch_b0 = tb_start + bi * batch_step;
        uint64_t rem_tb   = tb_end - batch_b0 + 1ULL;
        uint32_t cur_segs = (rem_tb >= batch_step)
                            ? max_segs_batch
                            : (uint32_t)((rem_tb + (uint64_t)seg_bytes - 1ULL) / (uint64_t)seg_bytes);

        for (uint32_t s = 0U; s < cur_segs; s++) {
            uint64_t sb    = batch_b0 + (uint64_t)s * (uint64_t)seg_bytes;
            uint64_t p_mid = sb * 30ULL + 15ULL * (uint64_t)seg_bytes;
            u128 pm128     = (u128)p_mid;
            u128 pm2       = pm128 * pm128;

            u128 q_mid = T_BASE / pm128;
            u128 r_mid = T_BASE - q_mid * pm128;
            h_taylor[s].q_mid = (uint64_t)q_mid + (use_r0 ? 1ULL : 0ULL);

            if (!use_quad) {
                h_taylor[s].f_mid = (uint64_t)((r_mid << 32) / pm128);
                h_taylor[s].S1    = (uint64_t)(T_SH32 / pm2);
                h_taylor[s].S2    = 0ULL;
            } else {
                h_taylor[s].f_mid = (uint64_t)((r_mid << 24) / pm128);
                h_taylor[s].S1    = (uint64_t)(T_SH24 / pm2);
                h_taylor[s].S2    = compute_taylor_s2_sh24(T_BASE, p_mid);
            }
        }

        uint32_t zero_cnt = 0U;
        g_cl.clEnqueueWriteBuffer(g_ctx.queue, g_ctx.d_taylor, CL_FALSE, 0, (size_t)cur_segs * sizeof(TaylorSegGpu), h_taylor, 0, NULL, NULL);
        g_cl.clEnqueueWriteBuffer(g_ctx.queue, g_ctx.d_hit_cnt, CL_FALSE, 0, sizeof(uint32_t), &zero_cnt, 0, NULL, NULL);

        cl_event ev_k1 = NULL, ev_k2 = NULL, ev_k3 = NULL;
        uint32_t n_tiles_in_batch = 0U;
#ifdef _OPENMP
        double t_k = omp_get_wtime();
#endif
        for (uint32_t seg_off = 0U; seg_off < cur_segs; seg_off += tile_segs) {
            uint32_t t_cnt = cur_segs - seg_off;
            if (t_cnt > tile_segs) t_cnt = tile_segs;
            uint64_t tile_b0    = batch_b0 + (uint64_t)seg_off * (uint64_t)seg_bytes;
            uint32_t tile_bytes = t_cnt * seg_bytes;
            size_t   gws_k13    = (size_t)t_cnt * lws;
            int      sample_ev  = (g_ctx.profiling_ok && seg_off == 0U) ? 1 : 0;

            g_cl.clSetKernelArg(g_ctx.k1_small, 5, sizeof(cl_ulong), &tile_b0);
            g_cl.clSetKernelArg(g_ctx.k1_small, 6, sizeof(cl_uint), &t_cnt);
            if (g_cl.clEnqueueNDRangeKernel(g_ctx.queue, g_ctx.k1_small, 1, NULL, &gws_k13, &lws, 0, NULL, sample_ev ? &ev_k1 : NULL) != CL_SUCCESS) {
                err_code = -21;
                break;
            }

            if (gws_k2 > 0) {
                g_cl.clSetKernelArg(g_ctx.k2_large, 4, sizeof(cl_ulong), &tile_b0);
                g_cl.clSetKernelArg(g_ctx.k2_large, 5, sizeof(cl_uint), &tile_bytes);
                if (g_cl.clEnqueueNDRangeKernel(g_ctx.queue, g_ctx.k2_large, 1, NULL, &gws_k2, &lws, 0, NULL, sample_ev ? &ev_k2 : NULL) != CL_SUCCESS) {
                    err_code = -22;
                    break;
                }
            }

            g_cl.clSetKernelArg(k3_active, 2, sizeof(cl_ulong), &tile_b0);
            g_cl.clSetKernelArg(k3_active, 3, sizeof(cl_uint), &t_cnt);
            g_cl.clSetKernelArg(k3_active, 4, sizeof(cl_uint), &seg_off);
            if (g_cl.clEnqueueNDRangeKernel(g_ctx.queue, k3_active, 1, NULL, &gws_k13, &lws, 0, NULL, sample_ev ? &ev_k3 : NULL) != CL_SUCCESS) {
                err_code = -23;
                break;
            }
            n_tiles_in_batch++;
        }
        if (err_code != 0) {
            if (ev_k1) g_cl.clReleaseEvent(ev_k1);
            if (ev_k2) g_cl.clReleaseEvent(ev_k2);
            if (ev_k3) g_cl.clReleaseEvent(ev_k3);
            break;
        }

        g_cl.clFlush(g_ctx.queue);

        if (prev_valid) {
            for (uint32_t s = 0U; s < prev_segs; s++) {
                tot_waves += h_stats[prev_slot][s].waves;
                tot_act   += h_stats[prev_slot][s].act_long;
                tot_sleep += h_stats[prev_slot][s].sleep_r;
            }
            if (prev_hit_cnt > 0U) {
                if (hit_cb != NULL) {
                    int cb_rc = hit_cb(h_hits[prev_slot], prev_hit_cnt, hit_cb_ctx);
                    if (cb_rc != 0) {
                        err_code = (cb_rc == WAVE_ERR_CANCELLED) ? WAVE_ERR_CANCELLED : -53;
                        g_cl.clFinish(g_ctx.queue);
                        if (ev_k1) g_cl.clReleaseEvent(ev_k1);
                        if (ev_k2) g_cl.clReleaseEvent(ev_k2);
                        if (ev_k3) g_cl.clReleaseEvent(ev_k3);
                        break;
                    }
                } else if (win_bits != NULL) {
                    apply_gpu_hits_atomic_2t(win_bits, bl, h_hits[prev_slot], prev_hit_cnt);
                }
            }
            if (live_waves_ptr) {
                __atomic_store_n(live_waves_ptr, tot_waves, __ATOMIC_RELAXED);
            }
            if (live_pct_x10_ptr && num_batches > 0ULL) {
                uint32_t pct10 = (uint32_t)((bi * 1000ULL) / num_batches);
                __atomic_store_n(live_pct_x10_ptr, pct10, __ATOMIC_RELAXED);
            }
        }

        uint32_t got_hits = 0U;
        if (g_cl.clEnqueueReadBuffer(g_ctx.queue, g_ctx.d_hit_cnt, CL_TRUE, 0, sizeof(uint32_t), &got_hits, 0, NULL, NULL) != CL_SUCCESS) {
            if (ev_k1) g_cl.clReleaseEvent(ev_k1);
            if (ev_k2) g_cl.clReleaseEvent(ev_k2);
            if (ev_k3) g_cl.clReleaseEvent(ev_k3);
            err_code = -24;
            break;
        }

        if (g_ctx.profiling_ok && (ev_k1 || ev_k2 || ev_k3)) {
            double mul_t = (double)n_tiles_in_batch;
            acc_k1 += event_elapsed_sec(ev_k1) * mul_t;
            acc_k2 += event_elapsed_sec(ev_k2) * mul_t;
            acc_k3 += event_elapsed_sec(ev_k3) * mul_t;
        }
#ifdef _OPENMP
        else {
            double dt_batch = omp_get_wtime() - t_k;
            acc_k1 += dt_batch * 0.40;
            acc_k2 += dt_batch * 0.25;
            acc_k3 += dt_batch * 0.35;
        }
#endif
        if (ev_k1) g_cl.clReleaseEvent(ev_k1);
        if (ev_k2) g_cl.clReleaseEvent(ev_k2);
        if (ev_k3) g_cl.clReleaseEvent(ev_k3);

        if (got_hits > gpu_max_hits) {
            err_code = -52;
            break;
        }
        if (g_cl.clEnqueueReadBuffer(g_ctx.queue, g_ctx.d_wg_stats, CL_FALSE, 0, (size_t)cur_segs * sizeof(WgStatsGpu), h_stats[cur_slot], 0, NULL, NULL) != CL_SUCCESS) {
            err_code = -25;
            break;
        }
        if (got_hits > 0U) {
            if (g_cl.clEnqueueReadBuffer(g_ctx.queue, g_ctx.d_hits, CL_FALSE, 0, (size_t)got_hits * sizeof(uint64_t), h_hits[cur_slot], 0, NULL, NULL) != CL_SUCCESS) {
                err_code = -26;
                break;
            }
        }
        g_cl.clFinish(g_ctx.queue);

        prev_valid   = 1;
        prev_slot    = cur_slot;
        prev_segs    = cur_segs;
        prev_hit_cnt = got_hits;
    }

    if (err_code == 0 && prev_valid) {
        if (gpu_is_cancelled()) {
            err_code = WAVE_ERR_CANCELLED;
        } else {
            for (uint32_t s = 0U; s < prev_segs; s++) {
                tot_waves += h_stats[prev_slot][s].waves;
                tot_act   += h_stats[prev_slot][s].act_long;
                tot_sleep += h_stats[prev_slot][s].sleep_r;
            }
            if (prev_hit_cnt > 0U) {
                if (hit_cb != NULL) {
                    int cb_rc = hit_cb(h_hits[prev_slot], prev_hit_cnt, hit_cb_ctx);
                    if (cb_rc != 0) err_code = (cb_rc == WAVE_ERR_CANCELLED) ? WAVE_ERR_CANCELLED : -53;
                } else if (win_bits != NULL) {
                    apply_gpu_hits_atomic_2t(win_bits, bl, h_hits[prev_slot], prev_hit_cnt);
                }
            }
            if (live_waves_ptr)   __atomic_store_n(live_waves_ptr, tot_waves, __ATOMIC_RELAXED);
            if (live_pct_x10_ptr) __atomic_store_n(live_pct_x10_ptr, 1000U, __ATOMIC_RELAXED);
        }
    }

    free(h_taylor);
    free(h_stats[0]);
    free(h_stats[1]);
    free(h_hits[0]);
    free(h_hits[1]);
    unlock_ctx();

    if (err_code != 0) return err_code;

    if (out_waves)    *out_waves    = tot_waves;
    if (out_short)    *out_short    = 0ULL;
    if (out_act_long) *out_act_long = tot_act;
    if (out_sleep)    *out_sleep    = tot_sleep;
    if (out_k1_sec)   *out_k1_sec   = acc_k1;
    if (out_k2_sec)   *out_k2_sec   = acc_k2;
    if (out_k3_sec)   *out_k3_sec   = acc_k3;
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
    return gpu_tail_execute_core(
        win_bits, NULL, NULL,
        cur_b_hi, cur_b_lo, bl, tail_min_p, max_base_p,
        out_waves, out_short, out_act_long, out_sleep,
        live_waves_ptr, live_pct_x10_ptr,
        out_k1_sec, out_k2_sec, out_k3_sec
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
    return gpu_tail_execute_core(
        NULL, hit_cb, hit_cb_ctx,
        cur_b_hi, cur_b_lo, super_bl, tail_min_p, max_base_p,
        out_waves, out_short, out_act_long, out_sleep,
        live_waves_ptr, live_pct_x10_ptr,
        out_k1_sec, out_k2_sec, out_k3_sec
    );
}
