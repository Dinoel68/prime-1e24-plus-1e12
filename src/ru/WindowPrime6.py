import array
import ctypes
import json
import math
import os
import shutil
import signal
import struct
import sys
import time
from datetime import datetime

C_SOURCE_FILE = "wave_sieve.c"
DLL_FILE = "wave_sieve.dll" if os.name == "nt" else "wave_sieve.so"
CHECKPOINT_128_FILE = "waves_checkpoint_128.bin"
LEGACY_CHECKPOINT_FILE = "waves_checkpoint.bin"
LOG_TXT_FILE = "prime_intervals_log.txt"
HIGH_CURSOR_FILE = "high_range_cursor.txt"
BACKWARD_CURSOR_FILE = "backward_range_cursor.txt"
SUPER_RESUME_FILE = "super_resume.json"
CONFIG_FILE = "config.json"
HW_PROFILE_FILE = "hw_profile.json"

WAVE_ERR_CANCELLED = -99


class CalculationCancelled(Exception):
    """Исключение при корректном прерывании расчёта пользователем (Ctrl+C)."""


MAX_SUPPORTED_X = 10**28

# Порог старой ветки хранения фаз в ОЗУ: до X <= 10^7 (выше — единое быстрое ядро Mod-30 с прогресс-баром)
RAM_WAVE_LIMIT_X = 10**7

# Верхняя граница пула L2 (MED_MAX_P в wave_sieve.c): до X <= 1.225*10^17 работает 100% в ОЗУ без томов на диске
IN_RAM_L2_MAX_P = 350_000_000

# Порог обновления курсоров high_range_cursor.txt / backward_range_cursor.txt (защита курсоров 10^27)
HIGH_CURSOR_MIN_X = 10**18

# Автоопределение ОЗУ и потоков (можно переопределить через config.json: None = авто)
MAX_RAM_BLOCK_GB: float | None = None
AUTO_CALIBRATE_HW: bool = True

# Переключатель гибридного режима: максимальная степень 10^k для томов на SSD.
# 26   -> на SSD хранятся тома до 10^26 (p <= 10^13), а хвост (10^13 ; sqrt(X)]
#         генерируется на лету (0 байт записи на SSD).
# 27   -> (или None) отключает гибридный режим и строит/использует waves_shard_1e27.bin.
MAX_DISK_SHARD_EXP = 26

# Переключатель GPU-ускорения хвоста L4 (через отдельный модуль gpu_tail.dll):
# True  -> хвост (p_disk ; sqrt(X)] считается на GPU параллельно с чтением томов на CPU.
# False -> принудительно отключает GPU (хвост считается на CPU).
USE_GPU_TAIL = True

# Пользовательские пути для отдельных томов (например, перенос waves_shard_1e25/26 на второй SSD).
# Если файл по указанному пути или его папка не найдены, том автоматически ищется в папке скрипта.
SHARD_CUSTOM_PATHS = {
    "waves_shard_1e26.bin": r"D:\Prime\Volna1\waves_shard_1e26.bin",
    "waves_shard_1e25.bin": r"D:\Prime\Volna1\waves_shard_1e25.bin",
}

# Настройки многоблочного «Супер-окна» (один проход по тяжёлым томам и GPU сразу на K блоков):
# SUPER_WINDOW_DIR     — папка для временных корзин (удаляются автоматически после прогона или Ctrl+C).
# SUPER_WINDOW_BLOCKS  — сколько блоков объединять в одно Супер-окно (1 = выключено, 5 или 10 = ускорение).
# SUPER_WINDOW_SPLIT_P — порог волн для Супер-окна (10^12 = тома 1e25, 1e26 и GPU-хвост = 96.4% всех волн).
SUPER_WINDOW_DIR = r"C:\Prime\Volna1\temp_hits"
SUPER_WINDOW_BLOCKS = 20
SUPER_WINDOW_SPLIT_P = 10**12

# Потоки по умолчанию (обновляется динамически под CPU текущей машины, либо задаётся в config.json)
DEFAULT_THREADS = 11
CONFIG_THREADS_OVERRIDE: int | None = None

MASK64 = (1 << 64) - 1

# Опорные точные значения pi(X)
KNOWN_PI = {
    0: 0,
    10**1: 4,
    10**2: 25,
    10**3: 168,
    10**4: 1_229,
    10**5: 9_592,
    10**6: 78_498,
    10**7: 664_579,
    10**8: 5_761_455,
    10**9: 50_847_534,
    10**10: 455_052_511,
    10**11: 4_118_054_813,
    10**12: 37_607_912_018,
    10**13: 346_065_536_839,
    10**14: 3_204_941_750_802,
    10**15: 29_844_570_422_669,
    10**16: 279_238_341_033_925,
    10**17: 2_623_557_157_654_233,
    10**18: 24_739_954_287_740_860,
    10**19: 234_057_667_276_344_607,
    10**20: 2_220_819_602_560_918_840,
    10**21: 21_127_269_486_018_731_928,
    10**22: 201_467_286_689_315_906_290,
    10**23: 1_925_320_391_606_803_968_923,
    10**24: 18_435_599_767_349_200_867_866,
    10**25: 176_846_309_399_143_769_411_680,
    10**26: 1_699_246_750_872_437_141_327_603,
    10**27: 16_352_460_426_841_680_446_427_399,
    10**28: 157_589_269_275_973_410_412_739_598,
    10**29: 1_520_698_109_714_272_166_094_258_063,
    252_097_800_623: 10**10,
    2_760_727_302_517: 10**11,
    29_996_224_275_833: 10**12,
    323_780_508_946_331: 10**13,
    3_475_385_758_524_527: 10**14,
    37_124_508_045_065_437: 10**15,
    394_906_913_903_735_329: 10**16,
    4_185_296_581_467_695_669: 10**17,
    44_211_790_234_832_169_331: 10**18,
    465_675_465_116_607_065_549: 10**19,
    4_892_055_594_575_155_744_537: 10**20,
    51_271_091_498_016_403_471_853: 10**21,
    536_193_870_744_162_118_627_429: 10**22,
    5_596_564_467_986_980_643_073_683: 10**23,
    58_310_039_994_836_584_070_534_263: 10**24,
    606_527_267_811_189_857_426_370_533: 10**25,
}

# Раздельные тома базы волн по степеням (по ~1 байту на волну, дельта-сжатие):
SHARD_SPECS = [
    ("waves_shard_1e18.bin", 18, math.isqrt(10**18)),  # [5 .. 1 000 000 000] (~48.5 МБ)
    ("waves_shard_1e19.bin", 19, math.isqrt(10**19)),  # (10^9 .. 3 162 277 660] (~96.3 МБ)
    ("waves_shard_1e20.bin", 20, math.isqrt(10**20)),  # (3.16e9 .. 10^10] (~289.1 МБ)
    ("waves_shard_1e21.bin", 21, math.isqrt(10**21)),  # (10^10 .. 31 622 776 601] (~869.9 МБ)
    ("waves_shard_1e22.bin", 22, math.isqrt(10**22)),  # (3.16e10 .. 10^11] (~2.56 ГБ)
    ("waves_shard_1e23.bin", 23, math.isqrt(10**23)),  # (10^11 .. 316 227 766 016] (~7.72 ГБ)
    ("waves_shard_1e24.bin", 24, math.isqrt(10**24)),  # (3.16e11 .. 10^12] (~23.47 ГБ)
    ("waves_shard_1e25.bin", 25, math.isqrt(10**25)),  # (10^12 .. 3 162 277 660 168] (~71.1 ГБ)
    ("waves_shard_1e26.bin", 26, math.isqrt(10**26)),  # (3.16e12 .. 10^13] (~245 ГБ)
    ("waves_shard_1e27.bin", 27, math.isqrt(10**27)),  # (10^13 .. 31 622 776 601 683]
]


def get_system_ram_bytes() -> tuple[int, int] | None:
    """Возвращает (total_ram_bytes, avail_ram_bytes) для Windows и Linux без сторонних библиотек."""
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                return int(ms.ullTotalPhys), int(ms.ullAvailPhys)
        except Exception:
            return None
    else:
        try:
            mem_total = mem_avail = mem_free = 0
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        mem_total = int(line.split()[1]) * 1024
                    elif line.startswith("MemAvailable:"):
                        mem_avail = int(line.split()[1]) * 1024
                    elif line.startswith("MemFree:"):
                        mem_free = int(line.split()[1]) * 1024
            if mem_total > 0:
                return mem_total, (mem_avail if mem_avail > 0 else mem_free)
        except Exception:
            return None
    return None


def choose_default_threads(max_hw_threads: int) -> int:
    """Подбирает безопасное число рабочих потоков CPU на любой машине (оставляя запас ОС)."""
    if CONFIG_THREADS_OVERRIDE is not None and CONFIG_THREADS_OVERRIDE >= 1:
        return max(1, min(max_hw_threads, int(CONFIG_THREADS_OVERRIDE)))
    if max_hw_threads <= 2:
        return 1
    if max_hw_threads <= 16:
        return max_hw_threads - 1
    if max_hw_threads <= 32:
        return max_hw_threads - 2
    return max_hw_threads - 4


def get_config_filepath() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, CONFIG_FILE)


def load_or_create_config() -> dict:
    r"""
    Загружает переносимый config.json рядом со скриптом (или создаёт его автоматически при первом запуске).
    На ПК с уже настроенными путями D:\Prime\Volna1 / C:\Prime\Volna1 сохраняет их,
    а на любом новом ПК автоматически выбирает локальную папку скрипта и безопасные лимиты ОЗУ.
    """
    global MAX_DISK_SHARD_EXP, USE_GPU_TAIL, SHARD_CUSTOM_PATHS
    global SUPER_WINDOW_DIR, SUPER_WINDOW_BLOCKS, SUPER_WINDOW_SPLIT_P
    global MAX_RAM_BLOCK_GB, CONFIG_THREADS_OVERRIDE, DEFAULT_THREADS, AUTO_CALIBRATE_HW

    cfg_path = get_config_filepath()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg, dict):
                if "max_disk_shard_exp" in cfg:
                    val = cfg["max_disk_shard_exp"]
                    MAX_DISK_SHARD_EXP = None if val is None else int(val)
                if "use_gpu_tail" in cfg:
                    USE_GPU_TAIL = bool(cfg["use_gpu_tail"])
                if isinstance(cfg.get("shard_custom_paths"), dict):
                    SHARD_CUSTOM_PATHS = {str(k): str(v) for k, v in cfg["shard_custom_paths"].items()}
                if "super_window_dir" in cfg and cfg["super_window_dir"]:
                    sw_dir = str(cfg["super_window_dir"])
                    if not os.path.isabs(sw_dir):
                        sw_dir = os.path.join(script_dir, sw_dir)
                    SUPER_WINDOW_DIR = sw_dir
                if "super_window_blocks" in cfg and cfg["super_window_blocks"] is not None:
                    SUPER_WINDOW_BLOCKS = max(1, int(cfg["super_window_blocks"]))
                if "super_window_split_p" in cfg and cfg["super_window_split_p"] is not None:
                    SUPER_WINDOW_SPLIT_P = int(cfg["super_window_split_p"])
                if "max_ram_block_gb" in cfg:
                    v_gb = cfg["max_ram_block_gb"]
                    MAX_RAM_BLOCK_GB = None if v_gb is None else float(v_gb)
                if "threads" in cfg:
                    v_t = cfg["threads"]
                    CONFIG_THREADS_OVERRIDE = None if v_t is None else int(v_t)
                if "auto_calibrate" in cfg:
                    AUTO_CALIBRATE_HW = bool(cfg["auto_calibrate"])
                return cfg
        except Exception as exc:
            print(f"[Предупреждение] Не удалось прочитать {CONFIG_FILE} ({exc}) — использованы значения по умолчанию.")

    # Автоконфигурация при первом запуске на данном ПК
    detected_custom = {}
    for fname, cand in SHARD_CUSTOM_PATHS.items():
        if os.path.exists(cand) or os.path.isdir(os.path.dirname(cand)):
            detected_custom[fname] = cand
    SHARD_CUSTOM_PATHS = detected_custom

    legacy_sw_parent = os.path.dirname(SUPER_WINDOW_DIR)
    if not (os.path.isdir(SUPER_WINDOW_DIR) or (legacy_sw_parent and os.path.isdir(legacy_sw_parent))):
        SUPER_WINDOW_DIR = os.path.join(script_dir, "temp_hits")

    ram_info = get_system_ram_bytes()
    if ram_info is not None:
        tot_gib = ram_info[0] / (1024**3)
        if tot_gib < 10.0:
            SUPER_WINDOW_BLOCKS = min(SUPER_WINDOW_BLOCKS, 6)
        elif tot_gib < 14.0:
            SUPER_WINDOW_BLOCKS = min(SUPER_WINDOW_BLOCKS, 10)

    cfg_out = {
        "comment": "Автоматически создано WindowPrime6 v5.5. Поля null означают автоопределение под текущий ПК.",
        "threads": CONFIG_THREADS_OVERRIDE,
        "max_ram_block_gb": MAX_RAM_BLOCK_GB,
        "auto_calibrate": AUTO_CALIBRATE_HW,
        "use_gpu_tail": USE_GPU_TAIL,
        "max_disk_shard_exp": MAX_DISK_SHARD_EXP,
        "super_window_dir": SUPER_WINDOW_DIR,
        "super_window_blocks": SUPER_WINDOW_BLOCKS,
        "super_window_split_p": SUPER_WINDOW_SPLIT_P,
        "shard_custom_paths": SHARD_CUSTOM_PATHS,
    }
    try:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg_out, f, ensure_ascii=False, indent=2)
    except OSError:
        pass
    return cfg_out


def _estimate_super_bin_bytes_per_block(blk_len_b30: int) -> int:
    """Оценивает размер временной корзины на 1 будущий блок (~14 ГиБ для блока 6.21 ГиБ)."""
    scale = max(0.15, float(blk_len_b30) / 6_666_666_670.0)
    return max(2 * 1024**3, int(14 * (1024**3) * scale))


def choose_safe_super_blocks(desired_k: int, blk_len_b30: int, check_disk: bool = True) -> int:
    """Ограничивает число блоков Супер-окна K по свободной ОЗУ и свободному месту на диске корзин."""
    if desired_k <= 1:
        return 1
    safe_k = desired_k
    ram_info = get_system_ram_bytes()
    if ram_info is not None:
        tot_b, avail_b = ram_info
        # На каждый будущий блок SuperHitWriter + потоковые буферы тратят ~108 МиБ ОЗУ
        overhead_base = blk_len_b30 + int(1.1 * 1024**3)
        budget = max(0, int(tot_b * 0.82) - overhead_base)
        budget_avail = max(0, int(avail_b * 0.85) - blk_len_b30 - int(0.6 * 1024**3))
        eff_budget = max(budget, budget_avail) if tot_b >= 15 * 1024**3 else min(budget, max(budget_avail, int(tot_b * 0.25)))
        max_k_ram = 1 + int(eff_budget // (112 * 1024 * 1024))
        safe_k = min(safe_k, max_k_ram)

    if check_disk and SUPER_WINDOW_DIR:
        try:
            probe_dir = SUPER_WINDOW_DIR
            if not os.path.isdir(probe_dir):
                probe_dir = os.path.dirname(probe_dir) or "."
            if os.path.isdir(probe_dir):
                free_b = shutil.disk_usage(probe_dir).free
                per_blk = _estimate_super_bin_bytes_per_block(blk_len_b30)
                reserve_b = 8 * 1024**3
                avail_disk = max(0, free_b - reserve_b)
                max_k_disk = 1 + int(avail_disk // per_blk)
                safe_k = min(safe_k, max_k_disk)
        except OSError:
            pass

    return max(1, safe_k)


def get_hw_profile_filepath() -> str:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(script_dir, HW_PROFILE_FILE)


def _get_hw_profile_key(lib, n_threads: int, gpu_info_str: str) -> tuple[str, dict]:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dll_path = os.path.join(script_dir, DLL_FILE)
    gpu_dll = "gpu_tail.dll" if os.name == "nt" else "gpu_tail.so"
    gpu_path = os.path.join(script_dir, gpu_dll)

    has_avx2 = has_popcnt = False
    if hasattr(lib, "get_cpu_caps_c"):
        ca = ctypes.c_int(0)
        cp = ctypes.c_int(0)
        lib.get_cpu_caps_c(ctypes.byref(ca), ctypes.byref(cp))
        has_avx2 = bool(ca.value)
        has_popcnt = bool(cp.value)

    w_mtime = int(os.path.getmtime(dll_path)) if os.path.exists(dll_path) else 0
    g_mtime = int(os.path.getmtime(gpu_path)) if (USE_GPU_TAIL and os.path.exists(gpu_path)) else 0
    gpu_tag = gpu_info_str if (USE_GPU_TAIL and gpu_info_str) else "none"
    key = f"{n_threads}T|avx2={int(has_avx2)}|gpu={gpu_tag}|w={w_mtime}|g={g_mtime}"
    meta = {
        "n_threads": int(n_threads),
        "avx2": has_avx2,
        "popcnt": has_popcnt,
        "gpu_info": gpu_tag,
        "wave_dll_mtime": w_mtime,
        "gpu_dll_mtime": g_mtime,
    }
    return key, meta


def load_saved_hw_profile_entry(lib, n_threads: int, gpu_info_str: str) -> dict | None:
    """Читает подходящий профиль из hw_profile.json и применяет его в wave_sieve.dll."""
    path = get_hw_profile_filepath()
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        profiles = data.get("profiles")
        if not isinstance(profiles, dict):
            return None
        key, _ = _get_hw_profile_key(lib, n_threads, gpu_info_str)
        entry = profiles.get(key)
        if isinstance(entry, dict) and float(entry.get("cpu_bwaves_s", 0.0)) > 0.01:
            if hasattr(lib, "set_hw_profile_c"):
                lib.set_hw_profile_c(
                    float(entry["cpu_bwaves_s"]),
                    float(entry.get("gpu_bwaves_s", 0.0)),
                    float(entry.get("gpu_sec_per_t", 0.0)),
                )
            return entry
    except Exception:
        return None
    return None


def load_or_calibrate_hw_profile(
    lib, n_threads: int, gpu_info_str: str, force_recalibrate: bool = False, quiet: bool = False
) -> dict | None:
    """
    Загружает кэшированный профиль CPU/GPU из hw_profile.json или выполняет 3-секундный
    микро-бенчмарк на текущей машине (при первом запуске, смене потоков, GPU или пересборке DLL).
    """
    if not hasattr(lib, "set_hw_profile_c") or not hasattr(lib, "benchmark_cpu_gpu_balance_c"):
        return None

    if not force_recalibrate:
        cached = load_saved_hw_profile_entry(lib, n_threads, gpu_info_str)
        if cached is not None:
            if not quiet:
                c_bw = float(cached["cpu_bwaves_s"])
                g_bw = float(cached.get("gpu_bwaves_s", 0.0))
                g_spt = float(cached.get("gpu_sec_per_t", 0.0))
                if g_bw > 0.0 and g_spt > 0.0:
                    p_star_txt = ""
                    if hasattr(lib, "preview_split_p_c"):
                        p_st = lib.preview_split_p_c(10**27 / 30.0, 5 * 6_666_666_670, 10**12, 10**13, 31_622_776_601_683, 1)
                        p_star_txt = f" | расчётный p*(10^27) = {p_st / 1e12:.2f}T"
                    print(
                        f"Профиль автобаланса (кэш)      : CPU = {c_bw:.2f} млрд волн/с | "
                        f"GPU = {g_bw:.2f} млрд волн/с ({g_spt:.1f} с/T){p_star_txt} [{HW_PROFILE_FILE}]"
                    )
                else:
                    print(f"Профиль автобаланса (кэш)      : CPU = {c_bw:.2f} млрд волн/с | GPU отключён [{HW_PROFILE_FILE}]")
            return cached

    if not AUTO_CALIBRATE_HW and not force_recalibrate:
        return None

    if not quiet:
        reason = "принудительно (--recalibrate)" if force_recalibrate else "первый запуск / изменена конфигурация"
        print(f"Автокалибровка CPU/GPU (~3 с)  : {reason} ({n_threads} потоков)...", end="", flush=True)

    c_bw = ctypes.c_double(0.0)
    g_bw = ctypes.c_double(0.0)
    g_spt = ctypes.c_double(0.0)
    c_sec = ctypes.c_double(0.0)
    g_sec = ctypes.c_double(0.0)
    t0 = time.perf_counter()
    rc = lib.benchmark_cpu_gpu_balance_c(
        int(n_threads),
        ctypes.byref(c_bw),
        ctypes.byref(g_bw),
        ctypes.byref(g_spt),
        ctypes.byref(c_sec),
        ctypes.byref(g_sec),
    )
    dt_all = time.perf_counter() - t0
    if rc != 0:
        if not quiet:
            print(f" пропущено (код {rc})")
        return None

    key, meta = _get_hw_profile_key(lib, n_threads, gpu_info_str)
    entry = {
        "calibrated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cpu_bwaves_s": round(c_bw.value, 4),
        "gpu_bwaves_s": round(g_bw.value, 4),
        "gpu_sec_per_t": round(g_spt.value, 2),
        "cpu_bench_sec": round(c_sec.value, 3),
        "gpu_bench_sec": round(g_sec.value, 3),
        "total_bench_sec": round(dt_all, 3),
        "meta": meta,
    }

    path = get_hw_profile_filepath()
    store = {"version": 1, "profiles": {}}
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                old_data = json.load(f)
            if isinstance(old_data, dict) and old_data.get("version") == 1 and isinstance(old_data.get("profiles"), dict):
                store = old_data
        except Exception:
            pass
    store["profiles"][key] = entry
    try:
        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(store, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    except OSError:
        pass

    if not quiet:
        if g_bw.value > 0.0 and g_spt.value > 0.0:
            p_star_txt = ""
            if hasattr(lib, "preview_split_p_c"):
                p_st = lib.preview_split_p_c(10**27 / 30.0, 5 * 6_666_666_670, 10**12, 10**13, 31_622_776_601_683, 1)
                p_star_txt = f" | расчётный p*(10^27) = {p_st / 1e12:.2f}T"
            print(
                f" готово за {dt_all:.1f} с\n"
                f"Профиль автобаланса (замер)    : CPU = {c_bw.value:.2f} млрд волн/с | "
                f"GPU = {g_bw.value:.2f} млрд волн/с ({g_spt.value:.1f} с/T){p_star_txt} -> {HW_PROFILE_FILE}"
            )
        else:
            print(
                f" готово за {dt_all:.1f} с\n"
                f"Профиль автобаланса (замер)    : CPU = {c_bw.value:.2f} млрд волн/с | GPU не активен -> {HW_PROFILE_FILE}"
            )
    return entry

_MR_BASES_25 = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
    43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)


def _is_prime_mr25(n: int) -> bool:
    """Детерминированный тест Миллера — Рабина (25 оснований до 97) для чисел до 10^29+."""
    if n < 2:
        return False
    for p in _MR_BASES_25:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES_25:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime_after(x: int) -> int:
    if x < 2:
        return 2
    if x == 2:
        return 3
    cand = x + 1 if (x & 1) == 0 else x + 2
    while not _is_prime_mr25(cand):
        cand += 2
    return cand


def _prev_prime_at_or_before(x: int) -> int | None:
    if x < 2:
        return None
    if x == 2:
        return 2
    cand = x if (x & 1) else x - 1
    while cand >= 3:
        if _is_prime_mr25(cand):
            return cand
        cand -= 2
    return 2


def fmt(n: int) -> str:
    """Форматирует целое число с пробелом в качестве разделителя разрядов."""
    return f"{n:,}".replace(",", " ")


def fmt_bytes(b: int) -> str:
    """Форматирует объём в КБ / МБ / ГБ."""
    if b < 1024 * 1024:
        return f"{b / 1024:.1f} КБ"
    if b < 1024**3:
        return f"{b / (1024**2):.1f} МБ"
    return f"{b / (1024**3):.2f} ГБ"


def split128(val: int) -> tuple[int, int]:
    return (val >> 64) & MASK64, val & MASK64


def join128(hi: int, lo: int) -> int:
    return (hi << 64) | lo


def ptr_u64(arr: array.array):
    return ctypes.cast(arr.buffer_info()[0], ctypes.POINTER(ctypes.c_uint64))


def parse_number(text: str) -> int:
    """Распознаёт выражения вида 10^24 + 5 259 000 000, 7.65*10^12, 2*10**11, 1e18 - 100."""
    import ast
    from decimal import Decimal, localcontext
    import operator

    s = text.strip().replace(" ", "").replace("_", "").replace(",", "")
    s = s.replace("^", "**")

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Pow: lambda a, b: a ** int(b),
    }

    with localcontext() as ctx:
        ctx.prec = 100

        def eval_node(node):
            if isinstance(node, ast.Expression):
                return eval_node(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return Decimal(str(node.value))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                val = eval_node(node.operand)
                return val if isinstance(node.op, ast.UAdd) else -val
            if isinstance(node, ast.BinOp) and type(node.op) in ops:
                return ops[type(node.op)](eval_node(node.left), eval_node(node.right))
            raise ValueError(f"Неподдерживаемое выражение: {text}")

        total = eval_node(ast.parse(s, mode="eval"))
        if total != int(total):
            raise ValueError(f"Число должно быть целым, получено: {total}")
        return int(total)


def is_gpu_dll_ready() -> bool:
    if not USE_GPU_TAIL:
        return False
    script_dir = os.path.dirname(os.path.abspath(__file__))
    gpu_dll = "gpu_tail.dll" if os.name == "nt" else "gpu_tail.so"
    return os.path.exists(os.path.join(script_dir, gpu_dll))


def reset_c_cancel(lib) -> None:
    """Сбрасывает флаг отмены в C DLL и регистрирует обработчик Ctrl+C."""
    if hasattr(lib, "reset_cancel_c"):
        lib.reset_cancel_c()


def install_python_sigint_bridge(lib) -> None:
    """На POSIX пробрасывает SIGINT в C DLL; на Windows работает SetConsoleCtrlHandler в DLL."""
    if os.name != "nt" and hasattr(lib, "request_cancel_c"):
        def _on_sigint(_signum, _frame):
            lib.request_cancel_c()
            raise KeyboardInterrupt
        try:
            signal.signal(signal.SIGINT, _on_sigint)
        except Exception:
            pass


def compile_or_load_dll():
    """Загружает предварительно собранную библиотеку wave_sieve.dll (автокомпиляция отключена)."""
    os.environ["WAVE_USE_GPU_TAIL"] = "1" if USE_GPU_TAIL else "0"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    dll_path = os.path.join(script_dir, DLL_FILE)
    c_path = os.path.join(script_dir, C_SOURCE_FILE)

    if not os.path.exists(dll_path):
        raise FileNotFoundError(
            f"Не найдена библиотека {dll_path}.\n"
            "Соберите её вручную в PowerShell командой:\n"
            '  & "C:\\mingw64\\bin\\gcc.exe" -O3 -shared -static -fopenmp -march=x86-64 -mtune=generic wave_sieve.c -o wave_sieve.dll'
        )
    if os.path.exists(c_path) and os.path.getmtime(c_path) > os.path.getmtime(dll_path) + 1.0:
        print(
            f"[Внимание] Исходник {C_SOURCE_FILE} новее {DLL_FILE}. "
            "Автосборка отключена — при необходимости пересоберите DLL вручную."
        )

    lib = ctypes.CDLL(dll_path)

    lib.get_openmp_info_c.argtypes = []
    lib.get_openmp_info_c.restype = ctypes.c_int

    if hasattr(lib, "get_cpu_caps_c"):
        lib.get_cpu_caps_c.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        lib.get_cpu_caps_c.restype = None

    if hasattr(lib, "set_hw_profile_c"):
        lib.set_hw_profile_c.argtypes = [ctypes.c_double, ctypes.c_double, ctypes.c_double]
        lib.set_hw_profile_c.restype = None

    if hasattr(lib, "benchmark_cpu_gpu_balance_c"):
        lib.benchmark_cpu_gpu_balance_c.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.benchmark_cpu_gpu_balance_c.restype = ctypes.c_int

    if hasattr(lib, "preview_split_p_c"):
        lib.preview_split_p_c.argtypes = [
            ctypes.c_double,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_int,
        ]
        lib.preview_split_p_c.restype = ctypes.c_uint64

    if hasattr(lib, "reset_cancel_c"):
        lib.reset_cancel_c.argtypes = []
        lib.reset_cancel_c.restype = None
    if hasattr(lib, "request_cancel_c"):
        lib.request_cancel_c.argtypes = []
        lib.request_cancel_c.restype = None
    if hasattr(lib, "is_cancelled_c"):
        lib.is_cancelled_c.argtypes = []
        lib.is_cancelled_c.restype = ctypes.c_int

    if hasattr(lib, "get_gpu_tail_info_c"):
        lib.get_gpu_tail_info_c.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.get_gpu_tail_info_c.restype = ctypes.c_int

    lib.generate_base_primes_c.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64,
    ]
    lib.generate_base_primes_c.restype = ctypes.c_uint64

    lib.init_waves_c.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
    ]
    lib.init_waves_c.restype = None

    lib.sieve_wave_range_c.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.sieve_wave_range_c.restype = ctypes.c_int64

    lib.build_or_append_shard_c.argtypes = [
        ctypes.c_char_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.build_or_append_shard_c.restype = ctypes.c_int64

    lib.ensure_shard_index_c.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.ensure_shard_index_c.restype = ctypes.c_int64

    SIEVE_CB_TYPE = ctypes.CFUNCTYPE(
        None,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_double,
    )
    lib.SIEVE_CB_TYPE = SIEVE_CB_TYPE

    lib.sieve_from_shards_mod30_c.argtypes = [
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        SIEVE_CB_TYPE,
    ]
    lib.sieve_from_shards_mod30_c.restype = ctypes.c_int64

    if hasattr(lib, "sieve_super_window_mod30_c"):
        lib.sieve_super_window_mod30_c.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            SIEVE_CB_TYPE,
        ]
        lib.sieve_super_window_mod30_c.restype = ctypes.c_int64

    SUPER_BLOCK_DONE_CB_TYPE = ctypes.CFUNCTYPE(
        None,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_double, ctypes.c_double,
    )
    lib.SUPER_BLOCK_DONE_CB_TYPE = SUPER_BLOCK_DONE_CB_TYPE

    if hasattr(lib, "sieve_super_window_ex_c"):
        lib.sieve_super_window_ex_c.argtypes = [
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            SIEVE_CB_TYPE,
            SUPER_BLOCK_DONE_CB_TYPE,
        ]
        lib.sieve_super_window_ex_c.restype = ctypes.c_int64

    reset_c_cancel(lib)
    install_python_sigint_bridge(lib)
    # Если hw_profile.json уже существует, сразу подгружаем профиль для дефолтного числа потоков (актуально для FindNthPrime.py)
    try:
        g_info_pre = ""
        if USE_GPU_TAIL and hasattr(lib, "get_gpu_tail_info_c"):
            gb_pre = ctypes.create_string_buffer(256)
            if lib.get_gpu_tail_info_c(gb_pre, 256) == 0:
                g_info_pre = gb_pre.value.decode("utf-8", errors="replace")
        load_saved_hw_profile_entry(lib, choose_default_threads(lib.get_openmp_info_c()), g_info_pre)
    except Exception:
        pass
    return lib


def choose_auto_block(x_end: int, total_units: int, is_mod30: bool) -> int:
    """
    Универсальный автовыбор размера блока под ОЗУ текущего компьютера:
    - Для малых X <= RAM_WAVE_LIMIT_X: в нечётных индексах m (1 бит/индекс).
    - Для колеса Mod-30 (1 байт = 30 чисел): автоматически масштабируется от доступной ОЗУ
      (от ~64 МБ на 4 ГБ ПК до 6.21 ГБ [L=2*10^11] на 16 ГБ и до 7.45 ГБ [L=2.4*10^11] на 32+ ГБ ПК).
    """
    if is_mod30:
        if MAX_RAM_BLOCK_GB is not None and MAX_RAM_BLOCK_GB > 0:
            target = int(MAX_RAM_BLOCK_GB * (1024**3))
        else:
            ram_info = get_system_ram_bytes()
            if ram_info is None:
                target = 6_666_666_670
            else:
                tot_b, avail_b = ram_info
                tot_gib = tot_b / (1024**3)
                avail_gib = avail_b / (1024**3)
                if tot_gib >= 24.0 and avail_gib >= 10.5:
                    target = 8_000_000_000      # ~7.45 ГиБ -> L = 2.4*10^11
                elif tot_gib >= 14.0 and avail_gib >= 7.5:
                    target = 6_666_666_670      # ~6.21 ГиБ -> L = 2.0*10^11 (оптимум 16 ГБ ПК)
                elif tot_gib >= 10.0 and avail_gib >= 4.5:
                    target = 3_333_333_334      # ~3.10 ГиБ -> L = 1.0*10^11
                elif tot_gib >= 6.5 and avail_gib >= 2.8:
                    target = 2_000_000_000      # ~1.86 ГиБ -> L = 6.0*10^10 (ноутбук 8 ГБ)
                else:
                    budget = int(min(tot_b * 0.30, avail_b * 0.50))
                    target = max(66_666_667, min(budget, 1_000_000_000))
        target = max(66_666_667, min(target, 8_589_934_592))
    elif x_end <= 10**12:
        target = 25_000_000     # ~3.1 МБ ОЗУ
    elif x_end <= 10**14:
        target = 100_000_000    # ~12.5 МБ ОЗУ
    else:
        target = 500_000_000    # ~62.5 МБ ОЗУ
    return max(1, min(total_units, target))


def generate_primes_c_array(lib, min_p: int, max_p: int) -> array.array:
    """Генерирует массив uint64 базовых простых [min_p, max_p] для X <= 10^18."""
    if max_p < 5 or max_p < min_p:
        return array.array("Q")
    if min_p < 5:
        min_p = 5
    span = max_p - min_p + 1
    est = int(span / max(1.0, math.log(max_p) - 1.2)) + 1024
    est = max(est, 4096)
    buf = array.array("Q", [0]) * est
    cnt = lib.generate_base_primes_c(min_p, max_p, ptr_u64(buf), est)
    if cnt == MASK64:
        raise MemoryError("Недостаточно памяти для генерации базовых простых.")
    if cnt > est:
        buf = array.array("Q", [0]) * int(cnt + 16)
        cnt = lib.generate_base_primes_c(min_p, max_p, ptr_u64(buf), len(buf))
    del buf[cnt:]
    return buf


def peek_checkpoint_128(filename: str) -> tuple[int, int, int] | None:
    """Мгновенно читает только 48-байтный заголовок waves_checkpoint_128.bin: (m_saved, pi_saved, n_waves)."""
    if not os.path.exists(filename):
        return None
    try:
        with open(filename, "rb") as f:
            magic = f.read(8)
            if magic != b"WV128\x00\x00\x00":
                return None
            ms_hi, ms_lo, pi_hi, pi_lo, n_waves = struct.unpack("<QQQQQ", f.read(40))
        return join128(ms_hi, ms_lo), join128(pi_hi, pi_lo), int(n_waves)
    except Exception:
        return None


def save_checkpoint_128(filename: str, m_next_start: int, pi_total: int,
                        primes: array.array, h1_hi: array.array, h1_lo: array.array,
                        h2_hi: array.array, h2_lo: array.array,
                        allow_downgrade: bool = False) -> bool:
    """
    Атомарно сохраняет 128-битную контрольную точку.
    По умолчанию защищает существующий файл от перезаписи более низкой отметкой X.
    """
    if not allow_downgrade:
        existing = peek_checkpoint_128(filename)
        if existing is not None and existing[0] > m_next_start:
            print(
                f"  [Защита чекпоинта] {filename} уже на более высокой отметке "
                f"X = {fmt(2 * existing[0])} — перезапись отметкой X = {fmt(2 * m_next_start)} отменена."
            )
            return False

    ms_hi, ms_lo = split128(m_next_start)
    pi_hi, pi_lo = split128(pi_total)
    n_waves = len(primes)
    tmp_path = filename + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(b"WV128\x00\x00\x00")
        f.write(struct.pack("<QQQQQ", ms_hi, ms_lo, pi_hi, pi_lo, n_waves))
        if n_waves > 0:
            primes.tofile(f)
            h1_hi.tofile(f)
            h1_lo.tofile(f)
            h2_hi.tofile(f)
            h2_lo.tofile(f)
        f.flush()
    os.replace(tmp_path, filename)
    return True


def load_checkpoint_128(filename: str):
    """Загружает 128-битную контрольную точку (для X <= 10^18)."""
    with open(filename, "rb") as f:
        magic = f.read(8)
        if magic != b"WV128\x00\x00\x00":
            raise ValueError("Неверный формат файла контрольной точки.")
        ms_hi, ms_lo, pi_hi, pi_lo, n_waves = struct.unpack("<QQQQQ", f.read(40))
        primes = array.array("Q")
        h1_hi = array.array("Q")
        h1_lo = array.array("Q")
        h2_hi = array.array("Q")
        h2_lo = array.array("Q")
        if n_waves > 0:
            primes.fromfile(f, n_waves)
            h1_hi.fromfile(f, n_waves)
            h1_lo.fromfile(f, n_waves)
            h2_hi.fromfile(f, n_waves)
            h2_lo.fromfile(f, n_waves)
    return join128(ms_hi, ms_lo), join128(pi_hi, pi_lo), primes, h1_hi, h1_lo, h2_hi, h2_lo


def save_high_cursor(x_val: int, pi_val: int, allow_downgrade: bool = False) -> bool:
    """
    Атомарно обновляет high_range_cursor.txt.
    По умолчанию защищает курсор от понижения при тестовых прогонах на меньших высотах X
    (например, тест на 10^24 не затрёт рабочий курсор на 10^27).
    """
    if not allow_downgrade:
        existing = load_high_cursor()
        if existing is not None and existing[0] > x_val:
            print(
                f"  [Защита курсора] {HIGH_CURSOR_FILE} уже на более высокой отметке "
                f"X = {fmt(existing[0])} — перезапись отметкой X = {fmt(x_val)} отменена "
                f"(результат сохранён в {LOG_TXT_FILE})."
            )
            return False

    tmp_path = HIGH_CURSOR_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(f"{x_val}\n{pi_val}\n")
        f.flush()
    os.replace(tmp_path, HIGH_CURSOR_FILE)
    return True


def load_high_cursor() -> tuple[int, int] | None:
    if not os.path.exists(HIGH_CURSOR_FILE):
        return None
    try:
        with open(HIGH_CURSOR_FILE, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) >= 2:
            return int(lines[0]), int(lines[1])
    except Exception:
        return None
    return None


def save_backward_cursor(x_val: int, pi_val: int, allow_downgrade: bool = False) -> bool:
    """
    Атомарно обновляет backward_range_cursor.txt.
    Защищает обратный курсор на высокой ветке (напр. < 10^27) от затирания тестовым
    обратным прогоном на меньшем порядке (напр. 10^24) или повторным проходом позади курсора.
    """
    if not allow_downgrade:
        existing = load_backward_cursor()
        if existing is not None:
            ex_x = existing[0]
            # Допустимо: шаг дальше назад на той же ветке (ex_x // 2 <= x_val < ex_x)
            # или переход на принципиально более высокую ветку (x_val > ex_x * 2).
            same_branch_further = (ex_x // 2 <= x_val < ex_x)
            higher_branch = (x_val > ex_x * 2)
            if not (same_branch_further or higher_branch):
                print(
                    f"  [Защита обратного курсора] {BACKWARD_CURSOR_FILE} сохранён на X = {fmt(ex_x)} — "
                    f"перезапись отметкой X = {fmt(x_val)} отменена (результат сохранён в {LOG_TXT_FILE})."
                )
                return False

    tmp_path = BACKWARD_CURSOR_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(f"{x_val}\n{pi_val}\n")
        f.flush()
    os.replace(tmp_path, BACKWARD_CURSOR_FILE)
    return True


def load_backward_cursor() -> tuple[int, int] | None:
    if not os.path.exists(BACKWARD_CURSOR_FILE):
        return None
    try:
        with open(BACKWARD_CURSOR_FILE, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        if len(lines) >= 2:
            return int(lines[0]), int(lines[1])
    except Exception:
        return None
    return None


def super_bin_path(temp_dir: str, blk_idx: int, run_tag: int) -> str:
    return os.path.join(temp_dir, f"sw_blk_{blk_idx:02d}_{run_tag}.bin")


def save_super_resume(state: dict) -> None:
    """Атомарно сохраняет состояние прерванного Супер-окна для возобновления после перезапуска ПК."""
    tmp_path = SUPER_RESUME_FILE + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp_path, SUPER_RESUME_FILE)


def load_super_resume() -> dict | None:
    """Загружает состояние незавершённого Супер-окна из super_resume.json, если оно существует."""
    if not os.path.exists(SUPER_RESUME_FILE):
        return None
    try:
        with open(SUPER_RESUME_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict) or data.get("version") != 1:
            return None
        num_blocks = int(data["num_blocks"])
        done_set = set(int(x) for x in data.get("done_blocks", []))
        if len(done_set) >= num_blocks:
            return None
        return data
    except Exception:
        return None


def inspect_super_resume_bins(state: dict) -> tuple[list[int], list[str], int]:
    """Проверяет наличие оставшихся файлов sw_blk_*.bin на диске; возвращает (rem_ids, missing_paths, total_bytes)."""
    num_blocks = int(state["num_blocks"])
    done_set = set(int(x) for x in state.get("done_blocks", []))
    temp_dir = state["temp_dir"]
    run_tag = int(state["run_tag"])
    reverse_order = bool(state.get("reverse_order", False))
    order = list(range(num_blocks - 1, -1, -1)) if reverse_order else list(range(num_blocks))
    rem_ids = [b for b in order if b not in done_set]
    missing = []
    tot_bytes = 0
    for b in rem_ids:
        p = super_bin_path(temp_dir, b, run_tag)
        if os.path.exists(p):
            tot_bytes += os.path.getsize(p)
        else:
            missing.append(p)
    return rem_ids, missing, tot_bytes


def clear_super_resume(delete_bins: bool = False) -> None:
    """Удаляет super_resume.json и (при delete_bins=True) оставшиеся временные корзины."""
    if delete_bins:
        st = load_super_resume()
        if st is not None:
            temp_dir = st.get("temp_dir", "")
            run_tag = int(st.get("run_tag", 0))
            num_blocks = int(st.get("num_blocks", 0))
            for b in range(num_blocks):
                p = super_bin_path(temp_dir, b, run_tag)
                if os.path.exists(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
    if os.path.exists(SUPER_RESUME_FILE):
        try:
            os.remove(SUPER_RESUME_FILE)
        except OSError:
            pass


def cleanup_orphaned_super_bins(temp_dir: str | None = None, quiet: bool = False) -> tuple[int, int]:
    """
    Удаляет осиротевшие временные корзины sw_blk_XX_<tag>.bin в папке Супер-окна,
    которые не принадлежат текущему активному super_resume.json (например, после аварийного
    закрытия программы или старых версий FindNthPrime без сохранения super_resume.json).
    Возвращает (deleted_count, freed_bytes).
    """
    import re

    target_dir = temp_dir or SUPER_WINDOW_DIR
    if not target_dir or not os.path.isdir(target_dir):
        return 0, 0

    protected_names: set[str] = set()
    st = load_super_resume()
    if st is not None:
        st_dir = str(st.get("temp_dir", ""))
        if st_dir and os.path.normcase(os.path.abspath(st_dir)) == os.path.normcase(os.path.abspath(target_dir)):
            run_tag = int(st.get("run_tag", 0))
            num_blocks = int(st.get("num_blocks", 0))
            done_set = set(int(x) for x in st.get("done_blocks", []))
            for b in range(num_blocks):
                if b not in done_set:
                    protected_names.add(f"sw_blk_{b:02d}_{run_tag}.bin")

    pat = re.compile(r"^sw_blk_\d+_\d+\.bin$", re.IGNORECASE)
    deleted = 0
    freed = 0
    try:
        entries = list(os.scandir(target_dir))
    except OSError:
        return 0, 0

    for entry in entries:
        if not entry.is_file():
            continue
        if not pat.match(entry.name):
            continue
        if entry.name in protected_names:
            continue
        try:
            sz = entry.stat().st_size
        except OSError:
            sz = 0
        try:
            os.remove(entry.path)
            deleted += 1
            freed += sz
        except OSError:
            pass

    if deleted > 0 and not quiet:
        print(
            f"  [Очистка корзин] Удалено {deleted} осиротевших файлов sw_blk_*.bin "
            f"({fmt_bytes(freed)}) в {target_dir}."
        )
    return deleted, freed


def load_pi_map_from_log() -> dict[int, int]:
    """Собирает карту известных пар X -> pi(X) из KNOWN_PI, обоих курсоров и prime_intervals_log.txt (вперёд и назад)."""
    import re

    known = {x_v: pi_v for x_v, pi_v in KNOWN_PI.items() if pi_v is not None}

    ckpt_hdr = peek_checkpoint_128(CHECKPOINT_128_FILE)
    if ckpt_hdr is not None:
        known[2 * ckpt_hdr[0]] = ckpt_hdr[1]

    for loader in (load_high_cursor, load_backward_cursor):
        cur = loader()
        if cur is not None:
            known[cur[0]] = cur[1]

    if not os.path.exists(LOG_TXT_FILE):
        return known

    pat_range = re.compile(r"Отрезок чисел\s*:\s*\(\s*([\d\s,]+?)\s*;\s*([\d\s,]+?)\s*\]")
    pat_found = re.compile(r"Найдено простых\s*:\s*([\d\s,]+)")
    pat_pi = re.compile(r"Всего простых pi\(X\)\s*:\s*([\d\s,]+?)\s*\(на отметке\s*([\d\s,]+?)\s*\)")

    def to_int(s: str) -> int:
        return int(s.replace(" ", "").replace(",", ""))

    unresolved = []
    cur_xs = cur_xe = cur_found = None
    cur_has_pi = False

    def flush_block():
        nonlocal cur_xs, cur_xe, cur_found, cur_has_pi
        if not cur_has_pi and cur_xs is not None and cur_xe is not None and cur_found is not None:
            unresolved.append((cur_xs, cur_xe, cur_found))
        cur_xs = cur_xe = cur_found = None
        cur_has_pi = False

    with open(LOG_TXT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("======"):
                flush_block()
                continue
            m_r = pat_range.search(line)
            if m_r:
                flush_block()
                cur_xs = to_int(m_r.group(1))
                cur_xe = to_int(m_r.group(2))
                continue
            if cur_xs is not None:
                m_f = pat_found.search(line)
                if m_f:
                    cur_found = to_int(m_f.group(1))
                    continue
                m_p = pat_pi.search(line)
                if m_p:
                    pi_v = to_int(m_p.group(1))
                    x_v = to_int(m_p.group(2))
                    known[x_v] = pi_v
                    cur_has_pi = True

    flush_block()

    changed = True
    while changed:
        changed = False
        for xs, xe, fnd in unresolved:
            if xs in known and xe not in known:
                known[xe] = known[xs] + fnd
                changed = True
            elif xe in known and xs not in known:
                known[xs] = known[xe] - fnd
                changed = True

    return known


def find_known_pi(x_target: int) -> int | None:
    """Возвращает точное pi(x_target) из таблицы 10^k, курсора или журнала, иначе None."""
    if x_target in KNOWN_PI:
        return KNOWN_PI[x_target]
    return load_pi_map_from_log().get(x_target)


def try_migrate_legacy_checkpoint() -> bool:
    """Конвертирует старый waves_checkpoint.bin в 128-битный формат waves_checkpoint_128.bin."""
    if os.path.exists(CHECKPOINT_128_FILE) or not os.path.exists(LEGACY_CHECKPOINT_FILE):
        return False
    print(f"Обнаружена старая база {LEGACY_CHECKPOINT_FILE} — конвертация в 128-битный формат...")
    with open(LEGACY_CHECKPOINT_FILE, "rb") as f:
        m_start, pi_total, count = struct.unpack("<QQI", f.read(20))
        primes = array.array("Q", [0]) * count
        h1_hi = array.array("Q", [0]) * count
        h1_lo = array.array("Q", [0]) * count
        h2_hi = array.array("Q", [0]) * count
        h2_lo = array.array("Q", [0]) * count
        for i in range(count):
            p, h1, h2 = struct.unpack("<IQQ", f.read(20))
            primes[i] = p
            h1_lo[i] = h1
            h2_lo[i] = h2
    save_checkpoint_128(CHECKPOINT_128_FILE, m_start, pi_total, primes, h1_hi, h1_lo, h2_hi, h2_lo)
    print(f"Конвертация завершена: создана база {CHECKPOINT_128_FILE}.\n")
    return True


def resolve_shard_path(script_dir: str, fname: str) -> str:
    """Определяет путь к тому с учётом SHARD_CUSTOM_PATHS (например, перенесённого на второй SSD)."""
    local_path = os.path.join(script_dir, fname)
    custom_path = SHARD_CUSTOM_PATHS.get(fname)
    if custom_path:
        if os.path.exists(custom_path):
            return custom_path
        custom_dir = os.path.dirname(custom_path)
        if not os.path.exists(local_path) and custom_dir and os.path.isdir(custom_dir):
            return custom_path
    return local_path


def estimate_shard_needed_bytes(shard_path: str, prev_last_prime: int, target_p: int) -> int:
    """Оценивает, сколько дополнительных байт потребуется записать в том до target_p."""
    cur_p = prev_last_prime
    if os.path.exists(shard_path) and os.path.getsize(shard_path) >= 64:
        try:
            with open(shard_path, "rb") as f:
                magic, _, max_cov, _, _, _ = struct.unpack("<8sQQQQQ", f.read(48))
            if magic == b"WSHD0002":
                cur_p = max_cov
        except Exception:
            pass
    if target_p <= cur_p:
        return 0
    est_waves_end = target_p / max(1.0, math.log(target_p) - 1.0)
    est_waves_cur = cur_p / max(1.0, math.log(max(5, cur_p)) - 1.0)
    return max(0, int((est_waves_end - est_waves_cur) * 1.01) + 4096)


def explain_shard_error(rc: int, fname: str, file_bytes: int = 0) -> str:
    if rc == -1:
        return f"Не удалось открыть или создать файл тома {fname} (проверьте права доступа к папке)."
    if rc in (-2, -7):
        size_note = f" (успело записаться: {fmt_bytes(file_bytes)})" if file_bytes > 0 else ""
        return (
            f"ОШИБКА ЗАПИСИ НА ДИСК при формировании тома {fname}{size_note}!\n"
            f"Закончилось свободное место на диске. Освободите место и запустите программу снова — "
            f"дозапись продолжится с последней сохранённой границы."
        )
    if rc in (-3, -4, -5):
        return f"Недостаточно оперативной памяти (RAM) при сборке тома {fname} (код {rc})."
    if rc == -6:
        size_note = f" (фактический размер на диске: {fmt_bytes(file_bytes)})" if file_bytes > 0 else ""
        return (
            f"ПОВРЕЖДЁН ИЛИ ОБРЕЗАН ФАЙЛ ТОМА {fname}{size_note}!\n"
            f"Реальный размер файла на диске не совпадает с заголовком hdr.data_bytes.\n"
            f"Удалите файл {fname} (и {fname}.idx), освободите место на диске и повторите запуск."
        )
    return f"Неизвестная ошибка при работе с томом {fname} (код {rc})."


def ensure_shards_ready(lib, max_p_needed: int, n_threads: int) -> tuple[list[str], list[str], int, float, int]:
    """
    Проверяет целостность, создаёт/дописывает раздельные тома базы волн (до MAX_DISK_SHARD_EXP)
    и автоматически поддерживает актуальные индексные файлы <том>.idx (шаг 64 КиБ).
    """
    reset_c_cancel(lib)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    active_paths = []
    idx_paths = []
    total_added = 0
    prev_last_prime = 3
    disk_max_p = 5
    t0 = time.perf_counter()

    for fname, exp, shard_cap in SHARD_SPECS:
        if MAX_DISK_SHARD_EXP is not None and exp > MAX_DISK_SHARD_EXP:
            break

        target_p = min(shard_cap, max_p_needed)
        if target_p % 2 == 0:
            target_p -= 1

        full_path = resolve_shard_path(script_dir, fname)
        idx_path = full_path + ".idx"
        target_dir = os.path.dirname(full_path) or script_dir

        est_need = estimate_shard_needed_bytes(full_path, prev_last_prime, target_p)
        if est_need > 0:
            free_disk = shutil.disk_usage(target_dir).free
            if free_disk < est_need + 256 * 1024 * 1024:
                print(
                    f"\n[ПРЕДУПРЕЖДЕНИЕ] Для тома {full_path} потребуется ~{fmt_bytes(est_need)}, "
                    f"а на диске свободно только {fmt_bytes(free_disk)}!"
                )

        out_tot = ctypes.c_uint64()
        out_add = ctypes.c_uint64()
        out_last_p = ctypes.c_uint64()
        out_fbytes = ctypes.c_uint64()

        ts = time.perf_counter()
        build_threads = 1 if target_p < 200_000 else n_threads
        rc = lib.build_or_append_shard_c(
            full_path.encode("utf-8"),
            prev_last_prime,
            target_p,
            build_threads,
            ctypes.byref(out_tot),
            ctypes.byref(out_add),
            ctypes.byref(out_last_p),
            ctypes.byref(out_fbytes),
        )
        dt_s = time.perf_counter() - ts
        if rc == WAVE_ERR_CANCELLED:
            raise CalculationCancelled("Сборка тома прервана по Ctrl+C (целостность заголовка сохранена).")
        if rc != 0:
            raise RuntimeError(explain_shard_error(rc, full_path, out_fbytes.value))

        if out_add.value > 0:
            print(
                f"  [Том 10^{exp}: {full_path}] дописано +{fmt(out_add.value)} волн "
                f"(всего в томе: {fmt(out_tot.value)}, размер: {fmt_bytes(out_fbytes.value)}) за {dt_s:.2f} с"
            )

        out_idx_cnt = ctypes.c_uint64()
        out_idx_rebuilt = ctypes.c_int()
        ti = time.perf_counter()
        irc = lib.ensure_shard_index_c(
            full_path.encode("utf-8"),
            idx_path.encode("utf-8"),
            ctypes.byref(out_idx_cnt),
            ctypes.byref(out_idx_rebuilt),
        )
        dt_i = time.perf_counter() - ti
        if irc == WAVE_ERR_CANCELLED:
            raise CalculationCancelled("Построение индекса .idx прервано по Ctrl+C.")
        if irc == 0 and out_idx_rebuilt.value:
            print(
                f"  [Индекс {os.path.basename(idx_path)}] построено {fmt(out_idx_cnt.value)} опорных точек "
                f"({fmt_bytes(out_idx_cnt.value * 16 + 64)}) за {dt_i:.2f} с"
            )

        active_paths.append(full_path)
        idx_paths.append(idx_path if irc == 0 else "")
        total_added += out_add.value
        prev_last_prime = out_last_p.value
        disk_max_p = max(disk_max_p, target_p)

        if max_p_needed <= shard_cap:
            break

    return active_paths, idx_paths, total_added, time.perf_counter() - t0, disk_max_p


def format_shard_display_list(shard_paths: list[str], script_dir: str) -> list[str]:
    out = []
    norm_script = os.path.normcase(os.path.abspath(script_dir))
    for p in shard_paths:
        p_dir = os.path.normcase(os.path.dirname(os.path.abspath(p)))
        if p_dir == norm_script:
            out.append(os.path.basename(p))
        else:
            out.append(p)
    return out


def prepare_super_window_dir(max_future_blocks: int, blk_len_b30: int = 6_666_666_670) -> str | None:
    """Проверяет, очищает осиротевшие корзины и подготавливает папку временных корзин для Супер-окна."""
    if not SUPER_WINDOW_DIR or max_future_blocks <= 0:
        return None
    try:
        os.makedirs(SUPER_WINDOW_DIR, exist_ok=True)
        cleanup_orphaned_super_bins(SUPER_WINDOW_DIR, quiet=False)
        free_b = shutil.disk_usage(SUPER_WINDOW_DIR).free
        need_b = max_future_blocks * _estimate_super_bin_bytes_per_block(blk_len_b30)
        if free_b < need_b:
            print(
                f"  [Предупреждение Супер-окна] В {SUPER_WINDOW_DIR} свободно {fmt_bytes(free_b)}, "
                f"а для {max_future_blocks} буд. блоков нужно ~{fmt_bytes(need_b)} -> переход в обычный режим."
            )
            return None
        return SUPER_WINDOW_DIR
    except Exception as exc:
        print(f"  [Предупреждение Супер-окна] Недоступна папка {SUPER_WINDOW_DIR} ({exc}) -> переход в обычный режим.")
        return None


def run_super_window_c(
    lib,
    x_start: int,
    x_end: int,
    pi_before: int | None,
    n_threads: int,
    custom_block: int | None = None,
    reverse_order: bool = False,
    pi_right: int | None = None,
    on_block_done=None,
    resume_state: dict | None = None,
    mode_label: str = "Супер-окно",
    enable_resume_save: bool = True,
    update_cursor: bool = True,
    extra_resume_meta: dict | None = None,
) -> list[tuple[int, int, dict]] | None:
    """
    Выполняет просчёт многоблочного отрезка (x_start ; x_end] в режиме «Супер-окна» v5.3:
    - Проход 1 считает волны p > SUPER_WINDOW_SPLIT_P сразу на K блоков (или пропускается при resume_state).
    - Проход 2 поблочно добирает лёгкие волны || 2-поточный накат корзин и сразу фиксирует каждый блок
      через on_block_done + обновляет курсор + сохраняет super_resume.json до удаления корзины.
    """
    use_ex = hasattr(lib, "sieve_super_window_ex_c")
    if not use_ex and not hasattr(lib, "sieve_super_window_mod30_c"):
        return None

    is_resume = resume_state is not None
    if is_resume:
        x_start = int(resume_state["x_start"])
        x_end = int(resume_state["x_end"])
        blk_len = int(resume_state["blk_len"])
        num_blocks = int(resume_state["num_blocks"])
        max_base_p = int(resume_state["max_base_p"])
        split_p = int(resume_state["split_p"])
        temp_dir = str(resume_state["temp_dir"])
        run_tag = int(resume_state["run_tag"])
        reverse_order = bool(resume_state.get("reverse_order", False))
        done_blocks = set(int(x) for x in resume_state.get("done_blocks", []))
        saved_super_waves = int(resume_state["super_waves_total"])
        saved_super_act = [int(v) for v in resume_state["super_act_by_blk"]]
        saved_need_tail = int(resume_state.get("need_cpu_tail", 0))
        saved_tail_min_p = int(resume_state.get("tail_min_p", 0))
        saved_pass1_sec = float(resume_state.get("pass1_sec", 0.0))
        cur_pi_state = None if resume_state.get("cur_pi") is None else int(resume_state["cur_pi"])
        mode_label = str(resume_state.get("mode_label", mode_label))
        if extra_resume_meta is None and isinstance(resume_state.get("extra_meta"), dict):
            extra_resume_meta = resume_state.get("extra_meta")
        eff_start = max(x_start + 1, 7)
        b_start = eff_start // 30
        b_end = x_end // 30

        rem_ids, missing_paths, _ = inspect_super_resume_bins(resume_state)
        if not rem_ids:
            clear_super_resume(delete_bins=False)
            return []
        if missing_paths:
            raise FileNotFoundError(
                f"Не найдены файлы корзин для возобновления Супер-окна: {', '.join(missing_paths[:3])}"
            )
    else:
        if SUPER_WINDOW_BLOCKS <= 1 or x_end <= RAM_WAVE_LIMIT_X:
            return None
        eff_start = max(x_start + 1, 7)
        if x_end < eff_start:
            return None
        b_start = eff_start // 30
        b_end = x_end // 30
        total_b30 = b_end - b_start + 1
        blk_len = choose_auto_block(x_end, total_b30, True) if custom_block is None else min(total_b30, custom_block)
        num_blocks = (total_b30 + blk_len - 1) // blk_len
        max_base_p = math.isqrt(x_end)
        split_p = SUPER_WINDOW_SPLIT_P

        if num_blocks < 2 or max_base_p <= split_p:
            return None

        temp_dir = prepare_super_window_dir(num_blocks - 1, blk_len)
        if temp_dir is None:
            return None

        run_tag = (((os.getpid() & 0xFFFFFFFF) << 32) ^ (time.time_ns() & 0xFFFFFFFF)) & MASK64
        if run_tag == 0:
            run_tag = 1
        done_blocks = set()
        saved_super_waves = 0
        saved_super_act = [0] * num_blocks
        saved_need_tail = 0
        saved_tail_min_p = 0
        saved_pass1_sec = 0.0
        cur_pi_state = pi_right if reverse_order else pi_before

    script_dir = os.path.dirname(os.path.abspath(__file__))
    shard_paths, idx_paths, new_shard_waves, shard_sec, disk_max_p = ensure_shards_ready(lib, max_base_p, n_threads)
    max_base_odd = max_base_p if (max_base_p & 1) else max(0, max_base_p - 1)
    is_hybrid_tail = max_base_odd > disk_max_p
    gpu_ready = is_gpu_dll_ready()
    gpu_active = gpu_ready and (is_hybrid_tail or max_base_odd > 10**11)

    if is_resume:
        dir_txt = "назад" if reverse_order else "вперёд"
        print(
            f"  [Возобновление Супер-окна: {len(done_blocks)}/{num_blocks} готово, осталось {num_blocks - len(done_blocks)} бл., {dir_txt}] "
            f"Проход 1 пропущен | корзины: {temp_dir}"
        )
    else:
        if gpu_ready:
            print(
                f"  [Автобаланс CPU/GPU] Доступные тома SSD: до p = {fmt(disk_max_p)} | "
                f"верхняя граница sqrt(X) = {fmt(max_base_odd)} -> автораздел p* + гибридный Проход 2 на GPU"
            )
        elif is_hybrid_tail:
            print(
                f"  [Гибридный режим] Тома с SSD: до p = {fmt(disk_max_p)} | "
                f"хвост ({fmt(disk_max_p)} ; {fmt(max_base_odd)}] -> CPU L4 на лету"
            )
        dir_txt = "назад" if reverse_order else "вперёд"
        print(
            f"  [Супер-окно: {num_blocks} бл., {dir_txt}] Проход 1 для волн p > {fmt(split_p)} "
            f"| временные корзины: {temp_dir}"
        )

    c_paths_arr = (ctypes.c_char_p * len(shard_paths))(*[p.encode("utf-8") for p in shard_paths])
    c_idx_arr = (ctypes.c_char_p * len(idx_paths))(
        *[p.encode("utf-8") if p else None for p in idx_paths]
    )

    arr_found = (ctypes.c_uint64 * num_blocks)()
    arr_f_hi = (ctypes.c_uint64 * num_blocks)()
    arr_f_lo = (ctypes.c_uint64 * num_blocks)()
    arr_l_hi = (ctypes.c_uint64 * num_blocks)()
    arr_l_lo = (ctypes.c_uint64 * num_blocks)()
    arr_has = (ctypes.c_int * num_blocks)()
    arr_short = (ctypes.c_uint64 * num_blocks)()
    arr_act = (ctypes.c_uint64 * num_blocks)()
    arr_sleep = (ctypes.c_uint64 * num_blocks)()
    arr_bs_hi = (ctypes.c_uint64 * num_blocks)()
    arr_bs_lo = (ctypes.c_uint64 * num_blocks)()
    arr_be_hi = (ctypes.c_uint64 * num_blocks)()
    arr_be_lo = (ctypes.c_uint64 * num_blocks)()
    arr_blen = (ctypes.c_uint64 * num_blocks)()

    out_tot_waves = ctypes.c_uint64()
    out_act_blocks = ctypes.c_uint64()

    c_super_waves = ctypes.c_uint64(saved_super_waves)
    arr_super_act = (ctypes.c_uint64 * num_blocks)(*saved_super_act)
    c_need_tail = ctypes.c_int(saved_need_tail)
    c_tail_min_p = ctypes.c_uint64(saved_tail_min_p)
    skip_mask_arr = (ctypes.c_uint8 * num_blocks)(*[1 if b in done_blocks else 0 for b in range(num_blocks)])

    shard_disp = format_shard_display_list(shard_paths, script_dir)
    if gpu_active:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, Супер-окно {num_blocks} бл. + GPU OpenCL [автобаланс + Проход 2])"
    elif is_hybrid_tail:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, Супер-окно {num_blocks} бл. + CPU L4 на лету)"
    else:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, Супер-окно {num_blocks} бл., Mod-30 + Барретт + .idx)"

    blk_bounds = []
    for b in range(num_blocks):
        b_s = b_start + b * blk_len
        b_e = min(b_end, b_s + blk_len - 1)
        bx0 = x_start if b == 0 else min(x_end, b_s * 30 - 1)
        bx1 = x_end if b == num_blocks - 1 else min(x_end, (b_e + 1) * 30 - 1)
        blk_bounds.append((bx0, bx1, b_s, b_e, b_e - b_s + 1))

    committed_results: list[tuple[int, int, dict]] = []
    live_state = {
        "cur_pi": cur_pi_state,
        "pass1_sec": saved_pass1_sec,
        "step_done_count": len(done_blocks),
        "first_emitted": False,
        "cb_error": None,
    }

    def on_super_progress(blk_idx, blk_tot, b_done, b_tot, waves_done, el_sec):
        pct = min(100.0, (b_done / b_tot * 100.0)) if b_tot > 0 else 0.0
        stage_lbl = "Проход 1 (все блоки)" if blk_idx == 0 else f"Проход 2 [бл.{blk_idx}/{blk_tot}]"
        eta_str = f"{int(el_sec * (100.0 - pct) / pct)} с" if pct > 0.5 else "..."
        line = (
            f"\r  [Супер-окно | {stage_lbl}] {pct:5.1f}% "
            f"({waves_done / 1e9:.2f} млрд волн) | Прошло: {int(el_sec)} с | Осталось: ~{eta_str}   "
        )
        print(line, end="", flush=True)

    def on_c_block_done(
        b, found, f_hi, f_lo, l_hi, l_lo, has_p,
        short_w, act_l, sleep_r, tot_w, blk_sec, p1_sec,
    ):
        try:
            print()
            if not is_resume and p1_sec > 0.0:
                live_state["pass1_sec"] = float(p1_sec)
            bx0, bx1, b_s, b_e, bl_b = blk_bounds[b]
            small_added = 0
            fp = join128(f_hi, f_lo) if has_p else None
            lp = join128(l_hi, l_lo) if has_p else None
            for sp in (2, 3, 5):
                if bx0 < sp <= bx1:
                    small_added += 1
                    if fp is None or sp < fp:
                        fp = sp
                    if lp is None or sp > lp:
                        lp = sp

            tot_fnd = small_added + int(found)
            prev_pi = live_state["cur_pi"]
            if reverse_order:
                next_pi = (prev_pi - tot_fnd) if prev_pi is not None else None
                pi_mark_x = bx0
            else:
                next_pi = (prev_pi + tot_fnd) if prev_pi is not None else None
                pi_mark_x = bx1
            live_state["cur_pi"] = next_pi

            is_first_block = not live_state["first_emitted"]
            live_state["first_emitted"] = True
            live_state["step_done_count"] += 1
            step_num = live_state["step_done_count"]

            eff_p1 = live_state["pass1_sec"]
            amort_sec = (eff_p1 / max(1, num_blocks)) + max(1e-6, float(blk_sec))

            res_dict = {
                "found": tot_fnd,
                "pi_total": next_pi,
                "pi_mark_x": pi_mark_x,
                "new_waves": new_shard_waves if (is_first_block and not is_resume) else 0,
                "first_p": fp,
                "last_p": lp,
                "coord_label": "Диапазон 30-блоков B",
                "unit_label": "30-блоков",
                "rays_per_wave": 8,
                "c_start": b_s,
                "c_end": b_e,
                "blk_len": int(bl_b),
                "num_blocks": 1,
                "short_waves": int(short_w),
                "active_long_rays": int(act_l),
                "sleeping_rays": int(sleep_r),
                "total_waves": int(tot_w),
                "shard_build_sec": shard_sec if is_first_block else 0.0,
                "active_shards": shard_disp,
                "hybrid_tail_from": disk_max_p if is_hybrid_tail else None,
                "hybrid_tail_to": max_base_odd if is_hybrid_tail else None,
                "engine": engine_str,
                "blk_sec": float(blk_sec),
                "pass1_sec": eff_p1,
                "amortized_sec": amort_sec,
            }

            if update_cursor and next_pi is not None and bx1 > HIGH_CURSOR_MIN_X:
                if reverse_order:
                    save_backward_cursor(bx0, next_pi)
                else:
                    save_high_cursor(bx1, next_pi)

            if on_block_done is not None:
                on_block_done(step_num, num_blocks, bx0, bx1, res_dict, amort_sec)

            done_blocks.add(int(b))
            committed_results.append((bx0, bx1, res_dict))

            if enable_resume_save:
                if len(done_blocks) < num_blocks:
                    save_super_resume({
                        "version": 1,
                        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "x_start": str(x_start),
                        "x_end": str(x_end),
                        "blk_len": int(blk_len),
                        "num_blocks": int(num_blocks),
                        "max_base_p": int(max_base_p),
                        "split_p": int(split_p),
                        "temp_dir": temp_dir,
                        "run_tag": int(run_tag),
                        "reverse_order": bool(reverse_order),
                        "done_blocks": sorted(done_blocks),
                        "super_waves_total": int(c_super_waves.value),
                        "super_act_by_blk": [int(arr_super_act[i]) for i in range(num_blocks)],
                        "need_cpu_tail": int(c_need_tail.value),
                        "tail_min_p": int(c_tail_min_p.value),
                        "pass1_sec": float(eff_p1),
                        "cur_pi": None if next_pi is None else str(next_pi),
                        "last_x": str(pi_mark_x),
                        "mode_label": mode_label,
                        **({"extra_meta": extra_resume_meta} if extra_resume_meta else {}),
                    })
                else:
                    clear_super_resume(delete_bins=False)
        except Exception as exc:
            live_state["cb_error"] = exc

    c_progress_cb = lib.SIEVE_CB_TYPE(on_super_progress)
    c_block_done_cb = lib.SUPER_BLOCK_DONE_CB_TYPE(on_c_block_done)
    xs_hi, xs_lo = split128(eff_start)
    xe_hi, xe_lo = split128(x_end)

    reset_c_cancel(lib)
    if use_ex:
        rc = lib.sieve_super_window_ex_c(
            xs_hi, xs_lo, xe_hi, xe_lo,
            max_base_p, blk_len, split_p,
            temp_dir.encode("utf-8"),
            n_threads,
            len(shard_paths),
            c_paths_arr,
            c_idx_arr,
            num_blocks,
            1 if reverse_order else 0,
            1 if is_resume else 0,
            run_tag,
            skip_mask_arr if is_resume else None,
            ctypes.byref(c_super_waves),
            arr_super_act,
            ctypes.byref(c_need_tail),
            ctypes.byref(c_tail_min_p),
            arr_found, arr_f_hi, arr_f_lo, arr_l_hi, arr_l_lo, arr_has,
            arr_short, arr_act, arr_sleep,
            arr_bs_hi, arr_bs_lo, arr_be_hi, arr_be_lo, arr_blen,
            ctypes.byref(out_tot_waves),
            ctypes.byref(out_act_blocks),
            c_progress_cb,
            c_block_done_cb,
        )
    else:
        rc = lib.sieve_super_window_mod30_c(
            xs_hi, xs_lo, xe_hi, xe_lo,
            max_base_p, blk_len, split_p,
            temp_dir.encode("utf-8"),
            n_threads,
            len(shard_paths),
            c_paths_arr,
            c_idx_arr,
            num_blocks,
            arr_found, arr_f_hi, arr_f_lo, arr_l_hi, arr_l_lo, arr_has,
            arr_short, arr_act, arr_sleep,
            arr_bs_hi, arr_bs_lo, arr_be_hi, arr_be_lo, arr_blen,
            ctypes.byref(out_tot_waves),
            ctypes.byref(out_act_blocks),
            c_progress_cb,
        )
    print()

    if live_state["cb_error"] is not None:
        raise live_state["cb_error"]

    if rc == WAVE_ERR_CANCELLED:
        if enable_resume_save and len(done_blocks) > 0 and len(done_blocks) < num_blocks:
            rem_cnt = num_blocks - len(done_blocks)
            caller_hint = "FindNthPrime.py" if (extra_resume_meta and extra_resume_meta.get("caller") == "FindNthPrime") else "WindowPrime6.py"
            raise CalculationCancelled(
                f"Пауза Супер-окна: сохранено {len(done_blocks)}/{num_blocks} блоков в {LOG_TXT_FILE}. "
                f"Оставшиеся {rem_cnt} корзин оставлены в {temp_dir} ({SUPER_RESUME_FILE}) — "
                f"при следующем запуске {caller_hint} продолжит без повторного Прохода 1."
            )
        for b_del in range(num_blocks):
            p_del = super_bin_path(temp_dir, b_del, run_tag)
            if os.path.exists(p_del):
                try:
                    os.remove(p_del)
                except OSError:
                    pass
        raise CalculationCancelled("Расчёт Супер-окна прерван пользователем (Ctrl+C). Временные файлы удалены.")
    if rc != 0:
        raise RuntimeError(f"Ошибка в режиме Супер-окна C DLL (код {rc}).")

    if use_ex:
        if enable_resume_save and len(done_blocks) >= num_blocks:
            clear_super_resume(delete_bins=False)
        return committed_results

    # Резервная сборка результата, если подключена старая DLL без sieve_super_window_ex_c
    actual_k = int(out_act_blocks.value)
    results = []
    cur_x = x_start
    cur_pi = pi_before
    for b in range(actual_k):
        b_s = join128(arr_bs_hi[b], arr_bs_lo[b])
        b_e = join128(arr_be_hi[b], arr_be_lo[b])
        blk_x_end = x_end if (b == actual_k - 1) else min(x_end, (b_e + 1) * 30 - 1)
        small_added = 0
        fp = join128(arr_f_hi[b], arr_f_lo[b]) if arr_has[b] else None
        lp = join128(arr_l_hi[b], arr_l_lo[b]) if arr_has[b] else None
        for sp in (2, 3, 5):
            if cur_x < sp <= blk_x_end:
                small_added += 1
                if fp is None or sp < fp:
                    fp = sp
                if lp is None or sp > lp:
                    lp = sp
        tot_fnd = small_added + int(arr_found[b])
        next_pi = (cur_pi + tot_fnd) if cur_pi is not None else None
        res_dict = {
            "found": tot_fnd,
            "pi_total": next_pi,
            "new_waves": new_shard_waves if b == 0 else 0,
            "first_p": fp,
            "last_p": lp,
            "coord_label": "Диапазон 30-блоков B",
            "unit_label": "30-блоков",
            "rays_per_wave": 8,
            "c_start": b_s,
            "c_end": b_e,
            "blk_len": int(arr_blen[b]),
            "num_blocks": 1,
            "short_waves": int(arr_short[b]),
            "active_long_rays": int(arr_act[b]),
            "sleeping_rays": int(arr_sleep[b]),
            "total_waves": int(out_tot_waves.value),
            "shard_build_sec": shard_sec if b == 0 else 0.0,
            "active_shards": shard_disp,
            "hybrid_tail_from": disk_max_p if is_hybrid_tail else None,
            "hybrid_tail_to": max_base_odd if is_hybrid_tail else None,
            "engine": engine_str,
        }
        results.append((cur_x, blk_x_end, res_dict))
        cur_x = blk_x_end
        cur_pi = next_pi
    return results

def run_range_c(lib, x_start: int, x_end: int, pi_before: int | None,
                primes: array.array | None, h1_hi: array.array | None, h1_lo: array.array | None,
                h2_hi: array.array | None, h2_lo: array.array | None,
                n_threads: int, custom_block: int | None = None):
    """Выполняет просчёт отрезка (x_start ; x_end] через C DLL."""
    is_mod30 = not (x_end <= RAM_WAVE_LIMIT_X and primes is not None)
    small_primes = (2, 3, 5) if is_mod30 else (2, 3)

    small_added = 0
    first_prime = None
    last_prime = None
    for sp in small_primes:
        if x_start < sp <= x_end:
            small_added += 1
            if first_prime is None:
                first_prime = sp
            last_prime = sp

    eff_start = max(x_start + 1, 7 if is_mod30 else 5)
    if x_end < eff_start:
        pi_after = (pi_before + small_added) if pi_before is not None else None
        return {
            "found": small_added, "pi_total": pi_after, "new_waves": 0,
            "first_p": first_prime, "last_p": last_prime,
            "coord_label": "Диапазон 30-блоков B" if is_mod30 else "Диапазон индексов m",
            "unit_label": "30-блоков" if is_mod30 else "индексов",
            "rays_per_wave": 8 if is_mod30 else 2,
            "c_start": 0, "c_end": 0,
            "blk_len": 0, "num_blocks": 0, "short_waves": 0,
            "active_long_rays": 0, "sleeping_rays": 0, "total_waves": 0,
            "shard_build_sec": 0.0, "active_shards": [],
            "engine": f"C DLL ({n_threads} потоков)",
        }

    out_found = ctypes.c_uint64()
    out_f_hi, out_f_lo = ctypes.c_uint64(), ctypes.c_uint64()
    out_l_hi, out_l_lo = ctypes.c_uint64(), ctypes.c_uint64()
    out_has = ctypes.c_int()
    out_nblk = ctypes.c_uint64()
    out_short = ctypes.c_uint64()
    out_act = ctypes.c_uint64()
    out_sleep = ctypes.c_uint64()

    # =========================================================================
    # Ветка 1: X_end <= 10^18 — база фаз в ОЗУ и файле (сетка 2m + 1)
    # =========================================================================
    if not is_mod30:
        m_start = eff_start // 2
        m_end = (x_end - 1) // 2
        total_idx = m_end - m_start + 1
        blk_len = choose_auto_block(x_end, total_idx, False) if custom_block is None else min(total_idx, custom_block)

        ms_hi, ms_lo = split128(m_start)
        me_hi, me_lo = split128(m_end)

        max_p_needed = math.isqrt(x_end)
        max_p_have = primes[-1] if len(primes) > 0 else 3
        new_waves_added = 0

        if max_p_needed > max_p_have:
            new_p_arr = generate_primes_c_array(lib, max_p_have + 1, max_p_needed)
            new_waves_added = len(new_p_arr)
            if new_waves_added > 0:
                nh1_hi = array.array("Q", [0]) * new_waves_added
                nh1_lo = array.array("Q", [0]) * new_waves_added
                nh2_hi = array.array("Q", [0]) * new_waves_added
                nh2_lo = array.array("Q", [0]) * new_waves_added
                lib.init_waves_c(
                    ms_hi, ms_lo, new_waves_added,
                    ptr_u64(new_p_arr), ptr_u64(nh1_hi), ptr_u64(nh1_lo), ptr_u64(nh2_hi), ptr_u64(nh2_lo),
                    n_threads,
                )
                primes.extend(new_p_arr)
                h1_hi.extend(nh1_hi)
                h1_lo.extend(nh1_lo)
                h2_hi.extend(nh2_hi)
                h2_lo.extend(nh2_lo)

        n_waves = len(primes)
        reset_c_cancel(lib)
        rc = lib.sieve_wave_range_c(
            ms_hi, ms_lo, me_hi, me_lo, n_waves,
            ptr_u64(primes) if n_waves > 0 else None,
            ptr_u64(h1_hi) if n_waves > 0 else None,
            ptr_u64(h1_lo) if n_waves > 0 else None,
            ptr_u64(h2_hi) if n_waves > 0 else None,
            ptr_u64(h2_lo) if n_waves > 0 else None,
            blk_len,
            n_threads,
            ctypes.byref(out_found),
            ctypes.byref(out_f_hi), ctypes.byref(out_f_lo),
            ctypes.byref(out_l_hi), ctypes.byref(out_l_lo),
            ctypes.byref(out_has),
            ctypes.byref(out_nblk),
            ctypes.byref(out_short),
            ctypes.byref(out_act),
            ctypes.byref(out_sleep),
        )
        if rc == WAVE_ERR_CANCELLED:
            raise CalculationCancelled("Расчёт прерван пользователем (Ctrl+C).")
        if rc != 0:
            raise MemoryError(f"Ошибка выделения памяти в C DLL (код {rc}). Уменьшите размер блока.")

        if out_has.value:
            if first_prime is None:
                first_prime = 2 * join128(out_f_hi.value, out_f_lo.value) + 1
            last_prime = 2 * join128(out_l_hi.value, out_l_lo.value) + 1

        total_found = small_added + out_found.value
        pi_after = (pi_before + total_found) if pi_before is not None else None
        return {
            "found": total_found,
            "pi_total": pi_after,
            "new_waves": new_waves_added,
            "first_p": first_prime,
            "last_p": last_prime,
            "coord_label": "Диапазон индексов m",
            "unit_label": "индексов",
            "rays_per_wave": 2,
            "c_start": m_start,
            "c_end": m_end,
            "blk_len": blk_len,
            "num_blocks": out_nblk.value,
            "short_waves": out_short.value,
            "active_long_rays": out_act.value,
            "sleeping_rays": out_sleep.value,
            "total_waves": n_waves,
            "shard_build_sec": 0.0,
            "active_shards": [],
            "engine": f"C DLL OpenMP ({n_threads} потоков, битовое окно 1 бит/индекс)",
        }

    # =========================================================================
    # Ветка 2: X_end > 10^18 — колесо Mod-30 + 64-битный Барретт + индексные .idx
    # =========================================================================
    b_start = eff_start // 30
    b_end = x_end // 30
    total_b30 = b_end - b_start + 1
    blk_len = choose_auto_block(x_end, total_b30, True) if custom_block is None else min(total_b30, custom_block)

    xs_hi, xs_lo = split128(eff_start)
    xe_hi, xe_lo = split128(x_end)

    script_dir = os.path.dirname(os.path.abspath(__file__))
    max_base_p = math.isqrt(x_end)
    max_base_odd = max_base_p if (max_base_p & 1) else max(0, max_base_p - 1)
    pure_ram_l12 = max_base_p <= IN_RAM_L2_MAX_P
    diskless_cfg = (MAX_DISK_SHARD_EXP is not None and MAX_DISK_SHARD_EXP <= 0)

    if pure_ram_l12 or diskless_cfg:
        shard_paths, idx_paths, new_shard_waves, shard_sec, disk_max_p = [], [], 0, 0.0, min(max_base_odd, IN_RAM_L2_MAX_P)
    else:
        shard_paths, idx_paths, new_shard_waves, shard_sec, disk_max_p = ensure_shards_ready(lib, max_base_p, n_threads)

    is_hybrid_tail = (not pure_ram_l12) and (max_base_odd > disk_max_p)
    gpu_ready = is_gpu_dll_ready()
    gpu_active = gpu_ready and (not pure_ram_l12) and (is_hybrid_tail or max_base_odd > 10**11)

    if pure_ram_l12:
        print(f"  [Режим ОЗУ L1+L2 Mod-30] Все волны до sqrt(X) = {fmt(max_base_p)} просеиваются в кэше CPU (без томов на диске)")
    elif gpu_ready and max_base_odd > 10**10:
        print(
            f"  [Автобаланс CPU/GPU] Доступные тома SSD: до p = {fmt(disk_max_p)} | "
            f"верхняя граница sqrt(X) = {fmt(max_base_odd)} -> динамический раздел p* между CPU и GPU"
        )
    elif is_hybrid_tail:
        print(
            f"  [Гибридный режим] База волн до p = {fmt(disk_max_p)} | "
            f"хвост ({fmt(disk_max_p)} ; {fmt(max_base_odd)}] -> CPU L4 на лету"
        )

    if shard_paths:
        c_paths_arr = (ctypes.c_char_p * len(shard_paths))(*[p.encode("utf-8") for p in shard_paths])
        c_idx_arr = (ctypes.c_char_p * len(idx_paths))(
            *[p.encode("utf-8") if p else None for p in idx_paths]
        )
    else:
        c_paths_arr = None
        c_idx_arr = None
    out_tot_waves = ctypes.c_uint64()

    def on_sieve_progress(blk_idx, blk_tot, b_done, b_tot, waves_done, el_sec):
        pct = min(100.0, (b_done / b_tot * 100.0)) if b_tot > 0 else 0.0
        eta_str = f"{int(el_sec * (100.0 - pct) / pct)} с" if pct > 0.5 else "..."
        line = (
            f"\r  [Блок {blk_idx}/{blk_tot}] Прогресс: {pct:5.1f}% "
            f"({waves_done / 1e9:.2f} млрд волн) | Прошло: {int(el_sec)} с | Осталось: ~{eta_str}   "
        )
        print(line, end="", flush=True)

    c_progress_cb = lib.SIEVE_CB_TYPE(on_sieve_progress)

    reset_c_cancel(lib)
    rc = lib.sieve_from_shards_mod30_c(
        xs_hi, xs_lo, xe_hi, xe_lo, max_base_p, blk_len,
        n_threads,
        len(shard_paths),
        c_paths_arr,
        c_idx_arr,
        ctypes.byref(out_found),
        ctypes.byref(out_f_hi), ctypes.byref(out_f_lo),
        ctypes.byref(out_l_hi), ctypes.byref(out_l_lo),
        ctypes.byref(out_has),
        ctypes.byref(out_tot_waves),
        ctypes.byref(out_nblk),
        ctypes.byref(out_short),
        ctypes.byref(out_act),
        ctypes.byref(out_sleep),
        c_progress_cb,
    )
    print()

    if rc == WAVE_ERR_CANCELLED:
        raise CalculationCancelled("Расчёт прерван пользователем (Ctrl+C).")
    if rc != 0:
        if rc == -6:
            raise RuntimeError(
                "Один из файлов томов повреждён или обрезан по размеру относительно заголовка (код -6). "
                "Удалите неполный том и повторите запуск."
            )
        raise RuntimeError(f"Ошибка при чтении/обработке томов волн в C DLL (код {rc}).")

    if out_has.value:
        if first_prime is None:
            first_prime = join128(out_f_hi.value, out_f_lo.value)
        last_prime = join128(out_l_hi.value, out_l_lo.value)

    total_found = small_added + out_found.value
    pi_after = (pi_before + total_found) if pi_before is not None else None
    shard_disp = format_shard_display_list(shard_paths, script_dir)
    if pure_ram_l12:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, быстрый L1+L2 Mod-30 в ОЗУ, 0 томов с диска)"
    elif is_hybrid_tail:
        tail_dev = "GPU OpenCL параллельно с CPU L3" if gpu_active else "CPU L4 на лету"
        disk_lbl = "без томов" if diskless_cfg else f"тома <= 10^{MAX_DISK_SHARD_EXP}"
        engine_str = f"C DLL OpenMP ({n_threads} потоков, гибрид Mod-30: {disk_lbl} + {tail_dev})"
    else:
        engine_str = f"C DLL OpenMP ({n_threads} потоков + 1 поток чтения, колесо Mod-30 + авто-AVX2 + .idx)"

    return {
        "found": total_found,
        "pi_total": pi_after,
        "new_waves": new_shard_waves,
        "first_p": first_prime,
        "last_p": last_prime,
        "coord_label": "Диапазон 30-блоков B",
        "unit_label": "30-блоков",
        "rays_per_wave": 8,
        "c_start": b_start,
        "c_end": b_end,
        "blk_len": blk_len,
        "num_blocks": out_nblk.value,
        "short_waves": out_short.value,
        "active_long_rays": out_act.value,
        "sleeping_rays": out_sleep.value,
        "total_waves": out_tot_waves.value,
        "shard_build_sec": shard_sec,
        "active_shards": shard_disp,
        "hybrid_tail_from": disk_max_p if is_hybrid_tail else None,
        "hybrid_tail_to": max_base_odd if is_hybrid_tail else None,
        "engine": engine_str,
    }


def build_initial_state_c(lib, x_start: int, n_threads: int):
    """Формирует начальную 128-битную базу волн до x_start."""
    if x_start in KNOWN_PI and x_start > RAM_WAVE_LIMIT_X:
        return KNOWN_PI[x_start], None, None, None, None, None

    milestones = [k for k in KNOWN_PI if k <= x_start]
    base_x = max(milestones) if milestones else 0
    pi_base = KNOWN_PI[base_x]

    if x_start > RAM_WAVE_LIMIT_X:
        pi_found = find_known_pi(x_start)
        if pi_found is not None and x_start != base_x:
            print(f"Найдена опорная точка в журнале: X = {fmt(x_start)} | pi(X) = {fmt(pi_found)}")
        return pi_found, None, None, None, None, None

    eff_base = max(base_x, 4)
    m_base = (eff_base + 1) // 2
    mb_hi, mb_lo = split128(m_base)

    primes = generate_primes_c_array(lib, 5, math.isqrt(eff_base))
    n_w = len(primes)
    h1_hi = array.array("Q", [0]) * n_w
    h1_lo = array.array("Q", [0]) * n_w
    h2_hi = array.array("Q", [0]) * n_w
    h2_lo = array.array("Q", [0]) * n_w

    if n_w > 0:
        lib.init_waves_c(
            mb_hi, mb_lo, n_w,
            ptr_u64(primes), ptr_u64(h1_hi), ptr_u64(h1_lo), ptr_u64(h2_hi), ptr_u64(h2_lo),
            n_threads,
        )

    if x_start > base_x:
        print(f"Подготовка начальной базы от {fmt(base_x)} до {fmt(x_start)}...")
        res = run_range_c(lib, base_x, x_start, pi_base, primes, h1_hi, h1_lo, h2_hi, h2_lo, n_threads)
        pi_base = res["pi_total"]

    return pi_base, primes, h1_hi, h1_lo, h2_hi, h2_lo


def try_instant_answer_from_anchors(
    lo_x: int,
    hi_x: int,
    pi_map: dict[int, int],
    is_batch: bool = False,
    step_length: int | None = None,
    num_steps: int = 1,
    is_backward: bool = False,
) -> bool:
    """
    Проверяет, известны ли обе границы (lo_x ; hi_x] в KNOWN_PI, курсорах, чекпоинте или журнале.
    Если известны — мгновенно выводит точный ответ и спрашивает, нужно ли всё равно просеивать.
    Возвращает True, если расчёт можно пропустить (пользователь выбрал не просеивать).
    """
    if lo_x not in pi_map or hi_x not in pi_map:
        return False
    pi_lo = pi_map[lo_x]
    pi_hi = pi_map[hi_x]
    if pi_hi < pi_lo:
        return False

    found = pi_hi - pi_lo
    first_p = _next_prime_after(lo_x) if found > 0 else None
    if first_p is not None and first_p > hi_x:
        first_p = None
    last_p = _prev_prime_at_or_before(hi_x) if found > 0 else None
    if last_p is not None and last_p <= lo_x:
        last_p = None

    print("\n================ МГНОВЕННЫЙ ОТВЕТ ИЗ ОПОРНЫХ ТОЧЕК / ЖУРНАЛА ================")
    print(f"Отрезок чисел        : ({fmt(lo_x)} ; {fmt(hi_x)}]")
    print(f"Величина отрезка L   : {fmt(hi_x - lo_x)}")
    print(f"Найдено простых      : {fmt(found)}  (точно: pi(X2) - pi(X1))")
    print(f"Первое простое       : {fmt(first_p) if first_p is not None else 'нет'}")
    print(f"Последнее простое    : {fmt(last_p) if last_p is not None else 'нет'}")
    print(f"pi(X1) на левой гр.  : {fmt(pi_lo)}  (X1 = {fmt(lo_x)})")
    print(f"pi(X2) на правой гр. : {fmt(pi_hi)}  (X2 = {fmt(hi_x)})")

    if is_batch and step_length and num_steps > 1:
        step_rows = []
        for k in range(num_steps):
            if is_backward:
                s_hi = hi_x - k * step_length
                s_lo = s_hi - step_length
            else:
                s_lo = lo_x + k * step_length
                s_hi = s_lo + step_length
            if s_lo in pi_map and s_hi in pi_map and pi_map[s_hi] >= pi_map[s_lo]:
                step_rows.append((k + 1, s_lo, s_hi, pi_map[s_hi] - pi_map[s_lo]))
            else:
                step_rows = []
                break
        if step_rows:
            print("-----------------------------------------------------------------------------")
            print("Шаг | Границы отрезка                                            | Простых")
            for idx_s, s_lo, s_hi, s_fnd in step_rows:
                print(f"{idx_s:>3} | ({fmt(s_lo)} ; {fmt(s_hi)}] | {fmt(s_fnd)}")

    print("=============================================================================")
    ans = input(
        "Обе границы уже известны в базе опорных точек / журнале! "
        "Запустить полное просеивание всё равно? [y/N, Enter = N]: "
    ).strip().lower()
    return ans not in ("y", "yes", "д", "да")


def format_report(mode_label: str, x_start: int, x_end: int, length: int,
                  res: dict, elapsed: float) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    sieve_sec = max(1e-9, elapsed - res["shard_build_sec"])
    speed_sieve = length / sieve_sec
    speed_total = length / elapsed if elapsed > 0 else 0

    first_p_str = fmt(res["first_p"]) if res["first_p"] is not None else "нет"
    last_p_str = fmt(res["last_p"]) if res["last_p"] is not None else "нет"
    pi_mark_x = res.get("pi_mark_x", x_end)
    pi_str = (
        f"{fmt(res['pi_total'])} (на отметке {fmt(pi_mark_x)})"
        if res["pi_total"] is not None
        else "не вычислялся (старт не найден в таблице 10^k и журнале)"
    )

    total_rays = res["rays_per_wave"] * res["total_waves"] * max(1, res["num_blocks"])
    waves_detail = (
        f"коротких {fmt(res['short_waves'])} | "
        f"акт. длинных лучей {fmt(res['active_long_rays'])} | "
        f"отсечено спящих {fmt(res['sleeping_rays'])} из {fmt(total_rays)}"
    )

    shards_line = ""
    if res["active_shards"]:
        shards_list = ", ".join(res["active_shards"])
        if res.get("hybrid_tail_from") is not None:
            shards_list += f" + [хвост на лету ({fmt(res['hybrid_tail_from'])} ; {fmt(res['hybrid_tail_to'])}]]"
        shards_line = f"Подключённые тома    : {shards_list}\n"

    win_ram_bytes = res["blk_len"] if res["rays_per_wave"] == 8 else ((res["blk_len"] + 63) // 64) * 8
    win_ram_str = fmt_bytes(win_ram_bytes)

    time_line = f"Время расчёта        : {elapsed:.3f} с (скорость: {fmt(int(speed_total))} чисел/с)"
    if res["shard_build_sec"] > 0.01:
        time_line = (
            f"Время расчёта        : {elapsed:.3f} с "
            f"(поиск по томам: {sieve_sec:.3f} с [{fmt(int(speed_sieve))} чисел/с], "
            f"подготовка томов/.idx: {res['shard_build_sec']:.3f} с)"
        )

    return (
        f"========================================================================\n"
        f"Дата и время расчёта : {now_str} | Режим: {mode_label}\n"
        f"Вычислительное ядро  : {res['engine']}\n"
        f"Отрезок чисел        : ({fmt(x_start)} ; {fmt(x_end)}]\n"
        f"Величина отрезка L   : {fmt(length)}\n"
        f"{res['coord_label']:<21}: [{fmt(res['c_start'])} ; {fmt(res['c_end'])}]\n"
        f"Размер блока / кол-во: {fmt(res['blk_len'])} {res['unit_label']} [{win_ram_str} ОЗУ] x {fmt(res['num_blocks'])} бл.\n"
        f"{shards_line}"
        f"Волны исключений     : {waves_detail}\n"
        f"Найдено простых      : {fmt(res['found'])}\n"
        f"Первое простое       : {first_p_str}\n"
        f"Последнее простое    : {last_p_str}\n"
        f"Всего простых pi(X)  : {pi_str}\n"
        f"Активных волн в базе : {fmt(res['total_waves'])} (добавлено новых: {fmt(res['new_waves'])})\n"
        f"{time_line}\n"
        f"========================================================================\n"
    )


def main():
    try:
        _run_interactive_main()
    except (KeyboardInterrupt, CalculationCancelled) as exc:
        msg = str(exc).strip() or "Расчёт прерван пользователем (Ctrl+C)."
        print(f"\n[Остановлено] {msg}")
        if load_super_resume() is not None:
            print(f"Точка паузы сохранена в {SUPER_RESUME_FILE}; ранее записанные блоки в {LOG_TXT_FILE} не повреждены.")
        else:
            print("Временные файлы очищены, ранее сохранённые точки в журнале не повреждены.")


def _run_interactive_main():
    print("=== ВОЛНОВОЙ КАЛЬКУЛЯТОР ПРОСТЫХ ЧИСЕЛ v5.5 (УНИВЕРСАЛЬНЫЙ MOD-30 + АВТО-ОЗУ + АВТО-AVX2) ===")
    load_or_create_config()
    lib = compile_or_load_dll()
    try_migrate_legacy_checkpoint()

    max_hw_threads = lib.get_openmp_info_c()
    default_t = choose_default_threads(max_hw_threads)
    free_t = max_hw_threads - default_t
    free_note = f", {free_t} оставлено системе" if free_t > 0 else ""
    print(f"Доступно логических потоков CPU: {max_hw_threads} (по умолчанию используем {default_t}{free_note})")

    if hasattr(lib, "get_cpu_caps_c"):
        c_avx2 = ctypes.c_int(0)
        c_popcnt = ctypes.c_int(0)
        lib.get_cpu_caps_c(ctypes.byref(c_avx2), ctypes.byref(c_popcnt))
        isa_parts = []
        isa_parts.append("AVX2" if c_avx2.value else "SSE2/скалярный")
        if c_popcnt.value:
            isa_parts.append("POPCNT")
        print(f"Набор инструкций CPU (рантайм) : {' + '.join(isa_parts)}")

    ram_info = get_system_ram_bytes()
    if ram_info is not None:
        auto_b30 = choose_auto_block(10**27, 10**12, True)
        safe_k = choose_safe_super_blocks(SUPER_WINDOW_BLOCKS, auto_b30)
        print(
            f"Оперативная память (RAM)       : {fmt_bytes(ram_info[0])} "
            f"(свободно: {fmt_bytes(ram_info[1])} | автоблок Mod-30: {fmt_bytes(auto_b30)} | Супер-окно: до {safe_k} бл.)"
        )
    print(f"Конфигурация                   : {CONFIG_FILE} (корзины: {SUPER_WINDOW_DIR})")

    gpu_info_str = ""
    if USE_GPU_TAIL and hasattr(lib, "get_gpu_tail_info_c"):
        gbuf = ctypes.create_string_buffer(256)
        if lib.get_gpu_tail_info_c(gbuf, 256) == 0:
            gpu_info_str = gbuf.value.decode("utf-8", errors="replace")
            print(f"Ускоритель хвоста L4 (GPU)     : {gpu_info_str} [gpu_tail.dll активен]")
        else:
            print("Ускоритель хвоста L4 (GPU)     : gpu_tail.dll не найден/недоступен -> резерв CPU L4")
    elif not USE_GPU_TAIL:
        print("Ускоритель хвоста L4 (GPU)     : отключён настройкой USE_GPU_TAIL = False")
    print("Подсказка: Ctrl+C — безопасная остановка; флаг --recalibrate — повторный замер CPU/GPU.")

    raw_threads = input(f"Количество потоков [Enter = {default_t}]: ").strip()
    n_threads = default_t if raw_threads == "" else max(1, min(max_hw_threads, int(raw_threads)))

    force_recal = any(arg in ("--recalibrate", "-r") for arg in sys.argv[1:])
    load_or_calibrate_hw_profile(lib, n_threads, gpu_info_str, force_recalibrate=force_recal)

    cleanup_orphaned_super_bins()
    pending_resume = load_super_resume()
    if pending_resume is not None:
        rem_ids, missing_bins, bins_bytes = inspect_super_resume_bins(pending_resume)
        tot_k = int(pending_resume["num_blocks"])
        done_k = tot_k - len(rem_ids)
        dir_str = "НАЗАД" if pending_resume.get("reverse_order") else "ВПЕРЁД"
        print("\n================ ОБНАРУЖЕНО НЕЗАВЕРШЁННОЕ СУПЕР-ОКНО ================")
        print(f"Сохранено        : {pending_resume.get('saved_at', '?')} | Направление: {dir_str}")
        print(f"Полный отрезок   : ({fmt(int(pending_resume['x_start']))} ; {fmt(int(pending_resume['x_end']))}]")
        print(f"Готово блоков    : {done_k} из {tot_k} (осталось добрать: {len(rem_ids)})")
        if pending_resume.get("last_x") is not None and pending_resume.get("cur_pi") is not None:
            print(f"Последняя точка  : X = {fmt(int(pending_resume['last_x']))} | pi(X) = {fmt(int(pending_resume['cur_pi']))}")
        print(f"Корзины на диске : {pending_resume['temp_dir']} ({fmt_bytes(bins_bytes)})")
        if missing_bins:
            print(f"[Внимание] Отсутствуют файлы корзин ({len(missing_bins)} шт.): {missing_bins[0]}")
        print("=====================================================================")
        if not missing_bins:
            print("  1 — Продолжить прерванное Супер-окно (без повторного Прохода 1)")
            print("  2 — Удалить сохранённые корзины и начать новый расчёт")
            print("  3 — Выйти без изменений")
            rc_choice = input("Ваш выбор [1/2/3, Enter = 1]: ").strip()
        else:
            print("  2 — Очистить битое состояние паузы и начать новый расчёт")
            print("  3 — Выйти без изменений")
            rc_choice = input("Ваш выбор [2/3, Enter = 3]: ").strip() or "3"

        if rc_choice in ("", "1") and not missing_bins:
            resumed_stats = []
            t_res0 = time.perf_counter()
            base_lbl = str(pending_resume.get("mode_label", f"Супер-окно ({n_threads} потоков)"))
            is_bwd_r = bool(pending_resume.get("reverse_order", False))

            def _on_resumed_blk(step_num, tot_blks, bx0, bx1, bres, amort_sec):
                dir_tag = ", Супер-окно назад [возобн.]" if is_bwd_r else ", Супер-окно [возобн.]"
                lbl = f"{base_lbl} [блок {step_num}/{tot_blks}{dir_tag}]"
                rep = format_report(lbl, bx0, bx1, bx1 - bx0, bres, amort_sec)
                print("\n" + rep)
                with open(LOG_TXT_FILE, "a", encoding="utf-8") as lf:
                    lf.write(rep + "\n")
                    lf.flush()
                resumed_stats.append((step_num, bx0, bx1, bres["found"], amort_sec, (bx1 - bx0) / amort_sec))

            is_fnp_res = isinstance(pending_resume.get("extra_meta"), dict) and pending_resume["extra_meta"].get("caller") == "FindNthPrime"
            run_super_window_c(
                lib, 0, 0, None, n_threads,
                on_block_done=_on_resumed_blk,
                resume_state=pending_resume,
                enable_resume_save=True,
                update_cursor=not is_fnp_res,
            )
            dt_res = time.perf_counter() - t_res0
            tot_p = sum(it[2] - it[1] for it in resumed_stats)
            tot_f = sum(it[3] for it in resumed_stats)
            spd = tot_p / dt_res if dt_res > 0 else 0
            print(
                f"\nВозобновлённое Супер-окно завершено: добрано {len(resumed_stats)} бл. "
                f"({fmt(tot_p)} чисел, найдено {fmt(tot_f)} простых) за {dt_res:.1f} с "
                f"(темп добора: {fmt(int(spd))} чисел/с)."
            )
            return
        elif rc_choice == "2":
            clear_super_resume(delete_bins=True)
            print("Состояние паузы и временные корзины удалены.\n")
        else:
            print("Выход без изменений.")
            return

    print("\nВыберите режим работы:")
    _auto_b30_m = choose_auto_block(10**27, 10**12, True)
    print(f"  1 — Одиночный отрезок (автоблок до {fmt_bytes(_auto_b30_m)} ОЗУ / L = {fmt(_auto_b30_m * 30)} за 1 блок)")
    print("  2 — Пакетный режим (серия из N отрезков подряд с промежуточным сохранением)")
    mode_choice = input("Ваш выбор [1 или 2, Enter = 1]: ").strip()
    is_batch = (mode_choice == "2")

    ckpt_hdr = peek_checkpoint_128(CHECKPOINT_128_FILE)
    has_ckpt = ckpt_hdr is not None
    saved_x = None
    pi_saved = None
    primes = h1_hi = h1_lo = h2_hi = h2_lo = None
    high_cursor = load_high_cursor()
    bwd_cursor = load_backward_cursor()
    if has_ckpt:
        m_saved, pi_saved, ckpt_waves = ckpt_hdr
        saved_x = 2 * m_saved
        print(f"\nНайдена база фаз (чекпоинт): X = {fmt(saved_x)} | pi(X) = {fmt(pi_saved)} | волн: {fmt(ckpt_waves)}")
    if high_cursor is not None:
        print(f"Найдена последняя точка вперёд (> 10^18): X = {fmt(high_cursor[0])} | pi(X) = {fmt(high_cursor[1])}")
    if bwd_cursor is not None:
        print(f"Найдена последняя точка назад  (< опоры): X = {fmt(bwd_cursor[0])} | pi(X) = {fmt(bwd_cursor[1])}")

    if high_cursor is not None and (not has_ckpt or high_cursor[0] > saved_x):
        default_start_x = high_cursor[0]
        raw_start = input(f"Начальное число (Enter — с {fmt(default_start_x)}, 'b' — обратный курсор, или число): ").strip()
        if raw_start.lower() == "b" and bwd_cursor is not None:
            x_start = bwd_cursor[0]
        else:
            x_start = default_start_x if raw_start == "" else parse_number(raw_start)
    elif has_ckpt:
        raw_start = input(f"Начальное число (Enter — продолжить с {fmt(saved_x)}, или от 0 до 10^27): ").strip()
        if raw_start.lower() == "b" and bwd_cursor is not None:
            x_start = bwd_cursor[0]
        else:
            x_start = saved_x if raw_start == "" else parse_number(raw_start)
    else:
        raw_start = input("\nНачальное число (от 0 до 10^27, например 10^15 или 10^27): ").strip()
        if raw_start.lower() == "b" and bwd_cursor is not None:
            x_start = bwd_cursor[0]
        else:
            x_start = 10**15 if raw_start == "" else parse_number(raw_start)

    if x_start < 0 or x_start > MAX_SUPPORTED_X:
        print(f"Ошибка: начальное число должно быть в диапазоне от 0 до {fmt(MAX_SUPPORTED_X)}.")
        return

    raw_len = input("Величина одного отрезка L (знак '-' для хода назад, напр. 2*10^11 или -2*10^11): ").strip()
    signed_len = 10**11 if raw_len == "" else parse_number(raw_len)
    if signed_len == 0:
        print("Величина отрезка не может быть равна 0.")
        return
    is_backward = signed_len < 0
    length = abs(signed_len)
    if is_backward and x_start < length:
        print("Ошибка: при обратном ходе начальное число X должно быть не меньше |L|.")
        return

    if is_batch:
        raw_steps = input("Количество отрезков N подряд (например, 10): ").strip()
        num_steps = 10 if raw_steps == "" else int(raw_steps)
        custom_block = None
        mode_label = f"Пакетный C DLL Mod-30 ({num_steps} шагов, {n_threads} потоков)"
    else:
        num_steps = 1
        raw_blk = input("Размер блока в 30-блоках/индексах (Enter — АВТО под вашу ОЗУ): ").strip()
        custom_block = None if raw_blk == "" else parse_number(raw_blk)
        if custom_block is not None and custom_block > 8_589_934_592:
            print("Ограничиваем размер блока до 8 589 934 592 (8 ГБ ОЗУ).")
            custom_block = 8_589_934_592
        mode_label = (
            f"Одиночный C DLL Mod-30 (АВТО-блок, {n_threads} потоков)"
            if custom_block is None
            else f"Одиночный C DLL Mod-30 (блок {fmt(custom_block)}, {n_threads} потоков)"
        )

    # Быстрая проверка: возможно, обе границы итогового отрезка уже есть в KNOWN_PI, курсорах, чекпоинте или журнале
    total_span = length * num_steps
    if is_backward:
        if x_start < total_span:
            eff_steps_chk = x_start // length
            all_lo, all_hi = x_start - eff_steps_chk * length, x_start
        else:
            eff_steps_chk = num_steps
            all_lo, all_hi = x_start - total_span, x_start
    else:
        eff_steps_chk = num_steps
        all_lo, all_hi = x_start, x_start + total_span

    pi_map_now = load_pi_map_from_log()
    if eff_steps_chk >= 1 and try_instant_answer_from_anchors(
        all_lo, all_hi, pi_map_now,
        is_batch=is_batch, step_length=length, num_steps=eff_steps_chk, is_backward=is_backward,
    ):
        print("Просеивание пропущено — использован точный результат из опорных точек / журнала.")
        return

    if is_backward:
        pi_curr = pi_map_now.get(x_start)
        if pi_curr is not None and x_start not in KNOWN_PI:
            print(f"Найдена правая опорная точка в журнале/курсоре: X = {fmt(x_start)} | pi(X) = {fmt(pi_curr)}")
        primes = h1_hi = h1_lo = h2_hi = h2_lo = None
    elif has_ckpt and x_start == saved_x and all_hi <= RAM_WAVE_LIMIT_X:
        _, pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo = load_checkpoint_128(CHECKPOINT_128_FILE)
    elif all_hi > RAM_WAVE_LIMIT_X:
        pi_curr = pi_map_now.get(x_start)
        if pi_curr is None and x_start <= RAM_WAVE_LIMIT_X:
            pi_curr, _, _, _, _, _ = build_initial_state_c(lib, x_start, n_threads)
        elif pi_curr is not None and x_start not in KNOWN_PI and (high_cursor is None or x_start != high_cursor[0]):
            print(f"Найдена опорная точка в журнале/курсоре: X = {fmt(x_start)} | pi(X) = {fmt(pi_curr)}")
        primes = h1_hi = h1_lo = h2_hi = h2_lo = None
    else:
        pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo = build_initial_state_c(lib, x_start, n_threads)

    curr_x = x_start
    batch_stats = []
    t_total_start = time.perf_counter()

    # =========================================================================
    # РЕЖИМ 1: Одиночный отрезок (поддерживает Супер-окно с поблочной записью и паузой)
    # =========================================================================
    if not is_batch:
        lo_x, hi_x = (curr_x - length, curr_x) if is_backward else (curr_x, curr_x + length)
        t0 = time.perf_counter()
        super_res = None
        if hi_x > RAM_WAVE_LIMIT_X and SUPER_WINDOW_BLOCKS > 1:
            b_s_all = max(lo_x + 1, 7) // 30
            b_e_all = hi_x // 30
            tot_b_all = b_e_all - b_s_all + 1
            blk_l_est = choose_auto_block(hi_x, tot_b_all, True) if custom_block is None else min(tot_b_all, custom_block)
            tot_blks_all = (tot_b_all + blk_l_est - 1) // blk_l_est
            if tot_blks_all >= 2:
                super_res = []
                sub_pi = pi_curr
                series_num = 0
                use_live = hasattr(lib, "sieve_super_window_ex_c")

                if is_backward:
                    sub_hi = hi_x
                    while sub_hi > lo_x:
                        series_num += 1
                        sub_b_e = sub_hi // 30
                        eff_sw_k = choose_safe_super_blocks(SUPER_WINDOW_BLOCKS, blk_l_est)
                        sub_b_s_cand = sub_b_e - eff_sw_k * blk_l_est + 1
                        sub_lo = max(lo_x, sub_b_s_cand * 30 - 1)
                        ser_lbl = f"{mode_label} [Супер-окно #{series_num}, назад]"

                        def _on_m1_bwd_blk(step_num, tot_k, bx0, bx1, bres, amort_sec, _lbl=ser_lbl):
                            rep = format_report(f"{_lbl} [бл.{step_num}/{tot_k}]", bx0, bx1, bx1 - bx0, bres, amort_sec)
                            print("\n" + rep)
                            with open(LOG_TXT_FILE, "a", encoding="utf-8") as lf:
                                lf.write(rep + "\n")
                                lf.flush()

                        chunk_list = run_super_window_c(
                            lib, sub_lo, sub_hi, None, n_threads, custom_block,
                            reverse_order=True,
                            pi_right=sub_pi,
                            on_block_done=_on_m1_bwd_blk if use_live else None,
                            mode_label=ser_lbl,
                            enable_resume_save=True,
                        )
                        if chunk_list is None:
                            super_res = None
                            break
                        if use_live:
                            for bx0, bx1, bres in chunk_list:
                                sub_pi = bres["pi_total"]
                                super_res.append((bx0, bx1, bres))
                        else:
                            for bx0, bx1, bres in reversed(chunk_list):
                                if sub_pi is not None:
                                    sub_pi -= bres["found"]
                                    bres["pi_total"] = sub_pi
                                    bres["pi_mark_x"] = bx0
                                    if bx1 > HIGH_CURSOR_MIN_X:
                                        save_backward_cursor(bx0, sub_pi)
                                super_res.append((bx0, bx1, bres))
                        sub_hi = sub_lo
                else:
                    sub_x = lo_x
                    while sub_x < hi_x:
                        series_num += 1
                        sub_b_s = max(sub_x + 1, 7) // 30
                        eff_sw_k = choose_safe_super_blocks(SUPER_WINDOW_BLOCKS, blk_l_est)
                        sub_end = min(hi_x, (sub_b_s + eff_sw_k * blk_l_est) * 30 - 1)
                        ser_lbl = f"{mode_label} [Супер-окно #{series_num}]"

                        def _on_m1_fwd_blk(step_num, tot_k, bx0, bx1, bres, amort_sec, _lbl=ser_lbl):
                            rep = format_report(f"{_lbl} [бл.{step_num}/{tot_k}]", bx0, bx1, bx1 - bx0, bres, amort_sec)
                            print("\n" + rep)
                            with open(LOG_TXT_FILE, "a", encoding="utf-8") as lf:
                                lf.write(rep + "\n")
                                lf.flush()

                        chunk_list = run_super_window_c(
                            lib, sub_x, sub_end, sub_pi, n_threads, custom_block,
                            reverse_order=False,
                            on_block_done=_on_m1_fwd_blk if use_live else None,
                            mode_label=ser_lbl,
                            enable_resume_save=True,
                        )
                        if chunk_list is None:
                            super_res = None
                            break
                        for bx0, bx1, bres in chunk_list:
                            sub_pi = bres["pi_total"]
                            if not use_live and sub_pi is not None and bx1 > HIGH_CURSOR_MIN_X:
                                save_high_cursor(bx1, sub_pi)
                            super_res.append((bx0, bx1, bres))
                        sub_x = sub_end

        if super_res is not None:
            elapsed = time.perf_counter() - t0
            tot_fnd_all = sum(r["found"] for _, _, r in super_res)
            avg_spd = length / elapsed if elapsed > 0 else 0
            if hasattr(lib, "sieve_super_window_ex_c"):
                print(
                    f"\n[Итог Супер-окна] Пройдено {fmt(length)} чисел ({len(super_res)} бл.), "
                    f"найдено {fmt(tot_fnd_all)} простых за {elapsed:.1f} с "
                    f"(средняя скорость: {fmt(int(avg_spd))} чисел/с)."
                )
            else:
                first_ps = [r["first_p"] for _, _, r in super_res if r["first_p"] is not None]
                last_ps = [r["last_p"] for _, _, r in super_res if r["last_p"] is not None]
                agg_res = {
                    "found": tot_fnd_all,
                    "pi_total": super_res[-1][2]["pi_total"],
                    "pi_mark_x": lo_x if is_backward else hi_x,
                    "new_waves": sum(r["new_waves"] for _, _, r in super_res),
                    "first_p": min(first_ps) if first_ps else None,
                    "last_p": max(last_ps) if last_ps else None,
                    "coord_label": "Диапазон 30-блоков B",
                    "unit_label": "30-блоков",
                    "rays_per_wave": 8,
                    "c_start": min(r["c_start"] for _, _, r in super_res),
                    "c_end": max(r["c_end"] for _, _, r in super_res),
                    "blk_len": super_res[0][2]["blk_len"],
                    "num_blocks": len(super_res),
                    "short_waves": sum(r["short_waves"] for _, _, r in super_res),
                    "active_long_rays": sum(r["active_long_rays"] for _, _, r in super_res),
                    "sleeping_rays": sum(r["sleeping_rays"] for _, _, r in super_res),
                    "total_waves": super_res[-1][2]["total_waves"],
                    "shard_build_sec": sum(r["shard_build_sec"] for _, _, r in super_res),
                    "active_shards": super_res[-1][2]["active_shards"],
                    "hybrid_tail_from": super_res[-1][2]["hybrid_tail_from"],
                    "hybrid_tail_to": super_res[-1][2]["hybrid_tail_to"],
                    "engine": super_res[-1][2]["engine"],
                }
                report = format_report(mode_label + (" [назад]" if is_backward else ""), lo_x, hi_x, length, agg_res, elapsed)
                print("\n" + report)
                with open(LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
                    log_f.write(report + "\n")
            curr_x = lo_x if is_backward else hi_x
        else:
            res = run_range_c(lib, lo_x, hi_x, None if is_backward else pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo, n_threads, custom_block)
            elapsed = time.perf_counter() - t0
            if is_backward:
                if pi_curr is not None:
                    pi_curr -= res["found"]
                    res["pi_total"] = pi_curr
                    res["pi_mark_x"] = lo_x
                    if hi_x > HIGH_CURSOR_MIN_X:
                        save_backward_cursor(lo_x, pi_curr)
            else:
                pi_curr = res["pi_total"]
                if hi_x <= RAM_WAVE_LIMIT_X and primes is not None and pi_curr is not None:
                    m_next_start = (hi_x - 1) // 2 + 1 if hi_x >= 4 else 2
                    save_checkpoint_128(CHECKPOINT_128_FILE, m_next_start, pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo)
                elif hi_x > HIGH_CURSOR_MIN_X and pi_curr is not None:
                    save_high_cursor(hi_x, pi_curr)

            report = format_report(mode_label + (" [назад]" if is_backward else ""), lo_x, hi_x, length, res, elapsed)
            print("\n" + report)
            with open(LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
                log_f.write(report + "\n")
            curr_x = lo_x if is_backward else hi_x

    # =========================================================================
    # РЕЖИМ 2: Пакетный режим (группирует шаги в Супер-окна с поблочной записью и паузой)
    # =========================================================================
    else:
        step_idx = 1
        use_live = hasattr(lib, "sieve_super_window_ex_c")
        while step_idx <= num_steps:
            rem_steps = num_steps - step_idx + 1
            if is_backward:
                max_fit = curr_x // length
                if max_fit < 1:
                    print("Достигнута нижняя граница X = 0 — пакетный проход завершён.")
                    break
                rem_steps = min(rem_steps, max_fit)
            check_hi = curr_x if is_backward else (curr_x + length)
            eff_sw_k_m2 = choose_safe_super_blocks(SUPER_WINDOW_BLOCKS, choose_auto_block(check_hi, max(1, length // 30), True))
            group_n = min(rem_steps, eff_sw_k_m2) if (check_hi > RAM_WAVE_LIMIT_X and eff_sw_k_m2 > 1 and math.isqrt(check_hi) > SUPER_WINDOW_SPLIT_P) else 1

            if group_n >= 2:
                grp_lo, grp_hi = (curr_x - group_n * length, curr_x) if is_backward else (curr_x, curr_x + group_n * length)
                t_grp0 = time.perf_counter()
                step_base = step_idx
                dir_lbl = ", Супер-окно назад" if is_backward else ", Супер-окно"

                def _on_batch_blk(step_num, tot_k, bx0, bx1, bres, amort_sec):
                    cur_s = step_base + step_num - 1
                    lbl = f"{mode_label} [шаг {cur_s}/{num_steps}{dir_lbl}]"
                    rep = format_report(lbl, bx0, bx1, bx1 - bx0, bres, amort_sec)
                    print("\n" + rep)
                    with open(LOG_TXT_FILE, "a", encoding="utf-8") as lf:
                        lf.write(rep + "\n")
                        lf.flush()
                    batch_stats.append((cur_s, bx0, bx1, bres["found"], amort_sec, (bx1 - bx0) / amort_sec))

                chunk_list = run_super_window_c(
                    lib, grp_lo, grp_hi,
                    None if is_backward else pi_curr,
                    n_threads, custom_block,
                    reverse_order=is_backward,
                    pi_right=pi_curr if is_backward else None,
                    on_block_done=_on_batch_blk if use_live else None,
                    mode_label=mode_label,
                    enable_resume_save=True,
                )
                dt_grp = time.perf_counter() - t_grp0

                if chunk_list is not None and len(chunk_list) == group_n:
                    if use_live:
                        pi_curr = chunk_list[-1][2]["pi_total"]
                        step_idx += len(chunk_list)
                    else:
                        dt_each = dt_grp / group_n
                        ordered = list(reversed(chunk_list)) if is_backward else chunk_list
                        for bx0, bx1, bres in ordered:
                            if is_backward:
                                if pi_curr is not None:
                                    pi_curr -= bres["found"]
                                    bres["pi_total"] = pi_curr
                                    bres["pi_mark_x"] = bx0
                                    if bx1 > HIGH_CURSOR_MIN_X:
                                        save_backward_cursor(bx0, pi_curr)
                            else:
                                pi_curr = bres["pi_total"]
                                if pi_curr is not None and bx1 > HIGH_CURSOR_MIN_X:
                                    save_high_cursor(bx1, pi_curr)
                            step_label = f"{mode_label} [шаг {step_idx}/{num_steps}{dir_lbl}]"
                            report = format_report(step_label, bx0, bx1, bx1 - bx0, bres, dt_each)
                            print("\n" + report)
                            with open(LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
                                log_f.write(report + "\n")
                            batch_stats.append((step_idx, bx0, bx1, bres["found"], dt_each, (bx1 - bx0) / dt_each))
                            step_idx += 1
                    curr_x = grp_lo if is_backward else grp_hi
                    continue

            lo_x, hi_x = (curr_x - length, curr_x) if is_backward else (curr_x, curr_x + length)
            t0 = time.perf_counter()
            res = run_range_c(lib, lo_x, hi_x, None if is_backward else pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo, n_threads, custom_block)
            elapsed = time.perf_counter() - t0

            if is_backward:
                if pi_curr is not None:
                    pi_curr -= res["found"]
                    res["pi_total"] = pi_curr
                    res["pi_mark_x"] = lo_x
                    if hi_x > HIGH_CURSOR_MIN_X:
                        save_backward_cursor(lo_x, pi_curr)
            else:
                pi_curr = res["pi_total"]
                if hi_x <= RAM_WAVE_LIMIT_X and primes is not None and pi_curr is not None:
                    m_next_start = (hi_x - 1) // 2 + 1 if hi_x >= 4 else 2
                    save_checkpoint_128(CHECKPOINT_128_FILE, m_next_start, pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo)
                elif hi_x > HIGH_CURSOR_MIN_X and pi_curr is not None:
                    save_high_cursor(hi_x, pi_curr)

            dir_lbl = ", назад" if is_backward else ""
            step_label = f"{mode_label} [шаг {step_idx}/{num_steps}{dir_lbl}]"
            report = format_report(step_label, lo_x, hi_x, length, res, elapsed)
            print("\n" + report)

            with open(LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
                log_f.write(report + "\n")

            batch_stats.append((step_idx, lo_x, hi_x, res["found"], elapsed, length / elapsed))
            curr_x = lo_x if is_backward else hi_x
            step_idx += 1
    if is_batch and len(batch_stats) > 1:
        total_elapsed = time.perf_counter() - t_total_start
        total_found = sum(item[3] for item in batch_stats)
        total_passed = sum(item[2] - item[1] for item in batch_stats)
        avg_speed = total_passed / total_elapsed if total_elapsed > 0 else 0

        summary_lines = [
            "====================== СВОДКА ПАКЕТНОГО ПРОГОНА ======================",
            f"Всего пройдено       : {fmt(total_passed)} чисел ({len(batch_stats)} отрезков по {fmt(length)})",
            f"Найдено простых      : {fmt(total_found)}",
            f"Общее время          : {total_elapsed:.3f} с (средняя скорость: {fmt(int(avg_speed))} чисел/с)",
            "----------------------------------------------------------------------",
            "Шаг | Начало отрезка              | Найдено простых | Время (с) | Скорость (чисел/с)",
        ]
        for idx, xs, xe, fnd, el, spd in batch_stats:
            summary_lines.append(
                f"{idx:>3} | {fmt(xs):>27} | {fmt(fnd):>15} | {el:>9.3f} | {fmt(int(spd)):>18}"
            )
        summary_lines.append("======================================================================")
        summary_text = "\n".join(summary_lines)
        print("\n" + summary_text)
        with open(LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
            log_f.write(summary_text + "\n\n")

    if curr_x <= RAM_WAVE_LIMIT_X and primes is not None:
        print(f"\nРасчёт завершён, журнал сохранён в {LOG_TXT_FILE}.")
    else:
        print(f"\nРаздельные тома базы волн обновлены на диске, журнал сохранён в {LOG_TXT_FILE}.")


if __name__ == "__main__":
    main()
