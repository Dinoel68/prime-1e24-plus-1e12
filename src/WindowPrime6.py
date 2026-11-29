import array
import ctypes
import math
import os
import shutil
import signal
import struct
import time
from datetime import datetime

C_SOURCE_FILE = "wave_sieve.c"
DLL_FILE = "wave_sieve.dll" if os.name == "nt" else "wave_sieve.so"
CHECKPOINT_128_FILE = "waves_checkpoint_128.bin"
LEGACY_CHECKPOINT_FILE = "waves_checkpoint.bin"
LOG_TXT_FILE = "prime_intervals_log.txt"
HIGH_CURSOR_FILE = "high_range_cursor.txt"
BACKWARD_CURSOR_FILE = "backward_range_cursor.txt"

WAVE_ERR_CANCELLED = -99


class CalculationCancelled(Exception):
    """Исключение при корректном прерывании расчёта пользователем (Ctrl+C)."""


MAX_SUPPORTED_X = 10**27 + 10**15

# Порог хранения волн с фазами в ОЗУ: до X <= 10^18
# Выше 10^18 используются раздельные тома дельт + индексные файлы .idx + колесо Mod-30
RAM_WAVE_LIMIT_X = 10**18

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
SUPER_WINDOW_DIR = r"K:\Prime\Volna1\temp_hits"
SUPER_WINDOW_BLOCKS = 10
SUPER_WINDOW_SPLIT_P = 10**12

# Настройки многопоточности под AMD Ryzen 5 3600 (6 ядер / 12 потоков -> 11 потоков по умолчанию)
DEFAULT_THREADS = 11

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
    44_211_790_234_832_169_331: 10**18,
    58_310_039_994_836_584_070_534_263: 10**24,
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
            '  & "C:\\mingw64\\bin\\gcc.exe" -O3 -shared -static -fopenmp -march=znver2 -mavx2 wave_sieve.c -o wave_sieve.dll'
        )
    if os.path.exists(c_path) and os.path.getmtime(c_path) > os.path.getmtime(dll_path) + 1.0:
        print(
            f"[Внимание] Исходник {C_SOURCE_FILE} новее {DLL_FILE}. "
            "Автосборка отключена — при необходимости пересоберите DLL вручную."
        )

    lib = ctypes.CDLL(dll_path)

    lib.get_openmp_info_c.argtypes = []
    lib.get_openmp_info_c.restype = ctypes.c_int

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

    reset_c_cancel(lib)
    install_python_sigint_bridge(lib)
    return lib


def choose_auto_block(x_end: int, total_units: int, is_mod30: bool) -> int:
    """
    Автовыбор размера блока:
    - Для X <= 10^18: в нечётных индексах m (1 бит/индекс).
    - Для X > 10^18 (колесо Mod-30): в 30-блоках B (1 байт = 30 чисел; 6.67 млрд блоков = 6.21 ГБ ОЗУ = L = 2*10^11).
    """
    if is_mod30:
        target = 6_666_666_670  # ~6.21 ГБ ОЗУ -> L = 2*10^11 чисел ровно в 1 блок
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


def save_checkpoint_128(filename: str, m_next_start: int, pi_total: int,
                        primes: array.array, h1_hi: array.array, h1_lo: array.array,
                        h2_hi: array.array, h2_lo: array.array) -> None:
    """Сохраняет 128-битную контрольную точку (для X <= 10^18)."""
    ms_hi, ms_lo = split128(m_next_start)
    pi_hi, pi_lo = split128(pi_total)
    n_waves = len(primes)
    with open(filename, "wb") as f:
        f.write(b"WV128\x00\x00\x00")
        f.write(struct.pack("<QQQQQ", ms_hi, ms_lo, pi_hi, pi_lo, n_waves))
        if n_waves > 0:
            primes.tofile(f)
            h1_hi.tofile(f)
            h1_lo.tofile(f)
            h2_hi.tofile(f)
            h2_lo.tofile(f)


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


def save_high_cursor(x_val: int, pi_val: int) -> None:
    with open(HIGH_CURSOR_FILE, "w", encoding="utf-8") as f:
        f.write(f"{x_val}\n{pi_val}\n")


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


def save_backward_cursor(x_val: int, pi_val: int) -> None:
    with open(BACKWARD_CURSOR_FILE, "w", encoding="utf-8") as f:
        f.write(f"{x_val}\n{pi_val}\n")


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


def load_pi_map_from_log() -> dict[int, int]:
    """Собирает карту известных пар X -> pi(X) из KNOWN_PI, обоих курсоров и prime_intervals_log.txt (вперёд и назад)."""
    import re

    known = {x_v: pi_v for x_v, pi_v in KNOWN_PI.items() if pi_v is not None}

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
        rc = lib.build_or_append_shard_c(
            full_path.encode("utf-8"),
            prev_last_prime,
            target_p,
            n_threads,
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


def prepare_super_window_dir(max_future_blocks: int) -> str | None:
    """Проверяет и подготавливает папку временных корзин для Супер-окна."""
    if not SUPER_WINDOW_DIR or max_future_blocks <= 0:
        return None
    try:
        os.makedirs(SUPER_WINDOW_DIR, exist_ok=True)
        free_b = shutil.disk_usage(SUPER_WINDOW_DIR).free
        need_b = max_future_blocks * 14 * 1024**3  # ~12.5 ГиБ (~13.4 ГБ) на будущий блок при 2-байтовом сжатии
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


def run_super_window_c(lib, x_start: int, x_end: int, pi_before: int | None,
                       n_threads: int, custom_block: int | None = None) -> list[tuple[int, int, dict]] | None:
    """
    Выполняет просчёт многоблочного отрезка (x_start ; x_end] в режиме «Супер-окна»:
    Проход 1 считает волны p > SUPER_WINDOW_SPLIT_P сразу для всех K блоков (асинхронная запись),
    Проход 2 добирает лёгкие волны (p <= SUPER_WINDOW_SPLIT_P) || 2-поточный накат корзин.
    Возвращает список (blk_x_start, blk_x_end, res_dict) или None, если Супер-окно неприменимо.
    """
    if not hasattr(lib, "sieve_super_window_mod30_c") or SUPER_WINDOW_BLOCKS <= 1:
        return None
    if x_end <= RAM_WAVE_LIMIT_X:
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

    if num_blocks < 2 or max_base_p <= SUPER_WINDOW_SPLIT_P:
        return None

    temp_dir = prepare_super_window_dir(num_blocks - 1)
    if temp_dir is None:
        return None

    script_dir = os.path.dirname(os.path.abspath(__file__))
    shard_paths, idx_paths, new_shard_waves, shard_sec, disk_max_p = ensure_shards_ready(lib, max_base_p, n_threads)
    max_base_odd = max_base_p if (max_base_p & 1) else max(0, max_base_p - 1)
    is_hybrid_tail = max_base_odd > disk_max_p
    gpu_ready = is_gpu_dll_ready()
    gpu_active = gpu_ready and (is_hybrid_tail or max_base_odd > 10**11)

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
    print(
        f"  [Супер-окно: {num_blocks} бл.] Проход 1 для волн p > {fmt(SUPER_WINDOW_SPLIT_P)} "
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

    def on_super_progress(blk_idx, blk_tot, b_done, b_tot, waves_done, el_sec):
        pct = min(100.0, (b_done / b_tot * 100.0)) if b_tot > 0 else 0.0
        stage_lbl = "Проход 1 (все блоки)" if blk_idx == 0 else f"Проход 2 [бл.{blk_idx}/{blk_tot}]"
        eta_str = f"{int(el_sec * (100.0 - pct) / pct)} с" if pct > 0.5 else "..."
        line = (
            f"\r  [Супер-окно | {stage_lbl}] {pct:5.1f}% "
            f"({waves_done / 1e9:.2f} млрд волн) | Прошло: {int(el_sec)} с | Осталось: ~{eta_str}   "
        )
        print(line, end="", flush=True)

    c_progress_cb = lib.SIEVE_CB_TYPE(on_super_progress)
    xs_hi, xs_lo = split128(eff_start)
    xe_hi, xe_lo = split128(x_end)

    reset_c_cancel(lib)
    rc = lib.sieve_super_window_mod30_c(
        xs_hi, xs_lo, xe_hi, xe_lo,
        max_base_p, blk_len, SUPER_WINDOW_SPLIT_P,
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

    if rc == WAVE_ERR_CANCELLED:
        raise CalculationCancelled("Расчёт Супер-окна прерван пользователем (Ctrl+C). Временные файлы удалены.")
    if rc != 0:
        raise RuntimeError(f"Ошибка в режиме Супер-окна C DLL (код {rc}).")

    actual_k = int(out_act_blocks.value)
    shard_disp = format_shard_display_list(shard_paths, script_dir)
    if gpu_active:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, Супер-окно {actual_k} бл. + GPU OpenCL [автобаланс + Проход 2])"
    elif is_hybrid_tail:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, Супер-окно {actual_k} бл. + CPU L4 на лету)"
    else:
        engine_str = f"C DLL OpenMP ({n_threads} потоков, Супер-окно {actual_k} бл., Mod-30 + Барретт + .idx)"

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
    shard_paths, idx_paths, new_shard_waves, shard_sec, disk_max_p = ensure_shards_ready(lib, max_base_p, n_threads)
    max_base_odd = max_base_p if (max_base_p & 1) else max(0, max_base_p - 1)
    is_hybrid_tail = max_base_odd > disk_max_p
    gpu_ready = is_gpu_dll_ready()
    gpu_active = gpu_ready and (is_hybrid_tail or max_base_odd > 10**11)

    if gpu_ready and max_base_odd > 10**10:
        print(
            f"  [Автобаланс CPU/GPU] Доступные тома SSD: до p = {fmt(disk_max_p)} | "
            f"верхняя граница sqrt(X) = {fmt(max_base_odd)} -> динамический раздел p* между CPU и GPU"
        )
    elif is_hybrid_tail:
        print(
            f"  [Гибридный режим] Тома с SSD: до p = {fmt(disk_max_p)} | "
            f"хвост ({fmt(disk_max_p)} ; {fmt(max_base_odd)}] -> CPU L4 на лету"
        )

    c_paths_arr = (ctypes.c_char_p * len(shard_paths))(*[p.encode("utf-8") for p in shard_paths])
    c_idx_arr = (ctypes.c_char_p * len(idx_paths))(
        *[p.encode("utf-8") if p else None for p in idx_paths]
    )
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
    if is_hybrid_tail:
        tail_dev = "GPU OpenCL параллельно с CPU L3" if gpu_active else "CPU L4 на лету"
        engine_str = f"C DLL OpenMP ({n_threads} потоков, гибрид Mod-30 + AVX2: тома <= 10^{MAX_DISK_SHARD_EXP} + {tail_dev})"
    else:
        engine_str = f"C DLL OpenMP ({n_threads} потоков + 1 поток чтения, колесо Mod-30 + Барретт + .idx)"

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
        print("Временные файлы очищены, ранее сохранённые точки в журнале не повреждены.")


def _run_interactive_main():
    print("=== ВОЛНОВОЙ КАЛЬКУЛЯТОР ПРОСТЫХ ЧИСЕЛ (MOD-30 + БАРРЕТТ 64-БИТ + ИНДЕКСЫ .IDX) ===")
    lib = compile_or_load_dll()
    try_migrate_legacy_checkpoint()

    max_hw_threads = lib.get_openmp_info_c()
    default_t = min(DEFAULT_THREADS, max_hw_threads) if max_hw_threads > 1 else 1
    free_t = max_hw_threads - default_t
    free_note = f", {free_t} поток оставлен системе" if free_t > 0 else ""
    print(f"Доступно логических потоков CPU: {max_hw_threads} (по умолчанию используем {default_t}{free_note})")

    if USE_GPU_TAIL and hasattr(lib, "get_gpu_tail_info_c"):
        gbuf = ctypes.create_string_buffer(256)
        if lib.get_gpu_tail_info_c(gbuf, 256) == 0:
            gpu_info_str = gbuf.value.decode("utf-8", errors="replace")
            print(f"Ускоритель хвоста L4 (GPU): {gpu_info_str} [gpu_tail.dll активен]")
        else:
            print("Ускоритель хвоста L4 (GPU): gpu_tail.dll не найден/недоступен -> резерв CPU L4")
    elif not USE_GPU_TAIL:
        print("Ускоритель хвоста L4 (GPU): отключён настройкой USE_GPU_TAIL = False")
    print("Подсказка: в любой момент можно нажать Ctrl+C для безопасной остановки расчёта.")

    raw_threads = input(f"Количество потоков [Enter = {default_t}]: ").strip()
    n_threads = default_t if raw_threads == "" else max(1, min(max_hw_threads, int(raw_threads)))

    print("\nВыберите режим работы:")
    print("  1 — Одиночный отрезок (автовыбор блока до 6.21 ГБ ОЗУ / L = 2*10^11 за 1 блок)")
    print("  2 — Пакетный режим (серия из N отрезков подряд с промежуточным сохранением)")
    mode_choice = input("Ваш выбор [1 или 2, Enter = 1]: ").strip()
    is_batch = (mode_choice == "2")

    has_ckpt = os.path.exists(CHECKPOINT_128_FILE)
    saved_x = None
    high_cursor = load_high_cursor()
    bwd_cursor = load_backward_cursor()
    if has_ckpt:
        m_saved, pi_saved, primes, h1_hi, h1_lo, h2_hi, h2_lo = load_checkpoint_128(CHECKPOINT_128_FILE)
        saved_x = 2 * m_saved
        print(f"\nНайдена база фаз (<= 10^18): X = {fmt(saved_x)} | pi(X) = {fmt(pi_saved)} | волн: {fmt(len(primes))}")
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
        raw_blk = input("Размер блока в 30-блоках/индексах (Enter — АВТО до 6.67 млрд [6.21 ГБ ОЗУ]): ").strip()
        custom_block = None if raw_blk == "" else parse_number(raw_blk)
        if custom_block is not None and custom_block > 8_589_934_592:
            print("Ограничиваем размер блока до 8 589 934 592 (8 ГБ ОЗУ).")
            custom_block = 8_589_934_592
        mode_label = (
            f"Одиночный C DLL Mod-30 (АВТО-блок, {n_threads} потоков)"
            if custom_block is None
            else f"Одиночный C DLL Mod-30 (блок {fmt(custom_block)}, {n_threads} потоков)"
        )

    if is_backward:
        pi_curr = find_known_pi(x_start)
        if pi_curr is not None and x_start not in KNOWN_PI:
            print(f"Найдена правая опорная точка в журнале/курсоре: X = {fmt(x_start)} | pi(X) = {fmt(pi_curr)}")
        primes = h1_hi = h1_lo = h2_hi = h2_lo = None
    elif has_ckpt and x_start == saved_x and x_start + length <= RAM_WAVE_LIMIT_X:
        pi_curr = pi_saved
    elif high_cursor is not None and x_start == high_cursor[0] and x_start > RAM_WAVE_LIMIT_X:
        pi_curr = high_cursor[1]
        primes = h1_hi = h1_lo = h2_hi = h2_lo = None
    else:
        pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo = build_initial_state_c(lib, x_start, n_threads)

    curr_x = x_start
    batch_stats = []
    t_total_start = time.perf_counter()

    # =========================================================================
    # РЕЖИМ 1: Одиночный отрезок (поддерживает Супер-окно при L > 1 блока)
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
                if is_backward:
                    sub_hi = hi_x
                    while sub_hi > lo_x:
                        sub_b_e = sub_hi // 30
                        sub_b_s_cand = sub_b_e - SUPER_WINDOW_BLOCKS * blk_l_est + 1
                        sub_lo = max(lo_x, sub_b_s_cand * 30 - 1)
                        chunk_list = run_super_window_c(lib, sub_lo, sub_hi, None, n_threads, custom_block)
                        if chunk_list is None:
                            super_res = None
                            break
                        for bx0, bx1, bres in reversed(chunk_list):
                            if sub_pi is not None:
                                sub_pi -= bres["found"]
                                bres["pi_total"] = sub_pi
                                bres["pi_mark_x"] = bx0
                                save_backward_cursor(bx0, sub_pi)
                            super_res.append((bx0, bx1, bres))
                        sub_hi = sub_lo
                else:
                    sub_x = lo_x
                    while sub_x < hi_x:
                        sub_b_s = max(sub_x + 1, 7) // 30
                        sub_end = min(hi_x, (sub_b_s + SUPER_WINDOW_BLOCKS * blk_l_est) * 30 - 1)
                        chunk_list = run_super_window_c(lib, sub_x, sub_end, sub_pi, n_threads, custom_block)
                        if chunk_list is None:
                            super_res = None
                            break
                        for bx0, bx1, bres in chunk_list:
                            sub_pi = bres["pi_total"]
                            if sub_pi is not None:
                                save_high_cursor(bx1, sub_pi)
                            super_res.append((bx0, bx1, bres))
                        sub_x = sub_end

        if super_res is not None:
            elapsed = time.perf_counter() - t0
            first_ps = [r["first_p"] for _, _, r in super_res if r["first_p"] is not None]
            last_ps = [r["last_p"] for _, _, r in super_res if r["last_p"] is not None]
            agg_res = {
                "found": sum(r["found"] for _, _, r in super_res),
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
                    save_backward_cursor(lo_x, pi_curr)
            else:
                pi_curr = res["pi_total"]
                if hi_x <= RAM_WAVE_LIMIT_X and primes is not None and pi_curr is not None:
                    m_next_start = (hi_x - 1) // 2 + 1 if hi_x >= 4 else 2
                    save_checkpoint_128(CHECKPOINT_128_FILE, m_next_start, pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo)
                elif hi_x > RAM_WAVE_LIMIT_X and pi_curr is not None:
                    save_high_cursor(hi_x, pi_curr)

            report = format_report(mode_label + (" [назад]" if is_backward else ""), lo_x, hi_x, length, res, elapsed)
            print("\n" + report)
            with open(LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
                log_f.write(report + "\n")
            curr_x = lo_x if is_backward else hi_x

    # =========================================================================
    # РЕЖИМ 2: Пакетный режим (группирует шаги в Супер-окна по SUPER_WINDOW_BLOCKS)
    # =========================================================================
    else:
        step_idx = 1
        while step_idx <= num_steps:
            rem_steps = num_steps - step_idx + 1
            if is_backward:
                max_fit = curr_x // length
                if max_fit < 1:
                    print("Достигнута нижняя граница X = 0 — пакетный проход завершён.")
                    break
                rem_steps = min(rem_steps, max_fit)
            check_hi = curr_x if is_backward else (curr_x + length)
            group_n = min(rem_steps, SUPER_WINDOW_BLOCKS) if (check_hi > RAM_WAVE_LIMIT_X and SUPER_WINDOW_BLOCKS > 1) else 1

            if group_n >= 2:
                grp_lo, grp_hi = (curr_x - group_n * length, curr_x) if is_backward else (curr_x, curr_x + group_n * length)
                t_grp0 = time.perf_counter()
                chunk_list = run_super_window_c(lib, grp_lo, grp_hi, None if is_backward else pi_curr, n_threads, custom_block)
                dt_grp = time.perf_counter() - t_grp0

                if chunk_list is not None and len(chunk_list) == group_n:
                    dt_each = dt_grp / group_n
                    ordered = list(reversed(chunk_list)) if is_backward else chunk_list
                    for bx0, bx1, bres in ordered:
                        if is_backward:
                            if pi_curr is not None:
                                pi_curr -= bres["found"]
                                bres["pi_total"] = pi_curr
                                bres["pi_mark_x"] = bx0
                                save_backward_cursor(bx0, pi_curr)
                        else:
                            pi_curr = bres["pi_total"]
                            if pi_curr is not None:
                                save_high_cursor(bx1, pi_curr)
                        dir_lbl = ", Супер-окно назад" if is_backward else ", Супер-окно"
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
                    save_backward_cursor(lo_x, pi_curr)
            else:
                pi_curr = res["pi_total"]
                if hi_x <= RAM_WAVE_LIMIT_X and primes is not None and pi_curr is not None:
                    m_next_start = (hi_x - 1) // 2 + 1 if hi_x >= 4 else 2
                    save_checkpoint_128(CHECKPOINT_128_FILE, m_next_start, pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo)
                elif hi_x > RAM_WAVE_LIMIT_X and pi_curr is not None:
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
        print(f"\nБаза волн обновлена в {CHECKPOINT_128_FILE}, журнал сохранён в {LOG_TXT_FILE}.")
    else:
        print(f"\nРаздельные тома базы волн обновлены на диске, журнал сохранён в {LOG_TXT_FILE}.")


if __name__ == "__main__":
    main()
