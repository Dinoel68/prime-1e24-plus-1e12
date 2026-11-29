from concurrent.futures import ProcessPoolExecutor
import ctypes
from datetime import datetime
import math
import os
import re
import signal
import time
import WindowPrime6 as wp

GL_NODES = (-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640)
GL_WEIGHTS = (0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891)

# Порог дистанции по X, при котором выгоднее сразу идти точным добором на 11 ядрах без чтения томов
LOCAL_EXACT_LIMIT_X = 50_000_000


def _build_small_primes(limit: int) -> list[int]:
    sieve = bytearray(b"\x01") * (limit + 1)
    for i in range(3, math.isqrt(limit) + 1, 2):
        if sieve[i]:
            sieve[i * i : limit + 1 : 2 * i] = bytearray(len(range(i * i, limit + 1, 2 * i)))
    return [p for p in range(7, limit + 1, 2) if sieve[p] and p % 3 != 0 and p % 5 != 0]


_SMALL_PRIMES_CACHE: list[int] | None = None


def _get_small_primes() -> list[int]:
    global _SMALL_PRIMES_CACHE
    if _SMALL_PRIMES_CACHE is None:
        _SMALL_PRIMES_CACHE = _build_small_primes(2_000_000)
    return _SMALL_PRIMES_CACHE


def _worker_init() -> None:
    """Дочерние процессы игнорируют SIGINT, чтобы родительский процесс сам корректно завершил пул."""
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass


def li_diff(a: int, b: int) -> float:
    """Точный интеграл Li(b) - Li(a) по 5-точечной квадратуре Гаусса — Лежандра (поддерживает a > b)."""
    if a == b:
        return 0.0
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return sum(w / math.log(mid + half * t) for t, w in zip(GL_NODES, GL_WEIGHTS)) * half


def estimate_x_from_anchor(x_base: int, pi_base: int, target_n: int) -> int:
    """
    Решает Li(X) - Li(x_base) = target_n - pi_base методом Ньютона.
    Держит x_base как точное целое (без потери младших разрядов float64 на 10^27..10^29).
    """
    delta_n = target_n - pi_base
    if delta_n == 0:
        return x_base
    x = max(2, x_base + int(round(delta_n * math.log(max(16, x_base)))))
    for _ in range(12):
        err = li_diff(x_base, x) - delta_n
        step = int(round(err * math.log(max(16, x))))
        x -= step
        if abs(step) <= 2:
            break
    return max(2, x)


def collect_anchors() -> tuple[list[tuple[int, int]], dict[int, int]]:
    """
    Собирает актуальные монотонные пары (pi(X), X) из KNOWN_PI, high_range_cursor.txt
    и prime_intervals_log.txt (включая ранее найденные N-е простые).
    """
    by_x = {x_v: pi_v for x_v, pi_v in wp.KNOWN_PI.items() if pi_v is not None and pi_v > 0}

    if os.path.exists(wp.LOG_TXT_FILE):
        pat = re.compile(r"Всего простых pi\(X\)\s*:\s*([\d\s,]+?)\s*\(на отметке\s*([\d\s,]+?)\s*\)")
        with open(wp.LOG_TXT_FILE, "r", encoding="utf-8") as f:
            for line in f:
                m = pat.search(line)
                if m:
                    pi_v = int(m.group(1).replace(" ", "").replace(",", ""))
                    x_v = int(m.group(2).replace(" ", "").replace(",", ""))
                    by_x[x_v] = pi_v

    cur = wp.load_high_cursor()
    if cur is not None:
        by_x[cur[0]] = cur[1]

    if hasattr(wp, "load_backward_cursor"):
        bcur = wp.load_backward_cursor()
        if bcur is not None:
            by_x[bcur[0]] = bcur[1]

    # Отсеиваем устаревшие немонотонные записи
    clean_pairs = []
    min_pi_seen = None
    for x_v, pi_v in sorted(by_x.items(), reverse=True):
        if min_pi_seen is None or pi_v < min_pi_seen:
            clean_pairs.append((pi_v, x_v))
            min_pi_seen = pi_v

    clean_pairs.reverse()
    return clean_pairs, by_x


MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97)


def is_prime_det(n: int) -> bool:
    """Тест Миллера — Рабина по 25 простым основаниям (до 97) для n до 10^29+."""
    if n < 2:
        return False
    for p in MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in MR_BASES:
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
    cand = x + 1 if (x & 1) == 0 else x + 2
    if x < 2:
        return 2
    if x == 2:
        return 3
    while not is_prime_det(cand):
        cand += 2
    return cand


def _prev_prime_before(x: int) -> int | None:
    if x <= 2:
        return None
    if x == 3:
        return 2
    cand = x - 1 if (x & 1) == 0 else x - 2
    while cand >= 3:
        if is_prime_det(cand):
            return cand
        cand -= 2
    return 2


def _scan_subrange(args: tuple[int, int]) -> list[int]:
    """Просеивает подокно [win_start, win_end] и возвращает список всех простых в нём."""
    win_start, win_end = args
    small_found = []
    if win_start <= 2 <= win_end:
        small_found.append(2)
    if win_start <= 3 <= win_end:
        small_found.append(3)
    if win_start <= 5 <= win_end:
        small_found.append(5)

    win_start = max(win_start, 7)
    if (win_start & 1) == 0:
        win_start += 1
    if (win_end & 1) == 0:
        win_end -= 1
    if win_end < win_start:
        return small_found

    odd_len = (win_end - win_start) // 2 + 1
    sieve = bytearray(b"\x01") * odd_len

    for d in (3, 5):
        rem = win_start % d
        st = win_start if rem == 0 else win_start + (d - rem)
        if (st & 1) == 0:
            st += d
        idx = (st - win_start) // 2
        if idx < odd_len:
            sieve[idx::d] = bytearray(len(range(idx, odd_len, d)))

    for p in _get_small_primes():
        rem = win_start % p
        st = win_start if rem == 0 else win_start + (p - rem)
        if (st & 1) == 0:
            st += p
        if st == p:
            st += 2 * p
        if st <= win_end:
            idx = (st - win_start) // 2
            sieve[idx::p] = bytearray(len(range(idx, odd_len, p)))

    primes = small_found
    primes.extend(
        win_start + 2 * idx
        for idx in range(odd_len)
        if sieve[idx] and is_prime_det(win_start + 2 * idx)
    )
    return primes


def advance_exact_primes(x_start: int, pi_start: int, target_n: int, n_threads: int = 11) -> tuple[int | None, int, int]:
    """Добирает оставшиеся target_n - pi_start простых чисел вперёд от x_start."""
    curr_pi = pi_start
    prev_p = _prev_prime_before(x_start + 1) if target_n - pi_start == 1 else None
    found_p = None
    next_p = None

    est_span = max(4_000, int((target_n - pi_start + 5) * math.log(max(16, x_start)) * 1.2))
    if est_span <= 200_000 or n_threads <= 1:
        cand = x_start + 1
        while next_p is None:
            if is_prime_det(cand):
                curr_pi += 1
                if curr_pi == target_n - 1:
                    prev_p = cand
                elif curr_pi == target_n:
                    found_p = cand
                elif curr_pi == target_n + 1:
                    next_p = cand
                    break
            cand += 1 if cand < 3 else (2 if (cand & 1) else 1)
        return prev_p, found_p, next_p

    cur = x_start
    chunk = 5_000_000
    pool = ProcessPoolExecutor(max_workers=n_threads, initializer=_worker_init)
    try:
        while next_p is None:
            step = (chunk + n_threads - 1) // n_threads
            if step % 2 != 0:
                step += 1
            tasks = [(cur + 1 + i * step, min(cur + chunk, cur + (i + 1) * step)) for i in range(n_threads)]
            tasks = [t for t in tasks if t[0] <= t[1]]

            for sub_primes in pool.map(_scan_subrange, tasks):
                for cand in sub_primes:
                    curr_pi += 1
                    if curr_pi == target_n - 1:
                        prev_p = cand
                    elif curr_pi == target_n:
                        found_p = cand
                    elif curr_pi == target_n + 1:
                        next_p = cand
                        break
                if next_p is not None:
                    break
            cur += chunk
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise wp.CalculationCancelled("Точный добор (Этап 2) прерван пользователем (Ctrl+C).")
    else:
        pool.shutdown(wait=True)

    return prev_p, found_p, next_p


def retreat_exact_primes(x_right: int, pi_right: int, target_n: int, n_threads: int = 11) -> tuple[int | None, int, int]:
    """Отступает назад от правой опорной точки (x_right, pi_right >= target_n) до target_n."""
    curr_pi = pi_right
    next_p = _next_prime_after(x_right) if pi_right == target_n else None
    found_p = None
    prev_p = None

    est_span = max(4_000, int((pi_right - target_n + 5) * math.log(max(16, x_right)) * 1.2))
    if est_span <= 200_000 or n_threads <= 1:
        cand = x_right
        while prev_p is None and cand >= 2:
            if is_prime_det(cand):
                if curr_pi == target_n + 1:
                    next_p = cand
                elif curr_pi == target_n:
                    found_p = cand
                elif curr_pi == target_n - 1:
                    prev_p = cand
                    break
                curr_pi -= 1
            cand -= 1
        return prev_p, found_p, next_p

    cur = x_right
    chunk = 5_000_000
    pool = ProcessPoolExecutor(max_workers=n_threads, initializer=_worker_init)
    try:
        while prev_p is None and cur >= 2:
            win_lo = max(2, cur - chunk + 1)
            span = cur - win_lo + 1
            step = (span + n_threads - 1) // n_threads
            if step % 2 != 0:
                step += 1
            tasks = [(win_lo + i * step, min(cur, win_lo + (i + 1) * step - 1)) for i in range(n_threads)]
            tasks = [t for t in tasks if t[0] <= t[1]]

            sub_lists = list(pool.map(_scan_subrange, tasks))
            for sub_primes in reversed(sub_lists):
                for cand in reversed(sub_primes):
                    if curr_pi == target_n + 1:
                        next_p = cand
                    elif curr_pi == target_n:
                        found_p = cand
                    elif curr_pi == target_n - 1:
                        prev_p = cand
                        break
                    curr_pi -= 1
                if prev_p is not None:
                    break
            cur = win_lo - 1
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)
        raise wp.CalculationCancelled("Точный отступ (Этап 2) прерван пользователем (Ctrl+C).")
    else:
        pool.shutdown(wait=True)

    return prev_p, found_p, next_p


def run_bridge_stage1(lib, x_base: int, pi_base: int, x_bridge: int, n_threads: int) -> int:
    """
    Выполняет Этап 1 — волновой мост (x_base ; x_bridge].
    Если мост занимает >= 2 блоков (> 2*10^11 чисел), автоматически использует Супер-окно v3
    сериями по wp.SUPER_WINDOW_BLOCKS блоков, сохраняя каждый блок моста в prime_intervals_log.txt.
    """
    bridge_len = x_bridge - x_base
    print(f"Этап 1: волновой проход (X_base ; {wp.fmt(x_bridge)}] (L = {wp.fmt(bridge_len)})...")

    # Проверяем, выгодно ли задействовать Супер-окно (X > 10^18 и длина моста >= 2 автоблоков)
    if x_bridge > wp.RAM_WAVE_LIMIT_X and getattr(wp, "SUPER_WINDOW_BLOCKS", 1) > 1 and hasattr(wp, "run_super_window_c"):
        b_s_all = max(x_base + 1, 7) // 30
        b_e_all = x_bridge // 30
        tot_b_all = b_e_all - b_s_all + 1
        blk_l_est = wp.choose_auto_block(x_bridge, tot_b_all, True)
        tot_blks = (tot_b_all + blk_l_est - 1) // blk_l_est

        if tot_blks >= 2:
            sub_x = x_base
            sub_pi = pi_base
            series_idx = 0
            while sub_x < x_bridge:
                series_idx += 1
                sub_b_s = max(sub_x + 1, 7) // 30
                sub_end = min(x_bridge, (sub_b_s + wp.SUPER_WINDOW_BLOCKS * blk_l_est) * 30 - 1)
                t_s = time.perf_counter()
                chunk_list = wp.run_super_window_c(lib, sub_x, sub_end, sub_pi, n_threads)
                dt_s = time.perf_counter() - t_s

                if chunk_list is None:
                    # Например, не хватило места под временные файлы — откатываемся на обычный run_range_c
                    t_fb = time.perf_counter()
                    res_fb = wp.run_range_c(lib, sub_x, sub_end, sub_pi, None, None, None, None, None, n_threads)
                    dt_fb = time.perf_counter() - t_fb
                    sub_pi = res_fb["pi_total"]
                    if sub_pi is not None:
                        s1_report = wp.format_report(f"Мост FindNthPrime ({n_threads} потоков)", sub_x, sub_end, sub_end - sub_x, res_fb, dt_fb)
                        append_to_log(s1_report)
                        print(f"Промежуточная точка моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(sub_end)}) = {wp.fmt(sub_pi)}")
                else:
                    dt_each = dt_s / max(1, len(chunk_list))
                    for idx_b, (bx0, bx1, bres) in enumerate(chunk_list, 1):
                        sub_pi = bres["pi_total"]
                        if sub_pi is not None:
                            s1_lbl = f"Мост FindNthPrime Супер-окно #{series_idx} [{idx_b}/{len(chunk_list)}, {n_threads} потоков]"
                            s1_report = wp.format_report(s1_lbl, bx0, bx1, bx1 - bx0, bres, dt_each)
                            append_to_log(s1_report)
                    print(
                        f"Серия моста #{series_idx} ({len(chunk_list)} бл.) сохранена в {wp.LOG_TXT_FILE}: "
                        f"pi({wp.fmt(sub_end)}) = {wp.fmt(sub_pi)} за {dt_s:.1f} с"
                    )
                sub_x = sub_end
            return sub_pi

    # Одноблочный (или RAM <= 10^18) проход моста через run_range_c (параллельный CPU L3 || GPU L4)
    t_s1 = time.perf_counter()
    if x_base <= wp.RAM_WAVE_LIMIT_X:
        pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo = wp.build_initial_state_c(lib, x_base, n_threads)
    else:
        pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo = pi_base, None, None, None, None, None
    res = wp.run_range_c(lib, x_base, x_bridge, pi_curr, primes, h1_hi, h1_lo, h2_hi, h2_lo, n_threads)
    dt_s1 = time.perf_counter() - t_s1
    pi_bridge = res["pi_total"]

    if pi_bridge is not None:
        s1_label = f"Мост FindNthPrime ({n_threads} потоков)"
        s1_report = wp.format_report(s1_label, x_base, x_bridge, x_bridge - x_base, res, dt_s1)
        append_to_log(s1_report)
        print(f"Промежуточная точка моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(x_bridge)}) = {wp.fmt(pi_bridge)}")
    return pi_bridge


def run_bridge_stage1_backward(lib, x_right: int, pi_right: int, x_bridge: int, n_threads: int) -> int:
    """
    Выполняет Этап 1 (назад) — волновой мост (x_bridge ; x_right] от правой опорной точки.
    Если мост занимает >= 2 блоков (> 2*10^11 чисел), автоматически использует Супер-окно
    сериями по wp.SUPER_WINDOW_BLOCKS блоков, сохраняя каждый блок в prime_intervals_log.txt.
    """
    bridge_len = x_right - x_bridge
    print(f"Этап 1 (назад): волновой проход ({wp.fmt(x_bridge)} ; X_right] (L = {wp.fmt(bridge_len)})...")

    if x_right > wp.RAM_WAVE_LIMIT_X and getattr(wp, "SUPER_WINDOW_BLOCKS", 1) > 1 and hasattr(wp, "run_super_window_c"):
        b_s_all = max(x_bridge + 1, 7) // 30
        b_e_all = x_right // 30
        tot_b_all = b_e_all - b_s_all + 1
        blk_l_est = wp.choose_auto_block(x_right, tot_b_all, True)
        tot_blks = (tot_b_all + blk_l_est - 1) // blk_l_est

        if tot_blks >= 2:
            sub_hi = x_right
            sub_pi = pi_right
            series_idx = 0
            while sub_hi > x_bridge:
                series_idx += 1
                sub_b_e = sub_hi // 30
                sub_b_s_cand = sub_b_e - wp.SUPER_WINDOW_BLOCKS * blk_l_est + 1
                sub_lo = max(x_bridge, sub_b_s_cand * 30 - 1)
                t_s = time.perf_counter()
                chunk_list = wp.run_super_window_c(lib, sub_lo, sub_hi, None, n_threads)
                dt_s = time.perf_counter() - t_s

                if chunk_list is None:
                    t_fb = time.perf_counter()
                    res_fb = wp.run_range_c(lib, sub_lo, sub_hi, None, None, None, None, None, None, n_threads)
                    dt_fb = time.perf_counter() - t_fb
                    sub_pi -= res_fb["found"]
                    res_fb["pi_total"] = sub_pi
                    res_fb["pi_mark_x"] = sub_lo
                    s1_report = wp.format_report(
                        f"Обратный мост FindNthPrime ({n_threads} потоков)",
                        sub_lo, sub_hi, sub_hi - sub_lo, res_fb, dt_fb,
                    )
                    append_to_log(s1_report)
                    print(f"Промежуточная точка обратного моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(sub_lo)}) = {wp.fmt(sub_pi)}")
                else:
                    dt_each = dt_s / max(1, len(chunk_list))
                    for idx_b, (bx0, bx1, bres) in enumerate(reversed(chunk_list), 1):
                        sub_pi -= bres["found"]
                        bres["pi_total"] = sub_pi
                        bres["pi_mark_x"] = bx0
                        s1_lbl = f"Обратный мост FindNthPrime Супер-окно #{series_idx} [{idx_b}/{len(chunk_list)}, {n_threads} потоков]"
                        s1_report = wp.format_report(s1_lbl, bx0, bx1, bx1 - bx0, bres, dt_each)
                        append_to_log(s1_report)
                    print(
                        f"Серия обратного моста #{series_idx} ({len(chunk_list)} бл.) сохранена в {wp.LOG_TXT_FILE}: "
                        f"pi({wp.fmt(sub_lo)}) = {wp.fmt(sub_pi)} за {dt_s:.1f} с"
                    )
                sub_hi = sub_lo
            return sub_pi

    t_s1 = time.perf_counter()
    res = wp.run_range_c(lib, x_bridge, x_right, None, None, None, None, None, None, n_threads)
    dt_s1 = time.perf_counter() - t_s1
    pi_bridge = pi_right - res["found"]
    res["pi_total"] = pi_bridge
    res["pi_mark_x"] = x_bridge

    s1_label = f"Обратный мост FindNthPrime ({n_threads} потоков)"
    s1_report = wp.format_report(s1_label, x_bridge, x_right, x_right - x_bridge, res, dt_s1)
    append_to_log(s1_report)
    print(f"Промежуточная точка обратного моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(x_bridge)}) = {wp.fmt(pi_bridge)}")
    return pi_bridge


def format_nth_log_entry(
    target_n: int,
    found_p: int,
    prev_p: int | None,
    next_p: int | None,
    anchor_x: int,
    anchor_pi: int,
    elapsed: float,
    n_threads: int,
    direction_note: str,
) -> str:
    """
    Формирует запись о найденном N-м простом в формате, полностью совместимом
    с парсерами WindowPrime6.py (load_pi_map_from_log) и FindNthPrime.py (collect_anchors).
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if anchor_x <= found_p:
        range_lo, range_hi = anchor_x, found_p
        found_cnt = target_n - anchor_pi
    else:
        range_lo, range_hi = found_p, anchor_x
        found_cnt = anchor_pi - target_n

    lines = [
        "========================================================================",
        f"Дата и время расчёта : {now_str} | Режим: Поиск N-го простого (FindNthPrime, {n_threads} потоков, {direction_note})",
        f"Отрезок чисел        : ({wp.fmt(range_lo)} ; {wp.fmt(range_hi)}]",
        f"Величина отрезка L   : {wp.fmt(range_hi - range_lo)}",
        f"Порядковый номер N   : {wp.fmt(target_n)}",
    ]
    if prev_p is not None:
        lines.append(f"Предыдущее простое   : {wp.fmt(prev_p)} (N - 1)")
    lines.append(f"Искомое N-е простое  : {wp.fmt(found_p)}")
    if next_p is not None:
        lines.append(f"Следующее простое    : {wp.fmt(next_p)} (N + 1)")
    lines.extend([
        f"Найдено простых      : {wp.fmt(found_cnt)}",
        f"Всего простых pi(X)  : {wp.fmt(target_n)} (на отметке {wp.fmt(found_p)})",
        f"Время расчёта        : {elapsed:.3f} с",
        "========================================================================",
    ])
    return "\n".join(lines) + "\n"


def append_to_log(text: str) -> None:
    with open(wp.LOG_TXT_FILE, "a", encoding="utf-8") as log_f:
        log_f.write(text + "\n")


def _run_find_nth_main():
    print("=== ПОИСК N-ГО ПРОСТОГО ЧИСЛА ПО ВОЛНОВОЙ БАЗЕ (MOD-30 + GPU + СУПЕР-ОКНО) ===")
    lib = wp.compile_or_load_dll()
    max_hw = lib.get_openmp_info_c()
    default_t = min(wp.DEFAULT_THREADS, max_hw) if max_hw > 1 else 1
    free_t = max_hw - default_t
    free_note = f", {free_t} поток оставлен системе" if free_t > 0 else ""
    print(f"Доступно логических потоков CPU: {max_hw} (по умолчанию используем {default_t}{free_note})")

    if getattr(wp, "USE_GPU_TAIL", False) and hasattr(lib, "get_gpu_tail_info_c"):
        gbuf = ctypes.create_string_buffer(256)
        if lib.get_gpu_tail_info_c(gbuf, 256) == 0:
            gpu_info_str = gbuf.value.decode("utf-8", errors="replace")
            print(f"Ускоритель хвоста L4 (GPU): {gpu_info_str} [gpu_tail.dll активен]")
        else:
            print("Ускоритель хвоста L4 (GPU): gpu_tail.dll не найден/недоступен -> резерв CPU L4")
    elif not getattr(wp, "USE_GPU_TAIL", True):
        print("Ускоритель хвоста L4 (GPU): отключён настройкой USE_GPU_TAIL = False")
    print("Подсказка: в любой момент можно нажать Ctrl+C для безопасной остановки поиска.")

    raw_t = input(f"Количество потоков [Enter = {default_t}]: ").strip()
    n_threads = default_t if raw_t == "" else max(1, min(max_hw, int(raw_t)))

    raw_n = input("Введите порядковый номер простого числа N (например, 16 352 460 426 841 720 000 000 000): ").strip()
    target_n = wp.parse_number(raw_n)
    if target_n < 1:
        print("Номер N должен быть >= 1.")
        return
    if target_n in (1, 2):
        print(f"p_{target_n} = {2 if target_n == 1 else 3}")
        return

    anchors, by_x = collect_anchors()

    # Быстрая проверка: возможно, это N-е простое уже было найдено и сохранено ранее
    exact_saved = [x_v for x_v, pi_v in by_x.items() if pi_v == target_n and is_prime_det(x_v)]
    if exact_saved:
        found_p = min(exact_saved)
        prev_p = _prev_prime_before(found_p)
        next_p = _next_prime_after(found_p)
        print("\nТочка (p_N, N) уже присутствует в журнале/таблице опорных точек:")
        print("========================================================================")
        print(f"Порядковый номер N      : {wp.fmt(target_n)}")
        if prev_p is not None:
            print(f"Предыдущее простое      : {wp.fmt(prev_p)} (N - 1)")
        print(f"Искомое N-е простое     : {wp.fmt(found_p)}")
        print(f"Следующее простое       : {wp.fmt(next_p)} (N + 1)")
        print("========================================================================")
        return

    left_anchors = [(pi_v, x_v) for pi_v, x_v in anchors if pi_v < target_n]
    right_anchors = [(pi_v, x_v) for pi_v, x_v in anchors if pi_v >= target_n]
    pi_base, x_base = left_anchors[-1] if left_anchors else (0, 0)

    x_est = estimate_x_from_anchor(x_base, pi_base, target_n)
    delta_left_x = max(0, x_est - x_base)

    # Проверяем, не находится ли правая опорная точка ближе левой (поддерживает и дальний обратный мост)
    use_right_anchor = False
    pi_right = x_right = None
    delta_right_x = None
    if right_anchors:
        pi_right, x_right = right_anchors[0]
        x_est_r = estimate_x_from_anchor(x_right, pi_right, target_n)
        delta_right_x = max(0, x_right - x_est_r)
        if delta_right_x < delta_left_x:
            use_right_anchor = True
            x_est = x_est_r

    t0 = time.perf_counter()
    saved_anchor_x = x_base
    saved_anchor_pi = pi_base
    direction_note = "вперёд"

    if use_right_anchor:
        delta_n = pi_right - target_n
        print(f"\nБлижайшая опорная точка : X = {wp.fmt(x_right)} | pi(X) = {wp.fmt(pi_right)} (справа)")
        print(f"Расстояние по простым   : dN = -{wp.fmt(delta_n)}")
        print(f"Оценка по Li(X)         : p_N ~ {wp.fmt(x_est)}")

        if delta_right_x <= LOCAL_EXACT_LIMIT_X:
            x_bridge = x_right
            pi_bridge = pi_right
        else:
            margin = max(200_000, int(6.0 * math.sqrt(max(1, delta_n)) * math.log(max(16, x_est))))
            x_bridge = min(x_right, x_est + margin)
            if x_bridge < x_right:
                pi_bridge = run_bridge_stage1_backward(lib, x_right, pi_right, x_bridge, n_threads)
            else:
                pi_bridge = pi_right

        saved_anchor_x = x_bridge
        saved_anchor_pi = pi_bridge

        if pi_bridge >= target_n:
            rem_bwd = pi_bridge - target_n
            print(f"Точный отступ на {wp.fmt(rem_bwd)} простых назад от {wp.fmt(x_bridge)}...")
            prev_p, found_p, next_p = retreat_exact_primes(x_bridge, pi_bridge, target_n, n_threads)
            direction_note = "отступ после обратного моста" if x_bridge < x_right else "назад от правой опоры"
        else:
            rem_fwd = target_n - pi_bridge
            print(f"Точка обратного моста недошла на {wp.fmt(rem_fwd)} простых — выполняем точный добор вперёд от {wp.fmt(x_bridge)}...")
            prev_p, found_p, next_p = advance_exact_primes(x_bridge, pi_bridge, target_n, n_threads)
            direction_note = "добор после обратного моста"
    else:
        delta_n = target_n - pi_base
        print(f"\nБлижайшая опорная точка : X = {wp.fmt(x_base)} | pi(X) = {wp.fmt(pi_base)}")
        print(f"Расстояние по простым   : dN = {wp.fmt(delta_n)}")
        print(f"Оценка по Li(X)         : p_N ~ {wp.fmt(x_est)}")

        if delta_left_x <= LOCAL_EXACT_LIMIT_X:
            x_bridge = x_base
            pi_bridge = pi_base
        else:
            margin = max(200_000, int(6.0 * math.sqrt(max(1, delta_n)) * math.log(max(16, x_est))))
            x_bridge = max(x_base, x_est - margin)
            if x_bridge > x_base:
                pi_bridge = run_bridge_stage1(lib, x_base, pi_base, x_bridge, n_threads)
            else:
                pi_bridge = pi_base

        saved_anchor_x = x_bridge
        saved_anchor_pi = pi_bridge

        if pi_bridge >= target_n:
            overshoot = pi_bridge - target_n
            print(f"Точка моста перешла N на {wp.fmt(overshoot)} простых — выполняем точный отступ назад от {wp.fmt(x_bridge)}...")
            prev_p, found_p, next_p = retreat_exact_primes(x_bridge, pi_bridge, target_n, n_threads)
            direction_note = "отступ после моста"
        else:
            rem_primes = target_n - pi_bridge
            print(f"Точный добор {wp.fmt(rem_primes)} простых чисел от {wp.fmt(x_bridge)}...")
            prev_p, found_p, next_p = advance_exact_primes(x_bridge, pi_bridge, target_n, n_threads)
            direction_note = "добор после моста" if x_bridge > x_base else "локальный добор"

    elapsed = time.perf_counter() - t0

    log_entry = format_nth_log_entry(
        target_n=target_n,
        found_p=found_p,
        prev_p=prev_p,
        next_p=next_p,
        anchor_x=saved_anchor_x,
        anchor_pi=saved_anchor_pi,
        elapsed=elapsed,
        n_threads=n_threads,
        direction_note=direction_note,
    )
    append_to_log(log_entry)

    print("\n========================================================================")
    print(f"Порядковый номер N      : {wp.fmt(target_n)}")
    if prev_p is not None:
        print(f"Предыдущее простое      : {wp.fmt(prev_p)} (N - 1)")
    print(f"Искомое N-е простое     : {wp.fmt(found_p)}")
    if next_p is not None:
        print(f"Следующее простое       : {wp.fmt(next_p)} (N + 1)")
    print(f"Полное время поиска     : {elapsed:.3f} с")
    print(f"Опорная точка сохранена : {wp.LOG_TXT_FILE} (pi({wp.fmt(found_p)}) = {wp.fmt(target_n)})")
    print("========================================================================")


def main():
    try:
        _run_find_nth_main()
    except (KeyboardInterrupt, wp.CalculationCancelled) as exc:
        msg = str(exc).strip() or "Поиск прерван пользователем (Ctrl+C)."
        print(f"\n[Остановлено] {msg}")
        print("Временные файлы очищены, уже пройденные точки в журнале сохранены.")


if __name__ == "__main__":
    main()
