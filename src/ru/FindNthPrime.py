from concurrent.futures import ProcessPoolExecutor
import ctypes
from datetime import datetime
import math
import os
import re
import sys
import time
import WindowPrime6 as wp

GL_NODES = (-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640)
GL_WEIGHTS = (0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891)

MR_BASES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
    43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
)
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


def li_diff(a: int, b: int) -> float:
    """Точный интеграл Li(b) - Li(a) по 5-точечной квадратуре Гаусса — Лежандра."""
    if a == b:
        return 0.0
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return sum(w / math.log(mid + half * t) for t, w in zip(GL_NODES, GL_WEIGHTS)) * half


def estimate_x_from_anchor(x_base: int, pi_base: int, target_n: int) -> int:
    """Решает Li(X) - Li(x_base) = target_n - pi_base методом Ньютона."""
    delta_n = target_n - pi_base
    if delta_n == 0:
        return x_base
    x = max(2, int(x_base + delta_n * math.log(max(16, x_base))))
    for _ in range(12):
        err = li_diff(x_base, x) - delta_n
        step = int(err * math.log(max(16, x)))
        x -= step
        if abs(step) <= 2:
            break
    return max(2, x)


def collect_anchors() -> tuple[list[tuple[int, int]], dict[int, int]]:
    """
    Собирает актуальные монотонные пары (pi(X), X) и полную карту X -> pi(X)
    из KNOWN_PI, чекпоинта, обоих курсоров и prime_intervals_log.txt (включая сохранённые p_N).
    """
    by_x = {x_v: pi_v for x_v, pi_v in wp.load_pi_map_from_log().items() if pi_v is not None and pi_v > 0 and x_v > 0}

    # Отсеиваем устаревшие немонотонные записи (если ранний прогон шёл до дозаписи тома)
    clean_pairs = []
    min_pi_seen = None
    for x_v, pi_v in sorted(by_x.items(), reverse=True):
        if min_pi_seen is None or pi_v < min_pi_seen:
            clean_pairs.append((pi_v, x_v))
            min_pi_seen = pi_v

    clean_pairs.reverse()
    return clean_pairs, by_x


def is_prime_det(n: int) -> bool:
    """Детерминированный тест Миллера — Рабина (25 простых оснований до 97) для n <= 10^29+."""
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
    cand = max(2, x + 1)
    if cand == 2:
        return 2
    if (cand & 1) == 0:
        cand += 1
    while not is_prime_det(cand):
        cand += 2
    return cand


def _prev_prime_before(x: int) -> int | None:
    if x <= 2:
        return None
    if x == 3:
        return 2
    cand = x - 1
    if (cand & 1) == 0:
        cand -= 1
    while cand >= 3:
        if is_prime_det(cand):
            return cand
        cand -= 2
    return 2


def _scan_subrange(args: tuple[int, int]) -> list[int]:
    win_start, win_end = args
    if win_end < 2 or win_end < win_start:
        return []

    prefix = []
    for sp in (2, 3, 5):
        if win_start <= sp <= win_end:
            prefix.append(sp)

    win_start = max(win_start, 7)
    if (win_start & 1) == 0:
        win_start += 1
    if (win_end & 1) == 0:
        win_end -= 1
    if win_end < win_start:
        return prefix

    odd_len = (win_end - win_start) // 2 + 1
    sieve = bytearray(b"\x01") * odd_len

    for d in (3, 5):
        rem = win_start % d
        st = win_start if rem == 0 else win_start + (d - rem)
        if (st & 1) == 0:
            st += d
        if st <= win_end:
            idx = (st - win_start) // 2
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

    return prefix + [
        win_start + 2 * idx
        for idx in range(odd_len)
        if sieve[idx] and is_prime_det(win_start + 2 * idx)
    ]


def advance_exact_primes(x_start: int, pi_start: int, target_n: int, n_threads: int = 11) -> tuple[int | None, int, int]:
    """Добирает target_n - pi_start простых чисел вперёд от x_start."""
    rem_need = target_n - pi_start
    curr_pi = pi_start
    prev_p = _prev_prime_before(x_start + 1) if rem_need == 1 else None
    found_p = None
    next_p = None

    if rem_need <= 500 or n_threads <= 1:
        cand = x_start
        while next_p is None:
            cand = _next_prime_after(cand)
            curr_pi += 1
            if curr_pi == target_n - 1:
                prev_p = cand
            elif curr_pi == target_n:
                found_p = cand
            elif curr_pi == target_n + 1:
                next_p = cand
        return prev_p, found_p, next_p

    cur = x_start
    chunk = 5_000_000
    with ProcessPoolExecutor(max_workers=n_threads) as pool:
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

    return prev_p, found_p, next_p


def retreat_exact_primes(x_right: int, pi_right: int, target_n: int, n_threads: int = 11) -> tuple[int | None, int, int]:
    """Отступает назад от правой опорной точки (x_right, pi_right) при pi_right >= target_n."""
    rem_back = pi_right - target_n
    curr_pi = pi_right
    next_p = _next_prime_after(x_right) if rem_back == 0 else None
    found_p = None
    prev_p = None

    if rem_back <= 500 or n_threads <= 1:
        cand = x_right + 1
        while prev_p is None:
            cand = _prev_prime_before(cand)
            if cand is None:
                break
            if curr_pi == target_n + 1:
                next_p = cand
            elif curr_pi == target_n:
                found_p = cand
            elif curr_pi == target_n - 1:
                prev_p = cand
                break
            curr_pi -= 1
        return prev_p, found_p, next_p

    cur = x_right
    chunk = 5_000_000
    with ProcessPoolExecutor(max_workers=n_threads) as pool:
        while prev_p is None and cur >= 2:
            win_lo = max(2, cur - chunk + 1)
            win_hi = cur
            span = win_hi - win_lo + 1
            step = (span + n_threads - 1) // n_threads
            if step % 2 != 0:
                step += 1

            tasks = []
            hi_t = win_hi
            while hi_t >= win_lo:
                lo_t = max(win_lo, hi_t - step + 1)
                tasks.append((lo_t, hi_t))
                hi_t = lo_t - 1

            for sub_primes in pool.map(_scan_subrange, tasks):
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

    return prev_p, found_p, next_p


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
        f"Дата и время расчёта : {now_str} | Режим: Поиск N-го простого (FindNthPrime v5.5, {n_threads} потоков, {direction_note})",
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
        log_f.flush()


def run_wave_bridge_v55(lib, x_base: int, x_bridge: int, pi_base: int, n_threads: int, target_n: int | None = None) -> tuple[int, int]:
    """
    Выполняет Этап 1 (волновой проход (x_base ; x_bridge]) с поддержкой Супер-окна v5.5,
    авто-ОЗУ, автобаланса CPU/GPU из hw_profile.json и поблочным сохранением в prime_intervals_log.txt.
    Не изменяет high_range_cursor.txt (update_cursor=False).
    """
    if x_bridge <= x_base:
        return x_base, pi_base

    # Проверяем, выгодно ли разбить мост на серии Супер-окон
    if x_bridge > wp.RAM_WAVE_LIMIT_X and wp.SUPER_WINDOW_BLOCKS > 1 and math.isqrt(x_bridge) > wp.SUPER_WINDOW_SPLIT_P:
        b_s_all = max(x_base + 1, 7) // 30
        b_e_all = x_bridge // 30
        tot_b_all = b_e_all - b_s_all + 1
        blk_len_est = wp.choose_auto_block(x_bridge, tot_b_all, True)
        tot_blks_all = (tot_b_all + blk_len_est - 1) // blk_len_est

        if tot_blks_all >= 2:
            wp.cleanup_orphaned_super_bins()
            eff_sw_k = wp.choose_safe_super_blocks(wp.SUPER_WINDOW_BLOCKS, blk_len_est)
            if eff_sw_k >= 2:
                use_live = hasattr(lib, "sieve_super_window_ex_c")
                sub_x = x_base
                sub_pi = pi_base
                series_num = 0
                est_series = (tot_blks_all + eff_sw_k - 1) // eff_sw_k

                while sub_x < x_bridge:
                    rem_b_s = max(sub_x + 1, 7) // 30
                    rem_b_e = x_bridge // 30
                    rem_b_tot = rem_b_e - rem_b_s + 1
                    rem_blks = (rem_b_tot + blk_len_est - 1) // blk_len_est
                    if rem_blks < 2:
                        break

                    series_num += 1
                    sub_end = min(x_bridge, (rem_b_s + eff_sw_k * blk_len_est) * 30 - 1)
                    ser_lbl = f"Мост FindNthPrime ({n_threads} потоков, Супер-окно #{series_num}/{est_series})"
                    print(
                        f"\n[Этап 1 | Серия #{series_num}/{est_series}] "
                        f"({wp.fmt(sub_x)} ; {wp.fmt(sub_end)}] (L = {wp.fmt(sub_end - sub_x)})..."
                    )

                    t_ser = time.perf_counter()

                    def _on_bridge_blk(step_num, tot_k, bx0, bx1, bres, amort_sec, _lbl=ser_lbl):
                        rep = wp.format_report(f"{_lbl} [бл.{step_num}/{tot_k}]", bx0, bx1, bx1 - bx0, bres, amort_sec)
                        print("\n" + rep)
                        append_to_log(rep)

                    resume_meta = {"caller": "FindNthPrime", "direction": "forward"}
                    if target_n is not None:
                        resume_meta["target_n"] = str(target_n)
                    chunk_list = wp.run_super_window_c(
                        lib, sub_x, sub_end, sub_pi, n_threads,
                        custom_block=blk_len_est,
                        reverse_order=False,
                        on_block_done=_on_bridge_blk if use_live else None,
                        mode_label=ser_lbl,
                        enable_resume_save=True,
                        update_cursor=False,
                        extra_resume_meta=resume_meta,
                    )
                    if chunk_list is None:
                        break

                    dt_ser = time.perf_counter() - t_ser
                    if use_live:
                        sub_pi = chunk_list[-1][2]["pi_total"]
                    else:
                        dt_each = dt_ser / max(1, len(chunk_list))
                        for idx_b, (bx0, bx1, bres) in enumerate(chunk_list, 1):
                            sub_pi = bres["pi_total"]
                            rep = wp.format_report(f"{ser_lbl} [бл.{idx_b}/{len(chunk_list)}]", bx0, bx1, bx1 - bx0, bres, dt_each)
                            append_to_log(rep)

                    ser_found = sum(r["found"] for _, _, r in chunk_list)
                    spd = (sub_end - sub_x) / dt_ser if dt_ser > 0 else 0
                    print(
                        f"  [Серия #{series_num} завершена] +{wp.fmt(ser_found)} простых за {dt_ser:.1f} с "
                        f"({wp.fmt(int(spd))} чисел/с) | pi({wp.fmt(sub_end)}) = {wp.fmt(sub_pi)}"
                    )
                    sub_x = sub_end

                # Добираем оставшийся одиночный хвостовой блок (если остался < 2 блоков)
                if sub_x < x_bridge:
                    print(f"\n[Этап 1 | Финальный блок моста] ({wp.fmt(sub_x)} ; {wp.fmt(x_bridge)}] (L = {wp.fmt(x_bridge - sub_x)})...")
                    t_tail = time.perf_counter()
                    res_t = wp.run_range_c(lib, sub_x, x_bridge, sub_pi, None, None, None, None, None, n_threads)
                    dt_tail = time.perf_counter() - t_tail
                    sub_pi = res_t["pi_total"]
                    if sub_pi is not None:
                        rep_t = wp.format_report(f"Мост FindNthPrime ({n_threads} потоков)", sub_x, x_bridge, x_bridge - sub_x, res_t, dt_tail)
                        append_to_log(rep_t)
                        print(f"Промежуточная точка моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(x_bridge)}) = {wp.fmt(sub_pi)}")
                    sub_x = x_bridge

                return sub_x, sub_pi

    # Одиночный волновой проход (или малый диапазон X <= RAM_WAVE_LIMIT_X)
    print(f"Этап 1: волновой проход ({wp.fmt(x_base)} ; {wp.fmt(x_bridge)}] (L = {wp.fmt(x_bridge - x_base)})...")
    t_s1 = time.perf_counter()
    if x_base <= wp.RAM_WAVE_LIMIT_X and x_bridge <= wp.RAM_WAVE_LIMIT_X:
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
    return x_bridge, pi_bridge


def run_wave_bridge_backward_v55(lib, x_bridge: int, x_right: int, pi_right: int, n_threads: int, target_n: int | None = None) -> tuple[int, int]:
    """
    Выполняет Этап 1 (обратный волновой проход (x_bridge ; x_right] справа налево)
    с поддержкой Супер-окна v5.5 (reverse_order=True), авто-ОЗУ, автобаланса CPU/GPU
    и поблочным сохранением в prime_intervals_log.txt.
    Не изменяет курсоры (update_cursor=False).
    """
    if x_right <= x_bridge:
        return x_right, pi_right

    # Проверяем, выгодно ли разбить обратный мост на серии Супер-окон
    if x_right > wp.RAM_WAVE_LIMIT_X and wp.SUPER_WINDOW_BLOCKS > 1 and math.isqrt(x_right) > wp.SUPER_WINDOW_SPLIT_P:
        b_s_all = max(x_bridge + 1, 7) // 30
        b_e_all = x_right // 30
        tot_b_all = b_e_all - b_s_all + 1
        blk_len_est = wp.choose_auto_block(x_right, tot_b_all, True)
        tot_blks_all = (tot_b_all + blk_len_est - 1) // blk_len_est

        if tot_blks_all >= 2:
            wp.cleanup_orphaned_super_bins()
            eff_sw_k = wp.choose_safe_super_blocks(wp.SUPER_WINDOW_BLOCKS, blk_len_est)
            if eff_sw_k >= 2:
                use_live = hasattr(lib, "sieve_super_window_ex_c")
                sub_hi = x_right
                sub_pi = pi_right
                series_num = 0
                est_series = (tot_blks_all + eff_sw_k - 1) // eff_sw_k

                while sub_hi > x_bridge:
                    rem_b_s = max(x_bridge + 1, 7) // 30
                    rem_b_e = sub_hi // 30
                    rem_b_tot = rem_b_e - rem_b_s + 1
                    rem_blks = (rem_b_tot + blk_len_est - 1) // blk_len_est
                    if rem_blks < 2:
                        break

                    series_num += 1
                    sub_b_s_cand = rem_b_e - eff_sw_k * blk_len_est + 1
                    sub_lo = max(x_bridge, sub_b_s_cand * 30 - 1)
                    ser_lbl = f"Обратный мост FindNthPrime ({n_threads} потоков, Супер-окно #{series_num}/{est_series}, назад)"
                    print(
                        f"\n[Этап 1 | Обратная серия #{series_num}/{est_series}] "
                        f"({wp.fmt(sub_lo)} ; {wp.fmt(sub_hi)}] (L = {wp.fmt(sub_hi - sub_lo)})..."
                    )

                    t_ser = time.perf_counter()

                    def _on_bridge_bwd_blk(step_num, tot_k, bx0, bx1, bres, amort_sec, _lbl=ser_lbl):
                        rep = wp.format_report(f"{_lbl} [бл.{step_num}/{tot_k}]", bx0, bx1, bx1 - bx0, bres, amort_sec)
                        print("\n" + rep)
                        append_to_log(rep)

                    resume_meta = {"caller": "FindNthPrime", "direction": "backward"}
                    if target_n is not None:
                        resume_meta["target_n"] = str(target_n)
                    chunk_list = wp.run_super_window_c(
                        lib, sub_lo, sub_hi, None, n_threads,
                        custom_block=blk_len_est,
                        reverse_order=True,
                        pi_right=sub_pi,
                        on_block_done=_on_bridge_bwd_blk if use_live else None,
                        mode_label=ser_lbl,
                        enable_resume_save=True,
                        update_cursor=False,
                        extra_resume_meta=resume_meta,
                    )
                    if chunk_list is None:
                        break

                    dt_ser = time.perf_counter() - t_ser
                    if use_live:
                        for _, _, bres in chunk_list:
                            sub_pi = bres["pi_total"]
                    else:
                        dt_each = dt_ser / max(1, len(chunk_list))
                        for idx_b, (bx0, bx1, bres) in enumerate(reversed(chunk_list), 1):
                            sub_pi -= bres["found"]
                            bres["pi_total"] = sub_pi
                            bres["pi_mark_x"] = bx0
                            rep = wp.format_report(f"{ser_lbl} [бл.{idx_b}/{len(chunk_list)}]", bx0, bx1, bx1 - bx0, bres, dt_each)
                            append_to_log(rep)

                    ser_found = sum(r["found"] for _, _, r in chunk_list)
                    spd = (sub_hi - sub_lo) / dt_ser if dt_ser > 0 else 0
                    print(
                        f"  [Обратная серия #{series_num} завершена] -{wp.fmt(ser_found)} простых за {dt_ser:.1f} с "
                        f"({wp.fmt(int(spd))} чисел/с) | pi({wp.fmt(sub_lo)}) = {wp.fmt(sub_pi)}"
                    )
                    sub_hi = sub_lo

                # Добираем оставшийся одиночный хвостовой блок (если остался < 2 блоков)
                if sub_hi > x_bridge:
                    print(f"\n[Этап 1 | Финальный блок обратного моста] ({wp.fmt(x_bridge)} ; {wp.fmt(sub_hi)}] (L = {wp.fmt(sub_hi - x_bridge)})...")
                    t_tail = time.perf_counter()
                    res_t = wp.run_range_c(lib, x_bridge, sub_hi, None, None, None, None, None, None, n_threads)
                    dt_tail = time.perf_counter() - t_tail
                    sub_pi -= res_t["found"]
                    res_t["pi_total"] = sub_pi
                    res_t["pi_mark_x"] = x_bridge
                    rep_t = wp.format_report(f"Обратный мост FindNthPrime ({n_threads} потоков, назад)", x_bridge, sub_hi, sub_hi - x_bridge, res_t, dt_tail)
                    append_to_log(rep_t)
                    print(f"Промежуточная точка обратного моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(x_bridge)}) = {wp.fmt(sub_pi)}")
                    sub_hi = x_bridge

                return sub_hi, sub_pi

    # Одиночный обратный волновой проход (или малый диапазон X <= RAM_WAVE_LIMIT_X)
    print(f"Этап 1: обратный волновой проход ({wp.fmt(x_bridge)} ; {wp.fmt(x_right)}] (L = {wp.fmt(x_right - x_bridge)})...")
    t_s1 = time.perf_counter()
    res = wp.run_range_c(lib, x_bridge, x_right, None, None, None, None, None, None, n_threads)
    dt_s1 = time.perf_counter() - t_s1
    pi_bridge = pi_right - res["found"]
    res["pi_total"] = pi_bridge
    res["pi_mark_x"] = x_bridge

    s1_label = f"Обратный мост FindNthPrime ({n_threads} потоков, назад)"
    s1_report = wp.format_report(s1_label, x_bridge, x_right, x_right - x_bridge, res, dt_s1)
    append_to_log(s1_report)
    print(f"Промежуточная точка обратного моста сохранена в {wp.LOG_TXT_FILE}: pi({wp.fmt(x_bridge)}) = {wp.fmt(pi_bridge)}")
    return x_bridge, pi_bridge


def main():
    try:
        _run_interactive_main()
    except (KeyboardInterrupt, wp.CalculationCancelled) as exc:
        msg = str(exc).strip() or "Поиск прерван пользователем (Ctrl+C)."
        print(f"\n[Остановлено] {msg}")
        if wp.load_super_resume() is not None:
            print(f"Точка паузы Супер-окна сохранена в {wp.SUPER_RESUME_FILE} — при повторном запуске FindNthPrime.py продолжит без повторного Прохода 1.")
        print(f"Ранее сохранённые промежуточные блоки моста в {wp.LOG_TXT_FILE} не повреждены.")


def _run_interactive_main():
    print("=== ПОИСК N-ГО ПРОСТОГО ЧИСЛА ПО ВОЛНОВОЙ БАЗЕ v5.5 (MOD-30 + GPU + СУПЕР-ОКНО + АВТОБАЛАНС) ===")
    wp.load_or_create_config()
    lib = wp.compile_or_load_dll()

    max_hw = lib.get_openmp_info_c()
    default_t = wp.choose_default_threads(max_hw)
    free_t = max_hw - default_t
    free_note = f", {free_t} оставлено системе" if free_t > 0 else ""
    print(f"Доступно логических потоков CPU: {max_hw} (по умолчанию используем {default_t}{free_note})")

    if hasattr(lib, "get_cpu_caps_c"):
        c_avx2 = ctypes.c_int(0)
        c_popcnt = ctypes.c_int(0)
        lib.get_cpu_caps_c(ctypes.byref(c_avx2), ctypes.byref(c_popcnt))
        isa_parts = ["AVX2" if c_avx2.value else "SSE2/скалярный"]
        if c_popcnt.value:
            isa_parts.append("POPCNT")
        print(f"Набор инструкций CPU (рантайм) : {' + '.join(isa_parts)}")

    ram_info = wp.get_system_ram_bytes()
    if ram_info is not None:
        auto_b30 = wp.choose_auto_block(10**27, 10**12, True)
        safe_k = wp.choose_safe_super_blocks(wp.SUPER_WINDOW_BLOCKS, auto_b30)
        print(
            f"Оперативная память (RAM)       : {wp.fmt_bytes(ram_info[0])} "
            f"(свободно: {wp.fmt_bytes(ram_info[1])} | автоблок Mod-30: {wp.fmt_bytes(auto_b30)} | Супер-окно: до {safe_k} бл.)"
        )
    print(f"Конфигурация                   : {wp.CONFIG_FILE} (корзины: {wp.SUPER_WINDOW_DIR})")

    gpu_info_str = ""
    if wp.USE_GPU_TAIL and hasattr(lib, "get_gpu_tail_info_c"):
        gbuf = ctypes.create_string_buffer(256)
        if lib.get_gpu_tail_info_c(gbuf, 256) == 0:
            gpu_info_str = gbuf.value.decode("utf-8", errors="replace")
            print(f"Ускоритель хвоста L4 (GPU)     : {gpu_info_str} [gpu_tail.dll активен]")
        else:
            print("Ускоритель хвоста L4 (GPU)     : gpu_tail.dll не найден/недоступен -> резерв CPU L4")
    elif not wp.USE_GPU_TAIL:
        print("Ускоритель хвоста L4 (GPU)     : отключён настройкой use_gpu_tail = false")
    print("Подсказка: Ctrl+C — безопасная остановка; флаг --recalibrate — повторный замер CPU/GPU.")

    raw_t = input(f"Количество потоков [Enter = {default_t}]: ").strip()
    n_threads = default_t if raw_t == "" else max(1, min(max_hw, int(raw_t)))

    force_recal = any(arg in ("--recalibrate", "-r") for arg in sys.argv[1:])
    wp.load_or_calibrate_hw_profile(lib, n_threads, gpu_info_str, force_recalibrate=force_recal)

    wp.cleanup_orphaned_super_bins()
    resumed_target_n: int | None = None
    pending_resume = wp.load_super_resume()
    if pending_resume is not None:
        rem_ids, missing_bins, bins_bytes = wp.inspect_super_resume_bins(pending_resume)
        tot_k = int(pending_resume["num_blocks"])
        done_k = tot_k - len(rem_ids)
        dir_str = "НАЗАД" if pending_resume.get("reverse_order") else "ВПЕРЁД"
        extra_meta = pending_resume.get("extra_meta") if isinstance(pending_resume.get("extra_meta"), dict) else {}
        saved_tn = int(extra_meta["target_n"]) if extra_meta.get("target_n") else None
        print("\n================ ОБНАРУЖЕНО НЕЗАВЕРШЁННОЕ СУПЕР-ОКНО ================")
        print(f"Сохранено        : {pending_resume.get('saved_at', '?')} | Направление: {dir_str}")
        if saved_tn is not None:
            print(f"Целевой номер N  : {wp.fmt(saved_tn)}")
        print(f"Полный отрезок   : ({wp.fmt(int(pending_resume['x_start']))} ; {wp.fmt(int(pending_resume['x_end']))}]")
        print(f"Готово блоков    : {done_k} из {tot_k} (осталось добрать: {len(rem_ids)})")
        if pending_resume.get("last_x") is not None and pending_resume.get("cur_pi") is not None:
            print(f"Последняя точка  : X = {wp.fmt(int(pending_resume['last_x']))} | pi(X) = {wp.fmt(int(pending_resume['cur_pi']))}")
        print(f"Корзины на диске : {pending_resume['temp_dir']} ({wp.fmt_bytes(bins_bytes)})")
        if missing_bins:
            print(f"[Внимание] Отсутствуют файлы корзин ({len(missing_bins)} шт.): {missing_bins[0]}")
        print("=====================================================================")
        if not missing_bins:
            print("  1 — Продолжить прерванное Супер-окно (без повторного Прохода 1)")
            print("  2 — Удалить сохранённые корзины и начать новый поиск")
            print("  3 — Выйти без изменений")
            rc_choice = input("Ваш выбор [1/2/3, Enter = 1]: ").strip()
        else:
            print("  2 — Очистить битое состояние паузы и начать новый поиск")
            print("  3 — Выйти без изменений")
            rc_choice = input("Ваш выбор [2/3, Enter = 3]: ").strip() or "3"

        if rc_choice in ("", "1") and not missing_bins:
            t_res0 = time.perf_counter()
            base_lbl = str(pending_resume.get("mode_label", f"Мост FindNthPrime ({n_threads} потоков)"))
            is_bwd_r = bool(pending_resume.get("reverse_order", False))
            resumed_cnt = 0

            def _on_resumed_bridge_blk(step_num, tot_blks, bx0, bx1, bres, amort_sec):
                nonlocal resumed_cnt
                resumed_cnt += 1
                dir_tag = ", назад [возобн.]" if is_bwd_r else " [возобн.]"
                rep = wp.format_report(f"{base_lbl} [бл.{step_num}/{tot_blks}{dir_tag}]", bx0, bx1, bx1 - bx0, bres, amort_sec)
                print("\n" + rep)
                append_to_log(rep)

            wp.run_super_window_c(
                lib, 0, 0, None, n_threads,
                on_block_done=_on_resumed_bridge_blk,
                resume_state=pending_resume,
                enable_resume_save=True,
                update_cursor=False,
            )
            dt_res = time.perf_counter() - t_res0
            print(f"\n[Возобновлённое Супер-окно завершено] Добрано {resumed_cnt} бл. за {dt_res:.1f} с.")
            if saved_tn is not None:
                print(f"Продолжаем поиск p_N для N = {wp.fmt(saved_tn)} с обновлённой опорной точки...")
                resumed_target_n = saved_tn
        elif rc_choice == "2":
            wp.clear_super_resume(delete_bins=True)
            wp.cleanup_orphaned_super_bins()
            print("Состояние паузы и временные корзины удалены.\n")
        else:
            print("Выход без изменений.")
            return

    if resumed_target_n is not None:
        target_n = resumed_target_n
    else:
        raw_n = input("Введите порядковый номер простого числа N (например, 10^24 + 10^12): ").strip()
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

    # Проверяем, не находится ли правая опорная точка ближе левой (в пределах локального отступа)
    use_right_anchor = False
    pi_right = x_right = None
    if right_anchors:
        pi_right, x_right = right_anchors[0]
        x_est_r = estimate_x_from_anchor(x_right, pi_right, target_n)
        delta_right_x = max(0, x_right - x_est_r)
        if (not left_anchors) or delta_right_x < delta_left_x:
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
            x_bridge, pi_bridge = run_wave_bridge_backward_v55(lib, x_bridge, x_right, pi_right, n_threads, target_n=target_n)

        saved_anchor_x = x_bridge
        saved_anchor_pi = pi_bridge

        if pi_bridge < target_n:
            undershoot = target_n - pi_bridge
            print(f"Точка обратного моста перешла N на {wp.fmt(undershoot)} простых — выполняем точный добор вперёд от {wp.fmt(x_bridge)}...")
            prev_p, found_p, next_p = advance_exact_primes(x_bridge, pi_bridge, target_n, n_threads)
            direction_note = "добор после обратного моста"
        else:
            rem_primes = pi_bridge - target_n
            print(f"Точный отступ на {wp.fmt(rem_primes)} простых назад от {wp.fmt(x_bridge)}...")
            prev_p, found_p, next_p = retreat_exact_primes(x_bridge, pi_bridge, target_n, n_threads)
            direction_note = "отступ после обратного моста" if x_bridge < x_right else "назад от правой опоры"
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
            x_bridge, pi_bridge = run_wave_bridge_v55(lib, x_base, x_bridge, pi_base, n_threads, target_n=target_n)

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


if __name__ == "__main__":
    main()
