import os
import struct
import time
import WindowPrime6 as wp


def read_shard_header(path: str) -> dict:
    with open(path, "rb") as f:
        magic, min_p, max_cov, last_p, w_cnt, d_bytes = struct.unpack("<8sQQQQQ", f.read(48))
    return {
        "magic": magic.decode("ascii", errors="replace"),
        "min_p_start": min_p,
        "max_p_covered": max_cov,
        "last_prime": last_p,
        "wave_count": w_cnt,
        "data_bytes": d_bytes,
        "actual_size": os.path.getsize(path),
    }


def main():
    print("=== БЕЗОПАСНАЯ ДОЗАПИСЬ ХВОСТА ТОМА WAVES_SHARD_1E26.BIN ===")
    lib = wp.compile_or_load_dll()

    max_hw = lib.get_openmp_info_c()
    default_t = min(wp.DEFAULT_THREADS, max_hw) if max_hw > 1 else 1
    raw_t = input(f"Количество потоков [Enter = {default_t}]: ").strip()
    n_threads = default_t if raw_t == "" else max(1, min(max_hw, int(raw_t)))

    raw_target = input("Целевая верхняя граница p для тома 1e26 [Enter = 7.64*10^12]: ").strip()
    target_p = 7_640_000_000_000 if raw_target == "" else wp.parse_number(raw_target)
    if target_p % 2 == 0:
        target_p -= 1

    script_dir = os.path.dirname(os.path.abspath(__file__))
    shard26 = os.path.join(script_dir, "waves_shard_1e26.bin")
    if not os.path.exists(shard26):
        raise FileNotFoundError(f"Файл {shard26} не найден.")

    before = read_shard_header(shard26)
    expected_sz = 64 + before["data_bytes"]
    if before["magic"] != "WSHD0002" or before["actual_size"] != expected_sz:
        raise RuntimeError(
            f"Нарушена целостность заголовка {shard26}: "
            f"на диске {before['actual_size']} байт, в заголовке {expected_sz} байт."
        )

    print(f"\nСостояние ДО дозаписи:")
    print(f"  Покрыто до p       : {wp.fmt(before['max_p_covered'])}")
    print(f"  Последняя волна p  : {wp.fmt(before['last_prime'])}")
    print(f"  Волн в томе 1e26   : {wp.fmt(before['wave_count'])}")
    print(f"  Размер на диске    : {wp.fmt_bytes(before['actual_size'])}")

    if target_p <= before["max_p_covered"]:
        print("\nТом уже покрывает указанную границу, дозапись не требуется.")
        return

    print(f"\nЗапуск дозаписи до p = {wp.fmt(target_p)}...")
    t0 = time.perf_counter()
    res = wp.ensure_shards_ready(lib, target_p, n_threads)
    added_waves = res[-2]
    elapsed = time.perf_counter() - t0

    after = read_shard_header(shard26)
    print(f"\nСостояние ПОСЛЕ дозаписи (за {elapsed:.2f} с):")
    print(f"  Покрыто до p       : {wp.fmt(after['max_p_covered'])}")
    print(f"  Последняя волна p  : {wp.fmt(after['last_prime'])}")
    print(f"  Добавлено волн     : +{wp.fmt(added_waves)}")
    print(f"  Всего волн в томе  : {wp.fmt(after['wave_count'])}")
    print(f"  Новый размер файла : {wp.fmt_bytes(after['actual_size'])}")
    print(f"  Запас по высоте X  : до {wp.fmt(after['max_p_covered'] ** 2)}")


if __name__ == "__main__":
    main()