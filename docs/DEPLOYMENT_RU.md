# Волновой калькулятор простых чисел — комплект v5.5

Универсальный высокопроизводительный комплекс для подсчёта простых чисел на произвольных отрезках до $10^{28}$ (`WindowPrime6.py`) и поиска точного $N$-го простого числа (`FindNthPrime.py`) с поддержкой колеса Mod-30, автоопределения AVX2/POPCNT, OpenCL-ускорения на любых GPU (NVIDIA, AMD, Intel), Супер-окна и автоматической калибровки баланса CPU/GPU.

---

## 1. Состав комплекта для переноса на другой ПК

### Обязательные файлы (кладутся в одну папку)

| Файл | Назначение |
| --- | --- |
| `WindowPrime6.py` | Основной калькулятор отрезков (одиночный/пакетный режим, Супер-окно, пауза `Ctrl+C`, защита курсоров) |
| `FindNthPrime.py` | Поиск точного $N$-го простого числа $p_N$ (волновой мост + точный добор/отступ) |
| `wave_sieve.c` | Исходный код ядра CPU (Mod-30, L1/L2-корзины, рантайм-диспетчеризация AVX2/POPCNT, Супер-окно) |
| `wave_sieve.dll` *(или `.so`)* | Скомпилированная библиотека ядра CPU (переносимая сборка `x86-64`, работает на любых 64-битных ПК) |
| `gpu_tail.c` | Исходный код универсального ускорителя хвоста L4 (OpenCL 1.2, RA16, без зависимости от CUDA/OpenCL SDK) |
| `gpu_tail.dll` *(или `.so`)* | Скомпилированная библиотека GPU-ускорителя (опционально: при отсутствии или без GPU расчёт идёт на CPU) |

### Пользовательские данные и база волн (переносятся по желанию)

| Файл / группа | Что хранит и нужно ли переносить |
| --- | --- |
| `prime_intervals_log.txt` | Журнал всех пройденных отрезков и найденных $p_N$; используется для мгновенных ответов и опорных точек |
| `high_range_cursor.txt` | Последняя пройденная отметка вперёд ($X > 10^{18}$); защищена от понижения при тестовых прогонах |
| `backward_range_cursor.txt` | Последняя пройденная отметка назад |
| `waves_checkpoint_128.bin` | База фаз для малых диапазонов ($X \le 10^{7}$ / старая база до $10^{18}$) |
| `waves_shard_1e18.bin` … `1e26.bin` (+ `.idx`) | Раздельные дельта-тома базы волн (~1 байт/волна); отсутствующие тома достроятся автоматически при расчёте |

### Файлы, создаваемые автоматически на новом ПК (переносить НЕ нужно)

| Файл | Назначение |
| --- | --- |
| `config.json` | Локальные пути и лимиты под конкретный ПК; создаётся сам при первом запуске |
| `hw_profile.json` | Кэш 3-секундной автокалибровки CPU/GPU; пересоздаётся автоматически при смене железа, числа потоков или DLL |
| `super_resume.json` | Точка паузы незавершённого Супер-окна (привязана к временным корзинам `sw_blk_*.bin` на текущем ПК) |

---

## 2. Системные требования

* **ОС:** 64-битная Windows 10/11 или Linux (`x86-64`).
* **Python:** 3.10 или новее (только стандартная библиотека — `pip install` не требуется).
* **ОЗУ (RAM):** от 4 ГБ (размер блока Mod-30 и число блоков Супер-окна подбираются автоматически под доступную память).
* **GPU (необязательно):** любая видеокарта с OpenCL 1.2+ и установленным штатным драйвером (NVIDIA, AMD Radeon, Intel Arc/Xe/UHD). Установка CUDA Toolkit или OpenCL SDK не требуется.
* **Компилятор (только для пересборки DLL):** MinGW-w64 GCC (Windows) или системный GCC (Linux).

---

## 3. Команды пересборки DLL

### Windows (PowerShell, MinGW-w64 GCC)

Универсальные переносимые сборки (работают на любом 64-битном CPU, с автоматическим включением AVX2 и POPCNT во время запуска):

```powershell
# Ядро CPU (wave_sieve.dll)
& "C:\mingw64\bin\gcc.exe" -O3 -shared -static -fopenmp -march=x86-64 -mtune=generic wave_sieve.c -o wave_sieve.dll

# Универсальный ускоритель GPU (gpu_tail.dll)
& "C:\mingw64\bin\gcc.exe" -O3 -shared -static -fopenmp -march=x86-64 -mtune=generic gpu_tail.c -o gpu_tail.dll
```

### Linux (bash, GCC)

```bash
gcc -O3 -shared -fPIC -fopenmp -march=x86-64 -mtune=generic wave_sieve.c -o wave_sieve.so -lm -ldl -lpthread
gcc -O3 -shared -fPIC -fopenmp -march=x86-64 -mtune=generic gpu_tail.c -o gpu_tail.so -lm -ldl -lpthread
```

*(Флаг `-static` на Windows вшивает `libgomp` и `libwinpthread` внутрь DLL, поэтому на новом ПК компилятор MinGW устанавливать не нужно.)*

---

## 4. Настройка `config.json`

При первом запуске `WindowPrime6.py` или `FindNthPrime.py` рядом со скриптом автоматически создаётся `config.json`. Пример конфигурации:

```json
{
  "comment": "Автоматически создано WindowPrime6 v5.5. Поля null означают автоопределение под текущий ПК.",
  "threads": null,
  "max_ram_block_gb": null,
  "auto_calibrate": true,
  "use_gpu_tail": true,
  "max_disk_shard_exp": 26,
  "super_window_dir": "temp_hits",
  "super_window_blocks": 20,
  "super_window_split_p": 1000000000000,
  "shard_custom_paths": {}
}
```

### Описание параметров

* **`threads`** (`null` или целое) — число потоков CPU по умолчанию (`null` = автоподбор с резервом 1–4 потоков для ОС).
* **`max_ram_block_gb`** (`null` или дробное, напр. `6.21` или `2.0`) — потолок размера одного блока Mod-30 в ГБ ОЗУ (`null` = автоподбор под объём RAM компьютера).
* **`auto_calibrate`** (`true` / `false`) — автоматический 3-секундный замер CPU/GPU при первом запуске или смене железа с сохранением в `hw_profile.json`.
* **`use_gpu_tail`** (`true` / `false`) — включает или полностью отключает GPU-ускоритель `gpu_tail.dll`.
* **`max_disk_shard_exp`** (`26`, `25`, `24`, `0` или `null`) — максимальная степень $10^k$ томов на SSD:
  * `26` — тома на диске до $p \le 10^{13}$ (~350 ГБ), хвост выше $10^{13}$ считается на лету (GPU/CPU).
  * `24` — компактный режим (~35 ГБ на диске, тома до $p \le 10^{12}$).
  * `0` — бездисковый режим (все волны выше пула L2 $3{,}5 \cdot 10^8$ считаются на лету).
* **`super_window_dir`** — папка для временных корзин Супер-окна (рекомендуется быстрый SSD **без сжатия NTFS**; корзины удаляются автоматически после завершения блока).
* **`super_window_blocks`** — максимум блоков $K$ в одной серии Супер-окна (`1` — отключить Супер-окно; при малом ОЗУ автоматически ограничивается).
* **`super_window_split_p`** — граница волн для Прохода 1 Супер-окна (по умолчанию `1000000000000` = $10^{12}$).
* **`shard_custom_paths`** — словарь переноса крупных томов на другой диск, например:
  ```json
  "shard_custom_paths": {
    "waves_shard_1e25.bin": "D:\\Prime\\Volna1\\waves_shard_1e25.bin",
    "waves_shard_1e26.bin": "D:\\Prime\\Volna1\\waves_shard_1e26.bin"
  }
  ```
  Если путь или диск не найдены на новом ПК, том ищется в папке скрипта.

---

## 5. Полезные команды и диагностика

### Запуск основных программ
```powershell
py WindowPrime6.py
py FindNthPrime.py
```

### Принудительная повторная калибровка CPU/GPU (`hw_profile.json`)
```powershell
py WindowPrime6.py --recalibrate
py FindNthPrime.py --recalibrate
```

### Список всех доступных OpenCL GPU и ручной выбор видеокарты
```powershell
# Показать список обнаруженных GPU и выбранное устройство
py -c "import ctypes; g=ctypes.CDLL('./gpu_tail.dll'); g.gpu_tail_list_devices_c.argtypes=[ctypes.c_char_p,ctypes.c_int]; g.gpu_tail_get_info_c.argtypes=[ctypes.c_char_p,ctypes.c_int]; lb=ctypes.create_string_buffer(1024); ib=ctypes.create_string_buffer(256); n=g.gpu_tail_list_devices_c(lb,1024); rc=g.gpu_tail_get_info_c(ib,256); print('GPU:', n); print(lb.value.decode().strip()); print('Selected (rc=%d):' % rc, ib.value.decode())"

# Принудительно выбрать GPU по индексу или части имени (напр. 0, NVIDIA, Radeon, Intel)
$env:WAVE_GPU_DEVICE = "0"
py WindowPrime6.py
```

### Быстрый чек-лист переноса на новый ПК
1. Скопируйте 6 обязательных файлов в папку на новом ПК (плюс `prime_intervals_log.txt` и нужные тома `.bin`/`.idx`, если хотите не строить их заново).
2. Не копируйте старые `config.json` и `hw_profile.json` — при первом запуске `py WindowPrime6.py` они автоматически подстроятся под диски, ОЗУ, CPU и видеокарту новой машины.
3. При необходимости поправьте `super_window_dir` и `shard_custom_paths` в созданном `config.json`.
