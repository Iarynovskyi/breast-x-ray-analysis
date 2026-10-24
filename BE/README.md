# MediScan AI — бекенд (пакет `mediscan`)

Бакалаврська дипломна робота: мультимодальна система для рентгенограм грудної клітки (CXR) на MIMIC-CXR-JPG v2.1.0.

1. **CV** — мультилейбл-класифікація 14 міток CheXpert (13 патологій + `No Finding`), пороги для кожного класу, Grad-CAM.
2. **NLP** — генерація радіологічного звіту (LSTM-декодер, кондиціонований на ознаках і ймовірностях CV).
3. **API** — FastAPI (`mediscan serve`) для демо-фронтенду `../FE`.

Поточний чемпіон (з 25.10.2026): `convnext_small` (run_039), **val macro AUROC 0.7942** [0.7875, 0.8004] на 14 класах
(власний hold-out, відновлені мітки, -1 маскується). Це AUROC, а не accuracy. Деталі — `docs/experiments.md`.

---

## 1. Встановлення (Windows 11, RTX 50xx)

Робоче середовище — `D:\diploma\.venv` (Python 3.12). Для RTX 50xx (Blackwell, sm_120) потрібен **nightly torch з CUDA 12.8**:
стабільні збірки cu124 падають з `CUDA error: no kernel image`.

```powershell
python -m venv D:\diploma\.venv
D:\diploma\.venv\Scripts\activate
pip install --pre torch==2.12.0.dev20260408+cu128 torchvision==0.27.0.dev20260407+cu128 --index-url https://download.pytorch.org/whl/nightly/cu128
cd BE
pip install -r requirements/base.txt -r requirements/api.txt -r requirements/dev.txt
pip install --no-deps grad-cam==1.5.7      # без залежностей: інакше тягне opencv-python (конфлікт з headless)
pip install -e . --no-deps                 # пакет mediscan + консольна команда `mediscan`
```

Без GPU (CI, ноутбук без CUDA): замість nightly — `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.
На Windows у консолі краще `$env:PYTHONUTF8 = "1"` (у логах кирилиця).

## 2. Дані: доступ і правила

MIMIC-CXR-JPG — credentialed-датасет PhysioNet. Потрібні: акаунт PhysioNet, пройдений курс CITI «Data or Specimens Only
Research», підписаний **Data Use Agreement** для MIMIC-CXR-JPG v2.1.0. Облікові дані для завантаження лежать у `BE/.netrc` /
`BE/.env` (ніколи не комітити).

**DUA забороняє публікувати** зображення, мітки, тексти звітів і похідні від них (Grad-CAM, `predictions_*.npz`, `report.html`).
Тому `data/`, `runs/`, `models/` — у `.gitignore`, і їх не можна вставляти в зовнішні сервіси.

Структура на диску (після фази 5 рефакторингу):

```
BE/data/raw/mimic-cxr-jpg/files/p10…p19/     знімки (у CSV jpg_path відносний: p10/p100…/s…/x.jpg)
BE/data/raw/mimic-cxr-jpg/*.csv.gz           metadata, chexpert; mimic-cxr-2.1.0-test-set-labeled.csv
BE/data/processed/splits/strict_v2/          strict_{train,val,test}.csv (по пацієнтах, seed 42), manifest.json
BE/data/processed/nlp/                       reports_clean.csv, multimodal_dataset.csv
BE/data/interim/, BE/data/legacy/            проміжні файли, логи, старі артефакти
BE/runs/run_NNN_<arch>_<tag>/                рани; runs/_smoke/ — smoke; runs/legacy/ — run_001…037
BE/models/                                   champion.json, champion_<arch>.pth, nlp/, legacy/
```

Спліт: 55 075 фронтальних знімків, 22 441 пацієнт (train 44 371 / val 5 405 / test 5 296), пацієнти не перетинаються.
Мітки: NaN -> 0, **-1 (невизначено) маскується** в лосі й метриках. Тест-сет — **лише для фінальних звітів** (`--final`).

## 3. CLI

```powershell
mediscan doctor                                  # read-only перевірка: env, імпорти, ваги, дані (55 075 файлів), NLP, API, чемпіон на val
mediscan config experiment=convnext_small_baseline   # злитий конфіг + ефективні гіперпараметри, нічого не запускає
mediscan train experiment=smoke                  # smoke < 5 хв -> runs/_smoke/
mediscan train experiment=convnext_small_baseline    # повний ран (~3 год на RTX 5070 Laptop)
mediscan predict --run run_039 --split val       # -> runs/<ран>/predictions_val.npz
mediscan report --run run_039                    # -> runs/<ран>/report.html + report.md (F1–F16, Grad-CAM)
mediscan report leaderboard                      # -> runs/index.csv, runs/leaderboard.html
mediscan eval --split val                        # детальні метрики чемпіона з bootstrap CI
mediscan thresholds --champion                   # пороги Youden на val -> champion.json
mediscan promote run_039                         # зробити ран чемпіоном (автоматично — лише при кращому val)
mediscan predict path\to\x.jpg --cam out\        # передбачення чемпіона + Grad-CAM
mediscan caption path\to\x.jpg                   # текстовий звіт (NLP, greedy)
mediscan inspect --dicom <dicom_id>              # сирі мітки знімка й спліт
mediscan serve                                   # API на http://127.0.0.1:8000 (налаштування: configs/api.yaml)
mediscan data stats | mediscan data md5
```

Конфіги ранів — `configs/{base,data/*,model/*,train/*,experiment/*}.yaml`; будь-яке поле перевизначається як
`mediscan train experiment=X train.epochs=20 runtime.seed=7`. Кожен ран зберігає повний `config.yaml`, `env.json`,
`split_manifest.json`, `history.csv`, `best.pth`, `thresholds.json`, `metrics.json`, `logs/train.log`.

## 4. Як відтворити чемпіона

```powershell
mediscan config experiment=convnext_small_baseline   # рецепт run_039: convnext_small, 14 епох, bs 16 (x4 accum), lr 1e-4, ASL, U-Ignore
mediscan doctor                                      # переоцінка чемпіона на val: має бути 0.7942 ± 0.0005
mediscan report --run run_039                        # звіт лише на val
```

Повне перенавчання: `mediscan train experiment=convnext_small_baseline` (≈3 год, early stop на 13-й епосі, best — 9-та).
Через недетермінованість cuDNN і порядок батчів новий ран може відрізнятись на кілька тисячних.
Попередній чемпіон run_037 (`convnextv2_tiny`, val 0.7804): `experiment=convnextv2_tiny_run037`, звіт `mediscan report --run run_037`.

## 5. API

`POST /api/analyze` (multipart `file`) -> `{status, global_report, predictions[{id, name_en, name_uk, probability, threshold, is_detected}]}`;
`POST /api/heatmap` (`file`, `disease_id` 0..13) -> `image/jpeg`; `GET /api/health`. CORS — лише localhost.
`No Finding` вважається виявленим лише без жодної патології над порогом (Support Devices не заважає).
Ймовірності поки не відкалібровані (ECE 0.16–0.37, CLAUDE.md P1-0b) — порівнюйте з порогом, а не читайте як відсотки.

## 6. Розробка

```powershell
pytest                       # з BE/; синтетичні дані, MIMIC не потрібен (кілька тестів пропускаються без локальних ваг)
ruff check . ; ruff format --check .
pre-commit run --all-files   # з кореня git-репозиторію
```

Структура коду: `src/mediscan/{constants,paths,config,cli,doctor}.py`, `data/`, `models/`, `training/`, `evaluation/`,
`explain/`, `reporting/`, `api/`, `utils/`. Старий код — `legacy/` (див. `legacy/README.md`). План рефакторингу —
`../docs/REFACTOR_PLAN.md`; правила роботи з репозиторієм — `../CLAUDE.md` (локальний файл).
