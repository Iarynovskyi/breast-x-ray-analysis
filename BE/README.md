# MediScan AI — бекенд (пакет `mediscan`)

Бакалаврська дипломна робота: мультимодальна система для рентгенограм грудної клітки (CXR) на MIMIC-CXR-JPG v2.1.0.

1. **CV** — мультилейбл-класифікація 14 міток CheXpert (13 патологій + `No Finding`), пороги для кожного класу, Grad-CAM.
2. **NLP** — генерація радіологічного звіту (LSTM-декодер, кондиціонований на ознаках і ймовірностях CV).
3. **API** — FastAPI (`mediscan serve`) для демо-фронтенду `../FE`.

Поточний чемпіон (з 26.10.2026): `convnext_small` (run_041: EMA, бекбон LR ×0.3), **val macro AUROC 0.8003**, core-12 0.7886
на 14 класах (власний hold-out, відновлені мітки, -1 маскується). Це AUROC, а не accuracy. Попередній — run_039 (0.7942);
парний Δ +0.0061 [+0.0039, +0.0083]. Деталі — `docs/experiments.md`.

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
mediscan data stats --cooccur [--split train]    # матриця співпояв міток =1; No Finding разом з іншими класами
mediscan compare run_041 run_039                 # парний bootstrap Δ AUROC (A − B) по пацієнтах, 2000 ресемплів; --json
mediscan report --run run_041 --vs run_039       # звіт з парним Δ до вказаного рану (дефолт: чемпіон / попередній чемпіон)
mediscan calibrate --run RUN --method platt      # post-hoc калібрування (platt | per_class | global), CPU, з бекапом
mediscan ensemble run_041 run_045 --tag bb03     # ансамбль без перетренування (CPU) -> runs/ens_NNN_<tag>/
mediscan promote ens_001_bb03                    # ансамбль-чемпіон: API усереднює логіти членів
mediscan train-nlp --cache-features              # NLP-декодер на замороженому енкодері чемпіона; --limit 200 --epochs 1 = smoke
mediscan eval-nlp --run nlp_<...>                # BLEU-1..4, ROUGE-L, METEOR, клінічна узгодженість на val -> nlp_metrics.json
mediscan eval-nlp --run models/nlp --decoding beam --beam-size 3 [--max-len 160] [--out f.json]
mediscan train-nlp --decoder attn --cache-features   # LSTM з увагою по карті 8x8 (кеш карти float16: ~4.5 ГБ)
mediscan data parents                            # «порожній батько при позитивній дитині»: NaN vs явний 0 у сирому chexpert
mediscan rescore --all                           # macro_14 + macro_14_consistent з predictions_val.npz -> runs/_rescore/
mediscan probe-vram experiment=densenet121_ema --batch-sizes 8,16   # пікова VRAM кроку (лише коли GPU вільна)
```

**Калібрування.** Після тренування (`train.temperature`, дефолт з 26.10 — `platt`) ймовірності калібруються на val:
temperature scaling (`p = σ(z/T)`) або Platt (`p = σ(a·z + b)`, a > 0, по класах). Platt виправляє зсув, якого
температура не вміє (у run_040 T для Lung Opacity упиралася в межу 20). AUROC не змінюється; пороги рахуються на
відкаліброваній шкалі; ECE «після» — крос-фіт по пацієнтах. Формат у `temperature.json` і `champion.json`:
`{"method": ..., "params": {...}}` (старий формат з полем `temperature` читається й далі).

**Мітки й оцінка (26.10b).** `data.parent_blank_policy: zero | ignore | propagate` (лише train; дефолт `zero` —
як у всіх старих ранах): «порожній батько» (Lung Opacity / Enlarged Cardiomediastinum = NaN у сирому chexpert при дитині = 1)
маскується або стає 1. Друга метрика `macro_14_consistent` маскує ті самі клітинки на val; її показують `summary.txt`,
`metrics.json`, звіт, `compare` і лідерборд. `data.uncertain_policy: ignore | ones | zeros | per_class | soft`
(`uncertain_map` — правило на клас, дефолт за CheXpert; `uncertain_soft_range` — [0.55, 0.85]) — лише train,
оцінка завжди U-Ignore. Експерименти: `cs046_base` (рецепт run_046 + Platt), `cs_parent_ignore`, `cs_parent_propagate`,
`cs_uncertain_perclass`, різнорідні члени ансамблю `densenet121_ema`, `convnextv2_tiny_ema`, `efficientnetv2_s_ema`.

**Ансамбль.** `mediscan ensemble` усереднює сирі логіти `predictions_val.npz` членів (той самий `strict_val.csv`
і ті самі `dicom_id`), калібрує (Platt), рахує пороги, CI і парний Δ до найкращого члена. `mediscan report --run ens_NNN`
працює (F1–F4 пропущено, Grad-CAM — по першому члену). Після `promote` API вантажить усіх членів.

Конфіги ранів — `configs/{base,data/*,model/*,train/*,experiment/*}.yaml`; будь-яке поле перевизначається як
`mediscan train experiment=X train.epochs=20 runtime.seed=7`. Кожен ран зберігає повний `config.yaml`, `env.json`,
`split_manifest.json`, `history.csv`, `best.pth`, `thresholds.json`, `metrics.json`, `logs/train.log`.

## 4. Як відтворити чемпіона

```powershell
mediscan config experiment=convnext_small_ema model.backbone_lr_mult=0.3   # рецепт run_041: EMA 0.999, 10 епох, drop_path 0.3
mediscan doctor --device cpu                         # переоцінка чемпіона на val: має бути val_auroc з champion.json ± 0.0005
mediscan report --run run_041 --vs run_039           # звіт лише на val
```

Повне перенавчання: `mediscan train experiment=convnext_small_ema model.backbone_lr_mult=0.3` (≈1 год, best — 9-та епоха).
Базовий ран run_039 (0.7942): `experiment=convnext_small_baseline` (≈3 год).
Через недетермінованість cuDNN і порядок батчів новий ран може відрізнятись на кілька тисячних.
Попередній чемпіон run_037 (`convnextv2_tiny`, val 0.7804): `experiment=convnextv2_tiny_run037`, звіт `mediscan report --run run_037`.

## 4a. Як підключити CheXpert (претрейн)

CheXpert-v1.0-small (Stanford AIMI, ~11 ГБ, окрема ліцензія — так само не комітити й не публікувати) завантажується вручну
зі сторінки Stanford AIMI після реєстрації. Код нічого не качає.

1. Розпакуй архів у `BE/data/raw/chexpert/`, щоб вийшло:
   `BE/data/raw/chexpert/CheXpert-v1.0-small/{train.csv, valid.csv, train/patient00001/study1/view1_frontal.jpg, valid/...}`.
   Інше місце — `paths.chexpert_root=D:/datasets/chexpert` або змінна `MEDISCAN_CHEXPERT_ROOT` (тека, що містить
   `CheXpert-v1.0-small/`; або сама тека з `train.csv`).
2. Перевір: `mediscan config experiment=chexpert_pretrain_convnext_small` (нічого не запускає).
3. Претрейн: `mediscan train experiment=chexpert_pretrain_convnext_small` — лише фронтальні знімки, val — 5% пацієнтів
   train.csv, test = valid.csv (лише `--final`); ран не промоутиться (val CheXpert не порівнюється з MIMIC).
4. Донавчання на MIMIC: `mediscan train experiment=mimic_finetune_from_chexpert
   model.init_from=runs/run_NNN_convnext_small_chexpert_pre/best.pth` (strict-завантаження тієї самої архітектури й голови).

## 5. API

`POST /api/analyze` (multipart `file`) -> `{status, global_report, predictions[{id, name_en, name_uk, probability, threshold, is_detected}]}`;
`POST /api/heatmap` (`file`, `disease_id` 0..13) -> `image/jpeg`; `GET /api/health`. CORS — лише localhost.
`No Finding` вважається виявленим лише без жодної патології над порогом (Support Devices не заважає).
Ймовірності відкалібровані на val, якщо відкалібрований чемпіон (`/api/health` -> `calibrated`, `calibration_method`);
для ансамблю `/api/health` показує `kind: ensemble` і `members`.

## 6. Розробка

```powershell
pytest                       # з BE/; синтетичні дані, MIMIC не потрібен (кілька тестів пропускаються без локальних ваг)
ruff check . ; ruff format --check .
pre-commit run --all-files   # з кореня git-репозиторію
```

Структура коду: `src/mediscan/{constants,paths,config,cli,doctor}.py`, `data/`, `models/`, `training/`, `evaluation/`,
`explain/`, `reporting/`, `api/`, `utils/`. Старий код — `legacy/` (див. `legacy/README.md`). План рефакторингу —
`../docs/REFACTOR_PLAN.md`; правила роботи з репозиторієм — `../CLAUDE.md` (локальний файл).
