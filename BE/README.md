# MediScan AI — бекенд (пакет `mediscan`)

Бакалаврська дипломна робота: мультимодальна система для рентгенограм грудної клітки (CXR) на MIMIC-CXR-JPG v2.1.0.

1. **CV** — мультилейбл-класифікація 14 міток CheXpert (13 патологій + `No Finding`), пороги для кожного класу, Grad-CAM.
2. **NLP** — генерація радіологічного звіту (LSTM-декодер, кондиціонований на ознаках і ймовірностях CV).
3. **API** — FastAPI (`mediscan serve`) для демо-фронтенду `../FE`.

Поточний чемпіон (з 28.10.2026): `convnext_small` run_055 — претрейн на CheXpert-v1.0-small 8 епох (run_054) і
донавчання на MIMIC, **val macro AUROC 0.8123**, core-12 0.8016 на 14 класах (власний hold-out, відновлені мітки,
-1 маскується). Це AUROC, а не accuracy. Попередній — run_049 (0.8107); ансамбль 049+050+052+047 — 0.8140.
Деталі — `docs/experiments.md`, розділи 2e–2f. **Фінальну модель для застосунку обирають не лише за MIMIC val** —
див. розділ 5a.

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
mediscan thresholds --champion --method all      # youden + f1 + spec90 -> champion.json thresholds_sets (+ таблиця)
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
mediscan data chexpert-labelers                  # CheXpert labeler vs CheXbert: 1 / -1 / NaN по класах
mediscan data prep-chexpert [--labels chexbert]  # CheXpert -> 256 px + спліти chexpert_v1 (CPU)
mediscan rescore --all                           # macro_14 + macro_14_consistent з predictions_val.npz -> runs/_rescore/
mediscan probe-vram experiment=densenet121_ema --batch-sizes 8,16   # пікова VRAM кроку (лише коли GPU вільна)
mediscan eval-domains --run run_055              # MIMIC val + CheXpert val + CheXpert valid (радіологи) -> domains.json
mediscan robustness --run ens_004                # MIMIC val з фото-спотвореннями: падіння macro AUROC -> robustness.json
mediscan train-view-detector [--device cpu]      # детектор «фронтальний CXR / ні» для захисту входу API (~10 хв на CPU)
mediscan train experiment=cs_photoaug_ft055      # донавчання з train-аугментаціями «фото з телефона» (data.aug_profile)
# етап 1 (02.11): швидкодія, NIH, метрики звітів як у статтях, офіційний спліт MIMIC
mediscan benchmark                               # чемпіон + ens_004: параметри, МБ, GFLOPs, затримка GPU fp32/fp16 і CPU,
                                                 # throughput b16/32, VRAM, NLP, повний /api/analyze (+heatmap), ONNX
                                                 # -> ../docs/reports/benchmark_<дата>.json (GPU має бути вільна; --device cpu)
mediscan data official-split                     # strict × офіційний спліт MIMIC-CXR -> strict_{val,test}_official_test.csv
mediscan data prep-nih                           # NIH ChestX-ray14 test_list -> 256 px (з теки або прямо з .zip) (CPU)
mediscan eval-domains --run run_059 --domains nih_test --out-name domains_nih.json   # зовнішній тест NIH
mediscan eval-nlp --run models/nlp --section findings [--subset official_test] [--lit-metrics all|none|chexbert,...]
                                                 # + CheXbert F1 (micro/macro 14 і 5, невизн. = поз./нег.), RadGraph F1, BERTScore
mediscan train-nlp --decoder attn --cache-features --section findings   # ціль генерації лише FINDINGS (етап 2)
# етап 2 (02.11): декодери звітів, усі на FINDINGS
mediscan train-nlp --decoder transformer --cache-features --section findings [--n-layers 4 --d-model 512]   # B1
mediscan train-nlp --decoder llm --base-model HuggingFaceTB/SmolLM2-360M-Instruct --section findings     --batch-size 8 --grad-accum 4 --lr 2e-4 [--lora-r 16] [--max-steps 40 = замір швидкості]      # B2
mediscan train-nlp --decoder vlm-ft --base-model HuggingFaceTB/SmolVLM-256M-Instruct --section findings     --batch-size 8 --grad-accum 2 --num-workers 4 [--image-longest 512] [--val-limit 500]          # B3
mediscan nlp-zeroshot --base-model google/medgemma-4b-it --name medgemma4b [--quant 4bit]         # B4: тека рану
mediscan eval-nlp --run nlp_<...>_zs_medgemma4b --section findings --subset official_test --batch-size 4
mediscan benchmark --nlp-runs nlp_A,nlp_B --device cuda   # параметри, МБ, мс на звіт (batch 1), VRAM -> benchmark_nlp_<дата>.json
mediscan compare-nlp nlp_A nlp_B [--samples nlp_samples.csv.gz]   # парний bootstrap Δ (A − B) по пацієнтах -> runs/_compare_nlp/
mediscan train-nlp --decoder llm ... --init-from nlp_<...>      # продовжити LoRA-ран (новий цикл LR)
mediscan promote-nlp nlp_<...>                                   # наявний ран -> models/nlp/ (API), без перетренування
# етап A (11.11): пакет моделі для окремого застосунку (розділ 5b)
mediscan export-app [--out export/app_bundle]                    # ONNX + TorchScript + JSON, CPU, ~3 хв
mediscan export-golden [--out export/golden] [--device cpu]      # еталонні відповіді API (лише локально, MIMIC DUA)
python scripts/bundle_smoke.py --bundle export/app_bundle [--golden export/golden]   # без mediscan: паритет з API
```

**Швидкодія (02.11, `mediscan benchmark`).** Чемпіон run_059 (ConvNeXt-S, 256 px):
- 49.5 млн параметрів, ваги 189 МБ;
- **11.3 GMACs = 22.7 GFLOPs** на знімок. `torch.utils.flop_counter` рахує FLOPs = 2 × MAC, а «FLOPs» у статтях
  ConvNeXt і в timm — це MACs: 8.7 «GFLOPs» на 224 px відповідають нашим 11.3 GMACs на 256 px;
- batch 1: GPU fp32 8 мс, CPU 48 мс (ONNX Runtime на CPU — 50 мс, швидше не стає);
- повний `/api/analyze` (класифікація + звіт + фільтри) займає ~0.15 с на GPU і ~0.3 с на CPU, з Grad-CAM — 0.22 / 0.5 с.

Таблиці й застереження — `docs/experiments.md` 2i. JSON — `../docs/reports/benchmark_<дата>.json` (там є поле
`corrections`). Запускати лише на вільній GPU, команда сама перевіряє `nvidia-smi`.

**Декодери звітів (етап 2, 02.11).** Поле `decoder` у `nlp_config.json`; усі вантажаться через
`models/report_models.build_report_model`, тож `eval-nlp`, `benchmark --nlp-runs` і API (`models/nlp`) працюють з
будь-яким варіантом.
- **B0 `attn` / `lstm`** — baseline.
- **B1 `transformer`** — декодер з нуля: 4 шари, d 512, крос-увага на 64 просторові токени, перший токен з
  [pooled ‖ sigmoid(14)]. Той самий словник і кеш ознак, warmup 5% і косинус.
- **B2 `llm`** — мала LLM (SmolLM2-360M або Qwen2.5-0.5B). На вхід іде префікс у стилі LLaVA: MLP-проєктор
  64 токенів ConvNeXt + токен sigmoid(14) + промпт. Навчаються проєктор і LoRA (q/k/v/o); тренування з того самого
  кешу ознак у bf16 з gradient checkpointing. У теці рану — `lora/` і `prefix.pth`.
- **B3 `vlm-ft`** — SmolVLM з власним візуальним енкодером. Один тайл 512 px (64 візуальні токени), LoRA лише на
  мовну частину, на вхід — сирі знімки. Наш CV-енкодер тут не використовується.
- **B4 `vlm-zs`** — готова VLM без донавчання, 4-біт через bitsandbytes (перевірено на Windows / sm_120).
  **Оцінювати лише з `--subset official_test`**, бо ці моделі вчились на офіційному train MIMIC.

Результати (03.11, val FINDINGS; звіт `../docs/reports/2026-11-03_nlp_decoders.md`, `docs/experiments.md` 2m):
B1 найкращий клінічно (CheXbert micro-14 0.455, 144 мс на звіт), B0 найшвидший (0.443, 39 мс), B2 0.38–0.43 при 1.2–1.6 с,
B3 0.13. Доробки 03.11: B1 − B0 за macro-F1-14 +0.028 [+0.016, +0.040] (парний bootstrap); B1-both (F+I) проти моделі API
micro-14 +0.017 [+0.009, +0.025]; Qwen +3 епохи 0.438; MedGemma-4B zero-shot на 31 парі official_test 0.367 (5 с на звіт).
03.11 (15:58) у `models/nlp` промоутнуто B1-both (`nlp_20261103_113544_convnext_small_transformer`, F+I); test — розділ 2d
звіту.
`eval-nlp` пише поруч `nlp_samples*.csv.gz` (гіпотези, коди CheXbert, поприкладні RadGraph / BERTScore) — не комітити.

Пакети: `pip install peft accelerate bitsandbytes`. Базові моделі качаються з HF (Apache-2.0 / MIT; MedGemma — gated,
умови Health AI Developer Foundations). `eval-nlp` тепер пише ще й час генерації (`generation.ms_per_report_batched`).

**Метрики звітів як у літературі (02.11).** `eval-nlp` за замовчуванням (`--lit-metrics all`) рахує CheXbert F1
(розмітка CheXbert і гіпотези, і референсу; micro/macro по 14 і 5 класах; невизначене — як позитив, так роблять
f1chexbert і LLaVA-Rad, і окремо як негатив), RadGraph F1 (`radgraph`, рівні simple / partial / complete) і BERTScore
(`distilroberta-base`, без idf і rescale). Ваги: CheXbert і RadGraph — публічний репозиторій Hugging Face
`StanfordAIMI/RRG_scorers`, без логіну; BERTScore — `distilroberta-base`. Усе рахується локально, тексти MIMIC нікуди не
надсилаються. Пакети: `pip install f1chexbert radgraph bert-score "transformers>=4.39,<5"` (radgraph не працює з
transformers 5). Розмітки CheXbert референсів кешуються в `data/interim/report_labels/`. `--section findings` бере
референсом FINDINGS (пари без FINDINGS відкидаються); моделі до 02.11 навчались на повному звіті, тож це «найближчий до
LLaVA-Rad режим», а не їхній протокол. `--subset official_test` лишає тільки знімки, що є в офіційному test MIMIC-CXR.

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

## 4a. Як підключити CheXpert

CheXpert-v1.0-small (Stanford AIMI, ~11 ГБ) завантажується вручну зі сторінки Stanford AIMI після прийняття Research
Use Agreement: лише некомерційне дослідження, знімки й похідні зображення (зокрема Grad-CAM) не поширювати й не
публікувати, у звіти назовні не класти. `data/` уже в `.gitignore`. Код нічого не качає.

1. Розпакуй архів у `BE/data/raw/chexpert/` — або без внутрішньої теки (`data/raw/chexpert/{train.csv, valid.csv,
   train/, valid/}`, як зараз), або з нею (`data/raw/chexpert/CheXpert-v1.0-small/...`); обидва варіанти підтримуються.
   Опційно поклади туди ж `train_cheXbert.csv` (офіційні мітки CheXbert). Інше місце — `paths.chexpert_root=...`
   або `MEDISCAN_CHEXPERT_ROOT`.
2. Порівняти лейблери (нічого не пише): `mediscan data chexpert-labelers`.
3. Препроцесинг (лише CPU, ~12–20 хв на 191k знімків при `--workers 8`; наявні файли пропускаються, можна перервати
   й продовжити): `mediscan data prep-chexpert [--labels chexpert|chexbert] [--workers 8]`. Що робить:
   - лише фронтальні знімки (191 027 з 64 534 пацієнтів; бокові 32 387 виключено);
   - LongestMaxSize 256 + JPEG q95, як знімки MIMIC -> `data/interim/chexpert_256/` (`paths.chexpert_images_root`);
   - `data/processed/splits/chexpert_v1/`: `chexpert_train.csv` / `chexpert_val.csv` (за пацієнтами ~95/5, seed 42,
     val лише для early stopping претрейну), `chexpert_valid_radiologist.csv` (офіційний valid, 202 фронтальні,
     мітки радіологів — лише для зовнішньої оцінки), `manifest.json`. Колонки як у `strict_*.csv`;
     `subject_id` = `chx_00001` (не перетинається з MIMIC); мітки сирі (NaN збережено для `parent_blank_policy`).
4. Джерела в конфігу: `data.sources` (train: `[mimic]`, `[chexpert]` або `[mimic, chexpert]`), `data.val_source`
   (val/test, **завжди `mimic`**, крім претрейну), `data.source_weights` + `data.samples_per_epoch` (семплінг джерел).
   Політики `uncertain_policy` і `parent_blank_policy` діють на обидва джерела.
5. Рани:
   - претрейн: `mediscan train experiment=chexpert_pretrain_convnext_small --no-promote` (val = chexpert_val);
   - донавчання: `mediscan train experiment=mimic_finetune_from_chexpert model.init_from=runs/run_NNN_..._chexpert_pre/best.pth`;
   - змішаний: `mediscan train experiment=mixed_mimic_chexpert --no-promote` (MIMIC + CheXpert 50/50, val MIMIC).

**num_workers.** Замір DataLoader (CPU, train-трансформи, bs 16; паралельно йшло GPU-тренування):
MIMIC 31 / 58 / 97 / 139 img/s при 0 / 2 / 4 / 6 воркерах, CheXpert-256 — 366 / 690 / 1195 / 1618 img/s.
Тренування convnext_small @256 споживає ~46–51 img/s (run_046), тож при `num_workers=2` MIMIC (частина знімків —
великі оригінали) майже впирається в завантаження. Рекомендація: `runtime.num_workers=4` (старт воркерів ~17 с
раз на ран, `persistent_workers`), 6 — якщо вистачає commit charge (pagefile 48 ГБ); CheXpert-256 не є вузьким місцем.

## 4b. NIH ChestX-ray14 (зовнішній тест) і офіційний спліт MIMIC-CXR

**NIH.** Kaggle `nih-chest-xrays/data` — у `data/raw/nih-cxr14/`: розпакований (`Data_Entry_2017.csv`, `test_list.txt`,
`images_*/images/*.png`) або просто архів `*.zip`, бо `prep-nih` читає знімки прямо з нього. `mediscan data prep-nih`
бере офіційний `test_list.txt` (~25.6k знімків, ~2.8k пацієнтів), робить 256 px JPEG q95 у `data/interim/nih_256/`,
відкидає малі знімки й пише `data/processed/splits/nih_cxr14/nih_test.csv`. Мапінг класів — `data/nih.py`
(Effusion → Pleural Effusion, Mass | Nodule → Lung Lesion, Pleural_Thickening → Pleural Other). Enlarged
Cardiomediastinum, Fracture, Lung Opacity і Support Devices маскуються. Infiltration на Lung Opacity **не** мапиться: це
окремий додатковий рядок. Мітки NIH теж автоматичні (NLP зі звітів), тож перевірка зовнішня, але шумна.
`eval-domains --domains nih_test --out-name domains_nih.json` — окремим файлом, щоб не змінити «спільні класи» в
`domains.json`.

**Офіційний спліт MIMIC-CXR** (`mimic-cxr-2.0.0-split.csv.gz` у `data/raw/mimic-cxr-jpg/`). `mediscan data official-split`
показує, що 97–98% strict_val і strict_test лежать в **офіційному train**, тобто готові VLM (LLaVA-Rad, MAIRA, CheXagent)
їх бачили. Чисті набори для порівняння з ними — `strict_val_official_test.csv` (60 знімків, 16 пацієнтів) і
`strict_test_official_test.csv` (110 знімків, 29 пацієнтів; лише для фінальних звітів). Таблиця перетинів —
`official_overlap.json`; порівняння з літературою — `../docs/literature_comparison.md`.

## 5a. Вибір фінальної моделі для застосунку

Застосунок отримуватиме знімки з будь-якої лікарні — експорт JPG/PNG або навіть фото екрана чи плівки. MIMIC val
вимірює лише якість «у своєму домені» (та сама лікарня, той самий лейблер, ті самі 256-px JPEG), тому фінальна
модель обирається за кількома осями одночасно:

1. **MIMIC val** (macro-14 з CI, `compare` парно) — основна, але не єдина метрика;
2. **інші домени** (`mediscan eval-domains`): CheXpert val (лейблер) і CheXpert valid з мітками радіологів (202 знімки,
   лише класи з ≥ 10 позитивів і негативів), macro по спільних класах. Для моделей з CheXpert-претрейном це **не повністю
   зовнішній домен** (та сама лікарня, пацієнти не перетинаються) — `domains.json` це позначає;
3. **стійкість** (`mediscan robustness`): середнє падіння macro AUROC на MIMIC val із синтетичними спотвореннями
   (перспектива, розмиття, JPEG, гамма/контраст, шум, поворот, обрізання, низька роздільність, муар).

Правило: з кандидатів, що не значуще гірші за найкращого на MIMIC val (CI парного Δ містить 0 або вище), беремо того,
хто кращий на доменах CheXpert і має менше падіння в robustness; ансамбль — лише якщо виграш перевищує його вартість
(у N разів повільніший інференс). `mediscan compare A B` показує всі три осі, `mediscan report leaderboard` — колонки
`chexpert_val_macro`, `chexpert_rad_macro`, `domains_common_mean`, `chexpert_seen`, `robust_mean_drop`.
Обмеження: синтетичні спотворення ≠ справжні фото (`docs/experiments.md`, 2f). Повністю зовнішній набір — NIH
ChestX-ray14 (розділ 4b), але лише 10 спільних класів із шумними мітками.

## 5. API

`POST /api/analyze` (multipart `file`) -> `{status, global_report, predictions[{id, name_en, name_uk, probability, threshold, is_detected}]}`;
`POST /api/heatmap` (`file`, `disease_id` 0..13) -> `image/jpeg`; `GET /api/health`. CORS — лише localhost.
`No Finding` вважається виявленим лише без жодної патології над порогом (Support Devices не заважає).
Ймовірності відкалібровані на val, якщо відкалібрований чемпіон (`/api/health` -> `calibrated`, `calibration_method`);
для ансамблю `/api/health` показує `kind: ensemble` і `members`.

**Пороги і рівні (29.10).** `is_detected` рахується за набором порогів `api.threshold_method` у
`configs/api.yaml` (`f1` — дефолт, `spec90` — найменше хибних тривог, `youden` — як раніше); набори — у
`champion.json -> thresholds_sets` (`mediscan thresholds --champion --method all`). Кожен клас має ще
`level`: `likely` (вище порогів і f1, і spec90), `possible` (вище лише нижчого з двох), `unlikely`; `null`, якщо наборів
немає. `api.strip_comparisons: true` прибирає зі звіту речення-порівняння з попереднім знімком і речення з «___».
Цифри — `docs/experiments.md`, розділ 2g.
`api.report_consistency: true` прибирає речення звіту, що стверджують клас з `level = unlikely` (rule-based
розмітник з `text_metrics`, заперечення не чіпаються). Усі вирізані речення — у `removed_sentences`
(`[{sentence, reason: comparison|inconsistent, classes}]`). Оцінка: `mediscan eval-nlp --run nlp_... --consistency`
(розділ 2h).

**Захист входу (28.10, `api/input_guard.py`).** Передбачення не блокуються, але відповідь `/api/analyze` має ще три
необов'язкові поля (старий FE їх ігнорує): `input_warnings` — `[{code, severity, message}]` (низька роздільність,
темний/пересвічений, низький контраст, розмиття, кольорове зображення, не фронтальна проєкція / незвичне зображення);
`ood_score` (0..1 або `null`) — max(ймовірність «не фронтальний CXR» від детектора проєкцій, нормована відстань фіч
від розподілу фронтальних знімків); `unreliable` — `true`, якщо `ood_score ≥ 0.5` або є `severe`-попередження.
Детектор — логістична голова на заморожених фічах чемпіона, тренована на CheXpert frontal vs lateral
(`mediscan train-view-detector`, `runs/view_detector_*/view_detector.json`). API знаходить його за md5 ваг енкодера;
після зміни чемпіона детектор треба перенавчити (інакше `ood_score: null`, евристики якості працюють і далі).

## 5b. Пакет моделі для застосунку і еталонні відповіді (11.11)

Застосунок живе в окремому репозиторії (React + NestJS + малий Python-сервіс інференсу). Сервіс інференсу не імпортує
`mediscan`, а бере **пакет моделі** — те, що зараз обслуговує `mediscan serve` (чемпіон з `champion.json`, `models/nlp/`,
`configs/api.yaml`):

```powershell
mediscan export-app                                   # -> BE/export/app_bundle/ (CPU, ~3 хв; стара тека перезаписується)
mediscan export-golden                                # -> BE/export/golden/ (CPU, ~3 хв)
python scripts/bundle_smoke.py --bundle export/app_bundle --golden export/golden   # лише numpy/opencv/onnxruntime/torch
```

- `classifier.onnx` — `image [B,3,256,256]` -> `logits`, `features [B,768,8,8]`, `pooled [B,768]` (один прохід дає все:
  класи, вхід декодера звіту, фічі детектора проєкцій). `classifier_cam.pt` — те саме в TorchScript + метод `head(features)`
  для Grad-CAM через autograd. `nlp/decoder.pt` — крок декодера (TorchScript), цикл greedy — у `bundle_runtime.py`.
- `preprocess.json`, `calibration.json`, `thresholds.json`, `labels.json`, `input_guard.json`, `triage.json` — правила API
  у даних; `report_rules/report_rules.py` автогенерується з коду mediscan (`export/rules_gen.py`).
- `bundle_runtime.py` — еталонна реалізація інференсу без mediscan; `model_card.json` — походження, метрики, md5 файлів,
  розбіжності експорту з PyTorch.
- **Режим сортування** (`triage.json`): `score = 1 − P(No Finding)`, «можна відкласти», якщо `score` нижче порогу
  чутливості 0.95 або 0.98 (підібрано на val). Цифри й застереження — `docs/experiments.md`, розділ 2n.
- `export/` у `.gitignore`: ваги похідні від MIMIC-CXR / CheXpert, а `golden/` містить знімки пацієнтів — **лише
  локально**, не комітити й не поширювати. Звіт: `../docs/reports/2026-11-11_app_bundle.md`.

## 6. Розробка

```powershell
pytest                       # з BE/; синтетичні дані, MIMIC не потрібен (кілька тестів пропускаються без локальних ваг)
ruff check . ; ruff format --check .
pre-commit run --all-files   # з кореня git-репозиторію
```

Структура коду: `src/mediscan/{constants,paths,config,cli,doctor}.py`, `data/`, `models/`, `training/`, `evaluation/`,
`explain/`, `reporting/`, `api/`, `utils/`. Старий код — `legacy/` (див. `legacy/README.md`). План рефакторингу —
`../docs/REFACTOR_PLAN.md`; правила роботи з репозиторієм — `../CLAUDE.md` (локальний файл).
