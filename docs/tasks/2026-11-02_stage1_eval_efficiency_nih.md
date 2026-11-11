# Етап 1 (2026-11-02): швидкодія, NIH ChestX-ray14, метрики звітів як у літературі

Контекст: відгук наукового керівника.
- Додати порівняння з NIH ChestX-ray14.
- Порівняти з іншими, сучаснішими дослідженнями.
- Описати швидкодію: параметри, розмір моделі, швидкість інференсу.
- LSTM-декодер звітів лишається **baseline**. На етапі 2 його порівнюємо з трансформером, малою LLM і VLM. Етап 1 готує для цього метрики й протокол.

Правила `CLAUDE.md` діють. Додатково:
- **жодних хмарних API для знімків MIMIC або CheXpert** (DUA);
- test — лише з `--final`;
- не комітити: користувач комітить сам.

GPU можна використовувати лише для коротких замірів, коли вона вільна. Перед цим перевір `nvidia-smi`.

## 1. `mediscan benchmark` — швидкодія
Для чемпіона (run_059), ансамблю ens_004 і NLP-моделі з `models/nlp` виміряй:
- **кількість параметрів** (усього / що навчались) і **розмір файлу ваг** (МБ);
- **GFLOPs** на один знімок (fvcore або thop, що доступне; якщо нічого — порахуй через `torch.utils.flop_counter`);
- **затримку** на 1 знімок, batch=1: медіана і p95 по ≥ 100 прогонах після warm-up:
  - на GPU: fp32 і fp16/AMP;
  - на CPU: fp32;
- **пропускну здатність** (знімків/с) на GPU при batch 16/32;
- **пікову VRAM** (`torch.cuda.max_memory_allocated`);
- **NLP окремо:** час генерації одного звіту (greedy, `max_len` з конфігу), токенів/с;
- **повний час відповіді API** `/api/analyze` для одного знімка: класифікація + NLP + фільтри, без Grad-CAM і окремо з Grad-CAM. Через TestClient FastAPI або requests до запущеного serve;
- опційно: експорт класифікатора в ONNX і його затримка на CPU (onnxruntime), якщо пакет є або ставиться без проблем.

Результат — `docs/reports/benchmark_<дата>.json` і таблиця в консолі та в `docs/experiments.md` (новий розділ). Обов'язково вкажи залізо: GPU, CPU, RAM, версії torch і CUDA.

## 2. Метрики звітів як у сучасних статтях
Зараз клінічна узгодженість рахується нашим rule-based розмітником, тож з літературою її не порівняти. Додай у `eval-nlp`:
- **CheXbert F1**, як у LLaVA-Rad / MAIRA: micro і macro F1 по 14 класах і по 5 основних (Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion). Невизначене рахуй як негатив і окремо як позитив. Використай пакет `f1chexbert` або еквівалент;
- **RadGraph F1** (пакет `radgraph`);
- **BERTScore**, якщо доступний;
- наш rule-based розмітник лишається як додаткова метрика.

Ваги CheXbert і RadGraph, ймовірно, качаються з Hugging Face. Якщо котрийсь вимагає PhysioNet-логіну або не ставиться на Windows — повідом і дай інструкцію, не обходь обмеження.

Також додай **режим цілі `--section findings|impression|both`**: у літературі зазвичай генерують і оцінюють FINDINGS. Перерахуй baseline (LSTM + увага, `models/nlp`) у режимі, найближчому до LLaVA-Rad, і запиши в журнал.

## 3. Перетин з офіційним розбиттям MIMIC-CXR
Готові VLM (LLaVA-Rad, MAIRA, CheXagent, MedGemma) навчались на офіційному **train** MIMIC-CXR. Щоб чесно порівнювати їх на етапі 2, треба знати, які наші val/test знімки входять в офіційний **test**.
- Файл `mimic-cxr-2.0.0-split.csv.gz` користувач покладе в `BE/data/raw/mimic-cxr-jpg/`. Якщо його ще немає — зупинись на цьому пункті й нагадай.
- Порахуй, скільки знімків і досліджень нашого `strict_val` і `strict_test` потрапляють в офіційні train / validate / test.
- Створи підмножину **`strict_test ∩ official_test`** (і так само для val) як «чистий» набір для оцінки сторонніх VLM. Збережи її в `data/processed/splits/strict_v2/` окремими CSV з manifest.

## 4. NIH ChestX-ray14 — зовнішній тест
Користувач скачає Kaggle-датасет `nih-chest-xrays/data` у `BE/data/raw/nih-cxr14/`: `Data_Entry_2017.csv`, `test_list.txt`, теки `images_*/images/`.
- Адаптер за зразком `data/chexpert.py`: `mediscan data prep-nih` → LongestMaxSize 256, JPEG q95 у `data/interim/nih_256/`, лише фронтальні (у NIH усі PA/AP). Беремо **офіційний `test_list.txt`** (~25.6k знімків). Фільтр малих знімків, як у CheXpert.
- **Мапінг класів** NIH → наші 14:
  - Atelectasis, Cardiomegaly, Consolidation, Edema, Pneumonia, Pneumothorax — напряму;
  - Effusion → Pleural Effusion;
  - Mass + Nodule → Lung Lesion;
  - Pleural_Thickening → Pleural Other;
  - "No Finding" → No Finding.

  Класи, яких у NIH немає (Enlarged Cardiomediastinum, Fracture, Lung Opacity, Support Devices), маскуються (−1). Emphysema, Fibrosis, Hernia, Infiltration ігноруються.

  **Infiltration не мапити на Lung Opacity без обговорення** — це спірне рішення. Можна вивести окремо як додатковий рядок.
- `mediscan eval-domains --run X` отримує домен `nih_test`. Метрики: macro по спільних класах, per-class, bootstrap CI по `Patient ID`.
- У журналі чесно напиши: мітки NIH теж автоматичні (NLP зі звітів), тобто це зовнішня, але шумна перевірка.

Повний препроцесинг — CPU, близько 20–40 хв. Сама оцінка — кілька хвилин на GPU, і лише коли GPU вільна.

## 5. Порівняння з літературою — чернетка
Створи `docs/literature_comparison.md` з двома таблицями. У кожному рядку: рік, дані (обсяг, звідки мітки), класи, протокол, метрика, число, посилання. Цифри бери лише з джерел, які реально відкрив; що не перевірив — познач «перевірити».
- **Класифікація:**
  - TorchXRayVision zero-shot — наш baseline;
  - CheXNet (2017);
  - лідерборд CheXpert (5 класів, мітки радіологів);
  - CheXclusion (MIMIC 372k, 0.834);
  - CXR-Foundation / ELIXR і MedImageInsight на MIMIC (arXiv 2512.06014);
  - наша модель.
- **Генерація звітів:**
  - R2Gen;
  - CheXagent;
  - MAIRA-1/2;
  - LLaVA-Rad (arXiv 2403.08002: RadGraph F1 29.4, BLEU-4 15.4, ROUGE-L 30.6, CheXbert micro-F1-14 57.3);
  - Med-PaLM M;
  - наш baseline з метриками з пункту 2.

## Готово, коли
- `pytest` (CPU) і `ruff` зелені;
- нові команди описані в README;
- наприкінці дай мені **точний список команд**, які треба запустити на вільній GPU: benchmark, `eval-domains` з NIH, `eval-nlp` з новими метриками — з оцінкою часу кожної.
