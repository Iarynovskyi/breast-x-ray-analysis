# План рефакторингу MediScan AI: сучасна ML-інженерія

> **Для Claude Code.** Виконувати по фазах (0 → 7), кожну фазу на окремій гілці або серією малих комітів.
> Перед стартом прочитай `CLAUDE.md` (правила, беклог P1/P2, факти про дані). Цей документ — *що і в якому порядку* перебудувати.
> Складено 24.10.2026 на основі аудиту репозиторію, усіх скриптів і графіків у `BE/data/**`.
> Мова коментарів і звітів: українська. Ідентифікатори коду: англійська.

---

## 0. Принципи (не порушувати)

1. **Нічого не губимо.** Переміщення тільки через `git mv` (зберігає історію). Старий код іде в `legacy/`, а не видаляється. Видаляти лише те, що явно позначено 🗑 у таблиці розділу 3, і після підтвердження автора.
2. **Дані й ваги не в git** (MIMIC DUA). Великі переміщення на диску (фото 50+ GB, ваги) — тільки після явного «так» від автора. Переміщення в межах диска D: миттєве (rename), але PyCharm може почати переіндексацію.
3. **Поведінка не змінюється під час рефакторингу.** Після кожної фази (критерії приймання):
   - `mediscan doctor` (колишній `_audit/audit_v2.py`) проходить;
   - чемпіон run_037 відтворює **val macro AUROC 0.7804 ± 0.0005** (з 24.10.2026, після фіксу P1-0: CLAHE в eval детермінований, тож очікується точний збіг; до фіксу еталон був 0.7807);
   - API відповідає 200 на `/api/analyze` і `/api/heatmap`, контракт JSON для FE незмінний;
   - smoke-ран (`--limit 64 --epochs 1`) проходить менш ніж за 5 хв.
4. **Тест-сет не чіпати** (правило 7 у `CLAUDE.md`). Звіти за замовчуванням тільки на val; test лише з прапорцем `--final`.
5. Довгі тренування без дозволу автора не запускати. Рефакторинг перевіряється smoke-ранами і переоцінкою чемпіона.
6. Перед фазою 1 поставити тег `git tag pre-refactor-2026-10-24`.

---

## 1. Що є зараз (інвентаризація)

### 1.1 Дерево (скорочено)
```
breast-x-ray-analysis/
├── lab2.py                      # порожній файл
├── CLAUDE.md, .claude/, claude-settings.template.json   # локальні файли Claude (→ .gitignore)
├── FE/                          # демо-фронтенд (не чіпати)
└── BE/                          # Python-проєкт + ДАНІ + ВАГИ + ЛОГИ впереміш
    ├── p10/ … p19/              # ~55k JPG, 50+ GB (у корені коду!)
    ├── .venv/                   # зламаний venv (torch cu124, немає sm_120)
    ├── .aider.tags.cache.v4/    # кеш aider
    ├── .env, .netrc             # секрети PhysioNet
    ├── *.log, wget-log*         # ~19 MB логів завантаження
    ├── api.py, cv_model.py, nlp_model.py, main.py (датасет+трансформи+метрики+легасі),
    ├── model_registry.py, promote_champion.py, run_pipeline.py, multimodal_model.py (мертвий),
    ├── check_truth.py, restore_true_labels.py, prepare_after_harvest.sh, run_harvest_downloads.sh
    ├── requirements.txt, README.md (застарілий, червень)
    ├── scripts_data_prep/ (12)  scripts_training/ (2)  scripts_evaluation/ (11)
    ├── archive_experiments/     # 13 старих .py + 2 .pth + tfevents з Mac
    ├── runs/                    # tensorboard-події з Mac (травень–червень)
    ├── weights/                 # 13 файлів: чемпіон + 8 застарілих форматів
    ├── _audit/                  # read-only аудит
    └── data/
        ├── mimic-cxr-*.csv.gz, mimic-cxr-2.1.0-test-set-labeled.csv     # сирі метадані
        ├── mini_metadata_labels_final.csv, strict_{train,val,test}.csv  # робочі
        ├── curriculum_phase_1..4.csv, strict_phase_1..4.csv             # не використовуються
        ├── targeted_*, urls_*, blind_100_*, download_failures.csv, broken_*.txt
        ├── reports_clean.csv, multimodal_dataset.csv                     # NLP
        ├── optimal_thresholds.json(.bak), test_detailed_metrics.json, kfold_history.json
        ├── interesting/, intresting/<ім'я з битим кодуванням>/, interesting_results.txt
        ├── plots/ (4 png з захардкоджених чисел)
        └── experiments/ run_001…run_038 + efficientnet_b0_run_001 + resnet50_run_005
```

### 1.2 Основні архітектурні проблеми
| # | Проблема | Наслідок |
|---|---|---|
| A1 | Код, сирі дані (50 GB), похідні CSV, ваги, логи й результати в одній папці `BE/` | Індексація PyCharm, ризик закомітити дані, плутанина «що джерело правди» |
| A2 | Немає пакета: кожен скрипт робить `sys.path.append(project_root)` і залежить від cwd | Крихкі імпорти (баг P1-5), не можна запускати з іншої папки |
| A3 | `main.py` = датасет + трансформи + мітки + метрики + легасі завантажувач + `__main__` | Незрозуміла відповідальність, циклічні залежності |
| A4 | `ALL_LABELS` скопійовано в ~15 файлів, device-логіка в кожному скрипті | Розсинхрон при змінах |
| A5 | Конфіг тільки через argparse-дефолти і хардкод (`gamma_neg=3`, `bb_lr_mult=0.15`, `accum_steps=4` всередині функцій) | Ран не відтворити з файлу; порівнювати рани важко |
| A6 | Два скрипти порогів (`find_thresholds` Youden, `tune_optimal_thresholds` F1) з різною логікою | Текст диплома і код розходяться |
| A7 | Звіт рану = `metrics.json` + 1 PNG + `summary.txt` | Мало інформації для аналізу й диплома (розділ 5) |
| A8 | Smoke-рани займають номер у `run_XXX` (run_038 = 64 знімки, AUROC 0.51) | Засмічена історія експериментів |
| A9 | Немає тестів, лінтера, форматера, pre-commit, CI | Регресії (як «одні скрипти лагодились — інші ламались») |
| A10 | `print` з емодзі замість `logging` | UnicodeEncodeError на Windows, немає логів у файлах ранів |
| A11 | `.sh`-скрипти на Windows-проєкті | Не запускаються без Git Bash |

---

## 2. Цільова архітектура

Python-проєкт залишається в `BE/` (FE поруч). Стандарт: **src-layout + pyproject + YAML-конфіги + CLI + тести**, як у сучасних ML-репозиторіях (cookiecutter-data-science / lightning-hydra-template, але легше: без Hydra і Lightning, щоб не ускладнювати диплом).

```
BE/
├── pyproject.toml               # пакет `mediscan`, залежності (групи: core/api/dev), ruff, pytest, mypy
├── requirements/                # lock-файли для pip (torch nightly ставиться окремо, див. README)
│   ├── base.txt  api.txt  dev.txt
├── .pre-commit-config.yaml      # ruff (lint+format), end-of-file, check-json/yaml, заборона великих файлів
├── README.md                    # встановлення, команди CLI, структура, дані (як отримати доступ PhysioNet)
├── configs/
│   ├── base.yaml                # шляхи, seed, device, num_workers
│   ├── data/strict_v2.yaml      # спліт-маніфест, політика невизначених міток, img_size, трансформи
│   ├── model/{convnext_small,convnext_tiny,convnextv2_tiny,densenet121,xrv_densenet121}.yaml
│   ├── train/{asl_default,smoke}.yaml
│   ├── experiment/*.yaml        # конкретний ран = набір посилань на конфіги вище + overrides
│   └── api.yaml
├── src/mediscan/
│   ├── constants.py             # LABELS (14), UKR_LABELS, групи (core-12, devices, no_finding)
│   ├── paths.py                 # DATA_ROOT, IMAGES_ROOT, RUNS_ROOT, MODELS_ROOT (з config/env)
│   ├── config.py                # dataclasses + завантаження/злиття YAML + CLI overrides key=value
│   ├── utils/{logging,seed,device,hashing,env_capture}.py
│   ├── data/
│   │   ├── mimic.py             # читання metadata/chexpert, jpg_path, відбір для харвесту (на СИРИХ мітках)
│   │   ├── labels.py            # load_labels (NaN→0, -1 лишається) + політики U-Ignore/U-Ones/U-Zeros/hybrid
│   │   ├── splits.py            # GroupShuffleSplit по subject_id, маніфест з md5, виключення gold-test пацієнтів
│   │   ├── dataset.py           # CXRDataset
│   │   ├── transforms.py        # train/eval, xrv-режим
│   │   ├── integrity.py         # биті JPEG
│   │   ├── stats.py             # поширеність, частка -1, AP/PA по сплітах
│   │   ├── download.py          # PhysioNet (зображення з --long-side, звіти), resume, failures.csv
│   │   └── reports.py           # парсинг .txt → findings/impression
│   ├── models/
│   │   ├── classifier.py        # MIMICModel (timm + xrv)
│   │   ├── captioner.py         # Vocabulary (save/load json), RNNDecoder, Captioner
│   │   └── registry.py          # champion.json, promote, strict-load, md5
│   ├── training/
│   │   ├── losses.py            # AsymmetricLoss (+ masked BCE)
│   │   ├── cv_trainer.py        # цикл: AMP bf16, channels_last, EMA, warmup+cosine, accum, early stop, history.csv
│   │   ├── nlp_trainer.py
│   │   └── pipeline.py          # оркестрація рану (train → predict val → thresholds → report → promote)
│   ├── evaluation/
│   │   ├── predict.py           # інференс → predictions_{split}.npz (probs, labels, ids)
│   │   ├── metrics.py           # masked AUROC/AUPRC, bootstrap CI по subject_id, ECE, sens/spec/PPV/F1
│   │   ├── thresholds.py        # методи: youden | f1 | fbeta | fixed_sensitivity
│   │   ├── ensemble.py          # без hflip; ваги на val; strict
│   │   ├── zero_shot.py         # XRV baseline для диплома
│   │   └── text_metrics.py      # BLEU/ROUGE-L/METEOR + клінічна узгодженість
│   ├── explain/gradcam.py       # Grad-CAM / HiResCAM, галерея TP/FP/FN
│   ├── reporting/
│   │   ├── figures.py           # усі графіки (розділ 5), єдиний стиль
│   │   ├── run_report.py        # report.md + report.html (self-contained) + summary.txt
│   │   ├── leaderboard.py       # runs/index.csv + графік історії ранів
│   │   └── templates/run_report.html.j2
│   ├── api/{app.py,schemas.py,service.py}   # той самий контракт /api/analyze, /api/heatmap + /api/health
│   └── cli.py                   # typer: data | train | eval | thresholds | report | promote | predict | serve | doctor
├── scripts/one_off/             # історичні одноразові скрипти з датою в імені (restore_true_labels тощо)
├── tests/                       # pytest, синтетичний мінідатасет (згенеровані зображення, без MIMIC)
├── docs/                        # REFACTOR_PLAN.md, experiments.md (журнал), thesis_figures.md
├── legacy/                      # старий код (не імпортується пакетом), README з поясненням
│
├── data/            (gitignored)
│   ├── raw/mimic-cxr-jpg/files/p10…p19/      # ← перенесення з BE/p1x (після «так» автора)
│   ├── raw/mimic-cxr-jpg/{metadata,chexpert,test-set-labeled}.csv(.gz)
│   ├── raw/reports/files/p1x/.../s*.txt
│   ├── interim/{harvest,downloads,logs}/       # targeted_*, urls_*, failures, wget-логи
│   ├── processed/splits/strict_v2/{train,val,test}.csv + manifest.json (md5, дата, політика міток)
│   ├── processed/nlp/{reports_clean,multimodal}.csv
│   └── legacy/                                  # curriculum_phase_*, strict_phase_*, blind_100_*, kfold, old jsons
├── runs/            (gitignored)
│   ├── run_039_convnext_small_baseline/        # див. 5.1
│   ├── _smoke/                                  # smoke-рани, не займають номер
│   ├── legacy/run_001…run_037/                  # мігровані старі рани + migrated.json
│   └── index.csv                                # леджер усіх ранів
└── models/          (gitignored)
    ├── champion.json, champion_<arch>.pth
    ├── nlp/{nlp.pth,vocab.json,nlp_config.json}
    └── legacy/                                   # advanced/curriculum/kfold/multimodal/best_* .pth
```

Ключові рішення:
- **Конфіги:** YAML + dataclasses (або OmegaConf), без Hydra. Кожен ран зберігає *повний злитий* `config.yaml`.
- **CLI:** `typer` → `mediscan train experiment=convnext_small_baseline train.epochs=20`. Windows-safe: увесь запуск під `if __name__ == "__main__"` (DataLoader spawn).
- **Трекінг експериментів:** локальні папки ранів + `runs/index.csv` + HTML-звіт. Опційно TensorBoard (`runs/<id>/tb/`). MLflow/W&B не обов'язкові: для одного автора вистачить файлів, і хмарні трекери небажані через DUA.
- **Шляхи:** `jpg_path` у CSV лишається відносним (`p10/p10000032/s.../x.jpg`); змінюється тільки `IMAGES_ROOT` у конфігу, тож CSV переписувати не треба.
- **Інструменти якості:** `ruff` (lint+format), `pytest`, `pre-commit`; `mypy` м'яко (тільки `src/mediscan/{data,evaluation,models}`).
- **CI (опційно):** GitHub Actions — ruff + pytest на CPU із синтетичними даними (torch CPU wheel). Ніяких даних MIMIC у CI.

---

## 3. Що робити з кожним файлом

Легенда: ➡ перенести/переписати в пакет · 🔀 злити з іншим · 📦 у `legacy/` · 📁 перенести дані · 🗑 видалити (з підтвердженням).

### Корінь і `BE/`
| Файл | Дія | Куди / примітка |
|---|---|---|
| `lab2.py` (0 байт) | 🗑 | — |
| `BE/api.py` | ➡ | `api/app.py` + `service.py` + `schemas.py`; закрити розділ 9 `CLAUDE.md` (CORS, Support Devices, кеш GradCAM, `/api/health`) |
| `BE/cv_model.py` | ➡ | `models/classifier.py` |
| `BE/nlp_model.py` | ➡ | `models/captioner.py` (+ `Vocabulary.save/load`) |
| `BE/main.py` | 🔀 | `data/dataset.py`, `data/transforms.py`, `data/labels.py`, `evaluation/metrics.py`; `get_master_dataframe` → `data/mimic.py`; `create_mini_mimic`, `preprocess_labels`, `show_batch`, `__main__` → 📦 |
| `BE/model_registry.py`, `promote_champion.py` | 🔀 | `models/registry.py` + `mediscan promote` |
| `BE/run_pipeline.py` | ➡ | `training/pipeline.py` + `mediscan train`; `plot_experiment` → `reporting/figures.py` |
| `BE/multimodal_model.py` | 📦 | мертвий прототип DistilGPT-2 |
| `BE/check_truth.py` | ➡ | `mediscan inspect --dicom <id>` на сирих мітках (зараз U-Ones і хардкод id) |
| `BE/restore_true_labels.py` | 📦 | `scripts/one_off/2026-10-21_restore_true_labels.py` |
| `BE/prepare_after_harvest.sh`, `run_harvest_downloads.sh` | 📦 | замінити на `mediscan data merge-harvest` / `data download` |
| `BE/requirements.txt` | 🔀 | `pyproject.toml` + `requirements/*.txt` (зберегти інструкції nightly torch і `grad-cam --no-deps`) |
| `BE/README.md` | ➡ | переписати |
| `BE/*.log`, `wget-log*` | 📁 | `data/interim/logs/` |
| `BE/.aider.tags.cache.v4/` | 🗑 | кеш aider |
| `BE/.venv/` | 🗑 | після підтвердження (робочий — `D:\diploma\.venv`) |
| `BE/_audit/` | ➡ | `mediscan doctor` (`src/mediscan/doctor.py`); папку потім 🗑 |
| `BE/p10…p19/` | 📁 | `data/raw/mimic-cxr-jpg/files/` (**тільки з дозволу**; перед цим у PyCharm позначити папку *Excluded*) |

### `scripts_data_prep/`
| Файл | Дія | Куди / примітка |
|---|---|---|
| `audit_global_mimic.py`, `check_split_distribution.py` | 🔀 | `data/stats.py` + `mediscan data stats` (на сирих мітках, окремо =1 і =-1) + фігура поширеності |
| `audit_jpegs.py` | ➡ | `data/integrity.py` |
| `build_curriculum_strict.py` | ➡ | `data/splits.py` (+ manifest.json, + опція виключення gold-test пацієнтів, P1-6) |
| `download_and_resize.py`, `get_txt_links.py`, `get_targeted_txt_links.py` | 🔀 | `data/download.py` (`--long-side 256/512`, звіти, resume) |
| `harvest_targeted_images.py`, `merge_harvested_data.py` | 🔀 | `data/mimic.py`: відбір на **сирих** мітках (`== 1.0`), merge без U-Ones (P1-4) |
| `nlp_parser.py` | ➡ | `data/reports.py` (шляхи з конфігу, а не `../data`) |
| `get_100_blind.py` | 📦 | замінено gold-тестом |
| `prune_majority_classes.py` | 📦 | небезпечний: перезаписує мастер-CSV U-Ones. Баланс робити семплером або вагами |

### `scripts_training/`
| `train_asl.py` | 🔀 | `training/losses.py` + `training/cv_trainer.py` (гіперпараметри → конфіг; AMP, EMA, warmup — P1-1) |
| `train_custom_nlp.py` | ➡ | `training/nlp_trainer.py` (сплітування по пацієнтах, один SOS, encoder.eval() — розділ 8 `CLAUDE.md`) |

### `scripts_evaluation/`
| Файл | Дія | Куди / примітка |
|---|---|---|
| `evaluate_detailed_metrics.py` | ➡ | `evaluation/metrics.py` + `mediscan eval --split val` |
| `find_thresholds.py`, `tune_optimal_thresholds.py` | 🔀 | `evaluation/thresholds.py` (`--method youden\|f1\|fbeta`; дефолт задокументувати). Матриця з tune → `figures.py` |
| `evaluate_ensemble.py` | ➡ | `evaluation/ensemble.py` (прибрати hflip, P1-3) |
| `evaluate_zero_shot.py` | ➡ | `evaluation/zero_shot.py` (baseline-таблиця для диплома) |
| `plot_confusion_matrix.py`, `plot_pure_confusion_matrix.py` | 🔀 | `reporting/figures.py`: `cooccurrence_matrix()`, `pure_confusion_matrix()` |
| `visualize.py`, `test_blind.py` | 🔀 | `explain/gradcam.py` + `mediscan predict IMAGE --cam` |
| `generate_custom_report.py` | ➡ | `mediscan caption IMAGE` через `models/captioner.py` |
| `mass_blind_test.py` | 📦 | — |

### `archive_experiments/`, `runs/`, `weights/`, `data/`
| Що | Дія | Примітка |
|---|---|---|
| `archive_experiments/*.py` | 📦 | `legacy/archive_experiments/`. `plot_diploma_graphs.py` позначити: **числа захардкоджені** |
| `archive_experiments/*.pth` | 📁 | `models/legacy/` |
| `BE/runs/` (tfevents з Mac) | 📁 | `runs/legacy/tensorboard_mac/` |
| `weights/champion*.{json,pth}`, `custom_nlp_*` | 📁 | `models/` (`champion.json` оновити шляхи) |
| `weights/{advanced,curriculum,kfold_best,multimodal,best_*,strict_curriculum}_weights.pth` | 📁 | `models/legacy/` |
| `data/experiments/run_*` | 📁 | `runs/legacy/run_*` + `migrated.json` у кожному (див. 6.3); `run_038` → `runs/_smoke/` |
| `data/curriculum_phase_*`, `strict_phase_*`, `blind_100_*`, `kfold_history.json`, `test_detailed_metrics.json`, `optimal_thresholds.json(.bak)` | 📁 | `data/legacy/` (після переходу легасі-скриптів на `champion.json`) |
| `data/interesting*/`, `intresting/` (ім'я з битим кодуванням) | 📁 | `data/legacy/notes/`, перейменувати на ASCII |
| `data/plots/*.png` | 📁 | `data/legacy/plots/` + README «не для диплома: захардкоджені числа» |
| `data/targeted_*`, `urls_*`, `download_failures.csv`, `broken_*.txt` | 📁 | `data/interim/` |
| `data/reports_clean.csv`, `multimodal_dataset.csv` | 📁 | `data/processed/nlp/` (потім регенерувати) |
| `data/strict_*.csv`, `mini_metadata_labels_final.csv` | 📁 | `data/processed/splits/strict_v2/` + `manifest.json` (md5 мають збігтися з `champion.json.split_md5`) |

---

## 4. Аналіз наявних графіків

| Графік | Що показує | Проблеми | Рішення |
|---|---|---|---|
| `experiments/run_*/training_evaluation_plot.png` (рани 007–037) | Train/val loss; val macro AUROC по епохах; ⭐ test AUROC | ⭐ test стоїть на **останній** епосі, а ваги з **найкращої**; заголовок «AUROC (Hold-out Test)» над кривою val; дробові мітки епох (2.5, 7.5); немає per-class, LR, позначки розморожування (епоха 3); для smoke-рану (run_038, 1 точка) лінії не видно | Перебудувати (5.2 F1–F4): ціла вісь епох, вертикальна лінія unfreeze, маркер best epoch, без test; per-class heatmap |
| `run_001/training_evaluation_plot.png` | Curriculum (4 фази) + NLP loss | Val AUROC **падає** з додаванням класів (0.81 → 0.65), бо метрика рахується на різній кількості класів у кожній фазі: порівнювати фази некоректно | Тільки як історичний експеримент; у дипломі пояснити, чому від curriculum відмовились |
| `data/plots/cv_curriculum_learning_curve.png` | «Curriculum» з AUROC 0.88–0.99 | **Числа захардкоджені** в `plot_diploma_graphs.py:24-34`, не відтворюються і суперечать run_001 (0.65–0.81). Ймовірно, з раннього рану без патієнт-спліту | ❌ **Не використовувати в дипломі** |
| `data/plots/nlp_lstm_loss_curve.png` | LSTM loss 5.1 → 2.3 | Захардкоджено; без текстових метрик loss нічого не каже про якість звітів | Замінити на графік з `history.csv` NLP + BLEU/ROUGE |
| `data/plots/optimal_thresholds_bar_chart.png` | «F1-optimal» пороги 30–56% | Захардкоджено; не відповідає поточним порогам (Youden, 41–66%, `champion.json`) | Генерувати з `thresholds.json` рану + sens/spec для кожного класу |
| `data/plots/kfold_cross_validation_results.png` | 5-fold DenseNet, AUROC 0.685–0.723 (сер. 0.7075) | Старі мітки (U-Ones), старий датасет; якісно ок | Історія; у дипломі як «ранній етап» |
| Матриці співпояви (`plot_*confusion_matrix.py`) | % передбачень класу j серед хворих на i | Збережених PNG у репо немає; дефолт `convnext_tiny` + `strict_curriculum_weights.pth` | Перенести в звіт рану (F11, F12) |
| **Grad-CAM** | — | **Жодного збереженого CAM-зображення** немає: `test_blind.py`/`visualize.py` роблять `plt.show()` (і зламані), API повертає JPEG на запит | Галерея CAM у кожному звіті (F13) |
| `intresting/<бите ім'я>/*.png` | Скріни залежності якості від кількості прикладів класу | Битий кодуванням шлях, без джерела даних | Відтворити як F7 (AUROC vs поширеність) з реальних даних |

---

## 5. Новий звіт рану (більше, ніж JSON)

### 5.1 Склад папки рану
```
runs/run_039_convnext_small_baseline/
├── config.yaml            # повний злитий конфіг
├── env.json               # git hash, dirty-flag, pip freeze, torch/cuda, GPU, ОС, час
├── split_manifest.json    # md5 сплітів (має збігатися з чемпіоном для порівнянь)
├── history.csv            # epoch, lr_backbone, lr_head, train_loss, val_loss, val_macro, val_<class>×14, epoch_sec, img/s
├── best.pth, last.pth (опц.), ema_best.pth (якщо EMA)
├── predictions_val.npz    # probs[N,14], labels[N,14], dicom_id, subject_id, view → фігури без повторного інференсу
├── thresholds.json        # метод + значення + sens/spec/PPV на val
├── metrics.json           # підсумки (сумісний зі старим форматом + нові поля)
├── figures/*.png          # 300 dpi, єдиний стиль, підписи укр.
├── figures/gradcam/*.png
├── report.md              # читається в PyCharm і на GitHub
├── report.html            # self-contained (base64-картинки), для перегляду і для диплома
├── summary.txt            # 10–15 рядків для консолі
└── logs/train.log
```
`--final` додає `predictions_test.npz` і розділ «Test» у звіт (одна фінальна оцінка).

### 5.2 Фігури (`reporting/figures.py`)
| ID | Фігура | Навіщо |
|---|---|---|
| F1 | Train/val loss по епохах + вертикальна лінія unfreeze + маркер best | Динаміка навчання, over/underfit |
| F2 | Val macro AUROC (14 і core-12) по епохах, best epoch, EMA-крива (якщо є) | Основна крива |
| F3 | LR по групах параметрів (backbone/head) | Перевірка розкладу (баг P1-1 видно одразу) |
| F4 | **Heatmap per-class val AUROC: епохи × 14 класів** | Які класи вчаться, які стоять |
| F5 | Per-class AUROC (бар) з bootstrap 95% CI + точка поточного чемпіона | Порівняння з чемпіоном по класах |
| F6 | ROC-криві 14 класів (сітка 4×4) з AUROC і робочою точкою порогу | Стандарт для медичних робіт |
| F7 | PR-криві 14 класів + baseline = поширеність; scatter «AUROC/AUPRC vs поширеність» | Рідкісні класи чесніше видно через AUPRC |
| F8 | Reliability diagram (калібрування) + ECE по класах | Пороги/ймовірності в API мають сенс тільки при калібруванні |
| F9 | Розподіл ймовірностей pos vs neg (violin/hist) для кожного класу + лінія порогу | Розділюваність, вибір порогу |
| F10 | Таблиця-картинка порогів: поріг, sens, spec, PPV, NPV, F1 | Клінічна інтерпретація |
| F11 | Матриця співпояви 14×14 (з `plot_confusion_matrix.py`) | Коморбідність |
| F12 | «Чиста» матриця (з `plot_pure_confusion_matrix.py`) | Помилки без коморбідного шуму |
| F13 | **Галерея Grad-CAM**: для 6 ключових класів (Effusion, Cardiomegaly, Pneumothorax, Edema, Fracture, Lung Lesion) по 3 TP, 2 FP, 2 FN з val (детермінований вибір за seed і ймовірністю); оригінал + overlay + prob/поріг | Інтерпретованість, приклади для диплома |
| F14 | Підгрупи: AUROC для AP vs PA (`ViewPosition`) | Важливо: 72% AP; перевірка зсуву |
| F15 | Дані рану: поширеність =1 і частка -1 по сплітах (stacked bar) | Опис датасету |
| F16 | Порівняння з чемпіоном: Δ AUROC по класах (диверговані бари) | Чи варто промоутити |

Grad-CAM для ConvNeXt: `target_layers=[model.backbone.stages[-1]]`. Додатково порівняти з `HiResCAM` (той самий пакет `pytorch_grad_cam`), бо Grad-CAM на 8×8 мапі дуже грубий. Ці CAM-картинки — похідні зображення MIMIC: **не комітити в git**. У тексті диплома кілька прикладів допустимі.

### 5.3 Текст звіту (`report.md` / `report.html`)
1. **Шапка:** id, архітектура, дата, тривалість, git hash, GPU, ключові гіперпараметри; diff конфігу vs чемпіон.
2. **Дані:** розміри сплітів, md5, політика невизначених, img_size (+F15).
3. **Навчання:** F1–F4; best epoch, епоха early stop, швидкість (img/s).
4. **Результати на val:** таблиця 14 класів (AUROC [CI], AUPRC, поширеність, поріг, sens, spec, PPV, F1, ECE); F5–F12, F14, F16.
5. **Пояснюваність:** F13.
6. **Автоматичні висновки** (правила, без LLM):
   - Δ macro vs чемпіон і чи значуще (CI перетинаються?);
   - класи з AUROC < 0.70;
   - gap train/val loss > X → overfit, train≈val і плато → underfit;
   - ECE > 0.1 → рекомендація калібрувати (temperature scaling на val);
   - рішення про промоушн і причина.
7. **(лише `--final`) Test:** ті ж таблиці на test + gold-test, якщо є.

### 5.4 Звіт для всієї історії
- `runs/index.csv`: run_id, дата, arch, img_size, політика міток, `label_regime` (`u_ones_contaminated` для ≤037 / `restored`), split_md5, best_val_macro, test_macro (якщо був), тривалість, примітка.
- `mediscan report leaderboard` → `runs/leaderboard.html` + фігура «історія ранів» (macro AUROC по номеру рану, колір = архітектура, маркер = режим міток). Це готовий графік для розділу «експерименти» диплома.
- `mediscan report thesis` → `docs/figures/` (без зображень пацієнтів): F1, F2, F5, F6, F7, F8, F16, leaderboard, zero-shot vs ours.

---

## 6. Фази виконання

### Фаза 0. Гігієна git і Claude-файлів (≈15 хв)
- [x] Перевірити, що `.gitignore` у корені містить блок Claude Code (`CLAUDE.md`, `CLAUDE.local.md`, `.claude/`, `claude-settings.template.json`, `**/_audit/`). Уже додано 24.10.
- [x] Прибрати з індексу вже закомічене: `git rm -r --cached .claude` (і `CLAUDE.md`, якщо відстежується). Перевірити `git ls-files | findstr /i claude` → порожньо.
- [x] `git log --all --oneline -- BE/.netrc BE/.env` → має бути порожньо; якщо ні — повідомити автора (потрібна чистка історії і зміна пароля PhysioNet).
- [x] Видалити `claude-settings.template.json`, якщо `.claude/settings.json` вже створено з нього.
- [x] `git tag pre-refactor-2026-10-24`.
- ✅ 24.10.2026: виконано (коміти e2794ab, 169608d; шаблон видалено, тег стоїть на 169608d).

### Фаза 1. Каркас пакета (≈1–2 год)
- [x] `BE/pyproject.toml` (name `mediscan`, python `>=3.12`, deps без torch; extras `api`, `dev`), `pip install -e ".[api,dev]"` у `D:\diploma\.venv`.
- [x] `src/mediscan/{constants,paths,config}.py`, `utils/*`; `configs/base.yaml`.
- [x] `ruff` + `.pre-commit-config.yaml`; `pytest` з першими тестами: `constants`, `labels.load_labels` (NaN→0, -1 лишається), `masked_auroc_per_class`, ASL на відомих значеннях.
- [x] Logging замість print у нових модулях: файл + консоль, UTF-8.
- ✅ 24.10.2026: виконано (коміти 094d6fd, 3a03fec, 6ce1c35; smoke-рани → `_smoke/`, a677c1c).
- **Приймання:** `pytest` зелений, `ruff check` чистий, старі скрипти ще працюють (нічого не перенесено).

### Фаза 2. Перенесення ядра (data / models / evaluation), без зміни логіки (≈3–4 год)
- [x] `git mv` + розбиття `main.py`, `cv_model.py`, `nlp_model.py`, `model_registry.py` у пакет (розділ 3).
- [x] Старі файли в `BE/` перетворити на тонкі шими (`from mediscan.x import *` + DeprecationWarning), щоб API і скрипти не зламались посеред фази.
- [x] Тести: збірка кожної архітектури на CPU, strict-load чемпіона, трансформи (shape, dtype), registry.
- ✅ 24.10.2026: коміти 2007ac1, 6ab7a4c, 68ddffe, 63301f2. doctor OK, val 0.7807 (Δ 0.0000), API 200, smoke 57 с.
  Знайдено ваду: CLAHE в eval недетермінований (CLAUDE.md P1-0, тест xfail).
- **Приймання:** `mediscan doctor` ок; переоцінка чемпіона на val = 0.7807 ± 0.0005 (еталон на момент фази 2; з P1-0 — 0.7804).

### Фаза 3. Тренування, пайплайн, конфіги, CLI (≈3–4 год)
- [x] `training/{losses,cv_trainer,pipeline}.py`; усі хардкоди (`gamma_neg`, `bb_lr_mult`, `accum_steps`, warmup-епохи, patience, img_size, CLAHE) винести в `configs/`.
- [x] `cli.py` (typer): `train`, `eval`, `thresholds`, `predict`, `promote`, `doctor`, `data …`.
- [x] Smoke-рани → `runs/_smoke/<timestamp>/`, не займають номер.
- [x] Ім'я рану: `run_{NNN}_{arch}_{tag}`; `history.csv`, `env.json`, `config.yaml`.
- [x] Поки **не** вмикати AMP/EMA/нові LR за замовчуванням: це P1-1, окремим комітом після фази, з окремим порівняльним раном (з дозволу).
- ✅ 24.10.2026: коміти 5e580df, aed8e4b. `mediscan train experiment=smoke` 34 с (3 епохи, через mediscan.exe, num_workers=2),
  doctor OK (val 0.7809, Δ +0.0002), `mediscan eval --split val` 0.7805, API 200, test без `--final` відхиляється.
  Не зроблено в цій фазі: `data download`/`merge-harvest`, `configs/api.yaml` (API — фаза 6), NLP-тренування лишилось у старому run_pipeline.py.
- **Приймання:** `mediscan train experiment=smoke` < 5 хв; конфіг рану відтворює параметри run_037 (дефолтний `experiment/convnextv2_tiny_run037.yaml`).

### Фаза 4. Звітність (розділ 5) (≈4–6 год)
- [x] `evaluation/predict.py` → `predictions_val.npz`.
- [x] `reporting/figures.py` F1–F16 (спільний стиль: 300 dpi, підписи укр., кольори класів сталі між фігурами).
- [x] `explain/gradcam.py` + галерея F13 (з кешем CAM-моделі; batch-режим).
- [x] `reporting/run_report.py` (Jinja2 → md + html), `leaderboard.py`.
- [x] Перший прогін: `mediscan predict --run run_037 --split val` → `mediscan report --run run_037` (для чемпіона без перенавчання).
- [x] Тест: звіт генерується на синтетичному `predictions_val.npz`.
- ✅ 24.10.2026: коміти e6e4fae, 89b0087, abf35dd. `mediscan predict --run run_037 --split val` (42 с) ->
  `mediscan report --run run_037` (≈60 с): `BE/data/experiments/run_037/report.html` (≈9 MB, 21 фігура, F4 недоступна для
  старого рану — немає per-class історії), val macro 0.7804 [0.7728, 0.7873], test не використано. Лідерборд:
  `BE/data/experiments/{index.csv,leaderboard.html}`. До фази 5 звіти лежать у `data/experiments/`, не в `runs/legacy/`.
  Не зроблено: `mediscan report thesis` (розділ 5.4) і HiResCAM-порівняння як окремий розділ (є лише `--cam-method hirescam`).
- **Приймання:** `runs/legacy/run_037/report.html` відкривається, містить усі фігури й таблиці; test не використаний.

### Фаза 5. Дані на диску і міграція ранів (≈1–2 год, **потрібне підтвердження автора**)
- [x] Показати автору план переміщень (розділ 3) і **дочекатися «так»**. Порада автору: у PyCharm `BE/p1x` → *Mark Directory as → Excluded* до переміщення.
- [x] Перемістити `p10…p19` → `data/raw/mimic-cxr-jpg/files/` (rename на D:), CSV/логи/урли → `data/{raw,interim,processed,legacy}`, ваги → `models/`.
- [x] Скрипт `scripts/one_off/2026-10-xx_migrate_runs.py`: `data/experiments/run_*` → `runs/legacy/`, додати `migrated.json` (`label_regime`, `weights_available`, `split_md5` якщо відомий), побудувати `runs/index.csv`.
- [x] Оновити `champion.json` (шляхи) і `paths.py`/`configs/base.yaml`.
- ✅ 24.10.2026: коміти 5b8a36a, ad99375, 3a12375. 114 переміщень (журнал `data/interim/logs/phase5_migration_*.json`),
  24/24 бінарні файли побайтово ідентичні, маніфест сплітів = champion.json. doctor: 55 075/55 075 знімків, val 0.7804 (Δ 0.0),
  API 200/200; smoke 66 с. Відхилення: імена `strict_*.csv` збережено (ключі split_md5), звіти `s*.txt` лишились у
  `files/p1x` разом зі знімками, порожні `weights/`, `data/experiments/`, `data/intresting/` не видалено, `--rebuild-split`
  тимчасово вимкнено (scripts_data_prep ще на старих шляхах). Наступний ран — run_039.
- **Приймання:** `mediscan doctor` знаходить усі 55 075 файлів; переоцінка чемпіона = 0.7804 ± 0.0005; API 200.

### Фаза 6. API, NLP, легасі (≈3–4 год)
- [x] `api/` (розділ 9 `CLAUDE.md`) + `tests/test_api.py` (TestClient, синтетичне зображення, контракт JSON для FE незмінний).
- [x] NLP (розділ 8 `CLAUDE.md`): `vocab.json`, один SOS, спліти по пацієнтах, `encoder.eval()`, greedy/beam, `text_metrics.py`. Перенавчання NLP — з дозволу.
- [x] Решта легасі → `legacy/` з `legacy/README.md` (що це і чому не використовується); шими з фази 2 видалити.
- **Приймання:** у `BE/` верхнього рівня лишаються тільки `pyproject.toml`, `README.md`, `configs/`, `src/`, `tests/`, `scripts/`, `docs/`, `legacy/`, `requirements/` + ігноровані `data/ runs/ models/`.
- ✅ 24.10.2026 (поки йшло тренування run_039: без GPU, без змін CV-тренування і конфігів ранів, NLP не перенавчали):
  коміти 4653644, 7526a7a, eef199e. API -> `mediscan.api` (+ /api/health, CORS localhost, No Finding без Support Devices,
  кеш Grad-CAM, 400/500); NLP: vocab.json, один SOS, спліти по пацієнтах, encoder.eval(), greedy/beam, text_metrics
  (на даних ще не пораховано); легасі -> `BE/legacy/` з README, шими видалено, `requirements/`. 120 тестів (CPU),
  doctor `--device cpu` OK (champion_eval на GPU — після рану). У `BE/` лишились також ігноровані `_audit/`,
  `archive_experiments/`, порожня `weights/`, `logs/` (видалення — з дозволу), а `docs/REFACTOR_PLAN.md` — у корені репо.

### Фаза 7. Документація і (опційно) CI (≈1–2 год)
- [x] `README.md`: встановлення (nightly torch cu128 для RTX 50xx), доступ до MIMIC (PhysioNet credentialing + DUA), команди CLI, структура, як відтворити чемпіона.
- [x] `docs/experiments.md`: журнал ранів з `runs/index.csv` + текстові висновки (для розділу диплома).
- [x] Оновити `CLAUDE.md` (нові шляхи, команди, статуси беклогу).
- [x] (Опційно) `.github/workflows/ci.yml`: ruff + pytest (CPU, синтетика).
- ✅ 24.10.2026: `BE/README.md` (старий — `legacy/README_2026-06.md`), `BE/docs/experiments.md` (з `runs/index.csv`),
  CLAUDE.md оновлено, `.github/workflows/ci.yml` (ruff + pytest на CPU; не перевірено, бо без push). `docs/thesis_figures.md`
  і `mediscan report thesis` не зроблено.

---

## 7. Після рефакторингу (не частина цього плану)
План експериментів до ≥0.80 описаний у `CLAUDE.md`, розділ 7. На новій інфраструктурі кожен експеримент = один YAML у `configs/experiment/` + автоматичний звіт з порівнянням із чемпіоном (F16), що прямо закриває потребу «графік + текст, а не лише JSON».

## 8. Ризики
| Ризик | Пом'якшення |
|---|---|
| Тихо змінилась поведінка (інший препроцесинг → інші AUROC) | Інваріант «чемпіон = 0.7804 ± 0.0005 на val» (до P1-0: 0.7807) після кожної фази |
| Зламані відносні шляхи після переміщення фото | `jpg_path` відносний; змінюється лише `IMAGES_ROOT`; `doctor` рахує відсутні файли |
| PyCharm індексує 50 GB | Позначити `data/`, `runs/`, `models/` як Excluded |
| Windows multiprocessing (spawn) | Усі точки входу через `cli.py` під `__main__`; `num_workers` з конфігу (дефолт 2) |
| Великий diff, важко рев'ювати | Одна фаза = серія малих комітів; `git mv` окремим комітом від змін логіки |
