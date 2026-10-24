# legacy/

Старий код, який **не імпортується** пакетом `mediscan` і не підтримується. Лежить тут для історії диплома.
Усе робоче — у CLI `mediscan` (див. `BE/README.md`). Імпорти старих модулів (`main`, `cv_model`, `nlp_model`,
`model_registry`) у фазі 6 переписано на `mediscan.*`, тож більшість скриптів імпортується, але шляхи до даних
у них можуть бути старими (до фази 5): запускати лише свідомо.

| Що | Було | Замінено на |
|---|---|---|
| `main_legacy.py` | `preprocess_labels` (U-Ones), `create_mini_mimic`, `show_batch` з колишнього `main.py` | `mediscan.data.labels.load_labels` (U-Ignore). U-Ones псує мітки (P1-4) |
| `api.py` | FastAPI до фази 6 | `mediscan serve` (`mediscan.api`) |
| `run_pipeline.py` | оркестратор ранів (CV + NLP) | `mediscan train experiment=...`; `--rebuild-split` вимкнено після фази 5 |
| `promote_champion.py` | ручна реєстрація чемпіона | `mediscan promote RUN` |
| `check_truth.py` | перегляд міток (U-Ones, хардкод id) | `mediscan inspect --dicom ID` (сирі мітки) |
| `multimodal_model.py` | прототип DistilGPT-2 | мертвий код (потрібен `transformers`) |
| `prepare_after_harvest.sh`, `run_harvest_downloads.sh` | bash-обгортки харвесту | ще без заміни (`mediscan data download/merge-harvest` — у планах) |
| `scripts_training/train_asl.py` | CV-тренування | `mediscan.training.cv_trainer` |
| `scripts_training/train_custom_nlp.py` | NLP-тренування (подвійний SOS, random_split) | `mediscan.training.nlp_trainer` (виправлено, розділ 8 CLAUDE.md) |
| `scripts_evaluation/find_thresholds.py`, `tune_optimal_thresholds.py` | пороги Youden / F1 | `mediscan thresholds --method youden\|f1_grid\|fbeta` |
| `scripts_evaluation/evaluate_detailed_metrics.py` | детальні метрики | `mediscan eval --split val` |
| `scripts_evaluation/evaluate_ensemble.py` | ансамбль з hflip TTA | ще без заміни (`evaluation/ensemble.py` без hflip — P1-3) |
| `scripts_evaluation/evaluate_zero_shot.py` | XRV zero-shot baseline | ще без заміни (`evaluation/zero_shot.py`) |
| `scripts_evaluation/plot_*confusion_matrix.py` | матриці співпояв | фігури F11/F12 у `mediscan report --run RUN` |
| `scripts_evaluation/{visualize,test_blind,mass_blind_test,generate_custom_report}.py` | Grad-CAM / сліпі тести / звіт | `mediscan predict IMG --cam DIR`, `mediscan caption IMG`, F13 у звіті |
| `scripts_data_prep/*` | аудит, харвест, завантаження, спліт, парсинг звітів | ще без заміни; `harvest_targeted_images`/`prune_majority_classes` небезпечні (U-Ones у мастер-CSV, P1-4) |
| `archive_experiments/*.py` | ранні експерименти (травень–вересень 2026) | історія; ваги — `models/legacy/`. **`plot_diploma_graphs.py`: числа захардкоджені**, не для диплома |

Не імпортуються без додаткових пакетів (очікувано): `multimodal_model.py`, `archive_experiments/generate_report.py`,
`archive_experiments/train_multimodal.py` (`transformers`), `archive_experiments/train.py` (`tensorboard`).

Дані, рани й ваги після фази 5: `data/legacy/`, `runs/legacy/`, `models/legacy/` (поза git).
