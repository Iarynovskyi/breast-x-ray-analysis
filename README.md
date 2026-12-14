# MediScan AI

Навчання й оцінка моделей для рентгенограм грудної клітки: класифікація 14 станів CheXpert, теплові карти Grad-CAM і генерація тексту звіту. Дані: MIMIC-CXR-JPG, CheXpert-v1.0-small, NIH ChestX-ray14.

Дипломний прототип, не є медичним виробом.

## Структура

```
configs/        конфіги даних, моделей, навчання, експериментів та API
requirements/   зафіксовані версії залежностей
scripts/        завантаження звітів MIMIC-CXR, перевірка експортованого пакета
src/mediscan/   пакет: data, models, training, evaluation, explain, reporting, export, api
tests/          тести на синтетичних даних (CPU)
```

Локальні теки `data/`, `runs/`, `models/`, `export/`, `logs/` у git не потрапляють.

## Встановлення

Python 3.12. Для відеокарт RTX 50xx потрібна збірка PyTorch з CUDA 12.8:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install --pre torch==2.12.0.dev20260408+cu128 torchvision==0.27.0.dev20260407+cu128 --index-url https://download.pytorch.org/whl/nightly/cu128
pip install -r requirements/base.txt -r requirements/api.txt -r requirements/dev.txt
pip install --no-deps grad-cam==1.5.7
pip install -e . --no-deps
```

Без GPU: `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu`.

`grad-cam` ставиться без залежностей, бо тягне `opencv-python`, який конфліктує з `opencv-python-headless`. Для метрик CheXbert, RadGraph, BERTScore та ONNX додатково потрібен `requirements/reports.txt`.

## Дані

Доступ до MIMIC-CXR видає PhysioNet, до CheXpert Stanford AIMI. Знімки, мітки, тексти звітів і похідні від них зображення поширювати не можна.

```
data/raw/mimic-cxr-jpg/               знімки (files/) і таблиці MIMIC-CXR-JPG
data/raw/chexpert/                    CheXpert-v1.0-small
data/raw/nih-cxr14/                   NIH ChestX-ray14
data/processed/splits/strict_v2/      strict_{train,val,test}.csv, поділ за пацієнтами
data/processed/nlp/                   пари знімок і звіт
```

```powershell
mediscan data prep-chexpert            # CheXpert: 256 px і спліти
mediscan data prep-nih                 # NIH: зовнішній тест
python scripts/download_reports.py     # звіти MIMIC-CXR
mediscan data stats                    # поширеність міток
```

## Навчання

```powershell
mediscan train experiment=smoke
mediscan train experiment=chexpert_pretrain_convnext_small train.epochs=8 --no-promote
mediscan train experiment=cs_photoaug_ft055 model.init_from=runs/RUN/best.pth
mediscan train-nlp --decoder transformer --cache-features
```

Експерименти описані в `configs/experiment/`, будь-яке поле можна змінити через `ключ.підключ=значення`. Кожен ран зберігає ваги, конфіг, історію, пороги й метрики у `runs/run_NNN_<arch>_<tag>/`.

Рецепт класифікатора: ConvNeXt-Small, вхід 256 px, CLAHE, Asymmetric Loss, EMA ваг, претрейн на CheXpert і донавчання на MIMIC з аугментаціями під фото екрана. Невизначені мітки маскуються. Ймовірності калібруються методом Платта на val.

## Оцінка

```powershell
mediscan eval --split val
mediscan thresholds --active --method all
mediscan compare RUN_A RUN_B            # парний bootstrap за пацієнтами
mediscan eval-domains --run RUN         # CheXpert, NIH
mediscan robustness --run RUN           # стійкість до артефактів фото
mediscan eval-nlp --run NLP_RUN --lit-metrics all
mediscan report --run RUN
mediscan doctor                         # перевірка середовища, даних і поточної моделі
```

Test використовується лише для фінальних звітів, потрібен прапорець `--final`.

### Результати

Macro AUROC, у дужках 95% CI (bootstrap за пацієнтами).

| Набір | run_059 | run_062 |
|---|---|---|
| CheXpert valid, мітки радіологів | 0.868 (0.848, 0.885) | 0.901 (0.883, 0.917) |
| NIH ChestX-ray14 test, 10 класів | 0.785 (0.779, 0.792) | 0.788 (0.782, 0.794) |
| Середнє падіння на спотворених знімках | 0.013 | 0.012 |

Run_059 навчено на мітках CheXpert labeler (MIMIC val 0.812), run_062 на мітках CheXbert з ієрархією станів. Значення MIMIC val для них не порівнюються, бо набори міток різні.

## API та експорт

```powershell
mediscan promote RUN                    # зробити ран поточною моделлю
mediscan serve                          # http://127.0.0.1:8000/docs
mediscan export-app --out export/app_bundle
mediscan export-golden --out export/golden
python scripts/bundle_smoke.py --bundle export/app_bundle --golden export/golden
```

`export-app` збирає автономний пакет (ONNX, TorchScript, JSON) для сервісу інференсу. `bundle_smoke.py` звіряє його з відповідями API.

## Розробка

```powershell
pytest
ruff check .
ruff format .
```
