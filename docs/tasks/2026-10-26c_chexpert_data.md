# Завдання 2026-10-26c: підготовка CheXpert-v1.0-small до навчання

Це доповнює **завдання 5** з `docs/tasks/2026-10-26b_labels_diversity_nlp.md` реальними фактами про дані.
Правила `CLAUDE.md` діють і для CheXpert:
- Угода Stanford (Research Use Agreement) дозволяє лише некомерційне дослідження. Не поширювати й не публікувати знімки та похідні зображення.
- Grad-CAM із CheXpert у звіти, які йдуть назовні, не класти.
- Тека `data/` уже в `.gitignore`.

## Що лежить на диску (перевірено 26.10)
- Корінь: `BE/data/raw/chexpert/`. У ньому:
  - `train.csv` (223 414 рядків);
  - `valid.csv` (234 рядки);
  - теки `train/` і `valid/`;
  - `chexpert.zip` — архів, який користувач видалить сам; не чіпати.
  - Користувач також покладе сюди `train_cheXbert.csv` — офіційні мітки CheXbert від Stanford.
- Колонка `Path` у CSV має префікс `CheXpert-v1.0-small/` (наприклад, `CheXpert-v1.0-small/train/patient00001/study1/view1_frontal.jpg`). Самі файли розпаковані **без** цієї теки, тож шлях на диску = `data/raw/chexpert/` + Path без префікса. Префікс у `train_cheXbert.csv` може бути інший, найімовірніше `CheXpert-v1.0/`. Нормалізуй до спільного ключа: `train/patientXXXXX/studyY/viewZ_*.jpg`.
- Колонки: Path, Sex, Age, Frontal/Lateral, AP/PA і ті самі 14 міток, що в MIMIC. Значення: 1 / 0 / −1 / NaN.
- Фронтальних 191 027 з 64 534 пацієнтів (AP 161 590, PA 29 420). Бокових 32 387 — **виключити**: у MIMIC-сплітах лише AP/PA.
- Ієрархія міток. Серед 86 891 фронтальних знімків з позитивною «дитиною» Lung Opacity батько = 1 лише у 43 544. У 40 590 він **NaN**, явний 0 лише у 848. Для Enlarged Cardiomediastinum при Cardiomegaly = 1: NaN у 21 418 з 23 385, явний 0 — 116. Тобто політика `parent_blank_policy` із завдання 1 тут працює на NaN, як і задумано.
- Невизначених (−1) дуже багато: Consolidation 24 381, Atelectasis 29 863, Pneumonia 15 981. Політику `uncertain_policy` із завдання 2 застосовувати й до CheXpert.

## Завдання
1. **Препроцесинг.** Додай команду `mediscan data prep-chexpert`:
   - бере лише фронтальні знімки;
   - зменшує їх до LongestMaxSize 256, JPEG q95 — так само, як були завантажені знімки MIMIC (див. `legacy/scripts_data_prep/download_and_resize.py`). Так обидва джерела мають однаковий вхід і швидше читаються;
   - пише в `data/interim/chexpert_256/`; уже наявні файли пропускає, працює паралельно (`--workers`), показує прогрес;
   - будує `data/processed/splits/chexpert_v1/` з `chexpert_train.csv` і `chexpert_val.csv`: спліт по пацієнтах приблизно 95/5, seed 42, для early stopping претрейну. Колонки сумісні з `strict_*.csv`: `jpg_path` відносно нового images_root, 14 міток, `subject_id` = номер пацієнта з префіксом `chx_`, щоб не перетинатися з MIMIC, `ViewPosition` з AP/PA;
   - мітки: дефолт — з `train.csv` (лейблер CheXpert, як у MIMIC); опція `--labels chexbert` — з `train_cheXbert.csv`. Заздалегідь виведи, як CheXbert кодує невизначені та NaN, і порівняй кількості позитивів по класах;
   - офіційний `valid.csv` (202 фронтальні, мітки радіологів) збережи окремо як `chexpert_valid_radiologist.csv`. Він для додаткової зовнішньої оцінки, не для вибору епох.
2. **Даталоадер для кількох джерел.** `data.sources` — список джерел, кожне зі своїм `images_root` і CSV. Train може бути MIMIC, CheXpert або обидва. **Val і test завжди лише MIMIC strict_v2**, щоб усі рани лишались порівнюваними з run_041 і ens_002; виняток — конфіг претрейну, де val = `chexpert_val`. Політики міток з завдань 1–2 застосовуються однаково до обох джерел.
3. **Конфіги:**
   - `chexpert_pretrain_convnext_small.yaml`: train = CheXpert, val = chexpert_val, рецепт run_046, 5 епох (191k знімків — епоха приблизно в 4.3 раза довша, ніж на MIMIC), patience 2;
   - `mimic_finetune_from_chexpert.yaml`: `model.init_from` = best.pth претрейну, train = MIMIC, val = MIMIC, рецепт run_046, 10 епох;
   - `mixed_mimic_chexpert.yaml`: train = MIMIC + CheXpert, val = MIMIC. Додай опцію ваги семплінгу джерел, наприклад MIMIC 50%, щоб CheXpert не задавив цільовий домен;
   - у коментарі кожного конфігу — оцінка часу епохи (база: 44k знімків ≈ 16 хв на RTX 5070 Laptop при 256 px).
4. **num_workers.** Перевір, чи завантаження даних не стає вузьким місцем на 190k файлах (Windows, spawn). Порівняй img/s при `runtime.num_workers` 2, 4 і 6 на smoke і запиши рекомендацію.
5. **Smoke на справжніх даних:** `prep-chexpert --limit 500`, тренування з `--limit 200`, 1 епоха для кожного з трьох конфігів. Повний препроцесинг 191k знімків запусти **лише якщо GPU-тренування зараз не йде** (CPU-задача, приблизно 20–60 хв). Інакше дай користувачу команду.
6. **Журнал і README.** Додай розділ про CheXpert у `docs/experiments.md`: джерело, угода, кількості з цього файлу, знахідка про NaN-батьків. Додай розділ «Як підключити CheXpert» у `BE/README.md`.

## Критерії готовності
- `pytest` і `ruff check` зелені, `mediscan doctor` OK.
- Наприкінці виведи точні команди: препроцесинг, претрейн, донавчання, змішаний ран — з оцінкою часу кожного.
