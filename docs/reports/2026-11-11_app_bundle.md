# Етап A: пакет моделі для застосунку + еталонні відповіді (11.11.2026)

Завдання — `docs/tasks/2026-11-11_export_app_bundle.md`. Усе зроблено на CPU: GPU була зайнята сторонніми процесами.
Нічого не закомічено, `api/`, `FE/` і `serve` не чіпались.

**Коротко.**
- `mediscan export-app` збирає в `BE/export/app_bundle/` (471 МБ, 13 файлів) те, що зараз обслуговує `mediscan serve`:
  - класифікатор run_059 (ConvNeXt-S, 256 px, Platt, пороги f1/spec90);
  - NLP B1-both (`nlp_20261103_113544`, transformer, F+I);
  - захист входу, правила звіту і новий режим сортування (`triage.json`).
- **Паритет з поточним API — 12 із 12 еталонних входів**, з обома бекендами (ONNX і TorchScript). У чистому venv
  (numpy, opencv-python-headless, onnxruntime, torch; **без mediscan**) результат той самий:
  - препроцесинг побітовий;
  - logits ≤ 2.9e-6, ймовірності ≤ 5.4e-7, Grad-CAM ≤ 1.0e-6;
  - рішення, рівні, текст звіту, вирізані речення, попередження й `unreliable` збігаються точно.
- **Одна мережа дає все.** Енкодер NLP побітово збігається з класифікатором-чемпіоном (перевіряється під час експорту).
  Тож один прохід `classifier.onnx` повертає logits, карту ознак 8×8×768 (вхід декодера звіту і шар Grad-CAM) і
  pooled 768 (фічі детектора проєкцій).
- **Triage** (`1 − P(No Finding)`, пороги на val), на test:
  - чутливість 0.95: чутливість 0.951, специфічність 0.484, відпущено 9.1% знімків, NPV при поширеності 10% — 0.989;
  - чутливість 0.98: чутливість 0.982, специфічність 0.301, відпущено 4.5%, NPV 0.993.
  - NPV на самому MIMIC низький (0.46 / 0.59), бо 92% знімків аномальні.
- Знайдено вади поточного API (паритет вони не зачіпають, у новому сервісі варто виправити):
  - однотонне сіре зображення 512×512 отримує лише попередження рівня warning, `unreliable = false`, і для нього генерується звіт;
  - те саме для шуму на градієнті, причому там «виявлено» Pleural Effusion і Atelectasis (розд. 5).

## 1. Склад пакета (`BE/export/app_bundle/`)

| Файл | Розмір | Що всередині |
|---|---|---|
| `classifier.onnx` | 198.0 МБ | вхід `image [B,3,256,256]` float32 → `logits [B,14]`, `features [B,768,8,8]` (вихід останньої стадії ConvNeXt = шар Grad-CAM), `pooled [B,768]` (вхід лінійної голови). opset 17, динамічний батч. Перевірено батч 2 |
| `classifier_cam.pt` | 198.6 МБ | TorchScript тієї самої мережі: `forward(image) → (logits, features, pooled)` і `head(features) → logits` |
| `nlp/decoder.pt` | 94.4 МБ | TorchScript-крок декодера: `memory(g, spatial) → (start, memory)`; `forward(start, memory, tokens) → logits останньої позиції [B, 5260]` |
| `nlp/vocab.json` | 63 КБ | словник, 5 260 токенів (`itos`, перші 4 — спецтокени) |
| `nlp/decoding.json` | 2 КБ | greedy, `max_len` 160, `no_repeat_ngram` 3, `sos_prefix` 1, спецтокени й алгоритм крок за кроком |
| `preprocess.json` | 3 КБ | точний eval-препроцесинг (розд. 2) |
| `calibration.json` | 2 КБ | Platt `a`, `b` по класах. `p = sigmoid(a·logit + b)` на сирих logits. Декодер звіту отримує некалібровану `sigmoid(logits)` |
| `thresholds.json` | 3 КБ | набори youden / f1 / spec90, активний f1, правило `is_detected`, правило No Finding (Support Devices не враховується), правило `level`, порядок сортування |
| `labels.json` | 2 КБ | 14 класів у порядку виходів, `name_uk`, `no_finding`, `devices`, 12 патологій |
| `input_guard.json` | 1.7 МБ | пороги якості, повідомлення, правило вердикту, параметри детектора проєкцій (`ViewDetector.params`: PCA 64 × 768, логістична голова), формули й типи |
| `triage.json` | 11 КБ | розд. 4 |
| `report_rules/report_rules.py` | 11 КБ | `detokenize`, `strip_comparisons`, rule-based розмітник, `postprocess_report`. **Автогенерується** з коду mediscan (`inspect.getsource`, коміт у шапці); тест звіряє поведінку з оригіналом |
| `bundle_runtime.py` | 23 КБ | еталонний інференс без mediscan: `Bundle.analyze()` ≡ `/api/analyze`, `Bundle.heatmap()` ≡ `/api/heatmap`, `Bundle.triage_decision()` |
| `model_card.json` | — | ран, дата, коміт репо (`9ef62f9`, робоче дерево з незакоміченими змінами цього етапу), md5 і розмір усіх файлів, метрики, розбіжності експорту, залізо, ліцензійна примітка |

**Grad-CAM — чому TorchScript, а не ONNX з аналітичним градієнтом.**
- Grad-CAM потребує `d logit_c / d features`. Градієнт рахується autograd-ом лише через голову
  (`head(features)`: avg-pool → LayerNorm → Linear), тож backbone повторно не проганяється.
- Карта ознак береться з того самого forward. Далі — та сама арифметика, що в pytorch_grad_cam 1.5.7: ваги — середнє
  градієнтів, ReLU, min-max, `cv2.resize` до 256, ще раз min-max.
- Аналітичний градієнт через LayerNorm на numpy теж можливий (ваги голови — 14×768 + LN). Проте це третя реалізація,
  яку довелося б окремо звіряти, а TorchScript-голова дає ту саму арифметику, що й PyTorch.

**Декодер — крок, а не весь greedy у TorchScript.**
- n-gram-заборона і зупинка на EOS — 15 рядків Python (`bundle_runtime.greedy_decode`). Так їх легко читати й
  переносити.
- Крок виконує той самий повний перерахунок префікса, що й `CustomMedicalCaptioner._batched_greedy`.
- На трьох знімках val слова збіглися з `captioner.generate`, різниця logits кроку — 0.0.

## 2. Препроцесинг: побітово як albumentations 2.0.8

`bundle_runtime.preprocess` — чистий numpy + OpenCV. На знімках MIMIC і на синтетиці різних розмірів (64×48 … 1201×977,
кольорові й сірі) він дає **побітово** той самий тензор, що й `get_transforms(is_train=False)`
(`tests/test_export_bundle.py`: 7 розмірів, кожен сірий і кольоровий). Деталі, на яких легко помилитися при перенесенні:
- **LongestMaxSize:** `new = max(1, round(h · 256/max(h,w)))` — це `round()` Python, тобто банківське округлення.
  `int()` (усічення) дає 170 замість 171 на знімку 300×200. У JS `Math.round` округлює x.5 інакше.
- **PadIfNeeded:** `top = int((256 − h)/2.0)`, решта — знизу; заповнення 0.
- **CLAHE:** лише канал L у LAB (`RGB2LAB` → `createCLAHE(2.0, (8, 8))` → `LAB2RGB`), а не сірий канал напряму.
- **Normalize:** LUT у float32: `(arange(256) − mean·255) · (1/(std·255))`, де обидва множники рахуються у float32.

У чистому venv з **OpenCV 5.0.0** (робоче середовище — 4.11.0) препроцесинг теж побітовий на всіх 12 еталонах.

## 3. Розбіжності експорту проти PyTorch

Під час експорту (CPU, 3 знімки val):

| | logits | features | pooled | інше |
|---|---|---|---|---|
| ONNX (onnxruntime 1.31.1, CPU) | 1.8e-6 | 8.4e-5 | 2.1e-6 | батч 2: logits 1.8e-6 |
| TorchScript (`classifier_cam.pt`) | 0 | 0 | 0 | `head(features)` проти моделі: 0 |
| Декодер (`nlp/decoder.pt`) | — | — | — | logits кроку: 0; слова = `captioner.generate` |

Проти еталону API на 12 входах (`scripts/bundle_smoke.py --golden`, максимум по входах):

| Середовище, бекенд | Δ препроцесинг | Δ logits | Δ ймовірності | Δ CAM | Δ ood_score | рішення / звіт / фільтри / попередження | JPEG heatmap побайтово |
|---|---|---|---|---|---|---|---|
| робоче (torch 2.12 nightly, OpenCV 4.11), ONNX | 0 | 2.9e-6 | 5.4e-7 | 1.0e-6 | 1.1e-6 | 12/12 | 10/12 |
| робоче, TorchScript | 0 | 0 | 6.0e-8 | 1.0e-6 | 0 | 12/12 | 10/12 |
| **чистий venv** (torch 2.15.0+cpu, OpenCV 5.0.0, numpy 2.5.4, onnxruntime 1.31.1), ONNX | 0 | 2.9e-6 | 5.4e-7 | 1.0e-6 | 1.1e-6 | 12/12 | 10/12 |
| **чистий venv**, TorchScript | 0 | 2.4e-7 | 1.2e-7 | 1.0e-6 | 0 | 12/12 | 10/12 |

- JPEG heatmap на 2 з 12 входів відрізняється побайтово: CAM різниться на ~1e-6, і на межі округлення до uint8 це змінює
  кілька пікселів. Сама маска CAM збігається в межах 1e-6, тож heatmap порівнювати за маскою (`cam_<id>.npy`), а не за
  байтами JPEG.
- TorchScript-файли, збережені torch 2.12 nightly, завантажуються в стабільному torch 2.15.
- Час у smoke не є бенчмарком: перший виклик включає ліниве завантаження моделей. `analyze` 5.6–6.9 с, heatmap 0.5–3.3 с.
  Швидкодія самої моделі — `benchmark_2026-11-02.json` (CPU ~50 мс на класифікацію).

## 4. Режим сортування (rule-out) — `triage.json`

- **Мітки.** Аномальний — будь-яка з 12 патологій = 1. Норма — No Finding = 1 і жодна патологія не 1 і не −1.
  Решта (лише невизначені) поза sens/spec.
- **Оцінка.** Обрано `score = 1 − P(No Finding)` (відкалібровано, як в API) за AUROC на val: 0.863 проти 0.833 у
  `max P(12 патологій)`. На test так само: 0.865 [0.842, 0.885] проти 0.836.
- **Застосування:** «можна відкласти», якщо `score < поріг`. Пороги підібрано на val: 0.7657 (чутливість 0.95) і 0.6062 (0.98).
- 95% CI — 1 000 bootstrap-ресемплів пацієнтів.

| Спліт, ціль | Чутливість | Специфічність | Відпущено (усі знімки) | NPV на датасеті | NPV 10% | NPV 30% | NPV 50% |
|---|---|---|---|---|---|---|---|
| val, 0.95 | 0.950 [0.942, 0.957] | 0.495 [0.440, 0.544] | 9.5% | 0.468 | 0.989 | 0.959 | 0.908 |
| val, 0.98 | 0.980 [0.975, 0.984] | 0.310 [0.269, 0.359] | 4.8% | 0.580 | 0.993 | 0.973 | 0.940 |
| test, 0.95 | 0.951 [0.943, 0.958] | 0.484 [0.431, 0.533] | 9.1% [8.1, 10.1] | 0.456 [0.406, 0.506] | 0.989 [0.987, 0.991] | 0.958 [0.950, 0.965] | 0.908 [0.891, 0.922] |
| test, 0.98 | 0.982 [0.978, 0.987] | 0.301 [0.253, 0.346] | 4.5% [3.8, 5.1] | 0.591 [0.520, 0.668] | 0.993 [0.992, 0.995] | 0.975 [0.968, 0.982] | 0.944 [0.929, 0.959] |

Чесна примітка (є і в `triage.json`):
- у MIMIC-спліті 92% знімків з мітками — аномальні (вибірка зміщена харвестом), тому NPV на самому датасеті низький, а
  відпускається лише 4.5–9% знімків;
- NPV для поширеності 10–50% пораховано формулою з sens/spec MIMIC, тобто з припущенням, що вони переносяться на іншу
  популяцію;
- це сортування черги, а не діагноз.

Розділ у `BE/docs/experiments.md` — 2n. Test-кеш логітів run_059 (від 29.10) у `model_card.json` дає test macro AUROC 14
класів **0.8104** (val 0.8121). Модель для цього не переоцінювалась; усі рішення — на val.

## 5. Еталонні відповіді (`BE/export/golden/`, 17 МБ, лише локально)

`mediscan export-golden` — TestClient поточного FastAPI-застосунку з налаштуваннями `configs/api.yaml` (f1, strip_comparisons,
report_consistency, gradcam, NLP), пристрій CPU. Входи:
- 10 знімків strict_val (`random_state` 2026): по одному з позитивними Pleural Effusion, Cardiomegaly, Edema, Pneumothorax,
  Atelectasis, Consolidation, Lung Lesion, Fracture і 2 «норми»;
- 2 синтетичні без даних пацієнтів: однотонне сіре 512×512 і градієнт з шумом, повернутий на 90°.

Для кожного входу зберігаються:
- `input.*`, `response.json` (повна відповідь `/api/analyze`);
- `preprocessed.npy`, `logits.npy`, `probs.npy`;
- `raw_report.txt` (звіт до фільтрів);
- `cam_<id>.npy` і `heatmap_<id>.jpg` для 2 класів (найімовірніша патологія + Pleural Effusion / Cardiomegaly);
- `manifest.json` (налаштування, версії, `/api/health`, рекомендовані допуски).

Тека в `.gitignore` (`BE/export/`) — це похідні знімків MIMIC (DUA).

**Захист входу на синтетиці (поведінка поточного API, у пакеті відтворена як є):**
- однотонне сіре 512×512: `low_contrast` + `blurry` (обидва warning), `ood_score` 0.196, `unreliable = false`, звіт на 144
  символи, нічого не виявлено;
- шум на градієнті: жодного попередження, `ood_score` 0.18, виявлено Support Devices, Pleural Effusion, Atelectasis;
- синтетичний «рентген» з еліпсів у `bundle_smoke.py`: `unusual_image` (severe), `ood_score` 1.0, `unreliable = true`.

Тобто детектор ловить «не рентген, схожий на рентген», але пропускає вироджені входи. Пропозиція для нового сервісу (зміна
поведінки, тож окремим кроком і з новими еталонами): робити `unreliable` при `low_contrast` + `blurry` разом або при
`std < 5`. Шум без структури варто ловити окремою евристикою.

## 6. Перевірки

- `pytest` (CPU): 15 нових тестів у `tests/test_export_bundle.py`, повний набір — розд. 7.
- `ruff check .` — чисто; нові файли відформатовані `ruff format`.
- `bundle_smoke.py` у тимчасовому чистому venv `BE/export/_smoke_venv/` (Python 3.12.10; numpy 2.5.4,
  opencv-python-headless 5.0.0.93, onnxruntime 1.31.1, torch 2.15.0+cpu + їхні залежності) — OK з обома бекендами.
  `mediscan` не імпортувався (скрипт це перевіряє), md5 усіх файлів збігаються з `model_card.json`. Venv після
  перевірки видалено.
- TorchScript у nightly torch 2.12 позначено як deprecated (попередження `torch.jit.*`). Працює, але в довгій перспективі
  крок декодера і `head` варто перенести на `torch.export` / ONNX. Класифікатору це не потрібно: є ONNX.

## 7. Команди

```powershell
cd BE
mediscan export-app                                   # -> export/app_bundle/ (CPU; стара тека перезаписується)
mediscan export-golden                                # -> export/golden/ (CPU; лише локально)
python scripts/bundle_smoke.py --bundle export/app_bundle --golden export/golden                       # ONNX
python scripts/bundle_smoke.py --bundle export/app_bundle --golden export/golden --backend torchscript
# чистий venv (як перевірялось):
py -3.12 -m venv export/_smoke_venv
export/_smoke_venv/Scripts/python -m pip install numpy opencv-python-headless onnxruntime
export/_smoke_venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
export/_smoke_venv/Scripts/python -I -X utf8 scripts/bundle_smoke.py --bundle export/app_bundle --golden export/golden
pytest tests/test_export_bundle.py ; ruff check .
```

Нові й змінені файли (нічого не закомічено):
- нові: `BE/src/mediscan/export/` (`bundle.py`, `golden.py`, `triage.py`, `rules_gen.py`, `standalone/bundle_runtime.py`),
  `BE/scripts/bundle_smoke.py`, `BE/tests/test_export_bundle.py`, цей звіт;
- змінені: `BE/src/mediscan/cli.py` (команди `export-app`, `export-golden`), `BE/.gitignore` (`/export/`),
  `BE/README.md` (розділ 5b, команди; виправлено застаріле речення про те, що B1-both не промоутнуто), `BE/docs/experiments.md` (розділ 2n).
