# Етап 2: декодери звітів B0–B4 (03.11.2026)

Завдання — `docs/tasks/2026-11-02_stage2_nlp_decoders.md`. Нічна черга `BE/scripts/night/2026-11-02_stage2_queue.py`,
лог `BE/logs/night_20261102.log`. Доробки 03.11 (bootstrap, B1-both, Qwen +3, MedGemma) — черга
`BE/scripts/night/2026-11-03_stage2b_queue.py`, лог `BE/logs/queue_20261103.log`, усі кроки ok. Нічого не промоутнуто й не закомічено.
**Test (одноразовий прогін `--final` з дозволу автора, 03.11 вечір)** — черга `BE/scripts/night/2026-11-03_test_final_queue.py`,
лог `BE/logs/queue_20261103_test.log`, усі кроки ok (1 год 39 хв). Розд. 2d і test-колонки в розд. 5; більше test не чіпаємо.

**Test коротко (strict_test, 2 842 пари FINDINGS / 4 840 F+I; розд. 2d).**
- Числа на test близькі до val (±0.01): перенавчання на val немає.
- **B1 − B0 на test слабше, ніж на val:** значуща лише macro-F1-14 +0.013 [+0.001, +0.025]; micro-F1-14 −0.005 [−0.017, +0.007],
  micro-5 / macro-5 — у межах похибки; RadGraph краще в B0 (−0.010). Чесно: B0 і B1 клінічно майже рівні, B1 трохи краще
  покриває рідкісні класи.
- **B1-both − B0 старий (модель API), режим both — відтворюється:** micro-14 +0.010 [+0.001, +0.019], macro-14 +0.013
  [+0.003, +0.022], RadGraph +0.004 (на межі); на 5 класах −0.010, незначуще. Рекомендація промоушну B1-both лишається.
- **MedGemma-4B zero-shot на `strict_test ∩ official_test` (65 пар, 26 пацієнтів):** CheXbert micro-14 0.349 проти 0.488–0.521
  у B0 / B1 / B1-both; парний Δ значущий проти всіх трьох за всіма CheXbert F1 і RadGraph. «Норма» у 21 з 65 звітів (референс — 2).

**Коротко (val).**
- Найкраща клінічна якість — у **B1 (Transformer-декодер)**: CheXbert micro-F1-14 0.455, macro-14 0.356, micro-5 0.530.
- Найкращі RadGraph, BLEU-4 і ROUGE-L — у **B0 (LSTM + увага)**: 0.226, 0.088, 0.266.
- Різниця між B0 і B1 мала (~0.01–0.03). Обидва генерують звіт за 40–150 мс на GPU.
- Малі LLM з LoRA (B2: SmolLM2-360M, Qwen2.5-0.5B) клінічно не кращі (CheXbert micro-14 0.38 / 0.43), а повільніші у 8–40 разів.
- SmolVLM-256M (B3) без нашого CV-енкодера клінічно майже не працює: CheXbert micro-14 0.13.
- **Парний bootstrap B1 − B0** (розд. 2a): macro-F1-14 +0.028 [+0.016, +0.040] і macro-F1-5 +0.035 значущі за обох
  трактувань невизначених міток; micro-F1-14 +0.012 [+0.000, +0.024] — на межі; RadGraph значуще кращий у B0 (−0.016).
- **B1-both** (F+I, для застосунку, розд. 2b) значуще кращий за поточну модель API: CheXbert micro-14 +0.017 [+0.009, +0.025],
  macro-14 +0.022, RadGraph +0.005; на 5 основних класах різниця в межах похибки. Кандидат на промоушн.
- **Qwen +3 епохи:** val loss 1.503 → 1.454, CheXbert micro-14 0.428 → 0.438, але все ще гірше за B1 (розд. 2c).
- **B4 MedGemma-4B zero-shot** (доступ з'явився 03.11; лише 31 пара official_test): CheXbert micro-14 0.367, RadGraph 0.188,
  5 с на звіт. У 13 з 31 звітів пише «норму»; клінічно гірша за наші декодери на 0.09–0.11 (розд. 5). llava-rad не ставили.

## 1. Протокол

- **Ціль генерації:** секція FINDINGS (`--section findings`), як у LLaVA-Rad.
  - Усі варіанти B0–B3 навчались на одних і тих самих 23 919 парах `strict_train` з FINDINGS.
  - «B0 старий» навчався на FINDINGS + IMPRESSION; він лишається для порівняння.
- **Енкодер:** CV-чемпіон run_059 (ConvNeXt-S), заморожений. Виняток — B3, де працює власний візуальний енкодер SmolVLM.
- **Оцінка:**
  - повний strict_val з FINDINGS — 2 942 пари;
  - `strict_val ∩ official_test` — 31 пара. Це єдиний набір, якого не бачили сторонні VLM, але CI на ньому дуже широкий.
  - Вибір моделей і всі рішення — лише на val. **Test — один прогін `--final` після всіх рішень** (дозвіл автора 03.11, розд. 2d):
    strict_test FINDINGS — 2 842 пари (1 699 пацієнтів), F+I — 4 840 (2 169), `strict_test ∩ official_test` з FINDINGS — 65 пар (26 пацієнтів).
    На test оцінено B0, B1, Qwen +3, B1-both, B0 старий і MedGemma; SmolLM2, Qwen (3 еп.) і SmolVLM — ні (відкинуті на val).
- **Метрики:**
  - CheXbert F1: власний батчевий лейблер з вагами `StanfordAIMI/RRG_scorers`. Основне значення — «невизначене = позитив», у дужках — «невизначене = негатив».
  - RadGraph F1 — рівень partial.
  - BLEU-4, ROUGE-L.
  - BERTScore F1 (distilroberta-base, без rescale).
  - Частка звітів, що суперечать класифікатору: порогова схема f1 run_059, rule-based розмітник.
- **Декодування:** greedy, `max_len` 160. no-repeat-ngram: 3 для B0/B1, 6 для LLM/VLM.
- **Швидкодія** (`mediscan benchmark --nlp-runs`, `docs/reports/benchmark_nlp_2026-11-03.json`):
  - RTX 5070 Laptop, batch 1, 20 знімків, медіана; драйвер 617.42.
  - Вхід — тензор після препроцесингу (для B3 — RGB). Час CV-енкодера входить, бо енкодер є частиною генерації.

## 2. Якість (val, FINDINGS, 2 942 пари)

| Варіант | CheXbert micro-14 | macro-14 | micro-5 | macro-5 | RadGraph | BLEU-4 | ROUGE-L | BERTScore | Суперечить CV | CheXbert micro-14 після фільтра |
|---|---|---|---|---|---|---|---|---|---|---|
| B0 старий (LSTM+увага, F+I) | 0.444 (0.452) | 0.341 | 0.518 | 0.465 | 0.211 | 0.084 | 0.255 | 0.901 | — | — |
| **B0** LSTM + увага | 0.443 (0.457) | 0.328 | 0.503 | 0.435 | **0.226** | 0.088 | 0.266 | 0.904 | 19.4% | 0.434 |
| **B1** Transformer (4 шари) | **0.455** (0.454) | **0.356** | **0.530** | **0.469** | 0.210 | 0.078 | 0.257 | 0.902 | **17.9%** | **0.447** |
| B2 SmolLM2-360M + LoRA | 0.378 (0.387) | 0.249 | 0.417 | 0.329 | 0.222 | **0.090** | **0.269** | 0.901 | 18.4% | 0.371 |
| B2 Qwen2.5-0.5B + LoRA | 0.428 (0.439) | 0.322 | 0.496 | 0.422 | 0.222 | 0.071 | 0.260 | **0.906** | 19.8% | 0.402 |
| B3 SmolVLM-256M + LoRA | 0.134 (0.151) | 0.069 | 0.034 | 0.027 | 0.191 | 0.073 | 0.236 | 0.895 | 10.2% | 0.130 |
| **B1-both** (Transformer, F+I; гіпотеза — весь F+I текст) | 0.456 (0.466) | 0.364 | 0.508 | 0.454 | 0.212 | 0.088 | 0.256 | 0.901 | 23.3% | 0.446 |
| B2 Qwen2.5-0.5B, +3 епохи | 0.438 (0.448) | 0.335 | 0.499 | 0.424 | 0.222 | 0.073 | 0.262 | 0.905 | 17.1% | 0.416 |
| B4 MedGemma-4B-it, zero-shot | лише official_test (див. нижче і розд. 5) | | | | | | | | | |

`strict_val ∩ official_test` (31 пара; на такому обсязі різниця < 0.05 нічого не означає):

| Варіант | CheXbert micro-14 | macro-14 | micro-5 | macro-5 | RadGraph | BLEU-4 | ROUGE-L | BERTScore |
|---|---|---|---|---|---|---|---|---|
| B0 старий (F+I) | 0.473 | 0.311 | 0.524 | 0.468 | 0.192 | 0.086 | 0.261 | 0.898 |
| B0 | 0.448 | 0.293 | 0.532 | 0.416 | 0.206 | 0.096 | 0.269 | 0.903 |
| B1 | 0.477 | 0.333 | 0.578 | 0.532 | 0.215 | 0.076 | 0.255 | 0.899 |
| B2 SmolLM2 | 0.422 | 0.264 | 0.405 | 0.287 | 0.183 | 0.088 | 0.257 | 0.892 |
| B2 Qwen | 0.460 | 0.320 | 0.549 | 0.491 | 0.222 | 0.077 | 0.266 | 0.904 |
| B3 SmolVLM | 0.125 | 0.054 | 0.038 | 0.025 | 0.160 | 0.054 | 0.211 | 0.885 |
| B1-both (F+I) | 0.475 | 0.335 | 0.549 | 0.485 | 0.190 | 0.099 | 0.260 | 0.900 |
| B2 Qwen +3 еп. | 0.459 | 0.308 | 0.506 | 0.390 | 0.212 | 0.078 | 0.262 | 0.902 |
| B4 MedGemma-4B zero-shot | 0.367 | 0.221 | 0.353 | 0.247 | 0.188 | 0.062 | 0.229 | 0.898 |

Фільтр узгодженості (`api.report_consistency`) у всіх варіантах зводить суперечності з CV до 0%. Ціна — 0.004–0.026 CheXbert micro-14: фільтр прибирає речення, тож падає recall.

Як читати:
- **B0 → B1.** Transformer краще називає патології: macro-14 +0.028, micro-5 +0.027, per-class F1 Atelectasis 0.39 → 0.48, No Finding 0.29 → 0.40. Проте він рідше повторює дослівні фрази референсу: BLEU-4 −0.010, RadGraph −0.016. Парний bootstrap — розд. 2a: перевага за macro-F1 значуща, за micro-F1-14 — на межі.
- **B0 на FINDINGS ≈ B0 старий.** Навчання лише на FINDINGS дало +0.015 RadGraph і +0.011 ROUGE-L, CheXbert micro не змінився. Зайвий текст IMPRESSION при findings-оцінці штрафував мало.
- **B2 (LLM).** Модель 0.4–0.5 млрд параметрів з LoRA (4.5–5.9 млн навчуваних) і префіксом із 65 візуальних токенів пише граматично гладкіше (найвищі BLEU / ROUGE / BERTScore), але гірше переносить зміст знімка.
  - SmolLM2 майже не згадує Atelectasis (F1 0.09), Consolidation (0.02), Lung Opacity (0.06), Pneumonia (0.004).
  - Qwen ближчий до B0, але не кращий.
  - Обидві моделі зупинились на 3-й епосі з ще спадним val loss. Для Qwen додали ще 3 епохи — розд. 2c: приріст значущий, але малий, і до B1 Qwen не дотягнув.
- **B3 (SmolVLM без нашого енкодера).** LoRA лише на текстовій частині, візуальний енкодер заморожений, 2 епохи по ~60 хв. Модель збивається на шаблон «lungs are clear, no effusion or pneumothorax» або на опис трубок і катетерів.
  - Звідси низька частка суперечностей: про патології вона мовчить.
  - Загальний візуальний енкодер SmolVLM без донавчання не розрізняє патологій CXR. Наш CV-енкодер — головна причина, чому B0–B2 працюють.

## 2a. Парний bootstrap по пацієнтах (доробка 03.11, день)

`mediscan eval-nlp` тепер поруч з `nlp_metrics*.json` пише `nlp_samples*.csv.gz` (у `runs/`, не комітиться).
У ньому для кожного знімка:
- згенерований текст;
- коди CheXbert гіпотези й референсу;
- поприкладні RadGraph і BERTScore.

`mediscan compare-nlp A B [--samples …]` (`evaluation/report_compare.py`) рахує парний bootstrap:
- ресемплюються пацієнти, з тими самими індексами для обох моделей;
- 2 000 ресемплів, seed 42;
- micro/macro F1 рахуються з сум TP/FP/FN, як у sklearn;
- p — одностороннє, частка ресемплів з Δ ≤ 0.

Результати лежать у `BE/runs/_compare_nlp/*.json`. Повторна оцінка B0 і B1 дала ті самі числа до 4-го знака, тобто eval детермінований.

**B1 (Transformer) − B0 (LSTM + увага), strict_val FINDINGS, 2 942 знімки, 1 716 пацієнтів:**

| Метрика | B1 | B0 | Δ (95% CI) | p | Δ, якщо невизначене = негатив |
|---|---|---|---|---|---|
| CheXbert micro-F1-14 | 0.455 | 0.443 | **+0.012** [+0.000, +0.024] | 0.024 | −0.003 [−0.016, +0.009] |
| CheXbert macro-F1-14 | 0.356 | 0.328 | **+0.028** [+0.016, +0.040] | <0.001 | **+0.022** [+0.010, +0.035] |
| CheXbert micro-F1-5 | 0.530 | 0.503 | **+0.027** [+0.011, +0.042] | 0.001 | +0.001 [−0.017, +0.019] |
| CheXbert macro-F1-5 | 0.469 | 0.435 | **+0.035** [+0.017, +0.053] | <0.001 | **+0.033** [+0.012, +0.053] |
| RadGraph F1 partial | 0.210 | 0.226 | **−0.016** [−0.021, −0.011] | — | (не залежить) |
| RadGraph F1 simple / complete | 0.230 / 0.160 | 0.245 / 0.171 | −0.016 / −0.011, CI < 0 | — | |
| BERTScore F1 | 0.902 | 0.904 | −0.002 [−0.003, −0.001] | — | |

Висновок для диплома:
- **macro-F1 (14 і 5 класів) у B1 статистично краща за обох трактувань невизначених міток.** Transformer краще покриває рідкісні класи.
- **micro-F1-14 краща лише на межі** (нижня межа CI ≈ 0) і лише тоді, коли невизначене вважається позитивом. Формулювати слід так: «B1 значуще кращий за macro-F1, за micro-F1 різниця в межах похибки».
- **RadGraph і BERTScore значуще кращі в B0.** Це текстові, а не клінічні метрики: B0 частіше повторює дослівні формулювання.

## 2b. Повний звіт (FINDINGS + IMPRESSION) для застосунку

API і FE показують FINDINGS + IMPRESSION. Тому B1 перенавчено з `--section both`:
- ран `nlp_20261103_113544_convnext_small_transformer`;
- ті самі гіперпараметри, що й у B1;
- 40 819 пар train, словник 5 260;
- early stop на 21-й епосі, найкраща — 17-та;
- тривалість 53 хв.

Порівняння — з поточною моделлю API, «B0 старим» (`nlp_20261029_163514`, LSTM + увага, F+I).

**Режим both** (референс — повний звіт, strict_val, 4 997 знімків, 2 173 пацієнти):

| Метрика | B1-both | B0 старий (API) | Δ (95% CI) | p |
|---|---|---|---|---|
| CheXbert micro-F1-14 | **0.479** | 0.462 | **+0.017** [+0.009, +0.025] | <0.001 |
| CheXbert macro-F1-14 | **0.362** | 0.340 | **+0.022** [+0.012, +0.032] | <0.001 |
| CheXbert micro-F1-5 | 0.518 | 0.527 | −0.009 [−0.021, +0.003] | 0.92 |
| CheXbert macro-F1-5 | 0.460 | 0.472 | −0.011 [−0.024, +0.002] | 0.95 |
| RadGraph F1 partial | **0.206** | 0.202 | **+0.005** [+0.001, +0.008] | 0.003 |
| BERTScore F1 | 0.897 | 0.897 | −0.000 [−0.001, +0.000] | — |
| BLEU-4 / ROUGE-L | 0.070 / 0.244 | 0.066 / 0.243 | — | — |
| Суперечить CV (до фільтра → після) | 23.4% → 0% | 21.7% → 0% | | |
| CheXbert micro-14 після фільтра узгодженості | 0.466 | 0.449 | | |

Якщо невизначене вважати негативом, висновки ті самі: micro-14 +0.019 [+0.010, +0.027], macro-14 +0.024 [+0.014, +0.034],
різниця на 5 класах незначуща.

**Режим findings** (той самий B1-both, референс FINDINGS; гіпотеза — весь згенерований F+I текст, як для «B0 старого»):
- проти B1 (лише FINDINGS): micro-14 0.456 проти 0.455, Δ +0.001 [−0.010, +0.013]; macro-14 +0.008 [−0.004, +0.021];
- micro-5 −0.022 [−0.038, −0.006] — значущо гірше;
- RadGraph partial +0.003 [−0.002, +0.008];
- `strict_val ∩ official_test` (31 пара): micro-14 0.475, macro-14 0.335, micro-5 0.549, RadGraph 0.190.

Висновок:
- B1-both значуще кращий за поточну модель API за micro/macro-F1-14 і RadGraph.
- На 5 основних класах різниця в межах похибки.
- Навчання на повному звіті майже не погіршує FINDINGS-частину. Виняток — micro-F1-5 (−0.02), бо IMPRESSION додає узагальнені формулювання.
- Тому для застосунку B1-both — пряма заміна поточної моделі. Промоушн за автором (розд. 7).

## 2c. B2 Qwen2.5-0.5B: ще 3 епохи

Ран `nlp_20261103_132803_llm_qwen2.5-0.5b_findings`:
- продовжено з `nlp_20261103_043752` через новий прапорець `train-nlp --init-from`: завантажуються LoRA і проєктор префікса, перевіряються base_model / section / енкодер / r;
- новий цикл warmup + cosine з LR 1e-4 (перший ран — 2e-4);
- ті самі bs 8 × grad-accum 4, `--val-limit 1000`;
- 3 епохи по ~15 хв.

| | Перші 3 епохи | +3 епохи |
|---|---|---|
| val loss (1 000 пар) | 1.503 | 1.486 → 1.460 → **1.454** (ще спадає, але повільно) |
| CheXbert micro-14 / macro-14 | 0.428 / 0.322 | 0.438 / 0.335 |
| micro-5 / macro-5 | 0.496 / 0.422 | 0.499 / 0.424 |
| RadGraph / BERTScore | 0.222 / 0.906 | 0.222 / 0.905 |
| Суперечить CV | 19.8% | 17.1% |
| official_test (31): micro-14 | 0.460 | 0.459 |

Парний bootstrap «Qwen +3 − Qwen» (2 942 знімки, 1 716 пацієнтів):
- micro-14 +0.010 [+0.001, +0.019];
- macro-14 +0.013 [+0.003, +0.023];
- micro-5 / macro-5 / RadGraph — без різниці.

Якщо невизначене вважати негативом, обидва CI зачіпають 0.

Парний bootstrap «Qwen +3 − B1»:
- CheXbert micro-14 −0.017 [−0.028, −0.006], macro-5 −0.045 [−0.063, −0.028] — значуще гірше;
- RadGraph partial +0.012 [+0.007, +0.017], BERTScore +0.004 — значуще краще.

Висновок:
- Ще 3 епохи дали ~+0.01 CheXbert.
- Qwen лишається клінічно гіршим за B1, хоча текстово ближчий до референсу.
- До B1 лишається −0.017 micro-14, тобто ще кілька таких циклів по ~45 хв. Приріст з кожною епохою меншає, тож гарантії, що Qwen наздожене B1, немає. Продовжувати недоцільно.

## 2d. Test: одноразова фінальна оцінка (03.11, `--final`)

Протокол той самий, що на val: greedy, `max_len` 160, CheXbert / RadGraph / BERTScore на CPU (`--lit-device cpu`),
фільтр узгодженості — рівні run_059 з `predictions_test.npz` (пороги f1 / spec90, підібрані на val). Генерація на GPU, один процес.
Поприкладні метрики — `BE/runs/<ран>/nlp_samples*_test.csv.gz`, bootstrap — `BE/runs/_compare_nlp/*_test.json` (2 000 ресемплів
по пацієнтах, seed 42). Не комітиться (MIMIC DUA).

**FINDINGS, strict_test (2 842 пари, 1 699 пацієнтів); у клітинках val → test:**

| Варіант | CheXbert micro-14 | macro-14 | micro-5 | macro-5 | RadGraph | BLEU-4 | ROUGE-L | BERTScore | Суперечить CV | micro-14 після фільтра |
|---|---|---|---|---|---|---|---|---|---|---|
| **B0** LSTM + увага | 0.443 → **0.449** (0.460) | 0.328 → 0.339 | 0.503 → 0.513 | 0.435 → 0.447 | 0.226 → **0.226** | 0.088 → 0.085 | 0.266 → 0.263 | 0.904 → 0.904 | 19.4% → 19.1% | 0.434 → 0.440 |
| **B1** Transformer | 0.455 → 0.444 (0.446) | 0.356 → 0.352 | 0.530 → **0.515** | 0.469 → **0.458** | 0.210 → 0.216 | 0.078 → 0.079 | 0.257 → 0.261 | 0.902 → 0.903 | 17.9% → 17.3% | 0.447 → 0.430 |
| B2 Qwen +3 еп. | 0.438 → 0.427 (0.444) | 0.335 → 0.329 | 0.499 → 0.478 | 0.424 → 0.410 | 0.222 → **0.226** | 0.073 → 0.071 | 0.262 → 0.261 | 0.905 → **0.906** | 17.1% → **16.6%** | 0.416 → 0.409 |
| B1-both (F+I; гіпотеза — весь текст) | 0.456 → **0.455** (0.462) | 0.364 → **0.362** | 0.508 → 0.504 | 0.454 → 0.450 | 0.212 → 0.215 | 0.088 → **0.087** | 0.256 → 0.257 | 0.901 → 0.901 | 23.3% → 24.6% | 0.446 → **0.441** |

У дужках — test micro-14 за «невизначене = негатив». Фільтр узгодженості на test, як і на val, зводить суперечності до 0%.

**FINDINGS + IMPRESSION, strict_test (4 840 знімків, 2 169 пацієнтів), val → test:**

| Варіант | CheXbert micro-14 | macro-14 | micro-5 | macro-5 | RadGraph | BLEU-4 / ROUGE-L | BERTScore | Суперечить CV | micro-14 після фільтра |
|---|---|---|---|---|---|---|---|---|---|
| B0 старий (модель API) | 0.462 → 0.465 (0.474) | 0.340 → 0.345 | 0.527 → **0.523** | 0.472 → **0.466** | 0.202 → 0.204 | 0.066 / 0.243 → 0.066 / 0.244 | 0.897 → 0.897 | 21.7% → **20.4%** | 0.449 → 0.449 |
| **B1-both** | 0.479 → **0.475** (0.483) | 0.362 → **0.357** | 0.518 → 0.514 | 0.460 → 0.456 | 0.206 → **0.207** | 0.070 / 0.244 → 0.069 / 0.244 | 0.897 → 0.896 | 23.4% → 24.4% | 0.466 → **0.459** |

**Парний bootstrap на test** (Δ = A − B, 95% CI; p — частка ресемплів з Δ ≤ 0):

| Порівняння | n (знімків / пацієнтів) | micro-F1-14 | macro-F1-14 | micro-F1-5 | macro-F1-5 | RadGraph partial | BERTScore |
|---|---|---|---|---|---|---|---|
| B1 − B0 (FINDINGS) | 2 842 / 1 699 | −0.005 [−0.017, +0.007] | **+0.013** [+0.001, +0.025], p 0.017 | +0.002 [−0.014, +0.020] | +0.012 [−0.007, +0.031] | **−0.010** [−0.015, −0.005] | −0.001 [−0.002, −0.000] |
| … невизначене = негатив | | **−0.014** [−0.027, −0.001] | +0.012 [−0.001, +0.025] | −0.011 [−0.031, +0.009] | +0.013 [−0.011, +0.036] | | |
| B1-both − B0 старий (both) | 4 840 / 2 169 | **+0.010** [+0.001, +0.019], p 0.016 | **+0.013** [+0.003, +0.022], p 0.004 | −0.010 [−0.023, +0.003] | −0.010 [−0.024, +0.004] | +0.004 [−0.000, +0.007], p 0.027 | −0.000 [−0.001, +0.000] |
| … невизначене = негатив | | +0.009 [−0.000, +0.018], p 0.031 | +0.007 [−0.004, +0.018] | −0.011 [−0.025, +0.004] | −0.010 [−0.026, +0.006] | | |
| B1-both − B1 (FINDINGS) | 2 842 / 1 699 | +0.011 [+0.000, +0.024], p 0.023 | +0.011 [−0.002, +0.024] | −0.011 [−0.027, +0.005] | −0.008 [−0.026, +0.010] | −0.001 [−0.005, +0.004] | **−0.002** [−0.002, −0.001] |
| Qwen +3 − B0 (FINDINGS) | 2 842 / 1 699 | **−0.021** [−0.033, −0.009] | −0.010 [−0.023, +0.002] | **−0.036** [−0.051, −0.018] | **−0.036** [−0.054, −0.017] | −0.000 [−0.005, +0.004] | **+0.002** [+0.001, +0.003] |

Висновки з test:
- **Перенавчання на val немає:** абсолютні значення на test відрізняються від val на ≤ 0.015 в обидва боки.
- **B1 проти B0 — висновок val відтворився лише частково.** Значуща лише macro-F1-14 (+0.013, нижня межа CI +0.001). Перевага
  за micro-5 / macro-5 (+0.027 / +0.035 на val) на test зникла, а за «невизначене = негатив» micro-14 значуще кращий у B0.
  RadGraph і BERTScore, як і на val, кращі в B0. Формулювання для диплома: «B0 і B1 клінічно майже рівноцінні; B1 трохи
  краще покриває рідкісні класи (macro-F1-14), B0 ближчий до тексту референсу (RadGraph) і в 3.7 рази швидший».
- **B1-both проти моделі API відтворився:** micro-14 і macro-14 значуще кращі (Δ на третину менші, ніж на val), RadGraph — на межі,
  5 основних класів — без різниці. Висновок розд. 2b і рекомендація (розд. 7) лишаються.
- **Qwen +3** на test значуще гірший за B0 за CheXbert micro-14 і обома F1-5; текстові метрики — на рівні або трохи кращі.

## 3. Швидкодія і ресурси

| Варіант | Параметри (всього / навч.) | Свої ваги | Базова модель на диску | Генерація 1 звіту, GPU, медіана (p95) | Слів/звіт | Пік VRAM: інференс / тренування | Тренування |
|---|---|---|---|---|---|---|---|
| B0 старий | 58.2 M / 8.7 M | 222 MB (з енкодером) | — | 31 мс (53) | 49 | 0.28 GB / — | 1 год 36 хв |
| **B0** | 56.9 M / 7.4 M | 217 MB (з енкодером) | — | **39 мс** (114) | 56 | **0.27 GB** / — | 56 хв (20 еп., кеш ознак) |
| **B1** | 71.3 M / 21.8 M | 272 MB (з енкодером) | — | 144 мс (227) | 46 | 0.32 GB / — | 26 хв (19 еп., early stop) |
| B2 SmolLM2-360M | 414 M / 5.9 M | 23 MB (LoRA + префікс) | 0.69 GB | 1 596 мс (3 254) | 49 | 0.95 GB / 2.6 GB | 47 хв (3 еп.) |
| B2 Qwen2.5-0.5B | 546 M / 4.5 M | 17 MB | 0.95 GB | 1 240 мс (1 773) | 40 | 1.20 GB / 5.9 GB | 45 хв (3 еп.) |
| B3 SmolVLM-256M | 258 M / 1.8 M | 7 MB (LoRA) | 0.49 GB | 1 175 мс (2 012) | 38 | 0.56 GB / 2.5 GB | 2 год 01 хв (2 еп.) |
| **B1-both** (F+I) | 73.0 M / 23.6 M | 279 MB (з енкодером) | — | 149 мс (214) | 50 | 0.33 GB / — | 53 хв (21 еп., early stop) |
| B2 Qwen +3 еп. | 546 M / 4.5 M | 17 MB | 0.95 GB | 1 286 мс (1 652) | 38 | 1.20 GB / 5.9 GB | 45 + 45 хв (3 + 3 еп.) |
| B4 MedGemma-4B-it, 4-біт | ~4.3 B / 0 | — | 8.1 GB (bf16, квантується при завантаженні) | 4 998 мс (10 531) | 63 | 3.4 GB / — | — (zero-shot) |

- Параметри B0–B2 включають заморожений CV-енкодер run_059: 49.5 M, той самий, що й у класифікатора API. У застосунку він уже завантажений, тож додатково B0 займає ~8 M параметрів, а B1 — ~22 M.
- Для LLM «свої ваги» — це лише LoRA і префікс. Базову модель (bf16) треба мати окремо: кеш HF або локальна копія.
- Час — генерація батчем 1 разом з енкодером. Batch-час з eval-nlp (на звіт, батчами 16–64): B0 38 мс, B1 42 мс, SmolLM2 286 мс, Qwen 134 мс, SmolVLM 775 мс.
- Пік VRAM тренування B0/B1 не записувався: обидва вчаться на кешованих ознаках, менше 1 GB.
- B1-both, Qwen +3 і MedGemma заміряно окремо (`docs/reports/benchmark_nlp_2026-11-03b.json`), за тим самим протоколом.
- MedGemma: `benchmark` показує 2.49 B параметрів, бо bitsandbytes пакує по два 4-бітні значення в один елемент; справжній розмір ~4.3 B. Вхід — RGB-знімок, CV-енкодер не потрібен.

## 4. П'ять прикладів генерації (ті самі знімки val)

Знімки обрано за мітками CheXpert з CSV (`random_state=7`, скрипт — `runs/_stage2/examples.json`, не комітиться). Нижче лише
згенеровані тексти. Референсні звіти, ідентифікатори знімків і самі знімки не наводяться (MIMIC DUA). «___» — маркер
деідентифікації, який моделі вивчили з корпусу.

**Приклад 1.** Референс: No Finding (14 слів).
- B0: «As compared to the previous radiograph, the patient has received a right internal jugular vein catheter… Unchanged moderate cardiomegaly with signs of mild-to-moderate pulmonary edema. No evidence of pneumonia. No pleural effusions. No pneumothorax.»
- B1: «There is a new right lower lobe consolidation with a small right pleural effusion. There is no pneumothorax. The cardiac silhouette is enlarged but stable…»
- B2 SmolLM2: «…the patient has received a right-sided chest tube… The lung volumes are low. The pulmonary vascular congestion is constant. The right lung is clear. No pleural effusion or pneumothorax.»
- B2 Qwen: «…The lung volumes are low and the cardiac silhouette is moderately enlarged. There is a moderate right pleural effusion with adjacent atelectasis. No pneumothorax.»
- B3 SmolVLM: «The lungs are clear. There is no pleural effusion or pneumothorax. The cardiomediastinal silhouette is normal. The mediastinal and hilar contours are normal.»
- Підсумок: правильну норму дав лише B3, бо в нього це шаблон. Решта вигадала патологію; фільтр узгодженості з CV частину цих речень прибрав би.

**Приклад 2.** Референс: Edema, Lung Opacity, Pleural Effusion; невизначені Atelectasis, Pneumonia.
- B0: «Single portable view of the chest. There is moderate cardiomegaly. There are bilateral pleural effusions, left greater than right… There appears to be a left retrocardiac opacity. There has been interval placement of a right chest wall pacer…»
- B1: «Portable AP upright chest radiograph provided. A left chest pacer is again noted… The heart is moderately enlarged. There is mild pulmonary edema. There are small bilateral pleural effusions. No pneumothorax…»
- B2 SmolLM2: «The patient is status post median sternotomy and cabg. The patient is status post aortic valve replacement. The patient is statuspost left-sided picc line…» — зациклилось на «The patient is status…».
- B2 Qwen: «The patient is status post median sternotomy and cabg. A left-sided pacemaker with 3 leads… There is mild cardiomegaly, unchanged… There is a small right pleural effusion.»
- B3 SmolVLM: «…the patient has received a right-sided chest tube… right internal jugular vein catheter… endotracheal tube. The tip of the endotracheal tube is in the right atria…» — анатомічно неможливе.
- Підсумок: B1 назвав набряк і випіт, B0 — випіт і затемнення.

**Приклад 3.** Референс: Cardiomegaly, Edema, Lung Opacity, Pleural Effusion, Support Devices.
- B0: «In comparison with the study of ___, the monitoring and support devices remain in place. Continued enlargement of the cardiac silhouette with some elevation of pulmonary venous pressure. Bilateral pleural effusions with compressive atelectasis at the bases are unchanged.»
- B1: «…the monitoring and support devices remain in place. Continued enlargement of the cardiac silhouette with some elevation of pulmonary venous pressure. Opacification at the left base is consistent with volume loss in the lower lobe and pleural effusion…»
- B2 SmolLM2: «…the patient has received a nasogastric tube… The patient is intubated. The patient is status post median sternotomy and cabg… The left lung is clear. The right lung is clear…»
- B2 Qwen: «…The monitoring and support devices are constant in position. Unchanged appearance of the cardiac silhouette with moderate cardiomegaly. No evidence of pneumonia or other acute lung changes.»
- B3 SmolVLM: той самий шаблон про трубки, що й у прикладі 2.
- Підсумок: B0 і B1 майже повністю збіглися з мітками.

**Приклад 4.** Референс: Atelectasis, Cardiomegaly, Pleural Effusion, Pneumothorax.
- B0: «There is a moderate right pleural effusion with adjacent atelectasis, underlying consolidation cannot be excluded. The right lung is clear. The cardiac silhouette is mildly enlarged…»
- B1: «…substantial enlargement of the cardiac silhouette with some elevation of pulmonary venous pressure. Opacification at the right base is consistent with pleural effusion and compressive atelectasis…»
- B2 SmolLM2: «…the patient has received a right-sided chest tube… The patient is status international as of 10:30 a.m.» — беззмістовне речення.
- B2 Qwen: «…The pre-existing moderate right pleural effusion has increased in extent and severity. There is a small left pleural effusion as well as a left basilar atelectasis. No pneumothorax…»
- B3 SmolVLM: «The lungs are clear. There is no pleural effusion or pneumothorax… The heart is mildly enlarged…»
- Підсумок: пневмоторакс не назвав ніхто. Qwen прямо заперечив його, і фільтр з CV це виправив би, якщо класифікатор його бачить.

**Приклад 5.** Референс: Lung Opacity, Support Devices; невизначений Pneumothorax.
- B0: «A right PICC terminates in the mid SVC. There is a left chest tube with a single lead terminating in the right ventricle. There are no signs for overt pulmonary edema or pleural effusions…»
- B1: «A left pectoral pacemaker is present with leads terminating in the right atrium and right ventricle. The heart is normal in size… Lungs are clear. No pleural effusion or pneumothorax is seen…»
- B2 SmolLM2: «In comparison with the study of ___, there is little change in the appearance of the heart and lungs. The left chest wall pacer device is unchanged. There is no evidence of pneumothorax.»
- B2 Qwen: «Left-sided pacemaker is again seen with leads terminating in the right atrium and right ventricle. The heart size is normal… Lungs are clear without focal consolidation.»
- B3 SmolVLM: «The lungs are clear. There is no focal consolidation, effusion, or pneumothorax…»
- Підсумок: пристрої назвали всі, крім B3. Затемнення не помітив жоден.

Типові хиби:
- усі моделі (крім B3) пишуть «as compared to the previous radiograph…», хоча попереднього знімка не бачать. Ці речення прибирає `api.strip_comparisons`;
- B2 SmolLM2 і B3 зациклюються. no-repeat-ngram 6 обриває точні повтори, але не перефразування.

## 5. B4 — готова медична VLM: MedGemma-4B-it (zero-shot)

**Доступ.** О 05:38 і 05:45 03.11 `google/medgemma-4b-it` повертала 403. О 11:20 доступ уже був: умови HF схвалено. Ваги
(8.1 GB, bf16) завантажено в кеш HF на C:. Ран — `BE/runs/nlp_20261103_112018_zs_medgemma4b`.

**Протокол:**
- 4-біт bitsandbytes (nf4), greedy, `max_len` 160;
- system prompt «You are an expert radiologist.», запит «Write the FINDINGS section of the radiology report for this chest X-ray.»;
- вхід — оригінальний знімок RGB, препроцесинг процесора MedGemma;
- **оцінка лише на `strict_val ∩ official_test` (31 пара, 14 пацієнтів).** MedGemma навчалась, серед іншого, на MIMIC-CXR, тож
  strict_val (97–98% в офіційному train) для неї «бачений»;
- спершу smoke на 5 знімках (`nlp_metrics_findings_official_test_smoke5.json`), потім усі 31.

**Вирізання секції.** MedGemma відповідає markdown: «**Findings:** … **Impression:** …». Перша оцінка брала весь текст
(`*_raw.json`). Потім додано `report_models.extract_section`: з відповіді береться лише FINDINGS, без маркерів `*` / `#`.
Таблиця — після вирізання; у дужках — сирий текст.

| Метрика (31 пара) | MedGemma-4B | B1-both | B2 Qwen +3 | B1 |
|---|---|---|---|---|
| CheXbert micro-F1-14 | 0.367 (0.373) | 0.475 | 0.459 | 0.477 |
| CheXbert macro-F1-14 | 0.221 (0.231) | 0.335 | 0.308 | 0.333 |
| CheXbert micro-F1-5 | 0.353 (0.353) | 0.549 | 0.506 | 0.578 |
| CheXbert macro-F1-5 | 0.247 (0.247) | 0.485 | 0.390 | 0.532 |
| RadGraph F1 partial | 0.188 (0.180) | 0.190 | 0.212 | 0.215 |
| BLEU-4 / ROUGE-L | 0.062 / 0.229 (0.066 / 0.228) | 0.099 / 0.260 | 0.078 / 0.262 | 0.076 / 0.255 |
| BERTScore F1 | 0.898 (0.891) | 0.900 | 0.902 | 0.899 |
| Суперечить CV (до фільтра) | 32.3% (41.9%) | — | — | — |
| Позитивних тверджень на звіт (референс 3.29) | 1.81 | 2.42 | 2.19 | — |
| Precision / recall тверджень | 0.52 / 0.28 | 0.56 / 0.41 | 0.57 / 0.38 | — |
| «No Finding» у звітах (референс: 2 з 31) | **13** | 2 | 4 | — |
| 1 звіт, GPU, медіана | 5.0 с | 0.15 с | 1.3 с | 0.14 с |

Парний bootstrap «MedGemma − B1-both» (14 пацієнтів):
- CheXbert micro-14 −0.108 [−0.220, +0.024];
- macro-14 −0.114 [−0.196, +0.018];
- micro-5 −0.197 [−0.339, −0.007];
- RadGraph −0.002 [−0.049, +0.039].

Парний bootstrap «MedGemma − B1» (лише FINDINGS, повторна оцінка B1 дала ті самі числа):
- micro-14 −0.110 [−0.215, +0.019];
- macro-14 −0.112 [−0.163, −0.023];
- micro-5 −0.225 [−0.358, −0.036];
- macro-5 −0.285 [−0.426, −0.057].

Проти Qwen +3 картина та сама: micro-14 −0.092 [−0.198, +0.018].
На 14 пацієнтах CI широкі. Значуще (CI < 0) MedGemma гірша за micro-5 (проти B1 і B1-both), а проти B1 — ще й за macro-14 і macro-5. Решта — тенденція.

**Test: `strict_test ∩ official_test`, 65 пар з FINDINGS, 26 пацієнтів** (одноразово, `--final`; MedGemma і наші моделі на
тих самих знімках). Цих знімків не бачили ні ми під час вибору моделей, ні сторонні VLM (офіційний test MIMIC-CXR).

| Метрика (65 пар) | MedGemma-4B | B0 | B1 | B1-both |
|---|---|---|---|---|
| CheXbert micro-F1-14 (невизн. = негатив) | 0.349 (0.336) | 0.493 (0.481) | **0.521** (0.479) | 0.488 (0.479) |
| CheXbert macro-F1-14 | 0.223 | 0.307 | **0.357** | 0.309 |
| CheXbert micro-F1-5 | 0.388 | 0.595 | **0.617** | 0.578 |
| CheXbert macro-F1-5 | 0.308 | 0.508 | **0.514** | 0.509 |
| RadGraph F1 partial | 0.164 | 0.210 | **0.226** | 0.204 |
| BLEU-4 / ROUGE-L | 0.057 / 0.242 | 0.073 / 0.249 | **0.078 / 0.259** | 0.073 / 0.239 |
| BERTScore F1 | 0.898 | 0.900 | **0.903** | 0.900 |
| Позитивних тверджень CheXbert на звіт (референс 2.63) | 1.31 | 1.78 | 1.74 | 2.25 |
| «No Finding» у звітах (референс: 2 з 65) | **21** | 8 | 8 | 3 |
| Час генерації в eval (batch 2 / 32–64), на звіт | 3.5 с | 62 мс | 75 мс | 75 мс |

Парний bootstrap на цих 65 парах (Δ = наша модель − MedGemma, 26 пацієнтів):

| Порівняння | micro-F1-14 | macro-F1-14 | micro-F1-5 | macro-F1-5 | RadGraph partial |
|---|---|---|---|---|---|
| B1 − MedGemma | **+0.173** [+0.095, +0.269] | **+0.134** [+0.076, +0.215] | **+0.229** [+0.100, +0.347] | **+0.206** [+0.120, +0.305] | **+0.062** [+0.011, +0.104] |
| B1-both − MedGemma | **+0.140** [+0.045, +0.249] | **+0.086** [+0.028, +0.160] | **+0.190** [+0.069, +0.333] | **+0.201** [+0.082, +0.334] | **+0.040** [+0.004, +0.075] |
| B0 − MedGemma | **+0.144** [+0.043, +0.258] | **+0.085** [+0.028, +0.166] | **+0.207** [+0.102, +0.316] | **+0.200** [+0.115, +0.299] | **+0.046** [+0.004, +0.094] |

За «невизначене = негатив» усі CheXbert-різниці теж значущі (micro-14 +0.143…+0.145, нижні межі CI ≥ +0.022). BERTScore — без
значущої різниці. На 26 пацієнтах CI широкі (±0.1), але жоден не зачіпає 0: на test MedGemma значуще гірша за всі три наші
декодери. Це підтверджує орієнтовний висновок з 31 пари val.

Висновок:
- MedGemma-4B без донавчання пише впевнені, граматично правильні звіти, але **систематично недоописує патологію**: у 13 з 31 звітів «норма», recall тверджень 0.28 (val); на test — «норма» у 21 з 65, удвічі менше позитивних тверджень, ніж у референсі.
- Наші малі декодери на енкодері run_059 клінічно точніші (+0.09–0.11 CheXbert micro-14) і в 3–35 разів швидші.
- Це узгоджується з літературою: zero-shot загальні VLM на MIMIC (GPT-4V, CheXagent) дають CheXbert micro-14 0.36–0.39 (розд. 6), і MedGemma з 0.37 у тому ж діапазоні.
- Чесне формулювання: «на 65 незабруднених парах офіційного test MIMIC-CXR (26 пацієнтів) MedGemma-4B zero-shot має значуще
  нижчі клінічні F1 (CheXbert micro-14 0.35 проти 0.49–0.52), ніж наші декодери; вибірка мала, CI широкі».
- Донавчання MedGemma (LoRA) на 8 GB VRAM теоретично можливе в 4-біт, але не робилось і не планувалось.

- **llava-rad** — потрібен пакет `llava` з їхнього репозиторію (Python 3.10) і Vicuna-7B. Ліцензія: Apache-2.0, але research only, плюс умови LLaMA / Vicuna. За рішенням автора не ставимо.
- Ліцензії використаних моделей:
  - SmolLM2-360M-Instruct, SmolVLM-256M-Instruct, Qwen2.5-0.5B-Instruct — Apache-2.0;
  - MedGemma — Health AI Developer Foundations terms (gated).

## 6. Порівняння з літературою (FINDINGS)

Числа статей — з `docs/literature_comparison.md` (здебільшого Suppl. Tab. 1 LLaVA-Rad, офіційний test MIMIC-CXR, 2 461 звіт).
Наші — на strict_val (2 942) і на 31 парі `strict_val ∩ official_test`. **Тест-сети різні.** Статті вчились на всьому
MIMIC train, часто ще й на інших наборах; ми — на 23 919 парах.

| Модель | Розмір | CheXbert micro-14 | macro-14 | micro-5 | RadGraph | BLEU-4 | ROUGE-L |
|---|---|---|---|---|---|---|---|
| LLaVA-Rad | 7B | 0.573 | 0.395 / 0.440 | 0.574 / 0.602 | 0.294 | 0.154 | 0.306 |
| MAIRA-1 | 7B | 0.557 | 0.386 / 0.423 | 0.560 / 0.588 | 0.296 | 0.142 | 0.289 |
| Med-PaLM M | 84B | 0.536 | 0.398 | 0.579 | 0.267 | 0.113 | 0.273 |
| CheXagent (за LLaVA-Rad) | 3–7B | 0.393 | 0.247 / 0.273 | 0.412 / 0.421 | 0.205 | 0.047 | 0.215 |
| GPT-4V | — | 0.355 | 0.204 / 0.253 | 0.258 / 0.333 | 0.132 | 0.019 | 0.132 |
| R2Gen | — | CE F1 0.276 (інший лейблер) | — | — | — | 0.103 | 0.277 |
| **Наш B1** (Transformer) | 71M (22M навч.) | 0.455 | 0.356 | 0.530 | 0.210 | 0.078 | 0.257 |
| **Наш B0** (LSTM + увага) | 57M (7M навч.) | 0.443 | 0.328 | 0.503 | 0.226 | 0.088 | 0.266 |
| MedGemma-4B-it zero-shot, 4-біт (наш замір, 31 пара official_test) | 4B | 0.367 | 0.221 | 0.353 | 0.188 | 0.062 | 0.229 |
| **Наш B1, strict_test** (2 842) | 71M | 0.444 | 0.352 | 0.515 | 0.216 | 0.079 | 0.261 |
| **Наш B0, strict_test** (2 842) | 57M | 0.449 | 0.339 | 0.513 | 0.226 | 0.085 | 0.263 |
| Наш B1, `strict_test ∩ official_test` (65) | 71M | 0.521 | 0.357 | 0.617 | 0.226 | 0.078 | 0.259 |
| MedGemma-4B-it zero-shot, `strict_test ∩ official_test` (65) | 4B | 0.349 | 0.223 | 0.388 | 0.164 | 0.057 | 0.242 |

- За клінічними F1 наші малі декодери між CheXagent / GPT-4V і 7B-моделями (LLaVA-Rad, MAIRA-1). За BLEU / ROUGE — на рівні R2Gen.
- Головна причина розриву з 7B-моделями — вони навчались на офіційному train MIMIC (у 6–15 разів більше пар) і в рази більші.
- Коректне формулювання для диплома: «за нашим протоколом на strict_val; порядок величин клінічних F1 — між CheXagent і LLaVA-Rad».
- MedGemma-4B zero-shot у нашому замірі (0.367) — на рівні CheXagent / GPT-4V, що підтверджує: без донавчання на MIMIC готова VLM поступається навіть малим спеціалізованим декодерам.
- На 31 парі official_test B1 дає 0.477, але CI там ±0.1. Як доказ це використовувати не можна, лише як перевірку, що на «чистих» знімках якість не падає.
- Фінальні числа для таблиці диплома — strict_test (розд. 2d): B1 0.444 / 0.352 / 0.515, B0 0.449 / 0.339 / 0.513. На 65 парах
  офіційного test B1 дає 0.521 (CI ±0.1): якість на «чистих» знімках не нижча, а MedGemma там же — 0.349.

## 7. Рекомендація для застосунку

1. **B1-both (Transformer, FINDINGS + IMPRESSION) + фільтр узгодженості + `strip_comparisons`** — рекомендована модель API:
   - значуще кращий за поточну модель API («B0 старий») за CheXbert micro/macro-14 і RadGraph (розд. 2b); на test
     відтворилось: micro-14 +0.010 [+0.001, +0.019], macro-14 +0.013 [+0.003, +0.022], RadGraph +0.004 — на межі (розд. 2d);
   - генерує повний звіт у тому ж форматі, що й поточна модель, тож FE змін не потребує;
   - енкодер — CV-чемпіон run_059, тобто той самий, що в API;
   - 149 мс на звіт на GPU, +23.6 M параметрів поверх уже завантаженого енкодера;
   - перевірено, що `build_report_model` (як в API) вантажить ран і генерує текст.

   Команда (не запускалась; старі файли `models/nlp/` збережуться як `*.bak_<дата>`):

   ```bash
   mediscan promote-nlp nlp_20261103_113544_convnext_small_transformer
   ```

   `promote-nlp` — нова тонка команда над наявною `promote_nlp`. Раніше промоутнути можна було лише через `train-nlp --promote`, тобто з перетренуванням. Після промоушну перезапустити `mediscan serve`.
2. **B1 (лише FINDINGS)** — для таблиць диплома, де порівняння з літературою йде на FINDINGS.
3. **B0 (LSTM + увага)** — якщо важлива швидкодія на CPU чи слабкому залізі: у 3.7 рази швидший (39 мс). На val клінічно
   гірший (macro-F1 −0.03, значуще), на test різниця менша: macro-F1-14 −0.013, micro-F1-14 без значущої різниці (розд. 2d).
4. LLM / VLM (B2, B3, B4) у застосунок не брати: повільніші у 8–35 разів, клінічно гірші, потрібні 0.5–8 GB базових ваг.
   Для диплома це корисний негативний результат: ні мала LLM з LoRA, ні готова медична VLM на 4B не перевершили спеціалізований малий декодер на нашому CV-енкодері.

## 8. Що лишилось відкритим

- ✅ Test (strict_test і `strict_test ∩ official_test`, 65 пар) — зроблено одним заходом 03.11 (розд. 2d, 5). Test NLP більше не чіпаємо.
- Промоушн B1-both — за автором (команда в розд. 7).
- MedGemma оцінено на 31 парі val і 65 парах test (обидва — перетин з офіційним test). Для сильнішого висновку потрібні додаткові знімки з офіційного test MIMIC: 687 study, локально лише 239 (P1-6).
- llava-rad не ставили (рішення автора).
- Стабільність: 02.11 тричі був BSOD 0x116 (VIDEO_TDR_FAILURE), щоразу після CUDA illegal memory access у фазі метрик на GPU.
  Після стелі VRAM 0.85, метрик на CPU (`--lit-device cpu`) і драйвера 617.42 обидві черги 03.11 пройшли без збоїв.
- Диск C:: кеш HF з MedGemma займає 8.1 GB. Mistral-7B (14 GB, проєктом не використовувався) видалено 03.11 за згодою автора.
