# Журнал експериментів MediScan

> Згенеровано з `runs/index.csv` (30 ранів) 24.10.2026 + висновки. Оновлювати: `mediscan report leaderboard`, потім цей файл.
> Цифри похідні від MIMIC-CXR: у публічних матеріалах — лише агреговані метрики (DUA дозволяє), без знімків і звітів.

## 1. Як читати цифри

- Метрика — **macro AUROC по 14 класах** на власному hold-out, невизначені мітки (-1) **виключаються**. Це не accuracy.
- `best_val_macro` — найкращий val під час тренування; `test_macro` — test, порахований самим раном (історично; нові рани — лише з `--final`).
- **label_regime**: до run_037 включно train-мітки були частково U-Ones (-1 -> 1), мітки відновлено 21.10.2026.
  Рани з різними режимами **напряму не порівнюються**; так само рани `unknown` (ранні, інший спліт).
- Ранні рани (001–030) мали інші спліти й рецепти; 030 «з warm-start XRV» насправді був без нього (баг P0-2).
- Датасет зміщений харвестом рідкісних класів, тож порівнювати з публікаціями на повному MIMIC некоректно.

## 2. Ключові результати

| Що | Модель | Val macro | Test macro | Примітка |
|---|---|---|---|---|
| Zero-shot baseline | XRV densenet121-res224-all | — | 0.644 | без донавчання, 11 класів |
| Найкращий DenseNet/XRV (U-Ones) | run_030 xrv_densenet121 | 0.7298 | 0.7352 | warm-start не працював |
| Перехід на ConvNeXt | run_031 convnext_tiny | 0.7766 | 0.7743 | BCE, overfit після ep5 |
| Найкращий U-Ones ран | run_035 convnext_small | 0.7812 | 0.7789 | **ваги втрачено** (перезапис до P0-1) |
| Чемпіон до 25.10 (ваги run_037) | convnextv2_tiny | 0.7804 | 0.782* | переоцінено на відновлених мітках, детермінований CLAHE (P1-0) |
| **Новий чемпіон (25.10)** | run_039 convnext_small | **0.7942** | — | перший ран на відновлених мітках (старий рецепт), early stop 13/14, best epoch 9 |

\* test run_037 0.782 — переоцінка 24.10 до фіксу P1-0 (CLAHE в eval був випадковим); після фіксу test не переміряли.
Bootstrap 95% CI (по пацієнтах): run_037 [0.7728, 0.7873], core-12 0.7674; run_039 [0.7875, 0.8004], core-12 0.7825.

**run_039 vs run_037 на тих самих знімках val (парний bootstrap по пацієнтах, 1000 ресемплів):** Δ macro +0.0138
[+0.0103, +0.0170], у жодному ресемплі не гірше. Значуще краще в 9 з 14 класів (найбільше: Fracture +0.040, Pleural Other
+0.035, Consolidation +0.019); Lung Opacity без змін (−0.001); Enlarged Cardiomediastinum і Lung Opacity досі < 0.70.
Увага: різниця змішує три фактори — архітектуру (convnext_small vs convnextv2_tiny), мітки (відновлені vs частково U-Ones) і
тривалість; окремий внесок міток так не виділити (для цього — повтор run_037-рецепту: `experiment=convnextv2_tiny_run037`).
На відміну від run_037 (недонавчання), run_039 після епохи 8 перенавчається: val loss росте, train падає.

## 3. Висновки для розділу «Експерименти»

1. **Архітектура дала стрибок один раз:** DenseNet/XRV -> ConvNeXt (~0.73 -> ~0.775). Далі чотири різні ConvNeXt дають
   0.765–0.781: стеля не в архітектурі, а в даних, роздільності (256 px), мітках і рецепті.
2. **Модель недонавчається:** train ≈ val loss, val AUROC на плато; LR бекбону ~1.5e-5 -> 1e-5 (косинус майже плаский, видно
   на F3 звіту run_037). Наступні кроки — рецепт (P1-1), більше даних, роздільність 384–512 (CLAUDE.md, розділ 7).
3. **Мітки важать:** відновлення -1 і маскування змінює і навчання, і оцінку; старі цифри (U-Ones) не порівнюються з новими.
4. **Відтворюваність:** до 24.10 eval був недетермінованим (CLAHE з випадковим clip_limit), розкид ±0.0002 AUROC; виправлено.
5. **Слабкі класи:** Enlarged Cardiomediastinum (0.681) і Lung Opacity (0.684) < 0.70; Fracture 0.714, Pneumonia 0.702.
6. **Калібрування:** ECE 0.16–0.37 у всіх класах (ASL зсуває ймовірності) — потрібен temperature scaling перед тим,
   як показувати «ймовірність» у демо.
7. **Цільові 0.80–0.85:** 0.80–0.82 реалістично з більшою кількістю даних і роздільністю; 0.85 на 14 шумних мітках CheXpert —
   малоймовірно.

## 4. Усі рани (з `runs/index.csv`)

| Ран | Архітектура | Режим міток | Best val | Best epoch | Test | Ваги |
|---|---|---|---|---|---|---|
| efficientnet_b0_run_001 | efficientnet_b0 | unknown | 0.6984 | 12/14 | 0.7021 | ні |
| resnet50_run_005 | resnet50 | unknown | 0.6556 | 11/14 | 0.7084 | ні |
| run_001 | н/д (не записано в metrics.json) | u_ones_contaminated | 0.8115 | 2/12 | 0.7153 | ні |
| run_002 | н/д (не записано в metrics.json) | u_ones_contaminated | 0.6801 | 12/12 | 0.6795 | ні |
| run_003 | н/д (не записано в metrics.json) | u_ones_contaminated | 0.6432 | 8/12 | 0.7010 | ні |
| run_004 | н/д (не записано в metrics.json) | u_ones_contaminated | 0.6828 | 6/12 | 0.7089 | ні |
| run_006 | н/д (не записано в metrics.json) | u_ones_contaminated | 0.6865 | 8/12 | 0.7230 | ні |
| run_007 | densenet121 | u_ones_contaminated | 0.7000 | 14/20 | 0.7231 | ні |
| run_008 | densenet121 | u_ones_contaminated | 0.7370 | 11/12 | 0.7314 | ні |
| run_009 | densenet121 | u_ones_contaminated | 0.7261 | 10/12 | 0.7027 | ні |
| run_010 | densenet121 | u_ones_contaminated | 0.6897 | 10/12 | 0.6572 | ні |
| run_011 | xrv_densenet121 | u_ones_contaminated | 0.6967 | 9/12 | 0.6813 | ні |
| run_012 | xrv_densenet121 | u_ones_contaminated | 0.7295 | 12/14 | 0.7251 | ні |
| run_013 | xrv_densenet121 | u_ones_contaminated | 0.7298 | 11/14 | 0.7245 | ні |
| run_017 | xrv_densenet121 | u_ones_contaminated | 0.7295 | 14/14 | 0.7243 | ні |
| run_018 | densenet121 | u_ones_contaminated | 0.7302 | 6/12 | 0.7242 | ні |
| run_019 | xrv_densenet121 | u_ones_contaminated | 0.7275 | 13/14 | 0.7212 | ні |
| run_021 | xrv_densenet121 | u_ones_contaminated | 0.7285 | 12/15 | 0.7245 | ні |
| run_022 | xrv_densenet121 | u_ones_contaminated | 0.7263 | 12/15 | 0.7329 | ні |
| run_024 | xrv_densenet121 | u_ones_contaminated | 0.7282 | 12/12 | 0.7104 | ні |
| run_025 | densenet121 | u_ones_contaminated | 0.7138 | 7/12 | 0.7007 | ні |
| run_027 | xrv_densenet121 | u_ones_contaminated | 0.7261 | 15/15 | 0.7084 | ні |
| run_028 | xrv_densenet121 | u_ones_contaminated | 0.7173 | 12/15 | 0.6962 | ні |
| run_029 | xrv_densenet121 | u_ones_contaminated | 0.7273 | 9/12 | 0.7325 | ні |
| run_030 | xrv_densenet121 | u_ones_contaminated | 0.7298 | 11/12 | 0.7352 | ні |
| run_031 | convnext_tiny | u_ones_contaminated | 0.7766 | 5/9 | 0.7743 | ні |
| run_034 | convnext_tiny | u_ones_contaminated | 0.7760 | 14/14 | 0.7756 | ні |
| run_035 | convnext_small | u_ones_contaminated | 0.7812 | 11/14 | 0.7789 | ні |
| run_036 | convnextv2_tiny | u_ones_contaminated | 0.7639 | 12/12 | 0.7650 | ні |
| run_037 | convnextv2_tiny | u_ones_contaminated | 0.7718 | 20/20 | 0.7725 | так |
| **run_039_convnext_small_baseline** | convnext_small | restored | **0.7942** | 9/13 |  | так |

Повна історія з графіком: `runs/leaderboard.html`. Звіт чемпіона: `runs/run_039_convnext_small_baseline/report.html`;
попереднього чемпіона: `runs/legacy/run_037/report.html` (обидва лише val).
