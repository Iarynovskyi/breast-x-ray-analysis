"""Єдиний стиль фігур звіту (300 dpi, кирилиця, стала палітра).

Правила (див. skill dataviz, еталонна палітра):
- 14 класів НЕ кодуються кольором (більше 8 відтінків не розрізнити): клас = підпис панелі (small multiples)
  або рядок/стовпчик таблиці чи теплової карти;
- дві серії (train/val, хворі/здорові): слоти 1–2 категоріальної палітри (синій, помаранчевий) — у порядку,
  перевіреному на розрізнюваність при дальтонізмі; перші три слоти проходять перевірку для всіх пар;
- величина: послідовна шкала одного відтінку (синій, світлий -> темний);
- полярність (Δ до чемпіона): синій <-> червоний із сірою серединою;
- текст і підписи — кольорами тексту, не кольором серії; сітка й осі приглушені.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

SERIES_1 = "#2a78d6"  # синій
SERIES_2 = "#eb6834"  # помаранчевий
SERIES_3 = "#1baf7a"  # аква (третя серія, напр. core-12)
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
NEUTRAL_MID = "#f0efec"
DIVERGING_NEG = "#d03b3b"  # гірше за чемпіона
DIVERGING_POS = "#2a78d6"  # краще за чемпіона

SEQ_BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
CMAP_SEQ = LinearSegmentedColormap.from_list("mediscan_blue", SEQ_BLUE)
CMAP_DIV = LinearSegmentedColormap.from_list("mediscan_div", [DIVERGING_NEG, NEUTRAL_MID, DIVERGING_POS])

DPI = 300


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",  # має кирилицю
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.edgecolor": MUTED,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "lines.markersize": 5,
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "savefig.dpi": DPI,
            "savefig.bbox": "tight",
        }
    )


def diverging_norm(values, floor: float = 0.005) -> TwoSlopeNorm:
    m = max(max((abs(v) for v in values), default=0.0), floor)
    return TwoSlopeNorm(vmin=-m, vcenter=0.0, vmax=m)


def save(fig, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path
