"""Фігури звіту рану F1–F16 (docs/REFACTOR_PLAN.md, розділ 5.2). Єдиний стиль — reporting/style.py.

Кожна функція приймає готові масиви (predictions_val.npz, history) і повертає шлях до PNG
або None, якщо даних для фігури немає (тоді звіт пише чому). Модель тут не запускається.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from mediscan.constants import CORE_12, LABELS, UKR_LABELS
from mediscan.evaluation.metrics import calibration_bins, expected_calibration_error
from mediscan.reporting import style as S
from mediscan.reporting.style import plt

S.apply_style()


def _grid(n=14, ncols=4, size=(3.0, 2.6)):
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(size[0] * ncols, size[1] * nrows), layout="constrained")
    axes = axes.ravel()
    for ax in axes[n:]:
        ax.set_visible(False)
    return fig, axes


def _mask(y, p, i):
    m = y[:, i] != -1
    return y[m, i].astype(int), p[m, i]


def _epochs_axis(ax, n):
    ax.set_xlim(0.5, n + 0.5)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Епоха")


def _unfreeze(ax, warmup, n):
    if warmup and warmup < n:
        ax.axvline(warmup + 0.5, color=S.MUTED, linestyle="--", linewidth=1, label="Розморожування бекбону")


# ---------------------------------------------------------------- F1–F4: навчання
def f1_loss(history: dict, out: Path, warmup: int | None, best_epoch: int | None) -> Path:
    n = len(history["train_loss"])
    ep = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ep, history["train_loss"], color=S.SERIES_1, marker="o", label="Train loss")
    ax.plot(ep, history["val_loss"], color=S.SERIES_2, marker="o", label="Val loss")
    _unfreeze(ax, warmup, n)
    if best_epoch:
        ax.axvline(best_epoch, color=S.TEXT_SECONDARY, linewidth=1, linestyle=":", label=f"Best: епоха {best_epoch}")
    _epochs_axis(ax, n)
    ax.set_ylabel("ASL (маска -1)")
    ax.set_title("F1. Функція втрат на train і val")
    ax.legend()
    return S.save(fig, out)


def f2_auroc(history: dict, out: Path, warmup: int | None, best_epoch: int | None) -> Path:
    vals = history["val_auroc"]
    n = len(vals)
    ep = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(ep, vals, color=S.SERIES_1, marker="o", label="Val macro AUROC (14)")
    per = history.get("per_class_val_auroc")
    if per:
        core = [np.mean([d[k] for k in CORE_12 if d.get(k) is not None]) for d in per]
        ax.plot(ep, core, color=S.SERIES_2, marker="o", label="Val macro AUROC (core-12)")
    if best_epoch:
        ax.scatter(
            [best_epoch],
            [vals[best_epoch - 1]],
            s=90,
            marker="*",
            color=S.TEXT_PRIMARY,
            zorder=5,
            label=f"Best: епоха {best_epoch}, {vals[best_epoch - 1]:.4f}",
        )
    _unfreeze(ax, warmup, n)
    _epochs_axis(ax, n)
    ax.set_ylabel("AUROC")
    ax.set_title("F2. Val macro AUROC по епохах (test тут свідомо немає)")
    ax.legend(loc="lower right")
    return S.save(fig, out)


def f3_lr(rows: list[dict], out: Path, reconstructed: bool) -> Path:
    ep = [r["epoch"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(ep, [r["lr_head"] for r in rows], color=S.SERIES_1, marker="o", label="Голова (classifier)")
    ax.plot(ep, [r["lr_backbone"] for r in rows], color=S.SERIES_2, marker="o", label="Бекбон (0 = заморожений)")
    ax.set_yscale("symlog", linthresh=1e-6)
    _epochs_axis(ax, len(ep))
    ax.set_ylabel("Learning rate")
    title = "F3. LR по групах параметрів"
    ax.set_title(title + (" (реконструйовано з рецепту: у цьому рані LR не логувався)" if reconstructed else ""))
    ax.legend()
    return S.save(fig, out)


def f4_perclass_heatmap(per_class_hist: list[dict] | None, out: Path) -> Path | None:
    if not per_class_hist:
        return None
    mat = np.array([[d.get(k) if d.get(k) is not None else np.nan for k in LABELS] for d in per_class_hist]).T
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * mat.shape[1] + 3), 5.2))
    im = ax.imshow(mat, aspect="auto", cmap=S.CMAP_SEQ, vmin=0.5, vmax=1.0)
    ax.set_yticks(range(len(LABELS)), [UKR_LABELS[k] for k in LABELS])
    ax.set_xticks(range(mat.shape[1]), range(1, mat.shape[1] + 1))
    ax.set_xlabel("Епоха")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Val AUROC")
    ax.set_title("F4. Val AUROC по класах і епохах")
    return S.save(fig, out)


# ---------------------------------------------------------------- F5–F12: результати на val
def f5_perclass_bar(
    per_class: dict, ci: dict | None, out: Path, champion: dict | None = None, champion_name: str = ""
) -> Path:
    order = sorted(LABELS, key=lambda k: per_class.get(k) or 0)
    vals = [per_class[k] for k in order]
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    y = np.arange(len(order))
    ax.barh(y, [v - 0.5 for v in vals], left=0.5, height=0.62, color=S.SERIES_1, label="Цей ран (val)")
    if ci:
        lo = [vals[i] - ci[k][0] for i, k in enumerate(order)]
        hi = [ci[k][1] - vals[i] for i, k in enumerate(order)]
        ax.errorbar(
            vals,
            y,
            xerr=[lo, hi],
            fmt="none",
            ecolor=S.TEXT_PRIMARY,
            elinewidth=1,
            capsize=2,
            label="95% CI (bootstrap по пацієнтах)",
        )
    if champion:
        ax.scatter(
            [champion.get(k) for k in order],
            y,
            marker="D",
            s=22,
            color=S.SERIES_2,
            zorder=5,
            label=f"Чемпіон {champion_name}",
        )
    ax.axvline(0.7, color=S.MUTED, linestyle="--", linewidth=1)
    ax.set_yticks(y, [UKR_LABELS[k] for k in order])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC (маска -1)")
    ax.set_title("F5. AUROC по класах на val")
    ax.legend(loc="lower right")
    return S.save(fig, out)


def f6_roc_grid(y, p, thresholds: dict, out: Path) -> Path:
    fig, axes = _grid()
    for i, name in enumerate(LABELS):
        ax = axes[i]
        yt, yp = _mask(y, p, i)
        fpr, tpr, _ = roc_curve(yt, yp)
        ax.plot(fpr, tpr, color=S.SERIES_1, linewidth=1.6)
        ax.plot([0, 1], [0, 1], color=S.MUTED, linewidth=0.8, linestyle="--")
        t = thresholds.get(name, 0.5)
        pred = yp >= t
        tp_r = pred[yt == 1].mean() if (yt == 1).any() else 0
        fp_r = pred[yt == 0].mean() if (yt == 0).any() else 0
        ax.scatter([fp_r], [tp_r], s=30, color=S.TEXT_PRIMARY, zorder=5)
        ax.set_title(f"{UKR_LABELS[name]}\nAUROC {roc_auc_score(yt, yp):.3f}", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    fig.suptitle("F6. ROC-криві на val (точка — робочий поріг)", fontweight="bold")
    fig.supxlabel("1 − специфічність (FPR)")
    fig.supylabel("Чутливість (TPR)")
    return S.save(fig, out)


def f7_pr_grid(y, p, out: Path) -> Path:
    fig, axes = _grid()
    for i, name in enumerate(LABELS):
        ax = axes[i]
        yt, yp = _mask(y, p, i)
        prec, rec, _ = precision_recall_curve(yt, yp)
        base = yt.mean()
        ax.plot(rec, prec, color=S.SERIES_1, linewidth=1.6)
        ax.axhline(base, color=S.MUTED, linestyle="--", linewidth=0.8)
        ax.set_title(f"{UKR_LABELS[name]}\nAUPRC {average_precision_score(yt, yp):.3f} (база {base:.3f})", fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    fig.suptitle("F7a. Precision–Recall на val (пунктир — поширеність)", fontweight="bold")
    fig.supxlabel("Recall")
    fig.supylabel("Precision")
    return S.save(fig, out)


def f7_vs_prevalence(y, p, out: Path) -> Path:
    prev, aur, aup = [], [], []
    for i in range(len(LABELS)):
        yt, yp = _mask(y, p, i)
        prev.append(yt.mean())
        aur.append(roc_auc_score(yt, yp))
        aup.append(average_precision_score(yt, yp))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, vals, lab in ((a1, aur, "AUROC"), (a2, aup, "AUPRC")):
        ax.scatter(prev, vals, s=40, color=S.SERIES_1, edgecolor=S.SURFACE, linewidth=2)
        for x, v, name in zip(prev, vals, LABELS, strict=True):
            ax.annotate(
                UKR_LABELS[name],
                (x, v),
                fontsize=6.5,
                color=S.TEXT_SECONDARY,
                xytext=(3, 3),
                textcoords="offset points",
            )
        ax.set_xlabel("Поширеність на val (частка =1 серед впевнених міток)")
        ax.set_ylabel(lab)
    a2.plot([0, max(prev)], [0, max(prev)], color=S.MUTED, linestyle="--", linewidth=0.8)
    a1.set_title("F7b. AUROC vs поширеність")
    a2.set_title("AUPRC vs поширеність (пунктир = випадкова модель)")
    return S.save(fig, out)


def f8_reliability(y, p, out: Path, n_bins: int = 10, p_raw=None) -> Path:
    """Reliability diagram. З p_raw — дві криві: до (помаранчева) і після калібрування (синя)."""
    fig, axes = _grid()
    for i, name in enumerate(LABELS):
        ax = axes[i]
        yt, yp = _mask(y, p, i)
        ax.plot([0, 1], [0, 1], color=S.MUTED, linestyle="--", linewidth=0.8)
        ece_after = expected_calibration_error(yt, yp, n_bins)
        title = f"{UKR_LABELS[name]}\nECE {ece_after:.3f}"
        if p_raw is not None:
            _, yr = _mask(y, p_raw, i)
            conf, acc, cnt = calibration_bins(yt, yr, n_bins)
            m = cnt > 0
            ax.plot(conf[m], acc[m], color=S.SERIES_2, marker="o", markersize=3, linewidth=1.2, label="до")
            title = f"{UKR_LABELS[name]}\nECE {expected_calibration_error(yt, yr, n_bins):.3f} -> {ece_after:.3f}"
        conf, acc, cnt = calibration_bins(yt, yp, n_bins)
        m = cnt > 0
        ax.plot(
            conf[m],
            acc[m],
            color=S.SERIES_1,
            marker="o",
            markersize=3,
            linewidth=1.4,
            label="після" if p_raw is not None else None,
        )
        if p_raw is not None and i == 0:
            ax.legend(fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.tick_params(labelsize=7)
    suffix = "; до/після калібрування (ECE in-sample)" if p_raw is not None else ""
    fig.suptitle("F8. Калібрування на val (діагональ = ідеальне)" + suffix, fontweight="bold")
    fig.supxlabel("Середня передбачена ймовірність у кошику")
    fig.supylabel("Частка позитивів")
    return S.save(fig, out)


def f9_distributions(y, p, thresholds: dict, out: Path) -> Path:
    fig, axes = _grid()
    bins = np.linspace(0, 1, 31)
    for i, name in enumerate(LABELS):
        ax = axes[i]
        yt, yp = _mask(y, p, i)
        ax.hist(yp[yt == 0], bins=bins, density=True, color=S.SERIES_2, alpha=0.55, label="Здорові (=0)")
        ax.hist(yp[yt == 1], bins=bins, density=True, color=S.SERIES_1, alpha=0.55, label="Хворі (=1)")
        ax.axvline(thresholds.get(name, 0.5), color=S.TEXT_PRIMARY, linewidth=1.2)
        ax.set_title(UKR_LABELS[name], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    axes[0].legend(fontsize=7)
    fig.suptitle("F9. Розподіл ймовірностей: хворі vs здорові (лінія — поріг)", fontweight="bold")
    fig.supxlabel("Передбачена ймовірність")
    return S.save(fig, out)


def f10_threshold_table(thresholds: dict, ops: dict, out: Path) -> Path:
    cols = ["Поріг", "Чутл.", "Специф.", "PPV", "NPV", "F1"]
    cells = [
        [
            f"{thresholds.get(k, 0.5):.3f}",
            *(f"{ops[k][m]:.3f}" for m in ("sensitivity", "specificity", "ppv", "npv", "f1")),
        ]
        for k in LABELS
    ]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.axis("off")
    tbl = ax.table(
        cellText=cells, rowLabels=[UKR_LABELS[k] for k in LABELS], colLabels=cols, loc="center", cellLoc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.3)
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor(S.GRID)
        if r == 0:
            cell.set_text_props(weight="bold")
    ax.set_title("F10. Робочі точки на порогах (val)")
    return S.save(fig, out)


def cooccurrence_matrix(y, p, thresholds: dict) -> np.ndarray:
    """Логіка plot_confusion_matrix.py: % передбачень класу j серед хворих на i (діагональ = чутливість)."""
    pred = np.stack([(p[:, i] >= thresholds.get(n, 0.5)) for i, n in enumerate(LABELS)], axis=1)
    mat = np.zeros((len(LABELS), len(LABELS)))
    for i in range(len(LABELS)):
        pos = y[:, i] == 1
        if pos.sum():
            mat[i] = pred[pos].mean(axis=0) * 100
    return mat


def pure_confusion_matrix(y, p, thresholds: dict) -> np.ndarray:
    """Логіка plot_pure_confusion_matrix.py: поза діагоналлю — лише хворі на i, у яких j = 0, але передбачено j."""
    pred = np.stack([(p[:, i] >= thresholds.get(n, 0.5)) for i, n in enumerate(LABELS)], axis=1)
    k = len(LABELS)
    mat = np.zeros((k, k))
    for i in range(k):
        has_i = y[:, i] == 1
        for j in range(k):
            if i == j:
                mat[i, j] = (pred[:, i] & has_i).sum() / max(has_i.sum(), 1) * 100
            else:
                elig = has_i & (y[:, j] == 0)
                mat[i, j] = (pred[:, j] & elig).sum() / elig.sum() * 100 if elig.sum() else 0.0
    return mat


def _matrix_fig(mat, title, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(mat, cmap=S.CMAP_SEQ, vmin=0, vmax=100)
    names = [UKR_LABELS[k] for k in LABELS]
    ax.set_xticks(range(len(names)), names, rotation=50, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(names)), names, fontsize=7.5)
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(
                j,
                i,
                f"{mat[i, j]:.0f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if mat[i, j] > 55 else S.TEXT_PRIMARY,
            )
    ax.set_xlabel("Передбачено моделлю (за порогами)")
    ax.set_ylabel("Справжня мітка (=1)")
    fig.colorbar(im, ax=ax, label="%", shrink=0.8)
    ax.set_title(title)
    return S.save(fig, out)


def f11_cooccurrence(y, p, thresholds, out: Path) -> Path:
    return _matrix_fig(
        cooccurrence_matrix(y, p, thresholds),
        "F11. Співпояви: % передбачень класу j серед хворих на i (діагональ = чутливість)",
        out,
    )


def f12_pure(y, p, thresholds, out: Path) -> Path:
    return _matrix_fig(
        pure_confusion_matrix(y, p, thresholds), "F12. «Чисті» помилки: j передбачено, хоча j = 0 у хворих на i", out
    )


# ---------------------------------------------------------------- F14–F16
def subgroup_auroc(y, p, groups) -> dict[str, dict[str, float | None]]:
    out = {}
    for g in sorted(set(groups)):
        m = np.asarray(groups) == g
        res = {}
        for i, name in enumerate(LABELS):
            yt, yp = _mask(y[m], p[m], i)
            res[name] = float(roc_auc_score(yt, yp)) if 0 < yt.sum() < len(yt) else None
        out[str(g)] = res
    return out


def f14_subgroups(sub: dict, counts: dict, out: Path) -> Path | None:
    groups = [g for g in ("AP", "PA") if g in sub]
    if len(groups) < 2:
        return None
    y = np.arange(len(LABELS))
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    for g, color, dy in zip(groups, (S.SERIES_1, S.SERIES_2), (-0.18, 0.18), strict=True):
        vals = [sub[g][k] if sub[g][k] is not None else np.nan for k in LABELS]
        ax.barh(y + dy, [v - 0.5 for v in vals], left=0.5, height=0.34, color=color, label=f"{g} (n={counts[g]})")
    ax.set_yticks(y, [UKR_LABELS[k] for k in LABELS])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("AUROC на val")
    ax.set_title("F14. Підгрупи за проєкцією: AP vs PA")
    ax.legend(loc="lower right")
    return S.save(fig, out)


def f15_data(stats: dict, out: Path) -> Path:
    splits = list(stats)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    y = np.arange(len(LABELS))
    h = 0.8 / len(splits)
    colors = (S.SERIES_1, S.SERIES_2, S.SERIES_3)
    for ax, key, title in ((axes[0], "positive", "Частка =1"), (axes[1], "uncertain", "Частка −1 (маскується)")):
        for s_i, s in enumerate(splits):
            ax.barh(
                y + (s_i - (len(splits) - 1) / 2) * h,
                [stats[s][key][k] for k in LABELS],
                height=h * 0.9,
                color=colors[s_i],
                label=f"{s} ({stats[s]['rows']})",
            )
        ax.set_title(title)
        ax.set_xlabel("Частка знімків")
    axes[0].set_yticks(y, [UKR_LABELS[k] for k in LABELS])
    axes[0].legend(loc="lower right")
    fig.suptitle("F15. Поширеність міток по сплітах (сирі мітки CSV, без моделі)", fontweight="bold")
    return S.save(fig, out)


def f16_delta(
    per_class: dict, champion: dict, out: Path, champion_name: str, ci: dict | None = None, role: str = "чемпіона"
) -> Path:
    """Δ AUROC по класах до опорного рану; ci = {клас: (lo, hi)} парного bootstrap -> вуса."""
    deltas = [(per_class[k] or 0) - (champion.get(k) or 0) for k in LABELS]
    order = np.argsort(deltas)
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    norm = S.diverging_norm(deltas)
    vals = [deltas[i] for i in order]
    ax.barh(range(len(order)), vals, color=[S.CMAP_DIV(norm(v)) for v in vals], height=0.62)
    ax.axvline(0, color=S.TEXT_SECONDARY, linewidth=1)
    ax.set_yticks(range(len(order)), [UKR_LABELS[LABELS[i]] for i in order])
    m = max(abs(v) for v in vals) if vals else 0
    if ci:
        for i, k in enumerate(order):
            lo, hi = ci.get(LABELS[k]) or (None, None)
            if lo is not None:
                ax.plot([lo, hi], [i, i], color=S.TEXT_PRIMARY, linewidth=1.2, solid_capstyle="round")
                m = max(m, abs(lo), abs(hi))
    for i, v in enumerate(vals):
        ax.text(
            v, i + 0.32, f" {v:+.3f} ", va="center", ha="left" if v >= 0 else "right", fontsize=7, color=S.TEXT_PRIMARY
        )
    ax.set_xlim(-max(m, 0.005) * 1.3, max(m, 0.005) * 1.3)
    ax.set_xlabel(f"Δ AUROC (цей ран − {champion_name})" + (", вуса — 95% CI парного bootstrap" if ci else ""))
    ax.set_title(f"F16. Різниця з {role} по класах (val)")
    return S.save(fig, out)


def plot_training_curves(history: dict, out_path: str | Path, title: str, warmup_epochs: int | None = None) -> Path:
    """Сумісність із пайплайном фази 3: F1 + F2 в одному файлі."""
    best = history.get("best_epoch")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    n = len(history["train_loss"])
    ep = np.arange(1, n + 1)
    ax1.plot(ep, history["train_loss"], color=S.SERIES_1, marker="o", label="Train loss")
    ax1.plot(ep, history["val_loss"], color=S.SERIES_2, marker="o", label="Val loss")
    ax1.set_title(f"Loss: {title}")
    ax2.plot(ep, history["val_auroc"], color=S.SERIES_1, marker="o", label="Val macro AUROC (14)")
    if best:
        ax2.scatter(
            [best],
            [history["val_auroc"][best - 1]],
            s=90,
            marker="*",
            color=S.TEXT_PRIMARY,
            zorder=5,
            label=f"Best: епоха {best}, {history['best_val_auroc']:.4f}",
        )
    ax2.set_title(f"Val macro AUROC: {title}")
    for ax in (ax1, ax2):
        _unfreeze(ax, warmup_epochs, n)
        ax.legend()
    _epochs_axis(ax2, n)
    return S.save(fig, out_path)
