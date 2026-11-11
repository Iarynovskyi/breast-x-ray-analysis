"""Генерація `report_rules/report_rules.py` для пакета моделі: чисті функції пост-обробки звіту без mediscan.

Код функцій береться `inspect.getsource` з робочих модулів (а не переписується руками), константи — з їхніх
значень (repr), тож копія не може тихо розійтися з тим, що робить API. Тест `test_export_bundle.py` порівнює
поведінку згенерованого модуля з оригіналом.
"""

from __future__ import annotations

import inspect
import re
import textwrap

# (модуль, імена функцій) у порядку залежностей
_FUNCS = (
    (
        "mediscan.models.captioner",
        ("tokenize", "detokenize", "split_sentences", "is_comparison_sentence", "strip_comparisons"),
    ),
    ("mediscan.evaluation.text_metrics", ("_clause_value", "mention_labels", "label_report")),
    ("mediscan.evaluation.report_filter", ("inconsistent_classes", "postprocess_report")),
)
_REGEXES = (
    ("mediscan.models.captioner", ("_COMPARISON_RE", "_SENTENCE_SPLIT_RE", "_ABBREV_END_RE")),
    ("mediscan.evaluation.text_metrics", ("NEGATION", "UNCERTAIN")),
)


def _regex_line(name: str, rx: re.Pattern) -> str:
    flags = rx.flags & ~re.UNICODE
    names = [n for n, f in (("re.IGNORECASE", re.I), ("re.MULTILINE", re.M), ("re.DOTALL", re.S)) if flags & f]
    rest = flags & ~(re.I | re.M | re.S)
    if rest:
        raise ValueError(f"{name}: непідтримувані прапорці {rest}")
    return f"{name} = re.compile({rx.pattern!r}{', ' + ' | '.join(names) if names else ''})"


def generate_report_rules(commit: str = "unknown") -> str:
    import importlib

    from mediscan.constants import LABELS
    from mediscan.evaluation.report_filter import REASONS
    from mediscan.evaluation.text_metrics import PATTERNS

    sources = sorted({m for m, _ in _FUNCS})
    lines = [
        '"""Правила пост-обробки звіту NLP (API mediscan): strip_comparisons, фільтр узгодженості з класифікатором,',
        "rule-based розмітник згадок класів. Без залежностей, крім стандартної бібліотеки.",
        "",
        "АВТОГЕНЕРОВАНО `mediscan export-app` (mediscan/export/rules_gen.py) — не редагувати вручну.",
        f"Джерело: {', '.join(s.replace('.', '/') + '.py' for s in sources)} (BE/src/), коміт {commit}.",
        "",
        "Використання як в API (configs/api.yaml: strip_comparisons, report_consistency):",
        "    raw = detokenize(words)            # words — токени декодера без спецтокенів",
        "    text, removed = postprocess_report(raw, levels, strip_comparisons=True, consistency=True)",
        "levels — {клас: 'unlikely' | 'possible' | 'likely'} з рішень класифікатора.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "import re",
        "from typing import Any",
        "",
        f"LABELS = {tuple(LABELS)!r}",
        f"REASONS = {tuple(REASONS)!r}",
        "PATTERNS: dict[str, list[str]] = {",
        *[f"    {k!r}: {v!r}," for k, v in PATTERNS.items()],
        "}",
    ]
    for mod_name, names in _REGEXES:
        mod = importlib.import_module(mod_name)
        lines += [_regex_line(n, getattr(mod, n)) for n in names]
    for mod_name, names in _FUNCS:
        mod = importlib.import_module(mod_name)
        lines += ["", f"# ---------------------------------------------------------------- з {mod_name}"]
        for n in names:
            lines += ["", "", textwrap.dedent(inspect.getsource(getattr(mod, n))).rstrip()]
    return "\n".join(lines) + "\n"
