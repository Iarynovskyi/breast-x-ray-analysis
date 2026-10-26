"""Докачування текстових звітів MIMIC-CXR для NLP-моделі.

Навіщо: legacy-скрипт (legacy/run_harvest_downloads.sh) качав звіти через wget без логіна —
усі 48 741 запитів отримали 401 Unauthorized (див. data/interim/logs/wget-log.1), тож звітів
досі лише ~8.5k зі старої партії. Цей скрипт:

  1. download — качає ОДИН архів з усіма звітами (mimic-cxr-reports.zip, ~сотня МБ) замість
     50k окремих запитів; вміє докачувати після обриву (.part + HTTP Range).
     Якщо архів недоступний — режим --per-file: окремі .txt лише для потрібних study_id,
     вже скачані пропускаються.
  2. build — розбирає звіти (FINDINGS / IMPRESSION, як legacy nlp_parser.py) лише для study_id
     з наших strict-сплітів і перезаписує:
        data/processed/nlp/reports_clean.csv      (study_id, findings, impression, full_report)
        data/processed/nlp/multimodal_dataset.csv (рядки сплітів + findings/impression/full_report)
     Старі файли зберігаються поруч як *.bak_<дата>.

Запуск з теки BE (venv активовано):
    python scripts/download_reports.py            # download + build
    python scripts/download_reports.py build      # лише перебудувати CSV з уже скачаного
    python scripts/download_reports.py --per-file # якщо архів не качається

Логін/пароль PhysioNet: змінні середовища PHYSIONET_USER / PHYSIONET_PASS, інакше спитає
(пароль не відображається і нікуди не записується).
Дані під PhysioNet DUA: не комітити, не публікувати (data/ уже в .gitignore).
"""

from __future__ import annotations

import argparse
import getpass
import io
import os
import re
import sys
import tarfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = None

BE = Path(__file__).resolve().parents[1]
RAW_DIR = BE / "data" / "raw" / "mimic-cxr-reports"
SPLITS_DIR = BE / "data" / "processed" / "splits" / "strict_v2"
NLP_DIR = BE / "data" / "processed" / "nlp"

PROJECT_URL = "https://physionet.org/files/mimic-cxr/2.1.0/"
ARCHIVES = ["mimic-cxr-reports.zip", "mimic-cxr-reports.tar.gz"]  # сторінка проєкту згадує обидві назви
STUDY_RE = re.compile(r"s(\d+)\.txt$")
UA = {"User-Agent": "Wget/1.21.3", "Accept": "*/*"}


# --------------------------------------------------------------------------- авторизація
def make_session() -> requests.Session:
    user = os.environ.get("PHYSIONET_USER") or input("PhysioNet username: ").strip()
    password = os.environ.get("PHYSIONET_PASS") or getpass.getpass("PhysioNet password: ")
    s = requests.Session()
    s.auth = (user, password)
    s.headers.update(UA)
    return s


def check_auth(s: requests.Session) -> None:
    r = s.get(PROJECT_URL, timeout=30)
    if r.status_code == 401:
        sys.exit("❌ 401: неправильний логін/пароль PhysioNet.")
    if r.status_code == 403:
        sys.exit("❌ 403: нема доступу до проєкту mimic-cxr (звіти — окремий проєкт від mimic-cxr-jpg; "
                 "перевір, що DUA підписана саме для MIMIC-CXR).")
    r.raise_for_status()
    print("✅ Авторизація на PhysioNet успішна")


# --------------------------------------------------------------------------- потрібні study_id
def load_splits() -> pd.DataFrame:
    parts = []
    for name in ("train", "val", "test"):
        df = pd.read_csv(SPLITS_DIR / f"strict_{name}.csv")
        df["_split"] = name
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def needed_studies(splits: pd.DataFrame) -> pd.DataFrame:
    return splits[["subject_id", "study_id"]].drop_duplicates()


# --------------------------------------------------------------------------- 1а. архів
def download_archive(s: requests.Session) -> Path | None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name in ARCHIVES:
        final = RAW_DIR / name
        if final.exists() and final.stat().st_size > 0:
            print(f"⏭️  Архів уже є: {final}")
            return final
        url = PROJECT_URL + name
        head = s.head(url, timeout=30, allow_redirects=True)
        if head.status_code == 404:
            print(f"   {name}: 404, пробую інший варіант")
            continue
        head.raise_for_status()
        total = int(head.headers.get("Content-Length", 0)) or None
        part = final.with_suffix(final.suffix + ".part")
        for attempt in range(1, 31):
            done = part.stat().st_size if part.exists() else 0
            if total and done >= total:
                break
            headers = {"Range": f"bytes={done}-"} if done else {}
            try:
                with s.get(url, headers=headers, stream=True, timeout=60) as r:
                    if done and r.status_code == 200:  # сервер ігнорує Range — починаємо заново
                        done = 0
                        part.unlink(missing_ok=True)
                    r.raise_for_status()
                    bar = tqdm(total=total, initial=done, unit="B", unit_scale=True, desc=name) if tqdm else None
                    with open(part, "ab") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                            if bar:
                                bar.update(len(chunk))
                    if bar:
                        bar.close()
                if not total or part.stat().st_size >= total:
                    break
            except (requests.RequestException, OSError) as e:
                wait = min(60, 5 * attempt)
                print(f"   обрив ({e.__class__.__name__}), докачую через {wait} с… (спроба {attempt}/30)")
                time.sleep(wait)
        else:
            sys.exit("❌ Не вдалося докачати архів за 30 спроб — просто запусти скрипт ще раз, він продовжить.")
        part.replace(final)
        print(f"✅ Архів скачано: {final} ({final.stat().st_size / 1e6:.1f} МБ)")
        return final
    return None


# --------------------------------------------------------------------------- 1б. окремі файли
def txt_path(subject_id: int, study_id: int) -> Path:
    sub = str(subject_id)
    return RAW_DIR / "files" / f"p{sub[:2]}" / f"p{sub}" / f"s{study_id}.txt"


def download_per_file(s: requests.Session, studies: pd.DataFrame, workers: int) -> None:
    todo = [(int(a), int(b)) for a, b in studies.itertuples(index=False) if not txt_path(a, b).exists()]
    print(f"📋 Потрібно звітів: {len(studies)}, уже є: {len(studies) - len(todo)}, качаємо: {len(todo)}")
    failed = []

    def one(sub: int, study: int):
        p = txt_path(sub, study)
        url = f"{PROJECT_URL}files/p{str(sub)[:2]}/p{sub}/s{study}.txt"
        for attempt in range(4):
            try:
                r = s.get(url, timeout=30)
                if r.status_code == 404:
                    return study, "404"
                r.raise_for_status()
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".tmp")
                tmp.write_bytes(r.content)
                tmp.replace(p)
                return study, "ok"
            except requests.RequestException as e:
                last = e
                time.sleep(2 * (attempt + 1))
        return study, f"error: {last.__class__.__name__}"

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, a, b) for a, b in todo]
        it = as_completed(futs)
        for fut in tqdm(it, total=len(futs), desc="Звіти") if tqdm else it:
            study, status = fut.result()
            if status != "ok":
                failed.append((study, status))
    if failed:
        out = BE / "data" / "interim" / "downloads" / "report_failures.csv"
        pd.DataFrame(failed, columns=["study_id", "reason"]).to_csv(out, index=False)
        print(f"⚠️  Не скачано {len(failed)} — список у {out}. Повторний запуск докачає їх.")


# --------------------------------------------------------------------------- 2. розбір
def extract_section(text: str, section: str) -> str:
    """Текст секції до наступного заголовка `ВЕЛИКИМИ:`.

    Виправлення legacy nlp_parser: у MIMIC заголовки зазвичай з відступом (" IMPRESSION:"),
    а legacy-регекс шукав заголовок лише з початку рядка — тож у ~56% звітів IMPRESSION
    потрапляв усередину findings і дублювався у full_report.
    """
    m = re.search(rf"\b{section}:\s*(.*?)(?=(?:^[ \t]*[A-Z][A-Z \t]+:)|\Z)", text, re.MULTILINE | re.DOTALL)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def iter_reports(wanted: set[int]):
    """(study_id, текст) з архіву і/або з окремих .txt — лише для потрібних study_id."""
    seen: set[int] = set()
    for name in ARCHIVES:
        arc = RAW_DIR / name
        if not arc.exists():
            continue
        if name.endswith(".zip"):
            with zipfile.ZipFile(arc) as z:
                for info in z.infolist():
                    m = STUDY_RE.search(info.filename)
                    if m and int(m.group(1)) in wanted and int(m.group(1)) not in seen:
                        seen.add(int(m.group(1)))
                        yield int(m.group(1)), z.read(info).decode("utf-8", errors="replace")
        else:
            with tarfile.open(arc, "r:gz") as t:
                for member in t:
                    m = STUDY_RE.search(member.name)
                    if member.isfile() and m and int(m.group(1)) in wanted and int(m.group(1)) not in seen:
                        seen.add(int(m.group(1)))
                        f = t.extractfile(member)
                        yield int(m.group(1)), io.TextIOWrapper(f, encoding="utf-8", errors="replace").read()
    files_dir = RAW_DIR / "files"
    if files_dir.exists():
        for p in files_dir.rglob("s*.txt"):
            m = STUDY_RE.search(p.name)
            if m and int(m.group(1)) in wanted and int(m.group(1)) not in seen:
                seen.add(int(m.group(1)))
                yield int(m.group(1)), p.read_text(encoding="utf-8", errors="replace")


def build(splits: pd.DataFrame) -> None:
    wanted = set(splits["study_id"].astype(int))
    rows, no_sections = [], 0
    it = iter_reports(wanted)
    for study_id, text in (tqdm(it, total=len(wanted), desc="Розбір звітів") if tqdm else it):
        findings, impression = extract_section(text, "FINDINGS"), extract_section(text, "IMPRESSION")
        if findings or impression:
            rows.append({"study_id": study_id, "findings": findings, "impression": impression,
                         "full_report": f"{findings} {impression}".strip()})
        else:
            no_sections += 1
    if not rows:
        sys.exit("❌ Не знайдено жодного звіту — спершу скачай (python scripts/download_reports.py).")

    reports = pd.DataFrame(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    NLP_DIR.mkdir(parents=True, exist_ok=True)
    for fname in ("reports_clean.csv", "multimodal_dataset.csv"):
        old = NLP_DIR / fname
        if old.exists():
            old.replace(NLP_DIR / f"{fname}.bak_{stamp}")

    reports.to_csv(NLP_DIR / "reports_clean.csv", index=False)
    pairs = splits.drop(columns=["download_url"], errors="ignore").merge(reports, on="study_id", how="inner")
    pairs.drop(columns=["_split"]).to_csv(NLP_DIR / "multimodal_dataset.csv", index=False)

    print(f"\n✅ Звітів зі секціями: {len(reports)} з {len(wanted)} потрібних study "
          f"(без FINDINGS/IMPRESSION: {no_sections}, не знайдено: {len(wanted) - len(reports) - no_sections})")
    print("   Пар знімок–звіт по сплітах:", pairs["_split"].value_counts().reindex(["train", "val", "test"]).to_dict())
    print(f"   Записано: {NLP_DIR / 'reports_clean.csv'}, {NLP_DIR / 'multimodal_dataset.csv'}")
    print(f"   Старі версії: *.bak_{stamp}")


# --------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", choices=["all", "download", "build"], default="all")
    ap.add_argument("--per-file", action="store_true", help="качати окремі .txt замість архіву")
    ap.add_argument("--workers", type=int, default=4, help="паралельні запити в --per-file (не завищуй: ліміт PhysioNet)")
    args = ap.parse_args()

    splits = load_splits()
    if args.step in ("all", "download"):
        s = make_session()
        check_auth(s)
        if args.per_file or download_archive(s) is None:
            if not args.per_file:
                print("⚠️  Архів не знайдено — перемикаюсь на окремі файли")
            download_per_file(s, needed_studies(splits), args.workers)
    if args.step in ("all", "build"):
        build(splits)


if __name__ == "__main__":
    main()
