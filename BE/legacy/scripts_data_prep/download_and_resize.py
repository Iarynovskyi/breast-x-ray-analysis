import os
import sys
import cv2
import getpass
import requests
import numpy as np
import pandas as pd
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir) if "scripts" in script_dir else script_dir

BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/"
TARGET_LONG_SIDE = 256   # відповідає LongestMaxSize(256)
JPEG_QUALITY = 95
MAX_WORKERS = 8          # кількість паралельних потоків


def resize_keep_aspect(img, long_side):
    """Зберігає пропорції — рівно те саме, що робить A.LongestMaxSize у main.py"""
    h, w = img.shape[:2]
    scale = long_side / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_LINEAR)
    return img


def download_one(jpg_path, session, dest_root):
    dest_path = os.path.join(dest_root, jpg_path)
    if os.path.exists(dest_path):
        return jpg_path, "skipped"

    url = BASE_URL + jpg_path
    try:
        resp = session.get(url, timeout=25)
        resp.raise_for_status()

        raw = np.frombuffer(resp.content, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if img is None or min(img.shape[:2]) < 50:
            return jpg_path, "decode_failed"

        img = resize_keep_aspect(img, TARGET_LONG_SIDE)

        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        ok = cv2.imwrite(dest_path, img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return jpg_path, "write_failed"

        # Швидка верифікація цілісності
        check = cv2.imread(dest_path)
        if check is None:
            os.remove(dest_path)
            return jpg_path, "verify_failed"

        return jpg_path, "ok"
    except Exception as e:
        return jpg_path, f"error: {e}"


def create_physionet_session(user, password):
    session = requests.Session()
    session.auth = (user, password)
    
    # Маскуємося під реальний браузер (захист від 403 Forbidden)
    session.headers.clear()
    session.headers.update({
    "User-Agent": "Wget/1.21.3",
    "Accept": "*/*",
    "Connection": "Keep-Alive"
})
    
    # Пул з'єднань і повторні спроби при обривах
    retries = Retry(total=3, backoff_factor=0.5, status_forcelist=[500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=MAX_WORKERS * 2, pool_maxsize=MAX_WORKERS * 2, max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    
    return session


def download_and_resize_dataset(metadata_csv):
    df = pd.read_csv(metadata_csv)
    paths = df['jpg_path'].tolist()
    print(f"\n📋 Завантажено метаданих: {len(paths)} файлів")

    user = os.environ.get('PHYSIONET_USER') or input("PhysioNet username: ").strip()
    password = os.environ.get('PHYSIONET_PASS') or getpass.getpass("PhysioNet password: ")
    
    session = create_physionet_session(user, password)

    # 1. Швидка перевірка авторизації на 1 файлі
    print("\n🔍 Перевірка зв'язку та авторизації на PhysioNet...")
    test_url = BASE_URL + paths[0]
    try:
        test_resp = session.get(test_url, timeout=15)
        if test_resp.status_code == 401:
            print("❌ ПОМИЛКА 401: Неправильний логін або пароль від PhysioNet!")
            return
        elif test_resp.status_code == 403:
            print("❌ ПОМИЛКА 403: Доступ заборонено. Перевір, чи підписана DUA для MIMIC-CXR на цьому акаунті.")
            return
        test_resp.raise_for_status()
        print("✅ Авторизація успішна! Починаємо паралельне завантаження...\n")
    except Exception as e:
        print(f"❌ Не вдалося з'єднатися: {e}")
        return

    results = {"ok": 0, "skipped": 0, "failed": []}

    # 2. Паралельне викачування зі стисненням
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(download_one, p, session, project_root): p for p in paths}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Завантаження + стиснення"):
            jpg_path, status = future.result()
            if status == "ok":
                results["ok"] += 1
            elif status == "skipped":
                results["skipped"] += 1
            else:
                results["failed"].append((jpg_path, status))

    print(f"\n✅ Успішно завантажено та стиснуто: {results['ok']}")
    print(f"⏭️  Пропущено (вже були на диску): {results['skipped']}")
    print(f"❌ Провалено: {len(results['failed'])}")

    if results["failed"]:
        fail_path = os.path.join(project_root, 'data', 'download_failures.csv')
        pd.DataFrame(results["failed"], columns=["jpg_path", "reason"]).to_csv(fail_path, index=False)
        print(f"   → список провалів збережено у: {fail_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='data/targeted_new_metadata.csv',
                        help="CSV з колонкою jpg_path, який визначає, що качати")
    args = parser.parse_args()
    csv_path = args.csv if os.path.isabs(args.csv) else os.path.join(project_root, args.csv)
    download_and_resize_dataset(csv_path)