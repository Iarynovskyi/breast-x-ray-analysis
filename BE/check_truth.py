import pandas as pd
import os


def check_ground_truth():
    # ID нашої фотографії (назва файлу без .jpg)
    target_dicom = "5646fa37-c3ac1aa2-cc4eaab9-3c9f7031-30c734fe"

    print(f"\n{'=' * 80}")
    print(f"🔍 ДЕТЕКТОР ПРАВДИ ДЛЯ ЗНІМКА: {target_dicom}.jpg")
    print(f"{'=' * 80}")

    # ==========================================
    # 1. ПЕРЕВІРКА: ЧИ БАЧИЛА МОДЕЛЬ ЦЕ ФОТО?
    # ==========================================
    train_csv_path = os.path.join('data', 'mini_metadata_labels_final.csv')
    if os.path.exists(train_csv_path):
        train_df = pd.read_csv(train_csv_path)
        if target_dicom in train_df['dicom_id'].values:
            print("⚠️ СТАТУС НАВЧАННЯ: Модель БАЧИЛА цю фотографію під час тренування (Можливе запам'ятовування).")
        else:
            print("✅ СТАТУС НАВЧАННЯ: Це абсолютно НОВЕ фото. Модель його НІКОЛИ не бачила!")

    # ==========================================
    # 2. ШУКАЄМО STUDY_ID ЗА DICOM_ID
    # ==========================================
    meta_path = os.path.join('data', 'mimic-cxr-2.0.0-metadata.csv.gz')
    meta_df = pd.read_csv(meta_path)

    patient_meta = meta_df[meta_df['dicom_id'] == target_dicom]
    if patient_meta.empty:
        print("❌ Помилка: Цього dicom_id взагалі немає в офіційній мета-базі MIT.")
        return

    target_study_id = patient_meta.iloc[0]['study_id']
    print(f"📌 Знайдено Study ID (Номер візиту): {target_study_id}")

    # ==========================================
    # 3. ШУКАЄМО ДІАГНОЗ (ВИВОДИМО ВСІ 14)
    # ==========================================
    # Якщо ти назвав свій файл по-іншому, зміни назву тут:
    new_labels_path = os.path.join('data', 'mimic-cxr-2.0.0-chexpert.csv.gz')

    labels_df = pd.read_csv(new_labels_path)
    patient_labels = labels_df[labels_df['study_id'] == target_study_id]

    print("\n📋 ОФІЦІЙНІ ДІАГНОЗИ ЛІКАРІВ (CheXpert Labels):")
    print("-" * 50)

    if patient_labels.empty:
        print("❌ Для цього візиту немає оцінок у базі.")
    else:
        # Беремо перший рядок і замінюємо порожні значення (NaN) та невизначеності (-1) на 0
        row = patient_labels.iloc[0].fillna(0.0).replace(-1.0, 1.0)

        # Стандартні 14 хвороб (як вони називаються в офіційному chexpert.csv)
        diseases = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
            'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
            'Lung Opacity', 'No Finding', 'Pleural Effusion',
            'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
        ]

        # Виводимо їх акуратно в стовпчик
        for disease in diseases:
            # Перевіряємо, чи є ця колонка в файлі (бо ти казав, що у тебе Airspace Opacity замість Lung Opacity)
            col_name = disease
            if disease not in row.index and disease == 'Lung Opacity' and 'Airspace Opacity' in row.index:
                col_name = 'Airspace Opacity'

            if col_name in row.index:
                is_sick = row[col_name] == 1.0
                status = "✅ Є ХВОРОБА" if is_sick else "❌ НЕМАЄ"
                print(f" {disease:<28}: {status}")

    # ==========================================
    # 4. ШУКАЄМО ОРИГІНАЛЬНИЙ ТЕКСТОВИЙ ЗВІТ
    # ==========================================
    reports_path = os.path.join('data', 'reports_clean.csv')
    if os.path.exists(reports_path):
        reports_df = pd.read_csv(reports_path)
        patient_report = reports_df[reports_df['study_id'] == target_study_id]

        print("\n👨‍⚕️ ФАКТИЧНИЙ ЗВІТ ЛІКАРЯ (Текст):")
        print("-" * 50)
        if not patient_report.empty:
            print(patient_report.iloc[0]['full_report'].replace('. ', '.\n'))
        else:
            print("Текст звіту для цього пацієнта ще не завантажено.")

    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    check_ground_truth()