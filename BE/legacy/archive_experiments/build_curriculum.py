import pandas as pd
import numpy as np
import os


def build_curriculum_datasets():
    print("📊 АНАЛІЗ БАЗИ ТА СТВОРЕННЯ НАВЧАЛЬНОЇ ПРОГРАМИ (CURRICULUM)")

    # МАГІЯ ШЛЯХІВ: Автоматично визначаємо корінь проєкту
    # __file__ - це шлях до цього скрипта (scripts_data_prep/build_curriculum.py)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Піднімаємось на один рівень вгору (у папку breast-x-ray-analysis)
    project_root = os.path.dirname(script_dir)

    # Завантажуємо CSV
    csv_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Файл {csv_path} не знайдено!")

    df = pd.read_csv(csv_path)

    # Перевіряємо наявність картинок відносно кореня проєкту
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()
    print(f"Доступно реальних фото на диску: {len(df)}")

    diseases = [
        'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
        'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
        'Lung Opacity', 'Pleural Effusion', 'Pleural Other',
        'Pneumonia', 'Pneumothorax', 'Support Devices'
    ]

    healthy_df = df[df['No Finding'] == 1.0].copy()
    print(f"Кількість абсолютно здорових пацієнтів: {len(healthy_df)}")

    disease_counts = df[diseases].sum().sort_values(ascending=False)
    sorted_diseases = disease_counts.index.tolist()

    print("\nПорядок вивчення хвороб (від простих до складних):")
    for i, d in enumerate(sorted_diseases):
        print(f" {i + 1}. {d} ({int(disease_counts[d])} фото)")

    phases = [
        sorted_diseases[:1],  # Фаза 1
        sorted_diseases[:3],  # Фаза 2
        sorted_diseases[:7],  # Фаза 3
        sorted_diseases  # Фаза 4
    ]

    output_dir = os.path.join(project_root, 'data')

    for phase_idx, active_diseases in enumerate(phases):
        print(f"\n--- Підготовка Фази {phase_idx + 1} ---")
        print(f"Активні хвороби: {active_diseases}")

        phase_dataframes = [healthy_df]
        target_count = len(healthy_df)

        for disease in active_diseases:
            disease_df = df[df[disease] == 1.0].copy()
            current_count = len(disease_df)

            if current_count == 0:
                continue

            if current_count < target_count:
                multiplier = target_count // current_count
                remainder = target_count % current_count
                oversampled_df = pd.concat([disease_df] * multiplier + [disease_df.sample(remainder, replace=True)])
            else:
                oversampled_df = disease_df.sample(target_count)

            phase_dataframes.append(oversampled_df)

        phase_final_df = pd.concat(phase_dataframes).sample(frac=1.0, random_state=42).reset_index(drop=True)

        filename = os.path.join(output_dir, f'curriculum_phase_{phase_idx + 1}.csv')
        phase_final_df.to_csv(filename, index=False)
        print(f"Створено датасет {filename} (Всього фото: {len(phase_final_df)})")


if __name__ == "__main__":
    build_curriculum_datasets()