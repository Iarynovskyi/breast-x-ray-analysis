import os
import sys
import matplotlib.pyplot as plt
import numpy as np

# Налаштування стилю для наукової публікації
plt.style.use('seaborn-v0_8-paper' if 'seaborn-v0_8-paper' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
output_dir = os.path.join(project_root, 'data', 'plots')
os.makedirs(output_dir, exist_ok=True)


# ==============================================================================
# ГРАФІК 1: Curriculum Learning (Динаміка Loss та AUROC по 4 Фазах)
# ==============================================================================
def plot_curriculum_metrics():
    epochs = list(range(1, 13))

    # Точні дані з наших логів терміналу
    train_loss = [0.0775, 0.0568, 0.0478,  # Фаза 1
                  0.1504, 0.1273, 0.1134,  # Фаза 2
                  0.2797, 0.2360, 0.2021,  # Фаза 3
                  0.3151, 0.2405, 0.1902]  # Фаза 4

    val_loss = [0.0604, 0.0548, 0.0544,
                0.1382, 0.1295, 0.1190,
                0.2435, 0.2064, 0.1750,
                0.2331, 0.1766, 0.1349]

    auroc_scores = [0.8782, 0.8912, 0.8889,
                    0.8273, 0.8623, 0.8902,
                    0.8583, 0.9114, 0.9423,
                    0.9475, 0.9752, 0.9881]

    fig, ax1 = plt.subplots(figsize=(10, 5), dpi=300)

    # Лінії Loss
    color = 'tab:red'
    ax1.set_xlabel('Епохи навчання (Розбиті на 4 Фази Curriculum)')
    ax1.set_ylabel('Функція втрат (Loss)', color=color)
    l1 = ax1.plot(epochs, train_loss, 'o--', color='crimson', label='Train Loss', linewidth=2)
    l2 = ax1.plot(epochs, val_loss, 's-', color='darkred', label='Validation Loss', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color)

    # Розділові лінії для фаз
    for phase_step in [3.5, 6.5, 9.5]:
        ax1.axvline(x=phase_step, color='gray', linestyle=':', alpha=0.7)

    # Додаємо тексти фаз
    ax1.text(2, 0.33, 'Фаза 1\n(1 хвороба)', ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.text(5, 0.33, 'Фаза 2\n(3 хвороби)', ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.text(8, 0.33, 'Фаза 3\n(7 хвороб)', ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax1.text(11, 0.33, 'Фаза 4\n(Всі 13 хвороб)', ha='center', fontsize=9,
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # Права вісь для AUROC (Виправлено тире)
    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Якість класифікації (Mean AUROC)', color=color)
    l3 = ax2.plot(epochs, auroc_scores, '^-', color='dodgerblue', label='Validation AUROC', linewidth=2.5)
    ax2.tick_params(axis='y', labelcolor=color)
    ax2.set_ylim(0.75, 1.0)

    # Об'єднана легенда
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc='center left')

    plt.title('Динаміка навчання CV моделі за методом Curriculum Learning', fontsize=12, pad=15)
    fig.tight_layout()

    file_path = os.path.join(output_dir, 'cv_curriculum_learning_curve.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"✅ Збережено графік 1: {file_path}")


# ==============================================================================
# ГРАФІК 2: Динаміка падіння Loss для кастомного LSTM декодера
# ==============================================================================
def plot_nlp_loss():
    epochs = list(range(1, 16))
    nlp_train_loss = [5.0994, 3.8575, 3.3577, 3.0553, 2.8521,
                      2.6935, 2.5684, 2.4661, 2.3815, 2.2941,
                      2.2277, 2.1548, 2.0967, 2.0432, 1.9847]

    plt.figure(figsize=(9, 4.5), dpi=300)
    plt.plot(epochs, nlp_train_loss, 'o-', color='teal', linewidth=2.5, markersize=6, label='CrossEntropy Loss')

    plt.title('Крива навчання кастомної мовної моделі (LSTM Medical Scribe)', fontsize=12, pad=15)
    plt.xlabel('Епоха навчання')
    plt.ylabel('Помилка генерації (Train Loss)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(epochs)

    plt.annotate(f'Старт: {nlp_train_loss[0]:.2f}', xy=(1, nlp_train_loss[0]), xytext=(1.5, 4.5),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

    plt.annotate(f'Фінал: {nlp_train_loss[-1]:.2f}', xy=(15, nlp_train_loss[-1]), xytext=(13.5, 2.8),
                 arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=6))

    plt.legend()
    plt.tight_layout()

    file_path = os.path.join(output_dir, 'nlp_lstm_loss_curve.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"✅ Збережено графік 2: {file_path}")


# ==============================================================================
# ГРАФІК 3: Оптимальні пороги спрацювання для 14 патологій (Thresholds)
# ==============================================================================
def plot_optimal_thresholds():
    thresholds_data = {
        'Пневмоторакс': 30.4,
        'Без патологій': 31.1,
        'Консолідація': 33.9,
        'Розширення середост.': 34.8,
        'Затемнення в легенях': 42.9,
        'Перелом': 43.5,
        'Кардіомегалія': 45.3,
        'Ураження легень': 45.9,
        'Ателектаз': 46.1,
        'Плевральний випіт': 47.6,
        'Медичні пристрої': 47.9,
        'Пневмонія': 49.1,
        'Набряк легень': 50.7,
        'Інші плевральні': 56.0
    }

    labels = list(thresholds_data.keys())
    values = list(thresholds_data.values())

    plt.figure(figsize=(10, 6), dpi=300)
    bars = plt.barh(labels, values, color='skyblue', edgecolor='navy', alpha=0.8)

    plt.axvline(x=50, color='red', linestyle='--', linewidth=1.5, label='Стандартний поріг (50%)')

    plt.title('Розраховані оптимальні пороги (F1-Optimal Thresholds) для 14 патологій', fontsize=12, pad=15)
    plt.xlabel('Оптимальний поріг впевненості (%)')
    plt.xlim(0, 70)
    plt.grid(axis='x', linestyle='--', alpha=0.7)

    for bar in bars:
        width = bar.get_width()
        plt.text(width + 1, bar.get_y() + bar.get_height() / 2, f'{width:.1f}%',
                 va='center', ha='left', fontsize=9, fontweight='bold')

    plt.legend(loc='lower right')
    plt.tight_layout()

    file_path = os.path.join(output_dir, 'optimal_thresholds_bar_chart.png')
    plt.savefig(file_path, dpi=300)
    plt.close()
    print(f"✅ Збережено графік 3: {file_path}")


if __name__ == "__main__":
    print("🎨 ГЕНЕРАЦІЯ НАУКОВИХ ГРАФІКІВ ДЛЯ ДИПЛОМУ...")
    plot_curriculum_metrics()
    plot_nlp_loss()
    plot_optimal_thresholds()
    print("\n🎉 Усі графіки у високій якості (300 DPI) збережено в папку BE/data/plots/")