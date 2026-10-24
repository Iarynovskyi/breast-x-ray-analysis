import torch
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from mediscan.models.classifier import MIMICDenseNet
from main_legacy import create_mini_mimic, preprocess_labels
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms


def visualize_expert():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    print("Завантаження моделі-експерта з Плеврального випоту...")
    # УВАГА: num_classes=1, бо це наш бінарний експерт!
    model = MIMICDenseNet(num_classes=1, pretrained=False)
    model.load_state_dict(torch.load('expert_pleural_effusion.pth', map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    raw_df = create_mini_mimic()
    df = preprocess_labels(raw_df)
    dataset = MIMICDataset(df, image_dir="..", transform=get_transforms(is_train=False))

    # ШУКАЄМО ПАЦІЄНТА З ХВОРОБОЮ (Плевральний випіт має індекс 9 у списку)
    print("Шукаємо пацієнта з підтвердженим Плевральним випотом...")
    target_idx = -1
    for i in range(len(dataset)):
        _, labels = dataset[i]
        if labels[9].item() == 1.0:  # Якщо хвороба є
            target_idx = i
            break

    if target_idx == -1:
        print("Не знайдено жодного пацієнта з цією хворобою у вибірці!")
        return

    input_tensor, real_labels = dataset[target_idx]
    input_tensor_batch = input_tensor.unsqueeze(0).to(device)
    file_path = dataset.dataframe.iloc[target_idx]['jpg_path']

    print(f"Знайдено! Файл: {file_path}")

    # Отримуємо впевненість моделі
    with torch.no_grad():
        output = model(input_tensor_batch)
        prob = torch.sigmoid(output).item() * 100

    # Налаштовуємо Grad-CAM
    target_layers = [model.model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    # Оскільки вихід у нас 1 (бінарний), то target_class_idx завжди 0
    targets = [ClassifierOutputTarget(0)]

    grayscale_cam = cam(input_tensor=input_tensor_batch, targets=targets)[0, :]

    # Денормалізація картинки
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_for_vis = input_tensor.cpu().numpy().transpose(1, 2, 0)
    img_for_vis = std * img_for_vis + mean
    img_for_vis = np.clip(img_for_vis, 0, 1)

    visualization = show_cam_on_image(img_for_vis, grayscale_cam, use_rgb=True)

    # Візуалізація
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].imshow(img_for_vis)
    axes[0].set_title('Оригінальний рентген', fontsize=14)
    axes[0].axis('off')
    axes[0].text(0.03, 0.97, 'П', color='white', transform=axes[0].transAxes, fontsize=14, fontweight='bold', va='top')
    axes[0].text(0.97, 0.97, 'Л', color='white', transform=axes[0].transAxes, fontsize=14, fontweight='bold',
                 ha='right', va='top')

    axes[1].imshow(visualization)
    axes[1].set_title(
        f"ЕКСПЕРТ: Плевральний випіт\nВпевненість моделі: {prob:.1f}%\n(Червона зона - місце скупчення рідини)",
        fontsize=14, pad=15)
    axes[1].axis('off')
    axes[1].text(0.03, 0.97, 'П', color='white', transform=axes[1].transAxes, fontsize=14, fontweight='bold', va='top')
    axes[1].text(0.97, 0.97, 'Л', color='white', transform=axes[1].transAxes, fontsize=14, fontweight='bold',
                 ha='right', va='top')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_expert()