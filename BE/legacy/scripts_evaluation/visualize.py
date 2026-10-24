import os
import sys
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from mediscan.models.classifier import MIMICDenseNet
from mediscan.data.dataset import MIMICDataset
from mediscan.data.transforms import get_transforms

UKR_LABELS = {
    'Atelectasis': 'Ателектаз',
    'Cardiomegaly': 'Кардіомегалія (Збільшене серце)',
    'Consolidation': 'Консолідація',
    'Edema': 'Набряк легень',
    'Enlarged Cardiomediastinum': 'Розширення середостіння',
    'Fracture': 'Перелом',
    'Lung Lesion': 'Ураження легень',
    'Lung Opacity': 'Затемнення в легенях',
    'No Finding': 'Без патологій',
    'Pleural Effusion': 'Плевральний випіт',
    'Pleural Other': 'Інші плевральні патології',
    'Pneumonia': 'Пневмонія',
    'Pneumothorax': 'Пневмоторакс',
    'Support Devices': 'Медичні пристрої'
}


def visualize_model_attention(image_index=1, target_class_idx=5):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    print("Downloading model weights and preparing the dataset")
    model = MIMICDenseNet(num_classes=14, pretrained=False)
    weights_path = os.path.join(project_root, 'weights', 'curriculum_weights.pth')

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights were not found: {weights_path}")

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    csv_path = os.path.join(project_root, 'data', 'mini_metadata_labels_final.csv')
    df = pd.read_csv(csv_path)

    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(project_root, x)))
    df = df[existing_files].copy()

    dataset = MIMICDataset(df, image_dir=project_root, transform=get_transforms(is_train=False))

    input_tensor, real_labels = dataset[image_index]
    input_tensor_batch = input_tensor.unsqueeze(0).to(device)

    file_path = dataset.dataframe.iloc[image_index]['jpg_path']
    print(f"\n Finding in this photo: {file_path}")

    print("\n Real ills of patient :")
    for disease, is_sick in zip(dataset.labels, real_labels):
        if is_sick.item() == 1.0:
            print(f"- {disease}")
    print("-------------------------------------------\n")

    target_layers = [model.model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    targets = [ClassifierOutputTarget(target_class_idx)]

    with torch.no_grad():
        outputs = model(input_tensor_batch)
        probabilities = torch.sigmoid(outputs)[0]
        confidence = probabilities[target_class_idx].item() * 100

    is_actually_present = bool(real_labels[target_class_idx].item())

    grayscale_cam = cam(input_tensor=input_tensor_batch, targets=targets)
    grayscale_cam = grayscale_cam[0, :]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img_for_vis = input_tensor.cpu().numpy().transpose(1, 2, 0)
    img_for_vis = std * img_for_vis + mean
    img_for_vis = np.clip(img_for_vis, 0, 1)

    visualization = show_cam_on_image(img_for_vis, grayscale_cam, use_rgb=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].imshow(img_for_vis)
    axes[0].set_title('Original', fontsize=14)
    axes[0].axis('off')

    axes[0].text(0.03, 0.97, 'П', color='white', transform=axes[0].transAxes,
                 fontsize=12, fontweight='bold', va='top', bbox=dict(facecolor='black', alpha=0.5))
    axes[0].text(0.97, 0.97, 'Л', color='white', transform=axes[0].transAxes,
                 fontsize=12, fontweight='bold', ha='right', va='top', bbox=dict(facecolor='black', alpha=0.5))

    eng_name = dataset.labels[target_class_idx]
    ukr_name = UKR_LABELS.get(eng_name, eng_name)

    axes[1].imshow(visualization)

    status_text = "Yes" if is_actually_present else "No"
    title_text = f"Looking forward: {ukr_name}\n Real conclusion: {status_text}\n Model confident: {confidence:.1f}%"

    axes[1].set_title(title_text, fontsize=14, pad=15)
    axes[1].axis('off')

    axes[1].text(0.03, 0.97, 'П', color='white', transform=axes[1].transAxes,
                 fontsize=14, fontweight='bold', va='top', bbox=dict(facecolor='black', alpha=0.5))
    axes[1].text(0.97, 0.97, 'Л', color='white', transform=axes[1].transAxes,
                 fontsize=14, fontweight='bold', ha='right', va='top', bbox=dict(facecolor='black', alpha=0.5))

    plt.tight_layout()
    fig.subplots_adjust(top=0.85)
    plt.show()


if __name__ == "__main__":
    visualize_model_attention(image_index=5, target_class_idx=13)