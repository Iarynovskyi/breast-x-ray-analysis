import os
import sys
import cv2
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)

from mediscan.models.classifier import MIMICDenseNet
from mediscan.data.transforms import get_transforms

ALL_LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]

UKR_LABELS = {
    'Atelectasis': 'Ателектаз', 'Cardiomegaly': 'Кардіомегалія', 'Consolidation': 'Консолідація',
    'Edema': 'Набряк легень', 'Enlarged Cardiomediastinum': 'Розширення середостіння',
    'Fracture': 'Перелом', 'Lung Lesion': 'Ураження легень', 'Lung Opacity': 'Затемнення в легенях',
    'No Finding': 'Без патологій', 'Pleural Effusion': 'Плевральний випіт',
    'Pleural Other': 'Інші плевральні патології', 'Pneumonia': 'Пневмонія',
    'Pneumothorax': 'Пневмоторакс', 'Support Devices': 'Медичні пристрої'
}


def test_cv_only(image_path):
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    if not os.path.exists(image_path):
        print(f"Didn't find the file: {image_path}")
        return

    cv_model = MIMICDenseNet(num_classes=14, pretrained=False)
    cv_weights = os.path.join(project_root, 'weights', 'curriculum_weights.pth')
    cv_model.load_state_dict(torch.load(cv_weights, map_location=device, weights_only=True))
    cv_model.to(device)
    cv_model.eval()

    thresh_path = os.path.join(project_root, 'data', 'optimal_thresholds.json')
    with open(thresh_path, 'r') as f:
        thresholds = json.load(f)

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    transform = get_transforms(is_train=False)
    image_tensor = transform(image=image)['image'].unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = cv_model(image_tensor)
        probs = torch.sigmoid(outputs)[0].cpu().numpy()

    all_predictions = []
    for i, disease in enumerate(ALL_LABELS):
        prob = probs[i]
        thresh = thresholds.get(disease, 0.5)
        ukr_name = UKR_LABELS.get(disease, disease)
        is_detected = prob >= thresh
        all_predictions.append((i, prob, thresh, disease, ukr_name, is_detected))

    all_predictions.sort(key=lambda x: x[1], reverse=True)

    print("\n All 14:")
    print(f" {'prediction':<25} | {'thresholds':<7} | Status")
    print("-" * 65)

    detected_diseases = []
    for i, prob, thresh, disease, ukr_name, is_detected in all_predictions:
        if is_detected:
            print(f" 🔴 {prob * 100:5.1f}% | {ukr_name:<20} | Поріг: {thresh * 100:4.1f}% | FIND")
            if disease != 'No Finding':
                detected_diseases.append((i, prob, thresh, disease, ukr_name))
        else:
            print(f" 🟢 {prob * 100:5.1f}% | {ukr_name:<20} | Поріг: {thresh * 100:4.1f}% | NO FIND")

    if not detected_diseases:
        print("\n Patient is healthy! No findings detected above thresholds")
        return

    print("\n Generating Grad-CAM visualizations for detected diseases")
    target_layers = [cv_model.model.features[-1]]
    cam = GradCAM(model=cv_model, target_layers=target_layers)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_for_vis = image_tensor[0].cpu().numpy().transpose(1, 2, 0)
    img_for_vis = std * img_for_vis + mean
    img_for_vis = np.clip(img_for_vis, 0, 1)

    if len(detected_diseases) > 5:
        print("Found more than 5 diseases, showing only the top 5 for visualization")
        detected_diseases = detected_diseases[:5]

    num_plots = len(detected_diseases) + 1
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 6))
    if num_plots == 2:
        axes = [axes[0], axes[1]]

    axes[0].imshow(img_for_vis)
    axes[0].set_title('Original', fontsize=14)
    axes[0].axis('off')

    for ax_idx, (class_idx, prob, _, disease, ukr_name) in enumerate(detected_diseases, start=1):
        targets = [ClassifierOutputTarget(class_idx)]
        grayscale_cam = cam(input_tensor=image_tensor, targets=targets)[0, :]
        visualization = show_cam_on_image(img_for_vis, grayscale_cam, use_rgb=True)

        axes[ax_idx].imshow(visualization)
        axes[ax_idx].set_title(f'{ukr_name}\n Confidence: {prob * 100:.1f}%', fontsize=14)
        axes[ax_idx].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Photo for testing with .jpg
    img_path = os.path.join(project_root, "cf3992ea-f9d52bba-d66e7bcb-9e658524-6389220f.jpg")
    test_cv_only(img_path)