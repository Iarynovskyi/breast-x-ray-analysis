import os
import sys
import torch
import cv2
import numpy as np
import pandas as pd
import json
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(script_dir)

from cv_model import MIMICDenseNet, MIMICModel
from nlp_model import CustomMedicalCaptioner, Vocabulary
from main import get_transforms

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

cv_model, nlp_model, vocab, thresholds, device = None, None, None, None, None

app = FastAPI(title="MediScan AI API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"],
                   allow_headers=["*"])


class DiseaseResultDTO(BaseModel):
    id: int
    name_en: str
    name_uk: str
    probability: float
    threshold: float
    is_detected: bool


class AnalysisResponseDTO(BaseModel):
    status: str
    global_report: str
    predictions: List[DiseaseResultDTO]


@app.on_event("startup")
def load_systems():
    global cv_model, nlp_model, vocab, thresholds, device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

    # 💡 1. Фіксуємо нашого НАЙКРАЩОГО ЧЕМПІОНА: xrv_densenet121
    model_name = "convnext_tiny"
    weights_filename = "strict_curriculum_weights.pth"
    print(f"🧠 API завантажує чемпіона: {model_name} з вагами {weights_filename}")

    cv_model = MIMICModel(model_name=model_name, num_classes=14, pretrained=False)
    cv_model.load_state_dict(torch.load(f'weights/{weights_filename}', map_location=device, weights_only=True))
    cv_model.to(device).eval()

    df = pd.read_csv('data/multimodal_dataset.csv')
    existing_files = df['jpg_path'].apply(lambda x: os.path.exists(os.path.join(".", x)))
    df = df[existing_files].copy()
    vocab = Vocabulary(freq_threshold=3)
    vocab.build_vocabulary(df['full_report'].tolist())

    nlp_model = CustomMedicalCaptioner(embed_size=256, hidden_size=512, vocab_size=len(vocab),
                                       encoder_weights_path=f'weights/{weights_filename}', model_name=model_name)
    nlp_model.load_state_dict(torch.load('weights/custom_nlp_weights.pth', map_location='cpu', weights_only=True),
                              strict=False)
    nlp_model.to(device).eval()

    with open('data/optimal_thresholds.json', 'r') as f:
        thresholds = json.load(f)


def prepare_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    image_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_cv is None: raise ValueError("Invalid image")
    image_rgb = cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB)

    # 💡 2. Вмикаємо рідний режим без CLAHE у розмірі 224x224:
    transform = get_transforms(is_train=False, is_xrv=False)
    return transform(image=image_rgb)['image'].unsqueeze(0).to(device)


def generate_text_report(image_tensor):
    with torch.no_grad():
        cv_logits = nlp_model.encoder(image_tensor)
        cv_probs = torch.sigmoid(cv_logits)
        visual_features = nlp_model.extract_visual_features(image_tensor)

        combined_features = torch.cat((visual_features, cv_probs), dim=1)
        mapped_features = nlp_model.feature_projection(combined_features)

        inputs = torch.tensor([[vocab.stoi["<SOS>"]]]).to(device)
        h, c = None, None
        generated_words = []

        for _ in range(60):
            embeddings = nlp_model.decoder.embed(inputs)
            if h is None:
                embeddings = torch.cat((mapped_features.unsqueeze(1), embeddings), dim=1)
                lstm_out, (h, c) = nlp_model.decoder.lstm(embeddings)
                outputs = nlp_model.decoder.linear(lstm_out[:, -1, :])
            else:
                lstm_out, (h, c) = nlp_model.decoder.lstm(embeddings, (h, c))
                outputs = nlp_model.decoder.linear(lstm_out.squeeze(1))

            probs_nlp = torch.softmax(outputs / 0.5, dim=1)
            predicted_idx = torch.multinomial(probs_nlp, 1).item()
            if predicted_idx == vocab.stoi["<EOS>"]: break
            word = vocab.itos.get(predicted_idx, "<UNK>")
            if word not in ["<SOS>", "<PAD>", "<UNK>"]: generated_words.append(word)
            inputs = torch.tensor([[predicted_idx]]).to(device)

    raw_text = " ".join(generated_words).replace(' .', '.').replace(' ,', ',')
    sentences = raw_text.split('. ')
    return '.\n'.join([s.capitalize() for s in sentences if s]) + '.'


@app.post("/api/analyze", response_model=AnalysisResponseDTO)
async def analyze_xray(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image_tensor = prepare_image(image_bytes)

        with torch.no_grad():
            outputs = cv_model(image_tensor)
            probs = torch.sigmoid(outputs)[0].cpu().numpy()

        # 1. Знаходимо ймовірність статусу "Без патологій"
        no_finding_idx = ALL_LABELS.index('No Finding')
        no_finding_prob = float(probs[no_finding_idx])
        no_finding_thresh = float(thresholds.get('No Finding', 0.50))

        # 2. Шукаємо, чи є хоч якась суттєва підозра на патологію (> 45%)
        has_significant_pathology = any(
            float(probs[i]) >= float(thresholds.get(disease, 0.50))
            for i, disease in enumerate(ALL_LABELS)
            if disease != 'No Finding'
        )

        # "Здоровий" активується ТІЛЬКИ якщо No Finding вище порогу
        # І при цьому немає ЖОДНОЇ підтвердженої патології!
        is_healthy_detected = (no_finding_prob >= no_finding_thresh) and (not has_significant_pathology)

        results = []
        for i, disease in enumerate(ALL_LABELS):
            prob = float(probs[i])
            thresh = float(thresholds.get(disease, 0.50))

            if disease == 'No Finding':
                is_detected = is_healthy_detected
            else:
                # Патологія активується суворо за своїм порогом
                is_detected = (prob >= thresh)

            results.append(DiseaseResultDTO(
                id=i,
                name_en=disease,
                name_uk=UKR_LABELS.get(disease, disease),
                probability=prob,
                threshold=thresh,
                is_detected=is_detected
            ))

        # Сортуємо: активні діагнози зверху, далі за спаданням ймовірності
        results.sort(key=lambda x: (x.is_detected, x.probability), reverse=True)

        report_text = generate_text_report(image_tensor)

        return AnalysisResponseDTO(
            status="success",
            global_report=report_text,
            predictions=results
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/heatmap")
async def generate_heatmap(file: UploadFile = File(...), disease_id: int = Form(...)):
    try:
        image_bytes = await file.read()
        image_tensor = prepare_image(image_bytes)

        target_layers = [cv_model.backbone.stages[-1]]
        cam = GradCAM(model=cv_model, target_layers=target_layers)
        targets = [ClassifierOutputTarget(disease_id)]

        grayscale_cam = cam(input_tensor=image_tensor, targets=targets)[0, :]

        mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
        img_for_vis = image_tensor[0].cpu().numpy().transpose(1, 2, 0)
        img_for_vis = np.clip(std * img_for_vis + mean, 0, 1)

        visualization = show_cam_on_image(img_for_vis, grayscale_cam, use_rgb=True)

        visualization_bgr = cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR)
        _, buffer = cv2.imencode('.jpg', visualization_bgr)

        return Response(content=buffer.tobytes(), media_type="image/jpeg")

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)