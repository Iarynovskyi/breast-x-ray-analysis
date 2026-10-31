"""Grad-CAM / HiResCAM для MIMICModel і галерея F13 (TP / FP / FN з val).

CAM-об'єкт створюється один раз на модель (кеш), карти рахуються батчами.
Вибір прикладів детермінований: для класу беремо впевнені мітки і сортуємо за ймовірністю
(TP — найвпевненіші правильні, FP — найвпевненіші хибні тривоги, FN — найнижчі ймовірності у хворих),
нічия — за індексом. Зображення — похідні MIMIC: не комітити й не публікувати (DUA).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from mediscan.constants import IMAGENET_MEAN, IMAGENET_STD, LABEL_TO_INDEX, UKR_LABELS

GALLERY_CLASSES = ("Pleural Effusion", "Cardiomegaly", "Pneumothorax", "Edema", "Fracture", "Lung Lesion")
GALLERY_COUNTS = {"TP": 3, "FP": 2, "FN": 2}


def target_layers(model) -> list:
    """Останній згортковий блок: ConvNeXt — stages[-1], DenseNet/XRV — features[-1]/backbone[-1]."""
    bb = model.backbone
    if hasattr(bb, "stages"):
        return [bb.stages[-1]]
    if hasattr(bb, "features"):
        return [bb.features[-1]]
    if hasattr(bb, "layer4"):  # resnet
        return [bb.layer4[-1]]
    if hasattr(bb, "conv_head"):  # timm EfficientNet / EfficientNetV2: остання 1x1-згортка перед пулінгом
        return [bb.conv_head]
    if isinstance(bb, torch.nn.Sequential):  # XRV: backbone = xrv_model.features
        return [bb[-1]]
    raise ValueError(f"Невідомо, який шар брати для CAM у {type(bb).__name__}")


class CamExplainer:
    """Кешований CAM для однієї моделі."""

    def __init__(self, model, method: str = "gradcam"):
        from pytorch_grad_cam import GradCAM, HiResCAM

        cls = {"gradcam": GradCAM, "hirescam": HiResCAM}.get(method)
        if cls is None:
            raise ValueError("method має бути gradcam або hirescam")
        self.method = method
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(True)
        self.cam = cls(model=self.model, target_layers=target_layers(self.model))

    def __call__(self, images: torch.Tensor, class_indices: list[int]) -> np.ndarray:
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        return self.cam(input_tensor=images, targets=[ClassifierOutputTarget(int(c)) for c in class_indices])


def denormalize(t: torch.Tensor) -> np.ndarray:
    """Тензор після eval-трансформ -> RGB float [0,1] для накладання CAM."""
    img = t.detach().cpu().numpy().transpose(1, 2, 0)
    if t.dtype == torch.uint8:  # XRV-режим
        return img.astype(np.float32) / 255.0
    return np.clip(img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN), 0, 1).astype(np.float32)


def select_examples(
    labels: np.ndarray, probs: np.ndarray, class_name: str, threshold: float, counts: dict[str, int] = GALLERY_COUNTS
) -> dict[str, list[int]]:
    i = LABEL_TO_INDEX[class_name]
    y, p = labels[:, i], probs[:, i]
    idx = np.arange(len(y))
    tp = idx[(y == 1) & (p >= threshold)]
    fp = idx[(y == 0) & (p >= threshold)]
    fn = idx[(y == 1) & (p < threshold)]
    # детерміновано: за ймовірністю, нічия — за індексом
    tp = tp[np.lexsort((tp, -p[tp]))][: counts["TP"]]
    fp = fp[np.lexsort((fp, -p[fp]))][: counts["FP"]]
    fn = fn[np.lexsort((fn, p[fn]))][: counts["FN"]]
    return {"TP": tp.tolist(), "FP": fp.tolist(), "FN": fn.tolist()}


def render_gallery(
    model,
    preds: dict,
    thresholds: dict,
    images_root: Path,
    out_dir: Path,
    device,
    classes=GALLERY_CLASSES,
    method: str = "gradcam",
    is_xrv: bool = False,
    spec=None,
) -> list[dict]:
    """F13: по одній фігурі на клас (рядки: приклади TP/FP/FN; стовпчики: знімок, CAM). Повертає опис фігур."""
    from pytorch_grad_cam.utils.image import show_cam_on_image

    from mediscan.data.transforms import get_transforms
    from mediscan.reporting import style as S
    from mediscan.reporting.style import plt

    S.apply_style()
    if spec is not None:  # PreprocSpec моделі (img_size / CLAHE рану)
        from mediscan.data.preprocess import eval_transform

        tf = eval_transform(spec)
    else:
        tf = get_transforms(False, is_xrv)
    explainer = CamExplainer(model.to(device), method=method)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels, probs, paths = preds["labels"], preds["probs"], preds["jpg_path"]
    results = []
    for name in classes:
        c = LABEL_TO_INDEX[name]
        thr = float(thresholds.get(name, 0.5))
        sel = select_examples(labels, probs, name, thr)
        rows = [(kind, j) for kind in ("TP", "FP", "FN") for j in sel[kind]]
        if not rows:
            continue
        batch = []
        for _, j in rows:
            img = cv2.cvtColor(cv2.imread(str(images_root / paths[j])), cv2.COLOR_BGR2RGB)
            batch.append(tf(image=img)["image"])
        x = torch.stack(batch).to(device)
        cams = explainer(x, [c] * len(rows))
        fig, axes = plt.subplots(len(rows), 2, figsize=(4.6, 2.3 * len(rows)), layout="constrained")
        axes = np.atleast_2d(axes)
        for r, ((kind, j), cam) in enumerate(zip(rows, cams, strict=True)):
            rgb = denormalize(x[r])
            axes[r, 0].imshow(rgb)
            axes[r, 1].imshow(show_cam_on_image(rgb, cam, use_rgb=True))
            for ax in axes[r]:
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
            axes[r, 0].set_ylabel(f"{kind}\np={probs[j, c]:.2f} / поріг {thr:.2f}", fontsize=7)
        axes[0, 0].set_title("Знімок (eval-трансформи)", fontsize=8)
        axes[0, 1].set_title(f"{method.upper()}: {UKR_LABELS[name]}", fontsize=8)
        fig.suptitle(
            f"F13. {UKR_LABELS[name]}: {len(sel['TP'])} TP, {len(sel['FP'])} FP, {len(sel['FN'])} FN",
            fontweight="bold",
            fontsize=9,
        )
        path = S.save(fig, out_dir / f"F13_{name.replace(' ', '_')}.png")
        results.append({"class": name, "path": path, "counts": {k: len(v) for k, v in sel.items()}})
    return results
