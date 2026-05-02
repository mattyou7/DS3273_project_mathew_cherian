import torch
import cv2
import os
from config import resize_x, resize_y


def preprocess_image(img_path):
    image = cv2.imread(img_path)
    image = cv2.resize(image, (resize_x, resize_y))
    image = torch.tensor(image).permute(2, 0, 1).float() / 255.0
    return image


def predict_function(image_paths, model):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    results = []

    with torch.no_grad():
        for path in image_paths:
            image = preprocess_image(path)
            image = image.unsqueeze(0).to(device)

            pred_bbox, pred_cls = model(image)

            pred_label = torch.argmax(pred_cls, dim=1).item()
            pred_bbox = pred_bbox.squeeze().cpu().tolist()

            results.append({
                "image": os.path.basename(path),
                "label": pred_label,
                "bbox": pred_bbox
            })

    return results