---
title: AI-Powered Recycling Assistant
emoji: ♻️
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
python_version: "3.11"
pinned: false
---

# AI-Powered Recycling Assistant

Image classification of household waste into 10 categories (battery, biological, cardboard, clothes,
glass, metal, paper, plastic, shoes, trash) with a Custom CNN and a fine-tuned MobileNetV2, plus Grad-CAM explanations
and a web app.

| Member | Role | Output |
|---|---|---|
| 1 | Dataset & preprocessing | `Data_Preprocessing.ipynb`, `splits.csv`, `classes.json` |
| 2 | Custom CNN development | `custom_cnn.keras`, history, curves, confusion matrix |
| 3 | MobileNetV2 development | `mobilenetv2_recycling.keras`, history, results |
| 4 | Model evaluation & comparison | `model_comparison.csv`, `per_class_comparison.csv`, comparison plots |
| 5 | Explainable AI (Grad-CAM) | `Explainable_AI_GradCAM.ipynb`, heatmap figures |
| 6 | Model integration & prediction pipeline | `pipeline.py` |
| 7 | Web application & deployment | `app.py`, `requirements.txt`, Hugging Face Space |

## Results (test set, 1,839 images)

| Model | Accuracy | Macro F1 | Parameters |
|---|---|---|---|
| Custom CNN | 82.81% | 0.822 | 6.46 M |
| MobileNetV2 (fine-tuned) | 93.69% | 0.934 | 2.27 M |

## Run locally

```bash
pip install -r requirements.txt
# put mobilenetv2_recycling.keras (and optionally custom_cnn.keras) in models/
python app.py
```

## Pipeline (`pipeline.py`)

`Predictor.predict(PIL image, model name)` -> resize to 224x224 -> model-specific preprocessing
(MobileNetV2: `x/127.5 - 1`; Custom CNN: rounded 0-255 pixels) -> softmax probabilities -> Grad-CAM
overlay on the last convolutional feature map -> bin advice for the predicted class.

## Limitations

Dataset photos are mostly clean, studio-like images; real phone photos with clutter may perform worse.
Recycling rules differ between regions. Grad-CAM is a coarse 7x7 map and explains one prediction at a time.
