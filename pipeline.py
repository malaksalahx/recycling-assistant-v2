"""Member 6 - Model integration & prediction pipeline.

One entry point (`Predictor.predict`) that takes a PIL image and returns the class
probabilities plus a Grad-CAM overlay. Preprocessing matches the training notebooks:

* MobileNetV2: input in [0, 255]; the model/head uses x / 127.5 - 1 (same as the Grad-CAM notebook).
* Custom CNN : input in [0, 255], rounded (it was trained on rounded pixel values).
"""
import json
import os

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_SIZE = (224, 224)

# Bin guidance per class (generic - local recycling rules differ, see README limitations).
BIN_ADVICE = {
    "battery": "Hazardous waste. Never put in household bins - take to a battery collection point.",
    "biological": "Organic waste / compost.",
    "cardboard": "Paper & cardboard recycling. Flatten it and keep it dry.",
    "clothes": "Textile donation or textile recycling bin.",
    "glass": "Glass recycling. Rinse it first.",
    "metal": "Metal recycling. Rinse cans first.",
    "paper": "Paper recycling. Keep it clean and dry.",
    "plastic": "Plastic recycling. Rinse it and check the recycling symbol.",
    "shoes": "Donate if wearable, otherwise textile / shoe recycling.",
    "trash": "General waste (not recyclable).",
}


def load_classes(path=None):
    path = path or os.path.join(HERE, "classes.json")
    return json.load(open(path))["classes"]


def _prep_image(img: Image.Image) -> np.ndarray:
    """PIL -> float32 (224, 224, 3) in [0, 255]. Mirrors tf.image.resize used in training."""
    img = img.convert("RGB")
    arr = tf.constant(np.asarray(img, dtype=np.float32))
    return tf.image.resize(arr, IMG_SIZE).numpy()


def overlay(img: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    heat = colormaps["jet"](cam)[..., :3] * 255
    return np.clip((1 - alpha) * img + alpha * heat, 0, 255).astype("uint8")


class _GradCAM:
    """Splits a saved model into feature extractor + (GAP -> Dense) head, as in the Grad-CAM notebook."""

    def __init__(self, feature_model, dense, preprocess):
        self.feat, self.preprocess = feature_model, preprocess
        self.W, self.b = dense.kernel, dense.bias

    def _logits(self, fmap):
        fmap = tf.cast(fmap, tf.float32)  # models were trained with mixed precision
        pooled = tf.reduce_mean(fmap, axis=(1, 2))
        return tf.matmul(pooled, tf.cast(self.W, tf.float32)) + tf.cast(self.b, tf.float32)

    def run(self, img, class_idx=None):
        x = self.preprocess(tf.constant(img[None]))
        fmap = tf.cast(self.feat(x, training=False), tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(fmap)
            logits = self._logits(fmap)
            pred = int(tf.argmax(logits[0]))
            target = pred if class_idx is None else int(class_idx)
            score = logits[:, target]
        grads = tape.gradient(score, fmap)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))[0]
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        cam = tf.image.resize(cam[None, ..., None], IMG_SIZE, method="bilinear")[0, ..., 0].numpy()
        probs = tf.nn.softmax(logits[0]).numpy()
        return cam, pred, probs


def _last_dense(model):
    dense = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    return dense[-1]


def _build_mobilenet(model):
    base = next(l for l in model.layers if l.name.startswith("mobilenetv2"))
    inp = tf.keras.Input((*IMG_SIZE, 3))
    feat = tf.keras.Model(inp, base(inp, training=False))
    return _GradCAM(feat, _last_dense(model), preprocess=lambda x: x / 127.5 - 1.0)


def _build_custom_cnn(model):
    # Last ReLU before global pooling = last conv feature map (named 're_lu_16' in the trained model).
    relus = [l for l in model.layers if isinstance(l, tf.keras.layers.ReLU)]
    last = model.get_layer("re_lu_16") if any(l.name == "re_lu_16" for l in model.layers) else relus[-1]
    feat = tf.keras.Model(model.input, last.output)
    return _GradCAM(feat, _last_dense(model), preprocess=lambda x: tf.round(tf.clip_by_value(x, 0, 255)))


MODEL_FILES = {
    "MobileNetV2 (recommended, 93.7%)": ("mobilenetv2_recycling.keras", _build_mobilenet),
    "Custom CNN (82.8%)": ("custom_cnn.keras", _build_custom_cnn),
}

CUSTOM_CNN_FILE_ID = "1KL8TQ3EWOYvPweG5ixoLnxBoS4Hwc7lP"

class Predictor:
    def __init__(self, models_dir=None):
        self.models_dir = models_dir or os.path.join(HERE, "models")
        self.classes = load_classes()
        self._cache = {}
    def available(self):
        return list(MODEL_FILES.keys())

    def _ensure_model_file(self, fname):
        path = os.path.join(self.models_dir, fname)

        if fname == "custom_cnn.keras" and not os.path.exists(path):
            import gdown

            os.makedirs(self.models_dir, exist_ok=True)

            print("Downloading Custom CNN from Google Drive...")

            gdown.download(
                id=CUSTOM_CNN_FILE_ID,
                output=path,
                quiet=False
            )

            if not os.path.exists(path) or os.path.getsize(path) < 1000000:
                raise RuntimeError("Custom CNN download failed.")

        return path

    def _get(self, name):
        if name not in self._cache:
            fname, builder = MODEL_FILES[name]
            model_path = self._ensure_model_file(fname)

            model = tf.keras.models.load_model(
                model_path,
                compile=False
            )

            self._cache[name] = builder(model)

        return self._cache[name]
   

    def predict(self, image: Image.Image, model_name: str, top_k: int = 3):
        img = _prep_image(image)
        cam, pred, probs = self._get(model_name).run(img)
        order = np.argsort(probs)[::-1][:top_k]
        top = [(self.classes[i], float(probs[i])) for i in order]
        return {
            "label": self.classes[pred],
            "confidence": float(probs[pred]),
            "top": top,
            "all": {c: float(p) for c, p in zip(self.classes, probs)},
            "advice": BIN_ADVICE[self.classes[pred]],
            "gradcam": overlay(img, cam),
        }
