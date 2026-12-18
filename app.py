"""Member 7 - Web application (Gradio). Runs locally with `python app.py` and on Hugging Face Spaces."""
import gradio as gr
import os
import os

from pipeline import Predictor

predictor = Predictor()
MODELS = predictor.available()
if not MODELS:
    raise SystemExit("No model found. Put mobilenetv2_recycling.keras in the models/ folder.")

LOW_CONFIDENCE = 0.60


def classify(image, model_name):
    if image is None:
        return None, None, "Please upload or capture a photo."
    r = predictor.predict(image, model_name)
    msg = f"## {r['label'].capitalize()}  ({r['confidence']:.0%})\n\n{r['advice']}"
    if r["confidence"] < LOW_CONFIDENCE:
        msg += "\n\n> The model is not very sure. Try a closer photo with a plain background."
    return r["all"], r["gradcam"], msg


with gr.Blocks(title="AI-Powered Recycling Assistant") as demo:
    gr.Markdown(
        "# AI-Powered Recycling Assistant\n"
        "Upload a photo of a household waste item. The model predicts its category and the "
        "heatmap (Grad-CAM) shows which part of the image it used."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Waste photo", sources=["upload", "webcam"])
            model = gr.Dropdown(MODELS, value=MODELS[0], label="Model")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column():
            label = gr.Label(num_top_classes=3, label="Prediction")
            cam = gr.Image(label="Grad-CAM (where the model looked)")
            text = gr.Markdown()
    btn.click(classify, [inp, model], [label, cam, text])
    inp.change(classify, [inp, model], [label, cam, text])
    gr.Markdown(
        "Classes: battery, biological, cardboard, clothes, glass, metal, paper, plastic, shoes, trash. "
        "Recycling rules differ between regions - always check your local guidelines."
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
