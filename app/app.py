"""Pet segmentation web app (Gradio) — U-Net, Oxford-IIIT Pet.

Run locally:  python app.py   ->  http://127.0.0.1:7860
"""
import os
import glob
import time
import tempfile

import numpy as np
import torch
import gradio as gr
from PIL import Image

from model import UNet
from inference import IMG_SIZE, read_image, predict_prob, postprocess, measure, overlay

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_MB = 10
ALLOWED = {".jpg", ".jpeg", ".png"}
COLOR = (255, 80, 0)  # pet colour in the overlay and in the mask
CLASSES = [("Background", (0, 0, 0)), ("Pet (cat / dog)", COLOR)]

torch.set_num_threads(max(1, os.cpu_count() or 1))
MODEL = UNet(base=32)
MODEL.load_state_dict(torch.load(os.path.join(HERE, "unet_pets.pt"), map_location="cpu"))
MODEL.eval()
with torch.inference_mode():  # warm-up: the first forward pass is slow (~7 s), do it at start-up, not for the first user
    MODEL(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
SAMPLES = sorted(glob.glob(os.path.join(HERE, "samples", "*.jpg")))


def legend_html():
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:18px">'
        f'<span style="width:16px;height:16px;background:rgb{c};border:1px solid #888;'
        f'display:inline-block;margin-right:6px"></span>{name}</span>'
        for name, c in CLASSES)
    return f"<div><b>Legend:</b> {items}</div>"


def check_file(path):
    if path is None:
        raise gr.Error("Please upload an image or pick a sample.")
    ext = os.path.splitext(path)[1].lower()
    if ext not in ALLOWED:
        raise gr.Error(f"Unsupported file type '{ext}'. Please upload a JPG or PNG.")
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > MAX_MB:
        raise gr.Error(f"File is {size_mb:.1f} MB; the limit is {MAX_MB} MB.")
    try:
        return read_image(path)
    except Exception:
        raise gr.Error("Could not read this image file.")


def run(path, alpha):
    img = check_file(path)
    t0 = time.perf_counter()
    with torch.inference_mode():
        prob = predict_prob(MODEL, img)          # same preprocessing as in training
    infer_ms = 1000 * (time.perf_counter() - t0)
    mask = postprocess(prob)
    total_ms = 1000 * (time.perf_counter() - t0)
    m = measure(mask)

    color_mask = np.zeros_like(img)
    color_mask[mask.astype(bool)] = COLOR
    tmp = tempfile.NamedTemporaryFile(suffix="_mask.png", delete=False)
    Image.fromarray((mask * 255).astype(np.uint8)).save(tmp.name)

    w, h = m["image_size"]
    lines = [
        f"### Measurements",
        f"| | |", "|---|---|",
        f"| Image size | {w} × {h} px |",
        f"| Pets found | **{m['count']}** |",
        f"| Pet area | **{m['area_pct']:.1f} %** of the image ({m['area_px']:,} px) |",
        f"| Background | {100 - m['area_pct']:.1f} % |",
        f"| Inference time (U-Net) | **{infer_ms:.0f} ms** |",
        f"| Total (incl. post-processing) | {total_ms:.0f} ms |",
    ]
    if m["objects"]:
        lines += ["", "| Pet | Area | Width | Height | Length (major axis) |", "|---|---|---|---|---|"]
        for o in m["objects"]:
            lines.append(f"| #{o['id']} | {o['area_pct']:.1f} % | {o['width_px']} px | "
                         f"{o['height_px']} px | {o['length_px']:.0f} px |")
    else:
        lines.append("\n*No pet detected in this image.*")

    return (img, overlay(img, mask, alpha, COLOR), color_mask, "\n".join(lines),
            tmp.name, img, mask)


def update_overlay(alpha, img, mask):
    if img is None:
        return None
    return overlay(img, mask, alpha, COLOR)


with gr.Blocks(title="Pet Segmentation with U-Net") as demo:
    gr.Markdown("# 🐾 Pet Segmentation with U-Net\n"
                "Upload a photo of a cat or a dog (JPG/PNG, max 10 MB) or pick a sample. "
                "The U-Net marks every pet pixel and measures the pet.")
    st_img, st_mask = gr.State(), gr.State()
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Input image", sources=["upload", "clipboard"])
            btn = gr.Button("Segment", variant="primary")
            if SAMPLES:
                gr.Examples(SAMPLES, inputs=inp, label="Sample images")
        with gr.Column(scale=2):
            with gr.Row():
                out_orig = gr.Image(label="Original", interactive=False)
                out_overlay = gr.Image(label="Overlay", interactive=False)
            alpha = gr.Slider(0, 1, value=0.5, step=0.05, label="Overlay opacity")
            with gr.Row():
                with gr.Column():
                    out_mask = gr.Image(label="Mask (after post-processing)", interactive=False)
                    gr.HTML(legend_html())
                with gr.Column():
                    out_meas = gr.Markdown()
                    out_file = gr.File(label="Download mask (PNG)")

    outs = [out_orig, out_overlay, out_mask, out_meas, out_file, st_img, st_mask]
    btn.click(run, [inp, alpha], outs)
    inp.change(lambda p, a: run(p, a) if p else [None] * 7, [inp, alpha], outs)
    alpha.change(update_overlay, [alpha, st_img, st_mask], out_overlay)

if __name__ == "__main__":
    demo.launch()
