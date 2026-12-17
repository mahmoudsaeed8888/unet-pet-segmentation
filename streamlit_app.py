"""Pet segmentation web app (Streamlit) — U-Net, Oxford-IIIT Pet.

Same model and the same preprocessing / post-processing code as the notebook
(app/model.py, app/inference.py).

Run locally:  streamlit run streamlit_app.py
"""
import io
import os
import sys
import glob
import time

import numpy as np
import streamlit as st
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "app")
sys.path.insert(0, APP)
from model import UNet  # noqa: E402
from inference import IMG_SIZE, read_image, predict_prob, postprocess, measure, overlay  # noqa: E402

MAX_MB = 10
ALLOWED = {"jpg", "jpeg", "png"}
COLOR = (255, 80, 0)  # pet colour in the overlay and in the mask
CLASSES = [("Background", (0, 0, 0)), ("Pet (cat / dog)", COLOR)]
SAMPLES = sorted(glob.glob(os.path.join(APP, "samples", "*.jpg")))

st.set_page_config(page_title="Pet Segmentation with U-Net", page_icon="🐾", layout="wide")


@st.cache_resource
def load_model():
    # Community Cloud gives the app ~2 CPUs but os.cpu_count() reports the whole host;
    # more threads than real cores makes every forward pass much slower.
    torch.set_num_threads(min(2, os.cpu_count() or 1))
    model = UNet(base=32)
    model.load_state_dict(torch.load(os.path.join(APP, "unet_pets.pt"), map_location="cpu"))
    model.eval()
    with torch.inference_mode():  # warm-up: the first forward pass is slow
        model(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE))
    return model


@st.cache_data(max_entries=20, show_spinner=False)
def segment(data: bytes):
    """Image bytes -> (image, mask, measurements, inference ms, total ms).

    Cached on the image bytes, so moving the opacity slider does not run the model again.
    """
    img = read_image(io.BytesIO(data))           # EXIF rotation applied
    t0 = time.perf_counter()
    with torch.inference_mode():
        prob = predict_prob(load_model(), img)    # same preprocessing as in training
    infer_ms = 1000 * (time.perf_counter() - t0)
    mask = postprocess(prob)
    total_ms = 1000 * (time.perf_counter() - t0)
    return img, mask, measure(mask), infer_ms, total_ms


def legend_html():
    items = "".join(
        f'<span style="display:inline-flex;align-items:center;margin-right:18px">'
        f'<span style="width:16px;height:16px;background:rgb{c};border:1px solid #888;'
        f'display:inline-block;margin-right:6px"></span>{name}</span>'
        for name, c in CLASSES)
    return f"<div><b>Legend:</b> {items}</div>"


st.title("🐾 Pet Segmentation with U-Net")
st.write("Upload a photo of a cat or a dog (JPG/PNG, max 10 MB) or pick a sample. "
         "The U-Net marks every pet pixel and measures the pet.")

load_model()

# ------------------------------------------------------------------ input
with st.sidebar:
    st.header("Input")
    up = st.file_uploader("Upload an image", type=sorted(ALLOWED))
    names = [os.path.splitext(os.path.basename(p))[0] for p in SAMPLES]
    pick = st.radio("…or pick a sample", names, index=0, disabled=up is not None)
    if SAMPLES and up is None:
        st.image(SAMPLES[names.index(pick)], width="stretch")
    alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.5, 0.05)
    st.caption("Dataset: Oxford-IIIT Pet (Parkhi et al., CVPR 2012), CC BY-SA 4.0")

if up is not None:
    ext = os.path.splitext(up.name)[1].lower().lstrip(".")
    if ext not in ALLOWED:
        st.error(f"Unsupported file type '.{ext}'. Please upload a JPG or PNG.")
        st.stop()
    if up.size > MAX_MB * 1e6:
        st.error(f"File is {up.size / 1e6:.1f} MB; the limit is {MAX_MB} MB.")
        st.stop()
    data, name = up.getvalue(), os.path.splitext(up.name)[0]
elif SAMPLES:
    with open(SAMPLES[names.index(pick)], "rb") as f:
        data, name = f.read(), pick
else:
    st.info("Upload an image to start.")
    st.stop()

try:
    with st.spinner("Segmenting…"):
        img, mask, m, infer_ms, total_ms = segment(data)
except Exception:
    st.error("Could not read this image file.")
    st.stop()

# ----------------------------------------------------------------- output
c1, c2 = st.columns(2)
c1.image(img, caption="Original", width="stretch")
c2.image(overlay(img, mask, alpha, COLOR), caption=f"Overlay (opacity {alpha:.2f})", width="stretch")

c3, c4 = st.columns(2)
with c3:
    color_mask = np.zeros_like(img)
    color_mask[mask.astype(bool)] = COLOR
    st.image(color_mask, caption="Mask (after post-processing)", width="stretch")
    st.markdown(legend_html(), unsafe_allow_html=True)
    buf = io.BytesIO()
    Image.fromarray((mask * 255).astype(np.uint8)).save(buf, format="PNG")
    st.download_button("⬇ Download mask (PNG)", buf.getvalue(), file_name=f"{name}_mask.png", mime="image/png")

with c4:
    w, h = m["image_size"]
    st.subheader("Measurements")
    k1, k2, k3 = st.columns(3)
    k1.metric("Pets found", m["count"])
    k2.metric("Pet area", f"{m['area_pct']:.1f} %")
    k3.metric("Inference (U-Net)", f"{infer_ms:.0f} ms")
    st.markdown("\n".join([
        "| | |", "|---|---|",
        f"| Image size | {w} × {h} px |",
        f"| Pet area | {m['area_pct']:.1f} % of the image ({m['area_px']:,} px) |",
        f"| Background | {100 - m['area_pct']:.1f} % |",
        f"| Inference time (U-Net) | {infer_ms:.0f} ms |",
        f"| Total (incl. post-processing) | {total_ms:.0f} ms |",
    ]))
    if m["objects"]:
        st.markdown("\n".join(
            ["", "| Pet | Area | Width | Height | Length (major axis) |", "|---|---|---|---|---|"]
            + [f"| #{o['id']} | {o['area_pct']:.1f} % | {o['width_px']} px | {o['height_px']} px | "
               f"{o['length_px']:.0f} px |" for o in m["objects"]]))
    else:
        st.info("No pet detected in this image.")
