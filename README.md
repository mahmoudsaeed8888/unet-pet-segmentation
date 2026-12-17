# U-Net Pet Segmentation — Project

Segment the pet (cat or dog) in a photo with a U-Net (PyTorch), then measure it, and serve it in a web app (Gradio).

## Files

| Path | What it is |
|---|---|
| `unet_pets.ipynb` | The full project, already executed with outputs: Tasks 1–5, post-processing, deployment timing. |
| `outputs/` | All figures from the notebook (for the slides) + the 4 trained models (one per loss). |
| `app/` | The web app — upload this folder to a Hugging Face Space. |
| `app/app.py` | Gradio app (frontend + backend in one file). |
| `app/model.py` | U-Net definition (shared by notebook and app). |
| `app/inference.py` | Preprocessing, prediction, post-processing, measurements (shared by notebook and app). |
| `app/unet_pets.pt` | Trained weights of the selected model. |
| `app/samples/` | 5 built-in sample images. |
| `build_notebook.py` | Script that generated the notebook (not needed for the demo). |
| `data/` | Dataset (downloaded, not needed for the demo). |

## Results (test set, 3,669 images)

| Method | IoU / Jaccard (mean per image) | Dice (mean per image) |
|---|---|---|
| Otsu | 0.399 | 0.539 |
| K-means (k=2) | 0.414 | 0.552 |
| **U-Net (BCE + Dice)** | **0.858** | **0.918** |

Web app on CPU: about 35 ms per U-Net prediction, about 70 ms per request including post-processing.

## Dataset

Oxford-IIIT Pet — https://www.robots.ox.ac.uk/~vgg/data/pets/ — CC BY-SA 4.0.
Parkhi, Vedaldi, Zisserman, Jawahar, "Cats and Dogs", CVPR 2012.

## Run the app locally

```bash
cd app
pip install -r requirements.txt
python app.py          # open http://127.0.0.1:7860
```

## Streamlit version (Streamlit Community Cloud)

`streamlit_app.py` (repo root) is the same app in Streamlit, using the same `app/model.py`, `app/inference.py` and weights.
Its requirements are in the root `requirements.txt` (CPU-only PyTorch).

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py   # open http://localhost:8501
```

Deploy: https://share.streamlit.io → **Create app** → this GitHub repo, branch `main`, main file `streamlit_app.py`,
Advanced settings → Python 3.12. Free apps sleep after a while without visits: open the link before the presentation.

## Deploy on Hugging Face Spaces (free)

1. Create an account on https://huggingface.co, then **New → Space**.
2. Name it, choose **SDK: Gradio**, hardware **CPU basic (free)**, then **Create Space**.
3. **Files → Add file → Upload files**: drag in everything inside `app/`
   (`app.py`, `model.py`, `inference.py`, `requirements.txt`, `README.md`, `unet_pets.pt`, and the `samples` folder).
   Commit.
4. Wait 2–4 minutes for the build; the app link is `https://huggingface.co/spaces/<user>/<space-name>`.
5. Open the link the day before the presentation, and again an hour before, so the Space is awake (free Spaces sleep after 48 h without visits).

## Re-run the notebook (optional)

```bash
conda create -n unet python=3.12 -y && conda activate unet
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install numpy pandas matplotlib opencv-python-headless scikit-image scipy pillow jupyter gradio
# download images.tar.gz and annotations.tar.gz from the dataset page into data/ and extract them
jupyter nbconvert --to notebook --execute --inplace unet_pets.ipynb
```
