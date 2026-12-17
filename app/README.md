---
title: Pet Segmentation U-Net
emoji: 🐾
colorFrom: yellow
colorTo: red
sdk: gradio
app_file: app.py
pinned: false
license: cc-by-sa-4.0
---

# Pet Segmentation with U-Net

Upload a photo of a cat or a dog: a U-Net trained on the Oxford-IIIT Pet dataset marks every pet pixel,
then the app measures the pet (area %, number of pets, width / height / length) and shows the inference time.

Dataset: Oxford-IIIT Pet (Parkhi et al., CVPR 2012), CC BY-SA 4.0 — https://www.robots.ox.ac.uk/~vgg/data/pets/
