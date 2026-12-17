"""Builds unet_pets.ipynb from the cells below (run once; the notebook is the deliverable)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

# =============================================================================
md(r"""
# Image Segmentation with U-Net — Pet vs Background (Oxford-IIIT Pet)

**Team:** Member 1 · Member 2 · Member 3 · Member 4  <!-- replace with your names -->

**Goal:** segment the pet (cat or dog) in a photo pixel by pixel, then measure it: area (% of the image), number of pets, and the size of each pet.

| | |
|---|---|
| **Dataset** | Oxford-IIIT Pet Dataset (Parkhi, Vedaldi, Zisserman, Jawahar — CVPR 2012) |
| **Source** | https://www.robots.ox.ac.uk/~vgg/data/pets/ |
| **License** | Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) |
| **Framework** | PyTorch (GPU training on Windows — TensorFlow has no native Windows GPU support) |
| **Model** | U-Net, 4 levels, 'same' padding, max pooling, transposed convolution, 1-channel sigmoid output |

### Why this dataset?
* Public, well known, with a pixel mask (trimap) for **every** image (7,349 images, 37 breeds).
* Real photos with very different backgrounds, poses, lighting and sizes, so the model must use *context*, not colour alone — a good contrast with classical methods.
* Anyone can test the web app with a photo of their own cat or dog.

### Three questions
**Why U-Net and not YOLO?** YOLO gives a box. A box around a cat also contains a lot of sofa, grass or floor, so the "area of the pet" measured from a box would include all of that background and over-estimate the pet's size. We want the exact outline (ears, tail, legs), so we need a label for every pixel → semantic segmentation → U-Net.

**What will the app measure?** The pet's area in pixels and as % of the image, the number of pets (connected components), and for each pet its width, height and length (major axis) in pixels.

**How is it different from the retinal-vessel example?**

| | Retinal vessels (section) | Pets (this project) |
|---|---|---|
| Images | Fundus photos, one fixed setting | Everyday RGB photos, any background |
| Object | Thin, branching lines, 1–10 px wide | One or two large blobs |
| Foreground | ~8–12 % (strong imbalance) | ≈ 41 % (much less imbalanced; measured in Task 1) |
| Classes | binary | binary (pet + pet border vs background) |

Consequences: thin-structure tricks (CLAHE on the green channel, patch training at full resolution) are not needed; a small input size (128×128) keeps the whole pet and still fits the shape well, and is fast for deployment. With a less imbalanced problem plain BCE should already work, so we test whether an overlap loss (Dice / Jaccard) still helps. Colour/brightness augmentation matters more because the photos vary a lot.
""")

code(r"""
import os, sys, time, random, json
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, 'app')                      # the web app uses the same code
from model import UNet
from inference import IMG_SIZE, resize_for_model, to_tensor, postprocess, measure

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.backends.cudnn.benchmark = True

DATA = 'data'
IMG_DIR = f'{DATA}/images'
MASK_DIR = f'{DATA}/annotations/trimaps'
OUT = 'outputs'; os.makedirs(OUT, exist_ok=True)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('PyTorch', torch.__version__, '| device:', device,
      '|', torch.cuda.get_device_name(0) if device == 'cuda' else '')
""")

# =============================================================================
md(r"""
## Task 1 — Data exploration

The dataset gives a **trimap** per image: `1` = pet, `2` = background, `3` = border (the uncertain outline of the pet).
We make it binary: **pet = trimap 1 or 3**, background = 2. The border belongs to the pet's outline, and we want the full outline for size measurements.

We use the official split: `trainval.txt` (3,680 images) is split 85 % / 15 % into **train / validation**, and the official `test.txt` (3,669 images) is the **test set**, used only once at the end.
""")

code(r"""
def read_list(name):
    with open(f'{DATA}/annotations/{name}') as f:
        return [l.split()[0] for l in f if l.strip() and not l.startswith('#')]

def load_image(i):
    return np.array(Image.open(f'{IMG_DIR}/{i}.jpg').convert('RGB'))

def load_mask(i):
    t = np.array(Image.open(f'{MASK_DIR}/{i}.png'))
    return ((t == 1) | (t == 3)).astype(np.uint8)

trainval_ids = read_list('trainval.txt')
test_ids = read_list('test.txt')
SMOKE = os.environ.get('SMOKE') == '1'          # quick end-to-end check on a small subset
if SMOKE: trainval_ids, test_ids = trainval_ids[::10], test_ids[::20]
rng = np.random.RandomState(SEED)
perm = rng.permutation(len(trainval_ids))
n_val = int(0.15 * len(trainval_ids))
val_ids = [trainval_ids[k] for k in perm[:n_val]]
train_ids = [trainval_ids[k] for k in perm[n_val:]]
all_ids = trainval_ids + test_ids
print(f'Total images: {len(all_ids)}  ->  train {len(train_ids)} | val {len(val_ids)} | test {len(test_ids)}')
print('Cats:', sum(i[0].isupper() for i in all_ids), '| Dogs:', sum(i[0].islower() for i in all_ids),
      '| Breeds:', len({i.rsplit('_', 1)[0] for i in all_ids}))
""")

code(r"""
# image sizes and foreground percentage (at the original resolution)
rows = []
for i in all_ids:
    m = load_mask(i)
    rows.append({'id': i, 'h': m.shape[0], 'w': m.shape[1], 'fg_pct': 100 * m.mean(),
                 'split': 'test' if i in set(test_ids) else ('val' if i in set(val_ids) else 'train')})
info = pd.DataFrame(rows)
print(info[['h', 'w', 'fg_pct']].describe().round(1))
fg_pixels = (info.fg_pct / 100 * info.h * info.w).sum(); all_pixels = (info.h * info.w).sum()
print(f'\nForeground (pet) pixels over the whole dataset: {100 * fg_pixels / all_pixels:.1f} %')
print(f'Mean foreground per image: {info.fg_pct.mean():.1f} %  (min {info.fg_pct.min():.1f} %, max {info.fg_pct.max():.1f} %)')
print(info.groupby('split').fg_pct.mean().round(1))
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].scatter(info.w, info.h, s=3, alpha=.3); ax[0].set_xlabel('width (px)'); ax[0].set_ylabel('height (px)')
ax[0].set_title('Image sizes'); ax[0].set_xlim(0, 1000); ax[0].set_ylim(0, 1000)
ax[1].hist(info.fg_pct, bins=50, color='tab:orange'); ax[1].axvline(info.fg_pct.mean(), c='k', ls='--', label='mean')
ax[1].axvspan(8, 12, color='tab:red', alpha=.25, label='retinal vessels (8–12 %)')
ax[1].set_xlabel('% pet pixels in the image'); ax[1].set_title('Foreground per image'); ax[1].legend()
ax[2].bar(['background', 'pet'], [100 - 100 * fg_pixels / all_pixels, 100 * fg_pixels / all_pixels], color=['grey', 'tab:orange'])
ax[2].set_ylabel('% of all pixels'); ax[2].set_title('Class balance (whole dataset)')
plt.tight_layout(); plt.savefig(f'{OUT}/task1_stats.png', dpi=120); plt.show()
""")

code(r"""
show = ['Abyssinian_1', 'american_bulldog_10', 'Bengal_101', 'yorkshire_terrier_10']
show = list(dict.fromkeys([s for s in show if s in set(all_ids)] + all_ids))[:4]
fig, ax = plt.subplots(3, len(show), figsize=(4 * len(show), 10))
for c, i in enumerate(show):
    img, m = load_image(i), load_mask(i)
    tri = np.array(Image.open(f'{MASK_DIR}/{i}.png'))
    ax[0, c].imshow(img); ax[0, c].set_title(f'{i}\n{img.shape[1]}x{img.shape[0]}')
    ax[1, c].imshow(tri, cmap='viridis', vmin=1, vmax=3); ax[1, c].set_title('trimap (1 pet, 2 bg, 3 border)')
    ax[2, c].imshow(m, cmap='gray'); ax[2, c].set_title(f'binary mask: {100 * m.mean():.0f} % pet')
for a in ax.ravel(): a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/task1_pairs.png', dpi=100); plt.show()
""")

code(r"""
# Label check: masks with (almost) no pet pixels are annotation errors — every image shows a pet
bad = info[info.fg_pct < 1].sort_values('fg_pct')
print(f'{len(bad)} images have a mask with < 1 % pet pixels:'); print(bad.round(2).to_string(index=False))
bad_ids = set(bad.id)
train_ids = [i for i in train_ids if i not in bad_ids]; val_ids = [i for i in val_ids if i not in bad_ids]
print()
print(f'Removed from train/val -> train {len(train_ids)} | val {len(val_ids)}.  '
      f'Test set kept complete ({len(test_ids)} images, {sum(i in bad_ids for i in test_ids)} with a broken mask).')
show_bad = bad.id.tolist()[:4]
if show_bad:
    fig, ax = plt.subplots(1, len(show_bad), figsize=(4 * len(show_bad), 3.5), squeeze=False)
    for a, i in zip(ax[0], show_bad):
        a.imshow(load_image(i)); a.imshow(load_mask(i), alpha=.5, cmap='autumn', vmin=0, vmax=1)
        a.set_title(f'{i}: mask = {100 * load_mask(i).mean():.1f} % pet'); a.axis('off')
    plt.suptitle('Annotation errors: a pet is visible but the mask is empty'); plt.tight_layout()
    plt.savefig(f'{OUT}/task1_bad_masks.png', dpi=100); plt.show()
""")

md(r"""
**What the class balance means.** Pets cover about 41 % of the pixels, i.e. the problem is **much less imbalanced** than retinal vessels (8–12 %). Consequences:
* Plain BCE is not dominated by the background, so it should train fine; we still compare it with Dice and Jaccard losses (Task 4).
* Accuracy is still misleading: a model that predicts "background" everywhere gets ≈ 58 % accuracy with IoU = 0 (Task 5). We therefore report IoU and Dice.
* The foreground varies a lot between images (from a few % to > 90 %), so small pets are a likely failure case (checked in the error analysis).

**Label noise.** A few masks are empty although the photo clearly shows a pet (annotation errors in the dataset). They are removed from training and validation so the model does not learn from wrong labels. The test set is kept complete, and Task 5 reports the scores with and without these images.

Image sizes vary (mostly 300–500 px per side), so every image is resized to **128 × 128** for the model, and the predicted mask is resized back to the original size for evaluation and measurements.
""")

code(r"""
# Load + resize every image once (same resize function as the web app) and cache it
CACHE = f'{DATA}/cache_{IMG_SIZE}{"_smoke" if SMOKE else ""}.npz'
if os.path.exists(CACHE):
    z = np.load(CACHE); X = {k: z[f'X_{k}'] for k in ['train', 'val', 'test']}; Y = {k: z[f'Y_{k}'] for k in ['train', 'val', 'test']}
else:
    X, Y = {}, {}
    for split, ids in [('train', train_ids), ('val', val_ids), ('test', test_ids)]:
        X[split] = np.stack([resize_for_model(load_image(i)) for i in ids])
        Y[split] = np.stack([cv2.resize(load_mask(i), (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST) for i in ids])
    np.savez(CACHE, **{f'X_{k}': v for k, v in X.items()}, **{f'Y_{k}': v for k, v in Y.items()})
for k in X: print(k, X[k].shape, Y[k].shape, f'fg {100 * Y[k].mean():.1f} %')
""")

# =============================================================================
md(r"""
## Task 2 — Classical baseline (Otsu thresholding and K-means)

Two classical methods from the section, scored on the **same test images** at the **original resolution**, exactly like U-Net later:

1. **Otsu** — grayscale image, one global threshold that best separates two intensity groups.
2. **K-means (k = 2)** — clusters pixels by colour (L\*a\*b\*), computed on the 128 × 128 image and upsampled.

Both give two groups but do not know which one is the pet. Rule used: **the group that touches the image border most is background** (pets are usually in the middle of the photo). This is a hand-crafted rule — exactly the kind of limitation classical methods have.
""")

code(r"""
def border_is_background(binary):
    # flip the mask if the 'foreground' group covers most of the image border
    border = np.concatenate([binary[0], binary[-1], binary[:, 0], binary[:, -1]])
    return 1 - binary if border.mean() > 0.5 else binary

def otsu_segment(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    _, b = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return border_is_background(b.astype(np.uint8))

def kmeans_segment(img):
    h, w = img.shape[:2]
    small = cv2.cvtColor(resize_for_model(img), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, lab, _ = cv2.kmeans(small, 2, None, crit, 3, cv2.KMEANS_PP_CENTERS)
    b = lab.reshape(IMG_SIZE, IMG_SIZE).astype(np.uint8)
    b = cv2.resize(b, (w, h), interpolation=cv2.INTER_NEAREST)
    return border_is_background(b)

def confusion(pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    tp = np.sum(p & g); fp = np.sum(p & ~g); fn = np.sum(~p & g); tn = np.sum(~p & ~g)
    return tp, fp, fn, tn

def iou_dice(tp, fp, fn):
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    dice = 2 * tp / (2 * tp + fp + fn) if union else 1.0
    return iou, dice

def evaluate(pred_fn, ids, name):
    # pred_fn(index, id, img) -> binary mask at original resolution
    tot = np.zeros(4, dtype=np.int64); per = []
    for k, i in enumerate(ids):
        img, gt = load_image(i), load_mask(i)
        cm = confusion(pred_fn(k, i, img), gt); tot += cm
        iou, dice = iou_dice(*cm[:3])
        per.append({'id': i, 'iou': iou, 'dice': dice, 'acc': (cm[0] + cm[3]) / gt.size, 'fg_pct': 100 * gt.mean()})
    tp, fp, fn, tn = tot
    g_iou, g_dice = iou_dice(tp, fp, fn)
    per = pd.DataFrame(per)
    summary = {'method': name, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
               'accuracy': (tp + tn) / tot.sum(), 'specificity': tn / (tn + fp), 'recall': tp / (tp + fn),
               'precision': tp / (tp + fp), 'IoU (global)': g_iou, 'Dice (global)': g_dice,
               'IoU (mean per image)': per.iou.mean(), 'Dice (mean per image)': per.dice.mean()}
    return summary, per

t0 = time.time()
res_otsu, per_otsu = evaluate(lambda k, i, img: otsu_segment(img), test_ids, 'Otsu')
res_km, per_km = evaluate(lambda k, i, img: kmeans_segment(img), test_ids, 'K-means (k=2)')
print(f'baselines evaluated on {len(test_ids)} test images in {time.time() - t0:.0f} s')
pd.DataFrame([res_otsu, res_km]).set_index('method').T
""")

code(r"""
fig, ax = plt.subplots(3, 4, figsize=(16, 11))
for c, i in enumerate(test_ids[::900][:4]):
    img, gt = load_image(i), load_mask(i)
    for r, (title, m) in enumerate([('ground truth', gt), ('Otsu', otsu_segment(img)), ('K-means', kmeans_segment(img))]):
        ax[r, c].imshow(img); ax[r, c].imshow(m, alpha=.5, cmap='autumn')
        iou = iou_dice(*confusion(m, gt)[:3])[0]
        ax[r, c].set_title(f'{i} — {title}' + ('' if r == 0 else f'  IoU={iou:.2f}')); ax[r, c].axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/task2_baseline.png', dpi=100); plt.show()
""")

md(r"""
**Limits of the classical baselines.** Both methods only look at pixel brightness or colour, with hand-crafted rules (one global threshold, k = 2 clusters, "border = background"). They fail when:
* the pet and the background have similar colours (black cat on a dark sofa, brown dog on grass/wood);
* the pet has several colours (white chest + dark back) — it is split between the two groups;
* the background has its own strong contrast (shadows, a bright window) — the threshold separates the *background* instead.

They have **no context**: they do not know what a cat or a dog looks like, so they cannot tell "fur" from "carpet". The numbers above (Task 5 compares them with U-Net using the same metric) show this.
""")

# =============================================================================
md(r"""
## Task 3 — Build the U-Net

Code: [`app/model.py`](app/model.py) (the same file is used by the web app).

Below, the input goes through the model **block by block** and the output shape of each block is checked with the formula from the section:

* Convolution / pooling: $\text{Output} = \left\lfloor \frac{N - K + 2P}{S} \right\rfloor + 1$
* Transposed convolution: $\text{Output} = (N - 1)\cdot S - 2P + K$
""")

code(r"""
model = UNet(base=32)
n_params = sum(p.numel() for p in model.parameters())
print(f'Trainable parameters: {n_params:,}')

conv_out = lambda N, K, P, S: (N - K + 2 * P) // S + 1
tconv_out = lambda N, K, P, S: (N - 1) * S - 2 * P + K
rows = []
def add(name, layer, t, N_in=None, formula=None):
    shape = tuple(t.shape[1:])
    ok = '' if formula is None else ('✓' if formula == shape[-1] else '✗')
    rows.append({'block': name, 'layers': layer, 'output shape (C, H, W)': shape,
                 'formula': '' if formula is None else f'{N_in} → {formula}', 'check': ok})

m = model.eval(); N = IMG_SIZE
with torch.no_grad():
    x = torch.zeros(1, 3, N, N); add('input', 'RGB image', x)
    e1 = m.enc1(x);  add('enc1', '2× [Conv3×3 P=1 S=1, BN, ReLU]', e1, N, conv_out(conv_out(N, 3, 1, 1), 3, 1, 1))
    p1 = m.pool(e1); add('pool1', 'MaxPool 2×2 S=2', p1, N, conv_out(N, 2, 0, 2))
    e2 = m.enc2(p1); add('enc2', '2× [Conv3×3, BN, ReLU]', e2, N // 2, conv_out(conv_out(N // 2, 3, 1, 1), 3, 1, 1))
    p2 = m.pool(e2); add('pool2', 'MaxPool 2×2 S=2', p2, N // 2, conv_out(N // 2, 2, 0, 2))
    e3 = m.enc3(p2); add('enc3', '2× [Conv3×3, BN, ReLU]', e3, N // 4, conv_out(conv_out(N // 4, 3, 1, 1), 3, 1, 1))
    p3 = m.pool(e3); add('pool3', 'MaxPool 2×2 S=2', p3, N // 4, conv_out(N // 4, 2, 0, 2))
    e4 = m.enc4(p3); add('enc4', '2× [Conv3×3, BN, ReLU]', e4, N // 8, conv_out(conv_out(N // 8, 3, 1, 1), 3, 1, 1))
    p4 = m.pool(e4); add('pool4', 'MaxPool 2×2 S=2', p4, N // 8, conv_out(N // 8, 2, 0, 2))
    b = m.bottleneck(p4); add('bottleneck', '2× [Conv3×3, BN, ReLU]', b, N // 16, conv_out(conv_out(N // 16, 3, 1, 1), 3, 1, 1))
    d = b; skips = [e4, e3, e2, e1]
    for lvl, (up, dec, s) in enumerate(zip([m.up4, m.up3, m.up2, m.up1], [m.dec4, m.dec3, m.dec2, m.dec1], skips)):
        n_in = d.shape[-1]; L = 4 - lvl
        u = up(d);  add(f'up{L}', 'ConvTranspose 2×2 S=2', u, n_in, tconv_out(n_in, 2, 0, 2))
        c = torch.cat([u, s], 1); add(f'concat{L}', f'concat with enc{L} (skip)', c)
        d = dec(c); add(f'dec{L}', '2× [Conv3×3, BN, ReLU]', d, c.shape[-1], conv_out(conv_out(c.shape[-1], 3, 1, 1), 3, 1, 1))
    o = m.out(d); add('output', 'Conv1×1 → 1 logit (+ sigmoid)', o, N, conv_out(N, 1, 0, 1))
table = pd.DataFrame(rows); table
""")

md(r"""
**Design choices**

| Choice | Our option | Why |
|---|---|---|
| Padding | **'same'** (P = 1 for 3×3) | Every conv keeps the size, so encoder and decoder maps match and the skip connections are concatenated **without cropping**. The output mask is 128×128 = the input, so it maps 1:1 back to the image. 'valid' padding (original paper) would shrink the output and lose the image border — where the pet often touches the frame. |
| Downsampling | **2×2 max pooling** | No parameters, keeps the strongest response (edges of fur/ears), standard U-Net. Strided convolution would add parameters with little benefit on a dataset of 3k training images. |
| Upsampling | **2×2 transposed convolution** | Learnable upsampling; it also halves the channels before the concatenation (as in the original U-Net). Bilinear/nearest are parameter-free alternatives but need an extra conv to reduce channels. |
| Output layer | **1 channel + sigmoid** | The task is binary (pet vs background), so one probability per pixel is enough; softmax with 2 channels would be equivalent but redundant. |
| Depth / filters | 4 levels, 32 → 512 filters | At 128 px, 4 poolings give an 8×8 bottleneck: each bottleneck cell "sees" the whole pet (large receptive field) — needed for large objects. 32 base filters (≈ 7.8 M params) is enough and fast on CPU. |
| Normalisation | BatchNorm after each conv | Faster, more stable training. |
""")

# =============================================================================
md(r"""
## Task 4 — Training

**Setup.** Adam (lr 1e-3) with a cosine learning-rate schedule, 30 epochs, batch 32, float32 on the GPU (fp16 was tested: on this GTX 1660 it is slower and overflows to NaN in eval mode, so it is not used). Augmentation (train set only, applied on the GPU): random horizontal flip, random brightness/contrast change, and a small random scale-and-shift. The model with the best **validation Dice** is kept.

**Losses compared** (same model, same data, same seed):
* **BCE** — per-pixel binary cross-entropy.
* **Dice loss** = 1 − Dice (soft, computed on probabilities).
* **Jaccard / IoU loss** = 1 − IoU (soft).
* **BCE + Dice** — sum of both.
""")

code(r"""
def soft_dice_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits.float()); inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()

def soft_jaccard_loss(logits, y, eps=1.0):
    p = torch.sigmoid(logits.float()); inter = (p * y).sum((1, 2, 3))
    union = p.sum((1, 2, 3)) + y.sum((1, 2, 3)) - inter
    return (1 - (inter + eps) / (union + eps)).mean()

bce = lambda logits, y: F.binary_cross_entropy_with_logits(logits.float(), y)
LOSSES = {'BCE': bce, 'Dice': soft_dice_loss, 'Jaccard': soft_jaccard_loss,
          'BCE+Dice': lambda l, y: bce(l, y) + soft_dice_loss(l, y)}

to_gpu_x = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).contiguous().to(device)      # uint8 on GPU
to_gpu_y = lambda a: torch.from_numpy(a).unsqueeze(1).float().to(device)
Xtr, Ytr, Xva, Yva = to_gpu_x(X['train']), to_gpu_y(Y['train']), to_gpu_x(X['val']), to_gpu_y(Y['val'])

def augment(x, y):
    # x float [0,1] (B,3,H,W), y (B,1,H,W) — augmentation on the GPU
    B = x.shape[0]
    flip = torch.rand(B, 1, 1, 1, device=x.device) < 0.5
    x, y = torch.where(flip, x.flip(3), x), torch.where(flip, y.flip(3), y)
    # brightness / contrast
    c = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
    b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(-0.1, 0.1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = ((x - mean) * c + mean + b).clamp(0, 1)
    # small random scale + shift (same affine grid for image and mask)
    s = torch.empty(B, device=x.device).uniform_(0.85, 1.15)
    t = torch.empty(B, 2, device=x.device).uniform_(-0.1, 0.1)
    theta = torch.zeros(B, 2, 3, device=x.device)
    theta[:, 0, 0] = s; theta[:, 1, 1] = s; theta[:, :, 2] = t
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    y = (F.grid_sample(y, grid, mode='nearest', padding_mode='reflection', align_corners=False) > 0.5).float()
    return x, y

@torch.no_grad()
def predict_batches(model, Xu8, bs=128):
    model.eval(); out = []
    for k in range(0, len(Xu8), bs):
        out.append(torch.sigmoid(model(Xu8[k:k + bs].float() / 255)))
    return torch.cat(out)

def val_scores(prob, y):
    p = (prob > 0.5).float(); inter = (p * y).sum((1, 2, 3)); ps, ys = p.sum((1, 2, 3)), y.sum((1, 2, 3))
    dice = ((2 * inter + 1e-6) / (ps + ys + 1e-6)).mean().item()
    iou = ((inter + 1e-6) / (ps + ys - inter + 1e-6)).mean().item()
    return dice, iou

def train(loss_name, epochs=30, bs=32, lr=1e-3):
    torch.manual_seed(SEED)
    model = UNet(base=32).to(device)
    loss_fn = LOSSES[loss_name]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps = epochs * (len(Xtr) // bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    hist, best, best_state = [], -1, None
    g = torch.Generator(device='cpu').manual_seed(SEED)
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); run = 0.0
        idx = torch.randperm(len(Xtr), generator=g)
        for k in range(len(Xtr) // bs):
            j = idx[k * bs:(k + 1) * bs].to(device)
            xb, yb = augment(Xtr[j].float() / 255, Ytr[j])
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            run += loss.item()
        prob = predict_batches(model, Xva)
        logit_va = torch.logit(prob.clamp(1e-6, 1 - 1e-6))
        vloss = loss_fn(logit_va, Yva).item()
        vdice, viou = val_scores(prob, Yva)
        hist.append({'epoch': ep, 'train_loss': run / (len(Xtr) // bs), 'val_loss': vloss, 'val_dice': vdice, 'val_iou': viou})
        if vdice > best:
            best = vdice; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == 1:
            print(f'[{loss_name:8s}] ep {ep:2d}  train {hist[-1]["train_loss"]:.4f}  val {vloss:.4f}  '
                  f'val Dice {vdice:.4f}  val IoU {viou:.4f}  ({time.time() - t0:.1f}s/epoch)')
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)
""")

code(r"""
models, hists = {}, {}
t_all = time.time()
for name in LOSSES:
    models[name], hists[name] = train(name, epochs=2 if SMOKE else 30)
    torch.save(models[name].state_dict(), f'{OUT}/unet_{name.replace("+", "_")}.pt')
print(f'total training time: {(time.time() - t_all) / 60:.1f} min')
pd.concat({k: v for k, v in hists.items()}).to_csv(f'{OUT}/training_history.csv')
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for name, h in hists.items():
    l, = ax[0].plot(h.epoch, h.train_loss, label=f'{name} train')
    ax[0].plot(h.epoch, h.val_loss, '--', color=l.get_color(), label=f'{name} val')
    ax[1].plot(h.epoch, h.val_dice, label=name); ax[2].plot(h.epoch, h.val_iou, label=name)
ax[0].set_title('Loss (each model on its own loss)'); ax[0].set_yscale('log'); ax[0].legend(fontsize=7, ncol=2)
ax[1].set_title('Validation Dice'); ax[2].set_title('Validation IoU (Jaccard)')
for a in ax: a.set_xlabel('epoch'); a.grid(alpha=.3)
ax[1].legend(); ax[2].legend()
plt.tight_layout(); plt.savefig(f'{OUT}/task4_curves.png', dpi=120); plt.show()

cmp = pd.DataFrame({n: {'best val Dice': h.val_dice.max(), 'best val IoU': h.val_iou.loc[h.val_dice.idxmax()],
                        'best epoch': int(h.epoch[h.val_dice.idxmax()])} for n, h in hists.items()}).T
cmp
""")

code(r"""
# How Dice loss and Jaccard loss differ: same prediction quality, different loss values
iou_grid = np.linspace(0, 1, 101); dice_grid = 2 * iou_grid / (1 + iou_grid)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(iou_grid, 1 - dice_grid, label='Dice loss = 1 − Dice'); ax[0].plot(iou_grid, 1 - iou_grid, label='Jaccard loss = 1 − IoU')
ax[0].set_xlabel('IoU of the prediction'); ax[0].set_ylabel('loss'); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title('Jaccard loss ≥ Dice loss for the same prediction')
ax[1].plot(iou_grid, (1 - iou_grid) / np.maximum(1 - dice_grid, 1e-9)); ax[1].set_ylim(1, 2.05)
ax[1].set_xlabel('IoU'); ax[1].set_ylabel('Jaccard loss / Dice loss'); ax[1].grid(alpha=.3)
ax[1].set_title('Ratio = 1 + IoU: up to 2× larger')
plt.tight_layout(); plt.savefig(f'{OUT}/task4_dice_vs_jaccard_loss.png', dpi=120); plt.show()
print(pd.DataFrame({'IoU': [0.2, 0.5, 0.8, 0.9, 0.95], 'Dice': [round(2 * i / (1 + i), 3) for i in [0.2, 0.5, 0.8, 0.9, 0.95]],
                    'Dice loss': [round(1 - 2 * i / (1 + i), 3) for i in [0.2, 0.5, 0.8, 0.9, 0.95]],
                    'Jaccard loss': [round(1 - i, 3) for i in [0.2, 0.5, 0.8, 0.9, 0.95]]}).to_string(index=False))
""")

md(r"""
**Dice loss vs Jaccard loss.** Both measure overlap, but for the same prediction **Jaccard loss is always larger**: Jaccard loss = (1 + IoU) · Dice loss. A prediction with IoU = 0.8 gets Dice loss 0.11 but Jaccard loss 0.20. So Jaccard **penalises errors more strongly** (up to 2× near a perfect prediction), which keeps a stronger signal on the remaining boundary errors when the model is already good; Dice loss is "softer" and looks smaller for the same mistake. Both ignore the true negatives, so they are not dominated by the background. BCE, in contrast, scores every pixel independently, so it gives well-calibrated probabilities but does not directly optimise the overlap.

The comparison of the four losses on the validation set is discussed in the summary at the end of the notebook.
""")

# =============================================================================
md(r"""
## Task 5 — Evaluation on the test set

The best model (highest validation Dice among the four losses) is evaluated on the **3,669 official test images**. Predictions are made at 128 × 128, the probability map is resized back to the **original image size**, and thresholded at 0.5 (raw mask, no post-processing) — the same pipeline as the web app. The baselines were scored the same way in Task 2.
""")

code(r"""
best_name = cmp['best val Dice'].idxmax()
model = models[best_name].eval()
print('Selected model:', best_name)

Xte = to_gpu_x(X['test'])
prob_test = predict_batches(model, Xte)[:, 0].cpu().numpy()     # (N,128,128) probabilities
del Xte

def unet_mask(k, i, img):
    h, w = img.shape[:2]
    return (cv2.resize(prob_test[k], (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5).astype(np.uint8)

res_unet, per_unet = evaluate(unet_mask, test_ids, f'U-Net ({best_name})')
results = pd.DataFrame([res_unet, res_otsu, res_km]).set_index('method')
results.T
""")

code(r"""
tp, fp, fn, tn = [res_unet[k] for k in ['TP', 'FP', 'FN', 'TN']]
cm = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(5, 4))
ax.imshow(cm, cmap='Blues')
for (r, c), v in np.ndenumerate(cm):
    ax.text(c, r, f'{v:,}\n({100 * v / cm.sum():.1f} %)', ha='center', va='center', color='white' if v > cm.max() / 2 else 'black')
ax.set_xticks([0, 1], ['pred background', 'pred pet']); ax.set_yticks([0, 1], ['true background', 'true pet'])
ax.set_title(f'U-Net confusion matrix (test, pixels)'); plt.tight_layout(); plt.savefig(f'{OUT}/task5_confusion.png', dpi=120); plt.show()

fmt = results[['accuracy', 'specificity', 'recall', 'precision', 'IoU (global)', 'Dice (global)', 'IoU (mean per image)', 'Dice (mean per image)']]
print(fmt.round(4).to_string())
""")

md(r"""
### Why accuracy can look excellent while the overlap is poor
""")

code(r"""
gt_fg = (res_unet['TP'] + res_unet['FN']) / sum(res_unet[k] for k in ['TP', 'FP', 'FN', 'TN'])
print(f'1) A "model" that predicts BACKGROUND everywhere would get accuracy = {100 * (1 - gt_fg):.1f} % on our test set, '
      f'but IoU = Dice = 0 (it finds no pet at all).')
print(f'2) Otsu: accuracy {100 * res_otsu["accuracy"]:.1f} %, but IoU only {res_otsu["IoU (global)"]:.3f}.')
small = per_unet[(per_unet.acc > 0.95) & (per_unet.iou < 0.6)].sort_values('iou')
print(f'3) U-Net test images with accuracy > 95 % but IoU < 0.6: {len(small)}  '
      f'(their mean pet size: {small.fg_pct.mean():.1f} % of the image vs {per_unet.fg_pct.mean():.1f} % overall)')
print(small.head(5).round(3).to_string(index=False))
""")

md(r"""
Accuracy counts the true negatives (TN). Background is ~ 58 % of the test pixels, so a large TN term inflates accuracy even when most of the pet is missed. On images where the pet is **small**, getting the background right already gives > 95 % accuracy, while missing half of the pet gives a poor IoU. IoU and Dice ignore TN and only look at the pet pixels (TP, FP, FN), so they show the real quality of the segmentation.
""")

code(r"""
def error_map(img, pred, gt):
    p, g = pred.astype(bool), gt.astype(bool)
    out = (img.astype(np.float32) * 0.35).astype(np.uint8)
    out[p & g] = (0, 200, 0)      # TP  - green
    out[p & ~g] = (230, 0, 0)     # FP  - red (false alarm)
    out[~p & g] = (0, 90, 255)    # FN  - blue (missed)
    return out

ranked = per_unet.reset_index().sort_values('iou')
picks = [ranked.iloc[-1], ranked.iloc[len(ranked) // 2], ranked.iloc[len(ranked) // 10], ranked.iloc[0]]
labels = ['best', 'median', '10th percentile', 'worst']
fig, ax = plt.subplots(4, 4, figsize=(16, 16))
for r, (row, lab) in enumerate(zip(picks, labels)):
    k, i = int(row['index']), row['id']
    img, gt = load_image(i), load_mask(i); pred = unet_mask(k, i, img)
    ax[r, 0].imshow(img); ax[r, 0].set_title(f'{lab}: {i}')
    ax[r, 1].imshow(gt, cmap='gray'); ax[r, 1].set_title('ground truth')
    ax[r, 2].imshow(pred, cmap='gray'); ax[r, 2].set_title('U-Net prediction')
    ax[r, 3].imshow(error_map(img, pred, gt)); ax[r, 3].set_title(f'IoU {row.iou:.3f}  Dice {row.dice:.3f}')
for a in ax.ravel(): a.axis('off')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=(0, .78, 0), label='TP — correct pet pixels'), Patch(color=(.9, 0, 0), label='FP — false alarm'),
                    Patch(color=(0, .35, 1), label='FN — missed')], loc='lower center', ncol=3, fontsize=12)
plt.tight_layout(rect=(0, .03, 1, 1)); plt.savefig(f'{OUT}/task5_error_maps.png', dpi=90); plt.show()
""")

md(r"""
### IoU (Jaccard) and Dice — mean and per image
""")

code(r"""
print(f"Mean over the test set: IoU = {per_unet.iou.mean():.4f}   Dice = {per_unet.dice.mean():.4f}")
sample = per_unet.iloc[np.linspace(0, len(per_unet) - 1, 8).astype(int)].copy()
sample['2·IoU/(1+IoU)'] = 2 * sample.iou / (1 + sample.iou)
sample['Dice − IoU'] = sample.dice - sample.iou
print(sample[['id', 'iou', 'dice', '2·IoU/(1+IoU)', 'Dice − IoU']].round(4).to_string(index=False))

identity_err = np.abs(per_unet.dice - 2 * per_unet.iou / (1 + per_unet.iou)).max()
print(f'\nmax |Dice − 2·IoU/(1+IoU)| over all {len(per_unet)} test images: {identity_err:.2e}')
print('Dice ≥ IoU for every image:', bool((per_unet.dice >= per_unet.iou - 1e-12).all()))
print(f'Note: the identity holds per image. Mean Dice ({per_unet.dice.mean():.4f}) is NOT exactly 2·meanIoU/(1+meanIoU) '
      f'({2 * per_unet.iou.mean() / (1 + per_unet.iou.mean()):.4f}) because averaging and the formula do not commute.')

fig, ax = plt.subplots(figsize=(6, 4))
ax.scatter(per_unet.iou, per_unet.dice - per_unet.iou, s=4, alpha=.4, label='test images')
g = np.linspace(0, 1, 200); ax.plot(g, 2 * g / (1 + g) - g, 'k', label='theory: IoU(1−IoU)/(1+IoU)')
ax.set_xlabel('IoU'); ax.set_ylabel('Dice − IoU'); ax.legend(); ax.grid(alpha=.3); ax.set_title('Gap between Dice and IoU')
plt.tight_layout(); plt.savefig(f'{OUT}/task5_dice_iou_gap.png', dpi=120); plt.show()
""")

md(r"""
**When are the two scores close?** Dice − IoU = IoU(1 − IoU)/(1 + IoU). The gap is **0 at IoU = 0 and IoU = 1** and is **largest (≈ 0.17) at IoU ≈ 0.41**. So for very good images (IoU > 0.9) the two scores are almost the same, and for medium-quality images Dice looks much better than IoU.

**Main metric: IoU (Jaccard), mean per image.** It is the stricter score (it does not "inflate" medium results), it is the standard in segmentation benchmarks, and the per-image mean treats every photo equally, whatever the pet size — which matches the app, where each user uploads one photo. Dice is always reported next to it, but we never compare a Dice value with an IoU value.
""")

code(r"""
# U-Net vs classical baselines — same metric, same test images
comp = results[['IoU (mean per image)', 'Dice (mean per image)', 'IoU (global)', 'accuracy']].copy()
print(comp.round(4).to_string())
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(comp.index, comp['IoU (mean per image)'], color=['tab:green', 'tab:grey', 'tab:grey'])
for k, v in enumerate(comp['IoU (mean per image)']): ax.text(k, v + .01, f'{v:.3f}', ha='center')
ax.set_ylabel('mean IoU (Jaccard) per image'); ax.set_ylim(0, 1); ax.set_title('Test set — IoU (Jaccard)')
plt.tight_layout(); plt.savefig(f'{OUT}/task5_vs_baseline.png', dpi=120); plt.show()
""")

# =============================================================================
code(r"""
# Sensitivity check: the same scores without the test images whose mask is broken (Task 1)
clean = lambda per: per[~per.id.isin(bad_ids)]
print(f'Test images with a broken mask: {sum(i in bad_ids for i in test_ids)} of {len(test_ids)}')
print(pd.DataFrame({name: {'IoU (all test images)': per.iou.mean(), 'IoU (without broken masks)': clean(per).iou.mean(),
                           'Dice (all test images)': per.dice.mean(), 'Dice (without broken masks)': clean(per).dice.mean()}
                    for name, per in [('U-Net', per_unet), ('Otsu', per_otsu), ('K-means', per_km)]}).T.round(4).to_string())
""")

md(r"""
### Error analysis — where and why does the model fail?
""")

code(r"""
per_unet['species'] = np.where(per_unet.id.str[0].str.isupper(), 'cat', 'dog')
per_unet['breed'] = per_unet.id.str.rsplit('_', n=1).str[0]
per_unet['size_bin'] = pd.cut(per_unet.fg_pct, [0, 10, 20, 40, 60, 100], labels=['<10 %', '10–20 %', '20–40 %', '40–60 %', '>60 %'])
print('By species:\n', per_unet.groupby('species').iou.agg(['mean', 'count']).round(3), '\n')
print('By pet size (% of the image):\n', per_unet.groupby('size_bin', observed=True).iou.agg(['mean', 'count']).round(3), '\n')
br = per_unet.groupby('breed').iou.mean().sort_values()
print('Hardest breeds:\n', br.head(5).round(3), '\n\nEasiest breeds:\n', br.tail(5).round(3))
print(f'\nShare of test images with IoU < 0.7: {100 * (per_unet.iou < 0.7).mean():.1f} %')
""")

code(r"""
worst = per_unet.reset_index().sort_values('iou').head(8)
fig, ax = plt.subplots(2, 4, figsize=(18, 9))
for a, (_, row) in zip(ax.ravel(), worst.iterrows()):
    img, gt = load_image(row.id), load_mask(row.id)
    a.imshow(error_map(img, unet_mask(int(row['index']), row.id, img), gt)); a.axis('off')
    a.set_title(f'{row.id}\nIoU {row.iou:.2f}, pet = {row.fg_pct:.0f} % of image')
plt.suptitle('8 worst test images (green TP, red FP, blue FN)'); plt.tight_layout(); plt.savefig(f'{OUT}/task5_worst.png', dpi=90); plt.show()
""")

md(r"""
**Where and why the model fails (test set, U-Net BCE+Dice):**

1. **Annotation errors, not model errors.** The 7 lowest-scoring test images (IoU = 0) all have an *empty* ground-truth mask although a pet is clearly visible (found in Task 1). The model segments the pet correctly, but every predicted pet pixel counts as a false positive. Removing these 7 images changes the mean IoU only from 0.858 to 0.860, so the main results are not driven by them.
2. **Small pets.** Mean IoU falls from 0.899 for pets covering > 60 % of the image to 0.748 for pets covering < 10 %. At 128 × 128 a small pet is only a few hundred pixels, so a boundary error of 1–2 pixels is a large share of the object, and after upsampling to the original size the outline is coarse.
3. **Unusual views and lighting.** The worst *real* failure (miniature_pinscher_33) is a dark, sideways photo with the dog cut by the image border: the model has almost never seen this context and misses most of the dog.
4. **Objects touching the pet.** Toys, hands, blankets and cushions with a similar colour or texture are sometimes merged with the pet (beagle_31: the ball becomes "dog", the legs in the grass are missed).
5. **Breeds with short, background-coloured fur** are hardest: miniature pinscher (0.773), German shorthaired (0.778), Sphynx (0.799), Egyptian Mau (0.809). Long-haired, high-contrast breeds are easiest: Newfoundland (0.911), Samoyed (0.910). Cats (0.853) and dogs (0.861) are close.

Possible improvements: train at a higher resolution (256 × 256) for small pets, add rotation augmentation for unusual views, and clean the broken masks in the training data, as was done here.
""")

# =============================================================================
md(r"""
## Post-processing → measurements

The raw mask is cleaned and turned into numbers ([`app/inference.py`](app/inference.py)):
1. **Threshold** the probability map at 0.5.
2. **Morphological opening** (removes isolated false-alarm specks) and **closing** (fills thin gaps), elliptical kernel ≈ 1 % of the image size.
3. **Connected components**: components smaller than 0.5 % of the image are removed as noise; **holes are filled** (a pet has no holes).
4. **Measurements**: area in pixels and % of the image, **count** of pets, and for each pet width, height (bounding box) and **length** (major axis of the fitted ellipse).
""")

code(r"""
def unet_mask_pp(k, i, img):
    h, w = img.shape[:2]
    return postprocess(cv2.resize(prob_test[k], (w, h), interpolation=cv2.INTER_LINEAR))

res_pp, per_pp = evaluate(unet_mask_pp, test_ids, f'U-Net ({best_name}) + post-processing')
print(pd.DataFrame([res_unet, res_pp]).set_index('method')[['IoU (mean per image)', 'Dice (mean per image)', 'precision', 'recall']].round(4).to_string())

# count accuracy: number of connected components vs ground truth
def n_comp(m): return measure(m)['count']
cnt = []
for k, i in enumerate(test_ids[:600]):
    img, gt = load_image(i), load_mask(i)
    cnt.append((n_comp(postprocess(gt.astype(np.float32))), n_comp(unet_mask(k, i, img)), n_comp(unet_mask_pp(k, i, img))))
cnt = np.array(cnt)
print(f'\nPet count correct (first 600 test images): raw mask {100 * (cnt[:, 1] == cnt[:, 0]).mean():.1f} %  ->  '
      f'after post-processing {100 * (cnt[:, 2] == cnt[:, 0]).mean():.1f} %')
""")

code(r"""
k = int(per_unet.reset_index().sort_values('iou').iloc[len(per_unet) // 4]['index']); i = test_ids[k]
img = load_image(i); h, w = img.shape[:2]
prob = cv2.resize(prob_test[k], (w, h)); raw = (prob >= .5).astype(np.uint8); clean = postprocess(prob)
meas = measure(clean)
fig, ax = plt.subplots(1, 4, figsize=(18, 4.5))
ax[0].imshow(img); ax[0].set_title(i); ax[1].imshow(prob, cmap='magma'); ax[1].set_title('probability')
ax[2].imshow(raw, cmap='gray'); ax[2].set_title(f'raw mask: {measure(raw)["count"]} component(s)')
ax[3].imshow(clean, cmap='gray'); ax[3].set_title(f'post-processed: {meas["count"]} pet(s), {meas["area_pct"]:.1f} % of image')
for a in ax: a.axis('off')
plt.tight_layout(); plt.savefig(f'{OUT}/postprocessing.png', dpi=100); plt.show()
print(json.dumps(meas, indent=1, default=float))
""")

# =============================================================================
md(r"""
## Deployment optimisation and export

The web app runs on a **CPU** (free Hugging Face Space). To return a result in well under a second:
* small input (128 × 128) and a compact U-Net (32 base filters);
* the model is loaded **once** at start-up, in `eval()` mode, with `torch.inference_mode()`;
* resizing back to the original size is done on the probability map with OpenCV (fast).

Below: the measured inference time on this machine's CPU and GPU, then the model and 5 sample images are copied into `app/`.
""")

code(r"""
import psutil
print(f'CPU load of this machine just before timing: {psutil.cpu_percent(1):.0f} %  (other programs slow the CPU numbers down)')
cpu_model = UNet(base=32); cpu_model.load_state_dict({k: v.cpu() for k, v in model.state_dict().items()}); cpu_model.eval()
torch.set_num_threads(2)  # free HF Spaces CPU has 2 vCPUs
img = load_image(test_ids[0]); x = to_tensor(resize_for_model(img))
def bench(m, x, n=30):
    with torch.inference_mode():
        for _ in range(3): m(x)
        if x.is_cuda: torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n): m(x)
        if x.is_cuda: torch.cuda.synchronize()
    return 1000 * (time.perf_counter() - t) / n
ms_cpu = bench(cpu_model, x)
ms_gpu = bench(model.float(), x.to(device)) if device == 'cuda' else float('nan')
t = time.perf_counter(); m_ = postprocess(cv2.resize(torch.sigmoid(cpu_model(x))[0, 0].detach().numpy(), img.shape[1::-1])); measure(m_)
ms_full = 1000 * (time.perf_counter() - t)
torch.set_num_threads(os.cpu_count())
print(f'U-Net forward pass: CPU (2 threads) {ms_cpu:.1f} ms | GPU {ms_gpu:.1f} ms')
print(f'Full pipeline on CPU (predict + resize + post-process + measure): {ms_full:.1f} ms')

os.makedirs('app/samples', exist_ok=True)
torch.save(cpu_model.state_dict(), 'app/unet_pets.pt')
print(f"saved app/unet_pets.pt ({os.path.getsize('app/unet_pets.pt') / 1e6:.1f} MB)")
good = per_unet.sort_values('iou', ascending=False).head(max(40, len(per_unet) // 4))
cats, dogs = good[good.species == 'cat'].id.tolist(), good[good.species == 'dog'].id.tolist()
small = per_unet[per_unet.fg_pct < 20].sort_values('iou', ascending=False).id.tolist()
sample_ids = list(dict.fromkeys(cats[3::17][:2] + dogs[5::17][:2] + small[:1]))
for s in sample_ids:
    Image.fromarray(load_image(s)).save(f'app/samples/{s}.jpg', quality=92)
print('samples:', sample_ids)
""")

md(r"""
## Results summary and discussion

| Method (test set, 3,669 images) | IoU / Jaccard (mean per image) | Dice (mean per image) | Accuracy |
|---|---|---|---|
| Otsu threshold | 0.399 | 0.539 | 64.4 % |
| K-means (k = 2) | 0.414 | 0.552 | 65.4 % |
| **U-Net, BCE + Dice loss** | **0.858** | **0.918** | **93.8 %** |

**Main metric: IoU (Jaccard), mean per image.** U-Net more than doubles the IoU of both classical methods (0.858 vs 0.399 / 0.414), on the same test images and with the same metric.

**Loss comparison (validation set, best epoch):**

| Loss | val Dice | val IoU |
|---|---|---|
| BCE | 0.913 | 0.850 |
| Dice | 0.907 | 0.838 |
| Jaccard | 0.906 | 0.838 |
| **BCE + Dice** | **0.917** | **0.854** |

* **BCE + Dice is best**, by a small but consistent margin: it has the highest validation Dice in 15 of the last 16 epochs (see the curves). BCE gives a smooth, per-pixel gradient that trains the network quickly; the Dice term adds a direct push on the overlap, which is what we measure.
* **BCE alone is already strong** (0.850 IoU): the pet covers ≈ 41 % of the pixels, so the background does not dominate the loss. This confirms the expectation from Task 1: overlap losses matter much less here than for retinal vessels (8–12 %).
* **Pure Dice and pure Jaccard losses end slightly lower** (0.838 val IoU each). They only measure overlap per image, so the gradient of each pixel depends on the whole image; without the per-pixel BCE term the boundaries are learned a little less precisely. All four curves are noisy in the first ~10 epochs (e.g. BCE + Dice dips to 0.70 val Dice at epoch 5) and settle once the learning rate decays.
* **Dice vs Jaccard loss end up almost identical**: both rank predictions in the same order. Jaccard's penalty is larger (Jaccard loss = (1 + IoU) × Dice loss), but that mostly rescales the gradient, and Adam adapts its step size to the gradient scale.

**Accuracy is misleading:** predicting "background" everywhere already gives 58 % accuracy, and Otsu reaches 64 % accuracy with an IoU of only 0.39. On images with a small pet the U-Net reaches > 95 % accuracy while its IoU is below 0.6.

**Dice vs IoU:** on our own numbers Dice = 2·IoU / (1 + IoU) holds for every test image (max error 1e-16) and Dice ≥ IoU everywhere. The gap is small for good images (IoU 0.93 → Dice 0.96) and larger for medium ones (IoU 0.75 → Dice 0.86).

**Post-processing** barely changes the overlap (IoU 0.858 → 0.859) but makes the **pet count** right much more often (65.8 % → 90.0 % of images), because it removes the small false-alarm blobs that would each be counted as a pet.

**Deployment:** one U-Net forward pass takes ≈ 100 ms on 2 CPU threads (≈ 7 ms on the GPU), so the web app answers well within a few seconds. Note: the CPU timings in the cell above were measured while another heavy program was using 100 % of this machine's CPU, so they are pessimistic. Measured again through the web app with an idle CPU (all 6 cores of an i5-10400F), on the 5 sample images: U-Net ≈ 35 ms, full request (preprocess + predict + post-process + measurements) ≈ 70 ms.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, 'unet_pets.ipynb')
print('written', len(cells), 'cells')
