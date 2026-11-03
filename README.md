# Tea leaf classifier: healthy / spoiled / tea mosquito bug

Three-class classifier for tea leaf photos, with a live camera view and photo upload.

| Class | Folder | What it is |
|-------|--------|------------|
| `healthy` | `healthy/` | Undamaged leaf |
| `spoiled` | `algal leaf/`, `brown blight/` | Fungal and algal leaf disease |
| `tea mosquito bug` | `Tea_Mosquito_Bug/` | Feeding damage from *Helopeltis* — dark sunken spots |

![The web page: a healthy leaf beside an affected one, and an uploaded photo with its verdict](docs/web-ui.png)

## Setup

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

The trained weights (`models/tea_leaf_classifier.pt`, 106 MiB) are stored with
[Git LFS](https://git-lfs.com). Install it **before cloning** and the file comes down with the
repository:

```
git lfs install
git clone https://github.com/kowshickj-git/Plant-diease-detection.git
```

If you cloned without Git LFS, `models/tea_leaf_classifier.pt` will be a small text pointer
instead of the model. Install Git LFS and run `git lfs pull` to fetch the real file. You can
also train your own with `train.py` (see [Retrain](#retrain)).

## Web page (easiest: upload a photo in the browser)

```
.venv\Scripts\python app.py
```

Your browser opens on `http://127.0.0.1:8000`. Drop a leaf photo onto the page, click to
pick one, or paste one with Ctrl+V — several at once is fine. Each result shows the verdict,
how confident the model is, the healthy/affected split and, for an affected leaf, how much of
it is damaged. Drag the handle across any image to compare the photo with the model's marks.

The top of the page puts a healthy leaf next to an affected one so the difference is visible
before you upload anything, and the two *Try a …* buttons run a dataset photo if you have no
photo handy.

### Live camera

The same page has a **Live camera** section. Start it, hold one leaf inside the dashed
square, and the verdict updates continuously (about 15 frames a second on an RTX 3050 —
the camera uses `/api/classify`, which skips the damage-area segmentation the upload path
runs). *Capture this frame* sends the current frame through the full path instead, so you
get the annotated image and damage boxes for it.

A classifier always returns one of its classes, so pointed at a wall this model answers
"healthy", not "nothing". The live view therefore says **No leaf detected** unless the
confidence clears 90%. That threshold is measured, not guessed:

| frame | confidence |
|-------|-----------|
| no leaf — 36 walls, desks, hands, sky, paper, textures | never above **88.3%** |
| real leaves — 120 frames, also dimmed, brightened, blurred, rotated and JPEG-crushed | never below **93.4%** |

Label smoothing caps this model near 93.6%, which is what opens the gap. Two other guards
were tried and dropped because measurement showed they do not work: counting brown pixels
as leaf-like matched a hand and a wooden desk completely, and the four flipped test-time
views agree on a blank wall just as readily as on a leaf.

The camera needs `http://127.0.0.1` or `https://` — browsers block it on other plain-HTTP
addresses. Running `app.py` as shipped is fine.

The page only serves on `127.0.0.1`, so it is reachable from this computer and nowhere else.
It uses Python's built-in HTTP server, so there is nothing extra to install, and the model
loads in the background while the page opens (uploads wait for it). Options:
`--port 8001`, `--no-browser`, `--model path\to\other.pt`. Stop it with Ctrl+C.

## Detect leaves in your own photos (annotated images)

1. Copy the image's location. In Explorer, right-click the image and choose **Copy as path**.
   In VS Code, right-click the file and choose **Copy Path**.
2. Open `detect.py` and paste it into `IMAGE_PATH = r"..."` at the top.
   A folder works too, and any quotes that came with the pasted path are removed.
3. Run `.venv\Scripts\python detect.py`

The result opens on screen and is saved to the folder named after the verdict —
`test\healthy\`, `test\spoiled\` or `test\tea_mosquito_bug\`:
* **Green box HEALTHY**, **red box SPOILED** or **violet box TEA MOSQUITO BUG**: the leaf
  and the model's verdict.
* **Orange boxes** (anything but healthy): brown, yellow or dead patches found by colour
  analysis inside the leaf, plus the damaged share of the leaf. They show where the damage
  is; the verdict itself comes from the classifier.

You can also pass paths directly: `.venv\Scripts\python detect.py "C:\photos\leaf.jpg" "C:\photos\folder"`.
If `IMAGE_PATH` is left empty (`r""`), the script asks you for a path.

`test\` in this repository holds 42 annotated examples — 12 healthy, 16 diseased, 14 tea
mosquito bug — and `results.csv` listing the prediction for each. All 42 are correct, but
they were all used in training, so they show what the output looks like, not how accurate
the model is. The accuracy figures are the cross-validation results below. Running
`detect.py` over the dataset folders regenerates the set for any images you choose.

## Plain predictions (no drawing)

```
.venv\Scripts\python predict.py path\to\photo.jpg
.venv\Scripts\python predict.py path\to\folder --csv results.csv
```

Model: `models/tea_leaf_classifier.pt` (ConvNeXt-Tiny, ImageNet-12k pretrained, 384x384 input).
Works best with one leaf per photo on a plain background, as in the training photos.

## Results

5-fold cross-validation grouped by physical leaf: 1,684 images, 1,369 distinct leaves
(73 healthy, 226 spoiled, 1,385 tea mosquito bug). Every image is predicted by a model
that never saw that leaf.

| Test                                   | Accuracy | Balanced acc. | ROC AUC |
|----------------------------------------|----------|---------------|---------|
| `raw` — the original photos            | **100%** | 100%          | 1.000   |
| `swapped` — other class's paper colour | **100%** | 100%          | 1.000   |
| `neutral` — plain grey, equal detail   | **100%** | 100%          | 1.000   |
| `sharp` — plain grey, full detail      | **100%** | 100%          | 1.000   |

Confusion matrix (identical in all four tests): `[[73,0,0], [0,226,0], [0,0,1385]]`.
Full numbers in `runs/<arch>/cv_metrics.json`; per-image predictions in `oof_predictions.csv`.

### How much does 100% actually mean?

Less than it looks, and the honest answer is worth stating:

* **The shortcuts are controlled.** The "blue border = healthy" rule scores 0% once
  backgrounds are swapped, and the sharpness rule that separated the pest class 88% of the
  time scores 50% — chance — once resolutions are equalised. So the score is not coming
  from either of those.
* **But the dataset is easy.** A plain logistic regression on 38 colour and shape
  statistics of the cut-out leaves reaches **99.1%** on the same leaf-grouped folds, and
  100% recall on the pest class. The three classes are nearly separable without any deep
  model at all, so a perfect deep score mostly says the data is clean and the classes look
  different — not that the model is hard to fool.
* **The separation is not a colour cast.** Normalising each leaf to grey-world (removing
  per-camera white balance and exposure) barely moves that baseline, 99.1% to 98.6%. The
  signal is relative colour — brown dead tissue, dark puncture spots, even green — which
  should survive a different camera's white balance.
* **What is not measured:** every photo of all three classes is a single picked leaf on
  plain paper, and the three classes come from different photo sets. Nothing here measures
  a leaf still on the bush, several leaves at once, or a phone camera in daylight. The live
  camera view is the place to check that, which is why it has a capture button.

## Why the extra steps: the dataset has shortcuts

* **Background colour:** 73 of 74 healthy photos are on blue paper and all 226 diseased
  photos are on white paper. A rule that says "blue border = healthy" scores 100% on the
  original photos and **0%** when backgrounds are swapped. A model trained naively on these
  photos learns that rule.
* **Photo shape:** all 32 square (1024x1024) photos are healthy.
* **Repeat photos:** many leaves were photographed 2-11 times. Random splits put copies of
  the same leaf in both train and validation, which inflates the score.
* **Source resolution:** the tea mosquito bug images arrive as 256x256, so their cut-out
  leaves are ~160px across, while the healthy and diseased cut-outs are ~510-560px. The
  ranges do not overlap at all, so "is this leaf blurry?" identifies the pest class
  perfectly without looking at the damage. Measured on composited leaves, a single
  threshold on image sharpness separates pest from non-pest with **88%** accuracy.
  This one is worse than the paper colour, because a camera frame is sharp: a model that
  learned it would score 100% in testing and then never recognise real bug damage through
  the camera.
* **Pre-made augmentations:** the 13,500 files in `Tea_Mosquito_Bug/` are 1,500
  photographed leaves written out 9 times each with a different rotation, flip and colour
  shift — file `n` and file `n+1500` are the same leaf. Treating them as 13,500 separate
  samples puts copies of one leaf on both sides of every split.

How the pipeline handles them:
1. `prepare_data.py` cuts each leaf out with GrabCut and strips leftover blue paper from
   the leaf edges. It groups repeat photos of the same leaf using DINOv2 similarity, after
   turning each cut-out upright so rotated copies line up. For `Tea_Mosquito_Bug/` it keeps
   only the first copy of each of the 1,500 leaves; the pre-made rotations are redundant
   because training applies its own.
2. `common.py` resamples every leaf, of every class, through a resolution drawn from one
   common range (`RES_RANGE`) before pasting it. That is what removes the resolution
   shortcut: the same sharpness threshold that scored 88% before scores **50%** —
   chance — on the equalised images.
3. `train.py` pastes each leaf onto random backgrounds every epoch (white and blue
   paper equally often for every class, plus random colours, gradients and textures). It
   also applies rotation, scale, lighting, white-balance and shadow jitter. Photos are
   padded to square, never stretched.
4. Cross-validation keeps every photo of a leaf in the same fold, and reports four
   evaluations: `raw` (the original photo, which still carries both shortcuts), `swapped`
   (the other class's paper), `neutral` (plain grey) and `sharp` (plain grey with the leaf
   left at full detail — the camera case, and the one a resolution-cheating model fails).

Excluded: `healthy/UNADJUSTEDNONRAW_thumb_23c.jpg` is a photo of grass and soil, not a tea leaf.

## Retrain

```
.venv\Scripts\python prepare_data.py                  # segment leaves, group duplicates -> cache/
.venv\Scripts\python train.py cv    --arch convnext_tiny.in12k_ft_in1k_384   # ~15 min on RTX 3050
.venv\Scripts\python train.py final --arch convnext_tiny.in12k_ft_in1k_384   # ~3 min
```

Settings: 30 epochs, AdamW (lr 1e-4 backbone / 1e-3 head, wd 0.05), cosine schedule,
label smoothing 0.1, class- and duplicate-balanced sampling, bf16, flip TTA at inference.

## Limits

* Only 40 distinct healthy leaves, all photographed in one session. The model has seen little
  variety of healthy leaves, so expect lower accuracy on photos taken very differently
  (a leaf still on the bush, several leaves in one frame, very different lighting or camera).
  Adding photos in the conditions where you will use the model is the most effective improvement.
* Confidence tops out around 95% because of label smoothing. Treat anything below ~80% as uncertain.
* The model always answers healthy or spoiled, even for photos with no tea leaf in them.
  The excluded grass-and-soil photo comes out as "spoiled".
* The leaf box and orange damage boxes come from colour segmentation built for a leaf on
  plain paper. On busy backgrounds the leaf box falls back to the whole photo.
