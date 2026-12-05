# PetFinder Pawpularity — Predicting Photo Popularity

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Task](https://img.shields.io/badge/task-regression-8A2BE2)
![Course](https://img.shields.io/badge/CS5131-Computer%20Vision-C00000)

Team project for **CS5131 Computer Vision** (Fall 2026, University of Cincinnati,
Dr. Vikram Ravindra). We predict the **Pawpularity score** of a pet adoption photo
from the raw image, compare a classical non-neural baseline against convolutional
networks, and study how the results depend on training-set size, on the way the data is
split, and on where the models fail.

> **Status:** 🚧 in progress. Sections marked **TODO** are filled in as the work lands.
> Interim checkpoint: 30 Oct 2026. Final report, one-pagers and repository: 4 Dec 2026.

## Team

| Member | GitHub | Role / what they are building |
|---|---|---|
| Sophia Munoz | [@munozsophia](https://github.com/munozsophia) | Classical (non-neural) baseline models and the evaluation code that scores every model |
| Veronica Malusky | [@maluskvp](https://github.com/maluskvp) | Training and testing the models; helps code model generation and performance measurement |
| Abby Kraft | [@abkatchill](https://github.com/abkatchill) | Data preparation and the train / validation / test splits; helps train the models |
| Jake Martin | [@jakeMartin614](https://github.com/jakeMartin614) | Code that generates the models; testing through Kaggle |

All members contribute to the literature survey, review each other's code, write an
individual one-pager, and present part of the final presentation.

## The Problem

[PetFinder.my Pawpularity Score](https://www.kaggle.com/competitions/petfinder-pawpularity-score)
(Kaggle): given a photo of a pet, predict how popular the listing will be, a score
from 1 to 100.

- **Task:** regression on raw images.
- **Training data:** 9,912 photos, each with a Pawpularity score and 12 hand-labelled
  yes/no metadata flags: `Subject Focus`, `Eyes`, `Face`, `Near`, `Action`, `Accessory`,
  `Group`, `Collage`, `Human`, `Occlusion`, `Info`, `Blur`.
- **Test data:** the competition's `test.csv` and `test/` folder contain only 8
  unlabelled images, so they cannot be scored. We evaluate on a held-out test set
  that we carve out of the training data (see [Split protocol](#split-protocol)).
- **Why it is interesting:** the target is arguably not fully determined by the image
  (the same photo could be popular or not depending on the listing), so part of the
  error is irreducible, and the analysis has to say how much.

## What This Project Contains

| Course component | What we do | Status |
|---|---|---|
| Literature survey | Current approaches to image-based popularity / quality regression | ✅ |
| Classical baseline (non-neural) | Hand-designed color and edge features with ridge, SVR and random forest, plus metadata-only and predict-the-mean baselines (see [Classical baseline](#classical-baseline)) | ✅ |
| Learned model | SWIN_B Transformer | ✅ |
| Split protocol | Frozen test set, naive random split versus a principled split | ✅ |
| Generalisation study | Error as a function of training-set size; where it saturates | ✅ |
| Robustness analysis | **TODO:** the change in capture conditions we evaluate under (e.g. the metadata flags `Blur`, `Collage`, `Group`) | 🚧 |
| Error analysis with images | Worst predictions shown and grouped by what they have in common; `evaluate.py` produces the figures for any model's predictions | ✅ (classical done) |
| Reproducibility | Environment, fixed seeds, compute budget, one command per main result | ✅ |

### Split Protocol

Declared before any training, as the course requires.

1. **Three splits from the labelled data.** The 9,912 labelled photos are divided by a
   script into our own train, validation and test sets, roughly 70 / 15 / 15 (sizes in
   the table below). The Kaggle `test/` folder has only 8 unlabelled images, so it is
   not used for evaluation.
2. **Frozen test set.** The test split is drawn once with a fixed random seed (42) and
   is not looked at during development. Model selection and tuning use the validation
   split only. The test set is evaluated **exactly once**, at the end.
3. **Principled (grouped) split.** The unit we split on is a group of near-identical
   photos, so that nearly identical photos of the same animal never appear on both sides
   of a split (otherwise the model can memorise the animal instead of learning the
   task). The competition CSV has one row per photo, so the groups are built from the
   images: each photo is embedded with an ImageNet-pretrained ResNet50, photos whose
   embeddings have cosine similarity above a threshold are merged into one group, and
   whole groups are assigned to a split. The pairs found are listed in
   `duplicate_pairs.csv` (30 pairs, cosine similarity from 0.959 to 0.999), and each
   photo's group is recorded in the `group_id` column of the grouped split files.
   **TODO:** state the similarity threshold and how it was chosen (for example, by
   inspecting duplicate pairs).
4. **Naive random split for comparison.** We also train and evaluate the same models on a
   plain random split with about the same split sizes. The gap between the two results
   measures how much leakage inflates the score, and is discussed as a finding.

| Split file (in `splits/data/splits/`) | Rows | Mean Pawpularity |
|---|--:|--:|
| `grouped_train.csv` | 6,935 | 38.1 |
| `grouped_val.csv` | 1,485 | 37.5 |
| `grouped_test.csv` | 1,492 | 38.4 |
| `random_train.csv` | 6,938 | 38.2 |
| `random_val.csv` | 1,487 | 37.2 |
| `random_test.csv` | 1,487 | 38.1 |

Each file has the `Id`, the 12 metadata flags, `Pawpularity` and a `group_id` column. No
photo appears in more than one split within either scheme. Checking the 30 duplicate
pairs against the splits: in the grouped scheme none of the 30 pairs is split across
sets, while in the random scheme 12 of the 30 are, which is the leakage the grouped
split is designed to prevent. The Pawpularity standard deviation is about 20.5 in every
split, so a model that predicts the training mean will have an RMSE of roughly 20.5.

### Classical baseline

Non-neural models on hand-designed features, in `classical.py` (shared helpers in
`common.py`).

- **Image features (2,278 numbers per photo):** an 8x8x8 HSV color histogram
  (normalised), HOG edge features on a 128x128 grayscale copy (9 orientations, 16x16
  cells, 2x2 blocks), and the grayscale mean and standard deviation.
- **Metadata features:** the 12 yes/no flags.
- **Models:** ridge (alpha = 1e5), SVR (RBF, C = 10, epsilon = 2) and a random forest
  (300 trees, depth 12), each on image features, metadata only, and both. Features are
  standardised with a scaler fitted on the training split only.
- **Selection:** by validation RMSE only; ridge alpha was tuned on the grouped
  validation split. The best configuration was image + metadata ridge on both splits.
- **Test set:** scored once per split (`--final`), after the configuration was fixed.

Findings: hand-designed features beat predicting the training mean by only about
0.13 to 0.14 RMSE, and metadata alone gives no gain. The model predicts almost the same
score for every photo (about 29 to 47 while true scores span 1 to 100), so the large
errors are the photos scored near 100 and near 1 to 3. SVR improves MAE but not RMSE,
because the target is right-skewed. The grouped and random splits give the same gain
over the mean, so leakage matters for the learned models, not for these features.

### Metrics

Regression is reported with **RMSE** (the competition's metric), which weights large
errors more heavily, and **MAE**, the average size of an error. We look at the full
distribution of errors (residual histograms, error by score range), not a single mean.
Every model is compared against the baseline that predicts the training mean.
**TODO:** add any further metric and justify it in the report.

### Results

Reported numbers are on our own held-out split of public data, so they are not directly
comparable with leaderboard scores computed on the hidden Kaggle test set. We compare
approaches and relative gaps, not absolute scores, and do not claim to match the state
of the art.

RMSE / MAE in Pawpularity points, on the frozen test split (each model evaluated once).
The mean baseline predicts the training-split mean.

| Model | Naive random split | Principled (grouped) split |
|---|---|---|
| Predict the training mean | 20.81 / 15.64 | 20.78 / 15.68 |
| Classical baseline (image + metadata ridge) | 20.68 / 15.57 | 20.64 / 15.56 |
| CNN | 17.44 / 12.66 | **TODO** |

Validation numbers used for model selection are in `classical_results_grouped.csv` and
`classical_results_random.csv` (every feature set and model).

## Repository Layout

Current contents:

```text
CS5131-Computer-Vision-Project/
├── README.md
├── main.py                   # Swin-T training script (random split); also evaluates test
├── requirements.txt          # pinned environment
├── test_best_model.py        # writes submission.csv from best_model.pth for the Kaggle test images
├── base_stats.py             # generates histogram over our random splits datasets
├── common.py                 # shared seed, metadata columns, split paths, loading, metrics
├── classical.py              # classical baselines: features, ridge / SVR / random forest
├── evaluate.py               # residual plots and worst-prediction grid for any predictions CSV
├── train.csv                 # 9,912 rows: Id, 12 metadata flags, Pawpularity
├── random_{train,val,test}.csv   # random split (copied to the repo root)
├── test.csv                  # 8 rows, no Pawpularity (unlabelled)
├── submission.csv            # predictions for the 8 Kaggle test images
├── best_model.pth            # saved weights of the best deep model (see note below)
├── train/                    # training photos, {Id}.jpg
├── test/                     # 8 test photos, {Id}.jpg
└── splits/
    └── data/splits/          # grouped split, random split, and duplicate pairs
        ├── random_{train,val,test}.csv
        ├── grouped_{train,val,test}.csv
        └── duplicate_pairs.csv
└── Written Work and Presentation/      #contains all the one-pagers from the team and the presentation powerpoint

```

Generated by the classical baseline and evaluation code: 
`classical_results_<split>.csv`, `classical_val_predictions_<split>.csv`,
`classical_test_predictions_<split>.csv`, `residual_hist_*.png` and `worst_*.png`.
The feature caches `features_*.npy` are regenerated on the first run and are gitignored.

Generated by the generalization code:
`best_model_frac100.pth`, `best_model_frac050.pth`, `best_model_frac025.pth`, `best_model_frac010.pth`, `curve_frac010_seed42.png`, `curve_frac025_seed42.png`, `curve_frac050_seed42.png`,
`curve_frac100_seed42.png`

Generated by the main neural network:
`Training_vs_Validation.png`



Planned additions (**TODO:** keep this list in sync as files are added):

```text
├── requirements.txt          # pinned environment
├── src/                      # data loading, splits, features, models, training, evaluation
├── notebooks/                # exploration and error analysis
├── results/                  # metrics tables and figures
└── report/                   # CVPR-format report and individual one-pagers
```

## Getting Started

### 1. Environment

```bash
git clone https://github.com/maluskvp/CS5131-Computer-Vision-Project.git
cd CS5131-Computer-Vision-Project

python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt  
```

### 2. Data

The data comes from the Kaggle competition and is used under its rules and the course
data-use rules. To work from a fresh clone without the data files:

1. Create a Kaggle account and accept the rules on the
   [competition page](https://www.kaggle.com/competitions/petfinder-pawpularity-score).
2. Download and unzip so that `train.csv`, `train/`, `test.csv` and `test/` sit in the
   repository root, next to `main.py`:

   ```bash
   kaggle competitions download -c petfinder-pawpularity-score
   unzip petfinder-pawpularity-score.zip
   ```

   (or download the files from the website and unzip them there).

<!-- TODO (maintainers): course rule R12 and the Kaggle rules say not to redistribute
     the dataset. If the data is committed, move it to a gitignored data/ folder and
     update the paths here and in main.py before the repository is shared or submitted. -->

### 3. Reproduce The Main Result

Classical baseline and its evaluation (run from the repository root; the first run
extracts and caches image features, about 26 min for the grouped split and 24 min for
the random split on CPU):

```bash
python classical.py --split grouped             # validation only: prints and saves the results table
python classical.py --split random
python classical.py --split grouped --final     # also scores the test set, once
python classical.py --split random --final
python evaluate.py --pred classical_val_predictions_grouped.csv --tag classical_grouped
```

`evaluate.py` accepts any predictions CSV with columns `Id,y_true,y_pred` in points
(not 0 to 1), so it can score the other models as well.

Generalization and Robustness studies (run from repository root, about 3.11 hours with 1 GPU):
```bash
python generalization.py
```

Neural Network Model and submission results (run from repository root, about 0.911758 hours with 1 GPU):
```bash
python main.py
python test_best_model.py
```

## Reproducibility

| | |
|---|---|
| Python | 3.10+ (exact versions pinned in `requirements.txt`) |
| Random seeds | 42 (splits and classical models) |
| Hardware | Deep models: NVIDIA GeForce RTX 3050 Laptop GPU. Classical baselines: CPU only, Intel Core i7-8850H (2.60 GHz), 32 GB RAM |
| Compute budget | Classical baseline, no GPU (0 GPU-hours): grouped split 26 min 22 s and random split 23 min 40 s wall-clock (feature extraction plus fitting all 18 configurations, train and validation; features are cached after the first run, and the one-time `--final` test scoring was not timed). <br><br> GPU-hours for the deep models: <br>generalization.py: 3.11 GPU-hours <br> main.py: 0.911758 GPU-hours |

## Deliverables and Dates

| Date | Deliverable |
|---|---|
| 30 Oct 2026 | Interim checkpoint: dataset, split protocol and justification, metrics, member roles, blockers |
| 24 Nov, 1 Dec, 3 Dec | Presentations (20 minutes per team, every member speaks) |
| 4 Dec 2026 | Report (CVPR format), individual one-pagers, this repository |

## Attribution, AI Use and Data Compliance

- **Reused code.** Any code adapted from another repository is linked here with a
  statement of what we added, changed or removed. **TODO:** list sources, or state that
  there are none.
- **AI tools.** Claude was used for the first version of the splitting script, which groups
  near-duplicate images using ResNet50 embeddings and creates the grouped and random
  train / validation / test splits. All AI-generated code was reviewed by the team and is adjusted as needed (for
  example, tuning the duplicate threshold after inspecting duplicate pairs).
- **Data.** Images belong to the competition and PetFinder.my and are used under the
  competition rules. Check the license before publishing any image in the report or
  slides.

## Acknowledgments

- [PetFinder.my](https://www.petfinder.my/) and Kaggle for the dataset and competition.
- *Foundations of Computer Vision*, Torralba, Isola and Freeman, the course text.
