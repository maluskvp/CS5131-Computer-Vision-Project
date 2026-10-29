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
| Literature survey | Current approaches to image-based popularity / quality regression | 🚧 |
| Classical baseline (non-neural) | **TODO:** e.g. hand-designed features with a regularised linear model, random forest or SVR | 🚧 |
| Learned model | **TODO:** a convolutional network, trained from scratch or fine-tuned | 🚧 |
| Split protocol | Frozen test set, naive random split versus a principled split | 🚧 |
| Generalisation study | Error as a function of training-set size; where it saturates | 🚧 |
| Robustness analysis | **TODO:** the change in capture conditions we evaluate under (e.g. the metadata flags `Blur`, `Collage`, `Group`) | 🚧 |
| Error analysis with images | Worst predictions shown and grouped by what they have in common | 🚧 |
| Reproducibility | Environment, fixed seeds, compute budget, one command per main result | 🚧 |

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

### Metrics

Regression is reported with **RMSE** (the competition's metric), which weights large
errors more heavily, and **MAE**, the average size of an error. We look at the full
distribution of errors (residual histograms, error by score range), not a single mean.
Every model is compared against the baseline that predicts the training mean.
**TODO:** add any further metric and justify it in the report.

### Results

**TODO:** fill in once the experiments finish. Reported numbers are on our own held-out
split of public data, so they are not directly comparable with leaderboard scores
computed on the hidden Kaggle test set. We compare approaches and relative gaps, not
absolute scores, and do not claim to match the state of the art.

| Model | Naive random split | Principled split (frozen test) |
|---|---|---|
| Predict the training mean | **TODO** | **TODO** |
| Classical baseline | **TODO** | **TODO** |
| CNN | **TODO** | **TODO** |

## Repository Layout

Current contents:

```text
CS5131-Computer-Vision-Project/
├── README.md
├── main.py                   # entry point (placeholder so far)
├── train.csv                 # 9,912 rows: Id, 12 metadata flags, Pawpularity
├── train/                    # training photos, {Id}.jpg
├── test.csv                  # 8 rows, no Pawpularity (unlabelled)
├── test/                     # 8 test photos, {Id}.jpg
└── splits/
    └── data/splits/          # our train / validation / test splits (see Split Protocol)
        ├── grouped_{train,val,test}.csv
        ├── random_{train,val,test}.csv
        └── duplicate_pairs.csv
```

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
python -m pip install -r requirements.txt   # TODO: add requirements.txt to the repo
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

**TODO:** the exact commands, for example:

```bash
python src/make_splits.py --seed 0
python src/train_baseline.py --seed 0
python src/train_cnn.py --seed 0
python src/evaluate.py --split frozen_test      # run once, at the end
```

## Reproducibility

| | |
|---|---|
| Python | 3.10+ (exact versions pinned in `requirements.txt`) |
| Random seeds | **TODO:** the seed(s) used for splits and training |
| Hardware | **TODO:** e.g. Colab / Kaggle GPU model |
| Compute budget | **TODO:** approximate GPU-hours for the main results |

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
  **TODO:** add any further use of AI tools, as the course requires.
- **Data.** Images belong to the competition and PetFinder.my and are used under the
  competition rules. Check the license before publishing any image in the report or
  slides.

## Acknowledgments

- [PetFinder.my](https://www.petfinder.my/) and Kaggle for the dataset and competition.
- *Foundations of Computer Vision*, Torralba, Isola and Freeman, the course text.