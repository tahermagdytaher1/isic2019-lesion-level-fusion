# Fusion of ViT-B/16, Swin-T and texture features on ISIC 2019: a lesion-level evaluation

Code, data split and result summaries for the paper

> T. Magdy, H. M. Hamza, N. A. Lashin, A. Albahli, Y. S. Alsahafi, K. M. Hosny.
> *Fusion of Vision Transformer and Texture Features with Ensemble Learning for Skin Lesion
> Classification: A Lesion-Level Evaluation.* Submitted to *Discover Computing*.

The framework fuses features from ViT-B/16 and Swin-T with LBP and GLCM texture descriptors,
reduces them with PCA (512 components) and classifies them with a weighted soft-voting
ensemble of Random Forest, Gradient Boosting and a neural network. Every split is grouped by
lesion, near-duplicate images are merged before splitting, and the test set is never used
for a choice.

## Main results

| Evaluation | Accuracy | Balanced accuracy | Macro F1 | Macro AUC |
|---|---|---|---|---|
| ISIC 2019 hold-out test set (5,066 images) | 77.38% | 61.09% | 64.32% | 0.920 |
| Five-fold cross-validation (development data) | 77.39 ± 1.42% | 59.50 ± 1.80% | 63.24 ± 1.97% | – |
| Derm7pt, external (959 dermoscopic images) | 77.69% | 59.71% | 62.64% | 0.877 |
| ISIC 2019 with a random **image-level** split (for comparison only) | 89.56% | – | 86.55% | 0.981 |

The full outputs are in `results/`:

* `summary_main.txt` – hold-out test, ablation, cross-validation, baselines, cost
* `summary_image_split.txt` – the same pipeline with a random image-level split
* `summary_external.txt` – external validation on Derm7pt

## Files

| File | Purpose |
|---|---|
| `revision.py` | Main pipeline: data index, lesion-level split, backbone training, texture features, PCA, classifiers, ablation, statistics |
| `image_split.py` | Same pipeline with a random image-level split (imports `revision.py`) |
| `external.py` | External validation on Derm7pt and other datasets (imports `revision.py`) |
| `export_split.py` | Writes the lesion-level split to `splits/split_lesion_level.csv` |
| `slurm/` | Job scripts used on the MoHESR HPC facility (SLURM) |
| `splits/split_lesion_level.csv` | Subset of every ISIC 2019 image in the main experiment and in cross-validation |

## Data

The datasets are not redistributed here. Download them from their owners:

* **ISIC 2019** (training images, `ISIC_2019_Training_GroundTruth.csv`,
  `ISIC_2019_Training_Metadata.csv`): https://challenge.isic-archive.com/data/
* **Derm7pt** (`release_v0`): https://derm.cs.sfu.ca/ (registration required)

Expected layout (the root folder can be changed with the environment variable `RVIT`):

```
$RVIT/
  revision.py, image_split.py, external.py, export_split.py
  data/                      ISIC 2019 images and the two CSV files (any sub-folders)
  weights/                   optional: local copies of the timm weights
  external/derm7pt/release_v0/   meta/meta.csv and images/
  revision_results_v2/       created by the code (outputs)
```

Other environment variables: `RVIT_DATA`, `RVIT_OUT`, `RVIT_WEIGHTS`, `RVIT_EXT`.
`SMOKE=1 EPOCHS=1` runs a tiny version for testing only.

## Reproducing the paper

One GPU is needed. On the GPU we used, each backbone took about one hour to train (30 epochs).

```bash
pip install -r requirements.txt

python revision.py check            # environment, data and pretrained weights
python revision.py tune 0           # recipes 0, 1, 2: ViT-B/16 and Swin-T, validation data only
python revision.py tune 1
python revision.py tune 2
python revision.py run 0            # final model on the hold-out test set
python revision.py run 1            # ... run 5: cross-validation folds
python revision.py run 6            # ... run 8: ResNet-50, EfficientNet-B0, ConvNeXt-T baselines
python revision.py summary          # writes revision_results_v2/summary.txt

python image_split.py run           # image-level split (Section 4.7)
python external.py check            # finds and maps the Derm7pt labels
python external.py run              # external validation (Section 4.9)
python export_split.py              # writes splits/split_lesion_level.csv
```

On a SLURM cluster, the same steps are in `slurm/` (`run_main.sh` runs the tuning and all
runs as an array job; adapt the `module load` line to your site).

The random seed is fixed. Retraining the final model with the same split, recipes and seed
reproduced the hold-out results of the paper to two decimal places; ResNet-50 differed by
0.14 points of accuracy because of non-deterministic GPU operations.

## Split

`splits/split_lesion_level.csv` has one row per image:

* `lesion_id` – from the ISIC 2019 metadata (`image:<name>` for the 2,084 images without one)
* `group` – lesion group after merging near-duplicate images (thumbnail correlation ≥ 0.997;
  181 pairs, 16 lesions joined, 13,915 groups)
* `holdout_part` – `train` (18,239), `validation` (2,026) or `test` (5,066)
* `cv_fold` – fold 1–5 in which the image is evaluated during cross-validation; empty for test
  images

No group appears in more than one subset.

## Citation

Please cite the paper (see `CITATION.cff`); the reference will be updated after publication.

## License

The code is released under the MIT License (see `LICENSE`). ISIC 2019 and Derm7pt are subject
to their own licenses.
