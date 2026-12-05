# MAGNET: Multimodal Attention-Guided Network

## Overview

MAGNET is a tri-branch framework for binary mammographic abnormality classification. It integrates deep semantic features, attention-guided adversarial features and handcrafted descriptors extracted from the same mammogram. Balanced branch-wise minimum redundancy maximum relevance (mRMR) feature selection and anti-collapse adaptive branch gating (AABG) regulate the contributions of complementary representations.

The task distinguishes Breast Imaging Reporting and Data System (BI-RADS) category 1 (normal) from categories 3--5 (abnormal). It is not a direct diagnosis of biopsy-confirmed breast cancer.

## Google Colab implementation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1z6iBWyqee8S6VcMRSeocRC_PLxuzgRX0?usp=sharing)

Access the MAGNET experimental notebook using the [Google Colab link](https://colab.research.google.com/drive/1z6iBWyqee8S6VcMRSeocRC_PLxuzgRX0?usp=sharing). Dataset access and runtime configuration may be required before execution.

The provided source export is `Revise_mahg(1).py`. It contains multiple revisions of experimental cells; use the final matching cell versions and do not execute the entire export blindly. The source export also contains a Drive cleanup/remount routine; skip that routine unless you have safely unmounted Drive and verified the local mountpoint.

Repository: https://github.com/imranalimltn-ship-it/MAGNET-

Archive DOI: https://doi.org/10.5281/zenodo.23017649

These are the supplied repository locations; public/reviewer access and archive contents must be confirmed before release.

## Dataset availability

The study uses the King Abdulaziz University Breast Cancer Mammogram Dataset (KAU-BCMD).

-   Kaggle: https://www.kaggle.com/datasets/asmaasaad/king-abdulaziz-university-mammogram-dataset
-   Original dataset publication: https://doi.org/10.3390/data6110111

Following cleaning and duplicate removal, the manuscript reports 2,298 mammograms from 497 patients. The partitions are patient-independent.

  ----------------------------------------------------------------------------
  Partition          Patients   Normal images   Abnormal images   Total images
  ------------ -------------- --------------- ----------------- --------------
  Training                372           1,327               382          1,709

  Validation               50             193                54            247

  Test                     75             267                75            342

  Total                   497           1,787               511          2,298
  ----------------------------------------------------------------------------

The public dataset link is not a substitute for the exact cleaned cohort and split manifests. The precise downloaded version should be confirmed before release.

## Methodology

1.  **Preprocessing:** Breast-region masking, first and 99th percentile intensity normalization, contrast-limited adaptive histogram equalization (CLAHE; clip limit 2.0, 8 × 8 tiles), effective-resolution bottleneck of 128 × 128, aspect-ratio-preserving resizing and zero-padding, with final 256 × 256 input.
2.  **Semantic branch:** EfficientNet-B0 features projected from 1,280 to 512 to 256 dimensions.
3.  **Attention-guided GAN branch:** Conditional deep convolutional generative adversarial network with a Convolutional Block Attention Module (CBAM) discriminator; retain its 256-dimensional internal representation.
4.  **Handcrafted branch:** Extract 230 descriptors covering intensity, histogram, texture, local patterns, gradients, morphology, multiscale, local-grid and radial statistics. Remove one zero-variance feature and project 229 features to 256 dimensions.
5.  **Feature selection:** Align three 256-dimensional branches (768 dimensions total); select 100 features independently per branch using training-only mRMR, yielding 300 dimensions. The manuscript reports a redundancy coefficient of 0.50.
6.  **Adaptive fusion:** Residual branch refinement and temperature-scaled gating (temperature 1.5). For each branch, weight = 0.15 + 0.55 × adaptive softmax probability. The weights sum to one.
7.  **Classification:** Concatenate weighted features and apply the fusion network (300 → 256 → 128) and classification head (128 → 64 → 2).

## Final training configuration

Settings below follow Table 4 of the research manuscript.

  Parameter                 Value
  ------------------------- ------------------------
  Optimizer                 AdamW
  Learning rate             0.0001
  Weight decay              0.0001
  Batch size                32
  Maximum epochs            40
  Early stopping patience   8 epochs
  Learning rate scheduler   ReduceLROnPlateau
  Dropout                   0.30 / 0.25 / 0.20
  Classification loss       Weighted cross-entropy
  Gradient norm clipping    1.0

The manuscript describes training-only feature ranking, validation-based model selection and held-out test evaluation.

## Reported results

Results are per mammogram on the independent test set of 342 images from 75 patients, with abnormal as the positive class.

  Metric                 MAGNET
  ------------------- ---------
  Accuracy               99.71%
  Balanced accuracy      99.81%
  Precision              98.68%
  Sensitivity           100.00%
  Specificity            99.63%
  F1-score               99.34%

  Actual class     Predicted normal   Predicted abnormal
  -------------- ------------------ --------------------
  Normal                        266                    1
  Abnormal                        0                   75

### Individual feature configurations

  Configuration       Accuracy
  ----------------- ----------
  EfficientNet-B0       97.95%
  Attention-GAN         93.86%
  Handcrafted           97.37%
  MAGNET                99.71%

These are manuscript-reported results, not an independent reproduction.

## Supplementary materials

The prepared manuscript materials include:

-   `MAGNET_Figures.zip` --- nine figure images and captions.
-   `MAGNET_Tables.zip` --- seven table images with captions and notes.
-   `MAGNET_Tables_First_Figures_Last.docx` --- editable tables followed by figures.
-   `MAGNET_Dataset_Availability_Detailed.docx` --- dataset description and access information.

## Computing environment and dependencies

The author reports using Google Colab with an NVIDIA A100 GPU and Python 3. The implementation uses PyTorch and Torchvision with CUDA support when available. Random seed 42 is set for Python, NumPy and PyTorch; the setup enables deterministic cuDNN behavior and disables cuDNN benchmarking. Exact runtime and package versions, GPU memory and OS version were not preserved in the supplied Python export and should be recorded from the original execution log if available.

The source imports the following third-party packages (including exploratory experiments): `torch`, `torchvision`, `numpy`, `pandas`, `opencv-python`, `Pillow`, `scikit-image`, `scikit-learn`, `scipy`, `matplotlib`, `joblib`, `tqdm`, and `xgboost`. Google Colab supplies `google.colab`.

For missing scientific dependencies in Colab, install as needed:

```python
%pip install numpy pandas opencv-python Pillow scikit-image scikit-learn scipy matplotlib joblib tqdm xgboost
```

Use the CUDA-compatible PyTorch/Torchvision installation already supplied by the runtime, or install a matching pair according to the official PyTorch instructions. The command above is not a version-locked reproduction environment.

## Code information and usage

1. Download the original dataset from the dataset link above, respecting its reuse terms.
2. Open the linked Colab notebook and select a GPU runtime. Mount Google Drive and configure the project paths to match your files.
3. The source expects existing split manifests `train_v2.csv`, `validation_v2.csv`, and `test_v2.csv` under `/content/drive/MyDrive/KAU_BC_V2/csv/`, and uses `/content/drive/MyDrive/KAU_FINAL_MULTIMODAL_AGGAN_BINARY/` for final outputs. Provide the exact frozen manifests and referenced images/checkpoints or recreate them using the original preparation workflow. The export does not independently establish the provenance of all pre-existing inputs.
4. Run setup and integrity checks (Cells 01–02), then the dataset preparation and controlled-image stages (including Cells 12–13). Verify patient separation, image paths and label mapping before training.
5. Run the final controlled EfficientNet-B0, Attention-GAN and handcrafted feature stages (Cells 16–19), then dimensional alignment and training-only mRMR selection (Cells 21–22 and their matching revisions).
6. Run the revised anti-collapse fusion architecture and training configuration (Cells 27–29), followed by independent test evaluation (Cell 30). Run the split/duplicate audits (Cells 31–32) and result-generation stage (Cell 33).
7. Run the Cell 34 ablation variant corresponding to the reported experiment. The export contains both fixed regularization with balanced class weights and validation-selected regularization without class weighting. The saved execution results are needed to identify the variant used for the submitted numbers. Do not select a variant based on test performance.

The final project separates dataset, preprocessing, branch feature, fusion, selection, classification, and result files into numbered directories. Save prediction CSVs, selected feature indices, model configurations and relevant checkpoint provenance alongside the results. Exact input manifests, upstream preparation code, required checkpoints and original environment logs remain necessary for a fully verified reproduction. No independent execution of the full pipeline was performed for this README.

## Algorithm overview

```text
Load frozen patient-independent splits; audit separation.
Preprocess images using breast-region masking and intensity/size controls.
Extract and align semantic, adversarial and handcrafted representations.
For each branch, fit mRMR on training features and retain 100 indices.
Apply the selected indices to validation and test features.
Train residual refinement, constrained gating and fusion classifier.
Select the checkpoint using validation performance only.
Evaluate the frozen model on the held-out test set.
Return predictions, branch weights and performance metrics.
```

For individual-branch comparisons, the code uses training-fitted standardization and logistic regression (LIBLINEAR, maximum 5,000 iterations, random state 42). The full MAGNET network uses adaptive fusion and neural classification; this comparison does not isolate the effect of gating independently of classifier choice.

## Limitations

Evaluation was performed on a single dataset with a limited abnormal test cohort. External multicenter validation is required to assess generalizability. The framework is intended for research, not clinical deployment.

## Dataset citation and licensing


Dataset citation: Alsolami et al. (2021). King Abdulaziz University Breast Cancer Mammogram Dataset (KAU-BCMD). Data, 6(11), 111. https://doi.org/10.3390/data6110111.

The source-code license has not been confirmed. No new license is granted by this README. Dataset reuse is governed by its original terms; a dataset license does not automatically license the research code. For proposed changes, document the affected cell, configuration, data dependencies and reproducibility impact; submit changes through the repository once contributions are enabled.
