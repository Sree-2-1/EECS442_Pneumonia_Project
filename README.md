# EECS 442 Fall 2026 — Pneumonia Chest X-Ray Classifier

**Project question:** How do model architecture (ResNet-18 versus DenseNet-121) and data augmentation affect performance on binary pediatric chest X-ray classification? This code is an experimental class project, **not** a clinical diagnostic system.

## Final experiments (V3)

See [V3_INSTRUCTIONS.md](V3_INSTRUCTIONS.md) for the final eight-run, two-seed experiment, which uses validation BCE for checkpoint selection and expanded robustness evaluation. The original four-run pipeline remains available below.

## Original pipeline

- Four controlled model runs: ResNet-18 and DenseNet-121, each with and without augmentation.
- PyTorch ImageNet pretrained weights with a single-logit binary head.
- Fixed-seed stratified *filename-grouped* train/validation split from the supplied `train/` partition; supplied `test/` kept separate; original 16-image `val/` ignored.
- Weighted binary cross entropy (normal count / pneumonia count) to mitigate imbalance; AdamW and optional CUDA mixed precision.
- Best model saved by **validation AUROC** (not test performance).
- Clean-test accuracy, precision, recall, F1, AUROC, AUPRC, confusion matrices, false-negative counts.
- Synthetic brightness, blur, and noise test perturbations; controlled architecture x augmentation ablation.
- Learning curves, comparison charts, robustness curves, confusion matrices, Grad-CAM and architecture diagram.
- Checkpoint files, experiment configs, per-example test predictions and metrics JSON.

## 1. Environment

Use Python **3.11 or 3.12**. On **Windows PowerShell**, open the extracted project folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install CUDA-enabled PyTorch / torchvision first. Obtain the matching command from the official [PyTorch selector](https://pytorch.org/get-started/locally/) for your Python version and NVIDIA driver. An example CUDA 12.6 pip index (when still supported by the selector) is:

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Then:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, 'CUDA?', torch.cuda.is_available())"
.\.venv\Scripts\python.exe -m pytest -q
```

**Important:** If `CUDA? False`, PyTorch is either CPU-only or cannot access the GPU; consult the selector and driver rather than assuming GPU training is occurring. Use the virtual environment's `python.exe` directly to avoid PowerShell execution-policy restrictions.

On **Linux / Great Lakes**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision
python -m pip install -r requirements.txt
python -m pytest -q
```

Do **not** run lengthy GPU training on a shared login node. The included `slurm_run_all.sbatch` is a starting template; replace the course account (and adjust partition/GPU directives to match course instructions) before `sbatch slurm_run_all.sbatch`.

## 2. Download the public data

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

```powershell
.\.venv\Scripts\python.exe download_data.py
.\.venv\Scripts\python.exe project.py check
```

The KaggleHub download may be large (~GB). It is cached outside the repo, and its absolute directory is written to `data_location.txt` automatically. KaggleHub may request login/token if the data requires explicit consent. If automatic download fails, download/extract through the website and pass the folder explicitly:

```powershell
.\.venv\Scripts\python.exe project.py check --data-root "C:\path\to\chest_xray"
```

The loader accepts nested `chest_xray/chest_xray` paths and searches for `train/NORMAL`, `train/PNEUMONIA`, `test/NORMAL`, `test/PNEUMONIA`.

The originally published Kaggle packaging contains roughly 5,800 images, about 5,216 in train, 624 test and a tiny 16-image val partition. **Counts vary a little across dataset repackagings.** The checker prints actual counts.

## 3. Run four experiments

Start with a small **debug run** (does not count as full evaluation):

```powershell
.\.venv\Scripts\python.exe run_all.py --epochs 1 --batch-size 8 --limit-train 64 --limit-val 32 --limit-test 32 --weights none --image-size 96
```

This run saves to `results/` and uses **random initial weights**. It validates the complete pipeline, but results are *not* suitable for the final comparison. Delete `results/` after the debug run before starting full experiments (or move them aside).

For the real project:

```powershell
.\.venv\Scripts\python.exe run_all.py --epochs 6 --batch-size 8
```

For an **8 GB GPU**, I recommend beginning with batch size 8. If an attempted batch size 16 runs out of memory, lower it:

```powershell
.\.venv\Scripts\python.exe run_all.py --epochs 6 --batch-size 8 --skip-existing
```

To train/evaluate models individually:

```powershell
.\.venv\Scripts\python.exe project.py train --arch resnet18 --epochs 6 --batch-size 16
.\.venv\Scripts\python.exe project.py train --arch resnet18 --augment --epochs 6 --batch-size 16
.\.venv\Scripts\python.exe project.py train --arch densenet121 --epochs 6 --batch-size 8
.\.venv\Scripts\python.exe project.py train --arch densenet121 --augment --epochs 6 --batch-size 8
.\.venv\Scripts\python.exe project.py evaluate --run resnet18_plain
.\.venv\Scripts\python.exe project.py evaluate --run resnet18_aug
.\.venv\Scripts\python.exe project.py evaluate --run densenet121_plain
.\.venv\Scripts\python.exe project.py evaluate --run densenet121_aug
.\.venv\Scripts\python.exe project.py compare
.\.venv\Scripts\python.exe project.py architecture
.\.venv\Scripts\python.exe project.py gradcam --run resnet18_aug --samples 6
```

An official test set should be evaluated **after** model selection, not repeatedly used to tune hyperparameters.

## 4. Experiment outputs

Run output:

```text
results/
  summary.csv                        <- all models' held-out test metrics
  resnet18_plain/
    best.pt                          <- best validation-AUROC checkpoint
    config.json
    split_manifest.json             <- precise filename partitions
    history.json
    training_summary.json
    metrics.json                     <- clean + 3 robustness conditions
    test_predictions.csv
  resnet18_aug/...
  densenet121_plain/...
  densenet121_aug/...
figures/
  architecture.png                   <- overall image classification pipeline
  architectures_compare.png          <- ResNet residual versus DenseNet dense connection diagram
  comparison.png                     <- principal 2x2 ablation comparison
  robustness.png                     <- impact of dark/blur/noise perturbations
  learning_curves.png                <- train loss and validation AUROC
  confusion_matrices.png             <- per-model test-set confusion matrices
  gradcam_resnet18_aug.png           <- visual interpretability examples
```

Grad-CAM is **qualitative**, not proof of causal reasoning or medically valid localization. This dataset contains labeled pediatric images only; do not imply generalization to adults, hospitals, or real clinical use. Synthetic corruption tests do not constitute a clinical external validation. The dataset may also have scanner/institution shortcuts and filename-derived patient grouping does **not** guarantee true patient separation. 

## 5. Experimental choices and limitations

- **Primary scientific comparison:** 2 architectures × augmentation on the *same* fixed split and seed (42).
- Training augmentation: rotation up to 8°, brightness/contrast jitter, occasionally Gaussian blur. No left-right flip.
- Test corruptions: relative brightness 0.6, Gaussian blur radius 1.6, i.i.d. noise sigma 0.08 on [0,1] tensor.
- Image preprocessing: convert grayscale to 3 channels, resize square to 224×224, ImageNet mean/standard deviation.
- Head: one logit; sigmoid maps it to probability of pneumonia.
- Loss: class-weighted BCEWithLogitsLoss using positive weight normal/pneumonia in training.
- Optimizer: AdamW learning rate 1e-4, weight decay 1e-4, mixed precision for CUDA.
- Validation selection: best validation AUROC (checkpoint selected per model).
- Main reported numbers: test AUROC, accuracy, sensitivity/recall, precision, F1, false negatives.
- Decision threshold 0.5 fixed for all runs; AUROC threshold-independent.
- For stronger scientific evidence, repeat each config with multiple seeds if you have resources. The default implements just one seed and should be described as such.

## 6. Citations

- Kermany et al. (2018), *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, Cell.
- He et al. (2016), *Deep Residual Learning for Image Recognition*, CVPR.
- Huang et al. (2017), *Densely Connected Convolutional Networks*, CVPR.
- Selvaraju et al. (2017), *Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*, ICCV.
- Chest X-ray dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia
- PyTorch/Torchvision pretrained weights: https://docs.pytorch.org/vision/stable/models.html

## 7. Troubleshooting

- **GPU unused**: check `python -c "import torch; print(torch.cuda.is_available())"`, see PyTorch installer selector.
- **CUDA OOM**: retry with batch size 8 or 4; for DenseNet this is more important.
- **Kaggle authentication**: use the manual website download and `--data-root`.
- **PowerShell won't activate venv**: invoke `.\.venv\Scripts\python.exe` directly; no activation needed.
- **Images not found**: run `project.py check --data-root ...` pointing to the unzipped folder.
- **Only 16 validation images?** We intentionally create a new grouped validation subset from the official training partition; source's `val/` is ignored.
- **No Grad-CAM or plot**: first complete training; `best.pt` must exist.
- **Interrupted run**: `--skip-existing` skips only matching experiments whose recorded `history.json` has every epoch; incomplete experiments restart from scratch rather than resuming optimizer state.
