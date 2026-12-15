# EECS 442 V3 — course project follow-up

This is research code, not a clinical diagnostic tool.

## What V3 does

- Preserves **all old files**: V3 writes only to `results_v3/`, `figures_v3/`, `slurm-v3-*.out`.
- Uses the corrected `project.py` patient-group parser and checks for inferred filename-group overlaps. This is not proof of true patient independence.
- Trains ResNet-18/DenseNet-121 × plain/aug for seeds 42 and 123, with a **fixed data split seed of 42** (same validation images for both repeats).
- Max 20 epochs; ReduceLROnPlateau on validation loss, early-stopping patience 6, saves the best checkpoint on **unweighted validation BCE**. The training and plotted validation losses are both **weighted BCE** for comparability; **unweighted** validation BCE is saved separately and determines checkpoint selection.
- Computes validation-only Youden J threshold; reports it separately alongside **fixed 0.5** metrics. Don't select thresholds using the official test set.
- Evaluates clean/dark/blur, three independent-strength **grayscale-consistent** noise corruptions (shared among three channels), and 10%-border masking using per-image median fill. Border experiments are suggestive, not definitive evidence of shortcut learning.
- Outputs specificity, AUROC, F1, accuracy, ROC test-vs-validation, score histograms, and loss curves with axes clearly labeled.
- Generates Grad-CAM for both *augmented* architectures; activation outside lungs is not proof of pathology or shortcut learning.
- Repeated-seed summary (2 seeds only, not reliable uncertainty/CI estimates).
- Examined official test data previously: V3 should be described as **exploratory replication/diagnostic ablation**, NOT a new untouched holdout evaluation.

## Great Lakes

```bash
cd ~/EECS442_Pneumonia_Project
module load mamba/py3.11
source .venv/bin/activate
python -m py_compile v3.py
python v3.py check
sbatch slurm_v3.sbatch
squeue -u "$USER"
```

Watch the actual job ID returned by `sbatch`:

```bash
tail -f slurm-v3-JOBID.out
```

After successful completion:

```bash
cat results_v3/across_seeds_summary.csv
cat results_v3/summary_seed42.csv
ls -lh figures_v3/
```

V3 run is configured for up to 4 hours allocation; it may finish earlier or require resubmission depending on workload and queue availability. It can skip runs with complete artifacts via `--skip-existing`.

## Experiment figures

1. `figures_v3/model_table_seed42.png`: four models' performance at fixed threshold 0.5.
2. `figures_v3/learning_curves_seed42.png`: solid training loss and dashed validation loss, and zoomed validation AUROC.
3. `figures_v3/robustness_v3_seed42.png`: AUROC **and specificity**, including grayscale noise and border masking.
4. `figures_v3/validation_vs_test_seed42.png`: graph highlights generalization gap.
5. `figures_v3/gradcam_resnet18_aug_seed42.png`: caveated qualitative attention example.

If a job is interrupted mid-model, that model reruns from ImageNet pretrained weights on the next submit; completed model evaluations are reused. Repeated test evaluations are exploratory; avoid claiming untouched holdout testing or clinical significance.
