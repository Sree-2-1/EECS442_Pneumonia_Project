from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.metrics import roc_curve
from torch import nn
from torch.utils.data import Dataset, DataLoader

import project

NAMES = ("resnet18_plain", "resnet18_aug", "densenet121_plain", "densenet121_aug")
EVAL_CONDITIONS = ("clean", "dark", "blur", "noise_0.02", "noise_0.04", "noise_0.08", "border10")


def jload(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_split(root, split_seed, val_fraction):

    pg = project.patient_group
    assert pg("person16_bacteria_3.jpeg", 1) != pg("person16_virus_2.jpeg", 1), (
        "STOP: project.py still uses ambiguous patient grouping. Apply the corrected"
        " filename parser from the prior patch before using V3."
    )
    assert pg("IM-0033-0001.jpeg", 0) != pg("NORMAL2-IM-0033-0001.jpeg", 0), (
        "STOP: NORMAL2/IM naming schemes are still collapsed in project.py."
    )
    tr, val, test = project.make_splits(root, split_seed, val_fraction)
    identifiers = [{pg(p,y) for p,y in rows} for rows in (tr,val,test)]
    assert not (identifiers[0] & identifiers[1])
    assert not (identifiers[0] & identifiers[2])
    assert not (identifiers[1] & identifiers[2])
    return tr, val, test


class ControlledDataset(Dataset):
    def __init__(self, rows, size=224, augment=False, corruption="clean", noise_seed=13991):
        self.rows = rows
        self.size = size
        self.augment = augment
        self.corruption = corruption
        self.noise_seed = noise_seed
        self.preprocessing = project.XrayDataset(rows, image_size=size, augment=augment)
        valid = set(EVAL_CONDITIONS)
        if corruption not in valid:
            raise ValueError(f"Unknown corruption: {corruption}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        path, label = self.rows[idx]
        with Image.open(path) as src:
            img = src.convert("RGB")
        if self.corruption == "dark":
            img = ImageEnhance.Brightness(img).enhance(.60)
        elif self.corruption == "blur":
            img = img.filter(ImageFilter.GaussianBlur(radius=1.6))
        tensor = self.preprocessing.to_tensor(img)
        if self.corruption.startswith("noise_"):
            stdev = float(self.corruption.split("_")[1])
            g = torch.Generator().manual_seed(self.noise_seed + idx)
            shared = torch.randn((1, *tensor.shape[-2:]), generator=g, dtype=tensor.dtype)
            tensor = (tensor + stdev * shared).clamp(0, 1)
        elif self.corruption == "border10":

            border = max(1, round(.10 * self.size))
            fill = float(tensor[0].median())
            tensor[:, :border, :] = fill
            tensor[:, -border:, :] = fill
            tensor[:, :, :border] = fill
            tensor[:, :, -border:] = fill
        return self.preprocessing.normalize(tensor), torch.tensor(label, dtype=torch.float32)


def loader(rows, size, batch, workers, augment=False, corruption="clean", shuffle=False):
    return DataLoader(ControlledDataset(rows, size, augment, corruption),
                      batch_size=batch, num_workers=workers, shuffle=shuffle,
                      pin_memory=torch.cuda.is_available())


def train_one(root, out_root, arch, augment, seed, split_seed, args):
    project.seed_everything(seed)
    tr, val, test = check_split(root, split_seed, args.val_fraction)
    if args.limit_train or args.limit_val or args.limit_test:
        raise ValueError("V3 full run disallows --limit-* to avoid accidentally reporting smoke data")
    name = f"{arch}_{'aug' if augment else 'plain'}"
    folder = out_root / f"seed{seed}" / name
    folder.mkdir(parents=True, exist_ok=True)
    tr_loader = loader(tr, args.image_size, args.batch_size, args.workers, augment, shuffle=True)
    val_loader = loader(val, args.image_size, args.batch_size, args.workers)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = project.build_model(arch, 'imagenet').to(dev)
    counts = Counter(y for _, y in tr)

    train_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        [counts[0] / max(counts[1], 1)], device=dev))

    val_criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode='min', factor=.5, patience=args.lr_patience, min_lr=1e-6)
    amp = dev.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    config = dict(arch=arch, augment=augment, seed=seed, split_seed=split_seed,
                  weights='imagenet', image_size=args.image_size, batch_size=args.batch_size,
                  learning_rate=args.lr, epochs=args.epochs, patience=args.patience,
                  lr_patience=args.lr_patience, val_fraction=args.val_fraction,
                  data_root=str(root), train_n=len(tr), val_n=len(val),
                  train_counts=dict(counts), selection_metric='unweighted_val_BCE',
                  note='V3 selected using validation only; official test not used for checkpoint selection')
    project.save_json(config, folder / 'config.json')
    project.save_json(dict(train=[str(Path(p).relative_to(root)) for p, _ in tr],
                           val=[str(Path(p).relative_to(root)) for p, _ in val],
                           official_test=[str(Path(p).relative_to(root)) for p, _ in test]),
                      folder / 'split_manifest.json')
    history = []
    best_loss = float('inf')
    best_epoch = 0
    no_improvement = 0
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for images, y in tr_loader:
            images, y = images.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', enabled=amp):
                logits = model(images).flatten()
                loss = train_criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(y)
            seen += len(y)
        v, _, _ = project.evaluate_loader(model, val_loader, dev, val_criterion)
        weighted_val, _, _ = project.evaluate_loader(model, val_loader, dev, train_criterion)
        lr_used = opt.param_groups[0]['lr']
        scheduler.step(v['loss'])
        entry = dict(epoch=epoch, lr=lr_used, train_loss=total/max(1, seen),
                     val_loss=v['loss'], val_loss_weighted=weighted_val['loss'],
                     val_accuracy=v['accuracy'],
                     val_specificity=specificity(v), val_f1=v['f1'], val_auroc=v['auroc'])
        history.append(entry)
        if v['loss'] < best_loss - args.min_delta:
            best_loss, best_epoch = v['loss'], epoch
            no_improvement = 0
            torch.save(dict(state_dict=model.state_dict(), config=config), folder / 'best.pt')
        else:
            no_improvement += 1
        project.save_json(history, folder / 'history.json')
        print(f'[{name} seed={seed}] epoch {epoch:02d}/{args.epochs} '
              f'train={entry["train_loss"]:.5f} val={entry["val_loss"]:.5f} '
              f'AUROC={v["auroc"]:.5f} lr={lr_used:.2g} best={best_epoch}', flush=True)
        if no_improvement >= args.patience:
            print(f'  Early stop at epoch {epoch} (patience {args.patience}).', flush=True)
            break
    project.save_json(dict(best_epoch=best_epoch, best_val_loss=best_loss,
                           epochs_ran=len(history), elapsed_seconds=time.time()-started,
                           checkpoint_selection='minimum unweighted validation BCE'),
                      folder / 'training_summary.json')
    print(f'  Saved {folder / "best.pt"} (epoch {best_epoch})', flush=True)

    model, _ = project.load_checkpoint(folder/'best.pt', dev)
    val_metrics, val_labels, val_probs = project.evaluate_loader(model, val_loader, dev, val_criterion)
    threshold = balanced_threshold(val_labels, val_probs)
    project.save_json(dict(threshold=threshold, method='maximum Youden J on VALIDATION only',
                           val_metrics_at_0_5=val_metrics,
                           val_metrics_calibrated=project.metric_dict(val_labels, val_probs, threshold)),
                      folder/'validation_threshold.json')
    with (folder/'validation_predictions.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'label', 'prob_pneumonia'])
        for (path,y),p in zip(val, val_probs):
            writer.writerow([path, y, f'{p:.9f}'])
    return folder


def balanced_threshold(y, p):
    fpr, tpr, thresholds = roc_curve(y, p)
    j = tpr - fpr
    valid = np.isfinite(thresholds) & (thresholds > 0) & (thresholds < 1)
    if not valid.any():
        return .5
    scores = np.where(valid, j, -np.inf)
    inds = np.flatnonzero(np.isclose(scores, np.max(scores), atol=1e-12))
    idx = int(inds[np.argmin(np.abs(thresholds[inds] - .5))])
    return float(thresholds[idx])


def specificity(metrics):
    tn, fp = metrics['confusion_matrix'][0]
    return tn / (tn+fp) if tn+fp else float('nan')


def evaluate_one(root, folder, args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, cfg = project.load_checkpoint(folder/'best.pt', dev)
    train, val, test = check_split(root, cfg['split_seed'], cfg['val_fraction'])
    cutoff = jload(folder/'validation_threshold.json')['threshold']
    output = dict(run=folder.name, seed=cfg['seed'], split_seed=cfg['split_seed'],
                  best_epoch=jload(folder/'training_summary.json')['best_epoch'],
                  threshold_from_validation=cutoff, n_test=len(test), results={})
    clean_prob = None
    for condition in EVAL_CONDITIONS:
        ld = loader(test, cfg['image_size'], args.batch_size, args.workers, corruption=condition)
        raw_met, y, p = project.evaluate_loader(model, ld, dev)
        raw_met['specificity'] = specificity(raw_met)
        calibrated = project.metric_dict(y, p, cutoff)
        calibrated['specificity'] = specificity(calibrated)
        data = dict(fixed_0_5=raw_met, validation_threshold=calibrated)
        if condition == 'clean':
            clean_prob = np.asarray(p)
            output['clean_validation_auroc'] = jload(folder/'validation_threshold.json')['val_metrics_at_0_5']['auroc']
        else:
            assert clean_prob is not None
            data['mean_absolute_probability_shift_from_clean'] = float(np.mean(np.abs(np.asarray(p)-clean_prob)))
            data['classification_flip_fraction_at_0_5'] = float(np.mean((np.asarray(p)>=.5)!=(clean_prob>=.5)))
        output['results'][condition] = data
        with (folder/f'predictions_{condition}.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['path', 'label', 'prob_pneumonia', 'pred_at_0.5', 'pred_at_val_threshold'])
            for (path, label), prob in zip(test, p):
                writer.writerow([path, label, f'{prob:.9f}', int(prob>=.5), int(prob>=cutoff)])
        print(f'[TEST {folder.parent.name}/{folder.name}] {condition:10} '
              f'AUROC={raw_met["auroc"]:.4f} F1={raw_met["f1"]:.4f} '
              f'specificity={raw_met["specificity"]:.4f} recall={raw_met["recall"]:.4f}', flush=True)
    project.save_json(output, folder/'metrics_v3.json')
    return output


def plot_group(root, outdir, figdir, seed):
    figdir.mkdir(parents=True, exist_ok=True)
    results = {name: jload(outdir/f'seed{seed}'/name/'metrics_v3.json') for name in NAMES}
    records = []
    for name, r in results.items():
        c = r['results']['clean']['fixed_0_5']
        records.append(dict(run=name, seed=seed, accuracy=c['accuracy'], precision=c['precision'],
                            recall=c['recall'], specificity=c['specificity'], f1=c['f1'],
                            auroc=c['auroc'], false_positives=c['false_positives'],
                            false_negatives=c['false_negatives'], best_epoch=r['best_epoch'],
                            val_auroc=r['clean_validation_auroc']))
    with (outdir/f'summary_seed{seed}.csv').open('w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(records[0]))
        wr.writeheader(); wr.writerows(records)


    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    for name in NAMES:
        hist = jload(outdir/f'seed{seed}'/name/'history.json')
        x = [r['epoch'] for r in hist]
        ax[0].plot(x, [r['train_loss'] for r in hist], label=f'{name} train', linestyle='-')
        ax[0].plot(x, [r['val_loss_weighted'] for r in hist], label=f'{name} val', linestyle='--')
        ax[1].plot(x, [r['val_auroc'] for r in hist], label=name)
    ax[0].set_title('Train (solid) / validation (dashed): weighted BCE')
    ax[0].set_ylim(bottom=0)
    ax[0].set_ylabel('Loss')
    ax[1].set_title('Validation AUROC (zoomed: 0.95 to 1.00)')
    ax[1].set_ylim(.95, 1.001)
    ax[1].set_ylabel('AUROC')
    for a in ax:
        a.set_xlabel('Epoch'); a.grid(alpha=.25)
    ax[0].legend(fontsize=7, ncol=2)
    ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(figdir/f'learning_curves_seed{seed}.png', dpi=170); plt.close(fig)


    fig, ax = plt.subplots(figsize=(9, 4.5))
    xs = np.arange(len(NAMES)); w=.35
    ax.bar(xs-w/2, [results[n]['clean_validation_auroc'] for n in NAMES], w, label='Validation')
    ax.bar(xs+w/2, [results[n]['results']['clean']['fixed_0_5']['auroc'] for n in NAMES], w, label='Original official test')
    ax.set_ylim(.80, 1.01)
    ax.set_xticks(xs, [n.replace('_', '\n') for n in NAMES])
    ax.set_ylabel('AUROC')
    ax.set_title(f'Validation vs test AUROC (zoomed scale; split seed 42, training seed {seed})')
    ax.grid(axis='y', alpha=.2)
    ax.legend(); fig.tight_layout(); fig.savefig(figdir/f'validation_vs_test_seed{seed}.png', dpi=170); plt.close(fig)


    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    conditions = list(EVAL_CONDITIONS)
    labels = ['Clean', 'Dark', 'Blur', 'Noise 2%', 'Noise 4%', 'Noise 8%', 'Border 10%']
    for name in NAMES:
        r = results[name]
        for axes, m in [(ax[0], 'auroc'), (ax[1], 'specificity')]:
            axes.plot(range(len(conditions)), [r['results'][c]['fixed_0_5'][m] for c in conditions],
                      marker='o', label=name)
    for a, title in zip(ax, ['AUROC (ranking quality)', 'Specificity at fixed 0.5 threshold']):
        a.set_ylim(0, 1.02); a.set_title(title); a.set_xticks(range(len(labels)), labels, rotation=30, ha='right'); a.grid(alpha=.2)
    ax[0].legend(fontsize=7)
    fig.suptitle('Robustness: same grayscale noise in all channels; border 10% replaced with median')
    fig.tight_layout(); fig.savefig(figdir/f'robustness_v3_seed{seed}.png', dpi=170); plt.close(fig)


    fig, axs = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=False)
    for a, name in zip(axs.flat, NAMES):
        recs = list(csv.DictReader((outdir/f'seed{seed}'/name/'predictions_clean.csv').open(newline='')))
        y = np.array([int(r['label']) for r in recs]); p = np.array([float(r['prob_pneumonia']) for r in recs])
        bins = np.linspace(0,1,21)
        a.hist(p[y == 0], bins=bins, alpha=.55, label='Normal', color='tab:blue')
        a.hist(p[y == 1], bins=bins, alpha=.55, label='Pneumonia', color='tab:orange')
        a.axvline(.5, linestyle='--', color='black', lw=1, label='Threshold 0.5')
        a.axvline(results[name]['threshold_from_validation'], linestyle=':', color='red', lw=1.4,
                  label='Val-derived threshold')
        a.set_title(name); a.set_xlim(0,1); a.set_ylabel('Number of images'); a.set_xlabel('Predicted P(pneumonia)')
    axs[0,0].legend(fontsize=7)
    fig.suptitle('Official test scores (diagnostic view; threshold derived ONLY from validation)')
    fig.tight_layout(); fig.savefig(figdir/f'score_histograms_seed{seed}.png', dpi=170); plt.close(fig)


    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.axis('off')
    values = [[r['run'].replace('_',' '), f'{r["accuracy"]:.3f}', f'{r["specificity"]:.3f}',
               f'{r["recall"]:.3f}', f'{r["f1"]:.3f}', f'{r["auroc"]:.3f}'] for r in records]
    tab = ax.table(cellText=values, colLabels=['Model', 'Acc', 'Specificity','Recall', 'F1', 'AUROC'],
                   loc='center', cellLoc='center')
    tab.auto_set_font_size(False); tab.set_fontsize(10); tab.scale(1.0,1.6)
    ax.set_title('Official test performance at fixed threshold 0.5')
    fig.tight_layout(); fig.savefig(figdir/f'model_table_seed{seed}.png', dpi=170); plt.close(fig)


    fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
    for a, name in zip(axs, NAMES):
        cm = np.asarray(results[name]['results']['clean']['fixed_0_5']['confusion_matrix'])
        a.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                a.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=12)
        a.set_xticks([0,1],['Normal','Pneumonia'],rotation=30,fontsize=8)
        a.set_yticks([0,1],['Normal','Pneumonia'],fontsize=8)
        a.set_title(name,fontsize=9); a.set_xlabel('Predicted'); a.set_ylabel('True')
    fig.tight_layout(); fig.savefig(figdir/f'confusions_seed{seed}.png', dpi=170); plt.close(fig)
    print(f'[DONE] V3 figures for seed={seed} -> {figdir}', flush=True)


def summarize_seeds(outroot, seeds):
    rows=[]
    for seed in seeds:
        for n in NAMES:
            data = jload(outroot/f'seed{seed}'/n/'metrics_v3.json')
            m=data['results']['clean']['fixed_0_5']
            rows.append(dict(seed=seed, model=n, accuracy=m['accuracy'], f1=m['f1'],
                             auroc=m['auroc'], specificity=m['specificity'], recall=m['recall']))
    with (outroot/'all_seed_metrics.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    sums=[]
    for n in NAMES:
        rr=[r for r in rows if r['model']==n]
        rec={'model':n,'n_seeds':len(rr)}
        for key in ('accuracy','f1','auroc','specificity','recall'):
            a=np.asarray([r[key] for r in rr])
            rec[f'{key}_mean']=float(a.mean()); rec[f'{key}_sd']=float(a.std(ddof=1) if len(a)>1 else float('nan'))
        sums.append(rec)
    with (outroot/'across_seeds_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(sums[0])); w.writeheader(); w.writerows(sums)
    print('[DONE] across_seeds_summary.csv (only two seeds; SD is descriptive, not confidence interval)')


def run_all(args):
    root=project.resolve_data_root(args.data_root)
    tr,val,test=check_split(root,args.split_seed,args.val_fraction)
    print(f'Dataset OK: train={len(tr)} val={len(val)} test={len(test)}. Fixed split seed={args.split_seed}',flush=True)
    outroot=Path(args.out); figs=Path(args.figures)
    outroot.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    project.save_json(vars(args),outroot/'v3_run_config.json')
    seeds=[int(s.strip()) for s in args.seeds.split(',')]
    if len(seeds)!=len(set(seeds)): raise ValueError('Duplicate seeds supplied')
    for seed in seeds:
        for arch in ('resnet18','densenet121'):
            for aug in (False,True):
                name=f'{arch}_{"aug" if aug else "plain"}'
                folder=outroot/f'seed{seed}'/name
                if args.skip_existing and (folder/'metrics_v3.json').exists() and (folder/'best.pt').exists():
                    prev=jload(folder/'config.json')
                    if prev['epochs']==args.epochs and prev['split_seed']==args.split_seed and prev['seed']==seed:
                        print(f'[SKIP] completed {folder}',flush=True); continue

                train_one(root,outroot,arch,aug,seed,args.split_seed,args)
                evaluate_one(root,folder,args)
        plot_group(root,outroot,figs,seed)

        from argparse import Namespace
        for name in ('resnet18_aug','densenet121_aug'):
            project.gradcam(Namespace(data_root=str(root), out=str(outroot/f'seed{seed}'),
                                           figures=str(figs), run=name, samples=6))

            path=figs/f'gradcam_{name}.png'
            if path.exists(): path.replace(figs/f'gradcam_{name}_seed{seed}.png')
    summarize_seeds(outroot,seeds)
    print(f'[DONE] All V3 analyses. Results: {outroot}, Figures: {figs}',flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['check','run','replot'])
    ap.add_argument('--data-root',default=None)
    ap.add_argument('--out',default='results_v3')
    ap.add_argument('--figures',default='figures_v3')
    ap.add_argument('--seeds',default='42,123')
    ap.add_argument('--split-seed',type=int,default=42)
    ap.add_argument('--val-fraction',type=float,default=.15)
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--patience',type=int,default=6)
    ap.add_argument('--lr-patience',type=int,default=2)
    ap.add_argument('--min-delta',type=float,default=0.0001)
    ap.add_argument('--lr',type=float,default=1e-4)
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--image-size',type=int,default=224)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--skip-existing',action='store_true')
    ap.add_argument('--limit-train',type=int,default=0)
    ap.add_argument('--limit-val',type=int,default=0)
    ap.add_argument('--limit-test',type=int,default=0)
    a=ap.parse_args()
    if a.command=='check':
        root=project.resolve_data_root(a.data_root)
        tr,val,test=check_split(root,a.split_seed,a.val_fraction)
        print(f'Corrected grouping verified: train={len(tr)}, val={len(val)}, test={len(test)}')
        print('NOTE: filename groups are not verified patient IDs; zero overlap is not proof of patient independence.')
    elif a.command=='run': run_all(a)
    else:
        outroot=Path(a.out); figs=Path(a.figures)
        seeds=[int(s.strip()) for s in a.seeds.split(',')]
        for seed in seeds: plot_group(None,outroot,figs,seed)
        summarize_seeds(outroot,seeds)

if __name__=='__main__': main()
