import argparse
import json
import subprocess
import sys
from pathlib import Path


def call(*args):
    cmd = [sys.executable, "project.py", *[str(a) for a in args]]
    print("\nRUN:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=224)
    ap.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-val", type=int, default=0)
    ap.add_argument("--limit-test", type=int, default=0)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    if args.data_root:
        common = ["--data-root", args.data_root]
    else:
        common = []
    for arch in ("resnet18", "densenet121"):
        for aug in (False, True):
            run = f"{arch}_{'aug' if aug else 'plain'}"
            ckpt = Path("results") / run / "best.pt"
            complete = False
            if args.skip_existing and ckpt.exists():
                try:
                    config = json.loads((ckpt.parent / "config.json").read_text())
                    hist = json.loads((ckpt.parent / "history.json").read_text())
                    complete = (len(hist) == args.epochs and
                                config["epochs"] == args.epochs and
                                config["batch_size"] == args.batch_size and
                                config["image_size"] == args.image_size and
                                config["weights"] == args.weights and
                                config["limit_train"] == args.limit_train and
                                config["limit_val"] == args.limit_val)
                except (FileNotFoundError, KeyError, ValueError):
                    complete = False
            if complete:
                print(f"Skipping completed matching run: {run}")
            else:
                flags = ["--augment"] if aug else []
                call("train", "--arch", arch, "--epochs", args.epochs,
                     "--batch-size", args.batch_size, "--workers", args.workers,
                     "--image-size", args.image_size, "--weights", args.weights,
                     "--limit-train", args.limit_train, "--limit-val", args.limit_val,
                     *common, *flags)
    for arch in ("resnet18", "densenet121"):
        for aug in (False, True):
            run = f"{arch}_{'aug' if aug else 'plain'}"
            call("evaluate", "--run", run, "--workers", args.workers,
                 "--batch-size", args.batch_size,
                 "--limit-test", args.limit_test, *common)
    call("compare")
    call("architecture")
    call("gradcam", "--run", "resnet18_aug", "--samples", 6, *common)
    print("\nDONE. Outputs in results/ and figures/.")

if __name__ == "__main__":
    main()
