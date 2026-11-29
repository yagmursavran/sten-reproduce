"""Table 4: evaluate a trained WRN-16-8 checkpoint on the CIFAR-10 test set (10,000 images).

wrn_cifar10.py already measures test accuracy after every epoch (log.csv) and at the end
("done. final test acc ..."). This script re-checks a saved model.pt independently of the training run:
  - top-1 test accuracy on all 10,000 test images (the metric in Table 4)
  - real sparsity of the prunable weights (fraction of exact zeros), overall and per layer
  - the same for several checkpoints at once, printed as one table

model.pt holds dense weights in which pruned entries are exact zeros (see wrn_cifar10.py),
so a plain PyTorch model is enough here; STen is not needed for evaluation.

Usage:
  python experiments/eval_wrn.py results/wrn/dense/model.pt results/wrn/oneshot/model.pt \
      results/wrn/iterative/model.pt results/wrn/layerwise/model.pt --out results/wrn/table4.csv
  add --per-layer to print the sparsity of every layer
"""
import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wrn_cifar10 import WideResNet, prunable_weights  # noqa: E402


def test_loader(data_dir, workers):
    import torchvision
    import torchvision.transforms as T
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)   # same as wrn_cifar10.py
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    test = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=tf)
    return torch.utils.data.DataLoader(test, batch_size=512, shuffle=False, num_workers=workers,
                                       pin_memory=torch.cuda.is_available())


@torch.no_grad()
def accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total, total


def sparsity(model, names):
    params = dict(model.named_parameters())
    per_layer = {n: (params[n] == 0).float().mean().item() for n in names}
    zeros = sum(int((params[n] == 0).sum()) for n in names)
    total = sum(params[n].numel() for n in names)
    return zeros / total, per_layer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+", help="model.pt files written by wrn_cifar10.py")
    p.add_argument("--width", type=int, default=8, help="widen factor used in training (8 = WRN-16-8)")
    p.add_argument("--data", default=os.path.expanduser("~/data/cifar10"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-layer", action="store_true", help="print the sparsity of every prunable layer")
    p.add_argument("--out", default=None, help="optional CSV with one row per checkpoint")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loader = test_loader(args.data, args.workers)
    rows = []
    for ckpt in args.checkpoints:
        model = WideResNet(16, args.width).to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        names = prunable_weights(model)
        acc, n = accuracy(model, loader, device)
        sp, per_layer = sparsity(model, names)
        rows.append(dict(checkpoint=ckpt, test_acc=round(acc, 2), test_images=n, sparsity=round(sp, 4)))
        print(f"{ckpt}: top-1 test acc {acc:.2f}% on {n} images | sparsity {sp:.1%}", flush=True)
        if args.per_layer:
            for name, s in per_layer.items():
                print(f"    {name:<40} {s:.1%}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
