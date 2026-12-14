"""S2VNet runner with cached train/validation and lazy test/mapping loaders.

Place this file beside dataset_onfly.py, the original dataset.py, model.py, and
utils.py. S2VNet must return:
nonlinear_reconstruction, decoder_reconstruction, logits, edm_var_1,
edm_var_2, feature_abundance, edm_per, abundance.
"""

import argparse
import json
import os
import random
from pathlib import Path
import pdb
import numpy as np
import torch
import torch.nn as nn
from scipy.io import savemat
from tqdm.auto import tqdm
from cal_complexity import *
from dataset_onfly import prepare_dataset
from model import S2VNet
from utils import NonZeroClipper, display_map_and_save, output_metric, show_images


def parser():
    p = argparse.ArgumentParser("S2VNet lazy training")
    p.add_argument("--gpu_id", default="0")
    p.add_argument("--dataset", default="PU")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--patches", type=int, default=7)
    p.add_argument("--epoches", type=int, default=500)
    p.add_argument("--test_freq", type=int, default=5)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--training_ratio", type=float, default=1.0)
    p.add_argument("--augsburg_val_ratio", type=float, default=0.1)
    p.add_argument("--num_runs", type=int, default=10)
    p.add_argument("--seed_start", type=int, default=0)
    p.add_argument("--output_dir", default="results_s2vnet")
    p.add_argument("--skip_maps", action="store_true")
    return p


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def finite_angle(reconstruction, target, eps=1e-7):
    reconstruction, target = reconstruction.float(), target.float()
    denominator = (reconstruction.norm(2, dim=1) * target.norm(2, dim=1)).clamp_min(eps)
    cosine = ((reconstruction * target).sum(1) / denominator).clamp(-1 + eps, 1 - eps)
    valid = target.norm(2, dim=1) > eps
    return torch.acos(cosine)[valid].mean() if valid.any() else reconstruction.new_zeros(())


def outputs(model, x):
    values = model(x)
    if len(values) != 8:
        raise ValueError("S2VNet must return eight outputs")
    return values


def loss_s2v(values, x, target, criterion):
    nonlinear, decoder, logits, var1, var2, feature_abu, edm_per, _ = values
    band = decoder.shape[1] // 2
    reconstruction = nonlinear + decoder[:, :band] + decoder[:, band:2 * band]
    sad = finite_angle(reconstruction, x)
    kl = -0.5 * (var2 + 1 - var1.square() - var2.exp())
    kl = torch.clamp(kl.sum() / x.shape[0], min=0)
    if edm_per.shape[0] > 1:
        tv_endmember = (edm_per[1:] - edm_per[:-1]).abs().mean()
    else:
        tv_endmember = x.new_zeros(())
    h_tv = (feature_abu[:, :, 1:] - feature_abu[:, :, :-1]).square().sum()
    w_tv = (feature_abu[:, :, :, 1:] - feature_abu[:, :, :, :-1]).square().sum()
    tv_abundance = (h_tv + w_tv) / max(x.shape[0] * 2 * feature_abu.shape[-2] * feature_abu.shape[-1], 1)
    total = criterion(logits, target) + sad + 0.01 * (kl + tv_endmember + tv_abundance)
    return total, logits


def train_epoch(model, loader, criterion, optimizer, device, clipper):
    model.train(); total = correct = count = 0
    for x, target in tqdm(loader, desc="Train", leave=False, unit="batch"):
        x, target = x.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss, logits = loss_s2v(outputs(model, x), x, target, criterion)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite S2VNet training loss")
        loss.backward(); optimizer.step(); model.unmix_decoder.apply(clipper)
        n = target.numel(); total += float(loss.detach()) * n; count += n
        correct += int((logits.detach().argmax(1) == target).sum())
    return correct / count, total / count


@torch.no_grad()
def evaluate(model, loader, device, description):
    model.eval(); targets, predictions = [], []
    for x, target in tqdm(loader, desc=description, unit="batch"):
        logits = outputs(model, x.to(device))[2]
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError(f"Non-finite logits during {description}")
        targets.append(target.numpy()); predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(targets), np.concatenate(predictions)


@torch.no_grad()
def map_image(model, loader, device):
    model.eval(); prediction = np.empty(len(loader.dataset), np.int64); abundance = None; cursor = 0
    for (x,) in tqdm(loader, desc="Map all pixels", unit="batch"):
        values = outputs(model, x.to(device)); logits, abu = values[2], values[7]
        n = x.shape[0]; prediction[cursor:cursor+n] = logits.argmax(1).cpu().numpy() + 1
        center = abu[:, :, abu.shape[-2] // 2, abu.shape[-1] // 2].cpu().numpy()
        if abundance is None: abundance = np.empty((len(loader.dataset), center.shape[1]), np.float32)
        abundance[cursor:cursor+n] = center; cursor += n
    return prediction, abundance


def metrics(target, prediction):
    oa, aa, kappa, per_class = output_metric(target, prediction)
    return {"OA": float(oa), "AA": float(aa), "Kappa": float(kappa), "per_class_accuracy": np.asarray(per_class).tolist()}


def run_once(args, seed):
    seed_everything(seed); args.seed = seed
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, test, mapping, band, height, width, classes, labels, _ = prepare_dataset(args)
    model = S2VNet(band, classes, args.patches).to(device)
    
    complexity = get_model_complexity(
            model=model,
            input_shape=(103, args.patches, args.patches),
            device="cuda"
        )
    print(f"Params (M): {complexity['params_M']:.3f}")
    print(f"GFLOPs: {complexity['gflops']:.3f}")

        
    run_dir = Path(args.output_dir) / f"{args.dataset}_s2vnet_p{args.patches}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "best_model.pth"
    for path in run_dir.glob("*"):
        if path.suffix in {".pth", ".pt", ".pkl"} and path.name != checkpoint.name: path.unlink()
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, max(1, args.epoches // 10), args.gamma)
    clipper, best_oa = NonZeroClipper(), -float("inf")
    for epoch in range(args.epoches):
        train_acc, train_loss = train_epoch(model, train, criterion, optimizer, device, clipper)
        scheduler.step(); print(f"Epoch {epoch+1:03d}: loss={train_loss:.4f}, train_OA={train_acc:.4f}")
        if epoch % args.test_freq == 0 or epoch == args.epoches - 1:
            target, prediction = evaluate(model, val, device, "Validation")
            current = metrics(target, prediction)
            print(f"Validation: OA={current['OA']:.4f}, AA={current['AA']:.4f}, Kappa={current['Kappa']:.4f}")
            if current["OA"] > best_oa:
                best_oa = current["OA"]
                torch.save({"model_state_dict": model.state_dict(), "epoch": epoch + 1, "validation_metrics": current}, checkpoint)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["model_state_dict"])
    target, prediction = evaluate(model, test, device, "Final test")
    result = metrics(target, prediction)
    with (run_dir / "test_metrics.json").open("w") as f: json.dump(result, f, indent=2)
    if not args.skip_maps:
        pred, abu = map_image(model, mapping, device)
        savemat(run_dir / "classification_map.mat", {"P": pred.reshape(height, width), "label": labels})
        display_map_and_save(pred.reshape(height, width), str(run_dir / "classification_map.png"))
        if abu is not None: np.save(run_dir / "abundance_map.npy", abu.reshape(height, width, -1))
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    if args.num_runs < 1: raise ValueError("num_runs must be positive")
    all_results = [run_once(args, args.seed_start + i) for i in range(args.num_runs)]
    oa = np.array([x["OA"] for x in all_results]); aa = np.array([x["AA"] for x in all_results]); kp = np.array([x["Kappa"] for x in all_results])
    pc = np.asarray([x["per_class_accuracy"] for x in all_results])
    summary = {"num_runs": args.num_runs,
               "OA": {"mean": float(oa.mean()), "std": float(oa.std(ddof=1) if len(oa)>1 else 0)},
               "AA": {"mean": float(aa.mean()), "std": float(aa.std(ddof=1) if len(aa)>1 else 0)},
               "Kappa": {"mean": float(kp.mean()), "std": float(kp.std(ddof=1) if len(kp)>1 else 0)},
               "per_class_accuracy": {str(i+1): {"mean": float(pc[:,i].mean()), "std": float(pc[:,i].std(ddof=1) if len(pc)>1 else 0)} for i in range(pc.shape[1])},
               "runs": all_results}
    out = Path(args.output_dir) / f"{args.dataset}_s2vnet_p{args.patches}_summary.json"; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(summary, indent=2))
    print("\n================ S2VNet summary ================")
    for key in ("OA", "AA", "Kappa"): print(f"{key}: {summary[key]['mean']:.4f} ± {summary[key]['std']:.4f}")
    for key, value in summary["per_class_accuracy"].items(): print(f"C{key}: {value['mean']:.4f} ± {value['std']:.4f}")
    print(f"Summary saved to {out.resolve()}")


if __name__ == "__main__": main()
