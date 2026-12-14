"""DSNet runner with cached train/validation and lazy final test/full mapping.

Place beside dataset_onfly.py and the existing dataset.py, model.py, utils.py.
Example: python demo_onfly.py --dataset PU --patches 9 --batch_size 16
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.io import savemat
from tqdm.auto import tqdm

from dataset_onfly import prepare_dataset
from model import DSNet
from utils import NonZeroClipper, display_map_and_save, output_metric, show_images


def build_parser():
    parser = argparse.ArgumentParser("DSNet with lazy test and full-image mapping")
    parser.add_argument("--fix_random", action="store_true", default=True)
    parser.add_argument("--gpu_id", default="0")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dataset", choices=[
        "Indian", "Berlin", "Augsburg", "blueberry", "OUH", "QUH", "YYC", "PU", "HU", "Tea"
    ], default="PU")
    parser.add_argument("--flag_test", choices=["test", "train"], default="train")
    parser.add_argument("--model_name", choices=["conv2d_unmix"], default="conv2d_unmix")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--test_freq", type=int, default=5, help="Validation frequency in epochs")
    parser.add_argument("--patches", type=int, default=9)
    parser.add_argument("--epoches", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--training_ratio", type=float, default=1.0,
                        help="Fraction retained from the original dataset training split")
    parser.add_argument("--augsburg_val_ratio", type=float, default=0.1)
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint path for --flag_test test")
    parser.add_argument("--num_runs", type=int, default=10,
                        help="Number of independent runs when training")
    parser.add_argument("--seed_start", type=int, default=0,
                        help="Seed used by run 0; later runs use consecutive seeds")
    parser.add_argument("--skip_maps", action="store_true",
                        help="Skip full-image mapping during repeated metric experiments")
    return parser


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def spectral_angle_loss(reconstruction, target, eps=1e-7):
    """Avoid undefined angles for zero input spectra and acos domain errors."""
    reconstruction, target = reconstruction.float(), target.float()
    target_norm = target.norm(p=2, dim=1)
    valid = target_norm > eps
    if not valid.any():
        return reconstruction.new_zeros(())
    denominator = reconstruction.norm(p=2, dim=1) * target_norm
    cosine = (reconstruction * target).sum(dim=1) / denominator.clamp_min(eps)
    return torch.acos(cosine.clamp(-1.0 + eps, 1.0 - eps))[valid].mean()


def _outputs(model, batch_data, model_name):
    output = model(batch_data)
    if "unmix" in model_name:
        nonlinear, linear, logits, abundance = output
        return logits, abundance, nonlinear, linear
    return output, None, None, None


def train_epoch(model, train_loader, criterion, optimizer, device, model_name):
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    progress = tqdm(train_loader, desc="Train", leave=False, unit="batch")
    for batch_data, batch_target in progress:
        batch_data = batch_data.to(device, non_blocking=True)
        batch_target = batch_target.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits, _, nonlinear, linear = _outputs(model, batch_data, model_name)
        loss = criterion(logits, batch_target)
        if linear is not None:
            band = batch_data.shape[1]
            if linear.shape[1] != 2 * band:
                raise ValueError("Expected two spectral components from the unmixing decoder")
            reconstruction = nonlinear + linear[:, :band] + linear[:, band:2 * band]
            loss = loss + spectral_angle_loss(reconstruction, batch_data)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss; inspect model inputs and outputs")
        loss.backward()
        optimizer.step()
        n = batch_target.numel()
        total_loss += float(loss.detach()) * n
        correct += int((logits.detach().argmax(dim=1) == batch_target).sum())
        count += n
        progress.set_postfix(loss=f"{total_loss / count:.4f}")
    if count == 0:
        raise ValueError("Training loader is empty")
    return correct / count, total_loss / count


@torch.no_grad()
def valid_epoch(model, loader, device, model_name, description="Validation"):
    """Also used once for the held-out test split, after checkpoint selection."""
    model.eval()
    targets, predictions = [], []
    for batch_data, batch_target in tqdm(loader, desc=description, unit="batch"):
        batch_data = batch_data.to(device, non_blocking=True)
        logits, _, _, _ = _outputs(model, batch_data, model_name)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError(f"Non-finite logits during {description}")
        targets.append(batch_target.cpu().numpy())
        predictions.append(logits.argmax(dim=1).cpu().numpy())
    if not targets:
        raise ValueError(f"{description} loader is empty")
    return np.concatenate(targets), np.concatenate(predictions)


@torch.no_grad()
def test_epoch(model, map_loader, device, model_name):
    """Map all pixels; retain class IDs and center abundances, never all logits."""
    model.eval()
    size = len(map_loader.dataset)
    predictions = np.empty(size, dtype=np.int64)
    abundance_values = None
    cursor = 0
    for (batch_data,) in tqdm(map_loader, desc="Map all pixels", unit="batch"):
        batch_data = batch_data.to(device, non_blocking=True)
        logits, abundance, _, _ = _outputs(model, batch_data, model_name)
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Non-finite logits during full-image mapping")
        n = batch_data.shape[0]
        # Convert 0-based predictions to 1-based labels exactly once.
        predictions[cursor:cursor + n] = logits.argmax(dim=1).cpu().numpy() + 1
        if abundance is not None:
            center = abundance[:, :, abundance.shape[-2] // 2, abundance.shape[-1] // 2]
            if not torch.isfinite(center).all().item():
                raise FloatingPointError("Non-finite abundance during full-image mapping")
            center = center.float().cpu().numpy()
            if abundance_values is None:
                abundance_values = np.empty((size, center.shape[1]), dtype=np.float32)
            abundance_values[cursor:cursor + n] = center
        cursor += n
    if cursor != size:
        raise RuntimeError(f"Mapping returned {cursor} pixels; expected {size}")
    return predictions, abundance_values


def _metrics(targets, predictions):
    oa, aa, kappa, per_class = output_metric(targets, predictions)
    return {
        "OA": float(oa), "AA": float(aa), "Kappa": float(kappa),
        "per_class_accuracy": np.asarray(per_class).tolist(),
    }


def remove_intermediate_checkpoints(run_dir, keep_name="best_model.pth"):
    """Delete stale checkpoint files while retaining the selected best model."""
    run_dir = Path(run_dir)
    removed = 0
    for pattern in ("*.pth", "*.pt", "*.pkl"):
        for path in run_dir.glob(pattern):
            if path.name != keep_name:
                path.unlink()
                removed += 1
    if removed:
        print(f"Removed {removed} intermediate checkpoint(s) from {run_dir}")


def run_once(args):
    if min(args.batch_size, args.epoches, args.test_freq, args.patches) <= 0:
        raise ValueError("batch_size, epoches, test_freq, and patches must be positive")
    if args.num_workers < 0:
        raise ValueError("num_workers must be nonnegative")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    setup_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    (
        train_loader, val_loader, test_loader, map_loader,
        band, height, width, num_classes, labels, total_pos_true,
    ) = prepare_dataset(args)

    model = DSNet(band, num_classes, args.patches, args.model_name).to(device)
    run_dir = Path(args.output_dir) / f"{args.dataset}_{args.model_name}_p{args.patches}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else run_dir / "best_model.pth"
    if args.flag_test == "train":
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        remove_intermediate_checkpoints(run_dir, keep_name=checkpoint_path.name)
        criterion = nn.CrossEntropyLoss().to(device)
        decoder_ids = {id(p) for p in model.unmix_decoder.parameters()}
        base_parameters = [p for p in model.parameters() if id(p) not in decoder_ids]
        optimizer = torch.optim.Adam(
            [{"params": base_parameters},
             {"params": model.unmix_decoder.parameters(), "lr": 3e-4}],
            lr=args.learning_rate, weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, args.epoches // 10), gamma=args.gamma
        )
        clipper = NonZeroClipper()
        best_oa = -float("inf")
        started = time.time()
        for epoch in range(args.epoches):
            train_acc, train_loss = train_epoch(
                model, train_loader, criterion, optimizer, device, args.model_name
            )
            model.unmix_decoder.apply(clipper)
            scheduler.step()
            print(f"Epoch {epoch + 1:03d}: train_loss={train_loss:.4f}, train_OA={train_acc:.4f}")

            # Only validation data are evaluated during training.
            if epoch % args.test_freq == 0 or epoch == args.epoches - 1:
                target, prediction = valid_epoch(model, val_loader, device, args.model_name)
                metrics = _metrics(target, prediction)
                print(f"Validation: OA={metrics['OA']:.4f}, AA={metrics['AA']:.4f}, Kappa={metrics['Kappa']:.4f}")
                if not np.isfinite(metrics["OA"]):
                    raise FloatingPointError("Validation OA is non-finite")
                if metrics["OA"] > best_oa:
                    best_oa = metrics["OA"]
                    torch.save({
                        "model_state_dict": model.state_dict(), "epoch": epoch + 1,
                        "validation_metrics": metrics, "args": vars(args),
                    }, checkpoint_path)
                    remove_intermediate_checkpoints(run_dir, keep_name=checkpoint_path.name)
        print(f"Training time: {time.time() - started:.2f} s")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_state_dict" in checkpoint:
        saved = checkpoint.get("args", {})
        for name in ("dataset", "seed", "patches", "training_ratio", "augsburg_val_ratio"):
            if name in saved and saved[name] != getattr(args, name):
                raise ValueError(f"Checkpoint {name}={saved[name]!r}; rerun with the same setting")
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Loaded best checkpoint from epoch {checkpoint.get('epoch', '?')}")
    else:
        # Also accept the original script's plain state_dict checkpoints.
        model.load_state_dict(checkpoint)

    target, prediction = valid_epoch(
        model, test_loader, device, args.model_name, description="Final test"
    )
    test_metrics = _metrics(target, prediction)
    print(f"Final test: OA={test_metrics['OA']:.4f}, AA={test_metrics['AA']:.4f}, Kappa={test_metrics['Kappa']:.4f}")
    print("Per-class accuracy:", test_metrics["per_class_accuracy"])
    with (run_dir / "test_metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(test_metrics, handle, indent=2)

    if not args.skip_maps:
        prediction_flat, abundance_flat = test_epoch(model, map_loader, device, args.model_name)
        prediction_map = prediction_flat.reshape(height, width)
        # savemat(run_dir / "classification_map.mat", {"P": prediction_map, "label": labels})
        display_map_and_save(prediction_map, str(run_dir / "classification_map.png"))
        if abundance_flat is not None:
            abundance_map = abundance_flat.reshape(height, width, abundance_flat.shape[1])
            show_images(abundance_map, str(run_dir / "abundance_maps.png"))
            # np.save(run_dir / "abundance_map.npy", abundance_map)
            # The supplied plotting helper has no output-path argument.
            # previous_directory = Path.cwd()
            # try:
            #     os.chdir(run_dir.resolve())
            #     show_images(abundance_map, str(run_dir / "abundance_maps.png"))
            # finally:
            #     os.chdir(previous_directory)
    print(f"Saved final results in {run_dir.resolve()}")
    return test_metrics


def summarize_runs(metrics, output_dir, dataset, model_name, patch_size):
    """Write mean/std for OA, AA, Kappa, and every class accuracy."""
    if not metrics:
        raise ValueError("No run metrics were produced")
    oa = np.asarray([m["OA"] for m in metrics], dtype=np.float64)
    aa = np.asarray([m["AA"] for m in metrics], dtype=np.float64)
    kappa = np.asarray([m["Kappa"] for m in metrics], dtype=np.float64)
    per_class = np.asarray([m["per_class_accuracy"] for m in metrics], dtype=np.float64)
    if per_class.ndim != 2:
        raise ValueError("Per-class metrics have inconsistent dimensions")
    summary = {
        "num_runs": int(len(metrics)),
        "runs": metrics,
        "OA": {"mean": float(oa.mean()), "std": float(oa.std(ddof=1) if len(oa) > 1 else 0.0)},
        "AA": {"mean": float(aa.mean()), "std": float(aa.std(ddof=1) if len(aa) > 1 else 0.0)},
        "Kappa": {"mean": float(kappa.mean()), "std": float(kappa.std(ddof=1) if len(kappa) > 1 else 0.0)},
        "per_class_accuracy": {
            str(i + 1): {
                "mean": float(per_class[:, i].mean()),
                "std": float(per_class[:, i].std(ddof=1) if len(metrics) > 1 else 0.0),
            }
            for i in range(per_class.shape[1])
        },
    }
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / f"{dataset}_{model_name}_p{patch_size}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ Ten-run summary ================")
    print(f"Runs: {len(metrics)}")
    for name in ("OA", "AA", "Kappa"):
        print(f"{name}: {summary[name]['mean']:.4f} ± {summary[name]['std']:.4f}")
    print("Per-class accuracy:")
    for class_id, values in summary["per_class_accuracy"].items():
        print(f"  C{class_id}: {values['mean']:.4f} ± {values['std']:.4f}")
    print(f"Summary saved to {summary_path.resolve()}")
    return summary


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.flag_test == "test":
        # A test-only invocation evaluates exactly the requested checkpoint once.
        args.num_runs = 1
        return run_once(args)
    if args.num_runs <= 0:
        raise ValueError("num_runs must be positive")
    if args.checkpoint is not None and args.num_runs > 1:
        raise ValueError("Do not use one --checkpoint for multiple independent training runs")

    all_metrics = []
    for run_index in range(args.num_runs):
        run_args = argparse.Namespace(**vars(args))
        run_args.seed = args.seed_start + run_index
        print(f"\n================ Run {run_index + 1}/{args.num_runs} | seed={run_args.seed} ================")
        all_metrics.append(run_once(run_args))
    return summarize_runs(
        all_metrics, args.output_dir, args.dataset, args.model_name, args.patches
    )


if __name__ == "__main__":
    main()
