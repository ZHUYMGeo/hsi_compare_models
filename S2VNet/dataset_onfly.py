"""DSNet datasets: cache train/validation patches; extract test/map patches lazily.

Place beside the ORIGINAL dataset.py. Its get_mask, mirror_hsi, and
split_train_data_clssnum helpers are reused; its prepare_dataset is not called.
The prepare_dataset return tuple and batch structures match the original code.
"""

import importlib

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils import data as Data
from tqdm.auto import tqdm


def normalize_hsi(image):
    """Scene-wide min/max scaling, with a safe denominator and float32 output."""
    image = np.array(image, dtype=np.float32, copy=True)
    if image.ndim != 3 or min(image.shape) == 0:
        raise ValueError(f"Expected a nonempty [H,W,C] cube, got {image.shape}")
    if not np.isfinite(image).all():
        raise ValueError("HSI contains NaN/Inf before normalization")
    low, high = float(image.min()), float(image.max())
    print(f"HSI before normalization: min={low:g}, max={high:g}")
    # image -= low
    # image /= max(high - low, 1e-8)
    input_normalize = np.zeros(image.shape)
    for i in range(image.shape[2]):
        input_max = np.max(image[:,:,i])
        input_min = np.min(image[:,:,i])
        input_normalize[:,:,i] = (image[:,:,i]-input_min)/(input_max-input_min + 1e-8)
        
    return input_normalize


def _label_map(values, name):
    values = np.asarray(values)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a finite [H,W] label map")
    if not np.equal(values, np.floor(values)).all() or (values < 0).any():
        raise ValueError(f"{name} must use integer labels: 0 background, 1..C classes")
    return values.astype(np.int64, copy=False)


def _class_positions(label_map, num_classes):
    # Match the original class-by-class sample and target ordering.
    return np.concatenate(
        [np.argwhere(label_map == c) for c in range(1, num_classes + 1)],
        axis=0,
    ).astype(np.int64, copy=False)


class SharedPatchImage:
    """One padded image shared by both lazy datasets and precomputation."""

    def __init__(self, padded_image, image_shape, patch_size):
        self.height, self.width, self.bands = map(int, image_shape)
        self.patch_size = int(patch_size)
        if self.patch_size < 1:
            raise ValueError("patch_size must be positive")
        self.padded = np.asarray(padded_image, dtype=np.float32, order="C")
        expected_min = (
            self.height + self.patch_size - 1,
            self.width + self.patch_size - 1,
        )
        if (
            self.padded.ndim != 3
            or self.padded.shape[2] != self.bands
            or self.padded.shape[0] < expected_min[0]
            or self.padded.shape[1] < expected_min[1]
        ):
            raise ValueError("mirror_hsi returned an incompatible padded image")

    def patch(self, row, col):
        p = self.patch_size
        patch = self.padded[row:row + p, col:col + p, :]
        # Preserve original transpose(0,3,2,1): [row,col,band] -> [band,col,row].
        # Both spatial dimensions are p, but their orientation still matters.
        return np.array(patch.transpose(2, 1, 0), dtype=np.float32, copy=True)


class OnTheFlyTestDataset(Data.Dataset):
    """Return (patch, class_index); only coordinates and targets are stored."""

    def __init__(self, image, positions, label_map):
        self.image = image
        self.positions = np.asarray(positions, dtype=np.int64)
        self.targets = np.asarray(
            label_map[self.positions[:, 0], self.positions[:, 1]] - 1,
            dtype=np.int64,
        )

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        row, col = self.positions[index]
        return (
            torch.from_numpy(self.image.patch(row, col)),
            torch.tensor(self.targets[index], dtype=torch.long),
        )


class OnTheFlyMapDataset(Data.Dataset):
    """Return (patch,) for ALL H*W pixels, including background, in row order."""

    def __init__(self, image):
        self.image = image

    def __len__(self):
        return self.image.height * self.image.width

    def __getitem__(self, index):
        row, col = divmod(int(index), self.image.width)
        # A one-element tuple preserves the old TensorDataset(x_true) interface.
        return (torch.from_numpy(self.image.patch(row, col)),)


def _precompute(image, positions, label_map, description):
    n = len(positions)
    p = image.patch_size
    patches = np.empty((n, image.bands, p, p), dtype=np.float32)
    targets = label_map[positions[:, 0], positions[:, 1]].astype(np.int64) - 1
    for i, (row, col) in enumerate(tqdm(positions, desc=description, unit="patch")):
        patches[i] = image.patch(row, col)
    return Data.TensorDataset(torch.from_numpy(patches), torch.from_numpy(targets))


def build_patch_loaders(image, train_labels, val_labels, test_labels, labels, args, mirror_fn):
    """Build loaders from loaded arrays; useful independently of file loading."""
    labels = _label_map(labels, "labels")
    split_maps = [_label_map(x, name) for x, name in zip(
        (train_labels, val_labels, test_labels), ("TR", "TV", "TE")
    )]
    for split, name in zip(split_maps, ("TR", "TV", "TE")):
        if split.shape != labels.shape:
            raise ValueError(f"{name} shape does not match labels")
        selected = split > 0
        if not np.array_equal(split[selected], labels[selected]):
            raise ValueError(f"{name} contains labels inconsistent with ground truth")
    occupied = np.zeros(labels.shape, dtype=bool)
    for split in split_maps:
        if (occupied & (split > 0)).any():
            raise ValueError("Train, validation, and test masks overlap")
        occupied |= split > 0

    classes = np.unique(labels[labels > 0])
    if len(classes) == 0 or not np.array_equal(classes, np.arange(1, classes[-1] + 1)):
        raise ValueError("Expected consecutive positive class labels 1..C")
    num_classes = len(classes)
    image = normalize_hsi(image)
    height, width, band = image.shape
    if (height, width) != labels.shape:
        raise ValueError(f"HSI shape {image.shape} does not match GT {labels.shape}")
    patch_size = int(args.patches)
    if patch_size < 1:
        raise ValueError("args.patches must be positive")
    # Reuse the original padding function so cached and lazy patches match it.
    padded = mirror_fn(height, width, band, image, patch=patch_size)
    shared = SharedPatchImage(padded, image.shape, patch_size)
    positions = [_class_positions(x, num_classes) for x in split_maps]
    if any(len(pos) == 0 for pos in positions):
        raise ValueError("Train, validation, and test splits must each be nonempty")

    train_dataset = _precompute(shared, positions[0], split_maps[0], "Precompute train")
    val_dataset = _precompute(shared, positions[1], split_maps[1], "Precompute validation")
    test_dataset = OnTheFlyTestDataset(shared, positions[2], split_maps[2])
    map_dataset = OnTheFlyMapDataset(shared)

    workers = int(getattr(args, "num_workers", 0))
    options = dict(
        batch_size=int(args.batch_size), num_workers=workers,
        pin_memory=torch.cuda.is_available(), drop_last=False,
    )
    train_loader = Data.DataLoader(train_dataset, shuffle=True, **options)
    val_loader = Data.DataLoader(val_dataset, shuffle=False, **options)
    test_loader = Data.DataLoader(test_dataset, shuffle=False, **options)
    map_loader = Data.DataLoader(map_dataset, shuffle=False, **options)

    total_pos_true = np.empty((height * width, 2), dtype=np.int64)
    total_pos_true[:, 0] = np.repeat(np.arange(height), width)
    total_pos_true[:, 1] = np.tile(np.arange(width), height)
    print(f"height={height}, width={width}, band={band}, classes={num_classes}")
    print(f"Cached: train={len(train_dataset)}, validation={len(val_dataset)}")
    print(f"On demand: test={len(test_dataset)}, mapping={len(map_dataset)}")
    return (
        train_loader, val_loader, test_loader, map_loader,
        band, height, width, num_classes, labels, total_pos_true,
    )


def _augsburg_splits(train, test, ratio):
    """Reserve validation from official training pixels; keep official test."""
    train = _label_map(train, "Augsburg train").copy()
    test = _label_map(test, "Augsburg test")
    if train.shape != test.shape or ((train > 0) & (test > 0)).any():
        raise ValueError("Augsburg train/test maps must be aligned and disjoint")
    if not 0 < ratio < 1:
        raise ValueError("augsburg_val_ratio must be between 0 and 1")
    labels = train + test
    val = np.zeros_like(train)
    for c in np.unique(labels[labels > 0]):
        indices = np.flatnonzero(train == c)
        if len(indices) < 2:
            raise ValueError(f"Augsburg class {c} needs at least two official training pixels")
        count = min(len(indices) - 1, max(1, int(np.ceil(len(indices) * ratio))))
        selected = np.random.permutation(indices)[:count]
        val.flat[selected] = c
        train.flat[selected] = 0
    print(f"Augsburg: reserving {ratio:.0%} per class from official training for validation")
    return train, val, test, labels


def prepare_dataset(args, samples_type="ratio"):
    legacy = importlib.import_module("dataset")
    name = args.dataset
    train_ratio, val_ratio = 0.01, 0.01

    if name == "Indian":
        image = loadmat("./data/IndianPine.mat")["input"]
        labels = loadmat("/mnt/storage/Hackathon14_Hierarchical-Cluster-Wise-main/data/IN/Indian_pines_gt.mat")["indian_pines_gt"]
        train_ratio = 0.1
    elif name == "Berlin":
        h, w = 1723, 476
        image = loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Berlin_edata.mat")["Y"].reshape(-1, w, h).transpose(1, 2, 0)
        labels = loadmat("/mnt/storage/benchmark_datasets/hyperspectral/Berlin_gt.mat")["gt"].transpose(1, 0)
    elif name == "Augsburg":
        image = loadmat("./data/Augsburg/data_HS_LR.mat")["data_HS_LR"]
        tr = loadmat("./data/Augsburg/TrainImage.mat")["TrainImage"]
        te = loadmat("./data/Augsburg/TestImage.mat")["TestImage"]
        tr, tv, te, labels = _augsburg_splits(tr, te, getattr(args, "augsburg_val_ratio", 0.1))
    elif name == "blueberry":
        root = "/mnt/storage/Yimin/Posterior_sampling_unmixing_data/Hyperspectral_unmxing_dataset/cube_3/"
        image = np.load(root + "data_cube_3_0.npy")
        labels = np.load(root + "class_matrix.npy")
    elif name in ("OUH", "QUH"):
        root = "/mnt/storage/benchmark_datasets/hyperspectral/"
        image = loadmat(root + "QUH-Tangdaowan.mat")["Tangdaowan"]
        labels = loadmat(root + "QUH-Tangdaowan_GT.mat")["TangdaowanGT"]
    elif name == "YYC":
        root = "/s3/benchmark_datasets/hyperspectral/"
        image = loadmat(root + "GF_YC_data.mat")["Data"]
        labels = loadmat(root + "GF_YC_gt.mat")["DataClass"]
    elif name == "PU":
        root = "/s2/benchmark_datasets/hyperspectral/Pavia University/"
        image = loadmat(root + "PaviaU.mat")["paviaU"]
        labels = loadmat(root + "PaviaU_gt.mat")["paviaU_gt"]
    elif name == "HU":
        root = "/mnt/storage/benchmark_datasets/hyperspectral/"
        raw = loadmat(root + "Houston_em.mat")["Y"]
        image = raw.reshape(raw.shape[0], 1905, 349).transpose(2, 1, 0)
        labels = loadmat(root + "Houston_gt.mat")["Houston_gt"]
    elif name == "Tea":
        from spectral import open_image
        root = "/s3/benchmark_datasets/hyperspectral/"
        image = np.asarray(open_image(root + "PHI_FangluTeaFarm.hdr").load())
        labels = np.fromfile(root + "PHI_GroundTruthFanglu.img", dtype=np.uint8).reshape(512, 348)
    else:
        raise ValueError(f"Unknown dataset: {name}")

    labels = _label_map(labels, "labels")
    if name != "Augsburg":
        train_mask, val_mask, test_mask = legacy.get_mask(labels, train_ratio, val_ratio)
        tr, tv, te = (labels * np.asarray(mask, dtype=bool) for mask in (train_mask, val_mask, test_mask))

    if samples_type == "ratio":
        ratio = float(getattr(args, "training_ratio", 1.0))
        if not 0 < ratio <= 1:
            raise ValueError("training_ratio must be in (0,1]")
        print(f"Fraction retained from the training split: {ratio}")
        _, tr = legacy.split_train_data_clssnum(tr, int(labels.max()), ratio)
    elif samples_type != "fixed":
        raise ValueError("samples_type must be 'ratio' or 'fixed'")

    return build_patch_loaders(image, tr, tv, te, labels, args, legacy.mirror_hsi)
