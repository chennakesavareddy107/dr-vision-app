"""Metadata scan, duplicate-aware splitting, cached preprocessing, datasets and loaders."""
import os, hashlib, shutil, tarfile
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms as T
from sklearn.model_selection import StratifiedGroupKFold
from tqdm.auto import tqdm

from preprocessing import PreprocConfig, preprocess, load_rgb

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------- metadata / duplicates
def _scan_one(args):
    id_code, path = args
    try:
        with open(path, "rb") as f:
            md5 = hashlib.md5(f.read()).hexdigest()
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return dict(id_code=id_code, ok=False, width=0, height=0, md5=md5, dhash=0)
        h, w = img.shape[:2]
        g = cv2.cvtColor(cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
        bits = (g[:, 1:] > g[:, :-1]).flatten().astype(np.uint8)
        dh = int.from_bytes(np.packbits(bits).tobytes(), "big")
        return dict(id_code=id_code, ok=True, width=w, height=h, md5=md5, dhash=dh)
    except Exception:
        return dict(id_code=id_code, ok=False, width=0, height=0, md5="", dhash=0)


def scan_images(df, img_dir, ext=".png", workers=8, desc="scan"):
    jobs = [(r, os.path.join(img_dir, r + ext)) for r in df["id_code"]]
    with ThreadPoolExecutor(workers) as ex:
        rows = list(tqdm(ex.map(_scan_one, jobs), total=len(jobs), desc=desc))
    meta = pd.DataFrame(rows)
    meta["dhash"] = meta["dhash"].astype("uint64") if len(meta) else meta["dhash"]
    return df.merge(meta, on="id_code")


def duplicate_groups(meta, hamming=2):
    """Union-find over exact (md5) and near-duplicate (dHash Hamming<=hamming) images -> group id per image."""
    n = len(meta)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb: parent[rb] = ra

    first = {}
    for i, m in enumerate(meta["md5"].values):
        if m in first: union(first[m], i)
        else: first[m] = i
    h = meta["dhash"].values.astype(np.uint64)
    ok = meta["ok"].values
    for i in range(n - 1):
        if not ok[i]: continue
        x = np.bitwise_xor(h[i + 1:], h[i])
        d = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        for j in np.where((d <= hamming) & ok[i + 1:])[0]:
            union(i, i + 1 + j)
    return np.array([find(i) for i in range(n)])


# ----------------------------------------------------------------------------- splits
def make_splits(meta, label_col="diagnosis", group_col="group", val_frac=0.2, test_frac=0.0, seed=42):
    """Stratified + duplicate-group-aware split. Returns dict of index arrays into `meta`."""
    idx = np.arange(len(meta)); y = meta[label_col].values; g = meta[group_col].values
    out = {}
    rest = idx
    if test_frac and test_frac > 0:
        k = int(round(1 / test_frac))
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
        rest, te = next(sgk.split(idx, y, g)); out["test"] = te
    k = int(round(1 / val_frac))
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    tr, va = next(sgk.split(rest, y[rest], g[rest]))
    out["train"], out["val"] = rest[tr], rest[va]
    return out


def cv_folds(meta, n_splits=5, label_col="diagnosis", group_col="group", seed=42, exclude_idx=None):
    idx = np.arange(len(meta))
    if exclude_idx is not None: idx = np.setdiff1d(idx, exclude_idx)
    sgk = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(idx[a], idx[b]) for a, b in sgk.split(idx, meta[label_col].values[idx], meta[group_col].values[idx])]


# ----------------------------------------------------------------------------- preprocessing cache
def cache_path(cache_root, pre_cfg, id_code):
    return os.path.join(cache_root, pre_cfg.key(), id_code + ".png")


def _cache_one(args):
    id_code, src, dst, pre_cfg = args
    if os.path.exists(dst): return True
    try:
        out = preprocess(load_rgb(src), pre_cfg)
        cv2.imwrite(dst, cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        return True
    except Exception:
        return False


def ensure_cache(ids, img_dir, pre_cfg, cache_root, ext=".png", workers=4, drive_backup_dir=None):
    """Preprocess every image ONCE into a local cache (fast reads). Optionally restore/backup as a tar on Drive."""
    d = os.path.join(cache_root, pre_cfg.key()); os.makedirs(d, exist_ok=True)
    tar = os.path.join(drive_backup_dir, f"cache_{pre_cfg.key()}_{len(ids)}.tar") if drive_backup_dir else None
    missing = [i for i in ids if not os.path.exists(os.path.join(d, i + ".png"))]
    if missing and tar and os.path.exists(tar):
        print("Restoring preprocessing cache from Drive backup:", tar)
        with tarfile.open(tar) as t: t.extractall(cache_root)
        missing = [i for i in ids if not os.path.exists(os.path.join(d, i + ".png"))]
    if missing:
        jobs = [(i, os.path.join(img_dir, i + ext), os.path.join(d, i + ".png"), pre_cfg) for i in missing]
        with ThreadPoolExecutor(workers) as ex:
            res = list(tqdm(ex.map(_cache_one, jobs), total=len(jobs), desc=f"cache[{pre_cfg.key()}]"))
        bad = [j[0] for j, r in zip(jobs, res) if not r]
        if bad: print(f"WARNING: {len(bad)} images failed preprocessing, e.g. {bad[:5]}")
        if tar and not bad:
            with tarfile.open(tar, "w") as t: t.add(d, arcname=pre_cfg.key())
            print("Cache backed up to Drive:", tar)
    return d


# ----------------------------------------------------------------------------- transforms
def build_transforms(image_size, aug_level="basic"):
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    eval_tf = T.Compose([T.Resize((image_size, image_size))] + norm)
    if aug_level == "none":
        return eval_tf, eval_tf
    if aug_level == "basic":
        train_tf = T.Compose([
            T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.3),
            T.RandomRotation(15), T.ColorJitter(0.15, 0.15, 0.1, 0.0),
        ] + norm)
    elif aug_level == "advanced":
        train_tf = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
            T.RandomHorizontalFlip(0.5), T.RandomVerticalFlip(0.3),
            T.RandomAffine(degrees=20, translate=(0.05, 0.05), scale=(0.9, 1.1)),
            T.RandomPerspective(0.1, p=0.2),
            T.ColorJitter(0.2, 0.2, 0.15, 0.02),
            T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
        ] + norm + [T.RandomErasing(p=0.2, scale=(0.01, 0.04), value=0)])
    else:
        raise ValueError(aug_level)
    return train_tf, eval_tf


# ----------------------------------------------------------------------------- dataset
class DRDataset(Dataset):
    def __init__(self, df, cache_root, pre_cfg, transform, label_col="diagnosis"):
        self.ids = df["id_code"].tolist()
        self.labels = df[label_col].astype(int).tolist() if label_col in df else [-1] * len(df)
        self.cache_root, self.pre_cfg, self.tf = cache_root, pre_cfg, transform

    def __len__(self): return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(cache_path(self.cache_root, self.pre_cfg, self.ids[i])).convert("RGB")
        return self.tf(img), self.labels[i], self.ids[i]


def class_counts(labels, k=5):
    return np.bincount(np.asarray(labels, dtype=int), minlength=k)


def make_sampler(labels, power=0.5, k=5):
    """Per-sample weight = count[label]^-power. power=1 fully balances; 0.5 (default) avoids over-correcting."""
    c = class_counts(labels, k).astype(float)
    w = (1.0 / np.maximum(c, 1)) ** power
    sw = w[np.asarray(labels, dtype=int)]
    return WeightedRandomSampler(torch.as_tensor(sw, dtype=torch.double), num_samples=len(labels), replacement=True)


def make_loaders(train_df, val_df, cache_root, pre_cfg, cfg, test_df=None):
    train_tf, eval_tf = build_transforms(pre_cfg.image_size, cfg["aug_level"])
    tr = DRDataset(train_df, cache_root, pre_cfg, train_tf)
    va = DRDataset(val_df, cache_root, pre_cfg, eval_tf)
    nw = cfg.get("num_workers", min(4, os.cpu_count() or 2))
    kw = dict(num_workers=nw, pin_memory=torch.cuda.is_available(), persistent_workers=nw > 0)
    if nw > 0: kw["prefetch_factor"] = 2
    sampler = make_sampler(tr.labels, cfg.get("sampler_power", 0.5)) if cfg.get("use_weighted_sampler") else None
    train_loader = DataLoader(tr, batch_size=cfg["batch_size"], sampler=sampler, shuffle=sampler is None,
                              drop_last=True, **kw)
    val_loader = DataLoader(va, batch_size=max(1, cfg["batch_size"] * 2), shuffle=False, **kw)
    return train_loader, val_loader, tr, va
