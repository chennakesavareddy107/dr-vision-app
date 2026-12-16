"""Metrics, plots, TTA inference, error analysis, calibration, Grad-CAM."""
import os
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import cv2
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score, roc_curve,
                             classification_report)
from sklearn.preprocessing import label_binarize

from dataset import build_transforms, cache_path, IMAGENET_MEAN, IMAGENET_STD
from preprocessing import preprocess, load_rgb

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
K = 5


# ----------------------------------------------------------------------------- metrics
def compute_metrics(y, p, probs=None):
    y, p = np.asarray(y), np.asarray(p)
    labels = list(range(K))
    mp, mr, mf, _ = precision_recall_fscore_support(y, p, labels=labels, average="macro", zero_division=0)
    pp, pr, pf, sup = precision_recall_fscore_support(y, p, labels=labels, average=None, zero_division=0)
    m = dict(accuracy=accuracy_score(y, p), qwk=cohen_kappa_score(y, p, weights="quadratic"),
             macro_precision=mp, macro_recall=mr, macro_f1=mf,
             weighted_f1=f1_score(y, p, labels=labels, average="weighted", zero_division=0),
             per_class_precision=pp.tolist(), per_class_recall=pr.tolist(), per_class_f1=pf.tolist(),
             per_class_accuracy=pr.tolist(), support=sup.tolist())
    if probs is not None:
        try:
            m["roc_auc_macro_ovr"] = float(roc_auc_score(label_binarize(y, classes=labels), probs, average="macro"))
        except ValueError:
            m["roc_auc_macro_ovr"] = float("nan")
        yb = label_binarize(y, classes=labels)
        m["per_class_auc"] = [float(roc_auc_score(yb[:, c], probs[:, c])) if 0 < yb[:, c].sum() < len(y) else float("nan") for c in labels]
    return m


def format_metrics(m):
    return (f"acc={m['accuracy']:.4f} qwk={m['qwk']:.4f} macroF1={m['macro_f1']:.4f} wF1={m['weighted_f1']:.4f} "
            f"P={m['macro_precision']:.4f} R={m['macro_recall']:.4f}")


# ----------------------------------------------------------------------------- inference (+TTA)
def _views(x):
    h = x.shape[-1]
    c = int(h * 0.92); o = (h - c) // 2
    crop = F.interpolate(x[..., o:o + c, o:o + c], size=(h, h), mode="bilinear", align_corners=False)
    return [x, torch.flip(x, dims=[3]), crop]   # original, horizontal flip, deterministic 92% centre crop


@torch.no_grad()
def predict_loader(model, loader, device, tta=False, amp=True):
    """Returns probs (N,5), logits (N,5) from the un-augmented view, labels, ids."""
    model.eval(); P, L, Y, I = [], [], [], []
    use_amp = amp and device.type == "cuda"
    for x, y, ids in loader:
        x = x.to(device, non_blocking=True)
        views = _views(x) if tta else [x]
        ps = []
        for k, v in enumerate(views):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                lg = model(v)[0].float()
            ps.append(torch.softmax(lg, 1))
            if k == 0: L.append(lg.cpu())
        P.append(torch.stack(ps).mean(0).cpu()); Y.append(y); I += list(ids)
    return torch.cat(P).numpy(), torch.cat(L).numpy(), torch.cat(Y).numpy(), I


# ----------------------------------------------------------------------------- plots
def save_fig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.show(); plt.close(fig)


def plot_history(hist, plots_dir, prefix):
    df = pd.DataFrame(hist)
    items = [("train_loss", "Training loss"), ("train_acc", "Training accuracy"), ("val_loss", "Validation loss"),
             ("val_acc", "Validation accuracy"), ("val_qwk", "Validation QWK"), ("lr_head", "Learning rate (head)")]
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (c, t) in zip(axs.ravel(), items):
        ax.plot(df["epoch"], df[c], marker="o", ms=3); ax.set_title(t); ax.set_xlabel("epoch"); ax.grid(alpha=.3)
        if c == "val_acc": ax.axhline(0.90, color="r", ls="--", lw=1, label="90% target"); ax.legend()
    save_fig(fig, os.path.join(plots_dir, f"{prefix}_training_curves.png"))
    for c, t in items:   # individual graphs
        f, a = plt.subplots(figsize=(6, 4)); a.plot(df["epoch"], df[c]); a.set_title(t); a.grid(alpha=.3)
        f.savefig(os.path.join(plots_dir, f"{prefix}_{c}.png"), dpi=120, bbox_inches="tight"); plt.close(f)


def plot_confusion(y, p, plots_dir, prefix, title=""):
    cm = confusion_matrix(y, p, labels=range(K))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, axs = plt.subplots(1, 2, figsize=(15, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axs[0], xticklabels=range(K), yticklabels=range(K))
    axs[0].set_title(f"Confusion matrix {title}"); axs[0].set_xlabel("Predicted"); axs[0].set_ylabel("True")
    sns.heatmap(cmn, annot=True, fmt=".2f", cmap="Blues", ax=axs[1], vmin=0, vmax=1, xticklabels=range(K), yticklabels=range(K))
    axs[1].set_title("Normalised (row = true class)"); axs[1].set_xlabel("Predicted"); axs[1].set_ylabel("True")
    save_fig(fig, os.path.join(plots_dir, f"{prefix}_confusion_matrix.png"))
    return cm


def plot_per_class(m, plots_dir, prefix):
    x = np.arange(K); w = 0.27
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - w, m["per_class_precision"], w, label="precision"); ax.bar(x, m["per_class_recall"], w, label="recall")
    ax.bar(x + w, m["per_class_f1"], w, label="F1")
    ax.set_xticks(x); ax.set_xticklabels([f"{i}\n{n}" for i, n in enumerate(CLASS_NAMES)]); ax.set_ylim(0, 1.05)
    ax.legend(); ax.set_title("Per-class performance (validation)"); ax.grid(axis="y", alpha=.3)
    save_fig(fig, os.path.join(plots_dir, f"{prefix}_per_class.png"))


def plot_roc(y, probs, plots_dir, prefix):
    yb = label_binarize(y, classes=range(K)); fig, ax = plt.subplots(figsize=(7, 6))
    for c in range(K):
        if 0 < yb[:, c].sum() < len(y):
            fpr, tpr, _ = roc_curve(yb[:, c], probs[:, c]); ax.plot(fpr, tpr, label=f"{c} {CLASS_NAMES[c]} (AUC {roc_auc_score(yb[:, c], probs[:, c]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(); ax.set_title("One-vs-rest ROC")
    save_fig(fig, os.path.join(plots_dir, f"{prefix}_roc.png"))


# ----------------------------------------------------------------------------- error analysis
def error_table(ids, y, probs):
    pred = probs.argmax(1)
    return pd.DataFrame(dict(image_id=ids, true_label=y, pred_label=pred, confidence=probs.max(1),
                             correct=(pred == y), abs_grade_error=np.abs(pred - y)))


def adjacent_confusion_summary(df):
    rows = []
    for a, b in [(0, 1), (1, 2), (2, 3), (3, 4)]:
        n_ab = int(((df.true_label == a) & (df.pred_label == b)).sum()); n_ba = int(((df.true_label == b) & (df.pred_label == a)).sum())
        tot = int((df.true_label.isin([a, b])).sum())
        rows.append(dict(pair=f"{a} vs {b}", true_a_pred_b=n_ab, true_b_pred_a=n_ba, confusion_rate=(n_ab + n_ba) / max(tot, 1)))
    wrong = df[~df.correct]
    print(f"Errors that are exactly one grade off: {(wrong.abs_grade_error == 1).mean() * 100:.1f}% of all errors" if len(wrong) else "No errors")
    return pd.DataFrame(rows)


def show_examples(df, cache_root, pre_cfg, title, n=8, save_path=None):
    df = df.head(n)
    if len(df) == 0: print("(none)"); return
    cols = min(4, len(df)); rows = int(np.ceil(len(df) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 4.2 * rows)); axs = np.atleast_1d(axs).ravel()
    for ax, (_, r) in zip(axs, df.iterrows()):
        ax.imshow(Image.open(cache_path(cache_root, pre_cfg, r.image_id))); ax.axis("off")
        ax.set_title(f"{r.image_id}\ntrue {r.true_label} → pred {r.pred_label} ({r.confidence:.2f})", fontsize=9)
    for ax in axs[len(df):]: ax.axis("off")
    fig.suptitle(title); fig.tight_layout()
    if save_path: save_fig(fig, save_path)
    else: plt.show()


# ----------------------------------------------------------------------------- calibration
def expected_calibration_error(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1); acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1); ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def fit_temperature(logits, y, iters=200):
    lg = torch.as_tensor(logits, dtype=torch.float32); yt = torch.as_tensor(y)
    logT = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=iters)
    def closure():
        opt.zero_grad(); l = F.cross_entropy(lg / logT.exp(), yt); l.backward(); return l
    opt.step(closure)
    return float(logT.exp().item())


def calibration_report(logits, y, plots_dir, prefix):
    """Temperature is fitted on one half of the validation set and ECE reported on the OTHER half (no self-evaluation)."""
    rng = np.random.RandomState(0); idx = rng.permutation(len(y)); a, b = idx[: len(y) // 2], idx[len(y) // 2:]
    T = fit_temperature(logits[a], y[a])
    sm = lambda l, t=1.0: torch.softmax(torch.as_tensor(l) / t, 1).numpy()
    res = dict(temperature=T, ece_before=expected_calibration_error(sm(logits[b]), y[b]),
               ece_after=expected_calibration_error(sm(logits[b], T), y[b]))
    probs = sm(logits); conf, corr = probs.max(1), probs.argmax(1) == y
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    axs[0].hist(conf[corr], bins=20, alpha=.7, label="correct"); axs[0].hist(conf[~corr], bins=20, alpha=.7, label="wrong")
    axs[0].set_title("Confidence distribution"); axs[0].legend(); axs[0].set_xlabel("max softmax prob")
    edges = np.linspace(0, 1, 11); xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 3: xs.append(conf[m].mean()); ys.append(corr[m].mean())
    axs[1].plot([0, 1], [0, 1], "k--"); axs[1].plot(xs, ys, "o-"); axs[1].set_title(f"Reliability (ECE before/after T: {res['ece_before']:.3f}/{res['ece_after']:.3f})")
    axs[1].set_xlabel("confidence"); axs[1].set_ylabel("accuracy")
    save_fig(fig, os.path.join(plots_dir, f"{prefix}_calibration.png"))
    return res


# ----------------------------------------------------------------------------- Grad-CAM
class _CamHook:
    def __init__(self, module, feat_dim):
        self.feat_dim, self.acts, self.grads = feat_dim, None, None
        self.h = module.register_forward_hook(self._fwd)
    def _fwd(self, m, i, o):
        self.acts = o
        if o.requires_grad: o.register_hook(lambda g: setattr(self, "grads", g))
    def cam(self):
        a, g = self.acts, self.grads
        if a.shape[-1] == self.feat_dim and a.shape[1] != self.feat_dim:   # NHWC (timm Swin) -> NCHW
            a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
        w = g.mean((2, 3), keepdim=True)
        cam = F.relu((w * a).sum(1))[0].detach().cpu().numpy()
        cam -= cam.min(); return cam / (cam.max() + 1e-8)
    def remove(self): self.h.remove()


def explain(model, x, device, target=None):
    """Grad-CAM on the last stage of each branch. x: (1,3,H,W) normalised tensor."""
    for p in model.parameters(): p.requires_grad_(True)
    model.eval(); hooks = {}
    if model.cnn is not None: hooks["ConvNeXt V2"] = _CamHook(model.cnn.backbone.stages[-1], model.cnn.feat_dim)
    if model.swin is not None: hooks["Swin"] = _CamHook(model.swin.backbone.layers[-1], model.swin.feat_dim)
    x = x.to(device).requires_grad_(True)
    with torch.enable_grad():
        logits = model(x)[0]; pred = int(logits.argmax(1)) if target is None else target
        model.zero_grad(); logits[0, pred].backward()
    probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
    cams = {k: h.cam() for k, h in hooks.items()}
    for h in hooks.values(): h.remove()
    return cams, pred, probs


def overlay(img_uint8, cam, alpha=0.45):
    hm = cv2.applyColorMap((255 * cv2.resize(cam, img_uint8.shape[1::-1])).astype(np.uint8), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return (alpha * hm + (1 - alpha) * img_uint8).astype(np.uint8)


def explain_images(model, rows, cache_root, pre_cfg, device, out_dir, tag):
    """rows: DataFrame with image_id,true_label. Saves Original | heatmap | overlay per branch."""
    _, eval_tf = build_transforms(pre_cfg.image_size, "none")
    os.makedirs(out_dir, exist_ok=True)
    for _, r in rows.iterrows():
        img = Image.open(cache_path(cache_root, pre_cfg, r.image_id)).convert("RGB")
        cams, pred, probs = explain(model, eval_tf(img).unsqueeze(0), device)
        arr = np.array(img); n = len(cams)
        fig, axs = plt.subplots(n, 3, figsize=(11, 3.7 * n)); axs = np.atleast_2d(axs)
        for i, (name, cam) in enumerate(cams.items()):
            axs[i, 0].imshow(arr); axs[i, 0].set_title(f"Original ({r.image_id})")
            axs[i, 1].imshow(cv2.resize(cam, arr.shape[1::-1]), cmap="jet"); axs[i, 1].set_title(f"{name} Grad-CAM")
            axs[i, 2].imshow(overlay(arr, cam)); axs[i, 2].set_title(f"Overlay | true {r.true_label} pred {pred} ({probs[pred]:.2f})")
            for a in axs[i]: a.axis("off")
        fig.suptitle("Grad-CAM shows where the network's evidence is concentrated; it is NOT proof of clinical reasoning", fontsize=9)
        save_fig(fig, os.path.join(out_dir, f"{tag}_{r.image_id}.png"))


# ----------------------------------------------------------------------------- single-image inference
@torch.no_grad()
def predict_image(image_path, model, pre_cfg, device, tta=False):
    _, eval_tf = build_transforms(pre_cfg.image_size, "none")
    x = eval_tf(Image.fromarray(preprocess(load_rgb(image_path), pre_cfg))).unsqueeze(0).to(device)
    model.eval()
    views = _views(x) if tta else [x]
    probs = torch.stack([torch.softmax(model(v)[0].float(), 1) for v in views]).mean(0)[0].cpu().numpy()
    k = int(probs.argmax())
    print(f"Prediction:\n{CLASS_NAMES[k]} (Class {k})\n\nProbabilities:")
    for i, p in enumerate(probs): print(f"Class {i}: {p:.4f}")
    print(f"Confidence: {probs[k]:.4f}")
    return dict(grade=k, name=CLASS_NAMES[k], probs=probs.tolist(), confidence=float(probs[k]))
