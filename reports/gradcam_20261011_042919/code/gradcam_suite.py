"""
Complete CAM / attribution toolkit for the ConvNeXt V2 + Swin hybrid DR classifier.

CAM methods (per layer, per branch, per target class):
    gradcam, gradcam++, xgradcam, hirescam, layercam, eigencam, scorecam
Pixel attributions : vanilla saliency, SmoothGrad, Integrated Gradients
Perturbation       : occlusion sensitivity
Quality metrics    : deletion / insertion curves (+AUC) against a random-map reference
Extras             : multi-layer evolution, class-wise maps, contrastive map, focus statistics, gate weight
"""
import os, math, zipfile
import numpy as np
import cv2
import torch
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from torchvision import transforms as T
import torchvision.transforms.functional as TF

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
CAM_METHODS = ["gradcam", "gradcam++", "xgradcam", "hirescam", "layercam", "eigencam", "scorecam"]
METHOD_LABEL = {"gradcam": "Grad-CAM", "gradcam++": "Grad-CAM++", "xgradcam": "XGrad-CAM", "hirescam": "HiResCAM",
                "layercam": "LayerCAM", "eigencam": "Eigen-CAM", "scorecam": "Score-CAM"}
EPS = 1e-8
_trapz = getattr(np, 'trapezoid', None) or np.trapz


# ----------------------------------------------------------------------------- model / input helpers
def load_hybrid(ckpt_path, device):
    """Rebuild the model from the configuration stored in the checkpoint (no pretrained download)."""
    from hybrid_model import build_model_from_cfg
    from preprocessing import PreprocConfig
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["configuration"]
    model = build_model_from_cfg(cfg, pretrained=False)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pre = PreprocConfig(image_size=cfg["image_size"], **cfg["preproc"])
    return model, cfg, pre, ck


def prepare_input(image_path, pre, device):
    """Returns raw RGB, the preprocessed uint8 image the network really sees, and the normalised tensor."""
    from preprocessing import preprocess, load_rgb
    raw = load_rgb(image_path)
    proc = preprocess(raw, pre)
    x = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])(proc).unsqueeze(0).to(device)
    return raw, proc, x


def retina_mask(size, shrink=0.98):
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), int(size // 2 * shrink), 1, -1)
    return m.astype(bool)


def get_layers(model):
    """(branch, stage-name, module, outputs_NHWC). ConvNeXt stages are NCHW, timm Swin stages are NHWC."""
    L = []
    if model.cnn is not None:
        for i, m in enumerate(model.cnn.backbone.stages):
            L.append(("ConvNeXt V2", f"stage{i + 1}", m, False))
    if model.swin is not None:
        for i, m in enumerate(model.swin.backbone.layers):
            L.append(("Swin", f"stage{i + 1}", m, True))
    return L


# ----------------------------------------------------------------------------- CAM maths
def _gradcam(A, G):                     # channel weight = global-average gradient
    return F.relu((G.mean((1, 2), keepdim=True) * A).sum(0))


def _gradcampp(A, G):
    g2, g3 = G ** 2, G ** 3
    sumA = A.sum((1, 2), keepdim=True)
    alpha = g2 / (2 * g2 + sumA * g3 + EPS)
    alpha = torch.where(G != 0, alpha, torch.zeros_like(alpha))
    w = (alpha * F.relu(G)).sum((1, 2), keepdim=True)
    return F.relu((w * A).sum(0))


def _xgradcam(A, G):
    w = (G * A).sum((1, 2), keepdim=True) / (A.sum((1, 2), keepdim=True) + EPS)
    return F.relu((w * A).sum(0))


def _hirescam(A, G):                    # element-wise gradient x activation (no pooling of the gradient)
    return F.relu((G * A).sum(0))


def _layercam(A, G):                    # positive gradients weight every location separately
    return F.relu((F.relu(G) * A).sum(0))


def _eigencam(A, G=None):               # first principal component of the activations (gradient-free)
    C, h, w = A.shape
    X = A.reshape(C, -1).T
    X = X - X.mean(0, keepdim=True)
    _, _, Vh = torch.linalg.svd(X.float().cpu(), full_matrices=False)
    cam = (X.float().cpu() @ Vh[0]).reshape(h, w)
    if torch.corrcoef(torch.stack([cam.flatten(), A.float().cpu().mean(0).flatten()]))[0, 1] < 0:
        cam = -cam
    return F.relu(cam).to(A.device)


GRAD_METHODS = {"gradcam": _gradcam, "gradcam++": _gradcampp, "xgradcam": _xgradcam,
                "hirescam": _hirescam, "layercam": _layercam}


@torch.no_grad()
def _scorecam(model, x, A, cls, topk=64, batch=16):
    """Gradient-free: mask the input with the most variable activation maps, weight maps by the class-score gain."""
    C = A.shape[0]
    idx = torch.argsort(A.flatten(1).var(1), descending=True)[: min(topk, C)]
    maps = F.interpolate(A[idx][None], size=x.shape[-2:], mode="bilinear", align_corners=False)[0]
    mn, mx = maps.flatten(1).min(1)[0][:, None, None], maps.flatten(1).max(1)[0][:, None, None]
    maps = (maps - mn) / (mx - mn + EPS)
    base = torch.softmax(model(torch.zeros_like(x))[0].float(), 1)[0, cls]
    scores = []
    for i in range(0, len(maps), batch):
        xb = x * maps[i:i + batch, None]
        scores.append(torch.softmax(model(xb)[0].float(), 1)[:, cls])
    w = F.relu(torch.cat(scores) - base)
    w = w / (w.sum() + EPS)
    return F.relu((w[:, None, None] * A[idx]).sum(0))


class CAMEngine:
    """Registers forward hooks on every backbone stage; one forward pass serves all classes and layers."""
    def __init__(self, model, device):
        self.model, self.device = model, device
        self.layers = get_layers(model)
        self._acts = {}
        self._hooks = [m.register_forward_hook(self._make(k)) for k, (_, _, m, _) in enumerate(self.layers)]
        self.gate = None

    def _make(self, k):
        def fn(mod, inp, out):
            self._acts[k] = out
        return fn

    def close(self):
        for h in self._hooks:
            h.remove()

    def _nchw(self, k, t):
        return t.permute(0, 3, 1, 2) if self.layers[k][3] else t

    def run(self, x, classes=(0, 1, 2, 3, 4)):
        """Returns probs, logits, and cache[class][layer_idx] = (A, G) with shape (C, h, w)."""
        self._acts.clear()
        with torch.enable_grad():
            x = x.clone().to(self.device).requires_grad_(True)
            logits = self.model(x)[0]
            ks = sorted(self._acts)
            acts = [self._acts[k] for k in ks]
            cache = {}
            for c in classes:
                grads = torch.autograd.grad(logits[0, c], acts, retain_graph=True, allow_unused=True)
                cache[c] = {}
                for k, a, g in zip(ks, acts, grads):
                    g = torch.zeros_like(a) if g is None else g
                    cache[c][k] = (self._nchw(k, a).detach()[0], self._nchw(k, g).detach()[0])
        fusion = getattr(self.model, "fusion", None)
        if fusion is not None and getattr(fusion, "last_gate", None) is not None:
            self.gate = float(fusion.last_gate)
        probs = torch.softmax(logits.detach().float(), 1)[0].cpu().numpy()
        return probs, logits.detach()[0].cpu().numpy(), cache

    def cam(self, method, x, cls, k, cache, scorecam_topk=64):
        A, G = cache[cls][k]
        if method == "eigencam":
            return _eigencam(A)
        if method == "scorecam":
            with torch.no_grad():
                return _scorecam(self.model, x.to(self.device), A, cls, scorecam_topk)
        return GRAD_METHODS[method](A, G)


def norm_cam(cam, size, mask=None):
    """relu -> bilinear upsample to image size -> circular retina mask -> min-max to [0, 1]."""
    cam = cam.detach().float().cpu().numpy() if torch.is_tensor(cam) else np.asarray(cam, np.float32)
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR)
    if mask is not None:
        cam = cam * mask
        vals = cam[mask]
    else:
        vals = cam.ravel()
    lo, hi = vals.min(), vals.max()
    cam = (cam - lo) / (hi - lo + EPS)
    return np.clip(cam * (mask if mask is not None else 1), 0, 1).astype(np.float32)


def colorize(cam, cmap="jet"):
    return (matplotlib.colormaps[cmap](cam)[..., :3] * 255).astype(np.uint8)


def overlay(rgb, cam, alpha=0.5, cmap="jet", mask=None):
    heat = colorize(cam, cmap).astype(np.float32)
    a = (alpha * np.clip(cam * 1.5, 0, 1))[..., None]          # transparent where evidence is weak
    out = (1 - a) * rgb.astype(np.float32) + a * heat
    return np.clip(out, 0, 255).astype(np.uint8)


def contour_overlay(rgb, cam, thresh=0.6, color=(255, 255, 0)):
    out = rgb.copy()
    binm = (cam >= thresh).astype(np.uint8)
    cnts, _ = cv2.findContours(binm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, color, 2)
    return out, cnts


def combine_branches(cams, gate=None):
    """cams: {branch: map}. Gate-weighted (mean gate on ConvNeXt) when both branches exist, else the single map."""
    if len(cams) == 1:
        return next(iter(cams.values()))
    g = 0.5 if gate is None else gate
    c = g * cams["ConvNeXt V2"] + (1 - g) * cams["Swin"]
    return (c - c.min()) / (c.max() - c.min() + EPS)


def last_layer_index(engine, branch):
    return max(k for k, (b, _, _, _) in enumerate(engine.layers) if b == branch)


def branches_of(engine):
    seen = []
    for b, _, _, _ in engine.layers:
        if b not in seen:
            seen.append(b)
    return seen


# ----------------------------------------------------------------------------- pixel attribution
def _unnorm_grad(g, mask):
    a = g.abs().amax(1)[0].cpu().numpy()
    a = cv2.GaussianBlur(a, (0, 0), 2.0)
    return norm_cam(a, a.shape[0], mask)


def saliency(model, x, cls, mask):
    with torch.enable_grad():
        x = x.clone().requires_grad_(True)
        model(x)[0][0, cls].backward()
    return _unnorm_grad(x.grad, mask)


def smoothgrad(model, x, cls, mask, n=25, noise=0.15):
    sigma = noise * (x.max() - x.min()).item()
    acc = torch.zeros_like(x)
    for _ in range(n):
        xn = (x + torch.randn_like(x) * sigma).requires_grad_(True)
        with torch.enable_grad():
            model(xn)[0][0, cls].backward()
        acc += xn.grad.abs()
    return _unnorm_grad(acc / n, mask)


def integrated_gradients(model, x, cls, mask, steps=32, batch=8):
    base = torch.zeros_like(x)
    total = torch.zeros_like(x)
    alphas = torch.linspace(0, 1, steps + 1)[1:]
    for i in range(0, steps, batch):
        a = alphas[i:i + batch].view(-1, 1, 1, 1).to(x.device)
        xi = (base + a * (x - base)).requires_grad_(True)
        with torch.enable_grad():
            model(xi)[0][:, cls].sum().backward()
        total += xi.grad.sum(0, keepdim=True)
    attr = (x - base) * total / steps
    return _unnorm_grad(attr, mask)


@torch.no_grad()
def occlusion_map(model, x, cls, mask, patch=48, stride=24, batch=16):
    S = x.shape[-1]
    base_p = torch.softmax(model(x)[0].float(), 1)[0, cls].item()
    pos = [(i, j) for i in range(0, S - patch + 1, stride) for j in range(0, S - patch + 1, stride)]
    drop, cnt = np.zeros((S, S), np.float32), np.zeros((S, S), np.float32)
    for s in range(0, len(pos), batch):
        chunk = pos[s:s + batch]
        xb = x.repeat(len(chunk), 1, 1, 1).clone()
        for n, (i, j) in enumerate(chunk):
            xb[n, :, i:i + patch, j:j + patch] = 0.0          # 0 in normalised space = mean colour
        p = torch.softmax(model(xb)[0].float(), 1)[:, cls].cpu().numpy()
        for n, (i, j) in enumerate(chunk):
            drop[i:i + patch, j:j + patch] += base_p - p[n]
            cnt[i:i + patch, j:j + patch] += 1
    m = drop / np.maximum(cnt, 1)
    m = np.maximum(m, 0)
    return norm_cam(m, S, mask), base_p


# ----------------------------------------------------------------------------- faithfulness
@torch.no_grad()
def deletion_insertion(model, x, cam, cls, mask, steps=20, batch=21):
    """Delete (->mean colour) / insert (from a blurred copy) pixels in order of CAM importance and track P(class)."""
    S = x.shape[-1]
    flat = cam.ravel().copy(); flat[~mask.ravel()] = -1
    order = np.argsort(-flat)[: int(mask.sum())]
    blur = TF.gaussian_blur(x, kernel_size=[51, 51], sigma=[20.0, 20.0])
    fracs = np.linspace(0, 1, steps + 1)
    xd, xi = [], []
    for f in fracs:
        m = torch.zeros(S * S, device=x.device)
        m[torch.as_tensor(order[: int(f * len(order))], device=x.device)] = 1
        m = m.view(1, 1, S, S)
        xd.append(x * (1 - m)); xi.append(blur * (1 - m) + x * m)
    X = torch.cat(xd + xi)
    ps = torch.cat([torch.softmax(model(X[i:i + batch])[0].float(), 1)[:, cls] for i in range(0, len(X), batch)]).cpu().numpy()
    d, ins = ps[: steps + 1], ps[steps + 1:]
    return fracs, d, ins, float(_trapz(d, fracs)), float(_trapz(ins, fracs))


def random_reference(size, mask, seed=0):
    r = np.random.RandomState(seed).rand(size // 16, size // 16).astype(np.float32)
    return norm_cam(r, size, mask)


# ----------------------------------------------------------------------------- statistics
def focus_stats(cam, mask, thresh=0.6):
    binm = (cam >= thresh) & mask
    ys, xs = np.nonzero(binm)
    n_regions = cv2.connectedComponents(binm.astype(np.uint8))[0] - 1
    p = cam[mask] / (cam[mask].sum() + EPS)
    entropy = float(-(p * np.log(p + EPS)).sum() / np.log(len(p)))     # 0 = very focal, 1 = diffuse
    S = cam.shape[0]
    return dict(area_pct=100 * binm.sum() / mask.sum(), regions=int(n_regions),
                cx=float(xs.mean()) if len(xs) else float("nan"), cy=float(ys.mean()) if len(ys) else float("nan"),
                peak_x=int(np.unravel_index(cam.argmax(), cam.shape)[1]), peak_y=int(np.unravel_index(cam.argmax(), cam.shape)[0]),
                spread_entropy=entropy, centre_offset_pct=(100 * math.hypot(xs.mean() - S / 2, ys.mean() - S / 2) / (S / 2)) if len(xs) else float("nan"))


# ----------------------------------------------------------------------------- figure helpers
def _save(fig, path, show=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    if show:
        plt.show()
    plt.close(fig)


def _ax(a, img, title=None, fs=9):
    a.imshow(img); a.axis("off")
    if title:
        a.set_title(title, fontsize=fs)


def save_png(path, rgb):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR))


# ============================================================================= full pipeline
def _slug(t):
    return t.lower().replace(" ", "_").replace("+", "p")


def run_pipeline(model, pre, image_path, out_dir, device, true_label=None, methods=None, primary="gradcam++",
                 target_class=None, scorecam_topk=64, do_faithfulness=True, show=True, save_layers=True):
    """Generates every Grad-CAM family image for ONE input image and saves it under out_dir/<image name>/."""
    import pandas as pd
    methods = list(methods or CAM_METHODS)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    out = os.path.join(out_dir, stem)
    os.makedirs(out, exist_ok=True)
    raw, proc, x = prepare_input(image_path, pre, device)
    S = proc.shape[0]
    mask = retina_mask(S)

    engine = CAMEngine(model, device)
    probs, logits, cache = engine.run(x)
    engine.close()                                  # all gradients are cached, hooks are no longer needed
    branches = branches_of(engine)
    lastk = {b: last_layer_index(engine, b) for b in branches}
    gate = engine.gate
    pred = int(probs.argmax()) if target_class is None else int(target_class)
    rank = np.argsort(-probs)
    second = int(rank[1] if rank[0] == pred else rank[0])
    tag = f"{CLASS_NAMES[pred]} (class {pred}, p={probs[pred]:.3f})"
    print(f"Image: {stem} | explained class: {tag} | runner-up: {CLASS_NAMES[second]} p={probs[second]:.3f}"
          + (f" | gate on ConvNeXt: {gate:.3f}" if gate is not None else "") + (f" | true label: {true_label}" if true_label is not None else ""))

    _c = {}

    def get_cam(method, k, cls):
        key = (method, k, cls)
        if key not in _c:
            if method == "scorecam" and k not in lastk.values():
                _c[key] = None
            else:
                _c[key] = norm_cam(engine.cam(method, x, cls, k, cache, scorecam_topk), S, mask)
        return _c[key]

    def branch_cams(method, cls):
        return {b: get_cam(method, lastk[b], cls) for b in branches}

    def combined(method, cls):
        return combine_branches(branch_cams(method, cls), gate)

    files = []

    def fig_path(name):
        p = os.path.join(out, "figures", name)
        files.append(p)
        return p

    # ---- 01 overview -------------------------------------------------------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
    _ax(ax[0], raw, "Original photograph")
    _ax(ax[1], proc, f"Network input ({S}x{S}, preprocessed)")
    cols = ["#2f9e44" if i == pred else "#adb5bd" for i in range(5)]
    ax[2].barh(range(5), probs, color=cols)
    ax[2].set_yticks(range(5)); ax[2].set_yticklabels([f"{i} {n}" for i, n in enumerate(CLASS_NAMES)]); ax[2].invert_yaxis()
    ax[2].set_xlim(0, 1); ax[2].set_title("Class probabilities")
    for i, p in enumerate(probs):
        ax[2].text(min(p + 0.01, 0.82), i, f"{p:.3f}", va="center", fontsize=9)
    ttl = f"Prediction: {tag}" + (f"  |  true label: {true_label}" if true_label is not None else "") + (f"  |  gate on ConvNeXt = {gate:.2f}" if gate is not None else "")
    fig.suptitle(ttl, fontsize=12)
    _save(fig, fig_path("01_overview.png"), show)

    # ---- individual heat-maps for every method x layer --------------------------------------------
    if save_layers:
        for b in branches:
            for k, (bb, nm, _, _) in enumerate(engine.layers):
                if bb != b:
                    continue
                for m in methods:
                    cam = get_cam(m, k, pred)
                    if cam is None:
                        continue
                    d = os.path.join(out, "heatmaps", _slug(b), _slug(m))
                    save_png(os.path.join(d, f"{nm}_heatmap.png"), colorize(cam))
                    save_png(os.path.join(d, f"{nm}_overlay.png"), overlay(proc, cam))
        for b in branches:
            for m in methods:
                np.save(os.path.join(out, "heatmaps", _slug(b), _slug(m), "last_stage_cam.npy"), get_cam(m, lastk[b], pred))

    # ---- 02 all methods, both branches, combined ---------------------------------------------------
    ncol = 1 + 2 * len(branches) + (1 if len(branches) > 1 else 0)
    fig, axs = plt.subplots(len(methods), ncol, figsize=(2.9 * ncol, 2.9 * len(methods)))
    axs = np.atleast_2d(axs)
    for r, m in enumerate(methods):
        _ax(axs[r, 0], proc, METHOD_LABEL[m], 11)
        c = 1
        for b in branches:
            cam = get_cam(m, lastk[b], pred)
            _ax(axs[r, c], colorize(cam), f"{b} heat-map" if r == 0 else None)
            _ax(axs[r, c + 1], overlay(proc, cam), f"{b} overlay" if r == 0 else None)
            c += 2
        if len(branches) > 1:
            _ax(axs[r, c], overlay(proc, combined(m, pred)), "Gate-weighted combination" if r == 0 else None)
    fig.suptitle(f"All CAM methods, last stage of each branch, class {pred} {CLASS_NAMES[pred]}", fontsize=13, y=1.0)
    fig.tight_layout()
    _save(fig, fig_path("02_methods_comparison.png"), show)

    # ---- 03 layer-by-layer evolution --------------------------------------------------------------
    nst = max(sum(1 for l in engine.layers if l[0] == b) for b in branches)
    fig, axs = plt.subplots(len(branches), nst, figsize=(3.4 * nst, 3.5 * len(branches)))
    axs = np.atleast_2d(axs)
    for r, b in enumerate(branches):
        ks = [k for k, l in enumerate(engine.layers) if l[0] == b]
        for c, k in enumerate(ks):
            cam = get_cam(primary, k, pred)
            if cam is None:
                cam = norm_cam(engine.cam("layercam", x, pred, k, cache), S, mask)
            h = cache[pred][k][0].shape[-1]
            _ax(axs[r, c], overlay(proc, cam), f"{b} {engine.layers[k][1]} ({h}x{h})")
    fig.suptitle(f"{METHOD_LABEL[primary]} through the depth of each branch (early = fine texture, late = semantic)", fontsize=12)
    fig.tight_layout()
    _save(fig, fig_path("03_layer_evolution.png"), show)

    # ---- 04 class-wise evidence -------------------------------------------------------------------
    rows = list(branches) + (["Combined"] if len(branches) > 1 else [])
    fig, axs = plt.subplots(len(rows), 5, figsize=(15.5, 3.2 * len(rows)))
    axs = np.atleast_2d(axs)
    for c in range(5):
        bc = branch_cams(primary, c)
        for r, name in enumerate(rows):
            cam = combine_branches(bc, gate) if name == "Combined" else bc[name]
            t = f"class {c} {CLASS_NAMES[c]}\np={probs[c]:.3f}" if r == 0 else None
            _ax(axs[r, c], overlay(proc, cam), t, 10)
            if c == 0:
                axs[r, 0].text(-0.04, 0.5, name, transform=axs[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10)
            if c == pred:
                for sp in axs[r, c].spines.values():
                    sp.set_visible(True); sp.set_edgecolor("#2f9e44"); sp.set_linewidth(3)
    fig.suptitle(f"Where the evidence for each class is ({METHOD_LABEL[primary]}); green frame = predicted class", fontsize=12)
    fig.tight_layout()
    _save(fig, fig_path("04_classwise_evidence.png"), show)

    # ---- 05 contrastive map -----------------------------------------------------------------------
    cp, cs = combined(primary, pred), combined(primary, second)
    diff = cp - cs
    fig, ax = plt.subplots(1, 4, figsize=(17, 4.5))
    _ax(ax[0], overlay(proc, cp), f"Evidence for predicted: {CLASS_NAMES[pred]}")
    _ax(ax[1], overlay(proc, cs), f"Evidence for runner-up: {CLASS_NAMES[second]}")
    ax[2].imshow(proc); im = ax[2].imshow(np.where(mask, diff, np.nan), cmap="seismic", vmin=-1, vmax=1, alpha=0.6); ax[2].axis("off")
    ax[2].set_title("Contrast: red = favours predicted, blue = favours runner-up", fontsize=9)
    fig.colorbar(im, ax=ax[2], fraction=0.046)
    ax[3].axis("off")
    ax[3].text(0, 0.9, f"Predicted  : {CLASS_NAMES[pred]}  p={probs[pred]:.3f}\nRunner-up  : {CLASS_NAMES[second]}  p={probs[second]:.3f}\n"
               f"Margin      : {probs[pred] - probs[second]:.3f}\n\nOverlap of the two maps (IoU at 0.6):\n  "
               f"{(((cp >= .6) & (cs >= .6)).sum() / max(((cp >= .6) | (cs >= .6)).sum(), 1)):.2f}", va="top", fontsize=11, family="monospace")
    fig.tight_layout()
    _save(fig, fig_path("05_contrastive.png"), show)

    # ---- 06 pixel-level attributions + occlusion ---------------------------------------------------
    sal = saliency(model, x, pred, mask)
    sg = smoothgrad(model, x, pred, mask)
    ig = integrated_gradients(model, x, pred, mask)
    occ, base_p = occlusion_map(model, x, pred, mask)
    pix = {"Vanilla saliency": sal, "SmoothGrad": sg, "Integrated Gradients": ig, "Occlusion sensitivity": occ}
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.2))
    for c, (n, a) in enumerate(pix.items()):
        _ax(axs[0, c], colorize(a, "inferno"), n)
        _ax(axs[1, c], overlay(proc, a, cmap="inferno"))
    fig.suptitle("Pixel-level attribution and perturbation maps (predicted class)", fontsize=12)
    fig.tight_layout()
    _save(fig, fig_path("06_pixel_attribution.png"), show)
    for n, a in pix.items():
        save_png(os.path.join(out, "heatmaps", "pixel", f"{_slug(n)}_overlay.png"), overlay(proc, a, cmap="inferno"))

    # ---- 07 contours and focus statistics ---------------------------------------------------------
    stat_rows = []
    fig, axs = plt.subplots(2, int(np.ceil(len(methods) / 2)), figsize=(4.2 * int(np.ceil(len(methods) / 2)), 8.4))
    axs = np.atleast_2d(axs).ravel()
    for a, m in zip(axs, methods):
        comb = combined(m, pred)
        cont, _ = contour_overlay(proc, comb, 0.6)
        _ax(a, cont, f"{METHOD_LABEL[m]}: regions above 60% of peak")
        for name, cam in list(branch_cams(m, pred).items()) + ([("Combined", comb)] if len(branches) > 1 else []):
            stat_rows.append(dict(method=METHOD_LABEL[m], map=name, **focus_stats(cam, mask)))
    for a in axs[len(methods):]:
        a.axis("off")
    fig.tight_layout()
    _save(fig, fig_path("07_focus_contours.png"), show)
    stats = pd.DataFrame(stat_rows).round(3)
    stats.to_csv(os.path.join(out, "focus_statistics.csv"), index=False)

    # ---- 08 faithfulness: deletion / insertion ----------------------------------------------------
    faith = None
    if do_faithfulness:
        rows_f, curves = [], {}
        for m in methods:
            for name, cam in list(branch_cams(m, pred).items()) + ([("Combined", combined(m, pred))] if len(branches) > 1 else []):
                fr, d, i, da, ia = deletion_insertion(model, x, cam, pred, mask)
                rows_f.append(dict(method=METHOD_LABEL[m], map=name, deletion_auc=da, insertion_auc=ia, insertion_minus_deletion=ia - da))
                curves[(m, name)] = (fr, d, i)
        fr, d, i, da, ia = deletion_insertion(model, x, random_reference(S, mask), pred, mask)
        rows_f.append(dict(method="Random map (reference)", map="-", deletion_auc=da, insertion_auc=ia, insertion_minus_deletion=ia - da))
        faith = pd.DataFrame(rows_f).round(4).sort_values("insertion_minus_deletion", ascending=False)
        faith.to_csv(os.path.join(out, "faithfulness_scores.csv"), index=False)
        key = "Combined" if len(branches) > 1 else branches[0]
        fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
        for m in methods:
            fr_, d_, i_ = curves[(m, key)]
            ax[0].plot(fr_, d_, label=METHOD_LABEL[m]); ax[1].plot(fr_, i_, label=METHOD_LABEL[m])
        ax[0].plot(fr, d, "k--", label="random"); ax[1].plot(fr, i, "k--", label="random")
        ax[0].set_title(f"Deletion (map: {key}) - faster drop = more faithful"); ax[1].set_title("Insertion - faster rise = more faithful")
        for a in ax[:2]:
            a.set_xlabel("fraction of retina pixels changed"); a.set_ylabel(f"P(class {pred})"); a.grid(alpha=.3)
        ax[0].legend(fontsize=8)
        sub = faith[faith["map"].isin([key, "-"])]
        ax[2].barh(sub["method"], sub["insertion_minus_deletion"], color="#3b5bdb"); ax[2].invert_yaxis()
        ax[2].set_title("Insertion AUC minus deletion AUC (higher = better)")
        fig.tight_layout()
        _save(fig, fig_path("08_faithfulness.png"), show)

    # ---- 09 summary sheet --------------------------------------------------------------------------
    best_m = primary
    if faith is not None:
        cand = faith[(faith["map"] == ("Combined" if len(branches) > 1 else branches[0])) & (faith["method"] != "Random map (reference)")]
        if len(cand):
            best_m = [k for k, v in METHOD_LABEL.items() if v == cand.iloc[0]["method"]][0]
    cb = combined(best_m, pred)
    fig, axs = plt.subplots(2, 3, figsize=(15, 10))
    _ax(axs[0, 0], proc, f"Input | {tag}")
    _ax(axs[0, 1], overlay(proc, cb), f"{METHOD_LABEL[best_m]} (best faithfulness on this image)")
    _ax(axs[0, 2], contour_overlay(proc, cb, 0.6)[0], "Most influential regions")
    _ax(axs[1, 0], overlay(proc, ig, cmap="inferno"), "Integrated Gradients")
    _ax(axs[1, 1], overlay(proc, occ, cmap="inferno"), "Occlusion sensitivity")
    _ax(axs[1, 2], overlay(proc, combined(primary, second)), f"Runner-up evidence: {CLASS_NAMES[second]}")
    fig.suptitle("Grad-CAM summary sheet. Heat-maps show where the network's evidence is concentrated; they are not proof of clinical reasoning.", fontsize=11)
    fig.tight_layout()
    _save(fig, fig_path("09_summary_sheet.png"), show)

    # ---- tables, json, zip ---------------------------------------------------------------------------
    summary = dict(image=image_path, true_label=true_label, predicted=pred, predicted_name=CLASS_NAMES[pred],
                   probabilities={CLASS_NAMES[i]: float(p) for i, p in enumerate(probs)}, runner_up=second,
                   gate_weight_on_convnext=gate, primary_method=primary, best_faithfulness_method=best_m,
                   occlusion_base_probability=base_p, figures=[os.path.relpath(f, out) for f in files])
    with open(os.path.join(out, "summary.json"), "w") as f:
        import json
        json.dump(summary, f, indent=2, default=float)
    zp = os.path.join(out_dir, f"{stem}_gradcam_all.zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(out):
            for fn in fs:
                z.write(os.path.join(root, fn), os.path.relpath(os.path.join(root, fn), out_dir))
    print("Saved everything to:", out, "\nZip:", zp)
    return dict(out=out, summary=summary, focus=stats, faithfulness=faith, zip=zp)
