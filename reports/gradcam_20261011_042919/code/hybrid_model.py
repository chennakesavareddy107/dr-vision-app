"""ConvNeXt V2 + Swin Transformer hybrid with learned feature fusion (timm backbones)."""
import re
import timm
import torch
import torch.nn as nn

CNN_CANDIDATES = {
    "tiny": ["convnextv2_tiny.fcmae_ft_in22k_in1k", "convnextv2_tiny.fcmae_ft_in1k"],
    "base": ["convnextv2_base.fcmae_ft_in22k_in1k", "convnextv2_base.fcmae_ft_in1k"],
    "large": ["convnextv2_large.fcmae_ft_in22k_in1k", "convnextv2_large.fcmae_ft_in1k"],
}
SWIN_224 = {
    "tiny": ["swin_tiny_patch4_window7_224.ms_in22k_ft_in1k", "swin_tiny_patch4_window7_224.ms_in1k"],
    "small": ["swin_small_patch4_window7_224.ms_in22k_ft_in1k", "swin_small_patch4_window7_224.ms_in1k"],
    "base": ["swin_base_patch4_window7_224.ms_in22k_ft_in1k", "swin_base_patch4_window7_224.ms_in1k"],
}
SWIN_BASE_384 = ["swin_base_patch4_window12_384.ms_in22k_ft_in1k", "swin_base_patch4_window12_384.ms_in1k"]


def resolve_model_name(cands):
    """Return the first candidate that really exists (with pretrained weights) in the installed timm."""
    for c in cands:
        if c in timm.list_models(c, pretrained=True):
            return c
    for c in cands:  # any pretrained tag of the same architecture
        found = timm.list_models(c.split(".")[0] + ".*", pretrained=True)
        if found:
            return found[0]
    raise RuntimeError(f"None of {cands} exist in timm {timm.__version__}")


def pick_window(img):
    for w in (7, 8, 6, 12, 9, 10, 5, 4):
        if img % 32 == 0 and all((img // s) % w == 0 for s in (4, 8, 16, 32)):
            return w
    raise ValueError(f"image size {img} incompatible with Swin windows; use a multiple of 32 such as 224/384/448/512")


def swin_spec(size, img):
    if size == "base" and img == 384:
        return resolve_model_name(SWIN_BASE_384), {}
    name = resolve_model_name(SWIN_224[size])
    return name, ({} if img == 224 else dict(img_size=img, window_size=pick_window(img)))


# ----------------------------------------------------------------------------- stage helpers
_STAGE_RE = re.compile(r"(?:stages|layers)\.(\d+)\.")


def _trainable(name, n_stages, stage):
    """stage 1: nothing; stage 2: last backbone stage + final norm; stage 3: everything except stem/first stage."""
    m = _STAGE_RE.match(name)
    idx = int(m.group(1)) if m else None
    early = name.startswith(("stem", "patch_embed", "absolute_pos_embed"))
    if stage <= 1: return False
    if stage == 2: return (idx == n_stages - 1) or (idx is None and not early)
    return (idx is not None and idx >= 1) or (idx is None and not early)


class _Branch(nn.Module):
    def __init__(self, name, pretrained, drop_path, grad_ckpt, **kw):
        super().__init__()
        self.model_name = name
        self.backbone = timm.create_model(name, pretrained=pretrained, num_classes=0, drop_path_rate=drop_path, **kw)
        self.feat_dim = self.backbone.num_features
        if grad_ckpt: self.backbone.set_grad_checkpointing(True)
        idxs = [int(_STAGE_RE.match(n).group(1)) for n, _ in self.backbone.named_parameters() if _STAGE_RE.match(n)]
        self.n_stages = max(idxs) + 1

    def set_stage(self, stage):
        for n, p in self.backbone.named_parameters():
            p.requires_grad = _trainable(n, self.n_stages, stage)

    def forward(self, x): return self.backbone(x)


class ConvNeXtV2Branch(_Branch): pass
class SwinTransformerBranch(_Branch): pass


class HybridFeatureFusion(nn.Module):
    """concat | gated | attention fusion of two d-dimensional feature vectors."""
    def __init__(self, d, mode="gated"):
        super().__init__()
        self.mode, self.last_gate = mode, None
        if mode == "concat":
            self.mix = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d), nn.GELU())
        elif mode == "gated":
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d), nn.Sigmoid())
            self.norm = nn.LayerNorm(d)
        elif mode == "attention":
            self.q = nn.Parameter(torch.zeros(1, 1, d)); nn.init.trunc_normal_(self.q, std=0.02)
            self.attn = nn.MultiheadAttention(d, num_heads=8, batch_first=True)
            self.norm = nn.LayerNorm(d)
        else:
            raise ValueError(mode)

    def forward(self, c, t):
        if self.mode == "concat":
            return self.mix(torch.cat([c, t], 1))
        if self.mode == "gated":
            g = self.gate(torch.cat([c, t], 1))
            self.last_gate = g.detach().float().mean()      # mean weight on the CNN branch (diagnostic)
            return self.norm(g * c + (1 - g) * t)
        tok = torch.stack([c, t], 1)
        out, w = self.attn(self.q.expand(c.shape[0], -1, -1), tok, tok)
        self.last_gate = w.detach().float()[:, 0, 0].mean()
        return self.norm(out.squeeze(1) + 0.5 * (c + t))


def _proj(i, o): return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU())


class HybridDRClassifier(nn.Module):
    """mode: 'hybrid' | 'convnext_only' | 'swin_only'. Returns (class_logits, ordinal_logits)."""
    def __init__(self, mode="hybrid", cnn_name=None, swin_name=None, swin_kwargs=None, pretrained=True,
                 proj_dim=512, fusion="gated", dropout=0.4, num_classes=5, grad_ckpt=False, drop_path=0.1):
        super().__init__()
        self.mode = mode
        self.cnn = ConvNeXtV2Branch(cnn_name, pretrained, drop_path, grad_ckpt) if mode in ("hybrid", "convnext_only") else None
        self.swin = SwinTransformerBranch(swin_name, pretrained, drop_path, grad_ckpt, **(swin_kwargs or {})) if mode in ("hybrid", "swin_only") else None
        self.cnn_proj = _proj(self.cnn.feat_dim, proj_dim) if self.cnn else None
        self.swin_proj = _proj(self.swin.feat_dim, proj_dim) if self.swin else None
        self.fusion = HybridFeatureFusion(proj_dim, fusion) if mode == "hybrid" else None
        self.head = nn.Sequential(nn.Linear(proj_dim, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout))
        self.classifier = nn.Linear(512, num_classes)
        self.ordinal = nn.Linear(512, num_classes - 1)

    def forward(self, x):
        c = self.cnn_proj(self.cnn(x)) if self.cnn else None
        t = self.swin_proj(self.swin(x)) if self.swin else None
        f = self.fusion(c, t) if self.mode == "hybrid" else (c if c is not None else t)
        h = self.head(f)
        return self.classifier(h), self.ordinal(h)

    def set_stage(self, stage):
        for b in (self.cnn, self.swin):
            if b is not None: b.set_stage(stage)

    def backbone_param_ids(self):
        return {id(p) for b in (self.cnn, self.swin) if b is not None for p in b.backbone.parameters()}


def count_params(model):
    tot = sum(p.numel() for p in model.parameters())
    tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total=tot, trainable=tr, frozen=tot - tr)


@torch.no_grad()
def verify_model(model, img_size, device, num_classes=5):
    """Safety checks: feature dims, fusion shapes, output classes. Raises on mismatch."""
    was = model.training; model.eval(); model.to(device)
    x = torch.randn(2, 3, img_size, img_size, device=device)
    info = {}
    if model.cnn is not None:
        f = model.cnn(x); assert f.shape == (2, model.cnn.feat_dim), f.shape; info["cnn_feat"] = tuple(f.shape)
        assert model.cnn_proj(f).shape[1] == model.head[0].in_features
    if model.swin is not None:
        f = model.swin(x); assert f.shape == (2, model.swin.feat_dim), f.shape; info["swin_feat"] = tuple(f.shape)
        assert model.swin_proj(f).shape[1] == model.head[0].in_features
    logits, ordl = model(x)
    assert logits.shape == (2, num_classes) and ordl.shape == (2, num_classes - 1)
    info["logits"] = tuple(logits.shape)
    for b, n in ((model.cnn, "cnn"), (model.swin, "swin")):
        if b is not None:
            pc = b.backbone.pretrained_cfg
            info[n + "_pretrained"] = f"{b.model_name} | source={pc.get('hf_hub_id') or pc.get('url')}"
    model.train(was)
    return info


def build_model_from_cfg(cfg, pretrained=True):
    mode = cfg["model_mode"]
    swin_name, swin_kw = (None, None)
    if mode in ("hybrid", "swin_only"):
        swin_name, swin_kw = swin_spec(cfg["swin_size"], cfg["image_size"])
    cnn_name = resolve_model_name(CNN_CANDIDATES[cfg["cnn_size"]]) if mode in ("hybrid", "convnext_only") else None
    return HybridDRClassifier(mode, cnn_name, swin_name, swin_kw, pretrained, cfg["proj_dim"], cfg["fusion"],
                              cfg["dropout"], 5, cfg["grad_checkpointing"], cfg["drop_path"])
