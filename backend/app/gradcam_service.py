"""Genuine Grad-CAM explainability generator for ConvNeXt V2 and Swin branches."""
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from backend.app.config import NOTEBOOKS_DIR

# Import retina mask
import sys
if str(NOTEBOOKS_DIR.resolve()) not in sys.path:
    sys.path.insert(0, str(NOTEBOOKS_DIR.resolve()))
from preprocessing import _circle_mask

logger = logging.getLogger("dr_vision.gradcam")


def colorize(cam: np.ndarray, cmap: str = "jet") -> np.ndarray:
    """Converts 2D float [0, 1] CAM into uint8 RGB heatmap."""
    heat = (matplotlib.colormaps[cmap](cam)[..., :3] * 255).astype(np.uint8)
    return heat


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.5, cmap: str = "jet") -> np.ndarray:
    """Overlays CAM heatmap onto RGB image with smooth alpha blending."""
    heat = colorize(cam, cmap).astype(np.float32)
    # Give higher opacity to areas of strong evidence
    a = (alpha * np.clip(cam * 1.5, 0, 1))[..., None]
    out = (1.0 - a) * rgb.astype(np.float32) + a * heat
    return np.clip(out, 0, 255).astype(np.uint8)


class GradCAMService:
    """Generates genuine Grad-CAM heatmaps from the trained hybrid model."""

    def __init__(self, model, device: torch.device):
        self.model = model
        self.device = device

    def generate_gradcam(
        self,
        input_tensor: torch.Tensor,
        preprocessed_rgb: np.ndarray,
        target_class: int,
        save_dir: Path,
        original_rgb: Optional[np.ndarray] = None
    ) -> Optional[Dict[str, Path]]:
        """
        Runs backward pass to obtain genuine feature gradients at:
        - ConvNeXt V2 stage 4
        - Swin Transformer stage 4
        And blends them using the model's learned gated fusion.

        Returns dictionary of saved file paths, or None on error.
        """
        save_dir.mkdir(parents=True, exist_ok=True)

        acts = {}
        grads = {}

        def make_hook(name: str):
            def fwd(module, inp, out):
                acts[name] = out
                if out.requires_grad:
                    out.register_hook(lambda g: grads.update({name: g}))
            return fwd

        hooks = []
        try:
            # Enable gradients on model parameters for Grad-CAM
            for p in self.model.parameters():
                p.requires_grad_(True)

            self.model.eval()

            # Register forward hooks on the final stage of each branch
            if self.model.cnn is not None:
                h_cnn = self.model.cnn.backbone.stages[-1].register_forward_hook(make_hook("cnn"))
                hooks.append(h_cnn)

            if self.model.swin is not None:
                h_swin = self.model.swin.backbone.layers[-1].register_forward_hook(make_hook("swin"))
                hooks.append(h_swin)

            x = input_tensor.clone().to(self.device).requires_grad_(True)

            # Forward pass
            with torch.enable_grad():
                logits, _ = self.model(x)
                self.model.zero_grad()
                # Compute gradient with respect to target class logit
                score = logits[0, target_class]
                score.backward()

            # Retrieve gate weight
            gate = 0.5
            if getattr(self.model, "fusion", None) is not None:
                last_g = getattr(self.model.fusion, "last_gate", None)
                if last_g is not None:
                    gate = float(last_g)

            # Process activations and gradients
            img_size = preprocessed_rgb.shape[0]
            mask = _circle_mask(img_size)

            def get_branch_cam(name: str, is_nhwc: bool) -> np.ndarray:
                if name not in acts or name not in grads:
                    return np.zeros((img_size, img_size), dtype=np.float32)

                a = acts[name]
                g = grads[name]

                # Convert Swin NHWC to NCHW
                if is_nhwc and a.dim() == 4 and a.shape[1] != a.shape[-1]:
                    a = a.permute(0, 3, 1, 2)
                    g = g.permute(0, 3, 1, 2)

                # Channel weight = global average pooling of gradients
                w = g.mean(dim=(2, 3), keepdim=True)
                cam = F.relu((w * a).sum(1))[0].detach().cpu().numpy()

                # Upsample to image size
                cam_resized = cv2.resize(cam, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                # Apply retinal mask
                cam_masked = cam_resized * mask
                # Normalize [0, 1]
                vals = cam_masked[mask]
                lo, hi = vals.min(), vals.max()
                norm = (cam_masked - lo) / (hi - lo + 1e-8)
                return np.clip(norm * mask, 0, 1).astype(np.float32)

            cam_cnn = get_branch_cam("cnn", is_nhwc=False)
            cam_swin = get_branch_cam("swin", is_nhwc=True)

            # Combined gated CAM
            cam_combined = gate * cam_cnn + (1.0 - gate) * cam_swin
            cam_combined = (cam_combined - cam_combined.min()) / (cam_combined.max() - cam_combined.min() + 1e-8)
            cam_combined = np.clip(cam_combined * mask, 0, 1).astype(np.float32)

            # Generate individual maps and overlays
            results = {"gate": gate}

            # 1. ConvNeXt V2
            cnn_heat = colorize(cam_cnn)
            cnn_over = overlay(preprocessed_rgb, cam_cnn)
            p_cnn_heat = save_dir / "convnext_heatmap.png"
            p_cnn_over = save_dir / "convnext_overlay.png"
            cv2.imwrite(str(p_cnn_heat), cv2.cvtColor(cnn_heat, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(p_cnn_over), cv2.cvtColor(cnn_over, cv2.COLOR_RGB2BGR))
            results["convnext_heatmap"] = p_cnn_heat
            results["convnext_overlay"] = p_cnn_over

            # 2. Swin Transformer
            swin_heat = colorize(cam_swin)
            swin_over = overlay(preprocessed_rgb, cam_swin)
            p_swin_heat = save_dir / "swin_heatmap.png"
            p_swin_over = save_dir / "swin_overlay.png"
            cv2.imwrite(str(p_swin_heat), cv2.cvtColor(swin_heat, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(p_swin_over), cv2.cvtColor(swin_over, cv2.COLOR_RGB2BGR))
            results["swin_heatmap"] = p_swin_heat
            results["swin_overlay"] = p_swin_over

            # 3. Gated Combined
            comb_heat = colorize(cam_combined)
            comb_over = overlay(preprocessed_rgb, cam_combined)
            p_comb_heat = save_dir / "combined_heatmap.png"
            p_comb_over = save_dir / "combined_overlay.png"
            cv2.imwrite(str(p_comb_heat), cv2.cvtColor(comb_heat, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(p_comb_over), cv2.cvtColor(comb_over, cv2.COLOR_RGB2BGR))
            results["combined_heatmap"] = p_comb_heat
            results["combined_overlay"] = p_comb_over

            # 4. Multi-panel comparison figure
            fig, axs = plt.subplots(1, 4, figsize=(16, 4.2), facecolor="white")
            ref_orig = cv2.resize(original_rgb, (img_size, img_size)) if original_rgb is not None else preprocessed_rgb

            axs[0].imshow(ref_orig)
            axs[0].set_title("Original Fundus", fontsize=10)
            axs[0].axis("off")

            axs[1].imshow(preprocessed_rgb)
            axs[1].set_title("Model Input (Preprocessed)", fontsize=10)
            axs[1].axis("off")

            axs[2].imshow(comb_heat)
            axs[2].set_title(f"Grad-CAM Heatmap (Gate={gate:.2f})", fontsize=10)
            axs[2].axis("off")

            axs[3].imshow(comb_over)
            axs[3].set_title("Grad-CAM Overlay", fontsize=10)
            axs[3].axis("off")

            fig.tight_layout()
            p_comp = save_dir / "comparison.png"
            fig.savefig(str(p_comp), dpi=150, bbox_inches="tight")
            plt.close(fig)
            results["comparison"] = p_comp

            return results

        except Exception as e:
            logger.exception(f"Grad-CAM generation failed: {e}")
            return None

        finally:
            for h in hooks:
                h.remove()
            # Restore model to eval mode and freeze parameters
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(False)
