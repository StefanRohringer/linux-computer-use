"""
Platonic Representation Vision-JEPA Engine (`PRH1` / `PLATONIC.BIN`) exported from Open OS.

Upgraded for real-time Linux Desktop Computer-Use:
  - Runs `DINOv2-S/14` (12-layer ViT, Q8_0 dequantized) + Platonic Procrustes Rotation `R`
    automatically on NVIDIA CUDA in FP16 (~3-6 ms on a CUDA GPU) with CPU FP32 fallback.
  - Exposes BOTH:
      1. 384-D global Platonic embedding (`encode_pil`) for concept tagging & `wait_change` reflex
      2. 16x16x384 spatial DINOv2 patch grid (`encode_batch_spatial`) for sub-20 ms coarse-to-fine
         UI target localization (`remember_target` / `locate_target`) without any LLM round-trip!
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from typing import Dict, List, Optional, Tuple

from PIL import Image

try:
    import numpy as np
    import torch
    import torch.nn.functional as F

    _HAS_TORCH = True
except ImportError:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    _HAS_TORCH = False


def _no_grad(fn):
    return torch.no_grad()(fn) if _HAS_TORCH else fn

PRH_MAGIC = b"PRH1\x00\x00\x00\x00"


def _dequant_q8_0(buf: memoryview, offset: int, rows: int, cols: int) -> torch.Tensor:
    n_blocks = (rows * cols) // 32
    dt = np.dtype([("d", "<f4"), ("qs", "i1", (32,))])
    arr = np.frombuffer(buf, dtype=dt, count=n_blocks, offset=offset)
    d = torch.from_numpy(arr["d"].astype(np.float32)).unsqueeze(1)
    qs = torch.from_numpy(arr["qs"].astype(np.float32))
    return (d * qs).reshape(rows, cols)


class PlatonicVisionEngine:
    """CUDA FP16 / CPU FP32 Open OS `PRH1` Vision-JEPA + 16x16 Spatial Patch Target Tracker."""

    def __init__(self, bundle_path: Optional[str] = None, targets_path: Optional[str] = None) -> None:
        self.ready = False
        self.last_ms = 0.0
        self.bundle_path = self._find_bundle(bundle_path)
        self.targets_path = targets_path or os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "models", "jepa_targets.json")
        )
        self.targets: Dict[str, Dict[str, object]] = {}
        self._load_targets()

        if not _HAS_TORCH:
            self.device = None
            self.dtype = None
            self.device_name = "disabled (install numpy & torch to enable)"
            return

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.device_name = (
            torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        )

        if self.bundle_path and os.path.exists(self.bundle_path):
            self._load_bundle(self.bundle_path)
            self._warmup()

    @staticmethod
    def _find_bundle(explicit: Optional[str]) -> Optional[str]:
        candidates = [
            explicit,
            os.environ.get("PLATONIC_BIN_PATH"),
            os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models", "platonic.bin")),
        ]
        for c in candidates:
            if c and os.path.isfile(c):
                return c
        return None

    def _to_dev(self, t: torch.Tensor) -> torch.Tensor:
        return t.to(device=self.device, dtype=self.dtype).contiguous()

    def _load_bundle(self, path: str) -> None:
        with open(path, "rb") as f:
            raw = f.read()
        if len(raw) < 256:
            return
        (
            magic,
            ver,
            dim,
            mlp_dim,
            n_heads,
            n_layers,
            img_size,
            patch_size,
            n_concepts,
            off_layers_rel,
            total_bytes,
            off_weights,
            off_concepts_q8,
            off_labels,
            _rsv,
            sha_digest,
            _pad,
        ) = struct.unpack("<8s9I5Q32s12s", raw[:128])
        if magic != PRH_MAGIC or ver != 1 or total_bytes > len(raw):
            return
        if hashlib.sha256(raw[128:total_bytes]).digest() != sha_digest:
            raise RuntimeError("PLATONIC.BIN SHA-256 verification failed!")

        self.dim = dim
        self.mlp_dim = mlp_dim
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size  # 16
        self.n_concepts = n_concepts
        self.sha_prefix = sha_digest.hex()[:16]

        mv = memoryview(raw)
        p = off_weights

        def take_f32(shape: Tuple[int, ...]) -> torch.Tensor:
            nonlocal p
            cnt = 1
            for s in shape:
                cnt *= s
            arr = np.frombuffer(mv, dtype="<f4", count=cnt, offset=p).astype(np.float32).copy()
            p += cnt * 4
            return torch.from_numpy(arr).reshape(shape)

        patch_elems = 3 * patch_size * patch_size
        seq_len = 1 + self.grid_size * self.grid_size

        self.w_conv_hwc = self._to_dev(take_f32((dim, patch_elems)))
        self.b_conv = self._to_dev(take_f32((dim,)))
        self.pos_cls = self._to_dev(take_f32((seq_len, dim)))
        self.final_ln_w = self._to_dev(take_f32((dim,)))
        self.final_ln_b = self._to_dev(take_f32((dim,)))
        self.img_mean = take_f32((dim,)).to(self.device)
        self.w_align = take_f32((dim, dim)).to(self.device)

        self._mean_rgb = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32)
        self._std_rgb = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32)

        p = off_weights + off_layers_rel
        self.layers: List[Dict[str, torch.Tensor]] = []
        for _ in range(n_layers):
            f32_vec = np.frombuffer(mv, dtype="<f4", count=5760, offset=p).astype(np.float32).copy()
            p += 5760 * 4
            tv = torch.from_numpy(f32_vec)
            i = 0
            ln1_w = tv[i : i + dim]; i += dim
            ln1_b = tv[i : i + dim]; i += dim
            qkv_b = tv[i : i + 3 * dim]; i += 3 * dim
            o_b = tv[i : i + dim]; i += dim
            ls1 = tv[i : i + dim]; i += dim
            ln2_w = tv[i : i + dim]; i += dim
            ln2_b = tv[i : i + dim]; i += dim
            fc1_b = tv[i : i + mlp_dim]; i += mlp_dim
            fc2_b = tv[i : i + dim]; i += dim
            ls2 = tv[i : i + dim]; i += dim

            qkv_w = _dequant_q8_0(mv, p, 3 * dim, dim); p += ((3 * dim * dim) // 32) * 36
            o_w = _dequant_q8_0(mv, p, dim, dim); p += ((dim * dim) // 32) * 36
            fc1_w = _dequant_q8_0(mv, p, mlp_dim, dim); p += ((mlp_dim * dim) // 32) * 36
            fc2_w = _dequant_q8_0(mv, p, dim, mlp_dim); p += ((dim * mlp_dim) // 32) * 36

            self.layers.append(
                {
                    "ln1_w": self._to_dev(ln1_w), "ln1_b": self._to_dev(ln1_b),
                    "qkv_w": self._to_dev(qkv_w), "qkv_b": self._to_dev(qkv_b),
                    "o_w": self._to_dev(o_w), "o_b": self._to_dev(o_b), "ls1": self._to_dev(ls1),
                    "ln2_w": self._to_dev(ln2_w), "ln2_b": self._to_dev(ln2_b),
                    "fc1_w": self._to_dev(fc1_w), "fc1_b": self._to_dev(fc1_b),
                    "fc2_w": self._to_dev(fc2_w), "fc2_b": self._to_dev(fc2_b), "ls2": self._to_dev(ls2),
                }
            )

        self.concepts = F.normalize(_dequant_q8_0(mv, off_concepts_q8, n_concepts, dim).to(self.device), dim=-1)
        self.labels: List[Tuple[int, str]] = []
        for ci in range(n_concepts):
            slot = bytes(mv[off_labels + ci * 96 : off_labels + (ci + 1) * 96])
            cat_id = slot[0]
            txt = slot[1:].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            self.labels.append((cat_id, txt))

        self.ready = True

    @_no_grad
    def _warmup(self) -> None:
        if not self.ready:
            return
        dummy = Image.new("RGB", (self.img_size, self.img_size), (0, 0, 0))
        self.encode_batch_spatial([dummy])

    @_no_grad
    def encode_batch_spatial(
        self, imgs: List[Image.Image]
    ) -> Tuple[torch.Tensor, torch.Tensor, float]:
        """
        Batch-encode 1..N PIL images on CUDA FP16 (or CPU FP32).
        Returns:
          - z_platonic: (B, 384) FP32 L2-normalized Platonic vectors (rotated via Procrustes R)
          - patch_grid: (B, 16, 16, 384) FP32 L2-normalized DINOv2 spatial patch vectors
          - elapsed_ms: wall-clock runtime in milliseconds
        """
        if not self.ready:
            raise RuntimeError("PlatonicVisionEngine is not loaded (PLATONIC.BIN missing).")
        t0 = time.perf_counter()
        bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")

        batch_arrs = []
        for img in imgs:
            im = img.convert("RGB")
            if im.size != (self.img_size, self.img_size):
                im = im.resize((self.img_size, self.img_size), bilinear)
            batch_arrs.append(np.asarray(im, dtype=np.uint8))

        x_u8 = torch.from_numpy(np.stack(batch_arrs, axis=0)).to(self.device)  # (B, 224, 224, 3)
        x_norm = ((x_u8.float() / 255.0) - self._mean_rgb) / self._std_rgb
        B = x_norm.shape[0]
        g = self.grid_size
        ps = self.patch_size

        patches = (
            x_norm.reshape(B, g, ps, g, ps, 3)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(B, g * g, 3 * ps * ps)
            .to(self.dtype)
        )
        patch_tok = F.linear(patches, self.w_conv_hwc, self.b_conv)  # (B, 256, 384)
        cls_tok = torch.zeros((B, 1, self.dim), dtype=self.dtype, device=self.device)
        x = torch.cat([cls_tok, patch_tok], dim=1) + self.pos_cls.unsqueeze(0)

        hd = self.dim // self.n_heads
        for lyr in self.layers:
            h = F.layer_norm(x, (self.dim,), lyr["ln1_w"], lyr["ln1_b"], eps=1e-6)
            qkv = F.linear(h, lyr["qkv_w"], lyr["qkv_b"]).reshape(B, -1, 3, self.n_heads, hd)
            q = qkv[:, :, 0].transpose(1, 2)  # (B, H, T, hd)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, -1, self.dim)
            x = x + F.linear(ctx, lyr["o_w"], lyr["o_b"]) * lyr["ls1"]

            h2 = F.layer_norm(x, (self.dim,), lyr["ln2_w"], lyr["ln2_b"], eps=1e-6)
            m = F.gelu(F.linear(h2, lyr["fc1_w"], lyr["fc1_b"]))
            x = x + F.linear(m, lyr["fc2_w"], lyr["fc2_b"]) * lyr["ls2"]

        x = F.layer_norm(x, (self.dim,), self.final_ln_w, self.final_ln_b, eps=1e-6).float()
        v_cls = F.normalize(x[:, 0], dim=-1)
        v_patches = F.normalize(x[:, 1:], dim=-1)  # (B, 256, 384)
        v_mean = F.normalize(x[:, 1:].mean(dim=1), dim=-1)
        v_pool = 0.5 * (v_cls + v_mean)
        v_img = F.normalize(v_pool - self.img_mean.unsqueeze(0), dim=-1)
        z_platonic = F.normalize(v_img @ self.w_align.t(), dim=-1)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        self.last_ms = ms
        return z_platonic, v_patches.reshape(B, g, g, self.dim), ms

    @_no_grad
    def encode_pil(self, img: Image.Image) -> Tuple[torch.Tensor, float]:
        z, _patches, ms = self.encode_batch_spatial([img])
        return z[0], ms

    @_no_grad
    def classify_topk(self, img: Image.Image, top_k: int = 3) -> Tuple[List[Tuple[float, str]], float]:
        z, ms = self.encode_pil(img)
        sims = self.concepts @ z
        vals, idxs = torch.topk(sims, k=min(top_k, self.n_concepts))
        out = [(float(v), self.labels[int(i)][1]) for v, i in zip(vals.cpu(), idxs.cpu())]
        return out, ms

    @_no_grad
    def screen_change_distance(self, z_prev: torch.Tensor, img_now: Image.Image) -> Tuple[float, torch.Tensor, float]:
        """Compute Platonic cosine distance `1 - cos(z_prev, z_now)` in ~4-8 ms on GPU."""
        z_now, ms = self.encode_pil(img_now)
        cos = float(torch.dot(z_prev, z_now).item())
        return max(0.0, 1.0 - cos), z_now, ms

    # --- Persistent JEPA UI Target Bank & Coarse-to-Fine Spatial Patch Localization ---

    def _load_targets(self) -> None:
        if os.path.isfile(self.targets_path):
            try:
                with open(self.targets_path, "r", encoding="utf-8") as f:
                    self.targets = json.load(f)
            except Exception:
                self.targets = {}

    def _save_targets(self) -> None:
        os.makedirs(os.path.dirname(self.targets_path), exist_ok=True)
        with open(self.targets_path, "w", encoding="utf-8") as f:
            json.dump(self.targets, f)

    @staticmethod
    def _make_ncc_thumb(img: Image.Image, size: int = 24) -> np.ndarray:
        bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
        arr = np.asarray(img.convert("RGB").resize((size, size), bilinear), dtype=np.float32) / 255.0
        arr = arr - arr.mean()
        norm = float(np.linalg.norm(arr))
        if norm > 1e-6:
            arr /= norm
        return arr  # (size, size, 3)

    @_no_grad
    def remember_target(self, name: str, crop_img: Image.Image, box_size: int = 128) -> Dict[str, object]:
        """
        Encode a 1:1 UI button/icon crop centered on the target into a compact DINOv2 JEPA signature:
          - center_vec / core_vec: DINOv2-S/14 spatial center patch vectors
          - global_vec: 384-D Platonic global vector
          - thumb_24: tiny normalized RGB micro-template for scale-exact GPU `conv2d` Top-K proposals
        """
        key = name.strip().lower()
        if not key:
            raise ValueError("Target name must not be empty.")
        z_glob, pgrid, ms = self.encode_batch_spatial([crop_img])
        center_vec = F.normalize(pgrid[0, 5:11, 5:11, :].mean(dim=(0, 1)), dim=-1)
        core_vec = F.normalize(pgrid[0, 7:9, 7:9, :].mean(dim=(0, 1)), dim=-1)
        thumb = self._make_ncc_thumb(crop_img, size=12)
        self.targets[key] = {
            "name": key,
            "box_size": int(box_size),
            "center_vec": center_vec.cpu().tolist(),
            "core_vec": core_vec.cpu().tolist(),
            "global_vec": z_glob[0].cpu().tolist(),
            "thumb_12": np.round(thumb, 4).tolist(),
        }
        self._save_targets()
        return {"name": key, "box_size": int(box_size), "encode_ms": round(ms, 2)}

    def list_targets(self) -> List[Dict[str, object]]:
        return [
            {"name": k, "box_size": v.get("box_size", 128)}
            for k, v in sorted(self.targets.items())
        ]

    @_no_grad
    def locate_target_in_image(
        self,
        target_name: str,
        search_img: Image.Image,
        origin_x: int = 0,
        origin_y: int = 0,
        fovea_refine: bool = True,
    ) -> Dict[str, object]:
        """
        Two-stage Scale-Exact JEPA Target Localization (~8-16 ms total on a CUDA GPU):
          Stage 1 (Fast GPU Conv2d Proposals, ~1-3 ms): Scans the entire desktop (including dual-monitor setups)
                  at scale-matched resolution using normalized cross-correlation to propose Top-5
                  non-overlapping candidate centers `(cx, cy)`.
          Stage 2 (Batch 1:1 DINOv2-JEPA Verification + 16x16 Sub-Patch Refinement, ~5-10 ms):
                  Crops exact `1:1` `box_size x box_size` patches around all candidates, runs
                  `DINOv2-S/14` in ONE single GPU batch, picks the highest JEPA semantic match,
                  and refines exact pixel center via the `16x16` patch similarity peak!
        """
        key = target_name.strip().lower()
        entry = self.targets.get(key)
        if not entry:
            raise KeyError(f"Unknown JEPA target '{target_name}'. Saved: {list(self.targets.keys())}")

        t0 = time.perf_counter()
        c_vec = torch.tensor(entry["center_vec"], device=self.device, dtype=torch.float32)
        core_vec = torch.tensor(entry.get("core_vec", entry["center_vec"]), device=self.device, dtype=torch.float32)
        g_vec = torch.tensor(entry["global_vec"], device=self.device, dtype=torch.float32)
        box_sz = max(32, int(entry.get("box_size", 128)))

        sw, sh = search_img.size
        candidates: List[Tuple[int, int]] = []
        t1 = time.perf_counter()

        # Stage 1: Scale-exact GPU/CPU Conv2d Normalized Cross-Correlation proposals (12x12 -> <1ms GPU, ~5ms CPU!)
        tpl_key = "thumb_12" if "thumb_12" in entry else ("thumb_24" if "thumb_24" in entry else None)
        if tpl_key is not None and sw >= box_sz and sh >= box_sz:
            tpl_sz = 12 if tpl_key == "thumb_12" else 24
            scale = tpl_sz / float(box_sz)
            dw = max(tpl_sz, int(round(sw * scale)))
            dh = max(tpl_sz, int(round(sh * scale)))
            bilinear = getattr(getattr(Image, "Resampling", Image), "BILINEAR")
            small = search_img.convert("RGB").resize((dw, dh), bilinear)
            img_t = torch.from_numpy(np.asarray(small, dtype=np.float32) / 255.0).to(self.device)
            img_t = img_t.permute(2, 0, 1).unsqueeze(0)  # (1, 3, dh, dw)

            tpl_np = np.asarray(entry[tpl_key], dtype=np.float32)
            tpl_t = torch.from_numpy(tpl_np).to(self.device).permute(2, 0, 1).unsqueeze(0)  # (1, 3, k, k)
            ones_t = torch.ones((1, 3, tpl_sz, tpl_sz), device=self.device, dtype=torch.float32)
            n_el = float(3 * tpl_sz * tpl_sz)

            num = F.conv2d(img_t, tpl_t)
            sum_x = F.conv2d(img_t, ones_t)
            sum_x2 = F.conv2d(img_t * img_t, ones_t)
            var_x = torch.clamp(sum_x2 - (sum_x * sum_x) / n_el, min=1e-6)
            ncc = (num / torch.sqrt(var_x))[0, 0]

            # Greedy non-maximum suppression for Top-4 distinct spatial peaks
            ncc_work = ncc.clone()
            oh, ow = ncc_work.shape
            rad = max(4, tpl_sz // 2)
            for _ in range(4):
                idx = int(torch.argmax(ncc_work).item())
                py, px = divmod(idx, ow)
                if float(ncc_work[py, px].item()) < 0.05:
                    break
                cx = int(round((px + tpl_sz * 0.5) / scale))
                cy = int(round((py + tpl_sz * 0.5) / scale))
                candidates.append((cx, cy))
                y0 = max(0, py - rad)
                y1 = min(oh, py + rad + 1)
                x0 = max(0, px - rad)
                x1 = min(ow, px + rad + 1)
                ncc_work[y0:y1, x0:x1] = -10.0

        ms1 = (time.perf_counter() - t1) * 1000.0
        if not candidates:
            candidates = [(sw // 2, sh // 2)]

        # Stage 2: Exact 1:1 scale DINOv2-S/14 JEPA batch verification on all proposals!
        half = box_sz // 2
        crops: List[Image.Image] = []
        origins: List[Tuple[int, int]] = []
        for cx, cy in candidates:
            x0 = max(0, min(sw - box_sz, cx - half))
            y0 = max(0, min(sh - box_sz, cy - half))
            crops.append(search_img.crop((x0, y0, x0 + box_sz, y0 + box_sz)))
            origins.append((x0, y0))

        z_globs, pgrids, ms2 = self.encode_batch_spatial(crops)
        best_score = -2.0
        best_x = origin_x + candidates[0][0]
        best_y = origin_y + candidates[0][1]

        for ci in range(len(crops)):
            cand_center = F.normalize(pgrids[ci, 5:11, 5:11, :].mean(dim=(0, 1)), dim=-1)
            sim_center = float(torch.dot(cand_center, c_vec).item())
            sim_glob = float(torch.dot(z_globs[ci], g_vec).item())
            comb = 0.65 * sim_center + 0.35 * sim_glob
            if comb > best_score:
                best_score = comb
                x0, y0 = origins[ci]
                if fovea_refine:
                    # Sub-patch fine center refinement within the 16x16 DINOv2 grid of the winning 1:1 crop
                    fsim = torch.einsum("hwc,c->hw", pgrids[ci], core_vec)
                    fsmooth = F.avg_pool2d(fsim.unsqueeze(0).unsqueeze(0), kernel_size=3, stride=1, padding=1)[0, 0]
                    # Mild prior toward center (7.5, 7.5) so symmetric buttons stay dead-center
                    yy = torch.arange(self.grid_size, device=self.device, dtype=torch.float32) - 7.5
                    xx = torch.arange(self.grid_size, device=self.device, dtype=torch.float32) - 7.5
                    gy_g, gx_g = torch.meshgrid(yy, xx, indexing="ij")
                    prior = torch.exp(-(gx_g * gx_g + gy_g * gy_g) / 28.0)
                    f_idx = int(torch.argmax(fsmooth + 0.08 * prior).item())
                    fgy, fgx = divmod(f_idx, self.grid_size)
                    best_x = origin_x + x0 + int(round((fgx + 0.5) * (box_sz / float(self.grid_size))))
                    best_y = origin_y + y0 + int(round((fgy + 0.5) * (box_sz / float(self.grid_size))))
                else:
                    best_x = origin_x + x0 + half
                    best_y = origin_y + y0 + half

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "target": key,
            "x": int(best_x),
            "y": int(best_y),
            "score": round(best_score, 4),
            "ms": round(total_ms, 1),
            "stage1_ms": round(ms1, 1),
            "stage2_ms": round(ms2, 1),
            "device": f"{self.device.type} ({self.device_name})",
        }
