"""Fast pure-NumPy renderer projecting 239 curved CP-L5325-Omega taxels to (H, W, 3) uint8 images.

Designed for native LeRobot dataset recording (`observation.images.*`), Rerun (`--display_data=true`),
and vision-based manipulation policies (ACT, Diffusion Policy, SmolVLA, Pi0) with <0.2 ms latency.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from paxini_gripper.tactile_geometry import TaxelGeometry, load_default_taxel_geometry

TactileImageEncoding = Literal["rgb_force", "heatmap"]

# Compact 5-stop perceptual heatmap LUT (black -> navy -> magenta -> orange -> yellow-white)
_HEATMAP_STOPS_X = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
_HEATMAP_STOPS_RGB = np.array(
    [
        [8.0, 10.0, 24.0],
        [62.0, 26.0, 128.0],
        [185.0, 48.0, 118.0],
        [244.0, 132.0, 32.0],
        [255.0, 248.0, 180.0],
    ],
    dtype=np.float32,
)


class TactileImageRenderer:
    """Precomputes a Gaussian splatting matrix mapping (N_taxels, 3) -> (H, W, 3) uint8."""

    def __init__(
        self,
        height: int = 128,
        width: int = 64,
        *,
        encoding: TactileImageEncoding = "rgb_force",
        max_force_n: float = 0.5,
        sigma_mm: float = 1.5,
        geometry: TaxelGeometry | None = None,
    ) -> None:
        if height <= 0 or width <= 0:
            raise ValueError(f"Tactile image dimensions must be positive, got ({height}, {width}).")
        if max_force_n <= 0.0:
            raise ValueError(f"max_force_n must be > 0, got {max_force_n}.")
        if encoding not in ("rgb_force", "heatmap"):
            raise ValueError(f"Unsupported tactile image encoding {encoding!r}.")

        self.height = int(height)
        self.width = int(width)
        self.encoding: TactileImageEncoding = encoding
        self.max_force_n = float(max_force_n)
        self.sigma_m = max(1e-4, float(sigma_mm) / 1000.0)

        self._geom = geometry if geometry is not None else load_default_taxel_geometry()
        self._n_taxels: int = self._geom.num_taxels if self._geom is not None else 239
        self._weights: np.ndarray = self._build_splat_matrix()
        self._heatmap_lut: np.ndarray = self._build_heatmap_lut()

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, 3)

    def _build_splat_matrix(self) -> np.ndarray:
        """Build (H * W, N) float32 normalized Gaussian interpolation matrix in sensor (X_s, Y_s)."""
        if self._geom is not None:
            pts = self._geom.positions_m
            xs = pts[:, 0].astype(np.float64)
            ys = pts[:, 1].astype(np.float64)
        else:
            # Fallback regular grid if .npz asset is unavailable
            rows = 24
            cols = 10
            yy, xx = np.meshgrid(
                np.linspace(-0.025, 0.025, rows),
                np.linspace(-0.012, 0.012, cols),
                indexing="ij",
            )
            xs = xx.ravel()[: self._n_taxels]
            ys = yy.ravel()[: self._n_taxels]

        pad_x = max(0.002, 0.06 * float(xs.max() - xs.min()))
        pad_y = max(0.002, 0.06 * float(ys.max() - ys.min()))

        # Top row (row=0) = +Y_s (fingertip); left col (col=0) = -X_s
        grid_x = np.linspace(float(xs.min()) - pad_x, float(xs.max()) + pad_x, self.width)
        grid_y = np.linspace(float(ys.max()) + pad_y, float(ys.min()) - pad_y, self.height)
        gx, gy = np.meshgrid(grid_x, grid_y)  # (H, W)
        px = gx.ravel()[:, None]  # (HW, 1)
        py = gy.ravel()[:, None]  # (HW, 1)

        d2 = (px - xs[None, :]) ** 2 + (py - ys[None, :]) ** 2
        inv_2s2 = 1.0 / (2.0 * self.sigma_m * self.sigma_m)
        W = np.exp(-d2 * inv_2s2)

        # Mask out pixels far outside the physical pad silhouette
        max_w = W.max(axis=1, keepdims=True)
        W_sum = W.sum(axis=1, keepdims=True)
        # Preserve local peak amplitude smoothly while keeping off-pad border dark
        denom = np.maximum(W_sum, 1e-6)
        envelope = np.clip(max_w / 0.15, 0.0, 1.0)
        W = (W / denom) * envelope
        return W.astype(np.float32)

    @staticmethod
    def _build_heatmap_lut() -> np.ndarray:
        t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
        lut = np.zeros((256, 3), dtype=np.uint8)
        for ch in range(3):
            lut[:, ch] = np.clip(
                np.round(np.interp(t, _HEATMAP_STOPS_X, _HEATMAP_STOPS_RGB[:, ch])),
                0,
                255,
            ).astype(np.uint8)
        return lut

    def render(self, taxels_n: np.ndarray) -> np.ndarray:
        """Render a (N, 3) taxel force array (N) into an (H, W, 3) uint8 RGB image."""
        arr = np.asarray(taxels_n, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim != 2 or arr.shape != (self._n_taxels, 3):
            if self.encoding == "rgb_force":
                img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                img[:, :, 0] = 128
                img[:, :, 1] = 128
                return img
            return np.full((self.height, self.width, 3), self._heatmap_lut[0], dtype=np.uint8)

        # Fast BLAS matrix multiply: (H*W, N) @ (N, 3) -> (H, W, 3)
        field = (self._weights @ arr).reshape(self.height, self.width, 3)

        if self.encoding == "heatmap":
            fz = np.maximum(0.0, field[:, :, 2])
            idx = np.clip(np.round((fz / self.max_force_n) * 255.0), 0, 255).astype(np.uint8)
            return self._heatmap_lut[idx]

        # "rgb_force": R=Fx (centered at 128), G=Fy (centered at 128), B=Fz ([0..255])
        scale = 1.0 / self.max_force_n
        img = np.empty((self.height, self.width, 3), dtype=np.uint8)
        fx_u8 = np.clip(np.round((field[:, :, 0] * scale) * 127.0 + 128.0), 0, 255)
        fy_u8 = np.clip(np.round((field[:, :, 1] * scale) * 127.0 + 128.0), 0, 255)
        fz_u8 = np.clip(np.round((np.maximum(0.0, field[:, :, 2]) * scale) * 255.0), 0, 255)
        img[:, :, 0] = fx_u8.astype(np.uint8)
        img[:, :, 1] = fy_u8.astype(np.uint8)
        img[:, :, 2] = fz_u8.astype(np.uint8)
        return img
