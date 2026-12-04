from collections import defaultdict
import math
import os
import pickle

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data_reading.clusterDataset import ConditionalClusterDataset
from data_reading.read_data_2D import make_cygno_collate_fn


# =====================================================================
# 1. DEVICE & DATALOADER UTILITIES
# =====================================================================

def _resolve_device(device=None):
    if device is None or str(device).lower() in ("none", "auto", ""):
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def build_dataloader(
    inputfile,
    batch_size=32,
    n_clusters=32,
    shuffle=True,
    is_test=False,
    num_workers=0,
):
    dataset = ConditionalClusterDataset(
        pkl_file=inputfile, n_clusters=n_clusters, is_test=is_test
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        collate_fn=make_cygno_collate_fn(dataset),
    )
    return dataset, loader


def _compute_condition_stats(dataset, loader=None):
    if isinstance(dataset, str):
        if loader is not None and hasattr(loader, "dataset"):
            dataset = loader.dataset
        else:
            with open(dataset, "rb") as f:
                payload = pickle.load(f)
            sim_keys = np.asarray(list(payload["sim"].keys()), dtype=np.float32)
            data_keys = np.asarray(list(payload["data"].keys()), dtype=np.float32)
            return (
                sim_keys.mean(axis=0),
                np.maximum(sim_keys.std(axis=0), 1e-6),
                data_keys.mean(axis=0),
                np.maximum(data_keys.std(axis=0), 1e-6),
            )

    if hasattr(dataset, "sim_dict"):
        sim_keys = np.asarray(list(dataset.sim_dict.keys()), dtype=np.float32)
    else:
        sim_keys = np.asarray(
            [k for keys in dataset.sim_keys_by_z.values() for k in keys],
            dtype=np.float32,
        )

    if hasattr(dataset, "data_dict"):
        data_keys = np.asarray(list(dataset.data_dict.keys()), dtype=np.float32)
    else:
        data_keys = np.asarray(
            [k for keys in dataset.data_keys_by_z.values() for k in keys],
            dtype=np.float32,
        )

    sim_mean = sim_keys.mean(axis=0)
    sim_std = np.maximum(sim_keys.std(axis=0), 1e-6)
    data_mean = data_keys.mean(axis=0)
    data_std = np.maximum(data_keys.std(axis=0), 1e-6)
    return sim_mean, sim_std, data_mean, data_std


def _resolve_dataset_and_loader(
    dataset,
    loader,
    device=None,
    file_arg=None,
    batch_size=32,
    n_clusters=32,
    is_test=False,
):
    if isinstance(dataset, str):
        inputfile = dataset
        if isinstance(loader, str):
            if loader.startswith(("cpu", "mps", "cuda")):
                device = loader
            else:
                file_arg = loader
        dataset, loader = build_dataloader(
            inputfile,
            batch_size=batch_size,
            n_clusters=n_clusters,
            shuffle=not is_test,
            is_test=is_test,
            num_workers=0,
        )
    elif loader is None:
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=not is_test,
            num_workers=0,
            pin_memory=False,
            collate_fn=make_cygno_collate_fn(dataset),
        )
    device = _resolve_device(device)
    return dataset, loader, device, file_arg


def _extract_state_dict(checkpoint_obj):
    if isinstance(checkpoint_obj, dict) and "model_state_dict" in checkpoint_obj:
        ep = checkpoint_obj.get("epoch", "?")
        print(f"===> Rilevato checkpoint completo. Estraggo 'model_state_dict' (epoca {ep}).")
        return checkpoint_obj["model_state_dict"]
    return checkpoint_obj


# =====================================================================
# 2. PHYSICAL SCALARS, PROFILES & LOSS METRICS (MPS-SAFE)
# =====================================================================

_GRID_CACHE = {}
_DIAG_PROJ_CACHE = {}


def _get_coord_grid(H, W, device, dtype):
    key = (H, W, str(device), str(dtype))
    if key not in _GRID_CACHE:
        gy, gx = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing="ij",
        )
        _GRID_CACHE[key] = (gx.view(1, 1, H, W), gy.view(1, 1, H, W))
    return _GRID_CACHE[key]


def _get_diag_projections(H, W, device, dtype, num_bins=64):
    key = (H, W, num_bins, str(device), str(dtype))
    if key not in _DIAG_PROJ_CACHE:
        gy, gx = torch.meshgrid(
            torch.arange(H, dtype=torch.float32),
            torch.arange(W, dtype=torch.float32),
            indexing="ij",
        )
        # Diagonale +45 deg: x + y in [0, H + W - 2]
        d1 = ((gx + gy) * (num_bins - 1) / max(H + W - 2, 1)).round().long()
        # Diagonale -45 deg: x - y + H - 1 in [0, H + W - 2]
        d2 = (
            ((gx - gy + (H - 1)) * (num_bins - 1) / max(H + W - 2, 1))
            .round()
            .long()
        )
        P1 = torch.zeros((H * W, num_bins), dtype=torch.float32)
        P2 = torch.zeros((H * W, num_bins), dtype=torch.float32)
        idx = torch.arange(H * W)
        P1[idx, d1.reshape(-1)] = 1.0
        P2[idx, d2.reshape(-1)] = 1.0
        _DIAG_PROJ_CACHE[key] = (
            P1.to(device=device, dtype=dtype),
            P2.to(device=device, dtype=dtype),
        )
    return _DIAG_PROJ_CACHE[key]


def compute_centroids(imgs, noise_threshold=1.5):
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    _, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)

    imgs_pos = F.relu(imgs)
    soft_mask = torch.sigmoid((imgs_pos - noise_threshold) * 5.0)
    core = imgs_pos * soft_mask
    norm = core.sum(dim=(-1, -2), keepdim=True) + 1e-8
    w = core / norm

    x_mean = (w * gx).sum(dim=(-1, -2)).squeeze(-1)
    y_mean = (w * gy).sum(dim=(-1, -2)).squeeze(-1)
    return torch.stack([x_mean, y_mean], dim=-1)


def compute_physical_scalars_from_image(imgs, noise_threshold=1.5):
    """
    Restituisce 8 osservabili fisiche differenziabili [M, 8]:
      0: log10(integral + 1)
      1: length (2 * sqrt(lambda_max))
      2: width  (2 * sqrt(lambda_min))
      3: log10(area + 1)
      4: x_mean
      5: y_mean
      6: eccentricity (sqrt(1 - lambda_min / lambda_max))
      7: rel_peak (Top4 / integral)
    """
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    _, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)

    imgs_pos = F.relu(imgs)
    soft_mask = torch.sigmoid((imgs_pos - noise_threshold) * 5.0)
    core = imgs_pos * soft_mask

    integral = core.sum(dim=(-1, -2)).squeeze(-1)
    log_integral = torch.log10(integral + 1.0)

    area = soft_mask.sum(dim=(-1, -2)).squeeze(-1)
    log_area = torch.log10(area + 1.0)

    w = core / (core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    x_mean = (w * gx).sum(dim=(-1, -2)).squeeze(-1)
    y_mean = (w * gy).sum(dim=(-1, -2)).squeeze(-1)

    dx = gx - x_mean.view(-1, 1, 1, 1)
    dy = gy - y_mean.view(-1, 1, 1, 1)

    cxx = (w * dx * dx).sum(dim=(-1, -2)).squeeze(-1)
    cyy = (w * dy * dy).sum(dim=(-1, -2)).squeeze(-1)
    cxy = (w * dx * dy).sum(dim=(-1, -2)).squeeze(-1)

    tr = cxx + cyy
    diff = cxx - cyy
    disc = torch.sqrt(diff * diff + 4.0 * cxy * cxy + 1e-8)

    lmax = (0.5 * (tr + disc)).clamp(min=1e-6)
    lmin = (0.5 * (tr - disc)).clamp(min=1e-6)

    length = 2.0 * torch.sqrt(lmax)
    width = 2.0 * torch.sqrt(lmin)
    eccentricity = torch.sqrt((1.0 - lmin / (lmax + 1e-6)).clamp(min=1e-6))

    k_top = min(4, H * W)
    top4 = torch.topk(core.flatten(1), k=k_top, dim=1).values.sum(dim=1)
    rel_peak = top4 / (integral + 1e-8)

    return torch.stack(
        [
            log_integral,
            length,
            width,
            log_area,
            x_mean,
            y_mean,
            eccentricity,
            rel_peak,
        ],
        dim=-1,
    )


def extract_profiles_with_diagonals(imgs_norm):
    """
    Proiezioni 1D lungo X, Y e le due diagonali a +-45 deg (senza torch.diagonal per MPS).
    Input: [M, 1, H, W] -> Output: [M, W + H + 128]
    """
    M, _, H, W = imgs_norm.shape
    prof_x = imgs_norm.sum(dim=-2).squeeze(1)
    prof_y = imgs_norm.sum(dim=-1).squeeze(1)

    P1, P2 = _get_diag_projections(H, W, imgs_norm.device, imgs_norm.dtype, num_bins=64)
    flat = imgs_norm.reshape(M, H * W)
    prof_d1 = flat @ P1
    prof_d2 = flat @ P2

    return torch.cat([prof_x, prof_y, prof_d1, prof_d2], dim=-1)


def compute_radial_profile(imgs, num_bins=16, r_max=28.0):
    """
    Profilo radiale normalizzato rispetto al centroide del cluster [M, num_bins].
    """
    if imgs.ndim == 3:
        imgs = imgs.unsqueeze(1)
    M, _, H, W = imgs.shape
    gx, gy = _get_coord_grid(H, W, imgs.device, imgs.dtype)

    imgs_pos = F.relu(imgs)
    norm = imgs_pos.sum(dim=(-1, -2), keepdim=True) + 1e-8
    w = imgs_pos / norm

    xm = (w * gx).sum(dim=(-1, -2), keepdim=True)
    ym = (w * gy).sum(dim=(-1, -2), keepdim=True)
    r = torch.sqrt((gx - xm) ** 2 + (gy - ym) ** 2 + 1e-6).reshape(M, H * W, 1)

    centers = torch.linspace(
        0.0, r_max, num_bins, device=imgs.device, dtype=imgs.dtype
    ).view(1, 1, num_bins)
    bin_w = r_max / max(num_bins - 1, 1)
    weights = torch.exp(-0.5 * ((r - centers) / (0.75 * bin_w)) ** 2)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-8)

    w_flat = w.reshape(M, 1, H * W)
    radial = torch.bmm(w_flat, weights).squeeze(1)
    return radial


def compute_mmd_loss(x, y, sigmas=(0.01, 0.05, 0.1, 0.5)):
    """
    MMD multi-scala via matmul (supporta [N, D] e [B, N, D], sicuro su MPS).
    """
    x_sq = (x * x).sum(dim=-1, keepdim=True)
    y_sq = (y * y).sum(dim=-1, keepdim=True)

    dist_xx = (
        x_sq + x_sq.transpose(-1, -2) - 2.0 * torch.matmul(x, x.transpose(-1, -2))
    ).clamp(min=0.0)
    dist_yy = (
        y_sq + y_sq.transpose(-1, -2) - 2.0 * torch.matmul(y, y.transpose(-1, -2))
    ).clamp(min=0.0)
    dist_xy = (
        x_sq + y_sq.transpose(-1, -2) - 2.0 * torch.matmul(x, y.transpose(-1, -2))
    ).clamp(min=0.0)

    mmd = 0.0
    for s in sigmas:
        gamma = 1.0 / (2.0 * (s * s))
        k_xx = torch.exp(-gamma * dist_xx).mean(dim=(-2, -1))
        k_yy = torch.exp(-gamma * dist_yy).mean(dim=(-2, -1))
        k_xy = torch.exp(-gamma * dist_xy).mean(dim=(-2, -1))
        mmd = mmd + (k_xx + k_yy - 2.0 * k_xy).mean()
    return mmd / len(sigmas)


def wasserstein_1d_loss(pred_vec, target_vec, mode="l1"):
    """
    Distanza Wasserstein 1D lungo l'ultima dimensione (indici ordinati su CPU per evitare hang MPS).
    """
    p_idx = torch.argsort(pred_vec.detach().cpu(), dim=-1).to(pred_vec.device)
    t_idx = torch.argsort(target_vec.detach().cpu(), dim=-1).to(target_vec.device)
    p_s = torch.gather(pred_vec, -1, p_idx)
    t_s = torch.gather(target_vec, -1, t_idx)
    loss_fn = F.mse_loss if mode == "mse" else F.l1_loss
    return loss_fn(p_s, t_s)


# =====================================================================
# 3. CONDITION ENCODER & LOCAL DETECTOR TRANSPORT MODEL (v3.2)
# =====================================================================

class ConditionEncoder(nn.Module):
    """
    Codifica separatamente:
      - z (coordinata di drift condivisa) -> h_z
      - parametri SIM (alpha, lambda)     -> h_sim
      - parametri DATA (P, T, H)          -> h_data
    con standardizzazione salvata nei buffer del checkpoint.
    """

    def __init__(self, sim_dim=3, data_dim=4, emb_dim=64):
        super().__init__()
        self.sim_dim = sim_dim
        self.data_dim = data_dim
        self.emb_dim = emb_dim

        self.register_buffer("sim_mean", torch.zeros(1, sim_dim))
        self.register_buffer("sim_std", torch.ones(1, sim_dim))
        self.register_buffer("data_mean", torch.zeros(1, data_dim))
        self.register_buffer("data_std", torch.ones(1, data_dim))

        self.z_net = nn.Sequential(
            nn.Linear(1, emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )
        self.sim_net = nn.Sequential(
            nn.Linear(max(sim_dim - 1, 1), emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )
        self.data_net = nn.Sequential(
            nn.Linear(max(data_dim - 1, 1), emb_dim),
            nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
            nn.SiLU(),
        )

    def set_normalization(self, sim_mean, sim_std, data_mean, data_std):
        device = self.sim_mean.device
        dtype = self.sim_mean.dtype
        self.sim_mean.copy_(
            torch.as_tensor(sim_mean, device=device, dtype=dtype).view(1, -1)
        )
        self.sim_std.copy_(
            torch.as_tensor(sim_std, device=device, dtype=dtype)
            .clamp(min=1e-6)
            .view(1, -1)
        )
        self.data_mean.copy_(
            torch.as_tensor(data_mean, device=device, dtype=dtype).view(1, -1)
        )
        self.data_std.copy_(
            torch.as_tensor(data_std, device=device, dtype=dtype)
            .clamp(min=1e-6)
            .view(1, -1)
        )

    def encode_sim(self, sim_cond):
        s_norm = (sim_cond - self.sim_mean) / self.sim_std
        h_z = self.z_net(s_norm[:, 0:1])
        h_sim = self.sim_net(s_norm[:, 1:])
        return h_z, h_sim

    def forward(self, sim_cond, data_cond):
        h_z, h_sim = self.encode_sim(sim_cond)
        if data_cond.shape[-1] == self.data_dim:
            d_norm = (data_cond - self.data_mean) / self.data_std
            h_data = self.data_net(d_norm[:, 1:])
        else:
            # Fallback sicuro se chiamato con data_cond == sim_cond (identità)
            h_data = h_sim
        return h_z, h_sim, h_data


class LocalDetectorTransportModel(nn.Module):
    """
    Operatore locale di trasporto fisico v3.2 (ordine gamma -> PSF -> gain):
      1. Compattezza non-lineare gamma (normalizzata al picco, flusso conservato > 1.5 ADU)
         con dispersione stocastica per-cluster (regola Width e core).
      2. PSF anisotropa locale con blend convesso (1 - alpha)*delta + alpha*G(sigma_par, sigma_perp, theta)
         applicata dopo gamma (allunga Length senza essere schiacciata da gamma > 1).
      3. Guadagno positivo ampio [0.061, 16.4] + saturazione locale GEM dipendente da I(x, y).
    """

    def __init__(
        self,
        kernel_size=13,
        cond_dim=64,
        sim_dim=3,
        data_dim=4,
    ):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size deve essere dispari"
        self.kernel_size = kernel_size
        self.pad = kernel_size // 2
        self.cond_dim = cond_dim

        self.cond_encoder = ConditionEncoder(
            sim_dim=sim_dim, data_dim=data_dim, emb_dim=cond_dim
        )

        # Parametri medi per condizione (6):
        # [0: raw_gain, 1: raw_alpha_psf, 2: raw_s_par, 3: raw_s_perp, 4: raw_gamma, 5: raw_sat]
        self.mean_net = nn.Sequential(
            nn.Linear(3 * cond_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )

        # Dispersione stocastica per singolo cluster (4):
        # [0: std_log_gain (<=0.04), 1: std_alpha_psf, 2: std_s_par, 3: std_gamma]
        self.std_net = nn.Sequential(
            nn.Linear(3 * cond_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

        self._init_psf_buffers(kernel_size, device=torch.device("cpu"))

        # Inizializzazione vicina all'identità con gradienti vivi
        nn.init.zeros_(self.mean_net[-1].weight)
        nn.init.zeros_(self.mean_net[-1].bias)
        nn.init.zeros_(self.std_net[-1].weight)
        nn.init.zeros_(self.std_net[-1].bias)

    def _init_psf_buffers(self, kernel_size, device):
        pad = kernel_size // 2
        ax = torch.arange(kernel_size, dtype=torch.float32, device=device) - pad
        gy, gx = torch.meshgrid(ax, ax, indexing="ij")
        delta = torch.zeros(
            (1, 1, kernel_size, kernel_size), dtype=torch.float32, device=device
        )
        delta[0, 0, pad, pad] = 1.0
        self.register_buffer("grid_x", gx.view(1, 1, kernel_size, kernel_size))
        self.register_buffer("grid_y", gy.view(1, 1, kernel_size, kernel_size))
        self.register_buffer("delta_kernel", delta)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        gx_key = prefix + "grid_x"
        if gx_key in state_dict:
            expected_k = state_dict[gx_key].shape[-1]
            if expected_k != self.kernel_size:
                self.kernel_size = expected_k
                self.pad = expected_k // 2
                self._init_psf_buffers(expected_k, device=self.grid_x.device)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )

    def _build_anisotropic_psf(self, alpha_psf, sigma_par, sigma_perp, theta):
        B = alpha_psf.shape[0]
        cos_t = torch.cos(theta).view(B, 1, 1, 1)
        sin_t = torch.sin(theta).view(B, 1, 1, 1)

        xr = self.grid_x * cos_t + self.grid_y * sin_t
        yr = -self.grid_x * sin_t + self.grid_y * cos_t

        sp = sigma_par.view(B, 1, 1, 1)
        st = sigma_perp.view(B, 1, 1, 1)

        gauss = torch.exp(-0.5 * ((xr / sp) ** 2 + (yr / st) ** 2))
        gauss = gauss / (gauss.sum(dim=(-1, -2), keepdim=True) + 1e-8)

        a = alpha_psf.view(B, 1, 1, 1)
        kernel = (1.0 - a) * self.delta_kernel + a * gauss
        return kernel

    def _convolve_per_cluster(self, img, psf_kernel, chunk_size=128):
        B, _, H, W = img.shape
        img_padded = F.pad(
            img, (self.pad, self.pad, self.pad, self.pad), mode="replicate"
        )
        K2 = self.kernel_size * self.kernel_size
        if B <= chunk_size:
            patches = F.unfold(img_padded, kernel_size=self.kernel_size)
            return F.relu(
                torch.bmm(psf_kernel.view(B, 1, K2), patches).view(B, 1, H, W)
            )
        out_chunks = []
        for i in range(0, B, chunk_size):
            j = min(i + chunk_size, B)
            p_i = F.unfold(img_padded[i:j], kernel_size=self.kernel_size)
            k_i = psf_kernel[i:j].view(j - i, 1, K2)
            out_chunks.append(F.relu(torch.bmm(k_i, p_i).view(j - i, 1, H, W)))
        return torch.cat(out_chunks, dim=0)

    def _apply_transport(self, img, h_z, h_sim, h_data, deterministic=False):
        B = img.shape[0]
        img_pos = F.relu(img)
        feat = torch.cat([h_z, h_sim, h_data], dim=-1)
        mu = self.mean_net(feat)
        std_raw = self.std_net(feat)

        if deterministic:
            eps = torch.zeros((B, 4), device=img.device, dtype=img.dtype)
            theta = torch.zeros((B, 1), device=img.device, dtype=img.dtype)
        else:
            eps = torch.randn((B, 4), device=img.device, dtype=img.dtype)
            theta = (
                torch.rand((B, 1), device=img.device, dtype=img.dtype) * math.pi
            )

        # Dispersioni per singolo cluster:
        # - guadagno strettissimo (evita smearing su log10(Integral))
        # - forma (gamma + PSF) libera di riprodurre l'IQR di Width e Length
        std_log_gain = 0.04 * torch.sigmoid(std_raw[:, 0:1] - 2.0)
        std_alpha = 1.50 * torch.sigmoid(std_raw[:, 1:2] - 1.5)
        std_s_par = 1.20 * torch.sigmoid(std_raw[:, 2:3] - 1.5)
        std_gamma = 0.45 * torch.sigmoid(std_raw[:, 3:4] - 1.5)

        # 1. Prima compattezza gamma (normalizzata al picco, flusso conservato > 1.5 ADU)
        gamma = torch.exp(
            0.85 * torch.tanh(mu[:, 4:5] + std_gamma * eps[:, 3:4])
        ).view(B, 1, 1, 1)
        img_peak = img_pos.amax(dim=(-1, -2), keepdim=True).clamp(min=1e-4)
        u = img_pos / img_peak
        eps_pow = 1e-4
        base_offset = torch.pow(
            torch.tensor(eps_pow, device=img.device, dtype=img.dtype), gamma
        )
        img_gamma = img_peak * F.relu((u + eps_pow).pow(gamma) - base_offset)

        core_mask = 0.02 + 0.98 * torch.sigmoid((img_pos - 1.5) * 5.0)
        flux_in = (img_pos * core_mask).sum(dim=(-1, -2), keepdim=True) + 1e-8
        flux_gamma = (img_gamma * core_mask).sum(dim=(-1, -2), keepdim=True) + 1e-8
        flux_ratio = torch.clamp(flux_in / flux_gamma, min=0.1, max=10.0)
        img_compact = img_gamma * flux_ratio

        # 2. Poi PSF anisotropa locale (centrosimmetrica -> zero shift centroide;
        #    allunga Length senza che gamma > 1 ne schiacci le code)
        alpha_psf = torch.sigmoid(mu[:, 1:2] - 1.5 + std_alpha * eps[:, 1:2])
        sigma_par = 0.45 + 3.05 * torch.sigmoid(
            mu[:, 2:3] + std_s_par * eps[:, 2:3]
        )
        sigma_perp = 0.25 + 1.25 * torch.sigmoid(mu[:, 3:4] - 2.0)

        psf_kernel = self._build_anisotropic_psf(
            alpha_psf, sigma_par, sigma_perp, theta
        )
        img_shaped = self._convolve_per_cluster(img_compact, psf_kernel)

        # 3. Guadagno ampio non saturato [0.061, 16.4] + saturazione locale GEM
        log_gain = 2.8 * torch.tanh(0.4 * mu[:, 0:1]) + std_log_gain * eps[:, 0:1]
        gain = torch.exp(log_gain)

        sat_alpha = (0.60 * torch.tanh(mu[:, 5:6])).view(B, 1, 1, 1)
        charge_density = img_shaped / 100.0
        sat_denom = torch.clamp(1.0 + sat_alpha * charge_density, min=0.35)
        pred = (gain.view(B, 1, 1, 1) * img_shaped) / sat_denom

        delta_h = pred - img
        return pred, delta_h, gain, psf_kernel

    def forward(
        self,
        sim_img,
        sim_cond,
        data_cond,
        sim_scalars=None,
        compute_identity=False,
    ):
        h_z, h_sim, h_data = self.cond_encoder(sim_cond, data_cond)
        pred, delta_h, gain, psf_kernel = self._apply_transport(
            sim_img, h_z, h_sim, h_data, deterministic=False
        )

        pred_identity = None
        if compute_identity:
            pred_identity, _, _, _ = self._apply_transport(
                sim_img, h_z, h_sim, h_sim, deterministic=True
            )

        return {
            "pred_images": pred,
            "pred_identity": pred_identity,
            "delta_h": delta_h,
            "gain": gain,
            "psf_kernel": psf_kernel,
            "latent": torch.cat([h_z, h_sim, h_data], dim=-1),
        }

    def forward_identity(self, sim_img, sim_cond, sim_scalars=None):
        h_z, h_sim = self.cond_encoder.encode_sim(sim_cond)
        pred_id, _, _, _ = self._apply_transport(
            sim_img, h_z, h_sim, h_sim, deterministic=True
        )
        return pred_id


# Alias per piena compatibilità con validation.py e script esterni
CygnoTransportModel = LocalDetectorTransportModel


def build_model_from_dataset(
    dataset, device, loader=None, kernel_size=13, cond_dim=64
):
    sim_mean, sim_std, data_mean, data_std = _compute_condition_stats(
        dataset, loader=loader
    )
    model = LocalDetectorTransportModel(
        kernel_size=kernel_size,
        cond_dim=cond_dim,
        sim_dim=len(sim_mean),
        data_dim=len(data_mean),
    ).to(device)
    model.cond_encoder.set_normalization(sim_mean, sim_std, data_mean, data_std)
    return model


# =====================================================================
# 4. LOSS FUNCTION & WEIGHTS
# =====================================================================

def get_loss_weights(epoch, total_epochs=50):
    """
    Pesi costanti tra le epoche: garantiscono convergenza monotona di `total`
    e salvataggio corretto del miglior checkpoint in `best_model.pt`.
    """
    return {
        "mmd_shape_1d": 200.0,
        "radial": 100.0,
        "geometry_1d": 150.0,
        "integral": 1500.0,
        "mmd_physics": 60.0,
        "centroid": 50.0,
        "shape_anchor": 5.0,
        "transport": 0.0,
        "identity": 30.0,
    }


def compute_cygno_loss(
    pred,
    delta_h,
    loss_weights,
    pred_identity=None,
    sim_images=None,
    data_images=None,
    noise_threshold=1.5,
    batch_shape=None,
):
    pred_clamped = F.relu(pred)
    data_clamped = F.relu(data_images)
    sim_clamped = F.relu(sim_images) if sim_images is not None else None

    # Maschera differenziabile coerente con la zero-suppression dei dati reali
    pred_core = pred_clamped * torch.sigmoid(
        (pred_clamped - noise_threshold) * 5.0
    )
    data_core = data_clamped * torch.sigmoid(
        (data_clamped - noise_threshold) * 5.0
    )
    sim_core = (
        sim_clamped * torch.sigmoid((sim_clamped - noise_threshold) * 5.0)
        if sim_clamped is not None
        else None
    )

    pred_n = pred_core / (pred_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    data_n = data_core / (data_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
    sim_n = (
        sim_core / (sim_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        if sim_core is not None
        else None
    )

    prof_pred = extract_profiles_with_diagonals(pred_n)
    prof_target = extract_profiles_with_diagonals(data_n)
    rad_pred = compute_radial_profile(pred_core, num_bins=16)
    rad_target = compute_radial_profile(data_core, num_bins=16)

    pred_physics_feat = compute_physical_scalars_from_image(
        pred_clamped, noise_threshold=noise_threshold
    )
    target_physics_feat = compute_physical_scalars_from_image(
        data_clamped, noise_threshold=noise_threshold
    )

    # Normalizzazione globale stabile per MMD sulle osservabili fisiche
    feat_mean = target_physics_feat.mean(dim=0, keepdim=True)
    feat_std = target_physics_feat.std(dim=0, keepdim=True) + 1e-5
    pred_feat_norm = (pred_physics_feat - feat_mean) / feat_std
    target_feat_norm = (target_physics_feat - feat_mean) / feat_std

    if batch_shape is not None:
        B, N = batch_shape
        prof_pred_g = prof_pred.view(B, N, -1)
        prof_target_g = prof_target.view(B, N, -1)
        rad_pred_g = rad_pred.view(B, N, -1)
        rad_target_g = rad_target.view(B, N, -1)
        p_phys_g = pred_physics_feat.view(B, N, -1)
        t_phys_g = target_physics_feat.view(B, N, -1)
        p_fn_g = pred_feat_norm.view(B, N, -1)
        t_fn_g = target_feat_norm.view(B, N, -1)
    else:
        prof_pred_g, prof_target_g = prof_pred, prof_target
        rad_pred_g, rad_target_g = rad_pred, rad_target
        p_phys_g, t_phys_g = pred_physics_feat, target_physics_feat
        p_fn_g, t_fn_g = pred_feat_norm, target_feat_norm

    L_mmd_shape_1d = compute_mmd_loss(
        prof_pred_g, prof_target_g, sigmas=(0.05, 0.1, 0.25, 0.5, 1.0)
    )
    L_radial = compute_mmd_loss(
        rad_pred_g, rad_target_g, sigmas=(0.01, 0.05, 0.1, 0.2)
    )

    if sim_n is not None:
        weight_mask = 1.0 + 10.0 * (
            sim_n / (sim_n.amax(dim=(-1, -2), keepdim=True) + 1e-8)
        )
        L_shape_anchor = (weight_mask * torch.abs(pred_n - sim_n)).mean()
    else:
        L_shape_anchor = torch.tensor(0.0, device=pred.device)

    if sim_clamped is not None:
        pred_c = compute_centroids(pred_clamped, noise_threshold=noise_threshold)
        sim_c = compute_centroids(sim_clamped, noise_threshold=noise_threshold)
        L_centroid = F.mse_loss(pred_c, sim_c)
    else:
        L_centroid = torch.tensor(0.0, device=pred.device)

    # Wasserstein 1D per singola condizione fisica (L1 + MSE su logInt per centraggio fine)
    L_integral = wasserstein_1d_loss(
        p_phys_g[..., 0], t_phys_g[..., 0], mode="l1"
    ) + 5.0 * wasserstein_1d_loss(
        p_phys_g[..., 0], t_phys_g[..., 0], mode="mse"
    )
    L_length = wasserstein_1d_loss(
        p_phys_g[..., 1], t_phys_g[..., 1], mode="l1"
    )
    L_width = wasserstein_1d_loss(
        p_phys_g[..., 2], t_phys_g[..., 2], mode="l1"
    )
    L_eccentricity = wasserstein_1d_loss(
        p_phys_g[..., 6], t_phys_g[..., 6], mode="l1"
    )
    L_rel_peak = wasserstein_1d_loss(
        p_phys_g[..., 7], t_phys_g[..., 7], mode="l1"
    )
    L_geometry_1d = (
        L_length + L_width + 2.0 * L_eccentricity + 25.0 * L_rel_peak
    )

    L_mmd_physics = compute_mmd_loss(
        p_fn_g, t_fn_g, sigmas=(0.5, 1.0, 2.0)
    )

    if sim_clamped is not None and loss_weights.get("transport", 0.0) > 0.0:
        sim_peak = sim_clamped.amax(dim=(-1, -2), keepdim=True) + 1e-6
        L_transport = ((delta_h / sim_peak) ** 2).mean()
    else:
        L_transport = torch.tensor(0.0, device=pred.device)

    if pred_identity is not None and sim_clamped is not None:
        id_clamped = F.relu(pred_identity)
        id_core = id_clamped * torch.sigmoid(
            (id_clamped - noise_threshold) * 5.0
        )
        id_n = id_core / (id_core.sum(dim=(-1, -2), keepdim=True) + 1e-8)
        sim_int = torch.log10(sim_core.sum(dim=(-1, -2)).squeeze(-1) + 1.0)
        id_int = torch.log10(id_core.sum(dim=(-1, -2)).squeeze(-1) + 1.0)
        L_identity = 100.0 * F.l1_loss(id_n, sim_n) + F.mse_loss(id_int, sim_int)
    else:
        L_identity = torch.tensor(0.0, device=pred.device)

    w = loss_weights
    total_loss = (
        w["mmd_shape_1d"] * L_mmd_shape_1d
        + w["radial"] * L_radial
        + w["shape_anchor"] * L_shape_anchor
        + w["centroid"] * L_centroid
        + w["integral"] * L_integral
        + w["geometry_1d"] * L_geometry_1d
        + w["mmd_physics"] * L_mmd_physics
        + w["transport"] * L_transport
        + w["identity"] * L_identity
    )

    info = {
        "total": total_loss.item(),
        "mmd_shape_1d": (w["mmd_shape_1d"] * L_mmd_shape_1d).item(),
        "radial": (w["radial"] * L_radial).item(),
        "shape_anchor": (w["shape_anchor"] * L_shape_anchor).item(),
        "centroid": (w["centroid"] * L_centroid).item(),
        "integral": (w["integral"] * L_integral).item(),
        "geometry_1d": (w["geometry_1d"] * L_geometry_1d).item(),
        "mmd_physics": (w["mmd_physics"] * L_mmd_physics).item(),
        "transport": (w["transport"] * L_transport).item(),
        "identity": (w["identity"] * L_identity).item(),
    }

    return total_loss, info


# =====================================================================
# 5. TRAINING & PLOTTING ROUTINES
# =====================================================================

def train_epoch(
    model, dataloader, optimizer, loss_weights, device, max_batches=80
):
    model.train()
    stats = defaultdict(float)
    steps = 0

    for ibatch, batch in enumerate(dataloader):
        if max_batches is not None and ibatch >= max_batches:
            break
        if ibatch % 10 == 0:
            print(f"\t\t  running ibatch {ibatch}...", flush=True)

        sim_images = F.relu(batch["sim_images"]).to(device)
        data_images = F.relu(batch["data_images"]).to(device)
        sim_cond = batch["sim_cond"].to(device)
        data_cond = batch["data_cond"].to(device)
        sim_scalars_phys = batch["sim_scalars"].to(device)

        B, N, H, W = sim_images.shape

        s_img = sim_images.reshape(B * N, 1, H, W)
        d_img = data_images.reshape(B * N, 1, H, W)
        s_cond = (
            sim_cond.reshape(B * N, -1)
            if sim_cond.ndim == 3
            else sim_cond.repeat_interleave(N, dim=0)
        )
        d_cond = (
            data_cond.reshape(B * N, -1)
            if data_cond.ndim == 3
            else data_cond.repeat_interleave(N, dim=0)
        )
        s_scal = sim_scalars_phys.reshape(B * N, -1)

        optimizer.zero_grad()

        out = model(s_img, s_cond, d_cond, s_scal, compute_identity=True)
        loss_batch, info_batch = compute_cygno_loss(
            pred=out["pred_images"],
            delta_h=out["delta_h"],
            loss_weights=loss_weights,
            pred_identity=out["pred_identity"],
            sim_images=s_img,
            data_images=d_img,
            batch_shape=(B, N),
        )

        loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        for k, v in info_batch.items():
            stats[k] += v
        steps += 1

    for k in stats:
        stats[k] /= max(steps, 1)

    return dict(stats)


def plot_training_history(history, output_dir="plots"):
    if not history:
        return
    os.makedirs(output_dir, exist_ok=True)

    keys = [k for k in history.keys() if len(history[k]) > 0]
    n_keys = len(keys)
    if n_keys == 0:
        return

    ncols = 3
    nrows = math.ceil(n_keys / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.6 * nrows))
    axes = np.atleast_1d(axes).reshape(-1)

    for idx, k in enumerate(keys):
        ax = axes[idx]
        vals = history[k]
        ax.plot(range(len(vals)), vals, linewidth=2)
        ax.set_title(k, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, alpha=0.3, linestyle="--")

    for idx in range(n_keys, len(axes)):
        axes[idx].axis("off")

    plt.tight_layout()
    out_path = os.path.join(output_dir, "training_losses.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Salvato andamento loss in: {out_path}")


def _get_root_colz_cmap():
    root_colors = [
        "#000099",  # blu scuro
        "#0000ff",  # blu
        "#007fff",  # azzurro
        "#00ffff",  # ciano
        "#00ff7f",  # verde acqua
        "#00ff00",  # verde
        "#7fff00",  # verde lime
        "#ffff00",  # giallo
        "#ff7f00",  # arancione
        "#ff0000",  # rosso
    ]
    cmap = LinearSegmentedColormap.from_list("root_colz", root_colors, N=256)
    cmap.set_under("white")
    return cmap


def plot_10_clusters_comparison(
    model,
    dataset,
    device,
    plotdir="plots",
    n_clusters=32,
    fallback_loader=None,
    shuffle=True,
):
    model.eval()
    if isinstance(dataset, str):
        _, test_loader = build_dataloader(
            dataset,
            batch_size=10,
            n_clusters=n_clusters,
            shuffle=shuffle,
            is_test=True,
            num_workers=0,
        )
    elif dataset is not None and hasattr(dataset, "sim_dict"):
        test_loader = DataLoader(
            dataset,
            batch_size=10,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=False,
            collate_fn=make_cygno_collate_fn(dataset),
        )
    elif fallback_loader is not None:
        test_loader = fallback_loader
    else:
        return

    samples = []
    with torch.no_grad():
        for batch in test_loader:
            sim_images = F.relu(batch["sim_images"]).to(device)
            data_images = F.relu(batch["data_images"]).to(device)
            sim_cond = batch["sim_cond"].to(device)
            data_cond = batch["data_cond"].to(device)
            sim_scalars = batch["sim_scalars"].to(device)

            B, N, H, W = sim_images.shape
            for b in range(B):
                s_img = sim_images[b].unsqueeze(1)
                s_c_1d = sim_cond[b, 0] if sim_cond.ndim == 3 else sim_cond[b]
                d_c_1d = data_cond[b, 0] if data_cond.ndim == 3 else data_cond[b]
                s_cond = s_c_1d.unsqueeze(0).repeat(N, 1)
                d_cond = d_c_1d.unsqueeze(0).repeat(N, 1)
                s_scal = sim_scalars[b]

                out = model(s_img, s_cond, d_cond, s_scal)
                pred_img = F.relu(out["pred_images"])
                gain_val = out["gain"][0].item()

                samples.append(
                    (
                        sim_images[b, 0].cpu(),
                        pred_img[0, 0].cpu(),
                        data_images[b, 0].cpu(),
                        s_c_1d.cpu().numpy(),
                        d_c_1d.cpu().numpy(),
                        gain_val,
                    )
                )
                if len(samples) >= 10:
                    break
            if len(samples) >= 10:
                break

    n_to_plot = len(samples)
    if n_to_plot == 0:
        return

    cmap_colz = _get_root_colz_cmap()
    fig, axes = plt.subplots(3, n_to_plot, figsize=(3.1 * n_to_plot, 10.2))
    if n_to_plot == 1:
        axes = axes.reshape(3, 1)

    for b, (s_im, p_im, d_im, s_c, d_c, g_val) in enumerate(samples):
        vmax = max(s_im.max().item(), p_im.max().item(), d_im.max().item(), 1.0)

        im0 = axes[0, b].imshow(
            s_im, origin="lower", cmap=cmap_colz, vmin=1e-3, vmax=vmax
        )
        axes[0, b].set_title(f"SIM (Ex {b})", fontsize=10)
        plt.colorbar(im0, ax=axes[0, b], fraction=0.046, pad=0.04)
        axes[0, b].text(
            0.5,
            -0.22,
            f"z={s_c[0]:.1f}cm,\n$\\alpha$={s_c[1]:.4f},\n$\\lambda$={s_c[2]:.0f}mm",
            transform=axes[0, b].transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

        im1 = axes[1, b].imshow(
            p_im, origin="lower", cmap=cmap_colz, vmin=1e-3, vmax=vmax
        )
        axes[1, b].set_title(f"CORR (g={g_val:.2f})", fontsize=10)
        plt.colorbar(im1, ax=axes[1, b], fraction=0.046, pad=0.04)
        axes[1, b].text(
            0.5,
            -0.22,
            f"z={d_c[0]:.1f}cm,\nP={d_c[1]:.3f}bar,\nT={d_c[2]:.1f},\nH={d_c[3]:.1f}ppk",
            transform=axes[1, b].transAxes,
            ha="center",
            va="top",
            fontsize=8.5,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.85),
        )

        im2 = axes[2, b].imshow(
            d_im, origin="lower", cmap=cmap_colz, vmin=1e-3, vmax=vmax
        )
        axes[2, b].set_title(f"DATA (Ex {b})", fontsize=10)
        plt.colorbar(im2, ax=axes[2, b], fraction=0.046, pad=0.04)

    axes[0, 0].set_ylabel("y [pix]")
    axes[1, 0].set_ylabel("y [pix]")
    axes[2, 0].set_ylabel("y [pix]")

    plt.subplots_adjust(hspace=0.52, wspace=0.35)
    os.makedirs(plotdir, exist_ok=True)
    out_path = os.path.join(plotdir, "clusters10_test.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")

    val_dir = "plot/validation_plots"
    if os.path.abspath(plotdir) != os.path.abspath(val_dir):
        os.makedirs(val_dir, exist_ok=True)
        plt.savefig(
            os.path.join(val_dir, "clusters10_test.png"),
            dpi=150,
            bbox_inches="tight",
        )

    plt.close(fig)
    print(f"Salvato confronto 10 cluster in: {out_path}")


# =====================================================================
# 6. ENTRY POINTS (forward_test, train_model, test_training)
# =====================================================================

def forward_test(
    dataset, loader=None, device=None, batch_size=32, n_clusters=32, **kwargs
):
    dataset, loader, device, _ = _resolve_dataset_and_loader(
        dataset,
        loader,
        device=device,
        batch_size=batch_size,
        n_clusters=n_clusters,
        is_test=False,
    )
    model = build_model_from_dataset(dataset, device=device, loader=loader)
    print(f"Initialized LocalDetectorTransportModel (v3.2) on device {device}")

    batch = next(iter(loader))
    sim_images = F.relu(batch["sim_images"]).to(device)
    data_images = F.relu(batch["data_images"]).to(device)
    sim_cond = batch["sim_cond"].to(device)
    data_cond = batch["data_cond"].to(device)
    sim_scalars = batch["sim_scalars"].to(device)

    B, N, H, W = sim_images.shape
    s_img = sim_images.reshape(B * N, 1, H, W)
    d_img = data_images.reshape(B * N, 1, H, W)
    s_cond = (
        sim_cond.reshape(B * N, -1)
        if sim_cond.ndim == 3
        else sim_cond.repeat_interleave(N, dim=0)
    )
    d_cond = (
        data_cond.reshape(B * N, -1)
        if data_cond.ndim == 3
        else data_cond.repeat_interleave(N, dim=0)
    )
    s_scal = sim_scalars.reshape(B * N, -1)

    out = model(s_img, s_cond, d_cond, s_scal, compute_identity=True)
    loss_weights = get_loss_weights(0, 50)
    loss, info = compute_cygno_loss(
        pred=out["pred_images"],
        delta_h=out["delta_h"],
        loss_weights=loss_weights,
        pred_identity=out["pred_identity"],
        sim_images=s_img,
        data_images=d_img,
        batch_shape=(B, N),
    )
    loss.backward()

    grad_norm_mean = model.mean_net[-1].weight.grad.norm().item()
    grad_norm_std = model.std_net[-1].weight.grad.norm().item()
    print("Predicted images shape:", tuple(out["pred_images"].shape))
    print("Mean gain at init:", f"{out['gain'].mean().item():.4f}")
    print("Grad norm mean_net:", f"{grad_norm_mean:.4e} | std_net: {grad_norm_std:.4e}")
    print("Init loss breakdown:", {k: round(v, 4) for k, v in info.items()})


def train_model(
    dataset,
    loader=None,
    checkpoint=None,
    device=None,
    epochs=50,
    lr=1e-3,
    outputfile="best_model.pt",
    plot_losses=True,
    plotdir="plots",
    batch_size=32,
    n_clusters=32,
    max_batches=80,
    **kwargs,
):
    if "outputmodel" in kwargs and kwargs["outputmodel"] is not None:
        outputfile = kwargs["outputmodel"]

    # Compatibilità nel caso venga passato `device` come 3° argomento posizionale
    if isinstance(checkpoint, str) and checkpoint.startswith(("cpu", "mps", "cuda")):
        device = checkpoint
        checkpoint = None

    dataset, loader, device, outputfile = _resolve_dataset_and_loader(
        dataset,
        loader,
        device=device,
        file_arg=outputfile,
        batch_size=batch_size,
        n_clusters=n_clusters,
        is_test=False,
    )

    print(f"=== TRAIN THE MODEL (v3.2 Gamma->PSF Anisotropic Transport) on {device} ===")
    os.makedirs(os.path.dirname(os.path.abspath(outputfile)), exist_ok=True)

    best_path = (
        outputfile.replace("last", "best")
        if "last" in os.path.basename(outputfile)
        else outputfile
    )
    last_path = (
        outputfile.replace("best", "last")
        if "best" in os.path.basename(outputfile)
        else outputfile.replace(".pt", "_last.pt")
    )

    model = build_model_from_dataset(dataset, device=device, loader=loader)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    start_epoch = 0
    if checkpoint is not None and os.path.exists(checkpoint):
        ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(_extract_state_dict(ckpt))
        if isinstance(ckpt, dict) and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if isinstance(ckpt, dict) and "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1
        print(f"Ripreso training dall'epoca {start_epoch}")

    best_val_loss = float("inf")
    history = defaultdict(list)

    for epoch in range(start_epoch, epochs):
        print(f"\t|Start epoch n. {epoch}...", flush=True)
        loss_weights = get_loss_weights(epoch, epochs)

        stats = train_epoch(
            model,
            loader,
            optimizer,
            loss_weights,
            device,
            max_batches=max_batches,
        )

        print(f"epoch {epoch}", flush=True)
        for k, v in stats.items():
            print(f"{k}: {v:.4f}", flush=True)
            history[k].append(v)

        if np.isfinite(stats["total"]) and stats["total"] < best_val_loss:
            best_val_loss = stats["total"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "loss": best_val_loss,
                },
                best_path,
            )
            print(
                f"Nuovo miglior modello salvato all'epoca {epoch} in {best_path} (loss = {best_val_loss:.4f})",
                flush=True,
            )

    # Salva l'ultima epoca in last_path senza sovrascrivere best_path
    torch.save(
        {
            "epoch": epochs - 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        last_path,
    )

    if plot_losses:
        plot_training_history(history, output_dir=plotdir)

    # Ricarica il miglior modello salvato per il plot finale e il return
    if os.path.exists(best_path):
        best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(_extract_state_dict(best_ckpt))

    plot_10_clusters_comparison(
        model=model,
        dataset=dataset,
        device=device,
        plotdir=plotdir,
        n_clusters=n_clusters,
        fallback_loader=loader,
        shuffle=True,
    )

    return model, dict(history)


def test_training(
    dataset,
    loader=None,
    device=None,
    model_file="best_model.pt",
    plotdir="plots",
    batch_size=32,
    n_clusters=32,
    **kwargs,
):
    if "modelfile" in kwargs and kwargs["modelfile"] is not None:
        model_file = kwargs["modelfile"]

    # Caso 1: test_training(model, inputfile_or_dataset)
    if isinstance(dataset, nn.Module):
        model = dataset
        device = next(model.parameters()).device
        plot_10_clusters_comparison(
            model=model,
            dataset=loader,
            device=device,
            plotdir=plotdir,
            n_clusters=n_clusters,
            shuffle=True,
        )
        return model

    # Caso 2: test_training(model_file.pt, inputfile_or_dataset, device=...)
    if isinstance(dataset, str) and dataset.endswith(".pt"):
        model_file = dataset
        target_data = loader
        device = _resolve_device(device)
        if isinstance(target_data, str):
            ds_obj, test_loader = build_dataloader(
                target_data,
                batch_size=batch_size,
                n_clusters=n_clusters,
                shuffle=True,
                is_test=True,
                num_workers=0,
            )
        else:
            ds_obj = target_data
            test_loader = None

        model = build_model_from_dataset(ds_obj, device=device, loader=test_loader)
        print(f"Loading model from: {model_file}")
        ckpt = torch.load(model_file, map_location=device, weights_only=False)
        model.load_state_dict(_extract_state_dict(ckpt))

        plot_10_clusters_comparison(
            model=model,
            dataset=ds_obj,
            device=device,
            plotdir=plotdir,
            n_clusters=n_clusters,
            fallback_loader=test_loader,
            shuffle=True,
        )
        return model

    # Caso 3: test_training(inputfile, model_file) o test_training(ds_obj, loader, model_file=...)
    dataset, loader, device, model_file = _resolve_dataset_and_loader(
        dataset,
        loader,
        device=device,
        file_arg=model_file,
        batch_size=batch_size,
        n_clusters=n_clusters,
        is_test=True,
    )

    model = build_model_from_dataset(dataset, device=device, loader=loader)
    print(f"Loading model from: {model_file}")
    ckpt = torch.load(model_file, map_location=device, weights_only=False)
    model.load_state_dict(_extract_state_dict(ckpt))

    plot_10_clusters_comparison(
        model=model,
        dataset=dataset,
        device=device,
        plotdir=plotdir,
        n_clusters=n_clusters,
        fallback_loader=loader,
        shuffle=True,
    )
    return model