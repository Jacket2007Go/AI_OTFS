"""
otfs_channel.py — OTFS delay-Doppler channel generation for canyon UAV scenarios.

OTFS channel model:
    H = Σ_p h_p · Π^{l_p} · Δ^{k_p}

where Π is the M×M cyclic-delay (permutation) matrix and Δ is the N×N
diagonal Doppler-phase matrix.  For SINR and sensing we use an effective
channel vector h_eff (length M·N) rather than the full (MN)×(MN) matrix
to keep memory tractable.
"""

import numpy as np
from typing import List, Optional, Tuple


# ── Primitive matrix helpers ──────────────────────────────────────────────────

def _doppler_phase(N: int, k: int, n: int) -> complex:
    """Single entry of the Δ^k diagonal: exp(j 2π k n / N)."""
    return complex(np.exp(1j * 2.0 * np.pi * k * n / N))


# ── Core channel generation ───────────────────────────────────────────────────

def generate_otfs_channel_matrix(
    M: int,
    N: int,
    num_paths: int = 4,
    max_delay_bins:   Optional[int] = None,
    max_doppler_bins: Optional[int] = None,
    canyon_factor: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[Tuple[int, int, complex]]]:
    """
    Generate an OTFS effective channel vector h_eff (length M·N) and
    the sparse path list  [(l_p, k_p, h_p), ...].

    Each path contributes  h_p · Π^{l_p} ⊗ Δ^{k_p}  to H.  The effective
    channel h_eff[mn] = (H · 1)_{mn} (H applied to an all-ones symbol vector)
    captures the aggregate delay-Doppler spreading.

    Parameters
    ----------
    M, N            : delay / Doppler grid dimensions
    num_paths       : number of scattering paths
    max_delay_bins  : max delay index  (default M//4)
    max_doppler_bins: max |Doppler| index (default N//4)
    canyon_factor   : overall path-gain scale from canyon geometry
    rng             : numpy Generator for reproducibility
    """
    if rng is None:
        rng = np.random.default_rng()
    if max_delay_bins is None:
        max_delay_bins = max(1, M // 4)
    if max_doppler_bins is None:
        max_doppler_bins = max(1, N // 4)

    scale_los  = 1.0 / np.sqrt(2.0)
    scale_scat = 1.0 / np.sqrt(2.0 * max(num_paths - 1, 1))

    paths: List[Tuple[int, int, complex]] = []

    # Path 0: strong LOS / specular component
    h0 = complex(rng.normal(0.0, scale_los), rng.normal(0.0, scale_los))
    paths.append((0, 0, h0 * canyon_factor))

    # Remaining paths: sparse scattering off canyon walls
    for _ in range(num_paths - 1):
        l_p = int(rng.integers(0, max_delay_bins + 1))
        k_p = int(rng.integers(-max_doppler_bins, max_doppler_bins + 1))
        h_p = complex(rng.normal(0.0, scale_scat),
                      rng.normal(0.0, scale_scat)) * canyon_factor
        paths.append((l_p, k_p, h_p))

    # Build h_eff = H · 1_{MN}  via superposition over paths
    MN    = M * N
    h_eff = np.zeros(MN, dtype=np.complex64)
    for l_p, k_p, h_p in paths:
        for mn in range(MN):
            m_idx = mn % M
            n_idx = mn // M
            delayed_m = (m_idx - l_p) % M
            dphi = _doppler_phase(N, k_p, n_idx)
            h_eff[delayed_m + n_idx * M] += h_p * dphi

    return h_eff, paths


def compute_otfs_sinr(
    h_eff:        np.ndarray,
    beamformer:   np.ndarray,
    power:        float,
    noise:        float,
    pa_distortion: float,
    interference:  float = 0.0,
) -> float:
    """
    Compute SINR_i = P_i |h_eff^T w_i|² / (σ²_n + I_i + P_dist).

    We project h_eff onto the 2-dim beamformer by taking its first two
    components (matching the env's channel_dim = 2 convention).
    """
    h_proj = h_eff[:2].astype(np.complex64) if len(h_eff) >= 2 else h_eff.copy()
    # Normalise so magnitude is carried by beamformer alignment, not h_eff scale
    norm = float(np.linalg.norm(h_proj))
    h_unit = h_proj / (norm + 1e-15)

    w = beamformer.astype(np.complex64)
    gain    = float(np.abs(np.vdot(h_unit, w)) ** 2) * (norm ** 2)
    desired = power * gain
    denom   = noise + interference + pa_distortion + 1e-15
    return desired / denom


def compute_otfs_diversity_gain(paths: List[Tuple[int, int, complex]],
                                 M: int, N: int) -> float:
    """
    Effective OTFS diversity gain from delay-Doppler path spread.

    G_div = 1 + log(1 + P_eff · spread)

    where spread = (max_delay / M) × (max_|Doppler| / N).
    A richer scattering environment (more paths, larger spread) yields
    higher diversity gain applied to SINR.
    """
    if not paths:
        return 1.0
    P_eff          = sum(abs(h_p) ** 2 for _, _, h_p in paths)
    delay_spread   = max((l_p for l_p, _, _ in paths), default=0) / max(M, 1)
    doppler_spread = max((abs(k_p) for _, k_p, _ in paths), default=0) / max(N, 1)
    spread = delay_spread * doppler_spread
    return max(1.0, 1.0 + float(np.log(1.0 + P_eff * spread + 1e-8)))


def compute_papr(M: int, N: int,
                 paths: List[Tuple[int, int, complex]]) -> float:
    """
    PAPR (dB) of the OTFS frame, using the path-power Gaussian approximation.

    PAPR_approx = 10 log10( (M·N · max_p|h_p|²) / Σ_p|h_p|² )

    A single-path channel (no scattering) gives a lower bound; more paths
    spread power and reduce PAPR relative to OFDM.
    """
    if not paths:
        return 0.0
    pows = np.array([abs(h_p) ** 2 for _, _, h_p in paths], dtype=np.float64)
    total = pows.sum()
    if total < 1e-15:
        return 0.0
    papr_lin = float(M * N) * pows.max() / (total + 1e-15)
    return float(10.0 * np.log10(max(papr_lin, 1.0)))


def wfrft_papr_reduction(papr_db: float, alpha: float = 0.9) -> float:
    """
    WFrFT PAPR reduction at fractional order α ∈ (0, 1).

    The WFrFT rotates the time-frequency plane by angle α·π/2, redistributing
    peak power.  Parametric model: reduced = papr × (1 − α/2).

    α = 0   → no reduction (standard DFT)
    α = 1   → maximum reduction (half original PAPR)
    """
    alpha = float(np.clip(alpha, 0.0, 1.0))
    return float(papr_db * (1.0 - alpha / 2.0))


def compute_delay_doppler_snr(
    h_eff:      np.ndarray,
    beamformer: np.ndarray,
    power:      float,
    noise:      float,
) -> float:
    """
    Delay-Doppler grid SNR used as sensing metric Q_i.

    Q_i = P_i · E[|H_DD|²] / σ²_noise

    where E[|H_DD|²] is the mean squared magnitude of the effective channel.
    """
    h_proj   = h_eff[:2] if len(h_eff) >= 2 else h_eff
    h_mag_sq = float(np.mean(np.abs(h_proj) ** 2))
    return power * h_mag_sq / (noise + 1e-15)


# ── Canyon-aware path sampling ────────────────────────────────────────────────

def canyon_path_sampling(
    distance:     float,
    canyon_factor: float,
    PL0:          float,
    alpha_pl:     float,
    d0:           float,
    shadow_db:    float,
    num_paths:    int = 4,
    M:            int = 32,
    N:            int = 16,
    rng:          Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[Tuple[int, int, complex]], float]:
    """
    Sample OTFS delay-Doppler paths for a canyon geometry link.

    Canyon geometry scales the path gain and influences delay spread
    (building reflections produce longer-delay paths proportional to
    the canyon width).

    Returns
    -------
    h_eff     : (M·N,) complex effective channel vector
    paths     : list of (l_p, k_p, h_p)
    path_gain : scalar mean path gain (used for logging)
    """
    if rng is None:
        rng = np.random.default_rng()
    d         = max(float(distance), 0.5)
    pathloss  = PL0 * (d / d0) ** (-alpha_pl)
    sh_lin    = 10.0 ** (shadow_db / 10.0)
    path_gain = float(np.sqrt(pathloss * sh_lin))

    h_eff, paths = generate_otfs_channel_matrix(
        M=M, N=N,
        num_paths=num_paths,
        canyon_factor=canyon_factor * path_gain,
        rng=rng,
    )
    return h_eff, paths, path_gain
