"""
dcmodelsOTFS.py  —  Neural network models + coordinator helpers for
                     Hybrid MARL-ADMM UAV JSC with OTFS canyon clustering.

Proposal architecture mapping
══════════════════════════════════════════════════════════════════════════════
 Step 2  AI warm start                → DeterministicActor  (this file)
 Step 3  Certified MM-ADMM refinement → dcenvOTFS.py two-level ADMM block
 Step 4  Barrier/QP safe execution    → SafeActionProjector  (this file)
 Step 5  Realized measurement/learn   → train_modelOTFS.py learning update

Distributed-critic PDF mapping (Eqs 1-3)
══════════════════════════════════════════════════════════════════════════════
 CriticCoordinatorConfig   holds α weights including alpha_canyon (Eq.2 ext.)
 WeightedCriticSelector    implements per-segment Eq.(2) Q_i(t) and Eq.(3)
 Fixed / round-robin modes also available (PDF §2)
"""

import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# ============================================================================
# Step 2 — AI Warm Start: DeterministicActor
# ============================================================================

class DeterministicActor(nn.Module):
    """
    Distributed actor  π_θi(a_i | s_i).

    Inputs:  obs_dim-dimensional local observation (14 for dc/original, 17 for cert).
    Outputs: [P_i, w1_i, w2_i]  (power + unit beamformer).

    When otfs_mode=True an additional fractional-order head is appended that
    outputs α_wfrft (WFrFT order) as a third optional action dimension.
    """

    def __init__(self, obs_dim: int, w_dim: int = 2,
                 hidden_dim: int = 128, otfs_mode: bool = False):
        super().__init__()
        self.w_dim     = w_dim
        self.otfs_mode = otfs_mode

        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1 + w_dim + (1 if otfs_mode else 0)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out   = self.net(x)
        p     = torch.sigmoid(out[..., :1])          # power ∈ (0, 1)
        w_raw = out[..., 1:1 + self.w_dim]
        w     = torch.tanh(w_raw)
        w     = w / (torch.norm(w, dim=-1, keepdim=True) + 1e-8)
        parts = [p, w]
        if self.otfs_mode:
            alpha = torch.sigmoid(out[..., -1:])     # α_wfrft ∈ (0, 1)
            parts.append(alpha)
        return torch.cat(parts, dim=-1)


# ============================================================================
# Shared Critic Network
# ============================================================================

class CentralizedQCritic(nn.Module):
    """
    Centralized Q critic:  Q(s_global, a_joint).

    s_global = concatenation of all agent observations.
    a_joint  = concatenation of all agent actions.
    """

    def __init__(self, global_obs_dim: int, joint_act_dim: int,
                 hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_obs_dim + joint_act_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, s_global: torch.Tensor,
                a_joint: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([s_global, a_joint], dim=-1))


# ============================================================================
# Distributed Critic Coordinator — config + selector
# ============================================================================

@dataclass
class CriticCoordinatorConfig:
    """
    Configuration for distributed critic selection.

    alpha_canyon: weight for the canyon/segment component of Q_i(t).
                  Scores agents higher when they are strong cluster-head
                  candidates within their own segment.
    cluster_mode: when True the selector runs per-segment elections and
                  returns the head of the globally highest-scoring segment.
    """
    critic_mode: str = "fixed"      # 'fixed' | 'round_robin' | 'weighted'

    # Core scoring weights (PDF Eq. 2)
    alpha_E: float = 0.25
    alpha_L: float = 0.20
    alpha_C: float = 0.15
    alpha_S: float = 0.20
    alpha_P: float = 0.10
    alpha_W: float = 0.10

    # Canyon/cluster extension
    alpha_canyon: float = 0.15
    cluster_mode: bool  = False

    # Threshold guards
    energy_threshold: float = 0.10
    duty_threshold:   float = 0.50


class WeightedCriticSelector:
    """
    Weighted preference-based critic selection with canyon segment awareness.

    Per-segment selection (cluster_mode=True):
        1. Compute Q_i(t) for every agent.
        2. Within each segment, elect the highest-scoring eligible agent.
        3. Among elected per-segment candidates, return the globally best.

    Flat selection (cluster_mode=False):
        Standard argmax over eligible agents (backward-compatible).
    """

    def __init__(self, config: CriticCoordinatorConfig,
                 agents: List[str],
                 num_segments: int = 1):
        self.cfg          = config
        self.agents       = agents
        self.N            = len(agents)
        self.num_segments = num_segments

    def compute_scores(
        self,
        energy:          Dict[str, float],
        duty_share:      Dict[str, float],
        clock_speed:     Dict[str, float],
        channel_mag:     Dict[str, float],
        dist_to_center:  Dict[str, float],
        max_dist:        float,
        cluster_ids:     Dict[str, int] = None,
    ) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]]]:
        """
        Compute per-agent Q_i(t) scores including the canyon component.

        Returns
        -------
        scores     : {agent: Q_i}
        components : {agent: {E, L, C, S, P, W, Canyon, Q}}
        """
        eps = 1e-8

        E_arr = np.array([energy.get(a, 1.0)            for a in self.agents], dtype=np.float64)
        L_arr = np.array([1.0 - duty_share.get(a, 0.0)  for a in self.agents], dtype=np.float64)
        C_arr = np.array([clock_speed.get(a, 1.0)        for a in self.agents], dtype=np.float64)
        S_arr = np.array([channel_mag.get(a, 1.0)        for a in self.agents], dtype=np.float64)
        P_arr = np.array(
            [max(0.0, 1.0 - dist_to_center.get(a, 0.0) / (max_dist + eps))
             for a in self.agents], dtype=np.float64
        )

        E_arr = np.clip(E_arr, 0.0, 1.0)
        L_arr = np.clip(L_arr, 0.0, 1.0)

        def _norm01(v: np.ndarray) -> np.ndarray:
            lo, hi = v.min(), v.max()
            return (v - lo) / (hi - lo + eps)

        C_arr = _norm01(C_arr)
        S_arr = _norm01(S_arr)
        P_arr = np.clip(P_arr, 0.0, 1.0)

        W_arr = np.ones(self.N, dtype=np.float64)
        for i, a in enumerate(self.agents):
            en = energy.get(a, 1.0)
            ds = duty_share.get(a, 0.0)
            if en < self.cfg.energy_threshold:
                W_arr[i] *= max(0.0, en / (self.cfg.energy_threshold + eps))
            if ds > self.cfg.duty_threshold:
                excess = (ds - self.cfg.duty_threshold) / (1.0 - self.cfg.duty_threshold + eps)
                W_arr[i] *= max(0.0, 1.0 - excess)
        W_arr = np.clip(W_arr, 0.0, 1.0)

        # Base score without canyon component
        base_Q = (self.cfg.alpha_E * E_arr
                + self.cfg.alpha_L * L_arr
                + self.cfg.alpha_C * C_arr
                + self.cfg.alpha_S * S_arr
                + self.cfg.alpha_P * P_arr
                + self.cfg.alpha_W * W_arr)

        # Canyon component: relative rank within own segment
        canyon_arr = np.zeros(self.N, dtype=np.float64)
        if self.cfg.alpha_canyon > 0.0 and cluster_ids is not None:
            for seg in range(self.num_segments):
                idxs = [i for i, a in enumerate(self.agents)
                        if cluster_ids.get(a, 0) == seg]
                if len(idxs) <= 1:
                    for i in idxs:
                        canyon_arr[i] = 1.0
                    continue
                seg_scores = base_Q[idxs]
                lo, hi     = seg_scores.min(), seg_scores.max()
                normed     = (seg_scores - lo) / (hi - lo + eps)
                for k, i in enumerate(idxs):
                    canyon_arr[i] = normed[k]

        Q_arr = base_Q + self.cfg.alpha_canyon * canyon_arr

        scores = {a: float(Q_arr[i]) for i, a in enumerate(self.agents)}
        components = {
            a: {
                "E": float(E_arr[i]), "L": float(L_arr[i]),
                "C": float(C_arr[i]), "S": float(S_arr[i]),
                "P": float(P_arr[i]), "W": float(W_arr[i]),
                "Canyon": float(canyon_arr[i]),
                "Q": float(Q_arr[i]),
            }
            for i, a in enumerate(self.agents)
        }
        return scores, components

    def select(
        self,
        scores:         Dict[str, float],
        energy:         Dict[str, float],
        prev_active:    str,
        default_agent:  str,
        cluster_ids:    Dict[str, int] = None,
    ) -> str:
        """
        Select i*(t) = argmax Q_i(t) subject to threshold checks.

        When cluster_mode=True: elect the best eligible agent per segment,
        then return the globally highest among those per-segment winners.
        When cluster_mode=False: standard flat argmax over eligible agents.
        """
        eligible = [a for a in self.agents
                    if energy.get(a, 1.0) >= self.cfg.energy_threshold]
        if not eligible:
            return prev_active if prev_active in self.agents else default_agent

        if self.cfg.cluster_mode and cluster_ids is not None:
            best_global      = None
            best_score_global = -1.0
            for seg in range(self.num_segments):
                seg_eligible = [a for a in eligible
                                if cluster_ids.get(a, 0) == seg]
                if not seg_eligible:
                    continue
                seg_best  = max(seg_eligible, key=lambda a: scores.get(a, 0.0))
                seg_score = scores.get(seg_best, 0.0)
                if seg_score > best_score_global:
                    best_score_global = seg_score
                    best_global       = seg_best
            if best_global is None:
                best_global = max(eligible, key=lambda a: scores.get(a, 0.0))
            return best_global

        return max(eligible, key=lambda a: scores.get(a, 0.0))


# ============================================================================
# Step 4 — Barrier/QP Safe Execution: SafeActionProjector
# ============================================================================

class SafeActionProjector:
    """
    Lightweight safe-action projection layer (Step 4 structural substrate).

    Enforces:
        1. Power   ∈ [0, P_max · E_i]
        2. Beamformer  ‖w‖ = 1

    Extension point: replace body of project() with a CBF-QP solver
    (osqp / cvxpy) for formal barrier-certificate guarantees.
    """

    def __init__(self, max_power: float = 1.0, act_dim: int = 3):
        self.max_power = max_power
        self.act_dim   = act_dim

    def project(
        self,
        actions: Dict[str, np.ndarray],
        energy:  Dict[str, float],
        agents:  List[str],
    ) -> Dict[str, np.ndarray]:
        safe = {}
        for a in agents:
            act = np.asarray(actions[a], dtype=np.float32).copy()

            e_i       = float(energy.get(a, 1.0))
            p_max_eff = self.max_power * max(e_i, 0.0)
            act[0]    = float(np.clip(act[0], 0.0, p_max_eff))

            if self.act_dim > 1:
                w = np.clip(act[1:3], -1.0, 1.0)
                n = float(np.linalg.norm(w))
                act[1:3] = (w / n if n >= 1e-8
                            else np.array([1.0, 0.0], dtype=np.float32))

            safe[a] = act
        return safe
