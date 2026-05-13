"""
certenvOTFS.py  —  Certificate-Bearing UAV JSC Environment (OTFS + Canyon)

Extends dcenvOTFS.UAVJSCEnv with hard certificate gates evaluated
per canyon segment (cluster), not globally across the swarm.

Certificate behaviour
─────────────────────
Three swarm-tuned criteria, each computed within the agent's cluster:
  1. Communication: rate ≥ (1 − τ) × cluster-median rate
  2. Sensing:       sense ≥ (1 − τ) × cluster-median sense
  3. Proximity:     nearest-neighbour distance ≥ α × max pairwise dist
     (within same segment only — cross-blockage distances are excluded)

An inter-cluster fairness certificate additionally checks that cluster-
level means are within cert_tau of each other.

Observation dimension: 14 (base from dcenvOTFS) + 3 EMA-deficit cert
features = 17.
"""

import numpy as np
from gymnasium import spaces
from dcenvOTFS import UAVJSCEnv


class CertUAVJSCEnv(UAVJSCEnv):
    """
    Hard-certificate OTFS environment: obs_dim=17, per-cluster median
    thresholds, per-failure penalty, rich diagnostic logging.

    Parameters
    ----------
    cert_tau    : slack tolerance for comm/sense thresholds (fraction below
                  cluster median).  0.25 → "within 25% of cluster median."
    cert_alpha  : proximity threshold as a fraction of max pairwise distance
                  within the same segment.  Monitored, not gating.
    cert_lambda : per-failure reward penalty (× env.reward_scale).
    """

    CERT_COMM_SCALE  = 0.10
    CERT_SENSE_SCALE = 0.10
    CERT_WORK_SCALE  = 0.50

    def __init__(
        self,
        num_uavs:      int   = 5,
        motion_case:   str   = "all_move",
        fading_on:     bool  = True,
        horizon:       int   = 100,
        critic_mode:   str   = "fixed",
        # OTFS / canyon (forwarded to base)
        otfs_M:        int   = 32,
        otfs_N:        int   = 16,
        alpha_wfrft:   float = 0.9,
        num_clusters:  int   = 3,
        canyon_layout: str   = None,
        rho_intra:     float = 0.1,
        rho_inter:     float = 0.05,
        # Certificate hyperparameters
        cert_tau:      float = 0.25,
        cert_alpha:    float = 0.40,
        cert_lambda:   float = 0.5,
    ):
        self.cert_tau    = float(cert_tau)
        self.cert_alpha  = float(cert_alpha)
        self.cert_lambda = float(cert_lambda)

        super().__init__(
            num_uavs=num_uavs,
            motion_case=motion_case,
            fading_on=fading_on,
            horizon=horizon,
            critic_mode=critic_mode,
            otfs_M=otfs_M,
            otfs_N=otfs_N,
            alpha_wfrft=alpha_wfrft,
            num_clusters=num_clusters,
            canyon_layout=canyon_layout,
            rho_intra=rho_intra,
            rho_inter=rho_inter,
        )

        # Override obs_dim: base 14 + 3 EMA-deficit cert features = 17
        self.obs_dim = 17
        self.observation_spaces = {
            a: spaces.Box(low=-np.inf, high=np.inf,
                          shape=(self.obs_dim,), dtype=np.float32)
            for a in self.agents
        }

        self._init_cert_diagnostics()

    # ------------------------------------------------------------------
    # Diagnostic initialisation
    # ------------------------------------------------------------------
    def _init_cert_diagnostics(self):
        z = {a: 0.0 for a in self.agents}
        self.last_per_agent_rate    = dict(z)
        self.last_per_agent_sense   = dict(z)
        self.last_per_agent_penalty = dict(z)
        self.last_cert_passed       = {a: False for a in self.agents}
        self.last_cert_components   = {
            a: {"comm": False, "sense": False, "prox": False}
            for a in self.agents
        }
        self.last_cert_cluster_id   = {a: 0 for a in self.agents}
        self.last_min_pair_dist  = 0.0
        self.last_max_pair_dist  = 0.0
        self.last_cert_thresholds = {"comm": 0.0, "sense": 0.0, "prox": 0.0}
        self.last_cert_issued_count    = 0
        self.last_intercluster_fair_ok = True

    def reset(self, seed=None, options=None):
        out = super().reset(seed=seed, options=options)
        self._init_cert_diagnostics()
        return out

    # ------------------------------------------------------------------
    # Extended observation: 17-dim (14 base + 3 cert EMA features)
    # ------------------------------------------------------------------
    def _get_obs(self) -> dict:
        obs = super()._get_obs()
        for a in self.agents:
            cert_c = float(np.tanh(
                self.cert_comm_deficit.get(a, 0.0)  / self.CERT_COMM_SCALE))
            cert_s = float(np.tanh(
                self.cert_sense_deficit.get(a, 0.0) / self.CERT_SENSE_SCALE))
            cert_w = float(np.tanh(
                self.cert_workload.get(a, 0.0)      / self.CERT_WORK_SCALE))
            obs[a] = np.concatenate(
                [obs[a], np.array([cert_c, cert_s, cert_w], dtype=np.float32)]
            )
        return obs

    # ------------------------------------------------------------------
    # Certificate evaluation — per-cluster medians
    # ------------------------------------------------------------------
    def _evaluate_certificates(self):
        """
        Per-cluster certificate evaluation.

        Thresholds are cluster-local medians, not global swarm medians.
        Proximity criterion uses nearest-neighbour within the same segment
        only (cross-blockage distances are excluded).

        Also computes an inter-cluster fairness flag: cluster-level means
        must be within cert_tau of each other.
        """
        agents = list(self.agents)
        N      = len(agents)
        bw     = float(getattr(self, "bandwidth", 1.0))

        rates_bw = np.array(
            [self.last_rates.get(a, 0.0) / (bw + 1e-12) for a in agents],
            dtype=np.float64,
        )
        sense_arr = np.array(
            [self.last_sensing.get(a, 0.0) for a in agents],
            dtype=np.float64,
        )
        seg_arr = np.array(
            [self.cluster_manager.cluster_ids.get(a, 0) for a in agents],
            dtype=np.int32,
        )

        # ─── Per-agent cluster-local thresholds ────────────────────────
        comm_thr_arr  = np.zeros(N)
        sense_thr_arr = np.zeros(N)
        for seg in range(self.num_clusters):
            idxs = [i for i, _ in enumerate(agents) if seg_arr[i] == seg]
            if not idxs:
                continue
            med_r = float(np.median(rates_bw[idxs]))
            med_s = float(np.median(sense_arr[idxs]))
            for i in idxs:
                comm_thr_arr[i]  = (1.0 - self.cert_tau) * med_r
                sense_thr_arr[i] = (1.0 - self.cert_tau) * med_s

        # ─── Proximity within same segment only ────────────────────────
        nearest  = np.full(N, np.inf)
        max_pair = 0.0
        min_pair = float("inf")

        for seg in range(self.num_clusters):
            idxs = [i for i, _ in enumerate(agents) if seg_arr[i] == seg]
            if len(idxs) < 2:
                for i in idxs:
                    nearest[i] = np.inf
                continue
            seg_pos = np.stack([self.positions[agents[i]] for i in idxs])
            diffs   = seg_pos[:, None, :] - seg_pos[None, :, :]
            dists   = np.linalg.norm(diffs, axis=-1)
            np.fill_diagonal(dists, np.inf)
            seg_nearest = dists.min(axis=1)
            np.fill_diagonal(dists, 0.0)
            seg_max = float(dists.max())
            if seg_max > max_pair:
                max_pair = seg_max
            for k, i in enumerate(idxs):
                nearest[i] = seg_nearest[k]
                if seg_nearest[k] < min_pair:
                    min_pair = seg_nearest[k]

        prox_thr = self.cert_alpha * max_pair if max_pair > 0 else 0.0

        # ─── Inter-cluster fairness certificate ─────────────────────────
        cluster_mean_r = {}
        cluster_mean_s = {}
        for seg in range(self.num_clusters):
            idxs = [i for i, _ in enumerate(agents) if seg_arr[i] == seg]
            if not idxs:
                continue
            cluster_mean_r[seg] = float(np.mean(rates_bw[idxs]))
            cluster_mean_s[seg] = float(np.mean(sense_arr[idxs]))

        intercluster_fair_ok = True
        if len(cluster_mean_r) >= 2:
            means_r = np.array(list(cluster_mean_r.values()))
            grand_r = means_r.mean()
            if grand_r > 1e-12:
                deviation = float((means_r.max() - means_r.min()) / grand_r)
                if deviation > self.cert_tau:
                    intercluster_fair_ok = False

        # ─── Per-agent pass/fail ────────────────────────────────────────
        passed     = {}
        components = {}
        n_passed   = 0
        for i, a in enumerate(agents):
            comm_ok  = bool(rates_bw[i]  >= comm_thr_arr[i])
            sense_ok = bool(sense_arr[i] >= sense_thr_arr[i])
            prox_ok  = bool(nearest[i] >= prox_thr) if N >= 2 else True

            all_ok   = comm_ok and sense_ok
            passed[a] = all_ok
            if all_ok:
                n_passed += 1
            components[a] = {"comm": comm_ok, "sense": sense_ok, "prox": prox_ok}

        # ─── Persist diagnostics ────────────────────────────────────────
        self.last_per_agent_rate    = {a: float(rates_bw[i])
                                       for i, a in enumerate(agents)}
        self.last_per_agent_sense   = {a: float(sense_arr[i])
                                       for i, a in enumerate(agents)}
        self.last_cert_passed       = passed
        self.last_cert_components   = components
        self.last_cert_cluster_id   = {a: int(seg_arr[i])
                                       for i, a in enumerate(agents)}
        self.last_min_pair_dist     = min_pair if np.isfinite(min_pair) else 0.0
        self.last_max_pair_dist     = max_pair
        self.last_cert_thresholds   = {
            "comm":  float(comm_thr_arr.mean()),
            "sense": float(sense_thr_arr.mean()),
            "prox":  prox_thr,
        }
        self.last_cert_issued_count    = int(n_passed)
        self.last_intercluster_fair_ok = intercluster_fair_ok
        return passed

    # ------------------------------------------------------------------
    # step() — base reward + per-failure cert penalty
    # ------------------------------------------------------------------
    def step(self, actions: dict):
        obs, rewards, dones, truncated, info = super().step(actions)

        passed = self._evaluate_certificates()

        scale = float(getattr(self, "reward_scale", 1.0))
        for a in self.agents:
            if not passed[a]:
                pen = self.cert_lambda * scale
                rewards[a] = float(rewards[a] - pen)
                self.last_per_agent_penalty[a] = pen
            else:
                self.last_per_agent_penalty[a] = 0.0

        return obs, rewards, dones, truncated, info
