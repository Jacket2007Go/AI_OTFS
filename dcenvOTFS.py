"""
dcenvOTFS.py  —  UAVJSCEnv: Hybrid MARL-ADMM JSC environment with
                  OTFS delay-Doppler channel and canyon-aware clustering.

Proposal architecture mapping
══════════════════════════════════════════════════════════════════════════════
 Step 1  Certificate update          → update_certificates()
 Step 2  AI warm start               → (actors in train.py; actions arrive here)
 Step 3  Certified MM-ADMM refinement→ Two-level ADMM block inside step()
 Step 4  Barrier/QP safe execution   → project_safe_actions() / SafeActionProjector
 Step 5  Realized measurement/learn  → logging at end of step(); train.py update

OTFS / Canyon additions
══════════════════════════════════════════════════════════════════════════════
 Channel model   OTFS H = Σ hₚ Πˡᵖ Δᵏᵖ  (otfs_channel.py)
 Canyon geometry building corners, segment boundaries (canyon_map.py)
 Cluster manager per-segment formation + head election (cluster_manager.py)
 Two-level ADMM  intra-cluster (rho_intra) then inter-cluster (rho_inter)
 PAPR            computed per episode, WFrFT reduction at alpha_wfrft
 obs_dim         14  (base 12 + cluster_id_norm + tanh(r_inter))
"""

import numpy as np
from pettingzoo import ParallelEnv
from gymnasium import spaces

from canyon_map import get_segment, blockage_attenuation, load_canyon_layout
from otfs_channel import (
    canyon_path_sampling,
    compute_otfs_sinr,
    compute_otfs_diversity_gain,
    compute_delay_doppler_snr,
    compute_papr,
    wfrft_papr_reduction,
)
from cluster_manager import ClusterManager


class UAVJSCEnv(ParallelEnv):
    metadata = {"name": "uav_jsc_otfs_v0"}

    def __init__(
        self,
        num_uavs:      int   = 3,
        motion_case:   str   = "all_move",
        fading_on:     bool  = True,
        horizon:       int   = 100,
        critic_mode:   str   = "fixed",
        # OTFS parameters
        otfs_M:        int   = 32,
        otfs_N:        int   = 16,
        alpha_wfrft:   float = 0.9,
        # Canyon / cluster parameters
        num_clusters:  int   = 3,
        canyon_layout: str   = None,
        # Two-level ADMM penalties
        rho_intra:     float = 0.1,
        rho_inter:     float = 0.05,
    ):
        # ------------------------------------------------------------------
        # 0) Agent identities and episode length
        # ------------------------------------------------------------------
        self.possible_agents = [f"uav_{i}" for i in range(num_uavs)]
        self.agents          = self.possible_agents[:]
        self.horizon         = int(horizon)

        self.critic_mode          = str(critic_mode)
        self.default_leader_uav   = self.possible_agents[0]
        self.active_critic_agent  = self.possible_agents[0]
        self.leader_uav           = self.default_leader_uav

        self.critic_duty_count    = {a: 0   for a in self.agents}
        self.critic_duty_share    = {a: 0.0 for a in self.agents}
        self.critic_selection_step = 0
        self.last_weighted_scores     = {a: 0.0 for a in self.agents}
        self.last_weighted_components = {}

        # ------------------------------------------------------------------
        # 1) Physical / RF constants
        # ------------------------------------------------------------------
        self.max_power   = 1.0
        self.noise       = 1e-3
        self.bandwidth   = 1e6
        self.channel_dim = 2

        # ------------------------------------------------------------------
        # 2) Observation and action spaces   obs_dim = 14
        #
        #   obs_i = [tanh(|h_i|), E_i, σ²_φ,i, σ²_t,i·1e9, a3_i, c_i,
        #            tanh(I_i), tanh(z^R_i/20), tanh(z^Q_i),
        #            x_i/L, y_i/L, t/T,
        #            cluster_id_norm, tanh(r_inter_i)]    dim=14
        # ------------------------------------------------------------------
        self.obs_dim = 14
        self.act_dim = 3

        self.observation_spaces = {
            a: spaces.Box(low=-np.inf, high=np.inf,
                          shape=(self.obs_dim,), dtype=np.float32)
            for a in self.agents
        }
        self.action_spaces = {
            a: spaces.Box(
                low =np.array([0.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([self.max_power, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
            for a in self.agents
        }

        # ------------------------------------------------------------------
        # 3) Two-level ADMM parameters
        # ------------------------------------------------------------------
        self.rho_intra         = float(rho_intra)
        self.rho_inter         = float(rho_inter)
        self.rho               = float(rho_intra)   # legacy compat
        self.rho_min           = 0.01
        self.rho_max           = 1.0
        self.rho_up            = 1.05
        self.rho_down          = 0.95
        self.rho_ratio         = 2.0
        self.rho_update_period = 5
        self.LAMBDA_MAX_R      = 10.0
        self.LAMBDA_MAX_Q      = 2.0

        self.z_R      = {a: 0.0 for a in self.agents}
        self.z_Q      = {a: 0.0 for a in self.agents}
        self.lambda_R = {a: 0.0 for a in self.agents}
        self.lambda_Q = {a: 0.0 for a in self.agents}
        self.r_inter  = {a: 0.0 for a in self.agents}

        self.res_ema  = 0.1
        self.r_ema    = 0.0
        self.s_ema    = 0.0
        self.last_primal_residual = 0.0
        self.last_dual_residual   = 0.0
        self.last_z_R  = 0.0
        self.last_z_Q  = 0.0
        self.last_jain = 1.0

        # ------------------------------------------------------------------
        # 4) OTFS channel model parameters
        # ------------------------------------------------------------------
        self.otfs_M        = int(otfs_M)
        self.otfs_N        = int(otfs_N)
        self.alpha_wfrft   = float(alpha_wfrft)
        self.alpha         = 2.2      # path-loss exponent
        self.d0            = 1.0
        self.PL0           = 1e-4
        self.sigma_sh_db   = 4.0
        self.rho_fade      = 0.97     # kept for shadow update
        self.channel_model = "otfs_canyon"
        self.K_rician      = 5.0
        self.kappa_t       = 1.0

        # Per-agent OTFS state
        self.otfs_paths = {a: [] for a in self.agents}
        self.otfs_h_eff = {
            a: np.zeros(self.otfs_M * self.otfs_N, dtype=np.complex64)
            for a in self.agents
        }
        self.last_papr  = {a: 0.0 for a in self.agents}

        # ------------------------------------------------------------------
        # 5) Reward / utility parameters
        # ------------------------------------------------------------------
        self.alpha_comm = 1.0
        self.beta_sense = 0.3
        self.nu          = {a: (1.2 if i == 0 else 1.0)
                            for i, a in enumerate(self.agents)}
        self.mu_power    = 0.35
        self.xi_clock    = 0.05
        self.eta_R       = 3.0
        self.eta_Q       = 1.5
        self.chi_dist    = 0.1
        self.omega_phase = 0.05
        self.zeta_timing = 0.01
        self.dp_w        = 0.02
        self.reward_scale = 0.05

        # ------------------------------------------------------------------
        # 6) Sensing model
        # ------------------------------------------------------------------
        self.sensing_noise = 1.0

        # ------------------------------------------------------------------
        # 7) Mobility / geometry
        # ------------------------------------------------------------------
        self.fading_on   = fading_on
        self.motion_case = motion_case
        self.omega       = 0.05
        self.region_size = 1000.0
        self.center      = np.array([500.0, 500.0], dtype=np.float32)
        self.radius      = 150.0
        self.rx_pos      = np.array([800.0, 500.0], dtype=np.float32)

        # ------------------------------------------------------------------
        # 8) Canyon geometry
        # ------------------------------------------------------------------
        canyon = load_canyon_layout(canyon_layout)
        self.canyon_buildings          = canyon["buildings"]
        self.canyon_segment_boundaries = canyon["segment_boundaries"]
        self.num_clusters              = int(num_clusters)

        # Cluster manager
        self.cluster_manager = ClusterManager(self.agents,
                                              num_segments=self.num_clusters)

        # ------------------------------------------------------------------
        # 9) Runtime state (filled in reset)
        # ------------------------------------------------------------------
        self.step_count         = 0
        self.orbit_phase_offset = 0.0
        self.positions     = {a: np.zeros(2, dtype=np.float32) for a in self.agents}
        self.distance      = {a: 0.0 for a in self.agents}
        self.energy        = {a: 1.0 for a in self.agents}
        self.channel       = {a: np.ones(self.channel_dim, dtype=np.complex64)
                               for a in self.agents}
        self.h_fade        = {a: np.ones(self.channel_dim, dtype=np.complex64)
                               for a in self.agents}
        self.shadow_db     = {a: 0.0 for a in self.agents}
        self.phase_noise   = {a: 0.0 for a in self.agents}
        self.timing_jitter_var = {a: 0.0 for a in self.agents}
        self.pa_coeff      = {a: 0.02 for a in self.agents}
        self.clock_speed   = {a: 1.0  for a in self.agents}
        self.sensing_gain  = {a: 1.0  for a in self.agents}
        self.phase         = {a: 0.0  for a in self.agents}
        self.cfo           = {a: 0.0  for a in self.agents}
        self.clock_skew    = {a: 0.0  for a in self.agents}
        self.interference  = {a: 0.0  for a in self.agents}
        self.prev_power    = {a: 0.0  for a in self.agents}
        self.last_rates       = {a: 0.0 for a in self.agents}
        self.last_sensing     = {a: 0.0 for a in self.agents}
        self.last_powers      = {a: 0.0 for a in self.agents}
        self.last_interference = {a: 0.0 for a in self.agents}
        self.last_distortion  = {a: 0.0 for a in self.agents}

        # ------------------------------------------------------------------
        # 10) Certificate state variables
        # ------------------------------------------------------------------
        self.cert_ema           = 0.05
        self.cert_comm_deficit  = {a: 0.0 for a in self.agents}
        self.cert_sense_deficit = {a: 0.0 for a in self.agents}
        self.cert_workload      = {a: 0.0 for a in self.agents}

        self.reset()

    # ======================================================================
    # reset()
    # ======================================================================
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)

        self.agents     = self.possible_agents[:]
        self.step_count = 0

        self.shadow_db = {
            a: float(np.random.normal(0.0, self.sigma_sh_db))
            for a in self.agents
        }

        self.h_fade  = {}
        self.channel = {}
        for a in self.agents:
            h_vec = (
                np.random.normal(0.0, 1/np.sqrt(2), size=self.channel_dim)
                + 1j * np.random.normal(0.0, 1/np.sqrt(2), size=self.channel_dim)
            ).astype(np.complex64)
            self.h_fade[a]  = h_vec
            self.channel[a] = h_vec.copy()

        self.energy      = {a: 1.0 for a in self.agents}
        self.prev_power  = {a: 0.0 for a in self.agents}
        self.interference = {a: 0.0 for a in self.agents}
        self.r_inter      = {a: 0.0 for a in self.agents}

        self.phase_noise = {
            a: float(np.random.uniform(0.01, 0.30)) for a in self.agents
        }
        self.timing_jitter_var = {
            a: float(np.random.uniform(1e-10, 1e-8)) for a in self.agents
        }
        self.pa_coeff = {
            a: float(np.random.uniform(0.01, 0.05)) for a in self.agents
        }
        self.clock_speed = {
            a: float(np.random.uniform(0.8, 1.2)) for a in self.agents
        }
        self.sensing_gain = {
            a: float(np.random.rayleigh(scale=0.5)) for a in self.agents
        }
        self.phase = {
            a: float(np.random.uniform(-np.pi, np.pi)) for a in self.agents
        }
        self.cfo = {
            a: float(np.random.uniform(-20e-6, 20e-6)) for a in self.agents
        }
        self.clock_skew = {
            a: float(np.random.uniform(-5e-6, 5e-6)) for a in self.agents
        }

        N = len(self.agents)
        self.orbit_phase_offset = float(np.random.uniform(0, 2 * np.pi))
        self.positions = {}
        for i, a in enumerate(self.agents):
            angle = self.orbit_phase_offset + i * (2.0 * np.pi / max(N, 1))
            self.positions[a] = self.center + self.radius * np.array(
                [np.cos(angle), np.sin(angle)], dtype=np.float32
            )

        for a in self.agents:
            self._update_channel(a)

        # Cluster assignment at episode start
        def _seg_fn(pos):
            return get_segment(pos, self.canyon_segment_boundaries)

        self.cluster_manager = ClusterManager(self.agents,
                                              num_segments=self.num_clusters)
        self.cluster_manager.assign_clusters(self.positions, _seg_fn)
        # Elect initial heads with uniform scores (energy only)
        init_scores = {a: self.energy[a] for a in self.agents}
        self.cluster_manager.elect_heads(init_scores, self.energy)

        # ADMM state
        self.z_R      = {a: 0.0 for a in self.agents}
        self.z_Q      = {a: 0.0 for a in self.agents}
        self.lambda_R = {a: 0.0 for a in self.agents}
        self.lambda_Q = {a: 0.0 for a in self.agents}
        self.r_inter  = {a: 0.0 for a in self.agents}
        self.r_ema    = 0.0
        self.s_ema    = 0.0
        self.last_primal_residual = 0.0
        self.last_dual_residual   = 0.0
        self.last_z_R  = 0.0
        self.last_z_Q  = 0.0
        self.last_jain = 1.0

        # Certificate state
        self.cert_comm_deficit  = {a: 0.0 for a in self.agents}
        self.cert_sense_deficit = {a: 0.0 for a in self.agents}
        self.cert_workload      = {a: 0.0 for a in self.agents}

        if self.critic_selection_step == 0:
            self.critic_duty_count = {a: 0   for a in self.agents}
            self.critic_duty_share = {a: 0.0 for a in self.agents}

        self.last_rates        = {a: 0.0 for a in self.agents}
        self.last_sensing      = {a: 0.0 for a in self.agents}
        self.last_powers       = {a: 0.0 for a in self.agents}
        self.last_interference = {a: 0.0 for a in self.agents}
        self.last_distortion   = {a: 0.0 for a in self.agents}
        self.last_papr         = {a: 0.0 for a in self.agents}

        return self._get_obs(), {}

    # ======================================================================
    # _get_obs()  — 14-dim per-agent observation
    # ======================================================================
    def _get_obs(self):
        obs    = {}
        t_norm = self.step_count / max(self.horizon, 1)
        num_seg_norm = max(self.num_clusters - 1, 1)

        for a in self.agents:
            h_mag   = float(np.linalg.norm(self.channel[a]))
            zR_feat = float(np.tanh(self.z_R[a] / 20.0))
            zQ_feat = float(np.tanh(self.z_Q[a]))
            seg_id  = self.cluster_manager.cluster_ids.get(a, 0)
            seg_norm = float(seg_id) / num_seg_norm       # ∈ [0, 1]
            r_inter_feat = float(np.tanh(self.r_inter[a]))

            obs[a] = np.array([
                float(np.tanh(h_mag)),
                float(self.energy[a]),
                float(self.phase_noise[a]),
                float(self.timing_jitter_var[a] * 1e9),
                float(self.pa_coeff[a]),
                float(self.clock_speed[a]),
                float(np.tanh(self.interference[a])),
                zR_feat,
                zQ_feat,
                float(self.positions[a][0] / self.region_size),
                float(self.positions[a][1] / self.region_size),
                float(t_norm),
                seg_norm,
                r_inter_feat,
            ], dtype=np.float32)
        return obs

    # ======================================================================
    # _update_channel()  — OTFS canyon path sampling
    # ======================================================================
    def _update_channel(self, a: str):
        """
        Generate sparse delay-Doppler paths for agent a using canyon geometry.
        Replaces AR(1) Rayleigh tap generation.
        """
        d = max(float(np.linalg.norm(self.positions[a] - self.rx_pos)), 0.5)
        self.distance[a] = d

        # Canyon blockage attenuation between UAV a and receiver
        canyon_att = blockage_attenuation(
            self.positions[a], self.rx_pos,
            self.canyon_buildings, att_db=20.0,
        )

        rng = np.random.default_rng(
            int(abs(hash(a + str(self.step_count)))) % (2**31)
        )

        h_eff, paths, _ = canyon_path_sampling(
            distance=d,
            canyon_factor=canyon_att,
            PL0=self.PL0,
            alpha_pl=self.alpha,
            d0=self.d0,
            shadow_db=self.shadow_db[a],
            num_paths=4,
            M=self.otfs_M,
            N=self.otfs_N,
            rng=rng,
        )

        self.otfs_h_eff[a] = h_eff
        self.otfs_paths[a] = paths

        # Keep self.channel as a 2-dim slice for backward-compat with obs
        self.channel[a] = h_eff[:self.channel_dim].astype(np.complex64)

    # ======================================================================
    # step()
    # ======================================================================
    def step(self, actions):
        rewards      = {}
        rates        = {}
        sensing      = {}
        powers       = {}
        dps          = {}
        p_dist       = {}
        interference = {}
        beamformers  = {}

        # ------------------------------------------------------------------
        # 1) Oscillator / impairment evolution
        # ------------------------------------------------------------------
        Ts = 1.0
        for a in self.agents:
            eff_Ts = Ts * (1.0 + self.clock_skew[a])
            self.phase[a] += 2.0 * np.pi * self.cfo[a] * eff_Ts
            self.phase[a] += float(np.random.normal(
                0.0, np.sqrt(max(self.phase_noise[a], 1e-12))))
            self.phase[a] = (self.phase[a] + np.pi) % (2.0 * np.pi) - np.pi

        # ------------------------------------------------------------------
        # 2) Mobility update
        # ------------------------------------------------------------------
        N = len(self.agents)
        for i, a in enumerate(self.agents):
            case = str(self.motion_case)
            if case == "uav0_stationary":  case = "two_move"
            if case == "uav01_stationary": case = "one_move"

            if   case == "all_move":  moving = True
            elif case == "two_move":  moving = (N <= 2) or (a not in {self.agents[0]})
            elif case == "one_move":  moving = (a == self.agents[-1])
            else:                     moving = True

            if moving:
                angle = (self.orbit_phase_offset
                         + self.omega * self.step_count
                         + i * (2.0 * np.pi / N))
                self.positions[a] = self.center + self.radius * np.array(
                    [np.cos(angle), np.sin(angle)], dtype=np.float32)

        # ------------------------------------------------------------------
        # 2b) Canyon cluster re-assignment after movement
        # ------------------------------------------------------------------
        def _seg_fn(pos):
            return get_segment(pos, self.canyon_segment_boundaries)

        self.cluster_manager.assign_clusters(self.positions, _seg_fn)
        crossings = self.cluster_manager.detect_boundary_crossings()
        self.cluster_manager.update_gateways(crossings)

        # ------------------------------------------------------------------
        # 3) OTFS channel update
        # ------------------------------------------------------------------
        for a in self.agents:
            if self.fading_on:
                self._update_channel(a)
            else:
                d  = max(float(np.linalg.norm(self.positions[a] - self.rx_pos)), 0.5)
                self.distance[a] = d
                pl = self.PL0 * (d / self.d0) ** (-self.alpha)
                h0 = np.sqrt(pl) * np.ones(self.channel_dim, dtype=np.complex64)
                self.channel[a]   = h0
                self.otfs_h_eff[a] = np.concatenate([
                    h0, np.zeros(self.otfs_M * self.otfs_N - self.channel_dim,
                                 dtype=np.complex64)
                ])
                self.otfs_paths[a] = [(0, 0, complex(float(np.sqrt(pl))))]

        # ------------------------------------------------------------------
        # 4) Parse actions
        # ------------------------------------------------------------------
        for a in self.agents:
            act = np.asarray(actions[a], dtype=np.float32).ravel()
            if act.size < 3:
                raise ValueError(f"{a}: need [P, w1, w2], got size {act.size}")

            p_cmd = float(np.clip(act[0], 0.0, 1.0))
            p     = float(np.clip(p_cmd, 0.0, self.max_power * self.energy[a]))
            dp    = p - self.prev_power[a]
            self.prev_power[a] = p

            w = act[1:3].astype(np.float64)
            n = np.linalg.norm(w)
            w = w / n if n >= 1e-8 else np.array([1.0, 0.0])

            beamformers[a] = w
            powers[a]      = p
            dps[a]         = dp

        # ------------------------------------------------------------------
        # 5) Energy depletion
        # ------------------------------------------------------------------
        for a in self.agents:
            self.energy[a] = max(self.energy[a] - powers[a] / 100.0, 0.0)

        # ------------------------------------------------------------------
        # 6) Canyon-aware interference
        #    Intra-segment: direct coupling; inter-segment: blocked leakage
        # ------------------------------------------------------------------
        for a in self.agents:
            seg_a   = self.cluster_manager.cluster_ids[a]
            I_intra = 0.0
            I_inter = 0.0
            for b in self.agents:
                if b == a:
                    continue
                seg_b = self.cluster_manager.cluster_ids[b]
                att   = blockage_attenuation(
                    self.positions[a], self.positions[b],
                    self.canyon_buildings, att_db=20.0,
                )
                h_b      = self.otfs_h_eff[b][:self.channel_dim]
                w_b      = beamformers.get(b, np.array([1.0, 0.0]))
                cross_g  = float(np.abs(np.vdot(h_b, w_b)) ** 2)
                I_link   = att * powers.get(b, 0.0) * cross_g * 0.05
                if seg_b == seg_a:
                    I_intra += I_link
                else:
                    I_inter += I_link * 0.01   # inter-segment leakage
            interference[a]      = float(I_intra + I_inter)
            self.interference[a] = interference[a]

        # ------------------------------------------------------------------
        # 7) OTFS SINR, diversity gain, rates, and sensing  (Eqs 1-4)
        # ------------------------------------------------------------------
        for a in self.agents:
            phase_att  = np.exp(-self.phase_noise[a])
            timing_att = np.exp(-self.kappa_t * self.timing_jitter_var[a])
            p_dist[a]  = float(self.pa_coeff[a] * (powers[a] ** 3))

            base_sinr = compute_otfs_sinr(
                h_eff=self.otfs_h_eff[a],
                beamformer=beamformers[a],
                power=powers[a] * phase_att * timing_att,
                noise=self.noise,
                pa_distortion=p_dist[a],
                interference=interference[a],
            )

            div_gain = compute_otfs_diversity_gain(
                self.otfs_paths[a], self.otfs_M, self.otfs_N
            )
            sinr_a    = base_sinr * div_gain
            rates[a]  = float(self.bandwidth * np.log2(1.0 + sinr_a))

            # Delay-Doppler grid SNR as sensing metric
            sensing[a] = float(compute_delay_doppler_snr(
                h_eff=self.otfs_h_eff[a],
                beamformer=beamformers[a],
                power=powers[a],
                noise=self.sensing_noise,
            ))

        # ------------------------------------------------------------------
        # 8) PAPR computation with WFrFT reduction
        # ------------------------------------------------------------------
        for a in self.agents:
            raw_papr = compute_papr(self.otfs_M, self.otfs_N, self.otfs_paths[a])
            self.last_papr[a] = wfrft_papr_reduction(raw_papr, self.alpha_wfrft)

        # ------------------------------------------------------------------
        # 9) Two-level ADMM
        # ------------------------------------------------------------------
        lambda_R_old = self.lambda_R.copy()
        lambda_Q_old = self.lambda_Q.copy()
        gamma        = 0.5

        rates_norm = {a: rates[a] / self.bandwidth for a in self.agents}
        max_Q      = max(max(sensing.values()), 1e-8)
        sensing_norm = {a: sensing[a] / max_Q for a in self.agents}

        # ── Level 1: Intra-cluster consensus ─────────────────────────────
        z_R_seg: dict = {}
        z_Q_seg: dict = {}
        for seg in range(self.num_clusters):
            members = self.cluster_manager.get_cluster_members(seg)
            if not members:
                z_R_seg[seg] = 0.0
                z_Q_seg[seg] = 0.0
                continue
            r_vals = [rates_norm[a]   for a in members]
            q_vals = [sensing_norm[a] for a in members]
            z_R_seg[seg] = max(0.01,
                               (1 - gamma) * float(np.mean(r_vals))
                               + gamma       * float(np.min(r_vals)))
            z_Q_seg[seg] = ((1 - gamma) * float(np.mean(q_vals))
                            + gamma       * float(np.min(q_vals)))

        # Update z_R/z_Q per agent from their segment consensus
        for a in self.agents:
            seg = self.cluster_manager.cluster_ids[a]
            self.z_R[a] = z_R_seg[seg]
            self.z_Q[a] = z_Q_seg[seg]

        # Dual update with rho_intra
        for a in self.agents:
            self.lambda_R[a] = float(np.clip(
                lambda_R_old[a] + self.rho_intra * (rates_norm[a] - self.z_R[a]),
                -self.LAMBDA_MAX_R, self.LAMBDA_MAX_R))
            self.lambda_Q[a] = float(np.clip(
                lambda_Q_old[a] + self.rho_intra * (sensing_norm[a] - self.z_Q[a]),
                -self.LAMBDA_MAX_Q, self.LAMBDA_MAX_Q))

        # ── Level 2: Inter-cluster consensus (cluster heads only) ─────────
        head_z_R = {seg: z_R_seg[seg]
                    for seg, head in self.cluster_manager.cluster_heads.items()
                    if head is not None}
        head_z_Q = {seg: z_Q_seg[seg]
                    for seg, head in self.cluster_manager.cluster_heads.items()
                    if head is not None}

        if head_z_R:
            r_hvals = list(head_z_R.values())
            q_hvals = list(head_z_Q.values())
            z_R_global = max(0.01, (1 - gamma) * float(np.mean(r_hvals))
                                   + gamma       * float(np.min(r_hvals)))
            z_Q_global = ((1 - gamma) * float(np.mean(q_hvals))
                          + gamma       * float(np.min(q_hvals)))

            # Inter-cluster dual update for cluster heads
            for seg, head in self.cluster_manager.cluster_heads.items():
                if head is None:
                    continue
                seg_z = z_R_seg.get(seg, z_R_global)
                self.lambda_R[head] = float(np.clip(
                    self.lambda_R[head] + self.rho_inter * (seg_z - z_R_global),
                    -self.LAMBDA_MAX_R, self.LAMBDA_MAX_R))

            # r_inter per agent: deviation of their segment from global consensus
            for a in self.agents:
                seg       = self.cluster_manager.cluster_ids[a]
                seg_z     = z_R_seg.get(seg, z_R_global)
                self.r_inter[a] = float(seg_z - z_R_global)
        else:
            z_R_global = float(np.mean(list(z_R_seg.values()))) if z_R_seg else 0.01
            z_Q_global = float(np.mean(list(z_Q_seg.values()))) if z_Q_seg else 0.0
            for a in self.agents:
                self.r_inter[a] = 0.0

        # Elect cluster heads from this step's scores for next step
        scores_now = self.compute_weighted_critic_scores()
        self.cluster_manager.elect_heads(scores_now, self.energy)

        # Residuals (using intra-cluster values for primal, inter for dual)
        primal_R = float(np.sqrt(np.mean(
            [(rates_norm[a]   - self.z_R[a])**2 for a in self.agents])))
        primal_Q = float(np.sqrt(np.mean(
            [(sensing_norm[a] - self.z_Q[a])**2 for a in self.agents])))
        primal_res = float(np.sqrt(primal_R**2 + primal_Q**2))

        z_R_prev = self.last_z_R
        z_Q_prev = self.last_z_Q
        dual_res  = float(self.rho_intra * np.sqrt(
            (z_R_global - z_R_prev)**2 + (z_Q_global - z_Q_prev)**2))

        # Adaptive ρ_intra
        if self.step_count % self.rho_update_period == 0:
            if primal_res > self.rho_ratio * (dual_res + 1e-12):
                self.rho_intra = min(self.rho_intra * self.rho_up, self.rho_max)
            elif dual_res > self.rho_ratio * (primal_res + 1e-12):
                self.rho_intra = max(self.rho_intra * self.rho_down, self.rho_min)
            self.rho = self.rho_intra

        self.r_ema = (1 - self.res_ema) * self.r_ema + self.res_ema * primal_res
        self.s_ema = (1 - self.res_ema) * self.s_ema + self.res_ema * dual_res
        self.last_primal_residual = primal_res
        self.last_dual_residual   = dual_res
        self.last_z_R  = z_R_global
        self.last_z_Q  = z_Q_global
        self.last_jain = self._jain_index(rates)

        # ------------------------------------------------------------------
        # 10) Reward
        # ------------------------------------------------------------------
        for a in self.agents:
            R_tilde  = rates[a] / self.bandwidth
            zR_tilde = self.z_R[a]
            Q_norm   = sensing_norm[a]
            zQ_i     = self.z_Q[a]

            fair_R     = self.eta_R * (R_tilde - zR_tilde) ** 2
            fair_Q     = self.eta_Q * (Q_norm  - zQ_i)    ** 2
            jain_bonus = 2.0 * self.last_jain

            r_i = (
                self.nu[a] * (self.alpha_comm * R_tilde
                              + self.beta_sense * sensing[a])
                - self.mu_power    * powers[a]
                - self.xi_clock    * self.clock_speed[a]
                - fair_R
                - fair_Q
                - self.chi_dist    * p_dist[a]
                - self.omega_phase * self.phase_noise[a]
                - self.zeta_timing * self.timing_jitter_var[a]
                + jain_bonus
            )
            r_i -= self.dp_w * (dps[a] ** 2)
            rewards[a] = float(self.reward_scale * r_i)

        # ------------------------------------------------------------------
        # 11) Termination
        # ------------------------------------------------------------------
        self.step_count += 1
        done = (self.step_count >= self.horizon
                or any(self.energy[a] <= 0.0 for a in self.agents))

        self.last_rates        = dict(rates)
        self.last_sensing      = dict(sensing)
        self.last_powers       = dict(powers)
        self.last_interference = dict(interference)
        self.last_distortion   = dict(p_dist)

        self.update_certificates(rates_norm, sensing_norm, powers)

        return (
            self._get_obs(),
            rewards,
            {a: done for a in self.agents},
            {a: False for a in self.agents},
            {}
        )

    # ======================================================================
    # Certificate Update (Step 1)
    # ======================================================================
    def update_certificates(self, rates_norm, sensing_norm, powers):
        alpha = self.cert_ema
        for a in self.agents:
            comm_def  = max(0.0, self.z_R[a] - rates_norm.get(a, 0.0))
            sense_def = max(0.0, self.z_Q[a] - sensing_norm.get(a, 0.0))
            self.cert_comm_deficit[a]  = (1-alpha) * self.cert_comm_deficit[a]  + alpha * comm_def
            self.cert_sense_deficit[a] = (1-alpha) * self.cert_sense_deficit[a] + alpha * sense_def
            self.cert_workload[a]      = (1-alpha) * self.cert_workload[a]       + alpha * float(powers.get(a, 0.0))

        total = max(self.critic_selection_step, 1)
        for a in self.agents:
            self.critic_duty_share[a] = self.critic_duty_count.get(a, 0) / total

    # ======================================================================
    # Distributed Critic Selection
    # ======================================================================
    def compute_weighted_critic_scores(self) -> dict:
        """
        Compute per-agent weighted scores Q_i(t) with canyon component.

        Canyon component (alpha_canyon):  prefer agents that are the
        highest-scoring candidate within their own segment — i.e., agents
        well-positioned to serve as cluster head.
        """
        eps = 1e-8
        N   = len(self.agents)
        if N == 0:
            return {}

        E_arr = np.array([self.energy.get(a, 1.0)              for a in self.agents])
        L_arr = np.array([1.0 - self.critic_duty_share.get(a, 0.0) for a in self.agents])
        C_arr = np.array([self.clock_speed.get(a, 1.0)         for a in self.agents])
        S_arr = np.array([float(np.linalg.norm(self.channel.get(a, np.ones(self.channel_dim))))
                          for a in self.agents])

        centroid = np.mean(
            np.stack([self.positions[a] for a in self.agents]), axis=0)
        dist_arr = np.array([
            float(np.linalg.norm(self.positions[a] - centroid))
            for a in self.agents
        ])
        max_dist = float(dist_arr.max()) + eps
        P_arr    = 1.0 - dist_arr / max_dist

        E_arr = np.clip(E_arr, 0.0, 1.0)
        L_arr = np.clip(L_arr, 0.0, 1.0)

        def _norm01(v):
            lo, hi = v.min(), v.max()
            return (v - lo) / (hi - lo + eps)

        C_arr = _norm01(C_arr)
        S_arr = _norm01(S_arr)

        alpha_E      = getattr(self, "_cfg_alpha_E",      0.25)
        alpha_L      = getattr(self, "_cfg_alpha_L",      0.20)
        alpha_C      = getattr(self, "_cfg_alpha_C",      0.15)
        alpha_S      = getattr(self, "_cfg_alpha_S",      0.20)
        alpha_P      = getattr(self, "_cfg_alpha_P",      0.10)
        alpha_W      = getattr(self, "_cfg_alpha_W",      0.10)
        alpha_F      = getattr(self, "_cfg_alpha_F",      0.15)
        alpha_canyon = getattr(self, "_cfg_alpha_canyon", 0.15)
        e_thr        = getattr(self, "_cfg_energy_thr",   0.10)
        d_thr        = getattr(self, "_cfg_duty_thr",     0.25)

        W_arr = np.ones(N)
        for i, a in enumerate(self.agents):
            en = self.energy.get(a, 1.0)
            ds = self.critic_duty_share.get(a, 0.0)
            if en < e_thr:
                W_arr[i] *= max(0.0, en / (e_thr + eps))
            if ds > d_thr:
                excess = (ds - d_thr) / (1.0 - d_thr + eps)
                W_arr[i] *= max(0.0, 1.0 - excess)
        W_arr = np.clip(W_arr, 0.0, 1.0)

        if alpha_F > 0.0 and hasattr(self, "last_rates"):
            rates_bw = np.array([
                self.last_rates.get(a, 0.0) / (self.bandwidth + eps)
                for a in self.agents
            ])
            zR_arr = np.array([self.z_R.get(a, 0.0) for a in self.agents])
            underservice = np.maximum(0.0, zR_arr - rates_bw)
            F_arr = _norm01(underservice)
        else:
            F_arr = np.zeros(N)

        # Canyon component: score how well each agent ranks within its segment
        # (proxy for cluster-head candidacy inside the segment)
        base_Q = (alpha_E * E_arr + alpha_L * L_arr + alpha_C * C_arr
                  + alpha_S * S_arr + alpha_P * P_arr + alpha_W * W_arr
                  + alpha_F * F_arr)

        canyon_arr = np.zeros(N)
        if alpha_canyon > 0.0:
            for seg in range(self.num_clusters):
                members = self.cluster_manager.get_cluster_members(seg)
                if len(members) <= 1:
                    # Single agent in segment: already highest in segment
                    for a in members:
                        i = self.agents.index(a)
                        canyon_arr[i] = 1.0
                    continue
                seg_scores = np.array([
                    base_Q[self.agents.index(a)] for a in members
                ])
                seg_min, seg_max = seg_scores.min(), seg_scores.max()
                for j, a in enumerate(members):
                    i = self.agents.index(a)
                    canyon_arr[i] = (seg_scores[j] - seg_min) / (seg_max - seg_min + eps)

        Q_arr = base_Q + alpha_canyon * canyon_arr

        scores = {a: float(Q_arr[i]) for i, a in enumerate(self.agents)}
        self.last_weighted_scores = scores
        self.last_weighted_components = {
            a: {
                "E": float(E_arr[i]), "L": float(L_arr[i]),
                "C": float(C_arr[i]), "S": float(S_arr[i]),
                "P": float(P_arr[i]), "W": float(W_arr[i]),
                "F": float(F_arr[i]), "Canyon": float(canyon_arr[i]),
                "Q": float(Q_arr[i]),
            }
            for i, a in enumerate(self.agents)
        }
        return scores

    def select_active_critic(self, update_step: int = None,
                             global_step: int = None) -> str:
        """
        Select critic host per critic_mode.  In 'weighted' mode the elected
        host is the cluster head of the highest-scoring segment.
        """
        if global_step is not None and update_step is None:
            update_step = global_step
        if update_step is None:
            update_step = self.critic_selection_step

        N = len(self.agents)
        if N == 0:
            return self.default_leader_uav

        mode = self.critic_mode

        if mode == "fixed":
            selected = self.default_leader_uav

        elif mode == "round_robin":
            selected = self.agents[update_step % N]

        elif mode == "weighted":
            scores  = self.compute_weighted_critic_scores()
            e_thr   = getattr(self, "_cfg_energy_thr", 0.10)

            # Per-segment election: elect best agent within each segment,
            # then return the globally highest among segment heads.
            best_global     = None
            best_score_global = -1.0
            for seg in range(self.num_clusters):
                members  = self.cluster_manager.get_cluster_members(seg)
                eligible = [a for a in members
                            if self.energy.get(a, 1.0) >= e_thr]
                if not eligible:
                    eligible = members
                if not eligible:
                    continue
                seg_best  = max(eligible, key=lambda a: scores.get(a, 0.0))
                seg_score = scores.get(seg_best, 0.0)
                if seg_score > best_score_global:
                    best_score_global = seg_score
                    best_global       = seg_best

            if best_global is None:
                eligible = [a for a in self.agents
                            if self.energy.get(a, 1.0) >= e_thr]
                pool = eligible if eligible else self.agents
                best_global = max(pool, key=lambda a: scores.get(a, 0.0))

            selected = best_global

        else:
            selected = self.default_leader_uav

        self.active_critic_agent = selected
        self.critic_duty_count[selected] = self.critic_duty_count.get(selected, 0) + 1
        self.critic_selection_step += 1

        total = max(self.critic_selection_step, 1)
        for a in self.agents:
            self.critic_duty_share[a] = self.critic_duty_count.get(a, 0) / total

        return selected

    def configure_fairness_weights(self, eta_R: float = 3.0, eta_Q: float = 1.5):
        self.eta_R = float(eta_R)
        self.eta_Q = float(eta_Q)

    def configure_weighted_selector(
        self,
        alpha_E:          float = 0.25,
        alpha_L:          float = 0.20,
        alpha_C:          float = 0.15,
        alpha_S:          float = 0.20,
        alpha_P:          float = 0.10,
        alpha_W:          float = 0.10,
        alpha_F:          float = 0.15,
        alpha_canyon:     float = 0.15,
        energy_threshold: float = 0.10,
        duty_threshold:   float = 0.25,
    ):
        self._cfg_alpha_E      = alpha_E
        self._cfg_alpha_L      = alpha_L
        self._cfg_alpha_C      = alpha_C
        self._cfg_alpha_S      = alpha_S
        self._cfg_alpha_P      = alpha_P
        self._cfg_alpha_W      = alpha_W
        self._cfg_alpha_F      = alpha_F
        self._cfg_alpha_canyon = alpha_canyon
        self._cfg_energy_thr   = energy_threshold
        self._cfg_duty_thr     = duty_threshold

    # ======================================================================
    # Step 4 — Safe Action Projection
    # ======================================================================
    def project_safe_actions(self, actions: dict, noise_std: float = 0.0) -> dict:
        safe = {}
        for a in self.agents:
            if a not in actions:
                continue
            act    = np.asarray(actions[a], dtype=np.float32).copy()
            p_eff  = self.max_power * max(float(self.energy.get(a, 1.0)), 0.0)
            act[0] = float(np.clip(act[0], 0.0, p_eff))
            if act.size > 1:
                w = np.clip(act[1:], -1.0, 1.0)
                n = float(np.linalg.norm(w))
                act[1:] = w / n if n >= 1e-8 else np.array([1.0, 0.0], dtype=np.float32)
            safe[a] = act
        return safe

    # ======================================================================
    # Helpers
    # ======================================================================
    def _jain_index(self, rates: dict) -> float:
        vals = np.array(list(rates.values()), dtype=np.float64)
        if vals.size == 0 or np.sum(vals**2) < 1e-15:
            return 1.0
        return float(np.sum(vals)**2 / (len(vals) * np.sum(vals**2)))

    def get_certificate_summary(self) -> dict:
        return {
            "cert_comm_deficit_mean":  float(np.mean(list(self.cert_comm_deficit.values()))),
            "cert_sense_deficit_mean": float(np.mean(list(self.cert_sense_deficit.values()))),
            "cert_workload_mean":      float(np.mean(list(self.cert_workload.values()))),
            "active_critic":           self.active_critic_agent,
            "duty_share":              dict(self.critic_duty_share),
            "cluster_heads":           dict(self.cluster_manager.cluster_heads),
            "mean_papr_db":            float(np.mean(list(self.last_papr.values()))),
        }

    def scenario_string(self) -> str:
        rx_x, rx_y = float(self.rx_pos[0]), float(self.rx_pos[1])
        return (
            f"N={len(self.agents)} | {self.motion_case} | {self.channel_model} | "
            f"critic_mode={self.critic_mode} | "
            f"active_critic={self.active_critic_agent} | "
            f"num_clusters={self.num_clusters} | "
            f"otfs_M={self.otfs_M} otfs_N={self.otfs_N} | "
            f"rho_intra={self.rho_intra:.4f} rho_inter={self.rho_inter:.4f} | "
            f"rx=({rx_x:.0f},{rx_y:.0f})"
        )
