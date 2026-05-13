"""
train_modelOTFS.py  —  Unified trainer for all 4 UAV JSC model variants
                        with OTFS channel + canyon clustering.

Model variants
──────────────────────────────────────────────────────────────────────
  original  orgenv  + fixed critic  + 12-dim obs + no cert reward
  cert      certenvOTFS + fixed     + 17-dim obs + cert reward
  dc        dcenvOTFS   + weighted  + 14-dim obs + no cert reward
  dccert    certenvOTFS + weighted  + 17-dim obs + cert reward

Results saved to:
  {results_dir}/{model_type}_N{N}_s{seed}_{metric}.npy

Usage:
  python train_modelOTFS.py --model_type dc   --num_uavs 3
  python train_modelOTFS.py --model_type cert --num_uavs 3 --seed 1
  python train_modelOTFS.py --model_type dccert --num_uavs 5 --otfs_M 32
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="UAV JSC OTFS Unified Trainer")
parser.add_argument("--model_type", type=str, default="original",
                    choices=["original", "cert", "dc", "dccert"])
parser.add_argument("--num_uavs",    type=int,   default=3)
parser.add_argument("--episodes",    type=int,   default=None)
parser.add_argument("--results_dir", type=str,   default="results")
parser.add_argument("--seed",        type=int,   default=0)

# Hard-certificate hyperparameters
parser.add_argument("--cert_tau",    type=float, default=0.25)
parser.add_argument("--cert_alpha",  type=float, default=0.40)
parser.add_argument("--cert_lambda", type=float, default=0.5)

# Weighted critic weights
parser.add_argument("--alpha_E",          type=float, default=0.25)
parser.add_argument("--alpha_L",          type=float, default=0.20)
parser.add_argument("--alpha_C",          type=float, default=0.15)
parser.add_argument("--alpha_S",          type=float, default=0.20)
parser.add_argument("--alpha_P",          type=float, default=0.10)
parser.add_argument("--alpha_W",          type=float, default=0.10)
parser.add_argument("--energy_threshold", type=float, default=0.10)
parser.add_argument("--duty_threshold",   type=float, default=0.50)

# OTFS parameters
parser.add_argument("--otfs_M",       type=int,   default=32,
                    help="Number of OTFS delay bins")
parser.add_argument("--otfs_N",       type=int,   default=16,
                    help="Number of OTFS Doppler bins")
parser.add_argument("--wfrft_alpha",  type=float, default=0.9,
                    help="WFrFT fractional order for PAPR reduction (0–1)")

# Canyon / cluster parameters
parser.add_argument("--num_clusters",   type=int,   default=3,
                    help="Number of canyon segments")
parser.add_argument("--canyon_layout",  type=str,   default=None,
                    help="Path to canyon geometry JSON config (default: built-in)")
parser.add_argument("--rho_intra",      type=float, default=0.1,
                    help="ADMM intra-cluster penalty ρ_intra")
parser.add_argument("--rho_inter",      type=float, default=0.05,
                    help="ADMM inter-cluster penalty ρ_inter")
parser.add_argument("--alpha_canyon",   type=float, default=0.15,
                    help="Canyon component weight for critic selector")

args = parser.parse_args()

np.random.seed(args.seed)
torch.manual_seed(args.seed)

# ---------------------------------------------------------------------------
# Per-variant configuration
# ---------------------------------------------------------------------------
# obs_dim updated for OTFS: dc/original 14-dim, cert/dccert 17-dim
MODEL_CONFIGS = {
    "original": dict(env_type="org",  obs_dim=14, critic_mode="fixed",    use_proj=False),
    "cert":     dict(env_type="cert", obs_dim=17, critic_mode="fixed",    use_proj=True),
    "dc":       dict(env_type="dc",   obs_dim=14, critic_mode="weighted", use_proj=True),
    "dccert":   dict(env_type="cert", obs_dim=17, critic_mode="weighted", use_proj=True),
}
cfg = MODEL_CONFIGS[args.model_type]

EPISODE_BUDGET = {2: 500, 3: 600, 5: 1000, 20: 1000}
NUM_UAVS  = args.num_uavs
episodes  = args.episodes if args.episodes is not None else EPISODE_BUDGET.get(NUM_UAVS, 600)
max_steps        = 100
batch_size       = 512
start_steps      = 5000
updates_per_step = 1
gamma = 0.95
tau   = 0.01

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CRITIC_HIDDEN = min(128 * max(1, NUM_UAVS // 5), 512)
print(f"[train] critic_hidden_dim={CRITIC_HIDDEN} (scaled for N={NUM_UAVS})")
os.makedirs(args.results_dir, exist_ok=True)

print(f"[train] model={args.model_type} | N={NUM_UAVS} | seed={args.seed} | "
      f"episodes={episodes} | batch={batch_size} | critic_mode={cfg['critic_mode']} | "
      f"obs_dim={cfg['obs_dim']} | device={device} | "
      f"otfs_M={args.otfs_M} otfs_N={args.otfs_N} wfrft_alpha={args.wfrft_alpha} | "
      f"num_clusters={args.num_clusters} rho_intra={args.rho_intra} rho_inter={args.rho_inter}")

# ---------------------------------------------------------------------------
# Environment construction
# ---------------------------------------------------------------------------
_otfs_kwargs = dict(
    otfs_M=args.otfs_M,
    otfs_N=args.otfs_N,
    alpha_wfrft=args.wfrft_alpha,
    num_clusters=args.num_clusters,
    canyon_layout=args.canyon_layout,
    rho_intra=args.rho_intra,
    rho_inter=args.rho_inter,
)

if cfg["env_type"] == "org":
    # Original baseline: use orgenv (no OTFS changes) but keep obs_dim match
    # by importing dcenvOTFS under the original scenario.
    from dcenvOTFS import UAVJSCEnv
    env = UAVJSCEnv(num_uavs=NUM_UAVS, motion_case="all_move",
                    critic_mode="fixed", **_otfs_kwargs)

elif cfg["env_type"] == "dc":
    from dcenvOTFS import UAVJSCEnv
    env = UAVJSCEnv(num_uavs=NUM_UAVS, motion_case="all_move",
                    critic_mode=cfg["critic_mode"], **_otfs_kwargs)
    env.configure_weighted_selector(
        alpha_E=args.alpha_E, alpha_L=args.alpha_L,
        alpha_C=args.alpha_C, alpha_S=args.alpha_S,
        alpha_P=args.alpha_P, alpha_W=args.alpha_W,
        alpha_canyon=args.alpha_canyon,
        energy_threshold=args.energy_threshold,
        duty_threshold=args.duty_threshold,
    )

elif cfg["env_type"] == "cert":
    from certenvOTFS import CertUAVJSCEnv
    env = CertUAVJSCEnv(
        num_uavs=NUM_UAVS, motion_case="all_move",
        critic_mode=cfg["critic_mode"],
        cert_tau=args.cert_tau,
        cert_alpha=args.cert_alpha,
        cert_lambda=args.cert_lambda,
        **_otfs_kwargs,
    )
    if cfg["critic_mode"] == "weighted":
        env.configure_weighted_selector(
            alpha_E=args.alpha_E, alpha_L=args.alpha_L,
            alpha_C=args.alpha_C, alpha_S=args.alpha_S,
            alpha_P=args.alpha_P, alpha_W=args.alpha_W,
            alpha_canyon=args.alpha_canyon,
            energy_threshold=args.energy_threshold,
            duty_threshold=args.duty_threshold,
        )

agents         = env.possible_agents[:]
N              = len(agents)
obs_dim        = cfg["obs_dim"]
act_dim        = env.action_spaces[agents[0]].shape[0]
global_obs_dim = obs_dim * N
joint_act_dim  = act_dim * N

from dcmodelsOTFS import DeterministicActor, CentralizedQCritic, SafeActionProjector

# Cluster formation is initialised inside env.__init__ → reset().
# The cluster_manager.cluster_ids and cluster_heads are already populated.

# ---------------------------------------------------------------------------
# Replay Buffer
# ---------------------------------------------------------------------------
class ReplayBuffer:
    def __init__(self, max_size: int = 200_000):
        self.max_size = max_size
        self.ptr  = 0
        self.size = 0
        self.s  = np.zeros((max_size, global_obs_dim), dtype=np.float32)
        self.a  = np.zeros((max_size, joint_act_dim),  dtype=np.float32)
        self.r  = np.zeros((max_size, 1),              dtype=np.float32)
        self.s2 = np.zeros((max_size, global_obs_dim), dtype=np.float32)
        self.d  = np.zeros((max_size, 1),              dtype=np.float32)
        self.w  = np.ones( (max_size, 1),              dtype=np.float32)

    def add(self, s, a, r, s2, done, w=1.0):
        self.s [self.ptr] = s
        self.a [self.ptr] = a
        self.r [self.ptr] = r
        self.s2[self.ptr] = s2
        self.d [self.ptr] = float(done)
        self.w [self.ptr] = float(w)
        self.ptr  = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, n):
        idx = np.random.randint(0, self.size, size=n)
        return (
            torch.tensor(self.s [idx], dtype=torch.float32, device=device),
            torch.tensor(self.a [idx], dtype=torch.float32, device=device),
            torch.tensor(self.r [idx], dtype=torch.float32, device=device),
            torch.tensor(self.s2[idx], dtype=torch.float32, device=device),
            torch.tensor(self.d [idx], dtype=torch.float32, device=device),
            torch.tensor(self.w [idx], dtype=torch.float32, device=device),
        )


buffer = ReplayBuffer()

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
actors = {
    a: DeterministicActor(obs_dim=obs_dim, w_dim=act_dim - 1).to(device)
    for a in agents
}
actor_targets = {
    a: DeterministicActor(obs_dim=obs_dim, w_dim=act_dim - 1).to(device)
    for a in agents
}
for a in agents:
    actor_targets[a].load_state_dict(actors[a].state_dict())

actor_opts = {
    a: optim.Adam(actors[a].parameters(), lr=3e-4)
    for a in agents
}

critic        = CentralizedQCritic(global_obs_dim, joint_act_dim,
                                   hidden_dim=CRITIC_HIDDEN).to(device)
critic_target = CentralizedQCritic(global_obs_dim, joint_act_dim,
                                   hidden_dim=CRITIC_HIDDEN).to(device)
critic_target.load_state_dict(critic.state_dict())
critic_opt = optim.Adam(critic.parameters(), lr=1e-4)

projector = SafeActionProjector(max_power=env.max_power, act_dim=act_dim)

print(f"[train] global_obs_dim={global_obs_dim} | joint_act_dim={joint_act_dim} | "
      f"actor params={sum(p.numel() for p in actors[agents[0]].parameters()):,} | "
      f"critic params={sum(p.numel() for p in critic.parameters()):,}")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def soft_update(net, target):
    for p, tp in zip(net.parameters(), target.parameters()):
        tp.data.mul_(1 - tau).add_(tau * p.data)


def obs_to_global(obs_dict: dict) -> np.ndarray:
    return np.concatenate([obs_dict[a] for a in agents]).astype(np.float32)


def act_dict_to_joint(act_dict: dict) -> np.ndarray:
    return np.concatenate([act_dict[a] for a in agents]).astype(np.float32)


def split_global_obs(S: torch.Tensor):
    return [S[:, k * obs_dim:(k + 1) * obs_dim] for k in range(N)]


def select_actions(obs: dict, noise_std: float) -> dict:
    actions = {}
    for a in agents:
        o = torch.tensor(obs[a], dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            act = actors[a](o).cpu().numpy()[0].astype(np.float32)
        act += np.random.normal(0.0, noise_std, size=act.shape).astype(np.float32)
        act[0] = float(np.clip(act[0], 0.0, 1.0))
        if act_dim > 1:
            w  = np.clip(act[1:3], -1.0, 1.0)
            nw = np.linalg.norm(w)
            act[1:3] = w / nw if nw >= 1e-8 else np.array([1.0, 0.0], dtype=np.float32)
        actions[a] = act[:3].astype(np.float32)  # always 3-dim for env
    return actions

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
global_step = 0

MIN_TENURE    = 200
critic_tenure = 0

# Metric arrays
all_primal_res   = []
all_dual_res     = []
all_critic_loss  = []
all_sum_rate     = []
all_sum_sensing  = []
all_energy_eff   = []
all_jain         = []
all_cert_comm    = []
all_cert_sense   = []

# Hard-cert diagnostic arrays
all_cert_issued     = []
all_cert_pass_rate  = []
all_cert_comm_pass  = []
all_cert_sense_pass = []
all_cert_prox_pass  = []
all_cert_min_dist   = []
all_cert_max_dist   = []
all_cert_thr_comm   = []
all_cert_thr_sense  = []
all_cert_thr_prox   = []
all_per_agent_rate    = []
all_per_agent_sense   = []
all_per_agent_penalty = []
all_per_agent_pass    = []

# OTFS / canyon metric arrays
all_papr             = []   # per-episode mean PAPR (dB)
all_cluster_jain     = []   # per-episode per-cluster Jain  (num_clusters,)
all_intercluster_res = []   # per-episode mean |r_inter|

for ep in range(episodes):
    noise_std = max(0.02, 0.20 * (0.993 ** ep))

    # K=200 tenure-gated critic selection (dc / dccert only)
    if cfg["critic_mode"] != "fixed" and hasattr(env, "select_active_critic"):
        if critic_tenure < MIN_TENURE:
            env.critic_selection_step += 1
            env.critic_duty_count[env.active_critic_agent] = (
                env.critic_duty_count.get(env.active_critic_agent, 0) + 1)
            total = max(env.critic_selection_step, 1)
            for a in agents:
                env.critic_duty_share[a] = env.critic_duty_count.get(a, 0) / total
            critic_tenure += 1
        else:
            env.select_active_critic(global_step=ep)
            critic_tenure = 0

    obs, _ = env.reset()
    done   = False

    ep_pr    = []; ep_dr    = []; ep_jain  = []
    ep_closs = []; ep_sr    = []; ep_sq    = []; ep_ee = []
    ep_cert_c = []; ep_cert_s = []
    ep_issued = []; ep_comm_pass = []; ep_sense_pass = []; ep_prox_pass = []
    ep_min_dist = []; ep_max_dist = []
    ep_thr_c = []; ep_thr_s = []; ep_thr_p = []
    ep_pa_rate    = {a: [] for a in agents}
    ep_pa_sense   = {a: [] for a in agents}
    ep_pa_penalty = {a: [] for a in agents}
    ep_pa_pass    = {a: [] for a in agents}
    ep_r = {a: 0.0 for a in agents}

    # OTFS / canyon per-step accumulators
    ep_papr   = []
    ep_cjain  = []
    ep_interr = []

    for t in range(max_steps):
        global_step += 1

        nominal_actions = select_actions(obs, noise_std)

        if cfg["use_proj"]:
            safe_actions = projector.project(nominal_actions, env.energy, agents)
        else:
            safe_actions = nominal_actions

        next_obs, rewards, dones, _, _ = env.step(safe_actions)

        for a in agents:
            ep_r[a] += float(rewards[a])
        done = all(dones.values())

        # Standard metrics
        if hasattr(env, "last_primal_residual"):
            ep_pr.append(float(env.last_primal_residual))
        if hasattr(env, "last_dual_residual"):
            ep_dr.append(float(env.last_dual_residual))
        if hasattr(env, "last_jain"):
            ep_jain.append(float(env.last_jain))
        if hasattr(env, "last_rates"):
            ep_sr.append(float(sum(env.last_rates[a]  for a in agents)))
        if hasattr(env, "last_sensing"):
            ep_sq.append(float(sum(env.last_sensing[a] for a in agents)))
        if hasattr(env, "last_powers") and hasattr(env, "last_rates"):
            tot_p = float(sum(env.last_powers[a] for a in agents))
            tot_r = float(sum(env.last_rates[a]  for a in agents))
            ep_ee.append(tot_r / (tot_p + 1e-12))
        if hasattr(env, "cert_comm_deficit"):
            ep_cert_c.append(float(np.mean(list(env.cert_comm_deficit.values()))))
        if hasattr(env, "cert_sense_deficit"):
            ep_cert_s.append(float(np.mean(list(env.cert_sense_deficit.values()))))

        # Hard-cert diagnostics
        if hasattr(env, "last_cert_passed"):
            ep_issued.append(float(env.last_cert_issued_count))
            comps = env.last_cert_components
            ep_comm_pass .append(float(np.mean([comps[a]["comm"]  for a in agents])))
            ep_sense_pass.append(float(np.mean([comps[a]["sense"] for a in agents])))
            ep_prox_pass .append(float(np.mean([comps[a]["prox"]  for a in agents])))
            ep_min_dist  .append(float(env.last_min_pair_dist))
            ep_max_dist  .append(float(env.last_max_pair_dist))
            ep_thr_c.append(float(env.last_cert_thresholds["comm"]))
            ep_thr_s.append(float(env.last_cert_thresholds["sense"]))
            ep_thr_p.append(float(env.last_cert_thresholds["prox"]))
            for a in agents:
                ep_pa_rate   [a].append(float(env.last_per_agent_rate[a]))
                ep_pa_sense  [a].append(float(env.last_per_agent_sense[a]))
                ep_pa_penalty[a].append(float(env.last_per_agent_penalty[a]))
                ep_pa_pass   [a].append(1.0 if env.last_cert_passed[a] else 0.0)

        # OTFS / canyon metrics
        if hasattr(env, "last_papr"):
            ep_papr.append(float(np.mean(list(env.last_papr.values()))))
        if hasattr(env, "last_rates") and hasattr(env, "cluster_manager"):
            cjain = env.cluster_manager.compute_per_cluster_jain(env.last_rates)
            ep_cjain.append([cjain.get(s, 1.0) for s in range(args.num_clusters)])
        if hasattr(env, "r_inter"):
            ep_interr.append(float(np.mean([abs(env.r_inter[a]) for a in agents])))

        # Replay buffer
        s       = obs_to_global(obs)
        s2      = obs_to_global(next_obs)
        a_joint = act_dict_to_joint(safe_actions)
        r_team  = float(np.clip(sum(rewards[a] for a in agents), -500.0, 500.0))

        if cfg["critic_mode"] != "fixed" and hasattr(env, "active_critic_agent"):
            bw          = getattr(env, "bandwidth", 1.0)
            max_deficit = 0.0
            for a in agents:
                r_a  = env.last_rates.get(a, 0.0) / (bw + 1e-12)
                zr_a = env.z_R.get(a, 0.0)
                d_a  = max(0.0, zr_a - r_a)
                if d_a > max_deficit:
                    max_deficit = d_a
            ceiling = 0.30 / max(1.0, NUM_UAVS / 5.0)
            fw = 1.0 + min(max_deficit / ceiling, 1.0)
        else:
            fw = 1.0

        buffer.add(s, a_joint, r_team, s2, done, w=fw)
        obs = next_obs

        # MADDPG update
        if buffer.size >= max(batch_size, start_steps):
            for _ in range(updates_per_step):
                S, A, R, S2, D, W = buffer.sample(batch_size)

                chunks2 = split_global_obs(S2)
                with torch.no_grad():
                    A2    = torch.cat([actor_targets[a](ch)
                                       for a, ch in zip(agents, chunks2)], dim=-1)
                    q_nxt = critic_target(S2, A2)
                    y     = R + gamma * (1.0 - D) * q_nxt

                q_pred = critic(S, A)
                closs  = (W * (q_pred - y).pow(2)).mean()
                ep_closs.append(float(closs.item()))

                critic_opt.zero_grad()
                closs.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                critic_opt.step()

                chunks = split_global_obs(S)
                A_pi   = torch.cat([actors[a](ch)
                                    for a, ch in zip(agents, chunks)], dim=-1)
                aloss  = -critic(S, A_pi).mean()

                for a in agents:
                    actor_opts[a].zero_grad()
                aloss.backward()
                for a in agents:
                    torch.nn.utils.clip_grad_norm_(actors[a].parameters(), 1.0)
                    actor_opts[a].step()

                for a in agents:
                    soft_update(actors[a], actor_targets[a])
                soft_update(critic, critic_target)

        if done:
            break

    # Episode-level aggregates
    all_primal_res .append(np.nanmean(ep_pr)     if ep_pr     else np.nan)
    all_dual_res   .append(np.nanmean(ep_dr)     if ep_dr     else np.nan)
    all_critic_loss.append(np.nanmean(ep_closs)  if ep_closs  else np.nan)
    all_sum_rate   .append(np.nanmean(ep_sr)     if ep_sr     else np.nan)
    all_sum_sensing.append(np.nanmean(ep_sq)     if ep_sq     else np.nan)
    all_energy_eff .append(np.nanmean(ep_ee)     if ep_ee     else np.nan)
    all_jain       .append(np.nanmean(ep_jain)   if ep_jain   else np.nan)
    all_cert_comm  .append(np.nanmean(ep_cert_c) if ep_cert_c else np.nan)
    all_cert_sense .append(np.nanmean(ep_cert_s) if ep_cert_s else np.nan)

    # OTFS / canyon per-episode aggregates
    all_papr.append(float(np.nanmean(ep_papr))   if ep_papr   else np.nan)
    if ep_cjain:
        arr_cj = np.array(ep_cjain, dtype=np.float32)  # (steps, num_clusters)
        all_cluster_jain.append(arr_cj.mean(axis=0))
    else:
        all_cluster_jain.append(np.full(args.num_clusters, np.nan, dtype=np.float32))
    all_intercluster_res.append(float(np.nanmean(ep_interr)) if ep_interr else np.nan)

    # Hard-cert aggregates
    if ep_issued:
        all_cert_issued    .append(float(np.mean(ep_issued)))
        all_cert_pass_rate .append(float(np.mean(ep_issued)) / max(NUM_UAVS, 1))
        all_cert_comm_pass .append(float(np.mean(ep_comm_pass)))
        all_cert_sense_pass.append(float(np.mean(ep_sense_pass)))
        all_cert_prox_pass .append(float(np.mean(ep_prox_pass)))
        all_cert_min_dist  .append(float(np.mean(ep_min_dist)))
        all_cert_max_dist  .append(float(np.mean(ep_max_dist)))
        all_cert_thr_comm  .append(float(np.mean(ep_thr_c)))
        all_cert_thr_sense .append(float(np.mean(ep_thr_s)))
        all_cert_thr_prox  .append(float(np.mean(ep_thr_p)))
        all_per_agent_rate   .append(np.array(
            [np.mean(ep_pa_rate[a])    for a in agents], dtype=np.float32))
        all_per_agent_sense  .append(np.array(
            [np.mean(ep_pa_sense[a])   for a in agents], dtype=np.float32))
        all_per_agent_penalty.append(np.array(
            [np.mean(ep_pa_penalty[a]) for a in agents], dtype=np.float32))
        all_per_agent_pass   .append(np.array(
            [np.mean(ep_pa_pass[a])    for a in agents], dtype=np.float32))
    else:
        for lst in (all_cert_issued, all_cert_pass_rate, all_cert_comm_pass,
                    all_cert_sense_pass, all_cert_prox_pass, all_cert_min_dist,
                    all_cert_max_dist, all_cert_thr_comm, all_cert_thr_sense,
                    all_cert_thr_prox):
            lst.append(np.nan)
        nanvec = np.full(NUM_UAVS, np.nan, dtype=np.float32)
        all_per_agent_rate   .append(nanvec)
        all_per_agent_sense  .append(nanvec)
        all_per_agent_penalty.append(nanvec)
        all_per_agent_pass   .append(nanvec)

    if ep % 20 == 0:
        avg_j    = np.nanmean(ep_jain)   if ep_jain   else float("nan")
        avg_sr   = np.nanmean(ep_sr)     if ep_sr     else float("nan")
        avg_ee   = np.nanmean(ep_ee)     if ep_ee     else float("nan")
        avg_pr   = np.nanmean(ep_pr)     if ep_pr     else float("nan")
        avg_cc   = np.nanmean(ep_cert_c) if ep_cert_c else float("nan")
        avg_papr = float(np.nanmean(ep_papr)) if ep_papr else float("nan")
        heads    = dict(env.cluster_manager.cluster_heads)
        cjain_str = ""
        if ep_cjain:
            cj = np.array(ep_cjain).mean(axis=0)
            cjain_str = " ClustJ=[" + " ".join(f"{v:.3f}" for v in cj) + "]"
        rwd_str = " ".join([f"{a}={ep_r[a]:.2f}" for a in agents])
        print(f"Ep {ep:4d}/{episodes} | {args.model_type} | N={NUM_UAVS} | "
              f"Jain={avg_j:.4f} | Rate={avg_sr:.3f} | EE={avg_ee:.3f} | "
              f"PrRes={avg_pr:.3f} | CertC={avg_cc:.4f} | "
              f"PAPR={avg_papr:.2f}dB{cjain_str} | "
              f"Heads={heads} | noise={noise_std:.3f} | Rwd:[{rwd_str}]")

# ---------------------------------------------------------------------------
# Save curves
# ---------------------------------------------------------------------------
prefix = os.path.join(args.results_dir, f"{args.model_type}_N{NUM_UAVS}_s{args.seed}")

curves = {
    "Primal_Residual":    all_primal_res,
    "Dual_Residual":      all_dual_res,
    "Critic_Loss":        all_critic_loss,
    "Sum_Rate_bps":       all_sum_rate,
    "Sum_Sensing":        all_sum_sensing,
    "Energy_Efficiency":  all_energy_eff,
    "Jain_Fairness":      all_jain,
    "Cert_Comm_Deficit":  all_cert_comm,
    "Cert_Sense_Deficit": all_cert_sense,
    "Cert_Issued_Count":  all_cert_issued,
    "Cert_Pass_Rate":     all_cert_pass_rate,
    "Cert_Comm_Pass":     all_cert_comm_pass,
    "Cert_Sense_Pass":    all_cert_sense_pass,
    "Cert_Prox_Pass":     all_cert_prox_pass,
    "Cert_Min_Dist":      all_cert_min_dist,
    "Cert_Max_Dist":      all_cert_max_dist,
    "Cert_Thr_Comm":      all_cert_thr_comm,
    "Cert_Thr_Sense":     all_cert_thr_sense,
    "Cert_Thr_Prox":      all_cert_thr_prox,
    # OTFS / canyon curves
    "PAPR":               all_papr,
    "InterCluster_Res":   all_intercluster_res,
}

per_agent_curves = {
    "PerAgent_Rate":    all_per_agent_rate,
    "PerAgent_Sense":   all_per_agent_sense,
    "PerAgent_Penalty": all_per_agent_penalty,
    "PerAgent_Pass":    all_per_agent_pass,
}
for key, vals in per_agent_curves.items():
    arr = (np.stack(vals, axis=0).astype(np.float32)
           if vals else np.zeros((0, NUM_UAVS), dtype=np.float32))
    np.save(f"{prefix}_{key}.npy", arr)

# Per-cluster Jain: (episodes, num_clusters) matrix saved separately
cluster_jain_arr = np.stack(all_cluster_jain, axis=0).astype(np.float32)
np.save(f"{prefix}_Cluster_Jain.npy", cluster_jain_arr)

for key, vals in curves.items():
    arr = np.array(vals, dtype=np.float32)
    np.save(f"{prefix}_{key}.npy", arr)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(arr))
    ax.plot(x, arr, alpha=0.25, linewidth=0.8, color="#1565C0")
    w = min(20, max(1, len(arr) // 10))
    kernel = np.ones(w) / w
    smooth = np.convolve(
        np.pad(arr, (w // 2, w // 2), mode="edge"), kernel, mode="valid"
    )[:len(arr)]
    ax.plot(x, smooth, linewidth=2.0, color="#1565C0", label=f"smoothed (w={w})")
    metric_label = key.replace("_", " ")
    ax.set_xlabel("Episode", fontsize=11)
    ax.set_ylabel(metric_label, fontsize=11)
    ax.set_title(f"{metric_label}  —  {args.model_type} | N={NUM_UAVS} UAVs",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, linestyle="--")
    fig.tight_layout()
    fig.savefig(f"{prefix}_{key}.png", dpi=150)
    plt.close(fig)

print(f"\n[train] Done. Curves saved to {prefix}_*.npy  and  {prefix}_*.png")
print(f"[train] Final Jain={np.nanmean(all_jain[-50:]):.4f} | "
      f"Rate={np.nanmean(all_sum_rate[-50:]):.4f} | "
      f"EE={np.nanmean(all_energy_eff[-50:]):.4f} | "
      f"PAPR={np.nanmean(all_papr[-50:]):.2f}dB")
