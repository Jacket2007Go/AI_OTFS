"""
cluster_manager.py — UAV cluster formation, head election, and inter-cluster
gateway management for OTFS canyon scenarios.

Cluster formation is per-episode: UAVs are grouped by current canyon segment.
A cluster head is elected per segment using the weighted critic scoring.
Inter-cluster communication uses gateway agents when a UAV crosses a boundary.
"""

import numpy as np
from typing import Callable, Dict, List, Optional, Tuple


class ClusterManager:
    """
    Manages UAV cluster formation and head election for canyon segments.

    Attributes
    ----------
    agents        : ordered list of agent names
    num_segments  : number of canyon segments
    cluster_ids   : {agent: segment_id} — current assignment
    cluster_heads : {segment_id: agent} — elected head per segment
    gateways      : {agent: segment_id} — agents acting as inter-cluster gateways
    """

    def __init__(self, agents: List[str], num_segments: int = 3):
        self.agents        = list(agents)
        self.num_segments  = int(num_segments)
        self.cluster_ids   : Dict[str, int] = {a: 0 for a in agents}
        self.cluster_heads : Dict[int, str] = {}
        self.gateways      : Dict[str, int] = {}
        self._prev_segments: Dict[str, int] = {a: 0 for a in agents}

    # ------------------------------------------------------------------
    # Cluster assignment
    # ------------------------------------------------------------------
    def assign_clusters(
        self,
        positions:  Dict[str, np.ndarray],
        segment_fn: Callable[[np.ndarray], int],
    ):
        """
        Assign each agent to a canyon segment from its current position.

        Parameters
        ----------
        positions   : {agent: (2,) position array}
        segment_fn  : callable position → segment_id (from canyon_map.get_segment)
        """
        self._prev_segments = dict(self.cluster_ids)
        for a in self.agents:
            seg = int(segment_fn(positions[a]))
            seg = min(max(seg, 0), self.num_segments - 1)
            self.cluster_ids[a] = seg

    def get_cluster_members(self, segment_id: int) -> List[str]:
        """Return agents in a given segment (may be empty)."""
        return [a for a in self.agents if self.cluster_ids[a] == segment_id]

    def get_intra_cluster_agents(self, agent: str) -> List[str]:
        """Return all agents in the same segment as `agent`, excluding itself."""
        seg = self.cluster_ids.get(agent, 0)
        return [a for a in self.agents if a != agent and self.cluster_ids[a] == seg]

    # ------------------------------------------------------------------
    # Head election
    # ------------------------------------------------------------------
    def elect_heads(
        self,
        scores:           Dict[str, float],
        energy:           Dict[str, float],
        energy_threshold: float = 0.10,
    ) -> Dict[int, str]:
        """
        Elect a cluster head per segment: highest-scoring eligible agent.

        Eligibility: energy ≥ energy_threshold.
        Falls back to any segment member when all are below threshold.

        Returns
        -------
        cluster_heads : {segment_id: agent_name}
        """
        self.cluster_heads = {}
        for seg in range(self.num_segments):
            members = self.get_cluster_members(seg)
            if not members:
                continue
            eligible = [a for a in members
                        if energy.get(a, 1.0) >= energy_threshold]
            pool = eligible if eligible else members
            head = max(pool, key=lambda a: scores.get(a, 0.0))
            self.cluster_heads[seg] = head
        return self.cluster_heads

    def is_head(self, agent: str) -> bool:
        """True if `agent` is currently the elected head of its segment."""
        seg = self.cluster_ids.get(agent, -1)
        return self.cluster_heads.get(seg) == agent

    # ------------------------------------------------------------------
    # Boundary crossings and gateway management
    # ------------------------------------------------------------------
    def detect_boundary_crossings(self) -> List[Tuple[str, int, int]]:
        """
        Return (agent, old_segment, new_segment) for agents that crossed
        a segment boundary since the last assign_clusters() call.
        """
        return [
            (a, self._prev_segments.get(a, self.cluster_ids[a]), self.cluster_ids[a])
            for a in self.agents
            if self._prev_segments.get(a, self.cluster_ids[a]) != self.cluster_ids[a]
        ]

    def update_gateways(self, crossings: List[Tuple[str, int, int]]):
        """Mark recently crossing agents as gateways for their origin segment."""
        for a, old_seg, _new_seg in crossings:
            self.gateways[a] = old_seg

    # ------------------------------------------------------------------
    # Analytics
    # ------------------------------------------------------------------
    def compute_per_cluster_jain(
        self, values: Dict[str, float]
    ) -> Dict[int, float]:
        """
        Compute the Jain fairness index separately for each cluster.

        Parameters
        ----------
        values : {agent: metric_value}  (e.g. communication rates)

        Returns
        -------
        {segment_id: jain_index}  — 1.0 for empty segments
        """
        result = {}
        for seg in range(self.num_segments):
            members = self.get_cluster_members(seg)
            if not members:
                result[seg] = 1.0
                continue
            v = np.array([values.get(a, 0.0) for a in members], dtype=np.float64)
            denom = len(v) * np.sum(v ** 2) + 1e-15
            result[seg] = float(np.sum(v) ** 2 / denom)
        return result

    def cluster_summary(self) -> dict:
        """Diagnostic snapshot of current cluster state for logging."""
        return {
            "cluster_ids":   dict(self.cluster_ids),
            "cluster_heads": dict(self.cluster_heads),
            "gateways":      dict(self.gateways),
            "segment_sizes": {
                seg: len(self.get_cluster_members(seg))
                for seg in range(self.num_segments)
            },
        }
