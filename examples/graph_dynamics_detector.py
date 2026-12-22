"""Supervised run-level failure detector using temporal and dependency-DAG dynamics.

Extends GRADE's static structural layers (`full` + `flatdep`) with temporal trajectory
dynamics (early/mid/late tool density, linear tool slope, inter-tool gap variance),
2-gram and 3-gram step-type motifs, agent handoff burstiness, unreferenced tool calls,
and dependency-DAG topology (connected components, sink/source ratios, and longest
chronological `depends_on` chain ratio).

Uses only the NetworkX MultiDiGraph passed to run detectors (zero LLM calls, zero raw
text), and imports numpy/networkx/scikit-learn lazily so `import auditable` stays
dependency-free.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any, List, Sequence

from auditable.base import BaseRunDetector, MethodCard


def _entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    probs = [c / total for c in counts if c > 0]
    if len(probs) <= 1:
        return 0.0
    return -sum(p * math.log2(p) for p in probs) / math.log2(len(probs))


def _linear_slope(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((i - x_mean) * (v - y_mean) for i, v in enumerate(values))
    den = sum((i - x_mean) ** 2 for i in range(n))
    return num / den if den > 0 else 0.0


def extract_graph_dynamics_features(
    graphs: Sequence[Any],
    *,
    include_ending: bool = True,
) -> Any:
    """Return GRADE layers stacked with temporal, motif, and dependency-DAG features."""
    import networkx as nx
    import numpy as np

    from auditable.featurize import grade_layer_matrix

    graph_list = list(graphs)
    grade_full = grade_layer_matrix(graph_list, "full")
    grade_flatdep = grade_layer_matrix(graph_list, "flatdep")
    rows: List[List[float]] = []

    for g in graph_list:
        step_nodes = []
        agent_nodes = 0
        for n, d in g.nodes(data=True):
            nt = d.get("ntype", "")
            if nt == "agent":
                agent_nodes += 1
            elif "idx" in d:
                step_nodes.append((int(d["idx"]), n, nt, str(d.get("agent", ""))))
        step_nodes.sort(key=lambda x: x[0])
        n_steps = len(step_nodes)
        idx_map = {n: i for i, (_, n, _, _) in enumerate(step_nodes)}

        if n_steps == 0:
            rows.append([0.0] * (62 if include_ending else 58))
            continue

        ntypes = [nt for _, _, nt, _ in step_nodes]
        agents = [ag for _, _, _, ag in step_nodes]
        is_tool = [1.0 if t == "tool_call" else 0.0 for t in ntypes]
        n_tool = int(sum(is_tool))
        n_dec = sum(1 for t in ntypes if t == "decision")
        tool_ratio = n_tool / n_steps

        # 1. Temporal thirds & linear slope of tool density
        t1 = max(1, n_steps // 3)
        t2 = max(t1 + 1, (2 * n_steps) // 3) if n_steps >= 3 else n_steps
        early_tool = sum(is_tool[:t1]) / max(1, len(is_tool[:t1]))
        mid_tool = sum(is_tool[t1:t2]) / max(1, len(is_tool[t1:t2]))
        late_tool = sum(is_tool[t2:]) / max(1, len(is_tool[t2:]))
        tool_accel = late_tool - early_tool
        tool_slope = _linear_slope(is_tool)

        # 2. Tool positions & inter-tool gap statistics
        tool_positions = [i for i, flag in enumerate(is_tool) if flag > 0.5]
        first_tool_pos = (tool_positions[0] / n_steps) if tool_positions else 1.0
        if len(tool_positions) >= 2:
            gaps = [tool_positions[i] - tool_positions[i - 1] for i in range(1, len(tool_positions))]
            gap_mean = sum(gaps) / len(gaps)
            gap_var = sum((x - gap_mean) ** 2 for x in gaps) / len(gaps)
            gap_std = math.sqrt(gap_var)
            gap_cv = gap_std / gap_mean if gap_mean > 0 else 0.0
            gap_max = float(max(gaps)) / n_steps
            gap_eq1_frac = sum(1 for x in gaps if x == 1) / len(gaps)
            gap_eq2_frac = sum(1 for x in gaps if x == 2) / len(gaps)
        else:
            gap_mean = gap_std = gap_cv = gap_max = gap_eq1_frac = gap_eq2_frac = 0.0

        # 3. 2-gram & 3-gram step-type motifs + agent burstiness
        trans: Counter = Counter()
        trigrams: Counter = Counter()
        same_agent_runs: List[int] = []
        cur_run = 1
        oscillations = 0
        for i in range(1, n_steps):
            trans[(ntypes[i - 1], ntypes[i])] += 1
            if agents[i] == agents[i - 1]:
                cur_run += 1
            else:
                same_agent_runs.append(cur_run)
                cur_run = 1
            if i >= 2:
                trigrams[(ntypes[i - 2], ntypes[i - 1], ntypes[i])] += 1
                if agents[i] == agents[i - 2] and agents[i] != agents[i - 1]:
                    oscillations += 1
        same_agent_runs.append(cur_run)
        d2 = max(1, n_steps - 1)
        d3 = max(1, n_steps - 2)
        p_tt = trans[("tool_call", "tool_call")] / d2
        p_td = trans[("tool_call", "decision")] / d2
        p_dt = trans[("decision", "tool_call")] / d2
        p_dd = trans[("decision", "decision")] / d2

        m_dtd = trigrams[("decision", "tool_call", "decision")] / d3
        m_tdt = trigrams[("tool_call", "decision", "tool_call")] / d3
        m_ttt = trigrams[("tool_call", "tool_call", "tool_call")] / d3
        m_ddd = trigrams[("decision", "decision", "decision")] / d3
        m_dtt = trigrams[("decision", "tool_call", "tool_call")] / d3
        m_tdd = trigrams[("tool_call", "decision", "decision")] / d3

        max_same_agent_run = float(max(same_agent_runs))
        mean_same_agent_run = sum(same_agent_runs) / len(same_agent_runs)
        osc_rate = oscillations / d3
        agent_ent = _entropy(list(Counter(agents).values()))
        user_share = sum(1 for a in agents if a.lower() == "user") / n_steps
        env_share = sum(1 for a in agents if a.lower() == "env") / n_steps

        # 4. Dependency DAG topology (`depends_on` edges)
        dep_edges = []
        handoff_count = 0
        for u, v, d in g.edges(data=True):
            et = d.get("etype", "")
            if et == "depends_on" and u in idx_map and v in idx_map:
                dep_edges.append((idx_map[u], idx_map[v]))
            elif et == "handoff_to":
                handoff_count += 1

        n_dep = len(dep_edges)
        dep_per_step = n_dep / n_steps
        if n_dep > 0:
            dists = sorted(abs(u - v) for u, v in dep_edges)
            mean_dist = sum(dists) / n_dep
            max_dist = float(dists[-1])
            norm_max_dist = max_dist / n_steps
            p50_dist = float(dists[n_dep // 2]) / n_steps
            p90_dist = float(dists[min(n_dep - 1, int(0.9 * n_dep))]) / n_steps
            long_dep_frac = sum(1 for d in dists if d > 3) / n_dep
            adj_dep_frac = sum(1 for d in dists if d == 1) / n_dep
            early_dep = sum(1 for u, v in dep_edges if max(u, v) < t1) / max(1, t1)
            late_dep = sum(1 for u, v in dep_edges if max(u, v) >= t2) / max(1, n_steps - t2)
            dep_accel = late_dep - early_dep
        else:
            mean_dist = max_dist = norm_max_dist = p50_dist = p90_dist = 0.0
            long_dep_frac = adj_dep_frac = early_dep = late_dep = dep_accel = 0.0

        dep_in = Counter(v for _, v in dep_edges)
        dep_out = Counter(u for u, _ in dep_edges)
        unref_tools = sum(1 for i in tool_positions if dep_in[i] == 0 and dep_out[i] == 0)
        unref_tool_frac = unref_tools / max(1, n_tool)
        isolated_steps = sum(1 for i in range(n_steps) if dep_in[i] == 0 and dep_out[i] == 0) / n_steps
        sink_frac = sum(1 for i in range(n_steps) if dep_in[i] > 0 and dep_out[i] == 0) / n_steps
        source_frac = sum(1 for i in range(n_steps) if dep_in[i] == 0 and dep_out[i] > 0) / n_steps
        max_dep_in = float(max(dep_in.values())) if dep_in else 0.0
        max_dep_out = float(max(dep_out.values())) if dep_out else 0.0
        dep_in_ent = _entropy([dep_in[i] for i in range(n_steps) if dep_in[i] > 0])

        undir = nx.Graph()
        undir.add_nodes_from(range(n_steps))
        undir.add_edges_from(dep_edges)
        comps = [len(c) for c in nx.connected_components(undir)]
        n_comps_ratio = len(comps) / n_steps
        largest_comp_ratio = (max(comps) / n_steps) if comps else 0.0

        adj_dag: dict[int, List[int]] = {}
        for u, v in dep_edges:
            lo, hi = (u, v) if u < v else (v, u)
            if lo != hi:
                adj_dag.setdefault(lo, []).append(hi)
        dp = [1] * n_steps
        for i in range(n_steps - 1, -1, -1):
            for nxt in adj_dag.get(i, ()):
                if dp[nxt] + 1 > dp[i]:
                    dp[i] = dp[nxt] + 1
        longest_chain = float(max(dp)) if n_dep > 0 else 0.0
        longest_chain_ratio = longest_chain / n_steps

        feat = [
            float(n_steps),
            float(n_tool),
            float(n_dec),
            float(agent_nodes),
            tool_ratio,
            early_tool,
            mid_tool,
            late_tool,
            tool_accel,
            tool_slope,
            first_tool_pos,
            gap_mean,
            gap_std,
            gap_cv,
            gap_max,
            gap_eq1_frac,
            gap_eq2_frac,
            p_tt,
            p_td,
            p_dt,
            p_dd,
            m_dtd,
            m_tdt,
            m_ttt,
            m_ddd,
            m_dtt,
            m_tdd,
            max_same_agent_run,
            mean_same_agent_run,
            osc_rate,
            agent_ent,
            user_share,
            env_share,
            dep_per_step,
            mean_dist,
            max_dist,
            norm_max_dist,
            p50_dist,
            p90_dist,
            long_dep_frac,
            adj_dep_frac,
            early_dep,
            late_dep,
            dep_accel,
            unref_tool_frac,
            isolated_steps,
            sink_frac,
            source_frac,
            max_dep_in,
            max_dep_out,
            dep_in_ent,
            n_comps_ratio,
            largest_comp_ratio,
            longest_chain,
            longest_chain_ratio,
            math.log1p(n_steps),
            math.log1p(n_dep),
            handoff_count / n_steps,
        ]
        if include_ending:
            last_is_tool = 1.0 if ntypes[-1] == "tool_call" else 0.0
            last_is_user = 1.0 if agents[-1].lower() == "user" else 0.0
            last_is_env = 1.0 if agents[-1].lower() == "env" else 0.0
            steps_since_last_tool = (n_steps - 1 - tool_positions[-1]) / n_steps if tool_positions else 1.0
            feat.extend([last_is_tool, last_is_user, last_is_env, steps_since_last_tool])
        rows.append(feat)

    extra = np.asarray(rows, dtype=float)
    return np.hstack([grade_full, grade_flatdep, extra])


class GraphDynamicsDetector(BaseRunDetector):
    """Run-level failure detector combining GRADE layers with temporal & DAG-topology dynamics."""

    _estimator_type = "classifier"
    card = MethodCard(
        method_id="run.graph_dynamics",
        name="Graph-Dynamics Ensemble",
        family="run",
        fit_scope="inductive",
        supervised=True,
        output_kind="score",
        fidelity="original",
        summary=(
            "Regularized ensemble over GRADE layers plus temporal tool-density dynamics, "
            "3-gram step motifs, inter-tool gap variance, and dependency-DAG topology."
        ),
        extras=("tabular-ad",),
    )

    def __init__(self, include_ending: bool = False, random_state: int = 42) -> None:
        self.include_ending = include_ending
        self.random_state = random_state

    def _matrix(self, X: Any) -> Any:
        import numpy as np

        if hasattr(X, "shape") and getattr(X, "ndim", 0) == 2:
            return np.asarray(X, dtype=float)
        return extract_graph_dynamics_features(list(X), include_ending=self.include_ending)

    def fit(self, X: Any, y: Any) -> "GraphDynamicsDetector":
        import numpy as np
        from sklearn.ensemble import (
            ExtraTreesClassifier,
            HistGradientBoostingClassifier,
            RandomForestClassifier,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler

        Xm = self._matrix(X)
        ym = np.asarray(y, dtype=int)
        self.models_ = [
            make_pipeline(
                StandardScaler(),
                LogisticRegression(C=0.15, class_weight="balanced", max_iter=1000),
            ),
            make_pipeline(
                StandardScaler(),
                SplineTransformer(n_knots=4, degree=3, include_bias=False),
                LogisticRegression(C=0.08, class_weight="balanced", max_iter=1000),
            ),
            ExtraTreesClassifier(
                n_estimators=400,
                max_depth=9,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=-1,
            ),
            RandomForestClassifier(
                n_estimators=400,
                max_depth=9,
                min_samples_leaf=3,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=-1,
            ),
            HistGradientBoostingClassifier(
                max_depth=4,
                learning_rate=0.04,
                max_iter=150,
                min_samples_leaf=8,
                l2_regularization=2.5,
                random_state=self.random_state,
            ),
        ]
        for clf in self.models_:
            clf.fit(Xm, ym)
        return self

    def decision_function(self, X: Any) -> Any:
        Xm = self._matrix(X)
        weights = (0.18, 0.14, 0.26, 0.22, 0.20)
        return sum(w * m.predict_proba(Xm)[:, 1] for w, m in zip(weights, self.models_))


if __name__ == "__main__":
    from auditable.bench import Entry, leaderboard

    for task_id in ("detect/swegym", "detect/tau", "live/swegym", "live/tau"):
        board = leaderboard(
            task_id,
            extra=[
                Entry(
                    method=GraphDynamicsDetector,
                    kwargs={"include_ending": False},
                    label="graph_dynamics(no_ending)",
                    key="run.graph_dynamics_no_ending",
                ),
                Entry(
                    method=GraphDynamicsDetector,
                    kwargs={"include_ending": True},
                    label="graph_dynamics(full)",
                    key="run.graph_dynamics_full",
                ),
            ],
        )
        print(f"\n=== {task_id} ===")
        print(board.to_markdown())
