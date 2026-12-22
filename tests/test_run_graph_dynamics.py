"""Tests for examples/graph_dynamics_detector.py (GraphDynamicsDetector)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

_MOD_PATH = Path(__file__).resolve().parents[1] / "examples" / "graph_dynamics_detector.py"
_SPEC = importlib.util.spec_from_file_location("graph_dynamics_detector", _MOD_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

GraphDynamicsDetector = _MOD.GraphDynamicsDetector
extract_graph_dynamics_features = _MOD.extract_graph_dynamics_features


def _make_graph(n_steps: int, failed: bool) -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    g.add_node("agent::agent", ntype="agent", name="agent")
    g.add_node("agent::env", ntype="agent", name="env")
    for i in range(n_steps):
        is_tool = (i % 2 == 1) if not failed else (i >= n_steps // 2)
        ntype = "tool_call" if is_tool else "decision"
        actor = "env" if is_tool else "agent"
        node = f"step::{i}"
        g.add_node(node, ntype=ntype, agent=actor, idx=i)
        g.add_edge(f"agent::{actor}", node, etype="emits")
        if i > 0:
            g.add_edge(f"step::{i - 1}", node, etype="handoff_to")
            if not failed or i % 3 == 0:
                g.add_edge(node, f"step::{i - 1}", etype="depends_on")
    return g


def test_method_card_contract() -> None:
    assert GraphDynamicsDetector.card.family == "run"
    assert GraphDynamicsDetector.card.fit_scope == "inductive"
    assert GraphDynamicsDetector.card.supervised is True


def test_feature_extractor_handles_empty_graph() -> None:
    empty = nx.MultiDiGraph()
    normal = _make_graph(8, failed=False)
    mat_no_end = extract_graph_dynamics_features([empty, normal], include_ending=False)
    mat_full = extract_graph_dynamics_features([empty, normal], include_ending=True)
    assert mat_no_end.shape[0] == 2
    assert mat_full.shape[1] == mat_no_end.shape[1] + 4
    assert np.all(np.isfinite(mat_no_end))
    assert np.all(np.isfinite(mat_full))


@pytest.mark.parametrize("include_ending", [False, True])
def test_fit_and_decision_function(include_ending: bool) -> None:
    graphs = [_make_graph(10 + (i % 4), failed=(i % 2 == 1)) for i in range(24)]
    y = [i % 2 for i in range(24)]
    det = GraphDynamicsDetector(include_ending=include_ending, random_state=7)
    det.fit(graphs, y)
    scores = det.decision_function(graphs)
    assert scores.shape == (24,)
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    fail_mean = float(np.mean([s for s, lbl in zip(scores, y) if lbl == 1]))
    pass_mean = float(np.mean([s for s, lbl in zip(scores, y) if lbl == 0]))
    assert fail_mean > pass_mean
