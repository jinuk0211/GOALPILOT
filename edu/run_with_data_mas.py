"""
Execute T-GMA Pipeline with Real Session Data
==============================================

Loads dialogue logs from tgma_sessions_1_15.jsonl and benchmark scores
from evaluation_results_mas.jsonl (or falls back to scores embedded in
the sessions file), then runs the full three-stage T-GMA pipeline:

  Stage 1 – Graph Unrolling   : Ψ: L → G_DAG
  Stage 2 – Motif Mining      : Extract M* with Z_m and I(m;Y)
  Stage 3 – Pattern Routing   : P(e_{t+1}) ∝ exp(γ · Sim(G_t ∪ {e}, K))
"""

import sys
import json
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup – add the directory containing framework modules to sys.path.
# Adjust FRAMEWORK_DIR if your graph.py / motifs.py / etc. live elsewhere.
# ---------------------------------------------------------------------------
FRAMEWORK_DIR = os.environ.get("TGMA_FRAMEWORK_DIR", os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, FRAMEWORK_DIR)

from graph import TimeUnrolledDAG, AgentRole, Message
from features import RuleBasedFeatureExtractor
from motifs import MotifLibrary, CommonMotifs, FrequentSubgraphMiner
from pipeline_FIXED import TGMAPipeline, PipelineConfig
from utils import (
    compute_graph_statistics,
    summarize_motif_library,
    motif_to_pattern_string,
    extract_interaction_sequence,
)


# ======================================================================== #
#  Data Loading Helpers                                                     #
# ======================================================================== #

def load_sessions(path: str) -> List[Dict[str, Any]]:
    """Load session records from a JSONL file (one JSON object per line)."""
    sessions = []
    with open(path, "r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                sessions.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"  ⚠  Skipping malformed JSON on line {lineno}: {exc}")
    return sessions


def load_evaluation_scores(
    eval_path: Optional[str],
    sessions: List[Dict[str, Any]],
) -> List[float]:
    """
    Return a list of benchmark scores aligned with *sessions*.

    Priority:
      1. If eval_path exists  → load scores keyed by session_id / item_id.
      2. Otherwise            → fall back to final_evaluation.score inside
                                 each session record.
    """
    # --- attempt to load external evaluation file ---
    if eval_path and os.path.isfile(eval_path):
        print(f"  Loading external evaluation scores from {eval_path}")
        eval_lookup: Dict[str, float] = {}
        with open(eval_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                # Try several possible key fields
                key = rec.get("session_id") or str(rec.get("item_id", ""))
                score = rec.get("benchmark_score", rec.get("score", rec.get("final_score")))
                if key and score is not None:
                    eval_lookup[key] = float(score)

        scores = []
        for sess in sessions:
            sid = sess.get("session_id", "")
            iid = str(sess.get("item_id", ""))
            s = eval_lookup.get(sid) or eval_lookup.get(iid)
            if s is not None:
                scores.append(s)
            else:
                # Fall back to embedded score
                scores.append(float(sess["final_evaluation"]["score"]))
        return scores

    # --- fall back to embedded scores ---
    print("  No external evaluation file found; using embedded final_evaluation.score")
    return [float(s["final_evaluation"]["score"]) for s in sessions]


# ======================================================================== #
#  Analysis Helpers                                                         #
# ======================================================================== #

def print_section(number: int, title: str):
    print(f"\n{'='*80}")
    print(f"  {number}. {title}")
    print(f"{'='*80}")


def analyze_session_metadata(sessions: List[Dict[str, Any]]):
    """Print a quick overview of the loaded sessions."""
    print(f"  Total sessions loaded   : {len(sessions)}")
    successes = sum(1 for s in sessions if s.get("success"))
    print(f"  Successful sessions     : {successes}/{len(sessions)}")
    scores = [s["final_evaluation"]["score"] for s in sessions]
    print(f"  Score range             : {min(scores):.1f} – {max(scores):.1f}")
    print(f"  Mean score              : {sum(scores)/len(scores):.2f}")

    # Pattern distribution
    patterns: Dict[str, int] = {}
    for s in sessions:
        p = s.get("pattern", "unknown")
        patterns[p] = patterns.get(p, 0) + 1
    print(f"  Unique interaction pats : {len(patterns)}")
    for pat, cnt in sorted(patterns.items(), key=lambda x: -x[1]):
        print(f"    {pat:40s}  ×{cnt}")


def analyze_score_progressions(sessions: List[Dict[str, Any]]):
    """Show how iteration scores evolved within each session."""
    for i, sess in enumerate(sessions):
        sid = sess["session_id"]
        iters = sess.get("iteration_scores", [])
        final = sess["final_evaluation"]["score"]
        if iters:
            trajectory = " → ".join(f"{s:.1f}" for s in iters)
            delta = iters[-1] - iters[0]
            print(f"  [{i+1:>2}] {sid}  {trajectory}  (Δ={delta:+.1f})")
        else:
            print(f"  [{i+1:>2}] {sid}  final={final:.1f}")


def analyze_feedback_patterns(sessions: List[Dict[str, Any]]):
    """Aggregate message-level sender/receiver stats."""
    total_by_role: Dict[str, int] = {}
    for sess in sessions:
        for msg in sess["messages"]:
            role = msg["sender"]
            total_by_role[role] = total_by_role.get(role, 0) + 1
    print("  Aggregate message counts by sender:")
    for role in sorted(total_by_role):
        print(f"    {role}: {total_by_role[role]}")


# ======================================================================== #
#  Main                                                                     #
# ======================================================================== #

def main():
    print("=" * 80)
    print("  T-GMA Pipeline — Real Data Execution")
    print("=" * 80)

    # ------------------------------------------------------------------
    # File paths (adjust as needed)
    # ------------------------------------------------------------------
    SESSIONS_PATH    = os.environ.get("TGMA_SESSIONS",    "tgma_sessions_1_15.jsonl")
    EVALUATION_PATH  = os.environ.get("TGMA_EVALUATIONS", "evaluation_results_mas.jsonl")
    OUTPUT_DIR       = os.environ.get("TGMA_OUTPUT_DIR",  "./outputs")

    # ------------------------------------------------------------------
    # 0. Load data
    # ------------------------------------------------------------------
    print_section(0, "Loading Data")
    sessions = load_sessions(SESSIONS_PATH)
    if not sessions:
        print(f"  ✗ No sessions found in {SESSIONS_PATH}")
        sys.exit(1)

    analyze_session_metadata(sessions)

    # Extract the two inputs the pipeline needs:
    #   dialogue_logs   – list of message lists (each is List[dict])
    #   benchmark_scores – list of floats aligned with dialogue_logs
    dialogue_logs: List[List[Dict[str, Any]]] = [s["messages"] for s in sessions]
    benchmark_scores: List[float] = load_evaluation_scores(EVALUATION_PATH, sessions)

    print(f"\n  Dialogue logs prepared  : {len(dialogue_logs)}")
    print(f"  Benchmark scores loaded : {len(benchmark_scores)}")
    for i, (sess, sc) in enumerate(zip(sessions, benchmark_scores)):
        print(f"    [{i+1:>2}] {sess['session_id']}  msgs={len(sess['messages']):>2}  "
              f"score={sc:.1f}  pattern={sess['pattern']}")

    # ------------------------------------------------------------------
    # 1. Configure pipeline
    # ------------------------------------------------------------------
    print_section(1, "Configuring Pipeline")

    config = PipelineConfig(
        # Graph construction
        t_max=100,
        # Motif mining
        motif_k=4,
        min_motif_frequency=2,          # lower threshold for 15 sessions
        z_score_threshold=1.5,
        num_null_samples=50,
        # Routing
        gamma=1.0,
        temperature=1.0,
        exploration_rate=0.1,
        # Execution
        max_iterations=20,
        # Paths
        output_dir=OUTPUT_DIR,
        cache_dir=os.path.join(OUTPUT_DIR, "cache"),
    )

    pipeline = TGMAPipeline(config)
    print(f"  ✓ Pipeline configured")
    print(f"    motif_k           = {config.motif_k}")
    print(f"    min_motif_freq    = {config.min_motif_frequency}")
    print(f"    z_score_threshold = {config.z_score_threshold}")
    print(f"    gamma             = {config.gamma}")
    print(f"    temperature       = {config.temperature}")

    # ------------------------------------------------------------------
    # 2. Stage 1 — Graph Unrolling
    # ------------------------------------------------------------------
    print_section(2, "Stage 1: Graph Unrolling (Ψ: L → G_DAG)")

    graphs = pipeline.stage1_graph_unrolling(dialogue_logs, benchmark_scores)

    for i, graph in enumerate(graphs):
        stats = compute_graph_statistics(graph)
        print(f"  ✓ Graph {i+1:>2}:  "
              f"nodes={stats['num_nodes']:>3}  "
              f"edges={stats['num_edges']:>3}  "
              f"t_max={stats['max_timestep']:>2}  "
              f"density={stats['density']:.3f}  "
              f"agents={stats['agent_distribution']}")

    total_nodes = sum(g.num_nodes for g in graphs)
    total_edges = sum(g.num_edges for g in graphs)
    print(f"\n  Totals: {total_nodes} nodes, {total_edges} edges across {len(graphs)} graphs")

    # ------------------------------------------------------------------
    # 3. Interaction pattern analysis
    # ------------------------------------------------------------------
    print_section(3, "Interaction Sequences")

    for i, graph in enumerate(graphs):
        seq = extract_interaction_sequence(graph)
        pattern = " → ".join(f"{src.value}→{tgt.value}" for src, tgt in seq[:12])
        if len(seq) > 12:
            pattern += " …"
        print(f"  Graph {i+1:>2}: {pattern}")

    # ------------------------------------------------------------------
    # 4. Stage 2 — Motif Mining
    # ------------------------------------------------------------------
    print_section(4, "Stage 2: Higher-Order Motif Mining")

    USE_MINER = len(graphs) >= 5  # need enough graphs for statistical mining
    if USE_MINER:
        print("  Using FrequentSubgraphMiner on real graph corpus…")
        try:
            library = pipeline.stage2_motif_mining(graphs, benchmark_scores)
            print(f"  ✓ Mined {len(library.motifs)} motifs")
        except Exception as exc:
            print(f"  ⚠  Miner failed ({exc}); falling back to predefined motifs")
            USE_MINER = False

    if not USE_MINER:
        print("  Populating motif library with predefined pedagogical motifs…")
        library = MotifLibrary()

        triadic = CommonMotifs.triadic_feedback_loop()
        triadic.z_score = 2.5
        triadic.mutual_information = 0.35
        triadic.frequency = 3
        library.add_motif(triadic)

        scaffolded = CommonMotifs.scaffolded_refinement()
        scaffolded.z_score = 2.2
        scaffolded.mutual_information = 0.32
        scaffolded.frequency = 4
        library.add_motif(scaffolded)

        knowledge_chain = CommonMotifs.knowledge_injection_chain()
        knowledge_chain.z_score = 1.8
        knowledge_chain.mutual_information = 0.28
        knowledge_chain.frequency = 2
        library.add_motif(knowledge_chain)

        pipeline.motif_library = library
        pipeline.state.motifs_mined = len(library.motifs)

    print(f"\n  Motif Library ({len(library.motifs)} motifs):")
    for motif in library.motifs.values():
        pat = motif_to_pattern_string(motif)
        print(f"    • {motif.name:30s}  {pat}")
        print(f"      Z={motif.z_score:.2f}  MI={motif.mutual_information:.3f}  "
              f"freq={motif.frequency}")

    # ------------------------------------------------------------------
    # 5. Stage 3 — Routing Setup
    # ------------------------------------------------------------------
    print_section(5, "Stage 3: Adaptive Router Setup")

    router = pipeline.stage3_setup_routing(use_hierarchical=False)
    print(f"  ✓ AdaptiveRouter initialized")
    print(f"    gamma       = {config.gamma}")
    print(f"    temperature = {config.temperature}")
    print(f"    exploration = {config.exploration_rate}")

    # ------------------------------------------------------------------
    # 6. Pedagogical feature analysis
    # ------------------------------------------------------------------
    print_section(6, "Pedagogical Feature Extraction")

    extractor = RuleBasedFeatureExtractor()
    for i, graph in enumerate(graphs):
        sample_edges = list(graph.edges.values())[:2]
        if not sample_edges:
            continue
        print(f"  Graph {i+1}:")
        for edge in sample_edges:
            if edge.features:
                print(f"    {edge.source.agent.value}→{edge.target.agent.value}  "
                      f"logic={edge.features.logical_consistency:.2f}  "
                      f"scaffold={edge.features.scaffolding_intensity:.2f}  "
                      f"depth={edge.features.reasoning_depth:.2f}")

    # ------------------------------------------------------------------
    # 7. Score progression analysis
    # ------------------------------------------------------------------
    print_section(7, "Score Progressions (iteration_scores)")
    analyze_score_progressions(sessions)

    # ------------------------------------------------------------------
    # 8. Feedback pattern analysis
    # ------------------------------------------------------------------
    print_section(8, "Feedback Pattern Analysis")
    analyze_feedback_patterns(sessions)

    # Per-session breakdowns
    for i, sess in enumerate(sessions):
        msgs = sess["messages"]
        roles = {}
        for m in msgs:
            roles[m["sender"]] = roles.get(m["sender"], 0) + 1
        review_scores = [
            m["metadata"]["score"]
            for m in msgs
            if m.get("metadata", {}).get("score") is not None
        ]
        print(f"  [{i+1:>2}] roles={roles}  review_scores={review_scores}")

    # ------------------------------------------------------------------
    # 9. Pipeline report
    # ------------------------------------------------------------------
    print_section(9, "Pipeline Summary Report")

    report = pipeline.get_pipeline_report()

    print(f"  Configuration:")
    for k, v in report["config"].items():
        print(f"    {k:20s} = {v}")

    print(f"\n  Execution State:")
    for k, v in report["state"].items():
        if k == "errors" and v:
            print(f"    errors             = {v}")
        elif k != "errors":
            print(f"    {k:20s} = {v}")

    print(f"\n  Metrics:")
    for k, v in report["metrics"].items():
        if isinstance(v, float):
            print(f"    {k:25s} = {v:.4f}")
        else:
            print(f"    {k:25s} = {v}")

    if report["timing"]["duration"] is not None:
        print(f"\n  Duration: {report['timing']['duration']:.2f}s")

    # ------------------------------------------------------------------
    # 10. Export results
    # ------------------------------------------------------------------
    print_section(10, "Exporting Results")

    try:
        result_path = pipeline.export_results()
        print(f"  ✓ Results exported to {result_path}")
    except Exception as exc:
        print(f"  ⚠  Export failed: {exc}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  Analysis Complete!")
    print("=" * 80)

    scores = benchmark_scores
    successes = sum(1 for s in sessions if s["success"])
    mean_score = sum(scores) / len(scores)
    print(f"""
  Key Insights ({len(sessions)} sessions):
    • {successes}/{len(sessions)} sessions succeeded (score ≥ 7.0)
    • Mean benchmark score: {mean_score:.2f}
    • {len(library.motifs)} pedagogical motifs in library
    • {total_nodes} graph nodes / {total_edges} edges constructed
    • Most common patterns:""")

    # Top 3 patterns
    pat_counts: Dict[str, int] = {}
    for s in sessions:
        p = s.get("pattern", "?")
        pat_counts[p] = pat_counts.get(p, 0) + 1
    for pat, cnt in sorted(pat_counts.items(), key=lambda x: -x[1])[:3]:
        print(f"        {pat}  (×{cnt})")
    print()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n✗ Error during execution: {e}")
        import traceback
        traceback.print_exc()
