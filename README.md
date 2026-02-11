# Temporal Graph Motif Analysis (T-GMA) Framework

A Python implementation of the T-GMA framework for multi-agent reasoning as a dynamic graph mining problem.

## Overview

This framework conceptualizes multi-agent educational interactions as a **directed temporal graph** and uses graph mining techniques to discover high-order interaction patterns (motifs) that maximize pedagogical alignment and reasoning rigor.

## Key Concepts

### Multi-Agent Interaction Graph

```
G = (V, E, T)
```

- **Nodes (V)**: `v_{i,t}` represents the state of agent `i` at time step `t`
- **Edges (E)**: `e = (v_{i,t}, v_{j,t+1})` denotes a message from agent `i` to agent `j`
- **Edge Features (Φ)**: Pedagogical feature vector `x_e = Φ(m_t) ∈ ℝ^d`

### Agent Roles

| Role | Symbol | Responsibility |
|------|--------|----------------|
| **Tutor** | T | Domain expert, knowledge injection, pedagogical boundaries |
| **Student** | S | Primary reasoning entity, generates solution candidates |
| **Reviewer** | R | Quality control, generates critique edges for refinement |
| **Coordinator** | C | Meta-controller, monitors topology, selects next edge |

### Three-Stage Pipeline

1. **Graph Unrolling**: `Ψ: L → G_DAG` - Maps dialogue logs to time-unrolled DAGs
2. **Motif Mining**: Discovers success patterns with high Z-score and Mutual Information
3. **Adaptive Routing**: `P(e_{t+1}) ∝ exp(γ · Sim(G_t ∪ {e}, K))`

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd tgma

# Install dependencies
pip install numpy
```

## Quick Start

```python
from tgma import TGMAPipeline, PipelineConfig

# Create pipeline with configuration
config = PipelineConfig(
    motif_k=4,           # k-node subgraphs
    gamma=1.0,           # Routing scaling factor
    z_score_threshold=2.0
)

pipeline = TGMAPipeline(config)

# Train on dialogue logs
results = pipeline.run_full_pipeline(
    dialogue_logs=your_dialogue_logs,
    benchmark_scores=your_benchmark_scores
)

# Access discovered motifs
for motif in results['motif_library'].get_top_motifs(n=5):
    print(f"{motif.name}: Z={motif.z_score:.3f}")
```

## Project Structure

```
tgma/
├── __init__.py              # Main package exports
├── core/
│   ├── __init__.py          # Core module exports
│   ├── graph.py             # Graph data structures
│   ├── agents.py            # Agent implementations
│   ├── features.py          # Feature extraction
│   ├── motifs.py            # Motif mining
│   ├── routing.py           # Adaptive routing
│   └── pipeline.py          # Pipeline orchestration
├── utils.py                 # Utility functions
└── examples/
    └── basic_usage.py       # Example usage
```

## Core Components

### Graph Structures (`core/graph.py`)

- `AgentRole`: Enum for T, S, R, C roles
- `TemporalNode`: Node with agent and timestep
- `TemporalEdge`: Edge with pedagogical features
- `MultiAgentInteractionGraph`: Main graph class
- `TimeUnrolledDAG`: Time-expanded DAG representation

### Agents (`core/agents.py`)

- `TutorAgent`: Knowledge injection and guidance
- `StudentAgent`: Solution generation and refinement
- `ReviewerAgent`: Quality assessment and critique
- `CoordinatorAgent`: Routing decisions using motif library
- `MultiAgentSystem`: Orchestrates all agents

### Feature Extraction (`core/features.py`)

- `RuleBasedFeatureExtractor`: Heuristic-based features
- `EmbeddingBasedFeatureExtractor`: ML-based features
- `LLMFeatureExtractor`: LLM-powered feature extraction

### Motif Mining (`core/motifs.py`)

- `Motif`: Success motif data structure
- `MotifLibrary`: Collection of discovered motifs
- `FrequentSubgraphMiner`: FSM algorithm implementation
- `CommonMotifs`: Predefined pedagogical patterns

### Routing (`core/routing.py`)

- `AdaptiveRouter`: Single-level adaptive routing
- `HierarchicalRouter`: Multi-level routing with macro/micro decisions
- `SubgraphSimilarity`: Similarity computation methods

### Pipeline (`core/pipeline.py`)

- `TGMAPipeline`: Main pipeline orchestrating all stages
- `PipelineConfig`: Configuration dataclass

## Mathematical Formulations

### Z-Score for Motif Significance

```
Z_m = (N_obs(m) - E[N_rand(m)]) / σ_rand(m)
```

### Mutual Information

```
I(m; Y) = Σ p(m,y) log(p(m,y) / (p(m)p(y)))
```

### Transition Probability

```
P(e_{t+1} = (u,v) | G_t) ∝ exp(γ · Sim(G_t ∪ {(u,v)}, K))
```

## Common Motifs

| Motif | Pattern | Description |
|-------|---------|-------------|
| Triadic Feedback Loop | S → R → S → R | Iterative refinement cycle |
| Scaffolded Refinement | T → S → R → S | Tutor-guided solution development |
| Knowledge Injection Chain | T → S → T → S | Iterative knowledge transfer |

## Configuration Options

| Parameter | Default | Description |
|-----------|---------|-------------|
| `motif_k` | 4 | Number of nodes in motifs |
| `min_motif_frequency` | 5 | Minimum occurrences for significance |
| `z_score_threshold` | 2.0 | Minimum Z-score for motifs |
| `gamma` | 1.0 | Routing similarity scaling factor |
| `temperature` | 1.0 | Softmax temperature |
| `exploration_rate` | 0.1 | Random exploration probability |

## TODO / Skeleton Methods

The following methods are marked as skeleton and need implementation:

### Agents
- `TutorAgent.generate_response()` - Pedagogical response generation
- `StudentAgent.generate_response()` - Solution generation
- `ReviewerAgent._assess_quality()` - Quality scoring
- `CoordinatorAgent._generate_candidate_edges()` - Candidate generation

### Motif Mining
- `FrequentSubgraphMiner._shuffle_edges()` - Edge shuffling for null model

### Feature Extraction
- `EmbeddingBasedFeatureExtractor._get_embedding()` - Embedding extraction
- `LLMFeatureExtractor._query_llm()` - LLM API calls

## License

MIT License

## Citation

```bibtex
@article{tgma2024,
  title={Temporal Graph Motif Analysis for Multi-Agent Educational Reasoning},
  author={...},
  journal={...},
  year={2024}
}
```
