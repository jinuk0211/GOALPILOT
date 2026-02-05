"""
Temporal Graph Motif Analysis (T-GMA) Framework
Pipeline Orchestration

Three-stage pipeline:
1. Graph Unrolling
2. Higher-Order Motif Mining
3. Pattern-Informed Routing
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
import json
import pickle
from datetime import datetime

from .graph import (
    MultiAgentInteractionGraph,
    TimeUnrolledDAG,
    Message,
    AgentRole
)
from .agents import MultiAgentSystem
from .features import FeatureExtractor, RuleBasedFeatureExtractor
from .motifs import MotifLibrary, FrequentSubgraphMiner, Motif
from .routing import AdaptiveRouter, HierarchicalRouter, SimilarityMetric


@dataclass
class PipelineConfig:
    """Configuration for the T-GMA pipeline."""
    # Graph construction
    t_max: int = 100
    
    # Motif mining
    motif_k: int = 4
    min_motif_frequency: int = 5
    z_score_threshold: float = 2.0
    num_null_samples: int = 100
    
    # Routing
    gamma: float = 1.0
    temperature: float = 1.0
    exploration_rate: float = 0.1
    similarity_metric: SimilarityMetric = SimilarityMetric.PARTIAL_MATCH
    
    # Execution
    max_iterations: int = 20
    checkpoint_interval: int = 10
    
    # Paths
    output_dir: str = "./outputs"
    cache_dir: str = "./cache"


@dataclass
class PipelineState:
    """Current state of the pipeline."""
    stage: str = "initialized"
    graphs_constructed: int = 0
    motifs_mined: int = 0
    routing_decisions: int = 0
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    errors: List[str] = field(default_factory=list)
    metrics: Dict[str, Any] = field(default_factory=dict)


class DialogueLogParser:
    """Parses raw dialogue logs into structured Message objects."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
    
    def parse(self, raw_log: Any) -> List[Message]:
        """
        Parse raw dialogue log into Message objects.
        
        Supports multiple input formats:
        - List of dicts with 'sender', 'receiver', 'content', 'timestep'
        - JSON string
        - Custom format (override this method)
        """
        if isinstance(raw_log, str):
            raw_log = json.loads(raw_log)
        
        messages = []
        for i, entry in enumerate(raw_log):
            msg = Message(
                sender=self._parse_role(entry.get('sender', entry.get('from'))),
                receiver=self._parse_role(entry.get('receiver', entry.get('to'))),
                content=entry.get('content', entry.get('message', entry.get('text', ''))),
                timestep=entry.get('timestep', entry.get('turn', i)),
                metadata=entry.get('metadata', {})
            )
            messages.append(msg)
        
        return messages
    
    def _parse_role(self, role_str: str) -> AgentRole:
        """Convert string to AgentRole."""
        role_map = {
            'T': AgentRole.TUTOR, 'tutor': AgentRole.TUTOR,
            'S': AgentRole.STUDENT, 'student': AgentRole.STUDENT,
            'R': AgentRole.REVIEWER, 'reviewer': AgentRole.REVIEWER,
            'C': AgentRole.COORDINATOR, 'coordinator': AgentRole.COORDINATOR
        }
        return role_map.get(role_str.lower() if isinstance(role_str, str) else role_str, 
                          AgentRole.STUDENT)


class TGMAPipeline:
    """
    Main T-GMA Pipeline orchestrating the three stages:
    1. Graph Unrolling: Ψ: L → G_DAG
    2. Higher-Order Motif Mining: Extract M* with high Z_m and I(m;Y)
    3. Pattern-Informed Routing: P(e_{t+1}) based on Sim(G_t ∪ {e}, K)
    """
    
    def __init__(
        self,
        config: PipelineConfig = None,
        feature_extractor: FeatureExtractor = None
    ):
        self.config = config or PipelineConfig()
        self.feature_extractor = feature_extractor or RuleBasedFeatureExtractor()
        
        self.state = PipelineState()
        self.log_parser = DialogueLogParser()
        
        # Components initialized during pipeline stages
        self.graphs: List[TimeUnrolledDAG] = []
        self.motif_library: Optional[MotifLibrary] = None
        self.router: Optional[AdaptiveRouter] = None
        self.mas: Optional[MultiAgentSystem] = None
        
        # Ensure directories exist
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.config.cache_dir).mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # Stage 1: Graph Unrolling
    # =========================================================================
    
    def stage1_graph_unrolling(
        self,
        dialogue_logs: List[Any],
        benchmark_scores: Optional[List[float]] = None
    ) -> List[TimeUnrolledDAG]:
        """
        Stage 1: Time-Unrolled DAG Construction
        
        Maps sequential dialogues L to DAGs: Ψ: L → G_DAG
        Expands search space to 4 × T_max grid for long-range dependencies.
        
        Args:
            dialogue_logs: Raw dialogue logs (various formats supported)
            benchmark_scores: Optional benchmark scores for each session
        
        Returns:
            List of TimeUnrolledDAG objects
        """
        self.state.stage = "graph_unrolling"
        self.state.start_time = datetime.now()
        
        self.graphs = []
        
        for i, raw_log in enumerate(dialogue_logs):
            try:
                # Parse raw log to messages
                messages = self.log_parser.parse(raw_log)
                
                # Construct time-unrolled DAG
                dag = TimeUnrolledDAG.from_dialogue_log(
                    messages,
                    feature_extractor=self.feature_extractor
                )
                
                # Store benchmark score if available
                if benchmark_scores and i < len(benchmark_scores):
                    dag.benchmark_score = benchmark_scores[i]
                
                self.graphs.append(dag)
                self.state.graphs_constructed += 1
                
            except Exception as e:
                self.state.errors.append(f"Graph {i}: {str(e)}")
        
        self.state.metrics["total_graphs"] = len(self.graphs)
        self.state.metrics["total_nodes"] = sum(g.num_nodes for g in self.graphs)
        self.state.metrics["total_edges"] = sum(g.num_edges for g in self.graphs)
        
        return self.graphs
    
    # =========================================================================
    # Stage 2: Higher-Order Motif Mining
    # =========================================================================
    
    def stage2_motif_mining(
        self,
        benchmark_scores: List[float]
    ) -> MotifLibrary:
        """
        Stage 2: Mining Higher-Order Success Motifs
        
        Discovers patterns with high Z-score and Mutual Information.
        
        Args:
            benchmark_scores: Benchmark scores Y for each graph
        
        Returns:
            MotifLibrary containing significant success motifs
        """
        if not self.graphs:
            raise ValueError("No graphs available. Run stage1 first.")
        
        self.state.stage = "motif_mining"
        
        # Initialize miner
        miner = FrequentSubgraphMiner(
            k=self.config.motif_k,
            min_frequency=self.config.min_motif_frequency,
            z_threshold=self.config.z_score_threshold
        )
        
        # Mine motifs
        self.motif_library = miner.mine(
            success_graphs=self.graphs,
            benchmark_scores=benchmark_scores,
            num_null_samples=self.config.num_null_samples
        )
        
        self.state.motifs_mined = len(self.motif_library.motifs)
        self.state.metrics["top_motifs"] = [
            {"id": m.id, "z_score": m.z_score, "mi": m.mutual_information}
            for m in self.motif_library.get_top_motifs(n=10)
        ]
        
        return self.motif_library
    
    # =========================================================================
    # Stage 3: Pattern-Informed Routing
    # =========================================================================
    
    def stage3_setup_routing(
        self,
        use_hierarchical: bool = False
    ) -> AdaptiveRouter:
        """
        Stage 3: Initialize Graph-Informed Adaptive Router
        
        Sets up the router that uses motif library K to steer interactions.
        
        Args:
            use_hierarchical: Whether to use hierarchical routing
        
        Returns:
            Configured AdaptiveRouter
        """
        if self.motif_library is None:
            raise ValueError("No motif library available. Run stage2 first.")
        
        self.state.stage = "routing_setup"
        
        if use_hierarchical:
            self.router = HierarchicalRouter(
                library=self.motif_library,
                config={
                    "micro_gamma": self.config.gamma,
                    "micro_temp": self.config.temperature
                }
            )
        else:
            self.router = AdaptiveRouter(
                library=self.motif_library,
                gamma=self.config.gamma,
                similarity_metric=self.config.similarity_metric,
                temperature=self.config.temperature,
                exploration_rate=self.config.exploration_rate
            )
        
        return self.router
    
    # =========================================================================
    # Full Pipeline Execution
    # =========================================================================
    
    def run_full_pipeline(
        self,
        dialogue_logs: List[Any],
        benchmark_scores: List[float],
        use_hierarchical: bool = False
    ) -> Dict[str, Any]:
        """
        Run the complete T-GMA pipeline.
        
        Args:
            dialogue_logs: Raw dialogue logs from successful sessions
            benchmark_scores: Corresponding benchmark scores
            use_hierarchical: Whether to use hierarchical routing
        
        Returns:
            Pipeline results including graphs, motifs, and router
        """
        self.state = PipelineState()
        self.state.start_time = datetime.now()
        
        # Stage 1
        print("Stage 1: Graph Unrolling...")
        self.stage1_graph_unrolling(dialogue_logs, benchmark_scores)
        print(f"  Constructed {len(self.graphs)} graphs")
        
        # Stage 2
        print("Stage 2: Motif Mining...")
        self.stage2_motif_mining(benchmark_scores)
        print(f"  Discovered {len(self.motif_library.motifs)} significant motifs")
        
        # Stage 3
        print("Stage 3: Routing Setup...")
        self.stage3_setup_routing(use_hierarchical)
        print("  Router initialized")
        
        self.state.stage = "completed"
        self.state.end_time = datetime.now()
        
        return {
            "graphs": self.graphs,
            "motif_library": self.motif_library,
            "router": self.router,
            "state": self.state,
            "config": self.config
        }
    
    # =========================================================================
    # Task Execution with Trained Pipeline
    # =========================================================================
    
    def execute_task(
        self,
        task: str,
        mas_config: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Execute a task using the trained MAS with motif-informed routing.
        
        Args:
            task: Task description for the student
            mas_config: Optional MAS configuration
        
        Returns:
            Execution results including message log and final graph
        """
        if self.router is None:
            raise ValueError("Router not initialized. Run full pipeline first.")
        
        # Initialize MAS
        self.mas = MultiAgentSystem(mas_config or {})
        self.mas.set_motif_library(self.motif_library)
        
        # Run task
        message_log = self.mas.run_task(task, self.config.max_iterations)
        
        # Construct graph from execution
        execution_graph = TimeUnrolledDAG.from_dialogue_log(
            message_log,
            feature_extractor=self.feature_extractor
        )
        
        self.state.routing_decisions += len(message_log)
        
        return {
            "message_log": message_log,
            "graph": execution_graph,
            "iterations": len(message_log),
            "success": any(m.metadata.get("approved") for m in message_log)
        }
    
    # =========================================================================
    # Persistence
    # =========================================================================
    
    def save_checkpoint(self, name: str) -> str:
        """Save pipeline state to checkpoint file."""
        checkpoint_path = Path(self.config.cache_dir) / f"{name}.pkl"
        
        checkpoint = {
            "config": self.config,
            "state": self.state,
            "motif_library": self.motif_library,
            "graphs_metadata": [
                {"num_nodes": g.num_nodes, "num_edges": g.num_edges}
                for g in self.graphs
            ]
        }
        
        with open(checkpoint_path, "wb") as f:
            pickle.dump(checkpoint, f)
        
        return str(checkpoint_path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load pipeline state from checkpoint."""
        with open(path, "rb") as f:
            checkpoint = pickle.load(f)
        
        self.config = checkpoint.get("config", self.config)
        self.state = checkpoint.get("state", self.state)
        self.motif_library = checkpoint.get("motif_library")
        
        if self.motif_library:
            self.stage3_setup_routing()
    
    def export_motif_library(self, path: str, format: str = "json") -> None:
        """Export motif library to file."""
        if self.motif_library is None:
            raise ValueError("No motif library to export")
        
        if format == "json":
            data = {
                "motifs": [
                    {
                        "id": m.id,
                        "canonical_form": m.canonical_form,
                        "z_score": m.z_score,
                        "mutual_information": m.mutual_information,
                        "frequency": m.frequency,
                        "name": m.name,
                        "description": m.description
                    }
                    for m in self.motif_library.motifs.values()
                ]
            }
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
        else:
            self.motif_library.save(path)
    
    # =========================================================================
    # Analysis and Reporting
    # =========================================================================
    
    def get_pipeline_report(self) -> Dict[str, Any]:
        """Generate comprehensive pipeline report."""
        report = {
            "config": {
                "motif_k": self.config.motif_k,
                "gamma": self.config.gamma,
                "similarity_metric": str(self.config.similarity_metric)
            },
            "state": {
                "stage": self.state.stage,
                "graphs_constructed": self.state.graphs_constructed,
                "motifs_mined": self.state.motifs_mined,
                "routing_decisions": self.state.routing_decisions,
                "errors": self.state.errors
            },
            "metrics": self.state.metrics
        }
        
        if self.motif_library:
            top_motifs = self.motif_library.get_top_motifs(n=5)
            report["top_motifs"] = [
                {
                    "name": m.name or m.id,
                    "z_score": round(m.z_score, 3),
                    "mi": round(m.mutual_information, 4),
                    "frequency": m.frequency
                }
                for m in top_motifs
            ]
        
        if self.router and hasattr(self.router, "get_statistics"):
            report["routing_stats"] = self.router.get_statistics()
        
        return report


# =========================================================================
# Convenience Functions
# =========================================================================

def create_pipeline(
    gamma: float = 1.0,
    motif_k: int = 4,
    **kwargs
) -> TGMAPipeline:
    """Factory function to create configured pipeline."""
    config = PipelineConfig(
        gamma=gamma,
        motif_k=motif_k,
        **kwargs
    )
    return TGMAPipeline(config)


def quick_train(
    dialogue_logs: List[Any],
    benchmark_scores: List[float],
    **kwargs
) -> TGMAPipeline:
    """Quick training with default settings."""
    pipeline = create_pipeline(**kwargs)
    pipeline.run_full_pipeline(dialogue_logs, benchmark_scores)
    return pipeline
