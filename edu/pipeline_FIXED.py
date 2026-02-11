"""
Temporal Graph Motif Analysis (T-GMA) Framework
Pipeline Orchestration

Three-stage pipeline:
1. Graph Unrolling
2. Higher-Order Motif Mining
3. Pattern-Informed Routing

FIXED VERSION - Corrects agent role parsing bug
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path
import json
import pickle
from datetime import datetime

from graph import (
    MultiAgentInteractionGraph,
    TimeUnrolledDAG,
    Message,
    AgentRole
)
from agents import MultiAgentSystem
from features import FeatureExtractor, RuleBasedFeatureExtractor
from motifs import MotifLibrary, FrequentSubgraphMiner, Motif
from routing import AdaptiveRouter, HierarchicalRouter, SimilarityMetric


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
        """
        Convert string to AgentRole.
        
        FIXED: Case-insensitive mapping with proper fallback
        """
        if not isinstance(role_str, str):
            return AgentRole.STUDENT  # Default fallback
        
        # Normalize to uppercase for consistent mapping
        role_normalized = role_str.upper().strip()
        
        role_map = {
            'T': AgentRole.TUTOR,
            'TUTOR': AgentRole.TUTOR,
            'S': AgentRole.STUDENT,
            'STUDENT': AgentRole.STUDENT,
            'R': AgentRole.REVIEWER,
            'REVIEWER': AgentRole.REVIEWER,
            'C': AgentRole.COORDINATOR,
            'COORDINATOR': AgentRole.COORDINATOR
        }
        
        # Return mapped role or default to STUDENT
        return role_map.get(role_normalized, AgentRole.STUDENT)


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
                # Re-raise for debugging
                raise
        
        self.state.metrics["total_graphs"] = len(self.graphs)
        self.state.metrics["total_nodes"] = sum(g.num_nodes for g in self.graphs)
        self.state.metrics["total_edges"] = sum(g.num_edges for g in self.graphs)
        
        return self.graphs
    
    # =========================================================================
    # Stage 2: Higher-Order Motif Mining
    # =========================================================================
    
    def stage2_motif_mining(
        self,
        graphs: Optional[List[TimeUnrolledDAG]] = None,
        benchmark_scores: Optional[List[float]] = None
    ) -> MotifLibrary:
        """
        Stage 2: Higher-Order Motif Mining
        
        Extract pedagogically significant motifs M* where:
        - Z_m > threshold (statistical over-representation)
        - I(m;Y) is high (mutual information with outcomes)
        
        Args:
            graphs: List of graphs (uses self.graphs if None)
            benchmark_scores: Benchmark scores for mutual information
        
        Returns:
            MotifLibrary containing discovered motifs
        """
        self.state.stage = "motif_mining"
        
        graphs = graphs or self.graphs
        if not graphs:
            raise ValueError("No graphs available. Run stage1 first.")
        
        # Initialize motif miner
        miner = FrequentSubgraphMiner(
            k=self.config.motif_k,
            min_frequency=self.config.min_motif_frequency,
            z_score_threshold=self.config.z_score_threshold,
            num_null_samples=self.config.num_null_samples
        )
        
        # Mine motifs
        self.motif_library = miner.mine(graphs, benchmark_scores)
        self.state.motifs_mined = len(self.motif_library.motifs)
        
        self.state.metrics["motifs_discovered"] = self.state.motifs_mined
        self.state.metrics["avg_z_score"] = (
            sum(m.z_score for m in self.motif_library.motifs.values()) / 
            max(1, len(self.motif_library.motifs))
        )
        
        return self.motif_library
    
    # =========================================================================
    # Stage 3: Pattern-Informed Routing
    # =========================================================================
    
    def stage3_setup_routing(
        self,
        motif_library: Optional[MotifLibrary] = None,
        use_hierarchical: bool = False
    ) -> AdaptiveRouter:
        """
        Stage 3: Setup Pattern-Informed Routing
        
        Initialize router that uses motif library K to compute:
        P(e_{t+1}) ∝ exp(γ · Sim(G_t ∪ {e}, K))
        
        Args:
            motif_library: Library of motifs (uses self.motif_library if None)
            use_hierarchical: Whether to use hierarchical routing
        
        Returns:
            Configured AdaptiveRouter
        """
        self.state.stage = "routing_setup"
        
        motif_library = motif_library or self.motif_library
        if not motif_library or len(motif_library.motifs) == 0:
            raise ValueError("No motifs available. Run stage2 first or provide motif library.")
        
        if use_hierarchical:
            self.router = HierarchicalRouter(
                motif_library=motif_library,
                gamma=self.config.gamma,
                temperature=self.config.temperature,
                exploration_rate=self.config.exploration_rate
            )
        else:
            self.router = AdaptiveRouter(
                library=motif_library,
                gamma=self.config.gamma,
                temperature=self.config.temperature,
                exploration_rate=self.config.exploration_rate,
                similarity_metric=self.config.similarity_metric
            )
        
        return self.router
    
    # =========================================================================
    # Execution & Utilities
    # =========================================================================
    
    def run_full_pipeline(
        self,
        dialogue_logs: List[Any],
        benchmark_scores: Optional[List[float]] = None,
        use_hierarchical_routing: bool = False
    ) -> Dict[str, Any]:
        """
        Run the complete three-stage pipeline.
        
        Returns:
            Dictionary with results from all stages
        """
        results = {}
        
        # Stage 1
        graphs = self.stage1_graph_unrolling(dialogue_logs, benchmark_scores)
        results["graphs"] = graphs
        
        # Stage 2
        motif_library = self.stage2_motif_mining(graphs, benchmark_scores)
        results["motif_library"] = motif_library
        
        # Stage 3
        router = self.stage3_setup_routing(motif_library, use_hierarchical_routing)
        results["router"] = router
        
        self.state.end_time = datetime.now()
        results["state"] = self.state
        
        return results
    
    def get_pipeline_report(self) -> Dict[str, Any]:
        """Generate a summary report of the pipeline state."""
        return {
            "config": {
                "t_max": self.config.t_max,
                "motif_k": self.config.motif_k,
                "gamma": self.config.gamma,
                "temperature": self.config.temperature
            },
            "state": {
                "stage": self.state.stage,
                "graphs_constructed": self.state.graphs_constructed,
                "motifs_mined": self.state.motifs_mined,
                "routing_decisions": self.state.routing_decisions,
                "errors": self.state.errors
            },
            "metrics": self.state.metrics,
            "timing": {
                "start_time": self.state.start_time.isoformat() if self.state.start_time else None,
                "end_time": self.state.end_time.isoformat() if self.state.end_time else None,
                "duration": (
                    (self.state.end_time - self.state.start_time).total_seconds()
                    if self.state.start_time and self.state.end_time else None
                )
            }
        }
    
    def save_checkpoint(self, filepath: Optional[str] = None) -> str:
        """Save pipeline state to disk."""
        if filepath is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filepath = Path(self.config.cache_dir) / f"checkpoint_{timestamp}.pkl"
        
        checkpoint = {
            "config": self.config,
            "state": self.state,
            "graphs": self.graphs,
            "motif_library": self.motif_library,
            "router": self.router
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(checkpoint, f)
        
        return str(filepath)
    
    def load_checkpoint(self, filepath: str) -> None:
        """Load pipeline state from disk."""
        with open(filepath, 'rb') as f:
            checkpoint = pickle.load(f)
        
        self.config = checkpoint["config"]
        self.state = checkpoint["state"]
        self.graphs = checkpoint["graphs"]
        self.motif_library = checkpoint["motif_library"]
        self.router = checkpoint["router"]
    
    def export_results(self, output_path: Optional[str] = None) -> str:
        """
        Export pipeline results to JSON.
        
        Returns:
            Path to exported file
        """
        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = Path(self.config.output_dir) / f"results_{timestamp}.json"
        
        results = {
            "report": self.get_pipeline_report(),
            "graphs": [
                {
                    "num_nodes": g.num_nodes,
                    "num_edges": g.num_edges,
                    "max_timestep": g.max_timestep
                }
                for g in self.graphs
            ],
            "motifs": [
                {
                    "id": m.id,
                    "name": m.name,
                    "z_score": m.z_score,
                    "mutual_information": m.mutual_information,
                    "frequency": m.frequency,
                    "num_nodes": len(m.nodes),
                    "num_edges": len(m.edges)
                }
                for m in (self.motif_library.motifs.values() if self.motif_library else [])
            ]
        }
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        return str(output_path)
