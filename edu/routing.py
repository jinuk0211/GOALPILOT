"""
Temporal Graph Motif Analysis (T-GMA) Framework
Graph-Informed Adaptive Routing

Implements the routing mechanism where the Coordinator C uses motif library K
to steer real-time interactions.

P(e_{t+1} = (u,v) | G_t) ∝ exp(γ · Sim(G_t ∪ {(u,v)}, K))
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional, Any, Callable
import numpy as np
from enum import Enum
from collections import defaultdict

from graph import (
    MultiAgentInteractionGraph,
    TemporalNode,
    TemporalEdge,
    AgentRole,
    PedagogicalFeatures
)
from motifs import Motif, MotifLibrary, MotifMatcher


class SimilarityMetric(Enum):
    """Available similarity metrics for motif matching."""
    EXACT_MATCH = "exact"
    PARTIAL_MATCH = "partial"
    EMBEDDING = "embedding"
    GRAPH_KERNEL = "kernel"


@dataclass
class TransitionCandidate:
    """A candidate edge transition with associated metadata."""
    source: TemporalNode
    target: TemporalNode
    score: float = 0.0
    similarity: float = 0.0
    matching_motifs: List[Motif] = field(default_factory=list)
    features: Optional[PedagogicalFeatures] = None
    
    @property
    def edge_tuple(self) -> Tuple[str, str]:
        return (self.source.id, self.target.id)


@dataclass
class RoutingDecision:
    """Result of a routing decision."""
    selected_candidate: TransitionCandidate
    all_candidates: List[TransitionCandidate]
    probabilities: np.ndarray
    reasoning: str = ""


class SubgraphSimilarity:
    """
    Computes similarity between a graph (with candidate edge) and motif library.
    Sim(G_t ∪ {(u,v)}, K)
    """
    
    def __init__(
        self,
        metric: SimilarityMetric = SimilarityMetric.PARTIAL_MATCH,
        config: Dict[str, Any] = None
    ):
        self.metric = metric
        self.config = config or {}
    
    def compute(
        self,
        graph: MultiAgentInteractionGraph,
        candidate_edge: TemporalEdge,
        library: MotifLibrary
    ) -> Tuple[float, List[Motif]]:
        """
        Compute similarity score between extended graph and motif library.
        
        Returns:
            Tuple of (similarity_score, matching_motifs)
        """
        if self.metric == SimilarityMetric.EXACT_MATCH:
            return self._exact_match_similarity(graph, candidate_edge, library)
        elif self.metric == SimilarityMetric.PARTIAL_MATCH:
            return self._partial_match_similarity(graph, candidate_edge, library)
        elif self.metric == SimilarityMetric.EMBEDDING:
            return self._embedding_similarity(graph, candidate_edge, library)
        elif self.metric == SimilarityMetric.GRAPH_KERNEL:
            return self._kernel_similarity(graph, candidate_edge, library)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")
    
    def _exact_match_similarity(
        self,
        graph: MultiAgentInteractionGraph,
        candidate_edge: TemporalEdge,
        library: MotifLibrary
    ) -> Tuple[float, List[Motif]]:
        """Check for exact motif matches in extended graph."""
        # Create extended graph
        extended = self._extend_graph(graph, candidate_edge)
        
        # Check each motif
        matcher = MotifMatcher(library)
        all_matches = matcher.find_all_motifs(extended)
        
        matching_motifs = []
        total_score = 0.0
        
        for motif_id, matches in all_matches.items():
            motif = library.get_motif(motif_id)
            if motif:
                matching_motifs.append(motif)
                # Weight by motif quality (Z-score and MI)
                total_score += len(matches) * (motif.z_score + motif.mutual_information)
        
        return total_score, matching_motifs
    
    def _partial_match_similarity(
        self,
        graph: MultiAgentInteractionGraph,
        candidate_edge: TemporalEdge,
        library: MotifLibrary
    ) -> Tuple[float, List[Motif]]:
        """
        Compute partial match similarity.
        Rewards progress toward completing motifs.
        """
        extended = self._extend_graph(graph, candidate_edge)
        
        matching_motifs = []
        total_score = 0.0
        
        for motif in library.motifs.values():
            match_ratio = self._compute_partial_match_ratio(extended, motif)
            
            if match_ratio > 0:
                # Weight by match ratio and motif quality
                score = match_ratio * (motif.z_score + motif.mutual_information)
                total_score += score
                
                if match_ratio >= 0.5:  # At least half matched
                    matching_motifs.append(motif)
        
        return total_score, matching_motifs
    
    def _compute_partial_match_ratio(
        self,
        graph: MultiAgentInteractionGraph,
        motif: Motif
    ) -> float:
        """
        Compute how much of a motif is present in the graph.
        Returns ratio in [0, 1].
        """
        # Check node pattern matching
        motif_pattern = self._get_agent_pattern(motif)
        graph_pattern = self._get_graph_pattern(graph)
        
        # Count matching consecutive patterns
        pattern_len = len(motif_pattern)
        if pattern_len == 0:
            return 0.0
        
        max_match = 0
        for start in range(len(graph_pattern) - pattern_len + 1):
            window = graph_pattern[start:start + pattern_len]
            matches = sum(1 for a, b in zip(window, motif_pattern) if a == b)
            max_match = max(max_match, matches)
        
        return max_match / pattern_len
    
    def _get_agent_pattern(self, motif: Motif) -> List[AgentRole]:
        """Extract agent role sequence from motif."""
        sorted_nodes = sorted(motif.nodes, key=lambda n: n.timestep)
        return [n.agent for n in sorted_nodes]
    
    def _get_graph_pattern(self, graph: MultiAgentInteractionGraph) -> List[AgentRole]:
        """Extract agent role sequence from graph."""
        sorted_nodes = sorted(graph.nodes.values(), key=lambda n: n.timestep)
        return [n.agent for n in sorted_nodes]
    
    def _embedding_similarity(
        self,
        graph: MultiAgentInteractionGraph,
        candidate_edge: TemporalEdge,
        library: MotifLibrary
    ) -> Tuple[float, List[Motif]]:
        """
        Compute similarity using graph embeddings.
        Requires pre-computed embeddings for motifs.
        """
        # Create extended graph
        extended = self._extend_graph(graph, candidate_edge)
        
        # Generate graph embedding (simplified version using node/edge statistics)
        graph_embedding = self._compute_graph_embedding(extended)
        
        matching_motifs = []
        total_score = 0.0
        
        for motif in library.motifs.values():
            # Compute motif embedding
            motif_embedding = self._compute_motif_embedding(motif)
            
            # Cosine similarity
            similarity = self._cosine_similarity(graph_embedding, motif_embedding)
            
            if similarity > 0.5:
                matching_motifs.append(motif)
                # Weight by motif quality
                score = similarity * (motif.z_score + motif.mutual_information)
                total_score += score
        
        return total_score, matching_motifs
    
    def _compute_graph_embedding(self, graph: MultiAgentInteractionGraph) -> np.ndarray:
        """Compute simple graph embedding based on structural features."""
        # Node count by agent type
        agent_counts = np.zeros(4)
        for node in graph.nodes.values():
            agent_counts[list(AgentRole).index(node.agent)] += 1
        
        # Edge count by transition type
        transition_counts = np.zeros(16)  # 4x4 possible transitions
        for edge in graph.edges.values():
            src_idx = list(AgentRole).index(edge.source.agent)
            tgt_idx = list(AgentRole).index(edge.target.agent)
            transition_counts[src_idx * 4 + tgt_idx] += 1
        
        # Combine features
        embedding = np.concatenate([agent_counts, transition_counts])
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def _compute_motif_embedding(self, motif: Motif) -> np.ndarray:
        """Compute embedding for a motif."""
        # Similar to graph embedding
        agent_counts = np.zeros(4)
        for node in motif.nodes:
            agent_counts[list(AgentRole).index(node.agent)] += 1
        
        transition_counts = np.zeros(16)
        for edge in motif.edges:
            src_idx = list(AgentRole).index(edge.source.agent)
            tgt_idx = list(AgentRole).index(edge.target.agent)
            transition_counts[src_idx * 4 + tgt_idx] += 1
        
        embedding = np.concatenate([agent_counts, transition_counts])
        
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        
        return embedding
    
    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity between two vectors."""
        dot_product = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def _kernel_similarity(
        self,
        graph: MultiAgentInteractionGraph,
        candidate_edge: TemporalEdge,
        library: MotifLibrary
    ) -> Tuple[float, List[Motif]]:
        """
        Compute similarity using graph kernels (e.g., Weisfeiler-Lehman).
        """
        # Simplified graph kernel based on node label histograms
        extended = self._extend_graph(graph, candidate_edge)
        
        # Compute label histogram for extended graph
        graph_hist = self._compute_label_histogram(extended)
        
        matching_motifs = []
        total_score = 0.0
        
        for motif in library.motifs.values():
            # Compute label histogram for motif
            motif_hist = self._compute_motif_label_histogram(motif)
            
            # Compute histogram intersection kernel
            kernel_value = self._histogram_intersection(graph_hist, motif_hist)
            
            if kernel_value > 0.3:
                matching_motifs.append(motif)
                # Weight by motif quality
                score = kernel_value * (motif.z_score + motif.mutual_information)
                total_score += score
        
        return total_score, matching_motifs
    
    def _compute_label_histogram(self, graph: MultiAgentInteractionGraph) -> Dict[str, int]:
        """Compute histogram of node and edge labels."""
        histogram = defaultdict(int)
        
        # Node labels (agent roles)
        for node in graph.nodes.values():
            histogram[f"node_{node.agent.value}"] += 1
        
        # Edge labels (transitions)
        for edge in graph.edges.values():
            label = f"edge_{edge.source.agent.value}_{edge.target.agent.value}"
            histogram[label] += 1
        
        return histogram
    
    def _compute_motif_label_histogram(self, motif: Motif) -> Dict[str, int]:
        """Compute histogram of node and edge labels for motif."""
        histogram = defaultdict(int)
        
        # Node labels
        for node in motif.nodes:
            histogram[f"node_{node.agent.value}"] += 1
        
        # Edge labels
        for edge in motif.edges:
            label = f"edge_{edge.source.agent.value}_{edge.target.agent.value}"
            histogram[label] += 1
        
        return histogram
    
    def _histogram_intersection(self, hist1: Dict[str, int], hist2: Dict[str, int]) -> float:
        """Compute histogram intersection kernel."""
        # Get all keys
        all_keys = set(hist1.keys()) | set(hist2.keys())
        
        if not all_keys:
            return 0.0
        
        intersection = sum(min(hist1.get(k, 0), hist2.get(k, 0)) for k in all_keys)
        union = sum(max(hist1.get(k, 0), hist2.get(k, 0)) for k in all_keys)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def _extend_graph(
        self,
        graph: MultiAgentInteractionGraph,
        edge: TemporalEdge
    ) -> MultiAgentInteractionGraph:
        """Create new graph with candidate edge added."""
        # Create shallow copy
        extended = MultiAgentInteractionGraph()
        
        # Copy existing nodes and edges
        for node in graph.nodes.values():
            extended.add_node(node)
        for existing_edge in graph.edges.values():
            extended.add_edge(existing_edge)
        
        # Add candidate edge
        extended.add_edge(edge)
        
        return extended


class AdaptiveRouter:
    """
    Graph-Informed Adaptive Router.
    
    Uses motif library K to compute transition probabilities:
    P(e_{t+1} = (u,v) | G_t) ∝ exp(γ · Sim(G_t ∪ {(u,v)}, K))
    """
    
    def __init__(
        self,
        library: MotifLibrary,
        gamma: float = 1.0,
        similarity_metric: SimilarityMetric = SimilarityMetric.PARTIAL_MATCH,
        temperature: float = 1.0,
        exploration_rate: float = 0.1,
        config: Dict[str, Any] = None
    ):
        """
        Args:
            library: Motif library K
            gamma: Scaling factor for similarity scores
            similarity_metric: How to compute Sim(·)
            temperature: Softmax temperature for probability computation
            exploration_rate: Probability of random exploration
            config: Additional configuration
        """
        self.library = library
        self.gamma = gamma
        self.similarity = SubgraphSimilarity(similarity_metric)
        self.temperature = temperature
        self.exploration_rate = exploration_rate
        self.config = config or {}
        
        # History for learning
        self.routing_history: List[RoutingDecision] = []
    
    def route(
        self,
        current_graph: MultiAgentInteractionGraph,
        candidates: Optional[List[TransitionCandidate]] = None
    ) -> RoutingDecision:
        """
        Select next edge based on motif-informed routing.
        
        Args:
            current_graph: Current graph state G_t
            candidates: Optional pre-generated candidates
        
        Returns:
            RoutingDecision with selected candidate and metadata
        """
        # Generate candidates if not provided
        if candidates is None:
            candidates = self._generate_candidates(current_graph)
        
        if not candidates:
            raise ValueError("No valid transition candidates")
        
        # Compute similarity scores
        for candidate in candidates:
            edge = TemporalEdge(
                source=candidate.source,
                target=candidate.target,
                features=candidate.features or PedagogicalFeatures()
            )
            sim, motifs = self.similarity.compute(current_graph, edge, self.library)
            candidate.similarity = sim
            candidate.score = self.gamma * sim
            candidate.matching_motifs = motifs
        
        # Compute transition probabilities
        probabilities = self._compute_probabilities(candidates)
        
        # Apply exploration (epsilon-greedy style)
        if np.random.random() < self.exploration_rate:
            # Random selection
            selected_idx = np.random.randint(len(candidates))
            reasoning = "Random exploration"
        else:
            # Sample from probability distribution
            selected_idx = np.random.choice(len(candidates), p=probabilities)
            reasoning = f"Motif-informed selection (top motifs: {[m.name for m in candidates[selected_idx].matching_motifs[:3]]})"
        
        decision = RoutingDecision(
            selected_candidate=candidates[selected_idx],
            all_candidates=candidates,
            probabilities=probabilities,
            reasoning=reasoning
        )
        
        self.routing_history.append(decision)
        return decision
    
    def _generate_candidates(
        self,
        graph: MultiAgentInteractionGraph
    ) -> List[TransitionCandidate]:
        """Generate valid transition candidates for next timestep."""
        candidates = []
        next_timestep = graph.max_timestep + 1
        
        # Get current active agents (those with recent activity)
        active_window = self.config.get("active_window", 3)
        recent_agents = set()
        for node in graph.nodes.values():
            if node.timestep >= graph.max_timestep - active_window:
                recent_agents.add(node.agent)
        
        # Generate candidate transitions
        for source_role in recent_agents:
            source_node = TemporalNode(source_role, graph.max_timestep)
            
            for target_role in AgentRole:
                # Skip self-loops unless configured
                if target_role == source_role and not self.config.get("allow_self_loops", False):
                    continue
                
                target_node = TemporalNode(target_role, next_timestep)
                
                # Check if transition is valid (domain constraints)
                if self._is_valid_transition(source_role, target_role, graph):
                    candidates.append(TransitionCandidate(
                        source=source_node,
                        target=target_node
                    ))
        
        return candidates
    
    def _is_valid_transition(
        self,
        source: AgentRole,
        target: AgentRole,
        graph: MultiAgentInteractionGraph
    ) -> bool:
        """
        Check if a transition is valid given domain constraints.
        Can be customized based on pedagogical rules.
        """
        # Default valid transitions (can be customized)
        valid_transitions = {
            AgentRole.STUDENT: {AgentRole.REVIEWER, AgentRole.TUTOR},
            AgentRole.TUTOR: {AgentRole.STUDENT},
            AgentRole.REVIEWER: {AgentRole.STUDENT, AgentRole.COORDINATOR},
            AgentRole.COORDINATOR: {AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER}
        }
        
        return target in valid_transitions.get(source, set())
    
    def _compute_probabilities(
        self,
        candidates: List[TransitionCandidate]
    ) -> np.ndarray:
        """
        Compute P(e_{t+1} = (u,v) | G_t) ∝ exp(γ · Sim(...))
        """
        scores = np.array([c.score for c in candidates])
        
        # Apply temperature
        scaled_scores = scores / self.temperature
        
        # Softmax with numerical stability
        exp_scores = np.exp(scaled_scores - np.max(scaled_scores))
        probabilities = exp_scores / exp_scores.sum()
        
        return probabilities
    
    def update_gamma(self, new_gamma: float) -> None:
        """Update scaling factor gamma."""
        self.gamma = new_gamma
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get routing statistics."""
        if not self.routing_history:
            return {}
        
        avg_prob_selected = np.mean([
            d.probabilities[d.all_candidates.index(d.selected_candidate)]
            for d in self.routing_history
        ])
        
        motif_counts = defaultdict(int)
        for decision in self.routing_history:
            for motif in decision.selected_candidate.matching_motifs:
                motif_counts[motif.name or motif.id] += 1
        
        return {
            "total_decisions": len(self.routing_history),
            "avg_selection_probability": avg_prob_selected,
            "top_motifs_triggered": dict(sorted(
                motif_counts.items(),
                key=lambda x: x[1],
                reverse=True
            )[:5])
        }


class HierarchicalRouter:
    """
    Multi-level routing with macro and micro decisions.
    
    - Macro level: Select target motif pattern to work toward
    - Micro level: Select next immediate transition
    """
    
    def __init__(
        self,
        library: MotifLibrary,
        config: Dict[str, Any] = None
    ):
        self.library = library
        self.config = config or {}
        
        self.micro_router = AdaptiveRouter(
            library,
            gamma=config.get("micro_gamma", 1.0) if config else 1.0,
            temperature=config.get("micro_temp", 1.0) if config else 1.0
        )
        
        self.current_target_motif: Optional[Motif] = None
        self.progress_toward_target: float = 0.0
    
    def set_target_motif(self, motif: Motif) -> None:
        """Set the macro-level target motif."""
        self.current_target_motif = motif
        self.progress_toward_target = 0.0
    
    def select_target_motif(
        self,
        graph: MultiAgentInteractionGraph,
        strategy: str = "highest_quality"
    ) -> Motif:
        """
        Select target motif based on current state and strategy.
        
        Strategies:
        - highest_quality: Select motif with highest Z-score + MI
        - most_reachable: Select motif closest to current pattern
        - exploration: Randomly sample from top motifs
        """
        if strategy == "highest_quality":
            top_motifs = self.library.get_top_motifs(n=1, by="combined")
            if top_motifs:
                self.current_target_motif = top_motifs[0]
        
        elif strategy == "most_reachable":
            best_motif = None
            best_reachability = -1
            
            for motif in self.library.motifs.values():
                reachability = self._compute_reachability(graph, motif)
                if reachability > best_reachability:
                    best_reachability = reachability
                    best_motif = motif
            
            self.current_target_motif = best_motif
        
        elif strategy == "exploration":
            top_motifs = self.library.get_top_motifs(n=5, by="combined")
            if top_motifs:
                self.current_target_motif = np.random.choice(top_motifs)
        
        return self.current_target_motif
    
    def route(
        self,
        graph: MultiAgentInteractionGraph
    ) -> RoutingDecision:
        """
        Make routing decision guided by target motif.
        """
        if self.current_target_motif is None:
            self.select_target_motif(graph)
        
        # Filter candidates that progress toward target
        all_candidates = self.micro_router._generate_candidates(graph)
        guided_candidates = self._filter_toward_target(graph, all_candidates)
        
        # Use filtered candidates if available, else fall back to all
        candidates = guided_candidates if guided_candidates else all_candidates
        
        return self.micro_router.route(graph, candidates)
    
    def _compute_reachability(
        self,
        graph: MultiAgentInteractionGraph,
        motif: Motif
    ) -> float:
        """Compute how easily a motif can be reached from current state."""
        sim = SubgraphSimilarity(SimilarityMetric.PARTIAL_MATCH)
        # Create dummy edge to compute current similarity
        dummy_edge = TemporalEdge(
            source=TemporalNode(AgentRole.COORDINATOR, graph.max_timestep),
            target=TemporalNode(AgentRole.COORDINATOR, graph.max_timestep + 1),
            features=PedagogicalFeatures()
        )
        
        current_sim, _ = sim.compute(graph, dummy_edge, self.library)
        return current_sim
    
    def _filter_toward_target(
        self,
        graph: MultiAgentInteractionGraph,
        candidates: List[TransitionCandidate]
    ) -> List[TransitionCandidate]:
        """Filter candidates that move toward target motif."""
        if self.current_target_motif is None:
            return candidates
        
        # Get expected next agent from target motif
        current_pattern = self.micro_router.similarity._get_graph_pattern(graph)
        target_pattern = self.micro_router.similarity._get_agent_pattern(
            self.current_target_motif
        )
        
        # Find where we are in the pattern
        pattern_idx = self._find_pattern_position(current_pattern, target_pattern)
        
        if pattern_idx is None or pattern_idx >= len(target_pattern) - 1:
            return candidates
        
        # Expected next agent
        expected_next = target_pattern[pattern_idx + 1]
        
        # Filter to candidates targeting expected agent
        filtered = [c for c in candidates if c.target.agent == expected_next]
        
        return filtered
    
    def _find_pattern_position(
        self,
        current: List[AgentRole],
        target: List[AgentRole]
    ) -> Optional[int]:
        """Find current position in target pattern."""
        if not current or not target:
            return None
        
        # Simple: match last few agents
        for i in range(len(target) - 1, -1, -1):
            if current[-1] == target[i]:
                return i
        
        return None
