"""
Temporal Graph Motif Analysis (T-GMA) Framework
Higher-Order Motif Mining

Implements:
- Candidate Generation: Extract all k-node temporal subgraphs
- Statistical Significance (Z-score) calculation
- Mutual Information (MI) with benchmark scores
- Motif Library management
"""

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict
import numpy as np
from itertools import combinations
import hashlib

from graph import (
    MultiAgentInteractionGraph,
    TimeUnrolledDAG,
    TemporalNode,
    TemporalEdge,
    AgentRole
)


@dataclass
class Motif:
    """
    A Success Motif M* - a subgraph structure that is statistically
    over-represented in high-performing logs.
    """
    id: str
    nodes: List[TemporalNode]
    edges: List[TemporalEdge]
    canonical_form: str  # Hash-based canonical representation
    z_score: float = 0.0
    mutual_information: float = 0.0
    frequency: int = 0
    name: Optional[str] = None  # e.g., "Triadic Feedback Loop"
    description: Optional[str] = None
    
    def __hash__(self):
        return hash(self.canonical_form)
    
    def __eq__(self, other):
        if not isinstance(other, Motif):
            return False
        return self.canonical_form == other.canonical_form


@dataclass
class MotifMatch:
    """A match of a motif in a specific graph."""
    motif: Motif
    matched_nodes: Dict[str, TemporalNode]  # motif_node_id -> graph_node
    matched_edges: Dict[str, TemporalEdge]  # motif_edge_id -> graph_edge
    start_timestep: int
    end_timestep: int


class MotifLibrary:
    """
    Motif Library K storing patterns with high Z_m and I(m; Y).
    
    Common pedagogical motifs include:
    - Triadic Feedback Loops
    - Scaffolded Refinement
    - Knowledge Injection Chains
    """
    
    def __init__(self):
        self.motifs: Dict[str, Motif] = {}
        self.motif_index: Dict[str, Set[str]] = defaultdict(set)  # canonical_form -> motif_ids
    
    def add_motif(self, motif: Motif) -> None:
        """Add a motif to the library."""
        self.motifs[motif.id] = motif
        self.motif_index[motif.canonical_form].add(motif.id)
    
    def get_motif(self, motif_id: str) -> Optional[Motif]:
        """Retrieve a motif by ID."""
        return self.motifs.get(motif_id)
    
    def get_top_motifs(self, n: int = 10, by: str = "z_score") -> List[Motif]:
        """Get top N motifs ranked by specified metric."""
        if by == "z_score":
            key = lambda m: m.z_score
        elif by == "mutual_information":
            key = lambda m: m.mutual_information
        elif by == "combined":
            key = lambda m: m.z_score * m.mutual_information
        else:
            key = lambda m: m.z_score
        
        sorted_motifs = sorted(self.motifs.values(), key=key, reverse=True)
        return sorted_motifs[:n]
    
    def find_similar(self, motif: Motif, threshold: float = 0.8) -> List[Motif]:
        """Find motifs similar to the given one."""
        similar = []
        for existing in self.motifs.values():
            if existing.id != motif.id:
                similarity = self._compute_structural_similarity(motif, existing)
                if similarity >= threshold:
                    similar.append(existing)
        return similar
    
    def _compute_structural_similarity(self, m1: Motif, m2: Motif) -> float:
        """Compute structural similarity between two motifs."""
        # Simple graph edit distance approximation
        # Compare node counts
        node_diff = abs(len(m1.nodes) - len(m2.nodes))
        edge_diff = abs(len(m1.edges) - len(m2.edges))
        
        # Compare agent role sequences
        pattern1 = sorted([n.agent for n in m1.nodes], key=lambda x: x.value)
        pattern2 = sorted([n.agent for n in m2.nodes], key=lambda x: x.value)
        
        # Count matching roles
        role_matches = sum(1 for r1, r2 in zip(pattern1, pattern2) if r1 == r2)
        max_len = max(len(pattern1), len(pattern2))
        role_similarity = role_matches / max_len if max_len > 0 else 0.0
        
        # Combine metrics
        structure_similarity = 1.0 - (node_diff + edge_diff) / 10.0
        structure_similarity = max(0.0, min(structure_similarity, 1.0))
        
        # Weighted combination
        similarity = 0.6 * role_similarity + 0.4 * structure_similarity
        
        return similarity
    
    def save(self, filepath: str) -> None:
        """Save library to file."""
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, filepath: str) -> 'MotifLibrary':
        """Load library from file."""
        import pickle
        with open(filepath, 'rb') as f:
            return pickle.load(f)


class FrequentSubgraphMiner:
    """
    Frequent Subgraph Mining (FSM) approach for discovering success motifs.
    
    Pipeline:
    1. Candidate Generation: Extract k-node temporal subgraphs
    2. Statistical Significance: Z-score against null model
    3. Mutual Information: Rank by MI with benchmark scores
    """
    
    def __init__(self, k: int = 4, min_frequency: int = 5, z_threshold: float = 2.0):
        """
        Args:
            k: Number of nodes in motifs to extract
            min_frequency: Minimum frequency for a motif to be considered
            z_threshold: Minimum Z-score for statistical significance
        """
        self.k = k
        self.min_frequency = min_frequency
        self.z_threshold = z_threshold
    
    def mine(
        self,
        success_graphs: List[MultiAgentInteractionGraph],
        benchmark_scores: List[float],
        num_null_samples: int = 100
    ) -> MotifLibrary:
        """
        Main mining pipeline.
        
        Args:
            success_graphs: List of interaction graphs from successful sessions
            benchmark_scores: Corresponding benchmark scores Y
            num_null_samples: Number of randomized graphs for null model
        
        Returns:
            MotifLibrary containing significant motifs
        """
        # Step 1: Candidate Generation
        all_candidates = self._generate_all_candidates(success_graphs)
        
        # Step 2: Count frequencies in observed data
        motif_counts = self._count_motifs(all_candidates, success_graphs)
        
        # Step 3: Generate null model and compute Z-scores
        null_model = self._generate_null_model(success_graphs, num_null_samples)
        z_scores = self._compute_z_scores(motif_counts, null_model)
        
        # Step 4: Compute Mutual Information with benchmark scores
        mi_scores = self._compute_mutual_information(
            motif_counts, success_graphs, benchmark_scores
        )
        
        # Step 5: Filter and create library
        library = self._create_library(motif_counts, z_scores, mi_scores)
        
        return library
    
    def _generate_all_candidates(
        self,
        graphs: List[MultiAgentInteractionGraph]
    ) -> List[Motif]:
        """
        Candidate Generation: Extract all k-node temporal subgraphs.
        M = {m_1, m_2, ..., m_n} where k=4
        """
        all_motifs = []
        
        for graph in graphs:
            motifs = self._extract_k_subgraphs(graph)
            all_motifs.extend(motifs)
        
        return all_motifs
    
    def _extract_k_subgraphs(self, graph: MultiAgentInteractionGraph) -> List[Motif]:
        """Extract all k-node connected subgraphs from a single graph."""
        motifs = []
        node_ids = list(graph.nodes.keys())
        
        # Generate all combinations of k nodes
        for node_combo in combinations(node_ids, self.k):
            subgraph = graph.get_subgraph(set(node_combo))
            
            # Check if subgraph is connected
            if self._is_connected(subgraph):
                motif = self._subgraph_to_motif(subgraph)
                motifs.append(motif)
        
        return motifs
    
    def _is_connected(self, graph: MultiAgentInteractionGraph) -> bool:
        """Check if graph is weakly connected."""
        if graph.num_nodes == 0:
            return False
        
        # BFS/DFS to check connectivity (treating as undirected)
        visited = set()
        start_node = next(iter(graph.nodes.keys()))
        queue = [start_node]
        
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            
            # Add neighbors (both directions for weak connectivity)
            neighbors = graph.adjacency.get(node, set()) | graph.reverse_adjacency.get(node, set())
            for neighbor in neighbors:
                if neighbor not in visited:
                    queue.append(neighbor)
        
        return len(visited) == graph.num_nodes
    
    def _subgraph_to_motif(self, subgraph: MultiAgentInteractionGraph) -> Motif:
        """Convert a subgraph to a Motif object."""
        nodes = list(subgraph.nodes.values())
        edges = list(subgraph.edges.values())
        canonical = self._compute_canonical_form(subgraph)
        
        return Motif(
            id=f"motif_{canonical[:12]}",
            nodes=nodes,
            edges=edges,
            canonical_form=canonical
        )
    
    def _compute_canonical_form(self, graph: MultiAgentInteractionGraph) -> str:
        """
        Compute canonical hash for graph isomorphism.
        Two isomorphic graphs should have the same canonical form.
        """
        # Sort nodes by role and relative timestep
        sorted_nodes = sorted(
            graph.nodes.values(),
            key=lambda n: (n.agent.value, n.timestep)
        )
        
        # Create adjacency signature
        node_idx = {n.id: i for i, n in enumerate(sorted_nodes)}
        edge_tuples = []
        
        for edge in graph.edges.values():
            src_idx = node_idx[edge.source.id]
            tgt_idx = node_idx[edge.target.id]
            edge_tuples.append((src_idx, tgt_idx))
        
        edge_tuples.sort()
        
        # Create canonical string
        node_signature = "_".join(f"{n.agent.value}" for n in sorted_nodes)
        edge_signature = "_".join(f"{s}-{t}" for s, t in edge_tuples)
        
        canonical_str = f"{node_signature}|{edge_signature}"
        return hashlib.md5(canonical_str.encode()).hexdigest()
    
    def _count_motifs(
        self,
        candidates: List[Motif],
        graphs: List[MultiAgentInteractionGraph]
    ) -> Dict[str, int]:
        """Count frequency of each canonical motif form."""
        counts = defaultdict(int)
        
        for motif in candidates:
            counts[motif.canonical_form] += 1
        
        return dict(counts)
    
    def _generate_null_model(
        self,
        graphs: List[MultiAgentInteractionGraph],
        num_samples: int
    ) -> Dict[str, List[int]]:
        """
        Generate null model G_null via randomized edge-shuffling.
        
        Returns counts for each motif across all null samples.
        """
        null_counts = defaultdict(list)
        
        for _ in range(num_samples):
            # Shuffle edges while preserving degree distribution
            shuffled_graphs = [self._shuffle_edges(g) for g in graphs]
            
            # Extract motifs from shuffled graphs
            candidates = self._generate_all_candidates(shuffled_graphs)
            sample_counts = self._count_motifs(candidates, shuffled_graphs)
            
            for canonical, count in sample_counts.items():
                null_counts[canonical].append(count)
            
            # Add zeros for motifs not found in this sample
            for canonical in null_counts:
                if canonical not in sample_counts:
                    null_counts[canonical].append(0)
        
        return dict(null_counts)
    
    def _shuffle_edges(
        self,
        graph: MultiAgentInteractionGraph
    ) -> MultiAgentInteractionGraph:
        """Shuffle edges while preserving node degrees."""
        # TODO: Implement edge shuffling algorithm
        # Should maintain temporal constraints (edges go forward in time)
        raise NotImplementedError("Implement edge shuffling")
    
    def _compute_z_scores(
        self,
        observed_counts: Dict[str, int],
        null_model: Dict[str, List[int]]
    ) -> Dict[str, float]:
        """
        Calculate Z-score for each motif:
        Z_m = (N_obs(m) - E[N_rand(m)]) / σ_rand(m)
        """
        z_scores = {}
        
        for canonical, n_obs in observed_counts.items():
            if canonical in null_model:
                null_counts = null_model[canonical]
                mean_rand = np.mean(null_counts)
                std_rand = np.std(null_counts)
                
                if std_rand > 0:
                    z_scores[canonical] = (n_obs - mean_rand) / std_rand
                else:
                    # If no variance in null model, use inf if observed > expected
                    z_scores[canonical] = float('inf') if n_obs > mean_rand else 0.0
            else:
                # Motif not in null model - very significant
                z_scores[canonical] = float('inf')
        
        return z_scores
    
    def _compute_mutual_information(
        self,
        motif_counts: Dict[str, int],
        graphs: List[MultiAgentInteractionGraph],
        benchmark_scores: List[float]
    ) -> Dict[str, float]:
        """
        Compute Mutual Information with benchmark scores Y:
        I(m; Y) = Σ_{m∈{0,1}} Σ_{y∈Y} p(m,y) log(p(m,y) / (p(m)p(y)))
        """
        mi_scores = {}
        
        # Discretize benchmark scores into bins
        score_bins = self._discretize_scores(benchmark_scores)
        
        for canonical in motif_counts:
            # Compute presence/absence of motif in each graph
            motif_presence = self._compute_motif_presence(canonical, graphs)
            
            # Compute MI
            mi = self._mutual_information(motif_presence, score_bins)
            mi_scores[canonical] = mi
        
        return mi_scores
    
    def _discretize_scores(self, scores: List[float], n_bins: int = 5) -> List[int]:
        """Discretize continuous scores into bins."""
        if not scores:
            return []
        
        min_score, max_score = min(scores), max(scores)
        if max_score == min_score:
            return [0] * len(scores)
        
        bin_width = (max_score - min_score) / n_bins
        bins = []
        for score in scores:
            bin_idx = min(int((score - min_score) / bin_width), n_bins - 1)
            bins.append(bin_idx)
        
        return bins
    
    def _compute_motif_presence(
        self,
        canonical: str,
        graphs: List[MultiAgentInteractionGraph]
    ) -> List[int]:
        """Compute binary presence/absence of motif in each graph."""
        presence = []
        
        for graph in graphs:
            motifs = self._extract_k_subgraphs(graph)
            found = any(m.canonical_form == canonical for m in motifs)
            presence.append(1 if found else 0)
        
        return presence
    
    def _mutual_information(
        self,
        motif_presence: List[int],
        score_bins: List[int]
    ) -> float:
        """
        Compute mutual information between motif presence and score bins.
        I(m; Y) = Σ p(m,y) log(p(m,y) / (p(m)p(y)))
        """
        n = len(motif_presence)
        if n == 0:
            return 0.0
        
        # Count joint and marginal frequencies
        joint_counts = defaultdict(int)
        m_counts = defaultdict(int)
        y_counts = defaultdict(int)
        
        for m, y in zip(motif_presence, score_bins):
            joint_counts[(m, y)] += 1
            m_counts[m] += 1
            y_counts[y] += 1
        
        # Compute MI
        mi = 0.0
        for (m, y), count in joint_counts.items():
            p_my = count / n
            p_m = m_counts[m] / n
            p_y = y_counts[y] / n
            
            if p_my > 0 and p_m > 0 and p_y > 0:
                mi += p_my * np.log(p_my / (p_m * p_y))
        
        return mi
    
    def _create_library(
        self,
        motif_counts: Dict[str, int],
        z_scores: Dict[str, float],
        mi_scores: Dict[str, float]
    ) -> MotifLibrary:
        """Create MotifLibrary from significant motifs."""
        library = MotifLibrary()
        
        for canonical, count in motif_counts.items():
            z = z_scores.get(canonical, 0.0)
            mi = mi_scores.get(canonical, 0.0)
            
            # Filter by significance
            if count >= self.min_frequency and z >= self.z_threshold:
                motif = Motif(
                    id=f"motif_{canonical[:12]}",
                    nodes=[],  # Would need to store representative nodes
                    edges=[],  # Would need to store representative edges
                    canonical_form=canonical,
                    z_score=z,
                    mutual_information=mi,
                    frequency=count
                )
                library.add_motif(motif)
        
        return library


class MotifMatcher:
    """Finds occurrences of motifs in graphs."""
    
    def __init__(self, library: MotifLibrary):
        self.library = library
    
    def find_matches(
        self,
        graph: MultiAgentInteractionGraph,
        motif: Motif
    ) -> List[MotifMatch]:
        """Find all occurrences of a motif in a graph."""
        matches = []
        
        # Use subgraph isomorphism to find matches
        node_ids = list(graph.nodes.keys())
        k = len(motif.nodes)
        
        for node_combo in combinations(node_ids, k):
            subgraph = graph.get_subgraph(set(node_combo))
            
            if self._is_isomorphic(subgraph, motif):
                match = self._create_match(subgraph, motif)
                matches.append(match)
        
        return matches
    
    def find_all_motifs(
        self,
        graph: MultiAgentInteractionGraph
    ) -> Dict[str, List[MotifMatch]]:
        """Find all library motifs in a graph."""
        results = {}
        
        for motif_id, motif in self.library.motifs.items():
            matches = self.find_matches(graph, motif)
            if matches:
                results[motif_id] = matches
        
        return results
    
    def _is_isomorphic(
        self,
        subgraph: MultiAgentInteractionGraph,
        motif: Motif
    ) -> bool:
        """Check if subgraph is isomorphic to motif."""
        # Simple canonical form comparison
        miner = FrequentSubgraphMiner(k=len(motif.nodes))
        subgraph_canonical = miner._compute_canonical_form(subgraph)
        return subgraph_canonical == motif.canonical_form
    
    def _create_match(
        self,
        subgraph: MultiAgentInteractionGraph,
        motif: Motif
    ) -> MotifMatch:
        """Create a MotifMatch object."""
        timesteps = [n.timestep for n in subgraph.nodes.values()]
        
        return MotifMatch(
            motif=motif,
            matched_nodes={n.id: n for n in subgraph.nodes.values()},
            matched_edges={e.id: e for e in subgraph.edges.values()},
            start_timestep=min(timesteps),
            end_timestep=max(timesteps)
        )


# Predefined Common Motifs
class CommonMotifs:
    """Factory for common pedagogical motifs."""
    
    @staticmethod
    def triadic_feedback_loop() -> Motif:
        """
        Triadic Feedback Loop: S -> R -> S -> R
        Student submits, Reviewer critiques, Student refines, Reviewer approves.
        """
        # Create nodes
        s1 = TemporalNode(AgentRole.STUDENT, 0)
        r1 = TemporalNode(AgentRole.REVIEWER, 1)
        s2 = TemporalNode(AgentRole.STUDENT, 2)
        r2 = TemporalNode(AgentRole.REVIEWER, 3)
        
        # Create edges (simplified - no features)
        from graph import PedagogicalFeatures
        e1 = TemporalEdge(s1, r1, PedagogicalFeatures())
        e2 = TemporalEdge(r1, s2, PedagogicalFeatures())
        e3 = TemporalEdge(s2, r2, PedagogicalFeatures())
        
        return Motif(
            id="triadic_feedback_loop",
            nodes=[s1, r1, s2, r2],
            edges=[e1, e2, e3],
            canonical_form="triadic_feedback_loop",
            name="Triadic Feedback Loop",
            description="S -> R -> S -> R pattern for iterative refinement"
        )
    
    @staticmethod
    def scaffolded_refinement() -> Motif:
        """
        Scaffolded Refinement: T -> S -> R -> S
        Tutor provides hint, Student attempts, Reviewer critiques, Student refines.
        """
        t1 = TemporalNode(AgentRole.TUTOR, 0)
        s1 = TemporalNode(AgentRole.STUDENT, 1)
        r1 = TemporalNode(AgentRole.REVIEWER, 2)
        s2 = TemporalNode(AgentRole.STUDENT, 3)
        
        from graph import PedagogicalFeatures
        e1 = TemporalEdge(t1, s1, PedagogicalFeatures())
        e2 = TemporalEdge(s1, r1, PedagogicalFeatures())
        e3 = TemporalEdge(r1, s2, PedagogicalFeatures())
        
        return Motif(
            id="scaffolded_refinement",
            nodes=[t1, s1, r1, s2],
            edges=[e1, e2, e3],
            canonical_form="scaffolded_refinement",
            name="Scaffolded Refinement",
            description="T -> S -> R -> S pattern with tutor guidance"
        )
    
    @staticmethod
    def knowledge_injection_chain() -> Motif:
        """
        Knowledge Injection Chain: T -> S -> T -> S
        Iterative tutor guidance with student responses.
        """
        t1 = TemporalNode(AgentRole.TUTOR, 0)
        s1 = TemporalNode(AgentRole.STUDENT, 1)
        t2 = TemporalNode(AgentRole.TUTOR, 2)
        s2 = TemporalNode(AgentRole.STUDENT, 3)
        
        from graph import PedagogicalFeatures
        e1 = TemporalEdge(t1, s1, PedagogicalFeatures())
        e2 = TemporalEdge(s1, t2, PedagogicalFeatures())
        e3 = TemporalEdge(t2, s2, PedagogicalFeatures())
        
        return Motif(
            id="knowledge_injection_chain",
            nodes=[t1, s1, t2, s2],
            edges=[e1, e2, e3],
            canonical_form="knowledge_injection_chain",
            name="Knowledge Injection Chain",
            description="T -> S -> T -> S pattern for iterative knowledge transfer"
        )
