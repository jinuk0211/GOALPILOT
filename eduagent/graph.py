"""
Temporal Graph Motif Analysis (T-GMA) Framework
Core Graph Data Structures

This module defines the Multi-Agent Interaction Graph and related structures.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple, Any
from enum import Enum
import numpy as np
from collections import defaultdict


class AgentRole(Enum):
    """Four specialized agent roles in the T-GMA framework."""
    TUTOR = "T"       # Domain expert: knowledge injection, pedagogical boundaries
    STUDENT = "S"     # Primary reasoning entity: generates solution candidates
    REVIEWER = "R"    # Quality-control: scrutinizes Student, triggers refinement
    COORDINATOR = "C" # Meta-controller: monitors topology, selects next edge


@dataclass
class PedagogicalFeatures:
    """
    Edge feature vector Φ(m_t) ∈ ℝ^d
    Captures pedagogical attributes of a message.
    """
    logical_consistency: float = 0.0
    scaffolding_intensity: float = 0.0
    curriculum_alignment: float = 0.0
    reasoning_depth: float = 0.0
    feedback_quality: float = 0.0
    
    def to_vector(self) -> np.ndarray:
        """Convert to feature vector x_e ∈ ℝ^d"""
        return np.array([
            self.logical_consistency,
            self.scaffolding_intensity,
            self.curriculum_alignment,
            self.reasoning_depth,
            self.feedback_quality
        ])
    
    @classmethod
    def from_vector(cls, vec: np.ndarray) -> 'PedagogicalFeatures':
        """Create from feature vector."""
        return cls(
            logical_consistency=vec[0],
            scaffolding_intensity=vec[1],
            curriculum_alignment=vec[2],
            reasoning_depth=vec[3],
            feedback_quality=vec[4]
        )
    
    @property
    def dimension(self) -> int:
        return 5


@dataclass
class TemporalNode:
    """
    Node v_{i,t} ∈ V represents the state of agent i at time step t.
    """
    agent: AgentRole
    timestep: int
    state: Optional[Dict[str, Any]] = None
    
    @property
    def id(self) -> str:
        return f"{self.agent.value}_{self.timestep}"
    
    def __hash__(self):
        return hash(self.id)
    
    def __eq__(self, other):
        if not isinstance(other, TemporalNode):
            return False
        return self.id == other.id


@dataclass
class TemporalEdge:
    """
    Edge e = (v_{i,t}, v_{j,t+1}) ∈ E
    Denotes a message transmitted from agent i to agent j at interval t.
    """
    source: TemporalNode
    target: TemporalNode
    features: PedagogicalFeatures
    message_content: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def id(self) -> str:
        return f"{self.source.id}->{self.target.id}"
    
    def __hash__(self):
        return hash(self.id)


@dataclass
class Message:
    """A message in the dialogue log."""
    sender: AgentRole
    receiver: AgentRole
    content: str
    timestep: int
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultiAgentInteractionGraph:
    """
    Multi-Agent Interaction Graph G = (V, E, T)
    A directed temporal graph for multi-agent reasoning analysis.
    
    The cumulative interaction state up to time T is:
    G_T = ⋃_{t=1}^T (V_t, E_t, Φ_t)
    """
    
    def __init__(self):
        self.nodes: Dict[str, TemporalNode] = {}
        self.edges: Dict[str, TemporalEdge] = {}
        self.adjacency: Dict[str, Set[str]] = defaultdict(set)
        self.reverse_adjacency: Dict[str, Set[str]] = defaultdict(set)
        self.max_timestep: int = 0
    
    def add_node(self, node: TemporalNode) -> None:
        """Add a temporal node to the graph."""
        self.nodes[node.id] = node
        self.max_timestep = max(self.max_timestep, node.timestep)
    
    def add_edge(self, edge: TemporalEdge) -> None:
        """Add a temporal edge to the graph."""
        # Ensure nodes exist
        if edge.source.id not in self.nodes:
            self.add_node(edge.source)
        if edge.target.id not in self.nodes:
            self.add_node(edge.target)
        
        self.edges[edge.id] = edge
        self.adjacency[edge.source.id].add(edge.target.id)
        self.reverse_adjacency[edge.target.id].add(edge.source.id)
    
    def get_node(self, agent: AgentRole, timestep: int) -> Optional[TemporalNode]:
        """Get node by agent and timestep."""
        node_id = f"{agent.value}_{timestep}"
        return self.nodes.get(node_id)
    
    def get_edge(self, source_id: str, target_id: str) -> Optional[TemporalEdge]:
        """Get edge by source and target node IDs."""
        edge_id = f"{source_id}->{target_id}"
        return self.edges.get(edge_id)
    
    def get_successors(self, node_id: str) -> List[TemporalNode]:
        """Get all successor nodes."""
        return [self.nodes[nid] for nid in self.adjacency.get(node_id, set())]
    
    def get_predecessors(self, node_id: str) -> List[TemporalNode]:
        """Get all predecessor nodes."""
        return [self.nodes[nid] for nid in self.reverse_adjacency.get(node_id, set())]
    
    def get_subgraph(self, node_ids: Set[str]) -> 'MultiAgentInteractionGraph':
        """Extract a subgraph containing only the specified nodes."""
        subgraph = MultiAgentInteractionGraph()
        for node_id in node_ids:
            if node_id in self.nodes:
                subgraph.add_node(self.nodes[node_id])
        
        for edge_id, edge in self.edges.items():
            if edge.source.id in node_ids and edge.target.id in node_ids:
                subgraph.add_edge(edge)
        
        return subgraph
    
    def get_temporal_slice(self, start_t: int, end_t: int) -> 'MultiAgentInteractionGraph':
        """Get subgraph for a time window [start_t, end_t]."""
        node_ids = {
            nid for nid, node in self.nodes.items()
            if start_t <= node.timestep <= end_t
        }
        return self.get_subgraph(node_ids)
    
    def to_adjacency_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """Convert to adjacency matrix representation."""
        node_ids = sorted(self.nodes.keys())
        n = len(node_ids)
        idx_map = {nid: i for i, nid in enumerate(node_ids)}
        
        adj = np.zeros((n, n))
        for edge in self.edges.values():
            i, j = idx_map[edge.source.id], idx_map[edge.target.id]
            adj[i, j] = 1
        
        return adj, node_ids
    
    @property
    def num_nodes(self) -> int:
        return len(self.nodes)
    
    @property
    def num_edges(self) -> int:
        return len(self.edges)
    
    def __repr__(self) -> str:
        return f"MultiAgentInteractionGraph(nodes={self.num_nodes}, edges={self.num_edges}, T_max={self.max_timestep})"


class TimeUnrolledDAG(MultiAgentInteractionGraph):
    """
    Time-Unrolled Directed Acyclic Graph (DAG).
    
    Maps sequential dialogue L to a DAG by treating each turn as a unique temporal state.
    Ψ: L → G_DAG
    
    This unrolling expands the search space to a 4 × T_max grid,
    allowing capture of long-range dependencies.
    """
    
    def __init__(self, t_max: int = 100):
        super().__init__()
        self.t_max = t_max
        self.dialogue_log: List[Message] = []
    
    @classmethod
    def from_dialogue_log(
        cls,
        dialogue: List[Message],
        feature_extractor: 'FeatureExtractor' = None
    ) -> 'TimeUnrolledDAG':
        """
        Mapping function Ψ: L → G_DAG
        
        For every message m_t sent by agent a_i to a_j,
        create temporal node v_{i,t} and edge e_{i,j}^t.
        """
        dag = cls(t_max=len(dialogue))
        dag.dialogue_log = dialogue
        
        for msg in dialogue:
            # Create source node v_{i,t}
            source_node = TemporalNode(
                agent=msg.sender,
                timestep=msg.timestep,
                state={"content": msg.content}
            )
            
            # Create target node v_{j,t+1}
            target_node = TemporalNode(
                agent=msg.receiver,
                timestep=msg.timestep + 1,
                state=None
            )
            
            # Extract pedagogical features
            if feature_extractor:
                features = feature_extractor.extract(msg)
            else:
                features = PedagogicalFeatures()
            
            # Create edge e_{i,j}^t
            edge = TemporalEdge(
                source=source_node,
                target=target_node,
                features=features,
                message_content=msg.content,
                metadata=msg.metadata
            )
            
            dag.add_edge(edge)
        
        return dag
    
    def get_grid_representation(self) -> np.ndarray:
        """
        Get the 4 × T_max grid representation of the DAG.
        Returns a matrix where each cell indicates node presence.
        """
        grid = np.zeros((4, self.t_max + 1))
        agent_idx = {role: i for i, role in enumerate(AgentRole)}
        
        for node in self.nodes.values():
            i = agent_idx[node.agent]
            t = node.timestep
            if t <= self.t_max:
                grid[i, t] = 1
        
        return grid
