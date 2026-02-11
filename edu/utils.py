"""
Temporal Graph Motif Analysis (T-GMA) Framework
Utility Functions

Common utilities for graph operations, visualization, and analysis.
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from collections import defaultdict

from graph import (
    MultiAgentInteractionGraph,
    TimeUnrolledDAG,
    TemporalNode,
    TemporalEdge,
    AgentRole,
    Message
)
from motifs import Motif, MotifLibrary


# =============================================================================
# Graph Utilities
# =============================================================================

def compute_graph_statistics(graph: MultiAgentInteractionGraph) -> Dict[str, Any]:
    """Compute various statistics for a graph."""
    stats = {
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "max_timestep": graph.max_timestep,
        "density": 0.0,
        "agent_distribution": {},
        "avg_degree": 0.0
    }
    
    if graph.num_nodes > 1:
        max_edges = graph.num_nodes * (graph.num_nodes - 1)
        stats["density"] = graph.num_edges / max_edges if max_edges > 0 else 0
    
    # Agent distribution
    agent_counts = defaultdict(int)
    for node in graph.nodes.values():
        agent_counts[node.agent.value] += 1
    stats["agent_distribution"] = dict(agent_counts)
    
    # Average degree
    if graph.num_nodes > 0:
        total_degree = sum(
            len(graph.adjacency.get(nid, set())) + len(graph.reverse_adjacency.get(nid, set()))
            for nid in graph.nodes
        )
        stats["avg_degree"] = total_degree / graph.num_nodes
    
    return stats


def find_longest_path(graph: MultiAgentInteractionGraph) -> List[TemporalNode]:
    """Find the longest temporal path in the graph."""
    if graph.num_nodes == 0:
        return []
    
    # Topological sort for DAG
    sorted_nodes = topological_sort(graph)
    
    # DP for longest path
    dist = {node.id: 0 for node in sorted_nodes}
    parent = {node.id: None for node in sorted_nodes}
    
    for node in sorted_nodes:
        for neighbor_id in graph.adjacency.get(node.id, set()):
            if dist[neighbor_id] < dist[node.id] + 1:
                dist[neighbor_id] = dist[node.id] + 1
                parent[neighbor_id] = node.id
    
    # Backtrack to find path
    end_node = max(dist.keys(), key=lambda x: dist[x])
    path = []
    current = end_node
    while current is not None:
        path.append(graph.nodes[current])
        current = parent[current]
    
    return list(reversed(path))


def topological_sort(graph: MultiAgentInteractionGraph) -> List[TemporalNode]:
    """Topological sort of graph nodes."""
    in_degree = {nid: 0 for nid in graph.nodes}
    for nid in graph.nodes:
        for neighbor in graph.adjacency.get(nid, set()):
            in_degree[neighbor] += 1
    
    queue = [nid for nid, deg in in_degree.items() if deg == 0]
    sorted_nodes = []
    
    while queue:
        nid = queue.pop(0)
        sorted_nodes.append(graph.nodes[nid])
        
        for neighbor in graph.adjacency.get(nid, set()):
            in_degree[neighbor] -= 1
            if in_degree[neighbor] == 0:
                queue.append(neighbor)
    
    return sorted_nodes


def extract_interaction_sequence(graph: MultiAgentInteractionGraph) -> List[Tuple[AgentRole, AgentRole]]:
    """Extract sequence of agent interactions."""
    edges_sorted = sorted(
        graph.edges.values(),
        key=lambda e: e.source.timestep
    )
    return [(e.source.agent, e.target.agent) for e in edges_sorted]


# =============================================================================
# Motif Utilities
# =============================================================================

def summarize_motif_library(library: MotifLibrary) -> str:
    """Generate a summary of the motif library."""
    lines = [
        f"Motif Library Summary",
        f"=" * 50,
        f"Total motifs: {len(library.motifs)}",
        "",
        "Top 5 by Z-score:"
    ]
    
    for m in library.get_top_motifs(n=5, by="z_score"):
        lines.append(f"  - {m.name or m.id}: Z={m.z_score:.3f}, MI={m.mutual_information:.4f}")
    
    lines.extend(["", "Top 5 by Mutual Information:"])
    for m in library.get_top_motifs(n=5, by="mutual_information"):
        lines.append(f"  - {m.name or m.id}: Z={m.z_score:.3f}, MI={m.mutual_information:.4f}")
    
    return "\n".join(lines)


def motif_to_pattern_string(motif: Motif) -> str:
    """Convert motif to human-readable pattern string."""
    if not motif.nodes:
        return "<empty>"
    
    sorted_nodes = sorted(motif.nodes, key=lambda n: n.timestep)
    agents = [n.agent.value for n in sorted_nodes]
    return " -> ".join(agents)


def compare_motifs(m1: Motif, m2: Motif) -> Dict[str, Any]:
    """Compare two motifs."""
    return {
        "same_structure": m1.canonical_form == m2.canonical_form,
        "z_score_diff": m1.z_score - m2.z_score,
        "mi_diff": m1.mutual_information - m2.mutual_information,
        "frequency_diff": m1.frequency - m2.frequency,
        "pattern_m1": motif_to_pattern_string(m1),
        "pattern_m2": motif_to_pattern_string(m2)
    }


# =============================================================================
# Message / Dialogue Utilities
# =============================================================================

def messages_to_dialogue_string(messages: List[Message]) -> str:
    """Convert messages to readable dialogue format."""
    lines = []
    for msg in sorted(messages, key=lambda m: m.timestep):
        lines.append(f"[t={msg.timestep}] {msg.sender.value} -> {msg.receiver.value}: {msg.content[:100]}...")
    return "\n".join(lines)


def compute_dialogue_statistics(messages: List[Message]) -> Dict[str, Any]:
    """Compute statistics for a dialogue."""
    if not messages:
        return {"total_messages": 0}
    
    agent_message_counts = defaultdict(int)
    agent_word_counts = defaultdict(int)
    
    for msg in messages:
        agent_message_counts[msg.sender.value] += 1
        agent_word_counts[msg.sender.value] += len(msg.content.split())
    
    return {
        "total_messages": len(messages),
        "total_turns": max(m.timestep for m in messages) + 1,
        "messages_per_agent": dict(agent_message_counts),
        "avg_words_per_agent": {
            agent: count / agent_message_counts[agent]
            for agent, count in agent_word_counts.items()
        }
    }


# =============================================================================
# Visualization Helpers
# =============================================================================

def graph_to_networkx(graph: MultiAgentInteractionGraph):
    """Convert to NetworkX graph for visualization."""
    try:
        import networkx as nx
    except ImportError:
        raise ImportError("NetworkX required for this function. Install with: pip install networkx")
    
    G = nx.DiGraph()
    
    # Add nodes with attributes
    for node in graph.nodes.values():
        G.add_node(
            node.id,
            agent=node.agent.value,
            timestep=node.timestep
        )
    
    # Add edges with attributes
    for edge in graph.edges.values():
        G.add_edge(
            edge.source.id,
            edge.target.id,
            features=edge.features.to_vector().tolist() if edge.features else []
        )
    
    return G


def generate_mermaid_diagram(graph: MultiAgentInteractionGraph) -> str:
    """Generate Mermaid diagram code for the graph."""
    lines = ["graph LR"]
    
    # Add node definitions
    for node in graph.nodes.values():
        label = f"{node.agent.value}_{node.timestep}"
        lines.append(f"    {node.id}[{label}]")
    
    # Add edges
    for edge in graph.edges.values():
        lines.append(f"    {edge.source.id} --> {edge.target.id}")
    
    return "\n".join(lines)


def generate_latex_figure(graph: MultiAgentInteractionGraph) -> str:
    """Generate LaTeX/TikZ code for the graph."""
    lines = [
        "\\begin{tikzpicture}[",
        "  node distance=2cm,",
        "  every node/.style={circle, draw, minimum size=0.8cm}",
        "]"
    ]
    
    # Position nodes in a grid (agents x timesteps)
    agent_y = {role: i * 1.5 for i, role in enumerate(AgentRole)}
    
    for node in graph.nodes.values():
        x = node.timestep * 2
        y = agent_y[node.agent]
        label = f"{node.agent.value}$_{{{node.timestep}}}$"
        lines.append(f"  \\node ({node.id}) at ({x}, {-y}) {{{label}}};")
    
    # Add edges
    for edge in graph.edges.values():
        lines.append(f"  \\draw[->] ({edge.source.id}) -- ({edge.target.id});")
    
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines)


# =============================================================================
# Validation Utilities
# =============================================================================

def validate_graph(graph: MultiAgentInteractionGraph) -> Tuple[bool, List[str]]:
    """Validate graph structure and constraints."""
    errors = []
    
    # Check temporal ordering
    for edge in graph.edges.values():
        if edge.source.timestep >= edge.target.timestep:
            errors.append(
                f"Edge {edge.id} violates temporal ordering: "
                f"source t={edge.source.timestep}, target t={edge.target.timestep}"
            )
    
    # Check for disconnected components
    if graph.num_nodes > 0:
        visited = set()
        start = next(iter(graph.nodes.keys()))
        queue = [start]
        
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            
            neighbors = graph.adjacency.get(node, set()) | graph.reverse_adjacency.get(node, set())
            queue.extend(n for n in neighbors if n not in visited)
        
        if len(visited) < graph.num_nodes:
            errors.append(
                f"Graph has disconnected components: "
                f"{len(visited)} reachable, {graph.num_nodes} total"
            )
    
    # Check valid agent roles
    for node in graph.nodes.values():
        if not isinstance(node.agent, AgentRole):
            errors.append(f"Node {node.id} has invalid agent role: {node.agent}")
    
    return len(errors) == 0, errors


def validate_motif(motif: Motif) -> Tuple[bool, List[str]]:
    """Validate motif structure."""
    errors = []
    
    if not motif.nodes:
        errors.append("Motif has no nodes")
    
    if not motif.edges and len(motif.nodes) > 1:
        errors.append("Motif has multiple nodes but no edges")
    
    # Check edge connectivity
    node_ids = {n.id for n in motif.nodes}
    for edge in motif.edges:
        if edge.source.id not in node_ids:
            errors.append(f"Edge source {edge.source.id} not in motif nodes")
        if edge.target.id not in node_ids:
            errors.append(f"Edge target {edge.target.id} not in motif nodes")
    
    return len(errors) == 0, errors
