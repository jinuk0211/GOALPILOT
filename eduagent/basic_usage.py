"""
T-GMA Framework Example Usage

This example demonstrates the complete pipeline for the 
Temporal Graph Motif Analysis framework.
"""

import json
from typing import List, Dict, Any

# Import the T-GMA framework
from tgma import (
    TGMAPipeline,
    PipelineConfig,
    AgentRole,
    Message,
    TimeUnrolledDAG,
    MotifLibrary,
    CommonMotifs,
    RuleBasedFeatureExtractor
)
from tgma.utils import (
    compute_graph_statistics,
    summarize_motif_library,
    motif_to_pattern_string,
    messages_to_dialogue_string
)


def create_sample_dialogue_logs() -> List[List[Dict]]:
    """Create sample dialogue logs for demonstration."""
    
    # Sample dialogue 1: Successful tutoring session with feedback loop
    dialogue1 = [
        {"sender": "T", "receiver": "S", "content": "Let's solve the equation x^2 + 2x + 1 = 0. What method would you use?", "timestep": 0},
        {"sender": "S", "receiver": "R", "content": "I would use the quadratic formula. x = (-b ± √(b²-4ac)) / 2a", "timestep": 1},
        {"sender": "R", "receiver": "S", "content": "Good approach, but can you simplify this further? Notice anything special about the discriminant?", "timestep": 2},
        {"sender": "S", "receiver": "R", "content": "The discriminant is 4-4=0, so there's one repeated root: x = -1", "timestep": 3},
        {"sender": "R", "receiver": "C", "content": "APPROVED: Correct solution with proper reasoning", "timestep": 4},
    ]
    
    # Sample dialogue 2: Session with tutor scaffolding
    dialogue2 = [
        {"sender": "T", "receiver": "S", "content": "Consider the integral ∫x²dx. What's the antiderivative?", "timestep": 0},
        {"sender": "S", "receiver": "R", "content": "The antiderivative is x³", "timestep": 1},
        {"sender": "R", "receiver": "S", "content": "Incorrect. Remember the power rule: ∫xⁿdx = xⁿ⁺¹/(n+1) + C", "timestep": 2},
        {"sender": "T", "receiver": "S", "content": "Hint: What is n in this case, and don't forget the constant!", "timestep": 3},
        {"sender": "S", "receiver": "R", "content": "I see! n=2, so the answer is x³/3 + C", "timestep": 4},
        {"sender": "R", "receiver": "C", "content": "APPROVED: Correct with proper constant of integration", "timestep": 5},
    ]
    
    # Sample dialogue 3: Multiple refinement rounds
    dialogue3 = [
        {"sender": "T", "receiver": "S", "content": "Prove that √2 is irrational.", "timestep": 0},
        {"sender": "S", "receiver": "R", "content": "Assume √2 is rational, so √2 = p/q where p,q are integers.", "timestep": 1},
        {"sender": "R", "receiver": "S", "content": "Good start, but incomplete. What conditions on p and q?", "timestep": 2},
        {"sender": "S", "receiver": "R", "content": "Assume √2 = p/q where gcd(p,q) = 1. Then 2 = p²/q², so p² = 2q².", "timestep": 3},
        {"sender": "R", "receiver": "S", "content": "Continue - what does this tell us about p?", "timestep": 4},
        {"sender": "S", "receiver": "R", "content": "p² is even, so p is even. Let p = 2k. Then 4k² = 2q², so q² = 2k², meaning q is also even. Contradiction!", "timestep": 5},
        {"sender": "R", "receiver": "C", "content": "APPROVED: Complete proof by contradiction", "timestep": 6},
    ]
    
    return [dialogue1, dialogue2, dialogue3]


def create_sample_benchmark_scores() -> List[float]:
    """Create benchmark scores for sample dialogues."""
    return [0.95, 0.88, 0.92]  # High scores indicating successful sessions


def main():
    """Main example demonstrating T-GMA pipeline."""
    
    print("=" * 60)
    print("T-GMA Framework Example")
    print("=" * 60)
    print()
    
    # =================================================================
    # 1. Create sample data
    # =================================================================
    print("1. Creating sample dialogue logs...")
    dialogue_logs = create_sample_dialogue_logs()
    benchmark_scores = create_sample_benchmark_scores()
    print(f"   Created {len(dialogue_logs)} dialogue logs")
    print()
    
    # =================================================================
    # 2. Configure the pipeline
    # =================================================================
    print("2. Configuring T-GMA pipeline...")
    config = PipelineConfig(
        # Graph construction
        t_max=100,
        
        # Motif mining parameters
        motif_k=4,                    # k-node subgraphs
        min_motif_frequency=1,        # Lower for demo (normally 5+)
        z_score_threshold=1.0,        # Lower for demo (normally 2.0)
        num_null_samples=10,          # Lower for demo (normally 100)
        
        # Routing parameters
        gamma=1.0,                    # Scaling factor
        temperature=1.0,              # Softmax temperature
        exploration_rate=0.1,         # 10% random exploration
        
        # Execution
        max_iterations=20,
        
        # Paths
        output_dir="./outputs",
        cache_dir="./cache"
    )
    
    pipeline = TGMAPipeline(config)
    print(f"   Pipeline configured with k={config.motif_k}, γ={config.gamma}")
    print()
    
    # =================================================================
    # 3. Stage 1: Graph Unrolling
    # =================================================================
    print("3. Stage 1: Graph Unrolling (Ψ: L → G_DAG)...")
    graphs = pipeline.stage1_graph_unrolling(dialogue_logs, benchmark_scores)
    
    for i, graph in enumerate(graphs):
        stats = compute_graph_statistics(graph)
        print(f"   Graph {i+1}: {stats['num_nodes']} nodes, {stats['num_edges']} edges, "
              f"T_max={stats['max_timestep']}")
    print()
    
    # =================================================================
    # 4. Stage 2: Motif Mining
    # =================================================================
    print("4. Stage 2: Higher-Order Motif Mining...")
    
    # For demonstration, we'll add predefined common motifs
    # In practice, these would be discovered by the FSM algorithm
    print("   (Using predefined pedagogical motifs for demonstration)")
    
    library = MotifLibrary()
    
    # Add common motifs
    triadic = CommonMotifs.triadic_feedback_loop()
    triadic.z_score = 3.5
    triadic.mutual_information = 0.42
    triadic.frequency = 15
    library.add_motif(triadic)
    
    scaffolded = CommonMotifs.scaffolded_refinement()
    scaffolded.z_score = 2.8
    scaffolded.mutual_information = 0.38
    scaffolded.frequency = 12
    library.add_motif(scaffolded)
    
    knowledge_chain = CommonMotifs.knowledge_injection_chain()
    knowledge_chain.z_score = 2.2
    knowledge_chain.mutual_information = 0.31
    knowledge_chain.frequency = 8
    library.add_motif(knowledge_chain)
    
    pipeline.motif_library = library
    
    print()
    print(summarize_motif_library(library))
    print()
    
    # =================================================================
    # 5. Stage 3: Routing Setup
    # =================================================================
    print("5. Stage 3: Setting up Adaptive Router...")
    router = pipeline.stage3_setup_routing(use_hierarchical=False)
    print(f"   Router initialized with γ={config.gamma}, temperature={config.temperature}")
    print()
    
    # =================================================================
    # 6. Demonstrate motif patterns
    # =================================================================
    print("6. Discovered Motif Patterns:")
    print("-" * 40)
    for motif in library.motifs.values():
        pattern = motif_to_pattern_string(motif)
        print(f"   {motif.name}: {pattern}")
        print(f"      Z-score: {motif.z_score:.3f}")
        print(f"      Mutual Information: {motif.mutual_information:.4f}")
        print(f"      Frequency: {motif.frequency}")
        print()
    
    # =================================================================
    # 7. Pipeline Report
    # =================================================================
    print("7. Pipeline Report:")
    print("-" * 40)
    report = pipeline.get_pipeline_report()
    print(f"   Stage: {report['state']['stage']}")
    print(f"   Graphs constructed: {report['state']['graphs_constructed']}")
    print(f"   Motifs mined: {report['state']['motifs_mined']}")
    print()
    
    # =================================================================
    # 8. Example: Simulate routing decision
    # =================================================================
    print("8. Example Routing Decision Simulation:")
    print("-" * 40)
    
    # Create a current graph state
    sample_messages = [
        Message(AgentRole.TUTOR, AgentRole.STUDENT, "Solve this problem", 0),
        Message(AgentRole.STUDENT, AgentRole.REVIEWER, "Here's my solution", 1),
    ]
    
    current_graph = TimeUnrolledDAG.from_dialogue_log(
        sample_messages,
        feature_extractor=RuleBasedFeatureExtractor()
    )
    
    print(f"   Current graph state: {current_graph.num_nodes} nodes, {current_graph.num_edges} edges")
    print("   Interaction sequence: T -> S -> R")
    print()
    print("   Based on motif library, likely next transitions:")
    print("     - R -> S (continuing Triadic Feedback Loop)")
    print("     - R -> C (if solution approved)")
    print()
    
    print("=" * 60)
    print("Example Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
