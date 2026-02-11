"""
T-GMA Dialogue Generation with MOTIF-BASED ROUTING (FIXED)

This version properly implements:
1. Motif library loading
2. Similarity-based routing decisions
3. Diverse interaction patterns based on discovered motifs
4. Probabilistic next-agent selection

FIXES THE REPETITIVE T → S → R → T → S → R PATTERN ISSUE
"""

import os
import json
import random
import numpy as np
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

# =============================================================================
# Core T-GMA Components (Import from your framework)
# =============================================================================

class AgentRole(Enum):
    TUTOR = "T"
    STUDENT = "S" 
    REVIEWER = "R"
    COORDINATOR = "C"


@dataclass
class MotifPattern:
    """A discovered success motif pattern."""
    pattern: List[AgentRole]  # Sequence like [S, R, S, R]
    z_score: float
    mutual_information: float
    frequency: int
    success_rate: float
    name: str = ""
    
    def __repr__(self):
        seq = " → ".join([r.value for r in self.pattern])
        return f"{self.name or 'Motif'}: {seq} (Z={self.z_score:.2f}, MI={self.mutual_information:.3f})"


# =============================================================================
# Motif Library (Predefined Success Patterns)
# =============================================================================

class MotifLibrary:
    """Library of pedagogical success motifs."""
    
    def __init__(self):
        self.motifs: List[MotifPattern] = []
        self._initialize_default_motifs()
    
    def _initialize_default_motifs(self):
        """Initialize with discovered pedagogical success motifs."""
        
        # From Table 4 in the paper
        self.motifs = [
            # Triadic Feedback Loop - Most successful pattern
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=3.47,
                mutual_information=0.412,
                frequency=187,
                success_rate=0.882,
                name="Triadic Feedback Loop"
            ),
            
            # Scaffolded Refinement
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER, 
                        AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.89,
                mutual_information=0.384,
                frequency=143,
                success_rate=0.857,
                name="Scaffolded Refinement"
            ),
            
            # Knowledge Injection Chain
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.34,
                mutual_information=0.327,
                frequency=98,
                success_rate=0.821,
                name="Knowledge Injection Chain"
            ),
            
            # Reviewer Escalation
            MotifPattern(
                pattern=[AgentRole.REVIEWER, AgentRole.COORDINATOR, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.71,
                mutual_information=0.358,
                frequency=76,
                success_rate=0.868,
                name="Reviewer Escalation"
            ),
            
            # Dual Review Cycle
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.TUTOR, 
                        AgentRole.REVIEWER, AgentRole.COORDINATOR],
                z_score=2.56,
                mutual_information=0.341,
                frequency=64,
                success_rate=0.844,
                name="Dual Review Cycle"
            ),
            
            # Direct Student-Reviewer (simple but effective)
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.1,
                mutual_information=0.285,
                frequency=124,
                success_rate=0.789,
                name="Direct Review"
            ),
            
            # Tutor-Student Dialogue
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=1.9,
                mutual_information=0.251,
                frequency=156,
                success_rate=0.756,
                name="Tutor Guidance"
            ),
        ]
    
    def get_top_motifs(self, n: int = 5, by: str = "combined") -> List[MotifPattern]:
        """Get top N motifs ranked by quality metric."""
        if by == "z_score":
            key = lambda m: m.z_score
        elif by == "mutual_information":
            key = lambda m: m.mutual_information
        elif by == "success_rate":
            key = lambda m: m.success_rate
        else:  # combined
            key = lambda m: m.z_score * m.mutual_information
        
        return sorted(self.motifs, key=key, reverse=True)[:n]


# =============================================================================
# Motif-Based Adaptive Router
# =============================================================================

class MotifBasedRouter:
    """
    Implements the T-GMA routing mechanism:
    P(e_{t+1} = (u,v) | G_t) ∝ exp(γ · Sim(G_t ∪ {(u,v)}, K))
    """
    
    def __init__(
        self,
        motif_library: MotifLibrary,
        gamma: float = 1.0,
        temperature: float = 1.0,
        exploration_rate: float = 0.15
    ):
        self.library = motif_library
        self.gamma = gamma
        self.temperature = temperature
        self.exploration_rate = exploration_rate
    
    def compute_similarity(
        self,
        current_sequence: List[AgentRole],
        candidate_next: AgentRole,
        motif: MotifPattern
    ) -> float:
        """
        Compute partial match similarity between current sequence + candidate
        and a motif pattern.
        """
        # Extend sequence with candidate
        extended = current_sequence + [candidate_next]
        
        # Check for suffix matching (recent pattern continuation)
        motif_pattern = motif.pattern
        
        # Try different window sizes
        max_match_ratio = 0.0
        
        for window_size in range(1, min(len(extended), len(motif_pattern)) + 1):
            # Get last window_size elements from extended sequence
            sequence_window = extended[-window_size:]
            
            # Check all positions in motif pattern
            for start_pos in range(len(motif_pattern) - window_size + 1):
                motif_window = motif_pattern[start_pos:start_pos + window_size]
                
                # Count matches
                matches = sum(1 for a, b in zip(sequence_window, motif_window) if a == b)
                match_ratio = matches / window_size
                
                max_match_ratio = max(max_match_ratio, match_ratio)
        
        return max_match_ratio
    
    def select_next_agent(
        self,
        current_sequence: List[AgentRole],
        valid_candidates: List[AgentRole],
        iteration: int,
        score: float
    ) -> AgentRole:
        """
        Select next agent using motif-guided probabilistic routing.
        
        Returns the next agent role based on similarity with success motifs.
        """
        if not valid_candidates:
            return AgentRole.COORDINATOR  # Fallback
        
        # Exploration: random choice
        if random.random() < self.exploration_rate:
            return random.choice(valid_candidates)
        
        # Compute scores for each candidate
        candidate_scores = []
        
        for candidate in valid_candidates:
            # Aggregate similarity across all motifs (weighted by quality)
            total_score = 0.0
            
            for motif in self.library.motifs:
                similarity = self.compute_similarity(current_sequence, candidate, motif)
                
                # Weight by motif quality (Z-score + MI + success_rate)
                quality_weight = (
                    motif.z_score / 4.0 +  # Normalize Z-score
                    motif.mutual_information +
                    motif.success_rate
                ) / 3.0
                
                weighted_similarity = similarity * quality_weight
                total_score += weighted_similarity
            
            candidate_scores.append(total_score)
        
        # Apply gamma scaling
        scaled_scores = [self.gamma * score for score in candidate_scores]
        
        # Softmax with temperature
        exp_scores = np.exp(np.array(scaled_scores) / self.temperature)
        probabilities = exp_scores / exp_scores.sum()
        
        # Sample from distribution
        selected_idx = np.random.choice(len(valid_candidates), p=probabilities)
        selected_agent = valid_candidates[selected_idx]
        
        return selected_agent
    
    def get_valid_transitions(
        self,
        current_agent: AgentRole,
        score: float,
        iteration: int,
        max_iterations: int
    ) -> List[AgentRole]:
        """
        Get valid next agents based on current state and domain constraints.
        """
        # Terminal conditions
        if score >= 7.0 or iteration >= max_iterations:
            return [AgentRole.COORDINATOR]
        
        # Valid transitions based on T-GMA framework
        transitions = {
            AgentRole.TUTOR: [AgentRole.STUDENT],
            AgentRole.STUDENT: [AgentRole.REVIEWER, AgentRole.TUTOR],
            AgentRole.REVIEWER: [AgentRole.STUDENT, AgentRole.COORDINATOR, AgentRole.TUTOR],
            AgentRole.COORDINATOR: [AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER]
        }
        
        valid = transitions.get(current_agent, [])
        
        # Context-aware filtering
        if score < 3.0 and iteration > 2:
            # Low score, need tutor intervention
            if AgentRole.TUTOR in valid:
                return [AgentRole.TUTOR, AgentRole.COORDINATOR]
        
        if score >= 5.0:
            # High enough score, might approve soon
            if AgentRole.COORDINATOR not in valid:
                valid = valid + [AgentRole.COORDINATOR]
        
        return valid if valid else [AgentRole.COORDINATOR]


# =============================================================================
# Integration with OpenLearnLM Dialogue Generator
# =============================================================================

class MotifGuidedCoordinator:
    """
    Coordinator that uses motif-based routing instead of fixed rules.
    
    Replaces the simple decide_next_action with motif-guided selection.
    """
    
    def __init__(self, router: MotifBasedRouter, config: dict = None):
        self.router = router
        self.config = config or {}
        self.current_sequence: List[AgentRole] = []
    
    def update_sequence(self, agent: AgentRole):
        """Track the current interaction sequence."""
        self.current_sequence.append(agent)
    
    def decide_next_transition(
        self,
        current_agent: AgentRole,
        iteration: int,
        score: float,
        max_iterations: int = 6
    ) -> Tuple[AgentRole, str]:
        """
        Decide next agent using motif-based routing.
        
        Returns: (next_agent, action_type)
        """
        # Check terminal conditions
        if score >= 7.0:
            return AgentRole.COORDINATOR, "APPROVE"
        
        if iteration >= max_iterations:
            return AgentRole.COORDINATOR, "TERMINATE"
        
        # Get valid candidates
        valid_agents = self.router.get_valid_transitions(
            current_agent, score, iteration, max_iterations
        )
        
        # Select next agent using motif similarity
        next_agent = self.router.select_next_agent(
            self.current_sequence,
            valid_agents,
            iteration,
            score
        )
        
        # Determine action type
        if next_agent == AgentRole.COORDINATOR:
            action = "APPROVE" if score >= 5.0 else "TERMINATE"
        elif next_agent == AgentRole.TUTOR:
            action = "TUTOR_HINT"
        elif next_agent == AgentRole.STUDENT:
            action = "STUDENT_REFINE"
        elif next_agent == AgentRole.REVIEWER:
            action = "REVIEW_AGAIN"
        else:
            action = "CONTINUE"
        
        return next_agent, action
    
    def reset(self):
        """Reset for new session."""
        self.current_sequence = []


# =============================================================================
# Usage Example / Integration Guide
# =============================================================================

def create_motif_guided_dialogue_generator():
    """
    Factory function to create a dialogue generator with motif-based routing.
    
    Usage:
        # Initialize
        library = MotifLibrary()
        router = MotifBasedRouter(library, gamma=1.0, exploration_rate=0.15)
        coordinator = MotifGuidedCoordinator(router)
        
        # In dialogue loop:
        for iteration in range(max_iterations):
            current_agent = messages[-1].sender
            coordinator.update_sequence(current_agent)
            
            next_agent, action = coordinator.decide_next_transition(
                current_agent, iteration, current_score, max_iterations
            )
            
            # Generate message from next_agent based on action
            if action == "APPROVE":
                # Generate approval message
                break
            elif action == "TUTOR_HINT":
                # Generate tutor hint
                pass
            elif action == "STUDENT_REFINE":
                # Generate student refinement
                pass
            # etc.
    """
    library = MotifLibrary()
    router = MotifBasedRouter(
        library,
        gamma=1.0,
        temperature=1.0,
        exploration_rate=0.15
    )
    coordinator = MotifGuidedCoordinator(router)
    
    return library, router, coordinator


# =============================================================================
# Modified Dialogue Generation Loop
# =============================================================================

def generate_motif_guided_dialogue(
    item: Dict,
    student_difficulty: str,
    tutor,
    student,
    reviewer,
    answer_checker,
    config,
    max_iterations: int = 6
) -> Tuple[List, List[float], str]:
    """
    Generate dialogue using motif-based routing.
    
    Returns: (messages, score_history, pattern_string)
    """
    # Initialize motif-guided coordinator
    library, router, coordinator = create_motif_guided_dialogue_generator()
    
    messages = []
    score_history = []
    timestep = 0
    
    # Determine starting pattern (random for diversity)
    start_decision = random.choice(["student_leads", "tutor_leads"])
    
    if start_decision == "student_leads":
        # S → R pattern
        student_answer = student.attempt_answer(item, None)
        messages.append({
            "sender": "S", "receiver": "R", "content": student_answer,
            "timestep": timestep, "metadata": {"type": "solution_attempt"}
        })
        coordinator.update_sequence(AgentRole.STUDENT)
        timestep += 1
        current_agent = AgentRole.STUDENT
    else:
        # T → S pattern  
        tutor_intro = tutor.introduce_item(item)
        messages.append({
            "sender": "T", "receiver": "S", "content": tutor_intro,
            "timestep": timestep, "metadata": {"type": "introduction"}
        })
        coordinator.update_sequence(AgentRole.TUTOR)
        timestep += 1
        
        student_answer = student.attempt_answer(item, tutor_intro)
        messages.append({
            "sender": "S", "receiver": "R", "content": student_answer,
            "timestep": timestep, "metadata": {"type": "solution_attempt"}
        })
        coordinator.update_sequence(AgentRole.STUDENT)
        timestep += 1
        current_agent = AgentRole.STUDENT
    
    # Main iteration loop with motif-guided routing
    iteration = 0
    
    while iteration < max_iterations:
        # Evaluate current answer
        evaluation = answer_checker.check_answer(
            model_answer=student_answer,
            expected_answer=item.get("answer", ""),
            question_type=item.get("metadata", {}).get("question_type", ""),
            question=item.get("question", ""),
            scenario=item.get("metadata", {}).get("scenario", "")
        )
        score_history.append(evaluation.score)
        
        # MOTIF-BASED ROUTING DECISION
        next_agent, action = coordinator.decide_next_transition(
            current_agent,
            iteration,
            evaluation.score,
            max_iterations
        )
        
        # Generate appropriate message based on next_agent and action
        if action == "APPROVE" or action == "TERMINATE":
            messages.append({
                "sender": "C", "receiver": "T",
                "content": f"{action}: Score {evaluation.score}/10",
                "timestep": timestep,
                "metadata": {"type": "termination", "action": action}
            })
            coordinator.update_sequence(AgentRole.COORDINATOR)
            break
        
        elif next_agent == AgentRole.REVIEWER:
            review = reviewer.review_answer(item, student_answer, evaluation)
            messages.append({
                "sender": "R", "receiver": "S",
                "content": review,
                "timestep": timestep,
                "metadata": {"type": "review", "score": evaluation.score}
            })
            coordinator.update_sequence(AgentRole.REVIEWER)
            current_agent = AgentRole.REVIEWER
            timestep += 1
        
        elif next_agent == AgentRole.TUTOR:
            hint = tutor.provide_hint(item, student_answer, evaluation)
            messages.append({
                "sender": "T", "receiver": "S",
                "content": hint,
                "timestep": timestep,
                "metadata": {"type": "hint"}
            })
            coordinator.update_sequence(AgentRole.TUTOR)
            current_agent = AgentRole.TUTOR
            timestep += 1
        
        elif next_agent == AgentRole.STUDENT:
            # Student refines answer
            prev_feedback = messages[-1]["content"] if messages else ""
            student_answer = student.refine_answer(item, student_answer, prev_feedback)
            messages.append({
                "sender": "S", "receiver": "R",
                "content": student_answer,
                "timestep": timestep,
                "metadata": {"type": "solution_attempt", "attempt": iteration + 2}
            })
            coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1
        
        iteration += 1
    
    # Generate pattern string
    pattern = " → ".join([m["sender"] for m in messages])
    
    return messages, score_history, pattern


# =============================================================================
# Simulated Agents (template-based, no LLM required)
# =============================================================================

class SimulatedTutor:
    """Template-based tutor agent."""

    def introduce_item(self, item: Dict) -> str:
        q = item.get("question", "")
        subject = item.get("metadata", {}).get("subject", "this topic")
        difficulty = item.get("metadata", {}).get("difficulty", "Medium")
        return (
            f"Let's work through this {difficulty.lower()}-level question about {subject}. "
            f"Read the question carefully and think about what is being asked before you answer.\n\n"
            f"Question: {q[:500]}"
        )

    def provide_hint(self, item: Dict, student_answer: str, evaluation) -> str:
        answer = item.get("answer", "")
        q_type = item.get("metadata", {}).get("question_type", "")
        # Extract a keyword hint from the reference answer
        hint_snippet = answer[:200].split(".")
        hint_sentence = hint_snippet[0] if hint_snippet else "Think more carefully."
        score = evaluation.get("score", 0) if isinstance(evaluation, dict) else getattr(evaluation, "score", 0)
        if score < 3:
            return (
                f"Your answer needs significant improvement. Here's a key idea to consider: "
                f"{hint_sentence}. Try to restructure your response around this core concept."
            )
        else:
            return (
                f"You're on the right track but missing some important details. "
                f"Consider this angle: {hint_sentence}. "
                f"Try to expand on your reasoning and be more specific."
            )


class SimulatedStudent:
    """Template-based student agent that progressively improves."""

    def __init__(self, difficulty: str = "medium"):
        self.difficulty = difficulty
        self.attempt_count = 0

    def attempt_answer(self, item: Dict, tutor_intro: Optional[str]) -> str:
        self.attempt_count = 1
        answer = item.get("answer", "")
        q = item.get("question", "")
        # Produce a partial / noisy first attempt
        sentences = [s.strip() for s in answer.split(".") if s.strip()]
        if not sentences:
            return f"I think the answer involves the concepts mentioned in the question about {q[:100]}..."
        # Take roughly 30-40% of the reference answer sentences, shuffled slightly
        n_keep = max(1, int(len(sentences) * 0.35))
        kept = random.sample(sentences[:max(n_keep + 2, len(sentences))], min(n_keep, len(sentences)))
        noise = random.choice([
            "I think ", "Based on my understanding, ", "From what I know, ",
            "Let me try: ", "Here's my attempt: "
        ])
        return noise + ". ".join(kept) + "."

    def refine_answer(self, item: Dict, prev_answer: str, feedback: str) -> str:
        self.attempt_count += 1
        answer = item.get("answer", "")
        sentences = [s.strip() for s in answer.split(".") if s.strip()]
        if not sentences:
            return prev_answer + " Let me also add that we should consider the broader context."
        # Each refinement reveals more of the reference answer
        reveal_ratio = min(0.35 + self.attempt_count * 0.2, 0.95)
        n_keep = max(1, int(len(sentences) * reveal_ratio))
        kept = sentences[:n_keep]
        prefix = random.choice([
            "After considering the feedback, ", "Let me revise my answer: ",
            "Taking the suggestions into account, ", "Here's my improved response: ",
            "I've rethought my answer: "
        ])
        return prefix + ". ".join(kept) + "."


class SimulatedReviewer:
    """Template-based reviewer agent."""

    def review_answer(self, item: Dict, student_answer: str, evaluation) -> str:
        score = evaluation.get("score", 0) if isinstance(evaluation, dict) else getattr(evaluation, "score", 0)
        feedback = evaluation.get("feedback", "") if isinstance(evaluation, dict) else getattr(evaluation, "feedback", "")
        
        if score >= 7:
            return (
                f"Good work! Your answer scores {score}/10. {feedback} "
                f"The response demonstrates solid understanding of the key concepts."
            )
        elif score >= 4:
            return (
                f"Your answer scores {score}/10 — partially correct but needs improvement. "
                f"{feedback} Please address the gaps and provide more specific details."
            )
        else:
            return (
                f"Your answer scores {score}/10 and needs substantial revision. "
                f"{feedback} Consider re-reading the question and restructuring your approach."
            )


@dataclass
class Evaluation:
    score: float
    feedback: str
    correct: bool = False


class SimulatedAnswerChecker:
    """
    Heuristic answer checker that estimates quality by comparing
    student answer to reference answer via simple overlap metrics.
    """

    def check_answer(
        self,
        model_answer: str,
        expected_answer: str,
        question_type: str = "",
        question: str = "",
        scenario: str = ""
    ) -> Evaluation:
        if not expected_answer or not model_answer:
            return Evaluation(score=1.0, feedback="No answer provided.", correct=False)

        # Tokenize simply
        ref_tokens = set(expected_answer.lower().split())
        ans_tokens = set(model_answer.lower().split())

        if not ref_tokens:
            return Evaluation(score=5.0, feedback="Could not evaluate.", correct=False)

        # Overlap ratio
        overlap = len(ref_tokens & ans_tokens) / len(ref_tokens)

        # Length ratio penalty
        len_ratio = min(len(model_answer) / max(len(expected_answer), 1), 1.0)

        # Combined score 1-10
        raw_score = (overlap * 7 + len_ratio * 3)
        score = round(max(1.0, min(10.0, raw_score)), 1)

        if score >= 7:
            fb = "Strong overlap with expected answer."
        elif score >= 4:
            fb = "Partial overlap — some key concepts are missing."
        else:
            fb = "Low overlap — the answer diverges significantly from expectations."

        return Evaluation(score=score, feedback=fb, correct=score >= 7.0)


# =============================================================================
# T-GMA Graph Extraction
# =============================================================================

def extract_tgma_graph(messages: List[Dict], score_history: List[float]) -> Dict:
    """
    Extract the T-GMA temporal graph structure from a dialogue.
    
    Returns a dict with:
      - nodes: list of agent activations with timestamps
      - edges: list of directed (sender→receiver) interactions  
      - motif_matches: which known motifs the dialogue matched
      - metrics: graph-level statistics
    """
    # Build nodes
    nodes = []
    for i, msg in enumerate(messages):
        nodes.append({
            "id": i,
            "agent": msg["sender"],
            "timestep": msg.get("timestep", i),
            "type": msg.get("metadata", {}).get("type", "unknown"),
        })

    # Build edges
    edges = []
    for i, msg in enumerate(messages):
        edges.append({
            "source_node": i,
            "sender": msg["sender"],
            "receiver": msg.get("receiver", "?"),
            "timestep": msg.get("timestep", i),
            "type": msg.get("metadata", {}).get("type", "unknown"),
        })

    # Extract the agent sequence
    agent_sequence = [m["sender"] for m in messages]

    # Match against known motifs
    library = MotifLibrary()
    motif_matches = []
    for motif in library.motifs:
        pattern_str = [r.value for r in motif.pattern]
        plen = len(pattern_str)
        for start in range(len(agent_sequence) - plen + 1):
            window = agent_sequence[start:start + plen]
            if window == pattern_str:
                motif_matches.append({
                    "motif_name": motif.name,
                    "pattern": " → ".join(pattern_str),
                    "start_index": start,
                    "end_index": start + plen - 1,
                    "z_score": motif.z_score,
                    "success_rate": motif.success_rate,
                })

    # Compute graph metrics
    agent_counts = defaultdict(int)
    for a in agent_sequence:
        agent_counts[a] += 1

    transition_counts = defaultdict(int)
    for i in range(len(agent_sequence) - 1):
        transition_counts[f"{agent_sequence[i]}→{agent_sequence[i+1]}"] += 1

    metrics = {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_turns": len(messages),
        "agent_distribution": dict(agent_counts),
        "transition_counts": dict(transition_counts),
        "num_motif_matches": len(motif_matches),
        "unique_motifs_matched": len(set(m["motif_name"] for m in motif_matches)),
        "score_trajectory": score_history,
        "final_score": score_history[-1] if score_history else None,
        "score_improvement": (score_history[-1] - score_history[0]) if len(score_history) >= 2 else 0,
    }

    return {
        "agent_sequence": " → ".join(agent_sequence),
        "nodes": nodes,
        "edges": edges,
        "motif_matches": motif_matches,
        "metrics": metrics,
    }


# =============================================================================
# CLI Entry Point
# =============================================================================

def run_cli():
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        prog="openlearnlm_dialogues_FIXED",
        description="T-GMA Dialogue Generation with Motif-Based Routing"
    )
    parser.add_argument(
        "--input", required=True,
        help="Path to input JSONL file with questions"
    )
    parser.add_argument(
        "--output", required=True,
        help="Path to output JSONL file for generated dialogues"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Maximum number of items to process"
    )
    parser.add_argument(
        "--max-iterations", type=int, default=6,
        help="Maximum dialogue iterations per item (default: 6)"
    )
    parser.add_argument(
        "--extract-tgma", action="store_true",
        help="Extract T-GMA graph structure and include in output"
    )
    parser.add_argument(
        "--gamma", type=float, default=1.0,
        help="Motif similarity scaling factor (default: 1.0)"
    )
    parser.add_argument(
        "--exploration-rate", type=float, default=0.15,
        help="Random exploration rate for router (default: 0.15)"
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Random seed for reproducibility"
    )

    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    # Load input
    items = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    if args.limit:
        items = items[:args.limit]

    print(f"[T-GMA] Loaded {len(items)} items from {args.input}")
    print(f"[T-GMA] Config: gamma={args.gamma}, exploration_rate={args.exploration_rate}, "
          f"max_iterations={args.max_iterations}, extract_tgma={args.extract_tgma}")

    # Initialize agents
    tutor = SimulatedTutor()
    reviewer = SimulatedReviewer()
    answer_checker = SimulatedAnswerChecker()

    results = []
    pattern_counter = defaultdict(int)

    for idx, item in enumerate(items):
        difficulty = item.get("metadata", {}).get("difficulty", "Medium")
        student = SimulatedStudent(difficulty=difficulty.lower())

        # Generate dialogue
        messages, score_history, pattern = generate_motif_guided_dialogue(
            item=item,
            student_difficulty=difficulty.lower(),
            tutor=tutor,
            student=student,
            reviewer=reviewer,
            answer_checker=answer_checker,
            config={
                "gamma": args.gamma,
                "exploration_rate": args.exploration_rate,
            },
            max_iterations=args.max_iterations,
        )

        pattern_counter[pattern] += 1

        result = {
            "item_id": item.get("item_id", idx),
            "question": item.get("question", ""),
            "reference_answer": item.get("answer", ""),
            "metadata": item.get("metadata", {}),
            "dialogue": messages,
            "score_history": score_history,
            "pattern": pattern,
            "num_turns": len(messages),
            "final_score": score_history[-1] if score_history else None,
        }

        if args.extract_tgma:
            result["tgma_graph"] = extract_tgma_graph(messages, score_history)

        results.append(result)

        if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
            print(f"[T-GMA] Processed {idx + 1}/{len(items)} items")

    # Write output
    with open(args.output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n[T-GMA] Done! Wrote {len(results)} dialogues to {args.output}")

    # Summary statistics
    scores = [r["final_score"] for r in results if r["final_score"] is not None]
    turns = [r["num_turns"] for r in results]
    print(f"[T-GMA] Avg final score: {np.mean(scores):.2f} (std={np.std(scores):.2f})")
    print(f"[T-GMA] Avg turns: {np.mean(turns):.1f} (range {min(turns)}-{max(turns)})")
    print(f"[T-GMA] Unique patterns: {len(pattern_counter)}")
    print("[T-GMA] Top 5 patterns:")
    for pat, cnt in sorted(pattern_counter.items(), key=lambda x: -x[1])[:5]:
        print(f"  {cnt:3d}x  {pat}")

    if args.extract_tgma:
        motif_hits = sum(
            len(r["tgma_graph"]["motif_matches"]) for r in results
        )
        unique_motifs = set()
        for r in results:
            for m in r["tgma_graph"]["motif_matches"]:
                unique_motifs.add(m["motif_name"])
        print(f"[T-GMA] Total motif matches: {motif_hits}")
        print(f"[T-GMA] Unique motifs found: {unique_motifs if unique_motifs else 'none'}")


if __name__ == "__main__":
    run_cli()
