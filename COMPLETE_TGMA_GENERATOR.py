"""
COMPLETE T-GMA DIALOGUE GENERATOR WITH MOTIF-BASED ROUTING
Integrates:
- LLM-powered agents (Tutor, Student, Reviewer, Coordinator)
- Motif library with discovered success patterns
- Probabilistic routing based on motif similarity
- OpenLearnLM benchmark evaluation
"""

import os
import json
import time
import random
import requests
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TGMAEvalConfig:
    """Configuration for T-GMA dialogue generation and evaluation."""
    
    # API Configuration
    OPENAI_API_KEY: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENROUTER_API_KEY: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    
    # Model Configuration
    AGENT_MODEL: str = "gpt-4o"
    JUDGE_MODEL: str = "openai/gpt-4o-mini"
    TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 1024
    
    # Dialogue Configuration
    MAX_ITERATIONS: int = 6
    PASS_THRESHOLD: float = 5.0
    
    # Motif-Based Routing
    GAMMA: float = 1.0           # Motif guidance strength
    ROUTER_TEMPERATURE: float = 1.0
    EXPLORATION_RATE: float = 0.15
    
    # Paths
    OUTPUT_DIR: str = "./data/tgma_dialogues"
    RUBRICS_PATH: str = "./rubrics_translated.json"
    
    # Rate Limiting
    REQUEST_DELAY: float = 0.5
    MAX_RETRIES: int = 3
    RETRY_DELAY: float = 2.0


# =============================================================================
# Agent Roles and Data Structures
# =============================================================================

class AgentRole(Enum):
    TUTOR = "T"
    STUDENT = "S"
    REVIEWER = "R"
    COORDINATOR = "C"


@dataclass
class DialogueMessage:
    """A single message in the dialogue."""
    sender: str
    receiver: str
    content: str
    timestep: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "timestep": self.timestep,
            "metadata": self.metadata
        }


@dataclass
class EvaluationResult:
    """Result from OpenLearnLM evaluation."""
    is_correct: bool
    score: float
    band: str
    reasoning: str
    check_type: str
    rubric_source: str = "generic"


# =============================================================================
# Motif Library (Success Patterns)
# =============================================================================

@dataclass
class MotifPattern:
    """A discovered pedagogical success motif."""
    pattern: List[AgentRole]
    z_score: float
    mutual_information: float
    frequency: int
    success_rate: float
    name: str = ""
    
    def __repr__(self):
        seq = " → ".join([r.value for r in self.pattern])
        return f"{self.name}: {seq} (Z={self.z_score:.2f}, MI={self.mutual_information:.3f})"


class MotifLibrary:
    """Library of pedagogical success motifs from T-GMA mining."""
    
    def __init__(self):
        self.motifs: List[MotifPattern] = []
        self._initialize_default_motifs()
    
    def _initialize_default_motifs(self):
        """Initialize with discovered success motifs from Table 4."""
        self.motifs = [
            # Triadic Feedback Loop - Most successful
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=3.47, mutual_information=0.412, frequency=187,
                success_rate=0.882, name="Triadic Feedback Loop"
            ),
            
            # Scaffolded Refinement
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER,
                        AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.89, mutual_information=0.384, frequency=143,
                success_rate=0.857, name="Scaffolded Refinement"
            ),
            
            # Knowledge Injection Chain
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.34, mutual_information=0.327, frequency=98,
                success_rate=0.821, name="Knowledge Injection Chain"
            ),
            
            # Reviewer Escalation
            MotifPattern(
                pattern=[AgentRole.REVIEWER, AgentRole.COORDINATOR, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.71, mutual_information=0.358, frequency=76,
                success_rate=0.868, name="Reviewer Escalation"
            ),
            
            # Dual Review Cycle
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.TUTOR,
                        AgentRole.REVIEWER, AgentRole.COORDINATOR],
                z_score=2.56, mutual_information=0.341, frequency=64,
                success_rate=0.844, name="Dual Review Cycle"
            ),
            
            # Direct Review (simple but effective)
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.1, mutual_information=0.285, frequency=124,
                success_rate=0.789, name="Direct Review"
            ),
            
            # Tutor Guidance
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=1.9, mutual_information=0.251, frequency=156,
                success_rate=0.756, name="Tutor Guidance"
            ),
        ]
    
    def get_top_motifs(self, n: int = 5, by: str = "combined") -> List[MotifPattern]:
        """Get top N motifs by quality metric."""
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
    Implements T-GMA routing: P(e_{t+1}) ∝ exp(γ · Sim(G_t ∪ {e}, K))
    """
    
    def __init__(self, library: MotifLibrary, gamma: float = 1.0,
                 temperature: float = 1.0, exploration_rate: float = 0.15):
        self.library = library
        self.gamma = gamma
        self.temperature = temperature
        self.exploration_rate = exploration_rate
    
    def compute_similarity(self, current_sequence: List[AgentRole],
                          candidate_next: AgentRole, motif: MotifPattern) -> float:
        """Compute partial match similarity with motif."""
        extended = current_sequence + [candidate_next]
        motif_pattern = motif.pattern
        
        max_match_ratio = 0.0
        
        for window_size in range(1, min(len(extended), len(motif_pattern)) + 1):
            sequence_window = extended[-window_size:]
            
            for start_pos in range(len(motif_pattern) - window_size + 1):
                motif_window = motif_pattern[start_pos:start_pos + window_size]
                matches = sum(1 for a, b in zip(sequence_window, motif_window) if a == b)
                match_ratio = matches / window_size
                max_match_ratio = max(max_match_ratio, match_ratio)
        
        return max_match_ratio
    
    def select_next_agent(self, current_sequence: List[AgentRole],
                         valid_candidates: List[AgentRole],
                         iteration: int, score: float) -> AgentRole:
        """Select next agent using motif-guided probabilistic routing."""
        if not valid_candidates:
            return AgentRole.COORDINATOR
        
        # Exploration
        if random.random() < self.exploration_rate:
            return random.choice(valid_candidates)
        
        # Compute scores for each candidate
        candidate_scores = []
        
        for candidate in valid_candidates:
            total_score = 0.0
            
            for motif in self.library.motifs:
                similarity = self.compute_similarity(current_sequence, candidate, motif)
                
                # Weight by motif quality
                quality_weight = (
                    motif.z_score / 4.0 +
                    motif.mutual_information +
                    motif.success_rate
                ) / 3.0
                
                total_score += similarity * quality_weight
            
            candidate_scores.append(total_score)
        
        # Softmax with temperature
        scaled_scores = [self.gamma * s for s in candidate_scores]
        exp_scores = np.exp(np.array(scaled_scores) / self.temperature)
        probabilities = exp_scores / exp_scores.sum()
        
        selected_idx = np.random.choice(len(valid_candidates), p=probabilities)
        return valid_candidates[selected_idx]
    
    def get_valid_transitions(self, current_agent: AgentRole, score: float,
                             iteration: int, max_iterations: int) -> List[AgentRole]:
        """Get valid next agents based on state and constraints."""
        # Terminal conditions
        if score >= 7.0 or iteration >= max_iterations:
            return [AgentRole.COORDINATOR]
        
        # Valid transitions
        transitions = {
            AgentRole.TUTOR: [AgentRole.STUDENT],
            AgentRole.STUDENT: [AgentRole.REVIEWER, AgentRole.TUTOR],
            AgentRole.REVIEWER: [AgentRole.STUDENT, AgentRole.COORDINATOR, AgentRole.TUTOR],
            AgentRole.COORDINATOR: [AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER]
        }
        
        valid = transitions.get(current_agent, [])
        
        # Context-aware filtering
        if score < 3.0 and iteration > 2:
            if AgentRole.TUTOR in valid:
                return [AgentRole.TUTOR, AgentRole.COORDINATOR]
        
        if score >= 5.0 and AgentRole.COORDINATOR not in valid:
            valid = valid + [AgentRole.COORDINATOR]
        
        return valid if valid else [AgentRole.COORDINATOR]


# =============================================================================
# LLM Agent Base Class
# =============================================================================

class LLMAgent:
    """Base class for LLM-powered agents."""
    
    def __init__(self, role: AgentRole, config: TGMAEvalConfig):
        self.role = role
        self.config = config
        self.system_prompt = ""
    
    def _call_llm(self, prompt: str, retries: int = 0) -> Optional[str]:
        """Call the LLM API."""
        try:
            headers = {
                "Authorization": f"Bearer {self.config.OPENAI_API_KEY}",
                "Content-Type": "application/json",
            }
            
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            
            payload = {
                "model": self.config.AGENT_MODEL,
                "messages": messages,
                "temperature": self.config.TEMPERATURE,
                "max_tokens": self.config.MAX_TOKENS,
            }
            
            response = requests.post(
                f"{self.config.OPENAI_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                return data["choices"][0]["message"]["content"].strip()
            elif response.status_code == 429 and retries < self.config.MAX_RETRIES:
                time.sleep(self.config.RETRY_DELAY * (retries + 1))
                return self._call_llm(prompt, retries + 1)
            else:
                print(f"API error: {response.status_code}")
                return None
                
        except Exception as e:
            if retries < self.config.MAX_RETRIES:
                time.sleep(self.config.RETRY_DELAY)
                return self._call_llm(prompt, retries + 1)
            print(f"LLM error: {e}")
            return None
    
    def generate(self, prompt: str) -> Optional[str]:
        """Generate a response."""
        return self._call_llm(prompt)


# =============================================================================
# Specialized Agent Implementations
# =============================================================================

class TutorAgent(LLMAgent):
    """Tutor Agent - Domain expert providing guidance."""
    
    def __init__(self, config: TGMAEvalConfig):
        super().__init__(AgentRole.TUTOR, config)
        self.system_prompt = """You are an expert educational tutor.
Your role is to:
1. Present problems clearly and engagingly
2. Provide hints and scaffolding when students struggle
3. Guide students toward correct understanding
4. Adapt to the question type (multiple choice vs long answer)

Be encouraging but maintain academic rigor. Keep responses concise."""
    
    def introduce_item(self, item: Dict[str, Any]) -> Optional[str]:
        """Introduce a benchmark item to the student."""
        question = item.get("question", "")
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        options = item.get("options", [])
        
        if question_type == "multiple_choice" and options:
            options_text = "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(options))
            prompt = f"""Present this multiple choice question to a student:

Question: {question}

Options:
{options_text}

Guide the student to think through the options carefully."""
        else:
            prompt = f"""Present this question to a student:

Question: {question}

Guide the student on how to approach this problem."""
        
        return self.generate(prompt)
    
    def provide_hint(self, item: Dict[str, Any], student_answer: str,
                    evaluation: EvaluationResult) -> Optional[str]:
        """Provide a hint based on student's attempt."""
        question = item.get("question", "")
        
        prompt = f"""A student is working on this question:
{question}

Their answer: {student_answer}

Evaluation feedback: {evaluation.reasoning} (Score: {evaluation.score}/10)

Provide a helpful hint that:
1. Addresses the specific gaps without giving the answer
2. Guides them toward the correct approach
3. Is encouraging but constructive

Keep the hint brief (2-3 sentences)."""
        
        return self.generate(prompt)


class StudentAgent(LLMAgent):
    """Student Agent - Primary reasoning entity."""
    
    def __init__(self, config: TGMAEvalConfig, difficulty: str = "medium"):
        super().__init__(AgentRole.STUDENT, config)
        
        difficulty_prompts = {
            "easy": "You are a strong student who usually gets things right but sometimes makes small mistakes.",
            "medium": "You are an average student who understands basics but may miss nuances.",
            "hard": "You are a struggling student who often misunderstands key concepts."
        }
        
        self.system_prompt = f"""{difficulty_prompts.get(difficulty, difficulty_prompts['medium'])}

When answering questions:
1. Show your reasoning process
2. For multiple choice, clearly state your answer (A, B, C, or D)
3. For long answers, provide a complete response
4. Be receptive to hints and feedback"""
    
    def attempt_answer(self, item: Dict[str, Any], context: Optional[str]) -> Optional[str]:
        """Make an initial attempt at answering."""
        question = item.get("question", "")
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        options = item.get("options", [])
        
        if question_type == "multiple_choice" and options:
            options_text = "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(options))
            prompt = f"""Question: {question}
{options_text}

Provide your answer. State the letter (A, B, C, or D) with brief reasoning."""
        else:
            prompt = f"""Question: {question}

Provide your complete answer with reasoning."""
        
        if context:
            prompt = f"{context}\n\n{prompt}"
        
        return self.generate(prompt)
    
    def refine_answer(self, item: Dict[str, Any], previous_answer: str,
                     feedback: str, hint: Optional[str] = None) -> Optional[str]:
        """Refine answer based on feedback."""
        question = item.get("question", "")
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        
        prompt = f"""Question: {question}

Your previous answer: {previous_answer}

Feedback: {feedback}
"""
        if hint:
            prompt += f"\nTutor's hint: {hint}"
        
        if question_type == "multiple_choice":
            prompt += "\n\nProvide your revised answer (letter A, B, C, or D) with reasoning."
        else:
            prompt += "\n\nProvide your revised complete answer."
        
        return self.generate(prompt)


class ReviewerAgent(LLMAgent):
    """Reviewer Agent - Quality control."""
    
    def __init__(self, config: TGMAEvalConfig):
        super().__init__(AgentRole.REVIEWER, config)
        self.system_prompt = """You are an educational reviewer providing feedback on student answers.
Your role is to:
1. Identify strengths and weaknesses in the answer
2. Provide constructive feedback
3. Help the student understand what needs improvement

Be specific but encouraging."""
    
    def review_answer(self, item: Dict[str, Any], student_answer: str,
                     evaluation: EvaluationResult) -> str:
        """Generate review feedback."""
        question = item.get("question", "")
        
        prompt = f"""Review this student answer:

Question: {question}

Student's Answer: {student_answer}

Evaluation Score: {evaluation.score}/10 ({evaluation.band})
Evaluation Notes: {evaluation.reasoning}

Provide constructive feedback (2-3 sentences) that:
1. Acknowledges what was done well (if anything)
2. Points out specific areas for improvement
3. Encourages the student to try again if score < 7"""
        
        response = self.generate(prompt)
        return response or f"Score: {evaluation.score}/10. {evaluation.reasoning}"


# =============================================================================
# Motif-Guided Coordinator
# =============================================================================

class MotifGuidedCoordinator:
    """
    Coordinator that uses motif-based routing instead of fixed rules.
    """
    
    def __init__(self, router: MotifBasedRouter, config: TGMAEvalConfig):
        self.router = router
        self.config = config
        self.current_sequence: List[AgentRole] = []
    
    def update_sequence(self, agent: AgentRole):
        """Track the current interaction sequence."""
        self.current_sequence.append(agent)
    
    def decide_next_transition(self, current_agent: AgentRole, iteration: int,
                              score: float, max_iterations: int) -> Tuple[AgentRole, str]:
        """
        Decide next agent using motif-based routing.
        
        Returns: (next_agent, action_type)
        """
        # Terminal conditions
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
            self.current_sequence, valid_agents, iteration, score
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
# Placeholder: Answer Checker (You'll integrate your own)
# =============================================================================

class SimpleAnswerChecker:
    """Simplified answer checker - replace with your OpenLearnLM checker."""
    
    def __init__(self, config: TGMAEvalConfig):
        self.config = config
    
    def check_answer(self, model_answer: str, expected_answer: str,
                    question_type: str, question: str = "", scenario: str = "") -> EvaluationResult:
        """Simple evaluation - replace with actual OpenLearnLM evaluation."""
        # Placeholder: random score for demo
        score = random.uniform(2.0, 9.0)
        is_correct = score >= 7.0
        
        bands = ["1-2", "3-4", "5-6", "7-8", "9-10"]
        band = bands[min(int(score // 2), 4)]
        
        return EvaluationResult(
            is_correct=is_correct,
            score=score,
            band=band,
            reasoning="Placeholder evaluation",
            check_type="simple"
        )


# =============================================================================
# Complete Dialogue Generator with Motif-Based Routing
# =============================================================================

class TGMADialogueGenerator:
    """
    Complete T-GMA dialogue generator with:
    - LLM-powered agents
    - Motif-based adaptive routing
    - OpenLearnLM integration
    """
    
    def __init__(self, config: TGMAEvalConfig = None):
        self.config = config or TGMAEvalConfig()
        
        # Initialize motif-based routing
        self.motif_library = MotifLibrary()
        self.router = MotifBasedRouter(
            self.motif_library,
            gamma=self.config.GAMMA,
            temperature=self.config.ROUTER_TEMPERATURE,
            exploration_rate=self.config.EXPLORATION_RATE
        )
        self.coordinator = MotifGuidedCoordinator(self.router, self.config)
        
        # Initialize answer checker (replace with your own)
        self.answer_checker = SimpleAnswerChecker(self.config)
    
    def generate_session(self, item: Dict[str, Any],
                        student_difficulty: str = "medium") -> Dict:
        """
        Generate a complete dialogue session with motif-based routing.
        
        Args:
            item: Benchmark item with question, answer, metadata
            student_difficulty: "easy", "medium", or "hard"
        
        Returns:
            Complete session dictionary with messages and evaluation
        """
        # Reset coordinator
        self.coordinator.reset()
        
        # Initialize agents
        tutor = TutorAgent(self.config)
        student = StudentAgent(self.config, student_difficulty)
        reviewer = ReviewerAgent(self.config)
        
        messages = []
        score_history = []
        timestep = 0
        
        # Extract item info
        question = item.get("question", "")
        expected_answer = item.get("answer", "")
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        
        # === INITIAL INTERACTION ===
        # Random start for diversity
        start_decision = random.choice(["student_leads", "tutor_leads"])
        
        if start_decision == "student_leads":
            # S → R pattern
            student_answer = student.attempt_answer(item, None)
            messages.append(DialogueMessage(
                sender="S", receiver="R", content=student_answer,
                timestep=timestep, metadata={"type": "solution_attempt"}
            ))
            self.coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1
        else:
            # T → S pattern
            tutor_intro = tutor.introduce_item(item)
            messages.append(DialogueMessage(
                sender="T", receiver="S", content=tutor_intro,
                timestep=timestep, metadata={"type": "introduction"}
            ))
            self.coordinator.update_sequence(AgentRole.TUTOR)
            timestep += 1
            
            student_answer = student.attempt_answer(item, tutor_intro)
            messages.append(DialogueMessage(
                sender="S", receiver="R", content=student_answer,
                timestep=timestep, metadata={"type": "solution_attempt"}
            ))
            self.coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1
        
        # === MAIN ITERATION LOOP WITH MOTIF-BASED ROUTING ===
        iteration = 0
        final_evaluation = None
        
        while iteration < self.config.MAX_ITERATIONS:
            # Evaluate current answer
            evaluation = self.answer_checker.check_answer(
                model_answer=student_answer,
                expected_answer=expected_answer,
                question_type=question_type,
                question=question
            )
            score_history.append(evaluation.score)
            final_evaluation = evaluation
            
            # === MOTIF-BASED ROUTING DECISION ===
            next_agent, action = self.coordinator.decide_next_transition(
                current_agent, iteration, evaluation.score, self.config.MAX_ITERATIONS
            )
            
            # === GENERATE MESSAGE BASED ON NEXT AGENT ===
            if action == "APPROVE":
                messages.append(DialogueMessage(
                    sender="C", receiver="T",
                    content=f"APPROVED: Score {evaluation.score:.1f}/10",
                    timestep=timestep,
                    metadata={"type": "termination", "action": "approve"}
                ))
                self.coordinator.update_sequence(AgentRole.COORDINATOR)
                break
            
            elif action == "TERMINATE":
                messages.append(DialogueMessage(
                    sender="C", receiver="T",
                    content=f"TERMINATED: Final score {evaluation.score:.1f}/10",
                    timestep=timestep,
                    metadata={"type": "termination", "action": "terminate"}
                ))
                self.coordinator.update_sequence(AgentRole.COORDINATOR)
                break
            
            elif next_agent == AgentRole.REVIEWER:
                review = reviewer.review_answer(item, student_answer, evaluation)
                messages.append(DialogueMessage(
                    sender="R", receiver="S", content=review,
                    timestep=timestep,
                    metadata={"type": "review", "score": evaluation.score}
                ))
                self.coordinator.update_sequence(AgentRole.REVIEWER)
                current_agent = AgentRole.REVIEWER
                timestep += 1
            
            elif next_agent == AgentRole.TUTOR:
                hint = tutor.provide_hint(item, student_answer, evaluation)
                messages.append(DialogueMessage(
                    sender="T", receiver="S", content=hint,
                    timestep=timestep, metadata={"type": "hint"}
                ))
                self.coordinator.update_sequence(AgentRole.TUTOR)
                current_agent = AgentRole.TUTOR
                timestep += 1
            
            elif next_agent == AgentRole.STUDENT:
                prev_feedback = messages[-1].content if messages else ""
                student_answer = student.refine_answer(item, student_answer, prev_feedback)
                messages.append(DialogueMessage(
                    sender="S", receiver="R", content=student_answer,
                    timestep=timestep,
                    metadata={"type": "solution_attempt", "attempt": iteration + 2}
                ))
                self.coordinator.update_sequence(AgentRole.STUDENT)
                current_agent = AgentRole.STUDENT
                timestep += 1
            
            iteration += 1
            time.sleep(self.config.REQUEST_DELAY)
        
        # === CREATE SESSION RESULT ===
        if final_evaluation is None:
            final_evaluation = EvaluationResult(
                is_correct=False, score=0.0, band="1-2",
                reasoning="No evaluation", check_type="none"
            )
        
        pattern = " → ".join([m.sender for m in messages])
        
        return {
            "session_id": f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "item_id": item.get("item_id", "unknown"),
            "question": question[:200],
            "messages": [m.to_dict() for m in messages],
            "final_evaluation": {
                "score": final_evaluation.score,
                "band": final_evaluation.band,
                "is_correct": final_evaluation.is_correct,
                "reasoning": final_evaluation.reasoning
            },
            "iteration_scores": score_history,
            "success": final_evaluation.is_correct,
            "pattern": pattern,
            "metadata": {
                "start_decision": start_decision,
                "student_difficulty": student_difficulty,
                "total_iterations": iteration + 1,
                "motif_sequence": " → ".join([r.value for r in self.coordinator.current_sequence])
            }
        }


# =============================================================================
# Testing / Demo
# =============================================================================

if __name__ == "__main__":
    # Test configuration
    config = TGMAEvalConfig()
    config.OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    if not config.OPENAI_API_KEY:
        print("ERROR: OPENAI_API_KEY not set!")
        print("\nTo test, set your API key:")
        print("  export OPENAI_API_KEY='your-key-here'")
    else:
        # Create generator
        generator = TGMADialogueGenerator(config)
        
        # Test item
        test_item = {
            "item_id": "test_001",
            "question": "What is the capital of France?",
            "answer": "Paris",
            "metadata": {"question_type": "long_answer", "difficulty": "easy"}
        }
        
        print("=" * 60)
        print("T-GMA DIALOGUE GENERATOR TEST")
        print("=" * 60)
        print(f"\nMotif Library: {len(generator.motif_library.motifs)} motifs loaded")
        print("\nTop 3 Motifs:")
        for motif in generator.motif_library.get_top_motifs(n=3):
            print(f"  {motif}")
        
        print("\n" + "=" * 60)
        print("GENERATING TEST SESSION...")
        print("=" * 60)
        
        session = generator.generate_session(test_item, "medium")
        
        print(f"\nPattern: {session['pattern']}")
        print(f"Final Score: {session['final_evaluation']['score']:.1f}/10")
        print(f"Iterations: {session['metadata']['total_iterations']}")
        print(f"\nMessages:")
        for msg in session['messages']:
            print(f"  [{msg['sender']}→{msg['receiver']}] {msg['content'][:80]}...")
        
        print("\n✓ Test complete!")
