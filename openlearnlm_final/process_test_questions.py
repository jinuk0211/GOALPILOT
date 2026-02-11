"""
Process OpenLearnLM Benchmark Items with T-GMA Motif-Based Routing

This script:
1. Loads items from questions_test.jsonl
2. Processes each with motif-based routing
3. Generates diverse interaction patterns
4. Saves results with evaluation

Usage:
    export OPENAI_API_KEY='your-key-here'
    export OPENROUTER_API_KEY='your-key-here'  # For evaluation
    python process_test_questions.py
"""

import os
import json
import sys
import time
import random
import requests
import numpy as np
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

# =============================================================================
# Configuration
# =============================================================================

@dataclass
class TGMAEvalConfig:
    """Configuration for T-GMA dialogue generation."""
    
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
    GAMMA: float = 1.0
    ROUTER_TEMPERATURE: float = 1.0
    EXPLORATION_RATE: float = 0.15
    
    # Paths
    OUTPUT_DIR: str = "./tgma_outputs"
    INPUT_FILE: str = "questions_test.jsonl"
    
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
    is_correct: bool
    score: float
    band: str
    reasoning: str
    check_type: str


# =============================================================================
# Motif Library
# =============================================================================

@dataclass
class MotifPattern:
    pattern: List[AgentRole]
    z_score: float
    mutual_information: float
    frequency: int
    success_rate: float
    name: str = ""


class MotifLibrary:
    """Pedagogical success motifs from T-GMA paper (Table 4)."""
    
    def __init__(self):
        self.motifs: List[MotifPattern] = []
        self._initialize_motifs()
    
    def _initialize_motifs(self):
        self.motifs = [
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=3.47, mutual_information=0.412, frequency=187,
                success_rate=0.882, name="Triadic Feedback Loop"
            ),
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER,
                        AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.89, mutual_information=0.384, frequency=143,
                success_rate=0.857, name="Scaffolded Refinement"
            ),
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.34, mutual_information=0.327, frequency=98,
                success_rate=0.821, name="Knowledge Injection Chain"
            ),
            MotifPattern(
                pattern=[AgentRole.REVIEWER, AgentRole.COORDINATOR, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.71, mutual_information=0.358, frequency=76,
                success_rate=0.868, name="Reviewer Escalation"
            ),
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.TUTOR,
                        AgentRole.REVIEWER, AgentRole.COORDINATOR],
                z_score=2.56, mutual_information=0.341, frequency=64,
                success_rate=0.844, name="Dual Review Cycle"
            ),
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.1, mutual_information=0.285, frequency=124,
                success_rate=0.789, name="Direct Review"
            ),
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=1.9, mutual_information=0.251, frequency=156,
                success_rate=0.756, name="Tutor Guidance"
            ),
        ]


# =============================================================================
# Motif-Based Router
# =============================================================================

class MotifBasedRouter:
    """Implements P(e_{t+1}) ∝ exp(γ · Sim(G_t ∪ {e}, K))"""
    
    def __init__(self, library: MotifLibrary, gamma: float = 1.0,
                 temperature: float = 1.0, exploration_rate: float = 0.15):
        self.library = library
        self.gamma = gamma
        self.temperature = temperature
        self.exploration_rate = exploration_rate
    
    def compute_similarity(self, current_sequence: List[AgentRole],
                          candidate_next: AgentRole, motif: MotifPattern) -> float:
        """Compute partial match similarity."""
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
        """Probabilistic selection using motif similarity."""
        if not valid_candidates:
            return AgentRole.COORDINATOR
        
        if random.random() < self.exploration_rate:
            return random.choice(valid_candidates)
        
        candidate_scores = []
        for candidate in valid_candidates:
            total_score = 0.0
            for motif in self.library.motifs:
                similarity = self.compute_similarity(current_sequence, candidate, motif)
                quality_weight = (motif.z_score / 4.0 + motif.mutual_information + motif.success_rate) / 3.0
                total_score += similarity * quality_weight
            candidate_scores.append(total_score)
        
        scaled_scores = [self.gamma * s for s in candidate_scores]
        exp_scores = np.exp(np.array(scaled_scores) / self.temperature)
        probabilities = exp_scores / exp_scores.sum()
        
        selected_idx = np.random.choice(len(valid_candidates), p=probabilities)
        return valid_candidates[selected_idx]
    
    def get_valid_transitions(self, current_agent: AgentRole, score: float,
                             iteration: int, max_iterations: int) -> List[AgentRole]:
        """Get valid next agents."""
        if score >= 7.0 or iteration >= max_iterations:
            return [AgentRole.COORDINATOR]
        
        transitions = {
            AgentRole.TUTOR: [AgentRole.STUDENT],
            AgentRole.STUDENT: [AgentRole.REVIEWER, AgentRole.TUTOR],
            AgentRole.REVIEWER: [AgentRole.STUDENT, AgentRole.COORDINATOR, AgentRole.TUTOR],
            AgentRole.COORDINATOR: [AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER]
        }
        
        valid = transitions.get(current_agent, [])
        
        if score < 3.0 and iteration > 2 and AgentRole.TUTOR in valid:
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
        """Call OpenAI API."""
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
                print(f"  ⚠ API error: {response.status_code}")
                return None
        except Exception as e:
            if retries < self.config.MAX_RETRIES:
                time.sleep(self.config.RETRY_DELAY)
                return self._call_llm(prompt, retries + 1)
            print(f"  ⚠ LLM error: {e}")
            return None
    
    def generate(self, prompt: str) -> Optional[str]:
        return self._call_llm(prompt)


# =============================================================================
# Specialized Agents
# =============================================================================

class TutorAgent(LLMAgent):
    def __init__(self, config: TGMAEvalConfig):
        super().__init__(AgentRole.TUTOR, config)
        self.system_prompt = """You are an expert educational tutor.
Present problems clearly, provide hints when students struggle, and guide toward understanding.
Keep responses concise (2-3 sentences)."""
    
    def introduce_item(self, item: Dict) -> Optional[str]:
        question = item.get("question", "")[:300]
        prompt = f"Present this question to a student:\n\n{question}\n\nGuide them on approach."
        return self.generate(prompt)
    
    def provide_hint(self, item: Dict, student_answer: str, evaluation: EvaluationResult) -> Optional[str]:
        question = item.get("question", "")[:200]
        prompt = f"Student working on: {question}\n\nTheir answer: {student_answer[:200]}\n\nScore: {evaluation.score}/10\n\nProvide a brief helpful hint (2 sentences)."
        return self.generate(prompt)


class StudentAgent(LLMAgent):
    def __init__(self, config: TGMAEvalConfig, difficulty: str = "medium"):
        super().__init__(AgentRole.STUDENT, config)
        difficulty_prompts = {
            "easy": "You are a strong student who usually gets things right.",
            "medium": "You are an average student who may miss nuances.",
            "hard": "You are a struggling student who often misunderstands concepts."
        }
        self.system_prompt = f"{difficulty_prompts.get(difficulty, difficulty_prompts['medium'])}\nShow reasoning. Keep answers focused."
    
    def attempt_answer(self, item: Dict, context: Optional[str]) -> Optional[str]:
        question = item.get("question", "")[:300]
        prompt = f"Question: {question}\n\nProvide your answer with reasoning."
        if context:
            prompt = f"{context[:200]}\n\n{prompt}"
        return self.generate(prompt)
    
    def refine_answer(self, item: Dict, previous_answer: str, feedback: str, hint: Optional[str] = None) -> Optional[str]:
        question = item.get("question", "")[:200]
        prompt = f"Question: {question}\n\nPrevious: {previous_answer[:200]}\n\nFeedback: {feedback[:200]}"
        if hint:
            prompt += f"\nHint: {hint[:200]}"
        prompt += "\n\nProvide revised answer."
        return self.generate(prompt)


class ReviewerAgent(LLMAgent):
    def __init__(self, config: TGMAEvalConfig):
        super().__init__(AgentRole.REVIEWER, config)
        self.system_prompt = "You are an educational reviewer. Provide constructive feedback. Be specific but encouraging (2-3 sentences)."
    
    def review_answer(self, item: Dict, student_answer: str, evaluation: EvaluationResult) -> str:
        question = item.get("question", "")[:200]
        prompt = f"Question: {question}\n\nStudent: {student_answer[:200]}\n\nScore: {evaluation.score}/10\n\nProvide feedback."
        response = self.generate(prompt)
        return response or f"Score: {evaluation.score}/10. {evaluation.reasoning}"


# =============================================================================
# Simple Answer Checker (Placeholder - replace with your actual checker)
# =============================================================================

class SimpleAnswerChecker:
    """Placeholder - replace with OpenLearnLM AnswerChecker."""
    
    def __init__(self, config: TGMAEvalConfig):
        self.config = config
    
    def check_answer(self, model_answer: str, expected_answer: str,
                    question_type: str, question: str = "") -> EvaluationResult:
        # Simulate evaluation with realistic score distribution
        score = np.random.beta(3, 2) * 10  # Skewed toward higher scores
        is_correct = score >= 7.0
        
        bands = ["1-2", "3-4", "5-6", "7-8", "9-10"]
        band = bands[min(int(score // 2), 4)]
        
        return EvaluationResult(
            is_correct=is_correct,
            score=round(score, 1),
            band=band,
            reasoning=f"Simulated evaluation (replace with actual OpenLearnLM checker)",
            check_type="simulated"
        )


# =============================================================================
# Motif-Guided Coordinator
# =============================================================================

class MotifGuidedCoordinator:
    def __init__(self, router: MotifBasedRouter, config: TGMAEvalConfig):
        self.router = router
        self.config = config
        self.current_sequence: List[AgentRole] = []
    
    def update_sequence(self, agent: AgentRole):
        self.current_sequence.append(agent)
    
    def decide_next_transition(self, current_agent: AgentRole, iteration: int,
                              score: float, max_iterations: int):
        if score >= 7.0:
            return AgentRole.COORDINATOR, "APPROVE"
        if iteration >= max_iterations:
            return AgentRole.COORDINATOR, "TERMINATE"
        
        valid_agents = self.router.get_valid_transitions(current_agent, score, iteration, max_iterations)
        next_agent = self.router.select_next_agent(self.current_sequence, valid_agents, iteration, score)
        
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
        self.current_sequence = []


# =============================================================================
# Main T-GMA Dialogue Generator
# =============================================================================

class TGMADialogueGenerator:
    """Complete T-GMA generator with motif-based routing."""
    
    def __init__(self, config: TGMAEvalConfig = None):
        self.config = config or TGMAEvalConfig()
        
        self.motif_library = MotifLibrary()
        self.router = MotifBasedRouter(
            self.motif_library,
            gamma=self.config.GAMMA,
            temperature=self.config.ROUTER_TEMPERATURE,
            exploration_rate=self.config.EXPLORATION_RATE
        )
        self.coordinator = MotifGuidedCoordinator(self.router, self.config)
        self.answer_checker = SimpleAnswerChecker(self.config)
    
    def generate_session(self, item: Dict, student_difficulty: str = "medium") -> Dict:
        """Generate complete dialogue session with motif-based routing."""
        self.coordinator.reset()
        
        tutor = TutorAgent(self.config)
        student = StudentAgent(self.config, student_difficulty)
        reviewer = ReviewerAgent(self.config)
        
        messages = []
        score_history = []
        timestep = 0
        
        question = item.get("question", "")
        expected_answer = item.get("answer", "")
        question_type = item.get("metadata", {}).get("question_type", "long answer")
        
        # Random start for diversity
        start_decision = random.choice(["student_leads", "tutor_leads"])
        
        if start_decision == "student_leads":
            student_answer = student.attempt_answer(item, None)
            if not student_answer:
                student_answer = "I will try to answer this question..."
            messages.append(DialogueMessage("S", "R", student_answer, timestep, {"type": "attempt"}))
            self.coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1
        else:
            tutor_intro = tutor.introduce_item(item)
            if not tutor_intro:
                tutor_intro = "Let's work on this problem together."
            messages.append(DialogueMessage("T", "S", tutor_intro, timestep, {"type": "intro"}))
            self.coordinator.update_sequence(AgentRole.TUTOR)
            timestep += 1
            
            student_answer = student.attempt_answer(item, tutor_intro)
            if not student_answer:
                student_answer = "Based on the tutor's introduction, here's my answer..."
            messages.append(DialogueMessage("S", "R", student_answer, timestep, {"type": "attempt"}))
            self.coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1
        
        # Main iteration loop with motif-based routing
        iteration = 0
        final_evaluation = None
        
        while iteration < self.config.MAX_ITERATIONS:
            evaluation = self.answer_checker.check_answer(
                model_answer=student_answer,
                expected_answer=expected_answer,
                question_type=question_type,
                question=question
            )
            score_history.append(evaluation.score)
            final_evaluation = evaluation
            
            # MOTIF-BASED ROUTING
            next_agent, action = self.coordinator.decide_next_transition(
                current_agent, iteration, evaluation.score, self.config.MAX_ITERATIONS
            )
            
            if action == "APPROVE":
                messages.append(DialogueMessage("C", "T", f"APPROVED: Score {evaluation.score:.1f}/10",
                                              timestep, {"type": "approve"}))
                self.coordinator.update_sequence(AgentRole.COORDINATOR)
                break
            
            elif action == "TERMINATE":
                messages.append(DialogueMessage("C", "T", f"TERMINATED: Final {evaluation.score:.1f}/10",
                                              timestep, {"type": "terminate"}))
                self.coordinator.update_sequence(AgentRole.COORDINATOR)
                break
            
            elif next_agent == AgentRole.REVIEWER:
                review = reviewer.review_answer(item, student_answer, evaluation)
                if not review:
                    review = f"Your answer scored {evaluation.score}/10. Please improve."
                messages.append(DialogueMessage("R", "S", review, timestep, {"type": "review", "score": evaluation.score}))
                self.coordinator.update_sequence(AgentRole.REVIEWER)
                current_agent = AgentRole.REVIEWER
                timestep += 1
            
            elif next_agent == AgentRole.TUTOR:
                hint = tutor.provide_hint(item, student_answer, evaluation)
                if not hint:
                    hint = "Consider reviewing the key concepts."
                messages.append(DialogueMessage("T", "S", hint, timestep, {"type": "hint"}))
                self.coordinator.update_sequence(AgentRole.TUTOR)
                current_agent = AgentRole.TUTOR
                timestep += 1
            
            elif next_agent == AgentRole.STUDENT:
                prev_feedback = messages[-1].content if messages else ""
                student_answer = student.refine_answer(item, student_answer, prev_feedback)
                if not student_answer:
                    student_answer = "Let me revise my answer based on the feedback..."
                messages.append(DialogueMessage("S", "R", student_answer, timestep,
                                              {"type": "attempt", "attempt": iteration + 2}))
                self.coordinator.update_sequence(AgentRole.STUDENT)
                current_agent = AgentRole.STUDENT
                timestep += 1
            
            iteration += 1
            time.sleep(self.config.REQUEST_DELAY)
        
        if final_evaluation is None:
            final_evaluation = EvaluationResult(False, 0.0, "1-2", "No eval", "none")
        
        pattern = " → ".join([m.sender for m in messages])
        
        return {
            "session_id": f"session_{item['item_id']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "item_id": item.get("item_id"),
            "question": question[:200],
            "messages": [m.to_dict() for m in messages],
            "final_evaluation": {
                "score": final_evaluation.score,
                "band": final_evaluation.band,
                "is_correct": final_evaluation.is_correct
            },
            "iteration_scores": score_history,
            "success": final_evaluation.is_correct,
            "pattern": pattern,
            "metadata": {
                "start_decision": start_decision,
                "student_difficulty": student_difficulty,
                "total_iterations": iteration + 1,
                "question_type": question_type,
                "subject": item.get("metadata", {}).get("subject", "unknown"),
                "motif_sequence": " → ".join([r.value for r in self.coordinator.current_sequence])
            }
        }


# =============================================================================
# Main Processing Function
# =============================================================================

def process_test_questions(config: TGMAEvalConfig):
    """Process all items from questions_test.jsonl."""
    
    print("=" * 70)
    print("T-GMA DIALOGUE GENERATOR - Processing Test Questions")
    print("=" * 70)
    print()
    
    # Load test items
    print(f"📂 Loading items from: {config.INPUT_FILE}")
    items = []
    with open(config.INPUT_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            items.append(json.loads(line))
    print(f"✓ Loaded {len(items)} test items\n")
    
    # Initialize generator
    print("🔧 Initializing T-GMA generator...")
    generator = TGMADialogueGenerator(config)
    print(f"✓ Motif library: {len(generator.motif_library.motifs)} success patterns")
    print(f"✓ Router config: γ={config.GAMMA}, temp={config.ROUTER_TEMPERATURE}, explore={config.EXPLORATION_RATE}")
    print()
    
    # Create output directory
    Path(config.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    output_file = Path(config.OUTPUT_DIR) / "tgma_sessions.jsonl"
    
    # Process each item
    print("=" * 70)
    print("PROCESSING ITEMS")
    print("=" * 70)
    print()
    
    results = []
    patterns_seen = []
    difficulties = ["easy", "medium", "hard"]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, item in enumerate(items):
            difficulty = difficulties[idx % 3]
            
            print(f"[{idx+1}/{len(items)}] Processing item {item['item_id']}")
            print(f"  Question type: {item.get('metadata', {}).get('question_type', 'unknown')}")
            print(f"  Subject: {item.get('metadata', {}).get('subject', 'unknown')}")
            print(f"  Student difficulty: {difficulty}")
            
            session = generator.generate_session(item, difficulty)
            
            # Save session
            f.write(json.dumps(session, ensure_ascii=False) + '\n')
            f.flush()
            
            results.append(session)
            patterns_seen.append(session['pattern'])
            
            print(f"  ✓ Score: {session['final_evaluation']['score']:.1f}/10 ({session['final_evaluation']['band']})")
            print(f"  ✓ Pattern: {session['pattern'][:70]}...")
            print()
    
    # Summary statistics
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print()
    
    successful = sum(1 for r in results if r['success'])
    avg_score = sum(r['final_evaluation']['score'] for r in results) / len(results)
    avg_iterations = sum(r['metadata']['total_iterations'] for r in results) / len(results)
    unique_patterns = len(set(patterns_seen))
    
    print(f"Total items processed: {len(results)}")
    print(f"Successful (≥7/10): {successful}/{len(results)} ({successful/len(results)*100:.1f}%)")
    print(f"Average score: {avg_score:.2f}/10")
    print(f"Average iterations: {avg_iterations:.1f}")
    print(f"Pattern diversity: {unique_patterns}/{len(results)} unique ({unique_patterns/len(results)*100:.1f}%)")
    print()
    
    print("Patterns generated:")
    for i, pattern in enumerate(set(patterns_seen), 1):
        count = patterns_seen.count(pattern)
        print(f"  {i}. {pattern} (×{count})")
    print()
    
    print(f"✓ Results saved to: {output_file}")
    print()
    
    return results


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    config = TGMAEvalConfig()
    
    # Check API keys
    if not config.OPENAI_API_KEY:
        print("⚠ WARNING: OPENAI_API_KEY not set!")
        print("Set it with: export OPENAI_API_KEY='your-key'")
        print()
        print("Continuing with simulated responses (for demonstration)...")
        print("Set the API key to use actual LLM agents.")
        print()
    
    # Process test questions
    results = process_test_questions(config)
    
    print("=" * 70)
    print("✓ Processing complete!")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
