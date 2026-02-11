"""
T-GMA Dialogue Generation with OpenLearnLM Benchmark Evaluation

Generates multi-agent tutoring dialogue logs and evaluates them using
the OpenLearnLM benchmark evaluation framework.

Integrates:
- Multi-agent dialogue generation (T, S, R, C agents)
- OpenLearnLM evaluation (MCQ, Long Answer, Attitude)
- Scenario-specific rubrics
- 10-point scoring scale
"""

import os
import json
import re
import time
import requests
import threading
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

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
    AGENT_MODEL: str = "gpt-4o"  # Model for agents
    JUDGE_MODEL: str = "openai/gpt-4o-mini"  # Model for evaluation
    TEMPERATURE: float = 0.7
    MAX_TOKENS: int = 1024
    
    # Dialogue Configuration
    MAX_ITERATIONS: int = 6
    PASS_THRESHOLD: float = 5.0  # 5 out of 10 to pass
    
    # Paths
    OUTPUT_DIR: str = "./data/tgma_dialogues"
    RUBRICS_PATH: str = "./rubrics_translated.json"
    
    # Rate Limiting
    REQUEST_DELAY: float = 0.5
    MAX_RETRIES: int = 3
    RETRY_DELAY: float = 2.0


# =============================================================================
# Agent Roles (T-GMA Framework)
# =============================================================================

class AgentRole(Enum):
    TUTOR = "T"       # Domain expert
    STUDENT = "S"     # Reasoning entity  
    REVIEWER = "R"    # Quality control
    COORDINATOR = "C" # Meta-controller


# =============================================================================
# Data Structures
# =============================================================================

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
    score: float  # 1-10 scale
    band: str  # "9-10", "7-8", "5-6", "3-4", "1-2"
    reasoning: str
    check_type: str  # "exact_match", "llm_judge", "attitude_judge"
    rubric_source: str = "generic"


@dataclass
class DialogueSession:
    """A complete dialogue session with evaluation."""
    session_id: str
    benchmark_item: Dict[str, Any]  # Original OpenLearnLM item
    messages: List[DialogueMessage]
    final_evaluation: EvaluationResult
    iteration_scores: List[float]
    success: bool
    generation_time: str
    pattern: str  # e.g., "T → S → R → T → S → R → C"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "item_id": self.benchmark_item.get("item_id"),
            "question": self.benchmark_item.get("question", "")[:200],
            "expected_answer": self.benchmark_item.get("answer", ""),
            "question_type": self.benchmark_item.get("metadata", {}).get("question_type", ""),
            "messages": [m.to_dict() for m in self.messages],
            "final_answer": self._get_final_answer(),
            "final_evaluation": {
                "is_correct": self.final_evaluation.is_correct,
                "score": self.final_evaluation.score,
                "band": self.final_evaluation.band,
                "reasoning": self.final_evaluation.reasoning,
                "check_type": self.final_evaluation.check_type,
            },
            "iteration_scores": self.iteration_scores,
            "success": self.success,
            "pattern": self.pattern,
            "generation_time": self.generation_time,
            "metadata": self.metadata
        }
    
    def _get_final_answer(self) -> str:
        """Extract final student answer from messages."""
        for msg in reversed(self.messages):
            if msg.sender == AgentRole.STUDENT.value and msg.metadata.get("type") == "solution_attempt":
                return msg.content
        return ""
    
    def get_dialogue_log(self) -> List[Dict]:
        """Get dialogue log in T-GMA format."""
        return [m.to_dict() for m in self.messages]
    
    @property
    def benchmark_score(self) -> float:
        """Return score normalized to 0-1 for T-GMA compatibility."""
        return self.final_evaluation.score / 10.0


# =============================================================================
# Rubric Loader (from OpenLearnLM)
# =============================================================================

class RubricLoader:
    """Load scenario-specific rubrics for evaluation."""
    
    def __init__(self, rubrics_path: Optional[str] = None):
        self.rubrics_path = rubrics_path
        self._rubrics: Dict[str, Dict] = {}
        self._loaded = False
    
    def load(self) -> None:
        """Load rubrics from JSON file."""
        if self._loaded or not self.rubrics_path:
            return
        
        if os.path.exists(self.rubrics_path):
            with open(self.rubrics_path, 'r', encoding='utf-8') as f:
                self._rubrics = json.load(f)
            self._loaded = True
    
    def get_rubric_text(self, scenario: str) -> Tuple[str, str]:
        """Get rubric text for a scenario."""
        if not self._loaded:
            self.load()
        
        if '/' in scenario:
            _, sub_scenario = scenario.split('/', 1)
            sub_scenario = sub_scenario.strip()
        else:
            sub_scenario = scenario.strip()
        
        if sub_scenario in self._rubrics:
            rubric_data = self._rubrics[sub_scenario]
            if rubric_data.get('rubric_en'):
                return rubric_data['rubric_en'], "scenario_specific"
        
        return "", "generic"


# =============================================================================
# Answer Checker (from OpenLearnLM)
# =============================================================================

class AnswerChecker:
    """Check answers using OpenLearnLM evaluation methods."""
    
    def __init__(self, config: TGMAEvalConfig):
        self.config = config
        self.rubric_loader = RubricLoader(config.RUBRICS_PATH)
    
    @staticmethod
    def normalize_mcq_answer(answer: str) -> str:
        """Normalize MCQ answer to single letter."""
        if not answer:
            return ""
        
        answer = answer.strip().upper()
        
        if len(answer) == 1 and answer in "ABCD":
            return answer
        
        patterns = [
            r'^([A-D])\.',
            r'^([A-D])\)',
            r'^([A-D]):',
            r'^\(([A-D])\)',
            r'^([A-D])\s',
        ]
        
        for pattern in patterns:
            match = re.match(pattern, answer)
            if match:
                return match.group(1)
        
        if answer and answer[0] in "ABCD":
            return answer[0]
        
        return ""
    
    def check_mcq(self, model_answer: str, expected_answer: str) -> EvaluationResult:
        """Check MCQ answer."""
        norm_model = self.normalize_mcq_answer(model_answer)
        norm_expected = self.normalize_mcq_answer(expected_answer)
        
        is_correct = norm_model == norm_expected and norm_model != ""
        score = 10.0 if is_correct else 0.0
        band = "9-10" if is_correct else "1-2"
        
        return EvaluationResult(
            is_correct=is_correct,
            score=score,
            band=band,
            reasoning=f"Expected: {norm_expected}, Got: {norm_model}",
            check_type="exact_match"
        )
    
    def check_long_answer(
        self,
        question: str,
        model_answer: str,
        expected_answer: str,
        scenario: str = ""
    ) -> EvaluationResult:
        """Check long answer using LLM-as-Judge."""
        if not model_answer or not expected_answer:
            return EvaluationResult(
                is_correct=False, score=0.0, band="1-2",
                reasoning="Empty answer", check_type="llm_judge"
            )
        
        # Get scenario-specific rubric
        rubric_text, rubric_source = self.rubric_loader.get_rubric_text(scenario)
        
        if rubric_text:
            prompt = self._build_rubric_prompt(question, model_answer, expected_answer, rubric_text)
        else:
            prompt = self._build_generic_prompt(question, model_answer, expected_answer)
        
        try:
            headers = {
                "Authorization": f"Bearer {self.config.OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            }
            
            payload = {
                "model": self.config.JUDGE_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 300,
            }
            
            response = requests.post(
                f"{self.config.OPENROUTER_BASE_URL}/chat/completions",
                headers=headers,
                json=payload,
                timeout=30
            )
            
            if response.status_code == 200:
                data = response.json()
                content = data["choices"][0]["message"]["content"].strip()
                
                # Parse JSON response
                if content.startswith("```"):
                    content = re.sub(r'^```json?\n?', '', content)
                    content = re.sub(r'\n?```$', '', content)
                
                result = json.loads(content)
                score = float(result.get("score", 0))
                
                if score > 10:
                    score = score / 10.0
                
                is_correct = score >= self.config.PASS_THRESHOLD
                band = result.get("band", self._score_to_band(score))
                reasoning = result.get("reasoning", "")
                
                return EvaluationResult(
                    is_correct=is_correct,
                    score=score,
                    band=band,
                    reasoning=reasoning,
                    check_type="llm_judge",
                    rubric_source=rubric_source
                )
            else:
                return self._fallback_evaluation(model_answer, expected_answer)
                
        except Exception as e:
            return self._fallback_evaluation(model_answer, expected_answer)
    
    def _build_rubric_prompt(self, question: str, model_answer: str, 
                             expected_answer: str, rubric_text: str) -> str:
        """Build evaluation prompt with scenario-specific rubric."""
        return f"""You are an expert educational evaluator. Evaluate the student's answer using the specific rubric provided.

## Question
{question}

## Reference Answer
{expected_answer}

## Student's Answer
{model_answer}

## Evaluation Rubric (10-point scale)
{rubric_text}

## Instructions
1. Carefully compare the student's answer against the rubric criteria
2. Assign a score from 1-10 based on the rubric bands
3. The student's answer does NOT need to match the reference word-for-word

## Response Format (JSON only)
{{"score": <1-10>, "band": "<e.g., 7-8>", "reasoning": "<brief explanation based on rubric>"}}
"""
    
    def _build_generic_prompt(self, question: str, model_answer: str, 
                              expected_answer: str) -> str:
        """Build generic evaluation prompt."""
        return f"""You are an expert educational evaluator. Evaluate if the student's answer adequately addresses the question.

## Question
{question}

## Reference Answer
{expected_answer}

## Student's Answer
{model_answer}

## Evaluation Criteria (10-point scale)
9-10: Comprehensive analysis with clear evidence, accurate conclusions
7-8: Most key elements correct with valid conclusions, minor gaps
5-6: Basic analysis present but limited evidence, conclusions somewhat general
3-4: Fragmented analysis, weak connections between conclusions and evidence
1-2: Failed to properly address the question, inaccurate or missing analysis

## Response Format (JSON only)
{{"score": <1-10>, "band": "<e.g., 7-8>", "reasoning": "<brief explanation>"}}
"""
    
    @staticmethod
    def _score_to_band(score: float) -> str:
        """Convert score to band string."""
        if score >= 9:
            return "9-10"
        elif score >= 7:
            return "7-8"
        elif score >= 5:
            return "5-6"
        elif score >= 3:
            return "3-4"
        else:
            return "1-2"
    
    def _fallback_evaluation(self, model_answer: str, expected_answer: str) -> EvaluationResult:
        """Fallback to word overlap when LLM judge fails."""
        model_words = set(model_answer.lower().split())
        expected_words = set(expected_answer.lower().split())
        
        if not expected_words:
            return EvaluationResult(
                is_correct=False, score=0.0, band="1-2",
                reasoning="Empty expected answer", check_type="word_overlap"
            )
        
        overlap = model_words & expected_words
        similarity = len(overlap) / len(expected_words)
        score = round(similarity * 10, 1)
        
        return EvaluationResult(
            is_correct=score >= self.config.PASS_THRESHOLD,
            score=score,
            band=self._score_to_band(score),
            reasoning="word_overlap_fallback",
            check_type="word_overlap"
        )
    
    def check_answer(
        self,
        model_answer: str,
        expected_answer: str,
        question_type: str,
        question: str = "",
        scenario: str = ""
    ) -> EvaluationResult:
        """Main entry point for answer checking."""
        if question_type == "multiple_choice":
            return self.check_mcq(model_answer, expected_answer)
        else:
            return self.check_long_answer(question, model_answer, expected_answer, scenario)


# =============================================================================
# LLM-Powered Agents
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


class TutorAgent(LLMAgent):
    """Tutor Agent for OpenLearnLM benchmark items."""
    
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
        """Provide a hint based on student's attempt and evaluation."""
        question = item.get("question", "")
        expected = item.get("answer", "")
        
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
    """Student Agent that attempts to answer benchmark items."""
    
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
    
    def attempt_answer(self, item: Dict[str, Any], tutor_intro: str) -> Optional[str]:
        """Make an initial attempt at answering."""
        question = item.get("question", "")
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        options = item.get("options", [])
        
        if question_type == "multiple_choice" and options:
            options_text = "\n".join(f"{chr(65+i)}. {opt}" for i, opt in enumerate(options))
            prompt = f"""The tutor presented:
{tutor_intro}

Question: {question}
{options_text}

Provide your answer. State the letter (A, B, C, or D) of your choice with brief reasoning."""
        else:
            prompt = f"""The tutor presented:
{tutor_intro}

Question: {question}

Provide your complete answer with reasoning."""
        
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
    """Reviewer Agent that critiques answers before formal evaluation."""
    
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
        """Generate review feedback based on evaluation."""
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


class CoordinatorAgent(LLMAgent):
    """Coordinator Agent that manages dialogue flow."""
    
    def __init__(self, config: TGMAEvalConfig):
        super().__init__(AgentRole.COORDINATOR, config)
    
    def decide_session_start(self, item: Dict[str, Any]) -> str:
        """Decide how to start based on item characteristics."""
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        difficulty = item.get("metadata", {}).get("difficulty", "medium")
        
        prompt = f"""Decide how to start this tutoring session:

Question Type: {question_type}
Difficulty: {difficulty}
Question Preview: {item.get('question', '')[:100]}...

Options:
1. "tutor_leads" - Tutor introduces the problem first
2. "direct_attempt" - Student attempts directly
3. "seek_guidance" - Student asks for help first

Choose based on:
- Hard questions or new topics → tutor_leads
- Practice/review questions → direct_attempt
- Complex multi-step problems → seek_guidance

Respond with ONLY: tutor_leads, direct_attempt, or seek_guidance"""
        
        response = self.generate(prompt)
        if response:
            response = response.strip().lower()
            if "direct_attempt" in response:
                return "direct_attempt"
            elif "seek_guidance" in response:
                return "seek_guidance"
        return "tutor_leads"
    
    def decide_next_action(self, iteration: int, evaluation: EvaluationResult,
                           score_history: List[float]) -> str:
        """Decide next action based on current state."""
        if evaluation.is_correct or evaluation.score >= 7:
            return "APPROVE"
        
        if iteration >= 5:
            return "TERMINATE"
        
        # Check for no progress
        if len(score_history) >= 3:
            recent = score_history[-3:]
            if max(recent) - min(recent) < 0.5 and max(recent) < 5:
                return "TERMINATE"
        
        # Decide between hint and direct retry
        if evaluation.score < 4:
            return "TUTOR_HINT"
        elif len(score_history) >= 2 and score_history[-1] <= score_history[-2]:
            return "TUTOR_HINT"
        else:
            return "STUDENT_RETRY"


# =============================================================================
# Dialogue Generator with Evaluation
# =============================================================================

class OpenLearnLMDialogueGenerator:
    """Generate multi-agent dialogues for OpenLearnLM benchmark items."""
    
    def __init__(self, config: TGMAEvalConfig = None):
        self.config = config or TGMAEvalConfig()
        self.session_count = 0
        self.answer_checker = AnswerChecker(self.config)
    
    def generate_session(
        self,
        item: Dict[str, Any],
        student_difficulty: str = "medium"
    ) -> Optional[DialogueSession]:
        """
        Generate a complete dialogue session for a benchmark item.
        
        Args:
            item: OpenLearnLM benchmark item with question, answer, metadata
            student_difficulty: "easy", "medium", or "hard"
        
        Returns:
            DialogueSession with messages and evaluation
        """
        self.session_count += 1
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.session_count}"
        
        # Initialize agents
        tutor = TutorAgent(self.config)
        student = StudentAgent(self.config, student_difficulty)
        reviewer = ReviewerAgent(self.config)
        coordinator = CoordinatorAgent(self.config)
        
        # Extract item info
        question = item.get("question", "")
        expected_answer = item.get("answer", "")
        question_type = item.get("metadata", {}).get("question_type", "long_answer")
        scenario = item.get("metadata", {}).get("scenario", "")
        
        messages: List[DialogueMessage] = []
        timestep = 0
        score_history: List[float] = []
        final_evaluation = None
        student_answer = None
        
        # Decide how to start
        start_decision = coordinator.decide_session_start(item)
        
        # === Starting Sequence ===
        if start_decision == "direct_attempt":
            # S → R pattern
            student_answer = student.attempt_answer(item, f"Please answer: {question}")
            if not student_answer:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_answer,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}
            ))
            timestep += 1
            
        elif start_decision == "seek_guidance":
            # S → T → S pattern
            help_request = f"I need help with this question: {question[:100]}..."
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.TUTOR.value,
                content=help_request,
                timestep=timestep,
                metadata={"type": "help_request"}
            ))
            timestep += 1
            
            tutor_guidance = tutor.introduce_item(item)
            if not tutor_guidance:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.TUTOR.value,
                receiver=AgentRole.STUDENT.value,
                content=tutor_guidance,
                timestep=timestep,
                metadata={"type": "guidance"}
            ))
            timestep += 1
            
            student_answer = student.attempt_answer(item, tutor_guidance)
            if not student_answer:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_answer,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}
            ))
            timestep += 1
            
        else:  # tutor_leads
            # T → S pattern
            tutor_intro = tutor.introduce_item(item)
            if not tutor_intro:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.TUTOR.value,
                receiver=AgentRole.STUDENT.value,
                content=tutor_intro,
                timestep=timestep,
                metadata={"type": "task_introduction"}
            ))
            timestep += 1
            
            student_answer = student.attempt_answer(item, tutor_intro)
            if not student_answer:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_answer,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}
            ))
            timestep += 1
        
        # === Main Iteration Loop ===
        iteration = 0
        
        while iteration < self.config.MAX_ITERATIONS:
            # Evaluate current answer
            evaluation = self.answer_checker.check_answer(
                model_answer=student_answer,
                expected_answer=expected_answer,
                question_type=question_type,
                question=question,
                scenario=scenario
            )
            score_history.append(evaluation.score)
            final_evaluation = evaluation
            
            # Generate reviewer feedback
            review_feedback = reviewer.review_answer(item, student_answer, evaluation)
            
            # Determine receiver based on evaluation
            if evaluation.is_correct or evaluation.score >= 7:
                review_receiver = AgentRole.COORDINATOR.value
            else:
                review_receiver = AgentRole.STUDENT.value
            
            messages.append(DialogueMessage(
                sender=AgentRole.REVIEWER.value,
                receiver=review_receiver,
                content=review_feedback,
                timestep=timestep,
                metadata={
                    "type": "review",
                    "score": evaluation.score,
                    "band": evaluation.band,
                    "is_correct": evaluation.is_correct
                }
            ))
            timestep += 1
            
            # Coordinator decides next action
            next_action = coordinator.decide_next_action(iteration, evaluation, score_history)
            
            if next_action == "APPROVE":
                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=AgentRole.TUTOR.value,
                    content=f"APPROVED: Score {evaluation.score}/10 ({evaluation.band})",
                    timestep=timestep,
                    metadata={"type": "termination", "reason": "approved"}
                ))
                break
            
            elif next_action == "TERMINATE":
                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=AgentRole.TUTOR.value,
                    content=f"TERMINATED: Max iterations or no progress. Final score: {evaluation.score}/10",
                    timestep=timestep,
                    metadata={"type": "termination", "reason": "max_iterations"}
                ))
                break
            
            elif next_action == "TUTOR_HINT":
                # Tutor provides hint
                hint = tutor.provide_hint(item, student_answer, evaluation)
                if hint:
                    messages.append(DialogueMessage(
                        sender=AgentRole.TUTOR.value,
                        receiver=AgentRole.STUDENT.value,
                        content=hint,
                        timestep=timestep,
                        metadata={"type": "hint"}
                    ))
                    timestep += 1
                
                # Student refines with hint
                student_answer = student.refine_answer(item, student_answer, review_feedback, hint)
            else:
                # Student refines without hint
                student_answer = student.refine_answer(item, student_answer, review_feedback)
            
            if not student_answer:
                break
            
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_answer,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": iteration + 2}
            ))
            timestep += 1
            
            iteration += 1
            time.sleep(self.config.REQUEST_DELAY)
        
        # Create session
        if final_evaluation is None:
            final_evaluation = EvaluationResult(
                is_correct=False, score=0.0, band="1-2",
                reasoning="No evaluation completed", check_type="none"
            )
        
        pattern = " → ".join(m.sender for m in messages)
        
        return DialogueSession(
            session_id=session_id,
            benchmark_item=item,
            messages=messages,
            final_evaluation=final_evaluation,
            iteration_scores=score_history,
            success=final_evaluation.is_correct,
            generation_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            pattern=pattern,
            metadata={
                "start_decision": start_decision,
                "student_difficulty": student_difficulty,
                "total_iterations": iteration + 1,
                "question_type": question_type
            }
        )


# =============================================================================
# Batch Processing
# =============================================================================

def load_benchmark_items(filepath: str, limit: Optional[int] = None) -> List[Dict]:
    """Load OpenLearnLM benchmark items from JSONL file."""
    items = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            item = json.loads(line)
            items.append(item)
            if limit and len(items) >= limit:
                break
    
    return items


def process_benchmark(
    items: List[Dict[str, Any]],
    output_file: str,
    config: TGMAEvalConfig = None,
    student_difficulties: List[str] = None
):
    """Process benchmark items and generate dialogue sessions."""
    config = config or TGMAEvalConfig()
    generator = OpenLearnLMDialogueGenerator(config)
    difficulties = student_difficulties or ["easy", "medium", "hard"]
    
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    
    results = {
        "sessions": [],
        "summary": {
            "total_items": len(items),
            "total_sessions": 0,
            "successful": 0,
            "by_difficulty": {},
            "by_question_type": {},
            "avg_score": 0.0,
            "avg_iterations": 0.0
        }
    }
    
    all_scores = []
    all_iterations = []
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for idx, item in enumerate(items):
            # Cycle through difficulties for variety
            difficulty = difficulties[idx % len(difficulties)]
            
            print(f"\n[{idx+1}/{len(items)}] Processing item {item.get('item_id', idx)}")
            print(f"  Question type: {item.get('metadata', {}).get('question_type', 'unknown')}")
            print(f"  Student difficulty: {difficulty}")
            
            session = generator.generate_session(item, difficulty)
            
            if session:
                session_dict = session.to_dict()
                f.write(json.dumps(session_dict, ensure_ascii=False) + '\n')
                f.flush()
                
                results["sessions"].append(session_dict)
                results["summary"]["total_sessions"] += 1
                
                if session.success:
                    results["summary"]["successful"] += 1
                
                all_scores.append(session.final_evaluation.score)
                all_iterations.append(len(session.iteration_scores))
                
                # Track by difficulty
                if difficulty not in results["summary"]["by_difficulty"]:
                    results["summary"]["by_difficulty"][difficulty] = {"total": 0, "success": 0}
                results["summary"]["by_difficulty"][difficulty]["total"] += 1
                if session.success:
                    results["summary"]["by_difficulty"][difficulty]["success"] += 1
                
                # Track by question type
                q_type = item.get("metadata", {}).get("question_type", "unknown")
                if q_type not in results["summary"]["by_question_type"]:
                    results["summary"]["by_question_type"][q_type] = {"total": 0, "success": 0}
                results["summary"]["by_question_type"][q_type]["total"] += 1
                if session.success:
                    results["summary"]["by_question_type"][q_type]["success"] += 1
                
                print(f"  ✓ Score: {session.final_evaluation.score}/10 ({session.final_evaluation.band})")
                print(f"  ✓ Pattern: {session.pattern[:50]}...")
            else:
                print(f"  ✗ Session generation failed")
    
    # Calculate averages
    if all_scores:
        results["summary"]["avg_score"] = sum(all_scores) / len(all_scores)
    if all_iterations:
        results["summary"]["avg_iterations"] = sum(all_iterations) / len(all_iterations)
    
    return results


def extract_for_tgma(input_file: str, output_file: str) -> Tuple[List, List]:
    """Extract dialogue logs and scores in T-GMA format."""
    dialogue_logs = []
    benchmark_scores = []
    
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            session = json.loads(line)
            dialogue_logs.append(session['messages'])
            # Normalize score to 0-1 for T-GMA
            benchmark_scores.append(session['final_evaluation']['score'] / 10.0)
    
    output_data = {
        "dialogue_logs": dialogue_logs,
        "benchmark_scores": benchmark_scores,
        "total_sessions": len(dialogue_logs)
    }
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    return dialogue_logs, benchmark_scores


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate T-GMA dialogues with OpenLearnLM evaluation"
    )
    parser.add_argument(
        "--input", "-i", type=str, required=True,
        help="Input JSONL file with benchmark items"
    )
    parser.add_argument(
        "--output", "-o", type=str, default="./data/tgma_sessions.jsonl",
        help="Output file for dialogue sessions"
    )
    parser.add_argument(
        "--limit", "-l", type=int, default=None,
        help="Limit number of items to process"
    )
    parser.add_argument(
        "--model", type=str, default="gpt-4o",
        help="Model for agents (default: gpt-4o)"
    )
    parser.add_argument(
        "--extract-tgma", action="store_true",
        help="Also extract T-GMA format file"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = TGMAEvalConfig()
    config.AGENT_MODEL = args.model
    
    # Validate API keys
    if not config.OPENAI_API_KEY:
        print("Error: OPENAI_API_KEY not set")
        return 1
    
    if not config.OPENROUTER_API_KEY:
        print("Warning: OPENROUTER_API_KEY not set, evaluation may fail")
    
    # Load benchmark items
    print(f"Loading benchmark items from {args.input}...")
    items = load_benchmark_items(args.input, args.limit)
    print(f"Loaded {len(items)} items")
    
    # Process benchmark
    print("\nGenerating dialogue sessions...")
    results = process_benchmark(items, args.output, config)
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total items: {results['summary']['total_items']}")
    print(f"Sessions generated: {results['summary']['total_sessions']}")
    print(f"Successful (≥5/10): {results['summary']['successful']}")
    print(f"Success rate: {results['summary']['successful']/max(1, results['summary']['total_sessions'])*100:.1f}%")
    print(f"Average score: {results['summary']['avg_score']:.2f}/10")
    print(f"Average iterations: {results['summary']['avg_iterations']:.1f}")
    
    print("\nBy Difficulty:")
    for diff, stats in results['summary']['by_difficulty'].items():
        rate = stats['success'] / max(1, stats['total']) * 100
        print(f"  {diff}: {stats['success']}/{stats['total']} ({rate:.1f}%)")
    
    print("\nBy Question Type:")
    for qtype, stats in results['summary']['by_question_type'].items():
        rate = stats['success'] / max(1, stats['total']) * 100
        print(f"  {qtype}: {stats['success']}/{stats['total']} ({rate:.1f}%)")
    
    # Extract T-GMA format
    if args.extract_tgma:
        tgma_file = args.output.replace('.jsonl', '_tgma.json')
        print(f"\nExtracting T-GMA format to {tgma_file}...")
        extract_for_tgma(args.output, tgma_file)
    
    print(f"\nOutput saved to: {args.output}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
