"""
T-GMA Dialogue Log Generation with Motif-Based 4-Agent Routing

Generates multi-agent tutoring dialogue logs using LLM-powered agents.
All FOUR agents (T, S, R, C) are routed by a MotifBasedRouter that uses
similarity with discovered success motifs to probabilistically select
which agent speaks next.

KEY ARCHITECTURE (matching openlearnlm_dialogues_FIXED.py style):
  MotifLibrary        -> holds pedagogical success patterns (Table 4)
  MotifBasedRouter    -> P(e_{t+1}) = exp(gamma * Sim(G_t | {e}, K))
  MotifGuidedCoordinator -> tracks sequence, calls router, returns (next_agent, action)
  Main loop           -> dispatches to agent based on router decision

C is a fully routable agent: the router CAN select C, and when it does,
C produces a visible dialogue message (check-in, routing, summary, etc.)
"""

import os
import json
import random
import time
import numpy as np
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from collections import defaultdict

# OpenAI API setup
try:
    from openai import OpenAI
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    )
except ImportError:
    raise ImportError("openai package not installed. Install with: pip install openai>=1.0.0")


# =============================================================================
# Agent Role Definition
# =============================================================================

class AgentRole(Enum):
    TUTOR = "T"
    STUDENT = "S"
    REVIEWER = "R"
    COORDINATOR = "C"


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class DialogueMessage:
    sender: str
    receiver: str
    content: str
    timestep: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "sender": self.sender, "receiver": self.receiver,
            "content": self.content, "timestep": self.timestep,
            "metadata": self.metadata
        }


@dataclass
class DialogueSession:
    session_id: str
    subject: str
    level: str
    task: str
    messages: List[DialogueMessage]
    benchmark_score: float
    success: bool
    generation_time: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id, "subject": self.subject,
            "level": self.level, "task": self.task,
            "messages": [m.to_dict() for m in self.messages],
            "benchmark_score": self.benchmark_score,
            "success": self.success, "generation_time": self.generation_time,
            "metadata": self.metadata
        }

    def get_dialogue_log(self) -> List[Dict]:
        return [m.to_dict() for m in self.messages]

    @property
    def pattern(self) -> str:
        return " -> ".join(m.sender for m in self.messages)


# =============================================================================
# Motif Library (Pedagogical Success Patterns from Table 4)
# =============================================================================

@dataclass
class MotifPattern:
    pattern: List[AgentRole]
    z_score: float
    mutual_information: float
    frequency: int
    success_rate: float
    name: str = ""

    def __repr__(self):
        seq = " -> ".join([r.value for r in self.pattern])
        return f"{self.name}: {seq} (Z={self.z_score:.2f}, MI={self.mutual_information:.3f})"


class MotifLibrary:
    """Library of pedagogical success motifs including C-participant patterns."""

    def __init__(self):
        self.motifs: List[MotifPattern] = []
        self._initialize_default_motifs()

    def _initialize_default_motifs(self):
        self.motifs = [
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=3.47, mutual_information=0.412, frequency=187,
                success_rate=0.882, name="Triadic Feedback Loop"),
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER,
                         AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.89, mutual_information=0.384, frequency=143,
                success_rate=0.857, name="Scaffolded Refinement"),
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.34, mutual_information=0.327, frequency=98,
                success_rate=0.821, name="Knowledge Injection Chain"),
            MotifPattern(
                pattern=[AgentRole.REVIEWER, AgentRole.COORDINATOR, AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=2.71, mutual_information=0.358, frequency=76,
                success_rate=0.868, name="Reviewer Escalation"),
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER, AgentRole.TUTOR,
                         AgentRole.REVIEWER, AgentRole.COORDINATOR],
                z_score=2.56, mutual_information=0.341, frequency=64,
                success_rate=0.844, name="Dual Review Cycle"),
            MotifPattern(
                pattern=[AgentRole.STUDENT, AgentRole.REVIEWER],
                z_score=2.1, mutual_information=0.285, frequency=124,
                success_rate=0.789, name="Direct Review"),
            MotifPattern(
                pattern=[AgentRole.TUTOR, AgentRole.STUDENT],
                z_score=1.9, mutual_information=0.251, frequency=156,
                success_rate=0.756, name="Tutor Guidance"),
            # C-active motifs
            MotifPattern(
                pattern=[AgentRole.COORDINATOR, AgentRole.STUDENT, AgentRole.REVIEWER,
                         AgentRole.COORDINATOR],
                z_score=2.42, mutual_information=0.335, frequency=72,
                success_rate=0.839, name="Coordinator Check-in Loop"),
            MotifPattern(
                pattern=[AgentRole.COORDINATOR, AgentRole.TUTOR, AgentRole.STUDENT,
                         AgentRole.REVIEWER],
                z_score=2.63, mutual_information=0.362, frequency=81,
                success_rate=0.851, name="Coordinator-Guided Scaffolding"),
            MotifPattern(
                pattern=[AgentRole.REVIEWER, AgentRole.COORDINATOR],
                z_score=1.85, mutual_information=0.248, frequency=134,
                success_rate=0.761, name="Coordinator Wrap-up"),
        ]

    def get_top_motifs(self, n: int = 5, by: str = "combined") -> List[MotifPattern]:
        if by == "z_score":
            key = lambda m: m.z_score
        elif by == "mutual_information":
            key = lambda m: m.mutual_information
        elif by == "success_rate":
            key = lambda m: m.success_rate
        else:
            key = lambda m: m.z_score * m.mutual_information
        return sorted(self.motifs, key=key, reverse=True)[:n]


# =============================================================================
# Motif-Based Adaptive Router
# =============================================================================

class MotifBasedRouter:
    """P(e_{t+1} = (u,v) | G_t) = exp(gamma * Sim(G_t | {(u,v)}, K))"""

    def __init__(self, motif_library: MotifLibrary, gamma: float = 1.0,
                 temperature: float = 1.0, exploration_rate: float = 0.15):
        self.library = motif_library
        self.gamma = gamma
        self.temperature = temperature
        self.exploration_rate = exploration_rate

    def compute_similarity(self, current_sequence: List[AgentRole],
                           candidate_next: AgentRole, motif: MotifPattern) -> float:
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
        if score >= 0.7 or iteration >= max_iterations:
            return [AgentRole.COORDINATOR]

        transitions = {
            AgentRole.TUTOR:       [AgentRole.STUDENT],
            AgentRole.STUDENT:     [AgentRole.REVIEWER, AgentRole.TUTOR],
            AgentRole.REVIEWER:    [AgentRole.STUDENT, AgentRole.COORDINATOR, AgentRole.TUTOR],
            AgentRole.COORDINATOR: [AgentRole.TUTOR, AgentRole.STUDENT, AgentRole.REVIEWER],
        }
        valid = transitions.get(current_agent, [])

        if score < 0.3 and iteration > 2 and AgentRole.TUTOR in valid:
            return [AgentRole.TUTOR, AgentRole.COORDINATOR]
        if score >= 0.5 and AgentRole.COORDINATOR not in valid:
            valid = valid + [AgentRole.COORDINATOR]
        return valid if valid else [AgentRole.COORDINATOR]


# =============================================================================
# Motif-Guided Coordinator (routing logic)
# =============================================================================

class MotifGuidedCoordinator:
    """Tracks sequence, calls router, returns (next_agent, action)."""

    def __init__(self, router: MotifBasedRouter, config: dict = None):
        self.router = router
        self.config = config or {}
        self.current_sequence: List[AgentRole] = []

    def update_sequence(self, agent: AgentRole):
        self.current_sequence.append(agent)

    def decide_next_transition(self, current_agent: AgentRole, iteration: int,
                               score: float, max_iterations: int = 6) -> Tuple[AgentRole, str]:
        if score >= 0.7:
            return AgentRole.COORDINATOR, "APPROVE"
        if iteration >= max_iterations:
            return AgentRole.COORDINATOR, "TERMINATE"

        valid_agents = self.router.get_valid_transitions(current_agent, score, iteration, max_iterations)
        next_agent = self.router.select_next_agent(self.current_sequence, valid_agents, iteration, score)

        if next_agent == AgentRole.COORDINATOR:
            action = "APPROVE" if score >= 0.5 else "COORDINATOR_CHECKIN"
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
# LLM-Powered Agents
# =============================================================================

class LLMAgent:
    def __init__(self, role: AgentRole, model: str = "gpt-4o",
                 temperature: float = 0.7, max_tokens: int = 1024):
        self.role = role
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = ""

    def _call_llm(self, prompt: str) -> Optional[str]:
        try:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=self.temperature, max_tokens=self.max_tokens)
            if response.choices:
                return response.choices[0].message.content.strip()
            return None
        except Exception as e:
            print(f"LLM API error ({self.role.value}): {e}")
            return None

    def generate(self, prompt: str) -> Optional[str]:
        return self._call_llm(prompt)


class TutorAgent(LLMAgent):
    def __init__(self, subject: str, level: str, student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.TUTOR, **kwargs)
        self.subject = subject
        self.level = level
        self.student_profile = student_profile or {}
        profile_ctx = self._build_profile_context()
        self.system_prompt = f"""You are an expert tutor teaching {subject} at the {level} level.
{profile_ctx}
Your role: Present problems clearly, provide hints when students struggle,
guide toward understanding without giving answers directly.
Be encouraging but rigorous. Keep responses concise."""

    def _build_profile_context(self) -> str:
        if not self.student_profile:
            return ""
        parts = []
        for key, prefix in [("Name", "Student"), ("Age", "Age"), ("Language Proficiency", "Language proficiency"),
                            ("Learning Style", "Learning style"), ("Challenges", "Challenges")]:
            if key in self.student_profile:
                parts.append(f"{prefix}: {self.student_profile[key]}.")
        if "Interests" in self.student_profile:
            interests = self.student_profile["Interests"]
            interests = ", ".join(interests) if isinstance(interests, list) else interests
            parts.append(f"Interests: {interests}.")
        return "\n".join(parts)

    def introduce_task(self, task: str) -> Optional[str]:
        return self.generate(f"Present this task engagingly (2-4 sentences):\n\nTask: {task}")

    def provide_hint(self, task: str, student_attempt: str, critique: str) -> Optional[str]:
        return self.generate(
            f"Task: {task}\nStudent attempt: {student_attempt}\nReviewer: {critique}\n\n"
            f"Provide a helpful hint (2-3 sentences) addressing the issue without giving the answer.")

    def provide_initial_guidance(self, task: str) -> Optional[str]:
        return self.generate(
            f"A student needs help starting this task:\n{task}\n\n"
            f"Provide brief guidance (2-3 sentences) - direction without solving it.")


class StudentAgent(LLMAgent):
    def __init__(self, level: str, student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.STUDENT, **kwargs)
        self.level = level
        self.student_profile = student_profile or {}
        capability_desc = {
            "Elementary School": "a young learner who may make simple mistakes",
            "Middle School": "a developing learner who may struggle with complex problems",
            "High School": "a competent learner who can handle moderately complex problems",
            "Undergraduate": "an advanced learner with solid foundational knowledge",
            "Master": "a graduate-level learner capable of sophisticated reasoning"
        }.get(level, "a learner")
        profile_ctx = self._build_profile_context()
        self.system_prompt = f"""You are {capability_desc}.
{profile_ctx}
Show reasoning step-by-step. Make realistic mistakes occasionally. Accept feedback. Be concise."""

    def _build_profile_context(self) -> str:
        if not self.student_profile:
            return ""
        parts = []
        if "Name" in self.student_profile:
            parts.append(f"Your name is {self.student_profile['Name']}.")
        if "Learning Style" in self.student_profile:
            parts.append(f"You learn best through: {self.student_profile['Learning Style']}.")
        if "Interests" in self.student_profile:
            interests = self.student_profile["Interests"]
            interests = ", ".join(interests) if isinstance(interests, list) else interests
            parts.append(f"Interested in: {interests}.")
        if "Challenges" in self.student_profile:
            parts.append(f"Struggle with: {self.student_profile['Challenges']}.")
        return "\n".join(parts)

    def attempt_solution(self, task: str, context: str = None) -> Optional[str]:
        prompt = f"Task: {task}\n\n"
        if context:
            prompt += f"Context: {context}\n\n"
        prompt += "Provide your solution with clear reasoning."
        return self.generate(prompt)

    def attempt_direct(self, task: str) -> Optional[str]:
        return self.generate(f"Attempt this task independently:\n\n{task}\n\nShow your reasoning.")

    def ask_for_help(self, task: str) -> Optional[str]:
        return self.generate(f"You have this task:\n{task}\n\nYou're unsure where to start. Ask your tutor for help (1-2 sentences).")

    def attempt_after_guidance(self, task: str, guidance: str) -> Optional[str]:
        return self.generate(f"Task: {task}\n\nTutor said: {guidance}\n\nAttempt the solution using this guidance.")

    def refine_solution(self, task: str, previous_attempt: str, review: str, hint: str = None) -> Optional[str]:
        prompt = f"Task: {task}\n\nPrevious attempt:\n{previous_attempt}\n\nFeedback:\n{review}\n"
        if hint:
            prompt += f"\nTutor hint: {hint}\n"
        prompt += "\nRevise your solution."
        return self.generate(prompt)


class ReviewerAgent(LLMAgent):
    def __init__(self, subject: str, level: str, **kwargs):
        super().__init__(AgentRole.REVIEWER, **kwargs)
        self.subject = subject
        self.level = level
        self.system_prompt = f"""You are an educational reviewer for {subject} at {level} level.
Evaluate solutions for correctness and completeness. Provide constructive feedback. Be concise."""

    def review_solution(self, task: str, solution: str) -> Tuple[bool, float, str]:
        prompt = f"""Task: {task}

Student solution: {solution}

Evaluate in EXACT JSON:
{{"approved": true/false, "score": 0.0-1.0, "critique": "feedback"}}

Score 0.7+ = approved. Respond with ONLY JSON."""
        response = self.generate(prompt)
        if response:
            try:
                resp = response.strip()
                for prefix in ["```json", "```"]:
                    if resp.startswith(prefix):
                        resp = resp[len(prefix):]
                if resp.endswith("```"):
                    resp = resp[:-3]
                data = json.loads(resp.strip())
                return (data.get("approved", False), float(data.get("score", 0.0)),
                        data.get("critique", "No critique"))
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"Parse reviewer error: {e}")
        return (False, 0.0, "Review failed")


class CoordinatorLLMAgent(LLMAgent):
    """Coordinator LLM Agent: generates CONTENT of C messages when router selects C."""

    def __init__(self, subject: str = "", level: str = "", student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.COORDINATOR, **kwargs)
        self.subject = subject
        self.level = level
        profile_info = ""
        if student_profile:
            profile_info = f"\nStudent: {student_profile.get('Name', 'unknown')}."
        self.system_prompt = f"""You are a session coordinator for {subject} at {level} level.{profile_info}

You actively participate in dialogue:
1. Open sessions - welcome, set goals, assign first speaker
2. Check in - acknowledge progress, direct next steps
3. Route conversation - tell agents what to do next
4. Close sessions - summarize, encourage

Be concise (2-3 sentences). Always address a specific agent."""

    def generate_opening(self, task: str, start_pattern: str) -> Tuple[str, str]:
        """Returns: (message, receiver)."""
        if start_pattern == "tutor_leads":
            receiver = "T"
            direction = "Ask the Tutor to introduce the task"
        elif start_pattern == "direct_attempt":
            receiver = "S"
            direction = "Encourage the Student to try directly"
        else:
            receiver = "S"
            direction = "Invite the Student to ask questions first"

        msg = self.generate(
            f"Opening a {start_pattern} session.\nTask: {task[:300]}\n\n"
            f"Brief opening (2-3 sentences): welcome and {direction}. Do NOT solve the task.")
        if not msg:
            fallbacks = {
                "tutor_leads": f"Welcome. Tutor, please introduce today's {self.subject} task.",
                "direct_attempt": f"Welcome. Student, go ahead and attempt the task.",
                "seek_guidance": f"Welcome. Student, feel free to ask questions before starting."
            }
            msg = fallbacks.get(start_pattern, fallbacks["tutor_leads"])
        return msg, receiver

    def generate_checkin(self, score: float, scores: List[float], iteration: int,
                         task: str) -> Tuple[str, str]:
        """Returns: (message, receiver)."""
        trend = "improving" if len(scores) >= 2 and scores[-1] > scores[-2] else \
                "declining" if len(scores) >= 2 and scores[-1] < scores[-2] else "stable"
        response = self.generate(
            f"Check-in after iteration {iteration+1}.\nScore: {score:.2f}/1.0 | Trend: {trend}\n"
            f"History: {scores}\n\n"
            f"Brief check-in (2-3 sentences). If low/declining -> address Tutor for hint. "
            f"If improving -> address Student to refine.\n\nFormat:\nRECEIVER: T or S\nMESSAGE: your message")

        receiver = "S"
        message = ""
        if response:
            for line in response.strip().split("\n"):
                if line.strip().upper().startswith("RECEIVER:"):
                    r = line.split(":", 1)[1].strip().upper()
                    if r in ("T", "S", "R"):
                        receiver = r
                elif line.strip().upper().startswith("MESSAGE:"):
                    message = line.split(":", 1)[1].strip()
            if not message:
                message = response.replace("RECEIVER:", "").replace("MESSAGE:", "").strip()

        if not message:
            if score < 0.3 or trend == "declining":
                message = f"Score is {score:.2f}. Tutor, please provide a hint."
                receiver = "T"
            else:
                message = f"Score is {score:.2f}. Student, review feedback and try again."
                receiver = "S"
        return message, receiver

    def generate_closing(self, approved: bool, final_score: float,
                         total_iterations: int, scores: List[float],
                         reason: str = "") -> Tuple[str, str]:
        """Returns: (message, receiver)."""
        outcome = "PASSED" if approved else f"Ended - {reason}"
        msg = self.generate(
            f"Closing session. Score: {final_score:.2f} | Iterations: {total_iterations}\n"
            f"Scores: {scores} | Outcome: {outcome}\n\n"
            f"Closing (3-4 sentences): state outcome, summarize journey, "
            f"{'congratulate' if approved else 'encourage'}, thank all.")
        if not msg:
            if approved:
                msg = f"Excellent! Score {final_score:.2f} after {total_iterations} iteration(s). Well done, everyone."
            else:
                msg = f"Session ended at {final_score:.2f} after {total_iterations} iteration(s). Keep practicing."
        return msg, "T"


# =============================================================================
# Dialogue Generator (Motif-Based 4-Agent Flow)
# =============================================================================

class DialogueGenerator:
    """
    Generates 4-agent dialogues using motif-based routing.

    Flow (matches openlearnlm/process_test_questions style):
    1. Coordinator opens session (visible C message)
    2. Initial exchanges based on start pattern
    3. MAIN LOOP:
       a. R reviews
       b. coordinator.decide_next_transition() -> (next_agent, action)
       c. Dispatch to selected agent:
          - C -> visible check-in/closing message
          - T -> hint
          - S -> refine
          - R -> review again
       d. coordinator.update_sequence()
    4. C closes session (visible C message)
    """

    def __init__(self, model: str = "gpt-4o", temperature: float = 0.7,
                 max_iterations: int = 6, gamma: float = 1.0,
                 router_temperature: float = 1.0, exploration_rate: float = 0.15):
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.session_count = 0

        self.motif_library = MotifLibrary()
        self.router = MotifBasedRouter(
            self.motif_library, gamma=gamma,
            temperature=router_temperature, exploration_rate=exploration_rate)

    def generate_session(self, subject: str, level: str, task: str,
                         student_profile: Dict = None, lang: str = "en") -> Optional[DialogueSession]:

        self.session_count += 1
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.session_count}"

        # Initialize 4 LLM agents
        tutor = TutorAgent(subject, level, student_profile=student_profile,
                           model=self.model, temperature=self.temperature)
        student = StudentAgent(level, student_profile=student_profile,
                               model=self.model, temperature=self.temperature)
        reviewer = ReviewerAgent(subject, level, model=self.model, temperature=self.temperature)
        coord_agent = CoordinatorLLMAgent(subject=subject, level=level,
                                          student_profile=student_profile,
                                          model=self.model, temperature=self.temperature)

        # Initialize routing coordinator
        coordinator = MotifGuidedCoordinator(self.router)

        messages: List[DialogueMessage] = []
        timestep = 0
        scores: List[float] = []
        approved = False
        final_score = 0.0
        student_solution = None
        last_critique = ""

        # ======== PHASE 1: Start pattern ========
        start_decision = random.choice(["tutor_leads", "direct_attempt", "seek_guidance"])
        print(f"    [Start Pattern] {start_decision}")

        # ======== PHASE 2: C opens session (visible message) ========
        opening_msg, opening_receiver = coord_agent.generate_opening(task, start_decision)
        messages.append(DialogueMessage(
            sender="C", receiver=opening_receiver, content=opening_msg, timestep=timestep,
            metadata={"type": "session_opening", "start_pattern": start_decision}))
        coordinator.update_sequence(AgentRole.COORDINATOR)
        timestep += 1

        # ======== PHASE 3: Initial exchanges ========
        if start_decision == "direct_attempt":
            student_solution = student.attempt_direct(task)
            if not student_solution:
                return None
            messages.append(DialogueMessage(
                sender="S", receiver="R", content=student_solution, timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}))
            coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1

        elif start_decision == "seek_guidance":
            help_req = student.ask_for_help(task)
            if help_req:
                messages.append(DialogueMessage(
                    sender="S", receiver="T", content=help_req, timestep=timestep,
                    metadata={"type": "help_request"}))
                coordinator.update_sequence(AgentRole.STUDENT)
                timestep += 1

            guidance = tutor.provide_initial_guidance(task)
            if not guidance:
                guidance = tutor.introduce_task(task)
            if not guidance:
                return None
            messages.append(DialogueMessage(
                sender="T", receiver="S", content=guidance, timestep=timestep,
                metadata={"type": "initial_guidance"}))
            coordinator.update_sequence(AgentRole.TUTOR)
            timestep += 1

            student_solution = student.attempt_after_guidance(task, guidance)
            if not student_solution:
                return None
            messages.append(DialogueMessage(
                sender="S", receiver="R", content=student_solution, timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}))
            coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1

        else:  # tutor_leads
            tutor_intro = tutor.introduce_task(task)
            if not tutor_intro:
                return None
            messages.append(DialogueMessage(
                sender="T", receiver="S", content=tutor_intro, timestep=timestep,
                metadata={"type": "task_introduction"}))
            coordinator.update_sequence(AgentRole.TUTOR)
            timestep += 1

            student_solution = student.attempt_solution(task, tutor_intro)
            if not student_solution:
                return None
            messages.append(DialogueMessage(
                sender="S", receiver="R", content=student_solution, timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}))
            coordinator.update_sequence(AgentRole.STUDENT)
            current_agent = AgentRole.STUDENT
            timestep += 1

        # ======== PHASE 4: Main iteration loop with MOTIF-BASED ROUTING ========
        iteration = 0

        while iteration < self.max_iterations:
            # --- R reviews ---
            approved, score, critique = reviewer.review_solution(task, student_solution)
            scores.append(score)
            final_score = score
            last_critique = critique

            messages.append(DialogueMessage(
                sender="R", receiver="C", content=critique, timestep=timestep,
                metadata={"type": "review", "approved": approved, "score": score}))
            coordinator.update_sequence(AgentRole.REVIEWER)
            current_agent = AgentRole.REVIEWER
            timestep += 1

            print(f"    [Iter {iteration+1}] Score: {score:.2f} | Approved: {approved}")

            # --- MOTIF-BASED ROUTING DECISION ---
            next_agent, action = coordinator.decide_next_transition(
                current_agent, iteration, score, self.max_iterations)
            print(f"    [Iter {iteration+1}] Router -> {next_agent.value} ({action})")

            # --- DISPATCH based on router decision ---

            if action == "APPROVE":
                coordinator.update_sequence(AgentRole.COORDINATOR)
                closing_msg, closing_recv = coord_agent.generate_closing(
                    True, final_score, iteration+1, scores, "APPROVED")
                messages.append(DialogueMessage(
                    sender="C", receiver=closing_recv, content=closing_msg, timestep=timestep,
                    metadata={"type": "session_closing", "reason": "APPROVED", "final_score": final_score}))
                approved = True
                break

            elif action == "TERMINATE":
                coordinator.update_sequence(AgentRole.COORDINATOR)
                reason = "MAX_ITERATIONS" if iteration >= self.max_iterations - 1 else "NO_PROGRESS"
                closing_msg, closing_recv = coord_agent.generate_closing(
                    False, final_score, iteration+1, scores, reason)
                messages.append(DialogueMessage(
                    sender="C", receiver=closing_recv, content=closing_msg, timestep=timestep,
                    metadata={"type": "session_closing", "reason": reason, "final_score": final_score}))
                break

            elif action == "COORDINATOR_CHECKIN":
                # C produces visible check-in, then router decides again from C
                coordinator.update_sequence(AgentRole.COORDINATOR)
                checkin_msg, checkin_recv = coord_agent.generate_checkin(score, scores, iteration, task)
                messages.append(DialogueMessage(
                    sender="C", receiver=checkin_recv, content=checkin_msg, timestep=timestep,
                    metadata={"type": "check_in", "score": score}))
                current_agent = AgentRole.COORDINATOR
                timestep += 1

                # After check-in, router decides follow-up from C position
                next_agent2, action2 = coordinator.decide_next_transition(
                    current_agent, iteration, score, self.max_iterations)

                if next_agent2 == AgentRole.TUTOR:
                    hint = tutor.provide_hint(task, student_solution, critique)
                    if hint:
                        messages.append(DialogueMessage(
                            sender="T", receiver="S", content=hint, timestep=timestep,
                            metadata={"type": "hint"}))
                        coordinator.update_sequence(AgentRole.TUTOR)
                        timestep += 1
                    student_solution = student.refine_solution(task, student_solution, critique, hint)
                elif next_agent2 == AgentRole.STUDENT:
                    student_solution = student.refine_solution(task, student_solution, critique)
                elif next_agent2 == AgentRole.COORDINATOR:
                    # Double C -> terminate
                    break
                else:
                    student_solution = student.refine_solution(task, student_solution, critique)

                if not student_solution:
                    break
                messages.append(DialogueMessage(
                    sender="S", receiver="R", content=student_solution, timestep=timestep,
                    metadata={"type": "solution_attempt", "attempt_number": iteration + 2}))
                coordinator.update_sequence(AgentRole.STUDENT)
                current_agent = AgentRole.STUDENT
                timestep += 1

            elif next_agent == AgentRole.TUTOR:
                # T hint -> T->S
                hint = tutor.provide_hint(task, student_solution, critique)
                if not hint:
                    hint = "Think about the key concepts and try again."
                messages.append(DialogueMessage(
                    sender="T", receiver="S", content=hint, timestep=timestep,
                    metadata={"type": "hint"}))
                coordinator.update_sequence(AgentRole.TUTOR)
                current_agent = AgentRole.TUTOR
                timestep += 1

                # S refines -> S->R
                student_solution = student.refine_solution(task, student_solution, critique, hint)
                if not student_solution:
                    break
                messages.append(DialogueMessage(
                    sender="S", receiver="R", content=student_solution, timestep=timestep,
                    metadata={"type": "solution_attempt", "attempt_number": iteration + 2}))
                coordinator.update_sequence(AgentRole.STUDENT)
                current_agent = AgentRole.STUDENT
                timestep += 1

            elif next_agent == AgentRole.STUDENT:
                # S refines directly -> S->R
                student_solution = student.refine_solution(task, student_solution, critique)
                if not student_solution:
                    break
                messages.append(DialogueMessage(
                    sender="S", receiver="R", content=student_solution, timestep=timestep,
                    metadata={"type": "solution_attempt", "attempt_number": iteration + 2}))
                coordinator.update_sequence(AgentRole.STUDENT)
                current_agent = AgentRole.STUDENT
                timestep += 1

            elif next_agent == AgentRole.REVIEWER:
                # R reviews again (student refines first)
                student_solution = student.refine_solution(task, student_solution, critique)
                if not student_solution:
                    break
                messages.append(DialogueMessage(
                    sender="S", receiver="R", content=student_solution, timestep=timestep,
                    metadata={"type": "solution_attempt", "attempt_number": iteration + 2}))
                coordinator.update_sequence(AgentRole.STUDENT)
                current_agent = AgentRole.STUDENT
                timestep += 1

            iteration += 1

        # ======== Build session object ========
        agent_counts = defaultdict(int)
        for m in messages:
            agent_counts[m.sender] += 1

        session = DialogueSession(
            session_id=session_id, subject=subject, level=level, task=task,
            messages=messages, benchmark_score=final_score, success=approved,
            generation_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            metadata={
                "language": lang, "total_iterations": iteration + 1,
                "model": self.model, "student_profile": student_profile,
                "start_pattern": start_decision,
                "pattern": " -> ".join(m.sender for m in messages),
                "motif_sequence": " -> ".join(r.value for r in coordinator.current_sequence),
                "agent_message_counts": dict(agent_counts),
            })
        return session


# =============================================================================
# T-GMA Graph Extraction
# =============================================================================

def extract_tgma_graph(messages: List[Dict], score_history: List[float]) -> Dict:
    nodes = [{"id": i, "agent": m["sender"], "timestep": m.get("timestep", i),
              "type": m.get("metadata", {}).get("type", "unknown")} for i, m in enumerate(messages)]
    edges = [{"source_node": i, "sender": m["sender"], "receiver": m.get("receiver", "?"),
              "timestep": m.get("timestep", i), "type": m.get("metadata", {}).get("type", "unknown")}
             for i, m in enumerate(messages)]
    agent_seq = [m["sender"] for m in messages]

    library = MotifLibrary()
    motif_matches = []
    for motif in library.motifs:
        pat_str = [r.value for r in motif.pattern]
        plen = len(pat_str)
        for start in range(len(agent_seq) - plen + 1):
            if agent_seq[start:start+plen] == pat_str:
                motif_matches.append({
                    "motif_name": motif.name, "pattern": " -> ".join(pat_str),
                    "start_index": start, "end_index": start+plen-1,
                    "z_score": motif.z_score, "success_rate": motif.success_rate})

    agent_counts = defaultdict(int)
    for a in agent_seq:
        agent_counts[a] += 1
    trans_counts = defaultdict(int)
    for i in range(len(agent_seq)-1):
        trans_counts[f"{agent_seq[i]}->{agent_seq[i+1]}"] += 1

    return {
        "agent_sequence": " -> ".join(agent_seq), "nodes": nodes, "edges": edges,
        "motif_matches": motif_matches,
        "metrics": {
            "num_nodes": len(nodes), "num_edges": len(edges), "num_turns": len(messages),
            "agent_distribution": dict(agent_counts), "transition_counts": dict(trans_counts),
            "num_motif_matches": len(motif_matches),
            "unique_motifs_matched": len(set(m["motif_name"] for m in motif_matches)),
            "score_trajectory": score_history,
            "final_score": score_history[-1] if score_history else None,
            "score_improvement": (score_history[-1]-score_history[0]) if len(score_history) >= 2 else 0}}


# =============================================================================
# Input JSON Processing
# =============================================================================

def extract_task_from_input(record: Dict) -> str:
    if "question" in record and record["question"]:
        return record["question"]
    subject = record.get("Subject", "General")
    level = record.get("Education Level", "")
    student_profile = record.get("Student Profile", {})
    learning_content = record.get("Personalized Learning Content/Task", {})
    parts = []
    if student_profile:
        parts.append(f"Student Profile: {json.dumps(student_profile, ensure_ascii=False)}")
    parts.append(f"Based on the student profile, generate 'personalized learning content or tasks' "
                 f"for the student studying {subject} at the {level} level, returning the result in JSON format.")
    if learning_content:
        parts.append(f"\nReference:\n{json.dumps(learning_content, ensure_ascii=False, indent=2)}")
    return "\n".join(parts)


def extract_student_profile(record: Dict) -> Optional[Dict]:
    profile = record.get("Student Profile")
    return profile if isinstance(profile, dict) else None


def load_input_file(input_path: str) -> List[Dict]:
    records = []
    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()
    try:
        data = json.loads(content)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        pass
    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"Warning: Skipping invalid line: {line[:80]}...")
    return records


# =============================================================================
# Processing
# =============================================================================

def process_input_file(input_path: str, output_path: str, models: List[str] = None,
                       lang: str = "en", max_iterations: int = 6, temperature: float = 0.7,
                       gamma: float = 1.0, exploration_rate: float = 0.15,
                       extract_tgma: bool = False, seed: int = None):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    if models is None:
        models = ["gpt-4o-mini"]

    records = load_input_file(input_path)
    if not records:
        print(f"No records found in {input_path}")
        return

    print(f"[T-GMA] Loaded {len(records)} records from {input_path}")
    print(f"[T-GMA] Models: {models}")
    print(f"[T-GMA] Config: gamma={gamma}, exploration={exploration_rate}, max_iter={max_iterations}")
    print(f"[T-GMA] Output: {output_path}")
    print("-" * 60)

    results = []
    pattern_counter = defaultdict(int)

    for idx, record in enumerate(records, 1):
        subject = record.get("Subject", "Unknown")
        level = record.get("Education Level", "Unknown")
        student_profile = extract_student_profile(record)
        task = extract_task_from_input(record)

        print(f"\n[{idx}/{len(records)}] {subject} - {level}")

        for model_name in models:
            generator = DialogueGenerator(
                model=model_name, temperature=temperature,
                max_iterations=max_iterations, gamma=gamma,
                exploration_rate=exploration_rate)

            session = generator.generate_session(
                subject=subject, level=level, task=task,
                student_profile=student_profile, lang=lang)

            if session:
                ac = session.metadata.get("agent_message_counts", {})
                pattern_counter[session.pattern] += 1

                output = {
                    "model": model_name,
                    "dialogue": [m.to_dict() for m in session.messages],
                    "metadata": {
                        "subject": subject, "level": level, "task": task,
                        "start_pattern": session.metadata.get("start_pattern"),
                        "flow_pattern": session.pattern,
                        "motif_sequence": session.metadata.get("motif_sequence"),
                        "final_score": session.benchmark_score,
                        "success": session.success,
                        "total_iterations": session.metadata.get("total_iterations", 0),
                        "generation_time": session.generation_time,
                        "student_name": student_profile.get("Name", "Unknown") if student_profile else "Unknown",
                        "agent_message_counts": ac}}

                if extract_tgma:
                    msg_dicts = [m.to_dict() for m in session.messages]
                    score_hist = [m.metadata.get("score") for m in session.messages if "score" in m.metadata]
                    output["tgma_graph"] = extract_tgma_graph(msg_dicts, score_hist)

                results.append(output)
                print(f"  OK: {session.pattern[:60]}... | score={session.benchmark_score:.2f} "
                      f"C={ac.get('C',0)} T={ac.get('T',0)} S={ac.get('S',0)} R={ac.get('R',0)}")
            else:
                print(f"  FAIL ({model_name})")
            time.sleep(1)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results if len(results) != 1 else results[0], f, ensure_ascii=False, indent=2)

    print(f"\n{'='*60}")
    print(f"[T-GMA] Done! {len(results)} dialogues -> {output_path}")
    print(f"[T-GMA] Unique patterns: {len(pattern_counter)}")
    for pat, cnt in sorted(pattern_counter.items(), key=lambda x: -x[1])[:5]:
        print(f"  {cnt:3d}x  {pat[:80]}...")


# =============================================================================
# Main
# =============================================================================

def main(input_file=None, output_file=None, models=None, lang="en",
         max_iterations=6, temperature=0.7, gamma=1.0, exploration_rate=0.15,
         extract_tgma=False, seed=None):
    output_dir = os.getenv("OUTPUT_DIR", "./data")
    os.makedirs(output_dir, exist_ok=True)
    if not input_file:
        print("Error: --input required")
        return
    if not output_file:
        base = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(output_dir, f"{base}_4agent_motif_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    process_input_file(input_file, output_file, models, lang, max_iterations,
                       temperature, gamma, exploration_rate, extract_tgma, seed)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="T-GMA 4-Agent Dialogue with Motif-Based Routing\n\n"
                    "All 4 agents (T,S,R,C) participate. MotifBasedRouter selects next agent:\n"
                    "P(e_t+1) = exp(gamma * Sim(G_t | {e}, K))\n\n"
                    "When router selects C, Coordinator produces visible messages.\n"
                    "Example: C->T->S->R->C->T->S->R->C",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument("--models", nargs="+", default=["gpt-4o-mini"])
    parser.add_argument("--lang", default="en", choices=["en", "zh"])
    parser.add_argument("--max-iterations", type=int, default=6)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--exploration-rate", type=float, default=0.15)
    parser.add_argument("--extract-tgma", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    main(args.input, args.output, args.models, args.lang, args.max_iterations,
         args.temperature, args.gamma, args.exploration_rate, args.extract_tgma, args.seed)
