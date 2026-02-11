"""
T-GMA Dialogue Log Generation with Variable Flow Patterns (Fixed)

Generates multi-agent tutoring dialogue logs using LLM-powered agents.
Reads from an input JSON file and generates CLEAN dialogue outputs.

KEY FEATURE: Variable dialogue flow patterns via CoordinatorAgent.decide_session_start()
- Enables patterns like: T→S→R, S→R, S→T→S→R (not just fixed T→S→R→C)
- Essential for meaningful motif mining
"""

import os
import json
import re
import time
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field
from enum import Enum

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
# Agent Role Definition (matching T-GMA framework)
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
class DialogueSession:
    """A complete dialogue session."""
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
            "session_id": self.session_id,
            "subject": self.subject,
            "level": self.level,
            "task": self.task,
            "messages": [m.to_dict() for m in self.messages],
            "benchmark_score": self.benchmark_score,
            "success": self.success,
            "generation_time": self.generation_time,
            "metadata": self.metadata
        }

    def get_dialogue_log(self) -> List[Dict]:
        """Get dialogue log in T-GMA format."""
        return [m.to_dict() for m in self.messages]
    
    @property
    def pattern(self) -> str:
        """Extract agent interaction pattern."""
        return " → ".join(m.sender for m in self.messages)


# =============================================================================
# LLM-Powered Agents
# =============================================================================

class LLMAgent:
    """Base class for LLM-powered agents."""

    def __init__(
        self,
        role: AgentRole,
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_tokens: int = 1024
    ):
        self.role = role
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = ""

    def _call_llm(self, prompt: str) -> Optional[str]:
        """Call the LLM API."""
        try:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            if response.choices:
                return response.choices[0].message.content.strip()
            return None
        except Exception as e:
            print(f"LLM API error ({self.role.value}): {e}")
            return None

    def generate(self, prompt: str) -> Optional[str]:
        """Generate a response."""
        return self._call_llm(prompt)


class TutorAgent(LLMAgent):
    """Tutor Agent: Domain expert for knowledge injection and guidance."""

    def __init__(self, subject: str, level: str, student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.TUTOR, **kwargs)
        self.subject = subject
        self.level = level
        self.student_profile = student_profile or {}

        profile_context = self._build_profile_context()
        self.system_prompt = f"""You are an expert tutor teaching {subject} at the {level} level.
{profile_context}
Your role is to:
1. Present problems and tasks clearly
2. Provide hints and scaffolding when students struggle
3. Guide students toward correct understanding without giving away answers directly
4. Adapt your teaching style to the student's level and learning preferences

Be encouraging but maintain academic rigor. Keep responses concise and focused."""

    def _build_profile_context(self) -> str:
        """Build context string from student profile."""
        if not self.student_profile:
            return ""
        parts = []
        if "Name" in self.student_profile:
            parts.append(f"Your student is {self.student_profile['Name']}.")
        if "Age" in self.student_profile:
            parts.append(f"Age: {self.student_profile['Age']}.")
        if "Language Proficiency" in self.student_profile:
            parts.append(f"Language proficiency: {self.student_profile['Language Proficiency']}.")
        if "Interests" in self.student_profile:
            interests = ", ".join(self.student_profile["Interests"]) if isinstance(self.student_profile["Interests"], list) else self.student_profile["Interests"]
            parts.append(f"Interests: {interests}.")
        if "Learning Style" in self.student_profile:
            parts.append(f"Learning style: {self.student_profile['Learning Style']}.")
        if "Challenges" in self.student_profile:
            parts.append(f"Challenges: {self.student_profile['Challenges']}.")
        return "\n".join(parts)

    def introduce_task(self, task: str) -> Optional[str]:
        """Introduce a task to the student."""
        prompt = f"""Present this task to a student in an engaging way:

Task: {task}

Provide:
1. Clear problem statement
2. Any relevant context or background
3. What you expect from the student's solution

Keep it concise (2-4 sentences for the problem, brief context if needed)."""
        return self.generate(prompt)

    def provide_hint(self, task: str, student_attempt: str, critique: str) -> Optional[str]:
        """Provide a hint based on student's attempt and reviewer's critique."""
        prompt = f"""The student is working on this task:
Task: {task}

Their attempt: {student_attempt}

The reviewer noted: {critique}

Provide a helpful hint that:
1. Addresses the specific issue without giving the answer
2. Guides the student toward the correct approach
3. Encourages them to try again

Keep the hint brief and focused (2-3 sentences)."""
        return self.generate(prompt)

    def provide_initial_guidance(self, task: str) -> Optional[str]:
        """Provide initial guidance when student seeks help before attempting."""
        prompt = f"""A student has asked for help with this task:

Task: {task}

Provide initial guidance that:
1. Clarifies the task requirements
2. Suggests a starting approach
3. Encourages the student to try

Keep it brief (2-3 sentences) - give direction without solving the problem."""
        return self.generate(prompt)


class StudentAgent(LLMAgent):
    """Student Agent: Primary reasoning entity that generates solutions."""

    def __init__(self, level: str, student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.STUDENT, **kwargs)
        self.level = level
        self.student_profile = student_profile or {}

        # Adjust student capability based on level
        capability_desc = {
            "Elementary School": "a young learner who needs clear explanations and may make simple mistakes",
            "Middle School": "a developing learner who understands basic concepts but may struggle with complex problems",
            "High School": "a competent learner who can handle moderately complex problems with some guidance",
            "Undergraduate": "an advanced learner with solid foundational knowledge",
            "Master": "a graduate-level learner capable of sophisticated reasoning"
        }.get(level, "a learner")

        profile_context = self._build_profile_context()
        self.system_prompt = f"""You are {capability_desc}.
{profile_context}

When solving problems:
1. Show your reasoning step-by-step
2. Ask for clarification if something is unclear
3. Make realistic mistakes occasionally (especially for lower levels)
4. Accept feedback and improve your approach
5. Keep your responses focused and concise

Be engaged and willing to learn."""

    def _build_profile_context(self) -> str:
        """Build context string from student profile."""
        if not self.student_profile:
            return ""
        parts = []
        if "Name" in self.student_profile:
            parts.append(f"Your name is {self.student_profile['Name']}.")
        if "Learning Style" in self.student_profile:
            parts.append(f"You learn best through: {self.student_profile['Learning Style']}.")
        if "Interests" in self.student_profile:
            interests = ", ".join(self.student_profile["Interests"]) if isinstance(self.student_profile["Interests"], list) else self.student_profile["Interests"]
            parts.append(f"You are interested in: {interests}.")
        if "Challenges" in self.student_profile:
            parts.append(f"You sometimes struggle with: {self.student_profile['Challenges']}.")
        return "\n".join(parts)

    def attempt_solution(self, task: str, context: str = None) -> Optional[str]:
        """Generate a solution attempt after receiving task from tutor."""
        prompt = f"Task: {task}\n\n"
        if context:
            prompt += f"Context: {context}\n\n"
        prompt += "Provide your solution with clear reasoning. Show your work step-by-step."
        return self.generate(prompt)

    def attempt_direct(self, task: str) -> Optional[str]:
        """Attempt solution directly without tutor introduction (direct_attempt pattern)."""
        prompt = f"""You are given this task:

{task}

Attempt to solve it independently. Show your reasoning and approach clearly."""
        return self.generate(prompt)

    def ask_for_help(self, task: str) -> Optional[str]:
        """Ask tutor for help before attempting (seek_guidance pattern)."""
        prompt = f"""You've been given this task:

{task}

You're not sure where to start. Ask your tutor for help - what would you say? (Keep it brief, 1-2 sentences)"""
        return self.generate(prompt)

    def attempt_after_guidance(self, task: str, guidance: str) -> Optional[str]:
        """Attempt solution after receiving guidance."""
        prompt = f"""Task: {task}

Your tutor said: {guidance}

Now attempt the solution using this guidance. Show your reasoning."""
        return self.generate(prompt)

    def refine_solution(
        self,
        task: str,
        previous_attempt: str,
        review: str,
        hint: str = None
    ) -> Optional[str]:
        """Refine solution based on feedback."""
        prompt = f"""Task: {task}

Your previous attempt:
{previous_attempt}

Reviewer feedback:
{review}
"""
        if hint:
            prompt += f"\nTutor hint: {hint}\n"
        
        prompt += "\nRevise your solution addressing the feedback. Show your improved reasoning."
        return self.generate(prompt)


class ReviewerAgent(LLMAgent):
    """Reviewer Agent: Quality assurance and feedback provider."""

    def __init__(self, subject: str, level: str, **kwargs):
        super().__init__(AgentRole.REVIEWER, **kwargs)
        self.subject = subject
        self.level = level
        self.system_prompt = f"""You are an educational reviewer for {subject} at the {level} level.

Your role is to:
1. Evaluate student solutions for correctness and completeness
2. Identify specific errors or gaps in understanding
3. Provide constructive, actionable feedback
4. Rate the solution quality

Be specific about what's wrong or missing. Focus on learning, not just grades.
Keep feedback concise and clear."""

    def review_solution(self, task: str, solution: str) -> Tuple[bool, float, str]:
        """Review a student's solution and provide feedback.
        
        Returns: (approved: bool, score: float 0-1, critique: str)
        """
        prompt = f"""Task: {task}

Student solution: {solution}

Provide your evaluation in this EXACT JSON format:
{{
    "approved": true or false (true if score >= 0.7),
    "score": 0.0 to 1.0 (decimal),
    "critique": "Your detailed feedback here"
}}

Guidelines:
- Score 0.7+ means the solution is acceptable (approved: true)
- Score below 0.7 means more work needed (approved: false)
- In critique, explain what's right, what's wrong, and what to improve

Respond with ONLY the JSON, no other text."""
        
        response = self.generate(prompt)
        
        if response:
            try:
                # Clean response
                response = response.strip()
                if response.startswith("```json"):
                    response = response[7:]
                if response.startswith("```"):
                    response = response[3:]
                if response.endswith("```"):
                    response = response[:-3]
                response = response.strip()
                
                data = json.loads(response)
                return (
                    data.get("approved", False),
                    float(data.get("score", 0.0)),
                    data.get("critique", "No critique provided")
                )
            except (json.JSONDecodeError, KeyError, ValueError) as e:
                print(f"Failed to parse reviewer response: {e}")

        return (False, 0.0, "Review failed")


class CoordinatorAgent(LLMAgent):
    """Coordinator Agent: Decides on session flow and termination.
    
    KEY FEATURE: decide_session_start() enables variable dialogue patterns
    for valid motif mining (not artificially constrained to T→S→R→C).
    """

    def __init__(self, **kwargs):
        super().__init__(AgentRole.COORDINATOR, **kwargs)
        self.system_prompt = """You are a session coordinator managing a tutoring interaction.
Your role is to:
1. Decide how to start the session based on context
2. Decide if the session should continue or end
3. Determine who should speak next
4. Ensure productive learning is happening
5. Adapt the interaction flow based on student needs"""

    def decide_session_start(
        self,
        subject: str,
        level: str,
        task: str,
        student_profile: Dict = None
    ) -> str:
        """
        Decide how to start the session based on context.
        
        This enables VARIABLE dialogue patterns essential for motif mining:
        - "tutor_leads": T → S → R → ... (traditional)
        - "direct_attempt": S → R → ... (student self-initiates)
        - "seek_guidance": S → T → S → R → ... (student asks for help first)
        
        Returns one of: "tutor_leads", "direct_attempt", "seek_guidance"
        """
        profile_info = ""
        if student_profile:
            profile_info = f"\nStudent profile: {json.dumps(student_profile, ensure_ascii=False)}"
        
        prompt = f"""Decide how to start this tutoring session.

Subject: {subject}
Level: {level}
Task: {task[:300]}...{profile_info}

Consider:
- Task complexity and difficulty for this level
- Whether the student might benefit from guidance first
- Whether the student should try independently first
- Student's learning style and challenges (if profile provided)

Choose ONE approach:
1. "tutor_leads" - Tutor introduces the task first (good for complex/new topics)
2. "direct_attempt" - Student attempts directly (good for practice/review/confident students)
3. "seek_guidance" - Student asks for help first (good when topic is challenging or student has low confidence)

Respond with ONLY one of: tutor_leads, direct_attempt, seek_guidance"""

        response = self.generate(prompt)
        
        if response:
            response = response.strip().lower()
            if "direct_attempt" in response:
                return "direct_attempt"
            elif "seek_guidance" in response:
                return "seek_guidance"
        
        return "tutor_leads"  # Default

    def decide_next_action(
        self,
        iterations: int,
        last_score: float,
        approved: bool,
        scores: List[float]
    ) -> str:
        """
        Decide next action using LLM for natural variation.
        
        Returns one of:
        - "STUDENT_REFINE": S refines directly after R feedback
        - "TUTOR_HINT": T provides hint before S retries
        - "TERMINATE": End session
        """
        if approved:
            return "TERMINATE"
        
        if iterations >= 6:
            return "TERMINATE"
        
        # Check for no progress
        if len(scores) >= 3:
            recent = scores[-3:]
            if max(recent) - min(recent) < 0.1 and max(recent) < 0.5:
                return "TERMINATE"
        
        # Use LLM for natural decision
        prompt = f"""A student is working on a problem. Decide what should happen next.

Current situation:
- Iteration: {iterations + 1}
- Last score: {last_score:.2f} (0-1 scale, 0.7+ is passing)
- Score history: {scores}

Options:
1. "STUDENT_REFINE" - Let student try again with just the reviewer's feedback
2. "TUTOR_HINT" - Have tutor provide a hint first

Consider:
- If score is very low (<0.3), student likely needs tutor help
- If score is improving, student might just need another attempt
- If stuck at same score, tutor intervention might help

Respond with ONLY one of: STUDENT_REFINE, TUTOR_HINT"""

        response = self.generate(prompt)
        
        if response:
            response = response.strip().upper()
            if "TUTOR_HINT" in response:
                return "TUTOR_HINT"
        
        return "STUDENT_REFINE"

    def should_terminate(
        self,
        iterations: int,
        max_iterations: int,
        approved: bool,
        scores: List[float]
    ) -> Tuple[bool, str]:
        """Decide if session should terminate."""
        if approved:
            return (True, "APPROVED: Solution meets quality standards")

        if iterations >= max_iterations:
            return (True, "MAX_ITERATIONS: Session limit reached")

        if len(scores) >= 3:
            recent = scores[-3:]
            if max(recent) - min(recent) < 0.1 and max(recent) < 0.5:
                return (True, "NO_PROGRESS: Student not improving")

        return (False, "CONTINUE")


# =============================================================================
# Dialogue Session Generator
# =============================================================================

class DialogueGenerator:
    """Generates multi-agent tutoring dialogue sessions with VARIABLE patterns."""

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_iterations: int = 6
    ):
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.session_count = 0

    def generate_session(
        self,
        subject: str,
        level: str,
        task: str,
        student_profile: Dict = None,
        lang: str = "en"
    ) -> Optional[DialogueSession]:
        """
        Generate a complete dialogue session with VARIABLE flow patterns.
        
        Patterns enabled by decide_session_start():
        - tutor_leads:    T → S → R → ... (traditional)
        - direct_attempt: S → R → ... (self-directed)
        - seek_guidance:  S → T → S → R → ... (help-seeking)
        
        This variability is essential for meaningful motif mining.
        """

        self.session_count += 1
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.session_count}"

        # Initialize agents with student profile
        tutor = TutorAgent(
            subject, level,
            student_profile=student_profile,
            model=self.model, temperature=self.temperature
        )
        student = StudentAgent(
            level,
            student_profile=student_profile,
            model=self.model, temperature=self.temperature
        )
        reviewer = ReviewerAgent(subject, level, model=self.model, temperature=self.temperature)
        coordinator = CoordinatorAgent(model=self.model, temperature=self.temperature)

        messages: List[DialogueMessage] = []
        timestep = 0
        scores: List[float] = []
        approved = False
        final_score = 0.0
        student_solution = None

        # =====================================================
        # VARIABLE STARTING PATTERN (key for motif mining)
        # =====================================================
        start_decision = coordinator.decide_session_start(
            subject=subject,
            level=level,
            task=task,
            student_profile=student_profile
        )
        
        print(f"    [Start Pattern] {start_decision}")

        if start_decision == "direct_attempt":
            # Pattern: S → R (student self-initiates)
            student_solution = student.attempt_direct(task)
            if not student_solution:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_solution,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1, "start_pattern": "direct_attempt"}
            ))
            timestep += 1

        elif start_decision == "seek_guidance":
            # Pattern: S → T → S (student asks for help first)
            help_request = student.ask_for_help(task)
            if help_request:
                messages.append(DialogueMessage(
                    sender=AgentRole.STUDENT.value,
                    receiver=AgentRole.TUTOR.value,
                    content=help_request,
                    timestep=timestep,
                    metadata={"type": "help_request", "start_pattern": "seek_guidance"}
                ))
                timestep += 1
            
            # Tutor provides guidance
            tutor_guidance = tutor.provide_initial_guidance(task)
            if not tutor_guidance:
                tutor_guidance = tutor.introduce_task(task)
            if not tutor_guidance:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.TUTOR.value,
                receiver=AgentRole.STUDENT.value,
                content=tutor_guidance,
                timestep=timestep,
                metadata={"type": "initial_guidance"}
            ))
            timestep += 1
            
            # Student attempts after guidance
            student_solution = student.attempt_after_guidance(task, tutor_guidance)
            if not student_solution:
                return None
            
            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_solution,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}
            ))
            timestep += 1

        else:  # tutor_leads (default)
            # Pattern: T → S (traditional)
            tutor_intro = tutor.introduce_task(task)
            if not tutor_intro:
                return None

            messages.append(DialogueMessage(
                sender=AgentRole.TUTOR.value,
                receiver=AgentRole.STUDENT.value,
                content=tutor_intro,
                timestep=timestep,
                metadata={"type": "task_introduction", "start_pattern": "tutor_leads"}
            ))
            timestep += 1

            student_solution = student.attempt_solution(task, tutor_intro)
            if not student_solution:
                return None

            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_solution,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": 1}
            ))
            timestep += 1

        # =====================================================
        # MAIN ITERATION LOOP
        # =====================================================
        iteration = 0
        previous_score = 0.0

        while iteration < self.max_iterations:
            print(f"    [Iteration {iteration + 1}] Reviewing...")
            
            # Reviewer evaluates
            approved, score, critique = reviewer.review_solution(task, student_solution)
            scores.append(score)
            final_score = score

            review_receiver = AgentRole.COORDINATOR.value if approved else AgentRole.STUDENT.value

            messages.append(DialogueMessage(
                sender=AgentRole.REVIEWER.value,
                receiver=review_receiver,
                content=critique,
                timestep=timestep,
                metadata={
                    "type": "review",
                    "approved": approved,
                    "score": score
                }
            ))
            timestep += 1

            # Check termination
            should_end, reason = coordinator.should_terminate(
                iteration + 1, self.max_iterations, approved, scores
            )

            if should_end:
                print(f"    [Done] {reason} (final score: {final_score:.2f})")
                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=AgentRole.TUTOR.value,
                    content=reason,
                    timestep=timestep,
                    metadata={"type": "termination", "reason": reason}
                ))
                break

            # Coordinator decides next action (creates pattern variation)
            next_action = coordinator.decide_next_action(iteration, score, approved, scores)
            print(f"    [Iteration {iteration + 1}] Next action: {next_action}")

            hint = None
            if next_action == "TUTOR_HINT":
                hint = tutor.provide_hint(task, student_solution, critique)
                if hint:
                    messages.append(DialogueMessage(
                        sender=AgentRole.TUTOR.value,
                        receiver=AgentRole.STUDENT.value,
                        content=hint,
                        timestep=timestep,
                        metadata={"type": "hint"}
                    ))
                    timestep += 1

            # Student refines solution
            student_solution = student.refine_solution(
                task, student_solution, critique, hint
            )

            if not student_solution:
                break

            messages.append(DialogueMessage(
                sender=AgentRole.STUDENT.value,
                receiver=AgentRole.REVIEWER.value,
                content=student_solution,
                timestep=timestep,
                metadata={"type": "solution_attempt", "attempt_number": iteration + 2}
            ))
            timestep += 1

            previous_score = score
            iteration += 1

        # Create session object
        session = DialogueSession(
            session_id=session_id,
            subject=subject,
            level=level,
            task=task,
            messages=messages,
            benchmark_score=final_score,
            success=approved,
            generation_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            metadata={
                "language": lang,
                "total_iterations": iteration + 1,
                "model": self.model,
                "student_profile": student_profile,
                "start_pattern": start_decision,
                "pattern": " → ".join(m.sender for m in messages)
            }
        )

        return session


# =============================================================================
# Input JSON Processing
# =============================================================================

def extract_task_from_input(record: Dict) -> str:
    """Extract or build a task/question from an input JSON record."""
    if "question" in record and record["question"]:
        return record["question"]

    subject = record.get("Subject", "General")
    level = record.get("Education Level", "")
    student_profile = record.get("Student Profile", {})
    learning_content = record.get("Personalized Learning Content/Task", {})

    parts = []
    if student_profile:
        parts.append(f"Student Profile: {json.dumps(student_profile, ensure_ascii=False)}")
    parts.append(
        f"Based on the student profile, generate 'personalized learning content or tasks' "
        f"for the student studying {subject} at the {level} level, "
        f"returning the result in JSON format."
    )

    if learning_content:
        parts.append(f"\nReference learning content structure:\n{json.dumps(learning_content, ensure_ascii=False, indent=2)}")

    return "\n".join(parts)


def extract_student_profile(record: Dict) -> Optional[Dict]:
    """Extract student profile from input record."""
    profile = record.get("Student Profile")
    if isinstance(profile, dict):
        return profile
    return None


def load_input_file(input_path: str) -> List[Dict]:
    """Load input JSON file (single object, array, or JSONL)."""
    records = []

    with open(input_path, 'r', encoding='utf-8') as f:
        content = f.read().strip()

    try:
        data = json.loads(content)
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            records = [data]
        return records
    except json.JSONDecodeError:
        pass

    for line in content.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"Warning: Skipping invalid JSON line: {line[:80]}...")

    return records


# =============================================================================
# Clean Output Generation
# =============================================================================

def process_input_file(
    input_path: str,
    output_path: str,
    models: List[str] = None,
    lang: str = "en",
    max_iterations: int = 6,
    temperature: float = 0.7
):
    """
    Process input JSON file and generate CLEAN dialogue outputs.
    
    Output format:
    {
        "model": "gpt-4o-mini",
        "dialogue": [
            {"sender": "T", "receiver": "S", "content": "...", "timestep": 0},
            {"sender": "S", "receiver": "R", "content": "...", "timestep": 1},
            ...
        ],
        "metadata": {
            "subject": "...",
            "level": "...",
            "task": "...",
            "start_pattern": "tutor_leads",
            "flow_pattern": "T → S → R → ...",
            "final_score": 0.85,
            "success": true
        }
    }
    """
    if models is None:
        models = ["gpt-4o-mini"]

    records = load_input_file(input_path)
    if not records:
        print(f"No records found in {input_path}")
        return

    print(f"Loaded {len(records)} records from {input_path}")
    print(f"Models: {models}")
    print(f"Output: {output_path}")
    print("-" * 60)

    results = []
    pattern_stats = {"tutor_leads": 0, "direct_attempt": 0, "seek_guidance": 0}

    for idx, record in enumerate(records, 1):
        subject = record.get("Subject", "Unknown")
        level = record.get("Education Level", "Unknown")
        student_profile = extract_student_profile(record)
        task = extract_task_from_input(record)
        
        print(f"\n[{idx}/{len(records)}] Processing: {subject} - {level}")
        print(f"  Task: {task[:100]}...")

        for model_name in models:
            print(f"  Model: {model_name}")

            generator = DialogueGenerator(
                model=model_name,
                temperature=temperature,
                max_iterations=max_iterations
            )

            session = generator.generate_session(
                subject=subject,
                level=level,
                task=task,
                student_profile=student_profile,
                lang=lang
            )

            if session:
                start_pattern = session.metadata.get("start_pattern", "tutor_leads")
                pattern_stats[start_pattern] = pattern_stats.get(start_pattern, 0) + 1
                
                # Create CLEAN output with only dialogue and essential metadata
                clean_output = {
                    "model": model_name,
                    "dialogue": [msg.to_dict() for msg in session.messages],
                    "metadata": {
                        "subject": subject,
                        "level": level,
                        "task": task,
                        "start_pattern": start_pattern,
                        "flow_pattern": session.pattern,
                        "final_score": session.benchmark_score,
                        "success": session.success,
                        "total_iterations": session.metadata.get("total_iterations", 0),
                        "generation_time": session.generation_time,
                        "student_name": student_profile.get("Name", "Unknown") if student_profile else "Unknown"
                    }
                }
                
                results.append(clean_output)
                print(f"  ✓ Dialogue generated (start: {start_pattern}, pattern: {session.pattern[:50]}..., score: {session.benchmark_score:.2f}, {len(session.messages)} messages)")
            else:
                print(f"  ✗ Failed ({model_name})")

            # Rate limiting between models
            time.sleep(1)

    # Write output
    with open(output_path, 'w', encoding='utf-8') as f:
        if len(results) == 1:
            json.dump(results[0], f, ensure_ascii=False, indent=2)
        else:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Processing complete! {len(results)} dialogues written to {output_path}")
    print(f"\nStart Pattern Distribution:")
    for pattern, count in pattern_stats.items():
        print(f"  {pattern}: {count}")


# =============================================================================
# Main Entry Point
# =============================================================================

def main(
    input_file: str = None,
    output_file: str = None,
    models: List[str] = None,
    lang: str = "en",
    max_iterations: int = 6,
    temperature: float = 0.7
):
    """Main function."""
    output_dir = os.getenv("OUTPUT_DIR", "./data")
    os.makedirs(output_dir, exist_ok=True)
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')

    if not input_file:
        print("Error: --input file is required")
        return

    if not output_file:
        base_name = os.path.splitext(os.path.basename(input_file))[0]
        output_file = os.path.join(output_dir, f"{base_name}_dialogues_{current_time}.json")

    process_input_file(
        input_path=input_file,
        output_path=output_file,
        models=models,
        lang=lang,
        max_iterations=max_iterations,
        temperature=temperature
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate clean multi-agent dialogue logs with VARIABLE flow patterns.\n\n"
                    "Start patterns enabled:\n"
                    "  - tutor_leads:    T → S → R → ...\n"
                    "  - direct_attempt: S → R → ...\n"
                    "  - seek_guidance:  S → T → S → R → ...",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to input JSON/JSONL file")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to output JSON file (auto-generated if not specified)")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["gpt-4o-mini"],
                        help="Model name(s) to use for generation")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "zh"],
                        help="Language for generation")
    parser.add_argument("--max-iterations", type=int, default=6,
                        help="Max dialogue iterations per session")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="LLM temperature")

    args = parser.parse_args()

    main(
        input_file=args.input,
        output_file=args.output,
        models=args.models,
        lang=args.lang,
        max_iterations=args.max_iterations,
        temperature=args.temperature
    )
