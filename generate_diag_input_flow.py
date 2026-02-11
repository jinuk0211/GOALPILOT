"""
T-GMA Dialogue Log Generation (Revised)

Generates multi-agent tutoring dialogue logs using LLM-powered agents.
Now reads from an input JSON file containing structured education data
(Subject, Education Level, Student Profile, etc.) and generates responses
in the format: {"model": ..., "response": ...}

Compatible with the T-GMA framework for motif mining.
Based on EduBench data generation approach with multi-agent interactions.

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
                # return response.choices[0].message['content'].strip()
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
        """Provide initial guidance when student asks for help before attempting."""
        prompt = f"""A student asks for help before attempting this task:
Task: {task}

Provide initial guidance that:
1. Helps them understand the problem
2. Suggests an approach without solving it
3. Encourages them to try

Keep it brief (2-3 sentences)."""
        return self.generate(prompt)


class StudentAgent(LLMAgent):
    """Student Agent: Primary reasoning entity that generates solutions."""

    def __init__(self, level: str, student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.STUDENT, **kwargs)
        self.level = level
        self.student_profile = student_profile or {}

        capability_map = {
            "Elementary School": "a young student learning basic concepts",
            "Middle School": "a middle school student with foundational knowledge",
            "High School": "a high school student with good analytical skills",
            "Undergraduate": "a university student with solid theoretical background",
            "Master": "a graduate student with advanced knowledge",
            "PhD": "a doctoral candidate with expert-level understanding"
        }
        capability = capability_map.get(level, "a student")

        profile_desc = ""
        if self.student_profile:
            profile_parts = []
            if "Language Proficiency" in self.student_profile:
                profile_parts.append(f"Your language proficiency is {self.student_profile['Language Proficiency']}.")
            if "Interests" in self.student_profile:
                interests = ", ".join(self.student_profile["Interests"]) if isinstance(self.student_profile["Interests"], list) else self.student_profile["Interests"]
                profile_parts.append(f"You are interested in {interests}.")
            if "Challenges" in self.student_profile:
                profile_parts.append(f"You tend to struggle with {self.student_profile['Challenges']}.")
            if "Learning Style" in self.student_profile:
                profile_parts.append(f"You learn best through {self.student_profile['Learning Style']} approaches.")
            profile_desc = "\n".join(profile_parts)

        self.system_prompt = f"""You are {capability}.
{profile_desc}
When solving problems:
1. Show your reasoning step by step
2. Make occasional mistakes that are realistic for your level
3. Be receptive to feedback and hints
4. Ask clarifying questions when genuinely confused

Your responses should feel authentic to a real student at this level."""

    def attempt_solution(self, task: str, tutor_intro: str) -> Optional[str]:
        """Make an initial attempt at solving the task."""
        prompt = f"""Your tutor presented this problem:
{tutor_intro}

The underlying task is: {task}

Provide your solution attempt. Show your thinking process.
If you're unsure about something, it's okay to express that."""
        return self.generate(prompt)

    def attempt_direct(self, task: str) -> Optional[str]:
        """Attempt solution directly without tutor introduction (for direct_attempt pattern)."""
        prompt = f"""You are given this task to solve:
{task}

Provide your solution attempt. Show your thinking process.
If you're unsure about something, it's okay to express that."""
        return self.generate(prompt)

    def ask_for_help(self, task: str) -> Optional[str]:
        """Ask tutor for help before attempting (for seek_guidance pattern)."""
        prompt = f"""You're given this task:
{task}

You feel unsure about how to approach it. Ask your tutor for guidance.
Be specific about what confuses you or what you need help understanding."""
        return self.generate(prompt)

    def attempt_after_guidance(self, task: str, guidance: str) -> Optional[str]:
        """Attempt solution after receiving initial guidance."""
        prompt = f"""Task: {task}

Your tutor provided this guidance:
{guidance}

Now attempt to solve the problem using this guidance.
Show your reasoning step by step."""
        return self.generate(prompt)

    def refine_solution(
        self,
        task: str,
        previous_attempt: str,
        critique: str,
        hint: Optional[str] = None
    ) -> Optional[str]:
        """Refine solution based on feedback."""
        prompt = f"""You're working on: {task}

Your previous attempt: {previous_attempt}

Feedback received: {critique}
"""
        if hint:
            prompt += f"\nYour tutor's hint: {hint}"

        prompt += """

Based on this feedback, provide an improved solution.
Show how you've addressed the issues mentioned."""
        return self.generate(prompt)


class ReviewerAgent(LLMAgent):
    """Reviewer Agent: Quality control that critiques student solutions."""

    def __init__(self, subject: str, level: str, **kwargs):
        super().__init__(AgentRole.REVIEWER, **kwargs)
        self.subject = subject
        self.level = level
        self.system_prompt = f"""You are a strict but fair academic reviewer for {subject} at the {level} level.
Your role is to:
1. Evaluate solution correctness and completeness
2. Identify specific errors or gaps in reasoning
3. Provide constructive critique
4. Decide when a solution meets the required standard

Be specific in your feedback. Don't just say "wrong" - explain what's wrong."""

    def review_solution(self, task: str, solution: str) -> Tuple[bool, float, str]:
        """
        Review a student's solution.

        Returns:
            Tuple of (approved: bool, score: float, critique: str)
        """
        prompt = f"""Review this student solution:

Task: {task}

Student's Solution:
{solution}

Evaluate and respond in this exact JSON format:
{{
    "approved": true/false,
    "score": 0.0-1.0,
    "critique": "your detailed feedback here"
}}

Scoring guide:
- 0.9-1.0: Excellent, fully correct with clear reasoning
- 0.7-0.89: Good, mostly correct with minor issues
- 0.5-0.69: Partial, has the right idea but significant gaps
- 0.3-0.49: Poor, major errors but shows some understanding
- 0.0-0.29: Incorrect, fundamental misunderstanding

Set approved=true only if score >= 0.7"""

        response = self.generate(prompt)

        if response:
            try:
                cleaned = re.sub(r'```(json)?\s*|\s*```', '', response).strip()
                data = json.loads(cleaned)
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
# Response Generation
# =============================================================================

def generate_response_for_record(
    record: Dict,
    generator: DialogueGenerator,
    model_name: str = "gpt-4o",
    lang: str = "en"
) -> Optional[Dict]:
    """Generate response dict in format: {"model": ..., "reasoning": ..., "response": ...}"""
    subject = record.get("Subject", "General")
    level = record.get("Education Level", "General")
    student_profile = extract_student_profile(record)
    task = extract_task_from_input(record)

    print(f"  Task: {task[:100]}...")

    session = generator.generate_session(
        subject=subject,
        level=level,
        task=task,
        student_profile=student_profile,
        lang=lang
    )

    if not session:
        print(f"  ✗ Session generation failed")
        return None

    # Extract final solution
    final_solution = None
    dialogue_summary_parts = []

    for msg in session.messages:
        role_label = {
            "T": "Tutor",
            "S": "Student",
            "R": "Reviewer",
            "C": "Coordinator"
        }.get(msg.sender, msg.sender)

        dialogue_summary_parts.append(f"[{role_label}]: {msg.content}")

        if msg.metadata.get("type") == "solution_attempt":
            final_solution = msg.content

    response_text = final_solution or dialogue_summary_parts[-1] if dialogue_summary_parts else ""

    return {
        "model": model_name,
        "reasoning": None,
        "response": response_text,
        "dialogue_pattern": session.pattern,
        "start_pattern": session.metadata.get("start_pattern", "tutor_leads"),
        "benchmark_score": session.benchmark_score,
        "success": session.success
    }


def process_input_file(
    input_path: str,
    output_path: str,
    models: List[str] = None,
    lang: str = "en",
    max_iterations: int = 6,
    temperature: float = 0.7
):
    """Process input JSON file and generate responses."""
    if models is None:
        models = ["gpt-4o"]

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
        print(f"\n[{idx}/{len(records)}] Processing: {subject} - {level}")

        answers = []

        for model_name in models:
            print(f"  Model: {model_name}")

            generator = DialogueGenerator(
                model=model_name,
                temperature=temperature,
                max_iterations=max_iterations
            )

            response_entry = generate_response_for_record(
                record, generator, model_name=model_name, lang=lang
            )

            if response_entry:
                answers.append(response_entry)
                start_pattern = response_entry.get("start_pattern", "tutor_leads")
                pattern_stats[start_pattern] = pattern_stats.get(start_pattern, 0) + 1
                print(f"  ✓ Response generated (start: {start_pattern}, pattern: {response_entry.get('dialogue_pattern', 'N/A')[:30]}...)")
            else:
                print(f"  ✗ Failed ({model_name})")

            time.sleep(1)

        output_record = dict(record)
        existing_answers = output_record.get("answer", [])
        if isinstance(existing_answers, list):
            existing_answers.extend(answers)
        else:
            existing_answers = answers
        output_record["answer"] = existing_answers

        output_record["Generation Index"] = record.get("Generation Index", idx)
        output_record["Generation Time"] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        results.append(output_record)

    with open(output_path, 'w', encoding='utf-8') as f:
        if len(results) == 1:
            json.dump(results[0], f, ensure_ascii=False, indent=2)
        else:
            json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Processing complete! {len(results)} records written to {output_path}")
    print(f"\nStart Pattern Distribution:")
    for pattern, count in pattern_stats.items():
        print(f"  {pattern}: {count}")


# =============================================================================
# Legacy Batch Processing
# =============================================================================

def generate_task(subject: str, level: str, lang: str = "en") -> Optional[str]:
    """Generate a task/problem for the given subject and level."""
    if lang == "zh":
        prompt = f"""为{level}水平的{subject}课程生成一个具体的学习任务或问题。

要求：
1. 难度适合该学制水平
2. 需要展示推理过程
3. 有明确的正确答案或解决方案

只返回任务描述，不要其他内容。"""
    else:
        prompt = f"""Generate a specific learning task or problem for {subject} at the {level} level.

Requirements:
1. Difficulty appropriate for this educational level
2. Requires demonstration of reasoning process
3. Has a clear correct answer or solution

Return only the task description, nothing else."""

    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=512
        )
        if response.choices:
            return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Task generation failed: {e}")
    return None


def load_subject_list() -> List[Tuple[str, str]]:
    """Return a list of subjects and educational levels."""
    return [
        *[(subj, level) for subj in [
            "Mathematics", "Physics", "Chemistry", "Biology",
            "History", "Geography", "English"
        ] for level in ["Elementary School", "Middle School", "High School"]],
        *[(subj, level) for subj in [
            "Mathematics", "Physics", "Computer Science",
            "Economics", "Psychology"
        ] for level in ["Undergraduate", "Master"]]
    ]


def process_subjects(
    subject_list: List[Tuple[str, str]],
    output_file: str,
    sessions_per_subject: int = 1,
    lang: str = "en"
):
    """Process all subjects and generate dialogue sessions (legacy mode)."""
    generator = DialogueGenerator()
    pattern_stats = {"tutor_leads": 0, "direct_attempt": 0, "seek_guidance": 0}

    with open(output_file, 'a', encoding='utf-8') as outfile:
        for idx, (subject, level) in enumerate(subject_list, 1):
            print(f"\nProcessing [{idx}/{len(subject_list)}] {subject} - {level}")

            for session_num in range(sessions_per_subject):
                task = generate_task(subject, level, lang)
                if not task:
                    print(f"  Failed to generate task for {subject}-{level}")
                    continue

                print(f"  Task: {task[:80]}...")

                session = generator.generate_session(subject, level, task, lang=lang)

                if session:
                    try:
                        outfile.write(json.dumps(session.to_dict(), ensure_ascii=False) + '\n')
                        outfile.flush()
                        start_pattern = session.metadata.get("start_pattern", "tutor_leads")
                        pattern_stats[start_pattern] = pattern_stats.get(start_pattern, 0) + 1
                        print(f"  ✓ Session saved (score: {session.benchmark_score:.2f}, start: {start_pattern})")
                    except Exception as e:
                        print(f"  ✗ File writing failed: {e}")
                else:
                    print(f"  ✗ Session generation failed")

                time.sleep(1)

    print(f"\nStart Pattern Distribution:")
    for pattern, count in pattern_stats.items():
        print(f"  {pattern}: {count}")


def extract_for_tgma(input_file: str, output_file: str):
    """Extract dialogue logs and scores in T-GMA compatible format."""
    dialogue_logs = []
    benchmark_scores = []

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                session = json.loads(line)
                dialogue_logs.append(session['messages'])
                benchmark_scores.append(session['benchmark_score'])
            except json.JSONDecodeError:
                continue

    output_data = {
        "dialogue_logs": dialogue_logs,
        "benchmark_scores": benchmark_scores,
        "total_sessions": len(dialogue_logs)
    }

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"Extracted {len(dialogue_logs)} sessions to {output_file}")
    return dialogue_logs, benchmark_scores


# =============================================================================
# Main Entry Point
# =============================================================================

def main(
    input_file: str = None,
    output_file: str = None,
    models: List[str] = None,
    lang: str = "en",
    num_subjects: int = None,
    sessions_per_subject: int = 1,
    max_iterations: int = 6,
    temperature: float = 0.7
):
    """Main function."""
    output_dir = os.getenv("OUTPUT_DIR", "./data")
    os.makedirs(output_dir, exist_ok=True)
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')

    if input_file:
        if not output_file:
            base_name = os.path.splitext(os.path.basename(input_file))[0]
            output_file = os.path.join(output_dir, f"{base_name}_responses_{current_time}.json")

        process_input_file(
            input_path=input_file,
            output_path=output_file,
            models=models,
            lang=lang,
            max_iterations=max_iterations,
            temperature=temperature
        )
        return

    # Legacy mode
    raw_output_file = os.path.join(output_dir, f"dialogue_sessions_{lang}_{current_time}.jsonl")
    tgma_output_file = os.path.join(output_dir, f"tgma_data_{lang}_{current_time}.json")

    subject_list = load_subject_list()
    if num_subjects:
        subject_list = subject_list[:num_subjects]

    print(f"Generating dialogue logs for {len(subject_list)} subject-level combinations")
    print(f"Sessions per subject: {sessions_per_subject}")
    print(f"Output file: {raw_output_file}")
    print("-" * 50)

    process_subjects(subject_list, raw_output_file, sessions_per_subject, lang)

    print("\nExtracting data for T-GMA...")
    extract_for_tgma(raw_output_file, tgma_output_file)

    print(f"\nProcessing complete!")
    print(f"Raw sessions: {raw_output_file}")
    print(f"T-GMA format: {tgma_output_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate multi-agent dialogue logs for T-GMA with VARIABLE flow patterns.\n"
                    "NEW: Pass --input to read a JSON file and generate responses.\n\n"
                    "Start patterns enabled:\n"
                    "  - tutor_leads:    T → S → R → ...\n"
                    "  - direct_attempt: S → R → ...\n"
                    "  - seek_guidance:  S → T → S → R → ...",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=str, default=None,
                        help="Path to input JSON file")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to output JSON file")
    parser.add_argument("--models", type=str, nargs="+",
                        default=["gpt-4o"],
                        help="Model name(s) to use")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "zh"],
                        help="Language (default: en)")
    parser.add_argument("--num-subjects", type=int, default=None,
                        help="Limit subjects (legacy mode)")
    parser.add_argument("--sessions", type=int, default=1,
                        help="Sessions per subject (legacy mode)")
    parser.add_argument("--max-iterations", type=int, default=6,
                        help="Max dialogue iterations (default: 6)")
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="LLM temperature (default: 0.7)")

    args = parser.parse_args()

    main(
        input_file=args.input,
        output_file=args.output,
        models=args.models,
        lang=args.lang,
        num_subjects=args.num_subjects,
        sessions_per_subject=args.sessions,
        max_iterations=args.max_iterations,
        temperature=args.temperature
    )
