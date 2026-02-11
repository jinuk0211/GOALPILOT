"""
T-GMA Dialogue Log Generation with 4-Agent Interaction

Generates multi-agent tutoring dialogue logs using LLM-powered agents.
All FOUR agents (Tutor, Student, Reviewer, Coordinator) participate as
conversational entities that produce visible dialogue messages.

KEY DIFFERENCE FROM ORIGINAL:
- CoordinatorAgent is now a FULL conversational participant
- C sends visible messages: session opening, routing directives, 
  mid-session check-ins, progress summaries, and session closing
- This produces richer motif patterns like: C→T→S→R→C→S→T→S→R→C

Agent Roles:
  T (Tutor)       - Domain expert, presents tasks, gives hints/scaffolding
  S (Student)     - Primary learner, attempts solutions, asks questions
  R (Reviewer)    - Evaluates solutions, provides scored feedback
  C (Coordinator) - Session facilitator, routes conversation, monitors progress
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


# =============================================================================
# Tutor Agent
# =============================================================================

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
        prompt = f"""Present this task to a student in an engaging way:

Task: {task}

Provide:
1. Clear problem statement
2. Any relevant context or background
3. What you expect from the student's solution

Keep it concise (2-4 sentences for the problem, brief context if needed)."""
        return self.generate(prompt)

    def provide_hint(self, task: str, student_attempt: str, critique: str) -> Optional[str]:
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
        prompt = f"""A student has asked for help with this task:

Task: {task}

Provide initial guidance that:
1. Clarifies the task requirements
2. Suggests a starting approach
3. Encourages the student to try

Keep it brief (2-3 sentences) - give direction without solving the problem."""
        return self.generate(prompt)

    def respond_to_coordinator(self, task: str, coordinator_message: str, context: str = "") -> Optional[str]:
        """Respond when the coordinator addresses the tutor directly."""
        prompt = f"""The session coordinator has sent you this message:

Coordinator: {coordinator_message}

Task context: {task}
{f"Session context: {context}" if context else ""}

Respond briefly as the tutor. Acknowledge the coordinator's direction and act accordingly.
Keep it concise (1-3 sentences)."""
        return self.generate(prompt)


# =============================================================================
# Student Agent
# =============================================================================

class StudentAgent(LLMAgent):
    """Student Agent: Primary reasoning entity that generates solutions."""

    def __init__(self, level: str, student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.STUDENT, **kwargs)
        self.level = level
        self.student_profile = student_profile or {}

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
        prompt = f"Task: {task}\n\n"
        if context:
            prompt += f"Context: {context}\n\n"
        prompt += "Provide your solution with clear reasoning. Show your work step-by-step."
        return self.generate(prompt)

    def attempt_direct(self, task: str) -> Optional[str]:
        prompt = f"""You are given this task:

{task}

Attempt to solve it independently. Show your reasoning and approach clearly."""
        return self.generate(prompt)

    def ask_for_help(self, task: str) -> Optional[str]:
        prompt = f"""You've been given this task:

{task}

You're not sure where to start. Ask your tutor for help - what would you say? (Keep it brief, 1-2 sentences)"""
        return self.generate(prompt)

    def attempt_after_guidance(self, task: str, guidance: str) -> Optional[str]:
        prompt = f"""Task: {task}

Your tutor said: {guidance}

Now attempt the solution using this guidance. Show your reasoning."""
        return self.generate(prompt)

    def refine_solution(self, task: str, previous_attempt: str, review: str, hint: str = None) -> Optional[str]:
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

    def respond_to_coordinator(self, coordinator_message: str, task: str, context: str = "") -> Optional[str]:
        """Respond when the coordinator addresses the student directly."""
        prompt = f"""The session coordinator has sent you this message:

Coordinator: {coordinator_message}

Task you're working on: {task}
{f"Context so far: {context}" if context else ""}

Respond briefly as the student. Acknowledge and follow the coordinator's guidance.
Keep it concise (1-2 sentences)."""
        return self.generate(prompt)


# =============================================================================
# Reviewer Agent
# =============================================================================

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
        """Review a student's solution. Returns: (approved, score, critique)"""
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

    def respond_to_coordinator(self, coordinator_message: str, task: str, context: str = "") -> Optional[str]:
        """Respond when the coordinator addresses the reviewer directly."""
        prompt = f"""The session coordinator has sent you this message:

Coordinator: {coordinator_message}

Task context: {task}
{f"Session context: {context}" if context else ""}

Respond briefly as the reviewer. Acknowledge and follow the coordinator's direction.
Keep it concise (1-2 sentences)."""
        return self.generate(prompt)


# =============================================================================
# Coordinator Agent (ENHANCED - Full Conversational Participant)
# =============================================================================

class CoordinatorAgent(LLMAgent):
    """Coordinator Agent: Session facilitator that actively participates in dialogue.

    The Coordinator is now a FULL conversational agent that produces visible
    dialogue messages, enabling true 4-agent interaction patterns like:
      C→T→S→R→C→S→R→C  or  C→S→T→S→R→C→T→S→R→C

    Coordinator responsibilities (all produce dialogue messages):
    1. SESSION OPENING   - Opens the session, sets expectations, assigns roles
    2. ROUTING           - Directs who speaks next with explicit instructions
    3. CHECK-INS         - Mid-session progress checks addressed to specific agents
    4. INTERVENTION      - Steps in when student is stuck or flow needs adjustment
    5. PROGRESS SUMMARY  - Summarizes what has been accomplished after review cycles
    6. SESSION CLOSING   - Wraps up with final assessment and learning takeaways
    """

    def __init__(self, subject: str = "", level: str = "", student_profile: Dict = None, **kwargs):
        super().__init__(AgentRole.COORDINATOR, **kwargs)
        self.subject = subject
        self.level = level
        self.student_profile = student_profile or {}

        profile_info = ""
        if student_profile:
            name = student_profile.get("Name", "the student")
            profile_info = f"\nThe student is {name}."
            if "Learning Style" in student_profile:
                profile_info += f" Learning style: {student_profile['Learning Style']}."
            if "Challenges" in student_profile:
                profile_info += f" Known challenges: {student_profile['Challenges']}."

        self.system_prompt = f"""You are a session coordinator managing a tutoring interaction 
for {subject} at the {level} level.{profile_info}

You are an ACTIVE participant in the dialogue. Your messages are visible to all agents.

Your responsibilities:
1. OPEN sessions - Welcome, set goals, assign initial roles
2. ROUTE conversation - Direct who speaks next and why
3. CHECK IN - Ask targeted questions to monitor progress mid-session
4. INTERVENE - Step in when the student is stuck or the flow needs adjustment
5. SUMMARIZE PROGRESS - After review cycles, recap what was learned
6. CLOSE sessions - Wrap up with final assessment and next steps

Communication style:
- Be concise and directive (2-4 sentences typically)
- Always address a specific agent (T, S, or R) or all agents
- Use encouraging but professional tone
- Focus on facilitating productive learning, not lecturing"""

    # -----------------------------------------------------------------
    # 1. SESSION OPENING: C opens the session
    # -----------------------------------------------------------------
    def open_session(self, task: str, start_pattern: str) -> Tuple[str, str, str]:
        """
        Generate session opening message.
        Returns: (opening_message, receiver, message_type)
        
        The receiver depends on the start_pattern:
        - tutor_leads:    C→T (asks tutor to introduce the task)
        - direct_attempt: C→S (invites student to try directly)
        - seek_guidance:  C→S (invites student to express their needs)
        """
        receiver_map = {
            "tutor_leads": AgentRole.TUTOR.value,
            "direct_attempt": AgentRole.STUDENT.value,
            "seek_guidance": AgentRole.STUDENT.value,
        }
        receiver = receiver_map.get(start_pattern, AgentRole.TUTOR.value)

        prompt = f"""You are opening a tutoring session. The approach is: "{start_pattern}".

Task: {task[:400]}

Generate a brief opening message (2-3 sentences) that:
"""
        if start_pattern == "tutor_leads":
            prompt += """- Welcomes everyone to the session
- Briefly states the learning goal
- Asks the Tutor to introduce and present the task to the Student"""
        elif start_pattern == "direct_attempt":
            prompt += """- Welcomes everyone to the session
- Briefly states the learning goal  
- Encourages the Student to attempt the task independently first
- Mentions the Reviewer will evaluate afterward"""
        elif start_pattern == "seek_guidance":
            prompt += """- Welcomes everyone to the session
- Briefly states the learning goal
- Invites the Student to share what they know or ask questions before starting
- Notes the Tutor is available to help"""

        prompt += "\n\nKeep it concise and professional. Do NOT solve or explain the task itself."

        message = self.generate(prompt)
        if not message:
            # Fallback messages
            fallbacks = {
                "tutor_leads": f"Welcome to today's session on {self.subject}. Tutor, please introduce the task and guide our student through it.",
                "direct_attempt": f"Welcome to today's session on {self.subject}. Student, please go ahead and attempt the task. The Reviewer will provide feedback afterward.",
                "seek_guidance": f"Welcome to today's session on {self.subject}. Student, before we begin, feel free to share your thoughts or ask questions about the task."
            }
            message = fallbacks.get(start_pattern, fallbacks["tutor_leads"])

        return (message, receiver, "session_opening")

    # -----------------------------------------------------------------
    # 2. DECIDE SESSION START (internal logic, no dialogue message)
    # -----------------------------------------------------------------
    def decide_session_start(self, subject: str, level: str, task: str, student_profile: Dict = None) -> str:
        """
        Decide how to start the session. Returns one of:
        "tutor_leads", "direct_attempt", "seek_guidance"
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
3. "seek_guidance" - Student asks for help first (good when topic is challenging)

Respond with ONLY one of: tutor_leads, direct_attempt, seek_guidance"""

        response = self.generate(prompt)

        if response:
            response = response.strip().lower()
            if "direct_attempt" in response:
                return "direct_attempt"
            elif "seek_guidance" in response:
                return "seek_guidance"

        return "tutor_leads"

    # -----------------------------------------------------------------
    # 3. ROUTING: C directs who speaks next
    # -----------------------------------------------------------------
    def route_to_reviewer(self, task: str, student_solution_summary: str) -> str:
        """Generate a routing message directing the Reviewer to evaluate."""
        prompt = f"""The student has submitted a solution for review.

Task: {task[:200]}
Student's approach summary: {student_solution_summary[:200]}

Generate a brief routing message (1-2 sentences) addressed to the Reviewer:
- Ask them to evaluate the student's solution
- Mention any specific aspects to focus on if relevant

Keep it directive and concise."""

        message = self.generate(prompt)
        return message or "Reviewer, please evaluate the student's solution and provide your feedback."

    # -----------------------------------------------------------------
    # 4. MID-SESSION CHECK-IN: C checks progress
    # -----------------------------------------------------------------
    def check_in(
        self,
        iteration: int,
        last_score: float,
        scores: List[float],
        task: str,
        approved: bool
    ) -> Tuple[Optional[str], str, str]:
        """
        Generate a mid-session check-in message after a review cycle.
        Returns: (message, receiver, message_type)
        
        The coordinator checks in to:
        - Acknowledge progress or express concern
        - Direct the next step (hint from tutor, retry by student, etc.)
        """
        if approved:
            return None, "", ""  # Will use close_session instead

        score_trend = "improving" if len(scores) >= 2 and scores[-1] > scores[-2] else \
                      "declining" if len(scores) >= 2 and scores[-1] < scores[-2] else "stable"

        prompt = f"""You are checking in after iteration {iteration + 1} of a tutoring session.

Current score: {last_score:.2f}/1.0 (0.7+ is passing)
Score history: {scores}
Score trend: {score_trend}
Task: {task[:200]}

Generate a brief check-in message (2-3 sentences) that:
- Acknowledges the current progress (or lack of it)
- Decides what should happen next:
  * If score is very low (<0.3) or declining → direct the TUTOR to provide a hint
  * If score is improving but not passing yet → encourage the STUDENT to refine
  * If stuck at similar scores → suggest the TUTOR step in with guidance

Also respond with who you're primarily addressing: "T" (Tutor) or "S" (Student).

Format your response as:
RECEIVER: T or S
MESSAGE: your check-in message"""

        response = self.generate(prompt)

        if response:
            lines = response.strip().split("\n")
            receiver = AgentRole.STUDENT.value
            message = response

            for line in lines:
                if line.strip().upper().startswith("RECEIVER:"):
                    r = line.split(":", 1)[1].strip().upper()
                    if r in ("T", "S", "R"):
                        receiver = r
                if line.strip().upper().startswith("MESSAGE:"):
                    message = line.split(":", 1)[1].strip()

            # If parsing failed, use full response but clean it
            if "RECEIVER:" in message:
                message = message.replace("RECEIVER:", "").replace("MESSAGE:", "").strip()

            return (message, receiver, "check_in")

        # Fallback logic
        if last_score < 0.3 or score_trend == "declining":
            return (
                f"The score is at {last_score:.2f} and the student seems to be struggling. "
                f"Tutor, could you provide a targeted hint to help guide the student?",
                AgentRole.TUTOR.value,
                "check_in"
            )
        else:
            return (
                f"Good effort so far — the score is {last_score:.2f}. "
                f"Student, please review the feedback carefully and try to refine your solution.",
                AgentRole.STUDENT.value,
                "check_in"
            )

    # -----------------------------------------------------------------
    # 5. DECIDE NEXT ACTION (now returns both action + optional message)
    # -----------------------------------------------------------------
    def decide_next_action(
        self,
        iterations: int,
        last_score: float,
        approved: bool,
        scores: List[float]
    ) -> str:
        """
        Decide next action. Returns one of:
        - "STUDENT_REFINE": S refines directly after R feedback
        - "TUTOR_HINT": T provides hint before S retries
        - "TERMINATE": End session
        """
        if approved:
            return "TERMINATE"

        if iterations >= 6:
            return "TERMINATE"

        if len(scores) >= 3:
            recent = scores[-3:]
            if max(recent) - min(recent) < 0.1 and max(recent) < 0.5:
                return "TERMINATE"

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

    # -----------------------------------------------------------------
    # 6. PROGRESS SUMMARY: C summarizes after review cycles
    # -----------------------------------------------------------------
    def summarize_progress(
        self,
        iteration: int,
        scores: List[float],
        approved: bool,
        task: str
    ) -> Optional[str]:
        """Generate a progress summary message addressed to all agents."""
        if iteration < 2 and not approved:
            return None  # Too early for a summary

        prompt = f"""Summarize the progress of this tutoring session so far.

Task: {task[:200]}
Iterations completed: {iteration + 1}
Score history: {scores}
Currently passing: {approved}

Generate a brief progress summary (2-3 sentences) that:
- Notes the score trajectory
- Highlights what's been accomplished
- If not yet passing, identifies the main remaining gap

Address this to all participants. Keep it factual and encouraging."""

        return self.generate(prompt)

    # -----------------------------------------------------------------
    # 7. SESSION CLOSING: C wraps up the session
    # -----------------------------------------------------------------
    def close_session(
        self,
        approved: bool,
        final_score: float,
        total_iterations: int,
        scores: List[float],
        task: str,
        reason: str = ""
    ) -> Tuple[str, str]:
        """
        Generate session closing message.
        Returns: (closing_message, receiver)
        """
        prompt = f"""You are closing a tutoring session.

Task: {task[:200]}
Final score: {final_score:.2f}/1.0
Total iterations: {total_iterations}
Score progression: {scores}
Outcome: {"PASSED - Solution approved" if approved else f"Session ended - {reason}"}

Generate a closing message (3-4 sentences) that:
- States the session outcome clearly
- Summarizes the learning journey (score progression)
- {"Congratulates the student on passing" if approved else "Provides encouragement and suggests next steps for improvement"}
- Thanks all participants

Address this to all agents. Keep it professional and encouraging."""

        message = self.generate(prompt)

        if not message:
            if approved:
                message = (
                    f"Excellent work! The session is complete with a final score of {final_score:.2f}. "
                    f"The student demonstrated strong understanding after {total_iterations} iteration(s). "
                    f"Thank you all for a productive session."
                )
            else:
                message = (
                    f"The session has concluded after {total_iterations} iteration(s) with a score of {final_score:.2f}. "
                    f"While we didn't reach the passing threshold, progress was made. "
                    f"I recommend reviewing the feedback and practicing similar problems. Thank you all."
                )

        # Closing message is broadcast but formally addressed to Tutor (for logging)
        return (message, AgentRole.TUTOR.value)

    # -----------------------------------------------------------------
    # 8. SHOULD TERMINATE (internal logic)
    # -----------------------------------------------------------------
    def should_terminate(
        self,
        iterations: int,
        max_iterations: int,
        approved: bool,
        scores: List[float]
    ) -> Tuple[bool, str]:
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
# Dialogue Session Generator (4-Agent Version)
# =============================================================================

class DialogueGenerator:
    """Generates multi-agent tutoring dialogues with 4 active conversational agents.
    
    All four agents (T, S, R, C) produce visible dialogue messages.
    
    Example flow patterns:
      C→T→S→R→C→T→S→R→C        (tutor_leads with tutor hints)
      C→S→R→C→S→R→C             (direct_attempt, student refines)
      C→S→T→S→R→C→T→S→R→C      (seek_guidance with tutor hints)
    """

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
        Generate a complete 4-agent dialogue session.
        
        The Coordinator (C) now actively participates:
        - Opens the session with a visible message
        - Routes conversation between agents
        - Checks in after review cycles
        - Closes the session with a summary
        """
        self.session_count += 1
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.session_count}"

        # Initialize all 4 agents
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
        reviewer = ReviewerAgent(
            subject, level,
            model=self.model, temperature=self.temperature
        )
        coordinator = CoordinatorAgent(
            subject=subject, level=level,
            student_profile=student_profile,
            model=self.model, temperature=self.temperature
        )

        messages: List[DialogueMessage] = []
        timestep = 0
        scores: List[float] = []
        approved = False
        final_score = 0.0
        student_solution = None

        # =============================================================
        # PHASE 1: Coordinator decides start pattern (internal)
        # =============================================================
        start_decision = coordinator.decide_session_start(
            subject=subject, level=level, task=task,
            student_profile=student_profile
        )
        print(f"    [Start Pattern] {start_decision}")

        # =============================================================
        # PHASE 2: Coordinator OPENS the session (C → T/S)
        # =============================================================
        opening_msg, opening_receiver, opening_type = coordinator.open_session(task, start_decision)

        messages.append(DialogueMessage(
            sender=AgentRole.COORDINATOR.value,
            receiver=opening_receiver,
            content=opening_msg,
            timestep=timestep,
            metadata={"type": opening_type, "start_pattern": start_decision}
        ))
        timestep += 1

        # =============================================================
        # PHASE 3: Initial exchanges based on start pattern
        # =============================================================
        if start_decision == "direct_attempt":
            # C→S already sent. Now S attempts directly → S→R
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
            # C→S already sent. Now S asks T for help → S→T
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

            # T provides guidance → T→S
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

            # S attempts after guidance → S→R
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
            # C→T already sent. Now T introduces task → T→S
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

            # S attempts solution → S→R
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

        # =============================================================
        # PHASE 4: Coordinator routes to Reviewer (C→R)
        # =============================================================
        solution_summary = (student_solution or "")[:200]
        route_msg = coordinator.route_to_reviewer(task, solution_summary)

        messages.append(DialogueMessage(
            sender=AgentRole.COORDINATOR.value,
            receiver=AgentRole.REVIEWER.value,
            content=route_msg,
            timestep=timestep,
            metadata={"type": "routing"}
        ))
        timestep += 1

        # =============================================================
        # PHASE 5: MAIN ITERATION LOOP
        # =============================================================
        iteration = 0

        while iteration < self.max_iterations:
            print(f"    [Iteration {iteration + 1}] Reviewing...")

            # --- R reviews solution → R→C ---
            approved, score, critique = reviewer.review_solution(task, student_solution)
            scores.append(score)
            final_score = score

            messages.append(DialogueMessage(
                sender=AgentRole.REVIEWER.value,
                receiver=AgentRole.COORDINATOR.value,  # R always reports to C
                content=critique,
                timestep=timestep,
                metadata={
                    "type": "review",
                    "approved": approved,
                    "score": score
                }
            ))
            timestep += 1

            # --- Check termination ---
            should_end, reason = coordinator.should_terminate(
                iteration + 1, self.max_iterations, approved, scores
            )

            if should_end:
                print(f"    [Done] {reason} (final score: {final_score:.2f})")

                # C closes the session → C→T (broadcast)
                closing_msg, closing_receiver = coordinator.close_session(
                    approved=approved,
                    final_score=final_score,
                    total_iterations=iteration + 1,
                    scores=scores,
                    task=task,
                    reason=reason
                )

                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=closing_receiver,
                    content=closing_msg,
                    timestep=timestep,
                    metadata={"type": "session_closing", "reason": reason, "final_score": final_score}
                ))
                break

            # --- C checks in and decides next action → C→T or C→S ---
            checkin_msg, checkin_receiver, checkin_type = coordinator.check_in(
                iteration, score, scores, task, approved
            )

            if checkin_msg:
                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=checkin_receiver,
                    content=checkin_msg,
                    timestep=timestep,
                    metadata={"type": checkin_type, "score": score}
                ))
                timestep += 1

            # --- Determine next action based on check-in ---
            next_action = coordinator.decide_next_action(iteration, score, approved, scores)
            print(f"    [Iteration {iteration + 1}] Next action: {next_action}")

            hint = None
            if next_action == "TUTOR_HINT":
                # T provides hint → T→S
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

            # --- S refines solution → S→R ---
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

            # --- Optional: C routes to R again for next cycle ---
            if iteration < self.max_iterations - 1:
                route_msg2 = coordinator.route_to_reviewer(task, (student_solution or "")[:200])
                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=AgentRole.REVIEWER.value,
                    content=route_msg2,
                    timestep=timestep,
                    metadata={"type": "routing"}
                ))
                timestep += 1

            iteration += 1

        # =============================================================
        # Build session object
        # =============================================================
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
                "pattern": " → ".join(m.sender for m in messages),
                "agent_message_counts": {
                    "C": sum(1 for m in messages if m.sender == "C"),
                    "T": sum(1 for m in messages if m.sender == "T"),
                    "S": sum(1 for m in messages if m.sender == "S"),
                    "R": sum(1 for m in messages if m.sender == "R"),
                }
            }
        )

        return session


# =============================================================================
# Input JSON Processing (unchanged)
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
    Process input JSON file and generate CLEAN 4-agent dialogue outputs.

    Output format:
    {
        "model": "gpt-4o-mini",
        "dialogue": [
            {"sender": "C", "receiver": "T", "content": "...", "timestep": 0},
            {"sender": "T", "receiver": "S", "content": "...", "timestep": 1},
            {"sender": "S", "receiver": "R", "content": "...", "timestep": 2},
            {"sender": "R", "receiver": "C", "content": "...", "timestep": 3},
            {"sender": "C", "receiver": "S", "content": "...", "timestep": 4},
            ...
        ],
        "metadata": {
            "subject": "...",
            "level": "...",
            "task": "...",
            "start_pattern": "tutor_leads",
            "flow_pattern": "C → T → S → R → C → ...",
            "final_score": 0.85,
            "success": true,
            "agent_message_counts": {"C": 4, "T": 2, "S": 3, "R": 2}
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
    print(f"Mode: 4-Agent Interaction (C participates in dialogue)")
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
                agent_counts = session.metadata.get("agent_message_counts", {})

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
                        "student_name": student_profile.get("Name", "Unknown") if student_profile else "Unknown",
                        "agent_message_counts": agent_counts
                    }
                }

                results.append(clean_output)
                print(f"  ✓ 4-Agent dialogue generated")
                print(f"    Start: {start_pattern} | Pattern: {session.pattern[:60]}...")
                print(f"    Score: {session.benchmark_score:.2f} | Messages: {len(session.messages)}")
                print(f"    Agent counts: C={agent_counts.get('C',0)} T={agent_counts.get('T',0)} S={agent_counts.get('S',0)} R={agent_counts.get('R',0)}")
            else:
                print(f"  ✗ Failed ({model_name})")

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
        output_file = os.path.join(output_dir, f"{base_name}_4agent_dialogues_{current_time}.json")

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
        description="Generate 4-agent dialogue logs where ALL agents (T, S, R, C) interact.\n\n"
                    "The Coordinator (C) is now a FULL conversational participant:\n"
                    "  - Opens sessions with visible messages\n"
                    "  - Routes conversation between agents\n"
                    "  - Checks in on progress mid-session\n"
                    "  - Closes sessions with summaries\n\n"
                    "Example patterns produced:\n"
                    "  tutor_leads:    C→T→S→C→R→C→T→S→C→R→C\n"
                    "  direct_attempt: C→S→C→R→C→S→C→R→C\n"
                    "  seek_guidance:  C→S→T→S→C→R→C→T→S→C→R→C",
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
