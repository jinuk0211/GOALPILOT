"""
T-GMA Dialogue Log Generation (Fixed)

Generates multi-agent tutoring dialogue logs using LLM-powered agents.
Reads from an input JSON file and generates CLEAN dialogue outputs
with only the multi-turn agent conversations.
"""

import os
import json
import re
import time
from datetime import datetime
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, field, asdict
from enum import Enum
import random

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

    def attempt_solution(self, task_description: str, previous_feedback: str = None) -> Optional[str]:
        """Generate a solution attempt for the given task."""
        prompt = f"Task: {task_description}\n\n"
        if previous_feedback:
            prompt += f"Previous feedback: {previous_feedback}\n\n"
        prompt += "Provide your solution with clear reasoning. Show your work step-by-step."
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
4. Rate the solution quality on a 0-100 scale

Be specific about what's wrong or missing. Focus on learning, not just grades.
Keep feedback concise and clear."""

    def review_solution(self, task: str, solution: str) -> Optional[str]:
        """Review a student's solution and provide feedback."""
        prompt = f"""Task: {task}

Student solution: {solution}

Provide:
1. Score (0-100)
2. What's correct/good
3. What's incorrect or missing
4. Specific suggestions for improvement

Format your response as:
SCORE: [number]
STRENGTHS: [brief points]
ISSUES: [specific problems]
SUGGESTIONS: [actionable next steps]"""
        return self.generate(prompt)

    def parse_review(self, review_text: str) -> Dict[str, Any]:
        """Parse a review into structured components."""
        result = {
            "score": 0,
            "strengths": "",
            "issues": "",
            "suggestions": "",
            "full_text": review_text
        }

        if not review_text:
            return result

        # Extract score
        score_match = re.search(r'SCORE:\s*(\d+)', review_text, re.IGNORECASE)
        if score_match:
            result["score"] = int(score_match.group(1))

        # Extract sections
        strengths_match = re.search(r'STRENGTHS:\s*(.+?)(?=ISSUES:|SUGGESTIONS:|$)', review_text, re.IGNORECASE | re.DOTALL)
        if strengths_match:
            result["strengths"] = strengths_match.group(1).strip()

        issues_match = re.search(r'ISSUES:\s*(.+?)(?=SUGGESTIONS:|$)', review_text, re.IGNORECASE | re.DOTALL)
        if issues_match:
            result["issues"] = issues_match.group(1).strip()

        suggestions_match = re.search(r'SUGGESTIONS:\s*(.+?)$', review_text, re.IGNORECASE | re.DOTALL)
        if suggestions_match:
            result["suggestions"] = suggestions_match.group(1).strip()

        return result


class CoordinatorAgent(LLMAgent):
    """Coordinator Agent: Session orchestration and decision-making."""

    def __init__(self, **kwargs):
        super().__init__(AgentRole.COORDINATOR, **kwargs)
        self.system_prompt = """You are a teaching session coordinator.

Your role is to:
1. Decide when a student's solution is acceptable
2. Determine if more iterations are needed
3. Provide final summary and recommendations

Be objective and fair in your assessments."""

    def should_continue(self, review_score: int, iteration: int, max_iterations: int) -> Tuple[bool, str]:
        """Decide if the session should continue."""
        if iteration >= max_iterations:
            return False, "Maximum iterations reached"
        if review_score >= 80:
            return False, "Solution meets quality threshold"
        if review_score < 40 and iteration >= 3:
            return False, "Insufficient progress after multiple attempts"
        return True, "Continue with feedback"

    def generate_summary(self, session_data: Dict) -> Optional[str]:
        """Generate a summary of the learning session."""
        prompt = f"""Summarize this learning session:

Subject: {session_data.get('subject', 'Unknown')}
Level: {session_data.get('level', 'Unknown')}
Final Score: {session_data.get('final_score', 0)}
Iterations: {session_data.get('iterations', 0)}

Provide a brief summary (2-3 sentences) of:
1. What the student learned
2. Areas for improvement
3. Overall progress"""
        return self.generate(prompt)


# =============================================================================
# Dialogue Generator
# =============================================================================

class DialogueGenerator:
    """Orchestrates the multi-agent dialogue generation."""

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.7,
        max_iterations: int = 6,
        success_threshold: int = 80
    ):
        self.model = model
        self.temperature = temperature
        self.max_iterations = max_iterations
        self.success_threshold = success_threshold

    def generate_session(
        self,
        subject: str,
        level: str,
        task: str,
        student_profile: Dict = None,
        lang: str = "en"
    ) -> Optional[DialogueSession]:
        """Generate a complete dialogue session with all agent interactions."""
        
        # Initialize agents
        tutor = TutorAgent(
            subject, level, student_profile,
            model=self.model, temperature=self.temperature
        )
        student = StudentAgent(
            level, student_profile,
            model=self.model, temperature=self.temperature
        )
        reviewer = ReviewerAgent(
            subject, level,
            model=self.model, temperature=self.temperature
        )
        coordinator = CoordinatorAgent(
            model=self.model, temperature=self.temperature
        )

        messages = []
        timestep = 0

        # Step 1: Tutor introduces the task
        print("    [Step 1] Tutor introduces task...")
        task_intro = tutor.introduce_task(task)
        if not task_intro:
            return None
        
        messages.append(DialogueMessage(
            sender="T", receiver="S", content=task_intro, timestep=timestep,
            metadata={"type": "task_introduction"}
        ))
        timestep += 1

        # Multi-turn dialogue loop
        final_score = 0
        previous_feedback = None
        
        for iteration in range(1, self.max_iterations + 1):
            print(f"    [Iteration {iteration}] Student attempts solution...")
            
            # Step 2: Student attempts solution
            solution = student.attempt_solution(task_intro, previous_feedback)
            if not solution:
                break
            
            messages.append(DialogueMessage(
                sender="S", receiver="R", content=solution, timestep=timestep,
                metadata={"type": "solution_attempt", "iteration": iteration}
            ))
            timestep += 1

            # Step 3: Reviewer evaluates solution
            print(f"    [Iteration {iteration}] Reviewer evaluates...")
            review = reviewer.review_solution(task, solution)
            if not review:
                break
            
            review_data = reviewer.parse_review(review)
            final_score = review_data["score"]
            
            messages.append(DialogueMessage(
                sender="R", receiver="C", content=review, timestep=timestep,
                metadata={"type": "review", "score": final_score, "iteration": iteration}
            ))
            timestep += 1

            # Step 4: Coordinator decides next action
            print(f"    [Iteration {iteration}] Coordinator decides (score: {final_score})...")
            should_continue, reason = coordinator.should_continue(
                final_score, iteration, self.max_iterations
            )
            
            coord_decision = f"Decision: {reason}"
            messages.append(DialogueMessage(
                sender="C", receiver="T", content=coord_decision, timestep=timestep,
                metadata={"type": "coordination", "should_continue": should_continue}
            ))
            timestep += 1

            if not should_continue:
                print(f"    [Done] {reason}")
                break

            # Step 5: Tutor provides hint for next iteration
            print(f"    [Iteration {iteration}] Tutor provides hint...")
            hint = tutor.provide_hint(task, solution, review_data["issues"])
            if not hint:
                break
            
            messages.append(DialogueMessage(
                sender="T", receiver="S", content=hint, timestep=timestep,
                metadata={"type": "hint"}
            ))
            timestep += 1
            
            previous_feedback = f"Reviewer feedback: {review}\nTutor hint: {hint}"

        # Generate session summary
        success = final_score >= self.success_threshold
        session_id = f"{subject}_{level}_{int(time.time())}"
        
        return DialogueSession(
            session_id=session_id,
            subject=subject,
            level=level,
            task=task,
            messages=messages,
            benchmark_score=final_score,
            success=success,
            generation_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            metadata={"student_profile": student_profile, "model": self.model}
        )


# =============================================================================
# Input Processing
# =============================================================================

def load_input_file(filepath: str) -> List[Dict]:
    """Load records from JSON or JSONL file."""
    records = []
    with open(filepath, 'r', encoding='utf-8') as f:
        # Try JSONL first
        content = f.read().strip()
        f.seek(0)
        
        if '\n' in content and not content.startswith('['):
            # JSONL format
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        else:
            # JSON format
            try:
                data = json.loads(content)
                if isinstance(data, list):
                    records = data
                elif isinstance(data, dict):
                    records = [data]
            except json.JSONDecodeError:
                pass
    
    return records


def extract_student_profile(record: Dict) -> Dict:
    """Extract student profile from input record."""
    return record.get("Student Profile", {})


def extract_task_from_input(record: Dict) -> str:
    """Extract or generate task description from input record."""
    # Try to get a task from "Personalized Learning Content/Task"
    plc = record.get("Personalized Learning Content/Task", {})
    
    if plc:
        # Extract a representative task from the structure
        one_on_one = plc.get("One-on-one", {})
        if one_on_one:
            exercises = one_on_one.get("Exercises", [])
            if exercises and len(exercises) > 0:
                ex = exercises[0]
                return f"{ex.get('Type', 'Task')}: {ex.get('Description', 'Complete the exercise')}"
        
        # Try Tiered Teaching
        tiered = plc.get("Tiered Teaching", {})
        if tiered:
            objectives = tiered.get("Objectives", {})
            intermediate = objectives.get("Intermediate", "")
            if intermediate:
                return f"Learning Objective: {intermediate}"
    
    # Fallback: use the question field or construct generic task
    question = record.get("question", "")
    if question:
        return question
    
    # Generic fallback
    subject = record.get("Subject", "the subject")
    level = record.get("Education Level", "this level")
    return f"Complete a learning activity for {subject} at {level}."


def process_input_file(
    input_path: str,
    output_path: str,
    models: List[str] = None,
    lang: str = "en",
    max_iterations: int = 6,
    temperature: float = 0.7
):
    """
    Process an input JSON file and generate CLEAN dialogue outputs.
    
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
            "final_score": 85,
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
                # Create CLEAN output with only dialogue and essential metadata
                clean_output = {
                    "model": model_name,
                    "dialogue": [msg.to_dict() for msg in session.messages],
                    "metadata": {
                        "subject": subject,
                        "level": level,
                        "task": task,
                        "final_score": session.benchmark_score,
                        "success": session.success,
                        "generation_time": session.generation_time,
                        "student_name": student_profile.get("Name", "Unknown")
                    }
                }
                
                results.append(clean_output)
                print(f"  ✓ Dialogue generated (score: {session.benchmark_score:.0f}, {len(session.messages)} messages)")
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
        description="Generate clean multi-agent dialogue logs.",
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
