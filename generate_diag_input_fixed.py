"""
T-GMA Dialogue Log Generation (Fixed)

Generates multi-turn tutoring dialogue logs between Tutor and Student agents.
Reads from PLS.jsonl and generates clean dialogue sessions.
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field

# OpenAI API setup
try:
    from openai import OpenAI
    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
        base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
    )
except ImportError:
    raise ImportError("openai package not installed. Install with: pip install openai>=1.0.0")


@dataclass
class DialogueMessage:
    """A single message in the dialogue."""
    sender: str  # "T" (Tutor) or "S" (Student)
    receiver: str
    content: str
    timestep: int

    def to_dict(self) -> Dict:
        return {
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content,
            "timestep": self.timestep
        }


@dataclass
class DialogueSession:
    """A complete dialogue session."""
    session_id: str
    subject: str
    level: str
    student_name: str
    task: str
    messages: List[DialogueMessage]
    success: bool
    generation_time: str

    def to_dict(self) -> Dict:
        return {
            "session_id": self.session_id,
            "subject": self.subject,
            "level": self.level,
            "student_name": self.student_name,
            "task": self.task,
            "messages": [m.to_dict() for m in self.messages],
            "success": self.success,
            "generation_time": self.generation_time
        }


class TutorAgent:
    """Tutor Agent - guides student learning."""

    def __init__(self, subject: str, level: str, student_profile: Dict, model: str = "gpt-4o-mini"):
        self.subject = subject
        self.level = level
        self.student_profile = student_profile
        self.model = model
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        profile_text = ""
        if self.student_profile:
            profile_text = f"""
Your student is {self.student_profile.get('Name', 'a student')}, age {self.student_profile.get('Age', 'unknown')}.
- Language proficiency: {self.student_profile.get('Language Proficiency', 'intermediate')}
- Interests: {', '.join(self.student_profile.get('Interests', []))}
- Learning style: {self.student_profile.get('Learning Style', 'varied')}
- Challenges: {self.student_profile.get('Challenges', 'various')}
"""
        return f"""You are an expert tutor teaching {self.subject} at the {self.level} level.
{profile_text}
Your role is to:
1. Present tasks clearly and engagingly
2. Provide helpful hints when students struggle (without giving away answers)
3. Give constructive feedback on student work
4. Encourage and guide the student toward understanding

Keep responses concise and focused (2-4 sentences)."""

    def call_llm(self, prompt: str) -> Optional[str]:
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=512
            )
            if response.choices:
                return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"  ✗ Tutor LLM error: {e}")
        return None

    def introduce_task(self, task_description: str) -> Optional[str]:
        """Introduce the learning task to the student."""
        prompt = f"""Present this learning task to your student in an engaging way:

Task: {task_description}

Provide a clear, friendly introduction that explains what the student should do. Keep it brief (2-3 sentences)."""
        return self.call_llm(prompt)

    def provide_feedback(self, task: str, student_response: str, iteration: int) -> Optional[str]:
        """Provide feedback on student's response."""
        if iteration < 3:
            # Early iterations: hints and guidance
            prompt = f"""The student is working on: {task}

Their response: {student_response}

Provide constructive feedback that:
1. Points out what they did well
2. Gently identifies any issues
3. Gives a helpful hint to guide them further

Keep it encouraging and brief (2-3 sentences)."""
        else:
            # Later iterations: more direct feedback
            prompt = f"""The student is working on: {task}

Their response: {student_response}

Provide clear feedback that:
1. Acknowledges their effort
2. Points out the key insight they need
3. Encourages them to finalize their answer

Be supportive but direct (2-3 sentences)."""
        return self.call_llm(prompt)


class StudentAgent:
    """Student Agent - learns and responds to tasks."""

    def __init__(self, level: str, student_profile: Dict, model: str = "gpt-4o-mini"):
        self.level = level
        self.student_profile = student_profile
        self.model = model
        self.system_prompt = self._build_system_prompt()

    def _build_system_prompt(self) -> str:
        return f"""You are a {self.level} student named {self.student_profile.get('Name', 'Student')}.
Your language proficiency is {self.student_profile.get('Language Proficiency', 'intermediate')}.
You are interested in: {', '.join(self.student_profile.get('Interests', ['learning']))}.
Your learning challenges include: {self.student_profile.get('Challenges', 'various topics')}.

When responding to your tutor:
1. Show your thinking process
2. Ask questions if confused
3. Be honest if you're struggling
4. Build on hints provided by your tutor
5. Respond naturally as a student would

Keep responses conversational and show your reasoning (2-4 sentences)."""

    def call_llm(self, prompt: str) -> Optional[str]:
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_tokens=512
            )
            if response.choices:
                return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"  ✗ Student LLM error: {e}")
        return None

    def initial_attempt(self, task_intro: str) -> Optional[str]:
        """Generate initial response to the task."""
        prompt = f"""Your tutor just presented this task:

{task_intro}

Provide your initial response. Show your thinking process and attempt to solve the task. It's okay if you're not completely sure - just do your best!"""
        return self.call_llm(prompt)

    def respond_to_feedback(self, task_intro: str, previous_attempt: str, feedback: str) -> Optional[str]:
        """Respond to tutor's feedback and improve answer."""
        prompt = f"""Task: {task_intro}

Your previous response: {previous_attempt}

Tutor's feedback: {feedback}

Based on this feedback, provide an improved response. Show how you're thinking about the problem and incorporate the tutor's guidance."""
        return self.call_llm(prompt)


class DialogueGenerator:
    """Generates multi-turn tutor-student dialogues."""

    def __init__(self, model: str = "gpt-4o-mini", max_turns: int = 6):
        self.model = model
        self.max_turns = max_turns

    def generate_session(
        self,
        record: Dict,
        session_id: str
    ) -> Optional[DialogueSession]:
        """Generate a complete dialogue session from a PLS record."""
        
        subject = record.get("Subject", "Unknown")
        level = record.get("Education Level", "Unknown")
        student_profile = record.get("Student Profile", {})
        
        # Extract task from the structured learning content
        task_data = record.get("Personalized Learning Content/Task", {})
        
        # Build a task description from the content
        task_description = self._build_task_from_content(task_data, student_profile)
        
        if not task_description:
            print(f"  ✗ Could not build task description")
            return None

        print(f"  Task: {task_description[:80]}...")

        # Initialize agents
        tutor = TutorAgent(subject, level, student_profile, self.model)
        student = StudentAgent(level, student_profile, self.model)

        messages = []
        timestep = 0

        # Turn 1: Tutor introduces task
        tutor_intro = tutor.introduce_task(task_description)
        if not tutor_intro:
            return None
        
        messages.append(DialogueMessage("T", "S", tutor_intro, timestep))
        timestep += 1

        # Turn 2: Student's initial attempt
        student_response = student.initial_attempt(tutor_intro)
        if not student_response:
            return None
        
        messages.append(DialogueMessage("S", "T", student_response, timestep))
        timestep += 1

        # Subsequent turns: feedback and improvement
        current_student_response = student_response
        for iteration in range(2, self.max_turns):
            # Tutor provides feedback
            feedback = tutor.provide_feedback(task_description, current_student_response, iteration)
            if not feedback:
                break
            
            messages.append(DialogueMessage("T", "S", feedback, timestep))
            timestep += 1

            # Student responds to feedback
            improved_response = student.respond_to_feedback(
                tutor_intro,
                current_student_response,
                feedback
            )
            if not improved_response:
                break
            
            messages.append(DialogueMessage("S", "T", improved_response, timestep))
            timestep += 1
            current_student_response = improved_response

            time.sleep(0.5)  # Rate limiting

        # Determine success (simple heuristic: reached at least 4 turns)
        success = len(messages) >= 4

        return DialogueSession(
            session_id=session_id,
            subject=subject,
            level=level,
            student_name=student_profile.get("Name", "Student"),
            task=task_description,
            messages=messages,
            success=success,
            generation_time=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        )

    def _build_task_from_content(self, task_data: Dict, student_profile: Dict) -> str:
        """Build a specific task from the learning content structure."""
        
        # Try to extract a meaningful task
        one_on_one = task_data.get("One-on-one", {})
        
        # Get exercises or reading materials
        exercises = one_on_one.get("Exercises", [])
        reading = one_on_one.get("Reading Materials", [])
        
        # Build task based on student's challenges and interests
        interests = student_profile.get("Interests", [])
        challenges = student_profile.get("Challenges", "")
        
        task_parts = []
        
        if "pronunciation" in challenges.lower() and exercises:
            # Focus on pronunciation
            task_parts.append(f"Practice pronunciation by reading aloud a short text about {interests[0] if interests else 'Chinese culture'}.")
            task_parts.append("Focus on clear articulation and proper tones.")
        
        if "complex texts" in challenges.lower() and reading:
            # Focus on reading comprehension
            if interests and "folklore" in interests[0].lower():
                task_parts.append(f"Read a short folk tale and explain its main message.")
            else:
                task_parts.append(f"Read a short passage about {interests[0] if interests else 'a topic'} and summarize the key points.")
        
        if not task_parts:
            # Fallback task
            task_parts.append(f"Complete a practice exercise on {student_profile.get('Subject', 'Chinese')} that matches your intermediate level.")
        
        return " ".join(task_parts)


def process_input_file(
    input_path: str,
    output_path: str,
    model: str = "gpt-4o-mini",
    max_turns: int = 6
):
    """Process PLS.jsonl file and generate clean dialogue sessions."""
    
    print(f"\n{'=' * 60}")
    print(f"Reading input: {input_path}")
    print(f"Output will be: {output_path}")
    print(f"Model: {model}, Max turns: {max_turns}")
    print(f"{'=' * 60}\n")

    generator = DialogueGenerator(model=model, max_turns=max_turns)
    results = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                record = json.loads(line.strip())
            except json.JSONDecodeError as e:
                print(f"Line {line_num}: JSON parse error - {e}")
                continue

            subject = record.get("Subject", "Unknown")
            level = record.get("Education Level", "Unknown")
            student_name = record.get("Student Profile", {}).get("Name", "Student")
            
            print(f"[{line_num}] Processing: {subject} - {level} - {student_name}")

            session_id = f"session_{line_num:03d}"
            session = generator.generate_session(record, session_id)

            if session:
                results.append(session.to_dict())
                print(f"  ✓ Generated {len(session.messages)} messages (success: {session.success})")
            else:
                print(f"  ✗ Failed to generate session")

            time.sleep(1)  # Rate limiting between sessions

    # Write all results
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Processing complete!")
    print(f"Generated {len(results)} dialogue sessions")
    print(f"Output saved to: {output_path}")
    print(f"{'=' * 60}\n")


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate clean multi-turn tutor-student dialogues from PLS.jsonl"
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Path to PLS.jsonl input file")
    parser.add_argument("--output", type=str, default=None,
                        help="Path to output JSON file")
    parser.add_argument("--model", type=str, default="gpt-4o-mini",
                        help="Model to use (default: gpt-4o-mini)")
    parser.add_argument("--max-turns", type=int, default=6,
                        help="Maximum dialogue turns (default: 6)")

    args = parser.parse_args()

    # Auto-generate output filename if not provided
    if not args.output:
        base_name = os.path.splitext(os.path.basename(args.input))[0]
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        args.output = f"{base_name}_dialogues_{timestamp}.json"

    process_input_file(
        input_path=args.input,
        output_path=args.output,
        model=args.model,
        max_turns=args.max_turns
    )


if __name__ == "__main__":
    main()
