"""
T-GMA Dialogue Log Generation

Generates multi-agent tutoring dialogue logs using LLM-powered agents.
Compatible with the T-GMA framework for motif mining.

Based on EduBench data generation approach with multi-agent interactions.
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
    import openai
    openai.api_key = os.getenv("OPENAI_API_KEY")
    openai.api_base = os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
except ImportError:
    print("Warning: openai package not installed. Install with: pip install openai")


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
            
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            if response.choices:
                return response.choices[0].message['content'].strip()
            return None
        except Exception as e:
            print(f"LLM API error ({self.role.value}): {e}")
            return None
    
    def generate(self, prompt: str) -> Optional[str]:
        """Generate a response."""
        return self._call_llm(prompt)


class TutorAgent(LLMAgent):
    """Tutor Agent: Domain expert for knowledge injection and guidance."""
    
    def __init__(self, subject: str, level: str, **kwargs):
        super().__init__(AgentRole.TUTOR, **kwargs)
        self.subject = subject
        self.level = level
        self.system_prompt = f"""You are an expert tutor teaching {subject} at the {level} level.
Your role is to:
1. Present problems and tasks clearly
2. Provide hints and scaffolding when students struggle
3. Guide students toward correct understanding without giving away answers directly
4. Adapt your teaching style to the student's level

Be encouraging but maintain academic rigor. Keep responses concise and focused."""
    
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
    
    def __init__(self, level: str, **kwargs):
        super().__init__(AgentRole.STUDENT, **kwargs)
        self.level = level
        # Adjust student capability based on level
        capability_map = {
            "Elementary School": "a young student learning basic concepts",
            "Middle School": "a middle school student with foundational knowledge",
            "High School": "a high school student with good analytical skills",
            "Undergraduate": "a university student with solid theoretical background",
            "Master": "a graduate student with advanced knowledge",
            "PhD": "a doctoral candidate with expert-level understanding"
        }
        capability = capability_map.get(level, "a student")
        
        self.system_prompt = f"""You are {capability}.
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
                # Clean and parse JSON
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
    """Coordinator Agent: Decides on session flow and termination."""
    
    def __init__(self, **kwargs):
        super().__init__(AgentRole.COORDINATOR, **kwargs)
        self.system_prompt = """You are a session coordinator managing a tutoring interaction.
Your role is to:
1. Decide if the session should continue or end
2. Determine who should speak next
3. Ensure productive learning is happening"""
    
    def should_provide_hint(
        self,
        iterations: int,
        last_score: float,
        score_improvement: float
    ) -> bool:
        """Decide if tutor should provide a hint."""
        # Provide hint if:
        # - Multiple failed attempts
        # - Score is low
        # - No improvement
        if iterations >= 2 and last_score < 0.5:
            return True
        if iterations >= 1 and score_improvement <= 0:
            return True
        return False
    
    def should_terminate(
        self,
        iterations: int,
        max_iterations: int,
        approved: bool,
        scores: List[float]
    ) -> Tuple[bool, str]:
        """
        Decide if session should terminate.
        
        Returns:
            Tuple of (should_terminate: bool, reason: str)
        """
        if approved:
            return (True, "APPROVED: Solution meets quality standards")
        
        if iterations >= max_iterations:
            return (True, "MAX_ITERATIONS: Session limit reached")
        
        # Check for no progress
        if len(scores) >= 3:
            recent = scores[-3:]
            if max(recent) - min(recent) < 0.1 and max(recent) < 0.5:
                return (True, "NO_PROGRESS: Student not improving")
        
        return (False, "CONTINUE")


# =============================================================================
# Dialogue Session Generator
# =============================================================================

class DialogueGenerator:
    """Generates multi-agent tutoring dialogue sessions."""
    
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
        lang: str = "en"
    ) -> Optional[DialogueSession]:
        """Generate a complete dialogue session."""
        
        self.session_count += 1
        session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{self.session_count}"
        
        # Initialize agents
        tutor = TutorAgent(subject, level, model=self.model, temperature=self.temperature)
        student = StudentAgent(level, model=self.model, temperature=self.temperature)
        reviewer = ReviewerAgent(subject, level, model=self.model, temperature=self.temperature)
        coordinator = CoordinatorAgent(model=self.model, temperature=self.temperature)
        
        messages: List[DialogueMessage] = []
        timestep = 0
        scores: List[float] = []
        approved = False
        final_score = 0.0
        
        # Step 1: Tutor introduces the task
        tutor_intro = tutor.introduce_task(task)
        if not tutor_intro:
            print(f"Failed to generate tutor introduction for session {session_id}")
            return None
        
        messages.append(DialogueMessage(
            sender=AgentRole.TUTOR.value,
            receiver=AgentRole.STUDENT.value,
            content=tutor_intro,
            timestep=timestep,
            metadata={"type": "task_introduction"}
        ))
        timestep += 1
        
        # Step 2: Student makes initial attempt
        student_solution = student.attempt_solution(task, tutor_intro)
        if not student_solution:
            print(f"Failed to generate student solution for session {session_id}")
            return None
        
        messages.append(DialogueMessage(
            sender=AgentRole.STUDENT.value,
            receiver=AgentRole.REVIEWER.value,
            content=student_solution,
            timestep=timestep,
            metadata={"type": "solution_attempt", "attempt_number": 1}
        ))
        timestep += 1
        
        # Iteration loop
        iteration = 0
        previous_score = 0.0
        
        while iteration < self.max_iterations:
            # Step 3: Reviewer evaluates
            approved, score, critique = reviewer.review_solution(task, student_solution)
            scores.append(score)
            final_score = score
            
            # Determine receiver based on approval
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
                # Add coordinator's final message
                messages.append(DialogueMessage(
                    sender=AgentRole.COORDINATOR.value,
                    receiver=AgentRole.TUTOR.value,
                    content=reason,
                    timestep=timestep,
                    metadata={"type": "termination", "reason": reason}
                ))
                break
            
            # Step 4: Optionally, tutor provides hint
            hint = None
            score_improvement = score - previous_score
            
            if coordinator.should_provide_hint(iteration, score, score_improvement):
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
            
            # Step 5: Student refines solution
            student_solution = student.refine_solution(
                task, student_solution, critique, hint
            )
            
            if not student_solution:
                print(f"Failed to generate refined solution for session {session_id}")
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
                "score_history": scores,
                "model": self.model
            }
        )
        
        return session


# =============================================================================
# Task Generation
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
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.8,
            max_tokens=512
        )
        
        if response.choices:
            return response.choices[0].message['content'].strip()
    except Exception as e:
        print(f"Task generation failed: {e}")
    
    return None


# =============================================================================
# Batch Processing
# =============================================================================

def load_subject_list() -> List[Tuple[str, str]]:
    """Return a list of subjects and educational levels."""
    return [
        # Basic Education
        *[(subj, level) for subj in [
            "Mathematics", "Physics", "Chemistry", "Biology",
            "History", "Geography", "English"
        ] for level in ["Elementary School", "Middle School", "High School"]],
        
        # Higher Education (subset for faster generation)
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
    """Process all subjects and generate dialogue sessions."""
    
    generator = DialogueGenerator()
    
    with open(output_file, 'a', encoding='utf-8') as outfile:
        for idx, (subject, level) in enumerate(subject_list, 1):
            print(f"\nProcessing [{idx}/{len(subject_list)}] {subject} - {level}")
            
            for session_num in range(sessions_per_subject):
                # Generate task
                task = generate_task(subject, level, lang)
                if not task:
                    print(f"  Failed to generate task for {subject}-{level}")
                    continue
                
                print(f"  Task: {task[:80]}...")
                
                # Generate dialogue session
                session = generator.generate_session(subject, level, task, lang)
                
                if session:
                    try:
                        outfile.write(json.dumps(session.to_dict(), ensure_ascii=False) + '\n')
                        outfile.flush()
                        print(f"  ✓ Session saved (score: {session.benchmark_score:.2f}, success: {session.success})")
                    except Exception as e:
                        print(f"  ✗ File writing failed: {e}")
                else:
                    print(f"  ✗ Session generation failed")
                
                # Rate limiting
                time.sleep(1)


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

def main(lang: str = "en", num_subjects: int = None, sessions_per_subject: int = 1):
    """Main function to generate dialogue logs."""
    
    output_dir = os.getenv("OUTPUT_DIR", "./data")
    os.makedirs(output_dir, exist_ok=True)
    
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    raw_output_file = os.path.join(output_dir, f"dialogue_sessions_{lang}_{current_time}.jsonl")
    tgma_output_file = os.path.join(output_dir, f"tgma_data_{lang}_{current_time}.json")
    
    # Get subject list
    subject_list = load_subject_list()
    if num_subjects:
        subject_list = subject_list[:num_subjects]
    
    print(f"Generating dialogue logs for {len(subject_list)} subject-level combinations")
    print(f"Sessions per subject: {sessions_per_subject}")
    print(f"Output file: {raw_output_file}")
    print("-" * 50)
    
    # Generate sessions
    process_subjects(subject_list, raw_output_file, sessions_per_subject, lang)
    
    # Extract for T-GMA
    print("\nExtracting data for T-GMA...")
    extract_for_tgma(raw_output_file, tgma_output_file)
    
    print(f"\nProcessing complete!")
    print(f"Raw sessions: {raw_output_file}")
    print(f"T-GMA format: {tgma_output_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate multi-agent dialogue logs for T-GMA")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "zh"],
                        help="Language for generation (default: en)")
    parser.add_argument("--num-subjects", type=int, default=None,
                        help="Limit number of subjects to process")
    parser.add_argument("--sessions", type=int, default=1,
                        help="Number of sessions per subject (default: 1)")
    
    args = parser.parse_args()
    
    main(lang=args.lang, num_subjects=args.num_subjects, sessions_per_subject=args.sessions)
