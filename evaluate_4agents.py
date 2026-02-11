import os
import json
import time
from typing import List, Dict, Optional
from openai import OpenAI

# Initialize client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
)

# This prompt evaluates the logic of the multi-agent interaction
AGENT_EVAL_PROMPT = """
You are an expert in Multi-Agent Systems (MAS) and Educational Design.
Evaluate the following multi-agent dialogue session.

### STUDENT PROFILE & TASK:
{task_description}

### DIALOGUE TRACE:
{dialogue_text}

### FINAL SCORE GIVEN BY INTERNAL REVIEWER: {internal_score}

### EVALUATION CRITERIA:
1. **Collaboration Quality (1-5)**: Did the agents (Coordinator, Student, Tutor, Reviewer) actually help each other? Or was the conversation redundant?
2. **Guidance Adherence (1-5)**: If a Tutor (T) provided guidance, did the Student (S) actually incorporate it into the final task?
3. **Internal Review Accuracy (1-5)**: Was the Reviewer's (R) score of {internal_score} justified based on the quality of the final JSON task?
4. **Pedagogical Personalization (1-5)**: How well did the final generated task match the specific profile of the student?

Return a JSON evaluation:
{{
  "collaboration_score": int,
  "guidance_adherence_score": int,
  "reviewer_accuracy_score": int,
  "personalization_score": int,
  "meta_justification": "string",
  "recommended_improvement": "string"
}}
"""

def format_dialogue(dialogue: List[Dict]) -> str:
    """Formats the dialogue list into a readable string for the LLM."""
    lines = []
    for msg in dialogue:
        lines.append(f"[{msg['sender']} -> {msg['receiver']}]: {msg['content'][:500]}...") # Truncate long code blocks
    return "\n".join(lines)

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate Multi-Agent Dialogue Trace")
    parser.add_argument("--input", required=True, help="Path to diag_with_4agent.json")
    parser.add_argument("--output", default="agent_eval_results.json")
    args = parser.parse_args()

    with open(args.input, 'r', encoding='utf-8') as f:
        sessions = json.load(f)

    evaluation_report = []

    for idx, session in enumerate(sessions, 1):
        student_name = session['metadata'].get('student_name', 'Unknown')
        print(f"Evaluating Session {idx}: {student_name}...")

        # Prepare context
        dialogue_text = format_dialogue(session['dialogue'])
        task_desc = session['metadata'].get('task', 'N/A')
        internal_score = session['metadata'].get('final_score', 0)

        # Call LLM for Meta-Evaluation
        try:
            response = client.chat.completions.create(
                model="gpt-4o", # Use a high-reasoning model for meta-eval
                messages=[
                    {"role": "system", "content": "You are a senior system evaluator."},
                    {"role": "user", "content": AGENT_EVAL_PROMPT.format(
                        task_description=task_desc,
                        dialogue_text=dialogue_text,
                        internal_score=internal_score
                    )}
                ],
                response_format={"type": "json_object"},
                temperature=0.3
            )
            
            meta_eval = json.loads(response.choices[0].message.content)
            
            # Attach metadata for final report
            evaluation_report.append({
                "session_index": idx,
                "student": student_name,
                "internal_reviewer_score": internal_score,
                "meta_evaluation": meta_eval
            })
            print(f"  Done. Meta-Score: {meta_eval.get('personalization_score')}/5")

        except Exception as e:
            print(f"  Error evaluating session {idx}: {e}")

        time.sleep(1) # Rate limit protection

    # Save results
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(evaluation_report, f, indent=2, ensure_ascii=False)

    print(f"\nReport generated: {args.output}")

if __name__ == "__main__":
    main()