"""
Evaluation script for TGMA sessions using OpenAI LLM and scenario-based rubrics.

This script:
1. Reads questions from questions_test_1_15.jsonl
2. Reads corresponding session responses from tgma_sessions_1_15.jsonl
3. Maps each question's scenario to the appropriate rubric from rubrics_translated.json
4. Sends each (question, reference_answer, student_response, rubric) to OpenAI for evaluation
5. Outputs evaluation results to a JSONL file

Usage:
    export OPENAI_API_KEY="your-api-key-here"
    python evaluate.py

Optional arguments:
    --questions_file   Path to questions JSONL (default: questions_test_1_15.jsonl)
    --sessions_file    Path to sessions JSONL (default: tgma_sessions_1_15.jsonl)
    --rubrics_file     Path to rubrics JSON (default: rubrics_translated.json)
    --output_file      Path for output JSONL (default: evaluation_results.jsonl)
    --model            OpenAI model name (default: gpt-4o)
"""

import json
import os
import argparse
import time
from openai import OpenAI


# ──────────────────────────────────────────────────────────────────────────────
# 1. DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────

def load_jsonl(filepath: str) -> list[dict]:
    """Load a JSONL file and return a list of dicts."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def load_json(filepath: str) -> dict:
    """Load a JSON file and return a dict."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────────────────────────────────────
# 2. SCENARIO → RUBRIC MAPPING
# ──────────────────────────────────────────────────────────────────────────────

def extract_rubric_key(scenario: str) -> str:
    """
    Extract the rubric key from a scenario string.
    Scenario format: 'Parent Category / Sub-Scenario Name'
    The sub-scenario name maps directly to rubric keys.
    """
    if " / " in scenario:
        return scenario.split(" / ", 1)[1].strip()
    return scenario.strip()


def get_rubric_for_scenario(scenario: str, rubrics: dict) -> dict | None:
    """Return the rubric dict for a given scenario string."""
    key = extract_rubric_key(scenario)
    return rubrics.get(key)


# ──────────────────────────────────────────────────────────────────────────────
# 3. EXTRACT FINAL STUDENT RESPONSE FROM SESSION
# ──────────────────────────────────────────────────────────────────────────────

def extract_final_student_response(session: dict) -> str:
    """
    Extract the last student (S) message from the session's message list,
    which represents the final student response before approval.
    """
    student_messages = [
        m for m in session.get("messages", []) if m.get("sender") == "S"
    ]
    if student_messages:
        return student_messages[-1]["content"]
    return ""


def extract_all_session_messages(session: dict) -> str:
    """
    Format the full conversation transcript for context.
    """
    role_map = {
        "T": "Tutor",
        "S": "Student",
        "R": "Reviewer",
        "C": "Coordinator",
    }
    lines = []
    for m in session.get("messages", []):
        sender = role_map.get(m["sender"], m["sender"])
        msg_type = m.get("metadata", {}).get("type", "")
        lines.append(f"[{sender} | {msg_type}]: {m['content']}")
    return "\n\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────────
# 4. BUILD EVALUATION PROMPT
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert educational evaluator. Your task is to evaluate a student's response to an educational question using a provided rubric.

You must:
1. Carefully read the question, reference answer, rubric criteria, and the student's response (from a tutoring session).
2. Evaluate the student's FINAL response against the rubric criteria.
3. Provide a score (1-10) and a detailed justification.

Output your evaluation in the following JSON format ONLY (no other text):
{
    "score": <integer 1-10>,
    "band": "<score band, e.g., '9-10', '7-8', '5-6', '3-4', '1-2'>",
    "justification": "<detailed explanation of why this score was given, referencing specific rubric criteria>",
    "strengths": ["<strength 1>", "<strength 2>", ...],
    "weaknesses": ["<weakness 1>", "<weakness 2>", ...]
}
"""


def build_evaluation_prompt(
    question: str,
    reference_answer: str,
    student_response: str,
    rubric_en: str,
    scenario: str,
    conversation_transcript: str,
) -> str:
    """Build the user prompt for evaluation."""
    return f"""## Scenario
{scenario}

## Rubric
{rubric_en}

## Question
{question}

## Reference Answer (Gold Standard)
{reference_answer}

## Tutoring Session Conversation
{conversation_transcript}

## Student's Final Response to Evaluate
{student_response}

---
Based on the rubric above, evaluate the student's final response. Consider how well it addresses the question compared to the reference answer. Provide your evaluation as a JSON object with score (1-10), band, justification, strengths, and weaknesses."""


# ──────────────────────────────────────────────────────────────────────────────
# 5. CALL OPENAI API
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_with_openai(
    client: OpenAI,
    model: str,
    question: str,
    reference_answer: str,
    student_response: str,
    rubric_en: str,
    scenario: str,
    conversation_transcript: str,
    max_retries: int = 3,
) -> dict:
    """Send evaluation request to OpenAI and parse the response."""
    user_prompt = build_evaluation_prompt(
        question=question,
        reference_answer=reference_answer,
        student_response=student_response,
        rubric_en=rubric_en,
        scenario=scenario,
        conversation_transcript=conversation_transcript,
    )

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.0,
                max_tokens=2000,
                response_format={"type": "json_object"},
            )

            content = response.choices[0].message.content.strip()
            result = json.loads(content)

            # Validate required fields
            assert "score" in result and isinstance(result["score"], (int, float))
            assert "justification" in result

            return result

        except json.JSONDecodeError as e:
            print(f"  [Attempt {attempt+1}] JSON parse error: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
        except AssertionError:
            print(f"  [Attempt {attempt+1}] Missing required fields in response")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
        except Exception as e:
            print(f"  [Attempt {attempt+1}] API error: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    # Return a failure placeholder if all retries exhausted
    return {
        "score": None,
        "band": None,
        "justification": "Evaluation failed after max retries.",
        "strengths": [],
        "weaknesses": [],
        "error": True,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 6. MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate TGMA sessions using OpenAI and rubrics.")
    parser.add_argument("--questions_file", default="questions_test_1_15.jsonl", help="Path to questions JSONL")
    parser.add_argument("--sessions_file", default="tgma_sessions_1_15.jsonl", help="Path to sessions JSONL")
    parser.add_argument("--rubrics_file", default="rubrics_translated.json", help="Path to rubrics JSON")
    parser.add_argument("--output_file", default="evaluation_results.jsonl", help="Output JSONL path")
    parser.add_argument("--model", default="gpt-4o", help="OpenAI model to use")
    args = parser.parse_args()

    # ── Load data ──
    print(f"Loading questions from: {args.questions_file}")
    questions = load_jsonl(args.questions_file)
    print(f"  Loaded {len(questions)} questions")

    print(f"Loading sessions from: {args.sessions_file}")
    sessions = load_jsonl(args.sessions_file)
    print(f"  Loaded {len(sessions)} sessions")

    print(f"Loading rubrics from: {args.rubrics_file}")
    rubrics = load_json(args.rubrics_file)
    print(f"  Loaded {len(rubrics)} rubric categories")

    # ── Build item_id → session lookup ──
    session_by_item = {s["item_id"]: s for s in sessions}

    # ── Init OpenAI client ──
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("\n[ERROR] OPENAI_API_KEY environment variable is not set.")
        print("Please run: export OPENAI_API_KEY='your-api-key-here'")
        return

    client = OpenAI(api_key=api_key)
    print(f"\nUsing model: {args.model}")
    print(f"Output will be written to: {args.output_file}\n")

    # ── Evaluate each question ──
    results = []
    total = len(questions)

    for idx, q in enumerate(questions, 1):
        item_id = q["item_id"]
        scenario = q["metadata"]["scenario"]
        rubric_key = extract_rubric_key(scenario)

        print(f"[{idx}/{total}] item_id={item_id} | scenario='{scenario}'")

        # Find matching session
        session = session_by_item.get(item_id)
        if not session:
            print(f"  ⚠ No session found for item_id={item_id}. Skipping.")
            continue

        # Find matching rubric
        rubric = get_rubric_for_scenario(scenario, rubrics)
        if not rubric:
            print(f"  ⚠ No rubric found for key='{rubric_key}'. Skipping.")
            continue

        rubric_en = rubric["rubric_en"]

        # Extract student's final response and full conversation
        final_response = extract_final_student_response(session)
        conversation = extract_all_session_messages(session)

        if not final_response:
            print(f"  ⚠ No student response found in session. Skipping.")
            continue

        # Call OpenAI for evaluation
        print(f"  Evaluating with rubric: '{rubric_key}'...")
        evaluation = evaluate_with_openai(
            client=client,
            model=args.model,
            question=q["question"],
            reference_answer=q["answer"],
            student_response=final_response,
            rubric_en=rubric_en,
            scenario=scenario,
            conversation_transcript=conversation,
        )

        # Build result record
        result = {
            "item_id": item_id,
            "session_id": session.get("session_id"),
            "scenario": scenario,
            "rubric_key": rubric_key,
            "metadata": q["metadata"],
            "original_session_score": session.get("final_evaluation", {}).get("score"),
            "original_session_band": session.get("final_evaluation", {}).get("band"),
            "llm_evaluation": evaluation,
            "score_difference": (
                round(evaluation["score"] - session.get("final_evaluation", {}).get("score", 0), 2)
                if evaluation.get("score") is not None
                else None
            ),
        }
        results.append(result)

        llm_score = evaluation.get("score", "N/A")
        orig_score = session.get("final_evaluation", {}).get("score", "N/A")
        print(f"  ✓ LLM Score: {llm_score} | Original Score: {orig_score}")

        # Small delay to respect rate limits
        time.sleep(1)

    # ── Write results ──
    with open(args.output_file, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'='*60}")
    print(f"Evaluation complete! Results written to: {args.output_file}")
    print(f"Total evaluated: {len(results)}/{total}")

    # ── Summary statistics ──
    scored = [r for r in results if r["llm_evaluation"].get("score") is not None]
    if scored:
        llm_scores = [r["llm_evaluation"]["score"] for r in scored]
        orig_scores = [r["original_session_score"] for r in scored if r["original_session_score"] is not None]
        diffs = [r["score_difference"] for r in scored if r["score_difference"] is not None]

        print(f"\n── Summary Statistics ──")
        print(f"LLM Scores   → Mean: {sum(llm_scores)/len(llm_scores):.2f}, "
              f"Min: {min(llm_scores)}, Max: {max(llm_scores)}")
        if orig_scores:
            print(f"Orig Scores  → Mean: {sum(orig_scores)/len(orig_scores):.2f}, "
                  f"Min: {min(orig_scores)}, Max: {max(orig_scores)}")
        if diffs:
            print(f"Score Diff   → Mean: {sum(diffs)/len(diffs):+.2f}, "
                  f"Min: {min(diffs):+.2f}, Max: {max(diffs):+.2f}")

        # Per-scenario breakdown
        print(f"\n── Per-Scenario Breakdown ──")
        from collections import defaultdict
        by_scenario = defaultdict(list)
        for r in scored:
            by_scenario[r["rubric_key"]].append(r)

        for sc in sorted(by_scenario.keys()):
            items = by_scenario[sc]
            avg_llm = sum(r["llm_evaluation"]["score"] for r in items) / len(items)
            avg_orig = sum(
                r["original_session_score"] for r in items if r["original_session_score"]
            ) / max(len([r for r in items if r["original_session_score"]]), 1)
            print(f"  {sc}")
            print(f"    Count: {len(items)} | LLM Avg: {avg_llm:.2f} | Orig Avg: {avg_orig:.2f}")


if __name__ == "__main__":
    main()
