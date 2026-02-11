"""
TGMA Response Generation & Rubric-Based Evaluation Pipeline
============================================================

This script performs TWO stages:
  Stage 1 – GENERATE: Uses OpenAI LLM to generate a response for each question
            in questions_test.jsonl, using question metadata (role, scenario,
            subject, difficulty, domain) to craft a context-aware prompt.
  Stage 2 – EVALUATE: Uses OpenAI LLM to score each generated response against
            the matching rubric from rubrics_translated.json (matched via the
            question's scenario field).

Outputs:
  - generated_responses.jsonl  → questions + LLM-generated answers
  - evaluation_results.jsonl   → rubric-based evaluation of each response

Usage:
    export OPENAI_API_KEY="your-api-key-here"
    python generate_and_evaluate.py

    # Run only generation (skip evaluation):
    python generate_and_evaluate.py --stage generate

    # Run only evaluation (requires generated_responses.jsonl):
    python generate_and_evaluate.py --stage evaluate

    # Use a different model:
    python generate_and_evaluate.py --model gpt-4o-mini

    # Custom file paths:
    python generate_and_evaluate.py \
        --questions_file questions_test_1_15.jsonl \
        --rubrics_file rubrics_translated.json \
        --responses_file generated_responses.jsonl \
        --output_file evaluation_results.jsonl
"""

import json
import os
import argparse
import time
import sys
from datetime import datetime

try:
    from openai import OpenAI
except ImportError:
    print("Error: openai package not installed. Run: pip install openai")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA I/O UTILITIES
# ═══════════════════════════════════════════════════════════════════════════════

def load_jsonl(filepath: str) -> list[dict]:
    """Load a JSONL file into a list of dicts."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: list[dict], filepath: str):
    """Save a list of dicts to a JSONL file."""
    with open(filepath, "w", encoding="utf-8") as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"  → Saved {len(data)} records to {filepath}")


def load_json(filepath: str) -> dict:
    """Load a JSON file into a dict."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════════════════
# SCENARIO → RUBRIC MAPPING
# ═══════════════════════════════════════════════════════════════════════════════

def extract_rubric_key(scenario: str) -> str:
    """
    Extract the rubric lookup key from a scenario string.
    Format: 'Parent Category / Sub-Scenario Name'
    The sub-scenario maps directly to rubric keys in rubrics_translated.json.
    """
    if " / " in scenario:
        return scenario.split(" / ", 1)[1].strip()
    return scenario.strip()


def get_rubric(scenario: str, rubrics: dict) -> dict | None:
    """Return the rubric dict for a scenario, or None if not found."""
    key = extract_rubric_key(scenario)
    return rubrics.get(key)


# ═══════════════════════════════════════════════════════════════════════════════
# OPENAI CALL WRAPPER
# ═══════════════════════════════════════════════════════════════════════════════

def call_openai(
    client: OpenAI,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 4000,
    json_mode: bool = False,
    max_retries: int = 3,
) -> str | None:
    """
    Call OpenAI chat completions with retry logic.
    Returns the assistant message content, or None on failure.
    """
    kwargs = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            return content.strip() if content else None
        except Exception as e:
            wait = 2 ** attempt
            print(f"    [Attempt {attempt+1}/{max_retries}] Error: {e}. Retrying in {wait}s...")
            time.sleep(wait)

    print(f"    [FAILED] All {max_retries} attempts exhausted.")
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 1: RESPONSE GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

# ── System prompt for generating answers ──
GENERATION_SYSTEM_PROMPT = """You are an expert educational AI assistant. You will be given a question along with contextual metadata (role, scenario, subject, difficulty level, domain, and question type).

Your task is to generate a high-quality, comprehensive answer to the question that:
1. Fully addresses all parts of the question
2. Is appropriate for the given role and scenario
3. Matches the expected difficulty level
4. Demonstrates deep domain knowledge
5. Uses clear structure and specific examples
6. Is well-organized and professional

Provide your answer directly without any preamble like "Here is my answer:" — just write the substantive response."""


def build_generation_prompt(question_data: dict) -> str:
    """Build the user prompt for response generation."""
    meta = question_data["metadata"]
    return f"""## Context
- **Role**: {meta.get('role', 'N/A')}
- **Scenario**: {meta.get('scenario', 'N/A')}
- **Subject**: {meta.get('subject', 'N/A')}
- **Difficulty**: {meta.get('difficulty', 'N/A')}
- **Domain**: {meta.get('domain', 'N/A')}
- **Question Type**: {meta.get('question_type', 'N/A')}

## Question
{question_data['question']}

Provide a thorough, well-structured response appropriate for the role and scenario described above."""


def run_generation(
    client: OpenAI,
    model: str,
    questions: list[dict],
    output_file: str,
) -> list[dict]:
    """Generate responses for all questions and save to file."""
    print(f"\n{'='*70}")
    print("STAGE 1: RESPONSE GENERATION")
    print(f"{'='*70}")
    print(f"  Model: {model}")
    print(f"  Questions: {len(questions)}")
    print(f"  Output: {output_file}\n")

    results = []
    for idx, q in enumerate(questions, 1):
        item_id = q["item_id"]
        scenario = q["metadata"]["scenario"]
        print(f"  [{idx}/{len(questions)}] Generating | item_id={item_id} | {scenario}")

        user_prompt = build_generation_prompt(q)
        generated_answer = call_openai(
            client=client,
            model=model,
            system_prompt=GENERATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.7,
            max_tokens=4000,
            json_mode=False,
        )

        record = {
            "item_id": item_id,
            "question": q["question"],
            "reference_answer": q.get("answer", ""),
            "generated_answer": generated_answer or "[GENERATION FAILED]",
            "metadata": q["metadata"],
            "generation_model": model,
            "generated_at": datetime.now().isoformat(),
        }
        results.append(record)

        status = "✓" if generated_answer else "✗ FAILED"
        preview = (generated_answer or "")[:100].replace("\n", " ")
        print(f"    {status} | Preview: {preview}...")

        # Rate-limit pause
        time.sleep(1)

    save_jsonl(results, output_file)
    success_count = sum(1 for r in results if r["generated_answer"] != "[GENERATION FAILED]")
    print(f"\n  Generation complete: {success_count}/{len(questions)} succeeded\n")
    return results


# ═══════════════════════════════════════════════════════════════════════════════
# STAGE 2: RUBRIC-BASED EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════

# ── System prompt for evaluation ──
EVALUATION_SYSTEM_PROMPT = """You are an expert educational evaluator with deep knowledge of instructional design, pedagogy, and educational assessment.

Your task is to evaluate a generated response against a specific rubric. You will receive:
- The original question with context
- A reference answer (gold standard)
- The response to evaluate
- The rubric criteria with scoring bands

Evaluate carefully and output ONLY a JSON object in this exact format:
{
    "score": <integer from 1 to 10>,
    "band": "<the matching band label, e.g., '9-10', '7-8', '5-6', '3-4', '1-2'>",
    "justification": "<2-4 sentence explanation referencing specific rubric criteria and how the response meets or falls short>",
    "strengths": ["<specific strength 1>", "<specific strength 2>"],
    "weaknesses": ["<specific weakness 1>", "<specific weakness 2>"],
    "suggestions": ["<improvement suggestion 1>", "<improvement suggestion 2>"]
}

Scoring guidance:
- Be rigorous and fair. Compare against the reference answer to calibrate expectations.
- Match your score to the rubric band descriptions precisely.
- Cite specific evidence from the response to justify your score.
- If the response is clearly incomplete or failed, score 1-2."""


def build_evaluation_prompt(
    question: str,
    reference_answer: str,
    generated_answer: str,
    rubric_en: str,
    metadata: dict,
) -> str:
    """Build the user prompt for evaluation."""
    return f"""## Context
- **Role**: {metadata.get('role', 'N/A')}
- **Scenario**: {metadata.get('scenario', 'N/A')}
- **Subject**: {metadata.get('subject', 'N/A')}
- **Difficulty**: {metadata.get('difficulty', 'N/A')}
- **Domain**: {metadata.get('domain', 'N/A')}

## Rubric Criteria
{rubric_en}

## Question
{question}

## Reference Answer (Gold Standard)
{reference_answer}

## Response to Evaluate
{generated_answer}

---
Evaluate the response above against the rubric. Output ONLY a valid JSON object with: score, band, justification, strengths, weaknesses, suggestions."""


def parse_evaluation_json(raw: str) -> dict:
    """Safely parse evaluation JSON from LLM output, handling markdown fences."""
    if not raw:
        return None
    # Strip markdown code fences if present
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        # Remove first line (```json or ```) and last line (```)
        lines = cleaned.split("\n")
        lines = lines[1:]  # remove opening fence
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return None


def run_evaluation(
    client: OpenAI,
    model: str,
    responses: list[dict],
    rubrics: dict,
    output_file: str,
) -> list[dict]:
    """Evaluate all generated responses against rubrics and save results."""
    print(f"\n{'='*70}")
    print("STAGE 2: RUBRIC-BASED EVALUATION")
    print(f"{'='*70}")
    print(f"  Model: {model}")
    print(f"  Responses: {len(responses)}")
    print(f"  Rubrics: {len(rubrics)} categories")
    print(f"  Output: {output_file}\n")

    results = []
    for idx, resp in enumerate(responses, 1):
        item_id = resp["item_id"]
        scenario = resp["metadata"]["scenario"]
        rubric_key = extract_rubric_key(scenario)

        print(f"  [{idx}/{len(responses)}] Evaluating | item_id={item_id} | rubric='{rubric_key}'")

        # Skip failed generations
        if resp["generated_answer"] == "[GENERATION FAILED]":
            print(f"    ⚠ Skipping — generation had failed.")
            results.append({
                "item_id": item_id,
                "scenario": scenario,
                "rubric_key": rubric_key,
                "metadata": resp["metadata"],
                "evaluation": {
                    "score": None, "band": None,
                    "justification": "Skipped: response generation failed.",
                    "strengths": [], "weaknesses": [], "suggestions": [],
                },
                "error": True,
            })
            continue

        # Find rubric
        rubric = get_rubric(scenario, rubrics)
        if not rubric:
            print(f"    ⚠ No rubric found for '{rubric_key}'. Skipping.")
            results.append({
                "item_id": item_id,
                "scenario": scenario,
                "rubric_key": rubric_key,
                "metadata": resp["metadata"],
                "evaluation": {
                    "score": None, "band": None,
                    "justification": f"Skipped: no rubric found for key '{rubric_key}'.",
                    "strengths": [], "weaknesses": [], "suggestions": [],
                },
                "error": True,
            })
            continue

        rubric_en = rubric["rubric_en"]

        # Call LLM for evaluation
        user_prompt = build_evaluation_prompt(
            question=resp["question"],
            reference_answer=resp.get("reference_answer", ""),
            generated_answer=resp["generated_answer"],
            rubric_en=rubric_en,
            metadata=resp["metadata"],
        )

        raw_eval = call_openai(
            client=client,
            model=model,
            system_prompt=EVALUATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.0,
            max_tokens=2000,
            json_mode=True,
        )

        evaluation = parse_evaluation_json(raw_eval)
        if not evaluation:
            print(f"    ✗ Failed to parse evaluation JSON")
            evaluation = {
                "score": None, "band": None,
                "justification": "Evaluation failed: could not parse LLM output.",
                "raw_output": raw_eval,
                "strengths": [], "weaknesses": [], "suggestions": [],
            }

        record = {
            "item_id": item_id,
            "scenario": scenario,
            "rubric_key": rubric_key,
            "metadata": resp["metadata"],
            "generated_answer_preview": resp["generated_answer"][:300],
            "evaluation": evaluation,
            "generation_model": resp.get("generation_model"),
            "evaluation_model": model,
        }
        results.append(record)

        score = evaluation.get("score", "N/A")
        band = evaluation.get("band", "N/A")
        print(f"    ✓ Score: {score}/10 | Band: {band}")

        # Rate-limit pause
        time.sleep(1)

    save_jsonl(results, output_file)

    # ── Print summary ──
    scored = [r for r in results if r["evaluation"].get("score") is not None]
    print(f"\n  Evaluation complete: {len(scored)}/{len(responses)} scored\n")

    if scored:
        scores = [r["evaluation"]["score"] for r in scored]
        print(f"  ── Summary Statistics ──")
        print(f"  Mean Score : {sum(scores)/len(scores):.2f}")
        print(f"  Min Score  : {min(scores)}")
        print(f"  Max Score  : {max(scores)}")

        # Band distribution
        from collections import Counter
        bands = Counter(r["evaluation"].get("band", "unknown") for r in scored)
        print(f"\n  ── Band Distribution ──")
        for band in sorted(bands.keys()):
            count = bands[band]
            bar = "█" * count
            print(f"  {band:>8s}: {count:>2d} {bar}")

        # Per-scenario breakdown
        from collections import defaultdict
        by_scenario = defaultdict(list)
        for r in scored:
            by_scenario[r["rubric_key"]].append(r["evaluation"]["score"])

        print(f"\n  ── Per-Scenario Average Scores ──")
        for sc in sorted(by_scenario.keys()):
            sc_scores = by_scenario[sc]
            avg = sum(sc_scores) / len(sc_scores)
            print(f"  {sc}")
            print(f"    Count: {len(sc_scores)} | Avg: {avg:.2f} | Scores: {sc_scores}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Generate responses to educational questions and evaluate them using rubrics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run both generation and evaluation:
  python generate_and_evaluate.py

  # Run only generation:
  python generate_and_evaluate.py --stage generate

  # Run only evaluation (needs generated_responses.jsonl):
  python generate_and_evaluate.py --stage evaluate

  # Use a cheaper model:
  python generate_and_evaluate.py --model gpt-4o-mini
        """,
    )
    parser.add_argument(
        "--stage", choices=["both", "generate", "evaluate"], default="both",
        help="Which stage(s) to run (default: both)",
    )
    parser.add_argument("--questions_file", default="questions_test_1_15.jsonl")
    parser.add_argument("--rubrics_file", default="rubrics_translated.json")
    parser.add_argument("--responses_file", default="generated_responses.jsonl",
                        help="Output of generation / input for evaluation")
    parser.add_argument("--output_file", default="evaluation_results.jsonl",
                        help="Final evaluation output")
    parser.add_argument("--model", default="gpt-4o",
                        help="OpenAI model for both generation & evaluation")
    parser.add_argument("--gen_model", default=None,
                        help="Override model for generation only")
    parser.add_argument("--eval_model", default=None,
                        help="Override model for evaluation only")
    args = parser.parse_args()

    gen_model = args.gen_model or args.model
    eval_model = args.eval_model or args.model

    # ── Validate API key ──
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("╔══════════════════════════════════════════════════════════╗")
        print("║  ERROR: OPENAI_API_KEY environment variable not set.    ║")
        print("║  Run: export OPENAI_API_KEY='sk-...'                    ║")
        print("╚══════════════════════════════════════════════════════════╝")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    print(f"\n{'═'*70}")
    print(f"  TGMA Response Generation & Evaluation Pipeline")
    print(f"  Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Stage: {args.stage}")
    print(f"  Generation model: {gen_model}")
    print(f"  Evaluation model: {eval_model}")
    print(f"{'═'*70}")

    # ── STAGE 1: Generate ──
    responses = None
    if args.stage in ("both", "generate"):
        print(f"\nLoading questions from: {args.questions_file}")
        questions = load_jsonl(args.questions_file)
        print(f"  Loaded {len(questions)} questions")

        responses = run_generation(
            client=client,
            model=gen_model,
            questions=questions,
            output_file=args.responses_file,
        )

    # ── STAGE 2: Evaluate ──
    if args.stage in ("both", "evaluate"):
        # Load responses from file if we didn't just generate them
        if responses is None:
            if not os.path.exists(args.responses_file):
                print(f"\n[ERROR] Responses file not found: {args.responses_file}")
                print("  Run with --stage generate first, or --stage both")
                sys.exit(1)
            print(f"\nLoading generated responses from: {args.responses_file}")
            responses = load_jsonl(args.responses_file)
            print(f"  Loaded {len(responses)} responses")

        print(f"\nLoading rubrics from: {args.rubrics_file}")
        rubrics = load_json(args.rubrics_file)
        print(f"  Loaded {len(rubrics)} rubric categories")

        # Verify scenario→rubric mapping
        missing = []
        for resp in responses:
            key = extract_rubric_key(resp["metadata"]["scenario"])
            if key not in rubrics:
                missing.append(key)
        if missing:
            print(f"\n  ⚠ Warning: {len(missing)} scenarios missing rubrics: {set(missing)}")
        else:
            print(f"  ✓ All scenarios have matching rubrics")

        run_evaluation(
            client=client,
            model=eval_model,
            responses=responses,
            rubrics=rubrics,
            output_file=args.output_file,
        )

    print(f"\n{'═'*70}")
    print(f"  Pipeline finished at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'═'*70}\n")


if __name__ == "__main__":
    main()
