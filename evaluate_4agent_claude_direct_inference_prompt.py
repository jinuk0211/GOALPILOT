"""
evaluate_4agent_output.py
─────────────────────────
Evaluates each entry in diag_with_4agent.json using the evaluation prompt
from generate_direct_inference.py.

For every dialogue entry the script:
  1. Extracts the personalized learning content produced by agents (S, T, R).
  2. Sends it to the LLM with the eval_prompt_template.
  3. Collects scores: relevance, personalization, pedagogy, completeness, overall_average.
  4. Writes per-entry results to a JSONL file and prints a summary table.

Usage
─────
  pip install openai

  # Run with API key as argument
  python evaluate_4agent_output.py --api_key sk-XXXX

  # Or via environment variable
  export OPENAI_API_KEY="sk-XXXX"
  python evaluate_4agent_output.py

  # Custom endpoint / model
  python evaluate_4agent_output.py --base_url https://your-endpoint/v1 --model gpt-4o-mini
"""

import os
import json
import re
import argparse
from datetime import datetime
from typing import Optional

from openai import OpenAI

# ═══════════════════════════════════════════════════════════════════════════════
#  EVALUATION PROMPT  (exactly from generate_direct_inference.py)
# ═══════════════════════════════════════════════════════════════════════════════
eval_prompt_template = """
You are an expert educational evaluator. Rate this personalized learning design on a scale of 0-10 based on:
1. Relevance, 2. Personalization, 3. Pedagogy, 4. Completeness.

Content to evaluate:
{content}

Return ONLY a JSON object with keys: "relevance", "personalization", "pedagogy", "completeness", and "overall_average".
"""

# Agent role labels for readable output
AGENT_LABELS = {
    "C": "Coordinator",
    "S": "Student-Agent (Generator)",
    "T": "Tutor-Agent",
    "R": "Reviewer-Agent",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def send_request(client: OpenAI, prompt: str, model: str = "gpt-4o") -> Optional[str]:
    """Send a single chat-completion request; return cleaned text or None."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=2048,
        )
        if response.choices:
            text = response.choices[0].message.content
            # Strip markdown code fences
            return re.sub(r"```(json)?\s*|\s*```", "", text).strip()
    except Exception as e:
        print(f"  [ERROR] API call failed: {e}")
    return None


def extract_content_for_eval(entry: dict) -> str:
    """
    Build a structured string of the educational content from one dialogue entry.
    Includes metadata context + all agent turns so the evaluator can assess
    relevance, personalization, pedagogy, and completeness holistically.
    """
    meta = entry.get("metadata", {})
    dialogue = entry.get("dialogue", [])

    parts = []

    # ── Context block ──────────────────────────────────────────────────────
    parts.append("=== Context ===")
    parts.append(f"Subject       : {meta.get('subject', 'N/A')}")
    parts.append(f"Level         : {meta.get('level', 'N/A')}")
    parts.append(f"Student       : {meta.get('student_name', 'N/A')}")
    parts.append(f"Flow Pattern  : {meta.get('flow_pattern', 'N/A')}")
    parts.append(f"Task/Profile  : {meta.get('task', 'N/A')}")
    parts.append("")

    # ── Dialogue turns ─────────────────────────────────────────────────────
    parts.append("=== Generated Dialogue (Agent Outputs) ===")
    for turn in dialogue:
        sender = turn.get("sender", "?")
        receiver = turn.get("receiver", "?")
        label = AGENT_LABELS.get(sender, sender)
        content = turn.get("content", "")
        parts.append(f"\n[{label} ({sender}) -> {receiver}]")
        parts.append(content)

    return "\n".join(parts)


def parse_scores(raw: str) -> dict:
    """Try to parse the evaluator's JSON response into a scores dict."""
    try:
        scores = json.loads(raw)
        # Validate expected keys
        expected = {"relevance", "personalization", "pedagogy", "completeness", "overall_average"}
        if expected.issubset(scores.keys()):
            return scores
        # If keys are present but maybe extra ones, still accept
        return scores
    except json.JSONDecodeError:
        return {"raw_response": raw, "error": "JSON parse failed"}


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN EVALUATION LOGIC
# ═══════════════════════════════════════════════════════════════════════════════
def evaluate_all(input_path: str, output_path: str, client: OpenAI, model: str):
    # Load input
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries from: {input_path}")
    print(f"Evaluation model: {model}")
    print(f"Output file: {output_path}\n")

    all_results = []

    with open(output_path, "w", encoding="utf-8") as out:
        for idx, entry in enumerate(data):
            meta = entry.get("metadata", {})
            print(f"{'─'*60}")
            print(f"Entry {idx}  |  Student: {meta.get('student_name','N/A')}  "
                  f"|  Pattern: {meta.get('flow_pattern','N/A')}")

            # 1. Extract content
            content_str = extract_content_for_eval(entry)

            # 2. Build evaluation prompt
            prompt = eval_prompt_template.format(content=content_str)

            # 3. Call LLM
            raw_response = send_request(client, prompt, model=model)

            if raw_response is None:
                scores = {"error": "No response from API"}
            else:
                scores = parse_scores(raw_response)

            # 4. Print scores
            if "error" not in scores:
                print(f"  relevance        : {scores.get('relevance')}")
                print(f"  personalization   : {scores.get('personalization')}")
                print(f"  pedagogy          : {scores.get('pedagogy')}")
                print(f"  completeness      : {scores.get('completeness')}")
                print(f"  overall_average   : {scores.get('overall_average')}")
            else:
                print(f"  [WARN] {scores.get('error', 'Unknown error')}")

            # 5. Build result record
            result = {
                "entry_index": idx,
                "model_used_for_generation": entry.get("model", "N/A"),
                "student_name": meta.get("student_name", "Unknown"),
                "subject": meta.get("subject", "Unknown"),
                "level": meta.get("level", "Unknown"),
                "flow_pattern": meta.get("flow_pattern", ""),
                "start_pattern": meta.get("start_pattern", ""),
                "evaluation_model": model,
                "evaluation_scores": scores,
                "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            all_results.append(result)

            # 6. Write to JSONL
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()

    # ── Summary table ──────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print("  EVALUATION SUMMARY")
    print(f"{'═'*60}")

    valid = [r["evaluation_scores"] for r in all_results if "error" not in r["evaluation_scores"]]

    if not valid:
        print("  No successful evaluations.")
        return

    header = f"  {'Metric':<22} {'Mean':>6}  {'Min':>4}  {'Max':>4}  {'N':>3}"
    print(header)
    print(f"  {'─'*46}")

    for key in ["relevance", "personalization", "pedagogy", "completeness", "overall_average"]:
        vals = [s[key] for s in valid if isinstance(s.get(key), (int, float))]
        if vals:
            avg = sum(vals) / len(vals)
            print(f"  {key:<22} {avg:>6.2f}  {min(vals):>4.1f}  {max(vals):>4.1f}  {len(vals):>3}")

    print(f"\n  Total entries     : {len(all_results)}")
    print(f"  Successful evals  : {len(valid)}")
    print(f"  Results saved to  : {output_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate 4-agent dialogue outputs with the eval_prompt_template"
    )
    parser.add_argument(
        "--input", default="diag_with_4agent.json",
        help="Path to the input JSON file (default: diag_with_4agent.json)"
    )
    parser.add_argument(
        "--output", default=None,
        help="Path to the output JSONL file (default: auto-generated with timestamp)"
    )
    parser.add_argument(
        "--api_key", default=None,
        help="OpenAI API key (or set OPENAI_API_KEY env var)"
    )
    parser.add_argument(
        "--base_url", default=None,
        help="Custom API base URL (or set OPENAI_API_BASE env var)"
    )
    parser.add_argument(
        "--model", default="gpt-4o",
        help="Model for evaluation (default: gpt-4o)"
    )
    args = parser.parse_args()

    # ── Client setup ───────────────────────────────────────────────────────
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    base_url = args.base_url or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")

    if not api_key:
        print("ERROR: Provide an OpenAI API key via --api_key or OPENAI_API_KEY env var.")
        print("  Example: python evaluate_4agent_output.py --api_key sk-XXXX")
        return

    client = OpenAI(api_key=api_key, base_url=base_url)

    # ── Validate input ─────────────────────────────────────────────────────
    if not os.path.exists(args.input):
        print(f"ERROR: Input file '{args.input}' not found.")
        return

    # ── Output path ────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.output or f"eval_results_{timestamp}.jsonl"

    # ── Run ─────────────────────────────────────────────────────────────────
    evaluate_all(args.input, output_path, client, args.model)


if __name__ == "__main__":
    main()
