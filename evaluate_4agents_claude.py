"""
Evaluate diag_with_4agent.json output using the evaluation prompt
from generate_direct_inference.py.

Usage:
    python evaluate_4agent.py --api_key YOUR_OPENAI_API_KEY
    # Or set env: OPENAI_API_KEY=... python evaluate_4agent.py
    # Optional: --base_url https://your-custom-endpoint/v1
"""

import os
import json
import re
import argparse
from datetime import datetime
from typing import Optional

from openai import OpenAI

# ── Evaluation prompt (from generate_direct_inference.py) ──────────────────────
eval_prompt_template = """
You are an expert educational evaluator. Rate this personalized learning design on a scale of 0-10 based on:
1. Relevance, 2. Personalization, 3. Pedagogy, 4. Completeness.

Content to evaluate:
{content}

Return ONLY a JSON object with keys: "relevance", "personalization", "pedagogy", "completeness", and "overall_average".
"""


def send_request(client: OpenAI, prompt: str, model: str = "gpt-4o") -> Optional[str]:
    """Send a chat completion request and return cleaned text."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=2048,
        )
        if response.choices:
            text = response.choices[0].message.content
            return re.sub(r"```(json)?\s*|\s*```", "", text).strip()
    except Exception as e:
        print(f"  [ERROR] API request failed: {e}")
    return None


def extract_learning_content(entry: dict) -> dict:
    """
    Extract the personalized learning content from a dialogue entry.
    We look through the dialogue for the final content produced by agents.
    """
    metadata = entry.get("metadata", {})
    dialogue = entry.get("dialogue", [])

    # Build a summary of the generated educational content
    content_summary = {
        "student_name": metadata.get("student_name", "Unknown"),
        "subject": metadata.get("subject", "Unknown"),
        "level": metadata.get("education_level") or metadata.get("level", "Unknown"),
        "task": metadata.get("task", ""),
        "flow_pattern": metadata.get("flow_pattern", ""),
        "dialogue_content": [],
    }

    for turn in dialogue:
        content_summary["dialogue_content"].append(
            {
                "sender": turn.get("sender"),
                "receiver": turn.get("receiver"),
                "content": turn.get("content", "")[:3000],  # truncate very long messages
            }
        )

    return content_summary


def evaluate_entry(client: OpenAI, entry: dict, index: int, model: str) -> dict:
    """Evaluate a single dialogue entry."""
    print(f"\n{'='*60}")
    print(f"Evaluating Entry {index}")
    meta = entry.get("metadata", {})
    print(f"  Student : {meta.get('student_name', 'N/A')}")
    print(f"  Subject : {meta.get('subject', 'N/A')}")
    print(f"  Pattern : {meta.get('flow_pattern', 'N/A')}")

    # Extract content to evaluate
    content = extract_learning_content(entry)
    content_str = json.dumps(content, ensure_ascii=False, indent=2)

    # Send evaluation request
    prompt = eval_prompt_template.format(content=content_str)
    raw = send_request(client, prompt, model=model)

    scores = {"error": "Evaluation failed"}
    if raw:
        try:
            scores = json.loads(raw)
            print(f"  Scores  : relevance={scores.get('relevance')}, "
                  f"personalization={scores.get('personalization')}, "
                  f"pedagogy={scores.get('pedagogy')}, "
                  f"completeness={scores.get('completeness')}, "
                  f"overall_average={scores.get('overall_average')}")
        except json.JSONDecodeError:
            print(f"  [WARN] Could not parse evaluation response: {raw[:200]}")
            scores = {"raw_response": raw, "error": "JSON parse failed"}

    result = {
        "entry_index": index,
        "student_name": meta.get("student_name", "Unknown"),
        "subject": meta.get("subject", "Unknown"),
        "level": meta.get("level", "Unknown"),
        "flow_pattern": meta.get("flow_pattern", ""),
        "start_pattern": meta.get("start_pattern", ""),
        "evaluation_scores": scores,
        "evaluation_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate 4-agent dialogue outputs")
    parser.add_argument("--input", default="diag_with_4agent.json",
                        help="Input JSON file (default: diag_with_4agent.json)")
    parser.add_argument("--output", default=None,
                        help="Output JSONL file (default: auto-generated)")
    parser.add_argument("--api_key", default=None,
                        help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--base_url", default=None,
                        help="Custom API base URL (or set OPENAI_API_BASE env var)")
    parser.add_argument("--model", default="gpt-4o",
                        help="Model to use for evaluation (default: gpt-4o)")
    args = parser.parse_args()

    # ── Setup client ───────────────────────────────────────────────────────
    api_key = args.api_key or os.getenv("OPENAI_API_KEY")
    base_url = args.base_url or os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")

    if not api_key:
        print("ERROR: Provide an OpenAI API key via --api_key or OPENAI_API_KEY env var.")
        return

    client = OpenAI(api_key=api_key, base_url=base_url)

    # ── Load data ──────────────────────────────────────────────────────────
    if not os.path.exists(args.input):
        print(f"ERROR: Input file '{args.input}' not found.")
        return

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    print(f"Loaded {len(data)} entries from {args.input}")

    # ── Output file ────────────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = args.output or f"evaluation_4agents_results_{timestamp}.jsonl"

    # ── Evaluate each entry ────────────────────────────────────────────────
    all_results = []
    with open(output_file, "w", encoding="utf-8") as out:
        for i, entry in enumerate(data):
            result = evaluate_entry(client, entry, i, args.model)
            all_results.append(result)
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()

    # ── Summary ────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")

    valid_scores = [r["evaluation_scores"] for r in all_results
                    if "error" not in r["evaluation_scores"]]

    if valid_scores:
        for key in ["relevance", "personalization", "pedagogy", "completeness", "overall_average"]:
            vals = [s.get(key, 0) for s in valid_scores if isinstance(s.get(key), (int, float))]
            if vals:
                avg = sum(vals) / len(vals)
                print(f"  Avg {key:20s}: {avg:.2f}  (n={len(vals)})")

    print(f"\nResults saved to: {output_file}")
    print(f"Total entries evaluated: {len(all_results)}")
    print(f"Successful evaluations: {len(valid_scores)}")


if __name__ == "__main__":
    main()
