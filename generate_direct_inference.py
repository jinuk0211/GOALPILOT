import os
import json
import re
from datetime import datetime
from typing import Optional
# New syntax for latest SDK
from openai import OpenAI

# Initialize the latest client
client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE", "https://api.openai.com/v1")
)

# --- Updated Prompt Templates to use JSONL data ---
prompt_template_zh = """
你是一个智能体，能够根据学生的个体差异，为每位学生生成个性化的学习内容或任务。
请针对以下已有的学生画像，设计个性化的学习方案。

学生画像数据：
{profile_data}

请考虑下面的三个要点进行设计：
1. 一对一：定制专属练习题或阅读材料；
2. 分层教学：针对相同的课程内容，对不同层次的同学生成不同的教学目标、教学方法、学习结果检测方式、课下作业布置等；
3. 其他：设计区分单一学生、学习小组、班级三个层次的能力评测数据。

不要返回多余的内容。
严格按照json格式返回：
{{
"学生的画像": "在此复述或总结画像",
"个性化学习内容/任务": {{
    "One-on-one": {{}},
    "Tiered Teaching": {{}},
    "Other": {{}}
  }}
}}
"""

prompt_template_en = """
You are an intelligent agent capable of generating personalized learning content or tasks based on individual student profiles.
Based on the provided student data, design a personalized learning plan.

Student Profile Data:
{profile_data}

Consider these three key points:
1. One-on-one: Customize exclusive exercises or reading materials;
2. Tiered teaching: Generate different teaching objectives, methods, assessment approaches, and homework for different levels;
3. Other: Design differentiated ability evaluation data for individual, study group, and class levels.

Do not include extra content.
Strictly return in JSON format:
{{
"Student Profile": "Repeat or summarize the profile here",
"Personalized Learning Content/Task": {{
    "One-on-one": {{}},
    "Tiered Teaching": {{}},
    "Other": {{}}
  }}
}}
"""

eval_prompt_template = """
You are an expert educational evaluator. Rate this personalized learning design on a scale of 0-10 based on:
1. Relevance, 2. Personalization, 3. Pedagogy, 4. Completeness.

Content to evaluate:
{content}

Return ONLY a JSON object with keys: "relevance", "personalization", "pedagogy", "completeness", and "overall_average".
"""

def send_request(prompt: str) -> Optional[str]:
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.7,
            max_tokens=2048
        )
        if response.choices:
            response_text = response.choices[0].message.content
            cleaned_response = re.sub(r'```(json)?\s*|\s*```', '', response_text).strip()
            return cleaned_response
    except Exception as e:
        print(f"API request failed: {e}")
        return None

def evaluate_generation(generated_content: dict) -> dict:
    print("Evaluating content quality...")
    content_str = json.dumps(generated_content, ensure_ascii=False)
    eval_response = send_request(eval_prompt_template.format(content=content_str))
    try:
        if eval_response:
            return json.loads(eval_response)
    except Exception as e:
        print(f"Evaluation parsing failed: {e}")
    return {"error": "Evaluation failed"}

def process_jsonl_source(input_file: str, output_file: str, lang: str = "en"):
    """Reads profiles from pls.jsonl and processes them."""
    if not os.path.exists(input_file):
        print(f"Error: Source file {input_file} not found.")
        return

    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'a', encoding='utf-8') as outfile:
        
        for line_num, line in enumerate(infile, 1):
            try:
                source_data = json.loads(line)
                subject = source_data.get("Subject", "General")
                level = source_data.get("Education Level", "General")
                profile = source_data.get("Student Profile", {})

                print(f"--- Processing Entry {line_num}: {subject} ({level}) ---")

                # Prepare Prompt
                template = prompt_template_zh if lang == "zh" else prompt_template_en
                prompt = template.format(profile_data=json.dumps(profile, ensure_ascii=False))

                # Generate
                raw_response = send_request(prompt)
                if not raw_response: continue
                
                qa_data = json.loads(raw_response)
                
                # Construct Result
                result = {
                    "Source_Entry": line_num,
                    "Subject": subject,
                    "Education Level": level,
                    "Language": lang,
                    "Student Profile": qa_data.get("Student Profile") or qa_data.get("学生的画像"),
                    "Personalized Learning Content/Task": qa_data.get("Personalized Learning Content/Task") or qa_data.get("个性化学习内容/任务"),
                    "Generation Time": datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }

                # Evaluate
                result["evaluation_scores"] = evaluate_generation(result)
                
                # Save
                outfile.write(json.dumps(result, ensure_ascii=False) + '\n')
                outfile.flush()
                
                score = result["evaluation_scores"].get("overall_average", "N/A")
                print(f"Success! Entry {line_num} saved. Score: {score}")

            except json.JSONDecodeError:
                print(f"Skip: Line {line_num} is not valid JSON.")
            except Exception as e:
                print(f"Error on entry {line_num}: {e}")

def main(lang: str = "en"):
    input_source = "PLS.jsonl" # Use the file you provided
    output_dir = "./data"
    os.makedirs(output_dir, exist_ok=True)
    
    current_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(output_dir, f"{lang}_results_{current_time}.jsonl")
    
    process_jsonl_source(input_source, output_file, lang)
    print(f"Processing complete. Results in: {output_file}")

if __name__ == "__main__":
    import sys
    lang_choice = sys.argv[1].lower() if len(sys.argv) > 1 else "en"
    main(lang_choice)