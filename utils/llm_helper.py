import os
import requests
from dotenv import load_dotenv

load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")

API_URL = "https://api-inference.huggingface.co/models/mistralai/Mistral-7B-Instruct-v0.2"

headers = {
    "Authorization": f"Bearer {HF_API_KEY}"
}


# ============================================================
# Call HuggingFace API
# ============================================================

def query_llm(prompt):

    payload = {
        "inputs": prompt,
       "parameters": {
    "temperature": 0.7,
    "top_k": 50,
    "top_p": 0.9,
    "max_new_tokens": 700,
    "return_full_text": False
}
    }

    response = requests.post(
        API_URL,
        headers=headers,
        json=payload,
        timeout=120
    )

    result = response.json()

    if isinstance(result, list):
        return result[0]["generated_text"]

    return str(result)


# ============================================================
# Exam Recommendation Prompt
# ============================================================

def generate_exam_response(profile, exams):

    exams_text = ""

    for e in exams:

        exams_text += f"""
Exam Name: {e['exam_name']}
Category: {e['exam_category']}
Qualification: {e['min_qualification_required']}
Age Limit: {e['exam_min_age']} to {e['exam_max_age']}
Salary: ₹{e['salary_min_inr']} - ₹{e['salary_max_inr']}
Description: {e['description']}

"""

    prompt = f"""
You are an expert Indian Government Career Counselor AI.

Student Profile:
{profile}

Retrieved Exams:
{exams_text}

Tasks:
1. Recommend best exam
2. Explain why
3. Mention eligibility
4. Mention future opportunities
5. Give preparation tips

Generate detailed response.
"""

    return query_llm(prompt)


# ============================================================
# Roadmap Prompt
# ============================================================

def generate_roadmap_response(profile, target_exam, exams):

    prompt = f"""
You are an expert mentor for Indian Government Exams.

Student Profile:
{profile}

Target Exam:
{target_exam}

Generate:
1. 6 month roadmap
2. Weekly strategy
3. Recommended books
4. Online resources
5. Mock test strategy
6. Revision strategy
7. Motivation tips

Generate structured roadmap.
"""

    return query_llm(prompt)