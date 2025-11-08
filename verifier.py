import openai
from typing import Dict

load_dotenv()

openai.api_key = os.getenv("OPENAI_API_KEY")

SYSTEM_PROMPT = """You are a helpful fact-checking assistant. For each claim, provide a verdict:
- True: if the claim is supported by widely verified evidence
- False: if it contradicts verified sources
- Unverified: if there is insufficient public information

Respond with only the verdict and a short 1–2 sentence explanation."""

def verify_claim(claim_text: str) -> Dict[str, str]:
    user_prompt = f"Evaluate the following claim:\n\n\"{claim_text}\"\n\nVerdict and Explanation:"
    
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=200,
    )

    content = response.choices[0].message["content"].strip()

    # Expecting: Verdict: True/False/Unverified\nExplanation: ...
    lines = content.split("\n")
    verdict_line = next((l for l in lines if "Verdict:" in l), "Verdict: Unverified")
    explanation_line = next((l for l in lines if "Explanation:" in l), "Explanation: Could not extract explanation.")

    verdict = verdict_line.split(":", 1)[1].strip().capitalize()
    explanation = explanation_line.split(":", 1)[1].strip()

    if verdict not in ["True", "False", "Unverified"]:
        verdict = "Unverified"

    return {"verdict": verdict, "explanation": explanation}
