import openai
import os
from dotenv import load_dotenv

load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")

FINE_TUNED_MODEL = os.getenv("FINE_TUNED_MODEL_ID", "ft:gpt-4o-2024-08-06:personal::XXXXXX")

def fine_tuned_generate(prompt, pdf_content=None, model=None):
    """Generate content using fine-tuned model."""
    if model is None:
        model = FINE_TUNED_MODEL
    
    if "XXXXXX" in model:
        return "Error: FINE_TUNED_MODEL_ID not set in .env file"
    
    full_prompt = prompt
    if pdf_content:
        full_prompt = f"Based on this content:\n{pdf_content[:2000]}\n\n{prompt}"
    
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a Requirements Engineering teaching assistant that generates high-quality educational content."},
                {"role": "user", "content": full_prompt}
            ],
            max_tokens=500
        )
        return response["choices"][0]["message"]["content"]
    except Exception as e:
        return f"Error: {e}"

def fine_tuned_generate_quiz(difficulty):
    """Generate quiz using fine-tuned model."""
    prompt = f"Generate 3 {difficulty.upper()} multiple-choice questions (4 options A-D) about Requirements Engineering concepts. Include answer key and explanations."
    
    try:
        response = openai.ChatCompletion.create(
            model=FINE_TUNED_MODEL,
            messages=[
                {"role": "system", "content": "You are a Requirements Engineering teaching assistant that generates high-quality educational content."},
                {"role": "user", "content": prompt}
            ]
        )
        return response['choices'][0]['message']['content']
    except Exception as e:
        return f"Error: {e}"

