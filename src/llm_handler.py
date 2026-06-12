from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()


class LLMHandler:

    def __init__(self):

        self.client = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
        )

        self.model_map = {
            "Qwen": "qwen/qwen3-30b-a3b",
            "Llama": "meta-llama/llama-3.3-70b-instruct",
            "Mistral": "mistralai/mistral-large",
        }

        self.model = self.model_map["Qwen"]

    def set_model(self, model_name):

        if model_name in self.model_map:
            self.model = self.model_map[model_name]

    def detect_language(self, query):

        query_lower = query.lower()
        words = query_lower.split()

        tamil_keywords = {
            "enna",
            "epadi",
            "pathi",
            "sollunga",
            "venum",
            "iruku",
            "irukka",
            "irukku",
            "ku",
            "la",
            "inga",
            "anga",
            "yen",
            "ethu",
            "eppo",
            "ennaiku",
            "pa",
            "da",
        }

        hindi_keywords = {
            "kya",
            "hai",
            "kaise",
            "kyun",
            "liye",
            "ka",
            "ki",
            "ke",
            "batao",
            "samjhao",
            "mera",
            "meri",
            "mujhe",
            "aap",
            "hum",
            "kab",
            "kahan",
        }

        if any(word in tamil_keywords for word in words):
            return "Tamil"

        if any(word in hindi_keywords for word in words):
            return "Hindi"

        return "English"

    def generate_answer(self, query, context, chat_history=""):

        language = self.detect_language(query)

        prompt = f"""
Language: {language}

Context:
{context}

Question:
{query}

Rules:
- Answer only in {language}
- Use the context
- Do not hallucinate
- If answer not found, say:
I could not find the answer in the provided documents.
"""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )

        return response.choices[0].message.content
