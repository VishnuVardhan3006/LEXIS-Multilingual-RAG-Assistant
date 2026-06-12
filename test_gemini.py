import google.generativeai as genai

API_KEY = "YOUR_NEW_KEY"

genai.configure(api_key=API_KEY)

model = genai.GenerativeModel("gemini-1.5-flash")

response = model.generate_content(
    "Say hello"
)

print(response.text)