import logging
import os
from dotenv import load_dotenv
from google import genai
load_dotenv()

# Silence INFO/WARNING logs from the Google Gen AI SDK
logging.getLogger("google_genai").setLevel(logging.ERROR)

if not os.environ.get("GEMINI_API_KEY"):
    raise ValueError("GEMINI_API_KEY not found. Check your .env file.")

client = genai.Client()
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="What is 2+2? Answer with one number."
)
print(response.text.strip())