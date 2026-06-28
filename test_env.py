from dotenv import load_dotenv
import os

load_dotenv(override=True)

print("Loaded API key:", os.getenv("GEMINI_API_KEY"))
