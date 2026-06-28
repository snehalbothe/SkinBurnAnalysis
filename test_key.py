from dotenv import load_dotenv
import os

load_dotenv(override=True)
print("Loaded API Key =>", os.getenv("GEMINI_API_KEY"))
