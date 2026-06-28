import os
import google.generativeai as genai
from PIL import Image

from dotenv import load_dotenv

load_dotenv(override=True)
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ✅ Replace this with one clear burn image path
image_path = r"C:\Users\Snehal\OneDrive\Documents\SkinBurn\dataset\test\2nd_degree\img71_jpg.rf.543e93928ff249383a1b5983b3d8b11b.jpg"

model = genai.GenerativeModel("gemini-3-flash-preview")


try:
    img = Image.open(image_path)
    prompt = "Describe this image in a few words."
    response = model.generate_content([prompt, img])
    print("\nGEMINI OUTPUT:")
    print(response.text)

except Exception as e:
    print("Error:", e)
