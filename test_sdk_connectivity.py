import os
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image
import io

load_dotenv(override=True)

def test_sdk_connectivity():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY not found in .env")
        return

    print(f"Configuring SDK with key: {api_key[:5]}...{api_key[-5:]}")
    genai.configure(api_key=api_key)
    
    try:
        model = genai.GenerativeModel('gemini-3-flash-preview')
        print("Attempting to call gemini-3-flash-preview...")
        
        # Test with a simple text prompt first
        response = model.generate_content("Say 'Gemini SDK is connected' if you can read this.")
        print(f"Text Response: {response.text}")
        
        # Test with a dummy image (1x1 red pixel)
        print("Testing with dummy image...")
        img = Image.new('RGB', (100, 100), color = 'red')
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format='JPEG')
        
        img_response = model.generate_content([
            "What color is this image?",
            {'mime_type': 'image/jpeg', 'data': img_byte_arr.getvalue()}
        ])
        print(f"Image Response: {img_response.text}")
        
        print("\nSUCCESS: Gemini SDK is fully operational.")
        
    except Exception as e:
        print(f"\nFAILURE: SDK Error: {str(e)}")
        if "SSL" in str(e):
            print("Note: SSL Error detected. Checking urllib3 version...")
            import urllib3
            print(f"urllib3 version: {urllib3.__version__}")

if __name__ == "__main__":
    test_sdk_connectivity()
