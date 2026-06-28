import os
import json
import re
import io
from PIL import Image
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv(override=True)

def resize_image_for_api(image_path, max_size=(1024, 1024)):
    """
    Resizes the image to fit within max_size while maintaining aspect ratio.
    Returns a BytesIO object containing the JPEG data.
    """
    img = Image.open(image_path)
    # Convert to RGB if necessary (handles PNG/RGBA)
    if img.mode in ("RGBA", "P"):
        img = img.convert("RGB")
    
    img.thumbnail(max_size, Image.Resampling.LANCZOS)
    
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG', quality=85)
    return img_byte_arr.getvalue()

def is_skin_burn_image(image_path):
    """
    Verifies if the image contains human skin and a burn using the Google Generative AI SDK.
    Returns (api_success: bool, report_dict: dict)
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return False, {
            "is_burn": True,
            "clinical_note": "API Key missing. Fallback to CNN.",
            "triage_category": "Pending",
            "recommended_first_aid": "N/A",
            "warning_signs": "N/A",
            "infection_risk": "N/A",
            "healing_time": "N/A",
            "tissue_depth": "N/A"
        }

    genai.configure(api_key=api_key)
    
    # Use the specific preview model requested
    model = genai.GenerativeModel('gemini-3-flash-preview')
    
    prompt = """Analyze this image to determine if it contains a human skin burn. 
IMPORTANT: You must return a valid JSON object matching this exact schema, with no markdown formatting or extra text:

{
  "is_burn": boolean,
  "clinical_note": "A brief medical description of the wound.",
  "triage_category": "Green (Home care), Yellow (Urgent care), or Red (Specialized Center)",
  "recommended_first_aid": "Immediate actions",
  "warning_signs": "When to seek emergency help",
  "infection_risk": "Percentage or Low/Medium/High",
  "healing_time": "Estimated days/weeks",
  "tissue_depth": "Depth level (Epidermis, Dermis, Subcutaneous)"
}

If the image does NOT contain a skin burn, set "is_burn": false, and put "N/A" for the other text fields. Return RAW JSON ONLY."""

    default_error_report = {
        "is_burn": True,
        "clinical_note": "AI Vision Verification bypassed (API Error/Quota). Fast-forwarding to CNN.",
        "triage_category": "Pending Clinical Assessment",
        "recommended_first_aid": "Cool with room-temperature water. Do not apply ice.",
        "warning_signs": "Fever, foul odor, spreading redness, pus.",
        "infection_risk": "Pending Review",
        "healing_time": "Undetermined",
        "tissue_depth": "Deeper Assessment Required"
    }

    try:
        # 1. Resize and optimize image to avoid SSL buffer issues/timeouts
        image_data = resize_image_for_api(image_path)
        
        # 2. Call the Gemini SDK
        response = model.generate_content([
            prompt,
            {'mime_type': 'image/jpeg', 'data': image_data}
        ])
        
        if response and response.text:
            text = response.text
            # Clean up potential markdown blocks
            clean_text = re.sub(r'```[a-zA-Z]*\n?|```', '', text).strip()
            data = json.loads(clean_text)
            
            return True, {
                "is_burn": data.get("is_burn", False),
                "clinical_note": data.get("clinical_note", "N/A"),
                "triage_category": data.get("triage_category", "N/A"),
                "recommended_first_aid": data.get("recommended_first_aid", "N/A"),
                "warning_signs": data.get("warning_signs", "N/A"),
                "infection_risk": data.get("infection_risk", "N/A"),
                "healing_time": data.get("healing_time", "N/A"),
                "tissue_depth": data.get("tissue_depth", "N/A")
            }
        else:
            return False, default_error_report

    except Exception as e:
        err_report = default_error_report.copy()
        err_report["clinical_note"] = f"SDK Request Error: {str(e)}"
        # Logging error to console for debugging
        print(f"DEBUG: Gemini SDK Error: {str(e)}")
        return False, err_report