# 🏥 SkinBurn Analyzer 🤖

An advanced, full-stack automated **AI Assessment & Triage System** designed specifically to help dynamically classify human burn severities. It combines a trained CNN model pipeline paired elegantly with Google's *Gemini-3 Flash Preview* Computer Vision API logic to cross-analyze images, prevent false flags (non-burn injuries), and calculate a detailed clinical triage grade formatted cleanly in a sleek web portal.

---

## 🔑 Features

- **🛡️ Gemini Vision Protection:** Built-in multimodal Google API fallback logic securely prevents non-burn images (like phone screenshots or stock dog photos) from blindly skewing CNN analysis outputs.
- **⚕️ Full Diagnostic Charts:** Generates completely dynamic medical reports spanning AI Classification, Estimated TBSA / Surgical necessity probability heuristics, Triage Category labels (Green, Yellow, Red), Clinical AI Notes, and patient-friendly Warning Signs and First Aid guidance.
- **📄 Instant PDF Charting:** Native seamless PDF Export Engine natively integrated on frontends (Client-side HTML2Canvas logic avoiding buggy heavy python PDF packages).
- **🗃️ Persistent Medical History:** Stores structured cross-scans natively in a secure `history.json` payload mapped to a centralized Table-based Medical History page spanning Bootstrap Modal Popups.
- **🎨 Responsive Clinical UI:** Extremely crisp blue, slate grey, and emergency-colored medical styling with 1920x1080p explicit viewport optimizations. Seamless Javascript progress bar animation buffers!

---

## 🛠️ Stack Architecture

- **Backend:** Python + Flask (`app.py`, `app/routes.py`)
- **Neural Network:** `Tensorflow/Keras CNN Algorithm` loaded globally for image processing pipeline.
- **Auxiliary Intelligence:** Direct REST requests utilizing `Google Gemini 1.5/3.0 Flash`.
- **Frontend / Portal:** Jinja2 Templating, Pure HTML5/CSS3 UI Variables, Vanilla Javascript, Bootstrap 5 Framework, HTML2PDF CDN.
- **Package Control:** Python `venv` + `requirements.txt` / `.env` Secret configurations. 

---

## 📁 System Blueprint 

```text
SkinBurn/
│
├── .env                  # LOCAL API key bindings (GIT IGNORED)
├── .gitignore            # Security filters (Blocks /uploads & cache)
├── app.py                # Waitress WSGI or default Flask Server Core
├── gemini_image_check.py # Gemini 3.0 API POST logic 
├── run.py                # Server execution handler
│
├── app/
│   ├── model.py          # Tensorflow/CNN backend weights loader
│   ├── routes.py         # App logic logic + History save system
│   │
│   ├── static/           # Front-End Public Dependencies
│   │   ├── css/          # Base styling systems
│   │   ├── uploads/      # Temporary image storage path (Ignored on Git)
│   │   └── default.jpg   # Default fallback imagery
│   │
│   └── templates/        # Jinja2 Front-End Render Components
│       ├── base.html             # UI Blueprint, Navbar, CSS Params, Progress Loading Bar, JS PDF Script 
│       ├── index.html            # Main User Upload Portal
│       ├── history.html          # Medical Table History grid and Javascript Modals
│       ├── result.html           # Diagnostic Render Core
│       └── report_snippet.html   # Isolated Modular template for flawless PDF side-by-side rendering scaling
│
├── data/
│   └── history.json      # Structured historical scan datastore 
│
└── venv/                 # Virtual Environment
```

---

## 🚀 Execution & Sandbox Instructions

1. Verify you have a Python `venv` environment safely activated on the Windows Machine using `venv\Scripts\activate`.
2. Confirm libraries are fully loaded (`pip install Flask tensorflow requests python-dotenv`) 
3. Validate that a robust Google AI API key is safely anchored in `.env` like:
```text
GEMINI_API_KEY=AI...yourkey...
```
4. Start the main Application Engine:
```bash
python run.py
```
5. Navigate securely to `http://localhost:5000` via a web browser to use the interface.

---

## 🧠 Future Scope Additions
- Integrate multi-scan comparisons tracking patient timelines over prolonged periods.
- Map precise geographic Body Part regions locally isolated on UI overlays.
- Cloud DB storage transitions mapping out of flat `history.json` JSON architectures.
