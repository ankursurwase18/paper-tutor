AI Research Paper Tutor
=======================
Final Project — COMP, Master of Computer Science, University of Sydney

Main file to run: app.py

IMPORTANT NOTE FOR MARKER
--------------------------
This is a Streamlit web application with a GUI and cloud API calls.
It cannot run inside Ed's built-in terminal.
Please download and run it locally following the steps below.

QUICK START (recommended)
--------------------------
1. Open a terminal and go to the project folder:
       cd path/to/paper-tutor

2. Create a virtual environment and activate it:
       python3 -m venv venv
       source venv/bin/activate          (Mac/Linux)
       venv\Scripts\activate             (Windows)

3. Install dependencies:
       pip install -r requirements.txt

4. Run the app:
       streamlit run app.py

5. The browser opens automatically at http://localhost:8501

HOW TO USE THE APP
------------------
Step 1 — Pick your background in the sidebar:
    Beginner / CS Student / Researcher / Industry Professional
    (This changes how the paper is explained)

Step 2 — Choose an engine:
    * Groq AI    — RECOMMENDED. Fast cloud AI. API key already embedded
                   in the code. Just needs internet.
    * Demo Mode  — Works fully offline. No AI, no API key needed.
                   Uses rule-based text analysis. Always works.
    * Local AI   — Requires LM Studio running locally. Skip this.

Step 3 — Upload a research paper (PDF or TXT) and click "Analyse Paper"

Step 4 — Read the personalised summary in the "Personalised Summary" tab

Step 5 — Ask follow-up questions in the "Ask Questions" tab

EXTERNAL LIBRARIES
------------------
- streamlit    (web UI)
- pymupdf      (PDF text extraction)
- requests     (HTTP calls to Groq API)

All listed in requirements.txt.

FILES SUBMITTED
---------------
- app.py            Main application
- demo_cli.py       Terminal fallback demo (no Streamlit needed)
- requirements.txt  Python dependencies
- README.txt        This file

FALLBACK — if Streamlit cannot be installed
-------------------------------------------
Run the terminal demo instead:
    python3 demo_cli.py
Then enter the path to a .txt version of a research paper when prompted.
This runs fully offline with no dependencies beyond Python's stdlib.
