# Installation and Run Guide

1. Install Python and Ollama.
2. Open a terminal in the project directory.
3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate it:
   - Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
   - macOS/Linux: `source .venv/bin/activate`
5. Install Python packages:

   ```bash
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt
   ```

6. Download the default local language model:

   ```bash
   ollama pull llama3.2:1b
   ```

7. Run the application:

   ```bash
   streamlit run app.py
   ```

8. Open the local URL shown in the terminal, upload a text-based PDF, and ask a question.

For configuration options, troubleshooting notes, and project details, see `README.md`.
