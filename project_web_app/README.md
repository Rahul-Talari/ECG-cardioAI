# How to Run the App

You need Python 3.10 or newer. Run all commands in the main project folder (`ECG-cardioAI`).

**1. Create a Python environment (first time only)**

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

**2. Install the packages (first time only)**

```bash
pip install torch torchvision pandas numpy pillow streamlit
```

**3. Start the app**

```bash
streamlit run project_web_app/app.py
```

**4. Open it in your browser:** http://localhost:8501

The first start needs internet: the app downloads the trained models (about 350 MB) from Google Drive
into `runs/`. This takes a few minutes. After that, the app works without internet.

To stop the app, press `Ctrl+C` in the terminal.

**Next time:** activate the environment again (second command in step 1), then do step 3.
