# How to Run the App

You need Python 3.10 or newer. Run all commands in the main project folder (`ECG-cardioAI`).

**1. Add the trained models**

Copy the `runs/` folder from Google Drive (`MyDrive/ECG-cardioAI/runs`) into the main project folder.
The app does not work without it.

**2. Create a Python environment (first time only)**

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

**3. Install the packages (first time only)**

```bash
pip install torch torchvision pandas numpy pillow streamlit
```

**4. Start the app**

```bash
streamlit run project_web_app/app.py
```

**5. Open it in your browser:** http://localhost:8501

To stop the app, press `Ctrl+C` in the terminal.

**Next time:** activate the environment again (second command in step 2), then do step 4.
