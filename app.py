"""
Launcher for Student Performance Prediction Streamlit Dashboard.
Allows running `streamlit run app.py` directly from project root.
"""
import os
import sys
from pathlib import Path

# Set working directory to student-performance-prediction
project_dir = Path(__file__).resolve().parent / "student-performance-prediction"
os.chdir(project_dir)
sys.path.insert(0, str(project_dir))

# Execute the inner app
with open(project_dir / "app.py", "r", encoding="utf-8") as f:
    code = compile(f.read(), str(project_dir / "app.py"), 'exec')
    exec(code)
