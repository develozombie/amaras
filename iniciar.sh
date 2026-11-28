[ -n "$GEMINI_API_KEY" ] && echo OK || echo FALTA
pip install uv
uv venv -p 3.13 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -c "import mlflow, gradio, sklearn, pydantic; print(mlflow.__version__, gradio.__version__, sklearn.__version__, pydantic.__version__)"
python app.py