"""Streamlit-Oberfläche für die Pipeline.

Start:

    streamlit run ui/app.py

Die Oberfläche ist eine reine Hülle: sie ruft dieselben Funktionen auf wie die
CLI-Skripte im Repo-Root (``pipeline.stage1`` … ``pipeline.stage3``) und enthält
selbst keine Verarbeitungslogik.
"""

__all__ = ["runner"]
