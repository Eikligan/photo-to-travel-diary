"""Pipeline für die automatisierte Analyse und narrative Aufbereitung von Bildkollektionen.

Drei Stufen:

1. ``pipeline.stage1``  – Qualitätsfilter + Deduplizierung (klassische CV, kein Modell)
2. ``pipeline.stage2``  – Etappen-Clustering, semantische Auswahl, Bildbeschreibungen
3. ``pipeline.stage3``  – narrative Generierung (Reisetagebuch)

Die ausführbaren Skripte im Repo-Root (``stage1_filter.py``, ``stage2_select.py``,
``stage3_narrative.py``, ``run_pipeline.py``) sind dünne CLI-Wrapper um diese Module.
"""

__all__ = ["exif", "stage1", "stage2", "stage3", "localllm"]
