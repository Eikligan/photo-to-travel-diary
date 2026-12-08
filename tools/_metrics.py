"""Paarweise Clusterbewertung — die Metrik, auf der die Auswertungen dieser Arbeit stehen.

Bewertet wird nicht, ob zwei Verfahren dieselben *Labels* vergeben (die Nummerierung ist
beliebig), sondern ob sie dieselben **Paare** zusammenlegen: für jedes Bildpaar wird
gefragt, ob Wahrheit und Vorhersage sich einig sind, dass die beiden zusammengehören.

Diese Funktion stand vorher in fünf Werkzeugen kopiert. Das war das eigentliche Risiko:
eine der Kopien zu korrigieren und die anderen zu übersehen hätte Tabellen erzeugt, die
nicht mehr vergleichbar sind, ohne dass es auffällt.

``pair_confusion_matrix`` zählt jedes Paar doppelt (einmal je Richtung), daher die
Division durch zwei — die Verhältnisse blieben zwar auch ohne sie richtig, aber die
Zwischenwerte wären keine Paarzahlen mehr.
"""

from __future__ import annotations

from typing import Sequence, Tuple

from sklearn.metrics.cluster import pair_confusion_matrix


def pairwise_prf(truth: Sequence, predicted: Sequence) -> Tuple[float, float, float]:
    """(Precision, Recall, F1) über Bildpaare.

    * **Precision** — von den Paaren, die die Vorhersage zusammenlegt, wie viele gehören
      wirklich zusammen? Fällt, wenn zu grob gruppiert wird.
    * **Recall** — von den Paaren, die wirklich zusammengehören, wie viele findet die
      Vorhersage? Fällt, wenn zu fein zerlegt wird.

    Labels dürfen Zahlen oder Zeichenketten sein (Tagesdaten etwa gehen direkt hinein).
    """
    (_, false_positive), (false_negative, true_positive) = pair_confusion_matrix(
        truth, predicted
    ) / 2
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return float(precision), float(recall), float(f1)
