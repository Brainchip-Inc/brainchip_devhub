"""Unit tests for the scores of the Pico KWS evaluation (no dataset, no hardware)."""
import pathlib
import sys

import numpy as np
import pytest

KWS_DIR = pathlib.Path(__file__).resolve().parents[1] / 'akida_pico' / 'model_zoo' / 'kws'
sys.path.insert(0, str(KWS_DIR))

pytest.importorskip('akida')
import kws_eval  # noqa: E402


def test_perfect_predictions_score_one():
    y = np.array([0, 1, 2, 2, 1, 0])
    assert kws_eval.scores(y, y) == (1.0, 1.0)


def test_scores_macro_f1_is_the_mean_of_the_class_f1_scores():
    y = np.array([0, 0, 1, 1, 2, 2])
    predictions = np.array([0, 1, 1, 1, 2, 0])
    # class 0: tp 1, fp 1, fn 1 -> 1/2; class 1: tp 2, fp 1, fn 0 -> 4/5; class 2: tp 1, fp 0, fn 1 -> 2/3
    assert kws_eval.scores(y, predictions)[1] == pytest.approx((1 / 2 + 4 / 5 + 2 / 3) / 3)


def test_macro_f1_exposes_a_missed_minority_class():
    # 90 clips of class 0 and 10 of class 1, and the model always answers 0.
    y = np.array([0] * 90 + [1] * 10)
    accuracy, f1 = kws_eval.scores(y, np.zeros(100, dtype=int))
    assert accuracy == pytest.approx(0.9)
    # class 0: tp 90, fp 10, fn 0 -> 180/190; class 1: never predicted -> 0
    assert f1 == pytest.approx((180 / 190 + 0) / 2)


def test_macro_f1_ignores_classes_absent_from_labels_and_predictions():
    y = np.array([0, 0, 3, 3])
    assert kws_eval.scores(y, y)[1] == 1.0
