import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from probatus.feature_elimination import ShapRFECV
from probatus.interpret import ShapModelInterpreter
from probatus.utils import calculate_shap_importance, shap_calc, shap_to_df


def _three_class_data():
    X = pd.DataFrame(
        [[0, -1]] * 20 + [[1, -1]] * 2 + [[1, 1]] * 2 + [[0, 1]] * 20,
        columns=["class_one_indicator", "other_classes_separator"],
    )
    return X, pd.Series([0] * 20 + [1] * 4 + [2] * 20)


@pytest.mark.parametrize("model", [DecisionTreeClassifier(random_state=0), LogisticRegression()])
def test_shap_calc_retains_all_multiclass_outputs(model):
    X, y = _three_class_data()
    model.fit(X, y)
    values, explainer = shap_calc(model, X, random_state=0, return_explainer=True)
    native = explainer.shap_values(X)

    assert values.shape == (3, len(X), X.shape[1])
    np.testing.assert_allclose(values, np.moveaxis(native, -1, 0))


@pytest.mark.parametrize("model", [DecisionTreeClassifier(random_state=0), LogisticRegression()])
def test_multiclass_plotting_keeps_second_output(model):
    X, y = _three_class_data()
    model.fit(X, y)
    values, explainer = shap_calc(model, X, random_state=0, return_explainer=True)
    expected = explainer.shap_values(X)[:, :, 1]

    frame = shap_to_df(model, X, precalc_shap=values)
    pd.testing.assert_frame_equal(frame, pd.DataFrame(expected, index=X.index, columns=X.columns))

    interpreter = ShapModelInterpreter(model, scoring="accuracy", random_state=0)
    interpreter.fit(X, X, y, y)
    np.testing.assert_allclose(interpreter.shap_values_test, expected)
    assert interpreter.expected_value_test == explainer.expected_value[1]


def test_multiclass_feature_elimination_uses_every_class():
    X, y = _three_class_data()
    even, odd = np.arange(0, len(X), 2), np.arange(1, len(X), 2)
    selector = ShapRFECV(
        DecisionTreeClassifier(random_state=0),
        cv=[(even, odd), (odd, even)],
        scoring="accuracy",
        n_jobs=1,
        random_state=0,
    )

    report = selector.fit_compute(X, y, feature_perturbation="tree_path_dependent")

    assert selector.get_reduced_features_set(1) == ["other_classes_separator"]
    assert report.iloc[-1]["val_metric_mean"] == pytest.approx(40 / 44)


def test_linear_multiclass_constant_feature_has_zero_importance():
    X, y = _three_class_data()
    X["constant"] = 0
    model = LogisticRegression().fit(X, y)

    values = shap_calc(model, X, random_state=0)
    importance = calculate_shap_importance(values, X.columns)

    assert importance.loc["constant", "mean_abs_shap_value"] == 0
