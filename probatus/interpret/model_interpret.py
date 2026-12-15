from __future__ import annotations

from collections.abc import Hashable, Sequence
from typing import Literal, TypeVar, cast, overload

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from shap import summary_plot
from shap.plots._waterfall import waterfall_legacy
from typing_extensions import Unpack

from probatus._typing import (
    Data,
    DataValue,
    DependenceOptions,
    Estimator,
    Feature,
    FloatArray,
    InterpretPlotOptions,
    Labels,
    LabelValue,
    OtherDataValue,
    OtherLabelValue,
    ShapOptions,
    ShapOptionsWithoutApproximation,
)
from probatus.interpret import DependencePlotter
from probatus.utils import (
    BaseFitComputePlotClass,
    assure_list_of_strings,
    calculate_shap_importance,
    get_single_scorer,
    preprocess_data,
    preprocess_labels,
    shap_calc,
)
from probatus.utils.scoring import Scorer

IndexValue = TypeVar("IndexValue", bound=Hashable)


class ShapModelInterpreter(BaseFitComputePlotClass[..., ..., pd.DataFrame | tuple[pd.DataFrame, float, float]]):
    """
    This class is a wrapper that allows to easily analyse a model's features.

    It allows us to plot SHAP feature importance,
        SHAP summary plot and SHAP dependence plots.

    Example:
    ```python
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from probatus.interpret import ShapModelInterpreter
    import numpy as np
    import pandas as pd

    feature_names = ['f1', 'f2', 'f3', 'f4']

    # Prepare two samples
    X, y = make_classification(n_samples=5000, n_features=4, random_state=0)
    X = pd.DataFrame(X, columns=feature_names)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Prepare and fit model. Remember about class_weight="balanced" or an equivalent.
    model = RandomForestClassifier(class_weight='balanced', n_estimators = 100, max_depth=2, random_state=0)
    model.fit(X_train, y_train)

    # Train ShapModelInterpreter
    shap_interpreter = ShapModelInterpreter(model)
    feature_importance = shap_interpreter.fit_compute(X_train, X_test, y_train, y_test)

    # Make plots
    ax1 = shap_interpreter.plot('importance')
    ax2 = shap_interpreter.plot('summary')
    ax3 = shap_interpreter.plot('dependence', target_columns=['f1', 'f2'])
    ax4 = shap_interpreter.plot('sample', samples_index=[X_test.index.tolist()[0]])
    ```

    <img src="../img/model_interpret_importance.png" width="320" />
    <img src="../img/model_interpret_summary.png" width="320" />
    <img src="../img/model_interpret_dep.png" width="320" />
    <img src="../img/model_interpret_sample.png" width="320" />
    """

    def __init__(
        self,
        model: Estimator,
        scoring: str | Scorer = "roc_auc",
        verbose: int = 0,
        random_state: int | None = None,
        n_jobs: int | None = 1,
    ) -> None:
        """
        Initializes the class.

        Args:
            model (classifier or regressor):
                Model fitted on X_train.

            scoring (string or probatus.utils.Scorer, optional):
                Metric for which the model performance is calculated. It can be either a metric name  aligned with
                predefined classification scorers names in sklearn
                ([link](https://scikit-learn.org/stable/modules/model_evaluation.html)).
                Another option is using probatus.utils.Scorer to define a custom metric.

            verbose (int, optional):
                Controls verbosity of the output:

                - 0 - neither prints nor warnings are shown
                - 1 - only most important warnings
                - 2 - shows all prints and all warnings.

            random_state (int, optional):
                Random state set for the nr of samples. If it is None, the results will not be reproducible. For
                reproducible results set it to an integer.

            n_jobs (int, optional):
                Number of processes used to compute SHAP values for tree-based models explained against a
                background sample (the default). The result is identical to `n_jobs=1`. None means 1, -1 means
                using all processors.
        """
        self.model = model
        self.scorer = get_single_scorer(scoring)
        self.verbose = verbose
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(
        self,
        X_train: Data[DataValue],
        X_test: Data[OtherDataValue],
        y_train: Labels[LabelValue],
        y_test: Labels[OtherLabelValue],
        column_names: Sequence[Feature] | None = None,
        class_names: list[str] | None = None,
        **shap_kwargs: Unpack[ShapOptions],
    ) -> None:
        """
        Fits the object and calculates the shap values for the provided datasets.

        Args:
            X_train (pd.DataFrame):
                Dataframe containing training data.

            X_test (pd.DataFrame):
                Dataframe containing test data.

            y_train (pd.Series):
                Series of labels for train data.

            y_test (pd.Series):
                Series of labels for test data.

            column_names (None, or list of str, optional):
                List of feature names for the dataset. If None, then column names from the X_train dataframe are used.

            class_names (None, or list of str, optional):
                List of class names e.g. ['neg', 'pos']. If none, the default ['Negative Class', 'Positive Class'] are
                used.

            **shap_kwargs:
                keyword arguments passed to
                [shap.Explainer](https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html#shap.Explainer).
                It also enables `approximate` and `check_additivity` parameters, passed while calculating SHAP values.
                The `approximate=True` causes less accurate, but faster SHAP values calculation, while
                `check_additivity=False` disables the additivity check inside SHAP.
                For tree-based models, `feature_perturbation="tree_path_dependent"` is usually several times faster
                than the default, which explains against a background sample. It gives slightly different SHAP
                values, so feature rankings can change.
        """

        self.X_train, self.column_names = preprocess_data(
            X_train, X_name="X_train", column_names=column_names, verbose=self.verbose
        )
        self.X_test, _ = preprocess_data(X_test, X_name="X_test", column_names=column_names, verbose=self.verbose)
        self.y_train = preprocess_labels(y_train, y_name="y_train", index=self.X_train.index, verbose=self.verbose)
        self.y_test = preprocess_labels(y_test, y_name="y_test", index=self.X_test.index, verbose=self.verbose)

        # Set class names
        self.class_names = class_names
        if self.class_names is None:
            self.class_names = ["Negative Class", "Positive Class"]

        # Calculate Metrics
        self.train_score = self.scorer.score(self.model, self.X_train, self.y_train)
        self.test_score = self.scorer.score(self.model, self.X_test, self.y_test)

        self.results_text = (
            f"Train {self.scorer.metric_name}: {np.round(self.train_score, 3)},\n"
            f"Test {self.scorer.metric_name}: {np.round(self.test_score, 3)}."
        )

        (
            self.shap_values_train,
            self.expected_value_train,
            self.tdp_train,
        ) = self._prep_shap_related_variables(
            model=self.model,
            X=self.X_train,
            y=self.y_train,
            column_names=self.column_names,
            class_names=self.class_names,
            verbose=self.verbose,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            **shap_kwargs,
        )

        (
            self.shap_values_test,
            self.expected_value_test,
            self.tdp_test,
        ) = self._prep_shap_related_variables(
            model=self.model,
            X=self.X_test,
            y=self.y_test,
            column_names=self.column_names,
            class_names=self.class_names,
            verbose=self.verbose,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
            **shap_kwargs,
        )

        self.fitted = True

    @staticmethod
    def _prep_shap_related_variables(
        model: Estimator,
        X: pd.DataFrame,
        y: pd.Series,
        approximate: bool = False,
        verbose: int = 0,
        random_state: int | None = None,
        column_names: Sequence[Feature] | None = None,
        class_names: list[str] | None = None,
        n_jobs: int | None = 1,
        **shap_kwargs: Unpack[ShapOptionsWithoutApproximation],
    ) -> tuple[FloatArray, float, DependencePlotter]:
        """
        The function prepares the variables related to shap that are used to interpret the model.

        Returns:
            (np.array, int, DependencePlotter):
                Shap values, expected value of the explainer, and fitted TreeDependencePlotter for a given dataset.
        """
        shap_values, explainer = shap_calc(
            model,
            X,
            approximate=approximate,
            verbose=verbose,
            random_state=random_state,
            return_explainer=True,
            n_jobs=n_jobs,
            **shap_kwargs,
        )

        if shap_values.ndim == 3:
            # Preserve the plotting interface's existing default output index.
            shap_values = shap_values[1]

        expected_value = explainer.expected_value

        # For sklearn models the expected values consists of two elements (negative_class and positive_class)
        if isinstance(expected_value, list) or isinstance(expected_value, np.ndarray):
            expected_value = expected_value[1]

        # Initialize tree dependence plotter
        tdp = DependencePlotter(model, verbose=verbose).fit(
            X,
            y,
            column_names=column_names,
            class_names=class_names,
            precalc_shap=shap_values,
        )
        return shap_values, expected_value, tdp

    @overload
    def compute(
        self, return_scores: Literal[False] = ..., shap_variance_penalty_factor: float | None = ...
    ) -> pd.DataFrame: ...

    @overload
    def compute(
        self, return_scores: Literal[True] = ..., shap_variance_penalty_factor: float | None = ...
    ) -> tuple[pd.DataFrame, float, float]: ...

    @overload
    def compute(
        self, return_scores: bool = ..., shap_variance_penalty_factor: float | None = ...
    ) -> pd.DataFrame | tuple[pd.DataFrame, float, float]: ...

    def compute(
        self, return_scores: bool = False, shap_variance_penalty_factor: float | None = None
    ) -> pd.DataFrame | tuple[pd.DataFrame, float, float]:
        """
        Computes the DataFrame that presents the importance of each feature.

        Args:
            return_scores (bool, optional):
                Flag indicating whether the method should return the train and test score of the model, together with
                the model interpretation report. If true, the output of this method is a tuple of DataFrame, float,
                float.

            shap_variance_penalty_factor (int or float, optional):
                Apply aggregation penalty when computing average of shap values for a given feature.
                Results in a preference for features that have smaller standard deviation of shap
                values (more coherent shap importance). Recommend value 0.5 - 1.0.
                Formula: penalized_shap_mean = (mean_shap - (std_shap * shap_variance_penalty_factor))

        Returns:
            (pd.DataFrame or tuple(pd.DataFrame, float, float)):
                Dataframe with SHAP feature importance, or tuple containing the dataframe, train and test scores of the
                model.
        """
        self._check_if_fitted()

        # Compute SHAP importance
        self.importance_df_train = calculate_shap_importance(
            self.shap_values_train,
            self.column_names,
            output_columns_suffix="_train",
            shap_variance_penalty_factor=shap_variance_penalty_factor,
        )

        self.importance_df_test = calculate_shap_importance(
            self.shap_values_test,
            self.column_names,
            output_columns_suffix="_test",
            shap_variance_penalty_factor=shap_variance_penalty_factor,
        )

        # Concatenate the train and test, sort by test set importance and reorder the columns
        self.importance_df = pd.concat([self.importance_df_train, self.importance_df_test], axis=1).sort_values(
            "mean_abs_shap_value_test", ascending=False
        )[
            [
                "mean_abs_shap_value_test",
                "mean_abs_shap_value_train",
                "mean_shap_value_test",
                "mean_shap_value_train",
            ]
        ]

        if return_scores:
            return self.importance_df, self.train_score, self.test_score
        else:
            return self.importance_df

    @overload
    def fit_compute(
        self,
        X_train: Data[DataValue],
        X_test: Data[OtherDataValue],
        y_train: Labels[LabelValue],
        y_test: Labels[OtherLabelValue],
        column_names: Sequence[Feature] | None = ...,
        class_names: list[str] | None = ...,
        return_scores: Literal[False] = ...,
        shap_variance_penalty_factor: float | None = ...,
        **shap_kwargs: Unpack[ShapOptions],
    ) -> pd.DataFrame: ...

    @overload
    def fit_compute(
        self,
        X_train: Data[DataValue],
        X_test: Data[OtherDataValue],
        y_train: Labels[LabelValue],
        y_test: Labels[OtherLabelValue],
        column_names: Sequence[Feature] | None = ...,
        class_names: list[str] | None = ...,
        return_scores: Literal[True] = ...,
        shap_variance_penalty_factor: float | None = ...,
        **shap_kwargs: Unpack[ShapOptions],
    ) -> tuple[pd.DataFrame, float, float]: ...

    @overload
    def fit_compute(
        self,
        X_train: Data[DataValue],
        X_test: Data[OtherDataValue],
        y_train: Labels[LabelValue],
        y_test: Labels[OtherLabelValue],
        column_names: Sequence[Feature] | None = ...,
        class_names: list[str] | None = ...,
        return_scores: bool = ...,
        shap_variance_penalty_factor: float | None = ...,
        **shap_kwargs: Unpack[ShapOptions],
    ) -> pd.DataFrame | tuple[pd.DataFrame, float, float]: ...

    def fit_compute(
        self,
        X_train: Data[DataValue],
        X_test: Data[OtherDataValue],
        y_train: Labels[LabelValue],
        y_test: Labels[OtherLabelValue],
        column_names: Sequence[Feature] | None = None,
        class_names: list[str] | None = None,
        return_scores: bool = False,
        shap_variance_penalty_factor: float | None = None,
        **shap_kwargs: Unpack[ShapOptions],
    ) -> pd.DataFrame | tuple[pd.DataFrame, float, float]:
        """
        Fits the object and calculates the shap values for the provided datasets.

        Args:
            X_train (pd.DataFrame):
                Dataframe containing training data.

            X_test (pd.DataFrame):
                Dataframe containing test data.

            y_train (pd.Series):
                Series of labels for train data.

            y_test (pd.Series):
                Series of labels for test data.

            column_names (None, or list of str, optional):
                List of feature names for the dataset.
                If None, then column names from the X_train dataframe are used.

            class_names (None, or list of str, optional):
                List of class names e.g. ['neg', 'pos'].
                If none, the default ['Negative Class', 'Positive Class'] are
                used.

            return_scores (bool, optional):
                Flag indicating whether the method should return
                the train and test score of the model,
                together with the model interpretation report. If true,
                the output of this method is a tuple of DataFrame, float,
                float.

            shap_variance_penalty_factor (int or float, optional):
                Apply aggregation penalty when computing average of shap values for a given feature.
                Results in a preference for features that have smaller standard deviation of shap
                values (more coherent shap importance). Recommend value 0.5 - 1.0.
                Formula: penalized_shap_mean = (mean_shap - (std_shap * shap_variance_penalty_factor))

            **shap_kwargs:
                keyword arguments passed to
                [shap.Explainer](https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html#shap.Explainer).
                It also enables `approximate` and `check_additivity` parameters, passed while calculating SHAP values.
                The `approximate=True` causes less accurate, but faster SHAP values calculation, while
                `check_additivity=False` disables the additivity check inside SHAP.
                For tree-based models, `feature_perturbation="tree_path_dependent"` is usually several times faster
                than the default, which explains against a background sample. It gives slightly different SHAP
                values, so feature rankings can change.

        Returns:
            (pd.DataFrame or tuple(pd.DataFrame, float, float)):
                Dataframe with SHAP feature importance, or tuple containing the dataframe, train and test scores of the
                model.
        """
        self.fit(
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            column_names=column_names,
            class_names=class_names,
            **shap_kwargs,
        )
        return self.compute(return_scores=return_scores, shap_variance_penalty_factor=shap_variance_penalty_factor)

    def plot(
        self,
        plot_type: str,
        target_set: str = "test",
        target_columns: str | Sequence[Feature] | None = None,
        samples_index: int | str | list[IndexValue] | pd.Index | None = None,
        show: bool = True,
        **plot_kwargs: Unpack[InterpretPlotOptions],
    ) -> Axes | list[Axes] | list[list[Axes]]:
        """
        Plots the appropriate SHAP plot.

        Args:
            plot_type (str):
                One of the following:

                - `'importance'`: Feature importance plot, SHAP bar summary plot
                - `'summary'`: SHAP Summary plot
                - `'dependence'`: Dependence plot for each feature
                - `'sample'`: Explanation of a given sample in the test data

            target_set (str, optional):
                The set for which the plot should be generated, either `train` or `test` set. We recommend using test
                set, because it is not biased by model training. The train set plots are mainly used to compare with the
                test set plots, whether there are significant differences, which indicate shift in data distribution.

            target_columns (None, str or list of str, optional):
                List of features names, for which the plots should be generated. If None, all features will be plotted.

            samples_index (None, int, list or pd.Index, optional):
                Index of samples to be explained if the `plot_type=sample`.

            show (bool, optional):
                If True, the plots are showed to the user, otherwise they are not shown. Not showing plot can be useful,
                when you want to edit the returned axis, before showing it.

            **plot_kwargs:
                Keyword arguments passed to the plot method. For 'importance' and 'summary' plot_type, the kwargs are
                passed to shap.summary_plot, for 'dependence' plot_type, they are passed to
                probatus.interpret.DependencePlotter.plot method.

        Returns:
            (matplotlib.axes or list(matplotlib.axes)):
                An Axes with the plot, or list of axes when multiple plots are returned.
        """
        # Choose correct columns
        ax: Axes | list[Axes] | list[list[Axes]]
        if target_columns is None:
            target_columns = self.column_names

        selected_columns = assure_list_of_strings(
            target_columns if isinstance(target_columns, str) else list(target_columns), "target_columns"
        )
        target_columns_indices = [self.column_names.index(target_column) for target_column in selected_columns]

        # Choose the correct dataset
        if target_set == "test":
            target_X = self.X_test
            target_shap_values = self.shap_values_test
            target_tdp = self.tdp_test
            target_expected_value = self.expected_value_test
        elif target_set == "train":
            target_X = self.X_train
            target_shap_values = self.shap_values_train
            target_tdp = self.tdp_train
            target_expected_value = self.expected_value_train
        else:
            raise (ValueError('The target_set parameter can be either "train" or "test".'))

        if plot_type in ["importance", "summary"]:
            target_X = target_X[selected_columns]
            target_shap_values = target_shap_values[:, target_columns_indices]
            # Set summary plot settings
            if plot_type == "importance":
                plot_type = "bar"
                plot_title = f"SHAP Feature Importance for {target_set} set"
            else:
                plot_type = "dot"
                plot_title = f"SHAP Summary plot for {target_set} set"

            summary_plot(
                target_shap_values,
                target_X,
                plot_type=plot_type,
                class_names=self.class_names,
                show=False,
                **plot_kwargs,
            )
            ax = plt.gca()
            ax.set_title(plot_title)

            ax.annotate(
                self.results_text,
                (0, 0),
                (0, -50),
                fontsize=12,
                xycoords="axes fraction",
                textcoords="offset points",
                va="top",
            )
            if show:
                plt.show()
            else:
                plt.close()
        elif plot_type == "dependence":
            ax = [
                target_tdp.plot(
                    feature=feature_name, figsize=(10, 7), show=show, **cast(DependenceOptions, plot_kwargs)
                )
                for feature_name in selected_columns
            ]

        elif plot_type == "sample":
            # Ensure the correct samples_index type
            if samples_index is None:
                raise (ValueError("For sample plot, you need to specify the samples_index be plotted plot"))
            elif isinstance(samples_index, int) or isinstance(samples_index, str):
                selected_samples: Sequence[Hashable] | pd.Index = [samples_index]
            elif not (isinstance(samples_index, list) or isinstance(samples_index, pd.Index)):
                raise (TypeError("sample_index must be one of the following: int, str, list or pd.Index"))
            else:
                selected_samples = samples_index

            sample_axes: list[Axes] = []
            for sample_index in selected_samples:
                sample_loc = target_X.index.get_loc(sample_index)

                waterfall_legacy(
                    target_expected_value,
                    target_shap_values[sample_loc, :],
                    target_X.iloc[sample_loc],
                    show=False,
                    **plot_kwargs,
                )

                plot_title = f"SHAP Sample Explanation of {target_set} sample for index={sample_index}"
                current_ax = plt.gca()
                current_ax.set_title(plot_title)
                sample_axes.append(current_ax)
                if show:
                    plt.show()
                else:
                    plt.close()
            ax = sample_axes
        else:
            raise ValueError("Wrong plot type, select from 'importance', 'summary', or 'dependence'")

        if isinstance(ax, list) and len(ax) == 1:
            ax = ax[0]
        return ax
