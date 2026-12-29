"""
ML Utilities for FiberNet — One-line ML workflows.

Provides convenience functions for training, evaluating, and visualizing
ML models on fiber network data.

Examples
--------
>>> from fibernet.ml.utils import train_predictor, cross_validate, plot_predictions
>>> model, metrics = train_predictor(X, y, model_type="rf")
>>> cv_results = cross_validate(X, y, model_type="rf", cv=5)
>>> plot_predictions(y_test, y_pred, save_path="pred.png")
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from fibernet.utils._data_validation import (reject_masked, validate_csv_header,
                                            validate_feature_names, require_r2_observations)



# ======================================================================
# Model Training
# ======================================================================

def train_predictor(
    X: np.ndarray,
    y: np.ndarray,
    *,
    model_type: str = "rf",
    test_size: float = 0.2,
    random_state: int = 42,
    feature_names: Optional[List[str]] = None,
    **model_kwargs,
) -> Tuple[Any, Dict[str, float]]:
    """Train a regression model and return (model, metrics).

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Feature matrix.
    y : array-like, shape (n_samples,)
        Target values.
    model_type : str
        Model type: "rf" (RandomForest), "ridge", "gb" (GradientBoosting),
        "svm" (SVR), "mlp" (MLPRegressor).
    test_size : float
        Fraction for test set.
    random_state : int
        Seed for the data split and stochastic estimator (SVR has no seed).
    feature_names : list of str, optional
        Feature names, in exact X column order; stored on the fitted predictor.
    **model_kwargs
        Extra keyword arguments passed to the estimator constructor. Unknown
        options raise TypeError. MLP accepts legacy hidden as an alias for
        hidden_layer_sizes; supplying both is an error.

    Returns
    -------
    model : sklearn estimator
        Trained model.
    metrics : dict
        Keys: r2, rmse, mae, n_train, n_test.

    Examples
    --------
    >>> model, metrics = train_predictor(X, y, model_type="rf")
    >>> print(f"R² = {metrics['r2']:.3f}")
    """
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
        from sklearn.preprocessing import StandardScaler
        from sklearn.pipeline import Pipeline
    except ImportError:
        raise ImportError("scikit-learn required: pip install scikit-learn")

    reject_masked(X, "X")
    reject_masked(y, "y")
    # A DataFrame already owns column identity. Do not apply a conflicting
    # caller label order and silently train on a different set of meanings.
    import sys
    frame_type = getattr(sys.modules.get("pandas"), "DataFrame", ())
    dataframe_names = list(X.columns) if isinstance(X, frame_type) else None
    X = np.asarray(X)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D feature matrix")
    names = validate_feature_names(feature_names, X.shape[1]) if feature_names is not None else None
    if dataframe_names is not None:
        actual = validate_feature_names(dataframe_names, X.shape[1], label="DataFrame column names")
        if names is not None and names != actual:
            raise ValueError("feature_names conflicts with the DataFrame column order")
        names = actual

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    require_r2_observations(y_test, "holdout R²")

    model = _build_model(model_type, **_seeded_model_kwargs(model_type, random_state, model_kwargs))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = float(r2_score(y_test, y_pred, force_finite=False))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae = float(mean_absolute_error(y_test, y_pred))
    if not np.isfinite([r2, rmse, mae]).all():
        raise ValueError("holdout metrics are not finite")
    if names is not None:
        model._fibernet_feature_names = names

    metrics = {
        "r2": r2,
        "rmse": rmse,
        "mae": float(mae),
        "n_train": len(X_train),
        "n_test": len(X_test),
    }

    return model, metrics


def cross_validate(
    X: np.ndarray,
    y: np.ndarray,
    *,
    model_type: str = "rf",
    cv: int = 5,
    random_state: int = 42,
    **model_kwargs,
) -> Dict[str, Any]:
    """K-fold cross-validation with detailed metrics.

    Parameters
    ----------
    X : array-like
        Feature matrix.
    y : array-like
        Target values.
    model_type : str
        Model type (same options as train_predictor).
    cv : int
        Number of folds.
    random_state : int
        Seed for the data split and stochastic estimator (SVR has no seed).

    Returns
    -------
    dict
        Keys: mean_r2, std_r2, mean_rmse, std_rmse, fold_r2s, fold_rmses.
    """
    try:
        from sklearn.model_selection import KFold
        from sklearn.metrics import r2_score, mean_squared_error
    except ImportError:
        raise ImportError("scikit-learn required: pip install scikit-learn")

    reject_masked(X, "X")
    reject_masked(y, "y")
    X = np.asarray(X)
    y = np.asarray(y)

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    # Check all folds before fitting any estimator.
    for fold, (_, test_idx) in enumerate(kf.split(X), 1):
        require_r2_observations(y[test_idx], f"fold {fold} R²")
    fold_r2s = []
    fold_rmses = []

    for train_idx, test_idx in kf.split(X):
        model = _build_model(model_type, **_seeded_model_kwargs(model_type, random_state, model_kwargs))
        model.fit(X[train_idx], y[train_idx])
        y_pred = model.predict(X[test_idx])
        score = float(r2_score(y[test_idx], y_pred, force_finite=False))
        rmse = float(np.sqrt(mean_squared_error(y[test_idx], y_pred)))
        if not np.isfinite([score, rmse]).all():
            raise ValueError("cross-validation metrics are not finite")
        fold_r2s.append(score)
        fold_rmses.append(rmse)

    from fibernet.utils.ensemble import _population_mean_std
    mean_r2, std_r2 = _population_mean_std(fold_r2s)
    mean_rmse, std_rmse = _population_mean_std(fold_rmses)
    if not np.isfinite([mean_r2, std_r2, mean_rmse, std_rmse]).all():
        raise ValueError("cross-validation aggregate metrics are not finite")
    return {
        "mean_r2": mean_r2,
        "std_r2": std_r2,
        "mean_rmse": mean_rmse,
        "std_rmse": std_rmse,
        "fold_r2s": fold_r2s,
        "fold_rmses": fold_rmses,
    }


def compare_models(
    X: np.ndarray,
    y: np.ndarray,
    *,
    model_types: Optional[List[str]] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compare multiple models on the same train/test split.

    Parameters
    ----------
    model_types : list of str, optional
        Default: ["rf", "ridge", "gb"].

    Returns
    -------
    dict
        {model_name: {r2, rmse, mae}}.
    """
    if model_types is None:
        model_types = ["rf", "ridge", "gb"]

    try:
        from sklearn.model_selection import train_test_split
    except ImportError:
        raise ImportError("scikit-learn required")

    reject_masked(X, "X")
    reject_masked(y, "y")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    require_r2_observations(y_test, "holdout R²")

    results = {}
    for mt in model_types:
        try:
            model = _build_model(mt, **_seeded_model_kwargs(mt, random_state, {}))
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
            metrics = {
                "r2": float(r2_score(y_test, y_pred, force_finite=False)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
                "mae": float(mean_absolute_error(y_test, y_pred)),
            }
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError("holdout metrics are not finite")
            results[mt] = metrics
        except Exception as e:
            results[mt] = {"error": str(e)}

    return results


# ======================================================================
# Visualization
# ======================================================================

def _scalar_plot_pair(y_true, y_pred):
    """Avoid integer wrap and loss of integral precision in plot arithmetic."""
    arrays = []
    for value in (y_true, y_pred):
        raw = np.asarray(value)
        if raw.ndim == 2 and raw.shape[1] == 1:
            raw = raw[:, 0]
        if raw.dtype.kind in 'iu' and any(abs(int(v)) > 2**53 for v in raw.flat):
            raise ValueError("integer observations exceed exact float64 plot precision")
        if raw.dtype.kind not in 'biuf':
            raise ValueError("plot observations must be real numeric")
        arrays.append(raw.astype(float, copy=False))
    a, b = arrays
    if (a.shape != b.shape or a.ndim != 1 or not len(a)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("actual and predicted values must be finite, matching scalar-output arrays")
    return a, b


def _plot_figure(show, *, figsize, nrows=1, ncols=1):
    """Create a private export figure, or use the caller's interactive backend."""
    if show:
        import matplotlib.pyplot as plt
        return plt.subplots(nrows, ncols, figsize=figsize)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(nrows, ncols)


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str = "Predictions vs Actual",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Scatter plot of predictions vs actual values.

    Parameters
    ----------
    y_true, y_pred : array-like
        True and predicted values.
    title : str
        Plot title.
    save_path : str, optional
        Path to save figure.
    show : bool
        Whether to display interactively.

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, a detached, editable/exportable figure that does not
        change the pyplot backend, registry, or current figure. Later pyplot.show()
        does not display it; use show=True for pyplot-managed interactive display.
    """
    reject_masked(y_true, "y_true")
    reject_masked(y_pred, "y_pred")
    y_true, y_pred = _scalar_plot_pair(y_true, y_pred)

    fig, ax = _plot_figure(show, figsize=(8, 8))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    ax.scatter(y_true, y_pred, c="#b388ff", s=30, alpha=0.7, edgecolors="none")

    # Perfect prediction line
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    margin = (lims[1] - lims[0]) * 0.05
    lims = [lims[0] - margin, lims[1] + margin]
    ax.plot(lims, lims, "--", color="#666", linewidth=1, alpha=0.5)

    from sklearn.metrics import r2_score
    if len(y_true) < 2 or np.all(y_true == y_true[0]):
        r2_text = "R² unavailable"
    else:
        r2 = r2_score(y_true, y_pred, force_finite=False)
        r2_text = f"R² = {r2:.3f}" if np.isfinite(r2) else "R² unavailable"
    ax.set_xlabel("Actual", color="#aaa", fontsize=12)
    ax.set_ylabel("Predicted", color="#aaa", fontsize=12)
    ax.set_title(f"{title}\n{r2_text}", color="#ddd", fontsize=14)
    ax.tick_params(colors="#888")
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig


def _feature_importance_values(model, feature_names=None):
    """Return an aligned vector/kind, or (None, None) for unsupported models.

    Only the built-in, column-preserving StandardScaler pipeline is admitted.
    Arbitrary preprocessing must not relabel transformed coefficients as input
    features. Malformed supported importance is an error, not an absent feature.
    """
    import sys

    scaled = False
    # An actual Pipeline instance already has its defining module loaded. Avoid
    # adding a sklearn dependency to direct-estimator plotting (or interpreting
    # an unrelated estimator's own `steps` attribute as a sklearn pipeline).
    pipeline_type = getattr(sys.modules.get("sklearn.pipeline"), "Pipeline", ())
    if isinstance(model, pipeline_type):
        from sklearn.preprocessing import StandardScaler
        if (len(model.steps) != 2 or
                type(model.steps[0][1]) is not StandardScaler):
            raise ValueError("Importance supports only a feature-preserving "
                             "StandardScaler -> estimator pipeline")
        scaled = True
        model = model.steps[-1][1]

    if hasattr(model, "feature_importances_"):
        raw_values = np.asarray(model.feature_importances_)
        kind = "Feature importance"
    elif hasattr(model, "coef_"):
        raw_values = np.asarray(model.coef_)
        kind = ("Absolute coefficient (model feature space)" if scaled else
                "Absolute coefficient")
    else:
        return None, None
    if np.iscomplexobj(raw_values):
        raise ValueError("Importance must be real-valued, not complex")
    values = np.asarray(raw_values, dtype=float)
    if kind.startswith("Absolute coefficient"):
        values = np.abs(values)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("Importance must be a nonempty finite one-dimensional vector")
    if feature_names is not None and len(feature_names) != values.size:
        raise ValueError("Importance vector length must match feature_names")
    return values, kind


def plot_feature_importance(
    model: Any,
    feature_names: Optional[List[str]] = None,
    *,
    top_k: int = 20,
    title: str = "Feature Importance",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Bar chart of feature importance from tree-based or linear models.

    Parameters
    ----------
    model : sklearn estimator
        Must have feature_importances_ or one-dimensional coef_, either directly
        or on the final estimator of a StandardScaler pipeline. Coefficients in
        that pipeline describe model feature space, not physical sensitivities.
        The built-in Ridge default uses standardized features; other scaler
        settings may center without scaling or leave the original values intact.
    feature_names : list of str, optional
        Feature names.
    top_k : int
        Show top K features.
    save_path : str, optional
        Path to save figure.

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, a detached, editable/exportable figure that does not
        change the pyplot backend, registry, or current figure. Later pyplot.show()
        does not display it; use show=True for pyplot-managed interactive display.
    """
    stored = getattr(model, "_fibernet_feature_names", None)
    if stored is not None:
        stored = validate_feature_names(stored)
        if feature_names is not None and validate_feature_names(feature_names) != stored:
            raise ValueError("feature_names conflicts with the fitted predictor column order")
        feature_names = list(stored)
    elif feature_names is not None:
        feature_names = list(validate_feature_names(feature_names))
    importances, importance_label = _feature_importance_values(model, feature_names)
    if importances is None:
        raise ValueError("Model has no feature_importances_ or coef_ attribute")

    n_features = len(importances)
    if feature_names is None:
        feature_names = [f"f{i}" for i in range(n_features)]

    # Sort and take top K
    indices = np.argsort(importances)[::-1][:top_k]
    names = [feature_names[i] for i in indices]
    values = [importances[i] for i in indices]

    fig, ax = _plot_figure(show, figsize=(10, max(4, top_k * 0.35)))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    bars = ax.barh(range(len(names)), values, color="#b388ff", alpha=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9, color="#aaa")
    ax.invert_yaxis()
    ax.set_xlabel(importance_label, color="#aaa")
    ax.set_title(title, color="#ddd", fontsize=14)
    ax.tick_params(colors="#888")
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    title: str = "Residual Analysis",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Residual plot: residuals vs predicted values.

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, a detached, editable/exportable figure that does not
        change the pyplot backend, registry, or current figure. Later pyplot.show()
        does not display it; use show=True for pyplot-managed interactive display.
    """
    reject_masked(y_true, "y_true")
    reject_masked(y_pred, "y_pred")
    y_true, y_pred = _scalar_plot_pair(y_true, y_pred)
    residuals = y_true - y_pred

    fig, (ax1, ax2) = _plot_figure(show, ncols=2, figsize=(14, 5))
    fig.patch.set_facecolor("#0a0a0f")

    for ax in [ax1, ax2]:
        ax.set_facecolor("#0a0a0f")
        ax.tick_params(colors="#888")
        ax.spines["bottom"].set_color("#333")
        ax.spines["left"].set_color("#333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Residuals vs predicted
    ax1.scatter(y_pred, residuals, c="#b388ff", s=20, alpha=0.6, edgecolors="none")
    ax1.axhline(0, color="#666", linestyle="--", linewidth=1)
    ax1.set_xlabel("Predicted", color="#aaa")
    ax1.set_ylabel("Residual", color="#aaa")
    ax1.set_title("Residuals vs Predicted", color="#ddd")

    # Residual distribution
    ax2.hist(residuals, bins=30, color="#b388ff", alpha=0.7, edgecolor="#333")
    ax2.axvline(0, color="#666", linestyle="--", linewidth=1)
    ax2.set_xlabel("Residual", color="#aaa")
    ax2.set_ylabel("Count", color="#aaa")
    ax2.set_title("Residual Distribution", color="#ddd")

    fig.suptitle(title, color="#ddd", fontsize=14)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig


def plot_learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    *,
    model_type: str = "rf",
    train_sizes: Optional[np.ndarray] = None,
    cv: int = 5,
    title: str = "Learning Curve",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot learning curve (train/test score vs training set size).

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, a detached, editable/exportable figure that does not
        change the pyplot backend, registry, or current figure. Later pyplot.show()
        does not display it; use show=True for pyplot-managed interactive display.
    """
    try:
        from sklearn.model_selection import learning_curve
    except ImportError:
        raise ImportError("scikit-learn required")

    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 8)

    reject_masked(X, "X")
    reject_masked(y, "y")
    model = _build_model(model_type)
    train_sizes_abs, train_scores, test_scores = learning_curve(
        model, X, y, train_sizes=train_sizes, cv=cv, scoring="r2",
        n_jobs=-1
    )

    fig, ax = _plot_figure(show, figsize=(8, 6))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)

    ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std,
                    alpha=0.15, color="#b388ff")
    ax.fill_between(train_sizes_abs, test_mean - test_std, test_mean + test_std,
                    alpha=0.15, color="#82b1ff")
    ax.plot(train_sizes_abs, train_mean, "o-", color="#b388ff", label="Train")
    ax.plot(train_sizes_abs, test_mean, "o-", color="#82b1ff", label="Test")

    ax.set_xlabel("Training Set Size", color="#aaa")
    ax.set_ylabel("R² Score", color="#aaa")
    ax.set_title(title, color="#ddd", fontsize=14)
    ax.legend(loc="lower right", facecolor="#1a1a2e", edgecolor="#333",
              labelcolor="#aaa")
    ax.tick_params(colors="#888")
    ax.spines["bottom"].set_color("#333")
    ax.spines["left"].set_color("#333")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig


# ======================================================================
# Pipeline: CSV → ML → Results
# ======================================================================

def predict_from_csv(
    csv_path: str,
    target: str = "max_force",
    *,
    model_type: str = "rf",
    feature_prefix: str = "feat_",
    test_size: float = 0.2,
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """One-line ML: load CSV, train model, save results.

    Parameters
    ----------
    csv_path : str
        Path to CSV with prefixed feature columns. For batch_simulate output,
        use train_model with explicit features, e.g. ["grid_x", "grid_y", "strain"].
    target : str
        Exact target column name; Dataset CSV labels use label_<target>.
    model_type : str
        Model type.
    feature_prefix : str
        Columns starting with this are features. The target and reserved label_
        columns must not match. No target or numeric-column selection is inferred.
    output_dir : str, optional
        Directory to save results. If None, returns without saving.

    Returns
    -------
    dict
        Keys: model, metrics, feature_names, features (same ordered names),
        artifact_version, cv_results, target, n_samples,
        importance_plot. The latter reports written, skipped, or not_requested.
        RBF SVR/MLP have no native importance: only that optional plot is skipped.
        A prior importance.png is left untouched and explicitly not updated.
        Other plotting/IO errors propagate; outputs are not an atomic bundle.
    """
    try:
        import pandas as pd
    except ImportError:
        raise ImportError("pandas required: pip install pandas")

    validate_csv_header(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if not isinstance(target, str) or not target.strip() or target not in df.columns:
        raise ValueError("Missing or invalid target column; pass its exact name "
                         "explicitly (Dataset CSVs use label_<target>)")
    if not isinstance(feature_prefix, str):
        raise ValueError("feature_prefix must be a string")
    feature_cols = [c for c in df.columns if c.startswith(feature_prefix)]
    if target in feature_cols:
        raise ValueError("Selected features must not include the target column; "
                         "choose a feature_prefix that excludes it")
    if any(c.startswith("label_") for c in feature_cols):
        raise ValueError("Selected features must not include reserved label_ columns")
    invalid = [c for c in [*feature_cols, target]
               if not pd.api.types.is_numeric_dtype(df[c].dtype)
               or pd.api.types.is_complex_dtype(df[c].dtype)
               or not np.isfinite(df[c].to_numpy()).all()]
    if invalid:
        raise ValueError(f"Selected columns must contain finite real numeric observations: {invalid}")
    excluded = [c for c in feature_cols if df[c].nunique() <= 1]
    if excluded:
        warnings.warn(f"Excluded constant feature columns: {excluded}", stacklevel=2)
    feature_cols = [c for c in feature_cols if c not in excluded]
    if not feature_cols:
        raise ValueError("No nonconstant feature columns match feature_prefix. "
                         "For batch_simulate CSVs use train_model(csv_path, "
                         "target='max_force', features=['grid_x', 'grid_y', 'strain']); "
                         "otherwise provide varying prefixed input columns")

    X = df[feature_cols].values
    y = df[target].values

    from sklearn.model_selection import KFold
    if len(y) < 10:
        raise ValueError("five-fold R² requires at least ten rows (two test rows per fold)")
    for fold, (_, test_idx) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(X), 1):
        require_r2_observations(y[test_idx], f"fold {fold} R²")
    model, metrics = train_predictor(X, y, model_type=model_type,
                                     test_size=test_size,
                                     feature_names=feature_cols)
    cv_results = cross_validate(X, y, model_type=model_type, cv=5)

    print(f"✓ {model_type.upper()}: R²={metrics['r2']:.3f}, "
          f"RMSE={metrics['rmse']:.2e}, CV-R²={cv_results['mean_r2']:.3f}±{cv_results['std_r2']:.3f}")

    result = {
        "model": model,
        "metrics": metrics,
        "cv_results": cv_results,
        "feature_names": list(feature_cols),
        "features": list(feature_cols),
        "artifact_version": 1,
        "target": target,
        "n_samples": len(df),
        "importance_plot": {"status": "not_requested"},
    }

    if output_dir:
        importance_values, _ = _feature_importance_values(model, feature_cols)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Reuse the root model artifact writer; a serialization failure
        # must not truncate an older valid model.
        from fibernet.easy import _save_model_artifact
        _save_model_artifact(out / "model.pkl",
                             {"model": model, "feature_names": list(feature_cols),
                              "features": list(feature_cols), "target": target,
                              "artifact_version": 1})

        # Save plots
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42
        )
        y_pred = model.predict(X_test)
        plot_predictions(y_test, y_pred, save_path=str(out / "predictions.png"))
        if importance_values is None:
            result["importance_plot"] = {
                "status": "skipped",
                "reason": "Estimator has no native feature importance or coefficients; "
                          "importance.png was not updated (any prior file is unchanged).",
            }
            print(result["importance_plot"]["reason"])
        else:
            plot_feature_importance(model, feature_cols, save_path=str(out / "importance.png"))
            result["importance_plot"] = {"status": "written"}
        plot_residuals(y_test, y_pred, save_path=str(out / "residuals.png"))

        # Record written only after the corresponding plot call succeeded.
        import json
        payload = json.dumps({
            "model_type": model_type,
            "target": target,
            "metrics": metrics,
            "cv_results": {k: v for k, v in cv_results.items()
                           if not isinstance(v, list)},
            "n_samples": len(df),
            "n_features": len(feature_cols),
            "importance_plot": result["importance_plot"],
        }, indent=2, allow_nan=False)
        (out / "metrics.json").write_text(payload, encoding="utf-8")

        print(f"✓ Results saved to {out}")

    return result


# ======================================================================
# Internal helpers
# ======================================================================

def _seeded_model_kwargs(model_type, random_state, model_kwargs):
    """Use the public seed consistently without passing unsupported SVR options."""
    params = dict(model_kwargs)
    if model_type in ("rf", "gb", "ridge", "mlp"):
        params["random_state"] = random_state
    return params


def _build_model(model_type: str, **kwargs):
    """Build a sklearn model by name."""
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    defaults = {
        "rf": {"n_estimators": 100, "random_state": 42, "n_jobs": -1},
        "gb": {"n_estimators": 100, "random_state": 42},
    }

    if model_type == "rf":
        params = {**defaults["rf"], **kwargs}
        return RandomForestRegressor(**params)
    elif model_type == "ridge":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(**{"alpha": 1.0, **kwargs}))
        ])
    elif model_type == "gb":
        params = {**defaults["gb"], **kwargs}
        return GradientBoostingRegressor(**params)
    elif model_type == "svm":
        from sklearn.svm import SVR
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVR(**{"kernel": "rbf", "C": 1.0, **kwargs}))
        ])
    elif model_type == "mlp":
        from sklearn.neural_network import MLPRegressor
        if "hidden" in kwargs:
            if "hidden_layer_sizes" in kwargs:
                raise ValueError("Specify only one of hidden and hidden_layer_sizes")
            kwargs["hidden_layer_sizes"] = kwargs.pop("hidden")
        params = {"hidden_layer_sizes": (64, 32), "max_iter": 500,
                  "random_state": 42, **kwargs}
        return Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(**params))
        ])
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. "
                         f"Options: rf, ridge, gb, svm, mlp")
