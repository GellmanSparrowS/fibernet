"""
Explainable AI (XAI) for FiberNet ML Models.

Provides model interpretation tools:
- Permutation feature importance
- SHAP values (KernelExplainer and TreeExplainer)
- Partial dependence plots
- Feature interaction detection
- Model comparison explainability

Examples
--------
>>> from fibernet.ml.xai import explain_model, permutation_importance
>>> # sklearn model
>>> importance = permutation_importance(model, X_test, y_test)
>>> shap_values = explain_model(model, X_test, method="shap")

>>> # PyTorch model
>>> from fibernet.ml.xai import explain_torch_model
>>> importance = explain_torch_model(model, X_test, method="gradient")
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from fibernet.utils._data_validation import reject_masked


# ======================================================================
# Permutation Importance (works with any model)
# ======================================================================

def permutation_importance(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_repeats: int = 10,
    random_state: int = 42,
    scoring: Optional[Callable] = None,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute permutation feature importance.

    Works with any model that has a predict() method.

    Parameters
    ----------
    model : object
        Fitted model with predict().
    X : (n_samples, n_features)
        Test features.
    y : (n_samples,)
        True targets.
    n_repeats : int
        Number of permutations per feature.
    random_state : int
        Random seed.
    scoring : callable, optional
        Scoring function(y_true, y_pred) -> float. Default: R².
    feature_names : list of str, optional
        Feature names.

    Returns
    -------
    dict
        Keys: importances_mean, importances_std, importances (per repeat),
        feature_names, sorted_indices.
    """
    reject_masked(X, "X")
    reject_masked(y, "y")
    X = np.asarray(X)
    y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(X) or not np.isfinite(y).all():
        raise ValueError("permutation importance requires one finite scalar target per row")
    rng = np.random.RandomState(random_state)

    if scoring is None:
        from fibernet.ml.physical_surrogate import r2_score
        scoring = r2_score

    def predict(values):
        result = model.predict(values) if hasattr(model, "predict") else model(values)
        if hasattr(result, "detach"):
            result = result.detach().cpu().numpy()
        reject_masked(result, "prediction")
        result = np.asarray(result)
        if result.ndim == 2 and result.shape[1] == 1:
            result = result[:, 0]
        if result.shape != y.shape or not np.isfinite(result).all():
            raise ValueError("predictions must match scalar target shape and be finite")
        return result

    baseline_score = scoring(y, predict(X))
    if not np.isfinite(baseline_score):
        raise ValueError("permutation importance baseline score is undefined")

    n_features = X.shape[1]
    importances = np.zeros((n_features, n_repeats))

    for f in range(n_features):
        scores = []
        for r in range(n_repeats):
            X_perm = X.copy()
            X_perm[:, f] = rng.permutation(X_perm[:, f])
            score = scoring(y, predict(X_perm))
            if not np.isfinite(score):
                raise ValueError("permutation importance score is undefined")
            scores.append(baseline_score - score)
        importances[f] = scores

    mean_imp = importances.mean(axis=1)
    std_imp = importances.std(axis=1)
    sorted_idx = np.argsort(mean_imp)[::-1]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    return {
        "importances_mean": mean_imp,
        "importances_std": std_imp,
        "importances": importances,
        "feature_names": feature_names,
        "sorted_indices": sorted_idx,
        "baseline_score": baseline_score,
    }


# ======================================================================
# SHAP Values
# ======================================================================

def shap_explanation(
    model: Any,
    X: np.ndarray,
    *,
    method: str = "auto",
    n_background: int = 50,
    feature_names: Optional[List[str]] = None,
    max_samples: int = 100,
) -> Dict[str, Any]:
    """Compute SHAP values for model explanation.

    Parameters
    ----------
    model : object
        Fitted model (sklearn or PyTorch).
    X : (n_samples, n_features)
        Data to explain.
    method : str
        "auto", "tree" (for tree models), "kernel" (model-agnostic),
        "linear" (for linear models), "deep" (for PyTorch).
    n_background : int
        Number of background samples for KernelExplainer.
    feature_names : list of str, optional
    max_samples : int
        Max samples to explain (for speed).

    Returns
    -------
    dict
        Keys: shap_values, feature_names, base_value, mean_abs_shap,
        sorted_features.
    """
    try:
        import shap
    except ImportError:
        raise ImportError("SHAP required: pip install shap")

    X = np.asarray(X, dtype=np.float64)
    if X.shape[0] > max_samples:
        rng = np.random.RandomState(42)
        idx = rng.choice(X.shape[0], max_samples, replace=False)
        X = X[idx]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    # Auto-detect method
    model_class = type(model).__name__
    if method == "auto":
        if any(name in model_class for name in ["Forest", "Tree", "Boost", "Gradient"]):
            method = "tree"
        elif any(name in model_class for name in ["Ridge", "Lasso", "Linear", "Pipeline"]):
            method = "linear"
        else:
            method = "kernel"

    # Background data
    if X.shape[0] > n_background:
        rng = np.random.RandomState(42)
        bg_idx = rng.choice(X.shape[0], n_background, replace=False)
        background = X[bg_idx]
    else:
        background = X

    try:
        if method == "tree":
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X)
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            base_value = float(np.mean(explainer.expected_value))

        elif method == "kernel":
            predict_fn = model.predict if hasattr(model, "predict") else model
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X, nsamples=min(100, X.shape[0]))
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            base_value = float(np.mean(explainer.expected_value))

        elif method == "linear":
            explainer = shap.LinearExplainer(model, background)
            shap_values = explainer.shap_values(X)
            base_value = float(np.mean(explainer.expected_value))

        else:
            predict_fn = model.predict if hasattr(model, "predict") else model
            explainer = shap.KernelExplainer(predict_fn, background)
            shap_values = explainer.shap_values(X, nsamples=min(100, X.shape[0]))
            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            base_value = float(np.mean(explainer.expected_value))

    except Exception as e:
        # Fallback to permutation importance
        return {
            "error": str(e),
            "fallback": "permutation",
            "shap_values": None,
        }

    shap_values = np.asarray(shap_values)
    mean_abs = np.abs(shap_values).mean(axis=0)
    sorted_idx = np.argsort(mean_abs)[::-1]

    return {
        "shap_values": shap_values,
        "feature_names": feature_names,
        "base_value": base_value,
        "mean_abs_shap": mean_abs,
        "sorted_features": [feature_names[i] for i in sorted_idx],
        "sorted_indices": sorted_idx,
    }


# ======================================================================
# PyTorch Model Explanation
# ======================================================================

def explain_torch_model(
    model,
    X: np.ndarray,
    *,
    method: str = "gradient",
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Explain a PyTorch model using gradient-based methods.

    Parameters
    ----------
    model : nn.Module
        Trained PyTorch model.
    X : (n_samples, n_features)
        Data to explain.
    method : str
        "gradient": Input × Gradient
        "integrated_gradients": Integrated gradients (approximation)
        "saliency": Raw gradient saliency
    feature_names : list of str, optional

    Returns
    -------
    dict
        Keys: importance, feature_names, method
    """
    import torch

    reject_masked(X, "X")
    X = np.asarray(X)
    parameter = next(iter(model.parameters()), None)
    dtype = parameter.dtype if parameter is not None else torch.float32
    device = parameter.device if parameter is not None else None
    X_t = torch.tensor(X, dtype=dtype, device=device, requires_grad=True)
    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(X.shape[1])]

    def heads(values):
        output = model(values)
        if isinstance(output, dict):
            output = torch.cat([v.reshape(len(values), -1) for v in output.values()], dim=1)
        return output.reshape(len(values), -1)

    def head_grads(values):
        out = heads(values)
        return torch.stack([
            torch.autograd.grad(out[:, j].sum(), values, retain_graph=j+1 < out.shape[1])[0]
            for j in range(out.shape[1])
        ])

    # Preserve heterogeneous submodule training flags and existing parameter
    # gradients: autograd.grad differentiates only with respect to inputs.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        if method in ("gradient", "saliency"):
            grad = head_grads(X_t)
            signal = X_t.unsqueeze(0) * grad if method == "gradient" else grad
        elif method == "integrated_gradients":
            total_grad = None
            for alpha in np.linspace(0, 1, 10):
                interp = (alpha * X_t.detach()).requires_grad_(True)
                grad = head_grads(interp)
                total_grad = grad if total_grad is None else total_grad + grad
            signal = X_t.detach().unsqueeze(0) * total_grad / 10
        else:
            raise ValueError(f"Unknown method: {method}. Use 'gradient', 'saliency', or 'integrated_gradients'")
        by_output = signal.abs().mean(dim=1).detach().cpu().numpy()
        importance = by_output.mean(axis=0)
    finally:
        for module, mode in modes:
            module.training = mode

    sorted_idx = np.argsort(importance)[::-1]

    return {
        "importance": importance,
        "importance_by_output": by_output,
        "feature_names": feature_names,
        "sorted_features": [feature_names[i] for i in sorted_idx],
        "sorted_indices": sorted_idx,
        "method": method,
    }


# ======================================================================
# Partial Dependence
# ======================================================================

def partial_dependence(
    model: Any,
    X: np.ndarray,
    feature_idx: int,
    *,
    n_grid: int = 20,
    feature_range: Optional[Tuple[float, float]] = None,
) -> Dict[str, np.ndarray]:
    """Compute partial dependence for a single feature.

    Parameters
    ----------
    model : object
        Fitted model with predict().
    X : (n_samples, n_features)
    feature_idx : int
        Feature index to compute PD for.
    n_grid : int
        Number of grid points.
    feature_range : (min, max), optional
        Range for feature values.

    Returns
    -------
    dict
        Keys: grid_values, pd_values
    """
    reject_masked(X, "X")
    X = np.asarray(X, dtype=float)

    if feature_range is None:
        feature_range = (X[:, feature_idx].min(), X[:, feature_idx].max())

    grid = np.linspace(feature_range[0], feature_range[1], n_grid)
    pd_values = []

    for val in grid:
        X_mod = X.copy()
        X_mod[:, feature_idx] = val
        preds = model.predict(X_mod) if hasattr(model, "predict") else model(X_mod)
        if hasattr(preds, "detach"):
            preds = preds.detach().numpy()
        pd_values.append(float(np.mean(preds)))

    return {
        "grid_values": grid,
        "pd_values": np.array(pd_values),
    }


# ======================================================================
# Feature Interaction Detection
# ======================================================================

def detect_interactions(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    top_k: int = 10,
    feature_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Detect feature interactions via H-statistic approximation.

    Uses a simplified approach: measures how much pairwise feature
    combinations improve prediction beyond individual contributions.

    Parameters
    ----------
    model : object
        Fitted model.
    X, y : data
    top_k : int
        Return top K interactions.
    feature_names : list of str, optional

    Returns
    -------
    list of dict
        Each: {"feature_i", "feature_j", "interaction_strength"}
    """
    X = np.asarray(X)
    y = np.asarray(y)
    n_features = X.shape[1]

    if feature_names is None:
        feature_names = [f"feature_{i}" for i in range(n_features)]

    predict = model.predict if hasattr(model, "predict") else model

    # Baseline prediction
    y_pred = predict(X)
    if hasattr(y_pred, "detach"):
        y_pred = y_pred.detach().numpy()
    y_pred = y_pred.flatten()

    # Individual feature contributions (via permutation)
    single_effects = {}
    rng = np.random.RandomState(42)
    for f in range(n_features):
        X_perm = X.copy()
        X_perm[:, f] = rng.permutation(X_perm[:, f])
        y_perm = predict(X_perm)
        if hasattr(y_perm, "detach"):
            y_perm = y_perm.detach().numpy()
        single_effects[f] = float(np.mean((y_pred - y_perm.flatten()) ** 2))

    # Pairwise interactions
    interactions = []
    for i in range(min(n_features, 15)):
        for j in range(i + 1, min(n_features, 15)):
            X_perm = X.copy()
            X_perm[:, i] = rng.permutation(X_perm[:, i])
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            y_perm = predict(X_perm)
            if hasattr(y_perm, "detach"):
                y_perm = y_perm.detach().numpy()

            joint_effect = float(np.mean((y_pred - y_perm.flatten()) ** 2))
            expected = single_effects.get(i, 0) + single_effects.get(j, 0)
            interaction = max(0, joint_effect - expected)

            if interaction > 1e-8:
                interactions.append({
                    "feature_i": feature_names[i],
                    "feature_j": feature_names[j],
                    "interaction_strength": interaction,
                    "joint_effect": joint_effect,
                })

    interactions.sort(key=lambda x: x["interaction_strength"], reverse=True)
    return interactions[:top_k]


# ======================================================================
# Unified Explanation API
# ======================================================================

def explain_model(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    *,
    methods: Optional[List[str]] = None,
    feature_names: Optional[List[str]] = None,
    n_background: int = 50,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run multiple explanation methods on a model.

    Parameters
    ----------
    model : fitted model (sklearn or PyTorch)
    X, y : test data
    methods : list of str, optional
        Default: ["permutation", "shap"]. Options: "permutation", "shap",
        "gradient", "saliency", "interactions", "partial_dependence"
    feature_names : list of str
    n_background : int
    verbose : bool

    Returns
    -------
    dict
        Keys per method used.
    """
    if methods is None:
        methods = ["permutation", "shap"]

    results = {}

    for method in methods:
        if verbose:
            print(f"Running {method}...")

        try:
            if method == "permutation":
                results["permutation"] = permutation_importance(
                    model, X, y, feature_names=feature_names,
                )
            elif method == "shap":
                results["shap"] = shap_explanation(
                    model, X, feature_names=feature_names,
                    n_background=n_background,
                )
            elif method in ("gradient", "saliency"):
                results[method] = explain_torch_model(
                    model, X, method=method, feature_names=feature_names,
                )
            elif method == "interactions":
                results["interactions"] = detect_interactions(
                    model, X, y, feature_names=feature_names,
                )
            elif method == "partial_dependence":
                # Run PD for top 5 features
                perm = permutation_importance(model, X, y, feature_names=feature_names)
                pd_results = {}
                for idx in perm["sorted_indices"][:5]:
                    pd_results[feature_names[idx]] = partial_dependence(
                        model, X, idx,
                    )
                results["partial_dependence"] = pd_results
        except Exception as e:
            results[method] = {"error": str(e)}
            if verbose:
                print(f"  Warning: {method} failed: {e}")

    return results
