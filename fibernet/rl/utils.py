"""
RL Utilities for FiberNet — One-line RL workflows.

Provides convenience functions for training, evaluating, and visualizing
RL agents for fiber network optimization.

Examples
--------
>>> from fibernet.rl.utils import plot_reward_curve, run_bayesian_optimization
>>> plot_reward_curve(rewards, window=20, save_path="reward.png")
>>> best = run_bayesian_optimization(objective_fn, param_space, n_iter=50)
"""

from __future__ import annotations

import inspect as _inspect
import json
import pickle
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from fibernet.utils._data_validation import reject_masked


# ======================================================================
# Visualization
# ======================================================================

def _plot_figure(show, *, figsize, nrows=1, ncols=1, squeeze=True):
    """Allocate an export-only figure or use the caller's plotting backend."""
    if show:
        import matplotlib.pyplot as plt
        return plt.subplots(nrows, ncols, figsize=figsize, squeeze=squeeze)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=figsize)
    FigureCanvasAgg(fig)
    return fig, fig.subplots(nrows, ncols, squeeze=squeeze)


def plot_reward_curve(
    rewards: Sequence[float],
    *,
    window: int = 20,
    title: str = "Training Progress",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot reward curve with moving average.

    Parameters
    ----------
    rewards : list of float
        Per-episode rewards.
    window : int
        Smoothing window size.
    title : str
        Plot title.
    save_path : str, optional
        Path to save figure.
    show : bool
        Whether to display interactively.

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, the figure is detached from pyplot and uses an Agg
        canvas for headless export without changing the caller's backend or
        current figure. Edit/save the returned figure directly. With show=True,
        the figure is pyplot-managed and uses the caller's backend.
    """
    reject_masked(rewards, "rewards")
    rewards = np.asarray(rewards)
    episodes = np.arange(1, len(rewards) + 1)

    # Moving average
    if len(rewards) >= window:
        kernel = np.ones(window) / window
        smoothed = np.convolve(rewards, kernel, mode="valid")
        smooth_x = episodes[window - 1:]
    else:
        smoothed = rewards
        smooth_x = episodes

    fig, ax = _plot_figure(show, figsize=(10, 6))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    # Raw rewards (faint)
    ax.scatter(episodes, rewards, c="#b388ff", s=8, alpha=0.3, edgecolors="none")
    # Smoothed
    ax.plot(smooth_x, smoothed, color="#b388ff", linewidth=2,
            label=f"MA-{window}")

    # Best so far
    best_so_far = np.maximum.accumulate(rewards)
    ax.plot(episodes, best_so_far, color="#82b1ff", linewidth=1.5,
            alpha=0.6, linestyle="--", label="Best so far")

    ax.set_xlabel("Episode", color="#aaa", fontsize=12)
    ax.set_ylabel("Reward", color="#aaa", fontsize=12)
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


def plot_convergence(
    values: Sequence[float],
    *,
    minimize: bool = True,
    title: str = "Optimization Convergence",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot convergence curve for Bayesian/grid optimization.

    Parameters
    ----------
    values : list of float
        Objective values per iteration.
    minimize : bool
        If True, show best-so-far minimum. If False, show best-so-far maximum.
    title : str
        Plot title.

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, the figure is detached from pyplot and uses an Agg
        canvas for headless export without changing the caller's backend or
        current figure. Edit/save the returned figure directly. With show=True,
        the figure is pyplot-managed and uses the caller's backend.
    """
    reject_masked(values, "values")
    values = np.asarray(values)
    iters = np.arange(1, len(values) + 1)

    if minimize:
        best_so_far = np.minimum.accumulate(values)
        best_label = "Best (min)"
    else:
        best_so_far = np.maximum.accumulate(values)
        best_label = "Best (max)"

    fig, ax = _plot_figure(show, figsize=(10, 6))
    fig.patch.set_facecolor("#0a0a0f")
    ax.set_facecolor("#0a0a0f")

    ax.scatter(iters, values, c="#666", s=15, alpha=0.5, label="All trials")
    ax.plot(iters, best_so_far, color="#b388ff", linewidth=2, label=best_label)
    ax.axhline(best_so_far[-1], color="#82b1ff", linestyle="--",
               linewidth=1, alpha=0.5, label=f"Final: {best_so_far[-1]:.2e}")

    ax.set_xlabel("Iteration", color="#aaa")
    ax.set_ylabel("Objective", color="#aaa")
    ax.set_title(title, color="#ddd", fontsize=14)
    ax.legend(loc="best", facecolor="#1a1a2e", edgecolor="#333",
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


def plot_action_distribution(
    actions: Sequence[Any],
    *,
    action_names: Optional[List[str]] = None,
    title: str = "Action Distribution",
    save_path: Optional[str] = None,
    show: bool = False,
) -> Any:
    """Plot distribution of RL actions taken.

    Parameters
    ----------
    actions : list
        Actions taken (each can be a dict, array, or scalar).
    action_names : list of str, optional
        Names for each action dimension.

    Returns
    -------
    matplotlib.figure.Figure
        With show=False, the figure is detached from pyplot and uses an Agg
        canvas for headless export without changing the caller's backend or
        current figure. Edit/save the returned figure directly. With show=True,
        the figure is pyplot-managed and uses the caller's backend.
    """
    # Convert to numpy
    if isinstance(actions[0], dict):
        keys = list(actions[0].keys())
        n_dim = len(keys)
        data = {k: np.array([a[k] for a in actions]) for k in keys}
        if action_names is None:
            action_names = keys
    elif isinstance(actions[0], (list, np.ndarray)):
        arr = np.array(actions)
        n_dim = arr.shape[1] if arr.ndim > 1 else 1
        if n_dim == 1:
            data = {"action": arr.flatten()}
        else:
            data = {f"dim_{i}": arr[:, i] for i in range(n_dim)}
        if action_names is None:
            action_names = list(data.keys())
    else:
        data = {"action": np.array(actions)}
        n_dim = 1
        if action_names is None:
            action_names = ["action"]

    ncols = min(3, n_dim)
    nrows = (n_dim + ncols - 1) // ncols
    fig, axes = _plot_figure(show, nrows=nrows, ncols=ncols,
                             figsize=(5 * ncols, 4 * nrows), squeeze=False)
    fig.patch.set_facecolor("#0a0a0f")

    keys = list(data.keys())
    for idx, key in enumerate(keys):
        ax = axes[idx // ncols][idx % ncols]
        ax.set_facecolor("#0a0a0f")
        vals = data[key].flatten()
        ax.hist(vals, bins=30, color="#b388ff", alpha=0.7, edgecolor="#333")
        ax.set_title(action_names[idx] if idx < len(action_names) else key,
                     color="#ddd", fontsize=10)
        ax.tick_params(colors="#888")
        ax.spines["bottom"].set_color("#333")
        ax.spines["left"].set_color("#333")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Hide empty axes
    for idx in range(len(keys), nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle(title, color="#ddd", fontsize=14)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return fig


# ======================================================================
# Agent Evaluation
# ======================================================================

def _evaluation_action(agent: Any) -> Callable[[Any], Any]:
    """Resolve the declared action protocol without invoking the agent."""
    if isinstance(agent, dict) and "agent" in agent:
        if "model" in agent or agent["agent"] is agent:
            raise ValueError("Ambiguous or recursive agent bundle")
        agent = agent["agent"]
        if isinstance(agent, dict):
            raise ValueError("Agent bundle must contain a policy object")
    if hasattr(agent, "predict"):
        predict = agent.predict
    elif hasattr(agent, "act"):
        if not callable(agent.act):
            raise TypeError("Agent act must be callable as act(obs)")
        return agent.act
    elif isinstance(agent, dict) and "model" in agent:
        predict = getattr(agent["model"], "predict", None)
    else:
        raise ValueError("Agent must have predict() or act() method")

    message = (
        "Agent predict must have an inspectable signature supporting predict(obs) "
        "or predict(obs, deterministic=True); wrap unsupported callables in "
        "an explicit predict(obs) adapter"
    )
    if not callable(predict):
        raise TypeError(message)
    try:
        signature = _inspect.signature(predict)
    except (TypeError, ValueError) as exc:
        raise TypeError(message) from exc
    placeholder = object()
    try:
        signature.bind(placeholder, deterministic=True)
    except TypeError:
        try:
            signature.bind(placeholder)
        except TypeError as exc:
            raise TypeError(message) from exc
        kwargs = {}
    else:
        kwargs = {"deterministic": True}

    def action_for(obs: Any) -> Any:
        # Deliberately do not catch errors from the actual prediction call.
        action = predict(obs, **kwargs)
        return action[0] if isinstance(action, tuple) else action

    return action_for


def evaluate_agent(
    agent: Any,
    env: Any,
    *,
    n_episodes: int = 50,
    render: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate a trained agent over multiple episodes.

    Parameters
    ----------
    agent : object
        Must have a ``predict(obs)`` or ``act(obs)`` method,
        or be a dict with a ``model`` key (e.g. from save_agent).
        Predict signatures must be inspectable. ``deterministic=True`` is
        passed when supported, otherwise only ``obs`` is passed. Prediction
        errors propagate without retries; tuple predictions use their first
        item as the action.
    env : gymnasium-compatible environment
        The RL environment.
    n_episodes : int
        Number of evaluation episodes.
    render : bool
        Whether to render each episode.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Keys: mean_reward, std_reward, max_reward, min_reward,
        rewards (list), episode_infos (list of info dicts).
    """
    action_for = _evaluation_action(agent)
    rewards = []
    episode_infos = []

    for ep in range(n_episodes):
        obs, info = env.reset()
        total_reward = 0.0
        done = False
        steps = 0

        while not done:
            action = action_for(obs)

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

            if render:
                env.render()

        rewards.append(total_reward)
        episode_infos.append({
            "episode": ep,
            "reward": total_reward,
            "steps": steps,
            "info": info,
        })

        if verbose and (ep + 1) % max(1, n_episodes // 5) == 0:
            avg = np.mean(rewards[-10:])
            print(f"  Eval {ep+1}/{n_episodes}: avg_reward={avg:.3f}")

    result = {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "max_reward": float(np.max(rewards)),
        "min_reward": float(np.min(rewards)),
        "rewards": rewards,
        "episode_infos": episode_infos,
    }

    if verbose:
        print(f"✓ Evaluation: mean={result['mean_reward']:.3f}, "
              f"std={result['std_reward']:.3f}, "
              f"max={result['max_reward']:.3f}")

    return result


# ======================================================================
# Serialization
# ======================================================================

_SB3_RECORD = "fibernet_agent.json"


def _sb3_classes():
    from stable_baselines3 import A2C, PPO, SAC, TD3, DDPG, DQN
    return {cls.__name__: cls for cls in (A2C, PPO, SAC, TD3, DDPG, DQN)}


def save_agent(
    agent: Any,
    path: str,
    *,
    metadata: Optional[Dict] = None,
):
    """Atomically save a trusted policy (.pkl or an SB3 .zip).

    ZIP archives remain readable by the native SB3 algorithm; the additional
    FiberNet record carries algorithm identity and JSON metadata. Generic
    pickle archives retain their historical bundle format.
    """
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix="." + path.name + ".",
                                         suffix=path.suffix, delete=False) as stream:
            temporary = Path(stream.name)
            if path.suffix != ".zip":
                pickle.dump({"agent": agent, "metadata": metadata or {}}, stream)
        if path.suffix == ".zip":
            classes = _sb3_classes()
            algorithm = type(agent).__name__
            if classes.get(algorithm) is not type(agent):
                raise ValueError("ZIP agent must be a supported native SB3 algorithm")
            if metadata is not None and not isinstance(metadata, dict):
                raise ValueError("ZIP agent metadata must be a dictionary")
            record = json.dumps({"schema": 1, "algorithm": algorithm,
                                 "metadata": metadata or {}}, allow_nan=False)
            agent.save(str(temporary))
            with zipfile.ZipFile(temporary, "a") as archive:
                archive.writestr(_SB3_RECORD, record)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_agent(path: str, *, algorithm: Optional[str] = None, **load_kwargs) -> Any:
    """Load a trusted archive; old SB3 ZIPs require an explicit algorithm.

    Loaded SB3 policies retain their native type and expose saved extra
    metadata as fibernet_metadata. Legacy generic pickle bundles are
    unchanged and can be passed directly to evaluate_agent.
    """
    path = str(path)
    if path.endswith(".zip"):
        classes = _sb3_classes()
        if algorithm is not None and not isinstance(algorithm, str):
            raise ValueError("algorithm must be a string")
        chosen = algorithm.upper() if algorithm is not None else None
        with zipfile.ZipFile(path) as archive:
            if _SB3_RECORD in archive.namelist():
                if archive.namelist().count(_SB3_RECORD) != 1:
                    raise ValueError("Duplicate FiberNet algorithm record")
                record = json.loads(archive.read(_SB3_RECORD))
                if (not isinstance(record, dict) or record.get("schema") != 1
                        or not isinstance(record.get("algorithm"), str)
                        or record["algorithm"] not in classes
                        or not isinstance(record.get("metadata"), dict)):
                    raise ValueError("Invalid FiberNet algorithm record")
                if chosen is not None and chosen != record["algorithm"]:
                    raise ValueError("Requested algorithm conflicts with archive")
                chosen = record["algorithm"]
                metadata = record["metadata"]
            else:
                metadata = {}
        if chosen is None:
            raise ValueError("Legacy SB3 ZIP has no algorithm identity; specify algorithm explicitly")
        if chosen not in classes:
            raise ValueError(f"Unsupported SB3 algorithm {chosen!r}")
        model = classes[chosen].load(path, **load_kwargs)
        model.fibernet_metadata = metadata
        return model
    if algorithm is not None or load_kwargs:
        raise ValueError("algorithm and load options apply only to SB3 ZIP archives")
    with open(path, "rb") as f:
        return pickle.load(f)


# ======================================================================
# Bayesian Optimization
# ======================================================================

def run_bayesian_optimization(
    objective_fn: Callable,
    param_space: Dict[str, Tuple],
    *,
    n_iter: int = 50,
    n_initial: int = 10,
    random_state: int = 42,
    verbose: bool = True,
    save_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run Bayesian optimization on a parametric structure design problem.

    Parameters
    ----------
    objective_fn : callable
        Function that takes a dict of parameters and returns a scalar
        (to minimize). For maximization, return negative value.
    param_space : dict
        Parameter space definition.
        Keys: parameter names.
        Values: (low, high) tuples for continuous, or list for discrete.
    n_iter : int
        Number of optimization iterations.
    n_initial : int
        Number of random initial points.
    random_state : int
        Random seed.
    verbose : bool
        Print progress.
    save_path : str, optional
        Path to save results JSON.

    Returns
    -------
    dict
        Keys: best_params, best_value, all_params, all_values, n_iter.

    Examples
    --------
    >>> def objective(params):
    ...     g = pattern_2d("voronoi", grid=(int(params["grid_x"]), int(params["grid_y"])))
    ...     r = simulate(g, mode="stretch", strain=1.5)
    ...     return r.max_force  # minimize
    >>> space = {"grid_x": (2, 5), "grid_y": (2, 5), "n_internal": (5, 25)}
    >>> result = run_bayesian_optimization(objective, space, n_iter=30)
    >>> print(f"Best: {result['best_params']}, force={result['best_value']:.0f}")
    """
    try:
        from skopt import gp_minimize
        from skopt.space import Real, Integer, Categorical
    except ImportError:
        raise ImportError("scikit-optimize required: pip install scikit-optimize")

    # Build skopt dimensions
    dimensions = []
    dim_names = []
    for name, spec in param_space.items():
        dim_names.append(name)
        if isinstance(spec, list):
            dimensions.append(Categorical(spec, name=name))
        elif isinstance(spec, tuple) and len(spec) == 2:
            low, high = spec
            if isinstance(low, int) and isinstance(high, int):
                dimensions.append(Integer(low, high, name=name))
            else:
                dimensions.append(Real(float(low), float(high), name=name))
        else:
            raise ValueError(f"Invalid spec for {name}: {spec}")

    def _objective(x):
        params = {dim_names[i]: x[i] for i in range(len(x))}
        from fibernet.ml._objective_contract import finite_scalar
        return finite_scalar(objective_fn(params))

    if verbose:
        print(f"Bayesian Optimization: {n_iter} iterations, "
              f"{len(dimensions)} params")

    result = gp_minimize(
        _objective,
        dimensions,
        n_calls=n_iter,
        n_initial_points=n_initial,
        random_state=random_state,
        verbose=verbose,
    )

    best_params = {dim_names[i]: result.x[i] for i in range(len(result.x))}
    all_params = [
        {dim_names[i]: x[i] for i in range(len(x))}
        for x in result.x_iters
    ]

    output = {
        "best_params": best_params,
        "best_value": float(result.fun),
        "all_params": all_params,
        "all_values": [float(v) for v in result.func_vals],
        "n_iter": n_iter,
    }

    if verbose:
        print(f"\n✓ Best: {best_params}")
        print(f"  Value: {output['best_value']:.4e}")

    if save_path:
        # JSON-safe output
        safe_output = {
            "best_params": {k: v.item() if isinstance(v, np.generic) else v
                           for k, v in best_params.items()},
            "all_params": [{k: v.item() if isinstance(v, np.generic) else v
                            for k,v in params.items()} for params in all_params],
            "best_value": output["best_value"],
            "all_values": output["all_values"],
            "n_iter": n_iter,
        }
        with open(save_path, "w") as f:
            json.dump(safe_output, f, indent=2)
        print(f"✓ Saved to {save_path}")

    return output
