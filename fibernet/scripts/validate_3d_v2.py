#!/usr/bin/env python3
"""
FiberNet v4.1.0 — Comprehensive 3D Validation Script (v2)

Re-runnable validation with checkpoint/resume for long simulations.
Covers: generation, connectivity, simulation (relaxation), features, visualization.

Usage:
    python -m fibernet.scripts.validate_3d_v2 --output-dir output_data/3d_validation_v2

Results saved to: output_data/3d_validation_v2/
Checkpoint: output_data/3d_validation_v2/_checkpoint.json (relative to
the working directory). Use --output-dir to resume a prior checkpoint
in its own directory; the installation tree is no longer used implicitly.
"""

import os
import sys
import json
import time
import traceback
import numpy as np

import fibernet as fn
from fibernet.analysis.graph_features_3d import GraphFeatureExtractor3D

OUTPUT_DIR = os.path.join('output_data', '3d_validation_v2')
VIZ_DIR = os.path.join(OUTPUT_DIR, 'viz')
CHECKPOINT_FILE = os.path.join(OUTPUT_DIR, '_checkpoint.json')


SPECIAL_KWARGS = {
    'chiral_3d': {'chirality': 0.3},
    'reentrant_3d': {'angle': 15.0},
}


def load_checkpoint(output_dir=None):
    """Load checkpoint to resume from last completed unit."""
    checkpoint_file=os.path.join(OUTPUT_DIR if output_dir is None else output_dir,'_checkpoint.json')
    if os.path.exists(checkpoint_file):
        with open(checkpoint_file) as f:
            return json.load(f)
    return {"completed": [], "results": []}


def save_checkpoint(data, output_dir=None):
    """Save checkpoint atomically."""
    output_dir=OUTPUT_DIR if output_dir is None else os.fspath(output_dir)
    os.makedirs(output_dir,exist_ok=True)
    checkpoint_file=os.path.join(output_dir,'_checkpoint.json')
    import tempfile
    fd,tmp=tempfile.mkstemp(prefix='._checkpoint-',dir=output_dir)
    try:
        with os.fdopen(fd,'w') as f:
            json.dump(data,f,indent=2,default=str)
        os.replace(tmp,checkpoint_file)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def validate_single_unit(unit_name, engine, ext3d, *, output_dir=None):
    """Full validation pipeline for one unit type."""
    ukw = SPECIAL_KWARGS.get(unit_name, {})
    result = {"unit": unit_name, "errors": []}

    # 1. Generation
    try:
        t0 = time.time()
        g = fn.pattern_3d(unit=unit_name, box=(10, 10, 10), grid=(2, 2, 2), unit_kwargs=ukw)
        result["generation"] = {
            "nodes": g.num_nodes, "edges": g.num_edges,
            "time_s": round(time.time() - t0, 3)
        }
    except Exception as e:
        result["errors"].append(f"generation: {e}")
        return result

    # 2. Connectivity check
    try:
        import networkx as nx
        G = nx.Graph()
        for nid in g.nodes:
            G.add_node(nid)
        for eid in g.edges:
            e = g.edges[eid]
            G.add_edge(e.node_i, e.node_j)
        n_comps = nx.number_connected_components(G)
        degrees = [d for _, d in G.degree()]
        result["connectivity"] = {
            "components": n_comps,
            "min_degree": min(degrees),
            "max_degree": max(degrees),
            "mean_degree": round(np.mean(degrees), 1),
        }
        if n_comps > 1:
            result["errors"].append(f"disconnected: {n_comps} components")
    except Exception as e:
        result["errors"].append(f"connectivity: {e}")

    # 3. Simulation (auto-steps for good relaxation)
    try:
        t0 = time.time()
        sim_result = engine.stretch_test(g, target_stretch=1.2, max_nodes=10000)
        result["simulation"] = {
            "energy": round(sim_result.energy, 1),
            "max_stretch": round(sim_result.max_stretch, 4),
            "mean_stretch": round(sim_result.mean_stretch, 4),
            "std_stretch": round(sim_result.std_stretch, 4),
            "max_force": round(sim_result.max_force, 1),
            "time_s": round(time.time() - t0, 1),
        }
    except Exception as e:
        result["errors"].append(f"simulation: {e}")
        sim_result = None

    # 4. 3D Features
    try:
        t0 = time.time()
        features = ext3d.extract(g)
        vec = ext3d.extract_vector(g)
        n_nan = int(np.sum(np.isnan(vec)))
        result["features"] = {
            "n_features": len(features),
            "nan_count": n_nan,
            "time_s": round(time.time() - t0, 3),
        }
        if n_nan > 0:
            result["errors"].append(f"features: {n_nan} NaN values")
    except Exception as e:
        result["errors"].append(f"features: {e}")

    # 5. Visualization (dark theme, combined figure)
    if sim_result is not None:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # Stress visualization (dark theme)
            viz_dir=os.path.join(OUTPUT_DIR if output_dir is None else output_dir,'viz')
            os.makedirs(viz_dir,exist_ok=True)
            path = os.path.join(viz_dir, f"stress_{unit_name}.png")
            fig = fn.render_stress_3d(g, sim_result, color_by="force", theme="dark",
                                       save_path=path)
            plt.close(fig)

            # Comparison (3-panel)
            path2 = os.path.join(viz_dir, f"comparison_{unit_name}.png")
            fig2 = fn.render_comparison_3d(g, sim_result, theme="dark",
                                            save_path=path2)
            plt.close(fig2)

            result["visualization"] = {
                "stress_saved": os.path.exists(path),
                "comparison_saved": os.path.exists(path2),
            }
        except Exception as e:
            result["errors"].append(f"visualization: {e}")

    return result


def main(output_dir=None):
    """Run full validation with checkpoint/resume."""
    output_dir=OUTPUT_DIR if output_dir is None else os.fspath(output_dir)
    os.makedirs(os.path.join(output_dir,'viz'),exist_ok=True)
    checkpoint = load_checkpoint(output_dir)
    completed = set(checkpoint["completed"])
    all_results = checkpoint["results"]

    engine = fn.TaichiEngine()
    ext3d = GraphFeatureExtractor3D()

    units = fn.list_units_3d()
    pending = [u for u in units if u not in completed]

    print(f"FiberNet v{fn.__version__} — 3D Validation v2")
    print(f"Units: {len(units)} total, {len(completed)} done, {len(pending)} pending\n")

    for unit_name in pending:
        print(f"Validating {unit_name}...", end=" ", flush=True)
        t0 = time.time()
        result = validate_single_unit(unit_name, engine, ext3d,output_dir=output_dir)
        elapsed = time.time() - t0

        status = "✅" if not result["errors"] else f"⚠️ {len(result['errors'])} errors"
        sim = result.get("simulation", {})
        conn = result.get("connectivity", {})
        print(f"{status} | comps={conn.get('components', '?')} "
              f"max_s={sim.get('max_stretch', '?')} "
              f"E={sim.get('energy', '?')} ({elapsed:.1f}s)")

        if result["errors"]:
            for err in result["errors"]:
                print(f"  ERROR: {err[:100]}")

        all_results.append(result)
        completed.add(unit_name)
        save_checkpoint({"completed": list(completed), "results": all_results},output_dir)

    # Summary
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print(f"{'=' * 70}")

    total_errors = sum(len(r["errors"]) for r in all_results)
    passed = sum(1 for r in all_results if not r["errors"])
    print(f"Units: {len(all_results)}, Passed: {passed}/{len(all_results)}, Errors: {total_errors}")

    print(f"\n{'Unit':<15} {'Comps':>5} {'Nodes':>6} {'MaxS':>7} {'MeanS':>7} {'Energy':>12} {'Time':>6}")
    print("-" * 70)
    for r in all_results:
        conn = r.get("connectivity", {})
        gen = r.get("generation", {})
        sim = r.get("simulation", {})
        print(f"{r['unit']:<15} {conn.get('components', '?'):>5} {gen.get('nodes', '?'):>6} "
              f"{sim.get('max_stretch', '?'):>7} {sim.get('mean_stretch', '?'):>7} "
              f"{sim.get('energy', '?'):>12} {sim.get('time_s', '?'):>5}s")

    # Save final results
    results_path = os.path.join(output_dir, "results.json")
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults: {results_path}")

    return total_errors == 0


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',default=OUTPUT_DIR)
    success = main(parser.parse_args().output_dir)
    sys.exit(0 if success else 1)
