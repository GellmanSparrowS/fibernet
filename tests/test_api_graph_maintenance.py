"""Test API graph maintenance via the actual command and synthetic graph mutations."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "audit_api_graph.py"


def invoke(*args):
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8",
                          check=False, timeout=15)


class APIGraphMaintenance(unittest.TestCase):
    def test_existing_public_graph_exports(self):
        snapshot = invoke("--json")
        check = invoke("--check")
        self.assertEqual(snapshot.returncode, 0, snapshot.stderr)
        self.assertEqual(check.returncode, 0, check.stderr)
        graph = json.loads(snapshot.stdout)
        self.assertEqual(json.loads(check.stdout), {
            "groups": len(graph["groups"]), "publicAPIs": len(graph["nodes"]),
            "documentedHandoffs": sum(e["type"] == "dataflow" for e in graph["edges"]),
        })
        self.assertTrue(all(n["sourceLine"] > 0 and len(n["sourceSha256"]) == 64
                            for n in graph["nodes"]))

    def test_electric_to_thermal_handoff_is_not_automatic(self):
        run = invoke("--impact", "fibernet.solve_linear_transport")
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads(run.stdout)
        matches = [e for e in report["documentedDownstream"]
                   if e["api"] == "fibernet.run_joule_heating"]
        self.assertEqual(len(matches), 1)
        self.assertEqual(len(matches[0]["path"]), 1)
        self.assertIs(matches[0]["path"][0]["automatic"], False)

    def test_unknown_api_is_not_success(self):
        failure = invoke("--impact", "fibernet.unknown")
        self.assertEqual(failure.returncode, 1)
        self.assertIn("Unknown public API", failure.stderr)

    def test_strict_edges_and_finite_cycles(self):
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            from audit_api_graph import APIGraph
        finally:
            sys.path.pop(0)
        graph = {
            "groups": [{"id": "sim"}],
            "nodes": [{"id": x, "namespace": "pkg." + x, "group": "sim"} for x in "abc"],
            "edges": [{"type": "containment", "source": "sim", "target": x} for x in "abc"]
                     + [{"type": "dataflow", "source": a, "target": b}
                        for a, b in [("a", "b"), ("b", "c"), ("c", "a")]],
        }
        report = APIGraph(graph).impact("a")
        self.assertEqual([(v["api"], len(v["path"])) for v in report["documentedDownstream"]],
                         [("pkg.b", 1), ("pkg.c", 2)])
        for index, target, error in ((3, "ghost", "Invalid edge"), (0, "b", "Duplicate edge")):
            altered = deepcopy(graph)
            altered["edges"][index]["target"] = target
            with self.assertRaisesRegex(ValueError, error):
                APIGraph(altered)
