"""Test API graph maintenance via the actual command and synthetic graph mutations."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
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
        observed = json.loads(check.stdout)
        self.assertEqual(observed.pop("registryIssues"), graph["registryIssues"])
        self.assertEqual(observed, {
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

    def test_lammps_compiler_documents_straight_geometry(self):
        snapshot = invoke("--json")
        self.assertEqual(snapshot.returncode, 0, snapshot.stderr)
        graph = json.loads(snapshot.stdout)
        compiler = next(n for n in graph["nodes"] if n["id"] == "lammps_prepare")
        self.assertTrue(compiler["docsUrl"].endswith("/LAMMPS_HARMONIC_CLI.md"))
        self.assertIn("expand_edge_samples", compiler["caveat"]["en"])
        self.assertIn("expand_edge_samples", compiler["caveat"]["zh"])
        transfer = next(e for e in graph["edges"] if (e["source"], e["target"])
                        == ("graph", "lammps_prepare"))
        self.assertEqual(transfer["label"]["en"], "straight 3D geometry")
        self.assertIs(transfer["automatic"], False)

    def test_terminal_dc_keeps_batch_and_optional_solver_on_one_route(self):
        snapshot = invoke("--json")
        self.assertEqual(snapshot.returncode, 0, snapshot.stderr)
        graph = json.loads(snapshot.stdout)
        nodes = [n for n in graph["nodes"] if n["namespace"].startswith(
            "fibernet.sim.tet4_dc.solve_terminal_dc_tet4")]
        self.assertEqual([n["id"] for n in nodes], ["tet4_terminal_dc"])
        for language in ("en", "zh"):
            self.assertIn("solve_terminal_dc_tet4_cases", nodes[0]["description"][language])
            self.assertIn("CG", nodes[0]["caveat"][language])
        self.assertIn("fixed mesh, conductivity and pads", nodes[0]["description"]["en"])
        self.assertIn("固定网格、电导率和电极", nodes[0]["description"]["zh"])
        self.assertIn("banded", nodes[0]["caveat"]["en"])

    def test_unknown_api_is_not_success(self):
        failure = invoke("--impact", "fibernet.unknown")
        self.assertEqual(failure.returncode, 1)
        self.assertIn("Unknown public API", failure.stderr)

    def test_registry_drift_has_explicit_strict_exit_status(self):
        regular = invoke("--check")
        strict = invoke("--check-registry")
        self.assertEqual(regular.returncode, 0, regular.stderr)
        self.assertEqual(json.loads(regular.stdout), json.loads(strict.stdout))
        self.assertEqual(strict.returncode, int(bool(json.loads(strict.stdout)["registryIssues"])))

    def test_registry_binding_reports_missing_entry_symbol_and_stale_bytes(self):
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            from audit_api_graph import registry_issues
        finally:
            sys.path.pop(0)
        data = {"nodes": [{"sourcePath": "demo.py", "sourceSymbol": "demo",
                           "namespace": "example.demo"}]}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            code = b"def demo():\n    return 1\n"
            digest = hashlib.sha256(code).hexdigest()
            (root / "demo.py").write_bytes(code.replace(b"\n", b"\r\n"))
            registry = root / "code_registry.json"
            cases = [
                ({}, ["missing_entry"]),
                ({"demo.py": {"symbols": [], "sha256": "0" * 64}},
                 ["missing_symbol", "source_hash_mismatch"]),
                ({"demo.py": {"symbols": ["demo"], "sha256": digest}}, []),
            ]
            for entries, expected in cases:
                with self.subTest(expected=expected):
                    registry.write_text(json.dumps(entries), encoding="utf-8")
                    self.assertEqual([item["kind"] for item in registry_issues(data, root)], expected)

            # A mixed or lone CR byte is not a reversible checkout conversion.
            for raw in [b"def demo():\r\n    return 1\n", b"def demo():\r    return 1\r"]:
                with self.subTest(raw=raw):
                    (root / "demo.py").write_bytes(raw)
                    self.assertEqual([item["kind"] for item in registry_issues(data, root)],
                                     ["source_hash_mismatch"])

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
