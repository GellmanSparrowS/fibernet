#!/usr/bin/env python3
"""Check or query the documented public API graph without installing FiberNet."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import hashlib
import json
from pathlib import Path
import re

from update_api_navigation import OVERLAY, derive


def _index(records, field):
    result = {}
    for item in records:
        key = item[field]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("Missing or duplicate " + field + ": " + repr(key))
        result[key] = item
    return result


class APIGraph:
    """Source-checked declarations and documented handoffs, not runtime calls."""

    def __init__(self, data):
        self.data = data
        self.groups = _index(data["groups"], "id")
        self.nodes = _index(data["nodes"], "id")
        self.namespaces = _index(data["nodes"], "namespace")
        if set(self.groups) & set(self.nodes):
            raise ValueError("Group and public API IDs must be disjoint")
        cases = set()
        owned = set()
        self.forward = defaultdict(list)
        for edge in data["edges"]:
            kind, source, target = (edge[k] for k in ("type", "source", "target"))
            case = kind, source, target
            if case in cases:
                raise ValueError("Duplicate edge: " + " -> ".join(case))
            cases.add(case)
            if kind not in ("containment", "dataflow") or source == target or target not in self.nodes:
                raise ValueError("Invalid edge: " + " -> ".join(case))
            if kind == "containment" and source in self.groups:
                if source != self.nodes[target]["group"]:
                    raise ValueError("Wrong ownership group for " + target)
                owned.add(target)
            elif source not in self.nodes:
                raise ValueError("Handoff requires public API nodes: " + source)
            elif kind == "dataflow":
                self.forward[source].append(edge)
        if owned != set(self.nodes):
            raise ValueError("Public API without group: " + ", ".join(sorted(set(self.nodes) - owned)))
        for edges in self.forward.values():
            edges.sort(key=lambda edge: edge["target"])

    def impact(self, name):
        """Return one shortest documented path to each reachable API."""
        node = self.nodes.get(name) or self.namespaces.get(name)
        if node is None:
            raise ValueError("Unknown public API: " + name)
        root = node["id"]
        paths, queue = {root: []}, deque([root])
        while queue:
            source = queue.popleft()
            for edge in self.forward[source]:
                target = edge["target"]
                if target not in paths:
                    paths[target] = paths[source] + [edge]
                    queue.append(target)
        entries = [{"api": self.nodes[target]["namespace"], "path": path}
                   for target, path in paths.items() if target != root]
        return {"root": node["namespace"], "documentedDownstream": entries}

    def summary(self):
        return {
            "groups": len(self.groups),
            "publicAPIs": len(self.nodes),
            "documentedHandoffs": sum(map(len, self.forward.values())),
        }


def registry_issues(data, root):
    """Audit the selected declarations, not the rest of the module inventory."""
    registry = json.loads((root / "code_registry.json").read_text(encoding="utf-8"))
    issues = []
    hash_cache = {}
    for node in data["nodes"]:
        source = node["sourcePath"]
        entry = registry.get(source)
        api = node["namespace"]
        if entry is None:
            issues.append({"api": api, "source": source, "kind": "missing_entry"})
            continue
        if node["sourceSymbol"] not in entry.get("symbols", ()):
            issues.append({"api": api, "source": source, "kind": "missing_symbol"})
        expected = entry.get("sha256")
        if source not in hash_cache:
            # The registry records raw bytes. Also admit a Git checkout's
            # reversible LF/CRLF translation, but no other byte differences.
            raw = (root / source).read_bytes()
            hashes = {hashlib.sha256(raw).hexdigest()}
            if b"\r" not in raw:
                hashes.add(hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest())
            elif not any(mark in raw.replace(b"\r\n", b"") for mark in (b"\n", b"\r")):
                hashes.add(hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest())
            hash_cache[source] = hashes
        if expected not in hash_cache[source]:
            issues.append({"api": api, "source": source, "kind": "source_hash_mismatch"})
    return issues


def load_graph(root):
    overlay = root / OVERLAY
    source = json.loads(overlay.read_text(encoding="utf-8"))["sourceCommit"]
    if not re.fullmatch(r"[0-9a-f]{40}", source):
        raise ValueError("sourceCommit must be a full lowercase Git commit")
    return APIGraph(derive(root, overlay, source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--check", action="store_true", help="Check structure and local declarations; report registry drift.")
    command.add_argument("--check-registry", action="store_true", help="Fail if a selected registry binding is stale.")
    command.add_argument("--json", action="store_true", help="Write all typed nodes and edges to stdout.")
    command.add_argument("--impact", metavar="API", help="Trace documented handoffs from an API ID or full name.")
    args = parser.parse_args()
    try:
        graph = load_graph(args.root)
        if args.impact is not None:
            output = graph.impact(args.impact)
        else:
            issues = registry_issues(graph.data, args.root)
            output = {**(graph.data if args.json else graph.summary()), "registryIssues": issues}
    except (ValueError, OSError, SyntaxError, KeyError) as exc:
        parser.exit(1, "API graph: " + str(exc) + "\n")
    print(json.dumps(output, indent=2))
    if args.check_registry and issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
