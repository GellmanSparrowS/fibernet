"""Local stdio installation check against native topology."""

import base64
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .server import TREE


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


async def check(fixture, expected_sha, expected_shape):
    import fibernet
    import fibernet_mcp
    from fibernet.analysis.topology_metrics import analyze_topology
    from fibernet.core.structure_graph import StructureGraph

    expected = json.loads(Path(fibernet_mcp.__file__).with_name("core_manifest.json").read_bytes())
    digest = hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
    _require(hashlib.sha256(fixture.read_bytes()).hexdigest() == expected_sha,"Check graph source has changed")
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        output = work / "output"
        output.mkdir()
        operator = work / "manifest.json"
        operator.write_text(json.dumps({
            "source_tree": TREE,
            "graphs": [{"path":str(fixture), "sha256":expected_sha,
                        "length_unit":"unspecified","frame_id":"unknown"}],
        }),encoding="utf-8")
        server = StdioServerParameters(
            command=sys.executable,
            args=["-I","-m","fibernet_mcp.server","--manifest",str(operator),"--output-root",str(output)],
            env={"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","PYTHONDONTWRITEBYTECODE":"1",
                 "MPLCONFIGDIR":str(work / "mpl"), "XDG_CACHE_HOME":str(work / "cache")},
            cwd=directory,
        )
        with anyio.fail_after(25):
            async with stdio_client(server) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    init = await session.initialize()
                    _require(init.protocolVersion == "2025-11-25","Unexpected MCP protocol")
                    resource = await session.read_resource("fibernet://provenance/1")
                    actual = json.loads(resource.contents[0].text)
                    _require(actual["canonical_core_manifest_sha256"] == digest,"Core provenance differs")
                    _require(actual["source_file_count"] == len(expected),"Core source inventory differs")
                    catalog = await session.call_tool("fibernet_catalog",{})
                    _require(not catalog.isError,"Catalog request failed")
                    graph,=catalog.structuredContent["graphs"]
                    _require((graph["node_count"],graph["edge_count"])==expected_shape,"Unexpected fixture graph")
                    topology=await session.call_tool("fibernet_analyze_topology",{"graph_id":graph["graph_id"]})
                    _require(not topology.isError,"Topology request failed")
                    artifact=topology.structuredContent["artifact"]
                    raw=bytearray()
                    offset=0
                    for _ in range(256):
                        response=await session.call_tool("fibernet_artifact_read",{
                            "artifact_id":artifact["artifact_id"],"offset":offset,"length":32768,
                        })
                        _require(not response.isError,"Artifact read failed")
                        chunk=response.structuredContent
                        _require(chunk["offset"]==offset and chunk["total_bytes"]==artifact["byte_size"]
                                 and chunk["sha256"]==artifact["sha256"], "Artifact chunk identity differs")
                        raw.extend(base64.b64decode(chunk["data"],validate=True))
                        _require(chunk["next_offset"]==len(raw),"Artifact offset does not match")
                        if chunk["eof"]:
                            break
                        _require(chunk["next_offset"] > offset,"Artifact stream did not advance")
                        offset=chunk["next_offset"]
                    else:
                        raise RuntimeError("Too many artifact chunks")
                    _require(len(raw)==artifact["byte_size"],"Artifact byte length differs")
                    _require(hashlib.sha256(raw).hexdigest()==artifact["sha256"],"Artifact hash does not match")
                    direct=asdict(analyze_topology(StructureGraph.load_json(str(fixture))))
                    _require(json.loads(raw)==json.loads(json.dumps(direct)),"MCP topology differs from the native SDK")
    print(json.dumps({"fibernet":fibernet.__version__,"protocol":init.protocolVersion,
        "source_files":len(expected),"provenance_sha256":digest,"nodes":graph["node_count"],
        "edges":graph["edge_count"],"artifact_bytes":len(raw),"artifact_sha256":artifact["sha256"],
        "native_topology_equal":True}))


def main():
    """Run the library's installed self-test without any input files."""
    from fibernet.core.material import Material
    from fibernet.gen.standard_lattice import octet_fcc_v1

    graph = octet_fcc_v1(a=.01, grid=(3, 3, 2), radius=.00025, material=Material())
    shape = (123, 516)
    _require((graph.num_nodes, graph.num_edges) == shape, "Check graph shape has changed")
    with tempfile.TemporaryDirectory(prefix="fibernet-mcp-doctor-") as directory:
        fixture = Path(directory).resolve() / "octet.json"
        graph.save_json(str(fixture))
        digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
        anyio.run(check, fixture, digest, shape)
