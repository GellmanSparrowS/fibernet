"""Real SDK test for tilted parallel members and two domain failures."""
import asyncio,base64,json,math,os,sys,tempfile
from itertools import product
from pathlib import Path

import numpy as np
from fibernet.core.structure_graph import StructureGraph
from fibernet_mcp.safety import canonical,sha
from fibernet_mcp.server import TREE
from fibernet_mcp.translated_transport import TOOL, candidate, parent_request, parent_result
from mcp import ClientSession,StdioServerParameters
from mcp.client.stdio import stdio_client

def graph(extra=False):
    g=StructureGraph(dimension=3,box_size=(2,2,2))
    g.metadata['coordinate_frame']='lab_xyz'
    a,b,c=[g.add_node(q) for q in ((0,0,0),(1,0,0),(1,1,0))]
    for n,m in [(a,b),(a,b),(b,c),(a,c)]:g.add_edge(n,m,allow_parallel=True)
    if extra:g.add_node((0,0,1.5))
    return g

async def run(root):
    graphs=[graph(),graph(True),graph()]
    graphs[2].metadata.clear()
    graphs[2].metadata.update(geometry={'coordinate_frame':'other_frame'})
    entries=[]
    for i,g in enumerate(graphs):
        f=root/f'graph-{i}.json'; data=canonical(g.to_dict());f.write_bytes(data)
        entries.append(dict(path=str(f),sha256=sha(data),length_unit='m',frame_id='lab_xyz'))
    m=root/'manifest.json';m.write_bytes(canonical(dict(graphs=entries,source_tree=TREE)))
    p=StdioServerParameters(command=sys.executable,args=['-B','-m','fibernet_mcp.server','--manifest',str(m),
        '--output-root',str(root),'--audit','audit.json','--enable-translated-transport-3d'],env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    async with stdio_client(p) as (r,w), ClientSession(r,w) as s:
        await s.initialize()
        cat=(await s.call_tool('fibernet_catalog',{})).structuredContent
        gold={}
        for i,(g, meta) in enumerate(zip(graphs,cat['graphs'])):
            ids=list(g.nodes); edges=list(g.edges)
            args=dict(graph_id=meta['graph_id'],frame_id='lab_xyz',length_unit='m', translations_m=[
            dict(node_id=j,value_m=[0,0,.5] if index==1 else [0,0,0]) for index,j in enumerate(ids)],
            reference_conductance_S=[dict(edge_id=j,value_S=k) for j,k in zip(edges,[1,3,5,2])],
            dirichlet_voltage_V=[dict(node_id=ids[0],value_V=0),dict(node_id=ids[2],value_V=1)])
            ok=await s.call_tool(TOOL,args)
            if i==2:
                assert ok.isError,ok
                e=ok.structuredContent['error']
                assert e['code']=='TRANSLATED_TRANSPORT_FRAME_MISMATCH' and e['category']=='contract',e
                gold['nested_frame_mismatch']=e['code']
                continue
            if i==1:
                assert ok.isError,ok
                e=ok.structuredContent['error'];assert e['code']=='TRANSLATED_TRANSPORT_FLOATING_COMPONENT' and e['category']=='domain',e
                gold['floating']=e['code'];continue
            assert not ok.isError,ok
            a=ok.structuredContent['artifact'];f=await s.call_tool('fibernet_artifact_read',{'artifact_id':a['artifact_id'],'offset':0})
            b=base64.b64decode(f.structuredContent['data'],validate=True);assert f.structuredContent['eof'] and sha(b)==a['sha256']
            tr=json.loads(b)['transport']
            assert set(tr['edge_ids'])==set(edges) and len(tr['edge_ids'])==4
            got=tr['dissipated_power_W'];expected=2+20/(9*math.sqrt(1.25))
            assert abs(got-expected)<1e-12,(got,expected)
            gold.update(analytic_effective_S=expected,native_effective_S=got)
            collapsed=args|{'translations_m':[dict(node_id=j,value_m=[-1,0,0] if index==1 else [0,0,0]) for index,j in enumerate(ids)]}
            fail=await s.call_tool(TOOL,collapsed);assert fail.isError
            e=fail.structuredContent['error'];assert e['code']=='TRANSLATED_TRANSPORT_INVALID_GEOMETRY' and e['category']=='domain',e
            gold['collapse']=e['code']
    # Bind the verifier to the staged source/controls, not to equal but empty
    # worker-originated arrays. Test valid request first to rule out a vacuous check.
    g=graphs[0]; source=canonical(g.to_dict()); meta=cat['graphs'][0]
    gid=meta['graph_id']; ids=list(g.nodes); edges=list(g.edges)
    args=dict(graph_id=gid,frame_id='lab_xyz',length_unit='m',
        translations_m=[dict(node_id=n,value_m=[0,0,0]) for n in ids],
        reference_conductance_S=[dict(edge_id=e,value_S=1) for e in edges],
        dirichlet_voltage_V=[dict(node_id=ids[0],value_V=0), dict(node_id=ids[-1],value_V=1)])
    request=parent_request(gid,meta,source,args)
    controls=canonical(request['controls'])
    artifact=json.loads(candidate(source,controls,source_digest=sha(source),request_digest=sha(controls),
                                  manifest_unit='m',manifest_frame='lab_xyz'))
    core={'mock_core_binding_for_verifier':'not a protocol fixture'}
    envelope=dict(source_sha256=sha(source),worker_request_sha256=sha(canonical(request)),
                  _core_provenance=core,translated_transport=artifact)
    assert parent_result(envelope,meta,source,request,core)==artifact
    from copy import deepcopy
    from fibernet_mcp.safety import ContractError
    mutations=0
    for field in ('node_ids','edge_ids','endpoints_by_id','conductance_S','translations_m','reference_conductance_S','input_sha256'):
        bad=deepcopy(envelope)
        result=bad['translated_transport']
        result['preparation'][field]=[] if field!='input_sha256' else '0'*64
        if field in result['transport']: result['transport'][field]=[]
        try: parent_result(bad,meta,source,request,core)
        except ContractError: mutations+=1
        else: raise AssertionError(field)
    gold['corrupted_bindings_refused']=mutations
    audit=json.loads((root/'audit.json').read_text())
    assert audit['artifacts']==1 and len(audit['workers'])==3 and all(x['reaped'] for x in audit['workers'])
    return gold|{'artifact_count':audit['artifacts']}
async def run_bcc(root):
    """Installed stdio and multi-chunk readback vs an independent graph DC solve."""
    root.mkdir()
    graph = StructureGraph(dimension=3, box_size=(3, 3, 3))
    graph.metadata.update(coordinate_frame="lab_xyz", length_unit="mm")
    corner = {q: graph.add_node(q) for q in product(range(4), repeat=3)}
    for q, i in corner.items():
        for axis in range(3):
            if q[axis] < 3:
                end = tuple(x + (j == axis) for j, x in enumerate(q))
                graph.add_edge(i, corner[end], n_internal=0)
    for cell in product(range(3), repeat=3):
        center = graph.add_node(tuple(x + .5 for x in cell))
        for local in product(range(2), repeat=3):
            graph.add_edge(center, corner[tuple(a + b for a, b in zip(cell, local))],
                           n_internal=0)

    xyz = {i: np.asarray(node.position) * .001 for i, node in graph.nodes.items()}
    ends = {i: (edge.node_i, edge.node_j) for i, edge in graph.edges.items()}
    assert len(xyz) == 91 and len(ends) == 360
    affine = np.array([[.032, .014, -.008], [-.011, .018, .004], [.022, -.016, -.025]])
    motion = {i: affine @ x for i, x in xyz.items()}
    conductance = {i: (.13 if .5*(xyz[a][1] + xyz[b][1]) < .0015 else .41)
                   for i, (a, b) in ends.items()}
    electrode = {i: (-.17 if x[0] == 0. else .29)
                 for i, x in xyz.items() if x[0] in (0., .003)}
    assert len(electrode) == 32

    source = root / "graph.json"
    raw = canonical(graph.to_dict())
    source.write_bytes(raw)
    manifest = root / "manifest.json"
    manifest.write_bytes(canonical(dict(source_tree=TREE, graphs=[
        dict(path=str(source), sha256=sha(raw), length_unit="mm", frame_id="lab_xyz"),
    ])))
    parameters = StdioServerParameters(command=sys.executable, args=[
        "-I", "-B", "-m", "fibernet_mcp.server", "--manifest", str(manifest),
        "--output-root", str(root), "--enable-translated-transport-3d",
    ], env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
    async with stdio_client(parameters) as (r, w), ClientSession(r, w) as session:
        await session.initialize()
        result = await session.call_tool("fibernet_catalog", {})
        graph_id = result.structuredContent["graphs"][0]["graph_id"]
        result = await session.call_tool(TOOL, dict(
            graph_id=graph_id, frame_id="lab_xyz", length_unit="mm",
            translations_m=[dict(node_id=i, value_m=motion[i].tolist()) for i in reversed(motion)],
            reference_conductance_S=[dict(edge_id=i, value_S=conductance[i]) for i in reversed(conductance)],
            dirichlet_voltage_V=[dict(node_id=i, value_V=v) for i, v in electrode.items()],
        ))
        assert not result.isError, result
        artifact = result.structuredContent["artifact"]
        chunks, offset = [], 0
        for _ in range(32):  # At most 1 MiB of public artifact data.
            result = await session.call_tool("fibernet_artifact_read", dict(
                artifact_id=artifact["artifact_id"], offset=offset,
            ))
            assert not result.isError, result
            item = result.structuredContent
            chunk = base64.b64decode(item["data"], validate=True)
            assert 0 < len(chunk) <= 32768
            chunks.append(chunk)
            offset += len(chunk)
            if item["eof"]:
                break
        else:
            raise AssertionError("artifact exceeded chunk budget")
    raw = b"".join(chunks)
    assert len(chunks) > 1 and sha(raw) == artifact["sha256"]
    dc = json.loads(raw)["transport"]
    nodes, edges = dc["node_ids"], dc["edge_ids"]
    assert len(nodes) == len(xyz) and set(nodes) == set(xyz)
    assert len(edges) == len(ends) and set(edges) == set(ends)
    assert len(dc["endpoints_by_id"]) == len(edges)
    index = {i: j for j, i in enumerate(nodes)}
    incidence = np.zeros((len(edges), len(nodes)))
    g_moved = np.zeros(len(edges))
    for j, (i, (a, b)) in enumerate(zip(edges, dc["endpoints_by_id"])):
        assert (a, b) == ends[i]
        incidence[j, index[a]], incidence[j, index[b]] = 1., -1.
        chord = xyz[b] - xyz[a]
        g_moved[j] = conductance[i] * np.linalg.norm(chord) / np.linalg.norm(chord + motion[b] - motion[a])
    laplacian = incidence.T @ (g_moved[:, None] * incidence)
    voltage = np.zeros(len(nodes))
    held = [index[i] for i in electrode]
    free = [index[i] for i in nodes if i not in electrode]
    voltage[held] = list(electrode.values())
    voltage[free] = np.linalg.solve(laplacian[np.ix_(free, free)],
                                   -laplacian[np.ix_(free, held)] @ voltage[held])
    current = g_moved * (incidence @ voltage)
    for field, expected in (("conductance_S", g_moved), ("voltage_V", voltage), ("current_A", current),
                            ("dissipated_power_W", current @ (incidence @ voltage))):
        np.testing.assert_allclose(dc[field], expected, rtol=0., atol=2e-12)
    return dict(nodes=len(nodes), edges=len(edges), chunks=len(chunks))


async def main():
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        result = await run(root)
        result["bcc"] = await run_bcc(root / "bcc")
        print(json.dumps(result, indent=2))
if __name__ == "__main__":
    asyncio.run(main())
