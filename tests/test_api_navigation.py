"""Provider-free checks for the generated, selective README navigation."""
import ast
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'update_api_navigation', ROOT / 'scripts/update_api_navigation.py')
NAV = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(NAV)


class APINavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.overlay = json.loads((ROOT / NAV.OVERLAY).read_text(encoding='utf-8'))
        cls.data = NAV.derive(ROOT, ROOT / NAV.OVERLAY, cls.overlay['sourceCommit'])
        cls.outputs = NAV.build_outputs(ROOT)

    def test_selected_interfaces_and_handoffs(self):
        self.assertEqual(len(self.data['groups']), 7)
        self.assertEqual(len(self.data['nodes']), len(self.overlay['nodes']))
        self.assertEqual(sum(e['type'] == 'dataflow' for e in self.data['edges']),
                         sum(e['type'] == 'dataflow' for e in self.overlay['edges']))
        self.assertEqual(self.overlay['canonicalRegistry'], 'code_registry.json')
        self.assertTrue(all(e['automatic'] is False for e in self.data['edges']
                            if e['type'] == 'dataflow'))

    def test_adhesion_handoffs_keep_the_physical_models_distinct(self):
        handoffs = {(e['source'], e['target']): e for e in self.data['edges']
                    if e['type'] == 'dataflow'}
        states = {'fiber_sphere_adhesion', 'fiber_strand_split', 'fiber_cohesive_junction',
                  'fiber_interlayer_init', 'fiber_interlayer_eval'}
        expected = {('graph', 'fiber_sphere_adhesion'), ('graph', 'fiber_strand_split'),
                    ('fiber_strand_split', 'fiber_sphere_adhesion'),
                    ('fiber_cohesive_junction', 'fiber_sphere_adhesion'),
                    ('graph', 'fiber_interlayer_init'), ('fiber_interlayer_init', 'fiber_interlayer_eval')}
        self.assertEqual({k for k in handoffs if states.intersection(k)}, expected)
        self.assertTrue(all(handoffs[k]['automatic'] is False for k in expected))
        seam = handoffs['fiber_strand_split', 'fiber_sphere_adhesion']['label']
        self.assertIn('recompute nodal masses', seam['en'])
        self.assertIn('重算节点质量', seam['zh'])
        records = {n['id']: n for n in self.data['nodes']}
        self.assertTrue(records['fiber_cohesive_junction']['publicExportUrl'].endswith(
            '/fibernet/sim/fiber_adhesion.py'))

    def test_vtu_routes_separate_original_polylines_from_solver_fields(self):
        nodes = {n['id']: n for n in self.data['nodes']}
        edges = {(e['source'], e['target']): e for e in self.data['edges']
                 if e['type'] == 'dataflow'}
        routes = {'vtu_line_fields', 'vtu_polyline_geometry'}
        expected = {('graph', 'vtu_line_fields'), ('graph', 'vtu_polyline_geometry'),
                    ('transport', 'vtu_line_fields')}
        self.assertEqual({key for key in edges if key[1] in routes}, expected)
        for key in expected:
            self.assertFalse(edges[key]['automatic'])
        for route, symbol in [('vtu_line_fields', 'write_vtu_bundle'),
                              ('vtu_polyline_geometry', 'write_polyline_vtu_bundle')]:
            self.assertEqual(nodes[route]['namespace'], 'fibernet.io.meshio_adapter.' + symbol)
        for lang, ids, fields in [('en', 'stable ID', 'solver fields'),
                                  ('zh', '稳定 ID', '求解字段')]:
            self.assertIn(ids, edges['transport', 'vtu_line_fields']['label'][lang])
            self.assertIn(fields, nodes['vtu_polyline_geometry']['caveat'][lang])

    def test_navigation_summary_counts_match_graph(self):
        groups, nodes = len(self.data['groups']), len(self.data['nodes'])
        n_handoffs = sum(e['type'] == 'dataflow' for e in self.data['edges'])
        en, zh = (NAV.section(self.data, lang) for lang in ('en', 'zh'))
        self.assertIn(f'Browse {nodes} representative interfaces across {groups} workflows.', en)
        self.assertIn(f'按 {groups} 类工作流程浏览 {nodes} 个代表性接口。', zh)
        self.assertIn(f'All documented handoffs · {n_handoffs} relations', en)
        self.assertIn(f'完整数据传递表 · {n_handoffs} 条', zh)

    def test_pore_flow_and_modal_paths_keep_inputs_distinct(self):
        by_id = {node['id']: node for node in self.data['nodes']}
        handoffs = {(e['source'], e['target']): e for e in self.data['edges']
                    if e['type'] == 'dataflow'}
        for pair in (('tet4_pore_wall', 'tet4_static_pore'),
                     ('tet4_static_pore', 'tet4_open_matched'),
                     ('tet4_bundle', 'tet4_open_single'),
                     ('tet4_bundle', 'tet4_periodic_stokes'),
                     ('tet4_bundle', 'tet4_open_sweep'),
                     ('tet4_bundle', 'tet4_modal')):
            self.assertIs(handoffs[pair]['automatic'], False)
        self.assertNotIn(('tet4_open_matched', 'tet4_open_sweep'), handoffs)
        self.assertNotIn(('tet4_open_single', 'tet4_open_sweep'), handoffs)
        self.assertEqual(by_id['tet4_open_single']['namespace'],
                         'fibernet.sim.tet4_open_stokes.solve_open_pressure_stokes')
        periodic = by_id['tet4_periodic_stokes']
        self.assertEqual(periodic['namespace'], 'fibernet.sim.tet4_pore.solve_x_periodic_stokes')
        self.assertIn('matching cap triangulations', periodic['input']['en'])
        self.assertIn('(Pa/m)', periodic['input']['en'])
        self.assertIn('(Pa)', by_id['tet4_open_single']['input']['en'])
        self.assertNotIn(('tet4_static_pore', 'tet4_periodic_stokes'), handoffs)
        self.assertIn('full P2 velocity is opt-in', by_id['tet4_open_single']['output']['en'])
        self.assertIn('完整 P2', by_id['tet4_open_single']['output']['zh'])
        self.assertIn('No velocity field', by_id['tet4_open_sweep']['caveat']['en'])
        self.assertIn('reference/deformed order', by_id['tet4_open_matched']['output']['en'])
        self.assertNotIn(('tet4_static', 'tet4_modal'), handoffs)
        self.assertIn('PoreWallMotion.solve_static_and_deform',
                      by_id['tet4_static_pore']['namespace'])
        self.assertIn('kg/m³', by_id['tet4_modal']['input']['en'])

    def test_prescribed_current_solid_dc_is_terminal_only(self):
        nodes, handoffs, _, _ = NAV.relationships(self.data)
        node = nodes['tet4_terminal_dc']
        self.assertEqual(node['namespace'], 'fibernet.sim.tet4_dc.solve_terminal_dc_tet4')
        self.assertTrue(node['docsUrl'].endswith(
            'TET4_DC_JOULE.md#calculate-four-terminal-voltage-directly-from-the-drive-current'))
        self.assertIn('fixed-voltage', nodes['tet4_dc']['description']['en'])
        self.assertIn('固定电压', nodes['tet4_dc']['description']['zh'])
        self.assertIn('No spatial fields', node['caveat']['en'])
        self.assertIn('不返回空间场', node['caveat']['zh'])
        for language in ('en', 'zh'):
            for unit in ('S/m', 'A'):
                self.assertIn(unit, node['input'][language])
            self.assertIn('Tet4TerminalDCResult', node['output'][language])
        inputs = [edge for edge in handoffs if edge['target'] == node['id']]
        self.assertCountEqual(
            [(edge['source'], edge['automatic']) for edge in inputs],
            [('tet4_bundle', False), ('tet4_static', False)],
        )
        outputs = [edge for edge in handoffs if edge['source'] == node['id']]
        self.assertEqual([(edge['target'], edge['automatic']) for edge in outputs],
                         [('tet4_dc', False)])
        self.assertIn('sense pads', outputs[0]['label']['en'])
        self.assertIn('感测电极', outputs[0]['label']['zh'])

    def test_finite_solid_resistance_comparison_has_explicit_inputs(self):
        nodes = {n['id']: n for n in self.data['nodes']}
        edges = {(e['source'], e['target']): e for e in self.data['edges'] if e['type'] == 'dataflow'}
        target = 'tet4_dc_attribution'
        self.assertEqual(nodes[target]['namespace'],
                         'fibernet.sim.tet4_resistance_attribution.compare_tet4_resistance')
        for source in ('tet4_bundle', 'tet4_static'):
            self.assertIs(edges[source, target]['automatic'], False)
        self.assertNotIn(('tet4_dc', target), edges)
        self.assertIn('node_ids', edges['tet4_static', target]['label']['en'])
        self.assertIn('interaction', nodes[target]['output']['en'])
        self.assertIn('same conductivity table', nodes[target]['caveat']['en'])

    def test_shared_doc_and_export_links_resolve_to_the_same_destinations(self):
        for language in ('en', 'zh'):
            section = NAV.section(self.data, language)
            for kind, attr, label in (
                ('doc', 'docsUrl', '文档' if language == 'zh' else 'Documentation'),
                ('export', 'publicExportUrl', '公共导出' if language == 'zh' else 'Public export'),
            ):
                prefix = f'{language[0]}{kind[0]}'
                definitions = re.findall(r'^\[(' + prefix + r'\d+)\]: (\S+)$',
                                         section, flags=re.MULTILINE)
                targets = dict(definitions)
                self.assertEqual(len(targets), len(definitions))
                self.assertEqual(len(set(targets.values())), len(targets))
                for node in self.data['nodes']:
                    start = section.index(f'<a name="api-{language}-{node["id"]}"></a>')
                    end = section.find('<a name=', start + 1)
                    entry = section[start:None if end < 0 else end]
                    refs = re.findall(r'\[' + label + r'\]\[(' + prefix + r'\d+)\]', entry)
                    self.assertEqual(len(refs), 1)
                    self.assertEqual(targets[refs[0]], node[attr])

    def test_surface_load_routes_distinguish_traction_and_ordered_cases(self):
        nodes = {n['id']: n for n in self.data['nodes']}
        edges = {(e['source'], e['target']): e for e in self.data['edges'] if e['type'] == 'dataflow'}
        traction, cases = 'tet4_surface_traction', 'tet4_static_load_cases'
        expected = {('tet4_bundle', traction), (traction, 'tet4_static'),
                    (traction, 'tet4_static_pore'), ('tet4_bundle', cases), (traction, cases)}
        self.assertEqual({pair for pair in edges if {traction, cases}.intersection(pair)}, expected)
        self.assertTrue(all(edges[pair]['automatic'] is False for pair in expected))
        self.assertEqual(nodes[traction]['namespace'], 'fibernet.sim.tet4_loads.nodal_forces_from_traction')
        self.assertEqual(nodes[cases]['namespace'], 'fibernet.sim.tet4.solve_static_tet4_load_cases')
        self.assertTrue(nodes[traction]['docsUrl'].endswith('/docs/TET4_TRACTION.md'))
        self.assertIn('in Pa', nodes[traction]['input']['en'])
        self.assertIn('in N', nodes[traction]['output']['en'])
        self.assertIn('zero-displacement', nodes[cases]['input']['en'])
        self.assertIn('force_cases', edges[traction, cases]['label']['en'])

    def test_beam_fracture_routes_do_not_imply_solid_cracks(self):
        nodes = {n['id']: n for n in self.data['nodes']}
        edges = {(e['source'], e['target']): e for e in self.data['edges'] if e['type'] == 'dataflow'}
        method = 'beam_fracture'
        expected = {('graph', method), (method, 'transport')}
        self.assertEqual({pair for pair in edges if method in pair}, expected)
        self.assertTrue(all(edges[pair]['automatic'] is False for pair in expected))
        self.assertEqual(nodes[method]['namespace'], 'fibernet.sim.fracture.FractureSolver.run')
        self.assertIn('not a continuum crack tip', nodes[method]['caveat']['en'])
        handoff = edges[method, 'transport']['label']['en']
        self.assertIn('original sorted edge IDs', handoff)
        self.assertIn('fixed geometry and electrodes', handoff)

    def test_generated_files_are_current(self):
        self.assertEqual(set(self.outputs), {NAV.GUIDE, NAV.GUIDE_ZH, *NAV.ASSETS})
        for name, text in self.outputs.items():
            with self.subTest(path=name):
                self.assertEqual((ROOT / name).read_bytes(), text.encode('utf-8'))

    def test_namespaces_and_legacy_aliases(self):
        for language in ('en', 'zh'):
            section = NAV.section(self.data, language)
            for node in self.data['nodes']:
                with self.subTest(language=language, api=node['id']):
                    self.assertIn('`' + node['namespace'] + '`', section)
        by_id = {n['id']: n for n in self.data['nodes']}
        self.assertEqual(by_id['rl_train']['namespace'], 'fibernet.rl.train_rl')
        self.assertEqual(by_id['legacy_rl']['namespace'], 'fibernet.train_rl')
        self.assertIn('NotImplementedError', by_id['legacy_rl']['output']['en'])

    def test_source_declaration_checks_kind_and_ambiguity(self):
        simple = ast.parse("class Demo:\n    def run(self): pass\n")
        spec = dict(kind="method", registryKey="fibernet/demo.py",
                    sourceSymbol="Demo", publicNamespace="fibernet.Demo.run")
        self.assertEqual(NAV.declaration(simple, spec), 2)
        self.assertEqual(NAV.declaration(simple, dict(spec, kind="class")), 1)
        for change, error in [
                (dict(kind="function"), "Source kind mismatch"),
                (dict(kind="alias"), "Unknown source kind"),
                (dict(kind=["method"]), "Unknown source kind"),
                (dict(publicNamespace="fibernet.Demo.missing"), "Method missing"),
                (dict(sourceSymbol="Missing"), "Source symbol missing")]:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                NAV.declaration(simple, dict(spec, **change))
        with self.assertRaisesRegex(ValueError, "Source kind mismatch"):
            NAV.declaration(ast.parse("def Demo(): pass"), spec)
        with self.assertRaisesRegex(ValueError, "Source symbol ambiguous"):
            NAV.declaration(ast.parse("class Demo: pass\nclass Demo: pass\n"), spec)
        with self.assertRaisesRegex(ValueError, "Method ambiguous"):
            NAV.declaration(ast.parse("class Demo:\n    def run(self): pass\n"
                                      "    def run(self): pass\n"), spec)
        self.assertEqual(NAV.declaration(ast.parse("async def demo(): pass"),
                         dict(spec, kind="function", sourceSymbol="demo")), 1)

    def test_source_identity_and_illustrative_syntax(self):
        prefix = ('https://github.com/GellmanSparrowS/fibernet/blob/'
                  + self.overlay['sourceCommit'] + '/')
        for node in self.data['nodes']:
            raw = (ROOT / node['sourcePath']).read_bytes()
            self.assertEqual(node['sourceSha256'], hashlib.sha256(raw).hexdigest())
            for key in ('sourceUrl', 'docsUrl', 'publicExportUrl'):
                self.assertTrue(node[key].startswith(prefix))
            self.assertTrue((ROOT / node['publicExportUrl'][len(prefix):]).is_file())
            if 'example' in node:
                ast.parse(node['example'])  # Syntax only; never execute an example.

    def test_surrounding_readme_is_preserved(self):
        current = (ROOT / NAV.GUIDE).read_bytes().decode('utf-8')
        self.assertEqual(NAV.strip_navigation(current),
                         NAV.strip_navigation(self.outputs[NAV.GUIDE]))
        for language in ('en', 'zh'):
            self.assertEqual(current.count('<!-- api-navigation:' + language + ':start -->'), 1)
            self.assertEqual(current.count('<!-- api-navigation:' + language + ':end -->'), 1)
        self.assertEqual(NAV.build_outputs(ROOT), self.outputs)

    def test_standalone_chinese_parity_and_preservation(self):
        standalone = (ROOT / NAV.GUIDE_ZH).read_bytes().decode('utf-8')
        self.assertEqual(NAV.strip_navigation(standalone),
                         NAV.strip_navigation(self.outputs[NAV.GUIDE_ZH]))
        start, end = '<!-- locale:zh:start -->', '<!-- locale:zh:end -->'
        inline = self.outputs[NAV.GUIDE].split(start, 1)[1].split(end, 1)[0].strip()
        separate = standalone.split(start, 1)[1].split(end, 1)[0].strip()
        self.assertEqual(inline, separate)

    def test_lf_and_crlf_preserve_all_non_navigation_bytes(self):
        for newline in ('\n', '\r\n'):
            original = newline.join(('prefix  \t', '<!-- locale:en:start -->',
                                      'body  ', '<!-- locale:en:end -->', 'tail'))
            actual = NAV.insert_section(original, 'en', 'one\ntwo\n')
            with self.subTest(newline=repr(newline)):
                self.assertEqual(NAV.strip_navigation(actual).encode('utf-8'),
                                 original.encode('utf-8'))
                self.assertIn('one' + newline + 'two' + newline, actual)
                if newline == '\r\n':
                    self.assertNotIn('\n', actual.replace('\r\n', ''))

    def test_other_whitespace_is_not_normalized(self):
        first = 'prefix \n<!-- locale:en:start -->\nbody\n'
        second = first.replace('prefix ', 'prefix  ')
        left = NAV.insert_section(first, 'en', 'guide\n')
        right = NAV.insert_section(second, 'en', 'guide\n')
        self.assertNotEqual(left.encode('utf-8'), right.encode('utf-8'))
        self.assertEqual(NAV.strip_navigation(right), second)

    def test_explicit_navigation_slot_preserves_quick_start_order(self):
        for newline in ('\n', '\r\n'):
            original = newline.join(('<!-- locale:en:start -->', 'Quick start',
                                      '<details><summary>API</summary>',
                                      '<!-- api-navigation:en:slot -->',
                                      '</details>', '<!-- locale:en:end -->'))
            actual = NAV.insert_section(original, 'en', 'guide\n')
            with self.subTest(newline=repr(newline)):
                self.assertEqual(NAV.strip_navigation(actual), original)
                self.assertLess(actual.index('Quick start'), actual.index('guide'))
                self.assertLess(actual.index('<summary>API'), actual.index('guide'))
                self.assertLess(actual.index('guide'), actual.index('</details>'))
        duplicate = original.replace('<!-- api-navigation:en:slot -->',
                                     '<!-- api-navigation:en:slot -->' * 2)
        with self.assertRaisesRegex(ValueError, 'Duplicate navigation slot'):
            NAV.insert_section(duplicate, 'en', 'guide')
        for bad in (original.replace('<!-- locale:en:start -->', ''),
                    original + '<!-- locale:en:start -->'):
            with self.assertRaisesRegex(ValueError, 'exactly one locale anchor'):
                NAV.insert_section(bad, 'en', 'guide')

    def test_mixed_line_endings_reject(self):
        for text in ('prefix\r\n<!-- locale:en:start -->\nbody',
                     'prefix\r<!-- locale:en:start -->'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                NAV.insert_section(text, 'en', 'guide\n')

    def test_bad_markers_reject(self):
        for value in ('<!-- api-navigation:en:start -->',
                      '<!-- api-navigation:en:end -->',
                      '<!-- api-navigation:en:end --><!-- api-navigation:en:start -->',
                      '<!-- api-navigation:en:start --><!-- api-navigation:en:start -->'
                      '<!-- api-navigation:en:end --><!-- api-navigation:en:end -->'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                NAV.strip_navigation(value)

    def test_input_and_handoff_contracts(self):
        by_id = {n['id']: n for n in self.data['nodes']}
        self.assertIn('Original graph', by_id['joule']['input']['en'])
        self.assertIn('endpoint_weights', by_id['joule']['input']['en'])
        self.assertIn('maximum_bond_length_m', by_id['lammps_prepare']['input']['en'])
        self.assertIn('train(X, Y)', by_id['regressor']['input']['en'])
        edge = next(e for e in self.data['edges'] if e['source'] == 'light_features'
                    and e['target'] == 'regressor')
        self.assertIn('stack 14-element vectors into X rows', edge['label']['en'])

    def test_inverse_target_names_match_source_in_both_languages(self):
        tree = ast.parse((ROOT / 'fibernet/ml/curve_inverse.py').read_text(encoding='utf-8'))
        targets = set()
        for node in tree.body:
            if (isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
                    and any(isinstance(t, ast.Name) and t.id in ('TARGETS', 'SCALARS')
                            for t in node.targets)):
                targets.update(ast.literal_eval(key) for key in node.value.keys)
        self.assertTrue(targets)
        node = next(n for n in self.data['nodes'] if n['id'] == 'curve_inverse')
        for language in ('en', 'zh'):
            with self.subTest(language=language):
                self.assertIn('.run(target_name=..., evaluator=...)', node['input'][language])
                for name in targets:
                    self.assertIn('`' + name + '`', node['input'][language])
                for token in ('unit_keys', 'fixed_unit', 'evaluator(graph, target_name)',
                              '(objective_to_minimize, run)'):
                    self.assertIn(token, node['caveat'][language])
        self.assertIn('Target-curve arrays are not accepted', node['caveat']['en'])
        self.assertIn('不接受目标曲线数组', node['caveat']['zh'])
        for language, phrases in (
                ('en', ('must return', 'finite scalar objective', 'lower is better',
                        'Negate a custom maximization score')),
                ('zh', ('必须返回', '有限标量', '越小越好', '自定义最大化分数应先取负'))):
            for phrase in phrases:
                self.assertIn(phrase, node['caveat'][language])

    def test_geometry_handoffs_are_explicit_in_both_languages(self):
        by_id = {n['id']: n for n in self.data['nodes']}
        edges = {(e['source'], e['target']): e for e in self.data['edges']
                 if e['type'] == 'dataflow'}
        for language in ('en', 'zh'):
            with self.subTest(language=language):
                for token in ('XY', 'internal_points', 'ReducedBeamConfig'):
                    self.assertIn(token, by_id['reduced']['input'][language])
                for node_id in ('simulate', 'taichi'):
                    for token in ('reject_internal_points', 'endpoint_chord'):
                        self.assertIn(token, by_id[node_id]['caveat'][language])
                        self.assertIn(token, edges['graph', 'simulate']['label'][language])
                for token in ('XY', 'internal_points'):
                    self.assertIn(token, edges['graph', 'reduced']['label'][language])
        for language, phrase in (('en', 'graph nodes and straight edges'),
                                 ('zh', '实际图节点与直边')):
            self.assertIn(phrase, by_id['reduced']['caveat'][language])
            self.assertIn(phrase, edges['graph', 'reduced']['label'][language])

    def test_whole_network_mechanoelectric_handoffs_are_explicit(self):
        nodes, handoffs, _, _ = NAV.relationships(self.data)
        edges = {(e['source'], e['target']): e for e in handoffs}
        self.assertNotIn(('tet4_static', 'transport'), edges)
        self.assertNotIn(('edge_materials', 'tet4_static'), edges)
        for key in (('edge_materials', 'fem'), ('sim_result', 'deformed_transport_3d'),
                    ('deformed_transport_3d', 'transport'), ('tet4_bundle', 'tet4_static'),
                    ('tet4_static', 'tet4_dc')):
            self.assertIs(edges[key]['automatic'], False)
        self.assertIn("material_mode='graph'", edges['edge_materials', 'fem']['label']['en'])
        self.assertIn("material_mode='graph'", edges['edge_materials', 'fem']['label']['zh'])
        for language in ('en', 'zh'):
            self.assertIn('S/m', nodes['tet4_dc']['input'][language])
            self.assertIn('in S;' if language == 'en' else '（S）', edges['deformed_transport_3d', 'transport']['label'][language])
        self.assertNotIn(('edge_materials', 'simulate'), edges)
        for language in ('en', 'zh'):
            self.assertIn("length_unit='m'", edges['edge_materials', 'fem']['label'][language])
        for language, tokens in ('en', ('node IDs', 'metres to mesh units')), (
                'zh', ('参考节点 ID', '米换为网格单位')):
            for token in tokens:
                self.assertIn(token, edges['tet4_static', 'tet4_dc']['label'][language])
        self.assertIn('orientation', edges['tet4_static', 'tet4_dc']['label']['en'])
        self.assertIn('单元取向', edges['tet4_static', 'tet4_dc']['label']['zh'])

    def test_geometry_boundaries_distinguish_preserved_and_rejected_inputs(self):
        nodes = {n["id"]: n for n in self.data["nodes"]}
        edges = {(e["source"], e["target"]): e for e in self.data["edges"]
                 if e["type"] == "dataflow"}
        for lang, internal, retain, reject in (
            ("en", "internal edge points", "without collapsing", "rejects them"),
            ("zh", "含内部点的边会被拒绝", "保留", "拒绝"),
        ):
            self.assertIn(internal, nodes["fem"]["caveat"][lang])
            self.assertIn(retain, edges["tile", "graph"]["label"][lang])
            self.assertIn(reject, edges["graph", "features94"]["label"][lang])
        guide = (ROOT / "docs/API_LAYERS.md").read_text(encoding="utf-8")
        for name in ("test_fem_curved_geometry.py", "test_tiling_physical_multiedges.py",
                     "test_graph_feature_topology_contract.py",
                     "test_graph_feature_3d_topology_contract.py"):
            self.assertIn(f"(../tests/{name})", guide)
            self.assertTrue((ROOT / "tests" / name).is_file())

    def _resolve_compact_entry_links(self, section, language):
        # A single Markdown reference per stable target; resolve uses before
        # applying direction/count/anchor checks and reject duplicates.
        code = language[0]
        definitions = re.findall(r'^\[(' + code + r'\d+)\]: (#user-content-api-[^\s]+)$',
                                 section, re.MULTILINE)
        expected = {f"{code}{i}": NAV.entry_href(n["id"], language)
                    for i, n in enumerate(self.data["nodes"], 1)}
        self.assertEqual(len(definitions), len(expected))
        self.assertEqual(dict(definitions), expected)
        return re.sub(r'(\[`[^`]+`\])\[(' + code + r'\d+)\]',
                      lambda m: m[1] + '(' + expected[m[2]] + ')', section)

    def test_entry_anchors_and_relationship_destinations(self):
        by_id = {n['id']: n for n in self.data['nodes']}
        labels = [node['label'] for node in by_id.values()]
        self.assertEqual(len(labels), len(set(labels)))
        pattern = r'<a name="(api-(?:en|zh)-[a-z][a-z0-9_]*)"></a>'
        for language in ('en', 'zh'):
            source_refs = {n["id"]: f"{language[0]}s{i}"
                           for i, n in enumerate(self.data["nodes"], 1)}
            section = self._resolve_compact_entry_links(NAV.section(self.data, language), language)
            anchors = re.findall(pattern, section)
            expected = {NAV.entry_anchor(n['id'], language) for n in self.data['nodes']}
            self.assertEqual(len(anchors), len(expected))
            self.assertEqual(set(anchors), expected)
            chunks = re.split(pattern, section)
            entries = dict(zip(chunks[1::2], chunks[2::2]))
            for node in self.data['nodes']:
                entry = entries[NAV.entry_anchor(node['id'], language)]
                self.assertIn(f'`{node["namespace"]}`', entry)
                expected_links = []
                for edge in self.data['edges']:
                    if edge['type'] != 'dataflow' or node['id'] not in (edge['source'], edge['target']):
                        continue
                    other_id = edge['target'] if edge['source'] == node['id'] else edge['source']
                    other = by_id[other_id]
                    href = NAV.entry_href(other_id, language)
                    expected_links.append((other['label'], href))
                    direction = '→' if edge['source'] == node['id'] else '←'
                    suffix = f'- {direction} [`{other["label"]}`]({href})\n'
                    self.assertIn(suffix, entry)
                actual_links = re.findall(r'\[`([^`]+)`\]\((#user-content-api-[^)]+)\)', entry)
                self.assertCountEqual(actual_links, expected_links)
                source_label = 'Source' if language == 'en' else '源码'
                if expected_links:
                    self.assertIn(f'[{source_label}][{source_refs[node["id"]]}]', entry)
                    self.assertEqual(section.count(
                        f'[{source_refs[node["id"]]}]: {node["sourceUrl"]}'), 1)
                else:
                    self.assertIn(f'[{source_label}]({node["sourceUrl"]})', entry)
        for path, count in ((NAV.GUIDE, 2 * len(by_id)), (NAV.GUIDE_ZH, len(by_id))):
            anchors = re.findall(pattern, self.outputs[path])
            self.assertEqual(len(anchors), count)
            self.assertEqual(len(set(anchors)), count)
        self.assertNotIn('name="api-en-', self.outputs[NAV.GUIDE_ZH])

    def test_anchor_validation_and_static_wording(self):
        self.assertEqual(NAV.entry_anchor('curve_inverse', 'en'), 'api-en-curve_inverse')
        self.assertEqual(NAV.entry_anchor('curve_inverse', 'zh'), 'api-zh-curve_inverse')
        self.assertEqual(NAV.entry_href('curve_inverse', 'en'), '#user-content-api-en-curve_inverse')
        self.assertEqual(NAV.entry_href('curve_inverse', 'zh'), '#user-content-api-zh-curve_inverse')
        for node_id, language in (('Graph', 'en'), ('x/y', 'en'), ('', 'en'), ('graph', 'fr')):
            with self.subTest(node_id=node_id, language=language), self.assertRaises(ValueError):
                NAV.entry_anchor(node_id, language)
            with self.subTest(node_id=node_id, language=language), self.assertRaises(ValueError):
                NAV.entry_href(node_id, language)
        for language, phrase in (('en', 'static directed chord summary'), ('zh', '静态有向弦图')):
            self.assertIn(phrase, NAV.section(self.data, language))

    def test_github_sanitized_relationship_targets_match_authored_names(self):
        for language in ('en', 'zh'):
            section = self._resolve_compact_entry_links(NAV.section(self.data, language), language)
            anchors = set(re.findall(r'<a name="(api-(?:en|zh)-[a-z][a-z0-9_]*)"></a>', section))
            links = re.findall(r'\]\((#user-content-api-[^)]+)\)', section)
            # Each handoff links both table endpoints and both detail entries.
            _, handoffs, _, ownership = NAV.relationships(self.data)
            self.assertEqual(len(links), 4 * len(handoffs) + 2 * len(ownership))
            self.assertNotRegex(section, r'\]\(#api-(?:en|zh)-')
            self.assertNotIn('#user-content-user-content-', section)
            self.assertNotIn('<a name="user-content-', section)
            prefix = '#user-content-'
            for href in links:
                self.assertTrue(href.startswith(prefix))
                authored = href[len(prefix):]  # Strip this exact prefix once only.
                self.assertIn(authored, anchors)
                self.assertTrue(authored.startswith('api-' + language + '-'))
            self.assertIn('](#user-content-api-' + language + '-graph)', section)

    def test_chord_projection_accounts_for_all_typed_edges(self):
        nodes, handoffs, pairs, ownership = NAV.relationships(self.data)
        expected = Counter((nodes[e['source']]['group'], nodes[e['target']]['group'])
                           for e in self.data['edges'] if e['type'] == 'dataflow')
        self.assertEqual({(s, t): count for s, t, count in pairs}, dict(expected))
        self.assertEqual(len(handoffs), sum(expected.values()))
        self.assertTrue(any(s != t for s, t in expected))
        self.assertTrue(any(s == t for s, t in expected))
        self.assertEqual({(e['source'], e['target']) for e in ownership},
                         {('graph', 'snode'), ('graph', 'sedge')})
        memberships = [e for e in self.data['edges'] if e['type'] == 'containment'
                       and e['source'] not in nodes]
        self.assertEqual(len(memberships), len(nodes))
        self.assertEqual({(e['source'], e['target']) for e in memberships},
                         {(n['group'], n['id']) for n in nodes.values()})
        self.assertEqual(len(self.data['edges']), len(handoffs) + len(ownership) + len(memberships))
        self.assertEqual(NAV.relationships(self.data), NAV.relationships(self.data))

    def test_chord_svg_directions_counts_and_linear_labels(self):
        _, _, pairs, _ = NAV.relationships(self.data)
        expected = {(s, t): str(count) for s, t, count in pairs}
        for language in ('en', 'zh'):
            root = ET.fromstring(NAV.overview(self.data, language))
            paths = [e for e in root.iter() if 'data-source' in e.attrib]
            self.assertEqual(len(paths), len(expected))
            self.assertEqual({(p.attrib['data-source'], p.attrib['data-target']):
                              p.attrib['data-count'] for p in paths}, expected)
            self.assertTrue(all(p.attrib['marker-end'] == 'url(#arrow)' for p in paths))
            labels = ' '.join(''.join(e.itertext()) for e in root.iter()
                              if e.tag.rsplit('}', 1)[-1] == 'text')
            for group in self.data['groups']:
                self.assertIn(group['title'][language], labels)
                within = int(expected.get((group['id'], group['id']), '0'))
                phrase = f'组内 {within} 条' if language == 'zh' else f'{within} within'
                self.assertIn(phrase, labels)
            cross_count = sum(count for s, t, count in pairs if s != t)
            within_count = sum(count for s, t, count in pairs if s == t)
            total = cross_count + within_count
            if language == 'zh':
                self.assertIn(f'跨组 {cross_count} 条 + 组内 {within_count} 条 = {total} 条', labels)
            else:
                self.assertIn(f'{cross_count} cross-workflow + {within_count} within = {total} handoffs',
                              labels)

    def test_linear_handoff_list_has_one_row_per_edge_and_sources(self):
        nodes, handoffs, _, ownership = NAV.relationships(self.data)
        for language in ('en', 'zh'):
            source_refs = {n["id"]: f"{language[0]}s{i}"
                           for i, n in enumerate(self.data["nodes"], 1)}
            block = self._resolve_compact_entry_links(NAV.handoff_list(self.data, language), language)
            rows = [line for line in block.splitlines() if line.startswith('| [`')]
            self.assertEqual(len(rows), len(handoffs))
            for row, edge in zip(rows, handoffs):
                for key in ('source', 'target'):
                    node_id = edge[key]
                    href = NAV.entry_href(node_id, language)
                    self.assertIn(f'[`{nodes[node_id]["label"]}`]({href})', row)
                    self.assertIn(f'[{source_refs[node_id]}]', row)
                    self.assertIn(f'[{source_refs[node_id]}]: {nodes[node_id]["sourceUrl"]}', block)
                self.assertIn(edge['label'][language].replace('|', r'\|').replace('\n', ' '), row)
            self.assertEqual(len([line for line in block.splitlines() if line.startswith('- [`')]),
                             len(ownership))
            self.assertIn('containment', block)
            self.assertIn('dataflow', block)
            self.assertNotIn('<a name=', block)
            self.assertNotIn('api-' + ('zh' if language == 'en' else 'en') + '-', block)

    def test_chord_payload_and_no_external_svg_resources(self):
        # Growth allowance relative to the accepted 1353 baseline; not whole-repo size.
        baselines = {NAV.GUIDE: 157596, NAV.GUIDE_ZH: 77775}
        for name, baseline in baselines.items():
            lf = self.outputs[name].replace('\r\n', '\n')
            for newline, output in (('LF', lf), ('CRLF', lf.replace('\n', '\r\n'))):
                with self.subTest(name=name, newline=newline):
                    self.assertLessEqual(len(output.encode('utf-8')), baseline + 80 * 1024)
        for name in NAV.ASSETS:
            raw = self.outputs[name]
            self.assertLessEqual(len(raw.encode('utf-8')), 16 * 1024)
            self.assertNotRegex(raw, r'https?://(?!www\.w3\.org/2000/svg)')
            root = ET.fromstring(raw)
            self.assertFalse(any(e.tag.rsplit('}', 1)[-1] in
                                 {'image', 'use', 'style', 'foreignObject', 'script', 'a'}
                                 for e in root.iter()))

    def test_native_markup_and_svg(self):
        readme = self.outputs[NAV.GUIDE]
        self.assertEqual(readme.count('<details'), readme.count('</details>'))
        self.assertNotRegex(readme.lower(), r'<(?:script|iframe|style)\b')
        for name in NAV.ASSETS:
            root = ET.fromstring(self.outputs[name])
            self.assertEqual(root.attrib['viewBox'], '0 0 1200 748')
            self.assertFalse(any(e.tag.rsplit('}', 1)[-1] in
                                 {'script', 'foreignObject', 'a'} for e in root.iter()))

    def test_read_only_standard_library_derivation(self):
        before = (ROOT / 'code_registry.json').read_bytes()
        NAV.build_outputs(ROOT)
        self.assertEqual(before, (ROOT / 'code_registry.json').read_bytes())
        tree = ast.parse((ROOT / 'scripts/update_api_navigation.py').read_text(encoding='utf-8'))
        allowed = {'__future__', 'argparse', 'ast', 'hashlib', 'html', 'json', 'math', 're', 'pathlib'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertTrue(all(n.name.split('.')[0] in allowed for n in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertIn(node.module.split('.')[0], allowed)


if __name__ == '__main__':
    unittest.main(verbosity=2)
