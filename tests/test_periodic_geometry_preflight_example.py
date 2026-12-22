import unittest
from unittest.mock import patch
import numpy as np
from fibernet import StructureGraph
from fibernet.sim.voxel_pore import rasterize_periodic_fiber_pore
from examples.periodic_geometry_preflight import periodic_preflight


def fixture(points,ends,radii=None,shifts=None,scale=1.):
    nodes=[2**54+2+3*i for i in range(len(points))]
    ids=[2**55+5+7*i for i in range(len(ends))]
    if radii is None:
        radii=[.025]*len(ids)
    graph=StructureGraph.from_dict(dict(dimension=3,
        nodes=[dict(id=k,position=(scale*np.asarray(p)).tolist()) for k,p in zip(nodes,points)],
        edges=[dict(id=e,node_i=nodes[i],node_j=nodes[j],radius=scale*r)
               for e,(i,j),r in zip(ids,ends,radii)]))
    return ids,graph,dict(zip(ids,shifts or []))


class Preflight(unittest.TestCase):
    def test_separation_and_crossing(self):
        for z, kind in ((.22,'nonincident_capsule_overlap'),
                        (.2,'nonincident_centerline_near_crossing'),(.3,None),
                        (.25,'near_tangent_unresolved')):
            ids,g,s=fixture([(.2,.4,.2),(.8,.4,.2),(.5,.2,z),(.5,.8,z)],[(0,1),(2,3)])
            out=periodic_preflight(g,[1]*3,s,length_unit='mm')
            if kind is None:
                self.assertEqual(out['hits'],[])
            else:
                self.assertEqual(len(out['hits']),1)
                hit=out['hits'][0]
                self.assertEqual(hit['kind'],kind)
                self.assertEqual(hit['edge_ids'],tuple(ids))
                self.assertAlmostEqual(hit['distance_m'],abs(z-.2)*1e-3)

    def test_intended_node_and_extended_shingling(self):
        for p, kind in (((.2,.6,.2),'shared_endpoint_no_two_sided_overlap_detected'),((.65,.205,.2),'incident_overlap_beyond_joint')):
            ids,g,s=fixture([(.2,.2,.2),(.8,.2,.2),p],[(0,1),(0,2)])
            hits=periodic_preflight(g,[1]*3,s,length_unit='mm')['hits']
            self.assertEqual([h['kind'] for h in hits],[kind])

    def test_nonincident_boundary_cross_and_reversed_duplicate(self):
        points=[(.8,.4,.2),(.2,.4,.2),(.05,.2,.2),(.05,.8,.2)]
        ids,g,s=fixture(points,[(0,1),(2,3),(1,0)],shifts=[(1,0,0),(0,0,0),(-1,0,0)])
        out=periodic_preflight(g,[1]*3,s,length_unit='mm')
        self.assertIn(dict(edge_ids=(ids[0], ids[1]), image=(1,0,0),
                           kind='nonincident_centerline_near_crossing'),
                      [{k:h[k] for k in ('edge_ids','image','kind')} for h in out['hits']])
        self.assertEqual(out['certified_covered_edge_ids'],[ids[0],ids[2]])
        self.assertIn('coincident_chord',[h['kind'] for h in out['hits']])
        with self.assertRaises(ValueError):
            periodic_preflight(g,[1]*3,{float(ids[1]):(0,0,0)},length_unit='mm')

    def test_self_image_not_removable_and_raster_oracle(self):
        ids,g,s=fixture([(.1,.4,.3),(.2,.4,.3)],[(0,1)],shifts=[(2,0,0)])
        out=periodic_preflight(g,[1]*3,s,length_unit='mm')
        self.assertTrue(any(h['edge_ids']==(ids[0],ids[0]) for h in out['hits']))
        self.assertEqual(out['certified_covered_edge_ids'],[])

        points=[(.2,.4,.3),(.8,.4,.3),(.16,.4,.3),(.51,.4,.3),(.49,.4,.3),(.84,.4,.3)]
        _,original,_=fixture(points,[(0,1),(2,3),(4,5)],[.02,.04,.04])
        _,removed,_=fixture(points,[(2,3),(4,5)],[.04,.04])
        for offset in ((.5,.5,.5),(.19,.61,.81)):
            def fluid(graph):
                return rasterize_periodic_fiber_pore(graph,[1.]*3,{},length_unit='mm',
                                                     resolution=32,sample_offset=offset)
            np.testing.assert_array_equal(fluid(original),fluid(removed))

    def test_exact_interval_and_margin_fail_closed(self):
        points=[(.2,.4,.3),(.8,.4,.3),(.2,.405,.3),(.8,.405,.3)]
        ids,g,s=fixture(points,[(0,1),(2,3)],[.02,.04])
        for margin,covered in ((14.99e-6,[ids[0]]),(15.01e-6,[])):
            self.assertEqual(periodic_preflight(g,[1]*3,s,length_unit='mm',
                                               coverage_margin_m=margin)
                             ['certified_covered_edge_ids'],covered)
        # Simulate an overoptimistic numerical hint, then require exact rejection.
        with patch('examples.periodic_geometry_preflight._coverage_interval', return_value=(0.,1.)):
            self.assertEqual(periodic_preflight(g,[1]*3,s,length_unit='mm',
                                               coverage_margin_m=15.01e-6)
                             ['certified_covered_edge_ids'],[])
        for margin in (True,np.bool_(False),np.nan,np.inf,-1e-9,.002,'0'):
            with self.subTest(margin=margin), self.assertRaises(ValueError):
                periodic_preflight(g,[1]*3,s,length_unit='mm',coverage_margin_m=margin)

    def test_joint_cutoff_and_one_sided_overlap(self):
        # A short collinear limb can overlap beyond the cutoff on the long
        # limb: the ordinary shared-endpoint label does not assert clearance.
        _,g,s=fixture([(.2,.4,.3),(.8,.4,.3),(.28,.4,.3)],[(0,1),(0,2)])
        hit=periodic_preflight(g,[1]*3,s,length_unit='mm')['hits'][0]
        self.assertEqual(hit['kind'],'shared_endpoint_no_two_sided_overlap_detected')
        self.assertLess((.2+.1)-.28,.05)  # one center outside cutoff, the other inside

        angle=2*np.arcsin(.25)
        for delta,expected in (
            (-1e-4,'incident_overlap_beyond_joint'),
            (0.,'incident_near_joint_threshold'),
            (1e-4,'shared_endpoint_no_two_sided_overlap_detected'),
        ):
            p=(.2+.4*np.cos(angle+delta),.4+.4*np.sin(angle+delta),.3)
            _,g,s=fixture([(.2,.4,.3),(.6,.4,.3),p],[(0,1),(0,2)])
            self.assertEqual(periodic_preflight(g,[1]*3,s,length_unit='mm')
                             ['hits'][0]['kind'],expected)

    def test_work_limits(self):
        pts=[(.1,.2,.3),(.7,.3,.4)]+[(.4,.4,.4)]*255
        _,g,s=fixture(pts,[(0,1)])
        with self.assertRaisesRegex(ValueError,'256 nodes'):
            periodic_preflight(g,[1]*3,s,length_unit='mm')

        _,g,s=fixture([(.1,.2,.3),(.7,.3,.4)],[(0,1)]*2,shifts=[(2,2,2)]*2)
        with patch('examples.periodic_geometry_preflight._MAX_IMAGES',1):
            with self.assertRaisesRegex(ValueError,'candidate budget'):
                periodic_preflight(g,[1]*3,s,length_unit='mm')
        with patch('examples.periodic_geometry_preflight._MAX_EXACT',0):
            with self.assertRaisesRegex(ValueError,'exact-comparison budget'):
                periodic_preflight(g,[1]*3,s,length_unit='mm')

    def test_union_coverage_is_sufficient_and_not_individual(self):
        points=[(.2,.4,.3),(.8,.4,.3),(.16,.4,.3),(.51,.4,.3),(.49,.4,.3),(.84,.4,.3)]
        for scale,unit in ((1.,'mm'),(.001,'m')):
            ids,g,s=fixture(points,[(0,1),(2,3),(4,5)],[.02,.04,.04],scale=scale)
            self.assertEqual(periodic_preflight(g,[scale]*3,s,length_unit=unit)
                             ['certified_covered_edge_ids'],[ids[0]])
            for other in [(2,3),(4,5)]:
                ids,g,s=fixture(points,[(0,1),other],[.02,.04],scale=scale)
                self.assertEqual(periodic_preflight(g,[scale]*3,s,length_unit=unit)
                                 ['certified_covered_edge_ids'],[])


if __name__=='__main__':
    unittest.main()
