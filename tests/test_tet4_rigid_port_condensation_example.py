"""Synthetic rigid-port response using public Tet4 displacement probes."""
import unittest

import numpy as np

from examples.tet4_rigid_port_condensation import condense, make_example, port_probe


class Tet4RigidPortExampleTest(unittest.TestCase):
    def test_recovers_held_out_wrench_and_work_and_six_rigid_modes(self):
        bundle, caps, origins = make_example()
        self.assertGreater(int(bundle.node_ids.min()), 2**53)
        ell = 1e-3
        K = condense(bundle, caps, origins, ell)
        self.assertEqual(K.shape, (12, 12))
        scale = np.linalg.norm(K)
        self.assertLess(np.linalg.norm(K - K.T) / scale, 1e-9)
        eig = np.linalg.eigvalsh((K + K.T) / 2)
        self.assertLess(max(abs(eig[:6])) / eig[-1], 1e-9)
        self.assertGreater(eig[6] / eig[-1], 1e-5)

        # Physical rigid rotations must translate *both* cap centres too.
        for t_theta in np.eye(6):
            theta_scaled = t_theta[3:]
            q = np.column_stack((
                t_theta[:3] + np.cross(theta_scaled / ell, origins),
                np.broadcast_to(theta_scaled, (2, 3)),
            )).ravel()
            self.assertLess(np.linalg.norm(K @ q) / (scale * np.linalg.norm(q)), 1e-9)

        # A second held-out condition, different from the CLI probe.
        q = 1e-7 * np.array([[.41, .3, -.2, -.5, .8, .18], [.2, -.9, .6, .3, .1, -.3]])
        force, energy = port_probe(bundle, caps, origins, ell, q)
        pred = K @ q.ravel()
        self.assertGreater(energy, 0)
        self.assertLess(np.linalg.norm(force - pred) / np.linalg.norm(force), 1e-9)
        self.assertAlmostEqual(float(q.ravel() @ pred / (2 * energy)), 1., places=9)


if __name__ == "__main__":
    unittest.main()
