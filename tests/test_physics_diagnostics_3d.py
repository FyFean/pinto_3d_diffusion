"""Manufactured solutions verify AD, outward normals and mass integration."""
import unittest
import os
import numpy as np

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

from physics_diagnostics_3d import (integration_weights, summarize_volumes,
                                    evaluate_faces, finite_difference_grid_diagnostic)
from scripts.pinto_derivatives import make_derivative_function


class DiagnosticsTests(unittest.TestCase):
    def test_full_grid_stencil_on_manufactured_solution(self):
        x,y,z=np.meshgrid(np.linspace(0,1,5),np.linspace(0,1,6),np.linspace(0,1,7),indexing='ij')
        times=np.array([0,.1,.2,.3])
        u=np.array([x*x+2*y*y+3*z*z+t*t for t in times])
        rows=finite_difference_grid_diagnostic(u,times)
        np.testing.assert_allclose([r['ut_mean'] for r in rows],[.2,.4],atol=1e-12)
        np.testing.assert_allclose([r['diffusion_term_mean'] for r in rows],1.2,atol=1e-12)
        np.testing.assert_allclose([r['pde_mse'] for r in rows],[1,.64],atol=1e-12)

    def test_trapezoid_integrates_linear_field(self):
        x, y, z = np.meshgrid(np.linspace(0,1,5), np.linspace(0,1,6), np.linspace(0,1,7), indexing='ij')
        w = integration_weights(x.shape)
        self.assertAlmostEqual(w.sum(), 1)
        self.assertAlmostEqual(np.sum(w * (x + 2*y + 3*z)), 3)
        ic = np.ones(x.shape)
        rows = summarize_volumes(np.array([ic, 2*ic]), np.array([ic,ic]), ic, np.array([0,1]))
        self.assertAlmostEqual(rows[1]['relative_l2'], 1)
        self.assertAlmostEqual(rows[1]['relative_mass_error'], 1)

    def test_manufactured_derivatives_and_face_signs(self):
        import tensorflow as tf

        class Polynomial:
            def __call__(self, inputs, training=False):
                x,y,z,t = inputs[:4]
                return x*x + 2*y*y + 3*z*z + t*t

        context = np.zeros((1,2,4),np.float32)
        values = np.zeros((1,2,1),np.float32)
        derivative = make_derivative_function(Polynomial(), context, values)
        q = np.array([[[.2,.3,.4,.1],[.7,.8,.9,.6]]],np.float32)
        u,ut,grad,lap = [a.numpy() for a in derivative(q)]
        np.testing.assert_allclose(ut[0,:,0], [.2,1.2],rtol=1e-6)
        np.testing.assert_allclose(lap,12,rtol=1e-6)
        np.testing.assert_allclose(grad[0],[[.4,1.2,2.4],[1.4,3.2,5.4]],rtol=1e-6)
        boundary=evaluate_faces(Polynomial(),context,values,np.array([0,.3]),3,4)
        np.testing.assert_allclose(boundary['signed_integral'], [[0,2,0,4,0,6]]*2, atol=1e-6)
        np.testing.assert_allclose(boundary['area_mse'], [[0,4,0,16,0,36]]*2, atol=1e-6)
        # Divergence theorem: integral Laplacian = sum of six face integrals.
        np.testing.assert_allclose(boundary['signed_integral'].sum(axis=1),12)

    def test_exact_neumann_diffusion_solution(self):
        import tensorflow as tf

        class Exact:
            def __call__(self, inputs, training=False):
                x,y,z,t=inputs[:4]
                pi=tf.constant(np.pi,tf.float32)
                return tf.cos(pi*x)*tf.cos(2*pi*y)*tf.cos(3*pi*z)*tf.exp(-.1*14*pi*pi*t)

        context=np.zeros((1,2,4),np.float32)
        values=np.zeros((1,2,1),np.float32)
        q=np.random.default_rng(7).uniform(0,1,(1,15,4)).astype(np.float32)
        derivative=make_derivative_function(Exact(),context,values)
        _,ut,_,lap=[a.numpy() for a in derivative(q)]
        self.assertLess(float(np.mean((ut-.1*lap)**2)),1e-10)
        boundary=evaluate_faces(Exact(),context,values,np.array([0,.3]),3,4)
        self.assertLess(float(boundary['mse'].max()),1e-10)


if __name__=='__main__':
    unittest.main()
