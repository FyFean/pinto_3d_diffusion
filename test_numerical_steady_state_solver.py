"""Run with: python -m unittest test_numerical_steady_state_solver.py"""

import unittest

import numpy as np
from scipy.optimize import brentq

from numerical_steady_state_solver import numerical_steady_state_solver


class SteadyStateSolverTests(unittest.TestCase):
    def test_zero_source(self):
        solution = numerical_steady_state_solver(np.zeros((5, 6, 7)), 0.1, 0.01)
        np.testing.assert_array_equal(solution, 0)

    def test_known_polynomial_on_non_cubic_grid(self):
        # f(t)=t*(1-t)+beta obeys f+beta*df/dn=0 at both endpoints.
        # u=f(x)*f(y)*f(z) therefore obeys Robin conditions on all six faces.
        beta, diffusion, absorption = 0.3, 0.12, 0.02
        yy, xx, zz = np.meshgrid(
            np.linspace(0, 1, 7), np.linspace(0, 1, 8), np.linspace(0, 1, 9), indexing="ij"
        )
        fx, fy, fz = [t * (1-t) + beta for t in (xx, yy, zz)]
        exact = fx * fy * fz
        laplacian = -2 * (fy*fz + fx*fz + fx*fy)
        source = -diffusion * laplacian + absorption * exact
        actual = numerical_steady_state_solver(source, diffusion, absorption, beta)
        np.testing.assert_allclose(actual, exact, rtol=1e-11, atol=1e-12)

    def test_second_order_grid_convergence(self):
        # A smooth, non-polynomial solution independently checks refinement.
        beta, diffusion, absorption = 0.2, 0.1, 0.01
        k = brentq(lambda k: beta*k*np.sin(k/2) - np.cos(k/2), 0.01, np.pi)
        errors = []
        for n in (7, 13, 25):
            y, x, z = np.meshgrid(*[np.linspace(0, 1, n)]*3, indexing="ij")
            exact = np.cos(k*(x-0.5))*np.cos(k*(y-0.5))*np.cos(k*(z-0.5))
            source = (3*diffusion*k*k + absorption) * exact
            actual = numerical_steady_state_solver(source, diffusion, absorption, beta)
            errors.append(np.max(np.abs(actual-exact)))
        # Halving h should reduce the error by approximately four.
        for coarse, fine in zip(errors, errors[1:]):
            self.assertGreater(coarse / fine, 3.5)

    def test_positive_gaussian_and_source_linearity(self):
        y, x, z = np.meshgrid(*[np.linspace(0, 1, 7)]*3, indexing="ij")
        source = np.exp(-((x-0.4)**2 + (y-0.5)**2 + (z-0.6)**2) / 0.04)
        solution = numerical_steady_state_solver(source, 0.1, 0.01)
        self.assertTrue(np.all(solution > 0))
        doubled = numerical_steady_state_solver(2*source, 0.1, 0.01)
        np.testing.assert_allclose(doubled, 2*solution, rtol=1e-12)

    def test_invalid_inputs(self):
        for source, diffusion, absorption, beta in (
            (np.zeros((3, 3)), 0.1, 0.01, 0.2),
            (np.zeros((2, 3, 3)), 0.1, 0.01, 0.2),
            (np.full((3, 3, 3), np.nan), 0.1, 0.01, 0.2),
            (np.zeros((3, 3, 3)), 0, 0.01, 0.2),
            (np.zeros((3, 3, 3)), 0.1, -1, 0.2),
            (np.zeros((3, 3, 3)), 0.1, 0.01, np.inf),
        ):
            with self.subTest(shape=source.shape, D=diffusion, delta_a=absorption, beta=beta):
                with self.assertRaises(ValueError):
                    numerical_steady_state_solver(source, diffusion, absorption, beta)


if __name__ == "__main__":
    unittest.main()
