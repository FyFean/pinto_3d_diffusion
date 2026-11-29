"""Tests for CPU physics evaluation, grid sampling, and analytic AD derivatives."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import compute_pde_bc_accuracy as physics


def queries(times=(0., .6)):
    axis=np.linspace(0,1,32,dtype=np.float32)
    xyz=np.stack(np.meshgrid(axis,axis,axis,indexing='xy'),axis=-1).reshape(-1,3)
    return np.concatenate([np.column_stack([xyz,np.full(len(xyz),t,dtype=np.float32)]) for t in times])[None]


class PhysicsGridTests(unittest.TestCase):
    def test_step_counts_and_boundary_faces(self):
        for step,interior,face_count in [(4,343,49),(8,27,9),(16,1,1)]:
            with self.subTest(step=step):
                points,types,indices=physics.select_evaluation_points(queries(),[0,.6],step)
                self.assertEqual(np.sum(types==-1),interior)
                for face in range(6):
                    face_points=points[types==face]
                    self.assertEqual(len(face_points),face_count)
                    np.testing.assert_allclose(face_points[:,face//2],face%2)
                    tangent=np.delete(face_points,face//2,axis=1)
                    self.assertTrue(np.all((tangent>0)&(tangent<1)))
                np.testing.assert_array_equal(points,queries()[0,indices,:3])
                self.assertEqual(len(indices),len(set(indices)))

    def test_grid_order_or_time_mismatch_is_rejected(self):
        q=queries();q[0,32**3:32**3+2]=q[0,32**3:32**3+2][::-1]
        with self.assertRaises(AssertionError):physics.select_evaluation_points(q,[0,.6],8)
        with self.assertRaises(AssertionError):physics.select_evaluation_points(queries(),[0,.5],8)

    def test_loader_reads_selected_row(self):
        data=np.arange(60,dtype=np.float32).reshape(3,4,5)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'sample.npz';np.savez_compressed(path,ic_values=data)
            np.testing.assert_array_equal(physics.read_dataset_row(path,'ic_values',2),data[2])

    def test_defaults_and_all_times_option(self):
        args=physics.parse_arguments([])
        self.assertEqual((args.device,args.step,args.chunk_size),('cpu',8,4))
        args=physics.parse_arguments(['--step','4','--all-times'])
        self.assertTrue(args.all_times)
        self.assertEqual(args.step,4)

    def test_existing_output_is_not_overwritten(self):
        args=physics.parse_arguments([])
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'existing.npz';path.write_bytes(b'keep')
            with self.assertRaises(FileExistsError):
                physics.save_results(path,args,35,{},np.array([0]),np.array([0]),[],np.array([]),[], '/CPU:0')
            self.assertEqual(path.read_bytes(),b'keep')


@unittest.skipUnless(importlib.util.find_spec('tensorflow'),'TensorFlow not installed')
class AutodiffTests(unittest.TestCase):
    def test_polynomial_first_and_second_derivatives(self):
        import tensorflow as tf
        def polynomial(inputs,training=False):
            x,y,z,t=inputs[:4]
            return x*x+2*y*y+3*z*z+t
        q=np.array([[[.2,.3,.4,.1],[.7,.8,.9,.5]]],dtype=np.float32)
        ic=tf.zeros((1,2,4));values=tf.zeros((1,2,1))
        derivatives=physics.compute_derivatives_ad(polynomial,q,ic,values)
        for actual,expected in zip(derivatives,[np.ones(2),2*q[0,:,0],4*q[0,:,1],6*q[0,:,2],np.full(2,2),np.full(2,4),np.full(2,6)]):
            np.testing.assert_allclose(actual,expected,rtol=1e-6)


if __name__=='__main__':unittest.main()
