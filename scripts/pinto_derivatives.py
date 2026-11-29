"""Inference-only coordinate derivatives for the query-independent 3D PINTO.

The IC context is held fixed. Summed-output gradients are valid because this
architecture has no interaction between query points (cross-attention uses ICs).
Do not use this shortcut for a model with query self-attention.
"""


def make_derivative_function(model, ic_coords, ic_values):
    """Build a reusable, chunked TF graph; returns u, u_t, grad(u), Laplacian(u)."""
    import tensorflow as tf

    context = [tf.convert_to_tensor(ic_coords[..., i:i + 1], tf.float32)
               for i in range(4)]
    context.append(tf.convert_to_tensor(ic_values, tf.float32))

    @tf.function(input_signature=[tf.TensorSpec((1, None, 4), tf.float32)])
    def derivatives(queries):
        x, y, z, t = [queries[..., i:i + 1] for i in range(4)]
        with tf.GradientTape(persistent=True, watch_accessed_variables=False) as outer:
            outer.watch([x, y, z])
            with tf.GradientTape(watch_accessed_variables=False) as inner:
                inner.watch([x, y, z, t])
                u = model([x, y, z, t] + context, training=False)
            ux, uy, uz, ut = inner.gradient(u, [x, y, z, t])
        uxx = outer.gradient(ux, x)
        uyy = outer.gradient(uy, y)
        uzz = outer.gradient(uz, z)
        del outer
        # Undefined derivatives should fail loudly rather than become zeros.
        return u, ut, tf.concat([ux, uy, uz], axis=-1), uxx + uyy + uzz

    return derivatives
