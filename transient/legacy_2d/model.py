
# Allow direct execution after moving this file into a subfolder.
import sys as _sys
from pathlib import Path as _Path
_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))

import tensorflow as tf
from tensorflow.keras import layers, Model
import numpy as np


def dense_mlp(x, units, name_prefix="mlp", activation="tanh"):
    for i, u in enumerate(units):
        x = layers.Dense(u, activation=activation, name=f"{name_prefix}_dense_{i+1}")(x)
    return x


def fourier_embedding(x, num_frequencies=16, scale=10.0, seed=None):
    """
    B je gaussian iz katerega samplamo directions ki postanejo random frekvence. Za x,y,t imamo tako da je vsak column matrike B random frekvenca s katero potem pomnožimo vse nase inpute. 
    1. z = xB,  x(stevilo_koordinat, 3), B(3,16) -> result z(stevilp_koordinat, 16) torej vsak x,y,t je pretvorjen v 16 dimensional vector frekvenc ki so sampled from gaussian
    2. [ sin(z) , cos(z) ] torej [ (sin(w1), sin(w2),..., sin(w16)) , (cos(w1), cos(w2), ... cos(w16))] plus concat in dobimo result(stevilo_koordinat, 32)

    Fourier feature embedding for coordinate tensors (..., input_dim).
    """
    input_dim = x.shape[-1]

    # Sample Gaussian matrix B ONCE (Python side)
    rng = np.random.default_rng(seed)
    B_np = rng.normal(scale=scale, size=(int(input_dim), num_frequencies))
    B = tf.constant(B_np, dtype=tf.float32)

    # Project coordinates
    x_proj = tf.linalg.matmul(x, B)   # (..., num_frequencies)

    # Fourier features
    sin_term = tf.sin(x_proj)
    cos_term = tf.cos(x_proj)

    return tf.concat([sin_term, cos_term], axis=-1)


# def fourier_embedding(x, num_frequencies=16, scale=10.0, seed=None):
#     """
#     B je gaussian iz katerega samplamo directions ki postanejo random frekvence. Za x,y,t imamo tako da je vsak column matrike B random frekvenca s katero potem pomnožimo vse nase inpute. 
#     1. z = xB,  x(stevilo_koordinat, 3), B(3,16) -> result z(stevilp_koordinat, 16) torej vsak x,y,t je pretvorjen v 16 dimensional vector frekvenc ki so sampled from gaussian
#     2. [ sin(z) , cos(z) ] torej [ (sin(w1), sin(w2),..., sin(w16)) , (cos(w1), cos(w2), ... cos(w16))] plus concat in dobimo result(stevilo_koordinat, 32)

#     Fourier feature embedding for coordinate tensors (..., input_dim).
#     """
#     input_dim = ops.shape(x)[-1]

#     # ----- 2) Sample Gaussian matrix B outside of the graph -----
#     rng = np.random.default_rng(seed)
#     B_np = rng.normal(scale=scale, size=(int(input_dim), num_frequencies))

#     # Convert to TF constant ONCE (not re-sampled during model builds)
#     B = tf.constant(B_np, dtype=tf.float32)

#     # ----- 3) Project x into random Fourier space using keras.ops.matmul -----
#     x_proj = ops.matmul(x, B)   # shape (..., num_frequencies)

#     # ----- 4) Compute sin and cos using keras.ops -----
#     sin_term = ops.sin(x_proj)
#     cos_term = ops.cos(x_proj)

#     # ----- 5) Concatenate final embedding -----
#     return ops.concatenate([sin_term, cos_term], axis=-1)







def build_pinto_model(embed_dim=64,num_heads=2):

    """
    Build the PINTO-style transformer neural operator for 2D diffusion.
    
    Returns
    -------
    tf.keras.Model
        Keras model mapping:
        (x, y, t, x_ic, y_ic, t_ic, u_ic) -> u_hat(x, y, t)
    """
    # Inputs - Query inputs (x, y, t), Q --> number of query points, L --> number of initial condition points
    x_in = layers.Input(shape=(None, 1), name='x')
    y_in = layers.Input(shape=(None, 1), name='y')
    t_in = layers.Input(shape=(None, 1), name='t')

    #  Initial condition inputs
    xic_in = layers.Input(shape=(None, 1), name='xbc')
    yic_in = layers.Input(shape=(None, 1), name='ybc')
    tic_in = layers.Input(shape=(None, 1), name='tbc')      # usually all zeros

    uic_in = layers.Input(shape=(None, 1), name='ubc')

    # ---- Encode query ---- 
    # torej concatas x,y,t coordinate v latent space vector z dimneyijo 64, enako naredis za key (xic,yic,tic) in value (uic)
    query = layers.Concatenate()([x_in, y_in, t_in])        # (B, Q, 3) we concat them skupi da mamo zdj matriko po stolpcih x,y,t
    query = fourier_embedding(query, num_frequencies=16, scale=5.0)  # (B, Q, 2*num_freq) torej (B, Q, 2*16) -> add fourier embedding, drugace samo comment the line
    query = dense_mlp(query, [embed_dim, embed_dim], "query_enc")             # (B, Q, Embed_dim)


    # ---- Encode key and value ----
    key = layers.Concatenate(name="key_concat")([xic_in, yic_in, tic_in])     # (B, L, 3)
    key = fourier_embedding(key, num_frequencies=16, scale=5.0)
    key = dense_mlp(key, [embed_dim, embed_dim], "key_enc")                   # (B, L, E)
    val = dense_mlp(uic_in, [embed_dim, embed_dim], "val_enc")                # (B, L, E)val = dense_mlp(ubc_in, [embed_dim, embed_dim], "val_enc")                # (B, L, E)

    # ---- Cross Attention ----
    attention_out = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim, name="cross_attention")(
        query=query, key=key, value=val
    )                                                                         # (B, Q, E)
    
    skip = layers.Add(name="skip_connection")([query, attention_out])
    hidden = dense_mlp(skip, [embed_dim], "post_attn_mlp")                    # (B, Q, E)
    output = layers.Dense(1, activation="sigmoid", name='output_u')(hidden)

    model = Model(
        inputs=[x_in, y_in, t_in, xic_in, yic_in, tic_in, uic_in],
        outputs=output,
        name="pinto_diffusion_operator",
    )
    return model






def build_pinto_model_3d(embed_dim=64, num_heads=2):
    """
    PINTO-style neural operator for 3D diffusion.

    Maps:
    (x, y, z, t, x_ic, y_ic, z_ic, t_ic, u_ic) -> u(x, y, z, t)
    """

    # ---- Query inputs ----
    x_in = layers.Input(shape=(None, 1), name="x")
    y_in = layers.Input(shape=(None, 1), name="y")
    z_in = layers.Input(shape=(None, 1), name="z")
    t_in = layers.Input(shape=(None, 1), name="t")

    # ---- Initial condition inputs ----
    xic_in = layers.Input(shape=(None, 1), name="xic")
    yic_in = layers.Input(shape=(None, 1), name="yic")
    zic_in = layers.Input(shape=(None, 1), name="zic")
    tic_in = layers.Input(shape=(None, 1), name="tic")
    uic_in = layers.Input(shape=(None, 1), name="uic")

    # ---- Encode query ----
    query = layers.Concatenate()([x_in, y_in, z_in, t_in])   # (B, Q, 4)
    query = fourier_embedding(query, num_frequencies=16, scale=5.0)
    query = dense_mlp(query, [embed_dim, embed_dim], "query_enc")

    # ---- Encode key & value ----
    key = layers.Concatenate()([xic_in, yic_in, zic_in, tic_in])  # (B, L, 4)
    key = fourier_embedding(key, num_frequencies=16, scale=5.0)
    key = dense_mlp(key, [embed_dim, embed_dim], "key_enc")

    val = dense_mlp(uic_in, [embed_dim, embed_dim], "val_enc")

    # ---- Cross-attention ----
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=embed_dim,
        name="cross_attention"
    )(query=query, key=key, value=val)

    skip = layers.Add()([query, attn])
    hidden = dense_mlp(skip, [embed_dim], "post_attn_mlp")

    output = layers.Dense(1, name="u")(hidden)  # linear output YOU DONT HAVE SIGMOID RIGHT NOW!!!! PREJ JE BLO. output = layers.Dense(1, activation="sigmoid", name='output_u')(hidden)

    return tf.keras.Model(
        inputs=[
            x_in, y_in, z_in, t_in,
            xic_in, yic_in, zic_in, tic_in, uic_in
        ],
        outputs=output,
        name="pinto_diffusion_operator_3d",
    )



