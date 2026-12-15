"""exp_full_state.py: sparse low-dimensional benchmark with state noise on ALL coordinates (positions and velocities).
sigma is a fraction of each coordinate's natural range (velocity ranges as in envs.py; position ranges below).
Output: figures/benchmark_sparse_full_state_noise.pdf"""
import jax.numpy as jnp
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})
from envs import ENVS
import exp_benchmark as eb

FULL = {   # natural ranges of all coordinates (positions: angle 2*pi, cart 4.8, Mountain Car 1.8)
    'Mountain Car': [1.8, 0.14],
    'Pendulum':     [2 * jnp.pi, 16.],
    'Cartpole':     [4.8, 10., 2 * jnp.pi, 20.],
    'Acrobot':      [2 * jnp.pi, 2 * jnp.pi, 8 * jnp.pi, 18 * jnp.pi],
    'Furuta':       [2 * jnp.pi, 2 * jnp.pi, 20., 20.],
}
envs = {}
for name, env in ENVS.items():
    key = next(k for k in FULL if k.split()[0].lower() in name.lower())
    e = dict(env); assert len(FULL[key]) == int(env['state_range'].shape[0]), name
    e['state_range'] = jnp.array(FULL[key], dtype=jnp.float32); envs[name] = e
if __name__ == '__main__':
    res = {}
    for name, env in envs.items():
        print(name, flush=True); res[name] = eb.run_env(env, name)
    eb.plot_suite(envs, res, 'benchmark_sparse_full_state_noise')
