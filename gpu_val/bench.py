"""Per-step cost of the Magnus integrator vs batch size (saha_mag and tla_mag, a mid-k mode replicated)."""
import sys, time, numpy as np, jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from pmhd import pars
from pmhd.gpu.background import Tables
from pmhd.gpu.systems import SYSTEMS
from pmhd.gpu.magnus import make_integrator
from pmhd.data.grids import k_grid, load_or_generate_B0arr
T = Tables(sys.argv[1]); karr = k_grid(); B = pars.Btild(load_or_generate_B0arr()[10])
for name, n in [("saha_mag", 4), ("tla_mag", 5)]:
    f = SYSTEMS[name]; run = make_integrator(lambda s, p: f(T, s, p), 101, 1e-6, 1e-9)
    for nb in [1000, 10000, 70000]:
        th = np.linspace(0, np.pi / 2, nb)
        p = dict(k=jnp.full(nb, karr[20]), B=jnp.full(nb, B), mu=jnp.asarray(np.cos(th)), nu=jnp.asarray(np.sin(th)),
                 kind=jnp.full(nb, 20, jnp.int32))
        s0 = jnp.full(nb, np.log(1300.0)); s1 = jnp.full(nb, np.log(1200.0))
        y0 = jnp.tile(jnp.array([0.0, 0.0, 0.0, 1.0, 0.0][:n]), (nb, 1)); h0 = (s1 - s0) / 100
        out = run(s0, s1, y0, p, h0); jax.block_until_ready(out)
        t0 = time.time(); out = run(s0, s1, y0, p, h0); jax.block_until_ready(out); dt = time.time() - t0
        nacc = np.asarray(out[1]); nrej = np.asarray(out[2])
        # while-loop iterations ~ max over batch per interval; report time per accepted step of the slowest
        print(f"{name} batch {nb:6d}: {dt:7.2f} s, max acc steps {nacc.max()}, max rej {nrej.max()}, "
              f"{1e3*dt/(nacc.max()+nrej.max()):.2f} ms per iteration", flush=True)
