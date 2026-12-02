"""Batched adaptive fourth-order Magnus integrator for linear ODEs dy/ds = G(s) y, in JAX (float64).

One step from s with step h (any sign):
    s1,2 = s + h (1/2 -+ sqrt(3)/6),  A_i = G(s_i)
    Omega = h/2 (A1 + A2) + sqrt(3)/12 h^2 [A2, A1]
    y <- expm(Omega) y
The exponential handles stiff decay and fast oscillation exactly when G is frozen, so the step is limited by how fast
G(s) varies, not by the eigenvalues of G.  Error control by step doubling (one step h vs two steps h/2; Richardson
estimate (y2 - y1)/15), mixed tolerance err_i / (atol_i + rtol max(|y_i|, |y2_i|)), the two half steps are kept.
Steps land exactly on every point of a uniform output grid in s (the production 10^4-point log z grids).

expm: diagonal balancing (Osborne iterations with power-of-2 factors, exact), then scaling and squaring with a
degree-13 Taylor polynomial at norm <= 1/2 (truncation 0.5^14/14! < 1e-15 relative); the number of squarings is per element and
the squaring loop runs only to the batch maximum.
"""
import jax
import jax.numpy as jnp
from jax import lax

SQ3 = 3.0 ** 0.5
TAYLOR_DEG = 13


def _balance(A, iters=6):
    """D (batch, n) with D^-1 A D balanced (row/column off-diagonal 1-norms equalised), power-of-2 entries."""
    n = A.shape[-1]
    off = 1.0 - jnp.eye(n, dtype=A.dtype)
    D = jnp.ones(A.shape[:-1], A.dtype)

    def body(_, D):
        B = jnp.abs(A) * (D[..., None, :] / D[..., :, None]) * off      # |D^-1 A D|
        r = B.sum(-1); c = B.sum(-2)
        ok = (r > 0) & (c > 0)
        f = jnp.where(ok, jnp.exp2(jnp.round(0.5 * jnp.log2(jnp.where(ok, r / c, 1.0)))), 1.0)
        return D * f

    return lax.fori_loop(0, iters, body, D)


def expm_balanced(A):
    """expm of a batch (batch, n, n), returned as (D, E) with expm(A) = diag(D) E diag(D)^-1."""
    D = _balance(A)
    B = A * (D[..., None, :] / D[..., :, None])
    nrm = jnp.max(jnp.sum(jnp.abs(B), axis=-1), axis=-1)                 # inf-norm
    sq = jnp.maximum(0, jnp.ceil(jnp.log2(jnp.maximum(nrm, 1e-300) / 0.5))).astype(jnp.int32)
    Bs = B * jnp.exp2(-sq.astype(A.dtype))[:, None, None]
    n = A.shape[-1]
    I = jnp.broadcast_to(jnp.eye(n, dtype=A.dtype), A.shape)
    E = I
    for j in range(TAYLOR_DEG, 0, -1):                                   # Horner
        E = I + (Bs @ E) / j

    def cond(c):
        i, E = c
        return i < jnp.max(sq)

    def body(c):
        i, E = c
        E2 = E @ E
        return i + 1, jnp.where((i < sq)[:, None, None], E2, E)

    _, E = lax.while_loop(cond, body, (jnp.int32(0), E))
    return D, E


def magnus4_step(G, s, h, y, p):
    """One Magnus-4 step for the batch; s, h (batch,), y (batch, n)."""
    s1 = s + h * (0.5 - SQ3 / 6); s2 = s + h * (0.5 + SQ3 / 6)
    A1 = G(s1, p); A2 = G(s2, p)
    hh = h[:, None, None]
    Om = 0.5 * hh * (A1 + A2) + (SQ3 / 12) * hh ** 2 * (A2 @ A1 - A1 @ A2)
    D, E = expm_balanced(Om)
    return D * jnp.einsum("bij,bj->bi", E, y / D)


def make_integrator(G, nout, rtol, atol, max_sub=100000, safety=0.9):
    """Return a jitted f(s0, s1, y0, p, h0) -> (ys (nout, batch, n), nacc, nrej, ok)."""
    atol = jnp.asarray(atol)

    def attempt(s, h, y, p):
        y1 = magnus4_step(G, s, h, y, p)
        ym = magnus4_step(G, s, 0.5 * h, y, p)
        y2 = magnus4_step(G, s + 0.5 * h, 0.5 * h, ym, p)
        sc = atol + rtol * jnp.maximum(jnp.abs(y), jnp.abs(y2))
        err = jnp.max(jnp.abs(y2 - y1) / 15.0 / sc, axis=-1)
        err = jnp.where(jnp.all(jnp.isfinite(y2), axis=-1), err, jnp.inf)
        return y2, err

    @jax.jit
    def run(s0, s1, y0, p, h0):
        def interval(carry, s_target):
            s, h, y, nacc, nrej, ok = carry

            def cond(c):
                s, h, y, nacc, nrej, ok, nsub = c
                active = (jnp.abs(s_target - s) > 1e-13 * jnp.maximum(1.0, jnp.abs(s_target))) & ok
                return jnp.any(active) & (nsub < max_sub)

            def body(c):
                s, h, y, nacc, nrej, ok, nsub = c
                active = (jnp.abs(s_target - s) > 1e-13 * jnp.maximum(1.0, jnp.abs(s_target))) & ok
                rem = s_target - s
                last = jnp.abs(h) >= jnp.abs(rem)
                hs = jnp.where(last, rem, h)
                hs = jnp.where(active, hs, 0.0)   # inactive elements take a zero step (expm = I, err = 0)
                ynew, err = attempt(s, hs, y, p)
                acc = active & (err <= 1.0)
                fac = jnp.clip(safety * jnp.where(err > 0, err, 1e-10) ** (-0.2), 0.2, 5.0)
                hn = hs * fac
                s = jnp.where(acc, jnp.where(last, s_target, s + hs), s)
                y = jnp.where(acc[:, None], ynew, y)
                # after a step clipped to the grid point keep the previous (larger) proposal
                h = jnp.where(active, jnp.where(acc & last, jnp.sign(hn) * jnp.maximum(jnp.abs(hn), jnp.abs(h)), hn), h)
                nacc = nacc + acc; nrej = nrej + (active & ~acc)
                ok = ok & (jnp.abs(h) > 1e-14) & jnp.all(jnp.isfinite(y), axis=-1)
                return s, h, y, nacc, nrej, ok, nsub + 1

            s, h, y, nacc, nrej, ok, nsub = lax.while_loop(cond, body, (s, h, y, nacc, nrej, ok, jnp.int32(0)))
            ok = ok & (nsub < max_sub)
            return (s, h, y, nacc, nrej, ok), y

        j = jnp.arange(1, nout, dtype=s0.dtype)
        targets = s0[None, :] + (s1 - s0)[None, :] * (j[:, None] / (nout - 1))     # (nout-1, batch)
        b = s0.shape[0]
        carry = (s0, h0, y0, jnp.zeros(b, jnp.int32), jnp.zeros(b, jnp.int32), jnp.ones(b, bool))
        (s, h, y, nacc, nrej, ok), ys = lax.scan(interval, carry, targets)
        ys = jnp.concatenate([y0[None], ys], axis=0)
        return ys, nacc, nrej, ok

    return run
