"""JAX evaluation of the coefficient tables written by ``pmhd.gpu.tabulate``."""
import json

import numpy as np
import jax.numpy as jnp

from pmhd.gpu.tabulate import BG_NAMES, KN_NAMES, TL_NAMES


class Tables:
    def __init__(self, path):
        d = np.load(path)
        self.meta = json.loads(str(d["meta"]))
        m = self.meta
        self.bg_s0, self.bg_ds = m["bg_s0"], m["bg_ds"]
        self.kn_s0, self.kn_ds = m["kn_s0"], m["kn_ds"]
        # store as [N, 4] (highest power first) for a single gather per lookup
        self.bg = {n: jnp.asarray(np.ascontiguousarray(d["bg_" + n].T)) for n in BG_NAMES}
        self.tl = {n: jnp.asarray(np.ascontiguousarray(d["tl_" + n].T)) for n in TL_NAMES}
        self.kn = {n: jnp.asarray(np.ascontiguousarray(np.transpose(d["kn_" + n], (0, 2, 1)))) for n in KN_NAMES}

    @staticmethod
    def _poly(c, t):
        return ((c[..., 0] * t + c[..., 1]) * t + c[..., 2]) * t + c[..., 3]

    def _idx(self, s, s0, ds, n):
        i = jnp.clip(jnp.floor((s - s0) / ds).astype(jnp.int32), 0, n - 1)
        return i, s - (s0 + i * ds)

    def bgv(self, name, s):
        c = self.bg[name]
        i, t = self._idx(s, self.bg_s0, self.bg_ds, c.shape[0])
        return self._poly(c[i], t)

    def tlv(self, name, s):
        c = self.tl[name]
        i, t = self._idx(s, self.kn_s0, self.kn_ds, c.shape[0])
        return self._poly(c[i], t)

    def knv(self, name, kind, s):
        c = self.kn[name]
        i, t = self._idx(s, self.kn_s0, self.kn_ds, c.shape[1])
        return self._poly(c[kind, i], t)
