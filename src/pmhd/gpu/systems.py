"""Generator matrices G(s) of the first-order systems, dy/ds = G(s) y with s = ln z (G = z * [d/dz matrix of pars]).

Each function takes the tables, s (batch,), and the per-instance parameters p (dict of (batch,) arrays):
  k (cm^-1), B (Btild(B0)), mu = cos theta, nu = sin theta, kind (int, TLA only)
and returns (batch, n, n).  Row/column order is the state order of the CPU code.
"""
import jax.numpy as jnp


def _stack(rows):
    return jnp.stack([jnp.stack(r, axis=-1) for r in rows], axis=-2)


def tcr_alf(T, s, p):
    z = jnp.exp(s); k2 = p["k"] ** 2; Z = jnp.zeros_like(s)
    tA, tE, tQ = T.bgv("tA", s), T.bgv("tE", s), T.bgv("tQ", s)
    return z[:, None, None] * _stack([
        [tA + 3 * k2 * tE, k2 * p["B"] ** 2 * p["mu"] * tQ],
        [-p["mu"] + Z, Z]])


def tcr_mag(T, s, p):
    z = jnp.exp(s); k2 = p["k"] ** 2; Z = jnp.zeros_like(s)
    tA, tE, tQ = T.bgv("tA", s), T.bgv("tE", s), T.bgv("tQ", s)
    B2 = p["B"] ** 2
    return z[:, None, None] * _stack([
        [Z, Z + 1.0 / 3.0, Z, Z],
        [-k2 * tQ, tA + 4 * k2 * tE, Z, -k2 * B2 * p["nu"] * tQ],
        [Z, Z, tA + 3 * k2 * tE, k2 * B2 * p["mu"] * tQ],
        [Z, p["nu"] + Z, -p["mu"] + Z, Z]])


def saha_alf(T, s, p):
    z = jnp.exp(s); k2 = p["k"] ** 2; Z = jnp.zeros_like(s)
    # FSR_saha_Tfs passes xesaha_full_He as the Alfven drag fraction
    return z[:, None, None] * _stack([
        [T.bgv("dragSahaHe", s), k2 * p["B"] ** 2 * p["mu"] * T.bgv("fQ", s)],
        [-p["mu"] + Z, Z]])


def saha_mag(T, s, p):
    z = jnp.exp(s); k2 = p["k"] ** 2; Z = jnp.zeros_like(s)
    d, fQ = T.bgv("dragSahaHe", s), T.bgv("fQ", s)
    B2 = p["B"] ** 2
    return z[:, None, None] * _stack([
        [Z, Z + 1.0, Z, Z],
        [T.bgv("grav", s) - k2 * T.bgv("sP", s), d, Z, -k2 * B2 * p["nu"] * fQ],
        [Z, Z, d, k2 * B2 * p["mu"] * fQ],
        [Z, p["nu"] + Z, -p["mu"] + Z, Z]])


def tla_alf(T, s, p):
    z = jnp.exp(s); k2 = p["k"] ** 2; Z = jnp.zeros_like(s)
    # FSR_TLA_Tfs passes xe_full_He to FSRTLAalf
    return z[:, None, None] * _stack([
        [T.bgv("dragTLAHe", s), k2 * p["B"] ** 2 * p["mu"] * T.bgv("fQ", s)],
        [-p["mu"] + Z, Z]])


def tla_mag(T, s, p):
    z = jnp.exp(s); k = p["k"]; k2 = k ** 2; Z = jnp.zeros_like(s); kind = p["kind"]
    d, fQ = T.bgv("dragTLAHe", s), T.bgv("fQ", s)
    B2 = p["B"] ** 2
    Ac = T.tlv("Acon", s)
    x = k * (1 + z) / Ac
    kappa = 1 - jnp.arctan(x) / x
    return z[:, None, None] * _stack([
        [Z, Z + 1.0, Z, Z, Z],
        [T.bgv("grav", s) - k2 * T.bgv("tP", s), d, Z, -k2 * B2 * p["nu"] * fQ, -k2 * T.bgv("tX", s)],
        [Z, Z, d, k2 * B2 * p["mu"] * fQ, Z],
        [Z, p["nu"] + Z, -p["mu"] + Z, Z, Z],
        [kappa * T.tlv("b1", s) + T.knv("e2", kind, s), T.knv("e1", kind, s), Z, Z,
         kappa * T.tlv("b2", s) + T.knv("e3", kind, s)]])


SYSTEMS = dict(tcr_alf=tcr_alf, tcr_mag=tcr_mag, saha_alf=saha_alf, saha_mag=saha_mag, tla_alf=tla_alf, tla_mag=tla_mag)
