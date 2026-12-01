#!/usr/bin/env python
# coulomb_local.py
#
# =====================================================================
#  Energy densities on an arbitrary real-space grid:
#  exact exchange (EXX) and MP2 correlation in the Coulomb hole gauge
# =====================================================================
#
# This module contains the numerical routines that are called by the
# driver coulomb_densities.py. It does not run anything on import.
#
# (Same code as the combined local.py of Oct 2026, renamed so that it
# can not be confused with Szymon's original local.py.)
#
# Contents
# --------
#   Sections 0 to 2  Original exact (non density-fitted) code
#                    (author: Szymon Smiga, batching patches Apr 2025),
#                    unchanged. Kept as the exact reference for small
#                    molecules (mp2_den_batched). Scales as o^2 v^2 in
#                    memory, so only usable for small systems.
#
#   Sections A to H  Density-fitted (RI) Coulomb hole gauge (Oct 2026),
#                    combining local_coulomb_ri_fast.py (Nora) and the
#                    consolidated PT2 density code of Artur. This is the
#                    production code.
#
#     A  timing and memory utilities (Timer, log, RSS readings)
#     B  orbital spaces in one layout for RKS and UKS
#     C  three-index integrals (ia|Q), built block-wise
#     D  fitting metric (P|Q) and its factorisation
#     E  build of the response tensor Y and the DF-MP2 energies
#     F  grid evaluation of the MP2 energy density
#     G  grid evaluation of rho, gradient invariants and tau
#     H  grid evaluation of the exact exchange energy density
#
# Origin of the RI parts
# ----------------------
#   from local_coulomb_ri_fast.py
#     - three-index integrals (Q|ia) built block-wise over auxiliary
#       shells, no PySCF DF buffers (memory independent of max_memory)
#     - fitting metric with Cholesky and an eigh fallback for near-linear
#       dependent auxiliary bases
#     - opposite-spin / same-spin split (optional)
#     - Y is built once and evaluated on any number of grids
#     - logging, timers, memory estimate
#   from Artur's code
#     - triangular (i >= j) pair loop for the response: every (ia|jb)
#       block is built once and used for both (i,j) and (j,i). The j index
#       is processed in blocks (bounded by work_mb), so all products are
#       large GEMMs. Flops of the restricted build: 2.5 o^2 v^2 N with the
#       OS/SS split (old: 3), 1.5 o^2 v^2 N without (old: 2). No
#       four-index blocks in the unrestricted branch either.
#     - exact-exchange density with the occupied indices contracted
#       before the Coulomb operator (w_p(r) = sum_i C_pi phi_i(r)),
#       nocc times fewer flops than the old EXX contraction
#     - optional Boys localization of the occupied orbitals and whole
#       batch screening with an integrated L1 error bound; screen_tol=0
#       (default) gives the unscreened, exact RI result
#
# Physics (identical to mp2_den_batched, Coulomb hole gauge)
# ----------------------------------------------------------
#   q(r)    = sum_iajb phi_i(r) phi_a(r) J_jb(r) F_iajb
#   J_jb(r) ~ sum_P U_P(r) d_P^jb,  U_P(r) = int chi_P(r')/|r - r'| dr',
#             d = (P|Q)^-1 (Q|jb)
#   q(r)    = sum_ia phi_i(r) phi_a(r) sum_P U_P(r) Y_P^ia,
#   Y_P^ia  = sum_jb F_iajb d_P^jb
#   restricted:   F_tot = [2 (ia|jb) - (ib|ja)] / D,   F_os = (ia|jb) / D
#   unrestricted: OS with the alpha pair at r and the beta pair at r'
#                 (same convention as mp2_den_batched), SS = aa + bb with
#                 0.5 [(ia|jb) - (ib|ja)] / D
#   D = e_i + e_j - e_a - e_b (negative), so all F and q are negative
#   on average.
#   (ia|jb) are the DF integrals of the same auxiliary basis, therefore
#   int q(r) dr = E(DF-MP2) exactly (up to the integration grid).
#
# Index conventions
# -----------------
#   i, j   occupied orbitals         a, b   virtual orbitals
#   p, q   atomic orbitals (AO)      P, Q   auxiliary functions
#   K      columns of the factorised metric (nK <= naux)
#   g, r   grid points
#   o, v, N  = nocc, nvir, naux
#
# Array layout
# ------------
# B and Y are stored as (nocc, nvir, naux), so that the block of one
# occupied orbital, B[i] or Y[i] (nvir x naux), is contiguous. This is
# what the pair loop and the grid loop need.
#
# Peak memory (largest arrays, o = nocc, v = nvir, N = naux)
# ---------------------------------------------------------
#   restricted, split      3 o v N   (B, Y_tot, Y_os)
#   restricted, no split   2 o v N   (B, Y_tot)
#   unrestricted, split    2 (o_a v_a + o_b v_b) N + o_a v_a N
#   plus one aux block of three-index AO integrals (about
#   1.5 * p_block * nao^2), the pair block temporaries (work_mb), and the
#   grid batch (target_mb).
#   With the eigh fallback of the metric, the back-transformation of Y
#   needs one extra o v N temporarily.

import numpy as np
from pyscf import ao2mo

# =====================================================================
#   EXACT REFERENCE CODE (Szymon Smiga), sections 0 to 2
# =====================================================================

# ---------------------------------------------------------------------
# 0.  Helper: OV OV ERIs once for all grids (restricted-only)
# ---------------------------------------------------------------------
def mo_eri(mol, mo_energy, mo_coeff, mo_occ):
    """<ov|ov> tensor with shape (nocc, nvir, nocc, nvir).

    Exact four-index MO integrals (ia|jb) in chemists' notation, built
    with ao2mo. mo_energy is not used; it is kept in the signature for
    compatibility with existing callers.
    """
    no = sum(mo_occ > 0)
    nv = sum(mo_occ == 0)
    o  = mo_coeff[:, :no]
    v  = mo_coeff[:,  no:]
    eri_ovov = ao2mo.general(mol, (o, v, o, v)).reshape(no, nv, no, nv)
    return eri_ovov

# ---------------------------------------------------------------------
# 1.  Exact-exchange density (spin-resolved for UKS)
# ---------------------------------------------------------------------
def exx_den_spin(mol, mf, coords, spin=0):
    """
    Exact-exchange energy density for spin channel α (0) or β (1) on `coords`.
    Works for UKS/RKS; for RKS just call with spin=0.

        exx(r) = - sum_ij phi_i(r) phi_j(r) int phi_i(r') phi_j(r') / |r - r'| dr'

    All grid points are evaluated at once (no batching); the int1e_grids
    array has ngrid * nao^2 elements, so this is for small tests only.
    The production version is exx_density_batched (section H).
    """
    # rpq[g, p, q] = int chi_p(r') chi_q(r') / |r_g - r'| dr'
    rpq      = mol.intor('int1e_grids', grids=coords)
    ao       = mol.eval_gto('GTOval', coords)
    mo_coeff = mf.mo_coeff if mf.mo_coeff.ndim == 2 else mf.mo_coeff[spin]
    mo_occ   = mf.mo_occ   if mf.mo_occ.ndim   == 1 else mf.mo_occ[spin]
    nocc     = np.count_nonzero(mo_occ)

    occ_orb  = mo_coeff[:, :nocc]
    mocc     = ao.dot(occ_orb)                 # phi_i(r_g)
    exx      = -np.einsum('rpq,ri,rj,pj,qi->r',
                          rpq, mocc, mocc, occ_orb, occ_orb,
                          optimize=True)
    return exx

# ---------------------------------------------------------------------
# 2.  **Batched** MP2 energy densities  (memory-safe version,
#      now handles both ROHF/RMP2 and UHF/UMP2)
# ---------------------------------------------------------------------
def mp2_den_batched(mol, mf, coords, *, batch_size=10_000):
    """
    Return (MP2_OS_density, MP2_SS_density) on `coords`,
    evaluating `batch_size` grid points at a time.
    Detects if `mf` is UHF and dispatches to the spin-orbital UMP2 formula.

    Exact (non density-fitted) Coulomb hole gauge:
        q(r) = sum_iajb phi_i(r) phi_a(r) A_jb(r) F_iajb,
        A_jb(r) = int phi_j(r') phi_b(r') / |r - r'| dr'
    The full amplitude tensor F (o^2 v^2) is held in memory, so this is
    the reference implementation for small molecules only.
    """
    ngrids = coords.shape[0]
    mp2_OS = np.zeros(ngrids)
    mp2_SS = np.zeros(ngrids)

    # --- UHF case? ----------------------------------------------------
    mo_coeff = mf.mo_coeff
    if getattr(mo_coeff, 'ndim', 2) > 2:
        # spin-orbital (UHF) MP2
        # unpack alpha/beta
        coeff_a, coeff_b = mo_coeff
        occ_a_idx = mf.mo_occ[0] > 0
        occ_b_idx = mf.mo_occ[1] > 0
        vir_a_idx = ~occ_a_idx
        vir_b_idx = ~occ_b_idx

        occ_a = coeff_a[:, occ_a_idx]
        vir_a = coeff_a[:, vir_a_idx]
        occ_b = coeff_b[:, occ_b_idx]
        vir_b = coeff_b[:, vir_b_idx]

        e_a = mf.mo_energy[0]
        e_b = mf.mo_energy[1]
        Eocc_a = e_a[occ_a_idx]
        Evir_a = e_a[vir_a_idx]
        Eocc_b = e_b[occ_b_idx]
        Evir_b = e_b[vir_b_idx]

        # OS integrals & pre-weighted
        eri_abab = ao2mo.general(mol, (occ_a, vir_a, occ_b, vir_b)
                      ).reshape(len(Eocc_a), len(Evir_a),
                                len(Eocc_b), len(Evir_b))
        denom_os = 1.0 / (Eocc_a[:, None, None, None]
                          - Evir_a[None, :, None, None]
                          + Eocc_b[None, None, :, None]
                          - Evir_b[None, None, None, :])
        F_OS = eri_abab * denom_os

        # SS integrals + antisymmetrize
        eri_aaaa = ao2mo.general(mol, (occ_a, vir_a, occ_a, vir_a)
                       ).reshape(len(Eocc_a), len(Evir_a),
                                 len(Eocc_a), len(Evir_a))
        denom_aa = 1.0 / (Eocc_a[:, None, None, None]
                          - Evir_a[None, :, None, None]
                          + Eocc_a[None, None, :, None]
                          - Evir_a[None, None, None, :])
        F_SS_a = 0.5* (eri_aaaa - eri_aaaa.swapaxes(1, 3)) * denom_aa

        eri_bbbb = ao2mo.general(mol, (occ_b, vir_b, occ_b, vir_b)
                       ).reshape(len(Eocc_b), len(Evir_b),
                                 len(Eocc_b), len(Evir_b))
        denom_bb = 1.0 / (Eocc_b[:, None, None, None]
                          - Evir_b[None, :, None, None]
                          + Eocc_b[None, None, :, None]
                          - Evir_b[None, None, None, :])
        F_SS_b = 0.5* (eri_bbbb - eri_bbbb.swapaxes(1, 3)) * denom_bb

        # --- loop over grid chunks -----------------------------------
        for start in range(0, ngrids, batch_size):
            end = min(start + batch_size, ngrids)
            pts = coords[start:end]

            rpq  = mol.intor('int1e_grids', grids=pts)
            ao   = mol.eval_gto('GTOval', pts)

            # AO→MO values for each spin
            mo_a_occ = ao.dot(occ_a)
            mo_a_vir = ao.dot(vir_a)
            mo_b_occ = ao.dot(occ_b)
            mo_b_vir = ao.dot(vir_b)

            # OS density chunk: alpha-occ × alpha-vir combined with beta part
            A_os = np.einsum('rpq,pj,qb->rjb', rpq, occ_b, vir_b, optimize=True)
            mp2_OS[start:end] = np.einsum(
                'rjb,ri,ra,iajb->r',
                A_os, mo_a_occ, mo_a_vir, F_OS,
                optimize=True)

            # SS density chunks: sum alpha-alpha plus beta-beta
            A_aa = np.einsum('rpq,pj,qb->rjb', rpq, occ_a, vir_a, optimize=True)
            chunk_aa = np.einsum(
                'rjb,ri,ra,iajb->r',
                A_aa, mo_a_occ, mo_a_vir, F_SS_a,
                optimize=True)

            A_bb = A_os  # already computed above
            chunk_bb = np.einsum(
                'rjb,ri,ra,iajb->r',
                A_bb, mo_b_occ, mo_b_vir, F_SS_b,
                optimize=True)

            mp2_SS[start:end] = chunk_aa + chunk_bb

        return mp2_OS, mp2_SS

    # --- restricted/ROHF (original) ----------------------------------------------------------------
    # assume mo_coeff.ndim == 2
    nocc     = np.count_nonzero(mf.mo_occ)
    occ_orb  = mf.mo_coeff[:, :nocc]
    vir_orb  = mf.mo_coeff[:,  nocc:]
    eri_ovov = mo_eri(mol, mf.mo_energy, mf.mo_coeff, mf.mo_occ)
    Eocc   = mf.mo_energy[:nocc]
    Evir   = mf.mo_energy[nocc:]
    denom  = 1.0 / (Eocc[:, None, None, None]
                    - Evir[None, :, None, None]
                    + Eocc[None, None, :, None]
                    - Evir[None, None, None, :])
    # spatial orbitals: OS amplitude (ia|jb)/D, SS amplitude
    # [(ia|jb) - (ib|ja)]/D (both spin pairs aa and bb together)
    F_OS = eri_ovov * denom
    F_SS = (eri_ovov - eri_ovov.swapaxes(1, 3)) * denom

    for start in range(0, ngrids, batch_size):
        end = min(start + batch_size, ngrids)
        pts = coords[start:end]

        rpq  = mol.intor('int1e_grids', grids=pts)
        ao   = mol.eval_gto('GTOval', pts)

        mocc = ao.dot(occ_orb)
        mvir = ao.dot(vir_orb)
        # Coulomb potential of the pair density phi_j phi_b at r_g
        Ajb  = np.einsum('rpq,pj,qb->rjb',
                         rpq, occ_orb, vir_orb, optimize=True)

        mp2_OS[start:end] = np.einsum('rjb,ri,ra,iajb->r',
                                      Ajb, mocc, mvir, F_OS,
                                      optimize=True)
        mp2_SS[start:end] = np.einsum('rjb,ri,ra,iajb->r',
                                      Ajb, mocc, mvir, F_SS,
                                      optimize=True)

    return mp2_OS, mp2_SS


# =====================================================================
# =====================================================================
#   RI Coulomb hole gauge (combined Nora / Artur version, Oct 2026)
# =====================================================================
# =====================================================================

import os as _os
import time as _time
import resource as _resource

import scipy.linalg as _sla
from pyscf import df as _df, gto as _gto, lib as _lib, lo as _lo
from pyscf.data.elements import chemcore as _chemcore
from pyscf.dft import numint as _numint


# ---------------------------------------------------------------------
# A. Timing and memory utilities
#    Used by the driver to write the per stage profile and to stamp
#    every log line with the current and peak memory use, so that a
#    job killed by the scheduler still shows where it stopped.
# ---------------------------------------------------------------------
def current_rss_mb():
    """Current resident set size of this process, in MB (Linux only)."""
    try:
        with open("/proc/self/statm", "r") as f:
            rss_pages = int(f.readline().split()[1])
        return rss_pages * _os.sysconf("SC_PAGE_SIZE") / 1024**2
    except Exception:
        return float("nan")


def peak_rss_mb():
    """Peak resident set size of this process so far, in MB (never decreases).

    ru_maxrss is in kB on Linux (in bytes on macOS, where this value
    would be 1024 times too large).
    """
    return _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Timer:
    """Context manager: wall time, RSS before/after, peak RSS so far.

    Usage:
        with Timer() as t:
            work()
        t.dt, t.rss_before, t.rss_after, t.peak_after
    """

    def __enter__(self):
        self.t0 = _time.perf_counter()
        self.rss_before = current_rss_mb()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.dt = _time.perf_counter() - self.t0
        self.rss_after = current_rss_mb()
        self.peak_after = peak_rss_mb()


def log(msg):
    """Print with a wall-clock time and current/peak RSS stamp, flushed
    immediately, so the SLURM .out file shows progress (and the last
    memory reading) even if the job is killed."""
    print(f"[{_time.strftime('%H:%M:%S')} | RSS {current_rss_mb():9.1f} MB | "
          f"peak {peak_rss_mb():9.1f} MB] {msg}", flush=True)


def _mb(n_elements):
    """Size of a float64 array with n_elements entries, in MB."""
    return n_elements * 8 / 1024**2


# ---------------------------------------------------------------------
# B. Orbital spaces in one common layout
#    restricted:   one channel with the spatial orbitals
#    unrestricted: channel 0 = alpha, channel 1 = beta
#    Every channel is a dict with
#      Co, Cv   occupied / virtual MO coefficients (nao x nocc, nao x nvir)
#      eo, ev   occupied / virtual orbital energies
# ---------------------------------------------------------------------
def orbital_channels(mf):
    """Return (unrestricted, list of dicts with Co, Cv, eo, ev)."""
    mo_coeff = np.asarray(mf.mo_coeff)
    if mo_coeff.ndim == 3:
        chans = []
        for s in range(2):
            C, e, occ = mo_coeff[s], np.asarray(mf.mo_energy)[s], np.asarray(mf.mo_occ)[s]
            o, v = occ > 1e-8, occ < 1e-8
            chans.append({"Co": C[:, o], "Cv": C[:, v], "eo": e[o], "ev": e[v]})
        return True, chans
    o, v = mf.mo_occ > 1e-8, mf.mo_occ < 1e-8
    return False, [{"Co": mf.mo_coeff[:, o], "Cv": mf.mo_coeff[:, v],
                    "eo": mf.mo_energy[o], "ev": mf.mo_energy[v]}]


def _check_reference(mf, unres, ch):
    """Integer occupations and a positive occupied-virtual gap in every
    channel; otherwise the MP2 denominators are not defined."""
    occ = np.asarray(mf.mo_occ)
    allowed = [0, 1] if unres else [0, 2]
    if not np.all(np.isin(np.round(occ, 8), allowed)):
        raise ValueError("Fractional occupations are not supported")
    for s, c in enumerate(ch):
        if len(c["eo"]) and len(c["ev"]) and c["ev"].min() <= c["eo"].max():
            raise ValueError(f"Nonpositive occupied-virtual gap in channel {s}")


# ---------------------------------------------------------------------
# C. Raw three-index integrals (Q|ia) in the ORIGINAL auxiliary basis,
#    layout (nocc, nvir, naux), built block-wise over auxiliary shells
#    so that at most about p_block * nao^2 * 8 bytes of AO integrals
#    exist at any time. PySCF's DF machinery (whose buffers grow with
#    max_memory) is not used.
# ---------------------------------------------------------------------
def _aux_shell_blocks(auxmol, p_block):
    """Yield (shell0, shell1, func0, func1) covering about p_block functions each.

    Blocks always contain whole shells; a single shell larger than
    p_block forms a block of its own.
    """
    ao_loc = auxmol.ao_loc_nr()
    sh0 = 0
    while sh0 < auxmol.nbas:
        sh1 = sh0 + 1
        while sh1 < auxmol.nbas and ao_loc[sh1 + 1] - ao_loc[sh0] <= p_block:
            sh1 += 1
        yield sh0, sh1, ao_loc[sh0], ao_loc[sh1]
        sh0 = sh1


def df_ov_raw(mol, auxmol, C_occ, C_vir, p_block=100):
    """(ia|Q), shape (nocc, nvir, naux), Q in the original auxiliary basis.

    For every block of auxiliary shells: compute the AO integrals
    (uv|P) (lower triangle, unpacked to full), transform u -> i and
    v -> a, and store the result in the P slice of the output.
    """
    naux = auxmol.nao_nr()
    no, nv = C_occ.shape[1], C_vir.shape[1]
    out = np.empty((no, nv, naux))
    if mol.cart != auxmol.cart:
        raise ValueError("Orbital and auxiliary molecules must use the same cart/spherical convention")
    if no == 0 or nv == 0:
        return out
    # Combined-molecule integral interface with auxiliary shell indices
    # offset by mol.nbas (some older PySCF aux_e2 wrappers reject the
    # valid endpoint sh1 == auxmol.nbas).
    combined = _gto.mole.conc_mol(mol, auxmol)
    offset = mol.nbas
    for sh0, sh1, p0, p1 in _aux_shell_blocks(auxmol, p_block):
        # (uv|P) for P in this block, packed lower triangle in u >= v
        j3c = combined.intor("int3c2e", aosym="s2ij",
                             shls_slice=(0, mol.nbas, 0, mol.nbas,
                                         offset + sh0, offset + sh1))
        blk = _lib.unpack_tril(np.ascontiguousarray(j3c.T))      # (nblk, nao, nao)
        del j3c
        tmp = np.einsum("Puv,ui->Piv", blk, C_occ, optimize=True)
        del blk
        # (nblk, nocc, nvir) -> written into the aux slice of (nocc, nvir, naux)
        out[:, :, p0:p1] = np.einsum("Piv,va->iaP", tmp, C_vir, optimize=True)
        del tmp
    return out


# ---------------------------------------------------------------------
# D. Fitting metric (P|Q) and its factorisation, applied to the LAST
#    (auxiliary) index of a (..., naux) array.
#    Cholesky (P|Q) = L L^T if possible, otherwise eigendecomposition
#    with removal of near-linear dependencies (as PySCF does).
#      to_B : X (..., naux) -> X L^-T          (symmetric DF factor B)
#      to_d : Z (..., nK)   -> Z L^-1          (back to fit coefficients)
#    so that (ia|jb)_DF = sum_K B^ia_K B^jb_K and d = (P|Q)^-1 (Q|ia).
# ---------------------------------------------------------------------
class FitMetric:
    """Factorised Coulomb metric (P|Q) of an auxiliary basis.

    Attributes
      kind   'cholesky' or 'eigh'
      naux   number of auxiliary functions
      nK     number of kept columns (naux for Cholesky, fewer for eigh
             if near-linear dependencies were removed)
      L      lower Cholesky factor          (only for kind == 'cholesky')
      V      V w^-1/2 of the kept eigenpairs (only for kind == 'eigh')
    lindep is the relative eigenvalue threshold of the eigh fallback.
    """

    def __init__(self, auxmol, lindep=1e-10):
        j2c = auxmol.intor("int2c2e")
        self.naux = j2c.shape[0]
        try:
            self.L = _sla.cholesky(j2c, lower=True)
            self.kind = "cholesky"
            self.nK = self.naux
        except np.linalg.LinAlgError:
            w, V = _sla.eigh(j2c)
            keep = w > lindep * w.max()
            self.V = V[:, keep] / np.sqrt(w[keep])[None, :]   # V w^-1/2, (naux, nK)
            self.kind = "eigh"
            self.nK = int(keep.sum())
        del j2c

    def to_B(self, X, row_block=4096):
        """In place (Cholesky) or new array (eigh): (..., naux) -> (..., nK)."""
        shp = X.shape
        X2 = X.reshape(-1, shp[-1])
        if self.kind == "cholesky":
            # triangular solves in row blocks, so the transposed
            # temporary stays small
            for r0 in range(0, X2.shape[0], row_block):
                r1 = min(r0 + row_block, X2.shape[0])
                # rows of X L^-T  =  (L^-1 X^T)^T
                X2[r0:r1] = _sla.solve_triangular(self.L, X2[r0:r1].T, lower=True,
                                                  check_finite=False).T
            return X
        return (X2 @ self.V).reshape(shp[:-1] + (self.nK,))

    def to_d(self, Z, row_block=4096):
        """In place (Cholesky) or new array (eigh): (..., nK) -> (..., naux)."""
        shp = Z.shape
        Z2 = Z.reshape(-1, shp[-1])
        if self.kind == "cholesky":
            for r0 in range(0, Z2.shape[0], row_block):
                r1 = min(r0 + row_block, Z2.shape[0])
                # rows of Z L^-1  =  (L^-T Z^T)^T
                Z2[r0:r1] = _sla.solve_triangular(self.L, Z2[r0:r1].T, lower=True,
                                                  trans="T", check_finite=False).T
            return Z
        return (Z2 @ self.V.T).reshape(shp[:-1] + (self.naux,))


# ---------------------------------------------------------------------
# E. Build Y (the only large object needed on the grid)
#
#    Steps of build_coulomb_Y:
#      1. (ia|Q) for every spin channel, transformed to B = (ia|Q) L^-T
#      2. pair loop: amplitudes F_iajb from B, accumulated into
#         Y^ia_K = sum_jb F_iajb B^jb_K, together with E(DF-MP2)
#      3. Y back to fit coefficients (Y L^-1), optional localization of
#         the occupied orbitals, norms for the grid screening
# ---------------------------------------------------------------------
def coulomb_memory_estimate(mf, naux, split=True):
    """Memory estimate in MB of the largest arrays of the Y build.

    Returns a dict {description: MB}; the last entry is the sum. The AO
    three-index block (p_block) is not included, the driver prints it
    separately.
    """
    unres, ch = orbital_channels(mf)
    ov = [c["Co"].shape[1] * c["Cv"].shape[1] for c in ch]
    nv = max(c["Cv"].shape[1] for c in ch)
    B = _mb(naux * sum(ov))
    if unres:
        Y = _mb(naux * sum(ov)) + (_mb(naux * ov[0]) if split else 0.0)
    else:
        Y = _mb(naux * ov[0]) * (2 if split else 1)
    est = {
        "B (DF factor, freed before grid)": B,
        "Y tensors (kept for grid stage)": Y,
        "pair block temporaries (minimum; up to work_mb)": 6 * _mb(nv * nv),
    }
    est["estimated peak of this stage"] = sum(est.values())
    return est


def _response_restricted(B, eo, ev, split, verbose, work_mb=256, profile=None):
    """Triangular pair loop (Artur's i >= j symmetry), restricted reference,
    with the j index processed in blocks so that every product is one
    large GEMM (as in the old blocked build).

    B: (o, v, K) symmetric DF factor. Returns Y_tot, Y_os (o, v, K) in the
    K basis and E_os, E_ss. For every i and a block J = j0..j1-1 (j <= i):
        g[a,j,b]  = (ia|jb)                     one GEMM  B_i B_J^T
        Y[i]     += sum_jb W[a,j,b] B[j,b]      one GEMM
        Y[j]     += sum_a  W[a,j,b] B[i,a]      one GEMM, j < i only
    with W = F_iajb, using F_jbia = F_iajb. work_mb bounds the block
    temporaries (about 6 arrays of v x nj x v), minimum one j.

    Energies: every (i,j) pair with j < i is visited once and counted
    twice (pair weight 2), the diagonal pair j == i once.
    """
    no, nv, nK = B.shape
    Y_tot = np.zeros_like(B)
    Y_os = np.zeros_like(B) if split else None
    E_os = E_tot = 0.0
    if no == 0 or nv == 0:
        return Y_tot, Y_os, 0.0, 0.0
    # number of occupied j per block, from the work_mb budget
    jb = max(1, int(work_mb * 1024**2 / (6 * 8 * nv * nv)))
    if profile is not None:
        profile["j_block"] = jb
    report = max(1, no // 10)          # progress message every ~10 %
    for i in range(no):
        Bi = B[i]                                               # (v, K)
        for j0 in range(0, i + 1, jb):
            j1 = min(j0 + jb, i + 1)
            nj = j1 - j0
            BJ = B[j0:j1].reshape(nj * nv, nK)                  # contiguous view
            g = np.dot(Bi, BJ.T).reshape(nv, nj, nv)          # g[a,j,b] = (ia|jb)
            den = (eo[i] + eo[j0:j1][None, :, None]
                   - ev[:, None, None] - ev[None, None, :])     # D[a,j,b]
            t = g / den                                         # OS amplitude (ia|jb)/D
            w = 2.0 * t
            w -= g.transpose(2, 1, 0) / den                     # total: [2(ia|jb) - (ib|ja)]/D
            # pair weights: 1 for j == i, 2 for j < i
            fac = np.full(nj, 2.0)
            if j1 == i + 1:
                fac[-1] = 1.0
            E_os += float(np.einsum("ajb,ajb,j->", t, g, fac))
            E_tot += float(np.einsum("ajb,ajb,j->", w, g, fac))
            del g, den
            # Y[i] += W B_J
            Y_tot[i] += np.dot(w.reshape(nv, nj * nv), BJ)
            if split:
                Y_os[i] += np.dot(t.reshape(nv, nj * nv), BJ)
            # Y[j] += W^T B_i for j < i (the j == i term is already in Y[i])
            jt1 = j1 if j1 <= i else i                          # exclude j == i
            if jt1 > j0:
                ntj = jt1 - j0
                wT = np.ascontiguousarray(w[:, :ntj, :].transpose(1, 2, 0)).reshape(ntj * nv, nv)
                Y_tot[j0:jt1] += np.dot(wT, Bi).reshape(ntj, nv, nK)
                del wT
                if split:
                    tT = np.ascontiguousarray(t[:, :ntj, :].transpose(1, 2, 0)).reshape(ntj * nv, nv)
                    Y_os[j0:jt1] += np.dot(tT, Bi).reshape(ntj, nv, nK)
                    del tT
            del t, w
        if verbose and (i % report == 0 or i == no - 1):
            log(f"  Y build: occupied {i + 1:5d} of {no}")
    return Y_tot, Y_os, E_os, E_tot - E_os


def _response_unrestricted(Ba, Bb, a, b, split, verbose, work_mb=256, profile=None):
    """Pair loops for an unrestricted reference, j processed in blocks of
    one GEMM each (no four-index blocks; work_mb bounds the temporaries).

    Same-spin (each spin, pairs j < i; i = j vanishes exactly):
        W[a,j,b] = 0.5 [(ia|jb) - (ib|ja)] / D,
        Y_s[i] += sum_jb W B_j,   Y_s[j] += sum_a W B_i
    Opposite spin, alpha pair at r, beta pair at r' (mp2_den_batched
    convention, so the OS density is carried by the alpha channel):
        T[a,j,b] = (ia|jb) / D,   Ya[i] += sum_jb T Bb_j

    Ba, Bb: DF factors of the alpha and beta channel; a, b: the channel
    dicts of orbital_channels. Returns Ya_tot, Ya_os, Yb_tot, E_os, E_ss.
    """
    Ya_tot = np.zeros_like(Ba)
    Ya_os = np.zeros_like(Ba) if split else None
    Yb_tot = np.zeros_like(Bb)
    E_os = E_ss = 0.0
    nK = Ba.shape[2]
    nva, nvb = Ba.shape[1], Bb.shape[1]
    vmax = max(nva, nvb, 1)
    jb = max(1, int(work_mb * 1024**2 / (6 * 8 * vmax * vmax)))
    if profile is not None:
        profile["j_block"] = jb

    # opposite spin: alpha i, block of beta j
    if nva and nvb:
        for i in range(Ba.shape[0]):
            for j0 in range(0, Bb.shape[0], jb):
                j1 = min(j0 + jb, Bb.shape[0])
                nj = j1 - j0
                BJ = Bb[j0:j1].reshape(nj * nvb, nK)
                g = np.dot(Ba[i], BJ.T).reshape(nva, nj, nvb)
                den = (a["eo"][i] + b["eo"][j0:j1][None, :, None]
                       - a["ev"][:, None, None] - b["ev"][None, None, :])
                t = g / den
                E_os += float(np.einsum("ajb,ajb->", t, g))
                y = np.dot(t.reshape(nva, nj * nvb), BJ)
                Ya_tot[i] += y
                if split:
                    Ya_os[i] += y
                del g, den, t, y
    if verbose:
        log("  Y build: opposite-spin pairs done")

    # same spin: i, block of j < i
    for c, Bs, Yt in [(a, Ba, Ya_tot), (b, Bb, Yb_tot)]:
        nv = Bs.shape[1]
        if nv == 0:
            continue
        for i in range(Bs.shape[0]):
            for j0 in range(0, i, jb):
                j1 = min(j0 + jb, i)
                nj = j1 - j0
                BJ = Bs[j0:j1].reshape(nj * nv, nK)
                g = np.dot(Bs[i], BJ.T).reshape(nv, nj, nv)
                den = (c["eo"][i] + c["eo"][j0:j1][None, :, None]
                       - c["ev"][:, None, None] - c["ev"][None, None, :])
                w = g - g.transpose(2, 1, 0)
                w *= 0.5
                w /= den
                # factor 2: pair (i,j) and (j,i) counted once here
                E_ss += 2.0 * float(np.einsum("ajb,ajb->", w, g))
                del g, den
                Yt[i] += np.dot(w.reshape(nv, nj * nv), BJ)
                wT = np.ascontiguousarray(w.transpose(1, 2, 0)).reshape(nj * nv, nv)
                Yt[j0:j1] += np.dot(wT, Bs[i]).reshape(nj, nv, nK)
                del w, wT
    if verbose:
        log("  Y build: same-spin pairs done")
    return Ya_tot, Ya_os, Yb_tot, E_os, E_ss


def localize_occupied(mol, co, separate_core=True):
    """Boys-localize the occupied orbitals (Artur), keeping the core and
    valence spaces separate. Returns the localized orbitals cl and the
    rotation u with cl = co u."""
    nc = min(_chemcore(mol), co.shape[1])
    # core is separated only if the occupied set is the full closed-shell set
    nc = nc if separate_core and co.shape[1] == mol.nelectron // 2 else 0
    groups = [co[:, :nc], co[:, nc:]] if nc else [co]
    ans = []
    for c in groups:
        if c.shape[1] > 1:
            loc = _lo.Boys(mol, c)
            loc.conv_tol = 1e-9
            loc.max_cycle = 200
            loc.verbose = 0
            c = loc.kernel()
        ans.append(c)
    cl = np.hstack(ans)
    # u = co^T S cl, must be orthogonal (pure rotation within the occupied space)
    u = co.T @ mol.intor_symmetric("int1e_ovlp") @ cl
    if not np.allclose(u.T @ u, np.eye(co.shape[1]), atol=2e-8):
        raise RuntimeError("Occupied localization lost orthonormality")
    return cl, u


def _rotate_occupied_inplace(Y, u, block_mb=64):
    """Y[j] <- sum_i u_ij Y[i] in place, using column blocks of the
    (o, v*naux) view, so only an o x block temporary is allocated."""
    no = Y.shape[0]
    Y2 = Y.reshape(no, -1)
    blk = max(1, int(block_mb * 1024**2 / (8 * max(1, no))))
    for c0 in range(0, Y2.shape[1], blk):
        c1 = min(c0 + blk, Y2.shape[1])
        Y2[:, c0:c1] = u.T @ Y2[:, c0:c1]


def build_coulomb_Y(mf, auxbasis=None, p_block=100, split=True, localize=False,
                    work_mb=256, profile=None, verbose=True):
    """
    Build everything the RI Coulomb hole gauge needs on the grid.

    work_mb bounds the pair block temporaries of the response (minimum
    one pair). p_block bounds the AO three-index integral block (about
    1.5 * p_block * nao^2 * 8 bytes). Neither is a total memory limit.

    localize=True rotates the occupied orbitals (and Y) to Boys-localized
    orbitals. The density is invariant under this rotation; it is only
    useful together with screening (screen_tol > 0) on the grid.

    auxbasis=None uses PySCF's MP2-fit auxiliary basis
    (df.addons.make_auxbasis(mol, mp2fit=True)). profile, if given, is a
    dict that receives timings and sizes (naux, metric, nK, j_block,
    int3c_time, y_build_time, backtransform_localize_time, Y_mb).

    Returns a dict with
      auxmol       auxiliary molecule
      channels     list of dicts, one per pair channel at r:
                     Co, Cv     orbitals of the pair phi_i phi_a at r
                                (Co localized if localize=True)
                     Y_tot      (nocc, nvir, naux), total (OS + SS)
                     Y_os       (nocc, nvir, naux) or None (no OS part in
                                this channel, or split=False)
                     Ynorm      per occupied max(||Y_tot[i]||, ||Y_os[i]||)
      E_os, E_ss   DF-MP2 opposite-spin / same-spin energies
      E_tot        E_os + E_ss
      split, localized, reference
    """
    mol = mf.mol
    if auxbasis is None:
        auxbasis = _df.addons.make_auxbasis(mol, mp2fit=True)
    auxmol = _df.addons.make_auxmol(mol, auxbasis)
    naux = auxmol.nao_nr()
    unres, ch = orbital_channels(mf)
    _check_reference(mf, unres, ch)
    prof = profile if profile is not None else {}
    prof["naux"] = naux
    if p_block < 1 or work_mb <= 0:
        raise ValueError("p_block and work_mb must be positive")

    # 1. (ia|Q) per spin channel, transformed to the symmetric factor B
    t0 = _time.perf_counter()
    metric = FitMetric(auxmol)
    prof["metric"] = metric.kind
    prof["nK"] = metric.nK
    B = []
    for s, c in enumerate(ch):
        X = df_ov_raw(mol, auxmol, c["Co"], c["Cv"], p_block=p_block)
        B.append(metric.to_B(X))
        del X
        if verbose:
            log(f"  (ia|Q) built and fitted for channel {s}: shape {B[-1].shape}, "
                f"{_mb(B[-1].size):.1f} MB, metric factorisation = {metric.kind}")
    prof["int3c_time"] = _time.perf_counter() - t0

    # 2. amplitudes pair by pair, accumulated into Y (in the K basis)
    t0 = _time.perf_counter()
    if not unres:
        c = ch[0]
        Y_tot, Y_os, E_os, E_ss = _response_restricted(B[0], c["eo"], c["ev"], split,
                                                       verbose, work_mb, prof)
        del B
        raw = [(c, Y_tot, Y_os)]
    else:
        a, b = ch
        Ya_tot, Ya_os, Yb_tot, E_os, E_ss = _response_unrestricted(B[0], B[1], a, b,
                                                                   split, verbose,
                                                                   work_mb, prof)
        del B
        # the beta channel carries no OS part (OS density lives in alpha)
        raw = [(a, Ya_tot, Ya_os), (b, Yb_tot, None)]
    prof["y_build_time"] = _time.perf_counter() - t0

    # 3. back to fit coefficients, optional localization, norms for screening
    #    (raw is consumed with pop, so each Y is referenced only once and
    #    the eigh back-transformation can free the K basis copy)
    t0 = _time.perf_counter()
    channels = []
    while raw:
        c, Yt, Yo = raw.pop(0)
        Yt = metric.to_d(Yt)
        Yo = metric.to_d(Yo) if Yo is not None else None
        Co = c["Co"]
        if localize and Co.shape[1] > 1:
            Co, u = localize_occupied(mol, Co, separate_core=not unres)
            _rotate_occupied_inplace(Yt, u)
            if Yo is not None:
                _rotate_occupied_inplace(Yo, u)
        no = Co.shape[1]
        # explicit second dimension, so that empty channels (nocc = 0) work
        ncol = Yt.shape[1] * Yt.shape[2]
        Ynorm = np.linalg.norm(Yt.reshape(no, ncol), axis=1)
        if Yo is not None:
            Ynorm = np.maximum(Ynorm, np.linalg.norm(Yo.reshape(no, ncol), axis=1))
        channels.append({"Co": Co, "Cv": c["Cv"], "Y_tot": Yt, "Y_os": Yo, "Ynorm": Ynorm})
        del Yt, Yo
    del metric
    prof["backtransform_localize_time"] = _time.perf_counter() - t0
    prof["Y_mb"] = sum(_mb(c["Y_tot"].size) + (_mb(c["Y_os"].size) if c["Y_os"] is not None else 0)
                       for c in channels)

    return {"auxmol": auxmol, "channels": channels, "split": split, "localized": localize,
            "E_os": E_os, "E_ss": E_ss, "E_tot": E_os + E_ss,
            "reference": "unrestricted" if unres else "restricted"}


# ---------------------------------------------------------------------
# F. Grid evaluation of the RI Coulomb hole gauge
#
#    per batch of points g:
#      U_gP  = int chi_P(r') / |r_g - r'| dr'
#      q(g) += sum_i phi_i(g) sum_a phi_a(g) sum_P U_gP Y_iaP
#    evaluated over chunks of consecutive occupied orbitals, so only
#    npt x occ_chunk x nvir of Z exists at a time (not npt x nocc x nvir).
#
#    Screening (screen_tol > 0, meaningful with localized occupieds):
#      |contribution of occupied i at g|
#          <= |phi_i(g)| ||phi_virt(g)|| ||U_g|| ||Y_i||_F  =: b_gi
#      occupied i is skipped for the whole batch if max_g b_gi <= screen_tol;
#      the integrated error is bounded by sum_g |w_g| b_gi over the skipped
#      i (reported as screen_l1_bound, needs weights).
# ---------------------------------------------------------------------
def coulomb_grid_batch(mol, Yd, requested_batch, target_mb=1000, occ_chunk=8):
    """Grid batch size such that the per batch arrays stay below target_mb.

    Per grid point: U (naux), AO values (nao), and for every channel the
    occupied and virtual orbital values plus one Z chunk
    (occ_chunk * nvir).
    """
    naux = Yd["auxmol"].nao_nr()
    per_point = naux + mol.nao_nr()
    for c in Yd["channels"]:
        nv = c["Cv"].shape[1]
        per_point += c["Co"].shape[1] + 2 * nv + occ_chunk * nv
    safe = max(1, int(target_mb * 1024**2 / (8 * per_point)))
    return min(requested_batch, safe)


def _kept_runs(keep, occ_chunk):
    """Split the indices of kept occupieds into runs of consecutive
    indices of at most occ_chunk orbitals (contiguous Y slices, no copy).

    Example: keep = [T, T, F, T, T, T], occ_chunk = 2
             -> [(0, 2), (3, 5), (5, 6)]
    """
    idx = np.flatnonzero(keep)
    runs = []
    start = prev = None
    for i in idx:
        if start is None:
            start = prev = i
        elif i == prev + 1 and i - start < occ_chunk:
            prev = i
        else:
            runs.append((start, prev + 1))
            start = prev = i
    if start is not None:
        runs.append((start, prev + 1))
    return runs


def eval_coulomb_density_batched(mol, Yd, coords, *, weights=None, batch_size=1000,
                                 target_mb=1000, screen_tol=0.0, occ_chunk=8,
                                 profile=None, verbose=True):
    """
    Return (q_os, q_ss) of the RI Coulomb hole gauge on coords.
    If Yd was built with split=False, q_os is None and q_ss holds the
    TOTAL density (OS + SS).
    weights is only used for the screening error bound.

    Yd is the dict returned by build_coulomb_Y; it can be reused for any
    number of grids. The effective batch size is the smaller of
    batch_size and the value from coulomb_grid_batch(target_mb).
    """
    if screen_tol < 0:
        raise ValueError("screen_tol must be nonnegative")
    auxmol = Yd["auxmol"]
    split = Yd["split"]
    ngrid = coords.shape[0]
    bs = coulomb_grid_batch(mol, Yd, batch_size, target_mb, occ_chunk)
    q_tot = np.zeros(ngrid)
    q_os = np.zeros(ngrid) if split else None
    prof = profile if profile is not None else {}
    prof.update({"batch": bs, "n_batches": 0, "potential_time": 0.0, "ao_time": 0.0,
                 "gemm_time": 0.0, "screen_tol": screen_tol, "screen_l1_bound": 0.0,
                 "occ_kept": 0, "occ_possible": 0})
    n_batches = (ngrid + bs - 1) // bs
    report_every = max(1, n_batches // 20)   # progress message every ~5 %

    for ib, s0 in enumerate(range(0, ngrid, bs)):
        s1 = min(s0 + bs, ngrid)
        pts = coords[s0:s1]
        t0 = _time.perf_counter()
        # Coulomb potential of every auxiliary function at the grid
        # points: unit point charges at pts interacting with chi_P
        U = _gto.mole.intor_cross("int2c2e", _gto.fakemol_for_charges(pts), auxmol)  # (npt, naux)
        t1 = _time.perf_counter()
        ao = _numint.eval_ao(mol, pts, deriv=0)
        t2 = _time.perf_counter()
        Unorm = np.linalg.norm(U, axis=1) if screen_tol > 0 else None
        for c in Yd["channels"]:
            Yt, Yo = c["Y_tot"], c["Y_os"]
            no, nv = Yt.shape[0], Yt.shape[1]
            if no == 0 or nv == 0:
                continue
            po, pv = ao @ c["Co"], ao @ c["Cv"]          # phi_i(g), phi_a(g)
            if screen_tol > 0:
                # pointwise bounds b_gi and batch decision per occupied
                pref = np.abs(po) * (np.linalg.norm(pv, axis=1) * Unorm)[:, None]
                keep = pref.max(axis=0) * c["Ynorm"] > screen_tol
                if weights is not None and not keep.all():
                    wabs = np.abs(weights[s0:s1])
                    prof["screen_l1_bound"] += float(
                        (wabs @ pref[:, ~keep]) @ c["Ynorm"][~keep])
                del pref
            else:
                keep = np.ones(no, dtype=bool)
            prof["occ_kept"] += int(keep.sum())
            prof["occ_possible"] += no
            for i0, i1 in _kept_runs(keep, occ_chunk):
                ni = i1 - i0
                # contiguous slice Y[i0:i1] viewed as (ni*nv, naux)
                # Z[g,i,a] = sum_P U_gP Y_iaP
                Z = (U @ Yt[i0:i1].reshape(ni * nv, -1).T).reshape(-1, ni, nv)
                q_tot[s0:s1] += np.einsum("gi,gia,ga->g", po[:, i0:i1], Z, pv, optimize=True)
                if Yo is not None:
                    Z = (U @ Yo[i0:i1].reshape(ni * nv, -1).T).reshape(-1, ni, nv)
                    q_os[s0:s1] += np.einsum("gi,gia,ga->g", po[:, i0:i1], Z, pv, optimize=True)
                del Z
            del po, pv
        del U, ao
        t3 = _time.perf_counter()
        prof["potential_time"] += t1 - t0
        prof["ao_time"] += t2 - t1
        prof["gemm_time"] += t3 - t2
        prof["n_batches"] += 1
        if verbose and (ib % report_every == 0 or ib == n_batches - 1):
            log(f"  Coulomb grid batch {ib + 1:6d}/{n_batches} (points {s0}-{s1} of {ngrid})")

    if split:
        return q_os, q_tot - q_os
    return None, q_tot


# ---------------------------------------------------------------------
# G. Batched grid features (rho, gradient invariants, tau):
#      rho_s     = sum_i |phi_is|^2
#      grad rho_s = 2 sum_i phi_is grad phi_is
#      g_ss'     = grad rho_s . grad rho_s'   (gaa, gab, gbb)
#      tau_sigma = 0.5 * sum_i |grad phi_i sigma|^2
#    One AO evaluation with first derivatives (deriv=1) per batch.
# ---------------------------------------------------------------------
def eval_features_batched(mol, mf, coords, *, batch_size=10_000):
    """Spin resolved rho, gaa, gab, gbb, tau_a, tau_b on coords, in batches.

    Returns a dict with the keys rho_a, rho_b, gaa, gab, gbb, tau_a,
    tau_b and rho = rho_a + rho_b. For a restricted reference the alpha
    and beta values are identical (each half of the total density).
    """
    unres, ch = orbital_channels(mf)
    ngrid = coords.shape[0]
    out = {k: np.zeros(ngrid) for k in ("rho_a", "rho_b", "gaa", "gab", "gbb", "tau_a", "tau_b")}
    for s0 in range(0, ngrid, batch_size):
        s1 = min(s0 + batch_size, ngrid)
        # ao1[0] = values, ao1[1:4] = x, y, z derivatives
        ao1 = _numint.eval_ao(mol, coords[s0:s1], deriv=1)
        res = []
        for c in ch:
            mo = [ao1[k] @ c["Co"] for k in range(4)]
            rho = np.einsum("gi,gi->g", mo[0], mo[0])
            grad = np.stack([2.0 * np.einsum("gi,gi->g", mo[0], mo[k]) for k in (1, 2, 3)])
            tau = 0.5 * sum(np.einsum("gi,gi->g", mo[k], mo[k]) for k in (1, 2, 3))
            res.append((rho, grad, tau))
        if not unres:
            # restricted: beta channel identical to alpha
            res.append(res[0])
        (ra, ga, ta), (rb, gb, tb) = res
        out["rho_a"][s0:s1], out["rho_b"][s0:s1] = ra, rb
        out["gaa"][s0:s1] = np.einsum("xg,xg->g", ga, ga)
        out["gbb"][s0:s1] = np.einsum("xg,xg->g", gb, gb)
        out["gab"][s0:s1] = np.einsum("xg,xg->g", ga, gb)
        out["tau_a"][s0:s1], out["tau_b"][s0:s1] = ta, tb
        del ao1
    out["rho"] = out["rho_a"] + out["rho_b"]
    return out


# ---------------------------------------------------------------------
# H. Batched exact-exchange density (conventional Coulomb gauge EXX,
#    not fitted), same values as exx_den_spin, with the int1e_grids
#    array limited to about target_mb per batch.
#      exx_s(r) = - sum_pq w_p(r) (pq)(r) w_q(r),  w_p(r) = sum_i C_pi phi_i(r)
#    (occupied indices contracted before the Coulomb operator, Artur).
#    Returns (exx_a, exx_b); for a restricted reference exx_b = exx_a.
#    E_x(HF) = 0.5 * int (exx_a + exx_b).
# ---------------------------------------------------------------------
def exx_density_batched(mol, mf, coords, *, batch_size=10_000, target_mb=1000,
                        profile=None):
    """Exact exchange energy density per spin channel on coords.

    The batch size is the smaller of batch_size and the number of points
    for which the (npt, nao, nao) int1e_grids array fits into target_mb.
    profile, if given, receives batch, rpq_mb, n_batches and timings.
    """
    unres, ch = orbital_channels(mf)
    nao = mol.nao_nr()
    bs = max(1, min(batch_size, int(target_mb * 1024**2 / (8 * nao * nao))))
    ngrid = coords.shape[0]
    exx = [np.zeros(ngrid) for _ in ch]
    prof = profile if profile is not None else {}
    prof.update({"batch": bs, "rpq_mb": _mb(bs * nao * nao), "n_batches": 0,
                 "int1e_grids_time": 0.0, "contraction_time": 0.0})
    for s0 in range(0, ngrid, bs):
        s1 = min(s0 + bs, ngrid)
        pts = coords[s0:s1]
        t0 = _time.perf_counter()
        rpq = mol.intor("int1e_grids", grids=pts)              # (npt, nao, nao)
        t1 = _time.perf_counter()
        ao = mol.eval_gto("GTOval", pts)
        for s, c in enumerate(ch):
            Co = c["Co"]
            w = (ao @ Co) @ Co.T                               # (npt, nao)
            exx[s][s0:s1] = -np.einsum("rp,rpq,rq->r", w, rpq, w, optimize=True)
            del w
        del rpq, ao
        prof["int1e_grids_time"] += t1 - t0
        prof["contraction_time"] += _time.perf_counter() - t1
        prof["n_batches"] += 1
    if unres:
        return exx[0], exx[1]
    return exx[0], exx[0].copy()
