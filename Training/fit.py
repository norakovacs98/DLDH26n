"""
B97 fit on the full GMTKN55 with a FROZEN DLDH network (exx head and
mp2 head), using precomputed per-term energies.

Why this works:
    e_xc = exx + 2 qac (1 - LMF_x)(ex_dfa - exx)
         + (1 - LMF_MP2) * ec_B97 + LMF_MP2 * (mp2_opp + mp2_par)

    With the network frozen (LMF_x, LMF_MP2 fixed) and c_ss, c_opp
    fixed, ec_B97 is LINEAR in the 13 coefficients scal_opp[0..5],
    scal_ss[0..6]. Hence every molecular energy is

        E_mol(s) = E0_mol + sum_k s_k * B_mol,k

        E0_mol  : energy with all B97 coefficients = 0
        B_mol,k : integral of (1 - LMF_MP2) * (B97 term k)

    and every reaction energy is A_r + sum_k s_k * B_r,k. The loss is
    the WTMAD-2 of the full GMTKN55 (55 sets, 1505 reactions):

        L(s) = sum_r w_r | A_r + B_r . s - ref_r |,
        w_r  = 56.84 / (E_i * N_tot),  N_tot = number of reactions

    It is convex and piecewise linear in s. Its GLOBAL minimum is found
    exactly by linear programming (protocol of the LH24n paper: B97
    fitted on the WTMAD-2 of the full GMTKN55).

Step 1 (expensive, once): one pass over all GMTKN55 grids, network
        evaluated once per molecule, B97 terms evaluated in float64,
        result written to CACHE_FILE.
Step 2 (cheap, repeatable): LP fit from the cache.

If CACHE_FILE exists, step 1 is skipped. Delete it whenever the
restart weights, c_ss / c_opp or the grids change.

Dispersion is not included. Fitting B97 on GMTKN55 WITHOUT D4 lets
B97 absorb part of the dispersion; adding D4 afterwards then double
counts it. The LH24n paper fitted B97 in the presence of D4.
"""
import os
import sys
import glob
import inspect
import numpy as np

# ----------------------------------------------------------------------
# CONFIGURATION (must match the run that produced the network weights)
# code directory: ALL python modules (dft.py, data_loading.py,
# auxiliary_functions.py, debugtest.py, dispersion.py, ...) are taken
# from this directory. It is put at the FRONT of sys.path, so copies of
# these modules elsewhere (also in the directory of this script) are
# ignored. gmtkn55.py is searched here first, then in the directory of
# this script.
# ----------------------------------------------------------------------
CODE_DIR = '/work/kovacs/dldh_ri/training/opt_b97_diet'

# modules this script needs from CODE_DIR (checked before anything is
# imported, so a wrong CODE_DIR gives one clear error message)
REQUIRED_MODULES = ['dft.py', 'data_loading.py', 'auxiliary_functions.py',
                    'debugtest.py', 'dispersion.py', 'custom_transform.py',
                    'model_creator.py', 'DFTlayer.py']

# a module counts as present as file (name.py) or as package (name/)
_missing = [m for m in REQUIRED_MODULES
            if not (os.path.isfile(os.path.join(CODE_DIR, m))
                    or os.path.isdir(os.path.join(CODE_DIR, m[:-3])))]
if _missing:
    raise FileNotFoundError(
        f"CODE_DIR = {CODE_DIR} does not contain {_missing}; set CODE_DIR "
        f"to the directory that holds dft.py and the other modules")
sys.path.insert(0, CODE_DIR)

# network restart weights (frozen exx and mp2 heads); TurboMole tuple
# (exx_file, mp2_file) or Keras weights file
RESTART_FILE = ('/net/work/kovacs/dldh_ri/training/coulomb_dldh_diet_tbm4/restart/lr4/weights_epoch_exx_100',
                '/net/work/kovacs/dldh_ri/training/coulomb_dldh_diet_tbm4/restart/lr4/weights_epoch_mp2_100')

# cache of E0 and B (delete when anything above/below changes)
CACHE_FILE = 'b97_cache_gmtkn55_dldh.npz'

# GMTKN55 grids: GMTKN55_ROOT/<folder>/<molecule>/*_grid.txt, with
# <folder> = class name in gmtkn55.py unless overridden in GMTKN55_DIRS
GMTKN55_ROOT = "/net/beegfs/kovacs/dldh_ri_gmtkn55/new_tbm4/density_jobs/gmtkn55"
GMTKN55_DIRS = {'Amino20x4': 'AMINO20x4'}   # folder name on disk differs from the class name

# True: reactions with a missing grid file are skipped (and counted);
# False: stop with an error listing the missing molecules
SKIP_MISSING = False

# network architecture (as in calc.py)
NUM_INPUTS        = 7
FEATURES          = [True, True, False, True, False, False, False, False]
HIDDEN_UNITS      = 128
NUM_LAYERS        = 4
ACTIVATION_HIDDEN = 'gelu'
ACTIVATION_OUTPUT = 'sigmoid'
INPUT_SQUEEZE     = 'SignedLogTransform'
LINEAR_SCALING    = 'm0p1'

# functional (as in calc.py)
X_MODEL   = 'PBE'
C_MODEL   = 'B97'
RS_MODEL  = False
QAC_MODEL = ['none']
NLX       = 1.0

# start values; entries not optimized stay at these values
SCAL_OPP = [ 1.511628917 , -4.2166950473,  8.2728198025, -6.0265241946,  0.          ,  0.          ]
SCAL_SS  = [-0.0667293976,  0.7420005172, -0.8474474742,  0.1797997541,  0.          ,  0.          ,  0.          ]

C_SS     = 0.09544         # fixed (nonlinear parameter)
C_OPP    = 0.004987        # fixed (nonlinear parameter)

# which coefficients are optimized (indices into SCAL_OPP / SCAL_SS)
OPTIMIZE_OPP = [0, 1, 2, 3]
OPTIMIZE_SS  = [0, 1, 2, 3]

# optional bounds per optimized coefficient, same order as
# OPTIMIZE_OPP + OPTIMIZE_SS, e.g. [(-10, 10)] * 8; None = unbounded
BOUNDS = None

KCAL = 627.5096080305927   # Hartree -> kcal/mol
N_OPP, N_SS = 6, 7         # number of B97 coefficients

# WTMAD-2 reference data: mean absolute reference energy of every
# GMTKN55 subset (kcal/mol) and their mean
GMTKN55_AVG_ABS = 56.84
GMTKN55_MEAN_ABS = {
    'W411': 306.91, 'G21EA': 33.62, 'G21IP': 257.61, 'DIPCS10': 654.26,
    'PA26': 189.05, 'SIE4x4': 33.72, 'ALKBDE10': 100.69, 'YBDE18': 49.28,
    'AL2X6': 35.88, 'HEAVYSB11': 58.02, 'NBPRC': 27.71, 'ALK8': 62.60,
    'RC21': 35.70, 'G2RC': 51.26, 'BH76RC': 21.39, 'FH51': 31.01,
    'TAUT15': 3.05, 'DC13': 54.98, 'MB1643': 414.73, 'DARC': 32.47,
    'RSE43': 7.60, 'BSR36': 16.20, 'CDIE20': 4.06, 'ISO34': 14.57,
    'ISOL24': 21.92, 'C60ISO': 98.25, 'PArel': 4.63, 'BH76': 18.61,
    'BHPERI': 20.87, 'BHDIV10': 45.33, 'INV24': 31.85, 'BHROT27': 6.27,
    'PX13': 33.36, 'WCPT18': 34.99, 'RG18': 0.58, 'ADIM6': 3.36,
    'S22': 7.30, 'S66': 5.47, 'HEAVY28': 1.24, 'WATER27': 81.14,
    'CARBHB12': 6.04, 'PNICO23': 4.27, 'HAL59': 4.59, 'AHB21': 22.49,
    'CHB6': 26.79, 'IL16': 109.04, 'IDISP': 14.22, 'ICONF': 3.27,
    'ACONF': 1.83, 'AMINO20x4': 2.44, 'PCONF21': 1.62, 'MCONF': 4.97,
    'SCONF': 4.60, 'UPU23': 5.72, 'BUT14DIOL': 2.80,
}
# case insensitive lookup ('Amino20x4' in gmtkn55.py vs 'AMINO20x4')
_MEAN_ABS_UPPER = {k.upper(): v for k, v in GMTKN55_MEAN_ABS.items()}

# GMTKN55 subcategories (Goerigk et al. 2017), for reporting only
GMTKN55_CATEGORIES = {
    'basic & small': ['W411', 'G21EA', 'G21IP', 'DIPCS10', 'PA26', 'SIE4x4',
                      'ALKBDE10', 'YBDE18', 'AL2X6', 'HEAVYSB11', 'NBPRC',
                      'ALK8', 'RC21', 'G2RC', 'BH76RC', 'FH51', 'TAUT15',
                      'DC13'],
    'iso & large':   ['MB1643', 'DARC', 'RSE43', 'BSR36', 'CDIE20', 'ISO34',
                      'ISOL24', 'C60ISO', 'PArel'],
    'barriers':      ['BH76', 'BHPERI', 'BHDIV10', 'INV24', 'BHROT27', 'PX13',
                      'WCPT18'],
    'intermol. NCI': ['RG18', 'ADIM6', 'S22', 'S66', 'HEAVY28', 'WATER27',
                      'CARBHB12', 'PNICO23', 'HAL59', 'AHB21', 'CHB6', 'IL16'],
    'intramol. NCI': ['IDISP', 'ICONF', 'ACONF', 'AMINO20x4', 'PCONF21',
                      'MCONF', 'SCONF', 'UPU23', 'BUT14DIOL'],
}


# ----------------------------------------------------------------------
# GMTKN55 test sets
# ----------------------------------------------------------------------
def gmtkn55_setup():
    """Names, grid paths and objects of the 55 classes in gmtkn55.py."""
    import gmtkn55
    objs = {n: c() for n, c in inspect.getmembers(gmtkn55, inspect.isclass)
            if n != 'TestsetClass' and c.__module__ == gmtkn55.__name__}
    names = sorted(objs)
    paths = {n: f"{GMTKN55_ROOT}/{GMTKN55_DIRS.get(n, n)}" for n in names}
    return names, paths, objs


def reaction_list(names, objs):
    """(ts, key, expr, ref) of every reaction, read from the test set objects."""
    out = []
    for ts in names:
        o = objs[ts]
        for key, expr in o.testset_calculations.items():
            out.append((ts, key, expr, float(o.exp_values[key])))
    return out


def grid_exists(path, mol):
    """True if the molecule directory contains a *_grid.txt."""
    return len(glob.glob(os.path.join(path, mol, "*_grid.txt"))) > 0


def check_grids(reactions, paths, extract_mols):
    """Stops (or skips reactions) if grids are missing."""
    missing = sorted({(ts, m) for ts, _k, expr, _r in reactions
                      for m in extract_mols(expr)
                      if not grid_exists(paths[ts], m)})
    if not missing:
        return reactions

    # per set summary: missing / total molecules, and whether the set
    # directory exists at all (a missing directory means a wrong folder
    # name, i.e. an entry for GMTKN55_DIRS)
    n_mols = {}
    for ts, _k, expr, _r in reactions:
        n_mols.setdefault(ts, set()).update(extract_mols(expr))
    by_set = {}
    for ts, m in missing:
        by_set.setdefault(ts, []).append(m)
    lines = [f"{len(missing)} molecules without *_grid.txt:"]
    for ts in sorted(by_set):
        d = paths[ts]
        lines.append(f"    {ts:12s} {len(by_set[ts]):4d} of {len(n_mols[ts]):4d} "
                     f"missing, set dir {'exists' if os.path.isdir(d) else 'MISSING'}: {d}")
        # first missing molecule directories of this set
        for m in by_set[ts][:5]:
            lines.append(f"        {os.path.join(d, m)}")
        if len(by_set[ts]) > 5:
            lines.append(f"        ... {len(by_set[ts]) - 5} more")
    summary = "\n".join(lines)

    # full list, one molecule directory per line, for checking the jobs
    out = os.path.abspath('missing_grids.txt')
    with open(out, 'w') as f:
        for ts, m in missing:
            f.write(f"{ts} {os.path.join(paths[ts], m)}\n")

    # the summary goes into the error message itself (stderr), so it is
    # visible next to the traceback even if stdout goes to another file
    if not SKIP_MISSING:
        raise FileNotFoundError(
            f"{summary}\nfull list: {out}\n"
            f"fix GMTKN55_ROOT / GMTKN55_DIRS or set SKIP_MISSING = True")
    print(summary, file=sys.stderr, flush=True)
    print(f"[cache] full list: {out}", file=sys.stderr, flush=True)
    miss = set(missing)
    kept = [r for r in reactions
            if not any((r[0], m) in miss for m in extract_mols(r[2]))]
    print(f"[cache] skipped {len(reactions) - len(kept)} of "
          f"{len(reactions)} reactions")
    return kept


# ----------------------------------------------------------------------
# step 1: per-term energies (TensorFlow, once)
# ----------------------------------------------------------------------
def build_cache():
    import tensorflow as tf
    from model_creator import ModelCreator
    from dft import make_exc_density_calc
    from data_loading import make_feature_matrices, read_grid_points_for_molecule
    from auxiliary_functions import extract_mols

    names, paths, objs = gmtkn55_setup()
    reactions = check_grids(reaction_list(names, objs), paths, extract_mols)

    # frozen network; only used to produce LMF_x and LMF_MP2
    model = ModelCreator(
        num_inputs=NUM_INPUTS, input_squeeze=INPUT_SQUEEZE,
        number_of_layers=NUM_LAYERS, hidden_units=HIDDEN_UNITS,
        activation_function_hidden=ACTIVATION_HIDDEN,
        activation_function_output=ACTIVATION_OUTPUT,
        linear_scaling=LINEAR_SCALING, l2_ratio=0.0,
        x_model=X_MODEL, c_model=C_MODEL, nlx=NLX,
        scal_opp=SCAL_OPP, scal_ss=SCAL_SS, c_ss=C_SS, c_opp=C_OPP,
        corr_train=False, rs_model=RS_MODEL, qac=QAC_MODEL,
        restart=RESTART_FILE,
    ).create_model()

    # one exc evaluator per coefficient vector, all in float64:
    # index 0 = all coefficients zero (E0), 1..13 = unit vectors
    f64 = tf.float64
    vecs = [np.zeros(N_OPP + N_SS)] + list(np.eye(N_OPP + N_SS))
    calcs = [make_exc_density_calc(
        x_model=X_MODEL, c_model=C_MODEL, rs_model=RS_MODEL,
        scal_opp=tf.constant(v[:N_OPP], f64), scal_ss=tf.constant(v[N_OPP:], f64),
        c_ss=tf.constant([C_SS], f64), c_opp=tf.constant([C_OPP], f64),
        nlx=NLX, qac=QAC_MODEL) for v in vecs]
    # evaluator at the start values, only for the linearity check
    calc_start = make_exc_density_calc(
        x_model=X_MODEL, c_model=C_MODEL, rs_model=RS_MODEL,
        scal_opp=tf.constant(SCAL_OPP, f64), scal_ss=tf.constant(SCAL_SS, f64),
        c_ss=tf.constant([C_SS], f64), c_opp=tf.constant([C_OPP], f64),
        nlx=NLX, qac=QAC_MODEL)
    s_start = np.array(SCAL_OPP + SCAL_SS, dtype=np.float64)

    def integrate(calc, lmf, xf, w):
        # e_xc on ab and ba halves, averaged, integrated with weights;
        # column 0 = LMF_x, column 1 = LMF_MP2
        exc = calc(lmf[:, 0], lmf[:, 1], xf)[:, 0]
        exc_ab, exc_ba = tf.split(exc, 2, axis=0)
        return tf.reduce_sum(0.5 * (exc_ab + exc_ba) * w)

    # all 15 integrals (zero vector, 13 unit vectors, start values) in
    # ONE graph; reduce_retracing generalizes the grid size after the
    # first molecules, so the graph is not rebuilt for every molecule
    @tf.function(reduce_retracing=True)
    def all_integrals(lmf, xf, w):
        return tf.stack([integrate(c, lmf, xf, w) for c in calcs + [calc_start]])

    mol_index = {}            # (ts, mol) -> row
    E0, B = [], []            # E0 (n_mol,), B (n_mol, 13), Hartree
    max_lin_dev = 0.0         # linearity check in Hartree
    last_ts = None

    for ts, _key, expr, _ref in reactions:
        for mol in extract_mols(expr):
            k = (ts, mol)
            if k in mol_index:
                continue
            e1e, feat, w, *_ = read_grid_points_for_molecule(ts, mol, paths)
            xm_np, xf_np = make_feature_matrices(
                np.asarray(feat, dtype=np.float32).T, FEATURES)
            # network in float32 (as trained), DFT terms in float64
            _, lmf = model([tf.constant(xm_np, tf.float32),
                            tf.constant(xf_np, tf.float32)], training=False)
            lmf = tf.cast(lmf, f64)
            xf = tf.constant(xf_np, f64)
            wt = tf.constant(np.asarray(w, dtype=np.float64).ravel(), f64)

            ints = all_integrals(lmf, xf, wt).numpy()
            e0 = float(e1e) + ints[0]
            b = ints[1:1 + N_OPP + N_SS] - ints[0]

            # linearity check: direct evaluation at the start values
            e_direct = float(e1e) + ints[-1]
            max_lin_dev = max(max_lin_dev, abs(e_direct - (e0 + b @ s_start)))

            mol_index[k] = len(E0)
            E0.append(e0)
            B.append(b)
        if ts != last_ts:
            print(f"[cache] {ts}: {len(mol_index)} molecules done", flush=True)
            last_ts = ts

    print(f"[cache] max |E_direct - E_linear| at start values: "
          f"{max_lin_dev:.3e} Hartree ({max_lin_dev * KCAL:.3e} kcal/mol)")
    save_cache(reactions, mol_index, E0, B, extract_mols)


def save_cache(reactions, mol_index, E0, B, extract_mols):
    """Stoichiometry rows of all reactions, then write the cache file."""
    rxn_ts, rxn_ref, rows = [], [], []
    n_mol = len(E0)
    for ts, _key, expr, ref in reactions:
        mols = extract_mols(expr)
        # unit vector of each molecule in the molecule list
        sym = {}
        for m in mols:
            v = np.zeros(n_mol)
            v[mol_index[(ts, m)]] = 1.0
            sym[m] = v
        # "-1 * ['A'] +1 * ['B']" -> "-1 * V['A'] +1 * V['B']"
        e = expr
        for m in mols:
            e = e.replace(f"['{m}']", f"V['{m}']")
        rows.append(np.asarray(eval(e, {'V': sym}), dtype=np.float64))
        rxn_ts.append(ts)
        rxn_ref.append(ref)

    np.savez(CACHE_FILE, E0=np.array(E0), B=np.array(B),
             S=np.array(rows), ts=np.array(rxn_ts), ref=np.array(rxn_ref),
             c_ss=C_SS, c_opp=C_OPP)
    print(f"[cache] written {CACHE_FILE}: {n_mol} molecules, "
          f"{len(rows)} reactions")


# ----------------------------------------------------------------------
# step 2: exact WTMAD-2 fit by linear programming
# ----------------------------------------------------------------------
def wtmad2_weights(ts):
    """Per reaction WTMAD-2 weight 56.84 / (E_i * N_tot)."""
    n_tot = len(ts)
    return np.array([GMTKN55_AVG_ABS / (_MEAN_ABS_UPPER[str(t).upper()] * n_tot)
                     for t in ts])


def report(label, A, Bk, ref, ts, s):
    """WTMAD-2 of GMTKN55, total and per subcategory."""
    err = np.abs(A + Bk @ s - ref)
    parts = [f"WTMAD-2(GMTKN55) {np.sum(wtmad2_weights(ts) * err):7.3f}"]
    ts_up = np.char.upper(ts.astype(str))
    for cat, sets in GMTKN55_CATEGORIES.items():
        m = np.isin(ts_up, [x.upper() for x in sets])
        if m.any():
            parts.append(f"{cat} {np.sum(wtmad2_weights(ts[m]) * err[m]):6.3f}")
    print(f"[{label:9s}] " + "  ".join(parts))


def fit():
    from scipy.optimize import linprog
    from scipy import sparse

    d = np.load(CACHE_FILE)
    if not (np.isclose(d['c_ss'], C_SS) and np.isclose(d['c_opp'], C_OPP)):
        raise ValueError("cache was built with other c_ss / c_opp; delete it")
    ts, ref = d['ts'], d['ref']
    # reaction energies in kcal/mol: A (n_rxn,), Bk (n_rxn, 13)
    A = KCAL * d['S'] @ d['E0']
    Bk = KCAL * d['S'] @ d['B']
    wt = wtmad2_weights(ts)

    s0 = np.array(SCAL_OPP + SCAL_SS, dtype=np.float64)
    free = list(OPTIMIZE_OPP) + [N_OPP + i for i in OPTIMIZE_SS]
    fixed = [k for k in range(N_OPP + N_SS) if k not in free]

    # move the fixed coefficients into the constant part
    A_eff = A + Bk[:, fixed] @ s0[fixed]
    Bf = Bk[:, free]
    rhs = ref - A_eff
    n_f, n_r = len(free), len(ref)

    # variables [s_free, t]; minimize sum w_r t_r
    # subject to  Bf s - t <= rhs  and  -Bf s - t <= -rhs  (t >= |res|)
    c = np.concatenate([np.zeros(n_f), wt])
    I = sparse.identity(n_r, format='csr')
    A_ub = sparse.vstack([sparse.hstack([sparse.csr_matrix(Bf), -I]),
                          sparse.hstack([sparse.csr_matrix(-Bf), -I])],
                         format='csr')
    b_ub = np.concatenate([rhs, -rhs])
    bounds = (list(BOUNDS) if BOUNDS is not None else [(None, None)] * n_f) \
        + [(0.0, None)] * n_r
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")

    s_opt = s0.copy()
    s_opt[free] = res.x[:n_f]

    print(f"[fit] {n_r} reactions, {len(np.unique(ts))} sets")
    report("start", A, Bk, ref, ts, s0)
    report("optimized", A, Bk, ref, ts, s_opt)

    print("SCAL_OPP =", np.array2string(s_opt[:N_OPP], separator=', ',
                                        precision=10, max_line_width=200))
    print("SCAL_SS  =", np.array2string(s_opt[N_OPP:], separator=', ',
                                        precision=10, max_line_width=200))
    return s_opt


if __name__ == "__main__":
    if not os.path.isfile(CACHE_FILE):
        build_cache()
    fit()
