"""Turbomole-style TBM_G1..TBM_G7 grids from the supplied SNLinK source.

Single-file CPU PySCF adapter. Requires numpy and pyscf; no compiled extension,
SNLinK library, Psi4 installation, or external data files are needed.

Role in this project: coulomb_densities.py calls use_tbm_grid() so that the
PBE60 SCF and all output energy densities (EXX, MP2, rho, gradients, tau)
are evaluated on the same Turbomole-style grid. The grid level is taken from
the gridsize entry of the Turbomole control file of each molecule.

How the molecular grid is built:
  1. Radial grid per atom (_atomic_grid_cached): Chebyshev second-kind nodes
     mapped to r with the Treutler/Ahlrichs M4 transformation
     r = alpha (1+x)^0.6 ln(2/(1-x)), alpha element-specific (_RADIAL_ALPHA).
     The number of radial shells depends on the row of the element and on
     the level.
  2. Angular grid per radial shell (_angular_grid): Lebedev-type rules,
     expanded from octahedral orbit records (_ORBITS). Inner shells get
     smaller rules than outer shells (pruning by thirds, see _ORDINARY and
     _HYDROGEN_HELIUM).
  3. Atomic partition (partition_weights): Becke fuzzy cells with atomic
     size adjustment from _PARTITION_RADII and three iterations of the
     Becke smoothing polynomial.
  4. Final weight of a point of atom A = radial weight * angular weight *
     partition fraction of atom A at that point (TurbomoleGrids.get_partition).

Example (place this file beside your calculation script)::

    from pyscf import gto, dft
    from turbomole_grid import use_tbm_grid
    mol = gto.M(atom="O 0 0 0; H 0 0 0.96; H 0.92 0 -0.24", basis="def2-svp")
    mf = use_tbm_grid(dft.RKS(mol), level=4)  # TBM_G4
    mf.xc = "pbe"
    mf.kernel()

For an existing calculation, call use_tbm_grid(mf, level=4) BEFORE kernel().
For direct access to coordinates (bohr) and weights (bohr**3)::

    from turbomole_grid import TurbomoleGrids
    grid = TurbomoleGrids(mol, level=4).build()
    coords, weights = grid.coords, grid.weights

level is the SNLinK TBM level 1..7, NOT PySCF's ordinary grid level.
Fixed grids only: GM staging, angular rotations, source screening, analytic
nuclear grid response, periodic cells, ghost centres and GPU4PySCF are not
implemented. Use for molecular RKS/UKS energies and density integration.
Finite-difference energies can be used for geometry derivatives. PySCF's
standard analytic grid-response implementation does not describe this grid.
Do not use this adapter for analytic gradients/Hessians without implementing
and validating its grid derivatives. SCF scanners rebuild after geometry reset.

Reproduces the supplied grid_provider.cpp TBM rules, its analytic partition
fallback, the coefficient-alpha convention, and the supplied spherequad
angular coefficients, with usual floating-point rounding differences.
The absent partition_plan.hpp fast path and any downstream molecular point
filtering have not been compared. Exact Turbomole-version identity has not
been established. Nothing is fitted or substituted from PySCF radius tables.

Provenance and rights:
New adapter code: MIT. Source recipes are the supplied project-authored MIT
SNLinK grid_provider.cpp and spherequad 0.3.0, including independent angular
moment-equation tables in derived_rules.inc and additional_rules.inc.
The supplied tables label published-rule identity as unverified; this module
preserves their actual coefficients rather than replacing them with another
angular library. Scientific context: Treutler/Ahlrichs radial transformation,
Becke partitioning, and Lebedev/Laikov angular quadratures.
Atomic numerical values below come from atomic_facts.json datasets
snlink-partition-compat and snlink-tbm-radial-compat, Z=1..103, in bohr.
They are numerical facts from the pinned Psi4 BSRadius/TreutlerEta tables
(upstream LGPL-3.0; Copyright 2007-2026 The Psi4 Developers), not copied Psi4
implementation bodies. Their separate provenance is retained; no blanket
MIT relicensing of upstream material is asserted. Source NOTICE.md identifies
Psi4 cubature.cc SHA256 b6a929fd41f595cabbc28e93e10ef1af972f416c6439fa387e2ffe3a2d04869f.
Source-file SHA256 values are recorded in SOURCE_SHA256 below.

MIT permission for new adapter code: permission is hereby granted, free of
charge, to any person obtaining a copy of this software to use, copy, modify,
merge, publish, distribute, sublicense, and/or sell copies, provided this
notice is included. THE SOFTWARE IS PROVIDED AS IS, WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING MERCHANTABILITY, FITNESS FOR A PARTICULAR
PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS BE LIABLE FOR ANY
CLAIM, DAMAGES OR OTHER LIABILITY ARISING FROM USE OF THIS SOFTWARE.
"""
from functools import lru_cache
from itertools import permutations, product
import operator
import numpy as np
from pyscf import gto
from pyscf.dft import gen_grid
from pyscf.lib import logger

__all__ = ["TurbomoleGrids", "use_tbm_grid", "atomic_grid", "partition_weights"]

# Checksums of the C++/JSON source files the tables below were taken from
SOURCE_SHA256 = {'grid_provider.cpp': '0841a7a8a24c983b5f133a65fdb5ce9323582f7543839c0a1469aab3ec09370a', 'spherequad.cpp': '88481daee7a0f5e7086897881c3edced5b72ae446a047bbc1d2f7711ae93246b', 'atomic_facts.json': 'c3916197e1688e4757f315bd16316a3bc6d2dd314449858a3b8f80e2aef6b77d', 'derived_rules.inc': 'f1711cc01400e8045b38f6e0cdf2325c812033425d2e3c4491559cb2dee88ef8', 'additional_rules.inc': '54fe4181e90d6c84a029f548d7d06d54c5e65cbe54bc3e39e0d76b6464a08996'}

# Atomic radii (bohr) for the Becke size adjustment of the partition,
# indexed by atomic number Z (entry 0 is a dummy)
_PARTITION_RADII = np.array([0.0,
    0.661, 0.661, 2.74, 1.984, 1.606, 1.323, 1.228, 1.134, 0.945, 0.9,
    3.402, 2.835, 2.362, 2.079, 1.89, 1.89, 1.89, 1.89, 4.157, 3.402,
    3.024, 2.656, 2.551, 2.656, 2.656, 2.656, 2.551, 2.551, 2.551, 2.551,
    2.457, 2.362, 2.173, 2.173, 2.173, 2.173, 4.441, 3.78, 3.402, 2.929,
    2.74, 2.74, 2.551, 2.457, 2.551, 2.646, 3.024, 2.929, 2.929, 2.74,
    2.74, 2.646, 2.646, 2.646, 4.913, 4.063, 3.685, 3.496, 3.496, 3.496,
    3.496, 3.496, 3.496, 3.402, 3.307, 3.307, 3.307, 3.307, 3.307, 3.307,
    3.307, 2.929, 2.74, 2.551, 2.551, 2.457, 2.551, 2.551, 2.551, 2.835,
    3.591, 3.024, 3.024, 3.591, 3.591, 3.591, 4.063, 4.063, 3.685, 3.401,
    3.401, 3.307, 3.307, 3.307, 3.307, 3.307, 3.307, 3.307, 3.307, 3.307,
    3.307, 3.307, 3.307,
])
_PARTITION_RADII.setflags(write=False)

# Scaling parameter alpha (bohr) of the Treutler/Ahlrichs radial mapping,
# indexed by atomic number Z (entry 0 is a dummy)
_RADIAL_ALPHA = np.array([0.0,
    0.8, 0.9, 1.8, 1.4, 1.3, 1.1, 0.9, 0.9, 0.9, 0.9,
    1.4, 1.3, 1.3, 1.2, 1.1, 1.0, 1.0, 1.0, 1.5, 1.4,
    1.3, 1.2, 1.2, 1.2, 1.2, 1.2, 1.2, 1.1, 1.1, 1.1,
    1.1, 1.0, 0.9, 0.9, 0.9, 0.9, 2.0, 1.7, 1.5, 1.5,
    1.35, 1.35, 1.25, 1.2, 1.25, 1.3, 1.5, 1.5, 1.3, 1.2,
    1.2, 1.15, 1.15, 1.15, 2.5, 2.2, 2.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 2.5, 2.1, 3.685, 1.5,
    1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5,
    1.5, 1.5, 1.5,
])
_RADIAL_ALPHA.setflags(write=False)

# Angular quadratures on the unit sphere, keyed by the number of points.
# Each rule is a list of octahedral orbits (kind, parameters, weight):
#   axis6    (±1, 0, 0) and permutations                     6 points
#   edge12   (±a, ±a, 0), a = 1/sqrt(2), and permutations    12 points
#   corner8  (±a, ±a, ±a), a = 1/sqrt(3)                      8 points
#   aab24    (±a, ±a, ±b), b^2 = 1 - 2a^2, and permutations   24 points
#   ab024    (±a, ±b, 0),  b^2 = 1 - a^2,  and permutations   24 points
#   abc48    (±a, ±b, ±c), c^2 = 1 - a^2 - b^2, permutations  48 points
# Orbit parameters are SQUARED direction components; weights sum to 1.
# (_angular_grid multiplies them by 4 pi.)
_ORBITS = {
    14: (
        ('axis6', (), 0.06666666666666667),
        ('corner8', (), 0.075),
    ),
    26: (
        ('axis6', (), 0.047619047619047616),
        ('edge12', (), 0.0380952380952381),
        ('corner8', (), 0.03214285714285714),
    ),
    38: (
        ('axis6', (), 0.009523809523809525),
        ('corner8', (), 0.03214285714285714),
        ('ab024', (0.2113248654051871,), 0.02857142857142857),
    ),
    50: (
        ('axis6', (), 0.012698412698412698),
        ('edge12', (), 0.022574955908289243),
        ('corner8', (), 0.02109375),
        ('aab24', (0.09090909090909091,), 0.02017333553791887),
    ),
    74: (
        ('axis6', (), 0.0005130671797338464),
        ('edge12', (), 0.01660406956574204),
        ('corner8', (), -0.029586038961038962),
        ('aab24', (0.23076923076923078,), 0.026576207082159464),
        ('ab024', (0.10289509233414441,), 0.01652217099371571),
    ),
    86: (
        ('axis6', (), 0.011544011544011544),
        ('corner8', (), 0.011943909085856283),
        ('aab24', (0.13660626410701016,), 0.011110555710603402),
        ('aab24', (0.4821274864851756,), 0.011876501294537142),
        ('ab024', (0.14005785230757462,), 0.011812303746904475),
    ),
    110: (
        ('axis6', (), 0.0038282704949371615),
        ('corner8', (), 0.009793737512487513),
        ('aab24', (0.034267798449085334,), 0.008211737283191111),
        ('aab24', (0.15657015908728897,), 0.009595471336070962),
        ('aab24', (0.4766812240493034,), 0.009942814891178103),
        ('ab024', (0.2288369277266798,), 0.009694996361663029),
    ),
    194: (
        ('axis6', (), 0.0017823404472446112),
        ('edge12', (), 0.005716905949977102),
        ('corner8', (), 0.005573383178848738),
        ('aab24', (0.016882726055199998,), 0.004106777028169394),
        ('aab24', (0.08366357406705376,), 0.005158237711805383),
        ('aab24', (0.19775214695977972,), 0.0055187714672736135),
        ('aab24', (0.45064012442331397,), 0.005608704082587997),
        ('ab024', (0.11955704487365894,), 0.005051846064614809),
        ('abc48', (0.02529426569096525, 0.27574951512524853), 0.0055302489162330935),
    ),
    302: (
        ('axis6', (), 0.0008545911725128148),
        ('corner8', (), 0.0035991192850255713),
        ('aab24', (0.009251185883620418,), 0.002352101413689164),
        ('aab24', (0.04926824975003439,), 0.0031089531224136754),
        ('aab24', (0.12359727039400288,), 0.0034497884243058835),
        ('aab24', (0.22363952988881478,), 0.003576729661743367),
        ('aab24', (0.4916486827380122,), 0.0036500458076772556),
        ('aab24', (0.4311668192351503,), 0.003604822601419882),
        ('ab024', (0.06991544490151237,), 0.0029823449631718037),
        ('ab024', (0.3270645649325708,), 0.00360082093221646),
        ('abc48', (0.0630027445509542, 0.2968808511047372), 0.003571540554273387),
        ('abc48', (0.015216419822384804, 0.1703810610676949), 0.0033923122050061702),
    ),
    434: (
        ('axis6', (), 0.0005265897968224436),
        ('edge12', (), 0.0025482199720026073),
        ('corner8', (), 0.0025123174189273074),
        ('aab24', (0.0057275900988724305,), 0.0014624956215946137),
        ('aab24', (0.03150043020740601,), 0.002014279020918528),
        ('aab24', (0.08186974800507266,), 0.0023026947822274157),
        ('aab24', (0.15423369248969296,), 0.00244537343731298),
        ('aab24', (0.2415076356154914,), 0.0025017251684029363),
        ('aab24', (0.4168851914409796,), 0.0025132671745975643),
        ('aab24', (0.4773906639708978,), 0.002530403801186355),
        ('ab024', (0.044214533868776676,), 0.0019109512821795323),
        ('ab024', (0.22240532549563427,), 0.002417442375638981),
        ('abc48', (0.09636579370989866, 0.30804191231166456), 0.002496644054553086),
        ('abc48', (0.009844151271836916, 0.11184764847931566), 0.002236607760437849),
        ('abc48', (0.011406630053126464, 0.3487087977247182), 0.002512236854563495),
        ('abc48', (0.04222300423299468, 0.2027097887392661), 0.0024169300443247755),
    ),
    590: (
        ('axis6', (), 0.0003095121295306187),
        ('corner8', (), 0.001852379698597489),
        ('aab24', (0.0037149440869196585,), 0.000976433116505105),
        ('aab24', (0.02128787359970894,), 0.001384737234851692),
        ('aab24', (0.17772647419527327,), 0.0018184717781627687),
        ('aab24', (0.056869691351085445,), 0.001617210647254411),
        ('aab24', (0.11008598013511715,), 0.001749564657281154),
        ('aab24', (0.2544617018844465,), 0.0018467159561512418),
        ('aab24', (0.40609354493056093,), 0.001852028828296213),
        ('aab24', (0.4634537927435657,), 0.001858812585438317),
        ('aab24', (0.49575046442149784,), 0.0018717906392777437),
        ('ab024', (0.029748729817013264,), 0.0013003216858860477),
        ('ab024', (0.15719284971079375,), 0.001705153996395864),
        ('ab024', (0.37415773694059223,), 0.001857161196774078),
        ('abc48', (0.006745372350528921, 0.07721024700082739), 0.0015552136033968086),
        ('abc48', (0.029611362086435063, 0.14371949462401465), 0.0017139045071067087),
        ('abc48', (0.06941731857076852, 0.2249028987308825), 0.0018026589343774512),
        ('abc48', (0.1237830068645343, 0.31475060002334504), 0.0018428664729052855),
        ('abc48', (0.03300183942864648, 0.35809769942693936), 0.0018498305604436602),
        ('abc48', (0.008098570578803456, 0.25336769271043974), 0.0018022391280085254),
    ),
    974: (
        ('axis6', (), 0.0001438294190527431),
        ('corner8', (), 0.0011257722882870042),
        ('aab24', (0.030625870372992046,), 0.0008889132771304385),
        ('aab24', (0.001842953600162975,), 0.0004948029341949241),
        ('aab24', (0.011054984294940326,), 0.000735799010912547),
        ('aab24', (0.0613876626969234,), 0.0009888347838921435),
        ('aab24', (0.15339134784005476,), 0.0010927788070145784),
        ('aab24', (0.21075682207110558,), 0.001114389394063227),
        ('aab24', (0.1028207272043518,), 0.0010532996817094707),
        ('aab24', (0.2719167654637074,), 0.0011237247880515552),
        ('aab24', (0.44062071465655966,), 0.001126153271815905),
        ('aab24', (0.39102138108628653,), 0.0011252393252438135),
        ('aab24', (0.47753771875673445,), 0.0011302869311238409),
        ('aab24', (0.4974349725584678,), 0.001134986534363955),
        ('ab024', (0.015293941489334996,), 0.0006823367927109931),
        ('ab024', (0.08648170036981012,), 0.0009454158160447096),
        ('ab024', (0.22068891227745283,), 0.0010744299753856791),
        ('ab024', (0.40126691455996616,), 0.0011293000865691316),
        ('abc48', (0.01892716701523547, 0.21184128745435685), 0.0010752557204488846),
        ('abc48', (0.03918732775405367, 0.128852736014261), 0.0010324018471174598),
        ('abc48', (0.004981166826339214, 0.3044286607543794), 0.0011089602677131075),
        ('abc48', (0.016171577925235017, 0.07938905951787163), 0.0009566475323783358),
        ('abc48', (0.07252899322445426, 0.18762423223928398), 0.0010806632507173908),
        ('abc48', (0.020157935709919392, 0.3913963001857204), 0.0011267971311962946),
        ('abc48', (0.04356850767331587, 0.28608232666436845), 0.001107249382283854),
        ('abc48', (0.0775003505728502, 0.3635630716832182), 0.0011227906534357658),
        ('abc48', (0.1644401555306636, 0.3220559714795016), 0.001121780048519972),
        ('abc48', (0.003568925684460201, 0.04117363495348465), 0.0008436884500901955),
        ('abc48', (0.004501449985370349, 0.1442780622345852), 0.0010225687153580612),
        ('abc48', (0.1149899308188581, 0.2530768089087562), 0.001108577236864462),
    ),
    1202: (
        ('axis6', (), 0.00011051892332675715),
        ('edge12', (), 0.0009205232738090742),
        ('corner8', (), 0.0009133159786443561),
        ('aab24', (0.008354070433980308,), 0.000560399092868066),
        ('aab24', (0.0013783669407322395,), 0.0003690421898017899),
        ('aab24', (0.0234419939032386,), 0.0006865297629282609),
        ('aab24', (0.04756450830479984,), 0.000772033855114563),
        ('aab24', (0.0806488735863916,), 0.0008301545958894795),
        ('aab24', (0.12188321041471106,), 0.0008686692550179629),
        ('aab24', (0.16986197291382973,), 0.000892707628584689),
        ('aab24', (0.2226890085307407,), 0.0009060820238568219),
        ('aab24', (0.2780606296683181,), 0.0009119777254940867),
        ('aab24', (0.38557583904230763,), 0.0009128720138604181),
        ('aab24', (0.43161256510693513,), 0.0009130714935691735),
        ('aab24', (0.4681006726612889,), 0.0009152873784554116),
        ('aab24', (0.49176619490868695,), 0.0009187436274321654),
        ('ab024', (0.011500036160738598,), 0.0005176977312965694),
        ('ab024', (0.06667080111597755,), 0.0007331143682101417),
        ('ab024', (0.17411867226020938,), 0.0008463232836379928),
        ('ab024', (0.324941829290588,), 0.0009031122694253992),
        ('abc48', (0.0148166116961665, 0.16730295805611323), 0.000848338957459433),
        ('abc48', (0.03050442762452713, 0.10071833733527998), 0.0008101731497468017),
        ('abc48', (0.003926589688471252, 0.2432680581629581), 0.000880320867973826),
        ('abc48', (0.012446547452850417, 0.06129172007279965), 0.0007435030910982369),
        ('abc48', (0.057134312089954065, 0.1485556027412709), 0.0008556299257311813),
        ('abc48', (0.016072529452500726, 0.317208097209984), 0.0009021342299040654),
        ('abc48', (0.03450325547770333, 0.22899293971410753), 0.000881104818242572),
        ('abc48', (0.06220595478443231, 0.2953165528758787), 0.0009010091677105086),
        ('abc48', (0.1332127553049938, 0.26250441680686165), 0.0009022692938426915),
        ('abc48', (0.002715076375938843, 0.031391831872144914), 0.0006485778453163256),
        ('abc48', (0.0034879523146771427, 0.11253450446870218), 0.0007998527891839054),
        ('abc48', (0.0917767014370285, 0.20316858433302756), 0.0008850282341265445),
        ('abc48', (0.004127483273443337, 0.4088681204736711), 0.0009158016174693465),
        ('abc48', (0.03632905465566521, 0.3931046112099261), 0.0009131578003189435),
        ('abc48', (0.09686261571205991, 0.3637491136827235), 0.0009107813579482705),
        ('abc48', (0.17966109583926568, 0.3241824814106577), 0.0009105760258970126),
    ),
    1454: (
        ('axis6', (), 7.777160743261247e-05),
        ('corner8', (), 0.0007557646413004701),
        ('aab24', (0.0010428318188811887,), 0.00028416338060906167),
        ('aab24', (0.006458908167662787,), 0.00043744191270535547),
        ('aab24', (0.01834101297196827,), 0.0005417174740872171),
        ('aab24', (0.037595808547077614,), 0.0006148000891358593),
        ('aab24', (0.06438113128107219,), 0.0006664394485800706),
        ('aab24', (0.09829801559118048,), 0.0007025039356923221),
        ('aab24', (0.13849996473374127,), 0.0007268511789249627),
        ('aab24', (0.18376736333989507,), 0.0007422637534208629),
        ('aab24', (0.23256603937392062,), 0.0007509545035841214),
        ('aab24', (0.2830962857063913,), 0.0007548535057718401),
        ('aab24', (0.3810590672034096,), 0.0007554088969774001),
        ('aab24', (0.4238895209783464,), 0.0007553147174442808),
        ('aab24', (0.45932002020754104,), 0.0007564767653292296),
        ('aab24', (0.48484892664665064,), 0.000758799180851873),
        ('aab24', (0.4982856347302835,), 0.0007608261832033026),
        ('ab024', (0.008870999773031315,), 0.00040216804478749164),
        ('ab024', (0.052469876104371135,), 0.0005804871793945964),
        ('ab024', (0.13961505782926364,), 0.0006792151955945159),
        ('ab024', (0.2658899176248034,), 0.0007336741211286294),
        ('ab024', (0.41882315542420967,), 0.0007581866300989608),
        ('abc48', (0.002114751661990613, 0.0244827388113164), 0.0005095708849247346),
        ('abc48', (0.0033612044375123194, 0.3384002597856252), 0.0007489908329079235),
        ('abc48', (0.050563474121532156, 0.2422320722793608), 0.0007343017132279698),
        ('abc48', (0.07965384682892315, 0.3020637126528861), 0.0007472505965575118),
        ('abc48', (0.02776304829057621, 0.1857112658084954), 0.0007130871582177445),
        ('abc48', (0.11401597337251212, 0.36329028472252634), 0.0007536906428909755),
        ('abc48', (0.0742793365533715, 0.16515297007412286), 0.0007183448895756935),
        ('abc48', (0.045775040563469815, 0.11946213381985284), 0.0006895815529822191),
        ('abc48', (0.009786905450671504, 0.048298062738891694), 0.0005897558896594636),
        ('abc48', (0.0031489180232577942, 0.19702323465271296), 0.0007110120527658118),
        ('abc48', (0.0296900677854274, 0.32573548894212084), 0.0007478646640144802),
        ('abc48', (0.0027583396692501734, 0.08941230601138286), 0.0006380941145604121),
        ('abc48', (0.14891174153525732, 0.27003231747013656), 0.0007483517247053123),
        ('abc48', (0.05278614957002037, 0.3929690075298073), 0.0007550381377920309),
        ('abc48', (0.013553020874953841, 0.4121612356916137), 0.0007571363978689501),
        ('abc48', (0.10902790410881036, 0.21588452453980367), 0.0007371763661112059),
        ('abc48', (0.01300143757956112, 0.25972894443030264), 0.0007335918720601219),
        ('abc48', (0.024208942340918155, 0.08016798331507624), 0.0006480105801792886),
        ('abc48', (0.19246015022776713, 0.32575817755529546), 0.0007538257859800744),
        ('abc48', (0.011814926977932773, 0.13425688771698005), 0.0006817022032112775),
    ),
}

# Angular rule sizes (inner third, middle sixth, outer half of the radial
# shells) for the levels 1..7; row index = level - 1.
# _ORDINARY for Z > 2, _HYDROGEN_HELIUM for H and He.
_ORDINARY = ((26, 50, 110), (26, 110, 194), (26, 110, 302),
             (26, 110, 434), (26, 110, 590), (26, 110, 974),
             (26, 110, 1202))
_HYDROGEN_HELIUM = ((26, 50, 50), (26, 50, 110), (26, 110, 194),
                   (26, 110, 302), (26, 110, 434), (26, 110, 590),
                   (26, 110, 974))


def _level(value):
    """Validate a grid level: integer 1..7 or a string 'TBM_G1'..'TBM_G7'."""
    if isinstance(value, str):
        value = value.upper().strip()
        if value.startswith('TBM_G') and value[5:] in tuple('1234567'):
            return int(value[5:])
        raise ValueError('Use level 1..7 or TBM_G1..TBM_G7; GM staging is unsupported.')
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError('TBM grid level must be an integer from 1 to 7.') from exc
    if isinstance(value, (bool, np.bool_)) or not 1 <= result <= 7:
        raise ValueError('TBM grid level must be an integer from 1 to 7.')
    return result


def _atomic_number(value):
    """Validate an atomic number (1..103); ghost atoms (Z = 0) are rejected."""
    try:
        z = operator.index(value)
    except TypeError as exc:
        raise ValueError('Atomic number must be an integer from 1 to 103.') from exc
    if isinstance(value, (bool, np.bool_)) or not 1 <= z <= 103:
        raise ValueError('TBM grids require real elements H..Lr (Z=1..103).')
    return z


@lru_cache(maxsize=None)
def _angular_grid(n):
    """Expand the exact supplied spherequad orbit records, sorted by xyz.

    Returns a read-only (n, 4) array: x, y, z on the unit sphere and the
    weight (weights sum to 4 pi). Intermediate square roots are taken in
    long double precision. Cached, so every rule is built only once.
    """
    rows = []
    ld = np.longdouble
    for kind, params, weight in _ORBITS[n]:
        if kind == 'axis6':
            v = (1., 0., 0.)
        elif kind == 'edge12':
            a = float(np.sqrt(ld(0.5)))
            v = (a, a, 0.)
        elif kind == 'corner8':
            a = float(np.sqrt(ld(1) / ld(3)))
            v = (a, a, a)
        elif kind == 'aab24':
            a2 = ld(params[0])
            v = (float(np.sqrt(a2)), float(np.sqrt(a2)),
                 float(np.sqrt(ld(1) - 2*a2)))
        elif kind == 'ab024':
            a2 = ld(params[0])
            v = (float(np.sqrt(a2)), float(np.sqrt(ld(1) - a2)), 0.)
        elif kind == 'abc48':
            a2, b2 = map(ld, params)
            v = (float(np.sqrt(a2)), float(np.sqrt(b2)),
                 float(np.sqrt(ld(1) - a2 - b2)))
        else:
            raise RuntimeError('Unknown embedded angular orbit: ' + kind)
        # all distinct permutations and sign changes of the generator v;
        # the set removes duplicates (e.g. sign changes of zero entries)
        points = {tuple(0. if x == 0 else x*s for x, s in zip(p, signs))
                  for p in set(permutations(v))
                  for signs in product((-1, 1), repeat=3)}
        scale = ld(4) * np.arccos(ld(-1))
        rows.extend((*p, float(scale*ld(weight))) for p in sorted(points))
    rows.sort(key=lambda r: r[:3])
    result = np.array(rows, dtype=float)
    if len(result) != n or not np.isclose(result[:, 3].sum(), 4*np.pi,
                                         atol=1e-12, rtol=0):
        raise RuntimeError('Embedded angular table failed normalization/count checks.')
    result.setflags(write=False)
    return result


@lru_cache(maxsize=128)
def _atomic_grid_cached(z, level):
    """Origin-centred atomic grid of element z: coordinates (bohr) and
    radial * angular weights (bohr^3), without the atomic partition."""
    # number of radial shells: row-dependent offset (H/He 20, Li-Ne 25,
    # Na-Ar 30, K-Kr 40, Rb-Xe 45, heavier 50) plus 5 per level step
    offset = (20 if z <= 2 else 25 if z <= 10 else 30 if z <= 18
              else 40 if z <= 36 else 45 if z <= 54 else 50)
    nr = offset + 5*((1, 2, 3, 6, 8, 10, 14)[level-1] - 1)
    sizes = (_HYDROGEN_HELIUM if z <= 2 else _ORDINARY)[level-1]
    coords, weights = [], []
    for i in range(nr):
        # Follow grid_provider.cpp ordering and double-precision Chebyshev x.
        # Chebyshev second-kind node x in (-1, 1)
        theta = (nr-i)*np.pi/(nr+1.)
        x = np.cos(theta)
        t = np.longdouble(x)
        alpha = np.longdouble(_RADIAL_ALPHA[z])
        # ln(2/(1-x)), written in two numerically stable forms
        logarithm = (-np.log1p(-(1+t)/2) if t <= 0
                     else np.log(np.longdouble(2)) - np.log1p(-t))
        # M4 mapping r(x) = alpha (1+x)^0.6 ln(2/(1-x)) and dr/dx
        r = float(alpha*(1+t)**np.longdouble('0.6')*logarithm)
        dr = float(alpha*(np.longdouble('0.6')*(1+t)**np.longdouble('-0.4')
                          * logarithm + (1+t)**np.longdouble('0.6')/(1-t)))
        # radial weight: Chebyshev weight * Jacobian dr/dx * r^2
        w = np.pi/(nr+1.)*np.sin(theta)*dr*r*r
        # angular rule by shell position (shells ordered from the nucleus
        # outwards): inner third, up to one half, outer half
        shell = i+1
        na = sizes[0] if shell <= nr//3 else sizes[1] if shell <= nr//2 else sizes[2]
        angular = _angular_grid(na)
        coords.append(r*angular[:, :3])
        weights.append(w*angular[:, 3])
    xyz, vol = np.vstack(coords), np.concatenate(weights)
    xyz.setflags(write=False)
    vol.setflags(write=False)
    return xyz, vol


def atomic_grid(z, level=4):
    """Return writable copies of an origin-centred atomic grid (bohr, bohr**3)."""
    xyz, vol = _atomic_grid_cached(_atomic_number(z), _level(level))
    return xyz.copy(), vol.copy()


def partition_weights(points, charges, centres, chunk_size=4096):
    """Return TBM Becke fractions, shape (npoint,natom), including size correction.

    All coordinates are in bohr. Uses the supplied analytic fallback formula:
    sqrt(partition-radius ratio), clamped size correction, three Becke cubic
    iterations, and normalized log-domain products. No source fast-path cutoff
    or point deletion is applied. Chunking limits temporary memory; the returned
    array itself still contains npoint*natom elements.
    """
    points = np.asarray(points, dtype=float)
    centres = np.asarray(centres, dtype=float)
    charges = np.asarray([_atomic_number(z) for z in charges], dtype=int)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError('points must have shape (npoint,3).')
    if len(charges) == 0 or centres.shape != (len(charges), 3):
        raise ValueError('centres must have shape (natom,3), with at least one atom.')
    if not np.isfinite(points).all() or not np.isfinite(centres).all():
        raise ValueError('Coordinates must be finite.')
    chunk_size = operator.index(chunk_size)
    if chunk_size < 1:
        raise ValueError('chunk_size must be positive.')
    # per atom pair: distance R_ij and Becke size-adjustment parameter a_ij
    pairs = []
    for i in range(len(charges)):
        for j in range(i):
            rij = np.linalg.norm(centres[i]-centres[j])
            if rij < 1e-12:
                raise ValueError('Coincident atom centres are unsupported.')
            chi = np.sqrt(_PARTITION_RADII[charges[i]]/_PARTITION_RADII[charges[j]])
            u = (chi-1)/(chi+1)
            a = np.clip(u/(u*u-1), -0.5, 0.5)
            pairs.append((i, j, rij, a))
    result = np.empty((len(points), len(charges)))
    for start in range(0, len(points), chunk_size):
        block = points[start:start+chunk_size]
        distance = np.linalg.norm(block[:, None, :]-centres[None, :, :], axis=2)
        # log of the unnormalized Becke cell function P_i = prod_j s(mu_ij),
        # accumulated in the log domain to avoid underflow
        logs = np.zeros_like(distance)
        for i, j, rij, a in pairs:
            # confocal elliptical coordinate mu_ij = (r_i - r_j) / R_ij
            mu = np.clip((distance[:, i]-distance[:, j])/rij, -1., 1.)
            mu += a*(1-mu*mu)
            for _ in range(3):
                mu = mu*(3-mu*mu)/2
            si = np.clip((1-mu)/2, 0., 1.)
            with np.errstate(divide='ignore'):
                logs[:, i] += np.log(si)
                logs[:, j] += np.log1p(-si)
        # normalize: w_i = P_i / sum_k P_k (shifted by the largest log)
        largest = np.max(logs, axis=1, keepdims=True)
        if not np.isfinite(largest).all():
            raise FloatingPointError('All partition products vanished at a grid point.')
        p = np.exp(logs-largest)
        p /= p.sum(axis=1, keepdims=True)
        result[start:start+len(block)] = p
    return result


def _molecule_data(mol):
    """Return (true atomic numbers, atom coordinates in bohr) of mol."""
    if getattr(mol, 'dimension', 0) != 0:
        raise ValueError('Only isolated molecular PySCF Mole objects are supported.')
    # Element symbols retain true Z with ECPs; effective ECP charges must not
    # select the atomic radii. PySCF charge() identifies ghost symbols as Z=0.
    charges = np.array([_atomic_number(gto.charge(mol.atom_symbol(i)))
                        for i in range(mol.natm)], dtype=int)
    if len(charges) == 0:
        raise ValueError('The molecule has no atoms.')
    return charges, np.asarray(mol.atom_coords(unit='Bohr'), dtype=float)


class TurbomoleGrids(gen_grid.Grids):
    """Fixed TBM grid, using PySCF's build/sort/mask/reset infrastructure.

    Set .level to 1..7 and call .build() to rebuild. Standard PySCF radi_method,
    atom_grid, prune, radii_adjust, atomic_radii and becke_scheme do not control
    this recipe. Unsupported non-default atom_grid/symmetry are rejected.
    Direct calls to gen_atomic_grids()/get_partition() use the same TBM recipe.
    """

    def __init__(self, mol, level=4):
        super().__init__(mol)
        self.level = _level(level)

    def dump_flags(self, verbose=None):
        logger.info(self, 'SNLinK-style fixed TBM_G%d grid (embedded spherequad)',
                    _level(self.level))
        logger.info(self, 'TBM coefficient-alpha radial scale; TBM partition radii')
        return self

    def gen_atomic_grids(self, mol=None, atom_grid=None, radi_method=None,
                         level=None, prune=None, **kwargs):
        """Atomic grids keyed by atom symbol, as PySCF expects.
        radi_method and prune are accepted for interface compatibility
        but ignored."""
        mol = self.mol if mol is None else mol
        if atom_grid or self.atom_grid or kwargs:
            raise ValueError('TBM grids do not accept atom_grid or custom recipe keywords.')
        if self.symmetry:
            raise ValueError('Additional PySCF grid symmetrization is unsupported.')
        charges, _ = _molecule_data(mol)
        level = _level(self.level if level is None else level)
        tab = {}
        for ia, z in enumerate(charges):
            tab[mol.atom_symbol(ia)] = atomic_grid(int(z), level)
        return tab

    def get_partition(self, mol, atom_grids_tab=None, radii_adjust=None,
                      atomic_radii=None, becke_scheme=None, concat=True):
        """Molecular coordinates and weights: every atomic grid shifted to
        its atom and multiplied by that atom's Becke fraction. The PySCF
        keywords radii_adjust, atomic_radii and becke_scheme are ignored."""
        charges, centres = _molecule_data(mol)
        if atom_grids_tab is None:
            atom_grids_tab = self.gen_atomic_grids(mol)
        coords, weights = [], []
        for ia in range(mol.natm):
            relative, vol = atom_grids_tab[mol.atom_symbol(ia)]
            xyz = np.asarray(relative) + centres[ia]
            w = np.empty(len(vol))
            # Retain only the owner fraction; no whole-molecule Ngrid*Natom
            # array is retained while constructing a molecular grid.
            for start in range(0, len(vol), 4096):
                stop = min(start+4096, len(vol))
                p = partition_weights(xyz[start:stop], charges, centres)
                w[start:stop] = vol[start:stop]*p[:, ia]
            coords.append(xyz)
            weights.append(w)
        if concat:
            return np.vstack(coords), np.concatenate(weights)
        return coords, weights

    gen_partition = get_partition


def use_tbm_grid(mf, level=4):
    """Install a fixed TBM grid on a molecular RKS/UKS object; return mf.

    Disables PySCF's additional density-based point deletion, preserving the
    specified quadrature. Call before kernel(); this does not run SCF.
    """
    mf.grids = TurbomoleGrids(mf.mol, level=level)
    mf.small_rho_cutoff = 0.0
    return mf


# Self test: water, PBE, TBM_G4 (run  python turbomole_grid.py)
if __name__ == '__main__':
    from pyscf import dft
    mol = gto.M(atom='O 0 0 0; H 0 0 0.96; H 0.92 0 -0.24',
                basis='def2-svp', verbose=4)
    mf = use_tbm_grid(dft.RKS(mol), level=4)
    mf.xc = 'pbe'
    mf.conv_tol = 1e-9
    mf.kernel()
    print('TBM_G4 grid points (including zero-weight padding):', mf.grids.size)
