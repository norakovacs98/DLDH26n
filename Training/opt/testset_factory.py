"""
Creates one instance of every test set class and returns them as a
dictionary {name: object}.
diet run: W417 and BH76_full (MAD in the loss), the 41 diet sets
(100 reactions) of diet.py (WTMAD-2 in the loss), and debugtest for
the --debug run.

Additionally the slim20 and slim16 subsets, organised in the same way
as the diet sets: slim20.py and slim16.py contain the classes with
the suffix _slim20 / _slim16 (e.g. BH76_slim20, BH76_slim16), and the
dictionary key is the class name. Which sets are actually trained on
is decided in calc.py.

To add a test set: define its class (see testsetclass.py), import it
here, add it to the dictionary in instantiate(), and add its name, grid
path and scale in calc.py.
"""
from debugtest import debugtest
from BH76_full import BH76_full
from W417 import W417

# all 41 diet sets; diet.py contains the classes with _diet suffix
from diet import (
    ACONF_diet, ADIM6_diet, AHB21_diet, ALKBDE10_diet, AMINO20x4_diet,
    BH76_diet, BH76RC_diet, BHPERI_diet, BHROT27_diet, BSR36_diet,
    BUT14DIOL_diet, CARBHB12_diet, CDIE20_diet, CHB6_diet, DC13_diet,
    FH51_diet, G21EA_diet, G21IP_diet, G2RC_diet, HAL59_diet,
    HEAVY28_diet, ICONF_diet, IL16_diet, INV24_diet, ISO34_diet,
    ISOL24_diet, MB1643_diet, MCONF_diet, PArel_diet, PCONF21_diet,
    PNICO23_diet, RC21_diet, RG18_diet, RSE43_diet, S66_diet,
    SCONF_diet, SIE4x4_diet, UPU23_diet, W411_diet, WATER27_diet,
    YBDE18_diet,
)

# 33 slim20 sets (same selection as the old slim20 testset_factory.py;
# BHDIV10 and DIPCS10 are defined in slim20.py but were not used there)
from slim20 import (
    ACONF_slim20, AHB21_slim20, ALKBDE10_slim20, AMINO20x4_slim20,
    BH76_slim20, BHPERI_slim20, BSR36_slim20, BUT14DIOL_slim20,
    CDIE20_slim20, FH51_slim20, G21EA_slim20, G21IP_slim20, G2RC_slim20,
    HAL59_slim20, HEAVY28_slim20, ICONF_slim20, IL16_slim20,
    INV24_slim20, ISO34_slim20, MB1643_slim20, PA26_slim20,
    PArel_slim20, PNICO23_slim20, PX13_slim20, RSE43_slim20,
    S22_slim20, S66_slim20, SIE4x4_slim20, TAUT15_slim20, W411_slim20,
    WATER27_slim20, WCPT18_slim20, YBDE18_slim20,
)

# 36 slim16 sets (same selection as ../opt_lmf2_slim16/testset_factory.py)
from slim16 import (
    ADIM6_slim16, AHB21_slim16, AL2X6_slim16, ALK8_slim16,
    ALKBDE10_slim16, BH76_slim16, BHDIV10_slim16, BHPERI_slim16,
    BHROT27_slim16, BUT14DIOL_slim16, CARBHB12_slim16, DC13_slim16,
    DIPCS10_slim16, FH51_slim16, G21EA_slim16, G21IP_slim16,
    G2RC_slim16, HAL59_slim16, HEAVY28_slim16, ICONF_slim16,
    IL16_slim16, ISO34_slim16, MB1643_slim16, PA26_slim16,
    PNICO23_slim16, PX13_slim16, RC21_slim16, RG18_slim16,
    RSE43_slim16, S66_slim16, SIE4x4_slim16, TAUT15_slim16,
    W411_slim16, WATER27_slim16, WCPT18_slim16, YBDE18_slim16,
)

# list of the diet classes; the dictionary key is the class name
_DIET_CLASSES = [
    ACONF_diet, ADIM6_diet, AHB21_diet, ALKBDE10_diet, AMINO20x4_diet,
    BH76_diet, BH76RC_diet, BHPERI_diet, BHROT27_diet, BSR36_diet,
    BUT14DIOL_diet, CARBHB12_diet, CDIE20_diet, CHB6_diet, DC13_diet,
    FH51_diet, G21EA_diet, G21IP_diet, G2RC_diet, HAL59_diet,
    HEAVY28_diet, ICONF_diet, IL16_diet, INV24_diet, ISO34_diet,
    ISOL24_diet, MB1643_diet, MCONF_diet, PArel_diet, PCONF21_diet,
    PNICO23_diet, RC21_diet, RG18_diet, RSE43_diet, S66_diet,
    SCONF_diet, SIE4x4_diet, UPU23_diet, W411_diet, WATER27_diet,
    YBDE18_diet,
]

# list of the slim20 classes; the dictionary key is the class name
_SLIM20_CLASSES = [
    ACONF_slim20, AHB21_slim20, ALKBDE10_slim20, AMINO20x4_slim20,
    BH76_slim20, BHPERI_slim20, BSR36_slim20, BUT14DIOL_slim20,
    CDIE20_slim20, FH51_slim20, G21EA_slim20, G21IP_slim20, G2RC_slim20,
    HAL59_slim20, HEAVY28_slim20, ICONF_slim20, IL16_slim20,
    INV24_slim20, ISO34_slim20, MB1643_slim20, PA26_slim20,
    PArel_slim20, PNICO23_slim20, PX13_slim20, RSE43_slim20,
    S22_slim20, S66_slim20, SIE4x4_slim20, TAUT15_slim20, W411_slim20,
    WATER27_slim20, WCPT18_slim20, YBDE18_slim20,
]

# list of the slim16 classes; the dictionary key is the class name
_SLIM16_CLASSES = [
    ADIM6_slim16, AHB21_slim16, AL2X6_slim16, ALK8_slim16,
    ALKBDE10_slim16, BH76_slim16, BHDIV10_slim16, BHPERI_slim16,
    BHROT27_slim16, BUT14DIOL_slim16, CARBHB12_slim16, DC13_slim16,
    DIPCS10_slim16, FH51_slim16, G21EA_slim16, G21IP_slim16,
    G2RC_slim16, HAL59_slim16, HEAVY28_slim16, ICONF_slim16,
    IL16_slim16, ISO34_slim16, MB1643_slim16, PA26_slim16,
    PNICO23_slim16, PX13_slim16, RC21_slim16, RG18_slim16,
    RSE43_slim16, S66_slim16, SIE4x4_slim16, TAUT15_slim16,
    W411_slim16, WATER27_slim16, WCPT18_slim16, YBDE18_slim16,
]


def instantiate() -> dict:
    """Returns the dictionary {test set name: class instance}."""
    sets = {
        'debugtest': debugtest(),
        'W417': W417(),
        'BH76_full': BH76_full(),
    }
    # diet, slim20 and slim16 sets, key = class name
    # (e.g. 'BH76_diet', 'BH76_slim20', 'BH76_slim16')
    for cls in _DIET_CLASSES + _SLIM20_CLASSES + _SLIM16_CLASSES:
        sets[cls.__name__] = cls()
    return sets
