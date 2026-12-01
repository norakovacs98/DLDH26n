# diet.py
#
# 100 reaction diet subset of GMTKN55: 41 test set classes with the
# suffix _diet (e.g. ACONF_diet), each holding only the selected
# reactions of that GMTKN55 subset. Used in training with WTMAD-2
# weights (SCALE in calc.py).

from testsetclass import TestsetClass

# --- Begin ACONF.py ---


class ACONF_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['H_g+t+g-', 'P_GG', 'H_tgt', 'P_TT', 'H_ttt']
        self.exp_values = {'2': 0.961, '5': 0.604, '8': 1.302}
        self.testset_calculations = {'2': "-1 * ['P_TT'] +1 * ['P_GG']",
              '5': "-1 * ['H_ttt'] +1 * ['H_tgt']",
              '8': "-1 * ['H_ttt'] +1 * ['H_g+t+g-']"}
        self.charges = {'H_g+t+g-': 0.0, 'P_GG': 0.0, 'H_tgt': 0.0, 'P_TT': 0.0, 'H_ttt': 0.0}
    # --- End ACONF.py ---


# --- Begin ADIM6.py ---


class ADIM6_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['AM3', 'AD3']
        self.exp_values = {'1': 1.99}
        self.testset_calculations = {'1': "+2 * ['AM3'] -1 * ['AD3']"}
        self.charges = {'AM3': 0.0, 'AD3': 0.0}
    # --- End ADIM6.py ---


# --- Begin AHB21.py ---


class AHB21_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['1', '1A', '1B', '15', '15A', '15B']
        self.exp_values = {'0': -17.79, '14': -8.62}
        self.testset_calculations = {'0': "+1 * ['1'] -1 * ['1A'] -1 * ['1B']",
              '14': "+1 * ['15'] -1 * ['15A'] -1 * ['15B']"}
        self.charges = {'1': -1.0, '1A': -1.0, '1B': 0.0, '15': -1.0, '15A': -1.0, '15B': 0.0}
    # --- End AHB21.py ---


# --- Begin ALKBDE10.py ---


class ALKBDE10_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['be', 'bef', 'f']
        self.exp_values = {'0': 138.7}
        self.testset_calculations = {'0': "-1 * ['bef'] +1 * ['be'] +1 * ['f']"}
        self.charges = {'be': 0.0, 'bef': 0.0, 'f': -0.0}
    # --- End ALKBDE10.py ---


# --- Begin AMINO20x4.py ---


class AMINO20x4_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['GLN_xai', 'GLN_xap', 'LYS_xap', 'LYS_xat', 'PHE_xaw', 'PHE_xal']
        self.exp_values = {'22': 4.045, '47': 0.540, '55': 1.889}
        self.testset_calculations = {'22': "-1 * ['GLN_xai'] +1 * ['GLN_xap']",
              '47': "-1 * ['LYS_xap'] +1 * ['LYS_xat']",
              '55': "-1 * ['PHE_xaw'] +1 * ['PHE_xal']"}
        self.charges = {'GLN_xai': -0.0, 'GLN_xap': 0.0, 'LYS_xap': -0.0, 'LYS_xat': -0.0, 'PHE_xaw': 0.0, 'PHE_xal': 0.0}
    # --- End AMINO20x4.py ---


# --- Begin BH76.py ---


class BH76_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['hcl', 'h', 'hclhts', 'ch3cl', 'cl-', 'clch3clts', 'H2O', 'C2H5', 'RKT09', 'NH3', 'ch3', 'RKT21']
        self.exp_values = {'5': 17.8, '17': 2.5, '53': 20.4, '73': 16.9}
        self.testset_calculations = {'5': "-1 * ['hcl'] -1 * ['h'] +1 * ['hclhts']",
              '17': "-1 * ['ch3cl'] -1 * ['cl-'] +1 * ['clch3clts']",
              '53': "-1 * ['H2O'] -1 * ['C2H5'] +1 * ['RKT09']",
              '73': "-1 * ['NH3'] -1 * ['ch3'] +1 * ['RKT21']"}
        self.charges = {'hcl': 0.0, 'h': -0.0, 'hclhts': -0.0, 'ch3cl': -0.0, 'cl-': -1.0, 'clch3clts': -1.0, 'H2O': 0.0, 'C2H5': 0.0, 'RKT09': 0.0, 'NH3': -0.0, 'ch3': 0.0, 'RKT21': 0.0}
    # --- End BH76.py ---


# --- Begin BH76RC.py ---


class BH76RC_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['ch3', 'H2', 'CH4', 'h']
        self.exp_values = {'15': -3.11}
        self.testset_calculations = {'15': "-1 * ['ch3'] -1 * ['H2'] +1 * ['CH4'] +1 * ['h']"}
        self.charges = {'ch3': 0.0, 'H2': 0.0, 'CH4': -0.0, 'h': -0.0}
    # --- End BH76RC.py ---


# --- Begin BH76_full.py ---


# --- Begin BHPERI.py ---


class BHPERI_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['Cyclobutene', 'TS1', '13r_7', '13_c2h4', '13ts_7a', '05r', '00r', '06ts', '09r', '09ts']
        self.exp_values = {'0': 35.3, '16': 13.1, '22': 27.8, '25': 31.3}
        self.testset_calculations = {'0': "-1 * ['Cyclobutene'] +1 * ['TS1']",
              '16': "-1 * ['13r_7'] -1 * ['13_c2h4'] +1 * ['13ts_7a']",
              '22': "-1 * ['05r'] -1 * ['00r'] +1 * ['06ts']",
              '25': "-1 * ['09r'] -1 * ['00r'] +1 * ['09ts']"}
        self.charges = {'Cyclobutene': 0.0, 'TS1': 0.0, '13r_7': 0.0, '13_c2h4': 0.0, '13ts_7a': -0.0, '05r': 0.0, '00r': 0.0, '06ts': -0.0, '09r': 0.0, '09ts': 0.0}
    # --- End BHPERI.py ---


# --- Begin BHROT27.py ---


class BHROT27_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['ethane_st', 'ethane_ecl', 'h2s2', 'h2s2_cis', 'bithiophene_anti', 'bithiophene_TS']
        self.exp_values = {'0': 2.73, '9': 8.03, '19': 1.78}
        self.testset_calculations = {'0': "-1 * ['ethane_st'] +1 * ['ethane_ecl']",
              '9': "-1 * ['h2s2'] +1 * ['h2s2_cis']",
              '19': "-1 * ['bithiophene_anti'] +1 * ['bithiophene_TS']"}
        self.charges = {'ethane_st': 0.0, 'ethane_ecl': 0.0, 'h2s2': 0.0, 'h2s2_cis': -0.0, 'bithiophene_anti': 0.0, 'bithiophene_TS': 0.0}
    # --- End BHROT27.py ---


# --- Begin BSR36.py ---


class BSR36_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['c2h6', 'h4', 'ch4', 'r6']
        self.exp_values = {'3': 8.85, '20': 9.78}
        self.testset_calculations = {'3': "+5 * ['c2h6'] -1 * ['h4'] -4 * ['ch4']",
              '20': "+7 * ['c2h6'] -1 * ['r6'] -7 * ['ch4']"}
        self.charges = {'c2h6': 0.0, 'h4': 0.0, 'ch4': 0.0, 'r6': 0.0}
    # --- End BSR36.py ---


# --- Begin BUT14DIOL.py ---


class BUT14DIOL_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['B1', 'B29', 'B40', 'B64']
        self.exp_values = {'27': 2.83,'38': 3.10,'62': 4.31}
        self.testset_calculations = {'27': "-1 * ['B1'] +1 * ['B29']",
              '38': "-1 * ['B1'] +1 * ['B40']",
              '62': "-1 * ['B1'] +1 * ['B64']"}
        self.charges = {'B1': -0.0, 'B29': 0.0, 'B40': 0.0, 'B64': 0.0}
    # --- End BUT14DIOL.py ---


# --- Begin CARBHB12.py ---


class CARBHB12_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['3O', '3O_A', '3O_B', '4O', '4O_A', '4O_B', '2N', '2N_A', '2N_B', '3CL', '3CL_A', '3CL_B']
        self.exp_values = {'2': 2.421, '3': 9.967, '5': 3.021, '10': 3.241}
        self.testset_calculations = {'2': "-1 * ['3O'] +1 * ['3O_A'] +1 * ['3O_B']",
              '3': "-1 * ['4O'] +1 * ['4O_A'] +1 * ['4O_B']",
              '5': "-1 * ['2N'] +1 * ['2N_A'] +1 * ['2N_B']",
              '10': "-1 * ['3CL'] +1 * ['3CL_A'] +1 * ['3CL_B']"}
        self.charges = {'3O': -0.0, '3O_A': 0.0, '3O_B': -0.0, '4O': 0.0, '4O_A': 0.0, '4O_B': 0.0, '2N': 0.0, '2N_A': 0.0, '2N_B': 0.0, '3CL': -0.0, '3CL_A': 0.0, '3CL_B': -0.0}
    # --- End CARBHB12.py ---


# --- Begin CDIE20.py ---


class CDIE20_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['R21', 'P20', 'R48', 'P48']
        self.exp_values = {'1': 4.4, '13': 4.4}
        self.testset_calculations = {'1': "-1 * ['R21'] +1 * ['P20']",
              '13': "-1 * ['R48'] +1 * ['P48']"}
        self.charges = {'R21': 0.0, 'P20': 0.0, 'R48': 0.0, 'P48': -0.0}
    # --- End CDIE20.py ---


# --- Begin CHB6.py ---


class CHB6_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['22', '22A', '22B']
        self.exp_values = {'0': -34.43}
        self.testset_calculations = {'0': "+1 * ['22'] -1 * ['22A'] -1 * ['22B']"}
        self.charges = {'22': 1.0, '22A': 1.0, '22B': 0.0}
    # --- End CHB6.py ---


# --- Begin DC13.py ---


class DC13_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['carbooxo2', 'carbooxo1', 'o3', 'c2h4', 'o3_c2h4_add']
        self.exp_values = {'5': -25.7, '11': -58.7}
        self.testset_calculations = {'5': "-1 * ['carbooxo2'] +1 * ['carbooxo1']",
              '11': "-1 * ['o3'] -1 * ['c2h4'] +1 * ['o3_c2h4_add']"}
        self.charges = {'carbooxo2': 0.0, 'carbooxo1': 0.0, 'o3': 0.0, 'c2h4': 0.0, 'o3_c2h4_add': -0.0}
    # --- End DC13.py ---


# --- Begin FH51.py ---


class FH51_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['methylpyridine', 'H2', 'dimethylpyrrole']
        self.exp_values = {'24': -20.27}
        self.testset_calculations = {'24': "-1 * ['methylpyridine'] -1 * ['H2'] +1 * ['dimethylpyrrole']"}
        self.charges = {'methylpyridine': 0.0, 'H2': 0.0, 'dimethylpyrrole': -0.0}
    # --- End FH51.py ---


# --- Begin G21EA.py ---


class G21EA_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['EA_p', 'EA_p-', 'EA_21n', 'EA_21', 'EA_25n', 'EA_25']
        self.exp_values = {'4': 17.3,'20': -0.2,'24': 54.7}
        self.testset_calculations = {'4': "+1 * ['EA_p'] -1 * ['EA_p-']",
              '20': "+1 * ['EA_21n'] -1 * ['EA_21']",
              '24': "+1 * ['EA_25n'] -1 * ['EA_25']"}
        self.charges = {'EA_p': -0.0, 'EA_p-': -1.0, 'EA_21n': 0.0, 'EA_21': -1.0, 'EA_25n': -0.0, 'EA_25': -1.0}
    # --- End G21EA.py ---


# --- Begin G21IP.py ---


class G21IP_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['IP_72', '26']
        self.exp_values = {'27': 243.709}
        self.testset_calculations = {'27': "+1 * ['IP_72'] -1 * ['26']"}
        self.charges = {'IP_72': 1.0, '26': -0.0}
    # --- End G21IP.py ---


# --- Begin G2RC.py ---


class G2RC_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['34', '1', '11']
        self.exp_values = {'14': -39.43}
        self.testset_calculations = {'14': "-1 * ['34'] -3 * ['1'] +2 * ['11']"}
        self.charges = {'34': 0.0, '1': 0.0, '11': 0.0}
    # --- End G2RC.py ---


# --- Begin HAL59.py ---


class HAL59_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['PCH_PhBr', 'PCH', 'PhBr', 'NCH_PhI', 'NCH', 'PhI', 'NH3_FCl', 'NH3', 'FCl', 'BrBr_OCH2', 'BrBr', 'OCH2', 'MeI_pyr', 'MeI', 'pyr', '27_CH3Br-benA', '27_CH3Br-benB', '27_CH3Br-benAB']
        self.exp_values = {'0': 0.85, '7': 1.87, '20': 10.54, '37': 4.41, '42': 3.61, '55': 1.81}
        self.testset_calculations = {'0': "-1 * ['PCH_PhBr'] +1 * ['PCH'] +1 * ['PhBr']",
              '7': "-1 * ['NCH_PhI'] +1 * ['NCH'] +1 * ['PhI']",
              '20': "-1 * ['NH3_FCl'] +1 * ['NH3'] +1 * ['FCl']",
              '37': "-1 * ['BrBr_OCH2'] +1 * ['BrBr'] +1 * ['OCH2']",
              '42': "-1 * ['MeI_pyr'] +1 * ['MeI'] +1 * ['pyr']",
              '55': "+1 * ['27_CH3Br-benA'] +1 * ['27_CH3Br-benB'] -1 * ['27_CH3Br-benAB']"}
        self.charges = {'PCH_PhBr': -0.0, 'PCH': -0.0, 'PhBr': -0.0, 'NCH_PhI': -0.0, 'NCH': -0.0, 'PhI': 0.0, 'NH3_FCl': -0.0, 'NH3': -0.0, 'FCl': -0.0, 'BrBr_OCH2': 0.0, 'BrBr': 0.0, 'OCH2': 0.0, 'MeI_pyr': 0.0, 'MeI': 0.0, 'pyr': 0.0, '27_CH3Br-benA': 0.0, '27_CH3Br-benB': 0.0, '27_CH3Br-benAB': 0.0}
    # --- End HAL59.py ---


# --- Begin HEAVY28.py ---


class HEAVY28_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['bih3_hbr', 'bih3', 'hbr', 'teh2_h2s', 'teh2', 'h2s']
        self.exp_values = {'4': 0.98, '23': 0.48}
        self.testset_calculations = {'4': "-1 * ['bih3_hbr'] +1 * ['bih3'] +1 * ['hbr']",
              '23': "-1 * ['teh2_h2s'] +1 * ['teh2'] +1 * ['h2s']"}
        self.charges = {'bih3_hbr': 0.0, 'bih3': 0.0, 'hbr': -0.0, 'teh2_h2s': 0.0, 'teh2': 0.0, 'h2s': -0.0}
    # --- End HEAVY28.py ---


# --- Begin ICONF.py ---


class ICONF_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['H4P2O7_1', 'H4P2O7_3']
        self.exp_values = {'15': 3.66}
        self.testset_calculations = {'15': "-1 * ['H4P2O7_1'] +1 * ['H4P2O7_3']"}
        self.charges = {'H4P2O7_1': -0.0, 'H4P2O7_3': -0.0}
    # --- End ICONF.py ---


# --- Begin IL16.py ---


class IL16_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['147', '147A', '147B']
        self.exp_values = {'2': -116.91}
        self.testset_calculations = {'2': "+1 * ['147'] -1 * ['147A'] -1 * ['147B']"}
        self.charges = {'147': 0.0, '147A': 1.0, '147B': -1.0}
    # --- End IL16.py ---


# --- Begin INV24.py ---


class INV24_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['Dibenzocycloheptene', 'Dibenzocycloheptene_TS', 'BN_Corannulene', 'BN_Corannulene_TS', 'BN_Sumanene', 'BN_Sumanene_TS']
        self.exp_values = {'11': 10.3, '18': 6.2, '21': 27.2}
        self.testset_calculations = {'11': "-1 * ['Dibenzocycloheptene'] +1 * ['Dibenzocycloheptene_TS']",
            '18': "-1 * ['BN_Corannulene'] +1 * ['BN_Corannulene_TS']",
            '21': "-1 * ['BN_Sumanene'] +1 * ['BN_Sumanene_TS']"}
        self.charges = {'Dibenzocycloheptene': 0.0, 'Dibenzocycloheptene_TS': 0.0, 'BN_Corannulene': 0.0, 'BN_Corannulene_TS': -0.0, 'BN_Sumanene': -0.0, 'BN_Sumanene_TS': 0.0}
    # --- End INV24.py ---


# --- Begin ISO34.py ---


class ISO34_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['E7', 'P7', 'E12', 'P12']
        self.exp_values = {'6': 11.15, '11': 45.65}
        self.testset_calculations = {'6': "-1 * ['E7'] +1 * ['P7']",
              '11': "-1 * ['E12'] +1 * ['P12']"}
        self.charges = {'E7': 0.0, 'P7': 0.0, 'E12': 0.0, 'P12': 0.0}
    # --- End ISO34.py ---


# --- Begin ISOL24.py ---


class ISOL24_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['i13e', 'i13p']
        self.exp_values = {'12': 33.02}
        self.testset_calculations = {'12': "-1 * ['i13e'] +1 * ['i13p']"}
        self.charges = {'i13e': 0.0, 'i13p': 0.0}
    # --- End ISOL24.py ---


# --- Begin MB1643.py ---


class MB1643_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['04', 'H2', 'BH3', 'CH4', 'O2', 'F2', 'AlH3', 'SiH4', '31', 'P2', 'Cl2']
        self.exp_values = {'3': 356.8481,  '30': 534.9003}
        self.testset_calculations = {'3': "-2 * ['04'] -17 * ['H2'] +6 * ['BH3'] +2 * ['CH4'] +1 * ['O2'] +1 * ['F2'] +2 * ['AlH3'] +4 * ['SiH4']",
            '30': "-2 * ['31'] -8 * ['H2'] +4 * ['BH3'] +2 * ['CH4'] +1 * ['O2'] +1 * ['F2'] +2 * ['AlH3'] +4 * ['P2'] +1 * ['Cl2']"}
        self.charges = {'04': -0.0, 'H2': -0.0, 'BH3': -0.0, 'CH4': -0.0, 'O2': -0.0, 'F2': -0.0, 'AlH3': -0.0, 'SiH4': -0.0, '31': 0.0, 'P2': -0.0, 'Cl2': -0.0}
    # --- End MB1643.py ---


# --- Begin MCONF.py ---


class MCONF_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['1', '8', '23', '31', '43']
        self.exp_values = {'6': 2.92,'21': 5.31, '29': 4.86, '41': 7.32}
        self.testset_calculations = {'6': "-1 * ['1'] +1 * ['8']",
              '21': "-1 * ['1'] +1 * ['23']",
              '29': "-1 * ['1'] +1 * ['31']",
              '41': "-1 * ['1'] +1 * ['43']"}
        self.charges = {'1': 0.0, '8': 0.0, '23': 0.0, '31': 0.0, '43': 0.0}
    # --- End MCONF.py ---


# --- Begin PArel.py ---


class PArel_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['T1', 'T0', 'T3', 'sugar0', 'sugar2', 'c2cl43', 'c2cl41']
        self.exp_values = {'2': 2.94, '4': 7.19, '9': 2.98, '19': 2.15}
        self.testset_calculations = {'2': "-1 * ['T1'] +1 * ['T0']",
              '4': "-1 * ['T1'] +1 * ['T3']",
              '9': "-1 * ['sugar0'] +1 * ['sugar2']",
              '19': "-1 * ['c2cl43'] +1 * ['c2cl41']"}
        self.charges = {'T1': 1.0, 'T0': 1.0, 'T3': 1.0, 'sugar0': 1.0, 'sugar2': 1.0, 'c2cl43': 1.0, 'c2cl41': 1.0}
    # --- End PArel.py ---


# --- Begin PCONF21.py ---


class PCONF21_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['99', '412', '691', 'SER_ab', 'SER_b']
        self.exp_values = {'6': 2.18, '7': 1.61, '17': 2.74}
        self.testset_calculations = {'6': "-1 * ['99'] +1 * ['412']",
              '7': "-1 * ['99'] +1 * ['691']",
              '17': "-1 * ['SER_ab'] +1 * ['SER_b']"}
        self.charges = {'99': -0.0, '412': -0.0, '691': -0.0, 'SER_ab': 0.0, 'SER_b': 0.0}
    # --- End PCONF21.py ---


# --- Begin PNICO23.py ---


class PNICO23_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['13', '13a', '13b', '17', '17a', '17b']
        self.exp_values = {'12': 3.98,'16': 7.10}
        self.testset_calculations = {'12': "-1 * ['13'] +1 * ['13a'] +1 * ['13b']",
              '16': "-1 * ['17'] +1 * ['17a'] +1 * ['17b']"}
        self.charges = {'13': -0.0, '13a': -0.0, '13b': -0.0, '17': 0.0, '17a': 0.0, '17b': 0.0}
    # --- End PNICO23.py ---


# --- Begin RC21.py ---


class RC21_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['2e', '2p2', '2p3']
        self.exp_values = {'3': 59.44}
        self.testset_calculations = {'3': "-1 * ['2e'] +1 * ['2p2'] +1 * ['2p3']"}
        self.charges = {'2e': 1.0, '2p2': 0.0, '2p3': 1.0}
    # --- End RC21.py ---


# --- Begin RG18.py ---


class RG18_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['ne2', 'ne', 'c2h6Ne', 'ne', 'c2h6']
        self.exp_values = {'0': 0.08, '14': 0.24}
        self.testset_calculations = {'0': "-1 * ['ne2'] +2 * ['ne']",
              '14': "-1 * ['c2h6Ne'] +1 * ['ne'] +1 * ['c2h6']"}
        self.charges = {'ne2': -0.0, 'ne': 0.0, 'c2h6Ne': -0.0, 'c2h6': 0.0}
    # --- End RG18.py ---


# --- Begin RSE43.py ---


class RSE43_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['E30', 'E32', 'E45', 'P1', 'E1', 'P30', 'P32', 'P45']
        self.exp_values = {'27': -6.0,'29': -4.3,'42': -2.3}
        self.testset_calculations = {'27': "-1 * ['E30'] -1 * ['P1'] +1 * ['E1']+1 * ['P30']",
            '29': "-1 * ['E32'] -1 * ['P1'] +1 * ['E1']+1 * ['P32']",
            '42': "-1 * ['E45'] -1 * ['P1'] +1 * ['E1']+1 * ['P45']"}
        self.charges = {'E30': 0.0, 'E32': 0.0, 'E45': 0.0, 'P1': 0.0, 'E1': 0.0, 'P30': -0.0, 'P32': 0.0, 'P45': 0.0}
    # --- End RSE43.py ---


# --- Begin S66.py ---


class S66_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['11A', '11B', '11', '17A', '17B', '17', '24A', '24B', '24', '31A', '31B', '31', '45A', '45B', '45']
        self.exp_values = {'10': 5.42, '16': 17.18, '23': 2.82, '30': 3.38, '44': 1.75}
        self.testset_calculations = {'10': "+1 * ['11A'] +1 * ['11B'] -1 * ['11']",
              '16': "+1 * ['17A'] +1 * ['17B'] -1 * ['17']",
              '23': "+1 * ['24A'] +1 * ['24B'] -1 * ['24']",
              '30': "+1 * ['31A'] +1 * ['31B'] -1 * ['31']",
              '44': "+1 * ['45A'] +1 * ['45B'] -1 * ['45']"}
        self.charges = {'11A': 0.0, '11B': -0.0, '11': -0.0, '17A': 0.0, '17B': 0.0, '17': -0.0, '24A': 0.0, '24B': 0.0, '24': 0.0, '31A': -0.0, '31B': 0.0, '31': -0.0, '45A': -0.0, '45B': 0.0, '45': 0.0}
    # --- End S66.py ---


# --- Begin SCONF.py ---


class SCONF_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['C1', 'C11']
        self.exp_values = {'9': 5.65}
        self.testset_calculations = {'9': "-1 * ['C1'] +1 * ['C11']"}
        self.charges = {'C1': -0.0, 'C11': -0.0}
    # --- End SCONF.py ---


# --- Begin SIE4x4.py ---


class SIE4x4_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['he2+_1.5', 'he', 'he+', 'nh3', 'nh3+', 'nh32+_1.25']
        self.exp_values = {'6': 31.3,  '9': 25.9}
        self.testset_calculations = {'6': "+1 * ['he'] +1 * ['he+'] -1 * ['he2+_1.5']",
            '9': "+1 * ['nh3'] +1 * ['nh3+'] -1 * ['nh32+_1.25']"}
        self.charges = {'he2+_1.5': 1.0, 'he': 0.0, 'he+': 1.0, 'nh3': 0.0, 'nh3+': 1.0, 'nh32+_1.25': 1.0}
    # --- End SIE4x4.py ---


# --- Begin UPU23.py ---


class UPU23_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['2p', '1p']
        self.exp_values = {'4': 2.02}
        self.testset_calculations = {'4': "-1 * ['2p'] +1 * ['1p']"}
        self.charges = {'2p': -1.0, '1p': -1.0}
    # --- End UPU23.py ---


# --- Begin W411.py ---


class W411_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['b2h6', 'b', 'h', 'ch2ch', 'c', 'propyne', 'becl2', 'be', 'cl', 'co2', 'o', 'n2', 'n', 'cs2', 's', 'cloo', 'o3']
        self.exp_values = {'11': 607.023, '36': 446.081, '38': 705.605,'57': 225.274, '84': 390.141, '91': 228.485, '103': 280.778, '135': 126.385, '137': 147.428}
        self.testset_calculations = {'11': "-1 * ['b2h6'] +2 * ['b'] +6 * ['h']",
              '36': "-1 * ['ch2ch'] +2 * ['c'] +3 * ['h']",
              '38': "-1 * ['propyne'] +3 * ['c'] +4 * ['h']",
              '57': "-1 * ['becl2'] +1 * ['be'] +2 * ['cl']",
              '84': "-1 * ['co2'] +1 * ['c'] +2 * ['o']",
              '91': "-1 * ['n2'] +2 * ['n']",
              '103': "-1 * ['cs2'] +1 * ['c'] +2 * ['s']",
              '135': "-1 * ['cloo'] +1 * ['cl'] +2 * ['o']",
              '137': "-1 * ['o3'] +3 * ['o']"}
        self.charges = {'b2h6': 0.0, 'b': -0.0, 'h': 0.0, 'ch2ch': 0.0, 'c': -0.0, 'propyne': -0.0, 'becl2': -0.0, 'be': 0.0, 'cl': -0.0, 'co2': -0.0, 'o': -0.0, 'n2': 0.0, 'n': -0.0, 'cs2': 0.0, 's': -0.0, 'cloo': -0.0, 'o3': -0.0}
    # --- End W411.py ---


# --- Begin WATER27.py ---


class WATER27_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['H2O', 'H3Op', 'H3OpH2O3', 'OHmH2O', 'OHm']
        self.exp_values = {'16': 76.755,'19': 26.687}
        self.testset_calculations = {'16': "-1 * ['H3OpH2O3'] +1 * ['H3Op'] +3 * ['H2O']",
            '19': "-1 * ['OHmH2O'] +1 * ['OHm'] +1 * ['H2O']"}
        self.charges = {'H2O': 0.0, 'H3Op': 1.0, 'H3OpH2O3': 1.0, 'OHmH2O': -1.0, 'OHm': -1.0}
    # --- End WATER27.py ---


# --- Begin YBDE18.py ---


class YBDE18_diet(TestsetClass):
    def __init__(self):
        super().__init__()
        self.weak = 1.0
        self.molecules = ['f2s-cbh22', 'f2s', 'cbh22']
        self.exp_values = {'0': 57.17}
        self.testset_calculations = {'0': "-1 * ['f2s-cbh22'] +1 * ['f2s'] +1 * ['cbh22']"}
        self.charges = {'f2s-cbh22': -0.0, 'f2s': -0.0, 'cbh22': -0.0}
    # --- End YBDE18.py ---
