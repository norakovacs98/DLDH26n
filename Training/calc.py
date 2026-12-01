# calc.py
#
# =====================================================================
#  Training driver of the NN-LMF doubly local double hybrid (DLDH)
# =====================================================================
#
# Trains the two local mixing functions of the DLDH,
#     f_x(r)   : local exact exchange admixture   (exx head)
#     f_MP2(r) : local MP2 correlation admixture  (mp2 head)
# with a shared neural network on top of PBE exchange and B97
# correlation, against reaction energies of
#     W417        (W4-17 atomization energies, MAD in the loss)
#     BH76_full   (barrier heights, MAD in the loss)
#     41 diet sets (100 reaction subset of GMTKN55, WTMAD-2 weights)
# using the precomputed grid data of the orbital generation stage
# (*_grid.txt, *_weights.txt, *_energies.txt per molecule).
#
# All settings are hardcoded below and edited by hand for each run:
# training sets and their paths, loss weights (SCALE), network
# architecture, B97 coefficients, restart weights and which parts are
# trained (TRAIN_EXX, TRAIN_MP2, CORR_TRAIN, TRAIN_C).
#
# Protocol used for the published functional:
#   1. n-LMF training from scratch on grid 1 (800 epochs)
#   2. B97 correlation coefficients fitted on the full GMTKN55 with the
#      network frozen (fit.py)
#   3. restart from the step 1 weights with the fitted coefficients,
#      100 further epochs
#   4. fine tuning of these weights on the TBM_G4 grid data, B97
#      coefficients kept
#
# Usage:
#   python calc.py            # full training
#   python calc.py --debug    # minimal run on the debugtest set
#
# Output (in the current directory):
#   weights_epoch_exx_<n>, weights_epoch_mp2_<n>   every 50 epochs and at
#                                                  epoch 2 (TurboMole format)
#   final_weights_exx_final, final_weights_mp2_final
#   training_metrics.txt   per epoch WTMAD-2(diet), MAE(W417), MAE(BH76_full)
#   b97_parameters.txt     B97 coefficients per epoch
#
# The training modules (trainer.py, model_creator.py, dft.py, ...) are
# imported from the code directory inserted into sys.path below; adjust
# that path to the location of the opt/ directory.

import sys
sys.path.insert(0, '/work/kovacs/dldh_ri/training/opt_b97_diet/')
from pathlib import Path
import logging, sys, pathlib
from trainer import Trainer
from testset_factory import instantiate as instantiate_testsets
from model_creator import ModelCreator
from tensorflow import keras as K
import argparse
from debugtest import debugtest
# command-line option
parser = argparse.ArgumentParser(description="diet training script")
parser.add_argument("--debug", action="store_true",
                    help="train only on the lightweight debugtest set")
CLI = parser.parse_args()

# root directory of the density jobs used for training;
# all W417, BH76_full and diet paths below are built from it
DENSITY_ROOT = "/net/work/kovacs/dldh_ri/orbitals_coulomb/tbm4/density_jobs"

if CLI.debug:
    # ---------- ultra-light debug run ---------------------------------
    TESTSET_NAMES = ["debugtest"]
    TESTSET_PATHS = {"debugtest": "/work/kovacs/dldh_ri/orbitals_coulomb/tbm4/density_jobs/bh_ae/W417"}  # adjust!
    SCALE         = {"debugtest": 1.0}
else:
    # training sets: W417 and BH76_full (MAD in the loss) and the 41
    # diet sets of diet.py (100 reactions, WTMAD-2 in the loss);
    # slim20 removed
    TESTSET_NAMES = ['W417',
                     'BH76_full',
                     'ACONF_diet',
                     'ADIM6_diet',
                     'AHB21_diet',
                     'ALKBDE10_diet',
                     'AMINO20x4_diet',
                     'BH76_diet',
                     'BH76RC_diet',
                     'BHPERI_diet',
                     'BHROT27_diet',
                     'BSR36_diet',
                     'BUT14DIOL_diet',
                     'CARBHB12_diet',
                     'CDIE20_diet',
                     'CHB6_diet',
                     'DC13_diet',
                     'FH51_diet',
                     'G21EA_diet',
                     'G21IP_diet',
                     'G2RC_diet',
                     'HAL59_diet',
                     'HEAVY28_diet',
                     'ICONF_diet',
                     'IL16_diet',
                     'INV24_diet',
                     'ISO34_diet',
                     'ISOL24_diet',
                     'MB1643_diet',
                     'MCONF_diet',
                     'PArel_diet',
                     'PCONF21_diet',
                     'PNICO23_diet',
                     'RC21_diet',
                     'RG18_diet',
                     'RSE43_diet',
                     'S66_diet',
                     'SCONF_diet',
                     'SIE4x4_diet',
                     'UPU23_diet',
                     'W411_diet',
                     'WATER27_diet',
                     'YBDE18_diet']

    TESTSET_PATHS = {
    'W417':      f"{DENSITY_ROOT}/bh_ae/W417",
    'BH76_full': f"{DENSITY_ROOT}/bh_ae/BH76",
    }

    # diet: the trailing folder name is the plain test set name
    # (e.g. "ACONF"), the dict key carries the _diet suffix of the
    # class name in diet.py; e.g. 'ISO34_diet' ->
    # /net/work/kovacs/dldh_ri/orbitals_coulomb/tbm4/density_jobs/diet/ISO34
    for name in TESTSET_NAMES:
        if name.endswith('_diet'):
            plain = name[:-len('_diet')]
            TESTSET_PATHS[name] = f"{DENSITY_ROOT}/diet/{plain}"

    # weights in the convention of Artur's LH code (plan_config.py):
    # each set p enters the loss as scale_p * MAD_p, the total is
    # divided by the number of reactions (see trainer.py).
    #   W417, BH76_full: plain MAD weights (W417 = 0.5 as in Artur's code)
    #   diet sets:       WTMAD-2 weights N_X/100 * 56.84/E_X, identical to
    #                    the d100_X values in Artur's DEFAULT_SCALE, so
    #                    sum_X scale_X * MAD_X = WTMAD-2(diet)
    #   'diet':          meta factor for all _diet sets (Artur's 'd100')
    SCALE = {
         'W417'     :        0.5,
         'BH76_full':        1.0,

         'diet'     :        1.0,

         'ACONF_diet'     : 0.9297,
         'ADIM6_diet'     : 0.1693,
         'AHB21_diet'     : 0.0506,
         'ALKBDE10_diet'  : 0.0056,
         'AMINO20x4_diet' : 0.6993,
         'BH76_diet'      : 0.122,
         'BH76RC_diet'    : 0.0266,
         'BHPERI_diet'    : 0.1088,
         'BHROT27_diet'   : 0.2718,
         'BSR36_diet'     : 0.0702,
         'BUT14DIOL_diet' : 0.609,
         'CARBHB12_diet'  : 0.3768,
         'CDIE20_diet'    : 0.2804,
         'CHB6_diet'      : 0.0212,
         'DC13_diet'      : 0.0206,
         'FH51_diet'      : 0.0183,
         'G21EA_diet'     : 0.0507,
         'G21IP_diet'     : 0.0022,
         'G2RC_diet'      : 0.0111,
         'HAL59_diet'     : 0.7428,
         'HEAVY28_diet'   : 0.9158,
         'ICONF_diet'     : 0.174,
         'IL16_diet'      : 0.0052,
         'INV24_diet'     : 0.0534,
         'ISO34_diet'     : 0.078,
         'ISOL24_diet'    : 0.0259,
         'MB1643_diet'    : 0.0024,
         'MCONF_diet'     : 0.4572,
         'PArel_diet'     : 0.4912,
         'PCONF21_diet'   : 1.0515,
         'PNICO23_diet'   : 0.266,
         'RC21_diet'      : 0.0159,
         'RG18_diet'      : 1.96,
         'RSE43_diet'     : 0.2244,
         'S66_diet'       : 0.52,
         'SCONF_diet'     : 0.1236,
         'SIE4x4_diet'    : 0.0338,
         'UPU23_diet'     : 0.0993,
         'W411_diet'      : 0.0171,
         'WATER27_diet'   : 0.014,
         'YBDE18_diet'    : 0.0115,
         }

    # check that every training path exists before training starts,
    # so a wrong folder is reported immediately instead of after loading
    missing = [f"{k}: {p}" for k, p in TESTSET_PATHS.items() if not Path(p).is_dir()]
    if missing:
        print("ERROR: the following training directories do not exist:")
        for m in missing:
            print("  " + m)
        sys.exit(1)

log_path = pathlib.Path("training_metrics.txt")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(log_path, mode="w"),
        logging.StreamHandler(sys.stdout),   # still see progress on screen
    ],
)

def main() -> None:
    # ------------------------------------------------------------------
    # TRAINING HYPER-PARAMETERS
    # ------------------------------------------------------------------
    # number of network inputs; must equal the number of features
    # switched on in FEATURES (here 2 + 3 + 2 = 7)
    NUM_INPUTS        = 7
    # Input feature blocks of the network (order of data_loading.py):
    #   [rho_a/b, gaa/gab/gbb, exx_a/b, tau_a/b, laplacian_a/b,
    #    sr-exx_a/b, mp2_opp, mp2_par]
    # here: spin densities, gradient invariants and tau (semilocal only)
    FEATURES = [True, True, False, True, False, False, False, False]
    #FEATURES          = [True, True, True, True, False, False]
    EPOCHS            = 2000
    LEARNING_RATE     = 0.0001
    L2_RATIO          = 0.0
    HIDDEN_UNITS      = 128
    NUM_LAYERS        = 4      # 3 hidden layers + output heads
    # INPUT_SQUEEZE: sign(x) ln(1 + |x|) of the inputs (custom_transform.py)
    # LINEAR_SCALING 'm0p1': LMFs in [0, 1] (sigmoid output unchanged)
    # NEG_PUNISH: weight of the penalty on negative LMF values
    ACTIVATION_HIDDEN = 'gelu'
    ACTIVATION_OUTPUT = 'sigmoid'
    INPUT_SQUEEZE     = 'SignedLogTransform'
    LINEAR_SCALING    = 'm0p1'
    NEG_PUNISH        = 1000.0

    # optimizer steps per epoch (trainer.py, n_minibatches):
    #   1     -> one step per epoch with the exact full loss
    #   N_all -> one step per reaction, as in the old trainer
    # N_all here: 200 (W4-17) + 76 (BH76_full) + 100 (diet) = 376.
    # A value larger than N_all also gives one step per reaction
    # (empty parts are skipped by trainer.py).
    N_MINIBATCHES     = 376

    # Dispersion parameters (a1, a2, s6, s8); all zero, no D4 in training
    A1 = 0.0
    A2 = 0.0
    S6 = 0.0
    S8 = 0.0


    # Model exchange (only PBE available)
    X_MODEL  = 'PBE'

    # Model correlation (B97/B95 model available)
    C_MODEL  = 'B97'

       # Linear parameters for B97/B95 correlation model
    SCAL_OPP = [ 1.511628917 , -4.2166950473,  8.2728198025, -6.0265241946,  0.          ,  0.          ]
    SCAL_SS  = [-0.0667293976,  0.7420005172, -0.8474474742,  0.1797997541,  0.          ,  0.          ,  0.          ]

    # Nonlinear parameters for B97/B95 correlation model
    C_SS     = 0.09544
    C_OPP    = 0.004987

    # Range separtation
    RS_MODEL = False

    # Strong correlation model (available Pade and Erf model) QAC_MODEL=['none'] gives no strong correlation
    QAC_MODEL = ['none']

    # Restart weights: (exx_file, mp2_file) in TurboMole format, a Keras
    # weights file, or None to train from scratch (model_creator.py)
    RESTART_FILE = ('/work/kovacs/dldh_ri/training/coulomb_dldh_diet/b97_fitting/weights_epoch_exx_100',
                    '/work/kovacs/dldh_ri/training/coulomb_dldh_diet/b97_fitting/weights_epoch_mp2_100')


    # Three independent training switches:
    #   CORR_TRAIN (passed below as corr_train) trains the B97
    #     correlation parameters (scal_opp, scal_ss, c_opp, c_ss).
    #   TRAIN_EXX trains the network's EXX / n-LMF head.
    #   TRAIN_MP2 trains the network's MP2 head.
    # Any combination is valid, e.g. TRAIN_EXX=False, TRAIN_MP2=False,
    # CORR_TRAIN=True trains only the B97 correlation parameters while
    # both network heads stay frozen at their initial (or restart)
    # weights.
    CORR_TRAIN = False
    TRAIN_EXX  = True
    TRAIN_MP2  = True

    # Only the first 4 entries of SCAL_OPP and the first 4 entries of
    # SCAL_SS are trainable when CORR_TRAIN=True; the remaining
    # entries (currently the trailing zeros in SCAL_OPP/SCAL_SS below)
    # stay fixed at whatever value is given there. c_opp and c_ss are
    # controlled separately by TRAIN_C, so they can be kept fixed even
    # while scal_opp/scal_ss are trained.
    N_TRAIN_OPP = 4
    N_TRAIN_SS  = 4
    TRAIN_C     = False

    # Create model
    creator = ModelCreator(
        num_inputs                  = NUM_INPUTS,
        input_squeeze               = INPUT_SQUEEZE,
        number_of_layers            = NUM_LAYERS,
        hidden_units                = HIDDEN_UNITS,
        activation_function_hidden  = ACTIVATION_HIDDEN,
        activation_function_output  = ACTIVATION_OUTPUT,
        linear_scaling              = LINEAR_SCALING,
        l2_ratio                    = L2_RATIO,
        x_model                     = X_MODEL,
        c_model                     = C_MODEL,
        nlx                         = 1.0, #we are always using full PBEx
        scal_opp                    = SCAL_OPP,
        scal_ss                     = SCAL_SS,
        seed                        = 42,
        c_ss                        = C_SS,
        c_opp                       = C_OPP,
        corr_train                  = CORR_TRAIN,
        rs_model                    = RS_MODEL,
        qac                         = QAC_MODEL,
        restart                     = RESTART_FILE,
        train_exx                   = TRAIN_EXX,
        train_mp2                   = TRAIN_MP2,
        n_train_opp                 = N_TRAIN_OPP,
        n_train_ss                  = N_TRAIN_SS,
        train_c                     = TRAIN_C,
    )

    # Keras model: inputs [network features, 15 column feature matrix],
    # outputs [e_xc per grid point, (f_x, f_MP2)]
    model   = creator.create_model()
    optim   = K.optimizers.Adam(learning_rate=LEARNING_RATE)
    trainer = Trainer(
            model           = model,
            optimizer       = optim,
            testset_objects = instantiate_testsets(),
            s6              = S6,
            s8              = S8,
            a1              = A1,
            a2              = A2,
            testset_names   = TESTSET_NAMES,
            testset_paths   = TESTSET_PATHS,
            scale           = SCALE,
            features        = FEATURES,
            neg_punish      = NEG_PUNISH,
            epochs          = EPOCHS,
            n_minibatches   = N_MINIBATCHES,
            debug_print=False if CLI.debug else False)

    trainer.train(checkpoint_dir=Path("."))


if __name__ == "__main__":
    main()
