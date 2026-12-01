## 🧠 2. Training

This section contains all scripts for training the neural network based local mixing functions (n-LMFs) of the doubly local double hybrid DLDH26n and for fitting its B97 correlation (B97c).
The network predicts two LMFs on every grid point, f<sub>x</sub> (exact exchange admixture) and f<sub>MP2</sub> (MP2 correlation admixture), from the semilocal density features. Training uses the precomputed grid data of the orbital generation stage (section 1); EXX and MP2 are not recomputed.

### Training data

| Set | Reactions | Weight in the loss |
|-----|-----------|--------------------|
| W417 (W4-17 atomization energies) | 200 | MAD, scale 0.5 |
| BH76 (barrier heights) | 76 | MAD, scale 1.0 |
| GMTKN55 diet (41 subsets) | 100 | WTMAD-2 weights |

The loss is the sum of the scaled errors of all sets plus a penalty on negative LMF values.

### Training protocol

1. **n-LMF training** (`calc.py`): 800 epochs on the grid 1 data
2. **B97c fit** (`fit.py`): B97 correlation coefficients fitted on the full GMTKN55 (55 sets, 1505 reactions) with the network frozen
3. **Restart** (`calc.py`): 100 further epochs with the fitted B97c coefficients
4. **Grid fine tuning** (`calc.py`): the weights fine tuned on the TBM_G4 grid data, B97c coefficients kept

### Scripts

* `calc.py`
  Main driver script of the n-LMF training. All settings are set in the script: training sets and their paths, loss weights, network architecture (3 hidden layers of 128 GELU units, two sigmoid outputs), B97c coefficients, restart weights, and which parts are trained (exx head, MP2 head, B97c coefficients).
  `python calc.py --debug` runs a minimal check on a single reaction.

* `fit.py`
  B97c fit on the full GMTKN55 with the trained network kept fixed. With fixed LMFs, the B97 correlation is linear in its coefficients, so the fit has two steps:
   * one pass over all GMTKN55 grids, storing the energy contribution of every B97 term per molecule (cache file)
   * exact minimization of the GMTKN55 WTMAD-2 by linear programming (seconds, can be repeated with other settings)

* `opt/`
  Supporting modules:
   * `trainer.py`: training loop (loss, gradient accumulation per reaction, logging, checkpoints)
   * `model_creator.py`: builds the network and loads restart weights
   * `DFTlayer.py`, `dft.py`: exchange-correlation energy density in TensorFlow (PBE exchange, B97/B95 correlation, local mixing with EXX and MP2)
   * `data_loading.py`, `auxiliary_functions.py`, `custom_transform.py`: reading of the grid data and preparation of the network input
   * `callbacks.py`, `dispersion.py`: metric output and dispersion interface (no dispersion in training)
   * Test set definitions:
      * `W417.py`, `BH76_full.py`, `diet.py`: training sets
      * `gmtkn55.py`: full GMTKN55, used by `fit.py`
      * `slim20.py`, `slim16.py`: subsets used in earlier training runs
      * `debugtest.py`: single reaction for `--debug`
      * `testsetclass.py`, `testset_factory.py`: base class and registry of all sets

### Output

| File | Content |
|------|---------|
| `weights_epoch_exx_<n>`, `weights_epoch_mp2_<n>` | network weights at epoch 2 and every 50 epochs |
| `final_weights_exx_final`, `final_weights_mp2_final` | weights after the last epoch |
| `training_metrics.txt` | WTMAD-2 (diet), MAE (W417), MAE (BH76) and loss per epoch |
| `b97_parameters.txt` | B97c coefficients per epoch |

The weight files are read by the evaluation stage (section 3).

### Requirements

- Python 3
- NumPy, SciPy
- TensorFlow
- psutil
