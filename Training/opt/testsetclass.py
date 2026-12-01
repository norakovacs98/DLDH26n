# testsetclass.py
# -------------------------------------------------------------------- #
#  lightweight base for every test set class (W417, BH76_full, diet,   #
#  slim20, slim16, debugtest)                                          #
#                                                                      #
#  A test set class defines                                            #
#    molecules             list of molecule directory names            #
#    exp_values            {reaction key: reference energy, kcal/mol}  #
#    testset_calculations  {reaction key: stoichiometry expression,    #
#                           e.g. "-1 * ['h2'] +2 * ['h']"}             #
#    charges               {molecule: charge}                          #
# -------------------------------------------------------------------- #
from __future__ import annotations

import random
from typing import Dict, Any


class TestsetClass:
    """
    Base class that guarantees the attributes the pipeline expects:

    * ``self.dispersion_energy_results`` – always a dict
    * ``calculate_dispersion_energies`` – callable even when you
      don’t want real dispersion numbers
    """

    # ----------------------------------------------------------------
    # constructor
    # ----------------------------------------------------------------
    def __init__(self) -> None:
        # loader will later read/write this key
        self.dispersion_energy_results: Dict[str, float] = {}

        # used by assign_random_values(); keep it defined
        self.random_split: Dict[str, int] = {}

    # ----------------------------------------------------------------
    # helper: random train/test flag
    # ----------------------------------------------------------------
    def assign_random_values(self, N: int = 50, seed: int = 42) -> None:
        """
        Mark **N %** of the reaction keys in ``self.testset_calculations``
        with **1**, the rest with **0**, writing the result to
        ``self.random_split``.
        """
        keys = list(self.testset_calculations.keys())
        random.seed(seed)

        selected = set(random.sample(keys, int(len(keys) * N / 100)))
        self.random_split = {k: int(k in selected) for k in keys}

    # ----------------------------------------------------------------
    # dispersion stubs – keep the pipeline happy without doing D4
    # ----------------------------------------------------------------
    def run_dftd4(self, *_: Any, **__: Any) -> Dict[str, float]:
        """Dummy D4 call – always returns zero coefficients."""
        return {"s6": 0.0, "s8": 0.0, "s9": 0.0}

    def calculate_dispersion_energies(self, *_: Any, **__: Any) -> float:
        """
        No-op placeholder invoked by ``inject_dispersion_energies``.
        Stores a single zero entry and returns 0.0 so the caller
        can proceed without special-casing.
        """
        key = f"dummy_{len(self.dispersion_energy_results)}"
        self.dispersion_energy_results[key] = 0.0
        return 0.0
