#"""
#Injects D4 dispersion energies into any test-set object that implements
#the appropriate interface.
#"""
#def inject_dispersion_energies(testset, name: str,
 #                              a1: float, a2: float,
  #                             atoms: bool = False) -> None:
#    """
 #   Computes and writes `testset.dispersion_energy_results` in-place.

  #  Parameters
    #----------
  #  atoms : bool
  #      Set to True for FracP (atomic reference energies).
  #  """
   # testset.calculate_dispersion_energies(name, a1, a2, atoms)
# dispersion.py
#
# Hook for D4 dispersion energies. The current test set classes inherit
# a dummy calculate_dispersion_energies from testsetclass.py that stores
# zeros, so training runs without dispersion. The commented block above
# is the older interface, kept for reference.
def inject_dispersion_energies(testset, name, a1, a2, atoms):
    """Call testset.calculate_dispersion_energies if the set defines it."""
    if hasattr(testset, "calculate_dispersion_energies"):
        testset.calculate_dispersion_energies(name, a1, a2, atoms)
    else:
        # optional log for clarity
        print(f"[info] {name}: skipping dispersion (method missing)")
