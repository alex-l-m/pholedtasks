from ase.optimize import BFGS
from ase import Atoms

def optimize_geometry(atoms: Atoms) -> None:
    opt = BFGS(atoms, logfile=None, trajectory=None, maxstep=0.1)
    opt.run(fmax=0.05, steps=500)
    if opt.get_number_of_steps() >= 500:
        mol_id = atoms.info["name"]
        raise RuntimeError(f"Geometry optimization for {mol_id} not converge within 500 steps.")

def energy(atoms: Atoms) -> float:
    energy = atoms.get_potential_energy()
    return float(energy)

def geometry_energy(atoms: Atoms) -> tuple[Atoms, float]:
    optimize_geometry(atoms)
    return atoms, energy(atoms)
