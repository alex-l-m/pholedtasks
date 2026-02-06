from ase import Atoms
import numpy as np

def read_mol2(inpath: str, mol_id: str, charge: int) -> Atoms:
    from rdkit.Chem.rdmolfiles import MolFromMol2File
    rdkit_mol = MolFromMol2File(inpath, sanitize=False, removeHs=False, cleanupSubstructures=False)
    assert rdkit_mol is not None

    pos_uncentered = rdkit_mol.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in rdkit_mol.GetAtoms()]

    # Center on iridium
    ir_index = elem.index("Ir")
    ir_pos = pos_uncentered[ir_index]
    pos = pos_uncentered - ir_pos

    ase_mol = Atoms(positions=pos, symbols=elem)

    ase_mol.info["name"] = mol_id
    ase_mol.info["charge"] = int(charge)

    return ase_mol
