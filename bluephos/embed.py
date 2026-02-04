from ase import Atoms

def read_mol2(inpath: str) -> Atoms:
    from rdkit.Chem.rdmolfiles import MolFromMol2File
    rdkit_mol = MolFromMol2File(inpath)
    assert rdkit_mol is not None
    pos = rdkit_mol.GetConformer().GetPositions()
    elem = [atom.GetSymbol() for atom in rdkit_mol.GetAtoms()]
    ase_mol = Atoms(positions=pos, symbols=elem)
    return ase_mol
