from pathlib import Path
import csv

from ccdc.io import EntryReader, MoleculeWriter

outdir = Path("small_mol2")
outdir.mkdir(exist_ok=True)

refcodes = [
    "ACRHCO02",
]

csd = EntryReader("CSD")

with open(outdir / "manifest.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["mol_id", "mol2_path", "formal_charge"])
    writer.writeheader()

    for refcode in refcodes:
        mol2_path = f"{refcode}.mol2"

        with MoleculeWriter(str(outdir / mol2_path)) as w:
            w.write(csd.molecule(refcode))

        writer.writerow({
            "mol_id": refcode,
            "mol2_path": mol2_path,
            "formal_charge": 0,
        })
