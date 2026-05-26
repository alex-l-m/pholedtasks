"""Build the dft_pipeline.py manifest for the literature benchmark database.

Run from the repo root (the directory containing ``mol2/``).

Filters property_db.csv down to entries whose CSD structure matches the
annotated chemistry. Per ``sn-article.tex`` section "Literature OLED benchmark
database": entries with mismatched molecular connectivity, inconsistent
formulas, missing structures, or missing room-temperature emission wavelengths
are excluded from benchmark analyses. ``property_db.csv`` already drops rows
without a wavelength and without a structure, so we only need to filter on
``formulas_match`` and ``structures_match`` here.

Writes ``mol2/manifest.csv`` with the columns dft_pipeline.py
expects (``mol_id, mol2_path, formal_charge``). ``mol2_path`` is rewritten
to contain basenames of files.
"""

from pathlib import Path

from os.path import basename

import pandas as pd


def main() -> None:
    lit_dir = Path("mol2")
    lit_dir.mkdir(exist_ok=True)

    df = pd.read_csv("property_db.csv")
    keep = df["formulas_match"] & df["structures_match"]
    dropped = (~keep).sum()
    df = df[keep]

    manifest = df[["mol_id", "structure_path", "formal_charge"]].rename(
        columns={"structure_path": "mol2_path", "formal_charge": "charge"}
    )
    manifest["mol2_path"] = manifest["mol2_path"].apply(basename)
    out = lit_dir / "manifest.csv"
    manifest.to_csv(out, index=False)
    print(f"wrote {out} ({len(manifest)} molecules, dropped {dropped})")


if __name__ == "__main__":
    main()
