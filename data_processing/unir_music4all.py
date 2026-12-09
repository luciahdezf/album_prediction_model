import argparse
from pathlib import Path

import pandas as pd


def unir_music4all(carpeta: Path) -> pd.DataFrame:
    canciones = pd.read_csv(
        carpeta / "id_information.csv", sep="\t", dtype="string", keep_default_na=False
    )
    generos = pd.read_csv(
        carpeta / "id_genres.csv", sep="\t", dtype="string", keep_default_na=False
    )

    for archivo, tabla in (("id_information.csv", canciones), ("id_genres.csv", generos)):
        if tabla["id"].str.strip().eq("").any():
            raise ValueError(f"{archivo} contiene identificadores vacíos.")

    return canciones.merge(generos, on="id", how="left", validate="one_to_one")


def main() -> None:
    parser = argparse.ArgumentParser(description="Une los metadatos y géneros de Music4All por ID.")
    parser.add_argument("carpeta", nargs="?", type=Path, default=Path("."),
                        help="carpeta con id_information.csv e id_genres.csv")
    parser.add_argument("--salida", type=Path, help="ruta del CSV generado")
    args = parser.parse_args()

    salida = args.salida or args.carpeta / "music4all_unido.csv"
    canciones = unir_music4all(args.carpeta)
    canciones.to_csv(salida, index=False, encoding="utf-8")

    sin_genero = canciones["genres"].fillna("").str.strip().eq("").sum()
    print(f"Escritas {len(canciones):,} canciones en {salida} ({sin_genero:,} sin género).")


if __name__ == "__main__":
    main()
