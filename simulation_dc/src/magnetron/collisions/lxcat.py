from importlib.resources import files
from pathlib import Path

from .cross_sections import ArgonCollisionData, CrossSectionTable, ExcitationChannel


def make_argon_collision_data(path: str | Path | None = None) -> ArgonCollisionData:
    source = (
        files("magnetron").joinpath("data", "argon_biagi_v7.1.txt")
        if path is None
        else Path(path)
    )
    lines = iter(enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1))
    elastic = ionization = None
    excitations = []
    processes = {"ELASTIC", "EXCITATION", "IONIZATION", "ATTACHMENT", "EFFECTIVE"}

    for number, line in lines:
        process = line.strip()
        if process not in processes:
            continue
        if process in {"EFFECTIVE", "ATTACHMENT"}:
            raise ValueError(f"Unsupported argon process at line {number}: {process}")
        name = next(lines, (0, ""))[1].strip()
        if name.split("->")[0].rstrip(" <") != "Ar":
            raise ValueError(f"Expected an argon target at line {number + 1}.")
        parameter = next(lines, (0, ""))[1].split()
        if not parameter:
            raise ValueError(f"Missing LXCat parameter at line {number + 2}.")
        threshold = float(parameter[0])
        for _, header in lines:
            if header.strip() in processes:
                raise ValueError(f"Missing LXCat table for {name}.")
            if header.strip().startswith("-----"):
                break
        else:
            raise ValueError(f"Missing LXCat table for {name}.")

        energies, values = [], []
        for row_number, row in lines:
            if row.strip().startswith("-----"):
                break
            if not row.strip():
                continue
            try:
                energy, sigma = map(float, row.split())
            except ValueError as error:
                raise ValueError(f"Invalid LXCat data at line {row_number}.") from error
            energies.append(energy)
            values.append(sigma)
        else:
            raise ValueError(f"Unterminated LXCat table for {name}.")

        table = CrossSectionTable(energies, values)
        if process == "ELASTIC":
            if elastic is not None:
                raise ValueError("Multiple elastic tables in the argon data.")
            elastic = table
        elif process == "IONIZATION":
            if ionization is not None:
                raise ValueError("Multiple ionization tables in the argon data.")
            ionization = table
            ionization_threshold = threshold
        else:
            excitations.append(ExcitationChannel(name, threshold, table))

    if elastic is None or ionization is None:
        raise ValueError("Argon data require elastic and ionization tables.")
    return ArgonCollisionData(elastic, excitations, ionization, ionization_threshold)
