"""Stage score packs locally from a verified frozen replay archive."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from zipfile import ZipFile


EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()

    provenance = json.loads((EVIDENCE / "archive_provenance.json").read_text(encoding="utf-8"))
    manifest = json.loads((EVIDENCE / "score_pack_manifest.json").read_text(encoding="utf-8"))
    archive_hashes = {provenance["source_archive_sha256"], provenance["reviewer_archive_sha256"]}
    with args.archive.open("rb") as input_file:
        if file_digest(input_file, "sha256").hexdigest() not in archive_hashes:
            raise ValueError("Replay archive SHA-256 differs from the frozen record.")

    packs = (
        (provenance["model_score_archived_directory"], EVIDENCE / "scores",
         {name: item["packed_sha256"] for name, item in manifest["files"].items()}),
        (provenance["refit_archived_directory"] + "scores/", EVIDENCE / "refits/scores",
         provenance["refit_score_sha256"]),
    )
    with ZipFile(args.archive) as archive:
        for source, destination, hashes in packs:
            destination.mkdir(parents=True, exist_ok=True)
            for name, expected in hashes.items():
                contents = archive.read(source + name)
                if sha256(contents).hexdigest() != expected:
                    raise ValueError(f"Score pack SHA-256 differs from its manifest: {name}")
                (destination / name).write_bytes(contents)
    print(f"PASS: staged {sum(len(hashes) for _, _, hashes in packs)} verified score packs.")


if __name__ == "__main__":
    main()
