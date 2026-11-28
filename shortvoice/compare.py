"""Confirm independent private and public experiment outputs agree byte for byte."""

import argparse
from pathlib import Path

from shortvoice.common import PRIVATE, PUBLIC, digest, save, setup


def run(other_private, other_public):
    setup()
    other_private = other_private.resolve()
    other_public = other_public.resolve()
    if other_private == PRIVATE or other_public == PUBLIC.resolve():
        raise ValueError("The reproduction must use separate output directories")
    record = {}
    for scope, root, other in [
        ("private", PRIVATE, other_private),
        ("aggregate", PUBLIC, other_public),
    ]:

        def files(folder):
            return {
                p.relative_to(folder)
                for p in folder.rglob("*")
                if p.is_file() and p.name not in {"reproduction.json", ".DS_Store"}
            }

        expected = files(root)
        if files(other) != expected:
            raise ValueError(f"Different {scope} file sets: {files(other) ^ expected}")
        for name in sorted(expected):
            if digest((root / name).read_bytes()) != digest(
                (other / name).read_bytes()
            ):
                raise AssertionError(f"Different {scope} file: {name.name}")
        record[scope + "_files_identical"] = len(expected)
    save(
        PUBLIC / "reproduction.json",
        dict(
            **record,
            checks="SHA-256 of every generated file including models, predictions, reports, figures and WAV copies",
            separate_directories=True,
        ),
    )
    print(record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private", type=Path)
    parser.add_argument("public", type=Path)
    args = parser.parse_args()
    run(args.private, args.public)
