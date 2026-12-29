"""Pack the offline review site in one portable directory and verify the extracted bytes."""
import argparse
from hashlib import file_digest
from pathlib import Path
import re
import tarfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import zstandard


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def contents(site):
    return {path.relative_to(site): digest(path) for path in site.rglob("*") if path.is_file()}


def zip_site(site, files, target, extracted, root):
    with ZipFile(target, "w") as archive:
        for relative in sorted(files):
            entry = ZipInfo((root / relative).as_posix())
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (site / relative).read_bytes(), compress_type=ZIP_DEFLATED)
    with ZipFile(target) as archive:
        archive.extractall(extracted)


def tar_site(site, files, target, extracted, root):
    # Adjacent repeats fit in the 8 MiB history window. Store regular files
    # so the extracted site works even on volumes without hard link support.
    params = zstandard.ZstdCompressionParameters.from_level(3, window_log=23, write_checksum=1)
    compressor = zstandard.ZstdCompressor(compression_params=params)
    with target.open("wb") as raw, compressor.stream_writer(raw) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", format=tarfile.USTAR_FORMAT) as archive:
            for relative in sorted(files, key=lambda p: (files[p], p)):
                source = site / relative
                entry = tarfile.TarInfo((root / relative).as_posix())
                entry.size = source.stat().st_size
                with source.open("rb") as data:
                    archive.addfile(entry, data)

    with target.open("rb") as raw:
        with zstandard.ZstdDecompressor().stream_reader(raw) as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                archive.extractall(extracted, filter="data")
            stream.read()


def main():
    formats = {"tar.zst": tar_site, "zip": zip_site}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--format", choices=formats, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"perceptual-grade-b(?:20(?:-short)?|21(?:-round-[0-9]{3})?|2[37]-round-00[12])", args.root):
        parser.error("Invalid review archive directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / (args.root + "." + args.format)
    files = contents(args.site)
    with TemporaryDirectory() as extracted:
        formats[args.format](args.site, files, target, extracted, args.root)
        if contents(Path(extracted) / args.root) != files:
            raise ValueError("Extracted files differ from the review")
    (args.output_dir / (target.name + ".sha256")).write_text(f"{digest(target)}  {target.name}\n")


if __name__ == "__main__":
    main()
