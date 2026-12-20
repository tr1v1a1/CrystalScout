"""Install or link verified upstream scientific resources into runtime/resources."""


# ===========================================================
#                           Imports
# ===========================================================
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


# ===========================================================
#                 Configuration and Constants
# ===========================================================
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "runtime/resources"
MANIFEST = RES / "manifest.json"
CSV = "band_gap_processed_5000.csv"
PHASE = "kaggle_v5/matllmsearch_evaluator/data/2023-02-07-ppd-mp.pkl.gz"
CSV_URL = "https://drive.usercontent.google.com/download?id=14e5p3EoKzOHqw7hKy8oDsaGPK6gwhnLV&export=download&confirm=t"
ZIP_URL = "https://www.kaggle.com/api/v1/datasets/download/quantllm/mindnone-matgen?datasetVersionNumber=5"
PHASE_URLS = ("https://ndownloader.figshare.com/files/48241624", "https://figshare.com/ndownloader/files/48241624")


# ===========================================================
#             Resource Integrity and Installation
# ===========================================================
def digest(path: Path) -> str:
    """Compute SHA-256 hex digest of a file (compatible with Python 3.9+)."""
    with path.open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def verify_installed(resource_root: Path = RES, *, search=False) -> dict:
    """For generation only, defer the novelty CSV digest to terminal scoring."""
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    expected = spec["files_sha256"]
    sizes = spec["documentation"]["files"]
    missing = []
    verified = {}
    for rel, sha in expected.items():
        target = resource_root / rel
        if not target.is_file():
            missing.append(rel)
            continue
        if rel in sizes and target.stat().st_size != sizes[rel]["bytes"]:
            raise ValueError(f"Size mismatch for {rel}: got {target.stat().st_size}, expected {sizes[rel]['bytes']}")
        if search and rel == "band_gap_processed_5000.csv":
            continue
        got = digest(target)
        if got != sha:
            raise ValueError(f"SHA-256 mismatch for {rel}: got {got}, expected {sha}")
        verified[rel] = got
    if missing:
        raise FileNotFoundError(
            "Missing upstream scientific resources:\n  "
            + "\n  ".join(missing)
            + "\nRun bash generate.sh --setup-resources, or use scripts/setup_resources.py --link-from DIR "
            "or --bundle / --reference / --phase."
        )
    return verified


def link_from_existing(source_root: Path) -> None:
    """Symlink verified upstream resources from an existing resource directory."""
    source_root = source_root.resolve()
    spec = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for rel, sha in spec["files_sha256"].items():
        src = (source_root / rel).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Missing source resource: {src}")
        if digest(src) != sha:
            raise ValueError(f"Source SHA-256 mismatch: {src}")
        dst = RES / rel
        if dst.resolve() == src:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        os.symlink(src, dst)


def install_stream(stream, dst, expected):
    """Publish verified bytes atomically, including when replacing an old symlink."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        staged = Path(tmp) / "asset"
        with staged.open("wb") as output:
            shutil.copyfileobj(stream, output, 1 << 20)
        if digest(staged) != expected:
            raise ValueError(f"SHA-256 mismatch for {dst.name}")
        os.replace(staged, dst)


def install_members(bundle, files):
    """安装归档中指定的文件。"""
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        for rel, expected in files.items():
            member = rel.removeprefix("kaggle_v5/")
            if member not in names:
                matches = [name for name in names if name.endswith("/" + member)]
                if len(matches) != 1:
                    raise ValueError(f"Expected one archive member for {member}, found {len(matches)}")
                member = matches[0]
            with archive.open(member) as stream:
                install_stream(stream, RES / rel, expected)


def install_archives(bundle: Path, reference: Path, phase: Path) -> None:
    """安装选定的资源归档。"""
    files = json.loads(MANIFEST.read_bytes())["files_sha256"]
    for rel, source in ((CSV, reference), (PHASE, phase)):
        with source.open("rb") as stream:
            install_stream(stream, RES / rel, files.pop(rel))
    install_members(bundle, files)


def download_verified(urls, dst, expected):
    """下载并校验资源文件。"""
    for url in urls:
        try:
            with urlopen(url, timeout=120) as response:
                if response.status != 200:
                    raise ValueError(f"Unexpected HTTP {response.status} for {dst.name}")
                install_stream(response, dst, expected)
            return
        except (URLError, TimeoutError, ValueError):
            if url == urls[-1]:
                raise


def download():
    """获取所需的外部资源。"""
    spec = json.loads(MANIFEST.read_bytes())
    missing = {rel: sha for rel, sha in spec["files_sha256"].items()
               if not (RES / rel).is_file() or digest(RES / rel) != sha}
    for rel, urls in ((CSV, (CSV_URL,)), (PHASE, PHASE_URLS)):
        if rel in missing:
            download_verified(urls, RES / rel, missing.pop(rel))
    if missing:
        archive = spec["documentation"]["other_assets"]["kaggle_zip"]
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / archive["suggested_download_name"]
            download_verified((ZIP_URL,), bundle, archive["sha256"])
            install_members(bundle, missing)


# ===========================================================
#                   Command Line Entry Point
# ===========================================================
def main() -> None:
    """解析命令行选项并启动对应任务。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--link-from", type=Path, help="Existing runtime/resources directory to link from")
    parser.add_argument("--bundle", type=Path, help="Path to mindnone-matgen-v5.zip")
    parser.add_argument("--reference", type=Path, help="Path to band_gap_processed_5000.csv")
    parser.add_argument("--phase", type=Path, help="Path to 2023-02-07-ppd-mp.pkl.gz")
    parser.add_argument("--verify-only", action="store_true", help="Only verify installed resources")
    parser.add_argument("--download", action="store_true", help="Install verified public assets without credentials")
    args = parser.parse_args()
    if args.download:
        download()
        print(f"Verified {len(verify_installed())} upstream scientific resources.")
        return

    if args.verify_only:
        verified = verify_installed()
        print(f"Verified {len(verified)} upstream scientific resources.")
        return
    if args.link_from is not None:
        link_from_existing(args.link_from)
        verified = verify_installed()
        print(f"Linked and verified {len(verified)} upstream scientific resources.")
        return
    if args.bundle and args.reference and args.phase:
        install_archives(args.bundle, args.reference, args.phase)
        verified = verify_installed()
        print(f"Installed and verified {len(verified)} upstream scientific resources.")
        return
    parser.error("Provide --download, --link-from <dir>, --verify-only, or all three of --bundle, --reference, --phase.")


if __name__ == "__main__":
    main()
