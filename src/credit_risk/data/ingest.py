import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from credit_risk.data.validate import validate_source

URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
SHA256 = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
MEMBER = "default of credit card clients.xls"
DEFAULT_PATH = Path("data/raw/uci-350.zip")


def read_archive(path: Path) -> pd.DataFrame:
    archive = path.read_bytes()
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError("Dataset archive SHA-256 differs from the pinned UCI release")
    with ZipFile(io.BytesIO(archive)) as zipped:
        return pd.read_excel(io.BytesIO(zipped.read(MEMBER)), header=1, engine="xlrd")


def main():
    parser = argparse.ArgumentParser(description="Acquire and validate the pinned UCI dataset")
    parser.add_argument("--archive", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--report", type=Path, default=Path("reports/dataset.json"))
    args = parser.parse_args()
    if not args.archive.exists():
        with urlopen(URL, timeout=60) as response:
            archive = response.read(10_000_000)
        if hashlib.sha256(archive).hexdigest() != SHA256:
            raise ValueError("Downloaded dataset failed SHA-256 verification")
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        args.archive.write_bytes(archive)
    frame = read_archive(args.archive)
    report = validate_source(frame)
    if len(frame) != 30_000:
        raise ValueError("Unexpected row count")
    report.update(url=URL, sha256=SHA256, license="CC BY 4.0", dataset_id=350, doi="10.24432/C55S3H")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {len(frame):,} rows. Report written to {args.report}.")


if __name__ == "__main__":
    main()
