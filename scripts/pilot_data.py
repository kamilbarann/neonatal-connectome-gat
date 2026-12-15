"""Read the dHCP connectomes shared by Mousley et al. (2025)."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
from scipy.io import loadmat


# The source files are listed in matrix, birth age and scan age order.
# Both sets come from the authors' public archive at https://osf.io/ng43c/.
FULL_FILES = {
    "unthresholded_connectomes.mat": (
        "3hswk",
        "eb2739bdf22b7494e3a9c6226b17c03787eeae92b4968beaafb553e3dd2b1d4a",
    ),
    "GA_at_birth.mat": (
        "6ajh2",
        "e786de59de50d4784de44d95add9df83900788c48a1741b3e2f54f5cedd58c3e",
    ),
    "postconceptional_age.mat": (
        "66e087acbdf769a58d77b4d6",
        "dab929991ff8d586a32642c2a42306027425881bacc4d47ce1449deb02d66ab6",
    ),
}
MATCHED_FILES = {
    "propensity_unthresholded_connectomes.mat": (
        "66e098f3450020aa97a3cd54",
        "fcc2c10521a040ab713b16d1c593940207e074e5e2a1ccdf62659c32cd396efa",
    ),
    "PM_GA_at_birth.mat": (
        "v8fcr",
        "777fd50e6c3749c5914caca4adb8d4e0d057a498da0763c4f42d005af16be6dc",
    ),
    "PM_postconceptional_age.mat": (
        "66e08828bdf769a58d77b52f",
        "f6cc1f84d5567e861e2f97437573d92cddedea13bc4c77db5e2ad8f373024f1a",
    ),
}


def download_pilot(data_dir: Path, *, matched: bool = False) -> None:
    """Download the three source files and check them before moving them into place."""
    data_dir.mkdir(parents=True, exist_ok=True)
    files = MATCHED_FILES if matched else FULL_FILES
    for filename, (file_id, checksum) in files.items():
        path = data_dir / filename
        if path.exists():
            continue

        with urlopen(f"https://osf.io/download/{file_id}/", timeout=60) as response:
            content = response.read()
        if sha256(content).hexdigest() != checksum:
            raise ValueError(f"The download of {filename} differs from the original OSF file.")
        with TemporaryDirectory(dir=data_dir) as temporary_dir:
            temporary_file = Path(temporary_dir) / filename
            temporary_file.write_bytes(content)
            temporary_file.replace(path)


def load_pilot(
    data_dir: Path, *, matched: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return streamline count matrices, birth age and scan age (both in weeks)."""
    files = MATCHED_FILES if matched else FULL_FILES
    for filename, (_, checksum) in files.items():
        if sha256((data_dir / filename).read_bytes()).hexdigest() != checksum:
            raise ValueError(f"{filename} differs from the original OSF file.")

    matrix_file, birth_age_file, scan_age_file = files
    matrices = loadmat(data_dir / matrix_file)["unthresholded_connectomes"]
    birth_age = loadmat(data_dir / birth_age_file, squeeze_me=True)["GA_at_birth"]
    scan_age = loadmat(data_dir / scan_age_file, squeeze_me=True)["postconceptional_age"]
    row_count = 240 if matched else 630
    if (
        matrices.shape != (row_count, 90, 90)
        or birth_age.shape != (row_count,)
        or scan_age.shape != (row_count,)
    ):
        raise ValueError(f"Expected {row_count} connectomes over 90 regions with aligned ages.")
    if not np.isfinite(birth_age).all() or not np.isfinite(scan_age).all():
        raise ValueError("The cohort has missing age values.")

    return matrices, birth_age, scan_age
