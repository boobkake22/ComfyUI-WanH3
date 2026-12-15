"""Verify the v0.17 ComfyUI package, or rebuild it with --build. Python stdlib only."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "YAW_Wan_H3_FL2VA_REF2VA_v0_17.zip"
WORKFLOW = "user/default/workflows/YAW_Wan22_to_H3_FL2VA_REF2VA_v0_17.json"


def members():
    """Explicit install paths keep tests, local trials and old graphs out of the ZIP."""
    files = {WORKFLOW: ROOT / Path(WORKFLOW).name}
    for version in ("03", "05", "06", "07", "08", "09"):
        folder = ROOT.parent / f"wan_h3_trajectory_v{version}"
        name = f"yaw_wan_h3_trajectory_v{version}.py"
        files[f"custom_nodes/{name}"] = folder / name
    v15 = ROOT.parent / "wan_h3_trajectory_v15"
    shared = "custom_nodes/yaw_wan_h3_trajectory_v15"
    files[f"{shared}/__init__.py"] = v15 / "yaw_wan_h3_trajectory_v15.py"
    for name in ("diagnostics.py", "timing_controls.py", "wan_h3_motion.py"):
        files[f"{shared}/{name}"] = v15 / name
    v16 = ROOT.parent / "wan_h3_trajectory_v16"
    package = "custom_nodes/yaw_wan_h3_trajectory_v16"
    files[f"{package}/__init__.py"] = v16 / "yaw_wan_h3_trajectory_v16.py"
    files[f"{package}/sampler_bridge.py"] = v16 / "sampler_bridge.py"
    files["custom_nodes/yaw_wan_h3_trajectory_v17/__init__.py"] = ROOT / "yaw_wan_h3_trajectory_v17.py"
    return files


def verify(path=BUNDLE):
    files = members()
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError(f"{path.name} has missing, unexpected or duplicate entries")
        for name, source in files.items():
            data = archive.read(name)
            if data != source.read_bytes():
                raise ValueError(f"Stale ZIP entry: {name}")
            if name == WORKFLOW:
                json.loads(data)
            else:
                compile(data, name, "exec")


def build(path=BUNDLE):
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with ZipFile(staged, "w") as archive:
            for name, source in sorted(members().items()):
                entry = ZipInfo(name)  # Fixed timestamp, independent of checkout mtimes.
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, source.read_bytes(), compress_type=ZIP_DEFLATED)
        verify(staged)
        staged.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild and verify before replacing the ZIP")
    args = parser.parse_args()
    if args.build:
        build()
    else:
        verify()
    print(f"Verified {BUNDLE.name} ({len(members())} files, {BUNDLE.stat().st_size:,} bytes)")
