"""Verify both v0.18 ComfyUI ZIPs, or rebuild them with --build. Python stdlib only."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "YAW_Wan_H3_FL2VA_v0_18.zip"
UPDATE = ROOT / "YAW_Wan_H3_FL2VA_v0_18_from_v0_17.zip"
WORKFLOW = "user/default/workflows/YAW_Wan22_to_H3_FL2VA_v0_18.json"


def members(*, incremental=False):
    """Install only the new workflow and bridge over an existing v0.17 setup."""
    files = {
        WORKFLOW: ROOT / Path(WORKFLOW).name,
        "custom_nodes/yaw_wan_h3_trajectory_v18/__init__.py": ROOT / "yaw_wan_h3_trajectory_v18.py",
    }
    if incremental:
        return files

    # Keep the shared v0.17 dependencies at their original install paths.
    for version in ("03", "05", "06", "07", "08", "09"):
        name = f"yaw_wan_h3_trajectory_v{version}.py"
        files[f"custom_nodes/{name}"] = ROOT.parent / f"wan_h3_trajectory_v{version}" / name
    for version, helpers in (
        (15, ("diagnostics.py", "timing_controls.py", "wan_h3_motion.py")),
        (16, ("sampler_bridge.py",)),
        (17, ()),
    ):
        source = ROOT.parent / f"wan_h3_trajectory_v{version}"
        package = f"yaw_wan_h3_trajectory_v{version}"
        files[f"custom_nodes/{package}/__init__.py"] = source / f"{package}.py"
        for name in helpers:
            files[f"custom_nodes/{package}/{name}"] = source / name
    return files


def verify(path=None, *, incremental=False):
    if path is None:
        path = UPDATE if incremental else BUNDLE
    files = members(incremental=incremental)
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError(f"{path.name} has missing, unexpected or duplicate entries")
        for name, source in files.items():
            data = archive.read(name)
            if data != source.read_bytes():
                raise ValueError(f"Stale ZIP entry: {name}")
            if name == WORKFLOW:
                if not any(node["type"] == "YAWH3BridgeV18" for node in json.loads(data)["nodes"]):
                    raise ValueError("The workflow is missing the v0.18 bridge.")
            else:
                compile(data, name, "exec")


def build(path=None, *, incremental=False):
    if path is None:
        path = UPDATE if incremental else BUNDLE
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with ZipFile(staged, "w") as archive:
            for name, source in sorted(members(incremental=incremental).items()):
                entry = ZipInfo(name)  # Fixed timestamp, independent of checkout mtimes.
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, source.read_bytes(), compress_type=ZIP_DEFLATED)
        verify(staged, incremental=incremental)
        staged.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Rebuild and verify before replacing each ZIP")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Directory for both ZIPs")
    args = parser.parse_args()
    for bundle, incremental in ((BUNDLE, False), (UPDATE, True)):
        destination = args.output_dir / bundle.name
        action = build if args.build else verify
        action(destination, incremental=incremental)
        count = len(members(incremental=incremental))
        print(f"Verified {destination} ({count} files, {destination.stat().st_size:,} bytes)")
