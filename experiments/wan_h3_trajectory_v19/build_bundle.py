"""Verify both v0.19 ComfyUI ZIPs, or rebuild them with --build. Python stdlib only."""
import argparse
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "YAW_Wan_H3_FL2VA_v0_19.zip"
UPDATE = ROOT / "YAW_Wan_H3_FL2VA_v0_19_from_v0_18.zip"
PREVIOUS = ROOT.parent / "wan_h3_trajectory_v18" / "build_bundle.py"


def members(incremental=False):
    """Install the endpoint nodes and graphs alongside the v0.18 bridge."""
    files = {
        f"user/default/workflows/{path.name}": path
        for path in sorted(ROOT.glob("YAW_*.json"))
    }
    files["custom_nodes/yaw_wan_h3_trajectory_v19/__init__.py"] = ROOT / "yaw_wan_h3_trajectory_v19.py"
    if not incremental:
        # Reuse the v0.18 install paths without bundling its example graph.
        previous = run_path(str(PREVIOUS))["members"]()
        files.update((name, path) for name, path in previous.items() if name.startswith("custom_nodes/"))
    return files


def verify(path=None, *, incremental=False):
    if path is None:
        path = UPDATE if incremental else BUNDLE
    files = members(incremental=incremental)
    if sum(name.endswith(".json") for name in files) != 4:
        raise ValueError("Expected two endpoint workflows and two Wan-only comparison workflows.")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError(f"{path.name} has missing, unexpected or duplicate entries")
        for name, source in files.items():
            data = archive.read(name)
            if data != source.read_bytes():
                raise ValueError(f"Stale ZIP entry: {name}")
            if name.endswith(".json"):
                nodes = json.loads(data)["nodes"]
                if not any(node["type"].endswith("V19") for node in nodes):
                    raise ValueError(f"Missing v0.19 endpoint node in {name}")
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
