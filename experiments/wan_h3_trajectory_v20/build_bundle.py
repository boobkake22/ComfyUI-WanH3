"""Build or verify both v0.20 install archives offline (standard library only)."""
import argparse
import json
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
PACKAGE = "custom_nodes/yaw_wan_h3_trajectory_v20"
GRAPH = "YAW_Wan22_to_H3_FL2VA_v0_20_Sample.json"
BASE_GRAPH = "YAW_Wan22_to_H3_FL2VA_v0_20_Sample_Base.json"
BUNDLE = ROOT / "YAW_Wan_H3_FL2VA_v0_20.zip"
UPDATE = ROOT / "YAW_Wan_H3_FL2VA_v0_20_from_v0_19.zip"
PREVIOUS = ROOT.parent / "wan_h3_trajectory_v19" / "build_bundle.py"


def members(incremental=False):
    entries = {
        f"{PACKAGE}/__init__.py": ROOT / "yaw_wan_h3_trajectory_v20.py",
        f"{PACKAGE}/web/guidance.js": ROOT / "web/guidance.js",
        f"user/default/workflows/{GRAPH}": ROOT / GRAPH,
        f"user/default/workflows/{BASE_GRAPH}": ROOT / BASE_GRAPH,
    }
    if not incremental:
        # Only the two bridge nodes register with ComfyUI. The sample has the
        # late high evaluation in ManualSigmas, so v0.3 is unnecessary.
        for path, source in run_path(str(PREVIOUS))["members"]().items():
            if path.startswith("custom_nodes/") and not path.endswith("yaw_wan_h3_trajectory_v03.py"):
                name = path.removeprefix("custom_nodes/")
                entries[f"{PACKAGE}/engine/{name}"] = source
    return entries


def verify(path=None, *, incremental=False):
    path = path or (UPDATE if incremental else BUNDLE)
    entries = members(incremental)
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(entries):
            raise ValueError("Missing, unexpected or duplicate ZIP entries.")
        for name, source in entries.items():
            data = archive.read(name)
            if data != source.read_bytes():
                raise ValueError(f"Stale entry {name}")
            if name.endswith(".py"):
                compile(data, name, "exec")
            if name.endswith(".json"):
                nodes = json.loads(data)["nodes"]
                types = [n["type"] for n in nodes]
                for node in nodes:
                    if (node["type"] != "Note" and not node["type"].endswith("V20")
                            and node["properties"].get("cnr_id") != "comfy-core"):
                        raise ValueError(f"Unexpected dependency in the sample: {node['type']}")
                v20 = [t for t in types if t.endswith("V20")]
                if sorted(v20) != ["YAWH3WanGuidanceV20", "YAWWanReferencePreparationV20"]:
                    raise ValueError("Expected one pair of v0.20 nodes.")


def build(path=None, *, incremental=False):
    path = path or (UPDATE if incremental else BUNDLE)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        with ZipFile(staged, "w") as archive:
            for name, source in sorted(members(incremental).items()):
                entry = ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, source.read_bytes(), compress_type=ZIP_DEFLATED)
        verify(staged, incremental=incremental)
        staged.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="Regenerate both archives before verification.")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()
    for filename, small in ((BUNDLE, False), (UPDATE, True)):
        destination = args.output_dir / filename.name
        (build if args.build else verify)(destination, incremental=small)
        print(f"Verified {destination.name} ({len(members(small))} files)")
