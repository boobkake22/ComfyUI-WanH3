"""Exercise a fresh install in a temporary ComfyUI tree, without a GPU or a server."""
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

if __package__:
    from . import build_bundle as bundle
else:
    import build_bundle as bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / bundle.BUNDLE.name
        bundle.build(self.path)

    def test_reproducible_and_no_extra_files(self):
        expected = self.path.read_bytes()
        bundle.build(self.path)
        self.assertEqual(self.path.read_bytes(), expected)
        with ZipFile(self.path, "a") as archive:
            self.assertEqual([p for p in archive.namelist() if p.endswith(".json")], [bundle.WORKFLOW])
            archive.writestr("custom_nodes/unrelated.py", b"")
        with self.assertRaises(ValueError):
            bundle.verify(self.path)

    def test_preserves_all_v16_node_files(self):
        prior = bundle.ROOT.parent / "wan_h3_trajectory_v16" / "build_bundle.py"
        spec = importlib.util.spec_from_file_location("_v16_bundle", prior)
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        shared = {k: f for k, f in previous.members().items() if k.startswith("custom_nodes/")}
        with ZipFile(self.path) as archive:
            self.assertEqual(set(archive.namelist()) - set(shared), {
                bundle.WORKFLOW, "custom_nodes/yaw_wan_h3_trajectory_v17/__init__.py"
            })
            for name, f in shared.items():
                self.assertEqual(archive.read(name), f.read_bytes(), name)

    def load_nodes(self):
        classes = {}
        for entry in sorted((self.root / "custom_nodes").iterdir()):
            path = entry / "__init__.py" if entry.is_dir() else entry
            name = entry.stem
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            if name in sys.modules:
                self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
            else:
                self.addCleanup(sys.modules.pop, name, None)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            nodes = mod.NODE_CLASS_MAPPINGS
            self.assertFalse(classes.keys() & nodes.keys(), name)
            if name == "yaw_wan_h3_trajectory_v16":
                self.assertEqual(set(nodes), {"YAWH3SamplingV16", "YAWH3GuidanceV16", "YAWH3TrialNamesV16"})
                self.assertEqual(set(nodes), set(mod.NODE_DISPLAY_NAME_MAPPINGS))
            if name == "yaw_wan_h3_trajectory_v17":
                self.assertEqual(set(nodes), {"YAWH3EndpointsV17"})
                self.assertEqual(set(nodes), set(mod.NODE_DISPLAY_NAME_MAPPINGS))
            classes.update(nodes)
        return classes

    def test_installed_graph_matches_node_contracts(self):
        with ZipFile(self.path) as archive:
            archive.extractall(self.root)
        nodes = self.load_nodes()
        graph = json.loads((self.root / bundle.WORKFLOW).read_bytes())
        used = {n["type"] for n in graph["nodes"] if n["type"].startswith("YAW")}
        self.assertTrue({"YAWH3SamplingV16", "YAWH3GuidanceV16", "YAWH3TrialNamesV16", "YAWH3MotionV15"} <= used)
        self.assertIn("YAWH3EndpointsV17", used)
        self.assertNotIn("YAWH3EndpointsV9", used)
        self.assertFalse(used - nodes.keys())
        for node in graph["nodes"]:
            if node["type"] not in used:
                continue
            with self.subTest(node=node["id"], kind=node["type"]):
                cls = nodes[node["type"]]
                inputs = cls.INPUT_TYPES()["required"]
                instance = cls()
                for method in (cls.FUNCTION, "check_lazy_status"):
                    if method == cls.FUNCTION or hasattr(instance, method):
                        params = inspect.signature(getattr(instance, method)).parameters
                        self.assertEqual(list(params), list(inputs))
                linked_widgets = {p["name"] for p in node["inputs"] if "widget" in p}
                sockets, widgets = [], []
                for name, field in inputs.items():
                    kind = field[0]
                    force = len(field) > 1 and field[1].get("forceInput")
                    widget = isinstance(kind, list) or kind in ("BOOLEAN", "INT", "FLOAT", "STRING")
                    if not widget or force or name in linked_widgets:
                        sockets.append((name, kind))
                    if widget and not force:
                        widgets.append(name)
                self.assertEqual([(p["name"], p["type"]) for p in node["inputs"]], sockets)
                self.assertEqual(len(node.get("widgets_values", [])), len(widgets), widgets)
                names = getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES)
                self.assertEqual([(p["name"], p["type"]) for p in node["outputs"]],
                                 list(zip(names, cls.RETURN_TYPES)))


if __name__ == "__main__":
    unittest.main()
