"""Generate the v0.19 FL2VA graphs and their Wan-only controls with the same wiring."""
import json
from copy import deepcopy
from pathlib import Path
from uuid import UUID, uuid5

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "wan_h3_trajectory_v18" / "YAW_Wan22_to_H3_FL2VA_v0_18.json"
ROWS = [
    ("01_draft", "High estimate", "High estimate"),
    ("02_one_low", "One low step", "One low step"),
    ("03_windows", "Finished windows", "Finished window"),
    ("04_full", "Full Wan", "Full Wan"),
    ("05_decode", "Full Wan cropped before decode", "Finished window"),
]


def filename(mixed=False, compare=False):
    name = "YAW_Wan22_Endpoint_Comparison" if compare else "YAW_Wan22_to_H3_FL2VA"
    return name + "_v0_19" + ("_BaseLow" if mixed else "") + ".json"


def build(mixed=False, compare=False):
    w = json.loads(BASE.read_text(encoding="utf-8"))
    n = {node["id"]: node for node in w["nodes"]}
    links = {(dst, n[dst]["inputs"][slot]["name"]): (src, port)
             for _, src, port, dst, slot, _ in w["links"]}
    w.update(id=str(uuid5(UUID(w["id"]), filename(mixed, compare))), revision=0, nodes=[], links=[], groups=[])
    w["extra"]["ds"] = {"scale": .58 if compare else .52, "offset": [55, 65]}
    profile = "BaseLow" if mixed else "Lightx2v"
    label = "Lightx2v high  ·  Base low" if mixed else "Lightx2v high + low"
    out_dir = f"WanH3_v19/{profile}"
    if mixed:
        # The schedule alone cannot detach LoRA or NAG. Use the base model after planner shift.
        n[1322]["widgets_values"][1] = "High only"
        links[1346, "model"] = (108, 0)
        n[1346].update(widgets_values=[3.5], title="Base low   /   CFG 3.5")
    n[1322]["title"] = "Schedule   /   " + label
    n[1352]["title"] = "Wan   /   Accelerated and base step budgets"
    n[1343]["title"] = "High   /   State for low, estimate for preview"
    n[737]["title"] = "High estimate   /   Entire draft"
    links[737, "samples"] = (1343, 1)
    n[1380] = dict(deepcopy(n[1375]), id=1380, title="Wan   /   Latent groups per end", widgets_values=[4, "fixed"])

    def new(i, kind, title, inputs, outputs, widgets, style=1345):
        n[i] = dict(id=i, type=kind, title=title, flags={}, order=0, mode=0,
                    properties={"Node name for S&R": kind}, widgets_values=widgets,
                    inputs=[dict(name=k, type=t, link=None) for k, t in inputs],
                    outputs=[dict(name=k, type=t, links=[], slot_index=j)
                             for j, (k, t) in enumerate(outputs)],
                    color=n[style]["color"], bgcolor=n[style]["bgcolor"])

    def windows(i, source, title):
        new(i, "YAWWanEndpointWindowsV19", title, [("video", "LATENT"), ("groups", "INT")],
            [("opening", "LATENT"), ("closing", "LATENT")], [4])
        n[i]["inputs"][1]["widget"] = {"name": "groups"}
        links[i, "video"], links[i, "groups"] = (source, 0), (1380, 0)

    def continuation(i, title, source):
        n[i] = dict(deepcopy(n[1345]), id=i, title=title)
        for key in ("noise", "guider", "sampler"):
            links[i, key] = links[1345, key]
        links[i, "sigmas"], links[i, "latent_image"] = (1364, 1), source

    def decode(i, title, source, port=0):
        n[i] = dict(deepcopy(n[737]), id=i, title=title)
        links[i, "samples"], links[i, "vae"] = (source, port), (117, 0)

    windows(1381, 1343, "Crop   /   Noisy handoff")
    continuation(1382, "Opening   /   Finish to zero", (1381, 0))
    continuation(1383, "Closing   /   Finish to zero", (1381, 1))
    continuation(1384, "Control   /   Finish entire clip", (1343, 0))
    decode(1385, "Opening   /   Decode window", 1382)
    decode(1386, "Closing   /   Decode window", 1383)
    decode(1387, "One low step   /   Estimate", 1345, 1)
    decode(1388, "Full Wan   /   Decode all", 1384)
    if compare:
        windows(1390, 1384, "Crop   /   Already finished control")
        decode(1391, "VAE check   /   Opening", 1390)
        decode(1392, "VAE check   /   Closing", 1390, 1)

    def pair(i, title, mode, control=False):
        feeds = dict(draft=737, one_step=1387, opening=1385, closing=1386, full=1388)
        if control:
            feeds.update(opening=1391, closing=1392)
        new(i, "YAWWanEndpointPairV19", title, [(k, "IMAGE") for k in feeds],
            [(k, "IMAGE") for k in ("first_frame", "last_frame", "pair")], [mode, mode], 1372)
        for socket in n[i]["inputs"]:
            socket["shape"] = 7
        for key, source in feeds.items():
            links[i, key] = (source, 0)

    sinks = []
    if compare:
        for j, (key, title, mode) in enumerate(ROWS):
            pair(1400+j, f"{j+1}   /   {title}", mode, j == 4)
            new(1410+j, "SaveImage", title + "   /   First and last", [("images", "IMAGE")], [("images", "IMAGE")],
                [f"{out_dir}/Compare/{key}"], 1371)
            links[1410+j, "images"] = (1400+j, 2)
            sinks.append(1410+j)
        n[1372].update(title="Compare the first and last images", widgets_values=[
            "Each row saves the opening first, then the closing image. All five rows share the same Wan high pass. "
            "Compare 3 with 4 for the total change, 4 with 5 for the decoder alone and 3 with 5 for sampling context. "
            "The full-clip controls add time here. H3 is absent."])
    else:
        pair(1400, "Wan   /   First and last image sources", "Finished window")
        new(1410, "PreviewImage", "Images sent to FL2VA", [("images", "IMAGE")], [("images", "IMAGE")], [], 1371)
        links[1410, "images"] = (1400, 2)
        links[47, "first_frame"], links[47, "last_frame"] = (1400, 0), (1400, 1)
        for i, name in ((373, "Wan_draft"), (448, "H3")):
            n[i]["widgets_values"]["filename_prefix"] = f"{out_dir}/{name}"
        n[373]["title"] = "Wan   /   High estimate   •   16 fps"
        n[1373].update(title="Endpoints   /   Independent choices", widgets_values=[
            "Finished window runs low only near the chosen end. One low step and Full Wan process the entire clip. "
            "High estimate uses the draft.\n\nPhase and the 16 fps preview always use the high estimate. "
            "Set image strength separately on the bridge."])
        sinks += [373, 1410, 448, 1373]
    sinks.append(1372)

    # Keep the prompt, selectors and previews above the model wiring.
    placed = set()
    gold, blue, copper, green, slate = "#d7ac53", "#558cb8", "#b68064", "#4eaa95", "#8499ae"

    def group(title, x, y, width, height, color, *columns):
        idx = len(w["groups"]) + 1
        w["groups"].append(dict(id=idx, title=f"{idx:02d}    /    {title}", bounding=[x, y, width, height],
                                color=color, font_size=25, flags={}))
        for dx, cw, entries in columns:
            top = y + 92
            for i, h in entries:
                assert i not in placed, i
                placed.add(i)
                n[i].update(pos=[x+dx, top], size=[cw, h])
                for out in n[i]["outputs"]:
                    out["links"] = []
                top += h + 68
            assert top - 68 + 18 <= y + height, (title, i, top - 68 + 18 - y)

    wan = [(28, 282), (1375, 90), (1337, 90), (330, 155), (40, 70), (1380, 90)]
    if compare:
        group("Wan only    /    v0.19", 0, 0, 550, 1580, gold, (25, 500, wan + [(1372, 215)]))
        group("Controls    /    " + label, 590, 0, 1010, 1580, copper,
              (25, 440, [(1400+j, 218) for j in range(5)]),
              (500, 485, [(1410+j, 218) for j in range(5)]))
        group("Low    /    Shared schedule", 1640, 0, 600, 1580, copper,
              (25, 550, [(1352, 105), (1322, 205), (1364, 220), (41, 115), (16, 105),
                         (1390, 100), (1391, 68), (1392, 68)]))
    else:
        group("Wan → H3    /    v0.19    •    " + label, 0, 0, 965, 1255, gold,
              (25, 440, wan), (500, 440, [(1374, 310), (695, 191), (12, 90), (427, 90), (1373, 189)]))
        group("Wan    /    Image pair", 1000, 0, 495, 1255, gold,
              (25, 445, [(1400, 245), (1410, 520), (1372, 215)]))
        group("H3    /    Motion and sampling", 1530, 0, 495, 1255, green,
              (25, 445, [(578, 135), (1370, 70), (1371, 290), (710, 135)]))
        group("Compare    /    Native playback", 2060, 0, 1110, 1255, slate,
              (25, 510, [(373, 1110)]), (575, 510, [(448, 1110)]))
        group("H3    /    Input and output", 2510, 1305, 660, 2125, green,
              (25, 610, [(681, 100), (716, 65), (682, 125), (674, 75), (673, 75),
                         (680, 95), (431, 215), (522, 75), (693, 75)]))
        group("FL2VA    /    Duration, template and images", 0, 3480, 2410, 730, green,
              (25, 480, [(685, 145), (54, 145)]), (555, 870, [(48, 530)]), (1480, 895, [(47, 420)]))

    y = 1630 if compare else 1305
    schedule = [] if compare else [(1352, 105), (1322, 205), (1364, 220), (41, 115), (16, 105)]
    group("Wan    /    Text and setup", 0, y, 505, 2125, blue,
          (25, 455, [(106, 120), (351, 95), (352, 185), (14, 145), *schedule, (117, 75)]))
    group("Wan    /    High noise", 540, y, 640, 2125, blue,
          (25, 590, [(149, 100), (131, 100), (107, 95), (234, 100), (312, 185), (1336, 115),
                     (1339, 75), (1343, 235), (737, 75)]))
    patches = [] if mixed else [(233, 100), (313, 185)]
    group("Wan    /    Low expert", 1215, y, 640, 2125, copper,
          (25, 590, [(150, 100), (132, 100), (108, 95), *patches, (1346, 115), (1348, 75),
                     (1360, 55), (1345, 215), (1387, 75)]))
    group("Wan    /    Windows and full control", 1890, y, 585, 2125, copper,
          (25, 535, [(1381, 115), (1382, 215), (1385, 75), (1383, 215), (1386, 75), (1384, 215), (1388, 75)]))

    emitted = set()

    def emit(i):
        if i in emitted:
            return
        assert i in placed, (i, n[i]["type"])
        node = n[i]
        for slot, socket in enumerate(node["inputs"]):
            key = (i, socket["name"])
            if key not in links:
                assert socket["link"] is None
                continue
            src, port = links[key]
            emit(src)
            out = n[src]["outputs"][port]
            lid = len(w["links"]) + 1
            out["links"].append(lid)
            socket["link"] = lid
            w["links"].append([lid, src, port, i, slot, out["type"]])
        node["order"] = len(w["nodes"])
        w["nodes"].append(node)
        emitted.add(i)

    for i in sinks:
        emit(i)
    assert placed == emitted, placed - emitted
    w.update(last_node_id=max(placed), last_link_id=len(w["links"]))
    return w


if __name__ == "__main__":
    for mixed in (False, True):
        for compare in (False, True):
            target = HERE / filename(mixed, compare)
            graph = build(mixed, compare)
            target.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(target.name, len(graph["nodes"]), "nodes,", len(graph["links"]), "links")
