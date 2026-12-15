"""Build the compact FL2VA workflow from the stock v0.17 graph. No ComfyUI required."""
import json
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "wan_h3_trajectory_v17" / "YAW_Wan22_to_H3_FL2VA_REF2VA_v0_17.json"
TARGET = HERE / "YAW_Wan22_to_H3_FL2VA_v0_18.json"

SHOT = (
    "SmoothMixRealism. Locked eye-level medium close two-shot in a packed Parisian brasserie at dinner. "
    "A woman with a copper bob and a red blouse on the left and a dark-haired man with a short beard and "
    "navy jacket on the right lean toward each other across a small table. Both faces are large and "
    "unobstructed in three-quarter view. They take turns talking, then smile. Behind them dozens of diners "
    "chat and eat at closely spaced tables as a waiter threads through the crowd. Warm globe lamps, "
    "brass rails, green banquettes and mirrored walls. One continuous shot."
)
PERFORMANCE = (
    'The woman leans in slightly and catches his eye. The woman asks, "How’s your mom?" '
    'The man gives a small nod. The man replies, "Good." The woman tilts her head. '
    'The woman asks, "And your dad?" Clear English dialogue over a steady low murmur of '
    'restaurant chatter, clinking glasses and cutlery.'
)

def build():
    w = json.loads(BASE.read_text(encoding="utf-8"))
    n = {node["id"]: node for node in w["nodes"]}
    sources = {(target, n[target]["inputs"][slot]["name"]): (source, port)
               for _, source, port, target, slot, _ in w["links"]}
    w.update(id="07d0c928-c04e-4931-8c1c-8cdb7866e918", revision=0, nodes=[], links=[], groups=[])
    w["extra"]["ds"] = {"scale": .58, "offset": [45, 55]}
    n[681] = {**deepcopy(n[149]), "id": 681, "title": "H3   /   FL2VA",
              "color": n[47]["color"], "bgcolor": n[47]["bgcolor"],
              "widgets_values": ["minimax_h3_fl2va_bf16.safetensors", "default"]}
    n[1374] = {**deepcopy(n[695]), "id": 1374, "title": "H3   /   Scene and action"}
    n[1375] = {**deepcopy(n[12]), "id": 1375, "title": "Wan   /   Draft seconds"}
    n[12]["title"] = "H3   /   Output seconds"
    n[28]["widgets_values"] = [SHOT]
    n[1374]["widgets_values"] = [SHOT]
    n[695]["widgets_values"] = [PERFORMANCE]
    n[47]["widgets_values"] = ["", 896, 512, 124]
    n[427]["widgets_values"] = [239474, "fixed"]
    n[578].update(inputs=[n[578]["inputs"][0]], title="H3   /   Steps and schedule")
    n[1370]["title"] = "H3   /   Solver"
    bridge = "YAWH3BridgeV18"
    sockets = [("positive", "CONDITIONING", 47, 0), ("av_latent", "LATENT", 47, 1),
               ("sigmas", "SIGMAS", 578, 0), ("sampler", "SAMPLER", 1370, 0),
               ("wan_images", "IMAGE", 737, 0)]
    n[1371].update(type=bridge, title="Wan → H3   /   FL2VA bridge   •   v0.18",
                   properties={"Node name for S&R": bridge},
                   inputs=[dict(name=k, type=t, link=None) for k, t, _, _ in sockets],
                   outputs=[dict(name=k, type=t, links=[], slot_index=j)
                            for j, (k, t) in enumerate([("positive", "CONDITIONING"), ("sampler", "SAMPLER")])],
                   widgets_values=["H3 pace", "Semantic only", "Semantic only", 0, False])
    for key, _, src, port in sockets:
        sources[1371, key] = src, port
    # No REF2VA trajectory or video rate conversion. Both images and Phase see the native decode.
    sources.update({(14, "values.a"): (1375, 0), (48, "values.a"): (1374, 0),
                    (1343, "noise"): (1337, 0), (737, "samples"): (17, 0),
                    (45, "image"): (737, 0), (46, "image"): (737, 0), (373, "images"): (737, 0),
                    (680, "conditioning"): (1371, 0), (431, "sampler"): (1371, 1),
                    (431, "latent_image"): (47, 1)})
    for i, label, fps in [(373, "Wan", 16), (448, "H3", 24)]:
        n[i]["inputs"] = [socket for socket in n[i]["inputs"] if socket["name"] != "filename_prefix"]
        n[i]["widgets_values"].update(filename_prefix=f"WanH3_v18/{label}", frame_rate=fps)
    n[373]["title"] = "Wan   /   Draft   •   16 fps"
    n[448]["title"] = "H3   /   Final with sound   •   24 fps"
    n[1372].update(title="Timing   /   Start here", widgets_values=[
        "H3 pace lets H3 time the action. The two durations can differ.\n\n"
        "Phase follows the draft early. Match both durations and aspect ratios. Use Euler with prefix 0. "
        "For res_multistep use prefix 4 and at least 7 total steps."])
    n[1373].update(title="Prompting   /   One shot", widgets_values=[
        "Describe the composition for Wan. Give H3 its own scene and a sequence of actions, "
        "voices and sounds. Write enough action for the whole shot.\n\n"
        "Semantic only keeps both pictures as visual context. Early 1 holds the pose for the first update."])
    placed = set()

    def group(title, x, y, width, height, color, columns):
        idx = len(w["groups"]) + 1
        w["groups"].append(dict(id=idx, title=f"{idx:02d}    /    {title}", bounding=[x, y, width, height],
                                color=color, font_size=25, flags={}))
        for dx, cw, items in columns:
            top = y + 92
            for node_id, h in items:
                assert node_id not in placed, node_id
                placed.add(node_id)
                node = n[node_id]
                node.update(pos=[x + dx, top], size=[cw, h])
                for port in node.get("outputs", []):
                    port["links"] = []
                top += h + 68
            assert top - 68 + 18 <= y + height, (idx, dx, top, height)

    blue, green, gold, slate = "#558cb8", "#4eaa95", "#d7ac53", "#8499ae"
    group("Wan → H3    •    v0.18     /     Shot and performance", 0, 0, 965, 1255, gold, [
        (25, 440, [(28, 310), (1375, 90), (1337, 90), (330, 155), (10, 70), (40, 70)]),
        (500, 440, [(1374, 310), (695, 191), (12, 90), (427, 90), (1373, 189)])])
    group("H3    /    Motion and sampling", 1000, 0, 495, 1255, green, [
        (25, 445, [(578, 135), (1370, 70), (1371, 290), (710, 135), (1372, 192)])])
    group("Compare    /    Native playback", 1530, 0, 1110, 1255, slate, [
        (25, 510, [(373, 1110)]), (575, 510, [(448, 1110)])])
    group("Wan    /    Text and schedule", 0, 1305, 505, 2125, blue, [
        (25, 455, [(106, 120), (351, 95), (352, 185), (14, 145), (1352, 105),
                   (1322, 205), (1364, 220), (41, 115), (16, 105), (117, 75)])])
    group("Wan    /    High noise", 540, 1305, 660, 2125, blue, [
        (25, 610, [(149, 100), (234, 100), (312, 185), (131, 100), (107, 95),
                   (1336, 115), (1339, 75), (1343, 235), (17, 120), (737, 75)])])
    group("Wan    /    Optional low step", 1235, 1305, 660, 2125, "#b68064", [
        (25, 610, [(150, 100), (233, 100), (313, 185), (132, 100), (108, 95),
                   (1346, 115), (1348, 75), (1360, 55), (1345, 235)])])
    group("H3    /    Input and output", 1930, 1305, 710, 2125, green, [
        (25, 660, [(681, 100), (716, 65), (682, 125), (674, 75), (673, 75),
                   (680, 95), (431, 215), (522, 75), (693, 75)])])
    group("FL2VA    /    Image pair, duration and prompt template", 0, 3480, 2640, 730, green, [
        (25, 500, [(45, 135), (46, 135)]), (570, 495, [(685, 145), (54, 145)]),
        (1110, 760, [(48, 530)]), (1920, 695, [(47, 420)])])

    # Rebuild both sides of the serialized sockets. Emit dependencies before consumers.
    emitted = set()

    def emit(i):
        if i in emitted:
            return
        assert i in placed, (i, n[i]["type"])
        node = n[i]
        for slot, socket in enumerate(node["inputs"]):
            key = i, socket["name"]
            if key not in sources:
                assert socket["link"] is None
                continue
            src, port = sources[key]
            emit(src)
            out = n[src]["outputs"][port]
            link = len(w["links"]) + 1
            out["links"].append(link)
            socket["link"] = link
            w["links"].append([link, src, port, i, slot, out["type"]])
        node["order"] = len(w["nodes"])
        w["nodes"].append(node)
        emitted.add(i)

    for k in (373, 448, 1372, 1373):
        emit(k)
    assert placed == emitted, placed - emitted
    w.update(last_node_id=max(placed), last_link_id=len(w["links"]))
    return w


if __name__ == "__main__":
    workflow = build()
    TARGET.write_text(json.dumps(workflow, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(TARGET.name, len(workflow["nodes"]), "nodes,", len(workflow["links"]), "links")
