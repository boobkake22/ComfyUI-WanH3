"""Arrange the unchanged v0.18 graph by node provider for a live wiring review."""
import json
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "YAW_Wan22_to_H3_FL2VA_v0_18.json"
REVIEW = HERE / "YAW_Wan22_to_H3_FL2VA_v0_18_Wiring_Review.json"
CUSTOM = {41, 1371, 1352, 1322, 1364, 131, 132, 312, 313, 716, 710, 373, 448}


def build():
    graph = json.loads(SOURCE.read_text(encoding="utf-8"))
    graph.update(id="fe6f723e-488e-4c04-9927-7889474eac9d", revision=0, groups=[])
    graph["extra"]["ds"] = {"scale": .65, "offset": [16, 52]}
    nodes = {n["id"]: n for n in graph["nodes"]}
    positions = {}

    def block(title, color, x, y, height, columns):
        left = x + 25
        index = len(graph["groups"]) + 1
        for width, stack in columns:
            top = y + 95
            for item in stack:
                i, h = item if isinstance(item, tuple) else (item, nodes[item]["size"][1])
                assert i not in positions
                positions[i] = index
                nodes[i].update(pos=[left, top], size=[width, h])
                top += h + 70
            assert top - 70 + 20 <= y + height, (title, top-y-50, height)
            left += width + 45
        end = left - 20
        graph["groups"].append(dict(id=index, title=title, color=color,
                                    bounding=[x, y, end-x, height], font_size=25, flags={}))
        return end + 42

    def note(i, title, body):
        if i not in nodes:
            n = deepcopy(nodes[1372])
            n.update(id=i, order=len(graph["nodes"]))
            graph["nodes"].append(n)
            nodes[i] = n
        nodes[i].update(title=title, widgets_values=[body], color="#29333e", bgcolor="#374451")

    note(1372, "01    /    The last high-noise pass",
         "Follow the high schedule from Sigma Breakout to this node, then down to Wan’s high sampler.\n\n"
         "The switch in the shot controls adds one late high-noise evaluation. The optional low step "
         "uses a separate sampler. Decode the clean estimate from the chosen pass.")
    note(1373, "02    /    How H3 uses the draft",
         "The bridge sits between H3 Image to Video and the H3 guider and sampler. Both ends keep "
         "visual context. Semantic only removes the matching image latent.\n\n"
         "H3 pace leaves timing to H3. Phase reads the 16 fps draft and nudges early video updates. "
         "Match durations and aspect ratios for Phase.")
    note(1410, "Switches   /   Working graph",
         "Both gold nodes are wired. The other extensions sit beside them. Edit the shot below. "
         "The saved workflow opens at five seconds. Queue it for a normal render.")
    note(1411, "Schedule   /   Shared handoff",
         "The high and low schedules share a boundary. The high path uses the gold Wan node. "
         "The optional low sampler takes the first low interval without adding fresh noise.")
    note(1412, "H3   /   Solver choice",
         "Use Euler and prefix 0 for the eight-step starting point. For Phase with res_multistep, "
         "use prefix 4 and leave at least three steps for the selected solver.")
    for i in (41, 1371):
        nodes[i].update(color="#514025", bgcolor="#695332")
    nodes[41]["title"] = "01   /   Wan   •   Late high evaluation"
    nodes[1371]["title"] = "02   /   H3   •   FL2VA Bridge v0.18"
    x = block("Sampling Planner    /    Wan schedules", "#649fd1", 0, 0, 1020,
              [(495, [1352, 1322, 1364, (1411, 150)])])
    x = block("YAW    /    The two custom processing stages    •    v0.18", "#e3b85c", x, 0, 1020,
              [(495, [(41, 145), (1372, 285), (1410, 211)]),
               (500, [(1371, 325), (1373, 250), (1412, 160)])])
    x = block("KJNodes    /    Wan experts", "#76b9b1", x, 0, 1020,
              [(440, [131, 312, 132, 313])])
    x = block("H3 Turbo and KJNodes    /    H3 model", "#ab90cc", x, 0, 1020,
              [(510, [710, 716])])
    block("Video Helper Suite    /    Silent draft and final output", "#7aa894", x, 0, 1650,
          [(510, [(373, 1490)]), (510, [(448, 1490)])])
    x = block("Shot controls    /    Wan and H3 prompts, clocks, seeds and steps", "#839bb0", 0, 1075, 1090,
              [(485, [28, 1375, 1337, 40, 10]), (485, [1374, (695, 245), 12, 427]),
               (490, [330, 578, 1370, 14, 685])])
    x = block("FL2VA    /    Endpoints, text and joint latent", "#619c91", x, 1075, 1090,
              [(465, [45, 46, 47]), (550, [54, 48])])
    x = block("Wan    /    Text and decode", "#5788ad", 0, 2220, 1490,
              [(475, [106, 351, 352, 117, 17, 737])])
    x = block("Wan    /    High noise", "#5788ad", x, 2220, 1490,
              [(605, [149, 107, 234, 1336, 1339, 1343])])
    x = block("Wan    /    Optional low step", "#ad775f", x, 2220, 1490,
              [(605, [150, 108, 233, 1346, 1348, 1360, 16, 1345])])
    block("H3    /    Model, sampling and decode", "#619c91", x, 2220, 1490,
          [(535, [681, 682, 674, 673]), (455, [680, 431, 522, 693])])
    graph["last_node_id"] = max(nodes)
    assert set(nodes) == set(positions)
    assert {i for i, g in positions.items() if g <= 5 and nodes[i]["type"] != "Note"} == CUSTOM
    return graph


if __name__ == "__main__":
    REVIEW.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(REVIEW.name)
