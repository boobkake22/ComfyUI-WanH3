"""Build the portable v0.20 examples and the two optional accelerated graphs."""
from copy import deepcopy
import json
from pathlib import Path
from uuid import UUID, uuid5

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "wan_h3_trajectory_v19" / "YAW_Wan22_to_H3_FL2VA_v0_19.json"
WORKFLOW = ROOT / "YAW_Wan22_to_H3_FL2VA_v0_20_CoreSchedule.json"
PLANNER_WORKFLOW = ROOT / "YAW_Wan22_to_H3_FL2VA_v0_20.json"
SAMPLE = ROOT / "YAW_Wan22_to_H3_FL2VA_v0_20_Sample.json"
BASE_SAMPLE = ROOT / "YAW_Wan22_to_H3_FL2VA_v0_20_Sample_Base.json"
REF = "YAW_WAN_REFERENCES_V20"

# Wan T2V base experts, shift 12, 30 simple intervals plus the late high
# evaluation at .876. The first low sigma is shared by both sides of the cut.
BASE_CURVE = ("1, 0.9971642, 0.9941458, 0.99082565, 0.98737776, 0.9836839, 0.97959185, "
              "0.97530997, 0.9706855, 0.9655172, 0.96005756, 0.9541008, 0.9473684, "
              "0.9401686, 0.93220836, 0.9230769, 0.9131498, 0.9019744, 0.8888889, "
              "0.876, 0.87433, 0.8575097, 0.8372093, 0.8138177, 0.7856744, 0.75, "
              "0.70638, 0.6499596, 0.5714286, 0.46286702, 0.29694322, 0")

# Exact Simple/Balanced schedules used in C4/C5 and v0.19 B/A. Both five-step
# drafts have their own handoff. Each list includes the extra .876 evaluation.
PROFILES = (
    dict(label="Base Wan", curve=BASE_CURVE, split=20, shift=12.0,
         high_cfg=3.5, low_cfg=3.5, high_lora=0.0, low_lora=0.0),
    dict(label="Lightx2v high only", split=5, shift=8.0,
         high_cfg=1.0, low_cfg=3.5, high_lora=1.0, low_lora=0.0,
         curve="1, 0.9812521, 0.95662785, 0.9231507, 0.876, 0.87499994, 0.859611, "
               "0.8423417, 0.82283396, 0.8004019, 0.77425104, 0.74446064, 0.70943034, "
               "0.66765094, 0.6158525, 0.55202067, 0.47153506, 0.3657435, 0.22021496, 0"),
    dict(label="Lightx2v both", split=5, shift=8.0,
         high_cfg=1.0, low_cfg=1.0, high_lora=1.0, low_lora=1.35,
         curve="1, 0.9797316, 0.95253956, 0.9144684, 0.876, 0.8573569, 0.7621586, 0.57171416, 0"),
)
# Node title and body colors follow the processing stage across group boundaries.
WAN_DRAFT = ("#243c50", "#304e64")
WAN_FINISH = ("#50372c", "#674737")
H3 = ("#23443d", "#30574d")
NEUTRAL_FRAME = "#888888"
CONTROLS_FRAME = "#d7ac53"
STAGE_FRAMES = {WAN_DRAFT: "#558cb8", WAN_FINISH: "#bd805e", H3: "#4eaa95"}


def build(*, planner=False, sample=False, base_only=False):
    if base_only and not sample:
        raise ValueError("Base only is a portable sample variant.")
    selectable = sample and not base_only
    if sample and planner:
        raise ValueError("The portable sample uses only core scheduling nodes.")
    w = json.loads(BASE.read_text(encoding="utf-8"))
    n = {node["id"]: node for node in w["nodes"]}
    links = {(dst, n[dst]["inputs"][slot]["name"]): (src, port)
             for _, src, port, dst, slot, _ in w["links"]}
    target = BASE_SAMPLE if base_only else SAMPLE if sample else PLANNER_WORKFLOW if planner else WORKFLOW
    w.update(id=str(uuid5(UUID(w["id"]), target.name)), revision=0, nodes=[], links=[], groups=[])
    w["extra"]["ds"] = {"scale": .62, "offset": [45, 60]}

    def replace(i, kind, title, sources, outputs, settings):
        for key in list(links):
            if key[0] == i:
                del links[key]
        inputs = []
        for name, src, port in sources:
            inputs.append(dict(name=name, type=n[src]["outputs"][port]["type"], link=None))
            links[i, name] = src, port
        n[i].update(type=kind, title=title, properties={"Node name for S&R": kind},
                    inputs=inputs, widgets_values=settings,
                    outputs=[dict(name=k, type=t, links=[], slot_index=j)
                             for j, (k, t) in enumerate(outputs)])

    if not planner:
        # This exact profile uses the original ComfyUI Simple curve. Both experts
        # share one shift. The schedule only needs the shifted high model so the
        # low guider can stay lazy when both ends use the high estimate.
        replace(1352, "PrimitiveFloat", "Wan   /   Shared model shift", [],
                [("FLOAT", "FLOAT")], [8.0])
        for i, role in ((107, "High"), (108, "Low")):
            n[i]["title"] = role + "   /   Shared shift"
            links[i, "shift"] = (1352, 0)
        replace(1322, "BasicScheduler", "Wan   /   Simple schedule", [("model", 107, 0)],
                [("SIGMAS", "SIGMAS")], ["simple", 7, 1.0])
        replace(1364, "SplitSigmas", "Wan   /   Split after four high steps", [("sigmas", 1322, 0)],
                [("high_sigmas", "SIGMAS"), ("low_sigmas", "SIGMAS")], [4])
        for i in (1352, 1322, 1364):
            n[i]["properties"].update(cnr_id="comfy-core", ver=n[578]["properties"]["ver"])
        n[1422] = dict(deepcopy(n[1372]), id=1422, title="Wan   /   Manual split",
                       widgets_values=["Lightx2v on both experts uses shift 8, seven simple steps and "
                                       "a split at four. Late high adds one evaluation. If you change "
                                       "the schedule or shift, review the split too."])

    # Preserve caching of the high sampler and independent 16 fps preview.
    # Keep its existing late-evaluation switch inside the schedule group.
    del links[41, "enabled"]
    n[41]["inputs"] = n[41]["inputs"][:1]
    n[41]["title"] = "Late high evaluation   /   Preserve handoff"
    replace(1400, "YAWWanReferencePreparationV20", "WanH3 Reference Preparation",
            [("handoff", 1343, 0), ("draft", 737, 0), ("vae", 117, 0), ("low_guider", 1346, 0),
             ("low_sampler", 1348, 0), ("low_sigmas", 1364, 1)],
            [("references", REF), ("prepared_pair", "IMAGE"), ("finish_report", "STRING")],
            ["Finished window", "One low step"])
    n[1446] = dict(deepcopy(n[1410]), id=1446)
    replace(1446, "PreviewAny", "Wan   /   Low sampling on the last run", [("source", 1400, 2)],
            [("STRING", "STRING")], [])
    n[1446]["properties"].update(cnr_id="comfy-core", ver=n[578]["properties"]["ver"])
    n[1446]["inputs"][0]["type"] = "*"
    links[1410, "images"] = (1400, 1)
    n[1410]["title"] = "Wan   /   Prepared opening and closing"

    # The native H3 image encoder runs inside Guidance, *after* it knows which
    # of these pictures H3 should see. That also determines the picture numbers.
    for i, label, value in ((1420, "Width", 896), (1421, "Height", 512)):
        n[i] = dict(deepcopy(n[12]), id=i, title="H3   /   " + label, widgets_values=[value, "fixed"])
    replace(1371, "YAWH3WanGuidanceV20", "WanH3 Wan Guidance",
            [("references", 1400, 0), ("clip", 682, 0), ("vae", 674, 0), ("prompt", 48, 0),
             ("width", 1420, 0), ("height", 1421, 0), ("length", 685, 1),
             ("sigmas", 578, 0), ("sampler", 1370, 0)],
            [("positive", "CONDITIONING"), ("av_latent", "LATENT"),
             ("sampler", "SAMPLER"), ("effective_settings", "STRING")],
            ["Semantic only", "Semantic only", "H3 pace"])
    links[431, "latent_image"] = (1371, 1)
    links[431, "sampler"] = (1371, 2)
    del links[48, "values.c"]
    n[48]["inputs"] = n[48]["inputs"][:3]
    n[48]["inputs"][2]["link"] = None
    n[48]["title"] = "H3   /   Prompt body   ·   Picture timing added automatically"
    body = n[48]["widgets_values"][0].split("\n\n", 1)[1]
    n[48]["widgets_values"] = [body.replace("Move continuously from the first pose to the last.",
                                            "Keep the shot continuous.")]
    for i, name in ((373, "Wan_draft"), (448, "H3")):
        n[i]["widgets_values"]["filename_prefix"] = f"WanH3_v20/{name}"
    n[1372].update(title="How much should Wan finish?")
    n[1373].update(title="Only finished windows can anchor", widgets_values=[
        "No reference omits that image. Semantic only lets H3 interpret it. Partial anchors the first interval. "
        "Native anchors throughout.\n\nUnfinished images fall back to Semantic only if you ask for an anchor. "
        "The other end stays independent.\n\nH3 pace allows different durations. Phase follows Wan motion early. "
        "Match the durations and aspect ratios for Phase and use Euler."])

    if sample:
        # H3 stays on the base model. The second example omits the optional
        # LoRA loaders entirely for installs without any Lightx2v weights.
        w["extra"] = {k: v for k, v in w["extra"].items() if not k.startswith("VHS_")}
        n[1410]["properties"].update(cnr_id="comfy-core", ver=n[578]["properties"]["ver"])
        base = PROFILES[0]
        n[1352]["widgets_values"] = [base["shift"]]
        for shift, loader, guider, lora in ((107, 149, 1336, 234), (108, 150, 1346, 233)):
            links[shift, "model"] = (loader, 0)
            n[shift]["widgets_values"] = [base["shift"]]
            links[guider, "model"] = (shift, 0)
            n[guider]["widgets_values"] = [base["high_cfg" if guider == 1336 else "low_cfg"]]
            if selectable:
                links[lora, "model"] = (shift, 0)
                n[lora]["title"] = ("High" if lora == 234 else "Low") + "   /   Wan T2V Lightx2v"
                links[guider, "model"] = (lora, 0)
        replace(1322, "ManualSigmas", "Base Wan   /   20 high + 11 low",
                [], [("SIGMAS", "SIGMAS")], [base["curve"]])
        n[1322]["properties"].update(cnr_id="comfy-core", ver=n[578]["properties"]["ver"])
        n[1364].update(title="Wan   /   Split at the expert handoff", widgets_values=[base["split"]])
        links[1343, "sigmas"] = (1364, 0)
        n[1422].update(title="Base Wan   /   No LoRA required", widgets_values=[
            "This copy uses the base experts at shift 12 and CFG 3.5. The curve includes late high. "
            "Split at 20 to leave 11 low intervals. To use Lightx2v, open the Sample workflow with a schedule selector."])
        if selectable:
            # Only stock ComfyUI nodes. CustomCombo emits its selected index.
            # Both the curve and all scalar values follow that same index.
            options = [f"{p['label']} · {p['split']} high / {len(p['curve'].split(','))-1-p['split']} low"
                       for p in PROFILES]
            n[1450] = dict(deepcopy(n[1322]), id=1450)
            replace(1450, "CustomCombo", "Wan   /   Choose schedule", [],
                    [("STRING", "STRING"), ("INDEX", "INT")], [options[0], 0, *options, ""])
            n[1422].update(title="Select the first field above", widgets_values=[
                "Use choice to set the curve, split, shift, CFG and Lightx2v strengths. "
                "Leave the option names in order. Low counts are per finished window.\n\n"
                "Select the Wan T2V Lightx2v file in both loaders. Without that file, open Sample_Base."])
            for i, profile in zip((1451, 1452), PROFILES[1:]):
                n[i] = dict(deepcopy(n[1322]), id=i, title=options[i-1450], widgets_values=[profile["curve"]])

            def linked_widget(i, name, src, port=0):
                n[i]["inputs"].append(dict(name=name, type=n[src]["outputs"][port]["type"],
                                          widget={"name": name}, link=None))
                links[i, name] = (src, port)

            # Reuse the existing math node's dynamic input format. Emit the
            # expressions from the profile data, including the two CFG levels.
            for i, key, title in (
                (1352, "shift", "Shared shift"), (1455, "split", "High step count"),
                (1456, "high_lora", "High Lightx2v strength"), (1457, "low_lora", "Low Lightx2v strength"),
                (1458, "high_cfg", "High CFG"), (1459, "low_cfg", "Low CFG"),
            ):
                a, b, c = (p[key] for p in PROFILES)
                assert a == b or b == c
                expr = f"{c} if a == 2 else {a}" if a == b else f"{b} if a > 0 else {a}"
                n[i] = dict(deepcopy(n[14]), id=i, title=title, widgets_values=[expr])
                links[i, "values.a"] = (1450, 1)

            for i, src, alt, condition, title in (
                (1453, 1322, 1451, 1456, "Base or high only"),
                (1454, 1453, 1452, 1457, "Use both if low is accelerated"),
            ):
                n[i] = dict(deepcopy(n[1322]), id=i)
                replace(i, "ComfySwitchNode", title,
                        [("on_false", src, 0), ("on_true", alt, 0)], [("output", "SIGMAS")], [False])
                linked_widget(i, "switch", condition, 2)
            for i in (1450, 1453, 1454):
                n[i]["properties"].update(cnr_id="comfy-core", ver=n[578]["properties"]["ver"])
            links[1364, "sigmas"] = (1454, 0)
            linked_widget(1364, "step", 1455, 1)
            for i, scale, cfg, level in ((234, 1456, 1336, 1458), (233, 1457, 1346, 1459)):
                linked_widget(i, "strength_model", scale)
                linked_widget(cfg, "cfg", level)
        for i in (578, 680):
            links[i, "model"] = (681, 0)
        n[578]["widgets_values"] = ["simple", 40, 1.0]
        n[1423] = dict(deepcopy(n[1373]), id=1423, title="H3   /   Base FL2VA",
                       widgets_values=["H3 runs without Turbo for all Wan schedules. Keep Euler for Phase. "
                                       "H3 pace lets you change the sampler."])
        for create, save, images, audio, name, fps in (
                (1430, 373, 737, None, "Wan_draft", 16), (1431, 448, 522, 693, "H3", 24)):
            n[create] = dict(deepcopy(n[save]), id=create)
            sources = [("images", images, 0)]
            if audio:
                sources.append(("audio", audio, 0))
            replace(create, "CreateVideo", f"Create video   /   {fps} fps", sources,
                    [("VIDEO", "VIDEO")], [fps, "auto", "sRGB", "auto", "none"])
            if not audio:
                n[create]["inputs"].append(dict(name="audio", type="AUDIO", link=None))
            n[create]["inputs"][1]["shape"] = 7
            replace(save, "SaveVideo", n[save]["title"], [("video", create, 0)],
                    [("video", "VIDEO")], [f"WanH3_v20/Sample/{name}", "auto", "auto"])
            for i in (create, save):
                n[i]["properties"].update(cnr_id="comfy-core", ver=n[578]["properties"]["ver"])

    n[1372]["widgets_values"] = [
        "Choose each end above. Both use the same Wan handoff.\n"
        "High estimate skips low sampling. One low step uses the first interval on the full clip. "
        "Finished window uses all low intervals on a crop at that end."]
    n[330]["title"] = "Wan   /   Draft width and height"
    n[1448] = dict(deepcopy(n[1372]), id=1448, title="Match proportions for Phase", widgets_values=[
        "Wan → H3  ·  width × height\n"
        "7:4   ·  672 × 384 → 896 × 512  (default)\n"
        "16:9 ·  768 × 432 → 1024 × 576\n\n"
        "Phase needs the same aspect ratio and duration. Each example scales both dimensions by 4/3. "
        "Other scales work too. Use multiples of 32 for H3."])

    placed = set()

    def group(title, x, y, width, height, *columns, frame=None, gap=65):
        idx = len(w["groups"]) + 1
        if frame is None:
            stages = {stage for _, _, stage, _ in columns}
            frame = STAGE_FRAMES[stages.pop()] if len(stages) == 1 else NEUTRAL_FRAME
        w["groups"].append(dict(id=idx, title=f"{idx:02d}    /    {title}", bounding=[x, y, width, height],
                                color=frame, font_size=25, flags={}))
        for dx, cw, stage, entries in columns:
            top = y + 90
            for i, h in entries:
                assert i not in placed, i
                placed.add(i)
                n[i].update(pos=[x+dx, top], size=[cw, h], color=stage[0], bgcolor=stage[1])
                for out in n[i]["outputs"]:
                    out["links"] = []
                top += h + gap
            assert top - gap + 16 <= y + height, (title, i, top - gap + 16 - y)

    group("Wan → H3    /    Prompts and setup", 0, 0, 970, 1300,
          (25, 440, WAN_DRAFT, [(28, 415), (1375, 75), (1337, 75), (1448, 185), (330, 205)]),
          (505, 440, H3, [(1374, 210), (695, 145), (48, 190), (12, 75), (427, 75),
                          (1420, 75), (1421, 75)]), gap=55)
    group("v0.20    /    Reference preparation and guidance", 1005, 0, 1030, 1300,
          (25, 470, WAN_FINISH, [(1400, 260), (1372, 127), (1446, 175), (1410, 415)]),
          (535, 470, H3, [(1371, 317), (1373, 250), (578, 140), (1370, 70), (1423 if sample else 710, 128)]),
          frame=CONTROLS_FRAME)
    group("Playback    /    Draft and result", 2070, 0, 1100, 1300,
          (25, 505, WAN_DRAFT, [(1430, 230), (373, 805)] if sample else [(373, 1100)]),
          (570, 505, H3, [(1431, 230), (448, 805)] if sample else [(448, 1100)]))
    group("Wan    /    Text, length and VAE", 0, 1940, 550, 1250,
          (25, 500, WAN_DRAFT, [(106, 120), (351, 95), (352, 185), (14, 145), (117, 75)]))
    def model_column(entries):
        return [item for item in entries if not sample or (item[0] not in {131, 132, 312, 313, 716}
                                                      and (selectable or item[0] not in {233, 234}))]

    group("Wan    /    High expert", 585, 1940, 640, 1250,
          (25, 590, WAN_DRAFT, model_column([(149, 100), (131, 100), (107, 95), (234, 100),
                                            (312, 185), (737, 75)])))
    group("Wan    /    Low expert", 1260, 1940, 640, 1250,
          (25, 590, WAN_FINISH, model_column([(150, 100), (132, 100), (108, 95), (233, 100),
                                             (313, 185)])))
    group("H3    /    FL2VA inputs", 1935, 1940, 600, 1250,
          (25, 550, H3, model_column([(681, 100), (716, 65), (682, 125), (674, 75),
                                     (685, 155)])))
    group("H3    /    Joint sampling and output", 2570, 1940, 600, 1250,
          (25, 550, H3, [(680, 95), (431, 215), (522, 75), (673, 75), (693, 75)]))
    # One live schedule serves both ends. The low sampler runs inside preparation.
    left = [(1352, 105), (1322, 195)] if planner else [(1352, 75), (1322, 150)]
    right = [(1364, 210), (41, 90)] if planner else [(1364, 105), (1422, 175)]
    if selectable:
        left = [(1450, 175), (1422, 198)]
        right = [(1455, 120), (1364, 105)]
    elif sample:
        left = [(1322, 155), (1352, 75)]
        right = [(1364, 105), (1422, 200)]
    if not planner and not sample:
        left.append((41, 90))
    group("Wan    /    Shared schedule and expert split", 0, 1340, 970, 560,
          (25, 440, WAN_DRAFT, left), (505, 440, WAN_DRAFT, right))
    group("Wan    /    High estimate and noisy handoff", 1005, 1340, 1030, 560,
          (25, 455, WAN_DRAFT, [(1336, 125), (1339, 85)]), (535, 470, WAN_DRAFT, [(1343, 270)]))
    n[1447] = dict(deepcopy(n[1372]), id=1447, title="Where the low sampler runs",
                   widgets_values=[
                       "WanH3 Reference Preparation uses this guider and sampler internally. Keep the entire "
                       "low schedule connected. The finish choices select the intervals automatically.\n\n"
                       + ("A finished window uses all 11 low intervals." if base_only else
                          "Switching Wan schedules can change the draft, even at the same seed." if sample else
                          "Lightx2v defaults · 5 high steps including late high and 3 available low steps.")])
    group("Wan    /    Low settings for both ends", 2070, 1340, 1100, 560,
          (25, 505, WAN_FINISH, [(1346, 125), (1348, 85)]), (570, 505, WAN_FINISH, [(1447, 220)]))
    if selectable:
        group("Wan    /    Sigma curves with late high", 0, 3230, 1225, 780,
              (25, 565, WAN_DRAFT, [(1322, 130), (1451, 130), (1452, 130)]),
              (635, 565, WAN_DRAFT, [(1453, 120), (1454, 120), (1352, 130)]))
        group("Wan    /    High settings", 1260, 3230, 640, 780,
              (25, 590, WAN_DRAFT, [(1456, 140), (1458, 140)]))
        group("Wan    /    Low settings", 1935, 3230, 600, 780,
              (25, 550, WAN_FINISH, [(1457, 140), (1459, 140)]))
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

    for i in (373, 1410, 448, 1372, 1373, 1446, 1447, 1448):
        emit(i)
    if not planner:
        emit(1422)
    if sample:
        emit(1423)
    assert placed == emitted, placed - emitted
    w.update(last_node_id=max(placed), last_link_id=len(w["links"]))
    return w


if __name__ == "__main__":
    for target in (SAMPLE, BASE_SAMPLE, WORKFLOW, PLANNER_WORKFLOW):
        graph = build(planner=target == PLANNER_WORKFLOW, sample=target in (SAMPLE, BASE_SAMPLE),
                      base_only=target == BASE_SAMPLE)
        target.write_text(json.dumps(graph, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(target.name, len(graph["nodes"]), "nodes,", len(graph["links"]), "links")
