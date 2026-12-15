"""Generate a non-executing ComfyUI sheet with one specimen per v0.18 extension type."""
import json
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "YAW_Wan22_to_H3_FL2VA_v0_18.json"
SHEET = HERE / "YAW_Wan_H3_v0_18_Node_Sheet.json"

# Distinct custom types in the v0.18 graph, classified by ComfyUI's python_module.
# The two Wan patches use high-branch values. Video Combine uses the H3 settings.
SPECIMENS = {
    41: "YAWLateHighSigmaV3",
    1371: "YAWH3BridgeV18",
    1352: "StepBudget",
    1322: "SamplingPlanWan22",
    1364: "SigmaBreakout",
    312: "WanVideoNAG",
    131: "PathchSageAttentionKJ",
    716: "MiniMaxH3MemoryEfficientSageAttentionPatch",
    710: "MiniMaxH3TurboLoRA",
    448: "VHS_VideoCombine",
}


def build():
    graph = json.loads(SOURCE.read_text(encoding="utf-8"))
    source = {n["id"]: n for n in graph["nodes"]}
    graph.update(id="7c198abe-3c8f-4f8e-a394-2d0e8a6c48aa", revision=0,
                 nodes=[], groups=[], links=[], last_link_id=0)
    graph["extra"]["ds"] = {"scale": 0.70, "offset": [44, 44]}

    def group(title, x, y, width, height, color):
        graph["groups"].append(dict(id=len(graph["groups"]) + 1, title=title, color=color,
                                    bounding=[x, y, width, height], font_size=24, flags={}))

    def card(i, title, x, y, height, *, text=None):
        node = deepcopy(source[1372 if text else i])
        if text:
            node.update(widgets_values=[text], color="#29333e", bgcolor="#374451")
        else:
            assert node["type"] == SPECIMENS[i]
            # A connected widget becomes a normal editable control on this sheet.
            node["inputs"] = [s for s in node["inputs"] if "widget" not in s]
            for item in node["inputs"]:
                item["link"] = None
            for item in node["outputs"]:
                item["links"] = []
        node.update(id=i, title=title, pos=[x, y], size=[510, height],
                    order=len(graph["nodes"]), mode=2 if i == 448 else 0)
        graph["nodes"].append(node)

    group("01    /    YAW     •     Wan → H3     /     v0.18     •     Inspection only",
          0, 0, 1750, 470, "#d3ae65")
    card(41, "Wan   /   Late high evaluation   •   v0.3", 25, 95, 125)
    card(1401, "Wan   /   Before the high sampler", 25, 286, 152, text=(
        "Sigma Breakout supplies sigmas_high. When enabled, this node inserts one extra "
        "high-noise evaluation near σ = 0.876 if the schedule permits. The handoff stays fixed.\n\n"
        "The optional low-noise step is a separate branch."))
    card(1371, "Wan → H3   /   FL2VA bridge   •   v0.18", 620, 95, 343)
    card(1402, "FL2VA   /   Follow the five inputs", 1215, 95, 343, text=(
        "MiniMax H3 Image to Video supplies positive conditioning and the joint video and audio latent. "
        "Connect H3’s schedule, solver and the original 16 fps Wan decode.\n\n"
        "Send positive to BasicGuider and sampler to SamplerCustomAdvanced. Reuse the H3 latent and schedule there.\n\n"
        "H3 pace allows different durations. Phase needs matching durations and aspect ratios. "
        "First and last independently control image latents. Both images remain in visual context."))

    group("02    /    Wan     •     Sampling Planner", 0, 505, 560, 992, "#6197be")
    card(1352, "Step Budget   /   Accelerated and full", 25, 600, 110)
    card(1322, "Sampling Plan   /   Wan 2.2", 25, 778, 215)
    card(1364, "Sigma Breakout   /   Expert schedules", 25, 1061, 222)
    card(1403, "Wan   /   Schedule path", 25, 1351, 115, text=(
        "Step Budget → Sampling Plan → Sigma Breakout.\n"
        "Only sigmas_high goes to Late high evaluation. "
        "The optional low branch uses the first interval of sigmas_low."))

    group("03    /    Attention     •     KJNodes", 595, 505, 560, 992, "#609f99")
    card(312, "WanVideoNAG   /   High expert", 620, 600, 195)
    card(131, "Patch Sage Attention   /   Wan", 620, 863, 112)
    card(716, "Memory Efficient Sage Attention   /   H3", 620, 1043, 78)
    card(1404, "Model paths   /   One example per type", 620, 1189, 277, text=(
        "Wan uses separate copies of the two Wan nodes on the high and low experts. "
        "The high expert settings appear here.\n\n"
        "The Sage Attention patch feeds the planner and model shift. WanVideoNAG takes "
        "the model after Lightx2v and the negative conditioning.\n\n"
        "H3 uses its own attention patch after the Turbo loader. It feeds the scheduler and guider."))

    group("04    /    H3 Turbo     •     Video Helper Suite", 1190, 505, 560, 992, "#aa8fc2")
    card(710, "MiniMax H3 Turbo LoRA   /   Larry v4", 1215, 600, 145)
    card(448, "Video Combine   /   H3 with audio   •   Muted", 1215, 813, 470)
    card(1405, "Review only   /   No active outputs", 1215, 1351, 115, text=(
        "All cards are disconnected. Video Combine is muted here. "
        "The working graph uses it twice, for the silent 16 fps Wan draft and the 24 fps H3 result with sound."))

    graph["last_node_id"] = max(n["id"] for n in graph["nodes"])
    return graph


if __name__ == "__main__":
    SHEET.write_text(json.dumps(build(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(SHEET.name)
