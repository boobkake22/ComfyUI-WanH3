"""ComfyUI entry point for WanH3."""

from .wanh3.nodes import H3WanGuidance, WanReferencePreparation

# Keep the class IDs used in existing v0.20 workflows and exported API prompts.
NODE_CLASS_MAPPINGS = {
    "YAWWanReferencePreparationV20": WanReferencePreparation,
    "YAWH3WanGuidanceV20": H3WanGuidance,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "YAWWanReferencePreparationV20": "WanH3 Reference Preparation",
    "YAWH3WanGuidanceV20": "WanH3 Wan Guidance",
}
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
