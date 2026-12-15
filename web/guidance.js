import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

// The server enforces all safeguards, including for headless API prompts.
api.addEventListener("executed", ({ detail }) => {
    const warnings = detail?.output?.yaw_v20_warnings;
    if (!Array.isArray(warnings) || !warnings.length) return;
    const message = warnings.join("\n");
    const toast = app.extensionManager?.toast;
    if (toast?.add) {
        toast.add({ severity: "warn", summary: "WanH3 Wan Guidance", detail: message, life: 12000 });
    } else {
        console.warn(message);
    }
});
