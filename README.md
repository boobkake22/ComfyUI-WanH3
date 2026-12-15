# WanH3 experiments

This branch preserves the source and example workflows developed on the way to WanH3 v0.20. Use the [main repository](https://github.com/boobkake22/ComfyUI-WanH3) for the two-node install.

- [First workflow](experiments/YAW_Wan22_to_H3_R2V_v0_1.json) explores the original R2V handoff.
- [First sampler](experiments/wan_h3_trajectory) starts the custom node experiments.
- [v0.19](experiments/wan_h3_trajectory_v19) explores sampling only the opening and closing windows.
- [v0.20](experiments/wan_h3_trajectory_v20) contains the original two-node version, including its workflow and bundle builders.

Keep the version folders together. Later experiments import code from their predecessors. Some workflows require additional custom nodes, model variants or historical versions of ComfyUI. Experimental files can register the same IDs as the release, so keep the branches in separate installations.

To reproduce the original v0.20 packages locally, run

```sh
cd experiments/wan_h3_trajectory_v20
python3 -B build_bundle.py --build
```

The archive includes source code, node tests and workflow files. Rendered media, model weights, trial data and generated archives are excluded.

## License

[GNU Affero General Public License, version 3](LICENSE)
