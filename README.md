# WanH3 for ComfyUI

Use Wan 2.2 to compose a shot and MiniMax H3 FL2VA to generate the final video and sound. WanH3 can finish just the beginning or end of the Wan draft, saving you a full low-noise pass over the middle.

Two nodes give you independent control over each end of the shot.

- **WanH3 Reference Preparation** decides how much work Wan does on each reference image.
- **WanH3 Wan Guidance** decides how closely H3 follows each image and whether Wan influences the timing.

H3 starts from its own noise and generates its own audio. The models share decoded images and, optionally, motion information. Wan's noisy latent stays on the Wan side.

## Get started

Use a ComfyUI build with native **MiniMax H3 Image to Video** support. From the ComfyUI directory, run

```sh
git clone https://github.com/boobkake22/ComfyUI-WanH3.git custom_nodes/ComfyUI-WanH3
```

Restart ComfyUI, refresh your browser and search for **WanH3**. If you used the earlier `yaw_wan_h3_trajectory_v20` package, move it outside `custom_nodes` before restarting. Both packages use the same node IDs so your v0.20 graphs can keep their connections.

### Pick an example

Drag a JSON file from [examples](examples) into ComfyUI. The two WanH3 samples use only core nodes and WanH3 in the classic interface. Neither requires Sampling Planner or Nodes 2.0. The YAW example adds several custom node packs.

| Workflow | When to use it |
| --- | --- |
| [WanH3 Sample Base](examples/WanH3_Sample_Base.json) | Start here for base Wan and H3, with no LoRA files required. |
| [WanH3 Sample](examples/WanH3_Sample.json) | Compare three Wan schedules using the **choice** dropdown in group 09. Select the Lightx2v file in both loaders, even for Base Wan. ComfyUI checks the filenames at zero strength. |
| [YAW WanH3 T2V v0.52](examples/YAW_WanH3_T2V_v0_52.json) | Advanced workflow with independent acceleration controls, resolution pickers, motion correction and 48 fps export. See [YAW setup](#yaw-setup) for the extra requirements. |

Model weights are separate. Select the filenames you have installed in each loader.

| Folder under `models` | Wan | H3 |
| --- | --- | --- |
| `diffusion_models` | Wan 2.2 T2V A14B high and low noise experts | MiniMax H3 FL2VA |
| `text_encoders` | UMT5 XXL | Qwen3-VL for MiniMax H3 |
| `vae` | Wan 2.1 VAE | H3 video VAE and H3 audio VAE |
| `loras` | Wan T2V Lightx2v for the selectable sample and YAW | Larry Turbo v4 for YAW |

### First run with the WanH3 samples

1. In **01 · Prompts and setup**, describe the composition for Wan. Give H3 the action, dialogue and sounds in the order they should happen. Leave **auto_prompt_header** on for the examples.
2. In the gold **02** group, start with a **Finished window** opening, **One low step** closing, **Semantic only** at both ends and **H3 pace**. Queue the workflow.
3. Compare the silent draft, the two prepared pictures and the H3 video with sound. The samples save both videos under `output/WanH3`. The draft preview shows the high expert's estimate, before any finishing.
4. To match the opening more closely, change only **Opening adherence** to **Native** and queue again. ComfyUI can reuse the prepared references while they remain cached.

### YAW setup

[YAW v0.52](examples/YAW_WanH3_T2V_v0_52.json) opens on a five-second portrait shot. Wan drafts at 816 × 1104 and finishes only the opening window. H3 uses **Native** for the opening, **Semantic only** for the closing estimate and **H3 pace** at 832 × 1120. Both seeds start on random. Fix both seeds before comparing settings.

| Model | Accelerated | Without acceleration |
| --- | --- | --- |
| Wan 2.2 | **High + Low** uses a 7-step budget with Lightx2v | Choose **None** in **lightx2/ning Selector** for a 50-step budget split between the two experts. Only the opening window uses the low steps with the saved finish settings. |
| H3 FL2VA | **Toggle Turbo** enables 8 Euler steps with Larry Turbo v4 at 0.7 | Turn off **Toggle Turbo** to use 50 Euler steps. |

Both accelerators are on when you open the workflow. Use **Interpolation Method** to switch between 48 fps with RIFE and 24 fps without it. This changes the frame rate and interpolation together.

<details>
<summary>Additional node packs and files for YAW</summary>

Use ComfyUI Manager to identify missing nodes. The workflow references these packs in addition to WanH3.

- **Planning and controls** — [Sampling Planner](https://github.com/boobkake22/ComfyUI-SamplingPlanner), [Wan Resolutions](https://github.com/boobkake22/ComfyUI-WanResolutions), [Simple Switch](https://github.com/boobkake22/ComfyUI-SimpleSwitch), [rgthree](https://github.com/rgthree/rgthree-comfy), [ComfyLiterals](https://github.com/M1kep/ComfyLiterals), [mxToolkit](https://github.com/Smirnov75/ComfyUI-mxToolkit), [Custom Scripts](https://github.com/pythongosssss/ComfyUI-Custom-Scripts), [Easy Use](https://github.com/yolain/ComfyUI-Easy-Use) and [RES4LYF](https://github.com/ClownsharkBatwing/RES4LYF).
- **Sampling and previews** — [KJNodes](https://github.com/kijai/ComfyUI-KJNodes) and [MiniMax H3 Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo). The saved graph uses SageAttention and the H3 preview decoder `models/vae_approx/taeh3.safetensors`.
- **Post-processing and export** — [H3 Motion Correction](https://github.com/clayton-grey/ComfyUI-H3MotionCorrection), [Frame Interpolation](https://github.com/Fannovel16/ComfyUI-Frame-Interpolation) with `rife47.pth`, [Film Grain](https://github.com/boobkake22/ComfyUI-FilmGrainLTXV) and [Video Helper Suite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) with FFmpeg. [Color Correct GPU](https://github.com/boobkake22/ComfyUI-ColorCorrectGPU) and [Quick Watermark](https://github.com/boobkake22/ComfyUI-QuickWatermark) start bypassed.

The YAW LoRA loaders select `lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors` and `minimax_h3_turbo_v4_step600_ema.safetensors` under `models/loras`.

</details>

## How much should Wan finish?

Keep the full low schedule connected. **WanH3 Reference Preparation** selects the intervals internally. Each continuation starts from the same noisy handoff, with no new noise added.

| Finish | Work after the high pass | Can H3 anchor it? |
| --- | --- | --- |
| High estimate | Take the high expert's clean prediction. Two high estimates skip the low guider entirely. | No |
| One low step | Run the first low interval on the whole clip and take its clean prediction. Both ends can share this pass. | No |
| Finished window | Run every low interval down to zero on a short crop at that end, usually 13 decoded frames. Each finished end runs separately. | Yes |

The **finish_report** output shows how many steps ran and which sigmas were used. If you plan to omit one picture, choose **High estimate** there to avoid spending time finishing an unused image.

## How closely should H3 follow?

| Adherence | What H3 uses at that end |
| --- | --- |
| No reference | Omit the picture before encoding the prompt. |
| Semantic only | Read the image as visual context, leaving H3 free to reinterpret it. |
| Partial | Keep visual context and anchor the image latent for the first sampling interval. |
| Native | Keep visual context and the image latent throughout sampling. |

**Only a Finished window can be anchored.** Asking for Partial or Native on an unfinished picture applies Semantic only at that end. The node warns you and shows the applied choices in **effective_settings**. The other end stays independent. The check uses sampling history. A finished picture can still contain blur or visual errors.

### Prompt placement

Use **auto_prompt_header** below **Motion** on **WanH3 Wan Guidance**.

- **On** (default) — Supply the H3 prompt body. Wan Guidance adds the [MiniMax base guide](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) alignment line for the enabled pictures, followed by one blank line and your input. With both pictures disabled, your input passes through unchanged.
- **Off** — Supply your complete H3 prompt, including any alignment line. The node passes the exact string to H3, preserving line breaks and spacing. The selected pictures, anchor safeguards and motion guidance still apply. If you change the pictures or duration, update any manual alignment line to match.

With automatic alignment on, write shot labels and cut times in your input. Begin with `[Shot 1]` and give later cuts a time such as `[Shot 2] At 00:03.500,`. The closing image uses the last `[Shot N]` marker in the visual description, defaulting to Shot 1. The alignment line uses the full duration in decimal seconds, so a 124-frame clip at 24 fps ends at 5.17 seconds.

### Motion, duration and resolution

**H3 pace** leaves timing to H3 and allows different durations. Choose **No reference** at both ends and **H3 pace** for an H3-only comparison. The sample still runs the Wan preview.

**Phase** measures motion in the original draft. During up to four early Euler steps, it nudges the timing of H3's own video prediction toward that motion. It can help align action, but cannot guarantee the same choreography. Use plain Euler, equal durations and the same aspect preset on both models. Feed the original 16 fps Wan decode to the node. No interpolation step is required.

The pickers round to different pixel grids. Phase accepts a difference of up to **6%** between aspect ratios, measured relative to the smaller ratio. For example, the two 16∶9 presets **1280 × 720 → 1280 × 736** differ by 2.22%. Phase compares motion on its existing shared grid and leaves both selected resolutions unchanged. For larger framing changes, choose **H3 pace**.

The five-second example uses 81 Wan frames and 124 H3 frames. H3 rounds up to its supported frame grid at 24 fps. H3 width and height must be multiples of 32.

| Aspect ratio | Wan draft | H3 result |
| --- | --- | --- |
| 7∶4 | 672 × 384 | 896 × 512 |
| 16∶9 | 768 × 432 | 1024 × 576 |

Both examples enlarge each dimension by 4/3. Other scale factors work too.

## Compare Wan schedules

In the selectable sample, use **Wan / Choose schedule** in group 09. Leave the option names in order. The dropdown sets the sigma curve, expert split, shift, both CFG values and both LoRA strengths. Each curve includes one extra high evaluation at σ 0.876. Switching curves can change the composition even with the same seed.

| Schedule | High steps | Low steps per finished window | Shift | CFG high / low | Lightx2v high / low |
| --- | ---: | ---: | ---: | --- | --- |
| Base Wan | 20 | 11 | 12 | 3.5 / 3.5 | off / off |
| Lightx2v high only | 5 | 14 | 8 | 1 / 3.5 | 1 / off |
| Lightx2v both | 5 | 3 | 8 | 1 / 1 | 1 / 1.35 |

The selectable sample uses `lightx2v_T2V_14B_cfg_step_distill_v2_lora_rank256_bf16.safetensors`. Both WanH3 samples run H3 without Turbo at 40 Euler steps. YAW uses Sampling Planner and the independent budgets described in [YAW setup](#yaw-setup).

## Add WanH3 to your own workflow

1. Connect the Wan high sampler's **output** to **handoff**. Decode its **denoised_output** with the Wan VAE and feed that full image batch to **draft**. Connect the Wan VAE, low guider, low sampler and complete low sigmas to **WanH3 Reference Preparation**.
2. Connect **references** to **WanH3 Wan Guidance**. Add the H3 text encoder, video VAE, prompt, dimensions, frame count, sampler and sigmas. The node calls the native H3 image-to-video encoder internally.
3. Send **positive** to H3's BasicGuider. Connect **av_latent** and **sampler** to SamplerCustomAdvanced. Share the same H3 sigmas between guidance and sampling. Use H3's own noise seed, then decode the sampled video and audio separately.

## Development

Run `python -B -m unittest discover -s tests -v` with PyTorch installed. These offline tests use simulated model calls. They exercise the node interface, the examples, the anchor safeguards and the Phase sampler without loading model weights.

## License

WanH3 is licensed under the [GNU Affero General Public License, version 3](LICENSE). Model weights are distributed separately under their own terms.
