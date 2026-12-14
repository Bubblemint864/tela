# Experimental H3 mixed-resolution refinement

This experiment asks whether H3 can retain fine detail on a moving face when the background receives fewer video tokens. It is opt-in. It changes pixels and can change generated audio. Evaluate the mouth, eyes, masked boundary, background motion and audio before accepting any speed result.

## What runs

The [upstream MPEG-Diffusion implementation](https://github.com/Roblox/MPEG-Diffusion/tree/43850c915dc409601eb9988656b6958dbcbdca68) targets Wan. Its complete recipe trains resolution maps, a region predictor, a latent mixer and the transformer. This independent H3 implementation reuses the 2×2 grouping, variance-preserving noise pooling, switch prediction and two attention views. H3 uses its own weights, joint attention, LCM sampler, audio and 3D latent upscaler. Wan checkpoints cannot be loaded here.

For a 736×1312 input, each latent time has 41×23 parent blocks. A selected parent becomes four fine tokens in a 1472×2624 output. Each unselected parent remains one coarse token. The video sequence has `parents + 3 × selected` rows, plus the unchanged text, reference and audio context.

* `--mixed-attention dual` uses separate attention passes for the fine and coarse queries. Text, references and audio query the coarse view. Fine queries see a fine grid of keys and values. Coarse queries see a coarse grid. Without a fitted key, the missing children repeat their parent and missing parents average the children. This caused severe ghosting in the 4+2 Whisper test.
* `--mixed-attention packed` uses regular H3 attention on the shorter sequence. The parent takes the centroid of its children's rotary positions. No fitted key is used.
* `--mixed-switch predict` adds a coarse evaluation at the split sigma. Both tracks receive correlated noise. This follows the extra prediction at the [upstream switch](https://github.com/Roblox/MPEG-Diffusion/blob/43850c915dc409601eb9988656b6958dbcbdca68/mpeg_diffusion/wan/pipeline.py#L179-L189).
* `--mixed-switch reuse` works with packed attention. It reuses the last coarse prediction and re-noises each scale at the split sigma. An ordinary 4+2 and this variant both evaluate six times.
* A mask without explicit mode flags selects dual and predict. All-fine masks bypass mixing, allowing a full-grid timing control with the same switch. To exercise the dual kernel on nearly dense data, set exactly one corner block to zero.

After sampling, the upscaler receives the final coarse background and the saved switch estimates at the fine positions. The final fine predictions overwrite the selected areas before VAE decoding. This approximation can influence nearby background pixels through the upscaler's receptive field. There is no trained seam correction.

## Reproduce the 73-frame test

Use the unmodified files from [canonical scene 4](canonical_scenes.md) under `$CANONICAL`. Set `$MODELS` to the model root and `$UP` to the BF16 H3 latent upscaler checkpoint. The mask below uses a fixed region in coarse image coordinates, so a separate draft render is unnecessary. The Python utilities use NumPy and safetensors. The mask tool also uses OpenCV.

```bash
python3 tools/h3_mixed_face.py --box 169 366 375 417 --size 736 1312 --frames 73 --out face73.safetensors

common=(build/tela render --models "$MODELS"
  --checkpoint minimax_h3_ref2va_pruned_int8_convrot.safetensors
  --quant dit=int8 --quant text=int8
  --ref "$CANONICAL/refs/cara-face.png" --ref-tokens full
  --prompt "@$CANONICAL/prompts/04_cara_bed_whisper_ugc.txt"
  --lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch
  --lora MMH3-RealismSlider-V1.safetensors:1.0:branch
  --sampler lcm --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0
  --size 736x1312 --audio generate --seed 42 --frames 73
  --encode-cache off --spark off --cuda-graph off --qkv-chunk off
  --latent-upscaler "$UP:4+2:x2" --crf 0 --pix-fmt yuv444p)

/usr/bin/time -v "${common[@]}" -o ordinary.mp4
/usr/bin/time -v "${common[@]}" --mixed-mask face73.safetensors \
  --mixed-attention packed --mixed-switch reuse -o packed.mp4
```

The example selects 6,336 of 20,746 parents, yielding 39,754 of 82,984 target rows. With a matching guide, substitute `--guide path.mp4` for `--box X Y W H`. The tool samples the guide at H3’s 24 fps using the video’s reported frame rate. It tracks the largest detected frontal face, interpolates misses, pads the face and combines neighboring frames. It does not track identity across people. Include mask acquisition and any draft generation when reporting time from an initial image. The mask is a U8 safetensors tensor named `mask`, shaped `[latent_frames, coarse_height/32, coarse_width/32]`, containing only 0 and 1.

Use single-window, unguided LCM with an explicit split, 2× enlargement and a terminal sigma of zero. Mixed runs disable graph replay, reference reuse and step caching. Calibration and dual attention require dense attention and full QKV. Packed attention uses the regular Spark and chunking policies.

To measure the gain over Spark, change `--spark off` to `--spark on` for both commands. The normal row thresholds and warmup apply separately to the two stages. Check the effective settings and any fallback in the logs. Inspect the GPU kernels in the last two steps with `scripts/profile_nsys.sh`. A shorter packed sequence can stay dense even when the ordinary render runs sparse attention.

Time ordinary and experimental paths on the same GPU, controlling cache settings, model residency, prompt, references, audio, sequence length, output geometry and quantization. Compare CLI wall time through export separately from `sample_ms`. Capture runs add I/O and memory pressure and must be excluded from timing.

## Track a moving region from the guide

**Quality warning.** A tight face-only mask produced smeared eyes and duplicated facial features from the first frame in both 56-frame Ref2VA tests (Shanghai and Courtyard). Adding two neighboring tiles on each side still blurred the Courtyard face and left dark patches over both eyes in the Shanghai follow-up on a different GPU. The whole-person mask preserved the face better in these tests, with visible changes to the eyes and background. There is no demonstrated gain in facial detail over full-grid 2× refinement.

Inspect synchronized native-resolution face crops across the full sequence. Verify the input mask against the guide and review the eyes, mouth, head boundary and hand occlusions. Face detection succeeded on all 56 frames of the damaged Shanghai clip. Full-frame luma SSIM also ranked the damaged face-only clip above the whole-person version (0.898 versus 0.862). Neither measure is a sufficient quality check.

Use the masks from the same cv-tools motion guide supplied to H3. This example follows the person, face and hair in the 30 fps Shanghai guide. It samples 56 output frames at 24 fps and marks a parent as fine when any selected pixel overlaps it during the corresponding H3 latent span.

```bash
python3 tools/h3_mixed_regions.py --masks masks.npz --keys masks face hair \
  --size 736 1312 --source-fps 30 --frames 56 --out shanghai.safetensors
```

Use the base render size and the source mask frame rate. The default `--fit guide` maps the full image. Use `--fit cover` only for center-cropped inputs. Inspect the JSON report for empty frames and spans. Empty spans stay coarse. For B, add `--mixed-mask shanghai.safetensors --mixed-attention packed --mixed-switch reuse` to the same command as A. Record guide creation for both arms and add mask conversion once for B when comparing from raw input.

To keep the same fine-token budget but spend it near a particular track, add `--focus face` to the mask command and use a new output file. Each latent span keeps the union's cell count. The tool retains every face cell, then fills the nearest cells in Euclidean distance, breaking ties in raster order. Fine cells may move outside the original person. Without a face detection in a span the tool keeps the original union. The JSON report lists those spans. Any selected track can serve as the focus.

## Check the face throughout the clip

Use synchronized original files at 24 fps and a full-grid reference from the same commit, GPU and settings. The review tool uses only the reference to locate features. It needs NumPy, OpenCV with FFmpeg and either MediaPipe 0.10.21 or cached FaceMesh coordinates. Use `--crop X Y W H` to isolate one subject or `--mesh reference.npy` for precomputed pixel coordinates relative to the crop, shaped `[frames,468,2]`. A pair of NaNs denotes a missing point.

```bash
python3 tools/h3_mixed_review.py ordinary.mp4 packed.mp4 --out features.tsv
```

Inspect the highest-ranked frames at native scale and play the full clip. The tool compares each eye and the mouth after a small translation search. It reports isolated edge changes and longer runs separately. Missing landmarks and shifts at the search limit require inspection. The `dark_frame_pp` column gives the center frame of the strongest three-frame increase in dark area common to both eyes, in percentage points. Even a `no_trigger` row can contain a visibly changed blink.

### Same-budget comparison on an RTX 4090

Both clips used 56 frames, seed 42, 4+2 Pika steps, INT8 DiT and text, a 2× latent upscale and the same guide per pair. Courtyard used `864x1088` with `--audio none`. Shanghai used `736x1312` with `--audio forced`. Both used `--spark on --cuda-graph off --qkv-chunk off --encode-cache off`. The mask runs used `--mixed-attention packed --mixed-switch reuse`.

In the last two steps all three variants retained every tight face cell. The two wider variants spent exactly the same number of fine cells per span. The table shows mean luma SSIM inside the largest tracked guide face, excluding a five-pixel border, relative to the matching full grid. Larger values mean a closer match.

| Clip | Tight face | Spare cells far away | Spare cells near the face | Fine cells in either wider mask |
|---|---:|---:|---:|---:|
| Courtyard | 0.605 | 0.767 | 0.899 | 2,763 of 15,606 |
| Shanghai | 0.699 | 0.842 | 0.947 | 3,815 of 16,031 |

Moving spare cells close to the face helped on both clips. Shanghai still lost a partial blink at frames 15–19. The edge check raised zero flags, but the dark-area check found a 4.6 percentage point increase centered on frame 16. Keep this variant experimental.

In a separate Courtyard diagnostic, swapping just the 208 tight face cells between the final latent tensors transferred the doubled eyes and mouth onto the original background. The reverse swap restored those features but left hand and hairline defects at the boundary. The same decoder reproduced the original and tight-mask face crops byte for byte over all 56 frames. The damaged face was already present in the selected predictions before decoding. A decoder-only fix would miss it.

## Fit a separate H3 K/V key

Use the canonical Ref2VA settings for Crush, Night car and Whisper. Add `--mixed-capture DIR` to a 4+2 upscaler run without any mixed mask, using a fresh directory per scene. Each capture records 128 groups in every layer at the switch and writes 875 MiB in BF16. The keys have already passed RMS normalization and have no rotary phase yet. Values are raw.

```bash
python3 tools/fit_h3_mixed.py --train crush night --test whisper --out ref2va.safetensors >errors.json
"${common[@]}" --mixed-mask face73.safetensors --mixed-key ref2va.safetensors -o dual.mp4
```

The exported key contains four per-layer, per-channel affine maps in FP32. It is separate from Tela's PLATO key interface. The loss is regularized toward the identity. Training uses the supplied training groups only. Keep captures from different checkpoints, timesteps and precisions separate. A lower feature error does not establish video quality.

## Verification

Run the native `h3_mixed_masks` CPU test and `h3_mixed` CUDA test, plus `python3 -B -m unittest discover -s scripts -p 'test_*h3_mixed*.py'`. The CUDA test compares small edge cases against an independent double-precision attention reference. The CPU test exercises reordered context, both layouts, noise coupling, malformed masks and keys, and unchanged state on failure.

For the temporal packing test, point `tools/h3_mixed_masks.py` at a DAVIS 2017 TrainVal archive and the pinned upstream checkout as shown in its docstring. This checks integer indexing against Wan on real object masks. It does not generate videos or measure visual quality.
