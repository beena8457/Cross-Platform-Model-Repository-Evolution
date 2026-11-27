# Content-level evidence of cross-platform repository maintenance

Use the XTTS chain and the Kokoro documentation pair as the principal examples. SD-Turbo illustrates complementary release packaging; UniDepth and BigVGAN provide additional configuration and implementation evidence. These cases were purposively inspected, not randomly sampled or selected as proof of causation.

## Verified cases

| Case | Model | Observed relation | Author-time gap | Evidence |
|---|---|---|---|---|
| T1 | coqui/XTTS-v2 | GH code to HF configuration and checkpoint update | 16h 38m 0s | Exact removed configuration option |
| T2 | coqui/XTTS-v2 | HF checkpoint to GH registry | 2h 55m 6s | Exact SHA-256 reference |
| R1 | stabilityai/sd-turbo | GH inference support to HF release packaging | 18h 44m 40s | Named release and explicit model/checkpoint references |
| D1 | hexgrad/Kokoro-82M | HF documentation to GH documentation | 4h 24m 5s | Matching added lines and explicit synchronization message |
| C1 | lpiccinelli/unidepth-v2-vitl14 | HF configuration to GH configuration and preprocessing | 20h 48m 10s | Matching model-specific numeric setting |
| C2 | nvidia/bigvgan_v2_22khz_80band_256x | HF implementation to GH implementation | 10h 15m 4s | Four identical function/class AST definitions |
| N1 | BAAI/bge-base-en-v1.5 | GH README and HF metadata | 22s | Negative comparison: timing alone |

## T1: coqui/XTTS-v2

GitHub removes use_ne_hifigan from TTS/tts/models/xtts.py. The later HF commit removes the same option from config.json, replaces model.pth and adds dvae.pth.

- Earlier: [9bbf6eb8dd5145dd4f5f72cc92f20337017745b9](https://github.com/coqui-ai/tts/commit/9bbf6eb8dd5145dd4f5f72cc92f20337017745b9), 2023-11-06T17:43:38+00:00
- Later: [865bf5bf3b75b8ec8bdf7e3266a98154ca391baa](https://huggingface.co/coqui/XTTS-v2/commit/865bf5bf3b75b8ec8bdf7e3266a98154ca391baa), 2023-11-07T10:21:38+00:00
- Author-time gap: 16h 38m 0s.

**Interpretation limit:** The common option establishes code/configuration correspondence. The concurrent checkpoint replacement does not establish that this code change trained or generated the weights.

## T2: coqui/XTTS-v2

The updated HF model.pth LFS pointer and the later GitHub TTS/.models.json model_hash contain exactly the same 64-character SHA-256.

- Earlier: [865bf5bf3b75b8ec8bdf7e3266a98154ca391baa](https://huggingface.co/coqui/XTTS-v2/commit/865bf5bf3b75b8ec8bdf7e3266a98154ca391baa), 2023-11-07T10:21:38+00:00
- Later: [cbdbc44e0f15752e439437d7078538f229e1ec99](https://github.com/coqui-ai/tts/commit/cbdbc44e0f15752e439437d7078538f229e1ec99), 2023-11-07T13:16:44+00:00
- Author-time gap: 2h 55m 6s.

**Interpretation limit:** Strong artifact-reference linkage; no proof of training provenance or which platform initiated the update.

## R1: stabilityai/sd-turbo

GitHub adds SD-Turbo support in scripts/demo/turbo.py and names checkpoints/sd_turbo.safetensors. The HF commit adds Diffusers weights, component configurations and tokenizer assets for the same named model.

- Earlier: [9d759324e914de6c96dbd1468b3a4a50243c6528](https://github.com/stability-ai/generative-models/commit/9d759324e914de6c96dbd1468b3a4a50243c6528), 2023-11-30T22:51:22+00:00
- Later: [0096a99066b73650354282eeef18114cf0dab75c](https://huggingface.co/stabilityai/sd-turbo/commit/0096a99066b73650354282eeef18114cf0dab75c), 2023-12-01T17:36:02+00:00
- Author-time gap: 18h 44m 40s.

**Interpretation limit:** Complementary release maintenance, not a demonstrated tokenizer algorithm change, training event or first appearance of weights. Single-file HF weights already existed.

## D1: hexgrad/Kokoro-82M

Seven whitespace-normalized added lines of at least 45 characters match between the patches, including KPipeline language-selection guidance. The GitHub message is Synchronize README.md.

- Earlier: [e2b4e502a4d65dd12ce4ad1275d0c700b4843e00](https://huggingface.co/hexgrad/Kokoro-82M/commit/e2b4e502a4d65dd12ce4ad1275d0c700b4843e00), 2025-01-29T19:34:49+00:00
- Later: [d3f05c498dc32e86921cc0cdf93c0f27efd3e069](https://github.com/hexgrad/kokoro/commit/d3f05c498dc32e86921cc0cdf93c0f27efd3e069), 2025-01-29T23:58:54+00:00
- Author-time gap: 4h 24m 5s.

**Interpretation limit:** Direct documentation correspondence. Author-time ordering does not prove transfer direction. Both edits occur within the same week and do not validate a one-week Granger lag.

## C1: lpiccinelli/unidepth-v2-vitl14

HF config contains pixels_bounds [1400, 2400]. The later GH change updates configs/config_v2_vitl14.json from [1800, 2400] to [1400, 2400], alongside preprocessing changes.

- Earlier: [7f1db1a68a7a8b65abcc43c1a16a12f745252db7](https://huggingface.co/lpiccinelli/unidepth-v2-vitl14/commit/7f1db1a68a7a8b65abcc43c1a16a12f745252db7), 2024-06-12T12:45:26+00:00
- Later: [e39594ff73fdbc751108e7daa246303c904bddb8](https://github.com/lpiccinelli-eth/unidepth/commit/e39594ff73fdbc751108e7daa246303c904bddb8), 2024-06-13T09:33:36+00:00
- Author-time gap: 20h 48m 10s.

**Interpretation limit:** Corresponding model-specific configuration; neither triggering nor transfer mechanism established.

## C2: nvidia/bigvgan_v2_22khz_80band_256x

The saved bigvgan.py versions have identical ASTs for AMPBlock1, AMPBlock2, BigVGAN and load_hparams_from_json. Imports and formatting differ.

- Earlier: [fede455c2532b4f611fcef720825137b405af776](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x/commit/fede455c2532b4f611fcef720825137b405af776), 2024-07-15T23:58:59+00:00
- Later: [a34f475109cbea68bee972da91e2c723bd45c2ee](https://github.com/nvidia/bigvgan/commit/a34f475109cbea68bee972da91e2c723bd45c2ee), 2024-07-16T10:14:03+00:00
- Author-time gap: 10h 15m 4s.

**Interpretation limit:** Implementation correspondence, not byte-identical files or proven copying direction.

## N1: BAAI/bge-base-en-v1.5

The GH change concerns release wording/model-table content; the HF change removes pipeline_tag: sentence-similarity. No corresponding content edit was established.

- Earlier: [ce853a094a9ad0a9397f62f5cc2d9cf529353afe](https://github.com/flagopen/flagembedding/commit/ce853a094a9ad0a9397f62f5cc2d9cf529353afe), 2023-09-12T13:26:31+00:00
- Later: [96c0f5bedd59de8af09fbc3a3f79ff3eb5429cc3](https://huggingface.co/BAAI/bge-base-en-v1.5/commit/96c0f5bedd59de8af09fbc3a3f79ff3eb5429cc3), 2023-09-12T13:26:53+00:00
- Author-time gap: 22s.

**Interpretation limit:** A 22-second gap is insufficient evidence of semantic correspondence. This purposively inspected case is not a population false-positive estimate.

## Making RQ3 stronger

1. Define the claim at the artifact level: corresponding code/configuration, explicit checkpoint reference, matching documentation, or related release packaging. Do not treat a category match as a semantic match.
2. Preserve both full commit hashes, paths, changed lines, model association, timestamps and patch checksums. Prefer exact identifiers, artifact hashes and model-specific values over generic words.
3. Report the elapsed author-time gap without treating it as a publication delay. Author timestamps can differ from push/release times. Search across a declared period rather than imposing a short gap as evidence of meaning.
4. Have two coauthors independently assess the frozen candidates using the same criteria, then record disagreements and their resolution. Report agreement only from actual independent item-level ratings. Selected-case agreement does not establish population prevalence.
5. For a quantitative semantic-match rate, define a complete candidate sampling frame, inspect a random or stratified sample including apparently unrelated pairs, and report the number examined and uncertainty. The illustrative cases here do not provide that rate.
6. Keep temporal association and content verification separate. Granger tests concern predictive time-series relationships, not matching commits. The current highlighted Granger examples failed the combined stationarity screen; do not present them as confirmatory causal evidence.

## Draft manuscript paragraph (coauthor verification pending)

To complement the temporal analysis, we inspected commit diffs for content-level correspondence across linked repositories. In XTTS-v2, a GitHub commit removed the use_ne_hifigan option from the model implementation; 16 hours and 38 minutes later, an HF commit removed the same option from the model configuration while replacing the model checkpoint. A subsequent GitHub commit, 2 hours and 55 minutes after the HF update, recorded the identical checkpoint SHA-256 in its model registry. These changes provide specific code/configuration and artifact-reference links, although they do not establish that the implementation change generated the new weights. Correspondence also involved documentation: Kokoro README updates shared seven normalized added lines, and the later GitHub commit was explicitly titled "Synchronize README.md". The author timestamps were approximately 4 hours and 24 minutes apart. These purposively inspected examples demonstrate corresponding artifact maintenance across platforms; they do not estimate its prevalence or establish causal propagation.

## Audit

All seven cases were checked against the saved commit register and patch files. Eight focused content assertions passed. Evidence is AI-assisted; no independent human ratings have been collected by this script. Verification.json preserves full commit identifiers, patch checksums and source paths. Dates are UTC author timestamps.
