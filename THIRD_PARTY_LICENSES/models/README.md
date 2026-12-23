# The model

VisionPsy2 is not part of this archive: the add-on downloads it from Hugging
Face the first time it is needed, at a pinned revision, and checks each file
against its sha256.

VisionPsy2-850M is by Tether AI Research (Tether Data, S.A. de C.V.),
published as [qvac/VisionPsy2-850M](https://huggingface.co/qvac/VisionPsy2-850M)
and, in GGUF, as
[qvac/VisionPsy2-850M-GGUF](https://huggingface.co/qvac/VisionPsy2-850M-GGUF),
under the Apache License 2.0 ([Apache-2.0.txt](Apache-2.0.txt)). It was
fine-tuned from [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B)
(Alibaba Cloud, Apache-2.0). Its makers list the works it was trained on in
`ATTRIBUTIONS.md` in the same repository.

| File | What it is |
|------|------------|
| `VisionPsy2-850M-q4_k_m-imat.gguf` (464 MB) | The language model, 4-bit |
| `mmproj-VisionPsy2-850M-q8.gguf` (114 MB) | The vision encoder and projector, 8-bit |
