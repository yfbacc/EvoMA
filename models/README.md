---
license: cc-by-nc-4.0
base_model: Qwen/Qwen3-VL-8B-Instruct
library_name: peft
tags:
  - lora
  - evoma
---

# EvoMA memory adapters

| Directory | Role | Training checkpoint |
| --- | --- | --- |
| `writer/` | Proposes entity memory updates from shot evidence | Step 50 |
| `retriever/` | Selects memory states for the next shot | Step 25 |

Load each adapter separately on `Qwen/Qwen3-VL-8B-Instruct`. Use the base model's tokenizer and multimodal processor for both. The verifier uses the base model directly.

To use the adapters with the EvoMA code, download this repository into `models/` and follow the serving instructions in the code repository.
