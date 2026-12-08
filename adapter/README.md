---
base_model: Qwen/Qwen2.5-1.5B-Instruct
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:Qwen/Qwen2.5-1.5B-Instruct
- lora
- sft
- transformers
- trl
---
# LoRA Adapter Directory

After executing `src/train.py` (or running Cell 5 of `notebooks/jargon_slayer_training.ipynb` on Google Colab T4 GPU), this directory will contain the saved PEFT LoRA adapter artifacts:

- `adapter_config.json`
- `adapter_model.safetensors`
- `tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`
- `training_config.json`

Base model weights (`Qwen/Qwen2.5-1.5B-Instruct`, Apache-2.0) are downloaded automatically from Hugging Face Hub at load time and are never committed here.
### Framework versions

- PEFT 0.22.0