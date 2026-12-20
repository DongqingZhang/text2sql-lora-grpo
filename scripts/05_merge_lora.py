"""Step 5 - fold the SFT LoRA into the base weights: W <- W + (alpha/r) B A.

Why merge before RL? The SFT model becomes the *starting point and the KL reference*
of GRPO. With merged weights it is an ordinary checkpoint: vLLM loads it by path, the
trainer puts a fresh LoRA on top, and "KL to the reference" means "KL to the SFT
model" with no adapter bookkeeping.

Usage: python scripts/05_merge_lora.py [--lora outputs/sft_lora_v2] [--out outputs/sft_merged]
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.gen import BASE_MODEL  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lora", default=str(ROOT / "outputs" / "sft_lora_v2"))
    ap.add_argument("--out", default=str(ROOT / "outputs" / "sft_merged"))
    args = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.lora).merge_and_unload()
    model.save_pretrained(args.out)
    AutoTokenizer.from_pretrained(BASE_MODEL).save_pretrained(args.out)
    print("merged model saved to", args.out)
