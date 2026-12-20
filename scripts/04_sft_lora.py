"""Step 4 - SFT warm start with LoRA.

What LoRA does: every chosen weight matrix W (frozen) gets a trainable low-rank
update  W + (alpha/r) * B @ A,  with A: r x d_in, B: d_out x r. B starts at zero, so
training starts exactly at the base model. With r=32 on all attention + MLP
projections of Qwen3-1.7B that is ~2% of the parameters - small enough to train in
minutes and to ship as a ~140 MB adapter, and vLLM can hot-swap it at inference.

Two details that matter more than the hyper-parameters:

1. Loss only on the assistant's tokens. The prompt (system + schema + question) is
   context; labels there are set to -100 so cross-entropy ignores them. Otherwise most
   of the gradient would go into modelling CREATE TABLE statements.
2. Train on exactly the string the model sees at inference. We render the prompt with
   the same `render_prompt` used in eval and append  completion + <|im_end|>.  (Passing
   the whole conversation through the chat template would be wrong here: Qwen3's
   template rewrites <think> blocks in assistant history.)

Usage: python scripts/04_sft_lora.py [--epochs 2] [--out outputs/sft_lora]
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from t2sql.gen import BASE_MODEL  # noqa: E402


class SFTDataset(torch.utils.data.Dataset):
    def __init__(self, path, tok, max_len=4096):
        self.items = []
        for line in open(path):
            msgs = json.loads(line)["messages"]
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
            p_ids = tok(prompt, add_special_tokens=False).input_ids
            c_ids = tok(msgs[-1]["content"] + "<|im_end|>", add_special_tokens=False).input_ids
            ids = (p_ids + c_ids)[:max_len]
            labels = ([-100] * len(p_ids) + c_ids)[:max_len]     # <- loss masking
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ids, labels = self.items[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    n = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad_id)
    labels = torch.full((len(batch), n), -100)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        m = len(b["input_ids"])
        ids[i, :m] = torch.tensor(b["input_ids"])
        labels[i, :m] = torch.tensor(b["labels"])
        mask[i, :m] = 1
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "sft_lora"))
    ap.add_argument("--data", default=str(ROOT / "data" / "sft_v2"),
                    help="directory with train.jsonl / val.jsonl (data/sft = v1, data/sft_v2 = v2)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=2,
                    help="micro-batch on the GPU. Memory is ~4.6 MB per token (activations + "
                         "151k-vocab logits at every position): one 3,600-token example ~ 20 GB")
    ap.add_argument("--grad-accum", type=int, default=8, help="effective batch = batch-size * grad-accum")
    ap.add_argument("--rank", type=int, default=32)
    args = ap.parse_args()

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.bfloat16, device_map={"": 0})
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    train = SFTDataset(Path(args.data) / "train.jsonl", tok)
    val = SFTDataset(Path(args.data) / "val.jsonl", tok)
    print(f"train={len(train)} val={len(val)}")

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_steps=16, weight_decay=0.0,
        bf16=True, logging_steps=10, eval_strategy="steps", eval_steps=40,
        save_strategy="no", report_to="none", seed=0,
        train_sampling_strategy="group_by_length",   # similar lengths per batch -> less padding
        dataloader_num_workers=2)
    trainer = Trainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                      data_collator=lambda b: collate(b, tok.pad_token_id))
    trainer.train()
    model.save_pretrained(args.out)     # adapter weights only
    tok.save_pretrained(args.out)
    json.dump(trainer.state.log_history, open(Path(args.out) / "log_history.json", "w"), indent=1)
    print("saved adapter to", args.out)


if __name__ == "__main__":
    main()
