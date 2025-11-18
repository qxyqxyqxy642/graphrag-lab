import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen1.5-14B")
    parser.add_argument("--data_file", default="data/train.jsonl")
    parser.add_argument("--output_dir", default="outputs/qwen_lora")
    parser.add_argument(
        "--use_qlora",
        action="store_true",
        help="启用 QLoRA 4bit（默认关闭，仅 LoRA）",
    )
    parser.add_argument(
        "--no_qlora",
        dest="use_qlora",
        action="store_false",
        help="显式关闭 QLoRA",
    )
    parser.set_defaults(use_qlora=False)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--grad_checkpoint", action="store_true", help="开启梯度检查点以省显存")
    parser.add_argument("--device_map", default="auto", help="传给 transformers.from_pretrained 的 device_map，设为 cuda 可避免 meta 设备")
    return parser.parse_args()

def main():
    args = parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = dict(trust_remote_code=True, device_map=args.device_map)
    if args.use_qlora:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        load_kwargs.update(dict(quantization_config=bnb_config))
    else:
        load_kwargs.update(
            dict(torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32)
        )

    model = AutoModelForCausalLM.from_pretrained(args.model_name, **load_kwargs)
    if args.use_qlora:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    if args.grad_checkpoint:
        # 关闭缓存并开启梯度检查点，进一步降低显存占用
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        # 让输入参与反向传播，避免 checkpoint 报 None grad
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    dataset = load_dataset("json", data_files=args.data_file, split="train")

    def preprocess(example):
        inst = example.get("instruction", "")
        inp = example.get("input", "")
        out = example.get("output", "")
        if inp:
            prompt = f"指令：{inst}\n输入：{inp}\n回答："
        else:
            prompt = f"指令：{inst}\n回答："
        text = prompt + out + tokenizer.eos_token
        tokenized = tokenizer(text, max_length=args.max_length, truncation=True)
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    tokenized_ds = dataset.map(preprocess, remove_columns=dataset.column_names)
    data_collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        save_steps=200,
        save_total_limit=2,
        logging_steps=20,
        bf16=not args.use_qlora,
        optim="paged_adamw_32bit" if args.use_qlora else "adamw_torch",
        report_to="none",
        gradient_checkpointing=args.grad_checkpoint,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=data_collator,
    )

    trainer.train()
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

if __name__ == "__main__":
    main()
