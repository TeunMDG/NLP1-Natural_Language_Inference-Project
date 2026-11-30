"""LoRA training adapted from nlp1-student/part3/utils/fine_tuning.py.

The course FineTuning class, PEFT setup, chat formatting and adapter/log exports
are retained. Our additions: MNLI data, pinned loading through Generation,
answer-only labels, no truncation, seed control, fresh adapters and resource logs.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

from pathlib import Path
from time import perf_counter

from datasets import Dataset
import torch
from peft import LoraConfig, get_peft_model
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from .llm import Generation
from .prompts import build_messages, INSTRUCTION
from .part3_data import write_json


class AnswerCollator:
    """Our addition: pad inputs with pad IDs, but pad loss labels with -100."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, examples):
        batch = self.tokenizer.pad(
            [{"input_ids": e["input_ids"], "attention_mask": [1] * len(e["input_ids"])}
             for e in examples], padding=True, return_tensors="pt")
        width = batch["input_ids"].shape[1]
        batch["labels"] = torch.tensor([
            list(e["labels"]) + [-100] * (width - len(e["labels"])) for e in examples
        ], dtype=torch.long)
        return batch


class FineTuning:
    def __init__(self, device: str, model_name: str, use_bf16: bool = True,
                 revision=None, seed=0, max_length=2048, instruction=INSTRUCTION):
        self.device = torch.device(device)
        self.model_name = model_name
        self.seed = seed
        self.max_length = max_length
        self.instruction = instruction
        self._trained = False
        set_seed(seed)  # Our addition: includes adapter initialisation, not just data sampling.
        self._load_tokenizer_and_model(use_bf16, revision)

    def _load_tokenizer_and_model(self, use_bf16, revision):
        # Load the tokenizer and model
        gen = Generation(self.model_name, str(self.device), use_bf16=use_bf16, revision=revision)
        self.tokenizer, self.model = gen.tokenizer, gen.model
        self.model_id, self.model_revision = gen.model_id, gen.model_revision
        self.use_bf16 = gen.use_bf16
        self.max_length = min(self.max_length, gen.context_limit)
        self.tokenizer.padding_side = "right"  # MNLI: training pads on the right; generation uses left padding.

    def load_lora_config(self, r=8, lora_alpha=16, lora_dropout=0.05,
                         target_modules=None, bias="none", task_type="CAUSAL_LM"):
        # Configure LoRA parameters
        self.lora_config = LoraConfig(
            r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
            bias=bias, task_type=task_type,
        )

    def load_training_arguments(self, output_dir, num_train_epochs=1,
                                per_device_train_batch_size=4, per_device_eval_batch_size=4,
                                learning_rate=2e-4, logging_steps=50, save_strategy="no",
                                report_to="none", eval_steps=100, eval_strategy="epoch",
                                save_steps=100, gradient_accumulation_steps=8):
        # Configure training parameters
        self.training_args = SFTConfig(
            output_dir=str(output_dir), num_train_epochs=num_train_epochs,
            per_device_train_batch_size=per_device_train_batch_size,
            per_device_eval_batch_size=per_device_eval_batch_size, learning_rate=learning_rate,
            eval_strategy=eval_strategy, eval_steps=eval_steps, save_strategy=save_strategy,
            save_steps=save_steps, logging_steps=logging_steps, report_to=report_to,
            bf16=self.use_bf16, fp16=False, use_cpu=self.device.type == "cpu",
            seed=self.seed, data_seed=self.seed, gradient_accumulation_steps=gradient_accumulation_steps,
            # Our addition: labels are already masked below, so TRL must leave them alone.
            dataset_kwargs={"skip_prepare_dataset": True}, max_length=None,
            packing=False, remove_unused_columns=False, gradient_checkpointing=False,
            disable_tqdm=False,
        )

    def _prepare_peft_model(self):
        # Load a new LoRA adapter for each fold; unload any previous adapter without merging
        # so base weights stay as the original pretrained model.
        if hasattr(self.model, "unload"):
            self.model = self.model.unload()
        self.model = get_peft_model(self.model, self.lora_config)
        self.model.to(self.device)
        self.model.print_trainable_parameters()

    def _create_text_from_example(self, example):
        # MNLI: keep the shared message format and one correct answer letter.
        return build_messages((example["premise"], example["hypothesis"]),
                              self.instruction, label=example["label"])

    def _format_chat(self, example):
        # Format the training and validation prompts
        return {"text": self.tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False)}

    def _tokenize(self, example):
        # Our addition: mask the whole prompt, keeping the answer and end-of-turn tokens.
        messages = self._create_text_from_example(example)
        prefix = self.tokenizer.apply_chat_template(
            messages[:-1], tokenize=True, add_generation_prompt=True, return_dict=False)
        full = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, return_dict=False)
        if full[:len(prefix)] != prefix or len(full) <= len(prefix):
            raise ValueError(f"Chat template does not preserve the answer boundary: {example['id']}")
        if len(full) > self.max_length:
            raise ValueError(f"{example['id']} needs {len(full)} tokens (limit {self.max_length}); no truncation applied")
        return {"input_ids": full, "labels": [-100] * len(prefix) + full[len(prefix):]}

    def train(self, training_set, validation_set, fold, output_dir):
        if self._trained:
            raise RuntimeError("Create a new FineTuning instance for each configuration/seed")
        self._trained = True
        # Create the training and validation prompts
        training_dataset = Dataset.from_list([self._tokenize(x) for x in training_set])
        validation_dataset = (Dataset.from_list([self._tokenize(x) for x in validation_set])
                              if validation_set else None)
        self._prepare_peft_model()
        # Create the data collator
        data_collator = AnswerCollator(self.tokenizer)
        # Train the LoRA adapter
        trainer = SFTTrainer(model=self.model, args=self.training_args,
                             train_dataset=training_dataset, eval_dataset=validation_dataset,
                             data_collator=data_collator, processing_class=self.tokenizer)
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        trainer.train()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = perf_counter() - start
        fold_dir = Path(output_dir)
        # Save train/eval losses logged during training
        write_json(fold_dir / "trainer_log_history.json", trainer.state.log_history)
        # Save the LoRA adapter
        self.model.save_pretrained(fold_dir / "lora-adapter")
        self.tokenizer.save_pretrained(fold_dir / "lora-adapter")
        #Save meta-data with arguments
        metadata = {"train_config": self.training_args.to_dict(),
                    "lora_config": self.lora_config.to_dict(), "model_name": self.model_name,
                    "model_id": self.model_id, "resolved_model_revision": self.model_revision,
                    "seed": self.seed, "fold": fold, "n_training": len(training_set),
                    "n_validation": len(validation_set), "instruction": self.instruction,
                    "max_length": self.max_length, "total_parameters": total,
                    "trainable_parameters": trainable, "trainable_fraction": trainable / total,
                    "training_seconds": seconds, "loss": "assistant answer and end-of-turn only",
                    "peak_gpu_memory_bytes": (torch.cuda.max_memory_allocated(self.device)
                                              if self.device.type == "cuda" else None)}
        write_json(fold_dir / "meta_data.json", metadata)
        return metadata


if __name__ == "__main__":
    # Our addition: one MNLI entry point replaces the tutorial-specific pickle CLI.
    import sys
    from .part3_experiments import main
    main(["train", *sys.argv[1:]])
