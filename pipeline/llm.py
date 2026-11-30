"""Course generation class and MNLI response parser for Project 3.

Source: nlp1-student/part3/utils/generate.py:Generation and
parse_generated_string. We adapt MNLI messages, context-length checks, precision,
revision recording, and greedy settings. Other course code and its comments are
retained. Comments at changed blocks explain our additions informally.
The parser requires a complete A/B/C answer for MNLI.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).

The course script body is copied separately into run_part3.py.
"""

# Import relevant packages
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, set_seed
from peft import PeftModel
from huggingface_hub import resolve_revision
from .prompts import build_messages

class Generation:
    def __init__(self, model_name: str, device: str,
                max_new_tokens: int = 8, use_bf16: bool = True, adapter_path: str = None,
                revision: str | None = None):
        
        self.device = torch.device(device)  # Recognise cuda:0 as a CUDA device too.
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        self.max_new_tokens = max_new_tokens  # Eight tokens is enough room for our short answer.
        self.adapter_path = adapter_path
        self.requested_revision = revision  # We can pin a model commit for repeat runs.
        self.demonstrations = []  # Our addition: the runner freezes these for a whole run.
        self.tokenizer, self.model = self._load_tokenizer_and_model(
            model_name, use_bf16=use_bf16, adapter_path=adapter_path
        )
        limits = [self.model.config.max_position_embeddings, self.tokenizer.model_max_length]
        self.context_limit = min(limit for limit in limits if isinstance(limit, int) and limit > 0)  # Respect both limits.
        self.model.eval()

    def _load_tokenizer_and_model(self, model_name: str, use_bf16: bool, adapter_path: str):
        kwargs = {}
        self.use_bf16 = False
        if use_bf16 and self.device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(self.device):
                self.use_bf16 = torch.cuda.is_bf16_supported()  # Check the GPU we actually selected.
        kwargs["torch_dtype"] = torch.bfloat16 if self.use_bf16 else torch.float32  # Use float32 otherwise.
        
        if model_name == "llama-3b-instruct":
            mid = "meta-llama/Llama-3.2-3B-Instruct"
        elif model_name == "qwen-0.5b-instruct":
            mid = "Qwen/Qwen2.5-0.5B-Instruct"
        elif model_name == "qwen-0.5b-instruct-ft-lora":
            mid = "Qwen/Qwen2.5-0.5B-Instruct"
        else:
            raise ValueError(f"Model {model_name} not found")

        self.model_id = mid  # Keep the model name with the run information.
        if "ft-lora" in model_name and adapter_path is None:
            raise ValueError("adapter_path is required for a fine-tuned model")
        self.model_revision = resolve_revision(mid, revision=self.requested_revision).resolved  # Pin the actual commit before loading.
        base_model = AutoModelForCausalLM.from_pretrained(mid, revision=self.model_revision, **kwargs)
        if adapter_path is not None:
            adapter_path = self.adapter_path
            model = PeftModel.from_pretrained(base_model, adapter_path)
            tokenizer = AutoTokenizer.from_pretrained(adapter_path)
        else:       
            tokenizer = AutoTokenizer.from_pretrained(mid, revision=self.model_revision)  # Same commit as the model.
            model = base_model

        # Left-padding is required for correct batched generation with decoder-only LMs
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        
        model.to(self.device)
        return tokenizer, model

    def _prompt_ids(self, question: str | tuple[str, str], instruction: str) -> list:
        # The system message gives the rules; the user message holds one example.
        messages = build_messages(question, instruction, demonstrations=self.demonstrations)  # Same formatting as training.
        # Let the tokenizer add the model-specific chat markers and turn text into IDs.
        t = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=False,  # Ask for token IDs directly.
        )
        # The next checks unwrap the result into the list expected by the course code.
        if isinstance(t, dict):
            t = t["input_ids"]
        if isinstance(t, torch.Tensor):
            t = t.tolist()  # Also unwrap a tensor stored inside input_ids.
        # apply_chat_template may return a nested batch of size 1
        if len(t) > 0 and isinstance(t[0], list):
            t = t[0]
        if len(t) + self.max_new_tokens > self.context_limit:
            # Count the whole prompt plus room for the answer; never chop off the hypothesis.
            raise ValueError(
                f"Prompt has {len(t)} tokens and needs {self.max_new_tokens} output tokens, "
                f"but the context limit is {self.context_limit}. Shorten the prompt."
            )
        return t

    def _inputs(self, question: str | tuple[str, str], instruction: str) -> torch.Tensor:
        return torch.tensor([self._prompt_ids(question, instruction)], device=self.device)

    def _batch_inputs(self, questions: list, instruction: str):
        if not questions:
            raise ValueError("Provide at least one question")  # Padding an empty batch cannot work.
        # Same instruction for the batch; each question gets its own token sequence.
        input_ids_list = [self._prompt_ids(q, instruction) for q in questions]
        # Make the sequences equally long so they fit together in a tensor.
        padded = self.tokenizer.pad(
            {"input_ids": input_ids_list},
            padding=True,
            return_tensors="pt",
        )
        # Move IDs and the padding mask to the device where the model is running.
        return (
            padded["input_ids"].to(self.device),
            padded["attention_mask"].to(self.device),
        )

    def _gen_kw(self):
        return {
            "max_new_tokens": self.max_new_tokens,
            "num_beams": 1,
            "pad_token_id": self.tokenizer.pad_token_id,
            "use_cache": True,
        }

    def _decode_new_tokens(self, outputs: torch.Tensor, input_len: int):
        generated_tokens = outputs[:, input_len:]
        generated_strings = self.tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True
        )
        return generated_tokens, generated_strings

    def generate_greedy(self, question: str | tuple[str, str], instruction: str):
        generated_tokens, generated_strings = self.generate_greedy_batch(
            [question], instruction
        )
        return generated_tokens, generated_strings[0]

    def generate_greedy_batch(self, questions: list, instruction: str):
        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=False,  # Greedy decoding; leave sampling settings in generate_samples_batch.
                **self._gen_kw(),
            )
        return self._decode_new_tokens(outputs, input_ids.shape[-1])

    def generate_samples(self, question: str | tuple[str, str], instruction: str, num_return_sequences: int = 1, seed: int = 42,
                         temperature: float = 1.0, top_p: float = 1.0):
        generated_tokens, generated_strings = self.generate_samples_batch(
            [question],
            instruction,
            num_return_sequences=num_return_sequences,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return generated_tokens, generated_strings

    def generate_samples_batch(
        self,
        questions: list,
        instruction: str,
        num_return_sequences: int = 1,
        seed: int = 42,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ):
        torch.manual_seed(seed)
        set_seed(seed)

        input_ids, attention_mask = self._batch_inputs(questions, instruction)
        with torch.inference_mode():
            outputs = self.model.generate(
                input_ids,
                attention_mask=attention_mask,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                num_return_sequences=num_return_sequences,
                **self._gen_kw(),
            )

        generated_tokens, generated_strings = self._decode_new_tokens(
            outputs, input_ids.shape[-1]
        )
        # Flatten to one string per prompt when num_return_sequences == 1
        if num_return_sequences == 1:
            return generated_tokens, generated_strings

        # Group strings per prompt: [s0_r0, s0_r1, ..., s1_r0, ...]
        grouped = []
        for i in range(len(questions)):
            start = i * num_return_sequences
            grouped.append(generated_strings[start : start + num_return_sequences])
        return generated_tokens, grouped

def parse_generated_string(generated_string: str) -> int:
    """Convert a single MNLI answer letter to its label, or -1 for invalid output."""
    answer = generated_string.strip()  # Allow whitespace around the answer.
    # MNLI: match the whole response. The course's substring checks could read
    # the A in 'Answer: B' as label 0. Extra words or multiple letters are invalid.
    if answer == "A":
        return 0
    elif answer == "B":
        return 1
    elif answer == "C":
        return 2
    else:
        return -1
