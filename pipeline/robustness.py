"""Paraphrasing and stress data for Project 3.

Source: nlp1-student/part3/utils/paraphrase.py:DipperParaphraser.
The authors' original class and credit are kept; device/revision loading changes
are marked below. Sampling, hypothesis-only candidates, manual review and HANS
loading are our additions. HANS: McCoy, Pavlick and Linzen (2019),
https://github.com/tommccoy1/hans (MIT license).
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

import time
import json
import os

import nltk
from nltk.tokenize import sent_tokenize
import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration, set_seed
from huggingface_hub import resolve_revision
from pathlib import Path
from collections import Counter
from .part3_data import read_records, write_json, balanced_sample, digest

# Our addition: respect a configured NLTK location without the tutorial account path.
if os.environ.get("NLTK_DATA"):
    nltk.data.path.insert(0, os.environ["NLTK_DATA"])


#This coding block for the DipperParaphraser class is borrowed by the authors of the original paper as the suggested
#method to use their model. See https://huggingface.co/kalpeshk2011/dipper-paraphraser-xxl for more details.
class DipperParaphraser(object):
    def __init__(self, model="kalpeshk2011/dipper-paraphraser-xxl", verbose=True, device="cuda", revision=None):
        time1 = time.time()
        # Our addition: pin both resources and use the requested device.
        self.device = torch.device(device)
        self.model_revision = resolve_revision(model, revision=revision).resolved
        self.tokenizer_revision = resolve_revision("google/t5-v1_1-xxl").resolved
        self.tokenizer = T5Tokenizer.from_pretrained("google/t5-v1_1-xxl", revision=self.tokenizer_revision)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = T5ForConditionalGeneration.from_pretrained(model, revision=self.model_revision, torch_dtype=dtype)
        if verbose:
            print(f"{model} model loaded in {time.time() - time1}")
        self.model.to(self.device)
        self.model.eval()

    def paraphrase(self, input_text, lex_diversity, order_diversity, prefix="", sent_interval=3, **kwargs):
        """Paraphrase a text using the DIPPER model.

        Args:
            input_text (str): The text to paraphrase. Make sure to mark the sentence to be paraphrased between <sent> and </sent> blocks, keeping space on either side.
            lex_diversity (int): The lexical diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
            order_diversity (int): The order diversity of the output, choose multiples of 20 from 0 to 100. 0 means no diversity, 100 means maximum diversity.
            **kwargs: Additional keyword arguments like top_p, top_k, max_length.
        """
        assert lex_diversity in [0, 20, 40, 60, 80, 100], "Lexical diversity must be one of 0, 20, 40, 60, 80, 100."
        assert order_diversity in [0, 20, 40, 60, 80, 100], "Order diversity must be one of 0, 20, 40, 60, 80, 100."

        lex_code = int(100 - lex_diversity)
        order_code = int(100 - order_diversity)

        input_text = " ".join(input_text.split())
        sentences = sent_tokenize(input_text)
        prefix = " ".join(prefix.replace("\n", " ").split())
        output_text = ""

        for sent_idx in range(0, len(sentences), sent_interval):
            curr_sent_window = " ".join(sentences[sent_idx:sent_idx + sent_interval])
            final_input_text = f"lexical = {lex_code}, order = {order_code}"
            if prefix:
                final_input_text += f" {prefix}"
            final_input_text += f" <sent> {curr_sent_window} </sent>"

            final_input = self.tokenizer([final_input_text], return_tensors="pt")
            final_input = {k: v.to(self.device) for k, v in final_input.items()}

            with torch.inference_mode():
                outputs = self.model.generate(**final_input, **kwargs)
            outputs = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            prefix += " " + outputs[0]
            output_text += " " + outputs[0]

        return output_text


def generate_candidates(input_path, output_dir, device="cuda", per_class=100, seed=0,
                        lex_diversity=40, order_diversity=20, revision=None):
    """Our addition: keep the premise fixed; don't expose classifier predictions in review."""
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    originals = read_records(input_path)
    if any(r["dataset_split"] != "validation_matched" for r in originals):
        raise ValueError("Use the fixed matched evaluation set after freezing settings")
    selected = balanced_sample(originals, per_class, seed)
    set_seed(seed)
    dp = DipperParaphraser(device=device, revision=revision)
    settings = {"lex_diversity": lex_diversity, "order_diversity": order_diversity,
                "do_sample": True, "top_p": 0.75, "max_new_tokens": 256}
    write_json(output / "config.json", {
        "source": str(Path(input_path).resolve()), "source_sha256": digest(input_path),
        "seed": seed, "per_class": per_class, "model": "kalpeshk2011/dipper-paraphraser-xxl",
        "resolved_model_revision": dp.model_revision, "tokenizer_revision": dp.tokenizer_revision,
        "settings": settings, "review": "Judge meaning and NLI label before looking at classifier predictions",
    })
    # Save each candidate immediately so an interrupted long run remains inspectable.
    candidates = []
    for i, row in enumerate(selected):
        text = dp.paraphrase(row["hypothesis"], **settings).strip()
        unchanged = " ".join(text.split()) == " ".join(row["hypothesis"].split())
        candidates.append({**row, "id": row["id"] + ":paraphrase", "original_id": row["id"],
                           "original_hypothesis": row["hypothesis"], "hypothesis": text,
                           "review_status": "unchanged" if unchanged else "pending",
                           "meaning_preserved": None, "label_preserved": None, "review_notes": ""})
        write_json(output / "candidates" / f"{i:04d}.json", candidates[-1])
    write_json(output / "review.json", candidates)
    return output / "review.json"


def export_review(review_path, original_path, output_dir):
    """Our addition: only accepted, nonempty, changed, label-preserving pairs enter scoring."""
    reviewed = read_records(review_path)
    originals = {r["id"]: r for r in read_records(original_path)}
    seen, accepted = set(), []
    for row in reviewed:
        if row["original_id"] in seen:
            raise ValueError("Only one candidate per original is allowed")
        seen.add(row["original_id"])
        original = originals[row["original_id"]]
        if any(row[k] != original[k] for k in ("premise", "label", "dataset_split")) or row["original_hypothesis"] != original["hypothesis"]:
            raise ValueError("Original inputs or gold label changed during review")
        if row["review_status"] not in ("accepted", "rejected", "unchanged"):
            raise ValueError("Finish every pending review before exporting")
        if row["review_status"] == "accepted":
            if row["meaning_preserved"] is not True or row["label_preserved"] is not True:
                raise ValueError("Acceptance requires explicit meaning_preserved and label_preserved=true")
            if not row["hypothesis"].strip() or " ".join(row["hypothesis"].split()) == " ".join(original["hypothesis"].split()):
                raise ValueError("Accepted paraphrases must be nonempty and changed")
            accepted.append(row)
    if not accepted:
        raise ValueError("No accepted paraphrases")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "accepted.json", accepted)
    write_json(output / "originals.json", [originals[r["original_id"]] for r in accepted])
    write_json(output / "review-summary.json", {
        "counts": dict(Counter(r["review_status"] for r in reviewed)),
        "accepted_label_counts": dict(Counter(r["label"] for r in accepted)),
        "review_sha256": digest(review_path), "original_sha256": digest(original_path),
        "limitation": "Manual acceptance is a judgement, not proof that every gold label is preserved.",
    })


def prepare_hans(output_dir, per_subcase=100, seed=0, tsv_path=None, revision=None):
    """Our addition: fixed stratified sample of the HANS evaluation set, never its training set."""
    import csv
    from hashlib import sha256
    from urllib.request import Request, urlopen
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    if tsv_path is None:
        if revision is None:
            with urlopen(Request("https://api.github.com/repos/tommccoy1/hans/commits/master",
                                 headers={"User-Agent": "NLP1-project3"})) as response:
                revision = json.load(response)["sha"]
        url = f"https://raw.githubusercontent.com/tommccoy1/hans/{revision}/heuristics_evaluation_set.txt"
        with urlopen(url) as response:
            content = response.read()
    else:
        url = str(Path(tsv_path).resolve())
        content = Path(tsv_path).read_bytes()
    fingerprint = sha256(content).hexdigest()
    records = []
    for i, row in enumerate(csv.DictReader(content.decode("utf-8-sig").splitlines(), delimiter="\t")):
        if row["gold_label"] not in ("entailment", "non-entailment"):
            raise ValueError("Unexpected HANS label")
        records.append({"id": f"hans:{fingerprint}:{i}", "dataset": "HANS", "task": "hans",
                        "dataset_split": "hans_evaluation", "source_row_index": i, "pairID": row["pairID"],
                        "premise": row["sentence1"], "hypothesis": row["sentence2"],
                        "label": 0 if row["gold_label"] == "entailment" else 1,
                        **{k: row[k] for k in ("heuristic", "subcase", "template")}})
    if len({r["subcase"] for r in records}) != 30:
        raise ValueError("Expected all 30 HANS subcases")
    selected = balanced_sample(records, per_subcase, seed, "subcase")
    write_json(output / "hans.json", selected)
    write_json(output / "config.json", {
        "source": url, "revision": revision, "sha256": fingerprint, "seed": seed,
        "per_subcase": per_subcase, "n_examples": len(selected),
        "credit": "McCoy, Pavlick and Linzen (2019), Right for the Wrong Reasons; HANS (MIT)",
        "citation": "https://github.com/tommccoy1/hans",
        "scoring": "Binary: entailment=0; neutral/contradiction predictions become non-entailment=1; invalid=-1",
    })
    output.joinpath("heuristics_evaluation_set.txt").write_bytes(content)


if __name__ == "__main__":
    import sys
    from .part3_experiments import main
    main(["paraphrase", *sys.argv[1:]])
