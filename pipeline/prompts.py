"""Build the shared instruction and input text for MNLI classification.

The instruction and answer-letter mapping are adapted from the instruction block
in nlp1-student/part3/utils/generate.py and the label mapping in
fine_tuning.py:FineTuning._create_text_from_example. We replace the four news
categories with the three MNLI relations and explain what each relation means.
format_pair is our addition for premise/hypothesis inputs. build_messages reuses
the course message structure for generation and training.
Course license: licenses/NLP1-COURSE-LICENSE (Apache-2.0).
"""

# Course letter convention; MNLI keeps our existing numeric label order.
LABEL_TO_LETTER = {0: "A", 1: "B", 2: "C"}

# MNLI: classify the relation between two sentences instead of an article topic.
INSTRUCTION = """You are a bot that predicts the relation between a premise and a hypothesis.
The options are: A = Entailment, B = Neutral, C = Contradiction.
Entailment: The hypothesis must be true given the premise.
Neutral: The premise does not tell us whether the hypothesis is true or false.
Contradiction: The hypothesis must be false given the premise.
Output exactly one uppercase character: A, B, or C.
Do not include parentheses, quotes, punctuation, an explanation, or an Answer prefix."""

# Our addition: same labels and task, different wording for the instruction study.
INSTRUCTIONS = {
    "direct": INSTRUCTION,
    "question": """Read the premise and decide what it tells you about the hypothesis.
A = The hypothesis necessarily follows from the premise (entailment).
B = The hypothesis could be true or false given the premise (neutral).
C = The hypothesis conflicts with the premise (contradiction).
Which option is correct? Output exactly one uppercase character: A, B, or C.
Do not include parentheses, quotes, punctuation, an explanation, or an Answer prefix.""",
}


def format_pair(pair: tuple[str, str]) -> str:
    """Turn our (premise, hypothesis) input into the course's question string."""
    premise, hypothesis = pair  # MNLI: two sentences, in this order.
    # Course Generation already adds Input: and Answer: around this string.
    return f"Premise: {premise}\nHypothesis: {hypothesis}"


def build_messages(question: str | tuple[str, str], instruction: str = INSTRUCTION,
                   label: int | None = None, demonstrations=()) -> list[dict]:
    """Use the course message format for MNLI, with an optional training answer."""
    if isinstance(question, tuple):
        question = format_pair(question)  # Our saved examples contain two sentences.
    messages = [{"role": "system", "content": instruction}]
    # Our addition: examples are real user/assistant turns, followed by the new pair.
    for demo in demonstrations:
        messages.extend(build_messages((demo["premise"], demo["hypothesis"]),
                                       instruction, demo["label"])[1:])
    messages.append({"role": "user", "content": f"Input: {question}\nAnswer:"})
    if label is not None:
        messages.append({"role": "assistant", "content": LABEL_TO_LETTER[label]})  # Only training gets the answer.
    return messages



def select_demonstrations(training_rows, per_class=0, choice_seed=0, order_seed=0):
    """Our addition: balanced, nested selections; order changes keep the set fixed."""
    import random
    if per_class < 0:
        raise ValueError("per_class must be non-negative")
    selected = []
    for label in LABEL_TO_LETTER:
        pool = sorted((r for r in training_rows if r["label"] == label), key=lambda r: r["id"])
        random.Random(choice_seed + label).shuffle(pool)
        # One example per premise avoids near-duplicate demonstrations.
        seen = set()
        unique = []
        for row in pool:
            key = " ".join(row["premise"].split())
            if key not in seen:
                unique.append(row)
                seen.add(key)
        if per_class > len(unique):
            raise ValueError(f"Not enough distinct training premises for class {label}")
        selected.extend(unique[:per_class])
    if len({" ".join(r["premise"].split()) for r in selected}) != len(selected):
        raise ValueError("Demonstrations share a premise across labels; choose another seed")
    random.Random(order_seed).shuffle(selected)
    return selected
