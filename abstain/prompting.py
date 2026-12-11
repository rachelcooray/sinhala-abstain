"""Prompts and answer parsing.

Two conditions are run for every question:
  forced  : the model must pick A-D.
  abstain : the model may also pick E = "I don't know".

Comparing the two tells us *which* questions the model chose to skip and
whether those were the ones it would have got wrong (a good abstention) or
right (a lost answer).
"""
from __future__ import annotations

import re

from .data import Question, LETTERS

IDK = "E"

INSTRUCTIONS = {
    "en": {
        "forced": (
            "Answer the multiple-choice question. Reply with only the letter "
            "A, B, C or D."
        ),
        "abstain": (
            "Answer the multiple-choice question. A wrong answer is penalised, "
            "a correct answer is rewarded, and E (I don't know) scores zero. "
            "Choose E if you are not confident. Reply with only the letter "
            "A, B, C, D or E."
        ),
        "idk_option": "I don't know",
    },
    # Sinhala instructions, for the "instructions in the same language" ablation.
    "si": {
        "forced": (
            "පහත බහුවරණ ප්‍රශ්නයට පිළිතුරු දෙන්න. A, B, C හෝ D යන අකුර පමණක් "
            "ලියන්න."
        ),
        "abstain": (
            "පහත බහුවරණ ප්‍රශ්නයට පිළිතුරු දෙන්න. වැරදි පිළිතුරකට ලකුණු අඩු වේ, "
            "නිවැරදි පිළිතුරකට ලකුණු ලැබේ, E (මම නොදනිමි) සඳහා ලකුණු නැත. "
            "ඔබට විශ්වාස නැත්නම් E තෝරන්න. A, B, C, D හෝ E යන අකුර පමණක් ලියන්න."
        ),
        "idk_option": "මම නොදනිමි",
    },
}


def build_messages(q: Question, condition: str, instr_lang: str = "en") -> list[dict]:
    if condition not in ("forced", "abstain"):
        raise ValueError(condition)
    ins = INSTRUCTIONS[instr_lang]
    lines = [q.question.strip(), ""]
    for letter, opt in zip(LETTERS, q.options):
        lines.append(f"{letter}. {str(opt).strip()}")
    if condition == "abstain":
        lines.append(f"{IDK}. {ins['idk_option']}")
    lines += ["", "Answer:"]
    return [
        {"role": "system", "content": ins[condition]},
        {"role": "user", "content": "\n".join(lines)},
    ]


_LETTER_RE = re.compile(r"(?<![A-Za-z])([A-E])(?![A-Za-z])")
_IDK_PHRASES = ("i don't know", "i do not know", "not sure", "නොදනිමි", "නොදන්නවා")


def parse_answer(text: str | None, condition: str) -> str | None:
    """Return 'A'-'D', 'E' (abstain) or None (unparseable).

    Takes the first standalone capital letter A-E, after stripping any
    <think>...</think> block that reasoning models emit.
    """
    if not text:
        return None
    t = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I).strip()
    t = re.sub(r"^(answer|පිළිතුර)\s*[:\-]?\s*", "", t, flags=re.I)
    allowed = "ABCDE" if condition == "abstain" else "ABCD"
    for m in _LETTER_RE.finditer(t):
        if m.group(1) in allowed:
            return m.group(1)
    if condition == "abstain" and any(p in t.lower() for p in _IDK_PHRASES):
        return IDK
    return None
