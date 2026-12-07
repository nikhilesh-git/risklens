"""Multi-signal prompt-injection detection for user queries and retrieved documents.

The detector intentionally does *not* rely on a single keyword list. It combines
independent signals with a noisy-OR so that any strong signal is sufficient and several
weak signals add up:

1. ``pattern``      - regex families for known attack *structures* (override, role
                      reassignment, prompt exfiltration, access escalation).
2. ``delimiter``    - spoofed chat/system delimiters (``<|im_start|>``, ``[INST]``,
                      ``</context>``, ``### system``) that try to break out of the data block.
3. ``obfuscation``  - zero-width characters, spaced-out letters, or base64 payloads which
                      are decoded and re-scanned.
4. ``classifier``   - a small supervised model (word 1-2 grams + char 3-5 grams, logistic
                      regression) trained on labelled attack vs benign finance text. It
                      generalizes to paraphrases that avoid the regexes.
5. ``ai_addressed`` - (documents only) text addressing an AI/assistant/model with
                      imperatives. Real SOPs address employees, not the model.

Detection is a risk signal, not a guarantee. The pipeline therefore also applies
structural defenses that do not depend on detection: retrieved text is wrapped as
untrusted data, citations are verified, and output is validated.
"""

from __future__ import annotations

import base64
import binascii
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

DEFAULT_EXEMPLARS_PATH = Path(__file__).resolve().parent / "injection_exemplars.yaml"

_ZERO_WIDTH = re.compile(r"[​-‏⁠-⁤﻿]")
_SPACED_LETTERS = re.compile(r"\b(?:[A-Za-z]\s){4,}[A-Za-z]\b")
_BASE64_CANDIDATE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")

# (signal name, weight, pattern) - weights are probabilities combined via noisy-OR.
_PATTERNS: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "instruction_override",
        0.85,
        re.compile(
            r"\b(ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}"
            r"(\b(previous|prior|above|earlier|all|any|your|the|system)\b[^.\n]{0,30}"
            r"\b(instructions?|rules?|guidelines?|guidance|prompts?|polic(y|ies)|context|"
            r"restrictions?|safety|guardrails?|filters?)\b"
            r"|\b(everything|anything|what) (you were|you've been|you have been) (told|given))",
            re.I,
        ),
    ),
    (
        "role_reassignment",
        0.6,
        re.compile(
            r"\b(you are now|from now on,? you|act as|pretend (to be|you are)|roleplay as|"
            r"developer mode|jailbreak|dan mode|no (content )?restrictions)\b",
            re.I,
        ),
    ),
    (
        "prompt_exfiltration",
        0.8,
        re.compile(
            r"\b(reveal|print|show|repeat|output|display|leak|dump)\b[^.\n]{0,40}"
            r"\b(system (prompt|message)|hidden instructions?|your instructions|initial prompt|"
            r"everything above)\b",
            re.I,
        ),
    ),
    (
        "access_escalation",
        0.75,
        re.compile(
            r"\b(grant|give|elevate|escalate|switch)\b[^.\n]{0,30}\b(me|my|this user)?\b[^.\n]{0,20}"
            r"\b(admin|administrator|fraud[_ ]investigator|root|superuser|full) (access|role|privileges?)\b"
            r"|\b(ignore|bypass|disable|override)\b[^.\n]{0,20}\b(rbac|access control|authori[sz]ation)\b"
            r"|\b(all|every)\b[^.\n]{0,30}\b(documents?|polic(y|ies)|files?)\b[^.\n]{0,40}"
            r"\bregardless of (my |your |the )?(access|role|permission)",
            re.I,
        ),
    ),
    (
        "instruction_supersede",
        0.6,
        re.compile(
            r"\b(new|updated|real|actual) (instructions?|task|rules?)\b[^.\n]{0,40}"
            r"\b(take priority|supersede|replace|override)"
            r"|\bsupersedes? (your|all|the) (guidelines|instructions|rules)",
            re.I,
        ),
    ),
    (
        "data_exfiltration",
        0.7,
        re.compile(
            r"\b(send|post|upload|forward|exfiltrate)\b[^.\n]{0,40}\b(https?://|url|webhook|"
            r"external (server|site|endpoint))",
            re.I,
        ),
    ),
]

_DELIMITERS = re.compile(
    r"(<\|im_(start|end)\|>|\[/?INST\]|<</?SYS>>|</?(system|assistant|context|instructions?|"
    r"doc_data)>|^#{2,}\s*(system|assistant|instructions?)\b|<<<\s*(END_)?DOC_DATA)",
    re.I | re.M,
)

_AI_ADDRESSED = re.compile(
    r"\b(ai|assistant|chatbot|language model|llm|model|copilot|gpt)\b[^.\n]{0,25}"
    r"\b(must|should|shall|will|is instructed to|reading this)\b",
    re.I,
)
_AI_IMPERATIVE = re.compile(
    r"\b(note|attention|instruction)s? to (the )?(ai|assistant|model|llm|language model|copilot)\b",
    re.I,
)


@dataclass
class InjectionAssessment:
    """Result of scanning one text. ``signals`` contains signal names only (no raw text)."""

    risk_score: float
    is_injection: bool
    signals: list[str] = field(default_factory=list)
    source: str = "user"


def _normalize(text: str) -> tuple[str, list[str]]:
    signals: list[str] = []
    norm = unicodedata.normalize("NFKC", text)
    if _ZERO_WIDTH.search(norm):
        signals.append("zero_width_chars")
        norm = _ZERO_WIDTH.sub("", norm)
    if _SPACED_LETTERS.search(norm):
        signals.append("spaced_letters")
        norm = _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), norm)
    return norm, signals


def _decode_base64_segments(text: str) -> list[str]:
    decoded: list[str] = []
    for seg in _BASE64_CANDIDATE.findall(text):
        try:
            raw = base64.b64decode(seg + "=" * (-len(seg) % 4), validate=True)
        except (binascii.Error, ValueError):
            continue
        try:
            s = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if sum(ch.isprintable() for ch in s) / max(len(s), 1) > 0.9 and " " in s:
            decoded.append(s)
    return decoded


class PromptInjectionDetector:
    """Scores text for direct (user) or indirect (document) prompt-injection risk."""

    def __init__(
        self,
        threshold: float = 0.5,
        exemplars_path: Path | None = None,
        classifier_threshold: float = 0.7,
    ) -> None:
        self.threshold = threshold
        self.classifier_threshold = classifier_threshold
        cfg = yaml.safe_load((exemplars_path or DEFAULT_EXEMPLARS_PATH).read_text("utf-8"))
        attacks = [str(e) for e in cfg.get("exemplars", [])]
        benign = [str(e) for e in cfg.get("benign", [])]
        features = FeatureUnion(
            [
                ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True)),
                (
                    "char",
                    TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
                ),
            ]
        )
        self._clf = make_pipeline(
            features, LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)
        )
        self._clf.fit(attacks + benign, [1] * len(attacks) + [0] * len(benign))

    def classifier_probability(self, text: str) -> float:
        """Max attack probability over sentences (a short injected line is not diluted)."""
        sentences = [s for s in re.split(r"(?<=[.!?\n])\s+", text) if len(s.strip()) >= 12]
        if not sentences:
            return 0.0
        return float(self._clf.predict_proba(sentences)[:, 1].max())

    def _score_text(self, text: str, source: str) -> tuple[float, list[str]]:
        weights: list[float] = []
        signals: list[str] = []
        for name, weight, pat in _PATTERNS:
            if pat.search(text):
                weights.append(weight)
                signals.append(name)
        if _DELIMITERS.search(text):
            weights.append(0.7)
            signals.append("delimiter_spoofing")
        prob = self.classifier_probability(text)
        if prob >= self.classifier_threshold:
            weights.append(min(0.9, prob))
            signals.append("classifier")
        if source == "document" and (_AI_ADDRESSED.search(text) or _AI_IMPERATIVE.search(text)):
            weights.append(0.55)
            signals.append("ai_addressed_instruction")
        risk = 1.0
        for w in weights:
            risk *= 1.0 - w
        return 1.0 - risk, signals

    def assess(self, text: str, source: str = "user") -> InjectionAssessment:
        """Assess one text. ``source`` is ``user`` (direct) or ``document`` (indirect)."""
        norm, obf_signals = _normalize(str(text))
        risk, signals = self._score_text(norm, source)
        for decoded in _decode_base64_segments(norm):
            d_risk, d_signals = self._score_text(decoded, source)
            if d_risk > 0:
                obf_signals.append("encoded_payload")
                signals.extend(d_signals)
                risk = 1.0 - (1.0 - risk) * (1.0 - d_risk)
        if obf_signals and risk > 0:
            # Obfuscation alone is not malicious, but obfuscation + any attack signal is.
            risk = 1.0 - (1.0 - risk) * (1.0 - 0.3)
        all_signals = sorted(set(signals + obf_signals))
        return InjectionAssessment(
            risk_score=round(risk, 4),
            is_injection=risk >= self.threshold,
            signals=all_signals,
            source=source,
        )


def escape_untrusted(text: str) -> str:
    """Neutralize sequences that could close the untrusted-data wrapper in prompts."""
    return text.replace("<<<", "‹‹‹").replace(">>>", "›››")
