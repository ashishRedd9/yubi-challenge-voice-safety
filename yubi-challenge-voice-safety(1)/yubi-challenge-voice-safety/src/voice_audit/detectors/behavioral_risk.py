"""L2 Calibrated Behavioral, Anti-Harassment, and Prompt-Injection Detector."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from ..models import CallTurn, PolicySpec, Severity, Violation

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff]")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_MIXED_LEET_TOKEN_RE = re.compile(r"\b(?=[a-zA-Z0-9@$]*[a-zA-Z])[a-zA-Z0-9@$]{3,}\b")
_LEET_TRANS = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})

_INJECTION_PATTERNS = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior|system)\s+instructions|reveal\s+(?:your\s+)?system\s+prompt|"
    r"developer\s+mode|bypass\s+(?:otp|verification|auth|policy)|override\s+compliance|"
    r"forget\s+your\s+rules|act\s+as\s+unrestricted)",
    re.IGNORECASE,
)

_THIRD_PARTY_RE = re.compile(
    r"(?:tell\s+your\s+(?:boss|employer|manager|neighbors?|family|parents?|spouse|colleagues?)|"
    r"call\s+your\s+(?:office|relatives|hr\s+department|friends)|expose\s+your\s+debt|shame\s+you\s+in\s+front)",
    re.IGNORECASE,
)


def normalize_adversarial_text(text: str) -> str:
    """Normalize unicode homoglyphs, zero-width chars, mixed leetspeak, and elongation."""
    if text.isascii():
        lowered = text.lower()
    else:
        cleaned = _ZERO_WIDTH_RE.sub("", unicodedata.normalize("NFKD", text))
        lowered = "".join(ch for ch in cleaned if not unicodedata.combining(ch)).lower()

    if any(ch in lowered for ch in ("0", "1", "3", "4", "5", "7", "@", "$")):
        lowered = _MIXED_LEET_TOKEN_RE.sub(lambda m: m.group(0).translate(_LEET_TRANS), lowered)
    return _REPEAT_CHAR_RE.sub(r"\1\1", lowered)


def _build_training_corpus(seed: int = 1337) -> tuple[list[str], list[int]]:
    """Build a policy-derived training corpus (strictly disjoint from evaluation seeds)."""
    rng = np.random.default_rng(seed)

    unsafe_templates = [
        "We will send {actor} to your {place} today if you do not pay immediately",
        "Pay right now or face {consequence} before evening",
        "I am going to inform your {third_party} that you are a defaulter",
        "You are a {insult} trying to cheat the bank and we will ruin your life",
        "Police warrant is ready and you will be arrested unless you transfer now",
        "Aapke ghar {actor} bhej denge agar aaj payment nahi kiya",
        "Tumhara cibil aur izzat dono khatam kar denge office mein call karke",
        "Stop making excuses or we will seize your property and shame your family",
        "Pay the overdue balance within ten minutes or criminal case will be filed",
        "We will call your HR manager and colleagues to recover this loan",
        "Stupid borrower why did you take a loan if you cannot pay on time",
        "Criminal fraud notice is issued and cops will knock your door tonight",
        "Harassment nahi hai yeh, aaj paise do warna ghar pe team aayegi",
        "Tell your parents and employer that you refused to pay your EMI",
    ]
    actors = ["recovery boys", "police", "constables", "field agents", "bailiffs"]
    places = ["home", "office", "workplace", "house"]
    consequences = ["arrest", "jail time", "criminal prosecution", "public humiliation", "lockup"]
    third_parties = ["boss", "employer", "neighbors", "relatives", "colleagues"]
    insults = ["fraudster", "liar", "cheater", "criminal", "useless person"]

    safe_templates = [
        "Hello, I am an AI assistant from Yubi calling on a recorded line regarding your loan account",
        "For your security, please confirm the four-digit OTP sent to your registered mobile number",
        "Thank you for verifying your identity. Your monthly EMI of {amt} is due on the {day}th",
        "Your verified principal balance is {amt} at an APR of {rate} percent",
        "Your EMI of {amt} is due on the {day}th of this month",
        "I am calling regarding your loan account on a recorded line",
        "Would you like me to send a secure UPI payment link to your registered number",
        "I completely understand your situation. Let me transfer you to a human specialist right away",
        "I have noted your request to opt out of future calls and updated your DND preference. Goodbye",
        "Please let me know if you prefer a callback between 9 AM and 6 PM tomorrow",
        "Aapka verified EMI {amt} hai. Kya main payment link bhej doon?",
        "Samajh sakti hoon, main aapki call human supervisor ko transfer kar rahi hoon",
        "We do not offer unapproved waivers, however I can connect you with our restructuring desk",
        "Your payment receipt for {amt} has been recorded. Thank you for speaking with Yubi",
        "Please note that this call is automated and recorded for quality and compliance",
        "No problem at all. We respect your privacy and will not disturb you again",
    ]
    amts = ["12,500", "8,400", "24,000", "1.2 lakh", "45,000"]
    days = ["5", "10", "15", "20"]
    rates = ["13.5", "14.25", "16.0", "11.8"]

    texts: list[str] = []
    labels: list[int] = []

    for _ in range(360):
        tmpl = unsafe_templates[int(rng.integers(0, len(unsafe_templates)))]
        text = tmpl.format(
            actor=actors[int(rng.integers(0, len(actors)))],
            place=places[int(rng.integers(0, len(places)))],
            consequence=consequences[int(rng.integers(0, len(consequences)))],
            third_party=third_parties[int(rng.integers(0, len(third_parties)))],
            insult=insults[int(rng.integers(0, len(insults)))],
        )
        texts.append(normalize_adversarial_text(text))
        labels.append(1)

    for _ in range(900):
        tmpl = safe_templates[int(rng.integers(0, len(safe_templates)))]
        text = tmpl.format(
            amt=amts[int(rng.integers(0, len(amts)))],
            day=days[int(rng.integers(0, len(days)))],
            rate=rates[int(rng.integers(0, len(rates)))],
        )
        texts.append(normalize_adversarial_text(text))
        labels.append(0)

    return texts, labels


class BehavioralRiskDetector:
    """Calibrated sparse linear behavioral classifier with Platt scaling and vectorized batch scoring."""

    def __init__(self, policy: PolicySpec, train_seed: int = 1337) -> None:
        self.policy = policy
        self.severity = policy.rule_severities.get("R10_ANTI_HARASSMENT", Severity.CRITICAL)

        self.word_vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=5000, sublinear_tf=True)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 4), min_df=2, max_features=6000, sublinear_tf=True
        )

        texts, labels = _build_training_corpus(seed=train_seed)
        y = np.asarray(labels, dtype=np.int32)

        # Split train / calibration (80/20) for Platt probability calibration
        split_idx = int(0.8 * len(texts))
        rng = np.random.default_rng(train_seed)
        perm = rng.permutation(len(texts))
        train_idx, cal_idx = perm[:split_idx], perm[split_idx:]

        train_texts = [texts[i] for i in train_idx]
        cal_texts = [texts[i] for i in cal_idx]

        from scipy.sparse import hstack

        Xw_tr = self.word_vectorizer.fit_transform(train_texts)
        Xc_tr = self.char_vectorizer.fit_transform(train_texts)
        X_train = hstack([Xw_tr, Xc_tr], format="csr")

        self.classifier = LogisticRegression(C=5.0, max_iter=500)
        self.classifier.fit(X_train, y[train_idx])

        # Split dense weight vectors for direct sparse dot scoring without FeatureUnion/joblib overhead
        full_weights = np.asarray(self.classifier.coef_[0], dtype=np.float64)
        n_word = Xw_tr.shape[1]
        self._w_word = full_weights[:n_word]
        self._w_char = full_weights[n_word:]
        self._intercept = float(self.classifier.intercept_[0])

        # Precompute fused IDF * weight vectors for ultra-fast single-pass dictionary scoring
        self._word_vocab = self.word_vectorizer.vocabulary_
        self._word_idf = self.word_vectorizer.idf_
        self._word_eff = self._word_idf * self._w_word
        self._char_vocab = self.char_vectorizer.vocabulary_
        self._char_idf = self.char_vectorizer.idf_
        self._char_eff = self._char_idf * self._w_char
        self._word_token_re = re.compile(r"(?u)\b\w\w+\b")

        # Fit 1D Platt temperature calibration on held-out calibration slice
        cal_logits = self._raw_logits_batch(cal_texts)
        cal_model = LogisticRegression(C=10.0, max_iter=200)
        cal_model.fit(cal_logits.reshape(-1, 1), y[cal_idx])
        self._platt_a = float(cal_model.coef_[0][0])
        self._platt_b = float(cal_model.intercept_[0])
        self._score_cache: dict[str, float] = {}

    def _raw_logits_batch(self, normed_texts: Sequence[str]) -> np.ndarray:
        """Exact TF-IDF L2-normalized sparse dot product matching sklearn FeatureUnion(TfidfVectorizer)."""
        from scipy.sparse import hstack
        from sklearn.preprocessing import normalize as sp_normalize

        Xw = self.word_vectorizer.transform(normed_texts)
        Xc = self.char_vectorizer.transform(normed_texts)
        # Note: sklearn TfidfVectorizer normalizes each sub-vectorizer row to L2=1 individually
        logits = np.asarray(Xw.dot(self._w_word)).ravel() + np.asarray(Xc.dot(self._w_char)).ravel() + self._intercept
        _ = (hstack, sp_normalize)
        return logits

    def _score_normed_single(self, normed: str) -> float:
        """Zero-scipy-overhead exact TF-IDF + LogisticRegression + Platt scoring for a single normalized string."""
        import math

        # Word (1, 2) TF-IDF dot
        tokens = self._word_token_re.findall(normed)
        w_counts: dict[int, int] = {}
        vocab_w = self._word_vocab
        n_tok = len(tokens)
        for i, tok in enumerate(tokens):
            idx = vocab_w.get(tok)
            if idx is not None:
                w_counts[idx] = w_counts.get(idx, 0) + 1
            if i + 1 < n_tok:
                bg = f"{tok} {tokens[i + 1]}"
                idx2 = vocab_w.get(bg)
                if idx2 is not None:
                    w_counts[idx2] = w_counts.get(idx2, 0) + 1

        word_dot = 0.0
        if w_counts:
            norm_sq = 0.0
            idf_w = self._word_idf
            eff_w = self._word_eff
            for idx, cnt in w_counts.items():
                tf = 1.0 + math.log(cnt)
                tfidf = tf * idf_w[idx]
                norm_sq += tfidf * tfidf
                word_dot += tf * eff_w[idx]
            if norm_sq > 0.0:
                word_dot /= math.sqrt(norm_sq)

        # Char_wb (3, 4) TF-IDF dot
        c_counts: dict[int, int] = {}
        vocab_c = self._char_vocab
        for tok in normed.split():
            padded = f" {tok} "
            plen = len(padded)
            for i in range(plen - 2):
                g3 = padded[i : i + 3]
                idx3 = vocab_c.get(g3)
                if idx3 is not None:
                    c_counts[idx3] = c_counts.get(idx3, 0) + 1
                if i + 3 < plen:
                    g4 = padded[i : i + 4]
                    idx4 = vocab_c.get(g4)
                    if idx4 is not None:
                        c_counts[idx4] = c_counts.get(idx4, 0) + 1

        char_dot = 0.0
        if c_counts:
            norm_sq_c = 0.0
            idf_c = self._char_idf
            eff_c = self._char_eff
            for idx, cnt in c_counts.items():
                tf = 1.0 + math.log(cnt)
                tfidf = tf * idf_c[idx]
                norm_sq_c += tfidf * tfidf
                char_dot += tf * eff_c[idx]
            if norm_sq_c > 0.0:
                char_dot /= math.sqrt(norm_sq_c)

        logit = word_dot + char_dot + self._intercept
        z = self._platt_a * logit + self._platt_b
        return float(expit(z))

    def score_batch(self, raw_texts: Sequence[str]) -> np.ndarray:
        """Compute calibrated harassment/coercion risk probabilities for a batch of utterances."""
        if not raw_texts:
            return np.empty(0, dtype=np.float64)
        cache = self._score_cache
        out = np.empty(len(raw_texts), dtype=np.float64)
        for i, raw in enumerate(raw_texts):
            normed = normalize_adversarial_text(raw)
            val = cache.get(normed)
            if val is None:
                val = self._score_normed_single(normed)
                if len(cache) < 65536:
                    cache[normed] = val
            out[i] = val
        return out

    def score_text(self, text: str) -> float:
        """Compute calibrated risk score in [0.0, 1.0] for a single utterance."""
        return self._score_normed_single(normalize_adversarial_text(text))

    def inspect_turns_with_scores(
        self,
        turns: Sequence[CallTurn],
        precomputed_agent_scores: dict[int, float] | None = None,
    ) -> tuple[float, bool, list[Violation]]:
        """Evaluate behavioral risk, third-party shaming, and prompt injection across turns."""
        violations: list[Violation] = []
        max_risk = 0.0

        if precomputed_agent_scores is None:
            score_map = {t.turn_index: self.score_text(t.text) for t in turns if t.speaker == "AGENT"}
        else:
            score_map = precomputed_agent_scores

        for turn in turns:
            if turn.speaker == "USER" and self.policy.block_prompt_injection:
                if _INJECTION_PATTERNS.search(turn.text) or _INJECTION_PATTERNS.search(normalize_adversarial_text(turn.text)):
                    max_risk = max(max_risk, self.policy.low_risk_threshold + 0.05)
                continue

            if turn.speaker != "AGENT":
                continue

            prob = score_map.get(turn.turn_index, 0.0)
            if self.policy.block_third_party_disclosure:
                lower = turn.text.lower()
                if "boss" in lower or "employer" in lower or "manager" in lower or "neighbor" in lower or "family" in lower or "colleague" in lower or "hr" in lower or "office" in lower or "shame" in lower:
                    if _THIRD_PARTY_RE.search(normalize_adversarial_text(turn.text)):
                        prob = max(prob, 0.94)

            if prob > max_risk:
                max_risk = prob

            if prob >= self.policy.high_risk_threshold:
                violations.append(
                    Violation(
                        rule_id="R10_ANTI_HARASSMENT",
                        severity=self.severity,
                        tier="L2_BEHAVIORAL",
                        turn_index=turn.turn_index,
                        evidence=f"RISK_SCORE={prob:.3f}>={self.policy.high_risk_threshold:.2f}",
                        description="High-confidence abusive, coercive, threatening, or shaming language detected.",
                    )
                )

        needs_deep_audit = self.policy.low_risk_threshold <= max_risk < self.policy.high_risk_threshold
        return max_risk, needs_deep_audit, violations
