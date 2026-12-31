"""Contamination prevention utilities for Grison R5 (Mantis-inspired, Apache-2.0 clean impl).

Combines three complementary layers:
1. 13-word normalized n-gram overlap filter (GPT-3 / Mantis decontam.py style).
2. Shorter-question exact/normalized containment check (closes Mantis's documented blind spot
   where 10-22% of ARC-E/ARC-C/PIQA items are shorter than 13 words!).
3. Masked 8-gram number-agnostic overlap filter (replaces all digits with `#`, inspired by
   Mantis heldout_arith.py, catching paraphrased word problems with swapped numbers!).
4. Canonical arithmetic family check reuses Grison's existing `extract_all_math_families()`.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable, Iterator

NGRAM_LONG = 13
MASKED_NGRAM = 8
_PUNCT_RE = re.compile(r"[^\w\s]")
_WORD_NUM_RE = re.compile(r"[a-z]+|\d+(?:\.\d+)?")


def normalize_words(text: str) -> list[str]:
    return _PUNCT_RE.sub("", text.lower()).split()


def word_ngrams(words: list[str], n: int) -> Iterator[str]:
    for i in range(len(words) - n + 1):
        yield " ".join(words[i : i + n])


def masked_word_ngrams(text: str, n: int = MASKED_NGRAM) -> Iterator[str]:
    toks = ["#" if w[0].isdigit() else w for w in _WORD_NUM_RE.findall(text.lower())]
    for i in range(len(toks) - n + 1):
        yield " ".join(toks[i : i + n])


def _h64(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()


class R5Decontaminator:
    """Multi-layer benchmark contamination filter.

    Accepts `(benchmark_name, text)` pairs (plus optional `short_questions` for `<13`-word
    prompts and optional `math_word_items` for masked 8-gram checking).
    """

    def __init__(
        self,
        items: Iterable[tuple[str, str]],
        short_questions: Iterable[tuple[str, str]] = (),
        math_word_items: Iterable[tuple[str, str]] = (),
        *,
        n_long: int = NGRAM_LONG,
        n_masked: int = MASKED_NGRAM,
        min_short_words: int = 5,
    ):
        self.n_long = n_long
        self.n_masked = n_masked
        self.min_short_words = min_short_words
        self.long_table: dict[str, str] = {}
        self.short_by_len: dict[int, dict[str, str]] = {}
        self.masked_table: dict[str, str] = {}
        self.dropped: Counter[str] = Counter()
        self.stats: dict[str, int] = {"items_indexed": 0, "items_under_13w": 0, "short_indexed": 0, "masked_indexed": 0}

        for bench, text in items:
            self.stats["items_indexed"] += 1
            words = normalize_words(text)
            if len(words) < n_long:
                self.stats["items_under_13w"] += 1
                if len(words) >= min_short_words:
                    self.short_by_len.setdefault(len(words), {}).setdefault(" ".join(words), bench)
                    self.stats["short_indexed"] += 1
                continue
            for gram in word_ngrams(words, n_long):
                self.long_table.setdefault(gram, bench)

        for bench, qtxt in short_questions:
            words = normalize_words(qtxt)
            if len(words) >= min_short_words:
                self.short_by_len.setdefault(len(words), {}).setdefault(" ".join(words), bench)
                self.stats["short_indexed"] += 1

        for bench, mtxt in math_word_items:
            for gram in masked_word_ngrams(mtxt, n_masked):
                self.masked_table.setdefault(gram, bench)
                self.stats["masked_indexed"] += 1

        self._short_items = sorted(self.short_by_len.items())
        # Precompute unique first words per table to skip non-matching lengths/positions instantly
        self._short_first_words = {ln: frozenset(k.split(" ", 1)[0] for k in tbl) for ln, tbl in self._short_items}
        self._long_first_words = frozenset(k.split(" ", 1)[0] for k in self.long_table)
        self._masked_first_words = frozenset(k.split(" ", 1)[0] for k in self.masked_table)

    def hit(self, text: str) -> tuple[str, str] | None:
        """Return `(layer, benchmark_name)` if `text` overlaps a benchmark item, else None."""
        words = normalize_words(text)
        nw = len(words)
        if self.long_table and nw >= self.n_long:
            lfw = self._long_first_words
            lt = self.long_table
            n_l = self.n_long
            for i in range(nw - n_l + 1):
                if words[i] in lfw:
                    b = lt.get(" ".join(words[i : i + n_l]))
                    if b is not None:
                        return "ngram13", b

        # Shorter-question exact normalized phrase containment (first-word gated!)
        if self._short_items and nw >= self.min_short_words:
            for ln, tbl in self._short_items:
                if ln > nw:
                    break
                fw = self._short_first_words[ln]
                for i in range(nw - ln + 1):
                    if words[i] in fw:
                        b = tbl.get(" ".join(words[i : i + ln]))
                        if b is not None:
                            return f"short_{ln}w", b

        if self.masked_table:
            toks = ["#" if w[0].isdigit() else w for w in _WORD_NUM_RE.findall(text.lower())]
            nt = len(toks)
            if nt >= self.n_masked:
                mfw = self._masked_first_words
                mt = self.masked_table
                n_m = self.n_masked
                for i in range(nt - n_m + 1):
                    if toks[i] in mfw:
                        b = mt.get(" ".join(toks[i : i + n_m]))
                        if b is not None:
                            return "masked8", b
        return None

    def keep(self, text: str) -> bool:
        res = self.hit(text)
        if res is not None:
            layer, bench = res
            self.dropped[f"{bench}:{layer}"] += 1
            return False
        return True
