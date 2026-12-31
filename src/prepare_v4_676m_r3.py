"""Build data/english_v4_676m_r3/16k with controlled small-number arithmetic replay.

Reuses the verified, deduplicated, zero-leak non-math tail of data/english_v4_676m/16k/train.bin
(grounded_qa, squad, wiki_en, dclm, cosmopedia-v2, tinystories, fineweb-edu — exact bytes copied)
and replaces ONLY the contiguous prefix math_logic slice (57,693 complete 512-token blocks =
29,538,816 tokens) with a rebalanced mix of:
- ~42% fresh V4 math (sampled from data/english_v4_676m/cache/math_logic.bin)
- ~58% controlled intentional replay (non-reserved canonical families, ~50% add/sub ans<100,
  ~50% carry/borrow, balanced add/sub/mul/div, bare eqs + single-number + English word phrasing
  like "plus"/"minus"/"times"/"divided by" + worked carry/borrow/check examples).

Zero HF downloads. Zero edits to data/english_v4_676m/16k or any prior dataset/checkpoint.
Explicitly tracks fresh vs intentional replay tokens and unique vs total replay docs.
Strictly verifies 0 leaks vs arith_v2, arith_v4_dev, v3_dev, val, test, 0 '= ? Answer:',
0 protected doc cuts, and 100% arithmetic correctness of bare equations post-packing.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from artifacts import (  # noqa: E402
    doc_hash,
    file_sha256,
    get_special_token_ids,
    portable_relpath,
    verify_dataset_manifest,
    verify_tokenizer_file,
)
from prepare_english_v3 import (  # noqa: E402
    ARITH_EVAL_V2_PATH,
    FROZEN_HASHES_PATH,
    TOKENIZER_PATH,
    TOKENIZER_SHA256,
    V2_DATA_DIR,
    load_reserved_arith_families,
)
from synth_v3 import (  # noqa: E402
    add_family_key,
    div_family_key,
    extract_equations_from_text,
    mul_family_key,
    sub_family_key,
)
from synth_v4 import _worked_add_carry, _worked_sub_borrow  # noqa: E402

BLOCK_SIZE = 512
BASE_V4_DIR = REPO_ROOT / "data" / "english_v4_676m" / "16k"
BASE_MATH_CACHE = REPO_ROOT / "data" / "english_v4_676m" / "cache" / "math_logic.bin"
OUT_V4_R3_DIR = REPO_ROOT / "data" / "english_v4_676m_r3" / "16k"
ARITH_V4_DEV_PATH = REPO_ROOT / "evals" / "grison_arith_v4_dev.json"
FIXED_DEV_DIR = REPO_ROOT / "data" / "english_v3_pilot_fixed" / "16k"

_BARE_EQ_RE = re.compile(r"^\s*(\d+)\s*([+\-*×/÷])\s*(\d+)\s*=\s*(\d+)\s*$")
_WHAT_SINGLE_RE = re.compile(r"^What is (\d+)\s*([+\-*×/÷])\s*(\d+)\? Answer with a single number:\s*(\d+)\s*$")
_WHAT_PLAIN_RE = re.compile(r"^What is (\d+)\s*([+\-*×/÷])\s*(\d+)\? Answer:\s*(\d+)\s*$")
_WHAT_WORD_RE = re.compile(r"^What is (\d+)\s+(plus|minus|times|divided by)\s+(\d+)\? Answer:\s*(\d+)\s*$")
_WORD_OP_MAP = {"plus": "+", "minus": "-", "times": "*", "divided by": "/"}
_TUPLE_REPR_RE = re.compile(
    r"\(\s*['\"]Worked example:|\(\s*['\"](?:add|sub|mul|div)['\"]\s*,|,\s*\(\(\s*['\"]|\n\s*\(\s*['\"]"
)
# General binary instruction/expression patterns (used for BOTH canonical family extraction AND answer checking)
_DIRECT_BIN_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("direct_what_single", _WHAT_SINGLE_RE, "sym"),
    ("direct_what_plain", _WHAT_PLAIN_RE, "sym"),
    ("direct_what_word", _WHAT_WORD_RE, "word"),
    ("direct_calc", re.compile(r"^Calculate (\d+)\s*([+\-*×/÷])\s*(\d+)\. Answer:\s*(\d+)\s*$"), "sym"),
    ("direct_comp", re.compile(r"^Compute (\d+)\s*([+\-*×/÷])\s*(\d+):\s*(\d+)\s*$"), "sym"),
    ("direct_find", re.compile(r"^Find the value of (\d+)\s*([+\-*×/÷])\s*(\d+):\s*(\d+)\s*$"), "sym"),
    ("direct_eval", re.compile(r"^Evaluate (\d+)\s*([+\-*×/÷])\s*(\d+)\. Result:\s*(\d+)\s*$"), "sym"),
    ("direct_sol", re.compile(r"^Solve:\s*(\d+)\s*([+\-*×/÷])\s*(\d+)\s*->\s*(\d+)\s*$"), "sym"),
    ("direct_expr", re.compile(r"^Result of (\d+)\s*([+\-*×/÷])\s*(\d+) is (\d+)\s*$"), "sym"),
    ("direct_give", re.compile(r"^Give the exact (?:sum|difference):\s*(\d+)\s*([+\-*×/÷])\s*(\d+)\s*->\s*(\d+)\s*$"), "sym"),
    ("direct_word_eq", re.compile(r"^(\d+)\s+(plus|minus|times)\s+(\d+) equals (\d+)\s*$"), "word"),
    ("direct_qsum", re.compile(r"^Question: What is the sum of (\d+) and (\d+)\? Answer:\s*(\d+)\s*$"), "add"),
    ("direct_sum_of", re.compile(r"^Sum of (\d+) and (\d+) = (\d+)\s*$"), "add"),
    ("direct_total", re.compile(r"^Add (\d+) and (\d+)\. Answer:\s*(\d+)\s*$"), "add"),
    ("direct_qsub", re.compile(r"^Question: Subtract (\d+) from (\d+)\. Answer:\s*(\d+)\s*$"), "sub_rev"),
    ("direct_take", re.compile(r"^Take (\d+) away from (\d+)\. Answer:\s*(\d+)\s*$"), "sub_rev"),
    ("direct_diff", re.compile(r"^Difference between (\d+) and (\d+) = (\d+)\s*$"), "sub"),
    ("direct_qprod", re.compile(r"^Question: What is the product of (\d+) and (\d+)\? Answer:\s*(\d+)\s*$"), "mul"),
    ("direct_prod_of", re.compile(r"^Product of (\d+) and (\d+) = (\d+)\s*$"), "mul"),
    ("direct_mult", re.compile(r"^Multiply (\d+) by (\d+)\. Answer:\s*(\d+)\s*$"), "mul"),
    ("direct_qdiv", re.compile(r"^Question: Divide (\d+) evenly by (\d+)\. Answer:\s*(\d+)\s*$"), "div"),
    ("direct_quot", re.compile(r"^Quotient of (\d+) divided by (\d+) = (\d+)\s*$"), "div"),
]
# Broad family-only extraction patterns for instructions even if answer is wrong/missing/trailing-junk
_INSTR_FAM_RE_SYM = re.compile(
    r"(?:What is|Calculate|Compute|Find the value of|Evaluate|Solve:|Result of|Give the exact (?:sum|difference):)\s*(\d+)\s*([+\-*×/÷])\s*(\d+)"
)
_INSTR_FAM_RE_WORD = re.compile(r"(?:What is\s+)?(\d+)\s+(plus|minus|times|divided by)\s+(\d+)")
_INSTR_MISSING_ADD_RE = re.compile(r"(\d+)\s*\+\s*\?\s*=\s*(\d+)|\?\s*\+\s*(\d+)\s*=\s*(\d+)")
_INSTR_MISSING_SUB_RE = re.compile(r"(\d+)\s*-\s*\?\s*=\s*(\d+)")
_INSTR_MISSING_MUL_RE = re.compile(r"(\d+)\s*[*×]\s*\?\s*=\s*(\d+)")

# Worked add/sub patterns — support BOTH wrapped (`Add a and b.\nWorked example: ...`) AND standalone (`Worked example: ...`)
_WORKED_ADD_HEADER_RE = re.compile(r"^(?:Add (\d+) and (\d+)\.\n)?Worked example: (\d+) \+ (\d+)\.")
_WORKED_SUB_HEADER_RE = re.compile(r"^(?:Subtract (\d+) from (\d+)\.\n)?Worked example: (\d+) - (\d+)\.")
_WORKED_ADD_CARRY_BODY_RE = re.compile(
    r"Step-by-step: ones (\d+) \+ (\d+) = (\d+) \(write (\d+), carry (\d+)\); tens (\d+) \+ (\d+) \+ (\d+) = (\d+)\. Result:\s*(\d+)\.\s*$"
)
_WORKED_ADD_NOCARRY_BODY_RE = re.compile(
    r"Step-by-step: ones (\d+) \+ (\d+) = (\d+); tens (\d+) \+ (\d+) = (\d+)\. Result:\s*(\d+)\.\s*$"
)
_WORKED_SUB_BORROW_RE = re.compile(
    r"Step-by-step: borrow 1 ten \((\d+)->(\d+), (\d+)->(\d+)\); ones (\d+) - (\d+) = (\d+); tens (\d+) - (\d+) = (\d+)\. Result:\s*(\d+)\.\s*$"
)
_WORKED_SUB_NOBORROW_RE = re.compile(
    r"Step-by-step: ones (\d+) - (\d+) = (\d+); tens (\d+) - (\d+) = (\d+)\. Result:\s*(\d+)\.\s*$"
)
_WORKED_ADD_SPLIT_RE = re.compile(
    r"Make ten: (\d+) \+ (\d+) = (\d+); then (\d+) \+ (\d+) = (\d+)\.\s*$"
)
_WORKED_ADD_ROUND_RE = re.compile(
    r"Round (\d+) to (\d+): (\d+) \+ (\d+) = (\d+), then (\d+) - (\d+) = (\d+)\.\s*$"
)
_WORKED_ADD_VERIFY_RE = re.compile(
    r"(?:Step-by-step: (\d+) \+ (\d+) = (\d+)|Add directly to get (\d+)) \(check: (\d+) - (\d+) = (\d+)\)\.\s*$"
)
_WORKED_SUB_COUNTUP_RE = re.compile(
    r"Count up: (\d+) to (\d+) is (\d+); (\d+) to (\d+) is (\d+); total (\d+) \+ (\d+) = (\d+)\.\s*$"
)
_WORKED_SUB_CHECK_RE = re.compile(
    r"Step-by-step: (\d+) - (\d+) = (\d+) \(check: (\d+) \+ (\d+) = (\d+)\)\.\s*$"
)
_WORKED_MUL_RE = re.compile(r"^Multiply (\d+) × (\d+)\.")
_WORKED_MUL_SPLIT_RE = re.compile(
    r"Split (\d+) = (\d+) \+ (\d+): (\d+) × (\d+) = (\d+), (\d+) × (\d+) = (\d+)\. Sum = (\d+) \+ (\d+) = (\d+)\.\nFinal answer:\s*(\d+)\s*$"
)
_WORKED_MUL_GROUPS_RE = re.compile(r"(\d+) groups of (\d+) make (\d+)\.\nFinal answer:\s*(\d+)\s*$" )
_WORKED_DIV_RE = re.compile(
    r"^Divide (\d+) by (\d+)\.\nCheck: (\d+) × (\d+) = (\d+), so (\d+) [÷/] (\d+) = (\d+)\.\nFinal answer:\s*(\d+)\s*$"
)
_WORKED_TENS_CARRY_RE = re.compile(r"tens (\d+) \+ (\d+) \+ (\d+) = (\d+)")
_WORKED_TENS_NOCARRY_RE = re.compile(r"tens (\d+) \+ (\d+) = (\d+)")
_WORKED_ONES_ADD_RE = re.compile(r"ones (\d+) \+ (\d+) = (\d+)")
_WORKED_STANDALONE_MUL_DISTRIB_RE = re.compile(
    r"^Worked example: (\d+) \* (\d+)\. Split: \((\d+) \* (\d+)\) \+ \((\d+) \* (\d+)\) = (\d+) \+ (\d+) = (\d+)\.\s*$"
)
_WORKED_STANDALONE_MUL_PARTIAL_RE = re.compile(
    r"^Worked example: (\d+) \* (\d+)\. Partial products: (\d+) \* (\d+) = (\d+) and (\d+) \* (\d+) = (\d+); (\d+) \+ (\d+) = (\d+)\.\s*$"
)
_WORKED_STANDALONE_MUL_GROUPS_RE = re.compile(
    r"^Worked example: (\d+) \* (\d+)\. (\d+) groups of (\d+) gives (\d+)\.\s*$"
)
_WORKED_STANDALONE_DIV_CHECK_RE = re.compile(
    r"^Worked example: (\d+) / (\d+)\. Step-by-step: (\d+) \* (\d+) = (\d+), so (\d+) / (\d+) = (\d+)\.\s*$"
)
_WORKED_STANDALONE_DIV_REM_RE = re.compile(
    r"^Worked example: Divide (\d+) by (\d+) with remainder\. Step-by-step: (\d+) \* (\d+) = (\d+), remainder (\d+) - (\d+) = (\d+)\. Answer: (\d+) R (\d+)\.\s*$"
)
_WORKED_MULTISTEP_RE = re.compile(
    r"^Worked example: (?:\((\d+) ([+\-]) (\d+)\) \* (\d+)\. Inside parentheses: (\d+) ([+\-]) (\d+) = (\d+); then (\d+) \* (\d+) = (\d+)\.|"
    r"\((\d+) \+ (\d+)\) - (\d+)\. Step-by-step: (\d+) \+ (\d+) = (\d+); then (\d+) - (\d+) = (\d+)\.|"
    r"(\d+) \* (\d+) ([+\-]) (\d+)\. Multiply first: (\d+) \* (\d+) = (\d+); then (\d+) ([+\-]) (\d+) = (\d+)\.|"
    r"(\d+) \+ (\d+) \* (\d+)\. Multiply first: (\d+) \* (\d+) = (\d+); then (\d+) \+ (\d+) = (\d+)\.)\s*$"
)
_INLINE_EQ_ANY_RE = re.compile(r"(?<![\d.\w])(\d+)\s*([+\-*×/÷])\s*(\d+)\s*=\s*(-?\d+)(?![\d.\w])")
_WORKED_MONEY_RE = re.compile(
    r"^Worked example: Items cost ₹(\d+)\.(\d{2}) and ₹(\d+)\.(\d{2})\. Together: ₹(\d+)\.(\d{2})\. Paying ₹(\d+)\.(\d{2}) gives ₹(\d+)\.(\d{2}) change\.\s*$"
)
_WORKED_TIME_RE = re.compile(
    r"^Worked example: A trip starts at (\d+):(\d{2}) and takes (\d+) minutes\. Step-by-step: it ends at (\d+):(\d{2})(?: (the following day|after (\d+) days))?\.\s*$"
)
_WORKED_FRAC_SIMP_RE = re.compile(
    r"^Worked example: Simplify the fraction (\d+)/(\d+)\. Step-by-step: gcd\((\d+), (\d+)\) = (\d+); divide both by (\d+) to get (\d+)/(\d+)\.\s*$"
)
_WORKED_PCT_OF_RE = re.compile(
    r"^Worked example: What is (\d+)% of (\d+)\? Step-by-step: (\d+)/100 of (\d+) = \((\d+) \* (\d+)\) / 100 = (\d+)\.\s*$"
)
_WORKED_GCD_RE = re.compile(
    r"^Worked example: Find the greatest common divisor of (\d+) and (\d+)\. Step-by-step: gcd\((\d+), (\d+)\) = (\d+)\.\s*$"
)
_WORKED_LCM_RE = re.compile(
    r"^Worked example: Find the least common multiple of (\d+) and (\d+)\. Step-by-step: gcd\((\d+), (\d+)\) = (\d+); lcm = \((\d+) \* (\d+)\) / (\d+) = (\d+)\.\s*$"
)
_WORKED_LINEAR2_RE = re.compile(
    r"^Worked example: Solve (\d+)x ([+\-]) (\d+) = (\d+)\. Step-by-step: (add|subtract) (\d+) to get (\d+)x = (\d+); divide by (\d+) to get x = (\d+)\.\s*$"
)
_WORKED_RECT_AREA_RE = re.compile(
    r"^Worked example: A rectangle has length (\d+) cm and width (\d+) cm\. Area: (\d+) \* (\d+) = (\d+) sq cm\.\s*$"
)
_WORKED_RECT_PER_RE = re.compile(
    r"^Worked example: A rectangle has length (\d+) m and width (\d+) m\. Perimeter: 2 \* \((\d+) \+ (\d+)\) = 2 \* (\d+) = (\d+) m\.\s*$"
)
_WORKED_RATE_RE = re.compile(
    r"^Worked example: A train travels at (\d+) (?:km|miles) per hour for (\d+) hours\. Distance: (\d+) \* (\d+) = (\d+) (?:km|miles)\.\s*$"
)
_WORKED_ROUND_RE = re.compile(
    r"^Worked example: Round (\d+) to the nearest (10|100)\. Step-by-step: (\d+) rounds to (\d+)\.\s*$"
)
_WORKED_PLACE_RE = re.compile(
    r"^Worked example: Expanded form of (\d+)\. Step-by-step: (\d+) \+ (\d+) \+ (\d+) \+ (\d+) = (\d+)\.\s*$"
)
_WORKED_UNIT_RE = re.compile(
    r"^Worked example: Convert (\d+) (cm|g|mL) to (meters|kilograms|liters)\. Step-by-step: (\d+) (cm|g|mL) = (\d+)\.(\d+) (m|kg|L)\.\s*$"
)
_UNIT_SPEC = {
    "cm": ("meters", "m", 100, 2),
    "g": ("kilograms", "kg", 1000, 3),
    "mL": ("liters", "L", 1000, 3),
}
_WORKED_SORT_RE = re.compile(r"^Worked example: Sort smallest to largest: ([\d, ]+)\. Step-by-step: ([\d, ]+)\.\s*$")
_WORKED_COMPARE_RE = re.compile(r"^Worked example: Compare (\d+) and (\d+)\. Step-by-step: (\d+) ([<>]) (\d+) \((\d+) is (greater|less) than (\d+)\)\.\s*$")
_WORKED_FIB_RE = re.compile(r"^Worked example: Each term is the sum of the two before it: ([\d, ]+)\. Next: (\d+) \+ (\d+) = (\d+)\.\s*$")
_WORKED_MISSING_ADD_RE = re.compile(r"^Worked example: (\d+) \+ \? = (\d+)\. Step-by-step: \? = (\d+) - (\d+) = (\d+)\.\s*$")
_WORKED_MISSING_MUL_RE = re.compile(r"^Worked example: (\d+) \* \? = (\d+)\. Step-by-step: \? = (\d+) / (\d+) = (\d+)\.\s*$")
_WORKED_STORY_RE = re.compile(r"^Worked example: .+?(?:Step-by-step:\s*(\d+)\s*([+\-*×/÷])\s*(\d+)\s*=\s*(\d+)(?:\s+[^.]+)?\.)$")
_WORKED_TWOSTEP_ADD_SUB_RE = re.compile(
    r"^Worked example: \S+ had (\d+) .+?, got (\d+) more, then lost (\d+)\. Step-by-step: (\d+) \+ (\d+) = (\d+); (\d+) - (\d+) = (\d+) .+\.\s*$"
)
_WORKED_TWOSTEP_MUL_ADD_RE = re.compile(
    r"^Worked example: \S+ has (\d+) bags of (\d+) .+? plus (\d+) loose\. Step-by-step: (\d+) \* (\d+) = (\d+); (\d+) \+ (\d+) = (\d+) .+\.\s*$"
)
_QW_GAIN_RE = re.compile(r"^Question: \S+ has (\d+) .+?\S+ gives \S+ (\d+) more\. How many .+? in total\? Answer:\s*(\d+)\s*$")
_QW_LOSE_RE = re.compile(r"^Question: \S+ had (\d+) .+? and gave (\d+) to \S+\. How many .+? remain\? Answer:\s*(\d+)\s*$")
_QW_PACKS_RE = re.compile(r"^Question: \S+ packed (\d+) boxes with (\d+) .+? each\. How many .+? altogether\? Answer:\s*(\d+)\s*$")
_QW_SHARE_RE = re.compile(r"^Question: \S+ divides (\d+) .+? equally among (\d+) friends\. How many .+? each\? Answer:\s*(\d+)\s*$")
_QW_TWOSTEP_AS_RE = re.compile(r"^Question: \S+ had (\d+) .+?, got (\d+) from \S+, and lost (\d+)\. How many .+? are left\? Answer:\s*(\d+)\s*$")
_QW_TWOSTEP_MA_RE = re.compile(r"^Question: \S+ has (\d+) bags of (\d+) .+? plus (\d+) loose .+\? Answer:\s*(\d+)\s*$")
_OM_MISS_ADD_RE = re.compile(r"^(?:Find the missing number:|Solve for \?:|Fill in the blank:)\s*(?:(\d+)\s*\+\s*\?|\?\s*\+\s*(\d+))\s*=\s*(\d+)\. Answer:\s*(\d+)\s*$")
_OM_MISS_SUB_RE = re.compile(r"^(?:Find the missing number:|Solve for \?:)\s*(\d+)\s*-\s*\?\s*=\s*(\d+)\. Answer:\s*(\d+)\s*$")
_OM_MISS_MUL_RE = re.compile(r"^(?:Find the missing factor:\s*(\d+)\s*\*\s*\?\s*=\s*(\d+)\.|What number times (\d+) equals (\d+)\?)\s*Answer:\s*(\d+)\s*$")
_OM_SEQ_ADD_RE = re.compile(r"^Next term adding (\d+) to (\d+), (\d+), (\d+), (\d+):\s*(\d+)\s*$")
_OM_SEQ_MUL_RE = re.compile(r"^Next term multiplying by (\d+):\s*(\d+), (\d+), (\d+), (\d+)\s*->\s*(\d+)\s*$")
_OM_COMPARE_RE = re.compile(r"^Which number is (larger|smaller), (\d+) or (\d+)\? Answer:\s*(\d+)\s*$")
_QUESTION_WORD_RE = re.compile(r"^Question: .+ Answer:\s*(\d+)\s*$")
_ORDER_MISSING_DIRECT_RE = re.compile(
    r"^(?:Find the missing (?:number|factor):|Solve for \?:|Fill in the blank:|What number times |Next term |Which number is (?:larger|smaller),)"
)
UNKNOWN_TEMPLATE_KINDS = ("unknown", "worked_unknown", "question_word_unknown", "order_missing_unknown")


def _eval_op(a: int, op: str, b: int) -> int | None:
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op in ("*", "×"):
        return a * b
    if op in ("/", "÷"):
        if b == 0 or a % b != 0:
            return None
        return a // b
    return None


def _family_for_op(a: int, op: str, b: int):
    if op == "+":
        return add_family_key(a, b)
    if op == "-" and a >= b:
        return sub_family_key(a, b)
    if op in ("*", "×") and a >= 2 and b >= 2:
        return mul_family_key(a, b)
    if op in ("/", "÷") and b >= 2 and a % b == 0:
        return div_family_key(a, b)
    return None


def has_python_tuple_repr(txt: str) -> bool:
    """Detect leaked Python tuple / repr strings in generated or packed math docs."""
    return bool(_TUPLE_REPR_RE.search(txt))


def extract_worked_intermediate_families(txt: str) -> set:
    """Extract canonical families from wrapped AND standalone worked add/sub headers & intermediate steps.

    Catches cases like `tens 2 + 4 + 1 = 7` where the literal binary equation parser
    misses `(add, 2, 4, 6)` or associative `(add, 2, 5, 7)` / `(add, 4, 3, 7)` facts.
    """
    fams = set()
    m_ah = _WORKED_ADD_HEADER_RE.search(txt)
    if m_ah:
        w_a, w_b = int(m_ah.group(3)), int(m_ah.group(4))
        pairs = [(w_a, w_b)]
        if m_ah.group(1) is not None and m_ah.group(2) is not None:
            pairs.append((int(m_ah.group(1)), int(m_ah.group(2))))
        for a, b in pairs:
            fams.add(add_family_key(a, b))
            a1, a0 = divmod(a, 10)
            b1, b0 = divmod(b, 10)
            fams.add(add_family_key(a0, b0))
            carry = (a0 + b0) // 10
            if carry:
                fams.add(add_family_key(a1 + b1, carry))
                if a1 > 0:
                    fams.add(add_family_key(a1, b1 + carry))
                if b1 > 0:
                    fams.add(add_family_key(b1, a1 + carry))
            if a1 > 0 and b1 > 0:
                fams.add(add_family_key(a1, b1))

    m_tc = _WORKED_TENS_CARRY_RE.search(txt)
    if m_tc:
        a1, b1, c = int(m_tc.group(1)), int(m_tc.group(2)), int(m_tc.group(3))
        if a1 > 0 and b1 > 0:
            fams.add(add_family_key(a1, b1))
        fams.add(add_family_key(a1 + b1, c))
        if c > 0:
            if a1 > 0:
                fams.add(add_family_key(a1, b1 + c))
            if b1 > 0:
                fams.add(add_family_key(b1, a1 + c))

    m_tn = _WORKED_TENS_NOCARRY_RE.search(txt)
    if m_tn:
        a1, b1 = int(m_tn.group(1)), int(m_tn.group(2))
        if a1 > 0 and b1 > 0:
            fams.add(add_family_key(a1, b1))

    m_oa = _WORKED_ONES_ADD_RE.search(txt)
    if m_oa:
        fams.add(add_family_key(int(m_oa.group(1)), int(m_oa.group(2))))

    m_sh = _WORKED_SUB_HEADER_RE.search(txt)
    if m_sh:
        w_hi, w_lo = int(m_sh.group(3)), int(m_sh.group(4))
        pairs = [(w_hi, w_lo)]
        if m_sh.group(1) is not None and m_sh.group(2) is not None:
            pairs.append((int(m_sh.group(2)), int(m_sh.group(1))))
        for hi, lo in pairs:
            if hi >= lo:
                fams.add(sub_family_key(hi, lo))
                h1, h0 = divmod(hi, 10)
                l1, l0 = divmod(lo, 10)
                if h0 < l0 and h1 >= 1:
                    fams.add(sub_family_key(h0 + 10, l0))
                    if h1 - 1 >= l1:
                        fams.add(sub_family_key(h1 - 1, l1))
                elif h0 >= l0 and h1 >= l1:
                    fams.add(sub_family_key(h0, l0))
                    fams.add(sub_family_key(h1, l1))

    m_sb = _WORKED_SUB_BORROW_RE.search(txt)
    if m_sb:
        o_top, o_lo, t_top, t_lo = int(m_sb.group(5)), int(m_sb.group(6)), int(m_sb.group(8)), int(m_sb.group(9))
        if o_top >= o_lo:
            fams.add(sub_family_key(o_top, o_lo))
        if t_top >= t_lo:
            fams.add(sub_family_key(t_top, t_lo))

    m_sn = _WORKED_SUB_NOBORROW_RE.search(txt)
    if m_sn:
        o_top, o_lo, t_top, t_lo = int(m_sn.group(1)), int(m_sn.group(2)), int(m_sn.group(4)), int(m_sn.group(5))
        if o_top >= o_lo:
            fams.add(sub_family_key(o_top, o_lo))
        if t_top >= t_lo:
            fams.add(sub_family_key(t_top, t_lo))
    return fams


def extract_all_math_families(txt: str) -> set:
    """Extract canonical families from literal equations, ALL instruction formats, AND worked intermediates."""
    fams = set(extract_equations_from_text(txt))
    fams.update(extract_worked_intermediate_families(txt))

    for m in _INSTR_FAM_RE_SYM.finditer(txt):
        fk = _family_for_op(int(m.group(1)), m.group(2), int(m.group(3)))
        if fk is not None:
            fams.add(fk)
    for m in _INSTR_FAM_RE_WORD.finditer(txt):
        op = _WORD_OP_MAP[m.group(2)]
        fk = _family_for_op(int(m.group(1)), op, int(m.group(3)))
        if fk is not None:
            fams.add(fk)
    for rx, mode in (
        (_DIRECT_BIN_PATTERNS[11][1], "add"),   # qsum
        (_DIRECT_BIN_PATTERNS[12][1], "add"),   # sum_of
        (_DIRECT_BIN_PATTERNS[13][1], "add"),   # total
        (_DIRECT_BIN_PATTERNS[14][1], "sub_rev"),
        (_DIRECT_BIN_PATTERNS[15][1], "sub_rev"),
        (_DIRECT_BIN_PATTERNS[16][1], "sub"),
        (_DIRECT_BIN_PATTERNS[17][1], "mul"),
        (_DIRECT_BIN_PATTERNS[18][1], "mul"),
        (_DIRECT_BIN_PATTERNS[19][1], "mul"),
        (_DIRECT_BIN_PATTERNS[20][1], "div"),
        (_DIRECT_BIN_PATTERNS[21][1], "div"),
    ):
        m = rx.match(txt)
        if m:
            x, y = int(m.group(1)), int(m.group(2))
            if mode == "sub_rev":
                x, y = y, x
            op = "+" if mode == "add" else ("-" if mode.startswith("sub") else ("*" if mode == "mul" else "/"))
            fk = _family_for_op(x, op, y)
            if fk is not None:
                fams.add(fk)
    for m in _INSTR_MISSING_ADD_RE.finditer(txt):
        if m.group(1) is not None:
            a, s = int(m.group(1)), int(m.group(2))
        else:
            a, s = int(m.group(3)), int(m.group(4))
        if s >= a:
            fams.add(add_family_key(a, s - a))
    for m in _INSTR_MISSING_SUB_RE.finditer(txt):
        hi, res = int(m.group(1)), int(m.group(2))
        if hi >= res:
            fams.add(sub_family_key(hi, hi - res))
    for m in _INSTR_MISSING_MUL_RE.finditer(txt):
        a, p = int(m.group(1)), int(m.group(2))
        if a >= 2 and p % a == 0 and p // a >= 2:
            fams.add(mul_family_key(a, p // a))

    # All 6 question_word direct templates (including BOTH ops in multistep problems)
    if txt.startswith("Question: "):
        mq = _QW_GAIN_RE.match(txt)
        if mq:
            fams.add(add_family_key(int(mq.group(1)), int(mq.group(2))))
        elif (mq := _QW_LOSE_RE.match(txt)):
            a, b = int(mq.group(1)), int(mq.group(2))
            if a >= b:
                fams.add(sub_family_key(a, b))
        elif (mq := _QW_PACKS_RE.match(txt)):
            p, e = int(mq.group(1)), int(mq.group(2))
            if p >= 2 and e >= 2:
                fams.add(mul_family_key(p, e))
        elif (mq := _QW_SHARE_RE.match(txt)):
            tot, g = int(mq.group(1)), int(mq.group(2))
            if g >= 2 and tot % g == 0 and tot // g >= 2:
                fams.add(div_family_key(tot, g))
        elif (mq := _QW_TWOSTEP_AS_RE.match(txt)):
            a, b, c = int(mq.group(1)), int(mq.group(2)), int(mq.group(3))
            mid = a + b
            fams.add(add_family_key(a, b))
            if mid >= c:
                fams.add(sub_family_key(mid, c))
        elif (mq := _QW_TWOSTEP_MA_RE.match(txt)):
            p, e, ex = int(mq.group(1)), int(mq.group(2)), int(mq.group(3))
            if p >= 2 and e >= 2:
                fams.add(mul_family_key(p, e))
            fams.add(add_family_key(p * e, ex))

    # Remaining order_missing direct templates (What number times, seq_add, seq_mul)
    if txt.startswith(("What number times ", "Find the missing factor:")):
        mo_m = _OM_MISS_MUL_RE.match(txt)
        if mo_m:
            a = int(mo_m.group(1) if mo_m.group(1) is not None else mo_m.group(3))
            p = int(mo_m.group(2) if mo_m.group(2) is not None else mo_m.group(4))
            if a >= 2 and p % a == 0 and p // a >= 2:
                fams.add(mul_family_key(a, p // a))
    elif txt.startswith("Next term "):
        mo_sa = _OM_SEQ_ADD_RE.match(txt)
        if mo_sa:
            st = int(mo_sa.group(1))
            seq = [int(mo_sa.group(i)) for i in range(2, 6)]
            for sv in seq:
                fams.add(add_family_key(sv, st))
        else:
            mo_sm = _OM_SEQ_MUL_RE.match(txt)
            if mo_sm:
                rt = int(mo_sm.group(1))
                seq = [int(mo_sm.group(i)) for i in range(2, 6)]
                if rt >= 2:
                    for sv in seq:
                        if sv >= 2:
                            fams.add(mul_family_key(sv, rt))

    # Wrapped multiplication header (`Multiply a × b.`)
    if txt.startswith("Multiply "):
        mmh = _WORKED_MUL_RE.match(txt)
        if mmh:
            a, b = int(mmh.group(1)), int(mmh.group(2))
            if a >= 2 and b >= 2:
                fams.add(mul_family_key(a, b))

    # Worked templates whose `used_families` contain facts without a literal `a op b = c`
    if txt.startswith("Worked example:"):
        if (m := _WORKED_SUB_COUNTUP_RE.search(txt)):
            cl, j1, d1, j2, ch, d2 = (int(m.group(i)) for i in range(1, 7))
            if j1 >= cl:
                fams.add(sub_family_key(j1, cl))
            if ch >= j2:
                fams.add(sub_family_key(ch, j2))
            fams.add(add_family_key(d1, d2))
        elif (m := _WORKED_STANDALONE_MUL_DISTRIB_RE.match(txt)):
            a, b, a10, b1, a0, b2, p1, p0 = (
                int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)),
                int(m.group(5)), int(m.group(6)), int(m.group(7)), int(m.group(8)),
            )
            if a >= 2 and b >= 2:
                fams.add(mul_family_key(a, b))
            if a10 >= 2 and b1 >= 2:
                fams.add(mul_family_key(a10, b1))
            if a0 >= 2 and b2 >= 2:
                fams.add(mul_family_key(a0, b2))
            fams.add(add_family_key(p1, p0))
        elif (m := _WORKED_STANDALONE_MUL_PARTIAL_RE.match(txt)):
            a, b = int(m.group(1)), int(m.group(2))
            if a >= 2 and b >= 2:
                fams.add(mul_family_key(a, b))
        elif (m := _WORKED_STANDALONE_MUL_GROUPS_RE.match(txt)):
            a, b = int(m.group(1)), int(m.group(2))
            if a >= 2 and b >= 2:
                fams.add(mul_family_key(a, b))
        elif (m := _WORKED_MONEY_RE.match(txt)):
            c1 = int(m.group(1)) * 100 + int(m.group(2))
            c2 = int(m.group(3)) * 100 + int(m.group(4))
            tot = int(m.group(5)) * 100 + int(m.group(6))
            pay = int(m.group(7)) * 100 + int(m.group(8))
            fams.add(add_family_key(c1, c2))
            if pay >= tot:
                fams.add(sub_family_key(pay, tot))
        elif (m := _WORKED_TIME_RE.match(txt)):
            sh, sm, dur = int(m.group(1)), int(m.group(2)), int(m.group(3))
            fams.add(add_family_key(sh * 60 + sm, dur))
        elif (m := _WORKED_FRAC_SIMP_RE.match(txt)):
            num, den, g = int(m.group(1)), int(m.group(2)), int(m.group(5))
            if g >= 2:
                if num % g == 0 and num // g >= 2:
                    fams.add(div_family_key(num, g))
                if den % g == 0 and den // g >= 2:
                    fams.add(div_family_key(den, g))
        elif (m := _WORKED_LINEAR2_RE.match(txt)):
            a, op, b, c, mid = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(8))
            if op == "+" and c >= b:
                fams.add(sub_family_key(c, b))
            elif op == "-":
                fams.add(add_family_key(c, b))
            if a >= 2 and mid % a == 0 and mid // a >= 2:
                fams.add(div_family_key(mid, a))
        elif (m := _WORKED_RECT_PER_RE.match(txt)):
            w, h, s = int(m.group(1)), int(m.group(2)), int(m.group(5))
            fams.add(add_family_key(w, h))
            if s >= 2:
                fams.add(mul_family_key(2, s))
        elif (m := _WORKED_UNIT_RE.match(txt)):
            src_u, whole = m.group(2), int(m.group(6))
            if src_u in _UNIT_SPEC and whole >= 2:
                fams.add(mul_family_key(whole, _UNIT_SPEC[src_u][2]))
        elif (m := _WORKED_FIB_RE.match(txt)):
            seq = [int(x.strip()) for x in m.group(1).split(",")]
            for i in range(len(seq) - 1):
                fams.add(add_family_key(seq[i], seq[i + 1]))
        elif (m := _WORKED_MISSING_ADD_RE.match(txt)):
            a, s = int(m.group(1)), int(m.group(2))
            if s >= a:
                fams.add(add_family_key(a, s - a))
        elif (m := _WORKED_MISSING_MUL_RE.match(txt)):
            a, p = int(m.group(1)), int(m.group(2))
            if a >= 2 and p % a == 0 and p // a >= 2:
                fams.add(mul_family_key(a, p // a))
    return fams


def _verify_all_inline_equations(txt: str) -> str | None:
    """Verify every literal `a op b = c` binary equation inside `txt` (no eval)."""
    for m in _INLINE_EQ_ANY_RE.finditer(txt):
        a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        exp = _eval_op(a, op, b)
        if exp is None or exp != c:
            return "wrong_inline_eq"
    return None


def classify_and_validate_math_doc(txt: str) -> tuple[str, str | None]:
    """Return (template_kind, error_reason_or_None). Unknown templates are labeled 'unknown' explicitly."""
    if not txt or not txt.strip():
        return "empty", "empty_doc"
    if "\ufffd" in txt:
        return "bad_utf8", "bad_utf8_fffd"
    if "= ? Answer:" in txt:
        return "deprecated", "deprecated_eq_q_answer"
    if has_python_tuple_repr(txt):
        return "tuple_corrupt", "python_tuple_repr"

    # Global guard: catch ANY wrong inline binary equation regardless of template!
    # Note: skip lines with `a * b + c` / `a + b * c` where regex might grab a sub-slice like `b * c = rhs`
    has_precedence_rhs = bool(re.search(r"\d+\s*[+\-*]\s*\d+\s*[+\-*]\s*\d+\s*=\s*\d+", txt))
    has_paren_lhs = bool(re.search(r"\(\s*\d+\s*[+\-*]\s*\d+\s*\)\s*[+\-*]\s*\d+\s*=\s*\d+", txt))
    if not has_precedence_rhs and not has_paren_lhs and "x +" not in txt and "x -" not in txt and "/ 100 =" not in txt and "2 * (" not in txt:
        ie = _verify_all_inline_equations(txt)
        if ie is not None:
            return "inline_eq_err", ie

    # 1) Bare equation
    m = _BARE_EQ_RE.match(txt)
    if m:
        exp = _eval_op(int(m.group(1)), m.group(2), int(m.group(3)))
        return "bare_eq", (None if exp is not None and exp == int(m.group(4)) else "wrong_bare_eq")

    # 2) Direct instruction/binary forms (strictly anchored — rejects trailing junk like "99 xyz"!)
    for kind, rx, mode in _DIRECT_BIN_PATTERNS:
        md = rx.match(txt)
        if md:
            if mode == "sym":
                exp = _eval_op(int(md.group(1)), md.group(2), int(md.group(3)))
                ans = int(md.group(4))
            elif mode == "word":
                exp = _eval_op(int(md.group(1)), _WORD_OP_MAP[md.group(2)], int(md.group(3)))
                ans = int(md.group(4))
            elif mode == "sub_rev":
                exp = int(md.group(2)) - int(md.group(1))
                ans = int(md.group(3))
            else:
                op = {"add": "+", "sub": "-", "mul": "*", "div": "/"}[mode]
                exp = _eval_op(int(md.group(1)), op, int(md.group(2)))
                ans = int(md.group(3))
            return kind, (None if exp is not None and exp == ans else "wrong_direct_answer")

    # Strict rejection for malformed `What is ... Answer ...` that failed anchored regexes (e.g. "99 xyz")
    if txt.startswith("What is ") and "Answer" in txt:
        return "malformed_what", "malformed_what_answer"

    # 3) Worked addition (BOTH wrapped `Add a and b.\nWorked example: ...` AND standalone `Worked example: ...`)
    m_ah = _WORKED_ADD_HEADER_RE.search(txt)
    if m_ah:
        w_a, w_b = int(m_ah.group(3)), int(m_ah.group(4))
        if m_ah.group(1) is not None and (int(m_ah.group(1)) != w_a or int(m_ah.group(2)) != w_b):
            return "worked_add", "wrong_worked_add_header"
        a1, a0 = divmod(w_a, 10)
        b1, b0 = divmod(w_b, 10)
        s = w_a + w_b

        mc = _WORKED_ADD_CARRY_BODY_RE.search(txt)
        if mc:
            oa, ob, osum, wr, wc, ta, tb, tc, tsum, res = (int(mc.group(i)) for i in range(1, 11))
            exp_carry, exp_write = divmod(a0 + b0, 10)
            exp_tsum = a1 + b1 + exp_carry
            if (oa != a0 or ob != b0 or osum != a0 + b0 or wr != exp_write or wc != exp_carry
                    or wc == 0 or ta != a1 or tb != b1 or tc != exp_carry
                    or tsum != exp_tsum or res != exp_tsum * 10 + exp_write or res != s):
                return "worked_add_carry", "wrong_worked_add_carry_digits"
            return "worked_add_carry", None

        mn = _WORKED_ADD_NOCARRY_BODY_RE.search(txt)
        if mn:
            oa, ob, osum, ta, tb, tsum, res = (int(mn.group(i)) for i in range(1, 8))
            if (a0 + b0 >= 10 or oa != a0 or ob != b0 or osum != a0 + b0
                    or ta != a1 or tb != b1 or tsum != a1 + b1
                    or res != tsum * 10 + osum or res != s):
                return "worked_add_nocarry", "wrong_worked_add_nocarry_digits"
            return "worked_add_nocarry", None

        msp = _WORKED_ADD_SPLIT_RE.search(txt)
        if msp:
            sa, need, mid, mid2, rem, res = (int(msp.group(i)) for i in range(1, 7))
            if sa != w_a or sa + need != mid or mid2 != mid or need + rem != w_b or mid + rem != res or res != s:
                return "worked_add_split", "wrong_worked_add_split"
            return "worked_add_split", None

        mrnd = _WORKED_ADD_ROUND_RE.search(txt)
        if mrnd:
            rb, up, ra, rup, mid, mid2, diff, res = (int(mrnd.group(i)) for i in range(1, 9))
            if rb != w_b or ra != w_a or rup != up or up - rb != diff or ra + up != mid or mid2 != mid or mid - diff != res or res != s:
                return "worked_add_round", "wrong_worked_add_round"
            return "worked_add_round", None

        mv = _WORKED_ADD_VERIFY_RE.search(txt)
        if mv:
            if mv.group(1) is not None:
                va, vb, vs = int(mv.group(1)), int(mv.group(2)), int(mv.group(3))
            else:
                va, vb, vs = w_a, w_b, int(mv.group(4))
            cs, ca, cb = int(mv.group(5)), int(mv.group(6)), int(mv.group(7))
            if va != w_a or vb != w_b or vs != s or cs != s or (cs - ca != cb) or not ({ca, cb} == {w_a, w_b}):
                return "worked_add_verify", "wrong_worked_add_verify"
            return "worked_add_verify", None

        return "worked_add", "malformed_worked_add_body"

    # 4) Worked subtraction (BOTH wrapped AND standalone!)
    m_sh = _WORKED_SUB_HEADER_RE.search(txt)
    if m_sh:
        hi, lo = int(m_sh.group(3)), int(m_sh.group(4))
        if m_sh.group(1) is not None and (int(m_sh.group(1)) != lo or int(m_sh.group(2)) != hi):
            return "worked_sub", "wrong_worked_sub_header"
        if hi < lo:
            return "worked_sub", "wrong_worked_sub_negative"
        h1, h0 = divmod(hi, 10)
        l1, l0 = divmod(lo, 10)
        diff = hi - lo

        msb = _WORKED_SUB_BORROW_RE.search(txt)
        if msb:
            bh1, t1, bh0, t0, o_top, o_lo, d0, tn_top, tn_lo, d1, res = (int(msb.group(i)) for i in range(1, 12))
            if (h0 >= l0 or bh1 != h1 or bh0 != h0 or t1 != h1 - 1 or t0 != h0 + 10
                    or o_top != t0 or o_lo != l0 or o_top - o_lo != d0
                    or tn_top != t1 or tn_lo != l1 or tn_top - tn_lo != d1
                    or d1 * 10 + d0 != res or res != diff):
                return "worked_sub_borrow", "wrong_worked_sub_borrow_digits"
            return "worked_sub_borrow", None

        msn = _WORKED_SUB_NOBORROW_RE.search(txt)
        if msn:
            o_top, o_lo, d0, tn_top, tn_lo, d1, res = (int(msn.group(i)) for i in range(1, 8))
            if (h0 < l0 or o_top != h0 or o_lo != l0 or o_top - o_lo != d0
                    or tn_top != h1 or tn_lo != l1 or tn_top - tn_lo != d1
                    or d1 * 10 + d0 != res or res != diff):
                return "worked_sub_noborrow", "wrong_worked_sub_noborrow_digits"
            return "worked_sub_noborrow", None

        mcu = _WORKED_SUB_COUNTUP_RE.search(txt)
        if mcu:
            cl, j1, d1, j2, ch, d2, td1, td2, res = (int(mcu.group(i)) for i in range(1, 10))
            if cl != lo or j1 != j2 or ch != hi or j1 - cl != d1 or ch - j2 != d2 or td1 != d1 or td2 != d2 or d1 + d2 != res or res != diff:
                return "worked_sub_countup", "wrong_worked_sub_countup"
            return "worked_sub_countup", None

        mck = _WORKED_SUB_CHECK_RE.search(txt)
        if mck:
            sh, sl, sd, cd, cl, ch = (int(mck.group(i)) for i in range(1, 7))
            if sh != hi or sl != lo or sd != diff or cd != diff or cl != lo or ch != hi or cd + cl != ch:
                return "worked_sub_check", "wrong_worked_sub_check"
            return "worked_sub_check", None

        return "worked_sub", "malformed_worked_sub_body"

    # 5) Worked multiplication (wrapped R3 + standalone V4)
    if txt.startswith("Multiply ") and "Final answer:" in txt:
        mmh = _WORKED_MUL_RE.match(txt)
        if not mmh:
            return "worked_mul", "malformed_worked_mul"
        a, b = int(mmh.group(1)), int(mmh.group(2))
        ms = _WORKED_MUL_SPLIT_RE.search(txt)
        if ms:
            bb, t, o, a1, tt, p1, a2, oo, p2, s1, s2, sm, fin = (int(ms.group(i)) for i in range(1, 14))
            if (bb != b or t + o != b or a1 != a or a2 != a or tt != t or oo != o
                    or a * t != p1 or a * o != p2 or s1 != p1 or s2 != p2
                    or p1 + p2 != sm or fin != a * b or sm != fin):
                return "worked_mul_split", "wrong_worked_mul_split"
            return "worked_mul_split", None
        mg = _WORKED_MUL_GROUPS_RE.search(txt)
        if mg:
            ga, gb, mk, fin = (int(mg.group(i)) for i in range(1, 5))
            if ga != a or gb != b or mk != a * b or fin != a * b:
                return "worked_mul_groups", "wrong_worked_mul_groups"
            return "worked_mul_groups", None
        return "worked_mul", "malformed_worked_mul_body"

    mmd = _WORKED_STANDALONE_MUL_DISTRIB_RE.match(txt)
    if mmd:
        a, b, a10, bb1, a0, bb2, p1, p0, ans = (int(mmd.group(i)) for i in range(1, 10))
        if (a10 + a0 != a or bb1 != b or bb2 != b or a10 * b != p1 or a0 * b != p0 or p1 + p0 != ans or ans != a * b):
            return "worked_mul_distrib", "wrong_worked_mul_distrib"
        return "worked_mul_distrib", None

    mmp = _WORKED_STANDALONE_MUL_PARTIAL_RE.match(txt)
    if mmp:
        a, b, a1, b10, p1, a2, b0, p0, s1, s2, ans = (int(mmp.group(i)) for i in range(1, 12))
        if (a1 != a or a2 != a or b10 + b0 != b or a * b10 != p1 or a * b0 != p0 or s1 != p1 or s2 != p0 or p1 + p0 != ans or ans != a * b):
            return "worked_mul_partial", "wrong_worked_mul_partial"
        return "worked_mul_partial", None

    mmg = _WORKED_STANDALONE_MUL_GROUPS_RE.match(txt)
    if mmg:
        a, b, ga, gb, ans = (int(mmg.group(i)) for i in range(1, 6))
        if ga != a or gb != b or a * b != ans:
            return "worked_mul_groups", "wrong_worked_mul_groups"
        return "worked_mul_groups", None

    # 6) Worked division (wrapped R3 + standalone V4 + remainder)
    if txt.startswith("Divide ") and "Check:" in txt:
        md = _WORKED_DIV_RE.match(txt)
        if not md:
            return "worked_div", "malformed_worked_div"
        a, b, cb, cq, ca, da, db, dq, fin = (int(md.group(i)) for i in range(1, 10))
        if (b == 0 or a % b != 0 or cb != b or ca != a or da != a or db != b
                or cb * cq != ca or dq != a // b or fin != dq or cq != dq):
            return "worked_div", "wrong_worked_div"
        return "worked_div", None

    mdc = _WORKED_STANDALONE_DIV_CHECK_RE.match(txt)
    if mdc:
        a, b, q1, b1, a1, a2, b2, q2 = (int(mdc.group(i)) for i in range(1, 9))
        if b == 0 or a % b != 0 or b1 != b or b2 != b or a1 != a or a2 != a or q1 * b != a or q2 != q1 or q2 != a // b:
            return "worked_div_check", "wrong_worked_div_check"
        return "worked_div_check", None

    mdr = _WORKED_STANDALONE_DIV_REM_RE.match(txt)
    if mdr:
        a, b, q1, b1, prod, a2, p2, rem, q2, r2 = (int(mdr.group(i)) for i in range(1, 11))
        if (b == 0 or b1 != b or a2 != a or p2 != prod or q1 * b != prod
                or a - prod != rem or not (0 < rem < b) or q2 != q1 or r2 != rem):
            return "worked_div_rem", "wrong_worked_div_rem"
        return "worked_div_rem", None

    # 7) Other V4 worked templates (multistep, frac, pct, gcd/lcm, linear, geom, rate, round, place, unit, sort, cmp, fib, missing, money, time, stories)
    mms = _WORKED_MULTISTEP_RE.match(txt)
    if mms:
        g = mms.groups()
        if g[0] is not None:
            a, op, b, c, a2, op2, b2, mid, mid2, c2, ans = int(g[0]), g[1], int(g[2]), int(g[3]), int(g[4]), g[5], int(g[6]), int(g[7]), int(g[8]), int(g[9]), int(g[10])
            ok = (a == a2 and b == b2 and c == c2 and op == op2 and mid == mid2 and mid == _eval_op(a, op, b) and ans == mid * c)
        elif g[11] is not None:
            a, b, c, a2, b2, mid, mid2, c2, ans = (int(g[i]) for i in range(11, 20))
            ok = (a == a2 and b == b2 and c == c2 and mid == mid2 and mid == a + b and ans == mid - c)
        elif g[20] is not None:
            a, b, op, c, a2, b2, mid, mid2, op2, c2, ans = int(g[20]), int(g[21]), g[22], int(g[23]), int(g[24]), int(g[25]), int(g[26]), int(g[27]), g[28], int(g[29]), int(g[30])
            ok = (a == a2 and b == b2 and c == c2 and op == op2 and mid == mid2 and mid == a * b and ans == _eval_op(mid, op, c))
        else:
            a, b, c, b2, c2, mid, a2, mid2, ans = (int(g[i]) for i in range(31, 40))
            ok = (a == a2 and b == b2 and c == c2 and mid == mid2 and mid == b * c and ans == a + mid)
        return "worked_multistep", (None if ok else "wrong_worked_multistep")

    mmn = _WORKED_MONEY_RE.match(txt)
    if mmn:
        c1 = int(mmn.group(1)) * 100 + int(mmn.group(2))
        c2 = int(mmn.group(3)) * 100 + int(mmn.group(4))
        tot = int(mmn.group(5)) * 100 + int(mmn.group(6))
        pay = int(mmn.group(7)) * 100 + int(mmn.group(8))
        chg = int(mmn.group(9)) * 100 + int(mmn.group(10))
        return "worked_money", (None if (c1 + c2 == tot and pay - tot == chg and chg >= 0) else "wrong_worked_money")

    mtm = _WORKED_TIME_RE.match(txt)
    if mtm:
        sh, sm, dur, eh, em = (int(mtm.group(i)) for i in range(1, 6))
        days, rem = divmod(sh * 60 + sm + dur, 1440)
        exp_h, exp_m = divmod(rem, 60)
        tag = mtm.group(6)
        day_ok = (days == 0 and tag is None) or (days == 1 and tag == "the following day") or (days >= 2 and mtm.group(7) is not None and int(mtm.group(7)) == days)
        return "worked_time", (None if (0 <= sh < 24 and 0 <= sm < 60 and eh == exp_h and em == exp_m and day_ok) else "wrong_worked_time")

    mfs = _WORKED_FRAC_SIMP_RE.match(txt)
    if mfs:
        import math
        num, den, g1, g2, gv, dv, sn, sd = (int(mfs.group(i)) for i in range(1, 9))
        ok = (g1 == num and g2 == den and dv == gv and gv == math.gcd(num, den) and sn == num // gv and sd == den // gv and math.gcd(sn, sd) == 1)
        return "worked_frac_simp", (None if ok else "wrong_worked_frac_simp")

    mpc = _WORKED_PCT_OF_RE.match(txt)
    if mpc:
        pct, base, p2, b2, b3, p3, ans = (int(mpc.group(i)) for i in range(1, 8))
        ok = (p2 == pct and p3 == pct and b2 == base and b3 == base and ans * 100 == base * pct)
        return "worked_pct_of", (None if ok else "wrong_worked_pct_of")

    mgc = _WORKED_GCD_RE.match(txt)
    if mgc:
        import math
        a, b, a2, b2, g = (int(mgc.group(i)) for i in range(1, 6))
        return "worked_gcd", (None if (a == a2 and b == b2 and g == math.gcd(a, b)) else "wrong_worked_gcd")

    mlc = _WORKED_LCM_RE.match(txt)
    if mlc:
        import math
        a, b, a2, b2, g, a3, b3, g2, l = (int(mlc.group(i)) for i in range(1, 10))
        ok = (a == a2 == a3 and b == b2 == b3 and g == g2 == math.gcd(a, b) and l == (a * b) // g)
        return "worked_lcm", (None if ok else "wrong_worked_lcm")

    mln = _WORKED_LINEAR2_RE.match(txt)
    if mln:
        a, op, b, c, verb, b2, a2, mid, a3, x = (int(mln.group(1)), mln.group(2), int(mln.group(3)), int(mln.group(4)), mln.group(5), int(mln.group(6)), int(mln.group(7)), int(mln.group(8)), int(mln.group(9)), int(mln.group(10)))
        exp_mid = (c - b) if op == "+" else (c + b)
        exp_verb = "subtract" if op == "+" else "add"
        ok = (verb == exp_verb and b2 == b and a2 == a == a3 and mid == exp_mid and mid == a * x)
        return "worked_linear2", (None if ok else "wrong_worked_linear2")

    mra = _WORKED_RECT_AREA_RE.match(txt)
    if mra:
        w, h, w2, h2, ar = (int(mra.group(i)) for i in range(1, 6))
        return "worked_rect_area", (None if (w == w2 and h == h2 and w * h == ar) else "wrong_worked_rect_area")

    mrp = _WORKED_RECT_PER_RE.match(txt)
    if mrp:
        w, h, w2, h2, s, per = (int(mrp.group(i)) for i in range(1, 7))
        return "worked_rect_per", (None if (w == w2 and h == h2 and w + h == s and 2 * s == per) else "wrong_worked_rect_per")

    mrt = _WORKED_RATE_RE.match(txt)
    if mrt:
        sp, hr, sp2, hr2, dist = (int(mrt.group(i)) for i in range(1, 6))
        return "worked_rate", (None if (sp == sp2 and hr == hr2 and sp * hr == dist) else "wrong_worked_rate")

    mrd = _WORKED_ROUND_RE.match(txt)
    if mrd:
        n, pl, n2, rnd = (int(mrd.group(i)) for i in range(1, 5))
        return "worked_round", (None if (n == n2 and rnd == ((n + pl // 2) // pl) * pl) else "wrong_worked_round")

    mpl = _WORKED_PLACE_RE.match(txt)
    if mpl:
        n, th, hu, te, on, n2 = (int(mpl.group(i)) for i in range(1, 7))
        return "worked_place", (None if (n == n2 and th + hu + te + on == n) else "wrong_worked_place")

    mun = _WORKED_UNIT_RE.match(txt)
    if mun:
        val, src_u, dst_word, val2, src_u2, whole, frac_s, dst_abbr = (
            int(mun.group(1)), mun.group(2), mun.group(3), int(mun.group(4)),
            mun.group(5), int(mun.group(6)), mun.group(7), mun.group(8),
        )
        exp_word, exp_abbr, div, frac_w = _UNIT_SPEC[src_u]
        exp_w, exp_f = divmod(val, div)
        ok = (
            src_u2 == src_u
            and dst_word == exp_word
            and dst_abbr == exp_abbr
            and val == val2
            and whole == exp_w
            and len(frac_s) == frac_w
            and frac_s == f"{exp_f:0{frac_w}d}"
        )
        return "worked_unit", (None if ok else "wrong_worked_unit")

    mso = _WORKED_SORT_RE.match(txt)
    if mso:
        raw_l = [int(x.strip()) for x in mso.group(1).split(",")]
        srt_l = [int(x.strip()) for x in mso.group(2).split(",")]
        return "worked_sort", (None if sorted(raw_l) == srt_l else "wrong_worked_sort")

    mcp = _WORKED_COMPARE_RE.match(txt)
    if mcp:
        a, b, a2, sym, b2, a3, wd, b3 = int(mcp.group(1)), int(mcp.group(2)), int(mcp.group(3)), mcp.group(4), int(mcp.group(5)), int(mcp.group(6)), mcp.group(7), int(mcp.group(8))
        ok = (a == a2 == a3 and b == b2 == b3 and ((a > b and sym == ">" and wd == "greater") or (a < b and sym == "<" and wd == "less")))
        return "worked_compare", (None if ok else "wrong_worked_compare")

    mfb = _WORKED_FIB_RE.match(txt)
    if mfb:
        seq = [int(x.strip()) for x in mfb.group(1).split(",")]
        x4, x3, nxt = int(mfb.group(2)), int(mfb.group(3)), int(mfb.group(4))
        ok = len(seq) >= 3 and all(seq[i] + seq[i + 1] == seq[i + 2] for i in range(len(seq) - 2)) and x4 == seq[-1] and x3 == seq[-2] and x4 + x3 == nxt
        return "worked_fib", (None if ok else "wrong_worked_fib")

    mma = _WORKED_MISSING_ADD_RE.match(txt)
    if mma:
        a, s, s2, a2, x = (int(mma.group(i)) for i in range(1, 6))
        return "worked_missing_add", (None if (a == a2 and s == s2 and s - a == x and a + x == s) else "wrong_worked_missing_add")

    mmm = _WORKED_MISSING_MUL_RE.match(txt)
    if mmm:
        a, p, p2, a2, x = (int(mmm.group(i)) for i in range(1, 6))
        return "worked_missing_mul", (None if (a == a2 and p == p2 and a != 0 and p % a == 0 and p // a == x) else "wrong_worked_missing_mul")

    m_twa = _WORKED_TWOSTEP_ADD_SUB_RE.match(txt)
    if m_twa:
        a, b, c, a2, b2, mid, mid2, c2, ans = (int(m_twa.group(i)) for i in range(1, 10))
        ok = (a == a2 and b == b2 and c == c2 and mid == mid2 and a + b == mid and mid - c == ans and ans >= 0)
        return "worked_twostep_add_sub", (None if ok else "wrong_worked_twostep_add_sub")

    m_twm = _WORKED_TWOSTEP_MUL_ADD_RE.match(txt)
    if m_twm:
        p, e, ex, p2, e2, mid, mid2, ex2, ans = (int(m_twm.group(i)) for i in range(1, 10))
        ok = (p == p2 and e == e2 and ex == ex2 and mid == mid2 and p * e == mid and mid + ex == ans)
        return "worked_twostep_mul_add", (None if ok else "wrong_worked_twostep_mul_add")

    mst = _WORKED_STORY_RE.match(txt)
    if mst:
        exp = _eval_op(int(mst.group(1)), mst.group(2), int(mst.group(3)))
        return "worked_story", (None if exp is not None and exp == int(mst.group(4)) else "wrong_worked_story")

    # Strict mathematical checks for ALL 6 question_word direct templates
    for q_kind, q_rx in (
        ("question_word_gain", _QW_GAIN_RE),
        ("question_word_lose", _QW_LOSE_RE),
        ("question_word_packs", _QW_PACKS_RE),
        ("question_word_share", _QW_SHARE_RE),
        ("question_word_twostep_as", _QW_TWOSTEP_AS_RE),
        ("question_word_twostep_ma", _QW_TWOSTEP_MA_RE),
    ):
        mq = q_rx.match(txt)
        if mq:
            if q_kind == "question_word_gain":
                ok = int(mq.group(1)) + int(mq.group(2)) == int(mq.group(3))
            elif q_kind == "question_word_lose":
                ok = int(mq.group(1)) - int(mq.group(2)) == int(mq.group(3))
            elif q_kind == "question_word_packs":
                ok = int(mq.group(1)) * int(mq.group(2)) == int(mq.group(3))
            elif q_kind == "question_word_share":
                b = int(mq.group(2))
                ok = b != 0 and int(mq.group(1)) % b == 0 and int(mq.group(1)) // b == int(mq.group(3))
            elif q_kind == "question_word_twostep_as":
                ok = int(mq.group(1)) + int(mq.group(2)) - int(mq.group(3)) == int(mq.group(4))
            else:
                ok = int(mq.group(1)) * int(mq.group(2)) + int(mq.group(3)) == int(mq.group(4))
            return q_kind, (None if ok else f"wrong_{q_kind}")

    if _QUESTION_WORD_RE.match(txt):
        return "question_word_unknown", None

    # Strict mathematical checks for ALL 6 order_missing direct templates
    mo_a = _OM_MISS_ADD_RE.match(txt)
    if mo_a:
        a = int(mo_a.group(1) if mo_a.group(1) is not None else mo_a.group(2))
        s, x = int(mo_a.group(3)), int(mo_a.group(4))
        return "om_missing_add", (None if a + x == s else "wrong_om_missing_add")
    mo_s = _OM_MISS_SUB_RE.match(txt)
    if mo_s:
        hi, res, x = int(mo_s.group(1)), int(mo_s.group(2)), int(mo_s.group(3))
        return "om_missing_sub", (None if hi - x == res else "wrong_om_missing_sub")
    mo_m = _OM_MISS_MUL_RE.match(txt)
    if mo_m:
        a = int(mo_m.group(1) if mo_m.group(1) is not None else mo_m.group(3))
        p = int(mo_m.group(2) if mo_m.group(2) is not None else mo_m.group(4))
        x = int(mo_m.group(5))
        return "om_missing_mul", (None if a * x == p else "wrong_om_missing_mul")
    mo_sa = _OM_SEQ_ADD_RE.match(txt)
    if mo_sa:
        st, s0, s1, s2, s3, s4 = (int(mo_sa.group(i)) for i in range(1, 7))
        return "om_seq_add", (None if (s1 - s0 == st and s2 - s1 == st and s3 - s2 == st and s4 - s3 == st) else "wrong_om_seq_add")
    mo_sm = _OM_SEQ_MUL_RE.match(txt)
    if mo_sm:
        rt, s0, s1, s2, s3, s4 = (int(mo_sm.group(i)) for i in range(1, 7))
        return "om_seq_mul", (None if (s0 * rt == s1 and s1 * rt == s2 and s2 * rt == s3 and s3 * rt == s4) else "wrong_om_seq_mul")
    mo_cp = _OM_COMPARE_RE.match(txt)
    if mo_cp:
        adj, a, b, ans = mo_cp.group(1), int(mo_cp.group(2)), int(mo_cp.group(3)), int(mo_cp.group(4))
        exp = max(a, b) if adj == "larger" else min(a, b)
        return "om_compare", (None if a != b and ans == exp else "wrong_om_compare")

    if _ORDER_MISSING_DIRECT_RE.match(txt):
        return "order_missing_unknown", None

    # Standalone `Worked example:` that didn't match ANY known template -> explicit error if malformed!
    if txt.startswith("Worked example:"):
        return "worked_unknown", None

    return "unknown", None


def check_doc_math_integrity(txt: str) -> str | None:
    """Return error reason string if `txt` fails format or arithmetic checks, else None."""
    _, err = classify_and_validate_math_doc(txt)
    return err


def is_allowed_math_doc(
    txt: str,
    blocked_fams: set,
    v3dev_hashes: set[str],
    extra_used: tuple | list = (),
) -> tuple[bool, str | None]:
    """Unified pre-packing gate applied identically to BOTH fresh cache docs AND replay docs."""
    tpl_kind, err = classify_and_validate_math_doc(txt)
    if err is not None:
        return False, err
    if tpl_kind in UNKNOWN_TEMPLATE_KINDS:
        return False, f"unknown_template:{tpl_kind}"
    if doc_hash(txt) in v3dev_hashes:
        return False, "v3_dev_overlap"
    if extra_used and blocked_fams.intersection(extra_used):
        return False, "reserved_used_family"
    all_fams = extract_all_math_families(txt)
    if blocked_fams.intersection(all_fams):
        return False, "reserved_family"
    return True, None


def validate_packed_math_slice(
    math_arr: np.ndarray,
    tok,
    eos_id: int,
    blocked_fams: set,
    v3dev_hashes: set[str],
    *,
    block_size: int = BLOCK_SIZE,
    max_error_samples: int = 10,
) -> dict:
    """Validate every EOS-delimited document in a packed math_logic token array.

    Rejects Python tuple representations, incorrect arithmetic answers (including intermediate
    carry/borrow/split/check digits and standalone Worked example docs), malformed formatting,
    protected block cuts, v3_dev overlap, and literal + instruction + intermediate reserved facts.
    Also reports template coverage and unknown templates separately.
    """
    if len(math_arr) % block_size != 0:
        raise RuntimeError(f"math_arr length {len(math_arr)} is not a multiple of block_size {block_size}")
    n_blocks = len(math_arr) // block_size
    cuts = sum(1 for b in range(n_blocks) if int(math_arr[(b + 1) * block_size - 1]) != eos_id)
    ends = np.flatnonzero(math_arr == eos_id)
    errors = Counter()
    error_samples: list[dict] = []
    template_counts = Counter()
    unknown_samples: list[str] = []
    leaked_literal = 0
    leaked_instruction = 0
    leaked_intermediate = 0
    leaked_v3dev = 0
    tuple_hits = 0
    bare_total = 0
    bare_ok = 0
    pp_addsub_lt100 = 0
    pp_addsub_total = 0
    pp_addsub_lt100_by_pos = Counter()
    pp_addsub_ge100_by_pos = Counter()
    pp_addsub_cb = 0
    pp_addsub_cb_total = 0
    pp_op_bare = Counter()
    worked_checked = 0
    doc_seen = Counter()
    dup_by_len = Counter()
    tot_by_len = Counter()
    packed_bytes = 0

    def _rec(reason: str, txt: str):
        errors[reason] += 1
        if len(error_samples) < max_error_samples:
            error_samples.append({"reason": reason, "text": txt[:200]})

    start = 0
    for end in ends:
        ids_t = tuple(math_arr[start:end].tolist())
        ln = len(ids_t) + 1
        rem_before = block_size - (start % block_size)
        txt = tok.decode(list(ids_t), skip_special_tokens=False)
        packed_bytes += len(txt.encode("utf-8"))
        start = int(end) + 1
        len_bucket = "le24" if ln <= 24 else "gt24"
        tot_by_len[len_bucket] += 1
        if doc_seen[ids_t] >= 1:
            dup_by_len[len_bucket] += 1
        doc_seen[ids_t] += 1
        if has_python_tuple_repr(txt):
            tuple_hits += 1
        tpl_kind, bad_reason = classify_and_validate_math_doc(txt)
        template_counts[tpl_kind] += 1
        if tpl_kind in UNKNOWN_TEMPLATE_KINDS:
            if len(unknown_samples) < 8:
                unknown_samples.append(txt[:180])
        if bad_reason is not None:
            _rec(bad_reason, txt)
        if doc_hash(txt) in v3dev_hashes:
            leaked_v3dev += 1
            _rec("v3_dev_overlap", txt)

        lit_fams = set(extract_equations_from_text(txt))
        inter_fams = extract_worked_intermediate_families(txt)
        all_fams = extract_all_math_families(txt)
        if lit_fams and blocked_fams.intersection(lit_fams):
            leaked_literal += 1
            _rec("reserved_literal_family", txt)
        if inter_fams and blocked_fams.intersection(inter_fams):
            leaked_intermediate += 1
            _rec("reserved_intermediate_family", txt)
        if all_fams and blocked_fams.intersection(all_fams) and not (lit_fams and blocked_fams.intersection(lit_fams)) and not (inter_fams and blocked_fams.intersection(inter_fams)):
            leaked_instruction += 1
            _rec("reserved_instruction_family", txt)

        if tpl_kind.startswith("worked_"):
            worked_checked += 1
        is_b, ok_b = _check_bare_eq(txt)
        if is_b:
            bare_total += 1
            if ok_b:
                bare_ok += 1
            m = _BARE_EQ_RE.match(txt)
            if m:
                a_v, op_s, b_v, ans_v = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
                pp_op_bare[op_s] += 1
                if op_s in ("+", "-"):
                    pp_addsub_total += 1
                    pos_b = "end<=48" if rem_before <= 48 else "mid/start>48"
                    if ans_v < 100:
                        pp_addsub_lt100 += 1
                        pp_addsub_lt100_by_pos[pos_b] += 1
                    else:
                        pp_addsub_ge100_by_pos[pos_b] += 1
                    pp_addsub_cb_total += 1
                    if (op_s == "+" and _has_add_carry(a_v, b_v)) or (op_s == "-" and _has_sub_borrow(a_v, b_v)):
                        pp_addsub_cb += 1

    unknown_total = sum(template_counts.get(k, 0) for k in UNKNOWN_TEMPLATE_KINDS)
    packed_unique = len(doc_seen)
    packed_dups = int(len(ends)) - packed_unique
    top_repeated = [
        {"count": int(cnt), "text": tok.decode(list(ids_t), skip_special_tokens=False)[:120]}
        for ids_t, cnt in doc_seen.most_common(10)
        if cnt > 1
    ]
    return {
        "total_docs": int(len(ends)),
        "unique_docs": packed_unique,
        "duplicate_docs": packed_dups,
        "duplicate_rate_pct": round(100.0 * packed_dups / max(len(ends), 1), 3),
        "dup_by_len_bucket": {
            b: {"total": int(tot_by_len[b]), "dups": int(dup_by_len[b]), "dup_rate_pct": round(100.0 * dup_by_len[b] / max(tot_by_len[b], 1), 3)}
            for b in ("le24", "gt24")
        },
        "top_repeated_docs": top_repeated,
        "utf8_bytes_checked": packed_bytes,
        "protected_cuts": cuts,
        "tuple_hits": tuple_hits,
        "leaked_literal_families": leaked_literal,
        "leaked_instruction_families": leaked_instruction,
        "leaked_intermediate_families": leaked_intermediate,
        "leaked_v3_dev_docs": leaked_v3dev,
        "worked_checked": worked_checked,
        "bare_eq_total": bare_total,
        "bare_eq_correct": bare_ok,
        "bare_eq_by_op": dict(pp_op_bare),
        "bare_addsub_total": pp_addsub_total,
        "bare_addsub_lt100": pp_addsub_lt100,
        "bare_addsub_lt100_share": round(pp_addsub_lt100 / max(pp_addsub_total, 1), 4),
        "bare_addsub_lt100_by_pos": dict(pp_addsub_lt100_by_pos),
        "bare_addsub_ge100_by_pos": dict(pp_addsub_ge100_by_pos),
        "bare_addsub_carry_borrow_share": round(pp_addsub_cb / max(pp_addsub_cb_total, 1), 4),
        "template_counts": dict(template_counts),
        "unknown_template_count": unknown_total,
        "unknown_template_share_pct": round(100.0 * unknown_total / max(len(ends), 1), 3),
        "unknown_samples": unknown_samples,
        "error_counts": dict(errors),
        "error_samples": error_samples,
        "passed": (cuts == 0 and tuple_hits == 0 and not errors and unknown_total == 0),
    }


def _has_add_carry(a: int, b: int) -> bool:
    while a > 0 or b > 0:
        if (a % 10) + (b % 10) >= 10:
            return True
        a //= 10
        b //= 10
    return False


def _has_sub_borrow(hi: int, lo: int) -> bool:
    while hi > 0 or lo > 0:
        if (hi % 10) < (lo % 10):
            return True
        hi //= 10
        lo //= 10
    return False


def _load_v4_dev_fams() -> set:
    if not ARITH_V4_DEV_PATH.is_file():
        return set()
    items = json.loads(ARITH_V4_DEV_PATH.read_text(encoding="utf-8"))
    fks = set()
    for it in items:
        a, b, op = int(it["a"]), int(it["b"]), it["op"]
        if op == "add":
            fks.add(add_family_key(a, b))
        elif op == "sub":
            fks.add(sub_family_key(a, b))
        elif op == "mul":
            fks.add(mul_family_key(a, b))
        else:
            fks.add(div_family_key(a, b))
    return fks


def _load_v3dev_math_hashes(tok, eos_id: int) -> set[str]:
    v3m = json.loads((FIXED_DEV_DIR / "manifest.json").read_text(encoding="utf-8"))
    meta = v3m["splits"]["v3_dev"]["by_source"]["math_logic"]
    s0, s1 = int(meta["token_offset_start"]), int(meta["token_offset_end"])
    arr = np.memmap(FIXED_DEV_DIR / "v3_dev.bin", dtype="<u2", mode="r")
    try:
        sub = np.array(arr[s0:s1], copy=True)
    finally:
        if getattr(arr, "_mmap", None) is not None:
            arr._mmap.close()
    hashes = set()
    start = 0
    for end in np.flatnonzero(sub == eos_id):
        txt = tok.decode(sub[start:end].tolist(), skip_special_tokens=False)
        hashes.add(doc_hash(txt))
        start = end + 1
    return hashes


def _gen_replay_doc(rng: random.Random, blocked_fams: set, op: str) -> tuple[str, dict] | None:
    """Generate one rebalanced controlled-replay arithmetic example.

    Balances:
    - add/sub: 50% ans < 100, 50% ans >= 100; 50% carry/borrow, 50% non-carry/non-borrow.
    - mul: 70% in-range 2..35 x 2..35 + 30% 2..12 x 13..99.
    - div: exact q in 2..120, b in 2..28 (extra weight on small b<=12, q<=20 to protect V2.1!).
    - Surface formats: bare eq, single-number, plain Answer:, English word phrasing
      ("plus"/"minus"/"times"/"divided by"), and worked carry/borrow/partial/check.
    """
    if op == "add":
        want_lt100 = rng.random() < 0.50
        want_cb = rng.random() < 0.50
        a = b = -1
        for _ in range(80):
            if want_lt100:
                a = rng.randint(1, 95)
                b = rng.randint(1, 99 - a)
            else:
                a = rng.randint(10, 149)
                b = rng.randint(max(1, 100 - a), 149)
            if _has_add_carry(a, b) == want_cb:
                break
        if a <= 0 or b <= 0 or _has_add_carry(a, b) != want_cb:
            return None
        ans = a + b
        if add_family_key(a, b) in blocked_fams:
            return None
        r = rng.random()
        if r < 0.36:
            txt, fmt = f"{a} + {b} = {ans}", "bare"
        elif r < 0.62:
            txt, fmt = f"What is {a} + {b}? Answer with a single number: {ans}", "single"
        elif r < 0.72:
            txt, fmt = f"What is {a} + {b}? Answer: {ans}", "what"
        elif r < 0.82:
            txt, fmt = f"What is {a} plus {b}? Answer: {ans}", "word"
        else:
            worked_txt, used = _worked_add_carry(a, b)
            txt, fmt = f"Add {a} and {b}.\n{worked_txt}", "worked"
            if blocked_fams.intersection(used) or blocked_fams.intersection(extract_worked_intermediate_families(txt)):
                return None
        return txt, {"op": "add", "fmt": fmt, "lt100": ans < 100, "cb": want_cb, "sym": "+", "used": used if fmt == "worked" else (add_family_key(a, b),)}

    if op == "sub":
        want_lt100 = rng.random() < 0.50
        want_cb = rng.random() < 0.50
        hi = lo = -1
        for _ in range(80):
            if want_lt100:
                ans_t = rng.randint(2, 99)
                lo = rng.randint(1, 99)
                hi = ans_t + lo
                if hi > 199:
                    continue
            else:
                ans_t = rng.randint(100, 299)
                lo = rng.randint(10, 199)
                hi = ans_t + lo
            if _has_sub_borrow(hi, lo) == want_cb:
                break
        if hi <= lo or _has_sub_borrow(hi, lo) != want_cb:
            return None
        ans = hi - lo
        if sub_family_key(hi, lo) in blocked_fams:
            return None
        r = rng.random()
        if r < 0.36:
            txt, fmt = f"{hi} - {lo} = {ans}", "bare"
        elif r < 0.62:
            txt, fmt = f"What is {hi} - {lo}? Answer with a single number: {ans}", "single"
        elif r < 0.72:
            txt, fmt = f"What is {hi} - {lo}? Answer: {ans}", "what"
        elif r < 0.82:
            txt, fmt = f"What is {hi} minus {lo}? Answer: {ans}", "word"
        else:
            worked_txt, used = _worked_sub_borrow(hi, lo)
            txt, fmt = f"Subtract {lo} from {hi}.\n{worked_txt}", "worked"
            if blocked_fams.intersection(used) or blocked_fams.intersection(extract_worked_intermediate_families(txt)):
                return None
        return txt, {"op": "sub", "fmt": fmt, "lt100": ans < 100, "cb": want_cb, "sym": "-", "used": used if fmt == "worked" else (sub_family_key(hi, lo),)}

    if op == "mul":
        if rng.random() < 0.70:
            a = rng.randint(2, 35)
            b = rng.randint(2, 35)
        else:
            a = rng.randint(2, 12)
            b = rng.randint(13, 99)
        if rng.random() < 0.5:
            a, b = b, a
        ans = a * b
        if mul_family_key(a, b) in blocked_fams:
            return None
        sym = "×" if rng.random() < 0.5 else "*"
        r = rng.random()
        if r < 0.38:
            txt, fmt = f"{a} {sym} {b} = {ans}", "bare"
        elif r < 0.64:
            txt, fmt = f"What is {a} {sym} {b}? Answer with a single number: {ans}", "single"
        elif r < 0.74:
            txt, fmt = f"What is {a} {sym} {b}? Answer: {ans}", "what"
        elif r < 0.84:
            txt, fmt = f"What is {a} times {b}? Answer: {ans}", "word"
        else:
            tens, ones = (b // 10) * 10, b % 10
            if tens > 0 and ones > 0:
                txt = (
                    f"Multiply {a} × {b}.\n"
                    f"Split {b} = {tens} + {ones}: {a} × {tens} = {a * tens}, {a} × {ones} = {a * ones}. "
                    f"Sum = {a * tens} + {a * ones} = {ans}.\nFinal answer: {ans}"
                )
            else:
                txt = f"Multiply {a} × {b}.\n{a} groups of {b} make {ans}.\nFinal answer: {ans}"
            fmt = "worked"
        return txt, {"op": "mul", "fmt": fmt, "lt100": ans < 100, "cb": False, "sym": sym}

    # div: bias 35% toward small exact facts (b<=12, q<=20) to reinforce basic division + V2.1
    if rng.random() < 0.35:
        b = rng.randint(2, 12)
        q = rng.randint(2, 20)
    else:
        b = rng.randint(2, 28)
        q = rng.randint(2, 120)
    a = b * q
    if div_family_key(a, b) in blocked_fams:
        return None
    sym = "÷" if rng.random() < 0.5 else "/"
    r = rng.random()
    if r < 0.38:
        txt, fmt = f"{a} {sym} {b} = {q}", "bare"
    elif r < 0.64:
        txt, fmt = f"What is {a} {sym} {b}? Answer with a single number: {q}", "single"
    elif r < 0.74:
        txt, fmt = f"What is {a} {sym} {b}? Answer: {q}", "what"
    elif r < 0.84:
        txt, fmt = f"What is {a} divided by {b}? Answer: {q}", "word"
    else:
        txt, fmt = f"Divide {a} by {b}.\nCheck: {b} × {q} = {a}, so {a} {sym} {b} = {q}.\nFinal answer: {q}", "worked"
    return txt, {"op": "div", "fmt": fmt, "lt100": q < 100, "cb": False, "sym": sym}


def _pack_exact_blocks(items: list[tuple[list[int], int, int]], n_blocks: int, eos_id: int) -> tuple[np.ndarray, int, list[int]]:
    """Linear-time exact-fit packer producing EXACTLY `n_blocks` complete 512-token blocks.

    Each item is (token_ids_without_eos, utf8_bytes, source_flag: 0=fresh, 1=replay).
    Never leaves an unfillable gap 1..min_ln-1; uses short bare equations to hit rem=0 exactly.
    """
    by_len: dict[int, deque[tuple[list[int], int, int]]] = defaultdict(deque)
    non_empty_lens: set[int] = set()
    for it in items:
        ln = len(it[0]) + 1
        if 1 <= ln <= BLOCK_SIZE:
            by_len[ln].append(it)
            non_empty_lens.add(ln)

    out = np.empty(n_blocks * BLOCK_SIZE, dtype="<u2")
    pos = 0
    total_bytes = 0
    toks_by_flag = [0, 0]
    docs_by_flag = [0, 0]
    avail_desc = sorted(non_empty_lens, reverse=True)
    avail_asc = list(reversed(avail_desc))

    def _pop(ln: int):
        it = by_len[ln].popleft()
        if not by_len[ln]:
            non_empty_lens.discard(ln)
        return it

    def _two_sum_fill(rem: int):
        """Find two docs (a, b) with a + b == rem using historical `avail_asc` order.

        Preserves R3's exact packing distribution (~60% bare add/sub <100, ~58% replay) for
        a clean R4 vs R3 ablation. (Abundance-based `maxmin` was benchmarked and collapsed
        bare add/sub <100 to 15.94% because fresh cache is dominated by len 8-9 >=100.)
        """
        for a in avail_asc:
            if a > rem // 2:
                break
            if a not in non_empty_lens:
                continue
            b = rem - a
            if b in non_empty_lens and (b != a or len(by_len[a]) >= 2):
                return _pop(a), _pop(b)
        return None

    def _pick_tail_single(rem: int, min_ln: int):
        """Pick one doc when rem <= 48 and no 2-sum exact fill exists, avoiding dead-end remainders."""
        candidates = [
            ln for ln in avail_asc
            if ln in non_empty_lens
            and ln <= rem - min_ln
            and not (rem - ln == ln and len(by_len[ln]) < 2)
        ]
        if not candidates:
            return None
        # Prefer remainders that can finish cleanly (`rem - ln` in pool or >= max(min_ln, 16)), preserving avail_asc order
        safe = [
            ln for ln in candidates
            if ((rem - ln) in non_empty_lens and (rem - ln != ln or len(by_len[ln]) >= 2))
            or (rem - ln) >= max(min_ln, 16)
        ]
        pool = safe if safe else candidates
        return _pop(pool[0])

    def _exact_tail_fill(rem: int):
        """Find 2+ docs summing to `rem` exactly using memoized DFS in historical `avail_asc` order.

        Called only when `rem <= 64` and neither 1-sum nor 2-sum hits. Solves cases like
        remaining pool `{7, 8, 9}` with `rem=29` (`7+7+7+8`) or `rem=56` without creating
        unfillable gaps (like `rem=13` or `rem=20` when `len=6` is exhausted).
        """
        small_lens = [ln for ln in avail_asc if ln <= rem and ln in non_empty_lens]
        dead: set[int] = set()
        used_counts: dict[int, int] = {}

        def _dfs(need: int) -> list[int] | None:
            if need == 0:
                return []
            if need in dead:
                return None
            # Quick 1-doc exact close
            if need in non_empty_lens and used_counts.get(need, 0) < len(by_len[need]):
                return [need]
            for ln in small_lens:
                if ln > need:
                    break
                if used_counts.get(ln, 0) >= len(by_len[ln]):
                    continue
                used_counts[ln] = used_counts.get(ln, 0) + 1
                sub = _dfs(need - ln)
                if sub is not None:
                    return [ln] + sub
                used_counts[ln] -= 1
            dead.add(need)
            return None

        chosen = _dfs(rem)
        if chosen is None:
            return None
        return [_pop(ln) for ln in chosen]

    # Shuffle per-length deques so fresh/replay/ops/lt100 mix evenly
    rng_pack = random.Random(12345)
    for dq in by_len.values():
        tmp = list(dq)
        rng_pack.shuffle(tmp)
        dq.clear()
        dq.extend(tmp)
    for b_idx in range(n_blocks):
        rem = BLOCK_SIZE
        while rem > 0:
            # Recompute min_ln on EVERY step so emptying the shortest bucket mid-block cannot leave a dead-end remainder!
            min_ln = next((x for x in avail_asc if x in non_empty_lens), 1)
            picked_list = None
            if rem in non_empty_lens:
                picked_list = [_pop(rem)]
            elif rem <= 48:
                pair = _two_sum_fill(rem)
                if pair is not None:
                    picked_list = list(pair)
                else:
                    exact = _exact_tail_fill(rem)
                    if exact is not None:
                        picked_list = exact
                    else:
                        one = _pick_tail_single(rem, min_ln)
                        if one is not None:
                            picked_list = [one]
            else:
                # Choose largest fit that leaves >= 16 tokens for balanced exact fill
                # (on first slot, occasionally pick a smaller length so short bare eqs don't clump in last blocks)
                for ln in avail_desc:
                    if ln in non_empty_lens and (ln == rem or ln <= rem - max(min_ln, 16)):
                        if rem == BLOCK_SIZE and ln >= 64 and b_idx % 2 == 1:
                            continue
                        picked_list = [_pop(ln)]
                        break
                if picked_list is None:
                    for ln in avail_desc:
                        if ln in non_empty_lens and (ln == rem or ln <= rem - min_ln):
                            picked_list = [_pop(ln)]
                            break
            if not picked_list:
                break
            for ids, nb, flg in picked_list:
                ln = len(ids) + 1
                out[pos : pos + len(ids)] = ids
                out[pos + len(ids)] = eos_id
                pos += ln
                rem -= ln
                total_bytes += nb
                toks_by_flag[flg] += ln
                docs_by_flag[flg] += 1
        if rem != 0:
            raise RuntimeError(
                f"Exact packer ran out of gap-filler docs at block {b_idx}/{n_blocks} (rem={rem})."
            )
    # Shuffle final 512-token blocks? Done at call site after packing so fresh/replay interleave cleanly.
    return out, total_bytes, [toks_by_flag[0], toks_by_flag[1], docs_by_flag[0], docs_by_flag[1]]


def _check_bare_eq(text: str) -> tuple[bool, bool]:
    m = _BARE_EQ_RE.match(text)
    if not m:
        return False, True
    a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
    if op == "+":
        ok = (a + b == c)
    elif op == "-":
        ok = (a - b == c)
    elif op in ("*", "×"):
        ok = (a * b == c)
    else:
        ok = (b != 0 and a % b == 0 and a // b == c)
    return True, ok


def build_v4_r3(out_dir: Path, replay_share: float = 0.58, seed: int = 20261229, version_tag: str = "r3") -> dict:
    t0 = time.perf_counter()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output dir already non-empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Verifying base english_v4_676m/16k manifest & tokenizer...")
    base_man = verify_dataset_manifest(BASE_V4_DIR, check_eos_counts=False)
    tok, tok_sha = verify_tokenizer_file(
        TOKENIZER_PATH, expected_sha256=TOKENIZER_SHA256, expected_vocab_size=16384
    )
    eos_id = get_special_token_ids(tok)["<|eos|>"]
    math_meta = base_man["splits"]["train"]["by_source"]["math_logic"]
    assert int(math_meta["token_offset_start"]) == 0
    math_tokens_target = int(math_meta["tokens"])
    assert math_tokens_target % BLOCK_SIZE == 0
    math_blocks = math_tokens_target // BLOCK_SIZE
    print(f"  Replacing math_logic prefix: {math_tokens_target:,} toks ({math_blocks:,} exact 512-tok blocks)")

    # Build strict exclusion sets
    _, reserved_v2 = load_reserved_arith_families(ARITH_EVAL_V2_PATH)
    reserved_v4 = _load_v4_dev_fams()
    blocked_fams = reserved_v2 | reserved_v4
    v3dev_hashes = _load_v3dev_math_hashes(tok, eos_id)
    print(f"  Blocked canonical families: {len(reserved_v2)} (arith_v2) + {len(reserved_v4)} (arith_v4_dev) = {len(blocked_fams)} | v3_dev math hashes={len(v3dev_hashes)}")

    rng = random.Random(seed)
    replay_target = int(round(math_tokens_target * replay_share))
    fresh_target = math_tokens_target - replay_target

    # 2/5 Generate controlled replay pool (oversample +8% for exact gap filling)
    print(f"2/5 Generating controlled replay pool (~{replay_target:,} toks, ops balanced)...")
    ops = ("add", "sub", "mul", "div")
    replay_items: list[tuple[list[int], int, int]] = []
    replay_unique_hashes: set[str] = set()
    replay_op_counts = Counter()
    replay_fmt_counts = Counter()
    bare_addsub_lt100 = 0
    bare_addsub_total = 0
    bare_addsub_cb = 0
    replay_tok_sum = 0
    replay_target_over = int(replay_target * 1.25)
    replay_skipped_counts = Counter()
    replay_gen_none = 0
    op_idx = 0
    attempts = 0
    while replay_tok_sum < replay_target_over:
        op = ops[op_idx % 4]
        op_idx += 1
        attempts += 1
        res = _gen_replay_doc(rng, blocked_fams, op)
        if res is None:
            replay_gen_none += 1
            continue
        txt, info = res
        ok_doc, rej_reason = is_allowed_math_doc(txt, blocked_fams, v3dev_hashes, extra_used=info.get("used", ()))
        if not ok_doc:
            replay_skipped_counts[rej_reason or "rejected"] += 1
            continue
        ids = tok.encode(txt).ids
        ln = len(ids) + 1
        if ln > BLOCK_SIZE:
            continue
        replay_items.append((ids, len(txt.encode("utf-8")), 1))
        replay_unique_hashes.add(doc_hash(txt))
        replay_tok_sum += ln
        replay_op_counts[info["op"]] += 1
        replay_fmt_counts[info["fmt"]] += 1
        if info["op"] in ("add", "sub") and info["fmt"] == "bare":
            bare_addsub_total += 1
            if info["lt100"]:
                bare_addsub_lt100 += 1
            if info["cb"]:
                bare_addsub_cb += 1

    print(
        f"  Generated {len(replay_items):,} replay docs ({len(replay_unique_hashes):,} unique, {replay_tok_sum:,} toks) | "
        f"bare add/sub <100={bare_addsub_lt100/max(bare_addsub_total,1):.1%}, carry/borrow={bare_addsub_cb/max(bare_addsub_total,1):.1%}"
    )

    # 3/5 Sample fresh V4 math from cache (oversample +12% for exact gap filling)
    print(f"3/5 Sampling fresh V4 math from {BASE_MATH_CACHE.name} (~{fresh_target:,} toks)...")
    arr = np.fromfile(BASE_MATH_CACHE, dtype=np.uint16)
    ends = np.flatnonzero(arr == eos_id)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    order = list(range(len(ends)))
    rng.shuffle(order)

    fresh_items: list[tuple[list[int], int, int]] = []
    fresh_tok_sum = 0
    fresh_skipped_blocked = 0
    fresh_skipped_counts = Counter()
    fresh_target_over = int(fresh_target * 1.12)
    for idx in order:
        if fresh_tok_sum >= fresh_target_over:
            break
        ids = arr[starts[idx] : ends[idx]].tolist()
        ln = len(ids) + 1
        if ln <= 1 or ln > BLOCK_SIZE:
            continue
        txt = tok.decode(ids, skip_special_tokens=False)
        ok_doc, rej_reason = is_allowed_math_doc(txt, blocked_fams, v3dev_hashes)
        if not ok_doc:
            fresh_skipped_blocked += 1
            fresh_skipped_counts[rej_reason or "rejected"] += 1
            continue
        fresh_items.append((ids, len(txt.encode("utf-8")), 0))
        fresh_tok_sum += ln
    print(f"  Sampled {len(fresh_items):,} fresh docs ({fresh_tok_sum:,} toks, skipped={fresh_skipped_blocked:,} {dict(fresh_skipped_counts)})")

    # Reserve remaining short bare replay docs (<= 24 toks) balancing <100 and >=100
    # Wait: by_len shuffle mixes them cleanly; just grab ALL fresh short docs + balanced replay short docs!
    rng.shuffle(replay_items)
    rng.shuffle(fresh_items)
    # Keep exact replay/fresh balance before packing (+ historical 60k short filler buffer for R3 parity)
    all_items: list[tuple[list[int], int, int]] = []
    existing_ids: set[int] = set()
    f_toks = 0
    for it in fresh_items:
        if f_toks >= int(fresh_target * 1.02):
            break
        all_items.append(it)
        existing_ids.add(id(it))
        f_toks += len(it[0]) + 1
    r_toks = 0
    for it in replay_items:
        if r_toks >= int(replay_target * 1.05):
            break
        all_items.append(it)
        existing_ids.add(id(it))
        r_toks += len(it[0]) + 1
    # Note: historical R3 packing appends up to 60k short (<=24 tok) items per pool for exact gap filling.
    # Preserved here for fair R4 vs R3 comparison; exact duplicate-reference counts are logged below.
    short_fresh = [it for it in fresh_items if len(it[0]) + 1 <= 24]
    short_replay = [it for it in replay_items if len(it[0]) + 1 <= 24]
    rng.shuffle(short_fresh)
    rng.shuffle(short_replay)
    sf_buf = short_fresh[:60000]
    sr_buf = short_replay[:60000]
    filler_stats = {
        "policy": "historical_r3_fixed_60k_short_buffers_preserved",
        "short_fresh_available": len(short_fresh),
        "short_fresh_appended": len(sf_buf),
        "short_fresh_dup_refs": sum(1 for it in sf_buf if id(it) in existing_ids),
        "short_replay_available": len(short_replay),
        "short_replay_appended": len(sr_buf),
        "short_replay_dup_refs": sum(1 for it in sr_buf if id(it) in existing_ids),
        "base_items_before_filler": len(all_items),
    }
    all_items.extend(sf_buf)
    all_items.extend(sr_buf)

    # 4/5 Pack exact 57,693 blocks & stream-write new train.bin + copy val/v3_dev/test
    print(f"4/5 Packing {math_blocks:,} exact 512-token math blocks & assembling train.bin...")
    math_arr, math_utf8_bytes, pack_stats = _pack_exact_blocks(all_items, math_blocks, eos_id)
    # Shuffle block order so fresh & replay docs are evenly distributed across the slice
    blk_perm = np.random.default_rng(seed).permutation(math_blocks)
    math_arr = math_arr.reshape(math_blocks, BLOCK_SIZE)[blk_perm].reshape(-1)
    packed_fresh_toks, packed_replay_toks, packed_fresh_docs, packed_replay_docs = pack_stats
    packed_math_docs = packed_fresh_docs + packed_replay_docs

    # Post-packing full audit of the NEW math_logic slice
    print("5/5 Running full post-packing audit on math_logic slice...")
    audit = validate_packed_math_slice(math_arr, tok, eos_id, blocked_fams, v3dev_hashes, block_size=BLOCK_SIZE)
    assert audit["total_docs"] == packed_math_docs
    leaked_eq = audit["leaked_literal_families"] + audit["leaked_intermediate_families"]
    leaked_v3dev = audit["leaked_v3_dev_docs"]
    bad_deprecated = audit["error_counts"].get("deprecated_eq_q_answer", 0)
    bare_total = audit["bare_eq_total"]
    bare_ok = audit["bare_eq_correct"]
    pp_addsub_lt100 = audit["bare_addsub_lt100"]
    pp_addsub_total = audit["bare_addsub_total"]
    pp_op_bare = Counter(audit["bare_eq_by_op"])

    if not audit["passed"] or audit["unknown_template_count"] != 0:
        raise RuntimeError(
            f"POST-PACKING AUDIT FAILED: unknown={audit['unknown_template_count']} | "
            f"errors={audit['error_counts']} | samples={audit['error_samples'][:3]} | unknown_samples={audit['unknown_samples'][:3]}"
        )

    # Write train.bin atomically: new math_arr + byte-for-byte non-math tail of base train.bin
    train_out = out_dir / "train.bin"
    tail_offset_bytes = math_tokens_target * 2
    base_train = BASE_V4_DIR / "train.bin"
    with open(train_out, "wb") as fout:
        math_arr.tofile(fout)
        with open(base_train, "rb") as fin:
            fin.seek(tail_offset_bytes)
            while True:
                chunk = fin.read(16 << 20)
                if not chunk:
                    break
                fout.write(chunk)

    assert train_out.stat().st_size == base_train.stat().st_size
    for sp in ("val.bin", "v3_dev.bin", "test.bin"):
        src_p = BASE_V4_DIR / sp
        dst_p = out_dir / sp
        try:
            os.link(src_p, dst_p)
        except OSError:
            shutil.copy2(src_p, dst_p)

    # Build updated manifest & quality_report (version-specific, never inheriting misleading R2/R3 math stats)
    import hashlib
    h_tail = hashlib.sha256()
    with open(train_out, "rb") as ft:
        ft.seek(tail_offset_bytes)
        while True:
            chk = ft.read(16 << 20)
            if not chk:
                break
            h_tail.update(chk)
    non_math_tail_sha256 = h_tail.hexdigest()

    new_man = json.loads(json.dumps(base_man))
    new_man["dataset_version"] = portable_relpath(out_dir)
    new_man["build_version_tag"] = version_tag
    new_man["base_dataset_reused"] = portable_relpath(BASE_V4_DIR)
    new_man["non_math_tail_sha256"] = non_math_tail_sha256
    new_man["math_replay_policy"] = {
        "build_version_tag": version_tag,
        "target_replay_share": replay_share,
        "fresh_math_tokens": packed_fresh_toks,
        "intentional_replay_math_tokens": packed_replay_toks,
        "actual_replay_share": round(packed_replay_toks / math_tokens_target, 4),
        "fresh_math_docs": packed_fresh_docs,
        "intentional_replay_math_docs": packed_replay_docs,
        "packed_unique_docs": audit["unique_docs"],
        "packed_duplicate_docs": audit["duplicate_docs"],
        "packed_duplicate_rate_pct": audit["duplicate_rate_pct"],
        "replay_pool_generated_docs": len(replay_items),
        "replay_pool_unique_docs": len(replay_unique_hashes),
        "fresh_rejected_counts": dict(fresh_skipped_counts),
        "replay_rejected_counts": dict(replay_skipped_counts),
        "replay_gen_none_count": replay_gen_none,
        "unknown_template_count": audit["unknown_template_count"],
        "arith_eval_v4_dev": portable_relpath(ARITH_V4_DEV_PATH),
        "arith_eval_v4_dev_sha256": file_sha256(ARITH_V4_DEV_PATH),
        "seed": seed,
    }
    tr = new_man["splits"]["train"]
    old_math = tr["by_source"]["math_logic"]
    tr["utf8_bytes"] = int(tr["utf8_bytes"]) - int(old_math["utf8_bytes"]) + int(math_utf8_bytes)
    tr["docs"] = int(tr["docs"]) - int(old_math["docs"]) + int(packed_math_docs)
    old_math["utf8_bytes"] = int(math_utf8_bytes)
    old_math["docs"] = int(packed_math_docs)
    tr["sha256"] = file_sha256(train_out)
    new_man["splits"]["test"]["sha256"] = file_sha256(out_dir / "test.bin")

    (out_dir / "manifest.json").write_text(json.dumps(new_man, indent=2), encoding="utf-8")

    # Build clean version-specific quality_report.json (no stale R2/R3 math stats!)
    base_qr = json.loads((BASE_V4_DIR / "quality_report.json").read_text(encoding="utf-8"))
    math_audit_payload = {
        "build_version_tag": version_tag,
        "math_tokens": math_tokens_target,
        "math_blocks_512": math_blocks,
        "math_docs": packed_math_docs,
        "fresh_math_tokens": packed_fresh_toks,
        "intentional_replay_math_tokens": packed_replay_toks,
        "fresh_math_docs": packed_fresh_docs,
        "intentional_replay_math_docs": packed_replay_docs,
        "actual_replay_share": round(packed_replay_toks / math_tokens_target, 4),
        "packed_unique_docs": audit["unique_docs"],
        "packed_duplicate_docs": audit["duplicate_docs"],
        "packed_duplicate_rate_pct": audit["duplicate_rate_pct"],
        "dup_by_len_bucket": audit["dup_by_len_bucket"],
        "top_repeated_docs": audit["top_repeated_docs"],
        "replay_pool_unique_docs": len(replay_unique_hashes),
        "replay_pool_total_docs": len(replay_items),
        "replay_gen_attempts": attempts,
        "replay_gen_none_count": replay_gen_none,
        "fresh_rejected_counts": dict(fresh_skipped_counts),
        "replay_rejected_counts": dict(replay_skipped_counts),
        "filler_buffer_stats": filler_stats,
        "protected_cuts": audit["protected_cuts"],
        "tuple_hits": audit["tuple_hits"],
        "leaked_literal_families": audit["leaked_literal_families"],
        "leaked_instruction_families": audit["leaked_instruction_families"],
        "leaked_intermediate_families": audit["leaked_intermediate_families"],
        "leaked_arith_v2_or_v4dev_families": leaked_eq,
        "leaked_v3_dev_math_docs": leaked_v3dev,
        "deprecated_eq_question_answer": bad_deprecated,
        "worked_checked": audit["worked_checked"],
        "bare_eq_total": bare_total,
        "bare_eq_correct": bare_ok,
        "bare_eq_by_op": dict(pp_op_bare),
        "bare_addsub_total": pp_addsub_total,
        "bare_addsub_lt100": pp_addsub_lt100,
        "bare_addsub_lt100_share": round(pp_addsub_lt100 / max(pp_addsub_total, 1), 4),
        "bare_addsub_lt100_by_pos": audit["bare_addsub_lt100_by_pos"],
        "bare_addsub_ge100_by_pos": audit["bare_addsub_ge100_by_pos"],
        "bare_addsub_carry_borrow_share": audit["bare_addsub_carry_borrow_share"],
        "unknown_template_count": audit["unknown_template_count"],
        "unknown_template_share_pct": audit["unknown_template_share_pct"],
        "template_counts": audit["template_counts"],
        "error_counts": audit["error_counts"],
        "passed": audit["passed"],
        "replay_gen_op_counts": dict(replay_op_counts),
        "replay_gen_fmt_counts": dict(replay_fmt_counts),
        "replay_gen_addsub_cb_share": round(bare_addsub_cb / max(bare_addsub_total, 1), 4),
        "build_seconds": round(time.perf_counter() - t0, 2),
    }
    if version_tag == "r3":
        new_qr = {
            **base_qr,
            "dataset_version": portable_relpath(out_dir),
            "rebuilt_from": portable_relpath(BASE_V4_DIR),
            "non_math_tail_byte_identical": True,
            "r3_math_audit": math_audit_payload,
        }
    else:
        inherited_non_math = {k: v for k, v in base_qr.get("sources", {}).items() if k != "math_logic"}
        new_qr = {
            "version": portable_relpath(out_dir),
            "dataset_version": portable_relpath(out_dir),
            "build_version_tag": version_tag,
            "parent": base_qr.get("parent"),
            "total_predicted_targets": base_qr.get("total_predicted_targets"),
            "total_stored_tokens": base_qr.get("total_stored_tokens"),
            "cumulative_exposure_after_1pass": base_qr.get("cumulative_exposure_after_1pass"),
            "train_bin_mb": round(train_out.stat().st_size / (1024 * 1024), 2),
            "shortfall_blocks_redistributed_to_fineweb": base_qr.get("shortfall_blocks_redistributed_to_fineweb"),
            "non_math_tail_provenance": {
                "reused_from": portable_relpath(BASE_V4_DIR),
                "tail_start_token": math_tokens_target,
                "tail_byte_offset": tail_offset_bytes,
                "tail_sha256": non_math_tail_sha256,
                "non_math_tail_byte_identical": True,
                "note": "Inherited non-math prose sources (grounded_qa..fineweb-edu) copied byte-for-byte for clean ablation vs EXP-025.",
            },
            "inherited_non_math_sources": inherited_non_math,
            "packing_policy": {
                "packer": "_pack_exact_blocks (historical R3 avail_asc order preserved + stale min_ln & exact tail DFS fix)",
                "bug_fixed": "Recomputes min_ln inside `while rem > 0`, guards single-doc exhaustion in _pick_tail_single, and falls back to memoized exact DFS (`_exact_tail_fill`) when rem<=48 and 1/2-sum miss (e.g., remaining pool {7,8,9} at block 57,116/57,693).",
                "why_not_maxmin": "Abundance-based maxmin was benchmarked on the full 57,693-block R4 pool and collapsed bare add/sub <100 from ~60% to 15.94% (replay_tok=55.39%, dup=46.03%), because fresh cache is dominated by len 8-9 >=100.",
                "known_bias_note": "Historical avail_asc biases bare add/sub <100 (len 6-7) into block tails (end<=48); fixed 60k short filler buffers distort small scaled runs (93.37%-94.71% <100 at 1,024 blocks) but stay bounded at full 57,693-block scale.",
                "filler_buffer_stats": filler_stats,
            },
            f"{version_tag}_math_audit": math_audit_payload,
        }
    (out_dir / "quality_report.json").write_text(json.dumps(new_qr, indent=2), encoding="utf-8")

    print(
        f"\nDONE [{version_tag}] in {time.perf_counter() - t0:.1f}s -> {out_dir}\n"
        f"  train.bin sha256 : {tr['sha256']}\n"
        f"  tail sha256      : {non_math_tail_sha256}\n"
        f"  math_logic       : {math_tokens_target:,} toks ({packed_math_docs:,} docs, {audit['unique_docs']:,} unique, dup={audit['duplicate_rate_pct']:.2f}%) | "
        f"fresh={packed_fresh_toks:,} | replay={packed_replay_toks:,} ({packed_replay_toks/math_tokens_target:.1%})\n"
        f"  bare eqs checked : {bare_ok:,}/{bare_total:,} OK | by_op={dict(pp_op_bare)}\n"
        f"  add/sub <100     : {pp_addsub_lt100:,}/{pp_addsub_total:,} ({pp_addsub_lt100/max(pp_addsub_total,1):.1%})\n"
        f"  leaks/cuts/unk   : lit={audit['leaked_literal_families']} instr={audit['leaked_instruction_families']} inter={audit['leaked_intermediate_families']} | v3_dev={leaked_v3dev} | unk={audit['unknown_template_count']} | cuts={audit['protected_cuts']} | tuple={audit['tuple_hits']}"
    )
    return new_qr


def build_mini_validation_dataset(out_dir: Path, n_blocks: int = 32, seed: int = 20261229) -> dict:
    """Build a separate miniature replay-math dataset and validate every generated document.

    Does NOT touch any existing data/ directory, frozen eval, or checkpoint.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, _ = verify_tokenizer_file(TOKENIZER_PATH, expected_sha256=TOKENIZER_SHA256)
    specials = get_special_token_ids(tok)
    eos_id = specials["<|eos|>"]
    _, reserved_v2 = load_reserved_arith_families(ARITH_EVAL_V2_PATH)
    reserved_v4 = _load_v4_dev_fams()
    blocked_fams = reserved_v2 | reserved_v4
    v3dev_hashes = _load_v3dev_math_hashes(tok, eos_id)

    rng = random.Random(seed)
    target_toks = n_blocks * BLOCK_SIZE
    ops = ("add", "sub", "mul", "div")
    items: list[tuple[list[int], int, int]] = []
    op_counts = Counter()
    fmt_counts = Counter()
    tok_sum = 0
    idx = 0
    while tok_sum < int(target_toks * 1.6):
        op = ops[idx % 4]
        idx += 1
        res = _gen_replay_doc(rng, blocked_fams, op)
        if res is None:
            continue
        txt, info = res
        if "= ? Answer:" in txt or has_python_tuple_repr(txt):
            continue
        if blocked_fams.intersection(extract_equations_from_text(txt)):
            continue
        if blocked_fams.intersection(extract_worked_intermediate_families(txt)):
            continue
        if info.get("used") and blocked_fams.intersection(info["used"]):
            continue
        if doc_hash(txt) in v3dev_hashes:
            continue
        ids = tok.encode(txt).ids
        ln = len(ids) + 1
        if ln > BLOCK_SIZE:
            continue
        items.append((ids, len(txt.encode("utf-8")), 1))
        op_counts[info["op"]] += 1
        fmt_counts[info["fmt"]] += 1
        tok_sum += ln

    math_arr, utf8_bytes, pack_stats = _pack_exact_blocks(items, n_blocks, eos_id)
    audit = validate_packed_math_slice(math_arr, tok, eos_id, blocked_fams, v3dev_hashes, block_size=BLOCK_SIZE)
    if not audit["passed"]:
        raise RuntimeError(f"MINI VALIDATION FAILED: {audit['error_counts']} | {audit['error_samples'][:3]}")
    bin_path = out_dir / "mini_math.bin"
    math_arr.tofile(bin_path)
    report = {
        "n_blocks": n_blocks,
        "tokens": int(len(math_arr)),
        "utf8_bytes": int(utf8_bytes),
        "pack_stats": {"fresh_toks": pack_stats[0], "replay_toks": pack_stats[1], "fresh_docs": pack_stats[2], "replay_docs": pack_stats[3]},
        "gen_op_counts": dict(op_counts),
        "gen_fmt_counts": dict(fmt_counts),
        "sha256": file_sha256(bin_path),
        "audit": audit,
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def build_mini_mixed_validation_dataset(
    out_dir: Path,
    n_blocks: int = 64,
    replay_share: float = 0.58,
    seed: int = 20261229,
) -> dict:
    """Build a miniature mixed fresh + replay dataset using the ACTUAL production filter & packer.

    Reads data/english_v4_676m/cache/math_logic.bin read-only; writes ONLY under `out_dir`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    tok, _ = verify_tokenizer_file(TOKENIZER_PATH, expected_sha256=TOKENIZER_SHA256)
    eos_id = get_special_token_ids(tok)["<|eos|>"]
    _, reserved_v2 = load_reserved_arith_families(ARITH_EVAL_V2_PATH)
    reserved_v4 = _load_v4_dev_fams()
    blocked_fams = reserved_v2 | reserved_v4
    v3dev_hashes = _load_v3dev_math_hashes(tok, eos_id)

    rng = random.Random(seed)
    target_toks = n_blocks * BLOCK_SIZE
    replay_target = int(round(target_toks * replay_share))
    fresh_target = target_toks - replay_target

    # Replay pool via identical gate
    ops = ("add", "sub", "mul", "div")
    replay_items: list[tuple[list[int], int, int]] = []
    replay_skipped = Counter()
    r_toks = 0
    idx = 0
    while r_toks < int(replay_target * 2.0):
        op = ops[idx % 4]
        idx += 1
        res = _gen_replay_doc(rng, blocked_fams, op)
        if res is None:
            continue
        txt, info = res
        ok_doc, reason = is_allowed_math_doc(txt, blocked_fams, v3dev_hashes, extra_used=info.get("used", ()))
        if not ok_doc:
            replay_skipped[reason or "rejected"] += 1
            continue
        ids = tok.encode(txt).ids
        ln = len(ids) + 1
        if ln > BLOCK_SIZE:
            continue
        replay_items.append((ids, len(txt.encode("utf-8")), 1))
        r_toks += ln

    # Fresh pool from REAL BASE_MATH_CACHE via identical gate
    arr = np.fromfile(BASE_MATH_CACHE, dtype=np.uint16)
    ends = np.flatnonzero(arr == eos_id)
    starts = np.empty_like(ends)
    starts[0] = 0
    starts[1:] = ends[:-1] + 1
    order = list(range(len(ends)))
    rng.shuffle(order)

    fresh_items: list[tuple[list[int], int, int]] = []
    fresh_skipped = Counter()
    f_toks = 0
    for c_idx in order:
        if f_toks >= int(fresh_target * 2.0):
            break
        ids = arr[starts[c_idx] : ends[c_idx]].tolist()
        ln = len(ids) + 1
        if ln <= 1 or ln > BLOCK_SIZE:
            continue
        txt = tok.decode(ids, skip_special_tokens=False)
        ok_doc, reason = is_allowed_math_doc(txt, blocked_fams, v3dev_hashes)
        if not ok_doc:
            fresh_skipped[reason or "rejected"] += 1
            continue
        fresh_items.append((ids, len(txt.encode("utf-8")), 0))
        f_toks += ln

    # Combine & run ACTUAL production _pack_exact_blocks + validate_packed_math_slice
    all_items = fresh_items + replay_items
    rng.shuffle(all_items)
    math_arr, utf8_bytes, pack_stats = _pack_exact_blocks(all_items, n_blocks, eos_id)
    blk_perm = np.random.default_rng(seed).permutation(n_blocks)
    math_arr = math_arr.reshape(n_blocks, BLOCK_SIZE)[blk_perm].reshape(-1)
    audit = validate_packed_math_slice(math_arr, tok, eos_id, blocked_fams, v3dev_hashes, block_size=BLOCK_SIZE)
    if not audit["passed"] or audit["unknown_template_count"] != 0:
        raise RuntimeError(
            f"MINI MIXED VALIDATION FAILED: unknown={audit['unknown_template_count']} | "
            f"errors={audit['error_counts']} | samples={audit['error_samples'][:3]} | unknown_samples={audit['unknown_samples'][:3]}"
        )
    bin_path = out_dir / "mini_mixed_math.bin"
    math_arr.tofile(bin_path)
    report = {
        "n_blocks": n_blocks,
        "tokens": int(len(math_arr)),
        "utf8_bytes": int(utf8_bytes),
        "pack_stats": {
            "fresh_toks": pack_stats[0],
            "replay_toks": pack_stats[1],
            "fresh_docs": pack_stats[2],
            "replay_docs": pack_stats[3],
        },
        "replay_skipped": dict(replay_skipped),
        "fresh_skipped": dict(fresh_skipped),
        "sha256": file_sha256(bin_path),
        "audit": audit,
    }
    (out_dir / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default=str(OUT_V4_R3_DIR))
    ap.add_argument("--replay-share", type=float, default=0.58)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--mini-blocks", type=int, default=0, help="If >0, build a standalone miniature validation math slice only.")
    ap.add_argument("--mini-mixed-blocks", type=int, default=0, help="If >0, build a miniature mixed fresh+replay dataset via production path.")
    args = ap.parse_args()
    if args.mini_mixed_blocks > 0:
        rep = build_mini_mixed_validation_dataset(Path(args.out_dir), n_blocks=args.mini_mixed_blocks, replay_share=args.replay_share, seed=args.seed)
        print(
            f"MINI MIXED PASS: {rep['audit']['total_docs']} docs (fresh={rep['pack_stats']['fresh_docs']}, replay={rep['pack_stats']['replay_docs']}) "
            f"| worked={rep['audit']['worked_checked']} | bare={rep['audit']['bare_eq_correct']}/{rep['audit']['bare_eq_total']} "
            f"| unknown={rep['audit']['unknown_template_count']} ({rep['audit']['unknown_template_share_pct']}%) | errors={rep['audit']['error_counts']}"
        )
        return
    if args.mini_blocks > 0:
        rep = build_mini_validation_dataset(Path(args.out_dir), n_blocks=args.mini_blocks, seed=args.seed)
        print(f"MINI PASS: {rep['audit']['total_docs']} docs | worked={rep['audit']['worked_checked']} | bare={rep['audit']['bare_eq_correct']}/{rep['audit']['bare_eq_total']} | errors={rep['audit']['error_counts']}")
        return
    build_v4_r3(Path(args.out_dir), replay_share=args.replay_share, seed=args.seed)


if __name__ == "__main__":
    main()
