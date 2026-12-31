"""Diversified math generator & R4-vs-R5 comparison candidate for Grison R5 (Phase 4).

Goals (preserving EVERY R4 correctness, tuple-free, and canonical exclusion gate):
- Cuts R4's 42.93% duplicated math tokens & 137x single-doc spikes drastically while
  preserving beneficial controlled replay & balanced small-number coverage (<100 / >=100).
- Adopts Mantis-50M's clean train/held-out lexicon split: names, items, gain/loss verbs,
  and lead phrases used in R5 training are strictly disjoint from `HELDOUT_LEXICON` used
  by `evals/grison_r5_frozen_dev.json` (measures genuine transfer, not template recall!).
- Enforces configurable `max_per_doc` and `max_per_family` caps so no single fact like
  `90 / 10 = 9` repeats 137x.
- Preserves existing production format (no unverified reversed-digit scratchpad inside R5).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter

from prepare_v4_676m_r3 import (
    _has_add_carry,
    _has_sub_borrow,
    extract_all_math_families,
    extract_worked_intermediate_families,
    has_python_tuple_repr,
)
from synth_v3 import (
    EVAL_NAMES,
    FactKey,
    add_family_key,
    div_family_key,
    mul_family_key,
    sub_family_key,
)
from synth_v4 import _worked_add_carry, _worked_sub_borrow

# Disjoint train vs held-out lexicons (Mantis-inspired transfer hygiene)
R5_TRAIN_NAMES = [
    "Aarav", "Aditi", "Ajay", "Akash", "Amira", "Ananya", "Anil", "Arun", "Asha", "Bella",
    "Ben", "Bhavin", "Bina", "Bodhi", "Caleb", "Chaya", "Chitra", "Colin", "Cyril", "Darsh",
    "Daryl", "Deepa", "Dev", "Devika", "Dinesh", "Disha", "Diya", "Eliza", "Emil", "Eren",
    "Esha", "Eshan", "Eva", "Farhan", "Farida", "Felix", "Fiona", "Firoz", "Gauri", "Gavin",
    "Geeta", "Giri", "Gopal", "Grace", "Hana", "Hazel", "Hema", "Hemant", "Henry", "Hugo",
    "Idris", "Imran", "Ira", "Irfan", "Isha", "Ishaan", "Ivan", "Janvi", "Jatin", "Jaya",
    "Jiya", "Joy", "Juno", "Kabir", "Kala", "Kamal", "Karthik", "Kaveri", "Keshav", "Kiran",
    "Krish", "Kunal", "Lakshmi", "Lalit", "Lata", "Leela", "Leo", "Liam", "Lina", "Lucy",
    "Manav", "Marco", "Mateo", "Maya", "Meena", "Meera", "Mia", "Milo", "Mohan", "Mona",
    "Nandini", "Naveen", "Neha", "Nila", "Nina", "Nisha", "Noah", "Olive", "Omar", "Orion",
    "Oscar", "Owen", "Pallavi", "Pankaj", "Pari", "Paul", "Peter", "Pooja", "Priya", "Qasim",
    "Quinn", "Raghav", "Raj", "Ravi", "Reema", "Rekha", "Rina", "Ritu", "Rohan", "Sagar",
    "Salim", "Sam", "Sara", "Sita", "Sneha", "Sohan", "Sonia", "Tanu", "Tanvi", "Tara",
    "Tariq", "Theo", "Tina", "Uday", "Uma", "Usha", "Vani", "Varun", "Veda", "Vikash",
    "Vikram", "Vimal", "Wendy", "Will", "Wren", "Xavier", "Yash", "Yasmin", "Yusuf", "Zainab",
    "Zane", "Zara", "Zoya",
]
R5_HELDOUT_NAMES = [
    "Surya", "Clara", "Rafi", "Elena", "Pranav", "Tessa", "Harish", "Nadia",
    "Sonia2", "Arthur", "Beatrice", "Cedric", "Daphne", "Edmund", "Freya", "Gideon",
    "Harriet", "Isaac", "Jocelyn", "Kenneth", "Lydia", "Malcolm", "Naomi", "Oliver",
    "Penelope", "Quentin", "Rosalie", "Sebastian", "Tabitha", "Ulysses", "Valerie", "Walter",
]
R5_HELDOUT_NAMES = [n for n in R5_HELDOUT_NAMES if n.isalpha()]

R5_TRAIN_ITEMS = [
    "apples", "pears", "plums", "oranges", "mangoes", "lemons", "peaches", "berries", "grapes", "dates",
    "pencils", "erasers", "markers", "crayons", "notebooks", "folders", "rulers", "brushes", "stamps", "cards",
    "marbles", "beads", "shells", "pebbles", "buttons", "coins", "tickets", "ribbons", "tiles", "blocks",
    "seeds", "acorns", "almonds", "cashews", "walnuts", "biscuits", "cups", "plates", "spoons", "forks",
    "napkins", "bottles", "spools", "screws", "bolts", "washers", "clips", "pins", "envelopes", "candles",
    "chalks", "sponges", "towels", "magnets", "stickers", "books", "beans", "cherries", "keys", "matches",
]
R5_HELDOUT_ITEMS = [
    "lanterns", "scrolls", "compasses", "tokens", "postcards", "teacups", "muffins", "chestnuts",
    "figurines", "bracelets", "sandwiches", "puzzles", "notebooks_h", "lantern_pins",
    "bookmarks", "paintbrushes", "dominoes", "pinecones", "cassettes", "baskets", "scarves", "umbrellas",
]
R5_HELDOUT_ITEMS = [w for w in R5_HELDOUT_ITEMS if w.isalpha()]

R5_TRAIN_PLACES = ["tray", "box", "shelf", "crate", "bin", "basket", "drawer", "jar", "bag", "bowl"]
R5_HELDOUT_PLACES = ["satchel", "cupboard", "hamper", "locker", "pantry", "vault"]

assert set(R5_TRAIN_NAMES).isdisjoint(R5_HELDOUT_NAMES)
assert set(R5_TRAIN_NAMES).isdisjoint(EVAL_NAMES)
assert set(R5_TRAIN_ITEMS).isdisjoint(R5_HELDOUT_ITEMS)
assert set(R5_TRAIN_PLACES).isdisjoint(R5_HELDOUT_PLACES)

_ADD_PHRASINGS = (
    lambda a, b, ans: (f"{a} + {b} = {ans}", "bare"),
    lambda a, b, ans: (f"What is {a} + {b}? Answer with a single number: {ans}", "single"),
    lambda a, b, ans: (f"What is {a} + {b}? Answer: {ans}", "what"),
    lambda a, b, ans: (f"What is {a} plus {b}? Answer: {ans}", "word"),
    lambda a, b, ans: (f"Calculate {a} + {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Compute {a} + {b}: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Find the value of {a} + {b}: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Evaluate {a} + {b}. Result: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Question: What is the sum of {a} and {b}? Answer: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Sum of {a} and {b} = {ans}", "direct_nl"),
    lambda a, b, ans: (f"Add {a} and {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans: (f"{a} plus {b} equals {ans}", "word"),
    lambda a, b, ans: (f"Solve: {a} + {b} -> {ans}", "direct_nl"),
    lambda a, b, ans: (f"Result of {a} + {b} is {ans}", "direct_nl"),
    lambda a, b, ans: (f"Give the exact sum: {a} + {b} -> {ans}", "direct_nl"),
)
_SUB_PHRASINGS = (
    lambda a, b, ans: (f"{a} - {b} = {ans}", "bare"),
    lambda a, b, ans: (f"What is {a} - {b}? Answer with a single number: {ans}", "single"),
    lambda a, b, ans: (f"What is {a} - {b}? Answer: {ans}", "what"),
    lambda a, b, ans: (f"What is {a} minus {b}? Answer: {ans}", "word"),
    lambda a, b, ans: (f"Calculate {a} - {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Compute {a} - {b}: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Find the value of {a} - {b}: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Evaluate {a} - {b}. Result: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Question: Subtract {b} from {a}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Take {b} away from {a}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans: (f"Difference between {a} and {b} = {ans}", "direct_nl"),
    lambda a, b, ans: (f"{a} minus {b} equals {ans}", "word"),
    lambda a, b, ans: (f"Solve: {a} - {b} -> {ans}", "direct_nl"),
    lambda a, b, ans: (f"Result of {a} - {b} is {ans}", "direct_nl"),
    lambda a, b, ans: (f"Give the exact difference: {a} - {b} -> {ans}", "direct_nl"),
)
_MUL_PHRASINGS = (
    lambda a, b, ans, sym: (f"{a} {sym} {b} = {ans}", "bare"),
    lambda a, b, ans, sym: (f"What is {a} {sym} {b}? Answer with a single number: {ans}", "single"),
    lambda a, b, ans, sym: (f"What is {a} {sym} {b}? Answer: {ans}", "what"),
    lambda a, b, ans, sym: (f"What is {a} times {b}? Answer: {ans}", "word"),
    lambda a, b, ans, sym: (f"Calculate {a} {sym} {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Compute {a} {sym} {b}: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Find the value of {a} {sym} {b}: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Evaluate {a} {sym} {b}. Result: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Question: What is the product of {a} and {b}? Answer: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Product of {a} and {b} = {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Multiply {a} by {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"{a} times {b} equals {ans}", "word"),
    lambda a, b, ans, sym: (f"Solve: {a} {sym} {b} -> {ans}", "direct_nl"),
)
_DIV_PHRASINGS = (
    lambda a, b, ans, sym: (f"{a} {sym} {b} = {ans}", "bare"),
    lambda a, b, ans, sym: (f"What is {a} {sym} {b}? Answer with a single number: {ans}", "single"),
    lambda a, b, ans, sym: (f"What is {a} {sym} {b}? Answer: {ans}", "what"),
    lambda a, b, ans, sym: (f"What is {a} divided by {b}? Answer: {ans}", "word"),
    lambda a, b, ans, sym: (f"Calculate {a} {sym} {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Compute {a} {sym} {b}: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Find the value of {a} {sym} {b}: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Evaluate {a} {sym} {b}. Result: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Question: Divide {a} evenly by {b}. Answer: {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Quotient of {a} divided by {b} = {ans}", "direct_nl"),
    lambda a, b, ans, sym: (f"Solve: {a} {sym} {b} -> {ans}", "direct_nl"),
)


def _gen_r5_story(rng: random.Random, op: str, blocked_fams: set) -> tuple[str, dict] | None:
    """Natural-language word problem using ONLY R5_TRAIN_* lexicon (compatible with R4 validator!)."""
    p1, p2 = rng.sample(R5_TRAIN_NAMES, 2)
    it = rng.choice(R5_TRAIN_ITEMS)
    if op == "add":
        a = rng.randint(3, 149)
        b = rng.randint(2, 149)
        fk = add_family_key(a, b)
        if fk in blocked_fams:
            return None
        ans = a + b
        txt = f"Question: {p1} has {a} {it}. {p2} gives {p1} {b} more. How many {it} in total? Answer: {ans}"
        return txt, {"op": "add", "fmt": "story_nl", "lt100": ans < 100, "cb": _has_add_carry(a, b), "fk": fk, "used": (fk,)}
    if op == "sub":
        hi = rng.randint(10, 299)
        lo = rng.randint(2, min(hi - 1, 149))
        fk = sub_family_key(hi, lo)
        if fk in blocked_fams:
            return None
        ans = hi - lo
        txt = f"Question: {p1} had {hi} {it} and gave {lo} to {p2}. How many {it} remain? Answer: {ans}"
        return txt, {"op": "sub", "fmt": "story_nl", "lt100": ans < 100, "cb": _has_sub_borrow(hi, lo), "fk": fk, "used": (fk,)}
    if op == "mul":
        a = rng.randint(2, 35)
        b = rng.randint(2, 24)
        if rng.random() < 0.5:
            a, b = b, a
        fk = mul_family_key(a, b)
        if fk in blocked_fams:
            return None
        ans = a * b
        txt = f"Question: {p1} packed {a} boxes with {b} {it} each. How many {it} altogether? Answer: {ans}"
        return txt, {"op": "mul", "fmt": "story_nl", "lt100": ans < 100, "cb": False, "fk": fk, "used": (fk,)}
    b = rng.randint(2, 28)
    q = rng.randint(2, 60)
    a = b * q
    fk = div_family_key(a, b)
    if fk in blocked_fams:
        return None
    txt = f"Question: {p1} divides {a} {it} equally among {b} friends. How many {it} each? Answer: {q}"
    return txt, {"op": "div", "fmt": "story_nl", "lt100": q < 100, "cb": False, "fk": fk, "used": (fk,)}


def generate_r5_replay_doc(rng: random.Random, blocked_fams: set, op: str) -> tuple[str, dict] | None:
    """Generate one diversified R5 math document compatible with EVERY R4 strict validation rule."""
    # 18% natural-language word problems (uses strictly disjoint train lexicon)
    r_kind = rng.random()
    if r_kind < 0.18:
        return _gen_r5_story(rng, op, blocked_fams)

    if op == "add":
        want_lt100 = rng.random() < 0.50
        want_cb = rng.random() < 0.50
        a = b = -1
        for _ in range(80):
            if want_lt100:
                a = rng.randint(1, 95)
                b = rng.randint(1, 99 - a)
            else:
                # Wider range up to 249+249 (still disjoint from arith_v2 add_extrap 150..599x150..599)
                if rng.random() < 0.35:
                    a = rng.randint(1, 149)
                    b = rng.randint(max(1, 100 - a), 299)
                    if rng.random() < 0.5:
                        a, b = b, a
                else:
                    a = rng.randint(10, 149)
                    b = rng.randint(max(1, 100 - a), 149)
            if _has_add_carry(a, b) == want_cb:
                break
        if a <= 0 or b <= 0 or _has_add_carry(a, b) != want_cb:
            return None
        ans = a + b
        fk = add_family_key(a, b)
        if fk in blocked_fams:
            return None
        if r_kind < 0.36:
            worked_txt, used = _worked_add_carry(a, b)
            txt = f"Add {a} and {b}.\n{worked_txt}"
            if blocked_fams.intersection(used) or blocked_fams.intersection(extract_worked_intermediate_families(txt)):
                return None
            return txt, {"op": "add", "fmt": "worked", "lt100": ans < 100, "cb": want_cb, "fk": fk, "used": used}
        if r_kind < 0.52:
            txt, fmt = _ADD_PHRASINGS[0](a, b, ans)
        elif r_kind < 0.66:
            txt, fmt = _ADD_PHRASINGS[1](a, b, ans)
        else:
            fn = rng.choice(_ADD_PHRASINGS[2:])
            txt, fmt = fn(a, b, ans)
        return txt, {"op": "add", "fmt": fmt, "lt100": ans < 100, "cb": want_cb, "fk": fk, "used": (fk,)}

    if op == "sub":
        want_lt100 = rng.random() < 0.50
        want_cb = rng.random() < 0.50
        hi = lo = -1
        for _ in range(80):
            if want_lt100:
                ans_t = rng.randint(2, 99)
                lo = rng.randint(1, 149)
                hi = ans_t + lo
                if hi > 249:
                    continue
            else:
                ans_t = rng.randint(100, 399)
                lo = rng.randint(10, 149)
                hi = ans_t + lo
            if _has_sub_borrow(hi, lo) == want_cb:
                break
        if hi <= lo or _has_sub_borrow(hi, lo) != want_cb:
            return None
        ans = hi - lo
        fk = sub_family_key(hi, lo)
        if fk in blocked_fams:
            return None
        if r_kind < 0.36:
            worked_txt, used = _worked_sub_borrow(hi, lo)
            txt = f"Subtract {lo} from {hi}.\n{worked_txt}"
            if blocked_fams.intersection(used) or blocked_fams.intersection(extract_worked_intermediate_families(txt)):
                return None
            return txt, {"op": "sub", "fmt": "worked", "lt100": ans < 100, "cb": want_cb, "fk": fk, "used": used}
        if r_kind < 0.52:
            txt, fmt = _SUB_PHRASINGS[0](hi, lo, ans)
        elif r_kind < 0.66:
            txt, fmt = _SUB_PHRASINGS[1](hi, lo, ans)
        else:
            fn = rng.choice(_SUB_PHRASINGS[2:])
            txt, fmt = fn(hi, lo, ans)
        return txt, {"op": "sub", "fmt": fmt, "lt100": ans < 100, "cb": want_cb, "fk": fk, "used": (fk,)}

    if op == "mul":
        # Wide operand pool to avoid family starvation (eliminates R4's narrow-range spikes)
        r_sz = rng.random()
        if r_sz < 0.25:
            a, b = rng.randint(2, 24), rng.randint(2, 24)
        elif r_sz < 0.60:
            a, b = rng.randint(2, 49), rng.randint(12, 89)
        elif r_sz < 0.85:
            a, b = rng.randint(12, 99), rng.randint(12, 99)
        else:
            a, b = rng.randint(2, 19), rng.randint(100, 299)
        if rng.random() < 0.5:
            a, b = b, a
        ans = a * b
        fk = mul_family_key(a, b)
        if fk in blocked_fams:
            return None
        sym = "×" if rng.random() < 0.5 else "*"
        if r_kind < 0.36:
            tens, ones = (b // 10) * 10, b % 10
            if b < 100 and tens > 0 and ones > 0:
                txt = (
                    f"Multiply {a} × {b}.\n"
                    f"Split {b} = {tens} + {ones}: {a} × {tens} = {a * tens}, {a} × {ones} = {a * ones}. "
                    f"Sum = {a * tens} + {a * ones} = {ans}.\nFinal answer: {ans}"
                )
            else:
                txt = f"Multiply {a} × {b}.\n{a} groups of {b} make {ans}.\nFinal answer: {ans}"
            return txt, {"op": "mul", "fmt": "worked", "lt100": ans < 100, "cb": False, "fk": fk, "used": (fk,)}
        if r_kind < 0.52:
            txt, fmt = _MUL_PHRASINGS[0](a, b, ans, sym)
        elif r_kind < 0.66:
            txt, fmt = _MUL_PHRASINGS[1](a, b, ans, sym)
        else:
            fn = rng.choice(_MUL_PHRASINGS[2:])
            txt, fmt = fn(a, b, ans, sym)
        return txt, {"op": "mul", "fmt": fmt, "lt100": ans < 100, "cb": False, "fk": fk, "used": (fk,)}

    # div: wider operand diversity to crush R4's 137x cap on tiny facts like 90 / 10 = 9!
    r_sz = rng.random()
    if r_sz < 0.25:
        b, q = rng.randint(2, 12), rng.randint(2, 20)
    elif r_sz < 0.70:
        b, q = rng.randint(2, 35), rng.randint(2, 160)
    else:
        b, q = rng.randint(2, 60), rng.randint(2, 240)
    a = b * q
    fk = div_family_key(a, b)
    if fk in blocked_fams:
        return None
    sym = "÷" if rng.random() < 0.5 else "/"
    if r_kind < 0.36:
        txt = f"Divide {a} by {b}.\nCheck: {b} × {q} = {a}, so {a} {sym} {b} = {q}.\nFinal answer: {q}"
        return txt, {"op": "div", "fmt": "worked", "lt100": q < 100, "cb": False, "fk": fk, "used": (fk,)}
    if r_kind < 0.52:
        txt, fmt = _DIV_PHRASINGS[0](a, b, q, sym)
    elif r_kind < 0.66:
        txt, fmt = _DIV_PHRASINGS[1](a, b, q, sym)
    else:
        fn = rng.choice(_DIV_PHRASINGS[2:])
        txt, fmt = fn(a, b, q, sym)
    return txt, {"op": "div", "fmt": fmt, "lt100": q < 100, "cb": False, "fk": fk, "used": (fk,)}


def build_diversified_r5_math_pool(
    tok,
    eos_id: int,
    target_tokens: int,
    blocked_fams: set,
    v3dev_hashes: set[str],
    *,
    seed: int = 20261230,
    max_per_doc: int = 2,
    max_per_family: int = 8,
    max_per_family_by_op: dict[str, int] | None = None,
    max_per_doc_bare_addsub_lt100: int | None = None,
    max_per_family_bare_addsub_lt100: int | None = None,
    bare_addsub_lt100_target: float = 0.55,
    decontam=None,
) -> tuple[list[tuple[list[int], int, int]], dict]:
    """Generate a capped, diversified R5 replay pool with strict R4 validation & decontam.

    Supports adaptive per-operation family caps (`max_per_family_by_op`) and explicit
    bare add/sub `<100` caps so `<100` hits 45-55% POST-PACK without starving `mul` or
    exceeding mathematical pigeonhole bounds (2,450 unordered canonical `add < 100` families).
    """
    from prepare_v4_676m_r3 import is_allowed_math_doc

    rng = random.Random(seed)
    ops = ("add", "sub", "mul", "div")
    items: list[tuple[list[int], int, int]] = []
    doc_counts = Counter()
    fam_counts = Counter()
    fmt_counts = Counter()
    op_counts = Counter()
    op_fmt_counts = Counter()
    rejected = Counter()
    cb_tot = cb_yes = 0
    lt100_tot = lt100_yes = 0
    bare_lt100_tot = bare_lt100_yes = 0
    tok_sum = 0
    attempts = 0
    op_idx = 0
    op_tok_sum = Counter()
    max_attempts = max(25000, target_tokens * 3)

    # Respect caller's explicit `max_per_family` unless `max_per_family_by_op` is supplied!
    if max_per_family_by_op is None:
        eff_fam_cap = {op: int(max_per_family) for op in ops}
    else:
        eff_fam_cap = {op: int(max_per_family_by_op.get(op, max_per_family)) for op in ops}

    # Explicit bare add/sub <100 caps respect the pigeonhole bound (2,450 add<100 families)
    eff_bare_lt100_doc_cap = max_per_doc if max_per_doc_bare_addsub_lt100 is None else int(max_per_doc_bare_addsub_lt100)
    eff_bare_lt100_fam_cap = max_per_family if max_per_family_bare_addsub_lt100 is None else int(max_per_family_bare_addsub_lt100)
    per_op_tok_target = target_tokens / 4.0

    # Track exact bare add/sub <100 balance: if we're falling behind `bare_addsub_lt100_target`,
    # synthesize balanced bare add/sub <100 / >=100 docs directly within caps.
    def _pick_op() -> str:
        nonlocal op_idx
        # Softly prefer the most-underfilled operation so mul/div never starve!
        if op_idx % 8 == 0:
            op_idx += 1
            return min(ops, key=lambda o: op_tok_sum[o])
        op = ops[op_idx % 4]
        op_idx += 1
        return op

    while tok_sum < target_tokens and attempts < max_attempts:
        op = _pick_op()
        attempts += 1
        # When bare add/sub <100 lags target (and op is add/sub), bias generator to bare <100
        force_bare_lt100 = (
            op in ("add", "sub")
            and bare_lt100_tot >= 20
            and (bare_lt100_yes / bare_lt100_tot) < bare_addsub_lt100_target
        )
        if force_bare_lt100:
            # Generate bare add/sub <100 directly (50% carry/borrow)
            want_cb = rng.random() < 0.50
            txt = ""
            info = None
            for _ in range(40):
                if op == "add":
                    a = rng.randint(1, 95)
                    b = rng.randint(1, 99 - a)
                    if _has_add_carry(a, b) != want_cb:
                        continue
                    fk = add_family_key(a, b)
                    if fk in blocked_fams:
                        continue
                    ans = a + b
                    txt = f"{a} + {b} = {ans}"
                    info = {"op": "add", "fmt": "bare", "lt100": True, "cb": want_cb, "fk": fk, "used": (fk,)}
                    break
                ans_t = rng.randint(2, 99)
                lo = rng.randint(1, 149)
                hi = ans_t + lo
                if hi > 249 or _has_sub_borrow(hi, lo) != want_cb:
                    continue
                fk = sub_family_key(hi, lo)
                if fk in blocked_fams:
                    continue
                txt = f"{hi} - {lo} = {ans_t}"
                info = {"op": "sub", "fmt": "bare", "lt100": True, "cb": want_cb, "fk": fk, "used": (fk,)}
                break
            res = (txt, info) if info is not None else None
        else:
            res = generate_r5_replay_doc(rng, blocked_fams, op)
        if res is None:
            rejected["gen_none"] += 1
            continue
        txt, info = res
        if has_python_tuple_repr(txt):
            rejected["tuple_repr"] += 1
            continue
        is_bare_lt100 = bool(info["op"] in ("add", "sub") and info["fmt"] == "bare" and info["lt100"])
        d_cap = eff_bare_lt100_doc_cap if is_bare_lt100 else max_per_doc
        f_cap = eff_bare_lt100_fam_cap if is_bare_lt100 else eff_fam_cap[info["op"]]
        if doc_counts[txt] >= d_cap:
            rejected["cap_max_per_doc"] += 1
            continue
        fk = info["fk"]
        if fam_counts[fk] >= f_cap:
            rejected["cap_max_per_family"] += 1
            continue
        # Soft per-op overshoot guard so one op doesn't consume the entire budget when another is capped
        if op_tok_sum[info["op"]] > per_op_tok_target * 1.35 and any(op_tok_sum[o] < per_op_tok_target * 0.90 for o in ops):
            rejected["op_rebalance_skip"] += 1
            continue
        ok_doc, rej = is_allowed_math_doc(txt, blocked_fams, v3dev_hashes, extra_used=info.get("used", ()))
        if not ok_doc:
            rejected[rej or "gate_rejected"] += 1
            continue
        if decontam is not None and not decontam.keep(txt):
            rejected["decontam"] += 1
            continue
        ids = tok.encode(txt).ids
        ln = len(ids) + 1
        if ln > 512:
            rejected["too_long"] += 1
            continue
        doc_counts[txt] += 1
        fam_counts[fk] += 1
        fmt_counts[info["fmt"]] += 1
        op_counts[info["op"]] += 1
        op_fmt_counts[f"{info['op']}:{info['fmt']}"] += 1
        op_tok_sum[info["op"]] += ln
        if info["op"] in ("add", "sub"):
            lt100_tot += 1
            if info["lt100"]:
                lt100_yes += 1
            cb_tot += 1
            if info["cb"]:
                cb_yes += 1
            if info["fmt"] == "bare":
                bare_lt100_tot += 1
                if info["lt100"]:
                    bare_lt100_yes += 1
        items.append((ids, len(txt.encode("utf-8")), 1))
        tok_sum += ln

    # Compute exact token-level duplicate share & family concentration
    seen_tok_doc = Counter()
    dup_tokens = 0
    for ids, _, _ in items:
        key = tuple(ids)
        ln = len(ids) + 1
        if seen_tok_doc[key] >= 1:
            dup_tokens += ln
        seen_tok_doc[key] += 1

    total_docs = len(items)
    unique_docs = len(doc_counts)
    fam_vals_desc = sorted(fam_counts.values(), reverse=True)
    top1_pct_k = max(1, len(fam_vals_desc) // 100)
    top10_sum = sum(fam_vals_desc[:10])
    top1_pct_sum = sum(fam_vals_desc[:top1_pct_k])
    stats = {
        "target_tokens": target_tokens,
        "generated_tokens": tok_sum,
        "total_docs": total_docs,
        "unique_docs": unique_docs,
        "duplicate_docs": total_docs - unique_docs,
        "duplicate_doc_rate_pct": round(100.0 * (total_docs - unique_docs) / max(total_docs, 1), 3),
        "duplicate_token_share_pct": round(100.0 * dup_tokens / max(tok_sum, 1), 3),
        "max_rep_per_doc": max(doc_counts.values()) if doc_counts else 0,
        "max_rep_per_family": max(fam_counts.values()) if fam_counts else 0,
        "unique_families": len(fam_counts),
        "family_concentration": {
            "top_1_count": fam_vals_desc[0] if fam_vals_desc else 0,
            "top_10_share_pct": round(100.0 * top10_sum / max(total_docs, 1), 3),
            "top_1pct_share_pct": round(100.0 * top1_pct_sum / max(total_docs, 1), 3),
        },
        "op_counts": dict(op_counts),
        "op_tokens": dict(op_tok_sum),
        "fmt_counts": dict(fmt_counts),
        "op_fmt_counts": dict(op_fmt_counts),
        "addsub_lt100_share": round(lt100_yes / max(lt100_tot, 1), 4),
        "bare_addsub_lt100_share": round(bare_lt100_yes / max(bare_lt100_tot, 1), 4),
        "bare_addsub_lt100_total": bare_lt100_tot,
        "addsub_carry_borrow_share": round(cb_yes / max(cb_tot, 1), 4),
        "attempts": attempts,
        "rejected": dict(rejected),
        "caps": {
            "max_per_doc": max_per_doc,
            "max_per_family_by_op": eff_fam_cap,
            "bare_lt100_max_per_doc": eff_bare_lt100_doc_cap,
            "bare_lt100_max_per_family": eff_bare_lt100_fam_cap,
            "pigeonhole_bound_add_lt100_fams": 2450,
            "pigeonhole_bound_add_lt100_ordered_strings": 4851,
        },
    }
    return items, stats
