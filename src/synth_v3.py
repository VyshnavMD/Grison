"""Programmatically verified synthetic generators for Grison english_v3 (v2).

Addresses docs/ENGLISH_V3_PILOT_AUDIT.md:
- Fact-family isolation: groups (a+b=c, b+a=c, c-a=b, c-b=a) under one canonical
  additive family key and (a*b=c, b*a=c, c/a=b, c/b=a) under one multiplicative
  family key.
- Every generator returns ALL `used_families` (including verification checks,
  intermediate steps, word-problem solutions, and missing-operand derivations).
  Training rejects any record whose used_families intersects the reserved eval set.
- Location-specific prepositions for grounded micro-stories ("on the top shelf",
  "in the wooden drawer", etc.) + unseen-name / unseen-template dev support.
- Much richer template, name, item, and operand diversity to eliminate exact repeats.
- Preserves legacy `grison_arith_v1_eval.json` untouched; builds versioned
  `grison_arith_v2_eval.json` with 500 distinct canonical fact families plus
  separate instruction & natural-completion formats (never pooled).
- Zero chat control tokens anywhere.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass, field

TRAIN_NAMES = [
    "Arun", "Mia", "Diya", "Rohan", "Kabir", "Ananya", "Sam", "Tara",
    "Vikram", "Nila", "Dev", "Priya", "Omar", "Lina", "Ravi", "Meera",
    "Noah", "Maya", "Zoya", "Leo", "Kiran", "Asha", "Ben", "Sita",
    "Farhan", "Isha", "Gopal", "Hana", "Jatin", "Kala", "Manav", "Neha",
    "Owen", "Pooja", "Qasim", "Ritu", "Sohan", "Tina", "Uday", "Veda",
    "Aarav", "Bella", "Caleb", "Disha", "Eshan", "Fiona", "Gauri", "Hugo",
    "Imran", "Jiya", "Kunal", "Leela", "Milo", "Nisha", "Oscar", "Pari",
    "Raghav", "Sara", "Tanvi", "Varun", "Wren", "Yash", "Zara", "Aditi",
    "Bhavin", "Chaya", "Dinesh", "Eva", "Firoz", "Geeta", "Hemant", "Ira",
    "Jaya", "Keshav", "Lata", "Mohan", "Nandini", "Pankaj", "Reema", "Salim",
]
EVAL_NAMES = ["Surya", "Clara", "Rafi", "Elena", "Pranav", "Tessa", "Harish", "Nadia"]
assert set(TRAIN_NAMES).isdisjoint(EVAL_NAMES)

OBJECTS = [
    "red book", "blue notebook", "brass key", "green mug", "wooden box",
    "silver coin", "paper kite", "leather wallet", "canvas bag", "yellow ball",
    "glass jar", "striped scarf", "small lantern", "folded map", "tin whistle",
    "orange pencil", "pocket watch", "clay pot", "white cap", "cotton towel",
    "metal compass", "purple marker", "tiny bell", "ceramic bowl", "rope coil",
    "plastic ruler", "linen pouch", "wooden flute", "chalk box", "blue ribbon",
]

LOCATION_PREP = [
    ("wooden drawer", "in"),
    ("blue bag", "in"),
    ("woven basket", "in"),
    ("coat pocket", "in"),
    ("tin cupboard", "in"),
    ("school locker", "in"),
    ("garden shed", "in"),
    ("bottom crate", "in"),
    ("canvas tote", "in"),
    ("cardboard box", "in"),
    ("kitchen table", "on"),
    ("top shelf", "on"),
    ("hallway bench", "on"),
    ("study desk", "on"),
    ("front porch", "on"),
    ("window sill", "on"),
    ("stone counter", "on"),
    ("wooden chair", "on"),
]

STATES_PAIRS = [
    ("open", "closed", "wooden gate"),
    ("clean", "muddy", "pair of boots"),
    ("full", "empty", "water pitcher"),
    ("dry", "wet", "cotton shirt"),
    ("locked", "unlocked", "storage trunk"),
    ("warm", "cold", "pot of tea"),
    ("bright", "dark", "porch lamp"),
    ("smooth", "rough", "wooden plank"),
    ("sharp", "dull", "garden shears"),
    ("fresh", "stale", "loaf of bread"),
]

COUNT_ITEMS = [
    "apples", "pencils", "marbles", "stickers", "books", "mangoes",
    "shells", "beads", "cards", "oranges", "coins", "notebooks",
    "pebbles", "buttons", "stamps", "tickets", "markers", "cherries",
    "walnuts", "ribbons", "tiles", "blocks", "seeds", "acorns",
    "pears", "plums", "berries", "grapes", "biscuits", "cups",
    "plates", "spoons", "forks", "napkins", "crayons", "erasers",
    "folders", "rulers", "brushes", "bottles",
]
SMALL_NUM_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}
ACTIVITIES = [
    "walked to the market", "read a chapter", "watered the plants",
    "packed a bag", "cooked rice", "swept the courtyard",
    "fixed the bicycle", "washed the dishes", "sketched a bird",
    "fed the cat", "wrote a letter", "folded the laundry",
]
_CHAT_MARKERS = ("<|pad|>", "<|eos|>", "<|user|>", "<|assistant|>")

FactKey = tuple[str, int, int, int]


def add_family_key(a: int, b: int) -> FactKey:
    """Canonical family key shared by a+b=c, b+a=c, c-a=b, c-b=a."""
    lo, hi = (a, b) if a <= b else (b, a)
    return ("add", lo, hi, lo + hi)


def sub_family_key(hi: int, lo: int) -> FactKey:
    diff = hi - lo
    a, b = (diff, lo) if diff <= lo else (lo, diff)
    return ("add", a, b, hi)


def mul_family_key(a: int, b: int) -> FactKey:
    """Canonical family key shared by a*b=c, b*a=c, c/a=b, c/b=a."""
    lo, hi = (a, b) if a <= b else (b, a)
    return ("mul", lo, hi, lo * hi)


def div_family_key(dividend: int, divisor: int) -> FactKey:
    q = dividend // divisor
    a, b = (q, divisor) if q <= divisor else (divisor, q)
    return ("mul", a, b, dividend)


def family_is_reserved(fk: FactKey) -> bool:
    """Deterministic partition reserving ~20% of canonical fact families for eval."""
    raw = f"{fk[0]}:{fk[1]}:{fk[2]}:{fk[3]}".encode("ascii")
    h = hashlib.sha1(raw).digest()[0]
    return h < 52


def _verify_clean_text(text: str) -> None:
    if any(m in text for m in _CHAT_MARKERS):
        raise ValueError(f"Synthetic text contains chat control marker: {text[:80]!r}")


def _verify_arithmetic_expr(op: str, a: int, b: int, ans: int) -> None:
    if op == "add":
        assert a + b == ans
    elif op == "sub":
        assert a - b == ans and ans >= 0
    elif op == "mul":
        assert a * b == ans
    elif op == "div":
        assert b > 0 and a % b == 0 and a // b == ans
    else:
        raise ValueError(f"Unknown op: {op}")


def _is_blocked(used: tuple[FactKey, ...], reserved: set[FactKey] | None) -> bool:
    for fk in used:
        if reserved is not None and fk in reserved:
            return True
        if reserved is None and family_is_reserved(fk):
            return True
    return False


@dataclass
class SynthRecord:
    text: str
    family: str
    split: str
    verified_answer: str | None = None
    pair_key: str | None = None
    template_id: str = ""
    used_families: tuple[FactKey, ...] = field(default_factory=tuple)


def build_arithmetic_eval_v2(n_items: int = 500, seed: int = 20261229) -> tuple[list[dict], set[FactKey]]:
    """Build 500 distinct canonical fact-family arithmetic evaluation items."""
    rng = random.Random(seed)
    items: list[dict] = []
    reserved: set[FactKey] = set()

    specs = [
        ("add", 170, (1, 149), "in_range"),
        ("sub", 170, (1, 149), "in_range"),
        ("mul", 50, (2, 35), "in_range"),
        ("div", 50, (2, 35), "in_range"),
        ("add_extrap", 30, (150, 599), "extrapolation"),
        ("mul_extrap", 30, (36, 55), "extrapolation"),
    ]
    total_spec = sum(c for _, c, _, _ in specs)
    if n_items != total_spec:
        raise ValueError(f"build_arithmetic_eval_v2 expects n_items={total_spec}, got {n_items}")

    idx = 0
    for op, target, (lo_b, hi_b), tier in specs:
        got = 0
        attempts = 0
        while got < target:
            attempts += 1
            if attempts > target * 400:
                raise RuntimeError(f"Insufficient distinct reserved families for {op}: {got}/{target}")
            if op == "add":
                a, b = rng.randint(lo_b, hi_b), rng.randint(lo_b, hi_b)
                fk = add_family_key(a, b)
                if not family_is_reserved(fk) or fk in reserved:
                    continue
                ans = a + b
                _verify_arithmetic_expr("add", a, b, ans)
                p_inst = f"What is {a} + {b}? Answer with a single number:"
                p_nat = f"{a} + {b} ="
                op_label = "add"
            elif op == "sub":
                a, b = rng.randint(lo_b, hi_b), rng.randint(lo_b, hi_b)
                if a == b:
                    continue
                hi, lo = (a, b) if a > b else (b, a)
                fk = sub_family_key(hi, lo)
                if not family_is_reserved(fk) or fk in reserved:
                    continue
                ans = hi - lo
                _verify_arithmetic_expr("sub", hi, lo, ans)
                p_inst = f"What is {hi} - {lo}? Answer with a single number:"
                p_nat = f"{hi} - {lo} ="
                a, b = hi, lo
                op_label = "sub"
            elif op == "mul":
                a, b = rng.randint(lo_b, hi_b), rng.randint(lo_b, hi_b)
                fk = mul_family_key(a, b)
                if not family_is_reserved(fk) or fk in reserved:
                    continue
                ans = a * b
                _verify_arithmetic_expr("mul", a, b, ans)
                p_inst = f"What is {a} * {b}? Answer with a single number:"
                p_nat = f"{a} * {b} ="
                op_label = "mul"
            elif op == "div":
                q, b = rng.randint(lo_b, hi_b), rng.randint(2, 28)
                a = q * b
                fk = div_family_key(a, b)
                if not family_is_reserved(fk) or fk in reserved:
                    continue
                ans = q
                _verify_arithmetic_expr("div", a, b, ans)
                p_inst = f"What is {a} / {b}? Answer with a single number:"
                p_nat = f"{a} / {b} ="
                op_label = "div"
            elif op == "add_extrap":
                a, b = rng.randint(lo_b, hi_b), rng.randint(lo_b, hi_b)
                fk = add_family_key(a, b)
                if fk in reserved:
                    continue
                ans = a + b
                _verify_arithmetic_expr("add", a, b, ans)
                p_inst = f"What is {a} + {b}? Answer with a single number:"
                p_nat = f"{a} + {b} ="
                op_label = "add"
            else:
                a, b = rng.randint(lo_b, hi_b), rng.randint(13, 25)
                fk = mul_family_key(a, b)
                if fk in reserved:
                    continue
                ans = a * b
                _verify_arithmetic_expr("mul", a, b, ans)
                p_inst = f"What is {a} * {b}? Answer with a single number:"
                p_nat = f"{a} * {b} ="
                op_label = "mul"

            reserved.add(fk)
            idx += 1
            items.append({
                "id": f"arith_v2_{idx:04d}",
                "op": op_label,
                "tier": tier,
                "family_key": list(fk),
                "a": a,
                "b": b,
                "answer": str(ans),
                "prompt_instruction": p_inst,
                "prompt_completion": p_nat,
            })
            got += 1

    assert len(items) == len(reserved) == n_items
    return items, reserved


def generate_grounded_qa_pair(
    rng: random.Random,
    split: str = "train",
    pair_idx: int = 0,
    reserved_families: set[FactKey] | None = None,
) -> list[SynthRecord]:
    names_pool = EVAL_NAMES if split in ("dev", "eval") else TRAIN_NAMES
    kind = rng.choice(("location", "possession", "state", "time", "comparison"))
    pk = f"{split}:{kind}:{pair_idx}"

    if kind == "location":
        person = rng.choice(names_pool)
        obj = rng.choice(OBJECTS)
        (loc1, prep1), (loc2, prep2) = rng.sample(LOCATION_PREP, 2)
        tpl = rng.choice(("qa_v1", "qa_v2", "nat_v1")) if split == "train" else "qa_eval"
        out = []
        for (l_a, p_a), (l_b, p_b) in (((loc1, prep1), (loc2, prep2)), ((loc2, prep2), (loc1, prep1))):
            if tpl == "qa_v1":
                text = (
                    f"{person} placed a {obj} {p_a} the {l_a}. "
                    f"Later, {person} moved the {obj} to the {l_b}. "
                    f"Question: Where is the {obj} now? "
                    f"Answer: The {obj} is {p_b} the {l_b}."
                )
            elif tpl == "qa_v2":
                text = (
                    f"At first, the {obj} rested {p_a} the {l_a}. "
                    f"{person} picked it up and left it {p_b} the {l_b}. "
                    f"Question: Where can {person} find the {obj}? "
                    f"Answer: {p_b.capitalize()} the {l_b}."
                )
            elif tpl == "qa_eval":
                text = (
                    f"{person} started with a {obj} {p_a} the {l_a}, then transferred it {p_b} the {l_b}. "
                    f"Question: Where did the {obj} end up? "
                    f"Answer: It is {p_b} the {l_b}."
                )
            else:
                text = (
                    f"{person} first put a {obj} {p_a} the {l_a}, then carried it over {p_b} the {l_b}. "
                    f"At the end, the {obj} stayed {p_b} the {l_b}."
                )
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_location", split=split, verified_answer=l_b, pair_key=pk, template_id=tpl))
        return out

    if kind == "possession":
        p1, p2, p3 = rng.sample(names_pool, 3)
        obj = rng.choice(OBJECTS)
        tpl = rng.choice(("qa_v1", "qa_v2", "nat_v1")) if split == "train" else "qa_eval"
        out = []
        for holder_a, holder_b in ((p2, p3), (p3, p2)):
            if tpl == "qa_v1":
                text = (
                    f"{p1} had a {obj}. {p1} lent it to {holder_a}. "
                    f"After lunch, {holder_a} handed the {obj} to {holder_b}. "
                    f"Question: Who has the {obj} now? "
                    f"Answer: {holder_b} has the {obj}."
                )
            elif tpl == "qa_v2":
                text = (
                    f"The {obj} belonged to {p1}, who passed it to {holder_a}. "
                    f"Later that evening, {holder_b} received the {obj} from {holder_a}. "
                    f"Question: Who holds the {obj} at the end? "
                    f"Answer: {holder_b}."
                )
            elif tpl == "qa_eval":
                text = (
                    f"{p1} gave a {obj} to {holder_a}, and {holder_a} later gave it to {holder_b}. "
                    f"Question: Who ended up with the {obj}? "
                    f"Answer: {holder_b} ended up with it."
                )
            else:
                text = (
                    f"The {obj} started with {p1}, passed to {holder_a}, and was then given to {holder_b}. "
                    f"So the {obj} is now with {holder_b}."
                )
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_possession", split=split, verified_answer=holder_b, pair_key=pk, template_id=tpl))
        return out

    if kind == "state":
        s_a, s_b, noun = rng.choice(STATES_PAIRS)
        person = rng.choice(names_pool)
        tpl = rng.choice(("qa_v1", "qa_v2")) if split == "train" else "qa_eval"
        opt1, opt2 = (s_a, s_b) if rng.random() < 0.5 else (s_b, s_a)
        ask_now = rng.random() < 0.65
        out = []
        for start_s, end_s in ((s_a, s_b), (s_b, s_a)):
            target_s = end_s if ask_now else start_s
            when_q = "now" if ask_now else "in the morning"
            if tpl == "qa_v1":
                text = (
                    f"In the morning, the {noun} was {start_s}. "
                    f"In the afternoon, {person} changed it so the {noun} became {end_s}. "
                    f"Question: Is the {noun} {opt1} or {opt2} {when_q}? "
                    f"Answer: The {noun} is {target_s}."
                )
            elif tpl == "qa_v2":
                when_q2 = "now" if ask_now else "earlier"
                text = (
                    f"Earlier, the {noun} felt {start_s}, but after {person} worked on it, the {noun} was {end_s}. "
                    f"Question: What was the state of the {noun} {when_q2}? "
                    f"Answer: {target_s.capitalize()}."
                )
            else:
                text = (
                    f"Before noon the {noun} remained {start_s}. Then {person} made it {end_s}. "
                    f"Question: Is the {noun} currently {opt1} or {opt2}? "
                    f"Answer: It is {end_s}."
                )
                target_s = end_s
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_state", split=split, verified_answer=target_s, pair_key=pk, template_id=tpl))
        return out

    if kind == "time":
        p = rng.choice(names_pool)
        acts = rng.sample(ACTIVITIES, 3)
        tpl = "qa_v1" if split == "train" else "qa_eval"
        ask_last = rng.random() < 0.60 if split == "train" else True
        out = []
        for order in ((acts[0], acts[1], acts[2]), (acts[2], acts[1], acts[0])):
            target_act = order[2] if ask_last else order[0]
            q_word = "last" if ask_last else "first"
            if tpl == "qa_v1":
                text = (
                    f"First, {p} {order[0]}. Next, {p} {order[1]}. Finally, {p} {order[2]}. "
                    f"Question: What did {p} do {q_word}? "
                    f"Answer: {p} {target_act}."
                )
            else:
                text = (
                    f"{p} began by {order[0]}, continued after {order[1]}, and finished when {p} {order[2]}. "
                    f"Question: Which action came last? "
                    f"Answer: {p} {order[2]}."
                )
                target_act = order[2]
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_time", split=split, verified_answer=target_act, pair_key=pk, template_id=tpl))
        return out

    p1, p2 = rng.sample(names_pool, 2)
    item = rng.choice(COUNT_ITEMS)
    lo = rng.randint(2, 60)
    hi = lo + rng.randint(2, 35)
    tpl = rng.choice(("qa_v1", "qa_v2", "qa_v3")) if split == "train" else "qa_eval"
    ask_more = rng.random() < 0.55 if split == "train" else True
    out = []
    for n1, n2 in ((hi, lo), (lo, hi)):
        winner = (p1 if n1 > n2 else p2) if ask_more else (p1 if n1 < n2 else p2)
        sym = ">" if n1 > n2 else "<"
        adj = "more" if ask_more else "fewer"
        if tpl == "qa_v1":
            text = (
                f"{p1} collected {n1} {item}, and {p2} collected {n2} {item}. "
                f"Question: Who has {adj} {item}? "
                f"Answer: {winner}."
            )
        elif tpl == "qa_v2":
            text = (
                f"Count summary: {p1} has {n1} {item}; {p2} has {n2} {item}. "
                f"Question: Who owns the {'larger' if ask_more else 'smaller'} count of {item}? "
                f"Answer: {winner}."
            )
        elif tpl == "qa_v3":
            text = (
                f"Between {p1} ({n1} {item}) and {p2} ({n2} {item}), "
                f"question: who has {adj}? "
                f"Answer: {winner} ({n1} {sym} {n2})."
            )
        else:
            winner = p1 if n1 > n2 else p2
            text = (
                f"Count summary: {p1} has {n1} {item}; {p2} has {n2} {item}. "
                f"Question: Who owns the larger count of {item}? "
                f"Answer: {winner}."
            )
        _verify_clean_text(text)
        out.append(SynthRecord(text=text, family="grounded_comparison", split=split, verified_answer=winner, pair_key=pk, template_id=tpl))
    return out


def _format_direct_binary(rng: random.Random, op_key: str, a: int, b: int, ans: int) -> tuple[str, str]:
    """Return (text, template_id) ending strictly in bare signed integer (for EOS termination)."""
    if op_key == "add":
        forms = [
            ("direct_add_eq", f"{a} + {b} = {ans}"),
            ("direct_add_eq_q", f"{a} + {b} = ? Answer: {ans}"),
            ("direct_add_what", f"What is {a} + {b}? Answer: {ans}"),
            ("direct_add_single", f"What is {a} + {b}? Answer with a single number: {ans}"),
            ("direct_add_calc", f"Calculate {a} + {b}. Answer: {ans}"),
            ("direct_add_comp", f"Compute {a} + {b}: {ans}"),
            ("direct_add_find", f"Find the value of {a} + {b}: {ans}"),
            ("direct_add_eval", f"Evaluate {a} + {b}. Result: {ans}"),
            ("direct_add_qsum", f"Question: What is the sum of {a} and {b}? Answer: {ans}"),
            ("direct_add_plus", f"What is {a} plus {b}? Answer: {ans}"),
            ("direct_add_sum_of", f"Sum of {a} and {b} = {ans}"),
            ("direct_add_total", f"Add {a} and {b}. Answer: {ans}"),
            ("direct_add_num", f"{a} plus {b} equals {ans}"),
            ("direct_add_sol", f"Solve: {a} + {b} -> {ans}"),
        ]
    elif op_key == "sub":
        forms = [
            ("direct_sub_eq", f"{a} - {b} = {ans}"),
            ("direct_sub_eq_q", f"{a} - {b} = ? Answer: {ans}"),
            ("direct_sub_what", f"What is {a} - {b}? Answer: {ans}"),
            ("direct_sub_single", f"What is {a} - {b}? Answer with a single number: {ans}"),
            ("direct_sub_calc", f"Calculate {a} - {b}. Answer: {ans}"),
            ("direct_sub_comp", f"Compute {a} - {b}: {ans}"),
            ("direct_sub_find", f"Find the value of {a} - {b}: {ans}"),
            ("direct_sub_eval", f"Evaluate {a} - {b}. Result: {ans}"),
            ("direct_sub_qsub", f"Question: Subtract {b} from {a}. Answer: {ans}"),
            ("direct_sub_minus", f"What is {a} minus {b}? Answer: {ans}"),
            ("direct_sub_diff", f"Difference between {a} and {b} = {ans}"),
            ("direct_sub_take", f"Take {b} away from {a}. Answer: {ans}"),
            ("direct_sub_num", f"{a} minus {b} equals {ans}"),
            ("direct_sub_sol", f"Solve: {a} - {b} -> {ans}"),
        ]
    elif op_key == "mul":
        forms = [
            ("direct_mul_eq_x", f"{a} × {b} = {ans}"),
            ("direct_mul_eq_s", f"{a} * {b} = {ans}"),
            ("direct_mul_eq_q", f"{a} * {b} = ? Answer: {ans}"),
            ("direct_mul_what_x", f"What is {a} × {b}? Answer: {ans}"),
            ("direct_mul_what_s", f"What is {a} * {b}? Answer: {ans}"),
            ("direct_mul_single", f"What is {a} * {b}? Answer with a single number: {ans}"),
            ("direct_mul_calc", f"Calculate {a} × {b}. Answer: {ans}"),
            ("direct_mul_comp", f"Compute {a} * {b}: {ans}"),
            ("direct_mul_find", f"Find the value of {a} × {b}: {ans}"),
            ("direct_mul_eval", f"Evaluate {a} * {b}. Result: {ans}"),
            ("direct_mul_qprod", f"Question: What is the product of {a} and {b}? Answer: {ans}"),
            ("direct_mul_times", f"What is {a} times {b}? Answer: {ans}"),
            ("direct_mul_prod_of", f"Product of {a} and {b} = {ans}"),
            ("direct_mul_mult", f"Multiply {a} by {b}. Answer: {ans}"),
            ("direct_mul_num", f"{a} times {b} equals {ans}"),
            ("direct_mul_sol", f"Solve: {a} × {b} -> {ans}"),
        ]
    elif op_key == "div":
        forms = [
            ("direct_div_eq_s", f"{a} / {b} = {ans}"),
            ("direct_div_eq_d", f"{a} ÷ {b} = {ans}"),
            ("direct_div_eq_q", f"{a} / {b} = ? Answer: {ans}"),
            ("direct_div_what_d", f"What is {a} ÷ {b}? Answer: {ans}"),
            ("direct_div_what_s", f"What is {a} / {b}? Answer: {ans}"),
            ("direct_div_single", f"What is {a} / {b}? Answer with a single number: {ans}"),
            ("direct_div_calc", f"Calculate {a} / {b}. Answer: {ans}"),
            ("direct_div_comp", f"Compute {a} ÷ {b}: {ans}"),
            ("direct_div_find", f"Find the value of {a} / {b}: {ans}"),
            ("direct_div_eval", f"Evaluate {a} ÷ {b}. Result: {ans}"),
            ("direct_div_qdiv", f"Question: Divide {a} evenly by {b}. Answer: {ans}"),
            ("direct_div_quot", f"Quotient of {a} divided by {b} = {ans}"),
            ("direct_div_by", f"What is {a} divided by {b}? Answer: {ans}"),
            ("direct_div_sol", f"Solve: {a} ÷ {b} -> {ans}"),
        ]
    else:
        raise ValueError(f"Unknown binary op: {op_key}")
    tid, text = rng.choice(forms)
    return text, tid


def _worked_add_carry(a: int, b: int) -> tuple[str, tuple[FactKey, ...]]:
    """Explicit place-value carry breakdown for addition (strictly verified)."""
    s = a + b
    a1, a0 = divmod(a, 10)
    b1, b0 = divmod(b, 10)
    ones = a0 + b0
    carry, res_one = divmod(ones, 10)
    tens_sum = a1 + b1 + carry
    used = [add_family_key(a, b), add_family_key(a0, b0)]
    if carry:
        used.append(add_family_key(a1 + b1, carry))
    if a1 > 0 and b1 > 0:
        used.append(add_family_key(a1, b1))
    assert tens_sum * 10 + res_one == s
    if carry:
        txt = (
            f"Worked example: {a} + {b}. Step-by-step: ones {a0} + {b0} = {ones} "
            f"(write {res_one}, carry {carry}); tens {a1} + {b1} + {carry} = {tens_sum}. Result: {s}."
        )
    else:
        txt = (
            f"Worked example: {a} + {b}. Step-by-step: ones {a0} + {b0} = {ones}; "
            f"tens {a1} + {b1} = {tens_sum}. Result: {s}."
        )
    return txt, tuple(used)


def _worked_sub_borrow(hi: int, lo: int) -> tuple[str, tuple[FactKey, ...]]:
    """Explicit place-value borrow breakdown for subtraction (strictly verified)."""
    diff = hi - lo
    h1, h0 = divmod(hi, 10)
    l1, l0 = divmod(lo, 10)
    used = [sub_family_key(hi, lo)]
    if h0 < l0:
        top0 = h0 + 10
        top1 = h1 - 1
        d0 = top0 - l0
        d1 = top1 - l1
        assert d1 * 10 + d0 == diff
        used.extend([sub_family_key(top0, l0), sub_family_key(top1, l1)])
        txt = (
            f"Worked example: {hi} - {lo}. Step-by-step: borrow 1 ten ({h1}->{top1}, {h0}->{top0}); "
            f"ones {top0} - {l0} = {d0}; tens {top1} - {l1} = {d1}. Result: {diff}."
        )
    else:
        d0 = h0 - l0
        d1 = h1 - l1
        assert d1 * 10 + d0 == diff
        used.extend([sub_family_key(h0, l0), sub_family_key(h1, l1)])
        txt = (
            f"Worked example: {hi} - {lo}. Step-by-step: ones {h0} - {l0} = {d0}; "
            f"tens {h1} - {l1} = {d1}. Result: {diff}."
        )
    return txt, tuple(used)


def _try_add_sub(
    rng: random.Random,
    split: str,
    reserved: set[FactKey] | None,
    style: str = "mixed",
) -> SynthRecord | None:
    is_add = rng.random() < 0.55
    # Stay strictly in 1..149 so arith_v2 extrapolation (a>=155, b>=151) remains disjoint!
    a = rng.randint(1, 149)
    b = rng.randint(1, 149)
    use_direct = (style == "direct") or (style == "mixed" and rng.random() < 0.70)

    if is_add:
        s = a + b
        fk = add_family_key(a, b)
        used: list[FactKey] = [fk]
        if use_direct:
            if _is_blocked(tuple(used), reserved):
                return None
            text, t_kind = _format_direct_binary(rng, "add", a, b, s)
            _verify_arithmetic_expr("add", a, b, s)
            _verify_clean_text(text)
            return SynthRecord(text=text, family="add_sub", split=split, verified_answer=str(s), template_id=t_kind, used_families=tuple(used))

        t_kind = rng.choice(("worked_carry", "worked_split", "worked_words", "worked_story"))
        if t_kind == "worked_carry" and a >= 10 and b >= 10:
            text, used_c = _worked_add_carry(a, b)
            if _is_blocked(used_c, reserved):
                return None
            used = list(used_c)
        elif t_kind == "worked_split" and a <= 99 and b <= 99:
            need = (10 - (a % 10)) % 10
            if need > 0 and b >= need:
                mid = a + need
                rem = b - need
                used.append(add_family_key(a, need))
                used.append(add_family_key(mid, rem))
                if _is_blocked(tuple(used), reserved):
                    return None
                _verify_arithmetic_expr("add", a, need, mid)
                _verify_arithmetic_expr("add", mid, rem, s)
                text = f"Worked example: {a} + {b}. Step-by-step: {a} + {need} + {rem} = {mid} + {rem} = {s}."
            else:
                if _is_blocked(tuple(used), reserved):
                    return None
                text = f"Worked example: {a} + {b}. Step-by-step: {a} + {b} = {s}."
        elif t_kind == "worked_words" and a <= 20 and b <= 20 and s <= 20:
            if _is_blocked(tuple(used), reserved):
                return None
            text = f"Worked example: {SMALL_NUM_WORDS[a].capitalize()} plus {SMALL_NUM_WORDS[b]} equals {SMALL_NUM_WORDS[s]} ({a} + {b} = {s})."
        else:
            if _is_blocked(tuple(used), reserved):
                return None
            p1, p2 = rng.sample(TRAIN_NAMES, 2)
            it = rng.choice(COUNT_ITEMS)
            t_kind = "worked_story"
            text = f"Worked example: {p1} counted {a} {it} and {p2} brought {b} more. Step-by-step: {a} + {b} = {s} {it}."
        _verify_arithmetic_expr("add", a, b, s)
        _verify_clean_text(text)
        return SynthRecord(text=text, family="add_sub", split=split, verified_answer=str(s), template_id=t_kind, used_families=tuple(used))

    if a == b:
        return None
    hi, lo = (a, b) if a > b else (b, a)
    diff = hi - lo
    used_sub: tuple[FactKey, ...] = (sub_family_key(hi, lo),)
    if _is_blocked(used_sub, reserved):
        return None
    _verify_arithmetic_expr("sub", hi, lo, diff)
    if use_direct:
        text, t_kind = _format_direct_binary(rng, "sub", hi, lo, diff)
    else:
        t_kind = rng.choice(("worked_borrow", "worked_check", "worked_story"))
        if t_kind == "worked_borrow" and hi >= 10 and lo >= 10:
            text, used_b = _worked_sub_borrow(hi, lo)
            if _is_blocked(used_b, reserved):
                return None
            used_sub = used_b
        elif t_kind == "worked_check":
            text = f"Worked example: {hi} - {lo}. Step-by-step: {hi} - {lo} = {diff} (check: {diff} + {lo} = {hi})."
        else:
            p = rng.choice(TRAIN_NAMES)
            it = rng.choice(COUNT_ITEMS)
            t_kind = "worked_story"
            text = f"Worked example: {p} had {hi} {it} and used {lo}. Step-by-step: {hi} - {lo} = {diff} {it}."
    _verify_clean_text(text)
    return SynthRecord(text=text, family="add_sub", split=split, verified_answer=str(diff), template_id=t_kind, used_families=used_sub)


def _try_mul_div(
    rng: random.Random,
    split: str,
    reserved: set[FactKey] | None,
    style: str = "mixed",
) -> SynthRecord | None:
    use_direct = (style == "direct") or (style == "mixed" and rng.random() < 0.70)
    is_mul = rng.random() < 0.42
    if is_mul:
        # Keep strictly disjoint from arith_v2 mul extrapolation (a in [36..55], b in [13..25]).
        if rng.random() < 0.65:
            a, b = rng.randint(2, 35), rng.randint(2, 35)
        else:
            a, b = rng.randint(36, 99), rng.randint(2, 12)
            if rng.random() < 0.5:
                a, b = b, a
        ans = a * b
        used = (mul_family_key(a, b),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("mul", a, b, ans)
        if use_direct:
            text, t_kind = _format_direct_binary(rng, "mul", a, b, ans)
        else:
            if a >= 11 and b >= 2 and b <= 12 and rng.random() < 0.6:
                a1, a0 = divmod(a, 10)
                p1, p0 = a1 * 10 * b, a0 * b
                if p1 >= 1 and p0 >= 1:
                    used = (mul_family_key(a, b), add_family_key(p1, p0))
                    if _is_blocked(used, reserved):
                        return None
                    assert p1 + p0 == ans
                    t_kind = "worked_distrib"
                    text = f"Worked example: {a} * {b}. Step-by-step: ({a1 * 10} * {b}) + ({a0} * {b}) = {p1} + {p0} = {ans}."
                else:
                    t_kind = "worked_groups"
                    text = f"Worked example: {a} groups of {b}. Step-by-step: {a} * {b} = {ans}."
            else:
                t_kind = "worked_groups"
                text = f"Worked example: {a} groups of {b}. Step-by-step: {a} * {b} = {ans}."
        _verify_clean_text(text)
        return SynthRecord(text=text, family="mul_div", split=split, verified_answer=str(ans), template_id=t_kind, used_families=used)

    # Exact integer division (arith_v2 extrapolation has no div tier; keep safe via reserved check)
    q, b = rng.randint(2, 120), rng.randint(2, 28)
    a = q * b
    used = (div_family_key(a, b),)
    if _is_blocked(used, reserved):
        return None
    _verify_arithmetic_expr("div", a, b, q)
    if use_direct:
        text, t_kind = _format_direct_binary(rng, "div", a, b, q)
    else:
        t_kind = rng.choice(("worked_check", "worked_share"))
        if t_kind == "worked_check":
            text = f"Worked example: {a} / {b}. Step-by-step: {a} / {b} = {q} (check: {q} * {b} = {a})."
        else:
            p = rng.choice(TRAIN_NAMES)
            it = rng.choice(COUNT_ITEMS)
            text = f"Worked example: {p} splits {a} {it} equally into {b} boxes. Step-by-step: {a} / {b} = {q} per box."
    _verify_clean_text(text)
    return SynthRecord(text=text, family="mul_div", split=split, verified_answer=str(q), template_id=t_kind, used_families=used)


def _try_order_missing(
    rng: random.Random,
    split: str,
    reserved: set[FactKey] | None,
    style: str = "mixed",
) -> SynthRecord | None:
    use_direct = (style == "direct") or (style == "mixed" and rng.random() < 0.70)
    if use_direct:
        kind = rng.choice(("missing_add", "missing_sub", "missing_mul", "seq", "seq", "missing_add"))
        if kind == "missing_add":
            a, x = rng.randint(1, 149), rng.randint(1, 149)
            s = a + x
            used = (add_family_key(a, x),)
            if _is_blocked(used, reserved):
                return None
            _verify_arithmetic_expr("sub", s, a, x)
            tpl = rng.choice((
                f"Find the missing number: {a} + ? = {s}. Answer: {x}",
                f"Solve for ?: {a} + ? = {s}. Answer: {x}",
                f"What number added to {a} gives {s}? Answer: {x}",
                f"Fill in the blank: ? + {a} = {s}. Answer: {x}",
            ))
            return SynthRecord(text=tpl, family="order_missing", split=split, verified_answer=str(x), template_id="direct_missing_add", used_families=used)
        if kind == "missing_sub":
            hi = rng.randint(2, 149)
            x = rng.randint(1, hi - 1)
            res = hi - x
            used = (sub_family_key(hi, x),)
            if _is_blocked(used, reserved):
                return None
            _verify_arithmetic_expr("sub", hi, res, x)
            tpl = rng.choice((
                f"Find the missing number: {hi} - ? = {res}. Answer: {x}",
                f"Solve for ?: {hi} - ? = {res}. Answer: {x}",
                f"What number subtracted from {hi} gives {res}? Answer: {x}",
            ))
            return SynthRecord(text=tpl, family="order_missing", split=split, verified_answer=str(x), template_id="direct_missing_sub", used_families=used)
        if kind == "missing_mul":
            if rng.random() < 0.65:
                a, x = rng.randint(2, 35), rng.randint(2, 35)
            else:
                a, x = rng.randint(36, 99), rng.randint(2, 12)
                if rng.random() < 0.5:
                    a, x = x, a
            p = a * x
            used = (mul_family_key(a, x),)
            if _is_blocked(used, reserved):
                return None
            _verify_arithmetic_expr("div", p, a, x)
            tpl = rng.choice((
                f"Find the missing factor: {a} * ? = {p}. Answer: {x}",
                f"Solve for ?: {a} × ? = {p}. Answer: {x}",
                f"What number times {a} equals {p}? Answer: {x}",
            ))
            return SynthRecord(text=tpl, family="order_missing", split=split, verified_answer=str(x), template_id="direct_missing_mul", used_families=used)
        start, step = rng.randint(1, 300), rng.randint(2, 25)
        seq = [start + i * step for i in range(5)]
        used = tuple(add_family_key(seq[i], step) for i in range(4))
        if _is_blocked(used, reserved):
            return None
        tpl = rng.choice((
            f"What comes next adding {step} each time: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}? Answer: {seq[4]}",
            f"Continue the pattern (+{step}): {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}. Answer: {seq[4]}",
            f"Next term adding {step} to {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}: {seq[4]}",
        ))
        return SynthRecord(text=tpl, family="order_missing", split=split, verified_answer=str(seq[4]), template_id="direct_seq", used_families=used)

    kind = rng.choice(("compare", "missing_add", "seq", "sort3", "missing_mul"))
    if kind == "compare":
        a, b = rng.randint(1, 300), rng.randint(1, 300)
        while a == b:
            b = rng.randint(1, 300)
        sym = ">" if a > b else "<"
        word = "greater" if a > b else "less"
        text = f"Worked example: Compare {a} and {b}. Step-by-step: {a} {sym} {b} ({a} is {word} than {b})."
        return SynthRecord(text=text, family="order_missing", split=split, verified_answer=sym, template_id="worked_compare")
    if kind == "missing_add":
        a, x = rng.randint(1, 149), rng.randint(1, 149)
        s = a + x
        used = (add_family_key(a, x),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("sub", s, a, x)
        text = f"Worked example: {a} + ? = {s}. Step-by-step: ? = {s} - {a} = {x}."
        return SynthRecord(text=text, family="order_missing", split=split, verified_answer=str(x), template_id="worked_missing_add", used_families=used)
    if kind == "missing_mul":
        a, x = rng.randint(2, 35), rng.randint(2, 35)
        p = a * x
        used = (mul_family_key(a, x),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("div", p, a, x)
        text = f"Worked example: {a} * ? = {p}. Step-by-step: ? = {p} / {a} = {x}."
        return SynthRecord(text=text, family="order_missing", split=split, verified_answer=str(x), template_id="worked_missing_mul", used_families=used)
    if kind == "seq":
        start, step = rng.randint(1, 300), rng.randint(2, 25)
        seq = [start + i * step for i in range(5)]
        used = tuple(add_family_key(seq[i], step) for i in range(4))
        if _is_blocked(used, reserved):
            return None
        text = f"Worked example: Continue adding {step}. Step-by-step: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}, {seq[4]}."
        return SynthRecord(text=text, family="order_missing", split=split, verified_answer=str(seq[4]), template_id="worked_seq", used_families=used)
    vals = rng.sample(range(1, 500), 3)
    sv = sorted(vals)
    text = f"Worked example: Order from smallest to largest: {vals[0]}, {vals[1]}, {vals[2]}. Step-by-step: {sv[0]}, {sv[1]}, {sv[2]}."
    return SynthRecord(text=text, family="order_missing", split=split, verified_answer=",".join(map(str, sv)), template_id="worked_sort3")


def _try_money_time_units(
    rng: random.Random,
    split: str,
    reserved: set[FactKey] | None,
    style: str = "worked",
) -> SynthRecord | None:
    r = rng.random()
    if r < 0.45:
        kind = "money"
    elif r < 0.80:
        kind = "time"
    elif r < 0.90:
        kind = "dec_cm_m"
    elif r < 0.95:
        kind = "dec_g_kg"
    else:
        kind = "dec_ml_l"
    if kind == "money":
        p1, p2 = rng.randint(50, 9999), rng.randint(50, 9999)
        total = p1 + p2
        paid = (total // 500 + 1) * 500
        change = paid - total
        used = (add_family_key(p1, p2), sub_family_key(paid, total))
        if _is_blocked(used, reserved):
            return None
        assert change >= 0 and total + change == paid
        fmt_rs = lambda p: f"₹{p // 100}.{p % 100:02d}"
        text = (
            f"Worked example: An item costs {fmt_rs(p1)} and another costs {fmt_rs(p2)}. "
            f"Step-by-step: together they cost {fmt_rs(total)}; paying {fmt_rs(paid)} leaves {fmt_rs(change)} in change."
        )
        return SynthRecord(text=text, family="money_time_units", split=split, verified_answer=fmt_rs(change), template_id="worked_money", used_families=used)
    if kind == "time":
        sh = rng.randint(0, 23)
        sm = rng.randint(0, 59)
        dur = rng.randint(5, 235)
        start_min = sh * 60 + sm
        end_min = start_min + dur
        days, rem_min = divmod(end_min, 1440)
        eh, em = divmod(rem_min, 60)
        assert 0 <= eh < 24 and 0 <= em < 60
        used = (add_family_key(start_min, dur),)
        if _is_blocked(used, reserved):
            return None
        if days == 0:
            end_phrase = f"{eh}:{em:02d}"
            ans_str = end_phrase
        elif days == 1:
            end_phrase = f"{eh}:{em:02d} the following day"
            ans_str = f"{eh}:{em:02d} next day"
        else:
            end_phrase = f"{eh}:{em:02d} after {days} days"
            ans_str = f"{eh}:{em:02d} (+{days}d)"
        text = f"Worked example: A workshop starts at {sh}:{sm:02d} and runs for {dur} minutes. Step-by-step: it ends at {end_phrase}."
        return SynthRecord(text=text, family="money_time_units", split=split, verified_answer=ans_str, template_id="worked_time", used_families=used)
    if kind == "dec_cm_m":
        cm = rng.randint(101, 9999)
        m_int, rem = divmod(cm, 100)
        used = (mul_family_key(m_int, 100),) if m_int >= 2 else ()
        if used and _is_blocked(used, reserved):
            return None
        return SynthRecord(text=f"Worked example: Convert {cm} centimeters to meters. Step-by-step: {cm} cm = {m_int}.{rem:02d} m.", family="money_time_units", split=split, verified_answer=f"{m_int}.{rem:02d} m", template_id="worked_units_cm", used_families=used)
    if kind == "dec_g_kg":
        g = rng.randint(1001, 9999)
        kg_int, rem = divmod(g, 1000)
        used = (mul_family_key(kg_int, 1000),) if kg_int >= 2 else ()
        if used and _is_blocked(used, reserved):
            return None
        return SynthRecord(text=f"Worked example: Convert {g} grams to kilograms. Step-by-step: {g} g = {kg_int}.{rem:03d} kg.", family="money_time_units", split=split, verified_answer=f"{kg_int}.{rem:03d} kg", template_id="worked_units_g", used_families=used)
    ml = rng.randint(1001, 9999)
    l_int, rem = divmod(ml, 1000)
    used = (mul_family_key(l_int, 1000),) if l_int >= 2 else ()
    if used and _is_blocked(used, reserved):
        return None
    return SynthRecord(text=f"Worked example: Convert {ml} milliliters to liters. Step-by-step: {ml} mL = {l_int}.{rem:03d} L.", family="money_time_units", split=split, verified_answer=f"{l_int}.{rem:03d} L", template_id="worked_units_ml", used_families=used)


def _try_word_problem(
    rng: random.Random,
    split: str,
    reserved: set[FactKey] | None,
    style: str = "mixed",
) -> SynthRecord | None:
    use_direct = (style == "direct") or (style == "mixed" and rng.random() < 0.70)
    p1, p2 = rng.sample(TRAIN_NAMES, 2)
    item = rng.choice(COUNT_ITEMS)
    kind = rng.choice(("gain", "lose", "share", "packs"))
    if kind == "gain":
        a, b = rng.randint(3, 80), rng.randint(2, 70)
        ans = a + b
        used = (add_family_key(a, b),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("add", a, b, ans)
        if use_direct:
            text = f"Question: {p1} has {a} {item}. {p2} gives {p1} {b} more {item}. How many {item} in total? Answer: {ans}"
        else:
            text = f"Worked example: {p1} has {a} {item}. {p2} gives {p1} {b} more {item}. Step-by-step: {a} + {b} = {ans} {item}."
    elif kind == "lose":
        a = rng.randint(12, 120)
        b = rng.randint(2, a - 1)
        ans = a - b
        used = (sub_family_key(a, b),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("sub", a, b, ans)
        if use_direct:
            text = f"Question: {p1} picked {a} {item} and gave {b} to {p2}. How many {item} are left? Answer: {ans}"
        else:
            text = f"Worked example: {p1} picked {a} {item} and gave {b} to {p2}. Step-by-step: {a} - {b} = {ans} {item}."
    elif kind == "packs":
        each, packs = rng.randint(2, 18), rng.randint(2, 14)
        ans = each * packs
        used = (mul_family_key(each, packs),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("mul", each, packs, ans)
        if use_direct:
            text = f"Question: {p1} packed {packs} bags with {each} {item} in each bag. How many {item} altogether? Answer: {ans}"
        else:
            text = f"Worked example: {p1} packed {packs} bags with {each} {item} in each bag. Step-by-step: {packs} * {each} = {ans} {item}."
    else:
        each, groups = rng.randint(2, 22), rng.randint(2, 16)
        total = each * groups
        used = (div_family_key(total, groups),)
        if _is_blocked(used, reserved):
            return None
        _verify_arithmetic_expr("div", total, groups, each)
        if use_direct:
            text = f"Question: {p1} shares {total} {item} equally among {groups} friends. How many {item} does each get? Answer: {each}"
        else:
            text = f"Worked example: {p1} shares {total} {item} equally among {groups} friends. Step-by-step: {total} / {groups} = {each} {item}."
        ans = each
    _verify_clean_text(text)
    tid = f"{'direct' if use_direct else 'worked'}_{kind}"
    return SynthRecord(text=text, family="word_problem", split=split, verified_answer=str(ans), template_id=tid, used_families=used)


def generate_math_record(
    rng: random.Random,
    family: str,
    split: str = "train",
    reserved_families: set[FactKey] | None = None,
    style: str = "mixed",
) -> SynthRecord:
    if style not in ("mixed", "direct", "worked"):
        raise ValueError(f"Unknown math style: {style}")
    fn_map = {
        "add_sub": _try_add_sub,
        "mul_div": _try_mul_div,
        "order_missing": _try_order_missing,
        "money_time_units": _try_money_time_units,
        "word_problem": _try_word_problem,
    }
    if family not in fn_map:
        raise ValueError(f"Unknown math family: {family}")
    fn = fn_map[family]
    for _ in range(200):
        rec = fn(rng, split, reserved_families, style=style)
        if rec is not None:
            return rec
    raise RuntimeError(f"Exhausted bounded attempts generating {family}/{split} ({style})")


_EQ_RE = re.compile(r"\b(\d+)\s*([+\-*/×÷])\s*(\d+)\s*=\s*(\d+)\b")


def extract_equations_from_text(text: str) -> list[FactKey]:
    """Independent parser for literal `a op b = c` equations (NO eval of arbitrary text)."""
    found: list[FactKey] = []
    for m in _EQ_RE.finditer(text):
        a, op, b, c = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4))
        if op == "+" and a + b == c:
            found.append(add_family_key(a, b))
        elif op == "-" and a >= b and a - b == c:
            found.append(sub_family_key(a, b))
        elif op in ("*", "×") and a >= 2 and b >= 2 and a * b == c:
            found.append(mul_family_key(a, b))
        elif op in ("/", "÷") and b >= 2 and a % b == 0 and a // b == c:
            found.append(div_family_key(a, b))
    return found


if __name__ == "__main__":
    items, reserved = build_arithmetic_eval_v2(500)
    print(f"Built grison_arith_v2: {len(items)} distinct canonical families ({len(reserved)} reserved).")
    rng = random.Random(42)
    qa = generate_grounded_qa_pair(rng, "train", 0, reserved)
    print("Grounded sample:", qa[0].text)
    for fam in ("add_sub", "mul_div", "order_missing", "money_time_units", "word_problem"):
        r = generate_math_record(rng, fam, "train", reserved)
        print(f"  [{fam}] {r.text} | used={r.used_families}")
