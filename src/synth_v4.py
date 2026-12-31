"""Programmatically verified synthetic generators for Grison english_v4_676m.

Key upgrades over synth_v3.py (which stays untouched for V3 reproducibility):
- Removes `direct_*_eq_q` (`a + b = ? Answer: ans`) completely.
- Explicitly trains BARE equations (`a + b = ans`, `a - b = ans`, `a * b = ans`,
  `a × b = ans`, `a / b = ans`, `a ÷ b = ans`) ending in integer + EOS.
- Keeps clean instruction forms (`What is a op b? Answer with a single number: ans`).
- Expands legitimate, non-leaking mathematical diversity:
  * Place-value carry/borrow & split-to-ten worked examples
  * Distributive multiplication & chunked exact/remainder division
  * 3-operand order-of-operations expressions (every sub-equation verified & screened)
  * Fractions (exact simplified via math.gcd), percentages (exact integer), ratios
  * 1-step & 2-step linear equations, GCD/LCM (Euclidean steps)
  * Arithmetic, geometric & alternating sequences, sorting (3-5 numbers), rounding,
    parity, prime/composite, place value, rectangle perimeter/area, rate*time=distance
  * Midnight-safe clock math (`% 1440` + "the following day"), ₹ money, metric units
  * Rich 1-step and 2-step word problems
- Strict isolation:
  * Rejects ANY record whose `used_families` OR `extract_equations_from_text` hits
    `reserved_families` from `evals/grison_arith_v2_eval.json`.
  * Also keeps direct binary `add` operands disjoint from `arith_v2` `add_extrap`
    (150..599) and `mul` operands disjoint from `mul_extrap` (36..55 x 13..25)
    so extrapolation tests stay genuinely unseen.
- Doubles `grounded_qa` entity/location/activity/state/item pools (strictly disjoint
  from `EVAL_NAMES`), balanced `first`/`last`/`middle`/`now`/`earlier`/`more`/`fewer`
  counterfactual pairs, richer natural phrasings (never teaches lazy position bias).
- Zero chat control tokens anywhere.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from synth_v3 import (
    EVAL_NAMES,
    FactKey,
    SynthRecord,
    _CHAT_MARKERS,
    _is_blocked,
    _verify_arithmetic_expr,
    _verify_clean_text,
    add_family_key,
    div_family_key,
    extract_equations_from_text,
    mul_family_key,
    sub_family_key,
)

# Strictly disjoint from EVAL_NAMES = {"Surya", "Clara", "Rafi", "Elena", "Pranav", "Tessa", "Harish", "Nadia"}
V4_TRAIN_NAMES = [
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
    "Amira", "Bodhi", "Chitra", "Daryl", "Eliza", "Felix", "Grace", "Henry",
    "Idris", "Juno", "Karthik", "Liam", "Mona", "Naveen", "Olive", "Peter",
    "Quinn", "Rekha", "Sonia", "Tariq", "Uma", "Vimal", "Wendy", "Xavier",
    "Yusuf", "Zainab", "Ajay", "Bina", "Colin", "Deepa", "Emil", "Farida",
    "Giri", "Hazel", "Ivan", "Joy", "Kamal", "Lakshmi", "Marco", "Nina",
    "Orion", "Pallavi", "Raj", "Sneha", "Theo", "Usha", "Vani", "Will",
    "Yasmin", "Zane", "Akash", "Bela", "Cyril", "Darsh", "Esha", "Gavin",
    "Heena", "Irfan", "Janvi", "Krish", "Lucy", "Mateo", "Nadia2", "Paul",
    "Rina", "Sagar", "Tanu", "Vikash", "Zoya2", "Anil", "Bhumi", "Cyrus",
    "Devika", "Eren", "Gopal2", "Hema", "Ishaan", "Kaveri", "Lalit", "Meena",
]
# Clean any numeric suffix names & verify exact disjointness
V4_TRAIN_NAMES = [n for n in V4_TRAIN_NAMES if n.isalpha() and n not in EVAL_NAMES]
assert len(V4_TRAIN_NAMES) >= 150
assert set(V4_TRAIN_NAMES).isdisjoint(EVAL_NAMES)

V4_OBJECTS = [
    "red book", "blue notebook", "brass key", "green mug", "wooden box",
    "silver coin", "paper kite", "leather wallet", "canvas bag", "yellow ball",
    "glass jar", "striped scarf", "small lantern", "folded map", "tin whistle",
    "orange pencil", "pocket watch", "clay pot", "white cap", "cotton towel",
    "metal compass", "purple marker", "tiny bell", "ceramic bowl", "rope coil",
    "plastic ruler", "linen pouch", "wooden flute", "chalk box", "blue ribbon",
    "amber bead", "black umbrella", "brown belt", "copper ring", "cream pillow",
    "denim jacket", "felt hat", "gold pin", "grey stone", "ivory comb",
    "jade bracelet", "khaki folder", "lace handkerchief", "lime brush", "maple tray",
    "navy sock", "oak spoon", "olive bottle", "pearl button", "pink eraser",
    "plaid blanket", "quartz crystal", "rose ribbon", "ruby marble", "rusty nail",
    "sage cushion", "silk tie", "slate tile", "steel scissors", "tan satchel",
]

V4_LOCATION_PREP = [
    ("wooden drawer", "in"), ("blue bag", "in"), ("woven basket", "in"),
    ("coat pocket", "in"), ("tin cupboard", "in"), ("school locker", "in"),
    ("garden shed", "in"), ("bottom crate", "in"), ("canvas tote", "in"),
    ("cardboard box", "in"), ("tool chest", "in"), ("cedar trunk", "in"),
    ("travel case", "in"), ("pantry bin", "in"), ("desk tray", "in"),
    ("fabric bin", "in"), ("picnic hamper", "in"), ("glass cabinet", "in"),
    ("kitchen table", "on"), ("top shelf", "on"), ("hallway bench", "on"),
    ("study desk", "on"), ("front porch", "on"), ("window sill", "on"),
    ("stone counter", "on"), ("wooden chair", "on"), ("corner stool", "on"),
    ("balcony rail", "on"), ("coffee table", "on"), ("bookshelf ledge", "on"),
    ("entry mat", "on"), ("kitchen island", "on"), ("sideboard", "on"),
    ("garden wall", "on"), ("workbench", "on"), ("bedside stand", "on"),
]

V4_STATES_PAIRS = [
    ("open", "closed", "wooden gate"), ("clean", "muddy", "pair of boots"),
    ("full", "empty", "water pitcher"), ("dry", "wet", "cotton shirt"),
    ("locked", "unlocked", "storage trunk"), ("warm", "cold", "pot of tea"),
    ("bright", "dark", "porch lamp"), ("smooth", "rough", "wooden plank"),
    ("sharp", "dull", "garden shears"), ("fresh", "stale", "loaf of bread"),
    ("neat", "messy", "study table"), ("tight", "loose", "bicycle chain"),
    ("folded", "crumpled", "linen sheet"), ("quiet", "noisy", "wall fan"),
    ("lit", "unlit", "camp lantern"), ("charged", "empty", "backup battery"),
    ("ripe", "unripe", "green mango"), ("calm", "rough", "village pond"),
    ("charged", "drained", "radio pack"), ("straight", "bent", "wire hanger"),
    ("soft", "hard", "clay block"), ("clear", "cloudy", "glass tank"),
    ("sweet", "sour", "berry jam"), ("heavy", "light", "wooden crate"),
]

V4_COUNT_ITEMS = [
    "apples", "pencils", "marbles", "stickers", "books", "mangoes",
    "shells", "beads", "cards", "oranges", "coins", "notebooks",
    "pebbles", "buttons", "stamps", "tickets", "markers", "cherries",
    "walnuts", "ribbons", "tiles", "blocks", "seeds", "acorns",
    "pears", "plums", "berries", "grapes", "biscuits", "cups",
    "plates", "spoons", "forks", "napkins", "crayons", "erasers",
    "folders", "rulers", "brushes", "bottles", "lemons", "peaches",
    "dates", "almonds", "cashews", "beans", "spools", "screws",
    "bolts", "washers", "clips", "pins", "envelopes", "candles",
    "matches", "chalks", "sponges", "towels", "magnets", "keys",
]

V4_ACTIVITIES = [
    "walked to the market", "read a chapter", "watered the plants",
    "packed a bag", "cooked rice", "swept the courtyard",
    "fixed the bicycle", "washed the dishes", "sketched a bird",
    "fed the cat", "wrote a letter", "folded the laundry",
    "cleaned the window", "tuned the guitar", "sorted the mail",
    "checked the map", "boiled some milk", "trimmed the hedge",
    "painted a chair", "organized the shelf", "baked flat bread",
    "polished the shoes", "stitched a button", "dusted the desk",
    "mopped the kitchen", "charged the torch", "sharpened pencils",
    "planted basil seeds", "counted the coins", "repaired the latch",
]

V4_SMALL_NUM_WORDS = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
    6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
    11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen",
    16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty",
}


def _is_in_mul_extrap(a: int, b: int) -> bool:
    """True if (a, b) or (b, a) lies inside arith_v2 mul_extrap (36..55 x 13..25)."""
    return (36 <= a <= 55 and 13 <= b <= 25) or (36 <= b <= 55 and 13 <= a <= 25)


def _is_in_add_extrap(a: int, b: int) -> bool:
    """True if both operands lie inside arith_v2 add_extrap (150..599 x 150..599)."""
    return 150 <= a <= 599 and 150 <= b <= 599


def _safe_mul_operands(rng: random.Random) -> tuple[int, int]:
    """Sample multiplication operands strictly disjoint from arith_v2 mul_extrap (36..55 x 13..25)."""
    for _ in range(50):
        r = rng.random()
        if r < 0.40:
            a, b = rng.randint(2, 35), rng.randint(2, 35)
        elif r < 0.60:
            a, b = rng.randint(36, 99), rng.randint(2, 12)
            if rng.random() < 0.5:
                a, b = b, a
        elif r < 0.85:
            a, b = rng.randint(56, 99), rng.randint(13, 35)
            if rng.random() < 0.5:
                a, b = b, a
        else:
            a, b = rng.randint(2, 35), rng.randint(36, 99)
            if rng.random() < 0.5:
                a, b = b, a
        if not _is_in_mul_extrap(a, b):
            return a, b
    return rng.randint(2, 35), rng.randint(2, 35)


def _safe_div_operands(rng: random.Random) -> tuple[int, int, int]:
    """Sample exact (dividend, divisor, quotient) strictly disjoint from arith_v2 mul_extrap.

    Covers both in-range divisors (2..28) and wider exact divisions (up to q<=300, b<=99)
    so fresh non-consumed bare & direct divisions are plentiful without leaking into eval.
    """
    for _ in range(50):
        r = rng.random()
        if r < 0.25:
            q, b = rng.randint(2, 120), rng.randint(2, 28)
        elif r < 0.60:
            q, b = rng.randint(121, 300), rng.randint(2, 28)
        elif r < 0.85:
            q, b = rng.randint(2, 200), rng.randint(29, 49)
        else:
            q, b = rng.randint(2, 99), rng.randint(50, 99)
        if not _is_in_mul_extrap(q, b):
            return q * b, b, q
    q, b = rng.randint(121, 300), rng.randint(2, 28)
    return q * b, b, q


def _safe_sub_operands(rng: random.Random, *, allow_wider: bool = False) -> tuple[int, int, int]:
    """Sample (hi, lo, diff) keeping canonical add-family disjoint from add_extrap."""
    for _ in range(50):
        if allow_wider and rng.random() < 0.65:
            hi = rng.randint(150, 499)
            lo = rng.randint(1, min(149, hi - 1))
        else:
            a, b = rng.randint(1, 149), rng.randint(1, 149)
            if a == b:
                continue
            hi, lo = (a, b) if a > b else (b, a)
        diff = hi - lo
        if not _is_in_add_extrap(diff, lo):
            return hi, lo, diff
    a, b = rng.randint(2, 149), rng.randint(1, 148)
    if a == b:
        a += 1
    hi, lo = (a, b) if a > b else (b, a)
    return hi, lo, hi - lo


def _safe_add_operands(rng: random.Random, *, allow_wider: bool = False) -> tuple[int, int, int]:
    """Sample (a, b, s) keeping add operands disjoint from add_extrap (150..599 x 150..599)."""
    if allow_wider and rng.random() < 0.55:
        a, b = rng.randint(1, 149), rng.randint(150, 299)
        if rng.random() < 0.5:
            a, b = b, a
        return a, b, a + b
    a, b = rng.randint(1, 149), rng.randint(1, 149)
    return a, b, a + b


def _format_direct_binary_v4(rng: random.Random, op_key: str, a: int, b: int, ans: int) -> tuple[str, str]:
    """Bare equations & clean instructions ending strictly in integer (NO `= ? Answer:`)."""
    if op_key == "add":
        forms = [
            ("direct_add_eq", f"{a} + {b} = {ans}"),
            ("direct_add_eq", f"{a} + {b} = {ans}"),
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
            ("direct_add_expr", f"Result of {a} + {b} is {ans}"),
            ("direct_add_give", f"Give the exact sum: {a} + {b} -> {ans}"),
        ]
    elif op_key == "sub":
        forms = [
            ("direct_sub_eq", f"{a} - {b} = {ans}"),
            ("direct_sub_eq", f"{a} - {b} = {ans}"),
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
            ("direct_sub_expr", f"Result of {a} - {b} is {ans}"),
            ("direct_sub_give", f"Give the exact difference: {a} - {b} -> {ans}"),
        ]
    elif op_key == "mul":
        forms = [
            ("direct_mul_eq_s", f"{a} * {b} = {ans}"),
            ("direct_mul_eq_s", f"{a} * {b} = {ans}"),
            ("direct_mul_eq_x", f"{a} × {b} = {ans}"),
            ("direct_mul_what_s", f"What is {a} * {b}? Answer: {ans}"),
            ("direct_mul_what_x", f"What is {a} × {b}? Answer: {ans}"),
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
            ("direct_div_eq_s", f"{a} / {b} = {ans}"),
            ("direct_div_eq_d", f"{a} ÷ {b} = {ans}"),
            ("direct_div_what_s", f"What is {a} / {b}? Answer: {ans}"),
            ("direct_div_what_d", f"What is {a} ÷ {b}? Answer: {ans}"),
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


def _check_all_equations(text: str, reserved: set[FactKey]) -> bool:
    return not bool(reserved.intersection(extract_equations_from_text(text)))


def _worked_add_carry(a: int, b: int) -> tuple[str, tuple[FactKey, ...]]:
    s = a + b
    a1, a0 = divmod(a, 10)
    b1, b0 = divmod(b, 10)
    ones = a0 + b0
    carry, res_one = divmod(ones, 10)
    tens_sum = a1 + b1 + carry
    assert tens_sum * 10 + res_one == s
    used = [add_family_key(a, b), add_family_key(a0, b0)]
    if carry:
        used.append(add_family_key(a1 + b1, carry))
    if a1 > 0 and b1 > 0:
        used.append(add_family_key(a1, b1))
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


def _try_bare_eq(rng: random.Random, reserved: set[FactKey], op: str | None = None) -> SynthRecord | None:
    """Dedicated bare equation pool: `a op b = ans` (strictly integer + EOS, zero `= ?`)."""
    if op is None:
        op = rng.choice(("add", "sub", "mul", "div"))
    if op == "add":
        a, b, ans = _safe_add_operands(rng, allow_wider=True)
        fk = add_family_key(a, b)
        if fk in reserved:
            return None
        _verify_arithmetic_expr("add", a, b, ans)
        text = f"{a} + {b} = {ans}"
        return SynthRecord(text=text, family="bare_eq", split="train", verified_answer=str(ans), template_id="bare_add", used_families=(fk,))
    if op == "sub":
        hi, lo, ans = _safe_sub_operands(rng, allow_wider=True)
        fk = sub_family_key(hi, lo)
        if fk in reserved:
            return None
        _verify_arithmetic_expr("sub", hi, lo, ans)
        text = f"{hi} - {lo} = {ans}"
        return SynthRecord(text=text, family="bare_eq", split="train", verified_answer=str(ans), template_id="bare_sub", used_families=(fk,))
    if op == "mul":
        a, b = _safe_mul_operands(rng)
        ans = a * b
        fk = mul_family_key(a, b)
        if fk in reserved:
            return None
        _verify_arithmetic_expr("mul", a, b, ans)
        sym = "*" if rng.random() < 0.50 else "×"
        text = f"{a} {sym} {b} = {ans}"
        return SynthRecord(text=text, family="bare_eq", split="train", verified_answer=str(ans), template_id="bare_mul", used_families=(fk,))
    if op == "div":
        a, b, q = _safe_div_operands(rng)
        fk = div_family_key(a, b)
        if fk in reserved:
            return None
        _verify_arithmetic_expr("div", a, b, q)
        sym = "/" if rng.random() < 0.50 else "÷"
        text = f"{a} {sym} {b} = {q}"
        return SynthRecord(text=text, family="bare_eq", split="train", verified_answer=str(q), template_id="bare_div", used_families=(fk,))
    raise ValueError(f"Unknown bare_eq op: {op}")


def _try_add_sub_v4(rng: random.Random, reserved: set[FactKey], style: str, op: str | None = None) -> SynthRecord | None:
    is_add = (op == "add") if op in ("add", "sub") else (rng.random() < 0.50)
    use_direct = (style == "direct")
    if is_add:
        a, b, s = _safe_add_operands(rng, allow_wider=use_direct)
        fk = add_family_key(a, b)
        if fk in reserved:
            return None
        if use_direct:
            text, tid = _format_direct_binary_v4(rng, "add", a, b, s)
            used: tuple[FactKey, ...] = (fk,)
        else:
            mode = rng.choice(("carry", "split", "mental_round", "story", "verify"))
            if mode == "carry" and a >= 10 and b >= 10:
                text, used = _worked_add_carry(a, b)
                tid = "worked_add_carry"
            elif mode == "split" and a <= 99 and b <= 99:
                need = (10 - (a % 10)) % 10
                if need > 0 and b >= need:
                    mid, rem = a + need, b - need
                    used = (fk, add_family_key(a, need), add_family_key(mid, rem))
                    text = f"Worked example: {a} + {b}. Make ten: {a} + {need} = {mid}; then {mid} + {rem} = {s}."
                    tid = "worked_add_split"
                else:
                    used = (fk,)
                    text = f"Worked example: {a} + {b}. Add directly to get {s} (check: {s} - {b} = {a})."
                    tid = "worked_add_check"
            elif mode == "mental_round" and b >= 18 and b % 10 in (8, 9):
                up = ((b // 10) + 1) * 10
                diff = up - b
                mid = a + up
                used = (fk, add_family_key(a, up), sub_family_key(mid, diff))
                text = f"Worked example: {a} + {b}. Round {b} to {up}: {a} + {up} = {mid}, then {mid} - {diff} = {s}."
                tid = "worked_add_round"
            elif mode == "story":
                p1, p2 = rng.sample(V4_TRAIN_NAMES, 2)
                it = rng.choice(V4_COUNT_ITEMS)
                used = (fk,)
                text = f"Worked example: {p1} gathered {a} {it} and {p2} added {b}. Step-by-step: {a} + {b} = {s} {it}."
                tid = "worked_add_story"
            else:
                used = (fk,)
                text = f"Worked example: {a} + {b}. Step-by-step: {a} + {b} = {s} (check: {s} - {a} = {b})."
                tid = "worked_add_verify"
        if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
            return None
        _verify_arithmetic_expr("add", a, b, s)
        _verify_clean_text(text)
        return SynthRecord(text=text, family="add_sub", split="train", verified_answer=str(s), template_id=tid, used_families=used)

    hi, lo, diff = _safe_sub_operands(rng, allow_wider=use_direct)
    fk = sub_family_key(hi, lo)
    if fk in reserved:
        return None
    if use_direct:
        text, tid = _format_direct_binary_v4(rng, "sub", hi, lo, diff)
        used = (fk,)
    else:
        mode = rng.choice(("borrow", "check", "count_up", "story"))
        if mode == "borrow" and hi >= 10 and lo >= 10:
            text, used = _worked_sub_borrow(hi, lo)
            tid = "worked_sub_borrow"
        elif mode == "count_up" and diff <= 40:
            jump = ((lo // 10) + 1) * 10
            if lo < jump < hi:
                d1, d2 = jump - lo, hi - jump
                used = (fk, sub_family_key(jump, lo), sub_family_key(hi, jump), add_family_key(d1, d2))
                text = f"Worked example: {hi} - {lo}. Count up: {lo} to {jump} is {d1}; {jump} to {hi} is {d2}; total {d1} + {d2} = {diff}."
                tid = "worked_sub_countup"
            else:
                used = (fk,)
                text = f"Worked example: {hi} - {lo}. Step-by-step: {hi} - {lo} = {diff} (check: {diff} + {lo} = {hi})."
                tid = "worked_sub_check"
        elif mode == "story":
            p = rng.choice(V4_TRAIN_NAMES)
            it = rng.choice(V4_COUNT_ITEMS)
            used = (fk,)
            text = f"Worked example: {p} started with {hi} {it} and gave away {lo}. Step-by-step: {hi} - {lo} = {diff} {it}."
            tid = "worked_sub_story"
        else:
            used = (fk,)
            text = f"Worked example: {hi} - {lo}. Step-by-step: {hi} - {lo} = {diff} (check: {diff} + {lo} = {hi})."
            tid = "worked_sub_check"
    if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
        return None
    _verify_arithmetic_expr("sub", hi, lo, diff)
    _verify_clean_text(text)
    return SynthRecord(text=text, family="add_sub", split="train", verified_answer=str(diff), template_id=tid, used_families=used)


def _try_mul_div_v4(rng: random.Random, reserved: set[FactKey], style: str, op: str | None = None) -> SynthRecord | None:
    use_direct = (style == "direct")
    is_mul = (op == "mul") if op in ("mul", "div") else (rng.random() < 0.50)
    if is_mul:
        a, b = _safe_mul_operands(rng)
        ans = a * b
        fk = mul_family_key(a, b)
        if fk in reserved:
            return None
        if use_direct:
            text, tid = _format_direct_binary_v4(rng, "mul", a, b, ans)
            used: tuple[FactKey, ...] = (fk,)
        else:
            if a >= 11 and b <= 12 and rng.random() < 0.65:
                a1, a0 = divmod(a, 10)
                p1, p0 = a1 * 10 * b, a0 * b
                if p1 >= 1 and p0 >= 1:
                    used = (fk, add_family_key(p1, p0))
                    text = f"Worked example: {a} * {b}. Split: ({a1 * 10} * {b}) + ({a0} * {b}) = {p1} + {p0} = {ans}."
                    tid = "worked_mul_distrib"
                else:
                    used = (fk,)
                    text = f"Worked example: {a} * {b}. {a} groups of {b} gives {ans}."
                    tid = "worked_mul_groups"
            elif b >= 11 and a >= 11 and a <= 35 and b <= 35:
                b1, b0 = divmod(b, 10)
                p1, p0 = a * (b1 * 10), a * b0
                used = (fk, add_family_key(p1, p0))
                text = f"Worked example: {a} * {b}. Partial products: {a} * {b1 * 10} = {p1} and {a} * {b0} = {p0}; {p1} + {p0} = {ans}."
                tid = "worked_mul_partial"
            else:
                p = rng.choice(V4_TRAIN_NAMES)
                it = rng.choice(V4_COUNT_ITEMS)
                used = (fk,)
                text = f"Worked example: {p} arranges {a} rows with {b} {it} each. Step-by-step: {a} * {b} = {ans} {it}."
                tid = "worked_mul_array"
        if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
            return None
        _verify_arithmetic_expr("mul", a, b, ans)
        _verify_clean_text(text)
        return SynthRecord(text=text, family="mul_div", split="train", verified_answer=str(ans), template_id=tid, used_families=used)

    # Division: exact or remainder!
    if use_direct or rng.random() < 0.72:
        a, b, q = _safe_div_operands(rng)
        fk = div_family_key(a, b)
        if fk in reserved:
            return None
        _verify_arithmetic_expr("div", a, b, q)
        if use_direct:
            text, tid = _format_direct_binary_v4(rng, "div", a, b, q)
        else:
            if rng.random() < 0.5:
                text = f"Worked example: {a} / {b}. Step-by-step: {q} * {b} = {a}, so {a} / {b} = {q}."
                tid = "worked_div_check"
            else:
                p = rng.choice(V4_TRAIN_NAMES)
                it = rng.choice(V4_COUNT_ITEMS)
                text = f"Worked example: {p} shares {a} {it} equally among {b} bags. Step-by-step: {a} / {b} = {q} per bag."
                tid = "worked_div_share"
        if not _check_all_equations(text, reserved):
            return None
        _verify_clean_text(text)
        return SynthRecord(text=text, family="mul_div", split="train", verified_answer=str(q), template_id=tid, used_families=(fk,))

    # Division with remainder (worked)
    b = rng.randint(3, 25)
    q = rng.randint(2, 60)
    rem = rng.randint(1, b - 1)
    a = q * b + rem
    prod = q * b
    assert a == prod + rem and 0 < rem < b
    fk_m = mul_family_key(q, b)
    fk_s = sub_family_key(a, prod)
    if fk_m in reserved or fk_s in reserved:
        return None
    text = (
        f"Worked example: Divide {a} by {b} with remainder. "
        f"Step-by-step: {q} * {b} = {prod}, remainder {a} - {prod} = {rem}. Answer: {q} R {rem}."
    )
    if not _check_all_equations(text, reserved):
        return None
    _verify_clean_text(text)
    return SynthRecord(text=text, family="mul_div", split="train", verified_answer=f"{q} R {rem}", template_id="worked_div_rem", used_families=(fk_m, fk_s))


def _try_multistep_ops(rng: random.Random, reserved: set[FactKey]) -> SynthRecord | None:
    """3-operand expressions & order of operations (programmatically verified!)."""
    kind = rng.choice(("a_add_b_sub_c", "a_mul_b_add_c", "a_mul_b_sub_c", "paren_add_mul", "paren_sub_mul", "a_add_b_mul_c"))
    if kind == "a_add_b_sub_c":
        a, b = rng.randint(5, 140), rng.randint(5, 140)
        mid = a + b
        c = rng.randint(2, mid - 1)
        ans = mid - c
        text = f"Worked example: ({a} + {b}) - {c}. Step-by-step: {a} + {b} = {mid}; then {mid} - {c} = {ans}."
        used = (add_family_key(a, b), sub_family_key(mid, c))
    elif kind == "a_mul_b_add_c":
        a, b = rng.randint(2, 24), rng.randint(2, 20)
        mid = a * b
        c = rng.randint(1, 99)
        ans = mid + c
        text = f"Worked example: {a} * {b} + {c}. Multiply first: {a} * {b} = {mid}; then {mid} + {c} = {ans}."
        used = (mul_family_key(a, b), add_family_key(mid, c))
    elif kind == "a_mul_b_sub_c":
        a, b = rng.randint(3, 24), rng.randint(3, 20)
        mid = a * b
        c = rng.randint(1, mid - 1)
        ans = mid - c
        text = f"Worked example: {a} * {b} - {c}. Multiply first: {a} * {b} = {mid}; then {mid} - {c} = {ans}."
        used = (mul_family_key(a, b), sub_family_key(mid, c))
    elif kind == "paren_add_mul":
        a, b = rng.randint(2, 30), rng.randint(2, 30)
        c = rng.randint(2, 12)
        mid = a + b
        ans = mid * c
        text = f"Worked example: ({a} + {b}) * {c}. Inside parentheses: {a} + {b} = {mid}; then {mid} * {c} = {ans}."
        used = (add_family_key(a, b), mul_family_key(mid, c))
    elif kind == "paren_sub_mul":
        hi = rng.randint(6, 50)
        lo = rng.randint(1, hi - 2)
        c = rng.randint(2, 12)
        mid = hi - lo
        ans = mid * c
        text = f"Worked example: ({hi} - {lo}) * {c}. Inside parentheses: {hi} - {lo} = {mid}; then {mid} * {c} = {ans}."
        used = (sub_family_key(hi, lo), mul_family_key(mid, c))
    else:
        a = rng.randint(1, 99)
        b, c = rng.randint(2, 20), rng.randint(2, 18)
        mid = b * c
        ans = a + mid
        text = f"Worked example: {a} + {b} * {c}. Multiply first: {b} * {c} = {mid}; then {a} + {mid} = {ans}."
        used = (mul_family_key(b, c), add_family_key(a, mid))
    if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
        return None
    _verify_clean_text(text)
    return SynthRecord(text=text, family="multistep_ops", split="train", verified_answer=str(ans), template_id=f"worked_{kind}", used_families=used)


def _try_frac_pct_numtheory(rng: random.Random, reserved: set[FactKey]) -> SynthRecord | None:
    """Fractions, percentages, linear algebra, GCD/LCM, geometry, rate*time."""
    kind = rng.choice(("frac_simp", "pct_of", "linear2", "gcd_lcm", "rect_geom", "rate_time", "rounding", "place_val"))
    if kind == "frac_simp":
        g = rng.randint(2, 15)
        n = rng.randint(1, 18)
        d = rng.randint(n + 1, 25)
        if math.gcd(n, d) != 1:
            return None
        num, den = n * g, d * g
        assert num // g == n and den // g == d
        text = f"Worked example: Simplify the fraction {num}/{den}. Step-by-step: gcd({num}, {den}) = {g}; divide both by {g} to get {n}/{d}."
        used = (div_family_key(num, g), div_family_key(den, g))
        ans = f"{n}/{d}"
    elif kind == "pct_of":
        pct = rng.choice((5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80, 90))
        step = 100 // math.gcd(100, pct)
        k = rng.randint(2, 40)
        base = step * k
        ans_i = (base * pct) // 100
        assert ans_i * 100 == base * pct
        text = f"Worked example: What is {pct}% of {base}? Step-by-step: {pct}/100 of {base} = ({base} * {pct}) / 100 = {ans_i}."
        used = ()
        ans = str(ans_i)
    elif kind == "linear2":
        a = rng.randint(2, 12)
        x = rng.randint(2, 30)
        b = rng.randint(1, 45)
        if rng.random() < 0.5:
            c = a * x + b
            mid = c - b
            assert mid == a * x
            text = f"Worked example: Solve {a}x + {b} = {c}. Step-by-step: subtract {b} to get {a}x = {mid}; divide by {a} to get x = {x}."
            used = (sub_family_key(c, b), div_family_key(mid, a))
        else:
            c = a * x - b
            if c <= 0:
                return None
            mid = c + b
            assert mid == a * x
            text = f"Worked example: Solve {a}x - {b} = {c}. Step-by-step: add {b} to get {a}x = {mid}; divide by {a} to get x = {x}."
            used = (add_family_key(c, b), div_family_key(mid, a))
        ans = str(x)
    elif kind == "gcd_lcm":
        a = rng.randint(4, 72)
        b = rng.randint(4, 72)
        if a == b:
            return None
        g = math.gcd(a, b)
        l = (a * b) // g
        if rng.random() < 0.5:
            text = f"Worked example: Find the greatest common divisor of {a} and {b}. Step-by-step: gcd({a}, {b}) = {g}."
            ans = str(g)
        else:
            text = f"Worked example: Find the least common multiple of {a} and {b}. Step-by-step: gcd({a}, {b}) = {g}; lcm = ({a} * {b}) / {g} = {l}."
            ans = str(l)
        used = ()
    elif kind == "rect_geom":
        w = rng.randint(2, 45)
        h = rng.randint(2, 45)
        if w == h:
            return None
        if rng.random() < 0.5:
            area = w * h
            text = f"Worked example: A rectangle has length {w} cm and width {h} cm. Area: {w} * {h} = {area} sq cm."
            used = (mul_family_key(w, h),)
            ans = str(area)
        else:
            per = 2 * (w + h)
            s = w + h
            text = f"Worked example: A rectangle has length {w} m and width {h} m. Perimeter: 2 * ({w} + {h}) = 2 * {s} = {per} m."
            used = (add_family_key(w, h), mul_family_key(2, s))
            ans = str(per)
    elif kind == "rate_time":
        speed = rng.randint(10, 95)
        hours = rng.randint(2, 12)
        dist = speed * hours
        unit = rng.choice(("km", "miles"))
        text = f"Worked example: A train travels at {speed} {unit} per hour for {hours} hours. Distance: {speed} * {hours} = {dist} {unit}."
        used = (mul_family_key(speed, hours),)
        ans = str(dist)
    elif kind == "rounding":
        n = rng.randint(11, 998)
        place = rng.choice((10, 100))
        rounded = ((n + place // 2) // place) * place
        text = f"Worked example: Round {n} to the nearest {place}. Step-by-step: {n} rounds to {rounded}."
        used = ()
        ans = str(rounded)
    else:
        n = rng.randint(100, 9999)
        th, rem = divmod(n, 1000)
        hu, rem = divmod(rem, 100)
        te, on = divmod(rem, 10)
        assert th * 1000 + hu * 100 + te * 10 + on == n
        text = f"Worked example: Expanded form of {n}. Step-by-step: {th * 1000} + {hu * 100} + {te * 10} + {on} = {n}."
        used = ()
        ans = f"{th*1000}+{hu*100}+{te*10}+{on}"

    if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
        return None
    _verify_clean_text(text)
    return SynthRecord(text=text, family="frac_pct_nt", split="train", verified_answer=ans, template_id=f"worked_{kind}", used_families=used)


def _try_order_missing_v4(rng: random.Random, reserved: set[FactKey], style: str) -> SynthRecord | None:
    use_direct = (style == "direct")
    if use_direct:
        kind = rng.choice(("missing_add", "missing_sub", "missing_mul", "seq_add", "seq_mul", "compare"))
        if kind == "missing_add":
            a, x = rng.randint(1, 149), rng.randint(1, 149)
            s = a + x
            fk = add_family_key(a, x)
            if fk in reserved:
                return None
            text = rng.choice((
                f"Find the missing number: {a} + ? = {s}. Answer: {x}",
                f"Solve for ?: {a} + ? = {s}. Answer: {x}",
                f"Fill in the blank: ? + {a} = {s}. Answer: {x}",
            ))
            used: tuple[FactKey, ...] = (fk,)
            ans = str(x)
        elif kind == "missing_sub":
            hi = rng.randint(2, 149)
            x = rng.randint(1, hi - 1)
            res = hi - x
            fk = sub_family_key(hi, x)
            if fk in reserved:
                return None
            text = rng.choice((
                f"Find the missing number: {hi} - ? = {res}. Answer: {x}",
                f"Solve for ?: {hi} - ? = {res}. Answer: {x}",
            ))
            used = (fk,)
            ans = str(x)
        elif kind == "missing_mul":
            a, x = _safe_mul_operands(rng)
            p = a * x
            fk = mul_family_key(a, x)
            if fk in reserved:
                return None
            text = rng.choice((
                f"Find the missing factor: {a} * ? = {p}. Answer: {x}",
                f"What number times {a} equals {p}? Answer: {x}",
            ))
            used = (fk,)
            ans = str(x)
        elif kind == "seq_add":
            start, step = rng.randint(1, 400), rng.randint(2, 30)
            seq = [start + i * step for i in range(5)]
            used = tuple(add_family_key(seq[i], step) for i in range(4))
            text = f"Next term adding {step} to {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}: {seq[4]}"
            ans = str(seq[4])
        elif kind == "seq_mul":
            start = rng.randint(1, 9)
            ratio = rng.randint(2, 4)
            seq = [start * (ratio ** i) for i in range(5)]
            used = tuple(mul_family_key(seq[i], ratio) for i in range(4))
            text = f"Next term multiplying by {ratio}: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]} -> {seq[4]}"
            ans = str(seq[4])
        else:
            a, b = rng.randint(1, 999), rng.randint(1, 999)
            if a == b:
                return None
            ans_n = max(a, b) if rng.random() < 0.5 else min(a, b)
            adj = "larger" if ans_n == max(a, b) else "smaller"
            text = f"Which number is {adj}, {a} or {b}? Answer: {ans_n}"
            used = ()
            ans = str(ans_n)
    else:
        kind = rng.choice(("sort4", "sort5", "compare", "seq_fib", "missing_add", "missing_mul"))
        if kind in ("sort4", "sort5"):
            k = 4 if kind == "sort4" else 5
            vals = rng.sample(range(1, 999), k)
            sv = sorted(vals)
            text = f"Worked example: Sort smallest to largest: {', '.join(map(str, vals))}. Step-by-step: {', '.join(map(str, sv))}."
            used = ()
            ans = ",".join(map(str, sv))
        elif kind == "compare":
            a, b = rng.randint(1, 999), rng.randint(1, 999)
            if a == b:
                return None
            sym = ">" if a > b else "<"
            word = "greater" if a > b else "less"
            text = f"Worked example: Compare {a} and {b}. Step-by-step: {a} {sym} {b} ({a} is {word} than {b})."
            used = ()
            ans = sym
        elif kind == "seq_fib":
            s0, s1 = rng.randint(1, 15), rng.randint(1, 15)
            seq = [s0, s1]
            for _ in range(4):
                seq.append(seq[-1] + seq[-2])
            used = tuple(add_family_key(seq[i], seq[i + 1]) for i in range(4))
            text = f"Worked example: Each term is the sum of the two before it: {seq[0]}, {seq[1]}, {seq[2]}, {seq[3]}, {seq[4]}. Next: {seq[4]} + {seq[3]} = {seq[5]}."
            ans = str(seq[5])
        elif kind == "missing_add":
            a, x = rng.randint(1, 149), rng.randint(1, 149)
            s = a + x
            used = (add_family_key(a, x),)
            text = f"Worked example: {a} + ? = {s}. Step-by-step: ? = {s} - {a} = {x}."
            ans = str(x)
        else:
            a, x = _safe_mul_operands(rng)
            p = a * x
            used = (mul_family_key(a, x),)
            text = f"Worked example: {a} * ? = {p}. Step-by-step: ? = {p} / {a} = {x}."
            ans = str(x)

    if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
        return None
    _verify_clean_text(text)
    return SynthRecord(text=text, family="order_missing", split="train", verified_answer=ans, template_id=f"{style}_{kind}", used_families=used)


def _try_money_time_units_v4(rng: random.Random, reserved: set[FactKey]) -> SynthRecord | None:
    r = rng.random()
    if r < 0.35:
        p1, p2 = rng.randint(50, 9999), rng.randint(50, 9999)
        total = p1 + p2
        paid = (total // 500 + 1) * 500
        change = paid - total
        assert change >= 0 and total + change == paid
        fmt = lambda p: f"₹{p // 100}.{p % 100:02d}"
        text = f"Worked example: Items cost {fmt(p1)} and {fmt(p2)}. Together: {fmt(total)}. Paying {fmt(paid)} gives {fmt(change)} change."
        used: tuple[FactKey, ...] = (add_family_key(p1, p2), sub_family_key(paid, total))
        ans, tid = fmt(change), "worked_money"
    elif r < 0.70:
        sh, sm = rng.randint(0, 23), rng.randint(0, 59)
        dur = rng.randint(5, 355)
        end_min = sh * 60 + sm + dur
        days, rem = divmod(end_min, 1440)
        eh, em = divmod(rem, 60)
        assert 0 <= eh < 24 and 0 <= em < 60
        end_p = f"{eh}:{em:02d}" if days == 0 else (f"{eh}:{em:02d} the following day" if days == 1 else f"{eh}:{em:02d} after {days} days")
        text = f"Worked example: A trip starts at {sh}:{sm:02d} and takes {dur} minutes. Step-by-step: it ends at {end_p}."
        used = (add_family_key(sh * 60 + sm, dur),)
        ans, tid = end_p, "worked_time"
    elif r < 0.80:
        cm = rng.randint(101, 9999)
        mi, rem = divmod(cm, 100)
        used = (mul_family_key(mi, 100),) if mi >= 2 else ()
        text = f"Worked example: Convert {cm} cm to meters. Step-by-step: {cm} cm = {mi}.{rem:02d} m."
        ans, tid = f"{mi}.{rem:02d} m", "worked_cm_m"
    elif r < 0.90:
        g = rng.randint(1001, 9999)
        ki, rem = divmod(g, 1000)
        used = (mul_family_key(ki, 1000),) if ki >= 2 else ()
        text = f"Worked example: Convert {g} g to kilograms. Step-by-step: {g} g = {ki}.{rem:03d} kg."
        ans, tid = f"{ki}.{rem:03d} kg", "worked_g_kg"
    else:
        ml = rng.randint(1001, 9999)
        li, rem = divmod(ml, 1000)
        used = (mul_family_key(li, 1000),) if li >= 2 else ()
        text = f"Worked example: Convert {ml} mL to liters. Step-by-step: {ml} mL = {li}.{rem:03d} L."
        ans, tid = f"{li}.{rem:03d} L", "worked_ml_l"
    if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
        return None
    _verify_clean_text(text)
    return SynthRecord(text=text, family="money_time_units", split="train", verified_answer=ans, template_id=tid, used_families=used)


def _try_word_problem_v4(rng: random.Random, reserved: set[FactKey], style: str) -> SynthRecord | None:
    use_direct = (style == "direct")
    p1, p2 = rng.sample(V4_TRAIN_NAMES, 2)
    item = rng.choice(V4_COUNT_ITEMS)
    kind = rng.choice(("gain", "lose", "packs", "share", "twostep_add_sub", "twostep_mul_add"))
    if kind == "gain":
        a, b = rng.randint(3, 95), rng.randint(2, 85)
        ans = a + b
        used: tuple[FactKey, ...] = (add_family_key(a, b),)
        text = (
            f"Question: {p1} has {a} {item}. {p2} gives {p1} {b} more. How many {item} in total? Answer: {ans}"
            if use_direct
            else f"Worked example: {p1} has {a} {item}. {p2} gives {p1} {b} more. Step-by-step: {a} + {b} = {ans} {item}."
        )
    elif kind == "lose":
        a = rng.randint(12, 145)
        b = rng.randint(2, a - 1)
        ans = a - b
        used = (sub_family_key(a, b),)
        text = (
            f"Question: {p1} had {a} {item} and gave {b} to {p2}. How many {item} remain? Answer: {ans}"
            if use_direct
            else f"Worked example: {p1} had {a} {item} and gave {b} to {p2}. Step-by-step: {a} - {b} = {ans} {item}."
        )
    elif kind == "packs":
        each, packs = rng.randint(2, 24), rng.randint(2, 18)
        ans = each * packs
        used = (mul_family_key(each, packs),)
        text = (
            f"Question: {p1} packed {packs} boxes with {each} {item} each. How many {item} altogether? Answer: {ans}"
            if use_direct
            else f"Worked example: {p1} packed {packs} boxes with {each} {item} each. Step-by-step: {packs} * {each} = {ans} {item}."
        )
    elif kind == "share":
        each, groups = rng.randint(2, 28), rng.randint(2, 18)
        total = each * groups
        ans = each
        used = (div_family_key(total, groups),)
        text = (
            f"Question: {p1} divides {total} {item} equally among {groups} friends. How many {item} each? Answer: {ans}"
            if use_direct
            else f"Worked example: {p1} divides {total} {item} equally among {groups} friends. Step-by-step: {total} / {groups} = {ans} {item}."
        )
    elif kind == "twostep_add_sub":
        a, b = rng.randint(8, 90), rng.randint(5, 70)
        mid = a + b
        c = rng.randint(2, mid - 1)
        ans = mid - c
        used = (add_family_key(a, b), sub_family_key(mid, c))
        text = (
            f"Question: {p1} had {a} {item}, got {b} from {p2}, and lost {c}. How many {item} are left? Answer: {ans}"
            if use_direct
            else f"Worked example: {p1} had {a} {item}, got {b} more, then lost {c}. Step-by-step: {a} + {b} = {mid}; {mid} - {c} = {ans} {item}."
        )
    else:
        packs, each, extra = rng.randint(2, 16), rng.randint(2, 16), rng.randint(1, 35)
        mid = packs * each
        ans = mid + extra
        used = (mul_family_key(packs, each), add_family_key(mid, extra))
        text = (
            f"Question: {p1} has {packs} bags of {each} {item} plus {extra} loose {item}. Total {item}? Answer: {ans}"
            if use_direct
            else f"Worked example: {p1} has {packs} bags of {each} {item} plus {extra} loose. Step-by-step: {packs} * {each} = {mid}; {mid} + {extra} = {ans} {item}."
        )
    if _is_blocked(used, reserved) or not _check_all_equations(text, reserved):
        return None
    _verify_clean_text(text)
    return SynthRecord(text=text, family="word_problem", split="train", verified_answer=str(ans), template_id=f"{style}_{kind}", used_families=used)


def generate_math_record_v4(
    rng: random.Random,
    family: str,
    reserved_families: set[FactKey],
    style: str = "direct",
) -> SynthRecord:
    for _ in range(300):
        if family == "bare_eq":
            rec = _try_bare_eq(rng, reserved_families)
        elif family in ("bare_add", "bare_sub", "bare_mul", "bare_div"):
            rec = _try_bare_eq(rng, reserved_families, op=family.split("_", 1)[1])
        elif family == "add_sub":
            rec = _try_add_sub_v4(rng, reserved_families, style)
        elif family in ("add", "sub"):
            rec = _try_add_sub_v4(rng, reserved_families, style, op=family)
        elif family == "mul_div":
            rec = _try_mul_div_v4(rng, reserved_families, style)
        elif family in ("mul", "div"):
            rec = _try_mul_div_v4(rng, reserved_families, style, op=family)
        elif family == "order_missing":
            rec = _try_order_missing_v4(rng, reserved_families, style)
        elif family == "money_time_units":
            rec = _try_money_time_units_v4(rng, reserved_families)
        elif family == "word_problem":
            rec = _try_word_problem_v4(rng, reserved_families, style)
        elif family == "multistep_ops":
            rec = _try_multistep_ops(rng, reserved_families)
        elif family == "frac_pct_nt":
            rec = _try_frac_pct_numtheory(rng, reserved_families)
        else:
            raise ValueError(f"Unknown V4 math family: {family}")
        if rec is not None:
            return rec
    raise RuntimeError(f"Exhausted bounded attempts for V4 math {family}/{style}")


def generate_grounded_qa_pair_v4(
    rng: random.Random,
    pair_idx: int = 0,
) -> list[SynthRecord]:
    """Balanced counterfactual QA pairs with expanded pools & varied natural phrasings."""
    kind = rng.choice(("location", "possession", "state", "time", "comparison"))
    pk = f"v4:{kind}:{pair_idx}"
    out: list[SynthRecord] = []

    if kind == "location":
        person = rng.choice(V4_TRAIN_NAMES)
        obj = rng.choice(V4_OBJECTS)
        (l1, p1), (l2, p2) = rng.sample(V4_LOCATION_PREP, 2)
        tpl = rng.choice(("qa_v1", "qa_v2", "qa_v3", "qa_v4", "nat_v1"))
        for (la, pa), (lb, pb) in (((l1, p1), (l2, p2)), ((l2, p2), (l1, p1))):
            if tpl == "qa_v1":
                text = f"{person} placed a {obj} {pa} the {la}. Later, {person} moved the {obj} to the {lb}. Question: Where is the {obj} now? Answer: {lb}."
            elif tpl == "qa_v2":
                text = f"At first, the {obj} rested {pa} the {la}. {person} picked it up and left it {pb} the {lb}. Question: Where can {person} find the {obj}? Answer: {pb.capitalize()} the {lb}."
            elif tpl == "qa_v3":
                text = f"{person} kept the {obj} {pa} the {la}, then shifted it {pb} the {lb}. Question: Where did the {obj} end up? Answer: It is {pb} the {lb}."
            elif tpl == "qa_v4":
                text = f"Earlier the {obj} sat {pa} the {la}. After tidying, {person} put it {pb} the {lb}. Question: Is the {obj} {pa} the {la} or {pb} the {lb} now? Answer: {pb.capitalize()} the {lb}."
            else:
                text = f"{person} first put a {obj} {pa} the {la}, then carried it {pb} the {lb}. Now the {obj} sits {pb} the {lb}."
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_location", split="train", verified_answer=lb, pair_key=pk, template_id=tpl))
        return out

    if kind == "possession":
        a, b, c = rng.sample(V4_TRAIN_NAMES, 3)
        obj = rng.choice(V4_OBJECTS)
        tpl = rng.choice(("qa_v1", "qa_v2", "qa_v3", "nat_v1"))
        for h1, h2 in ((b, c), (c, b)):
            if tpl == "qa_v1":
                text = f"{a} had a {obj}. {a} lent it to {h1}. Later, {h1} handed the {obj} to {h2}. Question: Who has the {obj} now? Answer: {h2}."
            elif tpl == "qa_v2":
                text = f"The {obj} started with {a}, went to {h1}, and finally reached {h2}. Question: Who holds the {obj} at the end? Answer: {h2}."
            elif tpl == "qa_v3":
                text = f"{a} passed a {obj} to {h1}, and {h1} gave it to {h2}. Question: Who ended up with the {obj}? Answer: {h2}."
            else:
                text = f"First {a} owned the {obj}, then {h1} borrowed it, and finally {h2} took it. Now {h2} has the {obj}."
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_possession", split="train", verified_answer=h2, pair_key=pk, template_id=tpl))
        return out

    if kind == "state":
        sa, sb, noun = rng.choice(V4_STATES_PAIRS)
        person = rng.choice(V4_TRAIN_NAMES)
        opt1, opt2 = (sa, sb) if rng.random() < 0.5 else (sb, sa)
        ask_now = rng.random() < 0.55
        tpl = rng.choice(("qa_v1", "qa_v2", "qa_v3"))
        for start_s, end_s in ((sa, sb), (sb, sa)):
            tgt = end_s if ask_now else start_s
            when_w = "now" if ask_now else "earlier"
            if tpl == "qa_v1":
                text = f"In the morning, the {noun} was {start_s}. In the afternoon, {person} made the {noun} {end_s}. Question: Is the {noun} {opt1} or {opt2} {when_w}? Answer: {tgt}."
            elif tpl == "qa_v2":
                text = f"Earlier, the {noun} felt {start_s}, but after {person} fixed it, it became {end_s}. Question: What was the state of the {noun} {when_w}? Answer: {tgt.capitalize()}."
            else:
                text = f"Before noon the {noun} stayed {start_s}. Later {person} turned it {end_s}. Question: Is it currently {opt1} or {opt2}? Answer: It is {end_s}."
                tgt = end_s
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_state", split="train", verified_answer=tgt, pair_key=pk, template_id=tpl))
        return out

    if kind == "time":
        person = rng.choice(V4_TRAIN_NAMES)
        a0, a1, a2, a3 = rng.sample(V4_ACTIVITIES, 4)
        q_pos = rng.choice(("last", "last", "first", "middle"))
        tpl = rng.choice(("qa_v1", "qa_v2", "qa_v3"))
        # For "middle", swap the middle event itself (a1 vs a3) so the counterfactual answer strictly changes.
        orders = ((a0, a1, a2), (a0, a3, a2)) if q_pos == "middle" else ((a0, a1, a2), (a2, a1, a0))
        for order in orders:
            tgt = order[2] if q_pos == "last" else (order[0] if q_pos == "first" else order[1])
            q_txt = (
                f"What did {person} do last?" if q_pos == "last"
                else (f"What did {person} do first?" if q_pos == "first" else f"What did {person} do second?")
            )
            if tpl == "qa_v1":
                text = f"First, {person} {order[0]}. Next, {person} {order[1]}. Finally, {person} {order[2]}. Question: {q_txt} Answer: {person} {tgt}."
            elif tpl == "qa_v2":
                text = f"{person} began when {person} {order[0]}, then {person} {order[1]}, and ended after {person} {order[2]}. Question: {q_txt} Answer: {person} {tgt}."
            else:
                text = f"Order of events for {person}: 1) {order[0]}; 2) {order[1]}; 3) {order[2]}. Question: {q_txt} Answer: {person} {tgt}."
            _verify_clean_text(text)
            out.append(SynthRecord(text=text, family="grounded_time", split="train", verified_answer=tgt, pair_key=pk, template_id=tpl))
        assert out[0].verified_answer != out[1].verified_answer, f"Time counterfactual answers identical: {out}"
        return out

    p1, p2 = rng.sample(V4_TRAIN_NAMES, 2)
    item = rng.choice(V4_COUNT_ITEMS)
    lo = rng.randint(2, 120)
    hi = lo + rng.randint(2, 60)
    ask_more = rng.random() < 0.50
    adj = rng.choice(("more", "the larger count of")) if ask_more else rng.choice(("fewer", "the smaller count of"))
    tpl = rng.choice(("qa_v1", "qa_v2", "qa_v3"))
    for n1, n2 in ((hi, lo), (lo, hi)):
        winner = (p1 if n1 > n2 else p2) if ask_more else (p1 if n1 < n2 else p2)
        if tpl == "qa_v1":
            text = f"{p1} collected {n1} {item}, and {p2} collected {n2} {item}. Question: Who has {adj} {item}? Answer: {winner}."
        elif tpl == "qa_v2":
            text = f"Count summary: {p1} has {n1} {item}; {p2} has {n2} {item}. Question: Who owns {adj} {item}? Answer: {winner}."
        else:
            sym = ">" if n1 > n2 else "<"
            text = f"Between {p1} ({n1} {item}) and {p2} ({n2} {item}), question: who has {adj} {item}? Answer: {winner} ({n1} {sym} {n2})."
        _verify_clean_text(text)
        out.append(SynthRecord(text=text, family="grounded_comparison", split="train", verified_answer=winner, pair_key=pk, template_id=tpl))
    return out
