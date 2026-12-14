"""Data generators for the 10 term-project tasks (one per last digit of the student ID).

Every task maps a source string to a target string. All tasks are character level.
`make_splits(task)` returns train / test_in (same length range as train) / test_long
(inputs longer than anything seen in training).
"""
import random

ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen"]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
ORD = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth",
       7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth",
       13: "thirteenth", 14: "fourteenth", 15: "fifteenth", 16: "sixteenth",
       17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
       30: "thirtieth"}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"]
LETTERS = "abcdefghijklmnopqrstuvwxyz"
WORDS = ("head layer token model query value train learn sample beam greedy vector "
         "matrix weight norm skip attention position decoder encoder output input word "
         "string theory school apple chair smile glass plant stone bread cloud dream "
         "music river light night world quick brown table sport").split()


def words_0_99(n):
    if n < 20:
        return ONES[n]
    t, o = divmod(n, 10)
    return TENS[t] + ("" if o == 0 else " " + ONES[o])


def words_0_9999(n):
    if n == 0:
        return "zero"
    parts = []
    th, r = divmod(n, 1000)
    h, r = divmod(r, 100)
    if th:
        parts.append(ONES[th] + " thousand")
    if h:
        parts.append(ONES[h] + " hundred")
    if r:
        parts.append(("and " if parts else "") + words_0_99(r))
    return " ".join(parts)


def ordinal(n):
    if n in ORD:
        return ORD[n]
    t, o = divmod(n, 10)
    return TENS[t] + " " + ORD[o]


def roman(n):
    vals = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
            (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, s in vals:
        while n >= v:
            out += s
            n -= v
    return out


def rand_word(rng, lo=3, hi=20):
    return "".join(rng.choice(LETTERS) for _ in range(rng.randint(lo, hi)))


def pig(w):
    if w[0] in "aeiou":
        return w + "way"
    i = 0
    while i < len(w) and w[i] not in "aeiou":
        i += 1
    return w[i:] + w[:i] + "ay"


def gen(task, rng):
    if task == 0:      # date words -> ISO date
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1900, 2099)
        return f"{ordinal(d)} of {MONTHS[m - 1]} {y}", f"{y}-{m:02d}-{d:02d}"
    if task == 1:      # number words -> digits
        n = rng.randint(0, 9999)
        return words_0_9999(n), str(n)
    if task == 2:      # digits -> number words
        n = rng.randint(0, 9999)
        return str(n), words_0_9999(n)
    if task == 3:      # clock words -> 24 h time
        h, mi, pm = rng.randint(1, 12), rng.randint(0, 59), rng.random() < 0.5
        if mi == 0:
            s = f"{words_0_99(h)} o'clock"
        elif mi == 15:
            s = f"quarter past {words_0_99(h)}"
        elif mi == 30:
            s = f"half past {words_0_99(h)}"
        else:
            s = f"{words_0_99(mi)} past {words_0_99(h)}"
        s += " pm" if pm else " am"
        h24 = (h % 12) + (12 if pm else 0)
        return s, f"{h24:02d}:{mi:02d}"
    if task == 4:      # roman numerals -> digits
        n = rng.randint(1, 3999)
        return roman(n), str(n)
    if task == 5:      # reverse a string
        w = rand_word(rng)
        return w, w[::-1]
    if task == 6:      # sort letters
        w = rand_word(rng)
        return w, "".join(sorted(w))
    if task == 7:      # addition
        a, b = rng.randint(0, 999), rng.randint(0, 999)
        a, b = int(str(a)[:rng.randint(1, 3)]), int(str(b)[:rng.randint(1, 3)])
        return f"{a}+{b}", str(a + b)
    if task == 8:      # caesar cipher, shift 3
        w = rand_word(rng)
        return w, "".join(LETTERS[(LETTERS.index(c) + 3) % 26] for c in w)
    if task == 9:      # pig latin, 1 to 4 words
        ws = [rng.choice(WORDS) for _ in range(rng.randint(1, 4))]
        return " ".join(ws), " ".join(pig(w) for w in ws)
    raise ValueError(task)


TASK_NAMES = ["Date words to ISO date", "Number words to digits", "Digits to number words",
              "Clock words to 24 h time", "Roman numerals to digits", "Reverse a string",
              "Sort letters", "Addition", "Caesar cipher (shift 3)", "Pig Latin"]


def make_splits(task, seed=0, n_pool=40000, n_test=1000, long_frac=0.25):
    """Unique examples, split by total length: the longest `long_frac` go to test_long."""
    rng = random.Random(seed * 100 + task)
    pool = {}
    for _ in range(n_pool * 5):
        s, t = gen(task, rng)
        pool[s] = t
        if len(pool) >= n_pool:
            break
    items = sorted(pool.items())
    rng.shuffle(items)
    key = lambda x: len(x[0]) + len(x[1])            # total length of the example
    lens = sorted(key(x) for x in items)
    cut = lens[int(len(lens) * (1 - long_frac))]
    short = [x for x in items if key(x) < cut]
    long_ = [x for x in items if key(x) >= cut][:n_test]
    n_in = min(n_test, len(short) // 5)
    return {"train": short[n_in:], "test_in": short[:n_in], "test_long": long_, "cut": cut}


if __name__ == "__main__":
    for t in range(10):
        sp = make_splits(t)
        print(t, TASK_NAMES[t], len(sp["train"]), len(sp["test_in"]), len(sp["test_long"]),
              "cut", sp["cut"], "|", sp["train"][0], "|", sp["test_long"][0])
