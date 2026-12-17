"""Generate a labeled SYNTHETIC Mongolian spelling-error list from the toli.gov.mn headwords.

Usage:
    python generate_errors.py --n 1500 --loan-share 0.3
Reads  data/entries.jsonl (from scrape_toli.py)
Writes data/errors_dev.txt, data/errors_final.txt  (wrong | correct | sentence | type | source | origin)
       data/toli_corpus.txt  (stand-in word counts for MnNorvig until the news corpus exists)

Each word goes entirely to dev or entirely to final (split by hash of the word).
Every row is marked source=synthetic. Report synthetic and real errors separately.
"""
import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path('data')
WORD = re.compile(r'[а-яёөү]+')
CONS = 'бвгджзйклмнпрстфхцчшщ'


def subs(w, a, b):
    """Every string made by replacing one occurrence of a with b."""
    return [w[:i] + b + w[i + len(a):] for i in range(len(w)) if w.startswith(a, i)]


def long_vowel(w):
    out = []
    for v in 'аоуэөү':
        out += subs(w, v + v, v)
    return out + subs(w, 'ии', 'и')


def double_consonant(w):
    return [w[:i] + w[i + 1:] for i in range(len(w) - 1) if w[i] == w[i + 1] and w[i] in CONS]


def drop_sign(w):
    return [w[:i] + w[i + 1:] for i in range(len(w)) if w[i] in 'ьъ']


def transpose(w):
    return [w[:i] + w[i + 1] + w[i] + w[i + 2:] for i in range(len(w) - 1) if w[i] != w[i + 1]]


def drop_letter(w):
    return [w[:i] + w[i + 1:] for i in range(len(w))]


def double_letter(w):
    return [w[:i] + w[i] + w[i:] for i in range(len(w))]


def soft_hard_sign(w):
    return subs(w, 'ь', 'ъ') + subs(w, 'ъ', 'ь')


def final_d_t(w):
    if w.endswith('д'):
        return [w[:-1] + 'т']
    if w.endswith('т'):
        return [w[:-1] + 'д']
    return []


RULES = {
    'ө/о': lambda w: subs(w, 'ө', 'о') + subs(w, 'о', 'ө'),
    'ү/у': lambda w: subs(w, 'ү', 'у') + subs(w, 'у', 'ү'),
    'е/э': lambda w: subs(w, 'е', 'э') + subs(w, 'э', 'е'),
    'ё/йо': lambda w: subs(w, 'ё', 'йо') + subs(w, 'ё', 'е') + subs(w, 'йо', 'ё'),
    'ы/и': lambda w: subs(w, 'ы', 'и') + subs(w, 'и', 'ы'),
    'ий/ы': lambda w: subs(w, 'ий', 'ы') + subs(w, 'ы', 'ий'),
    'ц/тс': lambda w: subs(w, 'ц', 'тс') + subs(w, 'тс', 'ц'),
    'long vowel': long_vowel,
    'double consonant': double_consonant,
    'ь/ъ dropped': drop_sign,
    'ь/ъ swapped': soft_hard_sign,  # seen in real Wikipedia fixes (ь written as ъ)
    'final д/т': final_d_t,  # seen in real Wikipedia fixes (хойт/хойд, өмнөт/өмнөд)
    'transpose': transpose,
    'drop letter': drop_letter,
    'double letter': double_letter,
}


# These confusions only happen in loanwords (цемент/тсемент); applying them to native words
# produces errors nobody makes, so they are skipped for native headwords.
LOAN_ONLY = {'ц/тс', 'ё/йо'}


def load_words():
    best = {}
    for line in open(DATA / 'entries.jsonl', encoding='utf-8'):
        e = json.loads(line)
        w = e['word'].strip().lower()
        if not WORD.fullmatch(w) or len(w) < 3:
            continue
        loan = bool(e.get('loan')) or 'гад' in e.get('tag', '')
        usage = e.get('usage', 0)
        if w in best:
            best[w]['loan'] |= loan
            best[w]['usage'] = max(best[w]['usage'], usage)
        else:
            best[w] = {'loan': loan, 'usage': usage}
    return best


def candidates(words, seed, min_usage):
    rng = random.Random(seed)
    valid = set(words)
    pools = {True: defaultdict(list), False: defaultdict(list)}
    for w, info in words.items():
        if info['usage'] < min_usage:
            continue
        for rule, fn in RULES.items():
            if rule in LOAN_ONLY and not info['loan']:
                continue
            opts = [x for x in set(fn(w)) if x != w and x not in valid and WORD.fullmatch(x) and len(x) >= 2]
            if opts:
                pools[info['loan']][rule].append((rng.choice(sorted(opts)), w, rule))
    return pools, rng


def balanced(pool, k, rng, seen):
    """Round-robin over error types so rare types are not drowned out.
    `seen` holds (wrong, correct) pairs already taken, so no pair appears twice."""
    for lst in pool.values():
        rng.shuffle(lst)
    picked, types = [], sorted(pool)
    while len(picked) < k and any(pool[t] for t in types):
        for t in types:
            while pool[t] and len(picked) < k:
                item = pool[t].pop()
                if (item[0], item[1]) not in seen:
                    seen.add((item[0], item[1]))
                    picked.append(item)
                    break
    return picked


def to_dev(word, frac):
    return int(hashlib.md5(word.encode()).hexdigest(), 16) % 100 < frac * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=1500)
    ap.add_argument('--loan-share', type=float, default=0.3)
    ap.add_argument('--dev-frac', type=float, default=0.5)
    ap.add_argument('--min-usage', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    words = load_words()
    pools, rng = candidates(words, args.seed, args.min_usage)
    n_loan = round(args.n * args.loan_share)
    seen = set()
    rows = [(r, True) for r in balanced(pools[True], n_loan, rng, seen)]
    rows += [(r, False) for r in balanced(pools[False], args.n - n_loan, rng, seen)]

    header = '# wrong | correct | sentence | type | source | origin\n'
    dev, final = [header], [header]
    counts = Counter()
    for (wrong, right, rule), loan in rows:
        origin = 'loanword' if loan else 'native'
        line = f'{wrong} | {right} | | {rule} | synthetic | {origin}\n'
        (dev if to_dev(right, args.dev_frac) else final).append(line)
        counts[(rule, origin)] += 1
    (DATA / 'errors_dev.txt').write_text(''.join(dev), encoding='utf-8')
    (DATA / 'errors_final.txt').write_text(''.join(final), encoding='utf-8')

    # Stand-in corpus: every headword appears usage+2 times (so min_count=2 keeps all).
    (DATA / 'toli_corpus.txt').write_text(
        '\n'.join(' '.join([w] * (i['usage'] + 2)) for w, i in words.items()), encoding='utf-8')

    print(f'{len(words)} usable headwords ({sum(i["loan"] for i in words.values())} loanwords)')
    print(f'wrote {len(dev) - 1} dev and {len(final) - 1} final errors')
    for rule in RULES:
        print(f'  {rule:<18} native {counts[(rule, "native")]:>4}   loanword {counts[(rule, "loanword")]:>4}')


if __name__ == '__main__':
    main()
