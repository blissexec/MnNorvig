"""Find the character-level edit patterns in the REAL errors, to see what the generator is missing.

Usage:  python analyze_edits.py data/errors_real_dev.txt data/errors_real_final.txt
Prints, for the pairs typed 'other' (and for all pairs), the most common edits, e.g.
        d -> t   at the end of the word      (өмнөд -> өмнөт)
and how many real pairs come from the same wiki revision (a single editor can dominate).
No manual work: it reads the files the miner wrote.
"""
import difflib
import sys
from collections import Counter


def rows(paths):
    out = []
    for path in paths:
        for line in open(path, encoding='utf-8'):
            if line.startswith('#') or not line.strip():
                continue
            p = [x.strip() for x in line.split('|')]
            if len(p) >= 5:
                out.append({'wrong': p[0], 'right': p[1], 'type': p[3], 'source': p[4]})
    return out


def edits(wrong, right):
    """Edits that turn the CORRECT word into the wrong one, with where in the word they happen."""
    sm = difflib.SequenceMatcher(None, right, wrong, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            continue
        where = 'word-final' if i2 == len(right) else ('word-initial' if i1 == 0 else 'inside')
        a, b = right[i1:i2], wrong[j1:j2]
        kind = {'replace': 'swap', 'delete': 'missing', 'insert': 'extra'}[tag]
        out.append((kind, a or '-', b or '-', where))
    return out


def show(title, subset, top):
    print(f'\n=== {title} ({len(subset)} pairs) ===')
    c = Counter()
    for r in subset:
        for e in edits(r['wrong'], r['right']):
            c[e] += 1
    for (kind, a, b, where), n in c.most_common(top):
        if kind == 'swap':
            print(f'{n:>4}  correct "{a}" written as "{b}"  [{where}]')
        elif kind == 'missing':
            print(f'{n:>4}  letter "{a}" left out  [{where}]')
        else:
            print(f'{n:>4}  extra letter "{b}" added  [{where}]')


def main():
    data = rows(sys.argv[1:])
    if not data:
        sys.exit('usage: python analyze_edits.py errors_real_dev.txt errors_real_final.txt')
    other = [r for r in data if r['type'] == 'other']
    show('edits in pairs typed "other"', other, 15)
    show('edits in all real pairs', data, 10)

    by_rev = Counter(r['source'] for r in data)
    by_page = Counter(r['source'].rsplit('@', 1)[0] for r in data)
    print(f'\n{len(data)} pairs come from {len(by_rev)} revisions on {len(by_page)} pages')
    print('revisions that gave the most pairs:', by_rev.most_common(5))
    big = sum(n for n in by_rev.values() if n > 3)
    print(f'{big} pairs come from revisions with more than 3 pairs')


if __name__ == '__main__':
    main()
