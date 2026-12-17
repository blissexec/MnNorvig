import argparse
import json
import re
from collections import Counter
from pathlib import Path

DATA = Path('data')
PURE = re.compile(r'[а-яёөү]+')


def reason(word, min_len):
    if not word:
        return 'empty'
    if PURE.fullmatch(word) is None:
        if ' ' in word:
            return 'multi-word'
        if '-' in word:
            return 'hyphenated'
        if re.search(r'[a-z]', word):
            return 'latin letters'
        if re.search(r'\d', word):
            return 'digits'
        return 'other characters'
    if len(word) < min_len:
        return f'shorter than {min_len}'
    return ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--min-len', type=int, default=3)
    args = ap.parse_args()

    merged, dropped, why = {}, [], Counter()
    total = 0
    for line in open(DATA / 'entries.jsonl', encoding='utf-8'):
        e = json.loads(line)
        total += 1
        word = e['word'].strip().lower()
        r = reason(word, args.min_len)
        if r:
            why[r] += 1
            dropped.append((word, r))
            continue
        loan = bool(e.get('loan')) or 'гад' in e.get('tag', '')
        m = merged.setdefault(word, {'loan': False, 'usage': 0, 'n': 0, 'tags': set(), 'codes': set()})
        m['loan'] |= loan
        m['usage'] = max(m['usage'], e.get('usage', 0))
        m['n'] += 1
        if e.get('tag'):
            m['tags'].add(e['tag'])
        if e.get('code'):
            m['codes'].add(e['code'])

    with open(DATA / 'words_clean.tsv', 'w', encoding='utf-8') as f:
        f.write('word\tloan\tusage\tn_entries\ttags\tcodes\n')
        for w in sorted(merged):
            m = merged[w]
            f.write(f"{w}\t{int(m['loan'])}\t{m['usage']}\t{m['n']}\t{','.join(sorted(m['tags']))}\t{','.join(sorted(m['codes']))}\n")
    with open(DATA / 'words_dropped.tsv', 'w', encoding='utf-8') as f:
        f.write('word\treason\n')
        for w, r in dropped:
            f.write(f'{w}\t{r}\n')

    loans = sum(m['loan'] for m in merged.values())
    print(f'{total} raw entries')
    print(f'{len(merged)} unique clean words kept ({loans} loanwords, {len(merged) - loans} native)')
    print(f'{total - len(dropped) - len(merged)} duplicate headwords merged')
    print(f'{len(dropped)} entries dropped:')
    for r, n in why.most_common():
        print(f'  {r:<20}{n:>6}')
    print('usage ratings (0-3):', sorted(Counter(m['usage'] for m in merged.values()).items()))
    print('length distribution:', sorted(Counter(min(len(w), 12) for w in merged).items()))


if __name__ == '__main__':
    main()