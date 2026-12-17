import argparse
import sys
from pathlib import Path

from mnnorvig import MnNorvig, tokenize, load_errors

DATA = Path('data')


def build():
    keep = set()
    p = DATA / 'words_clean.tsv'
    if p.exists():
        keep = {l.split('\t')[0] for l in p.read_text(encoding='utf-8').splitlines()[1:]}
    print('loading models (~1 min)...', flush=True)
    corpus = str(DATA / 'corpus_train.txt')
    m1 = MnNorvig(corpus, weighted=False, keep=keep)
    m3 = MnNorvig(corpus, weighted=True, bigrams=True, keep=keep)
    return m1, m3


def show_sentence(m1, m3, text):
    toks = tokenize(text)
    out1, out3 = [], []
    for i, w in enumerate(toks):
        prev = toks[i - 1] if i else ''
        nxt = toks[i + 1] if i + 1 < len(toks) else ''
        s1 = m1.suggest(w, 3)
        s3 = m3.suggest_in_context(w, prev, nxt, 3)
        out1.append(s1[0])
        out3.append(s3[0])
        if w not in m1.counts:
            print(f'  {w:<14} M1: {s1}   M3 (context): {s3}')
    print('  M1 ->', ' '.join(out1))
    print('  M3 ->', ' '.join(out3))


def showcase(m1, m3, n=12):
    rows = [r for r in load_errors(DATA / 'errors_real_dev.txt') if r['sentence']]
    shown = 0
    for r in rows:
        a = m1.suggest(r['wrong'], 1)[0]
        from mnnorvig import context_of
        prev, nxt = context_of(r['sentence'], r['wrong'])
        b = m3.suggest_in_context(r['wrong'], prev, nxt, 1)[0]
        if a != r['right'] and b == r['right']:  # cases where context rescues the answer
            print(f"{r['wrong']:<14} -> M1 {a:<14} M3 {b:<14} (correct: {r['right']})  | {r['sentence']}")
            shown += 1
            if shown >= n:
                break


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--showcase', action='store_true')
    args = ap.parse_args()
    m1, m3 = build()
    if args.showcase:
        showcase(m1, m3)
        sys.exit()
    print('type a word or sentence (empty line to quit)')
    while True:
        try:
            line = input('> ').strip()
        except EOFError:
            break
        if not line:
            break
        show_sentence(m1, m3, line)