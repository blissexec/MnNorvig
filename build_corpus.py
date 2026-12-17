"""Build a Mongolian text corpus from the Wikipedia pages already cached by wiki_miner.py.
No new downloads.

Usage:  python build_corpus.py
Reads:  data/wiki_cache/*.json, data/errors_real_*.txt, data/errors_blind_*.txt, data/words_clean.tsv
Writes: data/corpus_train.txt    training text, one sentence per line, plus every toli headword twice
        data/sentence_bank.txt   held-out sentences (for context tests and the false-alarm test)

No test sentence ever reaches the training text:
  - pages that supplied a test pair are left out completely,
  - 15% of the remaining pages (chosen by a hash of the title) go to the sentence bank, the rest to training.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from wiki_miner import CACHE, DATA, clean  # noqa: E402

WORD = re.compile(r'[а-яёөү]+')


def test_titles():
    titles = set()
    for pattern in ('errors_real_*.txt', 'errors_blind_*.txt'):
        for path in DATA.glob(pattern):
            for line in open(path, encoding='utf-8'):
                if line.startswith('#') or not line.strip():
                    continue
                parts = [x.strip() for x in line.split('|')]
                if len(parts) > 4 and parts[4].startswith('wikipedia:'):
                    titles.add(parts[4][len('wikipedia:'):].rsplit('@', 1)[0])
    return titles


def sentences(text):
    out = []
    for s in re.split(r'(?<=[.!?])\s+|\n+', text):
        toks = WORD.findall(s.lower())
        if len(toks) >= 4:
            out.append(' '.join(toks))
    return out


def main():
    if not CACHE.exists():
        sys.exit('data/wiki_cache not found - run wiki_miner.py first')
    held = test_titles()
    train, bank, seen = [], [], set()
    n_pages = n_held = 0
    for f in sorted(CACHE.glob('*.json')):
        try:
            data = json.loads(f.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        pages = (data.get('query') or {}).get('pages')
        if not isinstance(pages, list):
            continue
        for p in pages:
            title = p.get('title')
            revs = p.get('revisions') or []
            if not title or title in seen or not revs:
                continue
            seen.add(title)
            text = ((revs[0].get('slots') or {}).get('main') or {}).get('content')
            if not text:
                continue
            if title in held:
                n_held += 1
                continue
            n_pages += 1
            to_bank = int(hashlib.md5(title.encode()).hexdigest(), 16) % 100 < 15
            (bank if to_bank else train).extend(sentences(clean(text)))

    n_lex = 0
    lex_path = DATA / 'words_clean.tsv'
    if lex_path.exists():
        for line in open(lex_path, encoding='utf-8').read().splitlines()[1:]:
            w = line.split('\t')[0]
            train.extend([w, w])  # every headword is known, with a small base count
            n_lex += 1

    (DATA / 'corpus_train.txt').write_text('\n'.join(train), encoding='utf-8')
    (DATA / 'sentence_bank.txt').write_text('\n'.join(bank), encoding='utf-8')
    n_tok = sum(len(s.split()) for s in train)
    print(f'{n_pages} pages used, {n_held} pages left out because they hold test pairs')
    print(f'training corpus: {len(train) - 2 * n_lex} sentences + {n_lex} toli headwords x2, {n_tok} tokens')
    print(f'sentence bank:   {len(bank)} held-out sentences')


if __name__ == '__main__':
    main()
