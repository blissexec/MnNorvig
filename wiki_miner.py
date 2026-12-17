"""Mine REAL Mongolian spelling errors from Mongolian Wikipedia edit history. No manual work.

Idea: when an editor changes one word into another, the old word was probably an error.
Automatic filters keep a pair only if
  - the new word is a toli.gov.mn headword and the old word is not,
  - they are at most 2 edits apart,
  - it is not just a suffix added or removed (that is grammar, not a typo).
Each kept pair is labeled with an error type by the same rules the generator uses.

Needs: data/words_clean.tsv (python clean_entries.py) and generate_errors.py in the same folder.
Usage:
    python wiki_miner.py --pages 300        # small test run, shows the yield
    python wiki_miner.py --pages 3000       # bigger run (1 request per page, ~1 s each)
Writes: data/errors_real_dev.txt, data/errors_real_final.txt
        (wrong | correct | sentence | type | source | origin | comment_flag)
Pages are cached in data/wiki_cache/, so reruns and crashes cost nothing.
Wikipedia text is CC BY-SA: the source column keeps the page title and revision id for attribution.
"""
import argparse
import difflib
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_errors import RULES, to_dev  # noqa: E402

DATA = Path('data')
CACHE = DATA / 'wiki_cache'
API = 'https://mn.wikipedia.org/w/api.php'
WORD = re.compile(r'[а-яёөү]+')
TYPO_COMMENT = re.compile(r'алдаа|засв|typo|spell|бичг|бичилт', re.I)


class Wiki:
    def __init__(self, delay=1.0, contact=''):
        self.delay = delay
        self.s = requests.Session()
        self.s.headers['User-Agent'] = 'MnSpellResearch/0.1 (university NLP project)' + (f' {contact}' if contact else '')
        CACHE.mkdir(parents=True, exist_ok=True)

    def get(self, **params):
        params.update(format='json', formatversion=2)
        p = CACHE / (hashlib.md5(json.dumps(params, sort_keys=True).encode()).hexdigest() + '.json')
        if p.exists():
            return json.loads(p.read_text(encoding='utf-8'))
        for attempt in range(4):
            try:
                r = self.s.get(API, params=params, timeout=60)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200:
                data = r.json()
                p.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
                time.sleep(self.delay)
                return data
            time.sleep(10 * (attempt + 1))
        return None


def clean(text):
    """Rough wikitext -> plain text."""
    text = re.sub(r'<!--.*?-->', ' ', text, flags=re.S)
    text = re.sub(r'<ref[^>/]*>.*?</ref>|<ref[^>]*/>', ' ', text, flags=re.S)
    text = re.sub(r'\{\|.*?\|\}', ' ', text, flags=re.S)
    for _ in range(4):
        text = re.sub(r'\{\{[^{}]*\}\}', ' ', text)
    text = re.sub(r'\[\[[^\]|]*:[^\]]*\]\]', ' ', text)  # file / category / interwiki links
    text = re.sub(r'\[\[(?:[^\]|]*\|)?([^\]]*)\]\]', r'\1', text)
    text = re.sub(r'https?://\S+', ' ', text)
    text = re.sub(r'<[^>]+>', ' ', text)
    return re.sub(r"'{2,}", '', text)


def tokens(text):
    return WORD.findall(text.lower())


def replaced_pairs(old_text, new_text):
    """Yield (old_word, new_word) wherever the same number of words was swapped in place."""
    a, b = tokens(old_text), tokens(new_text)
    if len(a) > 20000 or abs(len(a) - len(b)) > 30:  # not a small edit
        return
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'replace' and i2 - i1 == j2 - j1 and i2 - i1 <= 3:
            yield from zip(a[i1:i2], b[j1:j2])


def lev(a, b, cap=2):
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def keep(wrong, right, lex):
    return (wrong != right and len(wrong) >= 2 and len(right) >= 3
            and right in lex and wrong not in lex
            and not wrong.startswith(right) and not right.startswith(wrong)
            and lev(wrong, right) <= 2)


def classify(wrong, right):
    for rule, fn in RULES.items():
        if wrong in set(fn(right)):
            return rule
    return 'other'


def sentence_with(text, word):
    pat = re.compile(rf'(?<![а-яёөү]){re.escape(word)}(?![а-яёөү])')
    for s in re.split(r'(?<=[.!?])\s+|\n+', text):
        if pat.search(s.lower()):
            return ' '.join(s.split())[:300].replace('|', '/')
    return ''


def collect_titles(wiki, cap=60000):
    titles, cont = [], {}
    while len(titles) < cap:
        data = wiki.get(action='query', list='allpages', apnamespace=0,
                        apfilterredir='nonredirects', aplimit=500, **cont)
        if not data:
            break
        titles += [p['title'] for p in data['query']['allpages']]
        if 'continue' not in data:
            break
        cont = {'apcontinue': data['continue']['apcontinue']}
    return titles


def run(wiki, lex, n_pages, n_revs, seed=0, skip=0):
    titles = collect_titles(wiki)
    random.Random(seed).shuffle(titles)
    titles = titles[skip:skip + n_pages]
    print(f'{len(titles)} pages to scan', flush=True)
    found, st = {}, Counter()
    for k, title in enumerate(titles, 1):
        data = wiki.get(action='query', prop='revisions', titles=title, rvprop='ids|comment|content',
                        rvslots='main', rvlimit=n_revs)
        revs = []
        for p in (data or {}).get('query', {}).get('pages', []):
            revs = [r for r in p.get('revisions', []) if r.get('slots', {}).get('main', {}).get('content')]
        st['pages'] += 1
        for newer, older in zip(revs, revs[1:]):  # revisions come newest first
            st['revision pairs'] += 1
            new_t = clean(newer['slots']['main']['content'])
            old_t = clean(older['slots']['main']['content'])
            for wrong, right in replaced_pairs(old_t, new_t):
                st['word swaps seen'] += 1
                if not keep(wrong, right, lex):
                    continue
                if (wrong, right) in found:
                    found[(wrong, right)]['n'] += 1
                    continue
                found[(wrong, right)] = {
                    'sentence': sentence_with(old_t, wrong),
                    'source': f"wikipedia:{title}@{newer.get('revid', '')}",
                    'flag': 'typo-comment' if TYPO_COMMENT.search(newer.get('comment') or '') else '',
                    'n': 1,
                }
        if k % 50 == 0:
            print(f'{k}/{len(titles)} pages, {len(found)} pairs so far', flush=True)
    return found, st


def write_outputs(found, lex, prefix='errors_real'):
    header = '# wrong | correct | sentence | type | source | origin | comment_flag\n'
    dev, final, types = [header], [header], Counter()
    for (wrong, right), v in sorted(found.items()):
        typ = classify(wrong, right)
        types[typ] += 1
        origin = 'loanword' if lex[right] else 'native'
        line = f"{wrong} | {right} | {v['sentence']} | {typ} | {v['source']} | {origin} | {v['flag']}\n"
        (dev if to_dev(right, 0.5) else final).append(line)
    (DATA / f'{prefix}_dev.txt').write_text(''.join(dev), encoding='utf-8')
    (DATA / f'{prefix}_final.txt').write_text(''.join(final), encoding='utf-8')
    return len(dev) - 1, len(final) - 1, types


def load_lex():
    path = DATA / 'words_clean.tsv'
    if not path.exists():
        sys.exit('data/words_clean.tsv not found - run: python clean_entries.py')
    lex = {}
    for line in open(path, encoding='utf-8').read().splitlines()[1:]:
        p = line.split('\t')
        lex[p[0]] = p[1] == '1'
    return lex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pages', type=int, default=300)
    ap.add_argument('--revs', type=int, default=20, help='revisions fetched per page')
    ap.add_argument('--delay', type=float, default=1.0)
    ap.add_argument('--contact', default='', help='optional contact string for the User-Agent')
    ap.add_argument('--skip', type=int, default=0, help='skip the first N shuffled pages (use 3000 to get a fresh set)')
    ap.add_argument('--prefix', default='errors_real', help='output file prefix, e.g. errors_blind')
    args = ap.parse_args()

    lex = load_lex()
    found, st = run(Wiki(args.delay, args.contact), lex, args.pages, args.revs, skip=args.skip)
    n_dev, n_final, types = write_outputs(found, lex, args.prefix)

    print('\n--- yield report ---')
    for k, v in st.items():
        print(f'{k:<18}{v:>8}')
    print(f'{"pairs kept":<18}{len(found):>8}  ({n_dev} dev, {n_final} final)')
    print(f'{"with typo comment":<18}{sum(1 for v in found.values() if v["flag"]):>8}')
    print('by type:', dict(types.most_common()))
    for (w, r), v in list(found.items())[:10]:
        print(f'  {w} -> {r}   [{v["source"]}]')


if __name__ == '__main__':
    main()
