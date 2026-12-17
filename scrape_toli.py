"""Polite scraper for toli.gov.mn (Mongolian orthography dictionary).

Setup:   pip install requests beautifulsoup4
Steps:   python scrape_toli.py probe              # save 3 raw pages, check the parsers against them first
         python scrape_toli.py lists              # crawl letter + foreign-word lists   -> data/entries.jsonl
         python scrape_toli.py entries --limit 500  # fetch entry pages (inflected forms) -> data/words.jsonl
         python scrape_toli.py lexicon            # headwords + all inflected forms     -> data/lexicon.txt

Every page is cached in data/cache/, so reruns never hit the site twice, and
`entries` resumes where it stopped. Default delay is 1.5 s between requests.
Only use this with your professor's/the council's permission (see the site's notice).
"""
import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from urllib.parse import quote

import requests
from bs4 import BeautifulSoup, Tag

BASE = 'https://toli.gov.mn'
LETTERS = list('абвгдеёжзиклмноөпрстуүфхцчшэюя')
UA = 'MnSpellResearch/0.1 (university NLP research project)'
DATA = Path('data')
CACHE = DATA / 'cache'
ENTRY_HREF = re.compile(r'/w/[A-Za-z0-9]+$')
BRACKET = re.compile(r'\[[^\]]+\]')


class Fetcher:
    def __init__(self, delay):
        self.delay = delay
        self.s = requests.Session()
        self.s.headers['User-Agent'] = UA
        CACHE.mkdir(parents=True, exist_ok=True)

    def get(self, url):
        p = CACHE / (hashlib.md5(url.encode()).hexdigest() + '.html')
        if p.exists():
            return p.read_text(encoding='utf-8')
        for attempt in range(4):
            try:
                r = self.s.get(url, timeout=30)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 200:
                r.encoding = 'utf-8'
                p.write_text(r.text, encoding='utf-8')
                time.sleep(self.delay)
                return r.text
            if r.status_code == 404:
                return None
            time.sleep(10 * (attempt + 1))  # 429 / 5xx: back off
        return None


def parse_list(html):
    """Rows from a letter page: headword, url, grammar code, pos tag, usage (0-3 filled circles)."""
    soup = BeautifulSoup(html, 'html.parser')
    items = soup.select('.word-list-item')
    if not items:
        return parse_list_generic(html)
    rows = []
    for item in items:
        a = item.find('a', href=ENTRY_HREF)
        word = a.get_text(strip=True) if a else ''
        if not word:
            continue
        pos = item.select_one('.word-pos')
        code_a = next((x for x in item.find_all('a', href=re.compile(r'/c(/|$)'))
                       if x.get_text(strip=True)), None)
        usage = sum(1 for ic in item.select('.word-usage i')
                    if 'fa-circle-o' not in ic.get('class', []))
        href = a['href']
        rows.append({
            'word': word,
            'url': href if href.startswith('http') else BASE + href,
            'code': code_a.get_text(strip=True) if code_a else '',
            'tag': ' '.join(pos.get_text().split()) if pos else '',
            'usage': usage,
        })
    return rows


def parse_list_generic(html):
    """Fallback for layouts without .word-list-item."""
    soup = BeautifulSoup(html, 'html.parser')
    rows = []
    for a in soup.find_all('a', href=ENTRY_HREF):
        word = a.get_text(strip=True)
        if not word or 'тайлбар' in word:
            continue
        row = a.find_parent(['li', 'tr'])
        if row is not None:
            text = row.get_text(' ', strip=True)
            code_a = row.find('a', href=re.compile(r'/c/'))
        else:  # flat layout: read siblings up to the next entry link
            parts, code_a = [], None
            for sib in a.next_siblings:
                if not isinstance(sib, Tag):
                    parts.append(str(sib))
                    continue
                if sib.name == 'a' and ENTRY_HREF.search(sib.get('href', '')):
                    break
                parts.append(sib.get_text(' ', strip=True))
                if code_a is None:
                    code_a = sib if sib.name == 'a' and '/c/' in sib.get('href', '') else sib.find('a', href=re.compile(r'/c/'))
            text = ' '.join(parts)
        m = BRACKET.search(text)
        href = a['href']
        rows.append({
            'word': word,
            'url': href if href.startswith('http') else BASE + href,
            'code': code_a.get_text(strip=True) if code_a else '',
            'tag': m.group(0) if m else '',
        })
    return rows


def parse_entry(html):
    """Definition and inflected forms (the 'Хувилал' section) of one entry page."""
    soup = BeautifulSoup(html, 'html.parser')

    def section(title):
        return next((h for h in soup.find_all(['h2', 'h3', 'h4']) if title in h.get_text()), None)

    definition = ''
    h = section('Товч утга')
    if h:
        nxt = h.find_next(['p', 'div', 'li'])
        definition = nxt.get_text(' ', strip=True) if nxt else ''

    forms = []
    h = section('Хувилал')
    if h:
        for el in h.find_all_next(['i', 'em', 'h2', 'h3', 'h4']):
            if el.name in ('h2', 'h3', 'h4'):
                break
            nxt = el.next_sibling
            label = BRACKET.search(nxt if isinstance(nxt, str) else '')
            forms.append({'form': el.get_text(strip=True),
                          'label': label.group(0).strip('[]') if label else ''})
        if not forms:  # fallback: "форм [шошго]" patterns in the section text
            body = ' '.join(t for t in h.find_all_next(string=True)[:200])
            for form, label in re.findall(r'([а-яёөү]+(?: [а-яёөү]+)?)\s*\[([^\]]+)\]', body):
                forms.append({'form': form, 'label': label})
    return definition, forms


def crawl_list(f, kind, loan):
    seen, out = set(), []
    for letter in LETTERS:
        page = 1
        while True:
            url = f'{BASE}/{kind}/{quote(letter)}' + (f'?page={page}' if page > 1 else '')
            html = f.get(url)
            new = []
            if html:
                new = [r for r in parse_list(html) if r['url'] not in seen]
            if not new:
                break
            for r in new:
                seen.add(r['url'])
                r['loan'] = loan
                r['letter'] = letter
                out.append(r)
            print(f'{kind}/{letter} page {page}: +{len(new)} (total {len(out)})', flush=True)
            page += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['probe', 'lists', 'entries', 'lexicon', 'stats'])
    ap.add_argument('--limit', type=int, default=0, help='first N entry pages (0 = all)')
    ap.add_argument('--sample', type=int, default=0, help='random N entry pages instead of the first N')
    ap.add_argument('--loans-only', action='store_true', help='only foreign-word entries')
    ap.add_argument('--delay', type=float, default=1.5)
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    f = Fetcher(args.delay)

    if args.cmd == 'probe':
        (DATA / 'probe').mkdir(exist_ok=True)
        for name, url in [('letter_a', f'{BASE}/l/{quote("а")}'),
                          ('foreign_a', f'{BASE}/f/{quote("а")}'),
                          ('entry', f'{BASE}/w/Mwf0WP3EQqbySmCW')]:
            html = f.get(url)
            (DATA / 'probe' / f'{name}.html').write_text(html or '', encoding='utf-8')
            if name == 'entry' and html:
                print('entry:', parse_entry(html))
            elif html:
                rows = parse_list(html)
                print(name, len(rows), 'rows; first 3:', rows[:3])
            else:
                print(name, 'could not be fetched')

    elif args.cmd == 'lists':
        rows = crawl_list(f, 'l', False) + crawl_list(f, 'f', True)
        with open(DATA / 'entries.jsonl', 'w', encoding='utf-8') as out:
            for r in rows:
                out.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(len(rows), 'entries written to data/entries.jsonl')

    elif args.cmd == 'entries':
        entries = [json.loads(l) for l in open(DATA / 'entries.jsonl', encoding='utf-8')]
        done_path = DATA / 'words.jsonl'
        done = set()
        if done_path.exists():
            done = {json.loads(l)['url'] for l in open(done_path, encoding='utf-8')}
        todo = [e for e in entries if e['url'] not in done]
        if args.loans_only:
            todo = [e for e in todo if e['loan']]
        if args.sample:
            todo = random.Random(0).sample(todo, min(args.sample, len(todo)))
        elif args.limit:
            todo = todo[:args.limit]
        print(f'{len(todo)} pages to fetch, about {len(todo) * (args.delay + 0.5) / 60:.0f} minutes')
        with open(done_path, 'a', encoding='utf-8') as out:
            for i, e in enumerate(todo, 1):
                html = f.get(e['url'])
                if not html:
                    continue
                e['definition'], e['forms'] = parse_entry(html)
                out.write(json.dumps(e, ensure_ascii=False) + '\n')
                out.flush()
                if i % 50 == 0:
                    print(f'{i}/{len(todo)}', flush=True)

    elif args.cmd == 'stats':
        entries = [json.loads(l) for l in open(DATA / 'entries.jsonl', encoding='utf-8')]
        loans = [e for e in entries if e['loan']]
        print(len(entries), 'entries,', len(loans), 'foreign words,', sum(1 for e in entries if e['code']), 'with a grammar code')
        print('top codes:', Counter(e['code'] for e in entries if e['code']).most_common(10))
        print('top tags:', Counter(e['tag'] for e in entries if e['tag']).most_common(10))
        print('per letter:', sorted(Counter(e['letter'] for e in entries).items()))

    elif args.cmd == 'lexicon':
        words = set()
        for l in open(DATA / 'words.jsonl', encoding='utf-8'):
            e = json.loads(l)
            words.add(e['word'].lower())
            words.update(x['form'].lower() for x in e.get('forms', []) if x['form'])
        (DATA / 'lexicon.txt').write_text('\n'.join(sorted(words)), encoding='utf-8')
        print(len(words), 'forms written to data/lexicon.txt')


if __name__ == '__main__':
    main()