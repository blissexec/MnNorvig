import argparse
import math
import re
from collections import Counter

LETTERS = 'абвгдеёжзийклмнопрстуфхцчшщъыьэюяөү'
# Single letters Mongolian writers swap (no ө/ү key, е/э and ь/ъ mix-ups).
CONFUSABLE = {'о': 'ө', 'ө': 'о', 'у': 'ү', 'ү': 'у', 'е': 'э', 'э': 'е', 'ь': 'ъ', 'ъ': 'ь'}
# Multi-letter confusions, treated as ONE cheap edit in the weighted mode.
MULTI = [('ий', 'ы'), ('ы', 'ий'), ('ц', 'тс'), ('тс', 'ц'), ('ё', 'йо'), ('йо', 'ё')]
TOKEN = re.compile(r'[а-яёөү]+')


def tokenize(text):
    return TOKEN.findall(text.lower())


class MnNorvig:
    def __init__(self, corpus_path, min_count=2, weighted=False, sub_cost=0.5,
                 penalty=8.0, max_len2=12, bigrams=False, lam=0.5, keep=None):
        """
        min_count: drop corpus words seen fewer times (filters typos in the corpus).
        keep:      words that are never dropped, e.g. the toli headwords.
        weighted:  M2. Confusable edits cost sub_cost instead of 1; candidates are ranked by
                   log-frequency minus penalty * edit cost. If False this is plain Norvig.
        max_len2:  skip the two-edit search for words longer than this (speed).
        bigrams:   also count word pairs, needed for suggest_in_context (M3).
        lam:       weight of the bigram probability against the plain word probability.
        """
        counts = Counter()
        with open(corpus_path, encoding='utf-8') as f:
            for line in f:
                counts.update(tokenize(line))
        keep = set(keep or ())
        self.counts = Counter({w: c for w, c in counts.items() if c >= min_count or w in keep})
        self.total = sum(self.counts.values())
        self.weighted = weighted
        self.sub_cost = sub_cost if weighted else 1.0
        self.penalty = penalty
        self.max_len2 = max_len2
        self.lam = lam
        self.bi, self.left = Counter(), Counter()
        if bigrams:
            with open(corpus_path, encoding='utf-8') as f:
                for line in f:
                    toks = tokenize(line)
                    for a, b in zip(toks, toks[1:]):
                        if a in self.counts and b in self.counts:
                            self.bi[(a, b)] += 1
                            self.left[a] += 1
        self._memo = {}

    def edits1(self, word):
        """All strings one edit away, as {string: cost}."""
        out = {}

        def add(c, cost):
            if c not in out or cost < out[c]:
                out[c] = cost

        for i in range(len(word) + 1):
            L, R = word[:i], word[i:]
            if R:
                add(L + R[1:], 1.0)  # deletion
                for c in LETTERS:  # substitution
                    cheap = CONFUSABLE.get(R[0]) == c or (len(R) == 1 and {R[0], c} == {'д', 'т'})
                    add(L + c + R[1:], self.sub_cost if cheap else 1.0)
            if len(R) > 1:
                add(L + R[1] + R[0] + R[2:], 1.0)  # transposition
            for c in LETTERS:  # insertion
                add(L + c + R, 1.0)
        if self.weighted:
            for a, b in MULTI:
                start = word.find(a)
                while start != -1:
                    add(word[:start] + b + word[start + len(a):], self.sub_cost)
                    start = word.find(a, start + 1)
        out.pop(word, None)
        return out

    def _found(self, word, k):
        """Known words within two edits, as {word: edit cost}. Stops early once k are found."""
        key = (word, k)
        if key in self._memo:
            return self._memo[key]
        found = {}
        if word in self.counts:
            found[word] = 0.0
        e1 = {}
        if len(found) < k:
            e1 = self.edits1(word)
            for c, cost in e1.items():
                if c in self.counts:
                    found[c] = cost
        if len(found) < k and len(word) <= self.max_len2:
            for e, c1 in e1.items():
                for c, c2 in self.edits1(e).items():
                    if c in self.counts and c != word:
                        total = c1 + c2
                        if c not in found or total < found[c]:
                            found[c] = total
        self._memo[key] = found
        return found

    def suggest(self, word, k=3):
        """Top-k known-word suggestions for a (possibly misspelled) word. M1 / M2."""
        word = word.lower()
        found = self._found(word, k)
        if not found:
            return [word]
        if self.weighted:
            key = lambda w: -(math.log(self.counts[w]) - self.penalty * found[w])
        else:
            key = lambda w: (found[w], -self.counts[w])
        return sorted(found, key=key)[:k]

    def _p(self, prev, w):
        """P(w | prev): bigram probability mixed with the plain word probability."""
        pu = (self.counts[w] + 0.5) / (self.total + 0.5 * len(self.counts))
        if prev and self.left[prev]:
            return self.lam * self.bi[(prev, w)] / self.left[prev] + (1 - self.lam) * pu
        return pu

    def suggest_in_context(self, word, prev='', nxt='', k=3):
        """M3: re-rank the candidates by the words around them. Known words are left alone."""
        word = word.lower()
        found = self._found(word, k)
        if not found:
            return [word]
        if word in self.counts or not self.bi:
            return self.suggest(word, k)

        def score(c):
            s = -self.penalty * found[c] + math.log(self._p(prev, c))
            if nxt:
                s += math.log(self._p(c, nxt))
            return s

        return sorted(found, key=lambda c: -score(c))[:k]

    def correct(self, word):
        return self.suggest(word, 1)[0]


def load_errors(path):
    rows = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            p = [x.strip() for x in line.split('|')]
            if len(p) < 2:
                continue
            rows.append({
                'wrong': p[0].lower(), 'right': p[1].lower(),
                'sentence': p[2] if len(p) > 2 else '',
                'type': p[3] if len(p) > 3 and p[3] else 'untyped',
                'origin': p[5] if len(p) > 5 and p[5] else 'unknown',
            })
    return rows


def context_of(sentence, wrong):
    """The words just before and after the misspelled word in its sentence ('' if unknown)."""
    toks = tokenize(sentence)
    if wrong in toks:
        i = toks.index(wrong)
        return (toks[i - 1] if i else ''), (toks[i + 1] if i + 1 < len(toks) else '')
    return '', ''


def predict(model, row, context=False, k=3):
    if context:
        prev, nxt = context_of(row['sentence'], row['wrong'])
        if prev or nxt:
            return model.suggest_in_context(row['wrong'], prev, nxt, k)
    return model.suggest(row['wrong'], k)


def score(model, rows, context=False):
    """{key: [n, top1_hits, top3_hits]} for 'all', every error type and every origin."""
    stats = {}
    for r in rows:
        sugg = predict(model, r, context)
        for key in ('all', r['type'], 'origin: ' + r['origin']):
            s = stats.setdefault(key, [0, 0, 0])
            s[0] += 1
            s[1] += sugg[0] == r['right']
            s[2] += r['right'] in sugg
    return stats


def print_table(stats):
    print(f"{'type':<22}{'n':>6}{'top-1':>9}{'top-3':>9}")
    keys = sorted(k for k in stats if k != 'all' and not k.startswith('origin: '))
    keys += sorted(k for k in stats if k.startswith('origin: '))
    for key in ['all'] + keys:
        n, t1, t3 = stats[key]
        print(f'{key:<22}{n:>6}{t1 / n:>9.1%}{t3 / n:>9.1%}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('corpus')
    ap.add_argument('--word')
    ap.add_argument('--eval', dest='errors')
    ap.add_argument('--weighted', action='store_true')
    ap.add_argument('--context', action='store_true', help='M3: needs --weighted and sentences in the error file')
    ap.add_argument('--min-count', type=int, default=2)
    args = ap.parse_args()

    model = MnNorvig(args.corpus, min_count=args.min_count, weighted=args.weighted, bigrams=args.context)
    print(f'{len(model.counts)} known words')
    if args.word:
        print(model.suggest(args.word))
    if args.errors:
        print_table(score(model, load_errors(args.errors), context=args.context))


**hanspell, aspell, batmonh bagsh studies, new web, the way its evaluated thats established by some of note.