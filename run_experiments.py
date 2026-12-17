"""Run the three methods on the error sets and write the results for the report and the slides.

    python run_experiments.py            # DEV sets: look, tune, rerun as often as you like
    python run_experiments.py --test     # TEST sets: run ONCE, at the very end (a lock file stops reruns)

Needs: data/corpus_train.txt and data/sentence_bank.txt (python build_corpus.py)
Writes results/<dev|test>_summary.csv, _by_type.csv, _comparisons.csv, _summary.md, _false_alarms.csv,
       _false_alarm_examples.txt, _top1.png
A 'comparison' is a paired test on the same pairs: difference in top-1, 95% bootstrap interval, and how many
pairs the better method gained or lost. If the interval contains 0, the difference is not proven.

Methods:   M1 plain Norvig  ->  M2 + Mongolian edit costs  ->  M3 + bigram context
Tests:     (1) accuracy on held-out error pairs, with a 95% interval
           (2) false-alarm test: correct words from held-out running text that the method wrongly changes
Context:   synthetic pairs get a sentence from the held-out bank (their correct word swapped for the
           misspelling). Real pairs use their own Wikipedia sentence. Methods are also compared on the
           'with context' subset, so M3 is judged on the same pairs as M1 and M2.
"""
import argparse
import csv
import math
import random
import sys
from pathlib import Path

from mnnorvig import MnNorvig, context_of, load_errors, predict, score, tokenize

DATA, OUT = Path('data'), Path('results')
DEV = {'synthetic': ['errors_dev.txt'], 'real (pilot)': ['errors_real_dev.txt']}
TEST = {'synthetic': ['errors_final.txt'], 'real (pilot final)': ['errors_real_final.txt'],
        'real (blind)': ['errors_blind_dev.txt', 'errors_blind_final.txt']}


def load_sets(spec):
    sets = {}
    for name, files in spec.items():
        rows = []
        for fn in files:
            if (DATA / fn).exists():
                rows += load_errors(DATA / fn)
        if rows:
            sets[name] = rows
        else:
            print(f'(skipping "{name}": no rows in {", ".join(files)})')
    return sets


def attach_sentences(sets, bank_path):
    sents = [l.split() for l in open(bank_path, encoding='utf-8') if l.strip()]
    idx = {}
    for i, toks in enumerate(sents):
        for t in set(toks):
            idx.setdefault(t, i)
    for name, rows in sets.items():
        added = 0
        for r in rows:
            if r['sentence'] or r['right'] not in idx:
                continue
            toks = sents[idx[r['right']]][:]
            toks[toks.index(r['right'])] = r['wrong']
            r['sentence'] = ' '.join(toks)
            added += 1
        if added:
            print(f'{name}: {added} of {len(rows)} pairs got a held-out sentence')
    return sents


def ci95(p, n):
    return 1.96 * math.sqrt(p * (1 - p) / n) if n else 0.0


def false_alarms(models, sents, n_sample, examples):
    rng = random.Random(0)
    toks = [t for s in sents for t in s if len(t) >= 3]
    sample = rng.sample(toks, min(n_sample, len(toks)))
    rows = []
    for name, model in models:
        unknown = changed = changed_unknown = 0
        for t in sample:
            known = t in model.counts
            out = model.correct(t)
            unknown += not known
            changed += out != t
            changed_unknown += (not known) and out != t
            if not known and out != t:
                examples.setdefault(name, []).append(f'{t} -> {out}')
        rows.append({'method': name, 'tokens': len(sample),
                     'unseen_share': unknown / len(sample), 'changed_share': changed / len(sample),
                     'changed_of_unseen': changed_unknown / unknown if unknown else 0.0})
    return rows


def paired(rows, methods, pairs, boot=2000):
    """Is method b really better than a? Same pairs, bootstrap interval of the difference in top-1."""
    hits = {name: [predict(model, r, ctx)[0] == r['right'] for r in rows] for name, model, ctx in methods}
    rng = random.Random(0)
    n = len(rows)
    out = []
    for a, b in pairs:
        d = [int(y) - int(x) for x, y in zip(hits[a], hits[b])]
        means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(boot))
        out.append({'better': b, 'than': a, 'n': n, 'diff_points': round(100 * sum(d) / n, 1),
                    'ci_low': round(100 * means[int(0.025 * boot)], 1),
                    'ci_high': round(100 * means[int(0.975 * boot) - 1], 1),
                    'gains': d.count(1), 'losses': d.count(-1)})
    return out


def write_csv(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true', help='use the TEST sets (once!)')
    ap.add_argument('--force', action='store_true', help='allow a second test run')
    ap.add_argument('--corpus', default=str(DATA / 'corpus_train.txt'))
    ap.add_argument('--bank', default=str(DATA / 'sentence_bank.txt'))
    ap.add_argument('--fa-sample', type=int, default=1500, help='tokens for the false-alarm test')
    args = ap.parse_args()

    tag = 'test' if args.test else 'dev'
    OUT.mkdir(exist_ok=True)
    lock = OUT / 'TEST_RUN_DONE'
    if args.test and lock.exists() and not args.force:
        sys.exit('The test sets were already used (results/TEST_RUN_DONE). Rerunning them defeats the point of a test.\n'
                 'Use --force only if you accept that and will say so in the paper.')
    for p in (args.corpus, args.bank):
        if not Path(p).exists():
            sys.exit(f'{p} not found - run: python build_corpus.py')

    sets = load_sets(TEST if args.test else DEV)
    if not sets:
        sys.exit('no error files found in data/')
    sents = attach_sentences(sets, args.bank)

    print('building models...', flush=True)
    plain = MnNorvig(args.corpus, weighted=False)
    mn = MnNorvig(args.corpus, weighted=True, bigrams=True)
    methods = [('M1 Norvig (plain)', plain, False),
               ('M2 MnNorvig (Mongolian edit costs)', mn, False),
               ('M3 MnNorvig + bigram context', mn, True)]
    print(f'{len(plain.counts)} known words, {len(mn.bi)} word pairs', flush=True)

    summary, by_type, comps = [], [], []
    for set_name, rows in sets.items():
        with_ctx = [r for r in rows if any(context_of(r['sentence'], r['wrong']))]
        for subset, rr in (('all', rows), ('with context', with_ctx)):
            if not rr:
                continue
            for mname, model, use_ctx in methods:
                stats = score(model, rr, use_ctx)
                n, t1, t3 = stats['all']
                summary.append({'set': set_name, 'subset': subset, 'method': mname, 'n': n,
                                'top1': round(t1 / n, 4), 'top1_ci95': round(ci95(t1 / n, n), 4),
                                'top3': round(t3 / n, 4)})
                if subset == 'all':
                    for key, (kn, k1, k3) in stats.items():
                        by_type.append({'set': set_name, 'method': mname, 'group': key, 'n': kn,
                                        'top1': round(k1 / kn, 4), 'top3': round(k3 / kn, 4)})
        names = [m[0] for m in methods]
        for c in paired(rows, methods, [(names[0], names[1]), (names[1], names[2]), (names[0], names[2])]):
            c['set'] = set_name
            comps.append(c)
        print(f'{set_name}: done ({len(rows)} pairs, {len(with_ctx)} with context)', flush=True)

    ex = {}
    fa = false_alarms([(m, mod) for m, mod, c in methods if not c], sents, args.fa_sample, ex)
    last = fa[-1]['method']
    (OUT / f'{tag}_false_alarm_examples.txt').write_text(
        f'# correct words from held-out text that {last} wrongly changed (word -> what it became)\n'
        + '\n'.join(ex.get(last, [])[:80]) + '\n', encoding='utf-8')
    write_csv(OUT / f'{tag}_comparisons.csv', comps)
    write_csv(OUT / f'{tag}_summary.csv', summary)
    write_csv(OUT / f'{tag}_by_type.csv', by_type)
    write_csv(OUT / f'{tag}_false_alarms.csv', fa)

    md = ['| set | subset | method | n | top-1 | top-3 |', '|---|---|---|---:|---:|---:|']
    for s in summary:
        md.append(f"| {s['set']} | {s['subset']} | {s['method']} | {s['n']} | "
                  f"{s['top1']:.1%} ± {s['top1_ci95'] * 100:.1f} | {s['top3']:.1%} |")
    md += ['', '| method | tokens | unseen words | changed (all) | changed (of unseen) |', '|---|---:|---:|---:|---:|']
    for r in fa:
        md.append(f"| {r['method']} | {r['tokens']} | {r['unseen_share']:.1%} | "
                  f"{r['changed_share']:.1%} | {r['changed_of_unseen']:.1%} |")
    md += ['', '| set | comparison (top-1) | difference | 95% interval | gains / losses |', '|---|---|---:|---:|---:|']
    for c in comps:
        md.append(f"| {c['set']} | {c['better']} vs {c['than']} | {c['diff_points']:+.1f} pts | "
                  f"{c['ci_low']:+.1f} to {c['ci_high']:+.1f} | {c['gains']} / {c['losses']} |")
    (OUT / f'{tag}_summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        names = list(sets)
        fig, ax = plt.subplots(figsize=(1.8 * len(names) + 4, 4.2))
        width = 0.8 / len(methods)
        for j, (mname, _, _) in enumerate(methods):
            xs, ys, es = [], [], []
            for i, nme in enumerate(names):
                row = next(s for s in summary if s['set'] == nme and s['subset'] == 'all' and s['method'] == mname)
                xs.append(i + (j - 1) * width)
                ys.append(row['top1'] * 100)
                es.append(row['top1_ci95'] * 100)
            ax.bar(xs, ys, width, yerr=es, capsize=3, label=mname)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_ylabel('top-1 accuracy (%)')
        ax.set_ylim(0, 100)
        ax.set_title(f'Spelling correction accuracy ({tag} sets, 95% interval)')
        ax.legend(fontsize=8, loc='lower left')
        fig.tight_layout()
        fig.savefig(OUT / f'{tag}_top1.png', dpi=150)
        print(f'chart: results/{tag}_top1.png')
    except ImportError:
        print('(matplotlib not installed: pip install matplotlib to get the chart)')

    if args.test:
        lock.write_text('test sets used\n', encoding='utf-8')
    print('\n' + '\n'.join(md))
    print(f'\nfiles written to results/{tag}_*')


if __name__ == '__main__':
    main()
