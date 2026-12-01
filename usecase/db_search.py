#!/usr/bin/env python3
"""Use case: search a sequence database for the entries most similar to a query.

This is the classic real-world use of Smith-Waterman (e.g. CUDASW++): score one query
against every database sequence, rank by score, report the top hits. Here the GPU
scores the whole database in one batch (one pair = query vs one database entry).

Synthetic mode (default) builds a random DNA database and hides known "homologs" in it:
  - full-length copies of the query with 5-40% mutations
  - a short fragment of the query embedded inside an unrelated sequence
    (only a LOCAL alignment finds this one; a global score would bury it)
and checks that the search ranks all of them on top.

  python usecase/db_search.py                    # 20,000 x ~1,000 bases, GPU v3
  python usecase/db_search.py --cpu              # also time the 1-core CPU search and compare rankings
  python usecase/db_search.py --db-size 2000     # small, for a quick live demo
  python usecase/db_search.py --query-fasta q.fa --db-fasta db.fa   # real sequences (DNA, FASTA)
"""
import argparse
import os
import random
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "build", "bin")
ACGT = "ACGT"


def exe(name):
    for cand in (name + ".exe", name):
        p = os.path.join(BIN, cand)
        if os.path.isfile(p):
            return p
    sys.exit(f"cannot find {name} in {BIN} - build first")


def mutate(rng, s, rate):
    out = []
    for c in s:
        if rng.random() >= rate:
            out.append(c)
            continue
        k = rng.randrange(3)
        if k == 0:
            out.append(rng.choice(ACGT))          # substitution
        elif k == 1:
            out += [c, rng.choice(ACGT)]          # insertion
        # k == 2: deletion
    return "".join(out) or rng.choice(ACGT)


def read_fasta(path):
    seqs, name, buf = [], None, []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    seqs.append((name, "".join(buf)))
                name, buf = line[1:].split()[0] if len(line) > 1 else f"seq{len(seqs)}", []
            elif line:
                buf.append(line)
    if name is not None:
        seqs.append((name, "".join(buf)))
    clean = lambda s: re.sub(r"[^ACGTN]", "N", s.upper())
    return [(n, clean(s)) for n, s in seqs if s]


def synthetic(args):
    rng = random.Random(args.seed)
    L = args.len
    query = "".join(rng.choice(ACGT) for _ in range(L))
    db = []
    for i in range(args.db_size):
        n = rng.randint(L // 2, L * 3 // 2)
        db.append([f"rand{i:06d}", "".join(rng.choice(ACGT) for _ in range(n)), ""])
    planted = []
    for rate in (0.05, 0.10, 0.20, 0.30, 0.40):
        planted.append((f"homolog_mut{int(rate * 100):02d}", mutate(rng, query, rate),
                        f"full copy, {int(rate * 100)}% mutated"))
    frag = query[L // 3: L // 3 + L // 4]  # a quarter of the query
    host = "".join(rng.choice(ACGT) for _ in range(L))
    pos = rng.randrange(len(host))
    planted.append(("fragment_in_random", host[:pos] + mutate(rng, frag, 0.05) + host[pos:],
                    f"{len(frag)}-base piece of the query inside random DNA"))
    slots = rng.sample(range(args.db_size), len(planted))
    for slot, (name, seq, note) in zip(slots, planted):
        db[slot] = [name, seq, note]
    return query, db


def run_scorer(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(r.stderr)
    rows = [l.split(",") for l in r.stderr.splitlines() if l.count(",") == 5 and not l.startswith("version")]
    return [float(x[4]) for x in rows], [float(x[5]) for x in rows]


def read_scores(path):
    with open(path) as f:
        return [int(l.rstrip("\r\n").split("\t")[1]) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db-size", type=int, default=20000)
    ap.add_argument("--len", type=int, default=1000, help="query length (synthetic mode)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--version", default="v3", help="GPU kernel version")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--cpu", action="store_true", help="also run the 1-core CPU search")
    ap.add_argument("--query-fasta")
    ap.add_argument("--db-fasta")
    args = ap.parse_args()

    if args.query_fasta and args.db_fasta:
        qname, query = read_fasta(args.query_fasta)[0]
        db = [[n, s, ""] for n, s in read_fasta(args.db_fasta)]
        print(f"Query {qname}: {len(query)} bases; database {args.db_fasta}: {len(db)} sequences")
    else:
        query, db = synthetic(args)
        print(f"Synthetic database: {len(db)} sequences of {args.len // 2}-{args.len * 3 // 2} bases, "
              f"query {len(query)} bases, {sum(1 for d in db if d[2])} hidden homologs (seed {args.seed})")

    work = os.path.join(ROOT, "data", "generated", "usecase")
    os.makedirs(work, exist_ok=True)
    pairs = os.path.join(work, "pairs.txt")
    with open(pairs, "w", newline="\n") as f:
        for i, (name, seq, _) in enumerate(db):
            f.write(f"{i}\t{query}\t{seq}\n")
    cells = sum(len(query) * len(s) for _, s, _ in db)

    gpu_out = os.path.join(work, "gpu_scores.txt")
    t0 = time.perf_counter()
    k_ms, t_ms = run_scorer([exe("sw_gpu"), "--in", pairs, "--out", gpu_out, "--repeat", "3",
                             "--version", args.version])
    wall = time.perf_counter() - t0
    scores = read_scores(gpu_out)
    gpu_ms = max(sorted(t_ms)[len(t_ms) // 2], 1e-3)
    gpu_name = subprocess.run([exe("devinfo"), "--name"], capture_output=True, text=True).stdout.strip()
    print(f"\nGPU ({gpu_name}, {args.version}): {gpu_ms:.1f} ms per search incl. transfers "
          f"({cells / (gpu_ms * 1e6):.0f} GCUPS, {cells / 1e9:.1f} G cells); program wall time {wall:.1f} s")

    order = sorted(range(len(db)), key=lambda i: -scores[i])
    best_random = max(scores[i] for i in range(len(db)) if not db[i][2]) if any(not d[2] for d in db) else 0
    print(f"\nTop {args.top} hits:")
    print(f"{'rank':>4}  {'score':>6}  {'entry':<22} note")
    for r, i in enumerate(order[:args.top], 1):
        print(f"{r:>4}  {scores[i]:>6}  {db[i][0]:<22} {db[i][2]}")

    planted = [i for i in range(len(db)) if db[i][2]]
    if planted:
        ranks = {i: order.index(i) + 1 for i in planted}
        found = all(r <= len(planted) for r in ranks.values())
        print(f"\nHighest score among {len(db) - len(planted)} unrelated sequences: {best_random}")
        print("All hidden homologs ranked above every unrelated sequence: " + ("YES" if found else "NO"))
        for i in sorted(planted, key=lambda i: ranks[i]):
            print(f"  rank {ranks[i]:>5}  score {scores[i]:>5}  {db[i][0]}")

    if args.cpu:
        cpu_out = os.path.join(work, "cpu_scores.txt")
        print("\nRunning the same search on one CPU core ...", flush=True)
        _, c_ms = run_scorer([exe("sw_cpu"), "--in", pairs, "--out", cpu_out, "--repeat", "1"])
        same = read_scores(cpu_out) == scores
        print(f"CPU (1 core): {c_ms[0] / 1000:.1f} s  ->  GPU is {c_ms[0] / gpu_ms:.0f}x faster; "
              f"scores identical: {'YES' if same else 'NO'}")


if __name__ == "__main__":
    main()
