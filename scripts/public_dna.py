#!/usr/bin/env python3
"""Prepare the proposal's synthetic/public DNA grid, including million-base pairs.

  python scripts/public_dna.py --download
  python scripts/public_dna.py --datasets synthetic --lens 1000 --pairs 1

Public pairs are unmodified windows from two versioned NCBI genomes. Provenance
includes source URLs, FASTA hashes, input hashes and the exact window coordinates.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import sys
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.gen_seqs import mutate

DEFAULT_LENS = "1000,10000,100000,1000000"
DEFAULT_PAIRS = "1,4"


def positive_list(text):
    values = [int(x) for x in text.split(",")]
    if not values or any(x < 1 for x in values) or len(set(values)) != len(values):
        raise ValueError("lengths and batch sizes must be distinct positive integers")
    return values


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_genome(path, accession):
    lines = [line.strip() for line in Path(path).read_text(encoding="ascii").splitlines() if line.strip()]
    headers = [line for line in lines if line.startswith(">")]
    fields = headers[0][1:].split() if headers else []
    if len(headers) != 1 or not fields or fields[0] != accession or not lines[0].startswith(">"):
        raise ValueError(f"{path}: expected exactly the FASTA record {accession}")
    sequence = "".join(line.strip() for line in lines if line and not line.startswith(">")).upper()
    if not sequence or set(sequence) - set("ACGTN"):
        raise ValueError(f"{path}: empty or unsupported DNA alphabet (expected ACGTN)")
    return headers[0][1:], sequence


def load_public(public_dir, download=False):
    public_dir = Path(public_dir)
    public_dir.mkdir(parents=True, exist_ok=True)
    sources = json.loads((ROOT / "data/public_sources.json").read_text(encoding="utf-8"))
    genomes, provenance = [], []
    for source in sources:
        accession = source["accession"]
        fasta = public_dir / f"{accession}.fasta"
        metadata = public_dir / f"{accession}.json"
        if not fasta.is_file():
            if not download:
                raise ValueError(f"missing {fasta}; run scripts/public_dna.py --download")
            print(f"Downloading {accession} from NCBI ...", flush=True)
            request = Request(source["fasta_url"], headers={"User-Agent": "CPE393-Smith-Waterman/1.0"})
            with urlopen(request, timeout=30) as response:
                data = response.read(20_000_001)
            if len(data) > 20_000_000:
                raise ValueError(f"unexpectedly large FASTA response for {accession}")
            pending = fasta.with_suffix(".download")
            pending.write_bytes(data)
            header, sequence = read_genome(pending, accession)
            pending.replace(fasta)
            save_json(metadata, {**source, "fasta_header": header, "length": len(sequence),
                                 "sha256": sha256(fasta), "retrieved_utc": datetime.now(timezone.utc).isoformat()})
        header, sequence = read_genome(fasta, accession)
        digest = sha256(fasta)
        record = {**source, "fasta_header": header, "length": len(sequence), "sha256": digest}
        if metadata.is_file():
            old = json.loads(metadata.read_text(encoding="utf-8"))
            if old.get("sha256") != digest:
                raise ValueError(f"cached FASTA hash differs from its provenance: {fasta}")
            record["retrieved_utc"] = old.get("retrieved_utc")
        genomes.append(sequence)
        provenance.append(record)
    return genomes, provenance


def prepare_grid(out_dir, lengths, batches, datasets, public_dir, download=False):
    if not datasets or set(datasets) - {"synthetic", "public"} or len(set(datasets)) != len(datasets):
        raise ValueError("datasets must be synthetic, public, or synthetic,public")
    if any(x <= 0 or x > 1_000_000 for x in lengths) or any(x <= 0 for x in batches):
        raise ValueError("lengths must be 1..1000000 and batch sizes must be positive")
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    genomes, provenance = load_public(public_dir, download) if "public" in datasets else ([], [])
    if genomes and max(lengths) > min(map(len, genomes)):
        raise ValueError("a requested window exceeds a public genome's length")
    cases = []
    for dataset in datasets:
        for pairs in batches:
            for length in lengths:
                seed = 1_000_000 + pairs * 10_000 + length
                rng = random.Random(seed)
                case_id = f"{dataset}_b{pairs}_l{length}"
                path = out_dir / f"{case_id}.txt"
                windows, cells, longest = [], 0, 0
                with path.open("w", encoding="ascii", newline="\n") as f:
                    f.write(f"# {case_id}; seed={seed}; scoring=+2,-1,-2\n")
                    for p in range(pairs):
                        if dataset == "synthetic":
                            a = "".join(rng.choices("ACGT", k=length))
                            b = mutate(rng, a, 0.15)
                        else:
                            start = rng.randrange(min(map(len, genomes)) - length + 1)
                            a, b = (sequence[start:start + length] for sequence in genomes)
                            windows.append({"pair_id": f"p{p:06d}", "a_start": start, "a_end": start + length,
                                            "b_start": start, "b_end": start + length})
                        f.write(f"p{p:06d}\t{a}\t{b}\n")
                        cells += len(a) * len(b)
                        longest = max(longest, len(a), len(b))
                cases.append({"id": case_id, "dataset": dataset, "n_pairs": pairs, "seq_len": length,
                              "max_seq_len": longest, "seed": seed, "cells": cells,
                              "input": str(path), "sha256": sha256(path), "windows": windows})
                print(f"Prepared {case_id}: {cells:,} cells", flush=True)
    manifest = {"format_version": 1, "scoring": {"match": 2, "mismatch": -1, "gap": -2},
                "public_sources": provenance, "cases": cases}
    save_json(out_dir / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lens", default=DEFAULT_LENS)
    parser.add_argument("--pairs", default=DEFAULT_PAIRS)
    parser.add_argument("--datasets", default="synthetic,public")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/generated/full_scope")
    parser.add_argument("--public-dir", type=Path, default=ROOT / "data/generated/public")
    parser.add_argument("--download", action="store_true", help="download missing versioned NCBI FASTA records")
    args = parser.parse_args()
    try:
        manifest = prepare_grid(args.out_dir, positive_list(args.lens), positive_list(args.pairs),
                                args.datasets.split(","), args.public_dir, args.download)
    except (ValueError, OSError) as e:
        parser.exit(1, f"error: {e}\n")
    print(f"Prepared {len(manifest['cases'])} inputs.")


if __name__ == "__main__":
    main()
