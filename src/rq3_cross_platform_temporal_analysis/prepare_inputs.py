"""Build portable, bounded evidence packets from the unique-commit register."""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MAX_EVIDENCE = 9000
MAX_LINES_PER_FILE = 18
MAX_LINE = 300


def file_items(record):
    items = []
    clipped = False
    for key in ("file_path", "filename"):
        if record.get(key):
            operation = record.get("operation", record.get("status", ""))
            items.append(f"{operation} {record[key]}".strip())
            break
    patch = record.get("api_patch")
    if isinstance(patch, str) and patch:
        lines = [line for line in patch.splitlines() if line.startswith(("+", "-", "@@"))]
        clipped = len(lines) > MAX_LINES_PER_FILE
        items.extend(lines[:MAX_LINES_PER_FILE])
    return items, clipped


def make_packet(row, audit):
    items = []
    used = 0
    clipped = False
    sources = []

    def add(line, source, number=None):
        nonlocal used, clipped
        if len(line) > MAX_LINE:
            line = line[:MAX_LINE]
            clipped = True
        if used + len(line) + 60 > MAX_EVIDENCE:
            clipped = True
            return
        used += len(line) + 60
        items.append({"id": len(items) + 1, "source": source, "line": number, "text": line})

    for key in ("readable_diff_view_path", "saved_diff_path"):
        filename = row.get(key)
        if not filename or not Path(filename).is_file():
            continue
        sources.append(key)
        in_hunk = False
        changed_lines = 0
        with Path(filename).open(encoding="utf-8", errors="backslashreplace") as stream:
            for number, raw_line in enumerate(stream, 1):
                line = raw_line.rstrip("\r\n")
                if line.startswith(("diff --git ", "diff --cc ", "diff --combined ")):
                    in_hunk = False
                    changed_lines = 0
                    add(line, key, number)
                elif line.startswith("@@"):
                    in_hunk = True
                    if changed_lines < MAX_LINES_PER_FILE:
                        add(line, key, number)
                    else:
                        clipped = True
                elif in_hunk and line.startswith(("+", "-")):
                    changed_lines += 1
                    if changed_lines <= MAX_LINES_PER_FILE:
                        add(line, key, number)
                    else:
                        clipped = True
                elif not in_hunk and line.startswith(("Binary files ", "GIT binary patch", "rename from ", "rename to ", "new file mode ", "deleted file mode ", "old mode ", "new mode ")):
                    add(line, key, number)
                if used >= MAX_EVIDENCE - MAX_LINE - 60:
                    clipped = True
                    break
        break

    alt = row.get("alternate_file_evidence_path")
    metadata = audit.get((row["platform"], row["repository"].lower(), row["commit_hash"]))
    if metadata is None and alt and Path(alt).suffix.lower() == ".json" and Path(alt).is_file():
        metadata = json.loads(Path(alt).read_text(encoding="utf-8-sig"))
        if metadata.get("commit_hash") != row["commit_hash"] or metadata.get("repository", "").lower() != row["repository"].lower():
            raise ValueError(f"Alternate evidence does not match {row['record_id']}")
    if metadata:
        sources.append("alternate_file_evidence")
        for file in metadata.get("files", []):
            lines, partial = file_items(file)
            clipped |= partial
            for line in lines:
                add(line, "alternate_file_evidence")
            if used >= MAX_EVIDENCE - MAX_LINE - 60:
                clipped = True
                break
    return items, sources, clipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resume-prefix", type=Path, help="Optional snapshot of an interrupted gzip output for this same register")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    csv.field_size_limit(100000000)
    audit = {}
    if args.audit:
        for line in args.audit.read_text(encoding="utf-8-sig").splitlines():
            entry = json.loads(line)
            audit[entry["source"], entry["repository"].lower(), entry["commit_hash"]] = entry
    with args.register.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    identities = {(r["platform"], r["repository"].lower(), r["commit_hash"]) for r in rows}
    assert len(identities) == len({r["record_id"] for r in rows}) == len(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    strata = defaultdict(list)
    temp = args.output.with_suffix(".tmp")
    def prepare(row):
        evidence, sources, clipped = make_packet(row, audit)
        status = "MESSAGE_ONLY" if not evidence else "BOUNDED_EVIDENCE" if clipped else "SAVED_EVIDENCE"
        packet = {key: row[key] for key in (
            "record_id", "platform", "repository", "commit_hash", "linked_model_ids",
            "author_unix_timestamp", "collection_status", "diff_scope")}
        packet.update({
            "commit_message": row["commit_message"][:1500],
            "message_truncated": len(row["commit_message"]) > 1500,
            "evidence_status": status, "evidence_sources": sources,
            "evidence": evidence, "birefnet_reference": row["classification_categories"],
        })
        return packet

    with gzip.open(temp, "wt", encoding="utf-8", newline="\n", compresslevel=3) as stream:
        def write(packet):
            stream.write(json.dumps(packet, ensure_ascii=False) + "\n")
            status = packet["evidence_status"]
            counts[status] += 1
            stratum = "BIREFNET" if packet["birefnet_reference"] else status
            strata[packet["platform"], stratum].append(packet["record_id"])

        start = 0
        if args.resume_prefix:
            try:
                with gzip.open(args.resume_prefix, "rt", encoding="utf-8") as prefix:
                    for line in prefix:
                        if not line.endswith("\n"):
                            break
                        packet = json.loads(line)
                        row = rows[start]
                        for key in ("record_id", "platform", "repository", "commit_hash"):
                            if packet[key] != row[key]:
                                raise ValueError(f"Prefix differs from the register at row {start + 1}")
                        write(packet)
                        start += 1
            except EOFError:
                pass
            print(f"Reused {start:,} complete evidence packets", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for offset in range(start, len(rows), 128):
                for packet in pool.map(prepare, rows[offset:offset + 128]):
                    write(packet)
                if (offset - start) % 4096 == 0:
                    print(f"Prepared {min(offset + 128, len(rows)):,}/{len(rows):,} commits", flush=True)
    temp.replace(args.output)
    quotas = {"BIREFNET": 10, "SAVED_EVIDENCE": 25, "BOUNDED_EVIDENCE": 10, "MESSAGE_ONLY": 5}
    pilot = []
    for (platform, stratum), ids in sorted(strata.items()):
        ordered = sorted(ids, key=lambda value: hashlib.sha256(("gpu-pilot-v1:" + value).encode()).digest())
        pilot.extend(ordered[:quotas[stratum]])
    (args.output.parent / "pilot_ids.json").write_text(json.dumps(pilot, indent=2), encoding="utf-8")
    summary = {"unique_commits": len(rows), "evidence_status_counts": dict(counts), "pilot_rows": len(pilot),
               "pilot_method": "Deterministic stratification by platform, evidence availability and BiRefNet reference availability.",
               "register_sha256": hashlib.sha256(args.register.read_bytes()).hexdigest(),
               "max_evidence_budget": MAX_EVIDENCE, "max_changed_lines_per_file": MAX_LINES_PER_FILE}
    (args.output.parent / "input_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
