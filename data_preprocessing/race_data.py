"""Convert JSON Lines with one question or one distractor per line to BDG CSV."""
import argparse
import csv
import json
from pathlib import Path
from string import ascii_uppercase


def text(value, field):
    if isinstance(value, list) and all(isinstance(token, str) for token in value):
        value = " ".join(value)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} needs text or a non-empty list of tokens")
    return value.strip()


def parse(record):
    if not isinstance(record, dict):
        raise ValueError("expected one JSON object per line")
    article = text(record.get("article"), "article")
    question = text(record.get("question"), "question")
    if "options" in record and "distractor" not in record:
        options = record["options"]
        key = record.get("answer")
        if not isinstance(options, list) or not 2 <= len(options) <= 26:
            raise ValueError("options needs 2 to 26 choices")
        if not isinstance(key, str) or len(key) != 1 or key.upper() not in ascii_uppercase[:len(options)]:
            raise ValueError("answer must be the letter of one of the options")
        choices = [text(option, "option") for option in options]
        answer = choices.pop(ascii_uppercase.index(key.upper()))
    else:
        answer = text(record.get("answer_text"), "answer_text")
        choices = [text(record.get("distractor"), "distractor")]
    if answer in choices:
        raise ValueError("a distractor matches the correct answer")
    return (article, question, answer), choices


def read_questions(path, bart):
    groups = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                key, choices = parse(json.loads(line))
                reserved = ("</s>", "///") if bart else ("[SEP]", "</s>")
                if any(sep in value for sep in reserved for value in (*key, *choices)):
                    raise ValueError(f"reserved separator in text ({', '.join(reserved)})")
                # Repeated distractor rows belong to the same question and answer.
                group = groups.setdefault(key, {})
                group.update(dict.fromkeys(choices))
            except ValueError as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    if not groups:
        raise ValueError(f"{path}: no questions")
    return groups


def format_question(article, question, answer, choices, bart, tokenizer):
    sep = " </s> " if bart else " [SEP] "
    targets = (" /// " if bart else sep).join(choices)
    tail = sep + question + sep + answer
    if tokenizer is not None:
        limit = 1024 if bart else 512

        def fits(prefix):
            return len(tokenizer.tokenize(prefix + tail + sep + targets)) <= limit

        if not fits(article):
            # Find a fitting Unicode prefix. Decoding byte-level tokens can
            # leave a broken character and change whitespace in the answer.
            lo, hi = 0, len(article)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if fits(article[:mid].rstrip()):
                    lo = mid
                else:
                    hi = mid
            article = article[:lo].rstrip()
            if not article:
                raise ValueError(f"no room for article within {limit} tokens for {question[:80]!r}")
    return article + tail, targets


def convert(path, outdir, bart=False, tokenizer=None):
    groups = read_questions(path, bart)
    rows = []
    for (article, question, answer), choices in groups.items():
        source, targets = format_question(article, question, answer, choices, bart, tokenizer)
        rows.append((source, targets, answer, choices))
    outdir.mkdir(parents=True, exist_ok=True)
    for separate in (False, True):
        for with_answer in (False, True):
            suffix = ("dsep" if separate else "dall") + ("_a" if with_answer else "")
            name = f"{path.stem}_cqa_{suffix}" + ("_bart" if bart else "") + ".csv"
            destination = outdir / name
            with destination.open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                for source, targets, answer, choices in rows:
                    for target in (choices if separate else [targets]):
                        writer.writerow([source, target, answer] if with_answer else [source, target])
            print(destination)
    print(f"{len(groups)} questions, {sum(map(len, groups.values()))} distractors")


def main(bart=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("distractor"),
                        help="file or folder of line-delimited .json/.jsonl files")
    parser.add_argument("--outdir", type=Path, default=Path("processed_data"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plain", action="store_true", help="offline preview without token limits")
    mode.add_argument("--tokenizer", default="facebook/bart-base" if bart else "bert-base-cased",
                      help="Hugging Face tokenizer name or local directory")
    args = parser.parse_args()
    paths = [args.input] if args.input.is_file() else sorted(
        p for p in args.input.rglob("*") if p.is_file() and p.suffix in {".json", ".jsonl"})
    if not paths:
        parser.error(f"no input files under {args.input}")
    if len({p.stem for p in paths}) != len(paths):
        parser.error("duplicate input names would overwrite CSVs, use separate output folders")
    tokenizer = None
    if not args.plain:
        try:
            from transformers import AutoTokenizer
        except ImportError:
            parser.error("install transformers or use --plain for an offline preview")
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    try:
        for path in paths:
            convert(path, args.outdir, bart, tokenizer)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
