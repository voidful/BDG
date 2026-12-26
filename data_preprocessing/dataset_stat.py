"""Check BDG training CSVs and report lengths in words and punctuation."""
import argparse
import csv
from pathlib import Path
import re


def length(value):
    return len(re.findall(r"\w+|[^\s\w]", value))


def summarize(path):
    articles = questions = answers = distractors = count = rows = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        for rows, row in enumerate(csv.reader(source), 1):
            if len(row) not in (2, 3):
                raise ValueError(f"{path} row {rows}: expected 2 or 3 columns")
            bart = "</s>" in row[0]
            fields = row[0].split("</s>" if bart else "[SEP]")
            choices = row[1].split("///" if bart else "[SEP]")
            if len(fields) != 3 or not all(x.strip() for x in fields + choices):
                raise ValueError(f"{path} row {rows}: check CQA separators and empty fields")
            article, question, answer = fields
            # Historical WordPiece exports can add spaces around punctuation.
            if len(row) == 3 and "".join(answer.split()) != "".join(row[2].split()):
                raise ValueError(f"{path} row {rows}: inconsistent answer")
            articles += length(article)
            questions += length(question)
            answers += length(answer)
            count += len(choices)
            distractors += sum(map(length, choices))
    if not rows:
        raise ValueError(f"{path}: empty CSV")
    print(f"===== {path} =====")
    print("number of data", rows)
    print("average article_length", articles / rows)
    print("average question_length", questions / rows)
    print("average distractor_length", distractors / count)
    print("average distractor_num", count / rows)
    print("average ans_length", answers / rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="*", help="defaults to processed_data/*.csv")
    args = parser.parse_args()
    files = args.files or sorted(Path("processed_data").glob("*.csv"))
    if not files:
        parser.error("no CSVs to inspect")
    try:
        for path in files:
            summarize(path)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
