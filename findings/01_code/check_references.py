"""Look up DOI metadata without sending manuscript text to the resolver."""

from concurrent.futures import ThreadPoolExecutor
import csv
from difflib import SequenceMatcher
import re

from docx import Document
import requests

from audit_data import ROOT


def lookup(entry):
    n, text = entry
    row = {"reference": n, "manuscript_entry": text}
    pattern = re.search(r"https?://doi.org/(10\.\S+)", text)
    if pattern is None:
        return row | {"status": "non-DOI reference, manual check"}
    doi = pattern.group(1).rstrip(".,;")
    row["doi"] = doi
    try:
        reply = requests.get(f"https://api.crossref.org/works/{doi}", timeout=(5, 12))
        row["http_status"] = reply.status_code
        if not reply.ok:
            return row | {"status": "provider lookup unsuccessful"}
        metadata = reply.json()["message"]
        title = metadata.get("title", [""])[0]
        cleaned = lambda value: re.sub(r"\W+", " ", re.sub(r"<[^>]+>", "", value.lower())).strip()
        score = SequenceMatcher(a=cleaned(title), b=cleaned(text), autojunk=False).find_longest_match().size
        return row | {
            "status": "metadata obtained",
            "registered_title": title,
            "title_coverage": round(score / max(len(cleaned(title)), 1), 3),
            "registered_volume": metadata.get("volume"),
            "registered_pages": metadata.get("page") or metadata.get("article-number"),
        }
    except (requests.RequestException, ValueError, KeyError) as exc:
        return row | {"status": type(exc).__name__}


def main():
    original = Document(ROOT / "materials-4789655-revision (1).docx")
    refs = [p.text for p in original.paragraphs if p.style.name == "Bibliographic entry"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lookup, enumerate(refs, 1)))
    path = ROOT / "findings/00_audit/reference_metadata.csv"
    fields = list(dict.fromkeys(key for row in results for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(results)
    for row in results:
        print(row["reference"], row["status"], row.get("title_coverage", ""), row.get("registered_pages", ""))


if __name__ == "__main__":
    main()
