"""Small ranked retrieval system over CACM: TF-IDF cosine over stemmed terms, evaluated with the official qrels."""

import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Document cleaning copied from ../seminar-4/src/ir.py (separate uv project, no cross-import).
TAGS = re.compile(r"</?(html|pre)>")
CITATION = re.compile(r"^\d+\t\d+\t\d+$")
RECORD = re.compile(r"^CA\d{6}")
DATE = re.compile(r"^(CACM )?\w+ ?,? ?\d{4}$")
WORD = re.compile(r"[a-z]+")
QUERY = re.compile(r"<DOCNO>\s*(\d+)\s*</DOCNO>(.*?)</DOC>", re.S)

STOP = set(stopwords.words("english"))
# Request boilerplate: words describing the request, not the topic. Already stemmed; queries only.
INFO_NEED_STOP = {
    "articl", "paper", "interest", "want", "find", "describ", "discuss", "deal",
    "exist", "inform", "pleas", "relat", "concern", "look", "need", "use", "work",
    "method", "techniqu", "problem", "also", "would", "like", "etc",
}

stem = lru_cache(maxsize=None)(PorterStemmer().stem)


def clean(text: str) -> str:
    """Tag-stripped text without citation, record and date lines."""
    lines = TAGS.sub("", text).splitlines()
    return "\n".join(l for l in lines if not (CITATION.match(s := l.strip()) or RECORD.match(s) or DATE.match(s)))


def terms(text: str) -> list[str]:
    """Lowercase, [a-z]+ tokens, drop stop words and 1-letter tokens, Porter-stem."""
    return [stem(t) for t in WORD.findall(text.lower()) if len(t) > 1 and t not in STOP]


def query_terms(text: str, boilerplate: bool = True) -> list[str]:
    """Document pipeline + removal of request boilerplate. Duplicates kept (= query tf)."""
    ts = terms(text)
    return [t for t in ts if t not in INFO_NEED_STOP] if boilerplate else ts


def weight(tf: int, df: int, n: int) -> float:
    return (1 + math.log(tf)) * math.log(n / df)


@dataclass
class RR:
    index: dict[str, dict[str, int]]  # stemmed term -> {doc_id: raw tf}
    norms: dict[str, float]  # doc_id -> |d|

    @classmethod
    def from_texts(cls, texts: dict[str, str]):
        index: dict[str, dict[str, int]] = {}
        for d, text in texts.items():
            for t, n in Counter(terms(clean(text))).items():
                index.setdefault(t, {})[d] = n
        n = len(texts)
        sq = dict.fromkeys(texts, 0.0)
        for postings in index.values():
            for d, tf in postings.items():
                sq[d] += weight(tf, len(postings), n) ** 2
        return cls(index, {d: math.sqrt(s) for d, s in sq.items()})

    @classmethod
    def build(cls, path: str | Path):
        return cls.from_texts({f.stem: f.read_text(encoding="utf-8", errors="replace") for f in sorted(Path(path).glob("CACM-*.html"))})

    @property
    def n(self) -> int:
        return len(self.norms)

    def rank(self, q_terms: list[str]) -> list[tuple[str, float]]:
        """Term-at-a-time cosine; only postings of query terms are read. Unknown terms dropped."""
        wq = {t: weight(tf, len(self.index[t]), self.n) for t, tf in Counter(q_terms).items() if t in self.index}
        q_norm = math.sqrt(sum(w * w for w in wq.values()))
        acc: dict[str, float] = {}
        for t, w in wq.items():
            postings = self.index[t]
            for d, tf in postings.items():
                acc[d] = acc.get(d, 0.0) + w * weight(tf, len(postings), self.n)
        # ponytail: a term in every doc has idf 0 -> score 0, dropped by the > 0 filter
        scored = [(d, s / (q_norm * self.norms[d])) for d, s in acc.items() if s > 0]
        return sorted(scored, key=lambda x: (-x[1], x[0]))

    def search(self, need: str, boilerplate: bool = True) -> list[tuple[str, float]]:
        return self.rank(query_terms(need, boilerplate))


def parse_queries(text: str) -> dict[int, str]:
    return {int(q): " ".join(body.split()) for q, body in QUERY.findall(text)}


def parse_qrels(text: str) -> dict[int, set[str]]:
    rel: dict[int, set[str]] = {}
    for line in text.splitlines():
        if line.strip():
            q, _, d, _ = line.split()  # qrels write CACM-950, files are CACM-0950
            rel.setdefault(int(q), set()).add(f"CACM-{int(d.split('-')[1]):04d}")
    return rel


def precision_at(results: list[tuple[str, float]], relevant: set[str], k: int) -> float:
    """Divides by k even when fewer than k docs are returned."""
    return sum(d in relevant for d, _ in results[:k]) / k


def r_precision(results: list[tuple[str, float]], relevant: set[str]) -> float:
    return precision_at(results, relevant, len(relevant))


if __name__ == "__main__":
    toy = {
        "D1": "<html><pre>\nCompilers for the TSS system\n\nA compiler running under TSS on an IBM machine.\n\n"
        "CACM May, 1970\n\nSmith, A.\n\nCA700501 JB March 1, 1978\n\n1\t5\t1\n</pre></html>",
        "D2": "<html><pre>\nA sorting system\n\nThe system sorts records; a system of many parts.\n\n"
        "CACM June, 1971\n\nJones, B.\n\nCA710601 JB March 1, 1978\n</pre></html>",
        "D3": "<html><pre>\nInformation retrieval\n\nRetrieval of information from files.\n\n"
        "CACM July, 1972\n\nCA720701 JB March 1, 1978\n</pre></html>",
    }
    rr = RR.from_texts(toy)
    assert not {"the", "for", "on", "an", "of"} & rr.index.keys(), "stop words indexed"
    assert not {"cacm", "may", "june", "jb", "march", "ca"} & rr.index.keys(), "bookkeeping lines indexed"
    assert "a" not in rr.index and "b" not in rr.index, "1-letter tokens indexed"
    assert rr.index["compil"] == {"D1": 2}, "compiler/compilers not merged"
    assert "inform" in rr.index and "smith" in rr.index  # docs keep boilerplate words and authors
    q = query_terms("What articles exist which deal with TSS (Time Sharing System) information?")
    assert q == ["tss", "time", "share", "system"], q
    assert "inform" in query_terms("information", boilerplate=False)
    res = rr.search("tss system")  # tss in D1 only (rare), system in D1 + D2
    assert res[0][0] == "D1" and all(0 < s <= 1 + 1e-9 for _, s in res), res
    assert rr.search("zebra unicorn") == [] and rr.search("the of") == []
    assert precision_at([("D1", 1.0), ("D2", 0.5)], {"D1"}, 3) == 1 / 3
    assert r_precision([("D1", 1.0), ("D2", 0.5), ("D3", 0.1)], {"D1", "D3"}) == 0.5
    assert parse_queries("<DOC>\n<DOCNO> 7 </DOCNO>\n\n Hello\nworld \n</DOC>\n") == {7: "Hello world"}
    assert parse_qrels("1 Q0 CACM-1410 1\n1 Q0 CACM-950 1\n") == {1: {"CACM-1410", "CACM-0950"}}
    print("self-check ok")
