import re

from app.ingest import chunks


class Words:
    def __call__(self, text, **kw):
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}

    def encode(self, text, **kw):
        return text.split()


def test_overlap():
    page = " ".join(str(i) for i in range(25))
    rows = list(chunks([page], "txt", Words(), 10, 3))
    assert rows[1]["body"].startswith("7 8 9 ")
    assert all(
        page[r["start"] : r["end"]] == r["body"] and r["tokens"] <= 10 for r in rows
    )
