import re
from zipfile import ZipFile


def extract(path, kind):
    if kind in ("md", "txt", "markdown"):
        raw = path.read_text(encoding="utf-8-sig")
        if any(ord(c) < 32 and c not in "\t\n\r\f" for c in raw):
            raise ValueError("Binary text file")
        pages = [raw]
    elif kind == "pdf":
        import pymupdf

        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass:
                raise ValueError("Invalid or locked PDF")
            pages = [p.get_text() for p in pdf]
            if sum(len(re.findall(r"\w", p)) for p in pages) < 4:
                raise ValueError("OCR required for scanned or empty PDF")
    elif kind == "docx":
        from docx import Document
        from docx.table import Table

        with ZipFile(path) as z:
            if sum(f.file_size for f in z.infolist()) > 100_000_000:
                raise ValueError("Expanded DOCX too large")
        parts = []
        for block in Document(path).iter_inner_content():
            if isinstance(block, Table):
                parts.extend(" | ".join(c.text for c in r.cells) for r in block.rows)
            else:
                parts.append(
                    (
                        "# "
                        if block.style and block.style.name.startswith("Heading")
                        else ""
                    )
                    + block.text
                )
        pages = ["\n".join(parts)]
    else:
        raise ValueError("Unsupported file")
    if not any(p.strip() for p in pages):
        raise ValueError("No extractable text")
    return [re.sub(r"[ \t]+(?=\n)", "", p) for p in pages]


def chunks(pages, kind, tokenizer, size, overlap):
    section = ""
    position = 0
    for number, page in enumerate(pages, 1):
        boundaries = sorted(
            {0, len(page), *(m.start() for m in re.finditer(r"(?m)^#{1,6} +", page))}
        )
        for a, b in zip(boundaries, boundaries[1:]):
            block = page[a:b]
            if block.startswith("#"):
                section = block.splitlines()[0].lstrip("# ")[:180]
            spans = tokenizer(
                block,
                add_special_tokens=False,
                return_offsets_mapping=True,
                verbose=False,
            )["offset_mapping"]
            i = 0
            while i < len(spans):
                j = min(i + size, len(spans))
                if j < len(spans):
                    for k in range(j, i + max(overlap + 1, size * 2 // 3), -1):
                        if (
                            "\n" in block[spans[k - 1][1] : spans[k][0]]
                            or block[spans[k - 1][1] - 1] in ".!?"
                        ):
                            j = k
                            break
                while j > i:
                    start, end = a + spans[i][0], a + spans[j - 1][1]
                    body = page[start:end]
                    count = len(tokenizer.encode(body, add_special_tokens=False))
                    if count <= size:
                        break
                    j -= 1
                if j == i:
                    raise ValueError("Token cannot fit chunk")
                if body.strip():
                    yield dict(
                        body=body,
                        start=start,
                        end=end,
                        page=number if kind == "pdf" else None,
                        line=page.count("\n", 0, start) + 1,
                        section=section,
                        tokens=count,
                        position=position,
                    )
                    position += 1
                if j == len(spans):
                    break
                i = max(i + 1, j - overlap)
