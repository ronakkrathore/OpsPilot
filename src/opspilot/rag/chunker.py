
import re
from dataclasses import dataclass, replace
import unicodedata
from opspilot.rag.pdf_extractor import ExtractedDocument


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    filename: str
    department: str
    page_start: int
    page_end: int
    chunk_index: int
    section_heading: str | None
    text: str

    @property
    def page_number(self) -> int:
        """Backward-compatible alias for the starting page."""
        return self.page_start


def _is_heading(line: str) -> bool:
    """Identify numbered document headings, excluding workflow steps."""
    line = line.strip()

    if not line:
        return False

    match = re.match(
        r"^(\d+(?:\.\d+)*\.?)\s+([A-Z][A-Za-z0-9 &(),/'-]{2,100})$",
        line,
    )

    if not match:
        return False

    raw_number = match.group(1)
    number = raw_number.rstrip(".")

    # Require a period after top-level section numbers.
    # Dotted subsection numbers such as 4.1 are also valid.
    if "." not in number and not raw_number.endswith("."):
        return False

    title = match.group(2).strip().lower()

    workflow_prefixes = {
        "request", "review", "sourcing", "approval",
        "order issuance", "receipt", "invoice",
        "verification", "payment", "processing",
        "completion", "step",
    }

    if any(
        title == prefix or title.startswith(prefix + " ")
        for prefix in workflow_prefixes
    ):
        return False

    return bool(re.fullmatch(r"\d+(?:\.\d+)*", number))


def _clean_line(line: str) -> str:
    """Normalize whitespace and remove unwanted control characters."""
    line = line.replace("\u00a0", " ")
    line = "".join(
        char for char in line
        if unicodedata.category(char) != "Cc" or char in "\t"
    )
    return " ".join(line.split())


def _get_heading_level(line: str) -> int:
    """Return the hierarchy level of a numbered heading."""
    match = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", line.strip())

    if not match:
        return 0

    return match.group(1).count(".") + 1


def _word_overlap(text: str, max_chars: int) -> str:
    """Return a suffix containing complete words only."""
    if max_chars <= 0:
        return ""

    selected_words = []

    for word in reversed(text.split()):
        candidate = " ".join([word] + selected_words)

        if len(candidate) > max_chars:
            break

        selected_words.insert(0, word)

    return " ".join(selected_words)


def _is_repeated_header(line: str) -> bool:
    normalized = line.strip()

    if normalized.upper() == "NORTHSTAR RETAIL PVT. LTD. INTERNAL DOCUMENT":
        return True

    # Standard document header containing document ID.
    if re.match(
        r"^NORTHSTAR RETAIL PVT\. LTD\.\s*\|\s*"
        r"[A-Z]+-[A-Z]+-\d+\s+INTERNAL\b",
        normalized,
        re.IGNORECASE,
    ):
        return True

    # Alternate controlled-document page header.
    if re.match(
        r"^NORTHSTAR RETAIL PVT\. LTD\.\s*\|\s*"
        r"CONTROLLED DOCUMENT PAGE \d+$",
        normalized,
        re.IGNORECASE,
    ):
        return True

    # Version, effective date and page-number header.
    if re.match(
        r"^VERSION\s+\d+(?:\.\d+)?\s*\|\s*"
        r"EFFECTIVE\s+\d{1,2}\s+[A-Z]+\s+\d{4}\s+PAGE\s+\d+$",
        normalized,
        re.IGNORECASE,
    ):
        return True

    return False


def _clean_page_text(text: str) -> list[str]:
    """
    Remove repeated document headers and footers, then split into paragraphs.
    """
    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            cleaned_lines.append("")
            continue

        # Remove repeated company header/footer lines.
        if line == "NORTHSTAR RETAIL PVT. LTD. INTERNAL DOCUMENT":
            continue

        if re.match(
            r"^Northstar Retail Pvt\. Ltd\. \| Controlled Document Page \d+$",
            line,
            re.IGNORECASE,
        ):
            continue

        cleaned_lines.append(line)

    # Rejoin PDF-wrapped lines while preserving paragraph boundaries.
    paragraphs = []
    current_lines = []

    for line in cleaned_lines:
        if not line:
            if current_lines:
                paragraphs.append(" ".join(current_lines))
                current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        paragraphs.append(" ".join(current_lines))

    return paragraphs



def _split_long_text(text: str, max_chars: int) -> list[str]:
    """Split oversized text at sentence and word boundaries."""
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    pieces = []
    current = ""

    for sentence in sentences:
        if not sentence:
            continue

        if len(sentence) > max_chars:
            if current:
                pieces.append(current)
                current = ""

            words = sentence.split()
            segment = ""

            for word in words:
                # Extremely long tokens cannot be split at word boundaries.
                if len(word) > max_chars:
                    if segment:
                        pieces.append(segment)
                        segment = ""

                    for start in range(0, len(word), max_chars):
                        pieces.append(word[start:start + max_chars])

                    continue

                candidate = f"{segment} {word}".strip()

                if len(candidate) > max_chars and segment:
                    pieces.append(segment)
                    segment = word
                else:
                    segment = candidate

            if segment:
                current = segment

            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) > max_chars and current:
            pieces.append(current)
            current = sentence
        else:
            current = candidate

    if current:
        pieces.append(current)

    return pieces




def _build_page_chunks(
    paragraphs: list[tuple[str, str | None]],
    max_chars: int,
    overlap_chars: int,
) -> list[tuple[str, str | None]]:
    """
    Group paragraphs into size-limited chunks.

    Each paragraph carries its own section heading.
    Chunks do not overlap across section boundaries.
    """
    chunks = []
    current_parts = []
    current_heading = None

    def flush():
        nonlocal current_parts, current_heading

        if current_parts:
            chunk_text = "\n\n".join(current_parts)
            chunks.append((chunk_text, current_heading))

        current_parts = []
        current_heading = None

    for paragraph, heading in paragraphs:
        paragraph = paragraph.strip()

        if not paragraph:
            continue

        # Do not combine different sections into one chunk.
        if current_parts and heading != current_heading:
            flush()

        # Split oversized paragraphs independently.
                # Split oversized paragraphs while preserving preceding
        # content from the same section.
        if len(paragraph) > max_chars:
            if current_parts and heading == current_heading:
                paragraph = "\n\n".join(current_parts + [paragraph])
                current_parts = []
                current_heading = None
            else:
                flush()

            pieces = _split_long_text(paragraph, max_chars)

            for piece in pieces:
                if len(piece) > max_chars:
                    raise ValueError(
                        f"Paragraph splitting exceeded max_chars: {len(piece)}"
                    )

                chunks.append((piece, heading))

            continue

        if not current_parts:
            current_heading = heading
            current_parts = [paragraph]
            continue

        candidate = "\n\n".join(current_parts + [paragraph])

        if len(candidate) <= max_chars:
            current_parts.append(paragraph)
            continue

        # Save the current chunk before starting another.
        previous_text = "\n\n".join(current_parts)
        flush()

        # Add overlap only when it fits within the strict size limit.
        available_overlap = max(
            0,
            min(overlap_chars, max_chars - len(paragraph) - 2),
        )

        overlap = _word_overlap(previous_text, available_overlap)

        if overlap and len(overlap) + 2 + len(paragraph) <= max_chars:
            current_parts = [overlap, paragraph]
        else:
            current_parts = [paragraph]

        current_heading = heading

    flush()

    return chunks


def chunk_document(
    document: ExtractedDocument,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """
    Convert an extracted PDF into page-aware, section-aware chunks.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be greater than zero")

    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError(
            "overlap_chars must be non-negative and smaller than max_chars"
        )

    chunks = []
    current_heading = None
    parent_heading = None
    pending_parent_heading = None
    chunk_index = 0

    for page_number, page_text in enumerate(document.pages, start=1):
        page_paragraphs = []
        current_lines = []

        def flush_paragraph():
            if current_lines:
                paragraph = " ".join(current_lines).strip()

                if paragraph:
                    page_paragraphs.append(
                        (paragraph, current_heading)
                    )

                current_lines.clear()

        for raw_line in page_text.splitlines():
            line = _clean_line(raw_line)

            if not line:
                flush_paragraph()
                continue

            if _is_repeated_header(line):
                continue

            if _is_heading(line):
                flush_paragraph()

                level = _get_heading_level(line)

                if level == 1:
                    # Preserve a previous heading if it had no body
                    # before the next top-level heading appeared.
                    if pending_parent_heading:
                        page_paragraphs.append(
                            (pending_parent_heading, current_heading)
                        )

                    current_heading = line
                    parent_heading = line
                    pending_parent_heading = line

                else:
                    current_heading = line

                    # Attach the parent heading to the subsection
                    # rather than emitting it as a separate chunk.
                    if parent_heading:
                        heading_text = f"{parent_heading}\n{line}"
                    else:
                        heading_text = line

                    page_paragraphs.append(
                        (heading_text, current_heading)
                    )

                    pending_parent_heading = None

            else:
               # Keep the heading with the body paragraph that follows it.
                if pending_parent_heading:
                    current_lines.append(pending_parent_heading)
                    pending_parent_heading = None

                current_lines.append(line)


        flush_paragraph()

        

        page_chunks = _build_page_chunks(
            paragraphs=page_paragraphs,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

        for page_chunk_index, (chunk_text, section_heading) in enumerate(page_chunks):
            chunk_text = chunk_text.strip()

            if not chunk_text:
                continue

            if len(chunk_text) > max_chars:
                raise ValueError(
                    f"Chunk exceeds maximum size: {len(chunk_text)} "
                    f"characters in {document.document_id}"
                )

            # Merge a clear sentence continuation from the previous page.
            if (
                page_chunk_index == 0
                and chunks
                and chunks[-1].page_end == page_number - 1
                and chunks[-1].section_heading == section_heading
                and chunk_text[0].islower()
                and not re.search(r'[.!?]["\')\]]?$', chunks[-1].text.rstrip())
            ):
                previous_chunk = chunks[-1]
                merged_text = previous_chunk.text.rstrip() + " " + chunk_text

                if len(merged_text) <= max_chars:
                    chunks[-1] = replace(
                        previous_chunk,
                        page_end=page_number,
                        text=merged_text,
                    )
                    continue

            chunks.append(
                DocumentChunk(
                    chunk_id=(
                        f"{document.document_id}-"
                        f"P{page_number:03d}-C{chunk_index:04d}"
                    ),
                    document_id=document.document_id,
                    filename=document.filename,
                    department=document.department,
                    page_start=page_number,
                    page_end=page_number,
                    chunk_index=chunk_index,
                    section_heading=section_heading,
                    text=chunk_text,
                )
            )

            chunk_index += 1

    # Retain a final heading only if it was not followed by body text
    # or a subsection.
    if pending_parent_heading:
        final_page = len(document.pages)

        chunks.append(
            DocumentChunk(
                chunk_id=(
                    f"{document.document_id}-"
                    f"P{final_page:03d}-C{chunk_index:04d}"
                ),
                document_id=document.document_id,
                filename=document.filename,
                department=document.department,
                page_start=final_page,
                page_end=final_page,
                chunk_index=chunk_index,
                section_heading=current_heading,
                text=pending_parent_heading,
            )
        )

    return chunks




def chunk_documents(
    documents: list[ExtractedDocument],
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[DocumentChunk]:
    """Chunk a collection of extracted documents."""
    all_chunks = []

    for document in documents:
        all_chunks.extend(
            chunk_document(
                document,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )

    return all_chunks
