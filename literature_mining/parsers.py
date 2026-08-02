from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf as fitz
from bs4 import BeautifulSoup, Tag


SECTION_TAGS = {"sec", "section", "article-section"}
TITLE_TAGS = {"title", "heading", "head", "section-title", "sectitle"}
PARAGRAPH_TAGS = {"p", "para", "paragraph"}
TABLE_TAGS = {"table", "table-wrap", "tablewrapper"}
FIGURE_TAGS = {"fig", "figure"}
IMAGE_TAGS = {"graphic", "inline-graphic", "image", "imageobject", "img"}
BODY_TAGS = {"body", "article-body", "fulltext", "full-text"}


def _tag_name(tag: Optional[Tag]) -> str:
    return tag.name.split(":")[-1].lower() if tag is not None and tag.name else ""


def _find_first_child(tag: Tag, names: set[str]) -> Optional[Tag]:
    return tag.find(
        lambda item: isinstance(item, Tag) and _tag_name(item) in names,
        recursive=False,
    )


def _find_ancestor(tag: Tag, names: set[str]) -> Optional[Tag]:
    parent = tag.parent
    while isinstance(parent, Tag):
        if _tag_name(parent) in names:
            return parent
        parent = parent.parent
    return None


def _get_attribute(tag: Optional[Tag], names: set[str]) -> Optional[str]:
    if tag is None:
        return None
    for key, value in tag.attrs.items():
        normalized = str(key).split(":")[-1].lower()
        if normalized in names and value:
            return str(value)
    return None


def parse_xml(xml_path: str, source: str = "unknown") -> Dict[str, Any]:
    """Parse publisher XML into a unified document structure."""
    with open(xml_path, "r", encoding="utf-8", errors="ignore") as file:
        soup = BeautifulSoup(file.read(), "xml")

    body = soup.find(lambda tag: isinstance(tag, Tag) and _tag_name(tag) in BODY_TAGS)
    root = body or soup
    sections: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    figures: List[Dict[str, Any]] = []
    section_map: Dict[int, Dict[str, Any]] = {}
    paragraph_index = 0

    paragraphs = root.find_all(
        lambda tag: isinstance(tag, Tag) and _tag_name(tag) in PARAGRAPH_TAGS
    )
    for paragraph in paragraphs:
        if _find_ancestor(paragraph, TABLE_TAGS | FIGURE_TAGS):
            continue
        text = paragraph.get_text(" ", strip=True)
        if len(text) < 40:
            continue
        section_tag = _find_ancestor(paragraph, SECTION_TAGS)
        section_key = id(section_tag) if section_tag is not None else 0
        if section_key not in section_map:
            title_tag = _find_first_child(section_tag, TITLE_TAGS) if section_tag is not None else None
            section_name = title_tag.get_text(" ", strip=True) if title_tag is not None else "Body"
            section = {"name": section_name or "Section", "paragraphs": []}
            section_map[section_key] = section
            sections.append(section)
        paragraph_index += 1
        section_map[section_key]["paragraphs"].append({"id": f"p{paragraph_index}", "text": text})

    table_tags = root.find_all(
        lambda tag: isinstance(tag, Tag) and _tag_name(tag) in TABLE_TAGS
    )
    for table in table_tags:
        if _find_ancestor(table, TABLE_TAGS):
            continue
        caption_tag = table.find(
            lambda tag: isinstance(tag, Tag) and _tag_name(tag) in {"caption", "title", "label"}
        )
        caption = caption_tag.get_text(" ", strip=True) if caption_tag else ""
        content = table.get_text(" ", strip=True)
        if len(content) >= 40:
            tables.append({
                "id": f"table{len(tables) + 1}",
                "caption": caption,
                "content_text": content,
            })

    figure_tags = root.find_all(
        lambda tag: isinstance(tag, Tag) and _tag_name(tag) in FIGURE_TAGS
    )
    for figure in figure_tags:
        if _find_ancestor(figure, FIGURE_TAGS):
            continue
        caption_tag = figure.find(
            lambda tag: isinstance(tag, Tag) and _tag_name(tag) in {"caption", "title", "label"}
        )
        image_tag = figure.find(
            lambda tag: isinstance(tag, Tag) and _tag_name(tag) in IMAGE_TAGS
        )
        figures.append({
            "id": figure.get("id") or figure.get("ID") or f"fig{len(figures) + 1}",
            "caption": caption_tag.get_text(" ", strip=True) if caption_tag else "",
            "image_ref": _get_attribute(image_tag, {"href", "fileref", "src"}),
        })

    return {
        "source": source,
        "format": "xml",
        "path": xml_path,
        "sections": sections,
        "tables": tables,
        "figures": figures,
    }


def parse_pdf(pdf_path: str, source: str = "unknown") -> Dict[str, Any]:
    """Parse a PDF into a unified document structure."""
    paragraphs: List[Dict[str, Any]] = []
    tables: List[Dict[str, Any]] = []
    figures: List[Dict[str, Any]] = []
    paragraph_index = 0

    with fitz.open(pdf_path) as document:
        for page_index, page in enumerate(document):
            blocks = sorted(page.get_text("blocks"), key=lambda block: (block[1], block[0]))
            for block in blocks:
                text = block[4].strip()
                if len(text) < 60:
                    continue
                paragraph_index += 1
                paragraphs.append({"id": f"p{paragraph_index}", "text": text, "page": page_index})
                for line in text.splitlines():
                    line = line.strip()
                    lower = line.lower()
                    if len(line) >= 20 and (lower.startswith("fig.") or lower.startswith("figure ")):
                        figures.append({
                            "id": f"fig{len(figures) + 1}",
                            "caption": line,
                            "page": page_index,
                        })
            if hasattr(page, "find_tables"):
                try:
                    for table in page.find_tables().tables:
                        content = "\n".join(
                            " | ".join(str(cell or "").strip() for cell in row)
                            for row in table.extract()
                        )
                        if len(content) >= 40:
                            tables.append({
                                "id": f"table{len(tables) + 1}",
                                "caption": "",
                                "content_text": content,
                                "page": page_index,
                            })
                except Exception:
                    pass

    return {
        "source": source,
        "format": "pdf",
        "path": pdf_path,
        "sections": [{"name": "FullText", "paragraphs": paragraphs}],
        "tables": tables,
        "figures": figures,
    }


def parse_fulltext(file_path: str, source: str = "unknown") -> Dict[str, Any]:
    """Detect the downloaded format and use the matching parser."""
    path = Path(file_path)
    with path.open("rb") as file:
        header = file.read(1024).lstrip()
    if header.startswith(b"%PDF-"):
        return parse_pdf(str(path), source)
    if path.suffix.lower() == ".xml" or header.startswith(b"<?xml"):
        return parse_xml(str(path), source)
    raise ValueError(f"Unsupported or invalid full-text file: {path}")