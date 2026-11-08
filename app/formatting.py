from dataclasses import dataclass
from urllib.parse import urlsplit

from aiogram.types import MessageEntity
from aiogram.utils.formatting import Bold, Code, Italic, Pre, Strikethrough, Text, TextLink
from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])


def utf16_length(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def split_answer(text: str, limit: int = 4096) -> list[str]:
    if limit < 2:
        raise ValueError("Message limit must be at least 2")
    parts = []
    start = units = 0
    for index, char in enumerate(text):
        width = 2 if ord(char) > 0xFFFF else 1
        if units + width > limit:
            parts.append(text[start:index])
            start, units = index, 0
        units += width
    if start < len(text):
        parts.append(text[start:])
    return parts


def _join(parts: list[Text], separator: str) -> Text:
    result = []
    for index, part in enumerate(parts):
        if index:
            result.append(separator)
        result.append(part)
    return Text(*result)


def _render(node: SyntaxTreeNode, list_depth: int = 0) -> Text:
    kind = node.type
    if kind == "text":
        return Text(node.content)
    if kind in {"softbreak", "hardbreak"}:
        return Text("\n")
    if kind == "code_inline":
        return Code(node.content)
    if kind in {"fence", "code_block"}:
        info = node.token.info.split()
        return Pre(node.content, language=info[0][:64] if info else None)
    if kind == "hr":
        return Text("-----")
    children = [
        _render(child, list_depth + (kind in {"bullet_list", "ordered_list"}))
        for child in node.children
    ]
    if kind in {"heading", "strong", "th"}:
        return Bold(*children)
    if kind == "em":
        return Italic(*children)
    if kind == "s":
        return Strikethrough(*children)
    if kind in {"link", "image"}:
        label = Text(*children) if children else Text(node.content)
        url = str(node.attrs.get("href" if kind == "link" else "src", ""))
        try:
            parsed = urlsplit(url)
            port = parsed.port
            if (
                parsed.scheme in {"http", "https"}
                and parsed.hostname
                and parsed.username is None
                and parsed.password is None
                and (port is None or 1 <= port <= 65535)
            ):
                return TextLink(label, url=url)
        except ValueError:
            pass
        return label
    if kind in {"bullet_list", "ordered_list"}:
        start = int(node.attrs.get("start", 1))
        return _join(
            [
                Text(
                    "  " * list_depth,
                    f"{start + index}. " if kind == "ordered_list" else "- ",
                    child,
                )
                for index, child in enumerate(children)
            ],
            "\n",
        )
    if kind == "blockquote":
        return Text("> ", _join(children, "\n"))
    if kind == "tr":
        return _join(children, " | ")
    if kind in {"table", "thead", "tbody", "list_item"}:
        return _join(children, "\n")
    if kind == "root":
        return _join(children, "\n\n")
    return Text(*children)


def _normalize_entities(entities: list[MessageEntity]) -> list[MessageEntity]:
    protected = [entity for entity in entities if entity.type in {"code", "pre"}]
    result = []
    seen = set()
    for entity in entities:
        ranges = [(entity.offset, entity.offset + entity.length)]
        # Telegram disallows other entities inside code and preformatted spans.
        if entity.type not in {"code", "pre"}:
            for code in protected:
                left, right = code.offset, code.offset + code.length
                ranges = [
                    segment
                    for start, end in ranges
                    for segment in ((start, min(end, left)), (max(start, right), end))
                    if segment[0] < segment[1]
                ]
        for start, end in ranges:
            key = (entity.type, start, end, entity.url, entity.language)
            if end > start and key not in seen:
                seen.add(key)
                result.append(entity.model_copy(update={"offset": start, "length": end - start}))
    return sorted(result, key=lambda entity: (entity.offset, -entity.length, entity.type))


@dataclass(frozen=True)
class FormattedChunk:
    text: str
    entities: list[MessageEntity]


def render_answer(source: str, *, markdown: bool = True) -> list[FormattedChunk]:
    if markdown:
        text, entities = _render(SyntaxTreeNode(_MARKDOWN.parse(source))).render()
        entities = _normalize_entities(entities)
    else:
        text, entities = source, []
    if not text.strip():
        text, entities = source, []
    result = []
    offset = 0
    for part in split_answer(text):
        end = offset + utf16_length(part)
        if not part.strip():
            # Telegram rejects whitespace-only messages; keep offsets in the original text.
            offset = end
            continue
        clipped = []
        for entity in entities:
            left = max(entity.offset, offset)
            right = min(entity.offset + entity.length, end)
            if left < right:
                clipped.append(
                    entity.model_copy(update={"offset": left - offset, "length": right - left})
                )
        result.append(FormattedChunk(part, clipped[:100]))
        offset = end
    return result
