import pytest

from app.formatting import render_answer, utf16_length


def spans(chunk):
    data = chunk.text.encode("utf-16-le")
    return [
        (
            entity.type,
            data[entity.offset * 2 : (entity.offset + entity.length) * 2].decode("utf-16-le"),
        )
        for entity in chunk.entities
    ]


def test_headings_nested_emphasis_and_code():
    (chunk,) = render_answer("### Title\n\n**bold and *italic* with `code`**")
    assert chunk.text == "Title\n\nbold and italic with code"
    assert ("bold", "Title") in spans(chunk)
    assert ("italic", "italic") in spans(chunk)
    assert ("code", "code") in spans(chunk)
    for entity in chunk.entities:
        if entity.type != "code":
            assert entity.offset + entity.length <= chunk.text.index("code")


def test_html_is_literal_and_links_are_separate_entities():
    (chunk,) = render_answer("<script>x</script> & [site](https://example.com)")
    assert chunk.text == "<script>x</script> & site"
    assert spans(chunk) == [("text_link", "site")]
    assert chunk.entities[0].url == "https://example.com"
    assert render_answer("<b>not bold</b>")[0].entities == []


def test_unsafe_and_credential_links_not_activated():
    chunks = render_answer(
        "[bad](javascript:alert(1)) [private](https://user:pass@example.com) "
        "[port](https://example.com:99999) [emptyuser](https://:pass@example.com)"
    )
    assert not any(entity.type == "text_link" for chunk in chunks for entity in chunk.entities)
    assert "bad" in chunks[0].text
    assert "private" in chunks[0].text


def test_emoji_offsets_and_long_bold_span():
    chunks = render_answer("\U0001f600 **" + "я" * 6000 + "**")
    assert "".join(chunk.text for chunk in chunks) == "\U0001f600 " + "я" * 6000
    assert len(chunks) == 2
    assert chunks[0].entities[0].offset == 3
    assert all(utf16_length(chunk.text) <= 4096 for chunk in chunks)
    assert (
        "".join(value for chunk in chunks for kind, value in spans(chunk) if kind == "bold")
        == "я" * 6000
    )


def test_long_code_block_preserves_literal_content_and_language():
    code = 'print("<b>**text**</b>")\n' * 500
    chunks = render_answer("```python\n" + code + "```")
    assert "".join(chunk.text for chunk in chunks) == code
    assert len(chunks) > 1
    assert all(chunk.entities[0].type == "pre" for chunk in chunks)
    assert all(chunk.entities[0].language == "python" for chunk in chunks)
    assert all(chunk.entities[0].length == utf16_length(chunk.text) for chunk in chunks)


def test_code_at_message_limit_does_not_emit_newline_only_tail():
    line = "# " + "x" * 4094
    (chunk,) = render_answer(f"```python\n{line}\n```")
    assert chunk.text == line
    assert spans(chunk) == [("pre", line)]


def test_code_entities_are_rebased_after_a_whitespace_only_chunk():
    first = "# " + "x" * 4094
    last = 'print("\U0001f600")\n'
    chunks = render_answer(f"```python\n{first}" + "\n" * 4096 + f"{last}```")
    assert [chunk.text for chunk in chunks] == [first, last]
    assert spans(chunks[1]) == [("pre", last)]
    assert chunks[1].entities[0].language == "python"


def test_ordered_nested_lists_and_table():
    (chunk,) = render_answer("3. first\n4. second\n   - nested")
    assert chunk.text == "3. first\n4. second\n  - nested"
    (table,) = render_answer("| A | B |\n|---|---|\n| one | two |")
    assert table.text == "A | B\none | two"
    assert spans(table) == [("bold", "A"), ("bold", "B")]


@pytest.mark.parametrize("source", ["**unclosed", "```python\nprint(1)", "`unclosed"])
def test_incomplete_markdown_still_has_visible_content(source):
    chunks = render_answer(source)
    assert chunks
    assert all(chunk.text.strip() for chunk in chunks)
    assert "print(1)" in chunks[0].text if source.startswith("```") else chunks[0].text == source


def test_entity_limit_does_not_remove_text():
    (chunk,) = render_answer(" ".join(f"**{n}**" for n in range(150)))
    assert chunk.text == " ".join(str(n) for n in range(150))
    assert len(chunk.entities) == 100


def test_empty_code_fence_does_not_silently_drop_answer():
    (chunk,) = render_answer("```\n```")
    assert chunk.text == "```\n```"
    assert chunk.entities == []
