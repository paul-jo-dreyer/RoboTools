import pytest

from sitekit.new import new_page


def test_new_page_stub(docs):
    p = new_page(docs, "guides/x.md", "My Guide")
    text = p.read_text()
    assert p == docs / "guides" / "x.md"
    assert text.startswith("---\ntitle: \"My Guide\"\ndate: ")
    assert "tags:" in text
    with pytest.raises(FileExistsError):
        new_page(docs, "guides/x.md", "Again")
