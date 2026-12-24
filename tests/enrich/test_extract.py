import time

import pytest
from hypothesis import given
from hypothesis import strategies as st

from constella.enrich.extract import is_blocked_title, read_signals, title_and_description

PAGE = """<!doctype html><html><head>
<!-- <title>Commented out</title> -->
<style>p > a { color: red } /* <title>Styled</title> */</style>
<title>Bees &amp; hives
   | Example</title>
<meta name="description" content='A guide to "bees"'>
<META PROPERTY="og:title" CONTENT="Bees > wasps">
<meta property=og:description content="Keeping bees at home.">
<meta property="og:title" content="Second one loses">
<meta name="twitter:title" content="Tweet bees"><meta name="twitter:description" content="Tweet about bees">
<script>var t = "<title>Script</title><p>Not a paragraph, although it is quite long enough.</p>";</script>
<script type="application/ld+json">{"@graph": [{"@type": "Organization", "name": "Example Inc", "description": "We sell"},
 {"@type": "Article", "headline": "LD bees", "description": "LD about bees"}]}</script>
<script type="application/ld+json">{broken</script>
</head><body><svg><title>Icon</title></svg>
<nav><p>Navigation text that is certainly longer than forty characters.</p></nav>
<header><h1>All about <em>bees</em></h1></header>
<p>Short.</p><p>The first real paragraph says that <b>bees</b> live in hives &mdash; mostly.</p><p>A second paragraph that is also long enough to count.</p>
</body></html>"""


def test_every_signal_is_read():
    s = read_signals(PAGE)
    assert s.title == "Bees & hives | Example" and s.og_title == "Bees > wasps" and s.twitter_title == "Tweet bees" and s.jsonld_title == "LD bees"
    assert s.h1 == "All about bees"
    assert s.meta_description == 'A guide to "bees"' and s.og_description == "Keeping bees at home." and s.twitter_description == "Tweet about bees"
    assert s.jsonld_description == "LD about bees"
    assert s.first_p == "The first real paragraph says that bees live in hives — mostly."


def test_unclosed_paragraphs_and_missing_ends():
    s = read_signals("<body><p>An opening paragraph whose end tag was left out, as HTML allows<p>Next one<h1>Head")
    assert s.first_p == "An opening paragraph whose end tag was left out, as HTML allows" and s.h1 == "Head"
    assert read_signals("").first(("title",)) is None


def test_a_description_that_repeats_the_title_is_passed_over():
    s = read_signals('<title>Bees</title><meta property="og:description" content="Bees."><meta name="description" content="How to keep them.">')
    assert title_and_description(s) == ("Bees", "How to keep them.")
    assert title_and_description(read_signals("<title>Bees</title>")) == ("Bees", None)


@pytest.mark.parametrize("title", ["Just a moment...", "404", "404 Not Found", "404 - Page", "403 Forbidden", "Access denied", "Sign in", "Log in to X", "Login | Site", "Page not found · Site", "Not found"])
def test_walls_and_errors(title):
    assert is_blocked_title(title)


@pytest.mark.parametrize("title", ["404 Media", "Login.gov redesign", "Signing in the rain", "Not found in nature: a list", "500 days of code", None, ""])
def test_real_titles(title):
    assert not is_blocked_title(title)


@pytest.mark.parametrize("piece", ["<!--", "<!-- -", "<![CDATA[", "<", "<a ", "<script ", "<script>", "<style", "&#", "</", "<?", "<!x", '<a b="', "<a b=\"' ",
                                   "<script ld+json ", '<script type="ld+json">', "<p>", "<title>", "<svg>", "</title ", '<a b=">', "<a b=\"'>", "<a =", "<h1", "<nav>", "</nav>", "<meta a"])
def test_hostile_markup_is_read_in_linear_time(piece):
    page = piece * (2**20 // len(piece))
    start = time.perf_counter()
    read_signals(page)
    assert time.perf_counter() - start < 5  # HTMLParser needs minutes for some of these


@given(st.text(alphabet="<>/\"'=! -apmethscriply{}[]&;:\n", max_size=200))
def test_any_text_is_read_without_an_error(html):
    title_and_description(read_signals(html))
    title_and_description(read_signals(f'<script type="application/ld+json">{html}</script><title>{html}</title>'))


def test_only_the_whole_closing_tag_ends_a_script():
    page = '<script>x = "</scripted><title>Fake</title>"</script ><title>Real</title>'
    assert read_signals(page).title == "Real"
