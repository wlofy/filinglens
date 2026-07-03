"""End-to-end smoke: synthetic 2-page PDF -> render -> both pipelines -> eval plumbing."""
import fitz
import pytest

from filinglens.baseline.text_rag import HashedBowEmbedder, TextRagIndex, chunk_pages
from filinglens.evals.run_eval import resolve_gold_pages
from filinglens.ingestion.financebench import Evidence, FinanceBenchRecord
from filinglens.ingestion.render import load_or_render, render_pdf
from filinglens.retrieval.mock_embedder import MockLateInteractionEmbedder
from filinglens.retrieval.store import MultiVectorStore

PAGE1 = (
    "Total revenue increased 12 percent to $4.2 billion for fiscal 2023, "
    "driven by continued growth in the cloud segment."
)
PAGE2 = (
    "Long-term debt decreased to $1.1 billion as of year end. "
    "Interest expense was $45 million for the period."
)


@pytest.fixture()
def corpus(tmp_path):
    pdf_path = tmp_path / "TEST_2023_10K.pdf"
    doc = fitz.open()
    for text in (PAGE1, PAGE2):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(72, 72, 540, 720), text, fontsize=11)
    doc.save(pdf_path)
    doc.close()

    pages = render_pdf(pdf_path, tmp_path / "pages", render_images=True)
    return pdf_path, tmp_path / "pages", pages


def test_render_extracts_text_and_images(corpus):
    _, _, pages = corpus
    assert len(pages) == 2
    assert "revenue" in pages[0].text.lower()
    assert "debt" in pages[1].text.lower()
    for page in pages:
        assert page.image_path is not None


def test_render_cache_roundtrip(corpus):
    pdf_path, pages_dir, pages = corpus
    cached = load_or_render(pdf_path, pages_dir)
    assert [p.key for p in cached] == [p.key for p in pages]
    assert cached[0].text == pages[0].text


def test_visual_pipeline_retrieves_correct_page(corpus):
    _, _, pages = corpus
    emb = MockLateInteractionEmbedder()
    store = MultiVectorStore()
    store.add_batch(pages, emb.embed_pages(pages))

    top = store.search(emb.embed_query("how much did total revenue increase"), top_k=2)
    assert top[0][0].page_num == 0
    top = store.search(emb.embed_query("what was the interest expense"), top_k=2)
    assert top[0][0].page_num == 1


def test_store_save_load_roundtrip(corpus, tmp_path):
    _, _, pages = corpus
    emb = MockLateInteractionEmbedder()
    store = MultiVectorStore()
    store.add_batch(pages, emb.embed_pages(pages))
    store.save(tmp_path / "index")

    loaded = MultiVectorStore.load(tmp_path / "index")
    q = emb.embed_query("interest expense")
    orig = [(p.key, round(s, 5)) for p, s in store.search(q, 2)]
    redo = [(p.key, round(s, 5)) for p, s in loaded.search(q, 2)]
    assert orig == redo


def test_text_rag_pipeline_retrieves_correct_page(corpus):
    _, _, pages = corpus
    index = TextRagIndex(HashedBowEmbedder())
    index.build(chunk_pages(pages))
    ranked = index.search_pages("long-term debt at year end", top_k=2)
    assert ranked[0][0] == ("TEST_2023_10K", 1)


def _record(evidence_page_num: int) -> FinanceBenchRecord:
    return FinanceBenchRecord(
        financebench_id="t1",
        company="Test",
        doc_name="TEST_2023_10K",
        question="What was interest expense?",
        answer="$45 million",
        question_type="metrics-generated",
        evidence=[
            Evidence(
                doc_name="TEST_2023_10K",
                evidence_text="Interest expense was $45 million",
                evidence_page_num=evidence_page_num,
                evidence_text_full_page=PAGE2,
            )
        ],
    )


def test_resolve_gold_exact_index(corpus):
    _, _, pages = corpus
    gold, method = resolve_gold_pages(_record(1), {"TEST_2023_10K": pages})
    assert gold == {("TEST_2023_10K", 1)}
    assert method == "index"


def test_resolve_gold_off_by_one(corpus):
    _, _, pages = corpus
    # dataset says page 2 (1-indexed convention) but the text lives at 0-indexed 1
    gold, method = resolve_gold_pages(_record(2), {"TEST_2023_10K": pages})
    assert gold == {("TEST_2023_10K", 1)}
    assert method == "index±1"
