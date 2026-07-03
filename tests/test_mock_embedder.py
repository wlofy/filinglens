import numpy as np

from filinglens.retrieval.base import Page, maxsim
from filinglens.retrieval.mock_embedder import MockLateInteractionEmbedder


def page(text: str, num: int = 0) -> Page:
    return Page(doc_id="doc", page_num=num, text=text)


def test_deterministic_across_instances():
    a = MockLateInteractionEmbedder()
    b = MockLateInteractionEmbedder()
    qa, qb = a.embed_query("total revenue growth"), b.embed_query("total revenue growth")
    np.testing.assert_array_equal(qa, qb)


def test_rows_are_unit_norm():
    emb = MockLateInteractionEmbedder()
    mat = emb.embed_query("interest expense on long-term debt")
    np.testing.assert_allclose(np.linalg.norm(mat, axis=1), 1.0, rtol=1e-5)


def test_overlap_scores_higher():
    emb = MockLateInteractionEmbedder()
    pages = [
        page("total revenue increased due to strong cloud demand", 0),
        page("the board of directors approved a dividend", 1),
    ]
    mats = emb.embed_pages(pages)
    q = emb.embed_query("what was the increase in total revenue")
    assert maxsim(q, mats[0]) > maxsim(q, mats[1])


def test_empty_text_scores_zero():
    emb = MockLateInteractionEmbedder()
    (empty_mat,) = emb.embed_pages([page("", 0)])
    assert empty_mat.shape == (0, emb.dim)
    assert maxsim(emb.embed_query("anything"), empty_mat) == 0.0
