from boe_rag.embeddings.hash import HashEmbedder
from boe_rag.models import LegalDocument, LegalSection
from boe_rag.processing.chunker import LegalChunker
from boe_rag.vectorstores.memory import MemoryVectorStore


def make_document() -> LegalDocument:
    return LegalDocument(
        id="BOE-A-TEST-1",
        source="boe_consolidated",
        title="Ley de protección documental",
        consolidated_informative=True,
        sections=[
            LegalSection(
                id="a1",
                title="Artículo 1. Protección de datos.",
                article_number="1",
                text=(
                    "La protección de datos personales exige licitud, transparencia y minimización. "
                    "Las personas interesadas podrán ejercer sus derechos ante el responsable. "
                ) * 12,
            ),
            LegalSection(
                id="a2",
                title="Artículo 2. Contratación pública.",
                article_number="2",
                text="La contratación pública se regirá por publicidad, concurrencia e igualdad.",
            ),
        ],
    )


def test_chunker_preserves_legal_metadata_and_overlap() -> None:
    chunks = LegalChunker(size_words=40, overlap_words=10, min_words=8).chunk_document(
        make_document()
    )
    assert len(chunks) > 2
    assert chunks[0].article_number == "1"
    assert chunks[0].consolidated_informative is True
    first = chunks[0].text.split()
    second = chunks[1].text.split()
    assert first[-10:] == second[:10]


def test_hash_memory_retrieval() -> None:
    chunks = LegalChunker(size_words=200, overlap_words=20, min_words=5).chunk_document(
        make_document()
    )
    embedder = HashEmbedder(256)
    store = MemoryVectorStore()
    store.ensure_schema(embedder.dimension)
    store.upsert(chunks, embedder.embed_documents([chunk.embedding_text for chunk in chunks]))
    query = embedder.embed_queries(["derechos de protección de datos personales"])[0]
    hits = store.search(query, limit=2)
    assert hits
    assert hits[0].chunk.article_number == "1"


def test_qdrant_date_ordinal_is_stable() -> None:
    from boe_rag.vectorstores.qdrant import QdrantVectorStore

    assert QdrantVectorStore._date_ordinal("2026-06-20") == 739787
    assert QdrantVectorStore._date_ordinal("20260620") == 739787
    assert QdrantVectorStore._date_ordinal(None) is None


def test_short_tail_is_merged_without_repeating_the_overlap() -> None:
    words = [f"w{index}" for index in range(430)]
    # Con solape (20) menor que el mínimo (35), la cola de 30 palabras se une al
    # fragmento anterior: antes se repetían las 20 palabras del solape (450).
    chunker = LegalChunker(size_words=420, overlap_words=20, min_words=35)
    assert chunker._windows(" ".join(words)) == [" ".join(words)]
    no_overlap = LegalChunker(size_words=420, overlap_words=0, min_words=35)
    assert no_overlap._windows(" ".join(words)) == [" ".join(words)]
