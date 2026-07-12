import re
from pypdf import PdfReader

try:
    from src.search import get_model
except ModuleNotFoundError:
    from search import get_model


def extract_text_from_pdf(uploaded_file):
    """
    Feature: PDF upload & chat.

    Extracts raw text from a user-uploaded PDF. `uploaded_file` is a
    file-like object (e.g. a Streamlit UploadedFile or an open binary
    file handle) that pypdf can read directly.
    """
    reader = PdfReader(uploaded_file)
    pages_text = []

    for page in reader.pages:
        text = page.extract_text() or ""
        pages_text.append(text)

    return "\n".join(pages_text)


def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\[[0-9]+\]", "", text)
    return text.strip()


def split_into_sentences(text):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def chunk_pdf_text(text, sentences_per_chunk=8, overlap=2):
    """
    Sentence-based chunking with overlap, mirroring src/chunker.py's
    approach for the arXiv corpus so both knowledge sources are chunked
    consistently.
    """
    cleaned = clean_text(text)
    sentences = split_into_sentences(cleaned)

    if not sentences:
        return []

    step = max(1, sentences_per_chunk - overlap)
    chunks = []

    for i in range(0, len(sentences), step):
        chunk_sentences = sentences[i:i + sentences_per_chunk]
        chunk = " ".join(chunk_sentences)

        if len(chunk.split()) > 25:
            chunks.append(chunk)

    return chunks


def embed_pdf_chunks(chunks):
    model = get_model()
    return model.encode(chunks, convert_to_tensor=True)


def process_uploaded_pdf(uploaded_file, sentences_per_chunk=8, overlap=2):
    """
    Feature: PDF upload & chat.

    Full pipeline for a freshly uploaded PDF: extract text, chunk it,
    and embed the chunks with the same embedding model used for the
    arXiv corpus. Everything is kept in memory for the session only —
    nothing is written to the persistent ChromaDB.

    Returns (chunks, embeddings), or (None, None) if no usable text
    could be extracted (e.g. a scanned/image-only PDF).
    """
    raw_text = extract_text_from_pdf(uploaded_file)
    chunks = chunk_pdf_text(raw_text, sentences_per_chunk, overlap)

    if not chunks:
        return None, None

    embeddings = embed_pdf_chunks(chunks)
    return chunks, embeddings
