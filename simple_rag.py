import os
import sys
from dataclasses import dataclass

import faiss
import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


@dataclass
class SimpleRAG:
    tokenizer_model_id: str = "sentence-transformers/all-MiniLM-L12-v2"
    reranker_model_id: str = "jinaai/jina-reranker-v3"
    max_tokens: int = 64
    index_top_k: int = 4
    reranker_top_n: int = 2

    def __post_init__(self):
        if sys.version_info >= (3, 14):
            raise RuntimeError(
                "Docling is not stable on Python 3.14 yet. "
                "Use Python 3.12 or 3.13 for this script."
            )
        from docling.chunking import HybridChunker
        from docling.document_converter import DocumentConverter

        self.embedding_model = SentenceTransformer(self.tokenizer_model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_model_id)
        self.chunker = HybridChunker(
            tokenizer=self.tokenizer,
            max_tokens=self.max_tokens,
            merge_peers=True,
        )
        self.reranker = AutoModel.from_pretrained(
            self.reranker_model_id,
            dtype="auto",
            device_map="auto",
            trust_remote_code=True,
        ).eval()
        self.converter = DocumentConverter()
        self.chunks: list[str] = []
        self.chunks_array = None
        self.index = None

    def build_index(self, source: str):
        docling_document = self.converter.convert(source=source).document
        self.chunks = [chunk.text for chunk in self.chunker.chunk(docling_document)]
        self.chunks_array = np.array(self.chunks)
        embeddings = self.embedding_model.encode(
            self.chunks,
            convert_to_numpy=True,
        ).astype("float32")
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

    def retrieve(self, query: str) -> list[str]:
        if self.index is None:
            raise ValueError("Index not built. Call build_index(...) first.")
        query_embedding = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
        ).astype("float32")
        _, indices = self.index.search(query_embedding, k=self.index_top_k)
        selected_chunks = self.chunks_array[indices].tolist()[0]
        reranked = self.reranker.rerank(
            query,
            selected_chunks,
            top_n=self.reranker_top_n,
        )
        return [item["document"] for item in reranked]

    def answer_with_context(
        self, query: str, model: str = "openai/gpt-oss-120b"
    ) -> tuple[str, list[str]]:
        context_chunks = self.retrieve(query)
        context = "\n\n---\n\n".join(context_chunks)
        prompt = f"""Answer using only this context.

Context:
{context}

Question: {query}
"""
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_KEY")
        if not api_key:
            raise ValueError("Set GROQ_API_KEY.")

        client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return response.choices[0].message.content, context_chunks

    def answer(self, query: str, model: str = "openai/gpt-oss-120b") -> str:
        answer, _ = self.answer_with_context(query, model=model)
        return answer


def run_ragas_eval(rag: SimpleRAG, question: str, model: str = "llama-3.3-70b-versatile"):
    from datasets import Dataset
    from langchain_groq import ChatGroq
    from ragas import evaluate
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import faithfulness

    api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_KEY")
    if not api_key:
        raise ValueError("Set GROQ_API_KEY.")

    answer, contexts = rag.answer_with_context(question)
    rows = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts],
    }

    ragas_llm = LangchainLLMWrapper(
        ChatGroq(
            model=model,
            api_key=api_key,
            temperature=0,
        )
    )
    result = evaluate(
        Dataset.from_dict(rows),
        llm=ragas_llm,
        metrics=[faithfulness],
    )
    print("\nRAGAS result:\n")
    print(result)


def main():
    # Use a local file path or URL. Example:
    # export DOC_SOURCE="https://arxiv.org/pdf/2604.08070"
    # or export DOC_SOURCE="/full/path/to/file.pdf"
    source = os.getenv("DOC_SOURCE", "").strip()
    if not source:
        raise ValueError("Set DOC_SOURCE to a PDF/Doc path or URL.")

    rag = SimpleRAG(index_top_k=4, reranker_top_n=2)
    rag.build_index(source)

    eval_mode = "--eval" in sys.argv
    if eval_mode:
        eval_question = os.getenv("EVAL_QUESTION", "").strip()
        if not eval_question:
            raise ValueError(
                "Set EVAL_QUESTION. "
                "Example: export EVAL_QUESTION='What is AtlasOCR?'"
            )
        run_ragas_eval(rag, eval_question)
        return

    while True:
        query = input("\nAsk a question (or 'exit'): ").strip()
        if query.lower() == "exit":
            break
        print("\nThiiinking . . .\n")
        print("\nAnswer:\n", rag.answer(query))


if __name__ == "__main__":
    main()
