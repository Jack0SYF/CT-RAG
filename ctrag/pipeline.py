from __future__ import annotations

from typing import Optional

from .assembly import Evidence, EvidenceAssembler
from .config import Config
from .generation import AnswerGenerator, load_prompt
from .index import HybridIndex
from .models import CrossEncoderReranker, DenseEncoder, Encoder, LLM, LLMClient, Reranker, TiktokenCounter, TokenCounter
from .retrieval import CascadedRetriever, RetrievalResult
from .tree import CrossReferencedTree


class CTRAG:
    def __init__(self, tree: CrossReferencedTree, index: HybridIndex, reranker: Reranker,
                 token_counter: TokenCounter, config: Config, generator: Optional[AnswerGenerator] = None):
        self.tree = tree
        self.index = index
        self.config = config
        self.retriever = CascadedRetriever(tree, index, reranker, config.retrieval)
        self.assembler = EvidenceAssembler(tree, token_counter, config.assembly)
        self.generator = generator

    @classmethod
    def from_config(cls, config: Config, *, encoder: Optional[Encoder] = None, reranker: Optional[Reranker] = None,
                    token_counter: Optional[TokenCounter] = None, llm: Optional[LLM] = None,
                    generate: bool = True) -> "CTRAG":
        tree = CrossReferencedTree.load(config.paths.units, config.paths.cross_references)
        if not len(tree):
            raise ValueError(f"knowledge base is empty: {config.paths.units}")
        encoder = encoder or DenseEncoder(config.models.embedding)
        reranker = reranker or CrossEncoderReranker(config.models.reranker)
        token_counter = token_counter or TiktokenCounter(config.models.tokenizer)
        retrieval = config.retrieval
        index = HybridIndex(tree, encoder, retrieval.bm25_k1, retrieval.bm25_b, retrieval.rrf_constant)
        generator = None
        if generate:
            llm = llm or LLMClient(config.models.generator)
            generator = AnswerGenerator(llm, load_prompt(config.paths.answer_prompt))
        return cls(tree, index, reranker, token_counter, config, generator)

    def with_config(self, config: Config) -> "CTRAG":
        return CTRAG(self.tree, self.index, self.retriever.reranker, self.assembler.count, config, self.generator)

    def retrieve(self, question: str) -> tuple[RetrievalResult, Evidence]:
        result = self.retriever.retrieve(question)
        return result, self.assembler.assemble(result.candidates)

    def record(self, question: str, result: RetrievalResult, evidence: Evidence,
               question_id: Optional[str] = None) -> dict:
        return {
            "question_id": question_id,
            "question": question,
            "seeds": result.seeds,
            "candidates": [
                {"unit_id": c.unit_id, "score": c.score, "origin": c.origin, "referred_by": c.referred_by}
                for c in result.candidates
            ],
            "evidence": [{"citation": u.citation, "unit_id": u.unit_id, "origin": u.origin} for u in evidence.units],
            "evidence_text": evidence.text,
            "evidence_tokens": evidence.tokens,
            "skipped": evidence.skipped,
            "answer": None,
            "cited_units": [],
            "invalid_citations": [],
        }

    def generate(self, question: str, evidence: Evidence) -> dict:
        if self.generator is None:
            raise ValueError("no answer generator configured")
        answer = self.generator.answer(question, evidence)
        return {"answer": answer.text, "cited_units": answer.cited_units, "invalid_citations": answer.invalid_citations}

    def answer(self, question: str, question_id: Optional[str] = None) -> dict:
        result, evidence = self.retrieve(question)
        record = self.record(question, result, evidence, question_id)
        record.update(self.generate(question, evidence))
        return record
