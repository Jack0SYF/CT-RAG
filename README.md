# CT-RAG

Implementation of the retrieval and question-answering of CT-RAG, a retrieval-augmented generation framework that answers questions over engineering specifications on a cross-referenced tree.

The code covers the path from a question to a cited answer:

1. seed retrieval (BM25 and dense search, reciprocal rank fusion, cross-encoder re-ranking);
2. cross-reference expansion to the provisions referenced by the seeds;
3. structural expansion to the most relevant items nested in a referenced provision;
4. path-aware ranking of the seeds and the expanded units;
5. evidence assembly with context completion under a token budget;
6. answer generation with numbered citations;
7. evaluation of the retrieved evidence, the cited units, and the answers.

## Structure

```
ctrag/
  tree.py         cross-referenced tree: units, structural edges, cross-reference edges
  index.py        BM25 and dense indexes over the units, reciprocal rank fusion
  retrieval.py    seed retrieval, cross-reference expansion, structural expansion, path-aware ranking
  assembly.py     evidence assembly, context completion, citation numbering
  generation.py   answer generation and citation parsing
  pipeline.py     question -> candidates -> evidence -> answer
  evaluation.py   retrieval, cited-unit, and answer metrics; LLM judge interface
  experiment.py   runs over a question set, variant suites, metric aggregation
  models.py       encoder, re-ranker, token counter, and LLM interfaces
  config.py       configuration
configs/
  default.yaml      default settings
  ablation.yaml     ablation of the retrieval steps
  sensitivity.yaml  sensitivity to the retrieval parameters
scripts/
  run_qa.py       answer the question set with one configuration
  run_suite.py    run all variants of an ablation or sensitivity file
  evaluate.py     compute the metrics of one or several runs
data/             knowledge base and question set
prompts/          prompt templates 
```


## Data format

All data files are JSON Lines, one record per line.

`data/knowledge_base/units.jsonl` — one record per unit. A unit is one provision at the granularity of the provision numbering (a clause, a list item, or a table). The text of a unit excludes the text of the units nested in it.

| Field | Description |
|---|---|
| `unit_id` | Unique identifier, e.g. the document code combined with the provision number |
| `document` | Document code |
| `number` | Provision number or list-item label |
| `unit_type` | Unit type, e.g. `clause`, `item`, `table` |
| `title` | Title of the provision (may be empty) |
| `text` | Text of the provision without its nested units |
| `parent_id` | Identifier of the unit in which this unit is nested (`null` at the top level) |
| `order` | Position of the unit in the document |

`data/knowledge_base/cross_references.jsonl` — one record per cross-reference edge.

| Field | Description |
|---|---|
| `source_id` | Referring unit |
| `mention` | Expression in the text of the referring unit |
| `target_id` | Referenced unit |

`data/questions/questions.jsonl` — one record per question.

| Field | Description |
|---|---|
| `question_id` | Unique identifier |
| `question` | Question text |
| `category` | Question category, e.g. `local`, `referenced`, `nested` |
| `supporting_units` | Identifiers of all units needed for the answer |
| `neutral_units` | Optional. Units that only lead to the evidence; citing them counts neither as correct nor as wrong |
| `reference_answer` | Reference answer |




The template must ask the model to cite the evidence by these numbers in square brackets, e.g. `[1]` or `[2, 3]`. Citations are mapped back to unit identifiers by `ctrag.generation.parse_citations`.

`prompts/judge.txt` is filled with `{question}`, `{reference_answer}`, `{answer}`, and `{evidence}`. The judge must return one JSON object:

```json
{
  "answer_claims": [{"claim": "...", "correct": true, "supported": true}],
  "reference_claims": [{"claim": "...", "covered": true}],
  "citations": [{"citation": 1, "supports": true}]
}
```

## Configuration

`configs/default.yaml`:

| Key | Default | Description |
|---|---|---|
| `retrieval.bm25_k1`, `retrieval.bm25_b` | 1.2, 0.75 | BM25 parameters |
| `retrieval.rrf_constant` | 60 | Constant of reciprocal rank fusion |
| `retrieval.rerank_top_n` | 72 | Units of the fused ranking passed to the cross-encoder |
| `retrieval.num_seeds` | 10 | Number of seeds *k* |
| `retrieval.num_nested_items` | 6 | Nested items selected per referenced provision *m* (`null` removes the limit) |
| `retrieval.expansion_depth` | 2 | Maximum length of a retrieval path; a cross-reference step and a structural step each count as one step |
| `retrieval.cross_reference_discount` | 0.95 | Discount of a cross-reference step in path-aware ranking |
| `retrieval.structural_discount` | 0.90 | Discount of a structural step in path-aware ranking |
| `retrieval.max_expanded_units` | 48 | Maximum number of units added by expansion |
| `retrieval.max_candidates` | 60 | Number of candidates kept after ranking |
| `assembly.evidence_budget` | 4000 | Evidence budget *B* in tokens |
| `generation.runs` | 3 | Independent answer runs per question |
| `models.embedding` | `BAAI/bge-m3` | Dense encoder |
| `models.reranker` | `BAAI/bge-reranker-v2-m3` | Cross-encoder |
| `models.tokenizer` | `o200k_base` | Tokenizer used for the evidence budget |

The four retrieval steps can be switched off individually with `retrieval.cross_reference_expansion`, `retrieval.structural_expansion`, `retrieval.path_aware_ranking`, and `assembly.context_completion`.

## Usage

```
pip install -r requirements.txt
```

Connect an LLM service by implementing `LLMClient.generate` in `ctrag/models.py`, or pass any object with a `generate(prompt) -> str` method to `CTRAG.from_config`.

```
python scripts/run_qa.py --config configs/default.yaml --name full
python scripts/run_qa.py --name seeds_20 --set retrieval.num_seeds=20
python scripts/run_qa.py --name retrieval --retrieval-only
python scripts/evaluate.py outputs/full
python scripts/evaluate.py outputs/full --judge
```

In Python:

```python
from ctrag import CTRAG, load_config

system = CTRAG.from_config(load_config("configs/default.yaml"), llm=my_llm)
record = system.answer("...")
```

Each run writes one record per question to `outputs/<name>/run_<i>.jsonl` with the seeds, the candidates, the delivered evidence, the answer, and the cited units. Retrieval is deterministic, so the candidates and the evidence are the same in every run and only the answers differ.

## Ablation and sensitivity

```
python scripts/run_suite.py --suite configs/ablation.yaml
python scripts/run_suite.py --suite configs/sensitivity.yaml
python scripts/evaluate.py outputs/ablation outputs/sensitivity
```

`configs/ablation.yaml` compares the full method with four variants, each without one step:

| Variant | Effect |
|---|---|
| `without_cross_reference_expansion` | The seeds are not expanded; structural expansion is inactive as well |
| `without_structural_expansion` | Referenced provisions are retrieved as single units |
| `without_path_aware_ranking` | Expanded units are ranked by their own relevance only |
| `without_context_completion` | Candidates are admitted without their parent provision and list items |

`configs/sensitivity.yaml` varies one parameter at a time, with the others at their defaults: the number of seeds, the number of selected nested items, the expansion depth, and the evidence budget.

## Evaluation

`scripts/evaluate.py` reports, for all questions and per question category:

- candidate recall, evidence recall, and complete support, from the candidates and the delivered evidence;
- cited-unit precision, recall, and F1-score, from the units cited in the answers;
- with `--judge`: answer-claim precision, recall, and F1-score, fully correct rate, faithfulness, and citation support rate, from the output of the judge LLM.
