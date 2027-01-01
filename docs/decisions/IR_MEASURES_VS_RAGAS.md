# Why SEVA_Ai Uses ir-measures Instead of Ragas for Retrieval Evaluation

## 1. Objective

SEVA_Ai uses a Retrieval-Augmented Generation (RAG) pipeline to identify government schemes relevant to a user's requirements.

During retrieval benchmarking, we need to compare different configurations of:

- Dense retrieval (ChromaDB)
- BM25 retrieval
- Reciprocal Rank Fusion (RRF)
- Cohere reranking

The objective is to identify which configuration retrieves the most useful schemes while maintaining good precision and recall.

We selected **ir-measures as our primary retrieval evaluation framework instead of Ragas** because our evaluation is based on graded relevance judgments and traditional Information Retrieval (IR) metrics.

## 2. Why ir-measures?

Our golden dataset contains:

- 820 evaluation queries.
- 15 manually judged schemes per query.
- 12,300 relevance judgments.
- Three relevance grades:
  - `2` – Direct match
  - `1` – Related alternative
  - `0` – Not relevant

This is a graded-relevance evaluation problem.

ir-measures is designed for evaluating information retrieval systems using query relevance judgments (qrels) and ranked retrieval results (runs).

It allows us to evaluate direct matches separately from all useful matches.

### Comparison

| Requirement | ir-measures | Ragas |
|---|---|---|
| Traditional IR evaluation | Primary purpose | Not primary purpose |
| Precision and recall | Native metrics | Available |
| Graded relevance | Native support | Requires additional handling |
| Direct vs related schemes | Relevance thresholds | Separate reference sets or custom handling |
| Ranked retrieval evaluation | Strong support | Context Precision available |
| Evaluation without LLM calls | Yes | Depends on metric |
| Generated answer evaluation | Not its purpose | Strong support |

**Important distinction:** Ragas is not a bad retrieval evaluation framework. It is designed for evaluating RAG applications more broadly, including context quality and generated answer quality. ir-measures is simply a better fit for our current retrieval benchmark.

## 3. Example: One SEVA_Ai Query

Consider the following user query:

**User query:**

"I need financial assistance for SC students in Maharashtra."

Suppose the golden judgments for this query are:

| Scheme | Relevance grade |
|---|---:|
| Scheme A – SC Scholarship | 2 (Direct) |
| Scheme B – Education Assistance | 1 (Related) |
| Scheme C – General Scholarship | 0 (Not relevant) |
| Scheme D – Hostel Assistance | 1 (Related) |
| Scheme E – SC Fee Reimbursement | 2 (Direct) |

The retrieval system returns:

| Rank | Retrieved scheme | Relevance |
|---:|---|---:|
| 1 | Scheme A | 2 |
| 2 | Scheme C | 0 |
| 3 | Scheme B | 1 |
| 4 | Scheme X | Unjudged |
| 5 | Scheme E | 2 |

Scheme X is unjudged because it is not included in the 15 manually evaluated schemes.

### 3.1 Evaluation using ir-measures

We evaluate two relevance thresholds.

**A. Direct scheme evaluation (`rel=2`)**

Only direct matches count as relevant.

- Retrieved direct schemes: 2
- Judged retrieved schemes: 4
- Total known direct schemes: 2

Direct precision:

\[
P_{\text{direct}} = \frac{2}{4} = 0.50
\]

Direct recall:

\[
R_{\text{direct}} = \frac{2}{2} = 1.00
\]

**B. Overall relevant scheme evaluation (`rel=1`)**

Both direct and related schemes count as relevant.

- Retrieved relevant schemes: 3
- Judged retrieved schemes: 4
- Total known relevant schemes: 4

Relevant precision:

\[
P_{\text{relevant}} = \frac{3}{4} = 0.75
\]

Relevant recall:

\[
R_{\text{relevant}} = \frac{3}{4} = 0.75
\]

We use `SetP(judged_only=True)` for precision so unjudged schemes are excluded from the precision denominator. Recall is measured against the known relevant judgments in the qrels.

### 3.2 Evaluation using Ragas

Ragas provides ID-based context metrics:

- `IDBasedContextPrecision`
- `IDBasedContextRecall`

These metrics compare retrieved context IDs against reference context IDs.

For this example, if all direct and related schemes are included in the reference ID list:

Retrieved IDs:

`[A, C, B, X, E]`

Reference IDs:

`[A, B, D, E]`

The ID-based results are:

\[
\text{ID Precision} = \frac{3}{5} = 0.60
\]

\[
\text{ID Recall} = \frac{3}{4} = 0.75
\]

The difference is important:

- Ragas ID-based precision counts every retrieved ID absent from the reference list as a non-match.
- ir-measures with judged-only precision excludes Scheme X because it has no relevance judgment.

Our golden dataset is not exhaustive. Therefore, an unjudged scheme must not automatically be treated as irrelevant.

Ragas ID-based metrics also do not directly distinguish direct matches from related alternatives using our relevance grades.

## 4. Metrics Selected for SEVA_Ai

We use the following metrics for retrieval evaluation.

| Metric | Purpose |
|---|---|
| Direct Precision | How many judged retrieved schemes are direct matches? |
| Direct Recall | How many known direct schemes were retrieved? |
| Relevant Precision | How many judged retrieved schemes are direct or related? |
| Relevant Recall | How many known direct or related schemes were retrieved? |

The corresponding ir-measures definitions are:

```python
metrics = [
    ir_measures.SetP(rel=2, judged_only=True),
    ir_measures.SetR(rel=2),

    ir_measures.SetP(rel=1, judged_only=True),
    ir_measures.SetR(rel=1),
]
```

`rel=2` evaluates direct matches.

`rel=1` includes both direct and related matches because the relevance threshold is inclusive.

We also track judged coverage separately to understand how much of each retrieved ranking has been manually evaluated.

## 5. Why We Do Not Use Ragas as the Primary Retrieval Benchmark

Our current objective is to compare retrieval configurations, not generated answers.

Using ir-measures provides:

1. Native support for graded relevance judgments.
2. Separate evaluation of direct and related schemes.
3. Standard IR metrics for comparing retrieval configurations.
4. Consistent evaluation across all 16 Dense/BM25 combinations.
5. No additional LLM evaluation calls.

Ragas remains valuable for the next stage of the project.

## 6. Where We Will Use Ragas

We will use Ragas during generation evaluation to assess:

- Faithfulness: Whether generated answers are supported by retrieved scheme information.
- Answer relevancy: Whether generated answers address the user's question.
- Context precision: Whether retrieved contexts are useful.
- Context recall: Whether retrieved contexts contain the information needed to answer the question.

## 7. Final Decision

| Evaluation stage | Selected framework |
|---|---|
| Dense retrieval benchmarking | ir-measures |
| BM25 benchmarking | ir-measures |
| RRF configuration and cutoff selection | ir-measures |
| Cohere reranking evaluation | ir-measures |
| Generated answer evaluation | Ragas |

**Conclusion:**

SEVA_Ai uses ir-measures as its primary retrieval evaluation framework because our golden dataset contains graded relevance judgments (direct, related, and not relevant). It allows us to evaluate retrieval quality using standard IR metrics while handling unjudged candidates explicitly.

Ragas will be used in the subsequent generation evaluation stage, where answer quality, faithfulness, and context usefulness become the primary objectives.

**The two frameworks complement each other; we are selecting the appropriate framework for each evaluation stage rather than replacing Ragas entirely.**