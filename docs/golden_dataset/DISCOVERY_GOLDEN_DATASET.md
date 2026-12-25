# SEVA_Ai
An AI-powered platform for discovering Indian government schemes, understanding eligibility criteria, exploring benefits, and accessing application guidance through intelligent, multilingual assistance.


# SEVA – Discovery Golden Dataset Generation

## 1. Objective
Build a manually labelled golden dataset to evaluate the quality of SEVA's government scheme discovery and retrieval pipeline.

## 2. Dataset Generation Methodology

### Step 1: Scheme Sampling
- Started with **4,761 unique government schemes**.
- Selected **315 schemes (~3%)** using domain/category-based sampling.
- Retained scheme metadata, including scheme ID, name, description, benefits, eligibility, level, states and social categories.

### Step 2: Natural Query Generation
- Generated **3 realistic user queries per selected scheme**.
- Used scheme information and user profiles (state, occupation and social category) to create natural-language questions.
- Total: **315 × 3 = 945 original queries**.

### Step 3: Query Rewriting
- Rewrote all 945 original queries into retrieval-oriented queries.
- Incorporated relevant user-profile context to improve retrieval intent and eligibility matching.
- Maintained the original queries alongside their rewritten versions.

### Step 4: Offline Query Embedding
- Used the local `all-MiniLM-L6-v2` embedding model.
- Generated 384-dimensional embeddings for all 945 rewritten queries.

### Step 4.1: Scheme Embedding and Mapping
- Generated 384-dimensional embeddings for all 4,761 schemes using `all-MiniLM-L6-v2`.
- Stored the scheme embeddings in `all_scheme_embedding_data`.
- Maintained a corresponding scheme mapping/index to associate each embedding with its original    `scheme_id`.
- Used `scheme_id` as the unique identifier to retrieve the original scheme metadata and content.
- This mapping ensured that every semantic similarity result could be traced back to the correct government scheme.

**Retrieval flow:**

`Query Embedding → Similarity Search → Embedding Index/Position → scheme_id → Scheme Metadata`

This allowed us to retrieve and rank schemes semantically while preserving their original scheme identity and metadata.

### Step 5: Metadata Filtering and Semantic Retrieval
- Applied profile-based metadata filtering using scheme level, state and social category.
- Performed offline semantic similarity search against eligible schemes from the complete 4,761-scheme collection.
- Retrieved the **top 15 candidate schemes per rewritten query**.

### Step 6: Candidate Dataset Creation
- Generated 15 candidates for each of the 945 rewritten queries.
- Total candidates: **945 × 15 = 14,175**.
- Stored candidate rankings, similarity scores, scheme IDs and relevant scheme metadata.
- Divided the candidates into **95 JSON batch files** for manual classification.

### Step 7: Manual Relevance Classification
Manually classified retrieved candidates based on the original user query, profile and scheme eligibility criteria.

Three relevance labels were used:

| Label | Meaning |
|---|---|
| `direct` | Scheme matches the user's intent and eligibility. |
| `related` | Scheme is broadly relevant, but exact eligibility or suitability is uncertain. |
| `not_relevant` | Scheme does not match the user's intent or mandatory eligibility criteria. |

Each classification also includes a short explanation.

**Progress:** 92 of 95 batches classified; remaining batches skipped for now.

## 3. Current Dataset Statistics

| Component | Count |
|---|---:|
| Source schemes | 4,761 |
| Sampled schemes | 315 |
| Original queries | 945 |
| Rewritten queries | 945 |
| Scheme embeddings | 4,761 |
| Query embeddings | 945 |
| Candidates per query | 15 |
| Total retrieved candidates | 14,175 |
| Classification batches | 95 |
| Classified batches | 92 |

## 4. Next Phase: Retrieval Evaluation

The classified golden dataset will serve as the relevance reference for evaluating SEVA's actual application retrieval pipeline.

Planned evaluation metrics:
- Precision@K
- Recall@K
- Mean Reciprocal Rank (MRR@K)
- Normalized Discounted Cumulative Gain (nDCG@K)
- Hit Rate@K
- Target Scheme Recall@K

## 5. Evaluation Goal

Measure whether SEVA retrieves the correct and relevant government schemes for a user's query and profile, and whether those schemes appear at appropriate ranking positions.

**Important:** The current dataset represents the offline semantic retrieval candidate set with manual relevance labels. Consolidation and validation of the 92 completed batches are still pending before final evaluation.