# Classification Prompt Improvement: V3 → V4

## 1. Overview

The SEVA scheme discovery pipeline uses an LLM-based classification stage to categorize retrieved government schemes into three groups:

- **Direct matches:** Schemes that directly provide the assistance requested.
- **Related alternatives:** Schemes that support the user's broader objective but do not directly provide the requested assistance.
- **Not relevant:** Schemes that do not meaningfully address the user's need or are explicitly incompatible with the user's profile.

During testing, we identified an inconsistency in how semantically equivalent user queries were classified.

To address this, we improved the classification prompt from **V3 to V4**, focusing on semantic understanding, relevance criteria, and classification consistency.

## 2. Problem Identified in V3

The original prompt did not sufficiently emphasize the distinction between the user's underlying need and the exact wording used to express it.

As a result, semantically equivalent queries could receive different classifications for the same scheme.

### Example: Jal Jeevan Mission

Target scheme: Jal Jeevan Mission

Scheme ID: `i6GzF5gBXu-iUKXqIHQD`

All three queries express essentially the same underlying need: obtaining safe household drinking water through a tap connection in a rural area.

| User query | V3 classification |
|---|---|
| I am looking for government programs that provide safe drinking water to households in rural areas. | Direct |
| What kind of assistance is available to get a household drinking-water connection in a rural setting? | Direct |
| My village home doesn't have tap water—are there any schemes that can get a tap connection for us? | Related |

**Problem:** The third query was classified as related even though it expressed the same underlying assistance requirement.

This indicated that the classifier needed stronger semantic consistency rules.

## 3. Improvements Introduced in V4

Instead of redesigning the entire prompt, we made targeted changes to the relevance classification instructions.

### A. Stronger semantic understanding

V4 explicitly instructs the classifier to evaluate the underlying user need rather than relying on exact keyword overlap.

Examples of equivalent expressions:

- Household drinking water = Household tap-water connection.
- Financial support for higher education = Educational fellowship or scholarship, when supported by scheme evidence.
- Starting a business = Self-employment or enterprise establishment assistance.

### B. Clearer direct-match criteria

A scheme can be classified as a direct match when it provides the requested assistance through a specific implementation mechanism.

The classifier must not downgrade a direct match simply because the user's individual eligibility has not been fully established.

Explicitly contradictory eligibility conditions must still be considered.

### C. Clearer related-alternative criteria

A scheme should be classified as related when it supports the user's broader objective but does not directly provide the requested assistance.

For example:

- Groundwater conservation when the user requests a household tap connection.
- General rural infrastructure when the user requests an individual household benefit.
- Business training when the user requests financial assistance to start a business.

### D. Classification consistency rules

V4 introduces explicit instructions to:

1. Classify based on the underlying assistance requested.
2. Recognize synonyms and paraphrased expressions.
3. Apply the same relevance standard across candidates.
4. Avoid downgrading directly relevant schemes because of different terminology.
5. Distinguish scheme relevance, profile compatibility, and confirmed individual eligibility.

## 4. Testing Methodology

We tested three natural-language variations expressing the same drinking-water requirement.

**User profile used across the tests:**

- State: Maharashtra
- Social category: Not specified
- Occupation: Not specified

**Target scheme:** Jal Jeevan Mission

### V4 test results

| User query | V4 classification |
|---|---|
| Safe drinking water for rural households | Direct |
| Household drinking-water connection | Direct |
| Village home needs a tap connection | Direct |

### Before-and-after comparison

| Evaluation | V3 | V4 |
|---|---:|---:|
| Direct classifications | 2 | 3 |
| Related classifications | 1 | 0 |
| Not relevant classifications | 0 | 0 |
| Consistent direct classification | No | Yes |

**Observed improvement:** Jal Jeevan Mission was consistently classified as a direct match across all three paraphrased queries after the prompt update.

## 5. Retrieval Pipeline Was Not Changed

The improvement was made at the classification prompt level.

The following components remained unchanged:

- ChromaDB dense retrieval
- BM25 retrieval
- Metadata-based geographical filtering
- Reciprocal Rank Fusion (RRF)
- Scheme profile generation
- Cohere reranking
- Final candidate count (Top 10)
- Classification output structure
- Candidate key validation

This means the observed improvement concerns classification behavior rather than a retrieval algorithm change.

## 6. Additional Observations

Although V4 improved the consistency of the target scheme's classification, the related-alternative group still requires evaluation.

Some retrieved rural-development and infrastructure programmes were classified as related alternatives.

These classifications should be checked against the actual scheme descriptions and benefits to ensure that a general association with rural development is not mistaken for a relevant alternative.

V4 should therefore be considered an improvement under evaluation, not a fully validated final classifier.

## 7. Conclusion

The V3-to-V4 update demonstrates how targeted prompt engineering can improve the reliability of an LLM-based government scheme classification pipeline.

The key improvement was moving from superficial wording-based matching toward understanding the underlying assistance requested by the user.

The Jal Jeevan Mission experiment showed consistent direct classification across three different natural-language expressions of the same requirement.

**Key takeaway:** Better classification does not necessarily require a different LLM or retrieval architecture. Clearer relevance definitions, semantic equivalence rules, and eligibility distinctions can improve classification consistency.