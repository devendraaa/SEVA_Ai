# BM25 Retrieval Bottleneck: State-Specific Index Caching

## 1. Overview

The SEVA retrieval pipeline uses BM25 alongside dense retrieval to identify relevant government schemes.

The BM25 corpus contains **25,017 Discovery documents** covering Central and State schemes.

Since the user's state is mandatory in the application, BM25 retrieval only needs to consider:

- Central schemes
- Schemes belonging to the user's selected state

The original implementation applies this geographic filtering and rebuilds a BM25 index for every query. This creates unnecessary computational overhead.

## 2. Existing Implementation and Bottleneck

The existing BM25 retrieval process:

1. Receives the rewritten query and user state.
2. Iterates over all 25,017 BM25 documents.
3. Filters documents to Central schemes and the user's state schemes.
4. Builds a new BM25 index using `BM25Retriever.from_documents()`.
5. Tokenizes the filtered documents and constructs the BM25 scoring index.
6. Executes the query against the newly created index.
7. Deduplicates retrieved chunks into schemes.

### Identified bottleneck

The main problem is repeated index construction.

For every query from the same user state, the application repeats the following operations:

- Scanning the complete BM25 document collection.
- Geographic filtering.
- Tokenizing thousands of documents.
- Constructing the BM25Okapi index.

However, the eligible document collection does not change between queries for the same state.

Therefore, rebuilding the same index repeatedly is unnecessary.

## 3. Proposed Solution: In-Memory LRU Cache

We will implement a state-specific BM25 index cache using Python's `functools.lru_cache`.

Instead of building the index for every query, we will:

1. Receive the user's state.
2. Check whether a BM25 index for that state already exists in the cache.
3. If cached, reuse the existing index.
4. If not cached, filter the global documents and build the state-specific index once.
5. Store the index in the cache.
6. Execute subsequent queries using the cached index.

### Geographic filtering

Each state-specific index contains:

- All eligible Central scheme documents.
- All eligible State scheme documents for that particular state.

For example, the Maharashtra index contains Central documents and Maharashtra-specific documents.

### Cache configuration

Initial configuration:

| Parameter | Value |
|---|---:|
| Cache mechanism | In-memory LRU |
| Maximum cached states | 8 |
| Cache key | Normalized state name |
| Cache value | State-specific BM25 index |
| Cache eviction | Least Recently Used |

The cache capacity of 8 is an initial configuration. It can be adjusted based on production memory measurements.

## 4. Experimental Benchmark

We implemented an experimental LRU cache in a notebook and compared it against the existing BM25 retrieval implementation.

### Test configuration

- Test queries: 100
- User state: Maharashtra
- BM25 retrieval k: 100
- Same BM25 corpus and tokenizer
- Cached index built before measuring query execution

### Latency comparison

| Metric | Existing BM25 | Cached BM25 |
|---|---:|---:|
| Mean latency | 705.20 ms | 59.66 ms |
| P95 latency | 1,188.59 ms | 82.10 ms |

### Performance improvement

| Metric | Improvement |
|---|---:|
| Mean latency reduction | 91.5% |
| P95 latency reduction | 93.1% |
| Mean speed improvement | 11.8x |

The cached implementation substantially reduces BM25 query latency by eliminating repeated filtering and index construction after the first cache miss.

## 5. Retrieval Ranking Validation

We compared the retrieved scheme rankings from the original implementation and the cached implementation.

| Validation | Result |
|---|---:|
| Total queries tested | 100 |
| Identical rankings | 100 |
| Different rankings | 0 |

The cached implementation returned identical rankings for all 100 test queries.

This confirms that the caching approach preserves the existing BM25 retrieval behaviour in the tested dataset.

## 6. Expected Production Architecture

The intended production flow:

```text
User Query
    |
    v
Get User State
    |
    v
Check State BM25 Cache
    |
    +---- Cache Hit ----> Reuse Existing BM25 Index
    |                            |
    +---- Cache Miss             |
             |                   |
             v                   |
      Filter Central + State     |
             |                   |
             v                   |
      Build BM25 Index           |
             |                   |
             v                   |
       Store in LRU Cache        |
             |                   |
             +-------------------+
                     |
                     v
              Execute BM25 Query
                     |
                     v
             Deduplicate Schemes
                     |
                     v
              Return Results
```

## 7. Implementation Considerations

The production implementation should address the following:

1. **Lazy index construction:** Build an index only when a state is requested for the first time.
2. **Cache reuse:** Reuse the same index for subsequent queries from that state.
3. **Thread safety:** Prevent simultaneous requests for the same uncached state from unnecessarily building duplicate indexes.
4. **Configurable retrieval k:** Preserve the existing `retrieve_bm25_schemes()` interface and support different retrieval k values without mutating a shared cached retriever.
5. **Cache observability:** Track cache hits, misses, index build time, and cache size.
6. **Memory management:** Start with a maximum of eight cached states and monitor memory consumption.
7. **Cache invalidation:** Rebuild indexes after application restart when the underlying BM25 corpus changes.

## 8. Scope

The initial optimization is limited to BM25 retrieval.

The following components will remain unchanged:

- Dense retrieval
- Reciprocal Rank Fusion (RRF)
- Cohere reranking
- Scheme classification
- Discovery and Detail retrieval logic

After implementation, we will benchmark the complete hybrid retrieval pipeline to measure the impact on end-to-end retrieval latency.

## 9. Conclusion

The BM25 bottleneck was caused primarily by rebuilding the same state-specific index for every query.

The experimental in-memory LRU cache reduced mean BM25 latency from 705.20 ms to 59.66 ms, with identical scheme rankings across all 100 tested queries.

The proposed production optimization will reuse state-specific BM25 indexes and eliminate repeated index construction, improving retrieval efficiency without changing the tested ranking behaviour.