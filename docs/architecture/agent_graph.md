# SEVA Agent Graph

**Source:** `src/agents/graphs/graph.py` and `src/agents/nodes/nodes.py`  
**Branch:** `fix/fresh-web-evidence`

## LangGraph flow

```mermaid
flowchart TD
    START([START]) --> CSS[check_scheme_selection]

    CSS -->|selection confirmed| SR[selected_scheme_retrieval]
    CSS -->|category already selected| RESP[scheme_response]
    CSS -->|selection error| END1([END])
    CSS -->|normal message| DI[decision_intent]

    DI -->|acknowledgement| END2([END])
    DI -->|continue| UQ[understand_query]
    DI -->|fallback / uncertain| CI[classify_intent]
    DI -->|selected scheme conversation| SR

    CI --> UQ

    UQ -->|scheme discovery| SS[scheme_search]
    UQ -->|selected scheme help| SR
    UQ -->|general help| GH[general_help]

    SS --> SC[scheme_classification]
    SC -->|success| SAG[scheme_assistance_grouping]
    SC -->|failed| SCE[scheme_classification_error]

    SAG --> RESP
    RESP --> END3([END])
    SCE --> END4([END])

    SR --> SA[selected_scheme_answer]
    SA --> END5([END])

    GH --> END6([END])
```

## Node responsibilities

| Node | Responsibility |
|---|---|
| `check_scheme_selection` | Handles category/scheme numeric selection and selected-scheme follow-up messages. |
| `decision_intent` | Uses Gemini Decision to detect acknowledgement or decide whether processing should continue. |
| `classify_intent` | Fallback LLM intent classification when Decision is uncertain or fails. |
| `understand_query` | Rewrites/understands the query using user profile and intent. |
| `scheme_search` | Retrieves scheme candidates. |
| `scheme_classification` | Classifies retrieved candidates as direct, related, or not relevant. |
| `scheme_classification_error` | Returns a safe error response if candidate classification fails. |
| `scheme_assistance_grouping` | Groups direct and related schemes by assistance category. |
| `scheme_response` | Builds the category response, or generates the scheme list for a selected category. |
| `selected_scheme_retrieval` | Retrieves detailed information for the selected scheme. |
| `selected_scheme_answer` | Generates the selected-scheme answer from retrieved detail context. |
| `general_help` | Handles general or currently unsupported workflows. |

## Where generation evaluation can start

- **Discovery classification:** `scheme_classification` — evaluates direct/related/not-relevant decisions.
- **Discovery answer generation:** `scheme_response` — LLM generation occurs in the `selection_stage == "scheme"` path. The category-stage response is assembled deterministically.
- **Selected-scheme answer generation:** `selected_scheme_answer` — generates an answer after detailed scheme retrieval.

The 500 direct-match discovery records should not automatically be treated as 500 selected-scheme answer cases. Choose the target node and construct its required input state/context before running the evaluation.
