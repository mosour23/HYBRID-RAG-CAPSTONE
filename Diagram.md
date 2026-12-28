# System flow

The path of one question through the system. The controller gives a score from
0 to 100: up to 50 goes to OP-RAG, above 50 goes to Long-Context.

```mermaid
flowchart TD
    Q([User Query]) --> QA[Query Analyzer]
    
    subgraph Feature Extraction
        QA -->|Extracts| SD[Semantic Density]
        QA -->|Extracts| MHR[Multi-hop Requirement]
    end
    
    SD --> FLC{Fuzzy Logic Controller}
    MHR --> FLC
    
    FLC -->|Score <= 50| PF[Pipeline Factory]
    FLC -->|Score > 50| PF
    
    PF -->|Routes to RAG| RAG[OP-RAG Pipeline]
    PF -->|Routes to LC| LC[Long-Context Pipeline]
    
    subgraph Order-Preserving RAG
        RAG --> R1[FAISS L2 Retrieval]
        R1 --> R2[Re-sort by Original Index]
        R2 --> R3[LLM Generation]
    end
    
    subgraph Long-Context Mitigation
        LC --> L1[Full Document Loading]
        L1 --> L2[Adversarial Isolation Prompt]
        L2 --> L3[LLM Generation]
    end
    
    R3 --> OUT([Final Response])
    L3 --> OUT
```
