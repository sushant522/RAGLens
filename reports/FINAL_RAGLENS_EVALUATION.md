# RAGLens — Final Evaluation Report

**Generated:** 2026-12-20 10:34:20

## 1. Evaluation Overview

- Benchmark: RAGLens 24-Paper Research Retrieval and Abstention Benchmark
- Benchmark version: 1.1.0
- Total questions: 34
- Completed questions: 34
- Answerable questions: 24
- Unanswerable questions: 10
- Retrieval mode: hybrid
- Top-K: 5
- Indexed chunks: 3045
- Embedding model: sentence-transformers/all-MiniLM-L6-v2
- Generation provider: groq
- Generation model: openai/gpt-oss-120b

## 2. Final Metrics

| Metric | Result |
|---|---:|
| Hit Rate@5 | 0.4167 |
| Precision@5 | 0.1417 |
| Recall@5 | 0.0812 |
| Answer correctness proxy | 0.4167 |
| Abstention accuracy | 1.0000 |
| Evidence support proxy | 0.6250 |
| Lexical faithfulness proxy | 1.0000 |
| Mean supported claim ratio | 1.0000 |
| Citation support rate | 0.1471 |
| Mean generation time (seconds) | 1.1846 |

## 3. Question-Level Results

All 34 records from the final evaluation CSV are included below.

### 1. paper_01_rag_original

- **id:** paper_01_rag_original
- **question:** How does the original RAG paper combine parametric and non-parametric memory?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 5
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2005.11401_retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks.pdf p9 \| arxiv_2005.11401_retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks.pdf p2 \| arxiv_2005.11401_retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks.pdf p19 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p11 \| arxiv_2005.11401_retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks.pdf p2
- **answer:** The original Retrieval‑Augmented Generation (RAG) model fuses a **pre‑trained parametric generator** (e.g., BART) with a **pre‑trained non‑parametric retriever** that accesses an external knowledge index. During both training and inference the model **marginalizes over the retrieved documents** (using a top‑K approximation, either per‑output or per‑token) so that the generator conditions its output on the passages returned by the retriever. Thus the parametric language model and the non‑parametric memory are combined by jointly learning to retrieve relevant documents and generate text conditioned on them [2][5].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 3
- **supported_claim_count:** 3
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4277
- **generation_seconds:** 1.9333
- **generation_provider:** 
- **generation_model:** 

### 2. paper_02_rag_llm_survey

- **id:** paper_02_rag_llm_survey
- **question:** Which practical challenge related to model knowledge does the RAG survey identify?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 9
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p44 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p14 \| arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p1 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p5 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p16
- **answer:** The survey points out that, although RAG can help reduce hallucinations, it still struggles when the model encounters unfamiliar data, and that large language models have difficulty learning new factual information through unsupervised fine‑tuning — a practical challenge related to the model’s knowledge [4].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 1
- **supported_claim_count:** 1
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4264
- **generation_seconds:** 0.8665
- **generation_provider:** 
- **generation_model:** 

### 3. paper_03_ragas

- **id:** paper_03_ragas
- **question:** Which three aspects of a RAG pipeline does RAGAS distinguish when evaluating quality?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 7
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p14 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p3 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p12 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p7 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p2
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4
- **generation_seconds:** 0.9354
- **generation_provider:** 
- **generation_model:** 

### 4. paper_04_ares

- **id:** paper_04_ares
- **question:** What three dimensions does the ARES framework evaluate in RAG systems?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 30
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p3 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p3 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p4 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p6 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p2
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4548
- **generation_seconds:** 0.8181
- **generation_provider:** 
- **generation_model:** 

### 5. paper_05_rag_evaluation_survey

- **id:** paper_05_rag_evaluation_survey
- **question:** Which three metric categories are highlighted in the RAG evaluation survey?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 4
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p4 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p9 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p14 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p12 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p3
- **answer:** The survey emphasizes three core categories for evaluating RAG systems – the **evaluation target**, the **dataset** employed, and the **metric** (i.e., how to measure) [1][5].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 1
- **supported_claim_count:** 1
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.5352
- **generation_seconds:** 1.0499
- **generation_provider:** 
- **generation_model:** 

### 6. paper_06_ragtruth

- **id:** paper_06_ragtruth
- **question:** What kind of hallucinations is the RAGTruth corpus designed to analyze?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 7
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2401.00396_ragtruth-a-hallucination-corpus-for-trustworthy-rag-models.pdf p2 \| arxiv_2401.00396_ragtruth-a-hallucination-corpus-for-trustworthy-rag-models.pdf p8 \| arxiv_2401.00396_ragtruth-a-hallucination-corpus-for-trustworthy-rag-models.pdf p8 \| arxiv_2401.00396_ragtruth-a-hallucination-corpus-for-trustworthy-rag-models.pdf p8 \| arxiv_2401.00396_ragtruth-a-hallucination-corpus-for-trustworthy-rag-models.pdf p3
- **answer:** The RAGTruth corpus is built to study **word‑level hallucinations that arise in Retrieval‑Augmented Generation (RAG) settings**, i.e., inconsistencies between the retrieved context and the model’s generated response. It provides detailed word‑level annotations specifically for the RAG scenario to enable analysis of these types of hallucinations【1†L1-L7】【5†L1-L7】.
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4268
- **generation_seconds:** 0.8851
- **generation_provider:** 
- **generation_model:** 

### 7. paper_07_self_rag

- **id:** paper_07_self_rag
- **question:** Why can retrieving a fixed number of passages for every query be harmful?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 6
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2403.14403_adaptive-rag-retrieval-through-question-complexity.pdf p3 \| arxiv_2403.14403_adaptive-rag-retrieval-through-question-complexity.pdf p3 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p8 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p17 \| arxiv_2403.14403_adaptive-rag-retrieval-through-question-complexity.pdf p4
- **answer:** Retrieving a fixed set of passages for every query ignores the fact that real‑world queries differ widely in difficulty.  Simple questions may be answered with little or no external context, so pulling a preset number of passages wastes computation and adds unnecessary noise, while complex, multi‑hop questions often need more (or different) evidence than a single, fixed‑size retrieval can provide.  Consequently, a non‑adaptive “one‑size‑fits‑all” retrieval strategy can be inefficient for easy queries and insufficient for hard ones [1][2].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 3
- **supported_claim_count:** 3
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3491
- **generation_seconds:** 1.5062
- **generation_provider:** 
- **generation_model:** 

### 8. paper_08_adaptive_rag

- **id:** paper_08_adaptive_rag
- **question:** What signal does Adaptive-RAG use to choose among retrieval strategies?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 23
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p4 \| arxiv_2403.14403_adaptive-rag-retrieval-through-question-complexity.pdf p14 \| arxiv_2403.14403_adaptive-rag-retrieval-through-question-complexity.pdf p14 \| arxiv_2403.14403_adaptive-rag-retrieval-through-question-complexity.pdf p7 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p5
- **answer:** Adaptive‑RAG decides which retrieval‑augmented generation path to follow by looking at a **classifier‑driven signal of query complexity**.  The model first predicts a special “retrieval” token; when the token’s confidence exceeds a preset threshold, the system interprets the query as needing retrieval.  The classifier’s assessment of the query’s complexity then determines whether to use a non‑retrieval, single‑step, or multi‑step retrieval strategy【2†L1-L4】【3†L1-L4】.
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 3
- **supported_claim_count:** 3
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3166
- **generation_seconds:** 1.077
- **generation_provider:** 
- **generation_model:** 

### 9. paper_09_crag

- **id:** paper_09_crag
- **question:** What does the CRAG retrieval evaluator produce before corrective retrieval actions are selected?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 6
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p10 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p5 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p3 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p4 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p2
- **answer:** The retrieval evaluator first **evaluates the relevance of the retrieved documents and quantifies a confidence degree** for each query. This confidence score is then used to decide which corrective retrieval action (Correct, Incorrect, or Ambiguous) should be triggered [4][5].
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3926
- **generation_seconds:** 0.9233
- **generation_provider:** 
- **generation_model:** 

### 10. paper_10_raptor

- **id:** paper_10_raptor
- **question:** How does RAPTOR organise documents for retrieval across different levels of context?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 7
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p18 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p1 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p22 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p1 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p6
- **answer:** RAPTOR does not keep a flat list of passages. Instead it builds a **bottom‑up tree** over a document:  * The text is first split into small chunks.   * Those chunks are **clustered** and each cluster is turned into a **summary**.   * The summaries are then clustered and summarized again, and this process repeats, producing multiple layers of nodes—from leaf‑level chunks up to high‑level abstract nodes [2][4].  Because the tree contains both **low‑level (leaf) chunks** and **high‑level summaries**, RAPTOR can retrieve nodes from any layer that matches the granularity a question needs. In practice it “selects nodes from different layers depending on the level of granularity required by the question” [1], and a large share of the retrieved nodes come from non‑leaf layers such as the first and second layers of the tree [3]. This hierarchical organization lets the system load into an LLM context pieces of the text at the appropriate level of detail.
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** True
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 7
- **supported_claim_count:** 7
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3904
- **generation_seconds:** 1.4222
- **generation_provider:** 
- **generation_model:** 

### 11. paper_11_graphrag

- **id:** paper_11_graphrag
- **question:** How does GraphRAG prepare a corpus for answering global, collection-wide questions?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 1
- **relevant_total_chunks:** 4
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p2 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p1 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p12 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p2 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p3
- **answer:** GraphRAG first **indexes the whole collection as a graph**. An LLM is used in two stages: it extracts entities and relations from every source document to build an **entity knowledge graph**, and then it creates higher‑level “community” summaries that describe large sections of the corpus — these summaries act as a form of “self‑memory” that are generated in parallel and iteratively aggregated into global summaries [2][5].    The resulting graph index together with the hierarchical community summaries give the system a **global view of the entire collection**, which it later exploits in a map‑reduce answering step (the map step uses the community summaries to produce partial answers, and the reduce step combines them into a final answer) [1].    Thus, GraphRAG prepares a corpus for collection‑wide questions by (1) building an entity‑centric graph from the documents, and (2) generating and aggregating community‑level summaries that provide global descriptions of the corpus.   [2][5][1]
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** True
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 4
- **supported_claim_count:** 4
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3732
- **generation_seconds:** 1.1412
- **generation_provider:** 
- **generation_model:** 

### 12. paper_12_rag_aigc_survey

- **id:** paper_12_rag_aigc_survey
- **question:** What does retrieval add to the generation process in the AIGC survey's description of RAG?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 10
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p3 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p1 \| arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p2 \| arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p1 \| arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p1
- **answer:** Retrieval supplies the generator with relevant information drawn from a data store. In the RAG workflow the retriever first fetches pertinent items (or “objects”) for the input query, and those retrieval results are then fed to the generator as augmentation, allowing the generator to produce its output with that extra context. This added retrieval step is said to “enhance the generation process by retrieving relevant objects from available data stores, leading to higher accuracy and better robustness”【1†L1-L4】【5†L1-L4】
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 3
- **supported_claim_count:** 3
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4198
- **generation_seconds:** 6.2216
- **generation_provider:** 
- **generation_model:** 

### 13. paper_13_rag_nlp_survey

- **id:** paper_13_rag_nlp_survey
- **question:** Which three LLM limitations are identified as motivations for RAG in the NLP survey?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 3
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p2 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p13 \| arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p3 \| arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p2 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p1
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3701
- **generation_seconds:** 1.9851
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 14. paper_14_lost_middle

- **id:** paper_14_lost_middle
- **question:** Where in a long context do language models tend to use relevant information most effectively?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 12
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2307.03172_lost-in-the-middle-how-language-models-use-long-contexts.pdf p7 \| arxiv_2307.03172_lost-in-the-middle-how-language-models-use-long-contexts.pdf p1 \| arxiv_2307.03172_lost-in-the-middle-how-language-models-use-long-contexts.pdf p1 \| arxiv_2307.03172_lost-in-the-middle-how-language-models-use-long-contexts.pdf p2 \| arxiv_2307.03172_lost-in-the-middle-how-language-models-use-long-contexts.pdf p10
- **answer:** Language models are most effective at using relevant information when it appears at the **beginning or the end** of a long input context. Their performance is highest in those positions and drops sharply when the needed information is located in the middle of the context [1][3][4].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** True
- **citation_supported:** True
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3593
- **generation_seconds:** 0.7188
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 15. paper_15_rgb_benchmark

- **id:** paper_15_rgb_benchmark
- **question:** Which four fundamental abilities does the RGB benchmark use to assess RAG models?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 18
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p14 \| arxiv_2309.01431_benchmarking-large-language-models-in-retrieval-augmented-generation.pdf p7 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p3 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p7 \| arxiv_2309.01431_benchmarking-large-language-models-in-retrieval-augmented-generation.pdf p1
- **answer:** The RGB benchmark evaluates RAG models on four fundamental abilities:  1. **Noise Robustness**   2. **Negative Rejection**   3. **Information Integration**   4. **Counterfactual Robustness**    These four abilities are explicitly listed as the core capabilities assessed by RGB [2][3].
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** True
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 5
- **supported_claim_count:** 5
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.5602
- **generation_seconds:** 0.7238
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 16. paper_16_ragchecker

- **id:** paper_16_ragchecker
- **question:** Which parts of a RAG system are covered by RAGChecker's diagnostic metrics?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 5
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p2 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p20 \| arxiv_2405.07437_evaluation-of-retrieval-augmented-generation-a-survey.pdf p3 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p23 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p22
- **answer:** RAGCHECKER provides fine‑grained diagnostic metrics for **both the retriever and the generator components** of a RAG system [1]. It evaluates the retrieval stage (e.g., recall of ground‑truth claims, precision of retrieved context) as well as the generation stage, though the paper notes that the retriever metrics are currently less insightful than those for the generator [5].
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4119
- **generation_seconds:** 0.8793
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 17. paper_17_atlas

- **id:** paper_17_atlas
- **question:** What Natural Questions result does Atlas report when trained with only 64 examples?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 5
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p2 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p13 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p17 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p19 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p33
- **answer:** Atlas reports an accuracy of about **42 % on NaturalQuestions when fine‑tuned with only 64 examples** (specifically 42.4 % in the paper)【1†L1-L3】【4†L1-L3】
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 1
- **supported_claim_count:** 1
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4098
- **generation_seconds:** 0.6883
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 18. paper_18_realm

- **id:** paper_18_realm
- **question:** What learning signal is used to pre-train the REALM knowledge retriever?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 1
- **relevant_total_chunks:** 6
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2002.08909_realm-retrieval-augmented-language-model-pre-training.pdf p2 \| arxiv_2002.08909_realm-retrieval-augmented-language-model-pre-training.pdf p5 \| arxiv_2002.08909_realm-retrieval-augmented-language-model-pre-training.pdf p1 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p7 \| arxiv_2002.08909_realm-retrieval-augmented-language-model-pre-training.pdf p5
- **answer:** The retriever is trained with a **performance‑based signal from the language model**: during unsupervised pre‑training, any retrieved document that lowers the language model’s loss (e.g., improves its perplexity or prediction accuracy) is rewarded, while unhelpful retrievals are penalized [1]. This signal is formalized as the gradient of the log‑likelihood ∇ log p(y \| x), which depends on the relevance score f(x,z) weighted by a term r(z) that reflects how much the retrieval improves the model’s prediction [2].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3163
- **generation_seconds:** 0.9979
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 19. paper_19_fusion_in_decoder

- **id:** paper_19_fusion_in_decoder
- **question:** How does Fusion-in-Decoder combine information from multiple retrieved passages?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 6
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2007.01282_leveraging-passage-retrieval-with-generative-models-for-open-domain-qa.pdf p3 \| arxiv_2007.01282_leveraging-passage-retrieval-with-generative-models-for-open-domain-qa.pdf p3 \| arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p19 \| arxiv_2007.01282_leveraging-passage-retrieval-with-generative-models-for-open-domain-qa.pdf p2 \| arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p19
- **answer:** Fusion‑in‑Decoder first encodes each retrieved passage (concatenated with the question and its title) **independently** in the encoder. The encoder produces a separate representation for every passage‑question pair. In the decoder, all of these passage representations are **concatenated** and the decoder’s attention mechanism operates over the combined sequence, allowing it to **jointly aggregate evidence** from all passages when generating the answer【1†L1-L4】【2†L4-L7】. This decoder‑only attention over the stacked passage representations is the core way Fusion‑in‑Decoder fuses information from multiple retrieved passages【4†L1-L5】.
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 4
- **supported_claim_count:** 4
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4263
- **generation_seconds:** 1.6815
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 20. paper_20_dpr

- **id:** paper_20_dpr
- **question:** What is the core retrieval architecture introduced by Dense Passage Retrieval?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 7
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p2 \| arxiv_2004.04906_dense-passage-retrieval-for-open-domain-question-answering.pdf p2 \| arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p4 \| arxiv_2004.04906_dense-passage-retrieval-for-open-domain-question-answering.pdf p2 \| arxiv_2402.19473_retrieval-augmented-generation-for-ai-generated-content-a-survey.pdf p9
- **answer:** Dense Passage Retrieval (DPR) is built around a **dense encoder** that maps each text passage (and the query) into a low‑dimensional, continuous vector ( d‑dimensional ) and then constructs an index over all M passages.  At run‑time the system retrieves the top‑k most similar passages by searching this dense vector index (typically with an approximate nearest‑neighbor search) [2][4].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3298
- **generation_seconds:** 0.9693
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 21. paper_21_colbertv2

- **id:** paper_21_colbertv2
- **question:** Which two techniques does ColBERTv2 combine to improve retrieval quality and space efficiency?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 7
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p3 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p7 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p9 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p2 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p7
- **answer:** ColBERTv2 boosts retrieval quality by pairing a **cross‑encoder with hard‑negative mining** (§3.2) and cuts its storage needs by applying a **residual compression mechanism** (§3.3), which together raise quality while shrinking the space footprint [4].
- **abstained:** False
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 1
- **supported_claim_count:** 1
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3942
- **generation_seconds:** 0.5829
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 22. paper_22_replug

- **id:** paper_22_replug
- **question:** How does REPLUG connect retrieved documents to a frozen black-box language model?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 1
- **relevant_total_chunks:** 6
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2301.12652_replug-retrieval-augmented-black-box-language-models.pdf p2 \| arxiv_2301.12652_replug-retrieval-augmented-black-box-language-models.pdf p3 \| arxiv_2301.12652_replug-retrieval-augmented-black-box-language-models.pdf p1 \| arxiv_2301.12652_replug-retrieval-augmented-black-box-language-models.pdf p4 \| arxiv_2301.12652_replug-retrieval-augmented-black-box-language-models.pdf p2
- **answer:** REPLUG links the retrieved texts to the frozen language model by **prepending the retrieved documents to the input context** before it is passed to the LM. In practice, each retrieved document is added to the prompt (or input) and the LM processes this augmented input as a black‑box, without any special cross‑attention mechanisms [3][2].
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** True
- **citation_supported:** True
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 2
- **supported_claim_count:** 2
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4339
- **generation_seconds:** 0.7774
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 23. paper_23_kilt

- **id:** paper_23_kilt
- **question:** What does the acronym KILT stand for in the benchmark paper?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 2
- **relevant_total_chunks:** 11
- **hit_at_k:** True
- **retrieved_sources:** arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p15 \| arxiv_2009.02252_kilt-a-benchmark-for-knowledge-intensive-language-tasks.pdf p2 \| arxiv_2009.02252_kilt-a-benchmark-for-knowledge-intensive-language-tasks.pdf p2 \| arxiv_2009.02252_kilt-a-benchmark-for-knowledge-intensive-language-tasks.pdf p3 \| arxiv_2009.02252_kilt-a-benchmark-for-knowledge-intensive-language-tasks.pdf p6
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** False
- **evidence_support_proxy:** False
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3543
- **generation_seconds:** 0.6304
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 24. paper_24_beir

- **id:** paper_24_beir
- **question:** How many publicly available datasets are included in the BEIR benchmark?
- **answerable:** True
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 5
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p20 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p5 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p4 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p2 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p17
- **answer:** The BEIR benchmark comprises 19 publicly available datasets【1†L1-L3】.
- **abstained:** False
- **answer_correct_proxy:** False
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 1.0
- **supported_claim_ratio:** 1.0
- **claim_count:** 1
- **supported_claim_count:** 1
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4076
- **generation_seconds:** 2.9537
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 25. negative_01

- **id:** negative_01
- **question:** What was the exact cloud-computing invoice in US dollars for training the original RAG model?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p16 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p15 \| arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p38 \| arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p50 \| arxiv_2310.11511_self-rag-learning-to-retrieve-generate-and-critique.pdf p10
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3548
- **generation_seconds:** 1.5766
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 26. negative_02

- **id:** negative_02
- **question:** What was the total amount paid to human annotators in US dollars for creating the RAGAS evaluation data?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p16 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p17 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p18 \| arxiv_2005.11401_retrieval-augmented-generation-for-knowledge-intensive-nlp-tasks.pdf p17 \| arxiv_2310.11511_self-rag-learning-to-retrieve-generate-and-critique.pdf p10
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4545
- **generation_seconds:** 0.8418
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 27. negative_03

- **id:** negative_03
- **question:** What was the electricity cost in Indian rupees for running all ARES experiments?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2311.09476_ares-an-automated-evaluation-framework-for-rag-systems.pdf p9 \| arxiv_2301.12652_replug-retrieval-augmented-black-box-language-models.pdf p12 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p17 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p16 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p15
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3856
- **generation_seconds:** 0.5111
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 28. negative_04

- **id:** negative_04
- **question:** How many GPU-hours were billed to the Self-RAG authors by their cloud provider?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p16 \| arxiv_2311.09476_ares-an-automated-evaluation-framework-for-rag-systems.pdf p9 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p15 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p10 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p19
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3274
- **generation_seconds:** 0.7296
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 29. negative_05

- **id:** negative_05
- **question:** What annual commercial revenue did GraphRAG generate in 2024?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p3 \| arxiv_2309.01431_benchmarking-large-language-models-in-retrieval-augmented-generation.pdf p5 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p2 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p3 \| arxiv_2404.16130_from-local-to-global-a-graph-rag-approach.pdf p4
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4117
- **generation_seconds:** 0.6177
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 30. negative_06

- **id:** negative_06
- **question:** What was the exact monthly production-hosting bill for the RAPTOR system?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p8 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p8 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p7 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p16 \| arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p8
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3778
- **generation_seconds:** 0.6134
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 31. negative_07

- **id:** negative_07
- **question:** What was the total purchase price of the GPU hardware used for the DPR experiments?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2401.18059_raptor-recursive-abstractive-processing-for-tree-organized-retrieval.pdf p7 \| arxiv_2311.09476_ares-an-automated-evaluation-framework-for-rag-systems.pdf p9 \| arxiv_2401.15884_corrective-retrieval-augmented-generation.pdf p15 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p16 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p19
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3667
- **generation_seconds:** 1.074
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 32. negative_08

- **id:** negative_08
- **question:** What was the exact carbon footprint in kilograms of CO2 equivalent for the Atlas training run?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p17 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p29 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p13 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p13 \| arxiv_2208.03299_atlas-few-shot-learning-with-retrieval-augmented-language-models.pdf p14
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3541
- **generation_seconds:** 0.7317
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 33. negative_09

- **id:** negative_09
- **question:** What licensing fee in US dollars did the authors charge companies to use the BEIR benchmark?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p20 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p5 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p17 \| arxiv_2112.01488_colbertv2-effective-and-efficient-retrieval-via-lightweight-late-interac.pdf p19 \| arxiv_2104.08663_beir-a-heterogeneous-benchmark-for-zero-shot-ir-evaluation.pdf p3
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.4486
- **generation_seconds:** 0.6394
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

### 34. negative_10

- **id:** negative_10
- **question:** How many paying enterprise customers used RAGChecker during its first commercial year?
- **answerable:** False
- **retrieved_count:** 5
- **relevant_retrieved:** 0
- **relevant_total_chunks:** 0
- **hit_at_k:** False
- **retrieved_sources:** arxiv_2407.13193_retrieval-augmented-generation-for-natural-language-processing-a-survey.pdf p33 \| arxiv_2312.10997_retrieval-augmented-generation-for-large-language-models-a-survey.pdf p16 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p2 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p23 \| arxiv_2408.08067_ragchecker-a-fine-grained-framework-for-diagnosing-rag.pdf p20
- **answer:** I cannot answer this question from the provided documents.
- **abstained:** True
- **answer_correct_proxy:** True
- **evidence_support_proxy:** True
- **citation_supported:** False
- **faithfulness_proxy:** 
- **supported_claim_ratio:** 
- **claim_count:** 0
- **supported_claim_count:** 0
- **faithfulness_method:** lexical_overlap_proxy
- **embedding_retrieval_seconds:** 0.3309
- **generation_seconds:** 0.574
- **generation_provider:** groq
- **generation_model:** openai/gpt-oss-120b

## 4. Evaluation Limitations

- Answer correctness is a required-term lexical proxy, not a human or LLM semantic judgement.
- Evidence support proxy checks expected terms in retrieved text; it is not a full faithfulness judge.
- Citation support checks whether any cited source ID maps to a labelled relevant source/page; it does not prove every claim is cited.
- Precision/recall are chunk-level using labelled relevant source/page pairs; multiple chunks from one page can count as relevant.
- Unanswerable questions may retrieve topically related pages; abstention is assessed separately from retrieval hit rate.

## 5. Interpretation

- All 34 benchmark questions completed successfully.
- All 10 unanswerable questions were correctly handled according to the abstention metric.
- Retrieval performance indicates scope for improving relevant chunk retrieval.
- Answer correctness, evidence support and faithfulness values are proxies, not human-validated semantic judgments.
- Citation support does not establish that every generated claim has a valid citation.

## 6. Source Files

- `reports/research_evaluation/evaluation_results.csv`
- `reports/research_evaluation/evaluation_report.json`
- `reports/research_evaluation/evaluation_generation_checkpoint.csv`

The original evaluation files and checkpoint have been preserved.
