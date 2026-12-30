# Week 5 — Document Engineering and Dataset Quality

Applied AI Engineering Bootcamp | Local-first | 30 December 2026

## 1. Executive summary

Week 5 focused on preparing reliable knowledge for retrieval-augmented generation (RAG). We moved from a four-document controlled bilingual corpus to a public AI engineering and governance corpus of 23 documents, approximately 99,920 words by preliminary inspection, in PDF, HTML, Markdown and TXT formats.

The central lesson: an excellent embedding model or LLM cannot reliably recover information that was lost, fragmented, misinterpreted or made obsolete before retrieval.

**Recommended architecture:** preserve document structure first, split long prose within sections using sentence/recursive or validated semantic boundaries, handle tables and code as specialized content, enrich searchable representations with relevant section metadata, and expand to parent context selectively. Track document revisions, evidence and knowledge validity independently of similarity. Build evaluation questions from both curated evidence and real user interactions.

This recommendation is a design starting point, not a demonstrated optimal universal configuration. The final integrated lab used structure-aware chunking with table-row splitting, section enrichment and parent-child retrieval. It did not yet implement and compare a full semantic/code-aware hybrid at scale.

## 2. Complete system architecture

```text
Public/authorized documents
    |
Acquisition manifest (source URL, bytes, SHA-256, fetched time)
    |
Format-specific extraction (PDF / HTML / Markdown / TXT)
    |
Unified document schema + extraction quality checks
    |
Document/revision registry + knowledge validity relationships
    |
Structure-aware routing
    |-- prose: sentence/recursive or semantic split within section
    |-- table: preserve rows; repeat validated headers as enrichment
    |-- code: preserve logical blocks, then specialized fallback
    |
Child chunks + original text/offsets + enriched embedding text
    |
Parent context store + retrieval index
    |
Similarity retrieval -> optional reranking -> selective parent expansion
    |
Answer generation with claim-level evidence/citations
    |
Evaluation, traceability, monitoring and incremental updates
```

In Week 5, the final working pipeline ends at retrieval and context construction. Full answer generation, hybrid retrieval, reranking and comprehensive RAG evaluation are later work.

## 3. Module 1 — Document ingestion

### Core concepts

- PDF: native text extraction, page provenance, reading order and tables. Use OCR for scanned pages; an ordinary text parser does not read pixels. Mixed documents may require OCR per page or even per region.
- HTML: distinguish content from navigation, headers, footers, tables and nested/expandable content. Do not remove all footers blindly: a policy can appear there.
- Markdown: retain headings, lists, code indentation, tables and hierarchical sections.
- TXT: preserve useful paragraphs and line breaks; normalize whitespace carefully.
- Document structure: blocks carry type, page, section path, method, region, bounding box (when available) and IDs.
- Metadata: declared ID, version, effective date, title and language should be extracted from the source and traced to a block. Missing metadata should remain null rather than be guessed.
- Unified schema: every supported input format becomes a consistent validated Document object. Pydantic's model_validate() is inherited from BaseModel via StrictModel. Schema validation checks representation, not factual correctness.

### Identity and provenance fields

| Field | Role |
|---|---|
| source_id | Identity of the source in its namespace |
| source_path / source_url | Source location |
| content_sha256 | Exact file bytes fingerprint |
| revision_id | Specific source revision |
| declared_document_id | Business identifier stated by the document owner |
| version | Declared business version, not necessarily the file revision |
| effective_date | When knowledge is applicable |
| block_id | Extracted evidence/block identity |
| page / section_path | Location within original document |
| start_char / end_char | Offsets in the extracted text representation, end exclusive |

A source identity based only on relative path should be namespaced by collection in production. A renamed or relocated file is not automatically the same business document.

### Measured results (controlled corpus)

| Experiment | Result |
|---|---|
| Initial ingestion quality | 6/6 status classifications correct (100%), but only 50% expected evidence coverage |
| HTML footer evidence | Baseline 1/2; improved 2/2 |
| Scanned/mixed PDF evidence coverage | Baseline 1/3 (33.33%); OCR-assisted 3/3 (100%) |
| Metadata fields | 12/12 matched; known fields 7/7; false fill 0/5 missing fields; known-field provenance 7/7 |
| Tests reported | 13 ingestion, 6 structure, 6 PDF/OCR tests passed |

Status accuracy is the proportion of documents assigned the expected extraction status, not the proportion of all text extracted. Evidence coverage is the proportion of annotated evidence items recovered. The denominators matter.

Limitations: these are small controlled tests. Native text extraction on pages with both a text heading and an image can miss image evidence. A nonempty extraction is not proof of completeness. Table and layout reconstruction need independent validation.

### Real corpus findings

All 23 sources downloaded with zero acquisition errors (8 HTML, 3 PDF, 9 MD, 3 TXT). Preliminary inspection found 122 PDF pages with zero empty native-text pages. All 23 unified documents had status ok. That does not establish completeness.

The HTML audit showed 100% unique heading text presence for pages with headings; one Indonesian page had zero headings, so its metric was not applicable. The NIST Measure and Manage pages actually retained approximately 100.75% and 101.80% of preliminary word counts. Values over 100% can reflect added/repeated content, normalization differences, or a different content-selection region; not improved factual coverage.

Crucially NIST Measure had a single extracted list-item block of 10,213 words; NIST Manage had one of 3,144 words. Most text survived but nested structural hierarchy was flattened. This needs a nested HTML extraction improvement. Several NIST pages gained exactly 122 words; possible repeated boilerplate, not independently confirmed. PDF text/table/layout quality on public sources has not yet been exhaustively assessed.

## 4. Module 2 — Chunking strategies

### Techniques and when to use them

| Technique | Benefit | Limitation / appropriate use |
|---|---|---|
| Fixed-size | Simple, predictable workload and useful baseline | Can split facts, headings, tables and code arbitrarily |
| Overlap | Preserves some boundary-spanning evidence | Repeated text, embedding/index cost, duplicate results; cannot guarantee all long spans |
| Recursive | Prefer larger logical boundaries, fall back to smaller | Quality depends on chosen delimiters and parsing |
| Sentence-based | Keep sentences intact when possible | Long sentences and mixed topics still need handling |
| Semantic | Detect topic shifts from adjacent units' embeddings | Threshold depends on model, domain and length; may fragment related content |
| Structure-aware | Preserve natural sections, lists, tables and code | Depends on trustworthy extraction; large or poor hierarchy requires fallback |
| Parent-child | Search focused children, recover surrounding context | More context does not necessarily improve evidence coverage; may increase latency, noise and cost |

For fixed-size chunk length L and overlap O, stride = L - O. Overlap is not a guarantee of complete evidence if a required span is longer than the overlap's protected boundary region. Use token limits for actual model budgets; words were used as a readily inspectable approximation in the labs.

### Semantic chunking versus duplicate detection

Semantic chunking works on the ordered sequence of sentences or paragraphs within a document. Embed each unit once. Compare adjacent units (for example S1-S2, S2-S3) and consider boundaries where semantic continuity is weak.

Duplicate detection compares separate documents without assuming sequence. A full pairwise similarity matrix can identify candidates. These are different problems; semantic segmentation is not KNN clustering across independent documents.

The four-sentence semantic demonstration produced cosine similarities 0.7623, 0.6458 and 0.7585 across adjacent sentence pairs. These scores illustrate a local topic transition, not a calibrated global threshold.

### Recommended production chunking recipe

1. Inspect the document and preserve structural hierarchy first.
2. Route tables and code separately from prose. Keep a small table or coherent code block intact when it fits.
3. For prose, use headings/section boundaries first. Pack short related paragraphs or sentences without crossing unrelated sections.
4. If a section is too long, prefer recursive or sentence-boundary splitting. Apply semantic segmentation inside a sufficiently long section if it contains topic changes; calibrate thresholds on representative examples. Retain maximum and minimum sizes and a fallback for overly long units. Do not run semantic comparisons over arbitrary independent documents as a chunking method.
5. Use limited overlap only when evidence frequently crosses boundaries. Do not add overlap everywhere by default. Consider neighboring-context expansion instead.
6. Preserve exact source text and offsets; create separate enriched representations for retrieval and generation.
7. Evaluate evidence containment, context budget, retrieval evidence recall, latency and index size on the same corpus and questions. Do not choose a strategy solely from chunk count or 100% character coverage.

### Enrichment and parent context

| Representation | Contents |
|---|---|
| text | Original extracted source passage and valid character offsets |
| embedding_text | Original passage plus relevant title/section and verified contextual metadata; verified table headers where appropriate |
| context_text | Passage plus source-grounded context supplied to generation |
| parent context | Larger natural section or contiguous group of related children with stable parent_id |

Use title/section metadata to preserve the meaning of phrases such as "required evidence" or "measure 1", but avoid overwhelming the embedding with repeated unrelated headings. Keep validity metadata for deterministic filtering and resolution rather than assuming embedding similarity will determine which policy is current. Account for enrichment in the actual token budget.

A parent is a larger context unit containing a child, not necessarily a new document hierarchy. Build and store the relationship during indexing; at retrieval time, find the child, look up its parent by ID, deduplicate parents, and expand only when useful. A parent may be a whole short document, a section, or a bounded contiguous group. Do not indiscriminately combine unrelated sections or documents.

### Measured results (controlled corpus)

| Strategy | Chunks | Annotated evidence containment |
|---|---:|---:|
| Fixed 35 words, overlap 0 | 10 | 4/8 = 50% |
| Fixed 35 words, overlap 10 | 10 | 7/8 = 87.5% |
| Structure-aware 35 words | 19 | 8/8 = 100% |

Source evidence was present in both fixed runs; missing containment was caused by boundary fragmentation. The overlap experiment's unchanged chunk count was particular to this small corpus. Structure-aware produced more chunks, and three heading-only chunks were excluded from search.

Parent-child controlled corpus: 15 parents, 19 children, 16 searchable children. At k=1, macro evidence recall improved from 66.67% to 83.33% with parent expansion. At k=3, both achieved 83.33%. The cross-document Q03 still missed its required evidence because the correct child was not retrieved. Decomposing the question did not fix this with k=1 per subquery. The target passage appeared at rank 4 for both reformulations; a different ranking strategy is needed.

### Measured results (real corpus, max original chunk size 200 words)

| Strategy | Documents processed | Chunks | Source character coverage on processed docs | Notes |
|---|---:|---:|---:|---|
| Fixed, overlap 40 | 23/23 | 606 | 100% | Average 197.5 words; word multiplier 1.242 |
| Structure-aware | 21/23 | 636 | 100% | Average 108.4 words; word multiplier 1.000; two oversized-table failures |
| Table-aware structure extension | 23/23 | 870 | 100% | 63 oversized-table chunks, no oversized-row fragments, 48 chunks with unverified headers, zero errors |

For an apples-to-apples comparison on the same 21 documents, fixed produced 434 chunks versus 636 structure-aware (+46.5%). The 870-chunk full table-aware collection is about 43.6% more chunks than fixed on all 23 documents. Source character coverage measures coverage of extracted text, not completeness relative to original files or semantic evidence containment.

Table splitting: preserve full rows where possible; verify reconstructed row text against the original token sequence before assigning offsets. Repeated columns belong in enriched text, not original text. Mark ambiguous headers for review rather than introducing them as fact. If a row exceeds the limit, the current fallback flags row fragments; further row/context handling is needed. The 48 unverified-header chunks require review; the absence of errors does not validate their semantic context.

### Final real-corpus retrieval results

517 parent passages, 870 children, 817 searchable children. 53 heading-only children were excluded from the index. Nomic Embed Text, 768 dimensions, search_document/search_query task prefixes, batches of 32, k=3.

| Question | Child evidence recall | Parent evidence recall | Child words | Parent words |
|---|---:|---:|---:|---:|
| Q01 JSON format | 1.0 | 1.0 | 573 | 1,669 |
| Q02 RFC replacement | 1.0 | 1.0 | 467 | 1,221 |
| Q03 NIST Core functions | 1.0 | 1.0 | 444 | 998 |
| Q04 Ragas cross-document | 1.0 | 1.0 | 316 | 316 |
| Q05 Ragas Context Recall | 0.0 | 0.0 | 195 | 570 |
| Macro mean | 0.80 | 0.80 | 399 | 954.8 |

Total supplied words: 1,995 versus 4,774 (+139.3%, about 2.39x), with no recall improvement on these five questions. Micro anchor recall is 5/6 (83.3%) for both. Parent expansion was helpful in the earlier controlled Q01 at k=1, but not in this real smoke test. It should be conditional, not automatic.

Q02 retrieves the correct source second; Q03's specifically annotated source is second, with a potentially valid alternative document ranked first. Q04 retrieves both required document sources. Q05 misses the required Context Recall document entirely. Parent expansion cannot repair a missing child ranking. Investigate full ranking, exact technical terminology, metadata, hybrid lexical+dense retrieval, reranking and candidate depth in the retrieval module.

This is a small source-specific anchor test, not a validated benchmark, and does not establish factual correctness of generated answers or statistical significance. Alternative valid evidence sources need annotations for fair scoring. Context words are not the same as model input tokens.

## 5. Module 3 — Knowledge management

### Versioning, incremental ingestion and duplicates

- Distinguish full document replacement, partial/scoped update, supplementation and withdrawal.
- Effective dates and source authority matter. A newer file is not automatically authoritative. The old billing PDF remains valid for required evidence while the notice replaces only the escalation destination.
- Maintain historical revisions and explicit rule replacement relationships; answer as of the query's applicable date. Unknown dates/relationships should be flagged, not invented.
- Maintain previous/current ingestion manifests. Compare paths and file hashes to classify added, modified, deleted and unchanged files. A matching hash between one removed and one added path is a possible rename, not definitive identity continuity.
- For incremental re-indexing, reuse unchanged representations only when source content, extraction, chunking, enrichment and embedding configurations are compatible. Track pipeline versions. Keep deletion/tombstone/history behavior explicit.
- Exact file duplicates: SHA-256; normalized text duplicates: text fingerprint after suitable normalization; semantic duplicates: similarity candidates. Different formats may contain equivalent text, but whitespace normalization can conceal differences in table/code structure.
- Pairwise similarity on normalized vectors uses E @ E.T. Only n(n-1)/2 unique unordered pairs are needed. For large corpora use candidate search rather than materializing all pairs.
- High similarity is not semantic equivalence: contradictions can be very similar. Use claim extraction, scope/date/unit/value comparisons and source authority; avoid automatic deletion based on score alone.

### Conflict detection and provenance

Use an LLM to extract a structured claim (subject, property, value and relevant conditions), validate evidence, then compare deterministic facts and explicit update relationships. Possible outcomes: agreement, approved policy update, conflict, different facts or unresolved.

The Qwen3:8B controlled conflict detector:
- Claim extraction 4/4 = 100%; evidence-presence validation 4/4.
- All 6 pair classifications matched manual references; pair comparison coverage 6/6.
- Not a general conflict benchmark; four closely related records and manually supplied replacement relationships.

Evidence presence is not evidence entailment. A quote can contain both the prior and current team name while the extracted claim chooses the wrong one.

Provenance chain: source file hash -> revision -> extracted block -> child offsets -> parent relationship -> evidence quote -> answer claim/citation -> trace ID. The controlled provenance lab produced 2/2 validated citations (PDF page 1 and TXT with no page). An initial assumption about parent offset fields was corrected to text containment; this validates parent content, not independently the exact parent's position, on that original lab.

For production, measure source availability, provenance integrity, citation coverage and citation accuracy separately. Trace identifiers do not prove that a response is correct.

The registry, incremental-ingestion and duplicate benchmark scripts were designed and taught, but their detailed output/test results were not shared in this chat. No claim is made that automatic historical persistence or full production conflict resolution has been implemented.

## 6. Module 4 — Evaluation dataset engineering

A RAG test record needs more than a question and answer. Include question ID, question, reference answer, answerability, expected action (answer/abstain), reasoning and question types, reference evidence spans and revision IDs, corpus snapshot, language, scenario group, label/review status.

Question types:
- Single-document and multi-document (evidence from multiple sources is necessary).
- Multi-evidence, numerical, temporal, table lookup, contradictions and unanswerable.
- Answerability is relative to a fixed corpus and date, not global truth. Relevant context can be insufficient.
- Intended difficulty describes capability under test; observed difficulty must be measured by actual system outcomes.

### Two evaluation engineering workflows

1. Evidence-first: select verified source evidence, generate a question and reference answer, validate grounding and sufficiency. This expands knowledge coverage.
2. Question augmentation: generate paraphrases or user scenarios from verified question families. This expands linguistic diversity, not independent knowledge coverage.

In production RAG, we do not know which evidence is needed in advance. During evaluation, the question alone goes to the system; reference evidence and answers are held out for scoring. Combine synthetic evidence-first questions with human-annotated real production questions to balance coverage and realism.

Review synthetic questions for semantic drift, answer leakage, ambiguity, missing facts, date/scope changes, duplicate questions and unsupported reference answers. Automated LLM screening is not equivalent to human approval; using the same model as generator and judge creates correlated-error risk. Human-review ambiguous and high-impact labels.

Keep related paraphrases and underlying scenarios together when splitting development/test sets. Three broad scenario groups in the original corpus are too few to support an independent test split. Preserve snapshot/revision references and a review workflow.

### Dataset exercises designed

| Exercise | Planned size / purpose |
|---|---|
| Manually designed seed | 10 questions: 5 single-document, 2 multi-document, 3 unanswerable; 16 reference evidence passages |
| Synthetic augmentation | Up to 20 variants of the 10 seed question families |
| Evidence-first generation | Up to six new question families on intentionally chosen evidence targets |
| Combined | Up to 36 questions, 16 families before review |

Generation and screening output was not shared; these are planned maxima, not approved benchmark counts. The five-question final real-corpus smoke test is separate from this original controlled seed collection. A larger validated multi-document, bilingual, unanswerable and temporal dataset on the public corpus remains a follow-up.

## 7. Earlier retrieval metrics and evaluator takeaways

The initial embedding/retrieval introduction used Nomic embedding dimension 768, float32 vectors with L2 norm 1. One vector occupies 3,072 bytes; one million vectors occupy 3.072 GB (decimal), excluding indexes and metadata. The sample matrix of seven vectors occupied 21,504 bytes.

For a ranking and reference relevant set:
- Precision@k = relevant retrieved / k (given k returned results).
- Recall@k = relevant retrieved / total relevant.
- Reciprocal rank = inverse rank of the first relevant result, or zero if no hit; MRR averages across questions.
- nDCG rewards relevant results near the top relative to an ideal ranking.
- Hit rate measures whether at least one relevant result was found.
- Macro averages give each question equal weight; micro averages pool relevant items and can emphasize questions with larger evidence sets.

English and Indonesian example rankings coincidentally produced identical metric values at k=1,3,5 despite different similarity scores. Two queries cannot establish multilingual quality or an appropriate threshold. The synthetic bad ranking demonstrated equal precision/recall but worse RR and nDCG. Four embedding tests and nine retrieval metric tests passed.

For Sahabat-AI, separate evaluation layers:
1. Acquisition: success and source identity.
2. Ingestion: status, expected evidence coverage, table/structure/metadata quality.
3. Chunking: original extracted text coverage, evidence containment, duplication, chunk and token budgets.
4. Retrieval: precision/recall, MRR/nDCG, evidence recall and source diversity.
5. Context construction: evidence sufficiency, redundancy, throughput, token cost.
6. Generation: answer correctness, faithfulness, abstention, citation coverage/accuracy.
7. Operations: reproducibility, version-aware validity, traceability, latency and incremental updates.

Avoid using embedding similarity as factual correctness. For BIP specifically, use structured numerical claims with metric name, period, population, unit, denominator, value and tolerances; compare against validated reference calculations. Same topic or high cosine similarity can conceal an incorrect number or contradictory policy.

## 8. Repository map

All code paths are relative to ~/repo/ai-engineering-bootcamp/labs/week_05/. These are the labs developed or proposed during the week; the user's local checkout remains the source of truth. The public-corpus labs were executed as described above.

| Area | Relevant scripts |
|---|---|
| Initial embeddings and retrieval metrics | lab01_embeddings.py, lab02_retrieval_metrics.py |
| Ingestion and challenge | lab01_create_corpus.py, lab01_ingest_documents.py, lab01_ingestion_quality.py |
| Structure, OCR, schema and metadata | lab02_document_structure.py, lab02_pdf_extraction.py, lab02_document_schema.py, lab02_unified_documents.py, lab02_metadata_quality.py |
| Fixed, recursive, semantic, structural chunking | lab03_fixed_chunking.py, lab03_chunking_quality.py, lab03_boundary_chunking.py, lab04_semantic_chunking.py, lab04_structure_chunking.py |
| Parent-child | lab04_parent_child.py, lab04_parent_child_retrieval.py |
| Knowledge management | lab05_document_registry.py, lab05_incremental_ingestion.py, lab05_duplicate_detection.py, lab05_conflict_detection.py, lab05_provenance.py |
| Evaluation datasets | lab06_evaluation_dataset.py, lab06_synthetic_dataset.py, lab06_evidence_generation.py |
| Real-corpus capstone | lab07_prepare_real_corpus.py, lab07_corpus_inspection.py, lab07_ingest_real_corpus.py, lab07_html_quality.py, lab07_chunk_comparison.py, lab07_table_aware_chunking.py, lab07_real_retrieval.py |

Controlled data: labs/week_05/data/document_engineering/

Public corpus: labs/week_05/data/real_corpus/

Key public-corpus outputs:
- source_manifest.json, unified_documents.jsonl, ingestion_report.json, html_quality_report.json
- chunks_fixed_200.jsonl, chunks_structure_200.jsonl, chunk_comparison_report.json
- chunks_table_aware_200.jsonl, table_aware_report.json
- parents_real_600.jsonl, children_real_200.jsonl, real_retrieval_report.json

Real corpus sources: NIST (AI RMF and GenAI Profile plus web resources), Ragas documentation, Ollama documentation, RFC Editor and Komdigi. Source URIs and exact downloaded hashes live in source_manifest.json. Treat downloaded documentation as a versioned snapshot rather than an assertion of current regulatory or software behavior.

## 9. Completion and next steps

Week 5 core syllabus covered, with an operational local document-to-retrieval pipeline for 23 public documents. Successful execution is not production readiness.

Follow-up priorities:
1. Improve nested HTML hierarchy extraction; check content duplication/boilerplate and independently validate PDF table and image evidence.
2. Verify the 48 table chunks with unverified headers; improve oversized-row handling and code-specific splitting, use tokenizer-based budgets.
3. Benchmark a structure-first hybrid (semantic within long sections where useful, recursive fallback) against fixed and current table-aware strategies. Do not declare it better without measured retrieval/evidence results.
4. Improve selective parent expansion; current real experiment incurred 139.3% extra words without recall gain.
5. Diagnose Q05 and rank positions; compare dense vs lexical vs hybrid/reranking using consistent evidence labels and candidate budgets.
6. Persist/version embeddings and revision history, validate replacement relationships and implement safe incremental index updates.
7. Build and human-review a larger representative benchmark on the real corpus, including Indonesian questions, real user logs (authorized and sanitized), numerical/temporal/contradictory and unanswerable items. Validate reference evidence, hold out scenario groups and measure downstream answer faithfulness and correctness.

The most important engineering habit developed this week: treat each pipeline stage as an independently testable component. Inspect actual failures before adding sophistication or selecting a model or threshold.
