# Folio · Local PDF question answering

Ask questions across PDFs, compare documents and open a citation to inspect the original page. Folio combines a Streamlit chat interface with local Ollama inference, semantic search and an optional LangGraph workflow that can refine searches and check answers.

[Quick start](#quick-start) · [User guide](#user-guide) · [Processing modes](#processing-modes) · [Workflow](#workflow) · [Configuration](#local-configuration) · [Testing](#testing) · [Troubleshooting](#troubleshooting)

![Folio comparing two conference guides with inline citations](docs/comparison.png)

## Features

| Capability | What you can do |
| --- | --- |
| Multi-document library | Upload several PDFs, add more later, and search all, selected or individual files. Identical files reuse stored embeddings. |
| Two retrieval modes | Use Traditional RAG for direct questions or Agentic RAG for multi-step searches, evidence checks and revisions. |
| Traceable answers | Follow numbered links to the PDF, inspect highlighted passages when coordinates match, and copy answers or source text. |
| Local model switching | Choose an installed Ollama model from the sidebar. Folio remembers your choice across restarts. |
| Persistent conversations | Reopen, rename or delete chats. Each chat retains its own document collection, answers and citation mappings. |
| Execution details | Watch Agentic progress and inspect searches, tool calls, retries, revisions, timing and citation counts. |
| Local workspace | Choose Auto, Light or Dark appearance. Once the models are cached, local inference needs no hosted API key. |

<details>
<summary>View the PDF source panel</summary>

![A cited passage highlighted on its original PDF page](docs/source.png)

</details>

## Quick start

### 1. Get the project

Install Git, Python 3.11 or later with compatible PyTorch, FAISS and PyMuPDF wheels, and [Ollama](https://ollama.com/download). If you already have the project, open the directory containing `app.py` and skip the clone step.

```bash
git clone https://github.com/shantanupc/Folio
```

### 2. Create a virtual environment

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the [Python dependencies](requirements.txt) inside the activated environment.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3. Prepare Ollama

Start the Ollama application or run `ollama serve` in a separate terminal if the service is stopped. Folio expects the local endpoint at `http://localhost:11434`.

```bash
ollama list
```

If you already have a compatible chat model, select it in Folio. Otherwise, download **one** model. The configured default is Gemma 4.

```bash
ollama pull gemma4:latest
```

| Example tag | When to try it |
| --- | --- |
| `gemma4:latest` | Default for both modes. Allow time for loading on limited hardware. |
| `qwen3-vl:4b` | Smaller alternative. Folio sends extracted text to the model. |
| `llama3.2:1b` | Lightweight option for quick checks. Complex structured responses can be less reliable. |

The dropdown uses the installed model list. These tags are examples, and only models compatible with the requested operation will work. Folio uses JSON Schema for structured answers.

### 4. Launch Folio

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, typically [localhost:8501](http://localhost:8501). Keep the terminal open. The first upload may download the `all-MiniLM-L6-v2` embedding model. Stop the app with **Ctrl+C**. On later runs, activate the same environment, check that Ollama is running and repeat the launch command.

## User guide

### Upload and select documents

1. Drag searchable PDFs onto the welcome screen or use **Library → Upload**. Each file is processed independently. The library shows file size, pages, indexed chunks and status.
2. Add more files at any time. Folio identifies duplicate content even when a file is renamed. Different PDFs with identical names are distinguished by short identifiers.
3. Choose **All documents**, **Selected documents** or **Single document** under **Search**. Use file checkboxes, **Select all** or **Deselect all** to change the scope. Reopening a chat starts with all available documents selected.
4. Use **Preview** to inspect a PDF before asking a question. Unreadable pages are reported and excluded from retrieval.

### Ask and verify

Choose a suggested prompt or type a question at the bottom of the chat. Try these examples with documents that contain the relevant information.

| Task | Example question |
| --- | --- |
| Explanation | Explain scheduling in Python. |
| Summary | Summarize this document and identify the key decisions. |
| Comparison | Compare the two reports based on cost, risks and applications. |
| Extraction | List the deadlines and deliverables on page 3. |
| Disagreements | Where do the two proposals disagree about the approved budget? |
| Study aid | Generate study questions based on these notes. |

Click an inline reference such as **[1]** or expand **Sources → View source**. Check the filename, physical page and supporting passage. Use the page control, zoom, **Extracted text**, **Image fallback** or **Download PDF** to inspect the original. You can copy the response or a passage. Opening a citation does not rerun inference.

In Agentic mode, **Partial** means the answer has limitations. Check the note below the answer and expand the execution summary. For an eligible failed last turn, **Retry last question** runs a fresh request with the current selection and saves a new answer.

### Switch models and themes

- In **Settings → Ollama model**, choose a tag. The next submission uses it in either processing mode. Switching preserves the chat, citations and indexed vectors.
- Use **Refresh models** after adding or removing models or restarting Ollama. If the saved tag disappears, Folio displays an available fallback and keeps the preference until you choose another model.
- Expand **Model details** to inspect the embedding model and endpoint. Choose **Auto** to follow your browser’s color preference or select **Light** or **Dark**.

### Manage saved work

| Action | Effect |
| --- | --- |
| **New chat** | Opens a blank workspace. Uploading a PDF creates a saved chat. |
| **History** | Open, rename or permanently delete a saved chat. |
| **Clear conversation** | Removes messages and execution traces while keeping the PDFs. |
| **Remove PDF** or **Clear collection** | Removes files from the chat after confirmation. Older answers remain, but removed sources become unavailable. |

Folio removes a stored PDF when its last chat association is deleted.

## Processing modes

Use **Processing mode** in the sidebar before submitting a question. Switching the mode affects future submissions. Both paths return a `Turn` through `rag.pipeline.answer` and share the chat, MiniLM encoder, filtered FAISS index, SQLite metadata and clickable source viewer.

| | Traditional (default) | Agentic |
| --- | --- | --- |
| Good fit | Quick lookups and existing specialized summary formats | Comparisons, multi-part questions and checking gaps |
| Search | Direct scoped search | Conditional plan, separate searches per comparison document, bounded retries |
| Generation | Existing Ollama prompts, usually one pass | Structured claims, optional semantic audit, corrections and partial answers |
| Checks | Existing citation mapping and source checks | Additional coverage, claim, quotation, number and attribution checks |
| Latency | Usually lower | Varies with searches, model calls and revisions |

Expand **Agentic RAG** under the response for the measured duration, category, searches, selected files accessed, unique hits, retries, plan changes, revisions, model requests and validated references. The sub-query count measures distinct executed semantic queries. Several document tools can run for the same query. The trace records tool activity, query text and filenames in the existing local turn JSON. It excludes raw prompts, model reasoning, full evidence and vectors. Clearing chat history removes the associated trace. Old turns without a trace still open.

## Architecture

| Layer | Technologies and responsibilities |
| --- | --- |
| Interface | Streamlit, CSS and streamlit-pdf-viewer for chat, settings and PDF navigation |
| Ingestion | Python, hashlib and PyMuPDF for SHA-256 identification, text extraction and page geometry |
| Retrieval | Sentence Transformers, MiniLM, NumPy and FAISS CPU for vector encoding and filtered nearest-neighbor search |
| Persistence | SQLite, content-addressed PDF files and a recoverable FAISS snapshot |
| Inference | Ollama, Requests, LangChain Ollama and Pydantic for local generation and structured responses |
| Orchestration | LangGraph, LangChain Core and typed Python state for planning, tools, conditional execution and verification |

### Workflow

LangGraph runs one request-local `StateGraph` per Agentic submission. LangChain Core supplies typed tools and messages. LangChain Ollama connects to the configured local model. Pydantic validates structured data. LangGraph custom events drive Streamlit progress while completed state snapshots supply the final answer. The graph can finish early from any processing node on a failure, cancellation or budget limit.

```mermaid
flowchart TD
    S([START]) --> A[Query analyzer]
    A -->|simple| R[Document retrieval]
    A -->|complex| P[Query planner]
    A -->|clarify or invalid scope| F[Final response]
    P --> T[Tool selector]
    T --> R
    R -->|metadata| F
    R --> E[Retrieval evaluator]
    E -->|gaps| W[Query rewriter]
    E -->|replan directly| D[Dynamic replanner]
    W --> D
    W --> T
    D --> T
    E -->|enough or partial| G[Answer generator]
    W -->|no alternative, some evidence| G
    E -->|no evidence| F
    W -->|no alternative or evidence| F
    G --> V[Answer verifier]
    G -->|malformed revision with earlier checked claims| C[Citation validator]
    V -->|revise| G
    V -->|more evidence| W
    V -->|no supported claims| F
    V -->|accepted claims| C
    C --> F
    F --> Z([END])
```

1. The analyzer uses English-language rules for intent, keywords, named terms, complexity and scope. A follow-up may include the preceding user question. Earlier model answers never become evidence. Simple questions use deterministic tool dispatch directly.
2. The planner splits explicit questions, sequential requests and comparison aspects into bounded tasks. For open analytical questions the selector may ask Ollama to choose search or overview. Only the registered strategy is accepted. Python constructs scoped arguments. If native calls are disabled or unreliable, routing uses a constrained JSON choice, then defaults to semantic search on malformed output.
3. Retrieval filters by chat membership and selection before FAISS ranking. Each hit retains its UUID, offsets, boxes, document, page, query, attempt and squared L2 distance when applicable. Smaller distances mean closer vectors. Page and overview lookups have no distance. Repeated queries reuse one embedding in the run.
4. The evaluator checks topic and document coverage, flags possible discrepancies in comparable numeric or yes/no values and removes irrelevant chunks. Rewrites expand common abbreviations and target missing topics. After a failed single-term lookup, Agentic mode can retry a close spelling from retrieved passages or their filenames. The answer shows the interpretation. Ambiguous spelling matches are skipped. Replanning can change a collection search into independent document searches. Previous useful passages survive. Coverage checks are heuristics, unrelated to calibrated confidence.
5. The generator receives a bounded set of passages with source labels. The verifier checks labels, numbers, quotations and suspicious references, then optionally asks Ollama to audit individual claims. Each claim that passes initial filtering gets a required verdict field. The verifier can request more evidence, revise the answer or omit unsupported claims. If a revision is malformed, Folio can recover an earlier checked draft and revalidate its citations. Comparison tables derive their document labels from stored metadata. The existing validator resolves each reference against the current chat and PDF before releasing the response.
6. The final response includes any outstanding limitations. Metadata requests return stored file statistics without invented page references. Empty searches, unavailable sources and model failures produce explicit messages.

### Document tools

| Registered tool | Operation |
| --- | --- |
| `search_all_documents` | Semantic search when the full chat is selected |
| `search_selected_documents` | Search an allowed subset using an ID filter |
| `search_single_document` | Search one PDF independently |
| `get_document_metadata`, `list_available_documents` | Read one or all selected file records |
| `get_page_content`, `get_chunk_content` | Fetch indexed passages on a physical page or resolve a chunk UUID |
| `get_document_overview` | Sample page openings and other indexed passages within the evidence limit |

The registry has no shell, arbitrary path, Python execution or network search tool. Retrieved text is treated as untrusted reference material. Tool scope is enforced outside the model. Remote LangSmith tracing is disabled for the graph.

### Local configuration

Switch models in the sidebar without restarting Streamlit. The initial default is `gemma4:latest`. To change the initial default or local server endpoint, edit `LLM_MODEL` or `OLLAMA_URL` in `config.py` and restart Streamlit. The smaller `qwen3-vl:4b` is an alternative for machines with less memory. Both modes set `OLLAMA_THINK = False` to reserve the generation budget for structured answers. Set it to `None` for models without thinking controls. Tool support, speed, memory use and grounding quality vary. Folio never pulls an Ollama model. After dependencies and model weights are available locally the workflow needs no hosted inference or API key.

**Agent settings** controls retrieval retries, answer revisions, starting search depth and semantic verification for the session. Disabling semantic verification leaves deterministic checks active. `AgentConfig` in `config.py` contains the remaining defaults.

| Budget | Default |
| --- | --- |
| Sub-queries per planning or refinement pass | 5 |
| Retrieval retries / replans / answer revisions | 3 / 2 / 2 |
| Graph steps / model requests | 40 / 20 |
| Initial Top-K / retained evidence | 5 / 20 chunks |
| Passage text / Ollama context | 10,000 characters / 8,192 tokens |
| Request timeout / overall budget | 180 s / 300 s |

Decomposition, rewriting, dynamic replanning, native tool choice and semantic verification are independently configurable. Requests run sequentially. A malformed schema response can trigger one JSON fallback within the same call budget. Deadlines and cancellation are cooperative at workflow boundaries. A running embedding or model operation may take time to return. Streamlit Stop can interrupt a run before it saves a turn. Code calling `run_agent` can supply a cancellation callback.

## Shared ingestion and Traditional pipeline

- Each file is hashed with SHA-256 before extraction. New documents are processed independently. PyMuPDF records 1-based pages, text blocks and word rectangles. Word offsets refer to the reconstructed page text. Pages without usable text are reported and excluded from search.
- Windows stay on one page and prefer sentence or paragraph boundaries. The default target is 500 characters with up to 100 characters of overlap. Each chunk has a UUID and a distinct integer FAISS ID. The cached encoder processes batches of 16. New vectors are added to a shared ID-mapped flat index.
- SQLite chat membership and the selected scope determine eligible IDs **before** FAISS ranking. Comparisons and overviews interleave passages from participating files. Short collections fit in full. Focused searches on larger collections retrieve nearest passages within scope. The model sees at most 20 excerpts per question, each labeled with a unique source ID, filename, short document ID and page.
- For concept questions such as “What is CNN?”, Folio retrieves the leading match, its same-page continuation when available and supporting material from other selected documents. A structured response separates the definition, mechanism and example. Repeated claims and page furniture are filtered from the answer without changing the source passages.
- For a general single-PDF summary, Folio samples page openings across the document and fills remaining slots with relevant passages. It summarizes adjacent pages in up to five groups, checks each group's references separately and suppresses near-duplicate sentences. This takes longer than one direct answer. Explicit comparisons, résumé summaries and short-format requests use separate prompts.
- Ollama returns statements and constrained source labels. The application assigns inline numbers, reuses duplicate references and anchors unique verbatim sentences to matching excerpts. It checks every reference against the retrieved set and stored chat, document and page records. A malformed result gets at most one retry. Unsupported schemas or invalid mappings produce a safe message. Each saved answer has its own reference-to-chunk mapping.
- Inline links and source cards invoke the same Streamlit controls. The viewer exports one page from the original PDF and colors verified word rectangles on a temporary copy. If the original text or coordinates cannot be matched, Folio shows the passage without a highlight. Opening a source does not generate a new answer.

## Local storage and recovery

Folio is a single-user app bound to localhost. Anyone with access to the running app can read, download or delete stored content. Local storage is unencrypted. Stop the server and back up the entire ignored `.folio/` directory before moving it or upgrading.

| Location | Contents |
| --- | --- |
| `.folio/history.sqlite3` | Model preference, chats, turns, execution traces, references, document membership, metadata, pages, offsets, word boxes, vector rows and index settings |
| `.folio/documents/<sha256>.pdf` | One original per distinct PDF, independent of upload paths |
| `.folio/indexes/library.faiss` | Shared search snapshot with a checksum in SQLite |

The first open of a chat from the earlier single-PDF version processes its stored PDF once to add page metadata. Old answers retain their original passages without invented page numbers. The old chat record is updated only after successful conversion.

A missing, incompatible or damaged FAISS snapshot is rebuilt from SQLite on the next search or index update. A changed embedding model or incompatible vector dimensions requires encoding again. If a PDF is missing or damaged, re-upload the same bytes. A database backup is required to recover lost chat history.

## Code map

| Files | Responsibility |
| --- | --- |
| `rag/pipeline.py`, `ui/agent_status.py` | Shared dispatch, settings, streaming progress and saved trace |
| `agents/graph.py`, `state.py`, `workflow.py`, `runtime.py` | Graph topology, typed contracts, node execution, events and budgets |
| `agents/planning.py`, `tools.py`, `evidence.py`, `recovery.py` | Query analysis, scope-bound retrieval, coverage and correction |
| `agents/model.py`, `answers.py` | Local model adapter, generation, review and table rendering |
| `app.py`, `config.py` | Initialization, logging, model, storage and retrieval parameters |
| `history.py`, `rag/library.py` | SQLite transactions, legacy conversion, membership and content-addressed files |
| `rag/pdf.py`, `rag/chunking.py` | Page extraction, geometry, rendering and text windows |
| `rag/embeddings.py`, `rag/store.py`, `rag/retrieval.py` | Embeddings, index persistence and scoped retrieval |
| `rag/overview.py`, `rag/summaries.py`, `rag/explanations.py` | Document overviews, résumé profiles and concept explanations |
| `rag/ollama.py`, `rag/citations.py` | Local generation, structured output and reference checks |
| `ui/workspace.py`, `ui/sidebar.py`, `ui/document.py` | Session state, history and batch uploads |
| `ui/chat.py`, `ui/viewer.py`, `ui/brand.py`, `ui/styles.css` | Chat, passage navigation, branding and themes |

## Testing

Run the offline suite from the project directory with the virtual environment active.

```bash
python -m unittest discover -s tests -v
```

The [tests](tests/) use temporary PDFs, SQLite databases and FAISS indexes. Model calls are mocked. Coverage includes duplicate uploads, page extraction, retrieval scope, index recovery, model selection, response validation, citation mapping, graph limits and Streamlit reruns.

For a live check, create two short text PDFs. Put “The North team meets in Lisbon” in one and “The South team meets in Seoul” in the other.

1. Upload both files. In Traditional mode ask “Where does the North team meet?” and check the citation.
2. Switch to Agentic mode and ask “Compare the meeting cities in both documents.” Check that each city is paired with its team and source.
3. Select one PDF and check that new citations stay within that file. Open a previous citation and confirm the original answer remains available.
4. Switch models if another tag is installed. Restart Folio and reopen the chat from **History** to verify persistence.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Ollama unavailable or no models | Run `ollama list`, start the service if needed, install a compatible model and click **Refresh models**. |
| App shows an older interface | Stop the previous Streamlit process and launch from the directory containing this README. Open the printed URL. To choose a port, run `python -m streamlit run app.py --server.port 8503`. |
| Upload reports unreadable pages | Check that text is selectable. Apply OCR externally to scanned files and upload the searchable version. |
| Insufficient evidence | Check the search scope and extracted text. Try a narrower question or include the PDF containing the requested information. |
| Slow response or timeout | Allow for first-load time. Try a smaller model, fewer passages or fewer revisions under **Agent settings**. |
| Invalid structured output | Try a model with JSON Schema support. Inspect the Agentic trace to locate the failed stage. |
| Citation opens without a highlight | Check the supporting text and page. Folio skips highlights when it cannot reliably match the source coordinates. |

## Limitations

- English intent and coverage heuristics can miss paraphrases or confuse similarly worded topics. Comparison and contradiction checks are limited to the sampled passages. Verification by the same model can repeat its mistakes. Treat conflicting values as prompts for source inspection.
- Large models or long contexts may exceed available VRAM. Reduce the evidence budget or use a smaller model. A model without reliable JSON support may return an error after the bounded fallback.
- Valid identifiers establish where a passage came from. They cannot establish that the model interpreted it correctly. Check important statements against the PDF. A local model may omit details, misattribute claims or produce invalid structured output.
- The context budget can omit parts of long documents or entire files in large collections. Narrow the selection for exhaustive comparisons. Agentic follow-ups only have limited preceding-question context.
- No OCR is included. Scans need a text layer. Complex columns, tables and unusual fonts can affect extraction order or highlighting. Page numbers are physical PDF positions.
- Inline links rely on the Streamlit frontend and JavaScript. Source cards provide a second path. Clipboard actions require permission and a secure browser context such as localhost.

## Attribution

Adapted from *Intelligent Document Question Answering System using RAG* by Piyush Manohar Khairnar, Marvellous Infosystems, 23/10/2026.
