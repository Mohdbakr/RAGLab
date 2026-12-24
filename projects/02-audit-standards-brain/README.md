# Audit Standards Brain

An assistant for audit standards and guidance. It looks things up before it
answers, quotes the source for every sentence with the page it came from, and
says "not in the approved documents" when it can't prove something.

The design follows Professor Glitch's ["company second brain"
video](https://www.facebook.com/reel/2469859266880689/), rebuilt for internal
audit and small enough to run from a laptop. It's fully standalone: no
dependency on anything else in this repo.

## Try it

A made-up company's audit manual is included in `sample/`. No API key needed for
this part:

```bash
uv sync
export AUDITBRAIN_EMBEDDING_MODEL=none        # exact-word search only
uv run auditbrain sync --library sample
uv run auditbrain search "How many items do I test for a weekly control?" --library sample
uv run auditbrain eval --library sample --search-only
```

For answers, and for search by meaning, add a key:

```bash
unset AUDITBRAIN_EMBEDDING_MODEL
cp .env.example .env                          # fill in OPENAI_API_KEY, or use another provider
uv run auditbrain sync --library sample       # rebuilds with embeddings
uv run auditbrain ask "How long do we keep workpapers?" --library sample
uv run auditbrain ask "Who do I tell if I suspect fraud?" --library sample --group audit-leadership
uv run auditbrain ask "How long did we keep workpapers?" --library sample --as-of 2024-06-30
```

## Use the IIA's documents

`library/catalog.yaml` lists the Global Internal Audit Standards, the five Topical
Requirements issued so far, and four of their user guides.

1. Get permission first (see below), then set `rights: permission-held` on the
   documents it covers.
2. Download those files and save them in `library/` under the names in the catalog.
3. Run `uv run auditbrain sync`. It reports what was loaded, what's missing and what
   was quarantined, with reasons.
4. Write `library/questions.yaml` (copy the format from `sample/`), and run
   `uv run auditbrain eval`.

To add a document, such as another guide or your own audit manual, add a catalog
entry. If its headings look different from the ones in `label_rules.yaml`, describe
them there under `structures`.

> **Not yet tested on the real PDFs.** The IIA heading patterns come from descriptions of
> the Standards and the Cybersecurity documents. The other Topical Requirements are
> assumed to follow the same layout. After the first sync, check a few searches against
> the PDF. If no heading matches, sync quarantines the document instead of loading it badly.

### Permission

The IIA's [licensing page](https://www.theiia.org/en/about-us/licensing/) says no
annual license is needed for internal audit work within your organization, but that
"Inclusion in software programs (including AI)" does need one. It doesn't say which
applies to an internal tool like this. Ask licensing@theiia.org. Until then every IIA
entry is marked `unconfirmed`, which keeps it in quarantine.

Documents in `library/` are git-ignored, so they're never committed.

## How it works

```mermaid
flowchart TD
    subgraph Load["sync"]
        READ["Read<br/>page by page, tables whole"] --> LABEL["Label<br/>approved values only"]
        LABEL -->|no match| Q["Quarantine"]
        LABEL --> CHUNK["Chunk<br/>at the document's headings"] --> INDEX[("Index")]
    end
    subgraph Answer["ask"]
        WHO["Who's asking,<br/>and for what date"] --> FIND["Search by meaning<br/>+ exact words"]
        FIND --> RULE{"Enough<br/>evidence?"}
        RULE -->|yes| DRAFT["Draft: a quote<br/>for every sentence"]
        DRAFT --> CHECK{"Quote is really there?<br/>Does it support the claim?"}
        CHECK -->|pass| OUT["Cited answer"]
        CHECK -->|"fail: retry once"| DRAFT
        RULE -->|no| NO["Refuse, and log the gap"]
        CHECK -->|fail twice| NO
    end
    INDEX --> FIND
```

| In the video | Here |
|---|---|
| Docling reads PDFs, Claude describes diagrams | `pdfplumber` keeps tables whole. Diagrams aren't read |
| Labels from approved lists, else quarantine | Same, in `label_rules.yaml` |
| Chunks cut at headings, about 500 tokens | Same, with a breadcrumb instead of an AI-written context sentence |
| Pinecone | One local file, searched in full each time |
| Reranker | Optional: set `AUDITBRAIN_RERANK_MODEL` |
| n8n asks SharePoint what changed every 15 minutes | Run `auditbrain sync` when files change. Only changed files are reloaded |
| Access groups from Microsoft 365 | `--group` on the command line (see limits) |
| First ruling, lawyer, judge | Same, plus a word-for-word quote check in code |
| Evaluations and a weekly "I don't know" report | `auditbrain eval` and `auditbrain gaps` |

### Added for audit work

- **Requirement or guidance.** Each passage is marked `mandatory` or `guidance` from its
  heading, the two never share a chunk, and the judge rejects an answer that turns
  guidance into a requirement.
- **`--as-of` a date.** An audit of an earlier period is held to the standard in force
  then, and a future date shows what's coming, such as the Organizational Resilience
  requirement that takes effect on April 30, 2027. Without a date, only documents in
  force today are searched.
- **Standard numbers in citations**, such as 9.1, next to the page.

## Limits

- **`--group` is taken on trust.** The filter runs before any search, so a restricted
  passage never reaches a ranking or a prompt, but nothing verifies who's typing. Before
  sharing this with a team, take groups from your sign-in system, not from the user.
- **Passages are sent to your model provider** when you use embeddings or `ask`. Check
  that's allowed before loading confidential documents.
- **Page numbers are the PDF's own** (what a viewer shows), which can differ from the
  number printed on the page.
- **Scanned PDFs** need OCR first.
- **The judge is a model too.** It catches unsupported claims but isn't proof. Read the quote.

## Layout

`domain/` is pure logic (labels, chunking, scoring), `services/` does I/O and
orchestration, `core/` holds settings and errors, and `cli.py` is the interface. Run
`make check` for lint, types and tests, and `make help` for the rest.
