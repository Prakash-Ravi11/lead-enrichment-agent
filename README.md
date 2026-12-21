# Autonomous Lead Enrichment Agent

## V1 — Browser-First Evidence-Grounded Architecture

Given a company domain, the agent finds first-party pages, extracts a company
overview, audience, public business contacts, and leadership, then verifies each
field against captured evidence. It uses rendered navigation and observed links
for discovery. A partial record keeps supported fields and gives an issue code
for each unresolved field.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run:

```powershell
uv python install 3.12
uv sync --frozen
uv run playwright install chromium
```

If `.env` is absent, create it from `.env.example`. Set `GROQ_API_KEY` and
`GROQ_FREE_PLAN_CONFIRMED=true` for a confirmed GroqCloud Free Plan account.
Use an isolated output path to keep the audited sample intact.

Set `TAVILY_API_KEY` and `TAVILY_FREE_PLAN_CONFIRMED=true` for optional profile
lookup on a confirmed free account with pay-as-you-go disabled. After first-party
leadership verification, the lookup can make one basic search per company for
a missing personal profile. Search results stay in the run diagnostics.
The public profile field still requires a first-party link tied to the person.
See [profile lookup and diagnostics](PROFILE_SEARCH.md).

```powershell
uv run python main.py --domains postman.com supabase.com vapi.ai --output artifacts/local_output.json
uv run python main.py --benchmark-summary
```

The CLI checkpoints after each domain. A batch containing a failed or blocked
record exits with status 1 and retains all completed checkpoints. New runs
save per-domain diagnostics under `artifacts/benchmark/`.

## Architecture

```mermaid
flowchart LR
    A[Company domains] --> B[Guarded Playwright crawler]
    B --> C[Render pages and rank first-party links]
    C --> D[Contextual DOM evidence and observed links]
    D --> E[Evidence selection and token budgeting]
    E --> F[Groq strict structured extraction]
    F --> G[Deterministic verification]
    D --> G
    G --> H{Fields unresolved?}
    H -->|Yes, budget remains| I[Recheck evidence and follow observed links]
    I --> D
    H -->|Done or budget exhausted| J[JSON records and benchmark traces]
```

1. **Navigation.** A guarded Playwright Chromium session discovers links from
   rendered pages. URL semantics, link text, navigation context, page diversity
   and missing fields guide ranking. The crawler checks `robots.txt`,
   redirects, public DNS destinations, and first-party boundaries.
2. **Evidence.** The DOM collector preserves headings, table rows, executive
   cards, visible text, and associated mail or profile links. Stable evidence
   IDs tie assertions to their original URL and context.
3. **Extraction.** Python 3.12, Pydantic and the Groq Chat Completions API produce
   strict JSON with **GPT-OSS 120B** by default. Deduplication and a
   field-aware selector keep useful evidence within character and token
   limits. The Harmony tokenizer estimates prompt size when its vocabulary
   is available. Provider-reported token counts are recorded separately.
4. **Verification and recovery.** The verifier checks cited text, observed
   addresses and profile ownership. It rejects unsupported attribution,
   including executives mentioned as customers, investors, or former
   employees. Recovery reuses saved evidence before following observed links
   or asking for a field-specific extraction. Defaults allow **six unique
   content-page attempts**, **two total Groq attempts**, and a **120-second
   deadline** per company. Initial discovery can use four pages, with two
   reserved for recovery. Retries and policy checks are recorded separately.

The confidence score is weighted supported field coverage:

```text
(verified overview sentences / 2 + audience present + public email present
 + leadership present + verified profiles / accepted leaders) / 5
```

Boolean terms contribute zero or one. The profile term is zero when the
record has no accepted leaders.

## Assignment samples

[output.json](output.json) is the original audited three-company assignment
execution (`run-3a1_gx9h`). It includes public evidence URLs, issue codes and
usage. Its mean supported coverage is **83.3%**. Two of three records contain
both overview sentences, and one has a corroborated personal LinkedIn profile.
Supabase lacks a second supported overview sentence. Supabase and Vapi lack
verified personal profiles. The earlier whole-claim audit counted **20/20**
source-supported outputs. The atomic retrieval evaluation separately left two
performance assertions unjudged.

[submission.json](submission.json) is the unmodified official stabilization run
(`run-3fzxl5uj`). It contains three schema-valid records, six overview sentences,
eight public addresses, three verified leader identities and one first-party
personal profile. The source audit found two audience errors. Postman returned
a published adoption count as its audience, and Vapi combined a supported
developer audience with fragments of product and setup copy. Supabase's audience
was unresolved. Vapi's second overview repeats three capabilities and links
them to its reported call volume without explicit support for that relationship.
The final verifier includes offline-tested guards for these cases. The run was
performed before those guards were added and there was one live execution in
this cycle. A replay of that trace still recovered an irrelevant phrase from
Vapi's event content alongside the supported developer audience.

| Company | Source audit | Pages | Groq attempts | Tokens | Time | Tavily credits | Additional cost |
|---|---|---:|---:|---:|---:|---:|---:|
| Postman | Two distinct descriptions, two emails, CEO/co-founder and LinkedIn. Audience field contained adoption data. | 5 | 1 | 3,454 | 14.99 s | 0 | $0 |
| Supabase | Two descriptions, five emails, CEO/co-founder. Audience and personal profile unresolved. | 6 | 2 | 3,153 | 11.48 s | 1 | $0 |
| Vapi | Product identity, support email and CEO. Audience contained unsupported text and the second overview was repetitive. | 6 | 2 | 4,398 | 59.16 s | 1 | $0 |
| Total | 33 supported atomic claims, two audience errors, one unresolved factual relationship and four duplicate atoms. | 17 | 5 | 11,005 | 88.15 s | 2 | $0 |

The two Tavily responses returned possible personal URLs for Supabase and Vapi.
Neither response provided adequate role and organization corroboration. The
Postman profile came from its first-party press biography. Total Groq waiting
was 47.75 seconds. Cost is based on the configured Free Plan, the confirmed
Tavily Researcher allowance and reported response credits.

## Retrieval evaluation

Agent-assisted review labeled atomic facts from saved captures and a separate
bounded review of public first-party sources. The labels are provisional
pending human review. The scorer deduplicates facts and excludes ambiguous
references and unjudged predictions from precision.
**Precision** measures the fraction of judged predictions that match.
**Recall** measures the fraction of eligible facts retrieved. **F1** combines
precision and recall. Source support checks a claim against its evidence.
Confidence measures populated, verified fields. Captured recall uses only
facts preserved in the crawl. Bounded website recall adds inspected sources
outside the saved crawl.

| Evaluation | Captured TP / FP / FN | Captured P / R / F1 | Bounded website recall |
|---|---:|---:|---:|
| Original assignment | 35 / 0 / 17 | 100% / 67.3% / 80.5% | 63.6% |
| Original five-company blind run | 17 / 1 / 47 | 94.4% / 26.6% / 41.5% | 20.0% |
| Corrected offline replay | 40 / 0 / 24 | 100% / 62.5% / 76.9% | 47.1% |
| Fresh cross-industry holdout | 6 / 0 / 14 | 100% / 30.0% / 46.2% | 7.2% |

The following rows reuse the frozen three-domain reference denominators of
52 captured facts and 55 bounded website facts. Replay starts from archived
proposals and captures, with zero browser, Groq or Tavily requests.

| Assignment comparison | Captured TP / FP / FN | Captured P / R / F1 | Website TP / FP / FN | Website P / R / F1 |
|---|---:|---:|---:|---:|
| Published V1 sample | 35 / 0 / 17 | 100% / 67.3% / 80.5% | 35 / 0 / 20 | 100% / 63.6% / 77.8% |
| Frozen code on archived proposals | 34 / 0 / 18 | 100% / 65.4% / 79.1% | 34 / 0 / 21 | 100% / 61.8% / 76.4% |
| Stabilized code on the same proposals | 36 / 0 / 16 | 100% / 69.2% / 81.8% | 36 / 0 / 19 | 100% / 65.5% / 79.1% |
| One fresh stabilization run | 30 / 2 / 22 | 93.8% / 57.7% / 71.4% | 30 / 2 / 25 | 93.8% / 54.5% / 69.0% |

The offline replay retained the proposed Postman agent context and testing
facts and recovered Supabase's open-source description. The fresh run gained
the open-source description and lost six previously judged facts, including
the Postman and Supabase developer audiences and three Vapi platform facts.
It had four unjudged predictions, including three supported facts outside
the reference set. Website content, model responses and proposed citations
can vary between runs. The complete candidate rankings and raw prompts for
the frozen published sample were unavailable to this replay.

The corrected offline replay reused development evidence. The fresh holdout
ran once on companies in manufacturing, medical technology, retail,
transportation, and hospitality. Three were blocked, one failed after
retrieving pages, and one produced a usable partial record. The reference
set contained 83 bounded website facts, including 20 captured facts. Only
six judged predictions were accepted, so the precision denominator is small.
**Sixty-three facts were lost at discovery or access.** The audited results
support dynamic first-party navigation on reachable sites and leave
cross-industry enrichment reliability unproven.

<details>
<summary>Historical performance and rate limits</summary>

| Assignment run | Total | Rate waiting | Remaining elapsed | Groq attempts | Reported tokens |
|---|---:|---:|---:|---:|---:|
| Earlier | 103.69 s | 67.36 s | 36.33 s | 5 | 11,993 |
| Corrective | 72.64 s | 39.78 s | 32.86 s | 4 | 10,390 |
| Instrumented | 131.92 s | 93.47 s | 38.45 s | 3 | 9,912 |

The instrumented run waited **82.57 s** for local preventive pacing,
**10.90 s** for provider limits, and **0 s** for HTTP 429 retries.
Remaining elapsed is total elapsed minus rate waiting. It includes
browser, inference and other work, and is an arithmetic residual.

| Instrumented run | Blocks original → selected | Characters original → selected | Reduction | Actual prompt / completion tokens | Pages / requests |
|---|---:|---:|---:|---:|---:|
| Postman | 144 → 26 | 79,985 → 9,585 | 88.02% | 3,119 / 557 | 6 / 1 |
| Supabase | 118 → 14 | 69,537 → 5,828 | 91.62% | 2,200 / 381 | 6 / 1 |
| Vapi | 107 → 28 | 56,928 → 10,000 | 82.43% | 3,236 / 419 | 6 / 1 |

The holdout took **50.61 s**, attempted 15 distinct pages, retrieved 12
snapshots and used three Groq requests and 6,034 tokens. All three provider
wait counters were zero. The historical V1 runs used **zero search requests**. The documented
runs used the Free Plan with **$0 additional spend**.

</details>

<details>
<summary>Contextual verification and resilience</summary>

The five-case deterministic validator diagnostic used the same proposed
relationships in two evidence conditions.

| Evidence condition | TP | FP | TN | FN |
|---|---:|---:|---:|---:|
| Context removed | 0 | 1 | 2 | 2 |
| Context preserved | 2 | 0 | 3 | 0 |

This fixture diagnostic measures the effect of attribution context. The
release suite contains **258 offline tests** covering guarded navigation, renderer
fixtures, scope boundaries, extraction, attribution, retries, recovery,
and metric arithmetic.

</details>

## Reproduce and inspect

```powershell
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest -q
uv run python -m pytest -q -s tests/test_context_diagnostic.py
uv run --offline python benchmarks/evaluate.py --data-dir benchmarks/v1_evidence/historical
uv run --offline python benchmarks/evaluate.py --data-dir benchmarks/v1_evidence/holdout
```

Use `--benchmark-summary RUN_ID` for a saved local run. The
[benchmark methodology](benchmarks/README.md) and
[sanitized evidence bundle](benchmarks/v1_evidence/) contain scoring inputs,
measurements and source references. Raw browser captures, raw inference
records and private environment files stay in the local workspace.

## Limits

Access denials, blocked third-party assets, sparse rendered pages and
first-party routes absent from the link frontier can leave records empty.
The browser respects those access restrictions. The holdout shows that
improving verification alone cannot recover sources the browser never
reached. In the archived assignment ledger, three misses were attributed to
discovery or access, six to model omission, one to verification and ten to
unknown stages. The confidence score estimates supported field coverage.
It is sensitive to verifier mistakes and cannot serve as a calibrated
probability of accuracy.
