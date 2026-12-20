# Retrieval benchmark

Run the following from the repository root.

```powershell
uv run --offline python benchmarks/evaluate.py --data-dir benchmarks/v1_evidence/historical
uv run --offline python benchmarks/evaluate.py --data-dir benchmarks/v1_evidence/holdout
```

Use `--output` to write the report to a file. The scorer uses the Python
standard library. The published inputs contain atomic labels, source URLs,
evidence IDs, prediction judgments and stage decisions. They reproduce both
retrieval evaluations. The original archives stay in the local workspace and
are needed to re-audit exact excerpts and original live decisions.

[Sanitized run metadata and aggregates](v1_evidence/summary.json) records
source fingerprints, budgets, performance and evaluation denominators.

## Cohorts and source review

| Cohort | Saved artifact | Domains |
| --- | --- | --- |
| Assignment | `output.json`, identical to `run-3a1_gx9h/output.json` | Postman, Supabase, Vapi |
| Frozen blind | `artifacts/generalization_output.json`, identical to `run-v7zl7jmb/output.json` | Stripe, Notion, Figma, Cloudflare, Linear |
| Post-development offline replays | `artifacts/generalization_replay.json` and `artifacts/retrieval_optimization/` | Same five blind captures and labels |
| Independent live holdout | `artifacts/holdout/`, run `run-t_7f22u2` | Deere, WuXi AppTec, Inditex, Canadian National Railway, Indian Hotels Company |

The local freeze manifests identify the traces and record SHA-256 hashes for
production source, configuration, and historical JSON artifacts. Each historical run
budgeted up to six pages and two total model requests per domain. Replay
applies the saved added and removed accepted claims to the frozen predictions.
It used zero additional pages and model requests.

`reference_labels.json` records the December 19, 2026 review. The capture
pass examined complete saved crawl and recovery blocks, heading context,
explicit mail links, and observed profile associations. Canonical IDs index
the unfiltered saved evidence. Original block IDs make text excerpts
auditable. The public pass read a bounded set of first-party pages outside
the selected evidence. It adds facts supported by company guides,
newsrooms, press kits and contact pages. A later public version of Linear's
reached contact page also contains an address absent from its saved capture.
The published labels list supporting source URLs. The full page inventory
stays in the local research archives.

Reference labels were drafted from sources before reading the frozen
predictions for this evaluation. Prior evaluation reports had already
exposed some outcomes. One reviewer made the semantic judgments, and every
label is provisional pending human review. Website facts are measured only
against the listed reference set. Locales, access, site revisions, DOM
rendering, and benchmark scope limit both denominators. Source dates are
populated where a source contains a relevant date. Dates on historical
articles do not prove that an executive title is still current.

## Scoring

- **Overview.** Split accepted sentences into atomic product facts. Score
  flagship identity and distinct capability families. Count equivalent
  mentions once. Report company-reported adoption statistics and other
  supported claims outside the concept set separately. Record performance
  wording without an evaluable benchmark as unverifiable.
- **Audience.** Require an explicit target segment in the audience field.
  Match documented equivalents such as teams and team, and any business
  and businesses generally. A broad segment never covers named narrower
  groups. Adoption counts alone are irrelevant to intended audience.
- **Email.** Trim and case-fold an explicitly observed business address.
  Track general business, security, privacy, legal, and specialist
  contacts, including press, events, support, and abuse. The VapiCon
  sponsorship address has an ambiguous company-level scope.
- **Leadership.** Score one person-role-company relationship per title.
  Normalize standard abbreviations, cofounder spellings, case, diacritics,
  and punctuation. Limit the label set to cofounders, C-suite executives
  and presidents. Exclude board-only, advisor, department-head, former,
  and external roles. A correct atom inside a rejected compound claim is
  evidence of a proposal even if the whole claim's citation was weak.
- **LinkedIn.** Require the person and their observed first-party-linked
  personal profile URL. Normalize locale hosts, query strings, and trailing
  slashes. No new profile URLs are inferred.

`prediction_ledger.json` contains the judged atoms and archived accepted
values. Ambiguous, unverifiable, or otherwise unjudged predictions are
tracked outside TP and FP. An explicitly contradicted or irrelevant
prediction counts as FP. A fact can contribute at most one TP per cohort,
domain, scope and field. Missing eligible facts count as FN. JSON
`null` represents an undefined metric and is displayed as N/A. Micro
scores pool the counts. Macro scores average defined company, field, or
company-field cells equally and retain the number of contributing cells
for each metric.

## Stage measurements

`stage_ledger.json` contains per-fact stage outcomes and evidence IDs.
The local research archives retain the original proposals. The discovery
stage counts a fact when it retrieves any supporting source. DOM retention
is conditional on reaching a
supporting source. The public Linear contact discrepancy is a capture-stage
gap with unresolved timing or rendering. Historical prompt membership is
known when the initial trace preserves a cited block or the targeted
request lists the block. The stage report gives known selection and
unknown cases among captured facts, including facts that could use a
deterministic route.

The model proposal rate is conditional on known prompt support and the
verification rate on trace-visible correct candidates from either route.
The verification count is at fact level and includes eventual acceptance
during the original run. It excludes profiles whose missing leader
blocked creation of a profile candidate. Recovery uses misses after
initial verification for the historical cohorts and misses in final
frozen blind output for the later replay. Assign each final miss one
evidenced cause or unknown. Some profile misses inherit the explicit
leadership verification prerequisite. A zero in the recovery attribution
row means the trace isolated no residual miss caused solely by recovery.

Scheduled pages and attempted URLs do not establish historical candidate
rankings. For the live holdout, the saved frontiers support bounded Recall@6
and MRR where candidate identity and relevance judgments are available.
Precision@3 and Precision@6 are N/A because no complete top-k relevance
judgments were available.
