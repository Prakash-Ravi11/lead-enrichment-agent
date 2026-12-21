# Optional founder profile lookup

The normal V1 run uses first-party pages. To enable the optional Tavily check, set
`TAVILY_API_KEY` locally and set `TAVILY_FREE_PLAN_CONFIRMED=true` only after confirming
free access with pay-as-you-go disabled. Do not commit the key. Run from the project root.

```powershell
uv run python -m pytest -q
uv run python main.py --domains postman.com supabase.com vapi.ai --output artifacts/submission.json
```

After V1 verifies leadership, the agent can send a verified leader's public name,
company brand cue and role to Tavily. It skips companies with no missing leader profile.
It checks the account allowance before a maximum of one basic search per company,
within the existing deadline. Missing or uncertain free access skips the search.

Open the printed run directory and check `domains[0].profile_search` in each
`domain-*.json` diagnostic. A `disabled` status means an eligible lookup lacked
confirmed free configuration. Earlier traces may have a null value.
The status, attempts, reported credits and duration describe this step. Null credits
mean the actual charge is unknown. `returned_results` counts the API results and
`returned_profile_urls` lists the recognized personal LinkedIn URLs. `candidates`
requires a matching name and company in the title. `role_matches` also requires
compatible role wording in the indexed result. Candidates remain unverified.
The public JSON retains the existing first-party evidence requirement, so a search
can succeed while a profile stays null. The official run used two credits
and surfaced one personal URL per search for Supabase and Vapi. Neither
returned result met the name, organization and role checks. Postman's
personal profile was already supported by its first-party press biography.

A basic search uses one credit when successful. See the [Tavily billing and
credits documentation](https://help.tavily.com/articles/8298987937-billing-credits-usage-limits).
