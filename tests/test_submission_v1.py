import json
import unittest
from time import monotonic
from types import SimpleNamespace as Obj

import httpx

from profile_search import lookup
from verify import (
    SupportedTextClaim,
    _numbers_supported,
    _verify_overview,
)


def evidence(text, attributed=False):
    ref = Obj(
        id="a1",
        text=text,
        source_url="https://example.com/",
        attribution_context=attributed,
        heading_hierarchy=[],
    )
    return Obj(
        resolve=lambda ids: ([ref], None),
        prepared=Obj(company="example.com"),
        text=lambda item: item.text,
        titles={},
    )


class OverviewTest(unittest.TestCase):
    def test_bound_count(self):
        sources = ["Cloud supports 75+ integrations and selectable models."]
        self.assertFalse(_numbers_supported("Cloud supports 75+ models.", sources))
        self.assertTrue(_numbers_supported("Cloud supports 75+ integrations.", sources))
        sources = ["Cloud supports 75+ built-in integrations and selectable models."]
        self.assertFalse(
            _numbers_supported("Cloud supports 75+ built-in models.", sources)
        )
        self.assertTrue(_numbers_supported("Cloud supports 75+ integrations.", sources))

    def test_comparative(self):
        base = "Example helps engineers validate release builds"
        claim = SupportedTextClaim(
            text=base + " faster and with higher accuracy.", evidence_ids=["a1"]
        )
        check = _verify_overview("overview.second", claim, evidence(base + "."))
        self.assertEqual(check.status, "supported")
        self.assertEqual(check.value, base + ".")


class SearchTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.person = Obj(
            name="Jo Lane", title="CEO", linkedin_url=None, evidence_ids=["a1"]
        )
        self.record = Obj(
            domain="example.com", status="partial", leadership=[self.person]
        )
        self.calls = []
        self.plan = dict(
            current_plan="Researcher",
            plan_limit=10,
            plan_usage=9,
            paygo_limit=None,
            paygo_usage=0,
        )
        self.rows = [
            {
                "url": "https://www.linkedin.com/in/jo",
                "title": "Jo Lane | CEO at Example",
            }
        ]

    def handler(self, req):
        self.calls.append(req.url.path)
        if req.url.path == "/usage":
            return httpx.Response(
                200, json={"account": self.plan, "key": {"limit": None}}
            )
        self.assertEqual(req.url.path, "/search")
        self.assertEqual(json.loads(req.content)["search_depth"], "basic")
        self.assertIs(json.loads(req.content)["auto_parameters"], False)
        return httpx.Response(200, json={"results": self.rows, "usage": {"credits": 1}})

    async def run_search(self, key="fake", seconds=10):
        return await lookup(
            self.record,
            key,
            monotonic() + seconds,
            transport=httpx.MockTransport(self.handler),
        )

    async def test_no_request(self):
        self.assertEqual((await self.run_search(""))["status"], "disabled")
        self.assertEqual((await self.run_search(seconds=-1))["status"], "deadline")
        self.person.linkedin_url = "https://www.linkedin.com/in/jo"
        self.assertEqual((await self.run_search())["status"], "not_needed")
        self.assertFalse(self.calls)

    async def test_free_only(self):
        self.plan["plan_usage"] = 10
        self.assertEqual((await self.run_search())["attempts"], 0)
        self.plan.update(plan_usage=1, paygo_limit=100)
        self.assertEqual((await self.run_search())["attempts"], 0)
        self.plan.update(paygo_limit=None, paygo_enabled=True)
        self.assertEqual((await self.run_search())["attempts"], 0)
        self.assertEqual(self.calls, ["/usage", "/usage", "/usage"])

    async def test_candidates_stay_unverified(self):
        self.rows.append(
            {"url": "https://linkedin.com.example/in/jo", "title": "Jo Lane Example"}
        )
        result = await self.run_search()
        self.assertEqual(self.calls, ["/usage", "/search"])
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["credits"], 1)
        self.assertEqual(result["candidates"], ["https://www.linkedin.com/in/jo"])
        self.assertEqual(result["role_matches"], ["https://www.linkedin.com/in/jo"])
        self.assertEqual(result["returned_results"], 2)
        self.assertEqual(
            result["returned_profile_urls"], ["https://www.linkedin.com/in/jo"]
        )
        self.assertIsNone(self.person.linkedin_url)

    async def test_ambiguous(self):
        self.rows.append(
            {"url": "https://linkedin.com/in/jo2", "title": "Jo Lane Example"}
        )
        self.assertEqual((await self.run_search())["status"], "ambiguous")
        self.assertIsNone(self.person.linkedin_url)

    async def test_same_name_with_wrong_company_or_former_role(self):
        self.rows[0]["title"] = "Jo Lane | CEO at Another Organization"
        self.assertEqual((await self.run_search())["status"], "no_match")
        self.rows[0]["title"] = "Jo Lane | Former CEO at Example"
        self.assertEqual((await self.run_search())["status"], "no_match")

    async def test_missing_allowance_and_malformed_search_response(self):
        del self.plan["plan_limit"]
        self.assertEqual((await self.run_search())["status"], "free_credit_unconfirmed")
        self.assertEqual(self.calls, ["/usage"])
        self.plan["plan_limit"] = 10
        self.handler_with_usage = self.handler
        self.handler = lambda req: (
            self.handler_with_usage(req)
            if req.url.path == "/usage"
            else httpx.Response(200, json={"results": "unavailable"})
        )
        malformed = await self.run_search()
        self.assertEqual(malformed["status"], "unavailable")
        self.assertEqual(malformed["attempts"], 1)
        self.assertIsNone(malformed["credits"])

    async def test_timeout_and_limit(self):
        def timeout(req):
            raise httpx.ReadTimeout("timeout")

        self.handler = timeout
        self.assertEqual((await self.run_search())["status"], "unavailable")
        self.handler = lambda req: httpx.Response(429)
        self.assertEqual((await self.run_search())["status"], "http_429")
