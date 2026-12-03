import os
import ssl
import unittest
from unittest.mock import patch

import httpx2

from agent import ask, tool_arguments
from contracts import WorkflowError


class ProviderErrorsTest(unittest.IsolatedAsyncioTestCase):
    async def test_response_categories(self):
        cases = [
            (httpx2.Response(401), "LLM_AUTH"),
            (httpx2.Response(429), "LLM_LIMIT"),
            (httpx2.Response(503), "LLM_SERVER"),
            (httpx2.Response(400, json={"error": {"code": "context_length_exceeded"}}), "LLM_CONTEXT"),
            (httpx2.Response(200, text="<html>"), "LLM_INVALID_JSON"),
            (httpx2.Response(200, json={"choices": []}), "LLM_RESPONSE_FORMAT"),
            (httpx2.Response(200, json={"choices": [{"finish_reason": "length"}]}), "LLM_TRUNCATED"),
        ]
        for reply, code in cases:
            with self.subTest(code=code), patch.dict(os.environ, {"LLM_MODEL": "test"}):
                async with httpx2.AsyncClient(base_url="https://test.invalid",
                                              transport=httpx2.MockTransport(lambda request: reply)) as client:
                    with self.assertRaises(WorkflowError) as caught:
                        await ask(client, [])
                self.assertEqual(caught.exception.code, code)

    async def test_connection_failure_without_http_response(self):
        def refused(request):
            raise httpx2.ConnectError("untrusted detail", request=request) from ConnectionRefusedError(10061, "refused")

        with patch.dict(os.environ, {"LLM_MODEL": "test"}):
            async with httpx2.AsyncClient(base_url="https://test.invalid", transport=httpx2.MockTransport(refused)) as client:
                with self.assertRaises(WorkflowError) as caught:
                    await ask(client, [])
        self.assertEqual(caught.exception.code, "LLM_CONNECT")
        self.assertIn("10061", str(caught.exception))
        self.assertNotIn("untrusted detail", str(caught.exception))

    async def test_handshake_retry_and_certificate_error(self):
        for cause, expected_calls in [(ssl.SSLEOFError(), 2), (ssl.SSLCertVerificationError(), 1)]:
            attempts = []
            def handler(request):
                attempts.append(request)
                if len(attempts) == 1:
                    raise httpx2.ConnectError("handshake", request=request) from cause
                return httpx2.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

            with self.subTest(cause=type(cause).__name__), patch.dict(os.environ, {"LLM_MODEL": "test"}):
                async with httpx2.AsyncClient(base_url="https://test.invalid", transport=httpx2.MockTransport(handler)) as client:
                    if expected_calls == 2:
                        self.assertEqual((await ask(client, []))["content"], "ok")
                    else:
                        with self.assertRaises(WorkflowError) as caught:
                            await ask(client, [])
                        self.assertEqual(caught.exception.code, "LLM_TLS_CERT")
                self.assertEqual(len(attempts), expected_calls)

    def test_tool_response_diagnosis(self):
        schema = {"type": "object", "properties": {"x": {"type": "number"}}, "required": ["x"]}
        for args, code in [(None, "LLM_NO_TOOL"), ("{", "LLM_ARGUMENTS_JSON"), ("{}", "LLM_ARGUMENTS_SCHEMA")]:
            message = {} if args is None else {"tool_calls": [
                {"id": "test", "function": {"name": "place", "arguments": args}}
            ]}
            with self.subTest(code=code), self.assertRaises(WorkflowError) as caught:
                tool_arguments(message, "place", schema)
            self.assertEqual(caught.exception.code, code)
