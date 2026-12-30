import unittest
from types import SimpleNamespace
from fastapi.responses import JSONResponse

from backend import visitors

ORIGIN = "https://studio.example"


class VisitorTests(unittest.IsolatedAsyncioTestCase):
    async def test_access(self):
        async def call(cookie, job=None, method="GET", origin=ORIGIN, path="/api/device"):
            request = SimpleNamespace(cookies={"__Host-neo3d":cookie}, headers={"origin":origin},
                                      url=SimpleNamespace(path=path), method=method)
            async def handler(_):
                self.assertTrue(visitors.owns("job_"+visitors.scoped("same")))
                if job:
                    self.assertFalse(visitors.owns(job))
                return JSONResponse({"ok":True}, headers={"test-id":"job_"+visitors.scoped("same")})
            return await visitors.visitor(request, handler, ORIGIN)

        first = await call("a"*64)
        second = await call("b"*64, first.headers["test-id"])
        self.assertNotEqual(first.headers["test-id"], second.headers["test-id"])
        self.assertEqual(first.headers["test-id"], (await call("a"*64)).headers["test-id"])
        self.assertEqual(visitors.scoped("same"), "same")
        self.assertEqual((await call("", method="PUT")).status_code,403)
        self.assertEqual((await call("b"*64, origin="https://other.example")).status_code,403)
        self.assertEqual((await call("b"*64, method="POST", path="/api/jobs")).status_code,405)
        session = await call("")
        self.assertIn("HttpOnly", session.headers["set-cookie"])
        self.assertIn("Secure", session.headers["set-cookie"])
        self.assertIn("no-store", session.headers["cache-control"])
