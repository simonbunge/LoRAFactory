"""Exercise packaged browser assets without a network or a personal browser.

Run with `uv run --locked --extra ml python tests/browser_assets_check.py`. The browser
fixture uses synthetic observations solely to test presentation and is never
written to the application database.
"""

import os
import shutil
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

from playwright.sync_api import sync_playwright

import lorafactory

STATIC = Path(lorafactory.__file__).resolve().parent / "static"
HTML = """<!doctype html><html><head>
<link rel="stylesheet" href="/static/vendor/perspective/viewer/pro.css">
<script src="/static/vendor/vue/vue.global.prod.js"></script>
<script src="/static/vendor/primevue-loader.js"></script></head><body>
<div id="vue"></div><div id="dashboard"></div>
<script type="module">
import {renderDashboard, saveDashboard} from '/static/dashboard.js';
window.startTest = async () => {
  await window.primevueReady;
  const app = Vue.createApp({template:'<p-button label="Hello"/>'});
  app.use(primevue.config.default); app.component('PButton', primevue.button); app.mount('#vue');
  window.viewer = await renderDashboard(document.querySelector('#dashboard'),
    [{model:'fixture',score:1},{model:'control',score:2}]);
  window.saved = await saveDashboard(document.querySelector('#dashboard'));
};
</script></body></html>"""


class QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main():
    with TemporaryDirectory(prefix="lorafactory-assets-") as temp:
        root = Path(temp)
        # A copied asset tree works on all supported hosts without requiring
        # permission to create directory symlinks (notably on Windows).
        shutil.copytree(STATIC, root / "static")
        (root / "index.html").write_text(HTML, encoding="utf-8")
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=temp)
        )
        Thread(target=server.serve_forever, daemon=True).start()
        origin = f"http://127.0.0.1:{server.server_port}"
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page()
                errors = []
                blocked = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on(
                    "response",
                    lambda response: (
                        errors.append(f"{response.status} {response.url}")
                        if response.status >= 400
                        else None
                    ),
                )

                def route_request(route):
                    if route.request.url.startswith(origin + "/"):
                        route.continue_()
                    else:
                        blocked.append(route.request.url)
                        route.abort()

                page.route("**/*", route_request)
                page.goto(origin + "/")
                page.wait_for_function("window.startTest")
                page.evaluate("window.startTest()")
                assert page.locator("#vue button").count() == 1
                assert page.locator("perspective-viewer-datagrid").count() == 1
                assert page.evaluate("window.saved.plugin") == "Datagrid"
                page.evaluate('window.viewer.restore({plugin: "Y Bar"})')
                assert page.locator("perspective-viewer-d3fc-ybar svg").count() > 0
                assert (
                    page.evaluate("(async () => (await window.viewer.save()).plugin)()")
                    == "Y Bar"
                )
                assert not errors, errors
                assert not blocked, blocked
                browser.close()
            print(
                "Offline Vue button, Perspective grid and chart rendered with no external requests"
            )
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
