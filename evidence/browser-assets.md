# Browser asset and offline verification

The packaged browser libraries, version and licence locations are listed in `lorafactory/static/vendor/ASSETS.md`. `evidence/vendor-manifest.json` records SHA-256 and byte size for each packaged vendor file and the SHA-256 of the downloaded source tarballs. Run `.venv/bin/pytest -q tests/test_vendor_assets.py` to check all 956 files, the packaged licences and both Perspective WebAssembly files and worker.

On macOS arm64, the tests below passed in disposable Chromium headless shell 1243 with external browser requests blocked. The tests use a temporary HTTP server and a separate browser profile. The application comparison test starts the service with an empty executable PATH, so Node.js is unavailable to the application process. Playwright's own test driver remains a development dependency.

```sh
LORAFACTORY_TEST_CHROMIUM=/Users/simon/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell .venv/bin/python tests/browser_assets_check.py
LORAFACTORY_TEST_CHROMIUM=/Users/simon/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell .venv/bin/python tests/browser_app_check.py
LORAFACTORY_TEST_CHROMIUM=/Users/simon/Library/Caches/ms-playwright/chromium_headless_shell-1243/chrome-headless-shell-mac-arm64/chrome-headless-shell .venv/bin/python tests/browser_comparison_check.py /tmp/lorafactory-browser-fixture/data
```

The first test uses a synthetic presentation-only fixture and checks a PrimeVue button, a Perspective grid and a chart. The second checks navigation through the application using an empty isolated workspace. The third uses the retained real small CPU comparison created by `scripts/check_benchmark_pair.py`. It checks browser and authenticated MCP preview agreement, the visible explanation for an unprobed adapter, the grid, and persistence of a non-default baseline, task-success metric, filter, grouping and Y Bar chart across a service restart. The scripts detect browser errors, HTTP errors and attempted external requests. Screenshots of the empty Overview and Factory pages are in `evidence/screenshots`.

The updated test also compares Perspective's weighted mean to the grouped server result and checks that observations and pairs are preserved when regrouping. It verifies task-success selection and its fixed revision. It does not verify restoration of independently configurable metric definitions or every filtering and aggregation mode. The real fixture in `/tmp` is temporary and can be regenerated with the local fixture and benchmark scripts. These checks do not establish the behaviour of untested hardware, remote services or browser engines.

A clean environment was created under `.local/wheel-verify` and installed offline from `dist/lorafactory-0.1.0-py3-none-any.whl` plus Playwright from the local uv cache. Running all three scripts with that environment's Python from `/private/tmp` also passed. The service subprocess ran from its temporary data directory and imported the installed wheel.

The upstream Perspective theme includes an unused map tile URL as a CSS custom property. The application includes only the Datagrid and D3FC chart plugins. The tests observed no external requests. Reassess this property if a map plugin is ever added.
