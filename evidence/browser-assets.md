# Browser asset and offline verification

The packaged browser libraries, their versions and licence locations are listed in `lorafactory/static/vendor/ASSETS.md`. `evidence/vendor-manifest.json` records the SHA-256 digest and byte size of each packaged vendor file and the SHA-256 digest of its downloaded source tarball. Verify the packaged files with the following command from the project root.

```sh
uv run --locked --extra ml python -m pytest -q tests/test_vendor_assets.py
```

## Browser checks

The development environment pins Playwright 1.63.0 and uses its matching Chromium 153 headless shell on all hosts. The Perspective test crashed the Chromium 161 headless renderer supplied with Playwright 1.66.1 on both Linux and macOS. Retest rendering before upgrading the browser automation dependency. With network access available for the first installation, install its matching browser with the following command. If a compatible Chromium executable is already available, set `LORAFACTORY_TEST_CHROMIUM` to its path before running the checks. Leave the variable unset to use the Playwright-managed browser.

```sh
uv run --locked --extra ml python -m playwright install --only-shell chromium
```

Run the asset and application navigation checks from the project root.

```sh
uv run --locked --extra ml python tests/browser_assets_check.py
uv run --locked --extra ml python tests/browser_app_check.py
```

Both use disposable storage and a loopback HTTP server. They block external browser requests and report page errors and HTTP errors. The asset check copies the packaged static files to a temporary directory, then exercises a PrimeVue button and Perspective's grid and chart. Copying avoids requiring directory symlink privileges on Windows. The application check uses an empty workspace and exercises navigation and device selection with controlled runtime recipes. Those recipes are test doubles and do not verify accelerator hardware.

The comparison check requires a retained, locally generated benchmark workspace with actual scored trials. The following commands create one in a fresh `.local/browser-fixture` directory using tiny CPU models, then copy its data into temporary storage for the browser check. Choose a different fresh path if that directory already exists.

```sh
uv run --locked --extra ml python scripts/check_three_methods.py .local/browser-fixture
uv run --locked --extra ml python tests/browser_comparison_check.py .local/browser-fixture/data
```

The comparison check exercises agreement between browser and authenticated MCP previews, the explanation for an unprobed adapter, the Perspective grid and chart, and the persistence of a non-default baseline, task-success metric, filter and grouping after the service restarts. It checks the grouped weighted mean against the server's analysis and checks that observations and matched pairs survive regrouping. Managed catalogue paths are rebound within the temporary fixture copy. The application runs with Node.js absent from its executable PATH. Playwright's test driver remains a development dependency.

## Recorded evidence and limits

These checks passed on macOS arm64 with a local Chromium headless shell. The comparison check used the retained synthetic release fixture and restarted the service. The fixture generates random models and is useful for checking execution and presentation. It does not measure model quality. Screenshots of the empty Overview and Factory pages are in `evidence/screenshots`.

The scripts use portable paths and do not require symlink privileges. A successful macOS run does not establish Windows or Linux execution, other browser engines, untested accelerator hardware or remote services. The comparison fixture additionally depends on the application's local job runner and is a separate manual check. The checks do not cover every filter, aggregation mode or independently configurable metric definition.

The upstream Perspective theme includes an unused map tile URL as a CSS custom property. The application includes the Datagrid and D3FC chart plugins. The recorded tests observed no external requests. Reassess the property if a map plugin is added.
