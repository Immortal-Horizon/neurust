# Neurust documentation website

The complete developer documentation lives here. This is a hand-maintained static site with local CSS, scripts, fonts, artwork, notices, and license texts. It needs no site generator, package manager, CDN, or API key.

## Preview

From the Neurust repository root, run: python -m http.server 8000 --directory docs
Then open http://localhost:8000/. The local server exercises relative paths and scripts as GitHub Pages does.

## Content map

- index.html: overview and guide entry points.
- guide/index.html: quickstart and composition paths.
- guide/architecture.html: architecture, capability model, effects, and design philosophy.
- guide/sessions.html: admission, run lifetimes, event replay, cancellation, and recovery.
- guide/providers.html: provider protocol and adapters.
- guide/tools.html: tool contracts and permission policy.
- guide/execution.html: worker lease, sandbox backend, attestation, and failure semantics.
- guide/workspace.html: identity, config, instructions, skills, commands, and repo context.
- guide/integrations.html: optional integrations and host responsibilities.
- guide/storage.html: persistence ports and implementation semantics.
- guide/development.html: tests, examples, API levels, and architecture review.
- guide/migration-2.0.html: migration from the pre-modular Neurust release.
- crates/index.html: crate responsibilities and features.
- assets/topics.js: search index; keep synchronized with headings and paths.

## Review

Run the workspace format, lint, test, and documentation checks in the development guide. Check local links, verify examples against source, and search for stale crate counts, old revisions, obsolete APIs, and claims about runtime guarantees. The site follows the repository source; release users should match docs to their exact crate version. Keep .nojekyll and local assets together. See assets/credits.txt and bundled license notices for attribution.
