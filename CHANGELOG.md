# Changelog

All notable changes to this project are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
the project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## Unreleased

### Breaking

- Prepare the modular SDK for a coordinated `2.0.0` release; the published
  `1.0.0` line predates the crate split. See the Neurust 2.0 migration guide.
- Add the standalone `neurust-worker` crate for concrete broker proxy runtime.

### Added

- Add host-owned tool-output storage with truncation-only behavior by default.
- Add durable application execution handles with explicit caller wait deadlines.
- Add semantic tool capabilities for engine restrictions such as delegation.
- Add isolated feature-composition consumers and a non-coding application example.

**The core leaves Picogent and becomes neurust.** The engine, the built-in
toolbox and the SQLite store were the `picogent-engine`, `picogent-tools` and
`picogent-store` crates of the Picogent repository. They move here with their
commit history, so `git blame` still reaches the commit that wrote each line.

The crates are renamed: `picogent-engine` becomes `neurust`, `picogent-tools`
becomes `neurust-tools`, and `picogent-store` becomes `neurust-store`. Rust
source keeps its shape: the only change to the code is the crate paths it names.

Two things stay behind in Picogent, because they belong to the product rather
than to the library:

- the document-index test, which asserts that every Markdown file in the
  product's repository root is linked from the product's README;
- the version test, which reads the product's workspace manifest.

The three crates are unchanged otherwise. The engine still depends on no store
and no toolbox; the store is still the reference implementation of the engine's
durability ports; the toolbox is still built on the engine and not the other way
round.
