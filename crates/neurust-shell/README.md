# neurust-shell

Optional host-managed shell execution and background jobs for Neurust applications.

`neurust-core` does not create, stop, recover, or persist operating-system
processes. A host that chooses to expose shell functionality can depend on this
crate, provide its own admission and sandbox policy, and optionally enable the
`neurust-store/shell-jobs` feature for durable job metadata.

The crate does not grant permission or sandboxing by itself. Hosts must admit
each command before calling `Shell::start` and must use `start_with_process`
when an external executor is responsible for verified isolation.
