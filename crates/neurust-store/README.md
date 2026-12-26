# neurust-store

SQLite implementation of Neurust core persistence ports. Blocking database operations use a dedicated worker thread. The host chooses the database path and owns backups and operational policy. The optional shell-jobs feature persists job records; it does not supervise or resume OS processes.

See the [storage guide](https://github.com/Immortal-Horizon/neurust/tree/dev/docs/guide/storage.html).
