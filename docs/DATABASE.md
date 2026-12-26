# Storage and failure handling

SQLite via SQLAlchemy Core holds documents, versions, chunks, collections and members, jobs, conversations, messages, citations, feedback, metrics, settings, runs and results. Versions retain metadata. Only the currently published chunks remain searchable. Foreign keys cascade through document membership and messages. Feedback storage is reserved for programmatic use.

A job transitions from queued to processing to ready or failed. A replacement stages bytes and vectors while the old version remains authoritative. A single SQL transaction swaps chunks, metadata and job status. Readers filter by published IDs. This avoids relying on a distributed transaction with Chroma. Crash recovery requeues interrupted work, prunes unreferenced vectors and invalidates missing vectors for reindexing. An interrupted filesystem write may leave a private orphan file. SQLite and Chroma need to be backed up together while stopped.

Schema migrations use PRAGMA user_version. Append a numbered SQL file to migrations in app/db.py and test upgrades against a copy. SQL files contain semicolon-separated simple statements. Newer schema versions are refused. Startup runs quick_check and foreign_key_check.

Changing chunk settings invalidates old signatures. Reindex each affected document. Deletion removes the original, active chunks, job records and current-index vectors. Historical chat and evaluation snapshots are independent. Delete conversations separately. Evaluation rows and backups can retain passages. This is logical deletion, not secure erasure.
