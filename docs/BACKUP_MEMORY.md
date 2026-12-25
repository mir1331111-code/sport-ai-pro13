# Memory-bounded remote SQLite backup

The encrypted Gist wire format remains `neuro-sqlite-fernet-chunks-v1`.
The automatic upload, restore and read-only integrity check now keep raw
SQLite images in private temporary directories on disk, hash and gzip files
incrementally, and decompress one authenticated gzip member with bounded
output. Explicit manual byte-oriented download/restore still works.

The raw SHA-256, Fernet authentication, encoded SHA-256, SQLite integrity
check, table counts, retained-run and app-state checks are still required.
The limit of 200 MiB raw and the encrypted part limits are unchanged. A
fresh restore rechecks that the local database is empty before installation.
Nothing is uploaded until the previous remote snapshot has been verified.

## Offline measurement (2026-12-25)

Synthetic SQLite file: 202,317,824 bytes (193 MiB), 880 rows with 48 KiB
seeded random bytes and 176 KiB repeated zero bytes each, plus two app-state
metadata rows. The mock Gist used real Fernet and gzip and a local HTTP
response fixture (~59 MB JSON). No production database, credentials or
network requests were used. Both paths returned success, checked hashes and
the backup/restore preserved the rows. Peak process RSS was measured using
`resource.getrusage(RUSAGE_SELF).ru_maxrss` on separate Linux Python 3.12
processes, including the mocked JSON API.

| Operation | Previous (MiB peak RSS) | File-backed (MiB peak RSS) | Previous / file-backed seconds |
| --- | ---: | ---: | ---: |
| Refresh a changed remote backup | 772.8 | 358.9 | 7.57 / 7.49 |
| Restore existing v1 backup | 574.8 | 357.1 | 2.70 / 2.19 |

The near-limit synthetic backup had about 54% lower peak RSS, and restore
about 38% lower. The actual deployed app may have different data and
resource usage. This isolates an avoidable resource spike; it is **not**
a diagnosis of the Streamlit Cloud failure without the hosting logs.
Check the deployed build, actual archive and fresh verified copy separately.
