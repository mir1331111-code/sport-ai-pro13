import gzip
import hashlib
import json
import random
import sqlite3
from contextlib import closing
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from model.scan_ledger import ScanLedger
from storage import remote_backup
from storage import sqlite_store, user_datasets


class RemoteSqliteBackupTests(unittest.TestCase):
    def _database(self, path: Path, value: str = "forecast") -> None:
        with closing(sqlite3.connect(path)) as conn, conn:
            conn.execute("CREATE TABLE IF NOT EXISTS sample (value TEXT NOT NULL)")
            conn.execute("INSERT INTO sample(value) VALUES (?)", (value,))

    def _legacy_gist(self, raw, key):
        encrypted = remote_backup._fernet(key).encrypt(gzip.compress(raw, compresslevel=6))
        parts = [encrypted[i:i + remote_backup.PART_BYTES] for i in range(0, len(encrypted), remote_backup.PART_BYTES)]
        manifest = {
            "format": "neuro-sqlite-fernet-chunks-v1",
            "created_at": "2026-12-10",
            "raw_bytes": len(raw),
            "raw_sha256": hashlib.sha256(raw).hexdigest(),
            "encrypted_bytes": len(encrypted),
            "encrypted_sha256": hashlib.sha256(encrypted).hexdigest(),
            "parts": len(parts),
            "tables": remote_backup._validate_sqlite_bytes(raw),
        }
        files = {remote_backup.MANIFEST_NAME: {"content": json.dumps(manifest)}}
        files.update({f"{remote_backup.PART_PREFIX}{i:03d}.txt": {"content": part.decode("ascii")} for i, part in enumerate(parts)})
        return {"public": False, "files": files}

    def test_missing_remote_part_blocks_empty_initialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.db"
            target = Path(tmp) / "target.db"
            self._database(path)
            key = remote_backup.generate_backup_key()
            gist = self._legacy_gist(path.read_bytes(), key)
            del gist["files"][remote_backup.PART_PREFIX + "000.txt"]
            with patch.object(remote_backup, "_credentials", return_value=("id", "token", key)), \
                    patch.object(remote_backup, "_get_gist", return_value=gist):
                status = remote_backup.restore_database_if_empty(target)
            self.assertEqual(status["state"], "restore_error")
            self.assertFalse(target.exists())

    def test_raw_part_without_inline_content_uses_only_github(self):
        files = {"part": {"raw_url": "https://gist.githubusercontent.com/example"}}
        with patch.object(remote_backup.requests, "get") as get:
            get.return_value.status_code = 200
            get.return_value.text = "chunk"
            self.assertEqual(remote_backup._read_text_file(files, "part", "token"), "chunk")
            files["part"]["raw_url"] = "https://example.org/"
            with self.assertRaises(ValueError):
                remote_backup._read_text_file(files, "part", "token")
            self.assertEqual(get.call_count, 1)

    def test_file_decoder_enforces_exact_limit_and_single_gzip_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "output.sqlite"
            raw = random.Random(19).randbytes(3 * 1024 * 1024) + b"x" * (4 * 1024 * 1024)
            packed = gzip.compress(raw)
            remote_backup._bounded_gzip_decompress_file(packed, path, max_bytes=len(raw))
            self.assertEqual(path.read_bytes(), raw)
            with self.assertRaisesRegex(ValueError, "safety limit"):
                remote_backup._bounded_gzip_decompress_file(packed, path, max_bytes=len(raw) - 1)
            self.assertLessEqual(path.stat().st_size, len(raw) - 1)
            for bad in (packed[:-1], packed + b"extra", packed + gzip.compress(b""), b"bad gzip"):
                with self.subTest(size=len(bad)):
                    with self.assertRaises(ValueError):
                        remote_backup._bounded_gzip_decompress_file(bad, path, max_bytes=len(raw))

    def test_legacy_v1_remote_restore_normal_path_is_disk_backed(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.sqlite"
            target = Path(tmp) / "restored.sqlite"
            self._database(source, "old forecast")
            raw = remote_backup._snapshot_sqlite(source)
            key = remote_backup.generate_backup_key()
            gist = self._legacy_gist(raw, key)
            with patch.object(remote_backup, "_credentials", return_value=("id", "token", key)), \
                    patch.object(remote_backup, "_get_gist", return_value=gist), \
                    patch.object(remote_backup, "_decode_remote_snapshot", side_effect=AssertionError("heap image used")):
                result = remote_backup.restore_database_if_empty(target)
                self.assertTrue(result["restored"], result)
                self.assertEqual(target.read_bytes(), raw)
                self.assertEqual(result["tables"]["sample"], 1)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["restored.sqlite", "source.sqlite"])

    def test_remote_restore_declines_if_database_is_populated_during_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.sqlite"
            target = Path(tmp) / "restored.sqlite"
            self._database(source, "old forecast")
            key = remote_backup.generate_backup_key()
            gist = self._legacy_gist(remote_backup._snapshot_sqlite(source), key)
            def arrived(*args):
                self._database(target, "new forecast")
                return gist
            with patch.object(remote_backup, "_credentials", return_value=("id", "token", key)), \
                    patch.object(remote_backup, "_get_gist", side_effect=arrived):
                result = remote_backup.restore_database_if_empty(target)
            self.assertEqual(result["state"], "local_data_present")
            with closing(sqlite3.connect(target)) as conn, conn:
                self.assertEqual(conn.execute("SELECT value FROM sample").fetchone()[0], "new forecast")

    def test_manual_sqlite_backup_round_trip_preserves_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.sqlite"
            restored = Path(tmp) / "restored.sqlite"
            self._database(source, "model-history")

            payload = remote_backup.create_sqlite_backup_bytes(source)
            result = remote_backup.restore_sqlite_backup_bytes(payload, restored)

            self.assertTrue(result["restored"])
            self.assertEqual(result["tables"]["sample"], 1)
            with closing(sqlite3.connect(restored)) as conn, conn:
                value = conn.execute("SELECT value FROM sample").fetchone()[0]
            self.assertEqual(value, "model-history")

    def test_backup_compacts_expired_scan_details_before_enforcing_size_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "legacy.sqlite"
            target = Path(tmp) / "restore.sqlite"
            ledger = ScanLedger(source)
            with patch("model.scan_ledger.prune_completed_scan_details"):
                for day in range(1, 13):
                    stamp = f"2026-11-{day:02d}T12:00:00Z"
                    ledger.record_run(f"scan-{day}", metadata={
                        "scan_started_at": stamp, "scan_completed_at": stamp, "horizon_days": 1,
                    }, cards=[{"fixture_id": f"fixture-{day}", "blob": "x" * 300_000 if day < 3 else ""}])
            previous = source.read_bytes()
            self.assertGreater(len(previous), 256 * 1024)
            with patch.object(remote_backup, "MAX_SQLITE_BYTES", 256 * 1024):
                payload = remote_backup.create_sqlite_backup_bytes(source)
                restored = remote_backup.restore_sqlite_backup_bytes(payload, target)
            self.assertEqual(restored["tables"]["scan_runs"], 12)
            self.assertEqual(restored["tables"]["scan_run_cards"], 10)
            self.assertEqual(len(source.read_bytes()), len(previous))
            self.assertTrue(ledger.cards_for_run("scan-1"))
            self.assertFalse(ScanLedger(target).cards_for_run("scan-1"))
            self.assertTrue(ScanLedger(target).cards_for_run("scan-3"))

            old_counts = remote_backup._validate_sqlite_bytes(previous)
            remote_backup._assert_retained_scan_details(
                previous, target.read_bytes(), old_counts, restored["tables"],
            )
            with closing(sqlite3.connect(target)) as conn, conn:
                conn.execute("DELETE FROM scan_run_cards WHERE scan_run_id='scan-3'")
            with self.assertRaisesRegex(ValueError, "missing retained scan_run_cards"):
                remote_backup._assert_retained_scan_details(
                    previous, target.read_bytes(), old_counts, restored["tables"],
                )

    def test_manual_restore_rejects_gzip_bomb_before_unbounded_expansion(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.sqlite"
            payload = gzip.compress(b"x" * 4096)
            with patch.object(remote_backup, "MAX_SQLITE_BYTES", 64):
                with self.assertRaisesRegex(ValueError, "safety limit"):
                    remote_backup.restore_sqlite_backup_bytes(payload, target)
            self.assertFalse(target.exists())

    def test_backup_packs_retained_cards_without_touching_live_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "legacy.sqlite"
            target = Path(tmp) / "restore.sqlite"
            ledger = ScanLedger(source)
            card = {"fixture_id": "match-1", "details": "Домашние матчи " * 40_000}
            ledger.record_run("scan-1", metadata={
                "scan_started_at": "2026-12-01T10:00:00Z",
                "scan_completed_at": "2026-12-01T10:05:00Z", "horizon_days": 1,
            }, cards=[card])
            self.assertGreater(source.stat().st_size, 256 * 1024)
            with patch.object(remote_backup, "MAX_SQLITE_BYTES", 256 * 1024):
                payload = remote_backup.create_sqlite_backup_bytes(source)
                restored = remote_backup.restore_sqlite_backup_bytes(payload, target)
            self.assertEqual(restored["tables"]["scan_run_cards"], 1)
            self.assertEqual(ScanLedger(target).cards_for_run("scan-1"), ledger.cards_for_run("scan-1"))
            self.assertGreater(source.stat().st_size, 256 * 1024)

    def test_backup_packs_scan_decisions_and_restores_every_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "live.sqlite"
            target = Path(tmp) / "restored.sqlite"
            ledger = ScanLedger(source)
            ledger.record_run("scan-1", metadata={
                "scan_started_at": "2026-12-01T10:00:00Z",
                "scan_completed_at": "2026-12-01T10:05:00Z", "horizon_days": 1,
            }, cards=[{"fixture_id": "match-1"}])
            gates = [{"gate": "verified prematch line", "message": "Данные источника " * 40_000}]
            with closing(sqlite3.connect(source)) as conn, conn:
                conn.execute(
                    """INSERT OR REPLACE INTO scan_run_decisions
                    (scan_run_id,fixture_id,market_family,status,gates_json)
                    VALUES ('scan-1','match-1','winner','forecast',?)""",
                    (json.dumps(gates, ensure_ascii=False),),
                )
            with patch.object(remote_backup, "MAX_SQLITE_BYTES", 256 * 1024):
                payload = remote_backup.create_sqlite_backup_bytes(source)
                remote_backup.restore_sqlite_backup_bytes(payload, target)
            restored_decisions = ScanLedger(target).decisions("scan-1")
            self.assertEqual(restored_decisions, ledger.decisions("scan-1"))
            self.assertEqual(next(row["gates"] for row in restored_decisions if row["market_family"] == "winner"), gates)
            self.assertGreater(source.stat().st_size, 256 * 1024)

    def test_backup_packs_dashboard_state_and_preserves_its_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "live.sqlite"
            target = Path(tmp) / "restored.sqlite"
            data = {"cards": ["Состав " * 70_000], "bank": 10000, "bets": []}
            with closing(sqlite3.connect(source)) as conn, conn:
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.executemany("INSERT INTO meta VALUES (?, ?)", [
                    ("app_state_json", json.dumps(data, ensure_ascii=False)),
                    ("app_state_updated_at_ns", "100"),
                ])
            with patch.object(remote_backup, "MAX_SQLITE_BYTES", 256 * 1024):
                payload = remote_backup.create_sqlite_backup_bytes(source)
                remote_backup.restore_sqlite_backup_bytes(payload, target)
            remote_backup._assert_app_state_does_not_regress(source.read_bytes(), target.read_bytes())
            remote_backup._assert_app_state_present(target.read_bytes())
            with closing(sqlite3.connect(target)) as conn, conn:
                self.assertEqual(sqlite_store._load_app_state(conn), {"updated_at_ns": 100, "data": data})
            self.assertGreater(source.stat().st_size, 256 * 1024)

    def test_backup_preserves_imported_dataset_hash_and_supports_merging_after_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "live.sqlite"
            target = Path(tmp) / "restored.sqlite"
            name = "historical_context_rows"
            row = {"fixture_id": "test", "observed_at": "2026-11-30T12:00:00Z", "notes": "Снимок " * 80_000}
            user_datasets.save_user_dataset(name, [row], db_path=str(source))
            with patch.object(remote_backup, "MAX_SQLITE_BYTES", 256 * 1024):
                payload = remote_backup.create_sqlite_backup_bytes(source)
                remote_backup.restore_sqlite_backup_bytes(payload, target)
            self.assertEqual(user_datasets.load_user_dataset(name, db_path=str(target)), [row])
            row_with_result = dict(row, result="H")
            user_datasets.merge_user_dataset(name, [row_with_result], db_path=str(target))
            self.assertEqual(user_datasets.load_user_dataset(name, db_path=str(target)), [row_with_result])
            self.assertEqual(user_datasets.load_user_dataset(name, db_path=str(source)), [row])

    def test_manual_restore_rejects_truncated_or_trailing_gzip_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "target.sqlite"
            valid = gzip.compress(b"not a sqlite database")
            for payload in (valid[:-4], valid + b"trailing"):
                with self.subTest(payload_length=len(payload)):
                    with self.assertRaises(ValueError):
                        remote_backup.restore_sqlite_backup_bytes(payload, target)
            self.assertFalse(target.exists())

    def test_manual_restore_refuses_to_overwrite_nonempty_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.sqlite"
            target = Path(tmp) / "target.sqlite"
            self._database(source, "backup")
            self._database(target, "live")

            payload = remote_backup.create_sqlite_backup_bytes(source)
            with self.assertRaises(FileExistsError):
                remote_backup.restore_sqlite_backup_bytes(payload, target)

            with closing(sqlite3.connect(target)) as conn, conn:
                value = conn.execute("SELECT value FROM sample").fetchone()[0]
            self.assertEqual(value, "live")

    def test_remote_backup_requires_a_valid_durable_app_state_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.sqlite"
            with closing(sqlite3.connect(missing)) as conn, conn:
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.execute("INSERT INTO meta(key,value) VALUES ('initial_bank','10000')")
            with self.assertRaisesRegex(ValueError, "state is missing"):
                remote_backup._assert_app_state_present(missing.read_bytes())

            malformed = Path(tmp) / "malformed.sqlite"
            with closing(sqlite3.connect(malformed)) as conn, conn:
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.executemany(
                    "INSERT INTO meta(key,value) VALUES (?,?)",
                    [
                        ("app_state_updated_at_ns", "123"),
                        ("app_state_json", "{not-json"),
                    ],
                )
            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                remote_backup._assert_app_state_present(malformed.read_bytes())

            valid = Path(tmp) / "valid.sqlite"
            with closing(sqlite3.connect(valid)) as conn, conn:
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.executemany(
                    "INSERT INTO meta(key,value) VALUES (?,?)",
                    [
                        ("app_state_updated_at_ns", "124"),
                        ("app_state_json", '{"bank":10000,"bets":[]}'),
                    ],
                )
            remote_backup._assert_app_state_present(valid.read_bytes())

    def test_stale_app_state_cannot_replace_a_newer_remote_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            older = Path(tmp) / "older.sqlite"
            newer = Path(tmp) / "newer.sqlite"
            for path, stamp, payload in (
                (older, 100, '{"bank":9000}'),
                (newer, 200, '{"bank":8000}'),
            ):
                with closing(sqlite3.connect(path)) as conn, conn:
                    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                    conn.executemany(
                        "INSERT INTO meta(key,value) VALUES (?,?)",
                        [
                            ("app_state_updated_at_ns", str(stamp)),
                            ("app_state_json", payload),
                        ],
                    )
            with self.assertRaisesRegex(ValueError, "older"):
                remote_backup._assert_app_state_does_not_regress(
                    newer.read_bytes(), older.read_bytes(),
                )
            remote_backup._assert_app_state_does_not_regress(
                older.read_bytes(), newer.read_bytes(),
            )

    def test_same_app_state_timestamp_with_different_payload_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for index, payload in enumerate(('{"bank":1}', '{"bank":2}')):
                path = Path(tmp) / f"snapshot-{index}.sqlite"
                with closing(sqlite3.connect(path)) as conn, conn:
                    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                    conn.executemany(
                        "INSERT INTO meta(key,value) VALUES (?,?)",
                        [
                            ("app_state_updated_at_ns", "500"),
                            ("app_state_json", payload),
                        ],
                    )
                paths.append(path)
            with self.assertRaisesRegex(ValueError, "same version"):
                remote_backup._assert_app_state_does_not_regress(
                    paths[0].read_bytes(), paths[1].read_bytes(),
                )

    def test_empty_local_database_is_recognized_as_safe_restore_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.sqlite"
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute("CREATE TABLE sample (value TEXT)")
            self.assertFalse(remote_backup._database_has_user_rows(path))

    def test_existing_user_rows_are_never_replaced_by_automatic_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "live.sqlite"
            self._database(path, "keep-me")
            with patch.object(
                remote_backup, "_credentials",
                return_value=("gist-id", "token", "unused"),
            ), patch.object(
                remote_backup, "_get_gist",
                side_effect=AssertionError("remote Gist must not be read"),
            ):
                result = remote_backup.restore_database_if_empty(path)
            self.assertEqual(result["state"], "local_data_present")
            with closing(sqlite3.connect(path)) as conn, conn:
                value = conn.execute("SELECT value FROM sample").fetchone()[0]
            self.assertEqual(value, "keep-me")

    def test_remote_backup_requires_only_the_github_token(self):
        with patch.object(
            remote_backup, "_credentials", return_value=("", "", ""),
        ):
            result = remote_backup.backup_database_to_gist()
        self.assertFalse(result["ok"])
        self.assertEqual(result["state"], "not_configured")
        self.assertIn("GITHUB_TOKEN", result["message"])

    def test_single_github_token_derives_a_stable_fernet_key(self):
        fake_token = "github-pat-for-unit-test"
        with patch.object(
            remote_backup, "_secret",
            side_effect=lambda name: fake_token if name == "GITHUB_TOKEN" else "",
        ):
            first = remote_backup._credentials()
            second = remote_backup._credentials()

        self.assertEqual(first[0], "")
        self.assertEqual(first[1], fake_token)
        self.assertTrue(first[2])
        self.assertEqual(first[2], second[2])
        remote_backup._fernet(first[2])

    def test_managed_gist_discovery_selects_only_the_matching_secret_gist(self):
        managed = {
            "id": "managed-id",
            "description": remote_backup.MANAGED_GIST_DESCRIPTION,
            "public": False,
            "files": {remote_backup.MANAGED_GIST_MARKER: {}},
        }
        public_copy = {**managed, "id": "public-id", "public": True}
        unrelated = {**managed, "id": "other-id", "description": "unrelated"}
        with patch("storage.remote_backup.requests.get") as get:
            response = get.return_value
            response.status_code = 200
            response.json.return_value = [public_copy, unrelated, managed]
            result = remote_backup._find_managed_gist("token")

        self.assertEqual(result["id"], "managed-id")
        self.assertEqual(get.call_args.kwargs["params"], {"per_page": 100, "page": 1})

    def test_app_creates_a_non_public_managed_gist_automatically(self):
        with patch("storage.remote_backup.requests.post") as post:
            response = post.return_value
            response.status_code = 201
            response.json.return_value = {"id": "new-gist-id", "public": False}
            result = remote_backup._create_managed_gist("token")

        self.assertEqual(result, "new-gist-id")
        payload = post.call_args.kwargs["json"]
        self.assertFalse(payload["public"])
        self.assertIn(remote_backup.MANAGED_GIST_MARKER, payload["files"])

    def test_new_local_snapshot_cannot_shrink_verified_remote_tables(self):
        with self.assertRaisesRegex(ValueError, "fewer rows"):
            remote_backup._assert_backup_does_not_regress(
                {"forecasts": 14, "market_forecasts": 8, "bets": 3},
                {"forecasts": 0, "market_forecasts": 0, "bets": 3},
            )

    def test_new_local_snapshot_may_add_rows_without_regressing_existing_tables(self):
        remote_backup._assert_backup_does_not_regress(
            {"forecasts": 14, "market_forecasts": 8},
            {"forecasts": 15, "market_forecasts": 8, "bank_history": 4},
        )


    def test_remote_restore_rejects_authenticated_gzip_bomb_with_bounded_output(self):
        from cryptography.fernet import Fernet

        key = Fernet.generate_key().decode("ascii")
        compressed = gzip.compress(b"x" * 4096)
        encrypted = Fernet(key.encode("ascii")).encrypt(compressed)
        manifest = {
            "format": "neuro-sqlite-fernet-chunks-v1",
            "parts": 1,
            # Deliberately falsified to fit the configured test limit.
            "raw_bytes": 64,
            "encrypted_bytes": len(encrypted),
            "encrypted_sha256": __import__("hashlib").sha256(encrypted).hexdigest(),
        }
        gist = {
            "files": {
                remote_backup.MANIFEST_NAME: {"content": __import__("json").dumps(manifest)},
                f"{remote_backup.PART_PREFIX}000.txt": {"content": encrypted.decode("ascii")},
            }
        }
        with patch.object(remote_backup, "MAX_SQLITE_BYTES", 64):
            with self.assertRaisesRegex(ValueError, "safety limit"):
                remote_backup._decode_remote_snapshot(gist, "test-token", key)

    def test_remote_restore_rejects_oversized_encrypted_gist_part(self):
        key = remote_backup.generate_backup_key()
        encrypted = b"x" * (remote_backup.PART_BYTES + 1)
        manifest = {
            "format": "neuro-sqlite-fernet-chunks-v1",
            "parts": 1,
            "raw_bytes": 1,
            "encrypted_bytes": len(encrypted),
            "encrypted_sha256": __import__("hashlib").sha256(encrypted).hexdigest(),
        }
        gist = {
            "files": {
                remote_backup.MANIFEST_NAME: {"content": __import__("json").dumps(manifest)},
                f"{remote_backup.PART_PREFIX}000.txt": {"content": encrypted.decode("ascii")},
            }
        }
        with self.assertRaisesRegex(ValueError, "part exceeds"):
            remote_backup._decode_remote_snapshot(gist, "test-token", key)

    def test_remote_backup_round_trip_accepts_parts_over_legacy_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "database.sqlite"
            with closing(sqlite3.connect(path)) as conn, conn:
                conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
                conn.executemany("INSERT INTO meta VALUES (?, ?)", [
                    ("app_state_updated_at_ns", "100"), ("app_state_json", '{"bank":10000}'),
                ])
                conn.execute("CREATE TABLE snapshots (payload BLOB)")
                conn.execute("INSERT INTO snapshots VALUES (?)", (random.Random(42).randbytes(500_000),))
            key = remote_backup.generate_backup_key()
            sent_files = {}
            with patch.object(remote_backup, "_credentials", return_value=("private-id", "token", key)), \
                    patch.object(remote_backup, "_get_gist", return_value={"files": {}, "public": False}), \
                    patch("storage.remote_backup.requests.patch") as upload:
                def verify_upload(_url, **kwargs):
                    response = upload.return_value
                    sent_files.update(json.load(kwargs["data"])["files"])
                    response.__enter__.return_value = response
                    response.status_code = 200
                    response.json.return_value = {"public": False, "files": sent_files}
                    return response

                upload.side_effect = verify_upload
                result = remote_backup.backup_database_to_gist(path)
            self.assertTrue(result["ok"], result["message"])
            self.assertEqual(result["parts"], 1)
            part = sent_files[f"{remote_backup.PART_PREFIX}000.txt"]["content"]
            self.assertGreater(len(part), 400_000)
            self.assertLessEqual(len(part), remote_backup.PART_BYTES)
            # An older v1 reader uses complete gzip/Fernet bytes and still restores our output.
            manifest = json.loads(sent_files[remote_backup.MANIFEST_NAME]["content"])
            encrypted = "".join(sent_files[f"{remote_backup.PART_PREFIX}{i:03d}.txt"]["content"] for i in range(manifest["parts"])).encode("ascii")
            raw = gzip.decompress(remote_backup._fernet(key).decrypt(encrypted))
            self.assertEqual(hashlib.sha256(raw).hexdigest(), manifest["raw_sha256"])
            self.assertEqual(raw, remote_backup._snapshot_sqlite(path))

    def test_manual_check_distinguishes_durable_old_copy_from_current_state(self):
        import hashlib
        from ui.backup_status import backup_label

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.sqlite"
            self._database(path)
            raw = remote_backup._snapshot_sqlite(path)
            key = remote_backup.generate_backup_key()
            gist = self._legacy_gist(raw, key)
            with patch.object(remote_backup, "_credentials", return_value=("id", "token", key)), \
                    patch.object(remote_backup, "_get_gist", return_value=gist), \
                    patch.object(remote_backup, "_decode_remote_snapshot", side_effect=AssertionError("heap image used")), \
                    patch.object(remote_backup.requests, "patch") as upload:
                self.assertTrue(remote_backup.remote_backup_status(path)["ok"])
                self._database(path, "new result")
                old = remote_backup.remote_backup_status(path)
                self.assertFalse(old["ok"])
                self.assertEqual(old["state"], "local_different")
                self.assertIn("отличия", backup_label(old))
                upload.assert_not_called()
        warning = backup_label({"state": "backup_error", "message": "HTTP 403 private-value"})
        self.assertIn("Gists", warning)
        self.assertNotIn("private-value", warning)

    def test_secret_gist_visibility_is_required(self):
        with patch("storage.remote_backup.requests.get") as get:
            response = get.return_value
            response.status_code = 200
            response.json.return_value = {"public": True, "files": {}}
            with self.assertRaises(PermissionError):
                remote_backup._get_gist("gist-id", "token")


if __name__ == "__main__":
    unittest.main()
