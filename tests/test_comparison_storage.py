from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest

from video_compare_data.storage import RemoteStorage


class OperationalError(Exception):
    pass


def storage_with(*connections):
    storage = RemoteStorage.__new__(RemoteStorage)
    storage.mysql = SimpleNamespace(err=SimpleNamespace(OperationalError=OperationalError))
    storage.connect = Mock(side_effect=connections)
    return storage


def connection(has_report=False, failure=None):
    db = MagicMock()

    def execute(sql, params):
        if "FOR UPDATE" in sql:
            return Mock(fetchone=lambda: {"id": 1, "asset_id": 2, "has_report": has_report})
        if "FROM media_assets" in sql:
            return Mock(fetchone=lambda: {"id": 3})
        if failure and "INSERT INTO comparison_hits" in sql:
            raise failure
        return None

    db.execute.side_effect = execute
    return db


REPORT = {"hits": [{"query": {"start_s": 0, "end_s": 10}, "reference": {"start_s": 33, "end_s": 43},
                    "reference_video": {"id": "ref"}, "score": 89}]}


@pytest.mark.parametrize("has_report", [False, True])
def test_only_replace_existing_hits(has_report):
    db = connection(has_report)
    storage_with(db).save_comparison("job", REPORT)
    queries = [call.args[0] for call in db.execute.call_args_list]
    assert "FOR UPDATE" in queries[0]
    assert sum("DELETE FROM comparison_hits" in query for query in queries) == int(has_report)
    assert "INSERT INTO comparison_hits" in queries[-2]
    assert "UPDATE analysis_jobs" in queries[-1]


def test_deadlock_retries_entire_transaction_after_rollback():
    failed = connection(True, OperationalError(1213, "deadlock"))
    retry = connection(True)
    with patch("video_compare_data.storage.time.sleep") as sleep:
        storage_with(failed, retry).save_comparison("job", REPORT)
    sleep.assert_called_once()
    assert failed.__exit__.call_args.args[0] is OperationalError
    failed.close.assert_called_once()
    assert retry.execute.call_args_list[:-1] == failed.execute.call_args_list
    retry.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize(("code", "attempts"), [(1213, 3), (2006, 1)])
def test_retry_is_bounded_and_only_for_deadlocks(code, attempts):
    storage = storage_with(*(connection(failure=OperationalError(code, "error")) for _ in range(attempts)))
    with patch("video_compare_data.storage.time.sleep"), pytest.raises(OperationalError) as error:
        storage.save_comparison("job", REPORT)
    assert error.value.args[0] == code
    assert storage.connect.call_count == attempts
