"""Tests for editing saved history rows."""

import copy
import operator
import time
from datetime import datetime, timedelta, timezone
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
from google.api_core.exceptions import NotFound
from google.cloud.firestore_v1 import _helpers
from google.cloud.firestore_v1.field_path import FieldPath
from pydantic import ValidationError

from huckleberry_api import HuckleberryAPI
from huckleberry_api.firebase_types import FirebaseBottleFeedIntervalData, FirebaseSleepDetails, to_firebase_dict

CHILD = "child"
DAY = datetime(2026, 1, 1, tzinfo=timezone.utc)
T0 = DAY.timestamp()
OPS = {">=": operator.ge, ">": operator.gt, "<": operator.lt, "<=": operator.le, "==": operator.eq}


class FakeFirestore:
    """Documents keyed by path; updates go through the real client's write builder."""

    def __init__(self) -> None:
        self.docs: dict[str, dict] = {}
        self.fail_commit = False

    def collection(self, name: str) -> "FakeCollection":
        return FakeCollection(self, name)

    def batch(self) -> "FakeBatch":
        return FakeBatch(self)


class FakeSnapshot:
    def __init__(self, doc_id: str, data: dict | None) -> None:
        self.id = doc_id
        self.exists = data is not None
        self._data = copy.deepcopy(data)

    def to_dict(self) -> dict | None:
        return self._data


class FakeDocument:
    def __init__(self, db: FakeFirestore, path: str) -> None:
        self._db = db
        self.path = path

    def collection(self, name: str) -> "FakeCollection":
        return FakeCollection(self._db, f"{self.path}/{name}")

    async def get(self, **_kwargs) -> FakeSnapshot:
        return FakeSnapshot(self.path.rsplit("/", 1)[1], self._db.docs.get(self.path))


class FakeCollection:
    def __init__(self, db: FakeFirestore, path: str, filters: tuple = ()) -> None:
        self._db = db
        self.path = path
        self._filters = filters

    def document(self, doc_id: str) -> FakeDocument:
        return FakeDocument(self._db, f"{self.path}/{doc_id}")

    def where(self, *, filter) -> "FakeCollection":
        return FakeCollection(self._db, self.path, (*self._filters, filter))

    def order_by(self, _field: str) -> "FakeCollection":
        return self

    async def stream(self):
        for path, data in list(self._db.docs.items()):
            parent, _, doc_id = path.rpartition("/")
            if parent == self.path and all(
                f.field_path in data and OPS[f.op_string](data[f.field_path], f.value) for f in self._filters
            ):
                yield FakeSnapshot(doc_id, data)


class FakeBatch:
    def __init__(self, db: FakeFirestore) -> None:
        self._db = db
        self._updates: list[tuple[str, dict]] = []

    def update(self, ref: FakeDocument, data: dict) -> None:
        self._updates.append((ref.path, data))

    async def commit(self) -> None:
        if self._db.fail_commit:
            raise RuntimeError("commit failed")
        docs = copy.deepcopy(self._db.docs)
        for path, data in self._updates:
            if path not in docs:
                raise NotFound(path)
            [write] = _helpers.pbs_for_update(f"projects/p/databases/d/documents/{path}", data, None)
            fields = _helpers.decode_dict(write.update.fields, None)
            for mask in write.update_mask.field_paths:
                *parents, leaf = FieldPath.from_api_repr(mask).parts
                source = cast(dict[str, Any], fields)
                target = docs[path]
                for part in parents:
                    source = source.get(part, {})
                    if not isinstance(target.get(part), dict):
                        target[part] = {}
                    target = target[part]
                if leaf in source:
                    target[leaf] = source[leaf]
                else:
                    target.pop(leaf, None)
        self._db.docs = docs


@pytest.fixture
def db() -> FakeFirestore:
    return FakeFirestore()


@pytest.fixture
def fake_api(websession, monkeypatch, db) -> HuckleberryAPI:
    api = HuckleberryAPI(email="test", password="test", timezone="UTC", websession=websession)
    monkeypatch.setattr(api, "_get_firestore_client", AsyncMock(return_value=db))
    return api


def bottle(start: float, amount: float = 100.0, **extra) -> dict:
    return {
        "mode": "bottle",
        "start": start,
        "bottleType": "Formula",
        "amount": amount,
        "units": "ml",
        "offset": 0.0,
        "lastUpdated": start,
        **extra,
    }


def last_bottle(start: float, amount: float = 100.0) -> dict:
    return {
        "mode": "bottle",
        "start": start,
        "bottleType": "Formula",
        "bottleAmount": amount,
        "bottleUnits": "ml",
        "offset": 0.0,
    }


def seed_bottles(db: FakeFirestore, *rows: dict) -> None:
    for index, row in enumerate(rows):
        db.docs[f"feed/{CHILD}/intervals/b{index}"] = row
    latest = max(rows, key=lambda row: row["start"])
    db.docs[f"feed/{CHILD}"] = {
        "prefs": {"lastBottle": last_bottle(latest["start"], latest["amount"]), "bottleAmount": 1.0}
    }


async def feeds(api: HuckleberryAPI) -> dict:
    rows = await api.list_feed_intervals(CHILD, DAY - timedelta(days=1), DAY + timedelta(days=1))
    return {row.entry_id: row for row in rows}


async def test_entry_id_is_set_by_list_methods_and_never_serialized(fake_api, db) -> None:
    seed_bottles(db, bottle(T0))
    db.docs[f"feed/{CHILD}/intervals/batch"] = {"multi": True, "data": {"k": bottle(T0 + 60)}}

    rows = await feeds(fake_api)

    assert set(rows) == {"b0", "batch/k"}
    assert all("entry_id" not in to_firebase_dict(row) for row in rows.values())


async def test_writes_only_changed_fields_and_refreshes_latest_summary(fake_api, db) -> None:
    seed_bottles(db, bottle(T0 - 60), bottle(T0, notes="old", futureField="kept"))
    row = (await feeds(fake_api))["b1"]
    row.amount = 150.0
    row.notes = None

    saved = await fake_api.update_entry(CHILD, row)

    stored = db.docs[f"feed/{CHILD}/intervals/b1"]
    assert stored["amount"] == saved.amount == 150.0
    assert "notes" not in stored
    assert stored["futureField"] == "kept"
    assert stored["lastUpdated"] == saved.lastUpdated > T0
    assert saved.entry_id == "b1"
    prefs = db.docs[f"feed/{CHILD}"]["prefs"]
    assert prefs["lastBottle"] == last_bottle(T0, 150.0)
    assert prefs["bottleAmount"] == 1.0
    assert prefs["local_timestamp"] == saved.lastUpdated


async def test_older_row_leaves_summary_alone(fake_api, db) -> None:
    seed_bottles(db, bottle(T0 - 60), bottle(T0))
    root = copy.deepcopy(db.docs[f"feed/{CHILD}"])
    row = (await feeds(fake_api))["b0"]
    row.amount = 150.0

    await fake_api.update_entry(CHILD, row)

    assert db.docs[f"feed/{CHILD}/intervals/b0"]["amount"] == 150.0
    assert db.docs[f"feed/{CHILD}"] == root


@pytest.mark.parametrize(
    ("entry_id", "new_start", "expected"),
    [
        ("b2", T0 - 90, last_bottle(T0 - 60, 2.0)),  # falls behind another row
        ("b2", T0 - 30, last_bottle(T0 - 30, 3.0)),  # moves back but stays latest
        ("b0", T0 + 30, last_bottle(T0 + 30, 1.0)),  # becomes the latest
    ],
)
async def test_moving_a_row_updates_which_one_is_latest(fake_api, db, entry_id, new_start, expected) -> None:
    seed_bottles(db, bottle(T0 - 120, 1.0), bottle(T0 - 60, 2.0), bottle(T0, 3.0))
    # Neither another kind of feed nor an unreadable row may be picked as the latest bottle
    db.docs[f"feed/{CHILD}/intervals/nursing"] = {"mode": "breast", "start": T0 - 10, "lastSide": "left", "offset": 0.0}
    db.docs[f"feed/{CHILD}/intervals/unreadable"] = bottle(T0 - 5, bottleType="Juice")
    # The list methods stop at the unreadable row, so read around it
    rows = await fake_api.list_feed_intervals(CHILD, DAY - timedelta(days=1), DAY - timedelta(seconds=6))
    rows += await fake_api.list_feed_intervals(CHILD, DAY, DAY + timedelta(days=1))
    row = next(row for row in rows if row.entry_id == entry_id)
    row.start = new_start

    await fake_api.update_entry(CHILD, row)

    assert db.docs[f"feed/{CHILD}"]["prefs"]["lastBottle"] == expected


async def test_batched_row_is_updated_in_place(fake_api, db) -> None:
    db.docs[f"feed/{CHILD}/intervals/batch"] = {
        "multi": True,
        "data": {"1767-a.b": bottle(T0), "other": bottle(T0 - 60)},
    }
    row = (await feeds(fake_api))["batch/1767-a.b"]
    row.amount = 150.0

    await fake_api.update_entry(CHILD, row)

    stored = db.docs[f"feed/{CHILD}/intervals/batch"]
    assert stored["data"]["1767-a.b"]["amount"] == 150.0
    assert stored["data"]["other"] == bottle(T0 - 60)
    assert stored["multi"] is True and stored["lastUpdated"] > T0


async def test_nested_details_keep_undeclared_fields(fake_api, db) -> None:
    path = f"sleep/{CHILD}/intervals/s0"
    db.docs[path] = {"start": T0, "duration": 600.0, "offset": 0.0, "details": {"notes": "a", "futureField": 1}}
    db.docs[f"sleep/{CHILD}"] = {"prefs": {"lastSleep": {"start": T0, "duration": 600.0, "offset": 0.0}}}
    [row] = await fake_api.list_sleep_intervals(CHILD, DAY, DAY + timedelta(days=1))
    row.duration = 900.0
    row.details = FirebaseSleepDetails(notes="b")

    await fake_api.update_entry(CHILD, row)

    assert db.docs[path]["details"] == {"notes": "b", "futureField": 1}
    assert db.docs[f"sleep/{CHILD}"]["prefs"]["lastSleep"]["duration"] == 900.0


async def test_nursing_updates_both_summaries(fake_api, db) -> None:
    db.docs[f"feed/{CHILD}/intervals/n0"] = {
        "mode": "breast",
        "start": T0,
        "lastSide": "left",
        "leftDuration": 300.0,
        "rightDuration": 0.0,
        "offset": 0.0,
    }
    db.docs[f"feed/{CHILD}"] = {"prefs": {"lastNursing": {"start": T0}, "lastSide": {"start": T0, "lastSide": "left"}}}
    row = (await feeds(fake_api))["n0"]
    row.rightDuration = 120.0
    row.lastSide = "right"

    await fake_api.update_entry(CHILD, row)

    prefs = db.docs[f"feed/{CHILD}"]["prefs"]
    assert prefs["lastNursing"]["duration"] == 420.0
    assert prefs["lastSide"] == {"start": T0, "lastSide": "right"}


@pytest.mark.parametrize("has_older_bath", [True, False])
async def test_changing_activity_mode_moves_the_summary(fake_api, db, has_older_bath) -> None:
    summary = {"start": T0, "offset": 0.0, "duration": 60.0}
    db.docs[f"activities/{CHILD}/intervals/a1"] = {"mode": "bath", **summary}
    if has_older_bath:
        db.docs[f"activities/{CHILD}/intervals/a0"] = {"mode": "bath", "start": T0 - 60, "offset": 0.0}
    db.docs[f"activities/{CHILD}"] = {"prefs": {"lastBath": summary}}
    [row] = await fake_api.list_activity_intervals(CHILD, DAY, DAY + timedelta(days=1))
    row.mode = "storyTime"

    await fake_api.update_entry(CHILD, row)

    prefs = db.docs[f"activities/{CHILD}"]["prefs"]
    assert prefs["lastStoryTime"] == summary
    assert prefs.get("lastBath") == ({"start": T0 - 60, "offset": 0.0} if has_older_bath else None)


async def test_diaper_and_pump_summaries(fake_api, db) -> None:
    db.docs[f"diaper/{CHILD}/intervals/d"] = {"mode": "pee", "start": T0, "offset": 0.0}
    db.docs[f"diaper/{CHILD}"] = {"prefs": {"lastDiaper": {"mode": "pee", "start": T0, "offset": 0.0}}}
    db.docs[f"pump/{CHILD}/intervals/p"] = {
        "entryMode": "total",
        "leftAmount": 1.0,
        "rightAmount": 1.0,
        "units": "oz",
        "start": T0,
        "offset": 0.0,
    }
    db.docs[f"pump/{CHILD}"] = {"prefs": {"lastPump": {"start": T0}}}
    [diaper] = await fake_api.list_diaper_intervals(CHILD, DAY, DAY + timedelta(days=1))
    [pump] = await fake_api.list_pump_intervals(CHILD, DAY, DAY + timedelta(days=1))
    diaper.mode = "both"
    pump.leftAmount = pump.rightAmount = 1.5

    await fake_api.update_entry(CHILD, diaper)
    await fake_api.update_entry(CHILD, pump)

    assert db.docs[f"diaper/{CHILD}"]["prefs"]["lastDiaper"]["mode"] == "both"
    assert db.docs[f"pump/{CHILD}"]["prefs"]["lastPump"]["rightAmount"] == 1.5


def dose(amount: float) -> dict:
    return {
        "mode": "medication",
        "start": T0,
        "offset": 0.0,
        "medication_id": "med",
        "medication_name": "Medicine",
        "amount": amount,
        "units": "ml",
        "notes": "",
    }


@pytest.mark.parametrize("is_latest", [True, False])
async def test_medicine_dose_updates_summary_and_last_take_only_when_latest(fake_api, db, is_latest) -> None:
    db.docs[f"health/{CHILD}/data/m1"] = dose(5.0)
    take = {"amount": 5.0, "reminderType": "at", "units": "ml"}
    db.docs[f"health/{CHILD}/types/med"] = {"name": "Medicine", "lastTake": take}
    # A different dose logged for the same minute is told apart by its _id
    db.docs[f"health/{CHILD}"] = {
        "prefs": {"lastMedication": {**dose(5.0), "_id": "m1" if is_latest else "m2", "type": "health"}}
    }
    [row] = await fake_api.list_health_entries(CHILD, DAY, DAY + timedelta(days=1))
    row.amount = 2.5

    saved = await fake_api.update_entry(CHILD, row)

    expected = 2.5 if is_latest else 5.0
    summary = db.docs[f"health/{CHILD}"]["prefs"]["lastMedication"]
    assert summary["amount"] == expected
    assert db.docs[f"health/{CHILD}/types/med"]["lastTake"] == {**take, "amount": expected}
    if is_latest:
        assert summary["_id"] == "m1" and summary["lastUpdated"] == saved.lastUpdated
        assert summary["multientry_key"] is None


async def test_batched_health_summary_names_its_batch(fake_api, db) -> None:
    growth = {"mode": "growth", "start": T0, "offset": 0.0, "weight": 5.0, "weightUnits": "kg"}
    db.docs[f"health/{CHILD}/data/batch"] = {"multi": True, "data": {"g": growth}}
    db.docs[f"health/{CHILD}"] = {
        "prefs": {"lastGrowthEntry": {**growth, "_id": "g", "type": "health", "multientry_key": "batch"}}
    }
    [row] = await fake_api.list_health_entries(CHILD, DAY, DAY + timedelta(days=1))
    row.weight = 5.5

    await fake_api.update_entry(CHILD, row)

    summary = (await fake_api.get_latest_growth(CHILD)) or pytest.fail("summary no longer validates")
    assert (summary.weight, summary.id_, summary.multientry_key) == (5.5, "g", "batch")


async def test_rejected_edits_write_nothing(fake_api, db) -> None:
    seed_bottles(db, bottle(T0))
    before = copy.deepcopy(db.docs)
    row = (await feeds(fake_api))["b0"]

    for field, value, error in (
        ("units", "cups", ValidationError),
        ("amount", -1.0, ValueError),
        ("amount", float("nan"), ValueError),
        ("entry_id", None, ValueError),
        ("entry_id", "missing", ValueError),
    ):
        bad = row.model_copy(update={field: value})
        with pytest.raises(error):
            await fake_api.update_entry(CHILD, bad)
    await fake_api.update_entry(CHILD, row)  # unchanged

    assert db.docs == before


async def test_failed_commit_propagates(fake_api, db) -> None:
    seed_bottles(db, bottle(T0))
    row = (await feeds(fake_api))["b0"]
    row.amount = 150.0
    db.fail_commit = True

    with pytest.raises(RuntimeError, match="commit failed"):
        await fake_api.update_entry(CHILD, row)


async def test_live_bottle_edit_round_trip(api: HuckleberryAPI, child_uid: str) -> None:
    """Integration: Firebase accepts an edit to an existing row (requires credentials)."""
    start = datetime.fromtimestamp(time.time(), timezone.utc)
    window = (start - timedelta(seconds=1), start + timedelta(seconds=1))
    await api.log_bottle(child_uid, start_time=start, amount=100.0, units="ml", notes="update_entry test")
    row = next(
        row
        for row in await api.list_feed_intervals(child_uid, *window)
        if isinstance(row, FirebaseBottleFeedIntervalData) and row.notes == "update_entry test"
    )
    row.amount = 120.0

    await api.update_entry(child_uid, row)

    saved = {row.entry_id: row for row in await api.list_feed_intervals(child_uid, *window)}[row.entry_id]
    assert isinstance(saved, FirebaseBottleFeedIntervalData) and saved.amount == 120.0
    root = (await (await api._get_firestore_client()).collection("feed").document(child_uid).get()).to_dict() or {}
    assert root["prefs"]["lastBottle"]["bottleAmount"] == 120.0
