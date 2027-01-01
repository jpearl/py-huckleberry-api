"""Edits to saved history rows."""

from __future__ import annotations

import math
import time
from google.cloud.firestore import DELETE_FIELD
from google.cloud.firestore import AsyncCollectionReference
from google.cloud.firestore import AsyncDocumentReference
from google.cloud.firestore import FieldFilter
from google.cloud.firestore_v1.field_path import FieldPath
from pydantic import ValidationError
from ._activity import _ACTIVITY_LAST_FIELD_BY_MODE
from ._client import HuckleberryBase
from ._common import _LOGGER
from .firebase_types import FirebaseActivityIntervalData
from .firebase_types import FirebaseBottleFeedIntervalData
from .firebase_types import FirebaseBreastFeedIntervalData
from .firebase_types import FirebaseDiaperData
from .firebase_types import FirebaseGrowthData
from .firebase_types import FirebaseHistoryRow
from .firebase_types import FirebaseLastActivityData
from .firebase_types import FirebaseLastBottleData
from .firebase_types import FirebaseLastDiaperData
from .firebase_types import FirebaseLastGrowthData
from .firebase_types import FirebaseLastMedicationData
from .firebase_types import FirebaseLastNursingData
from .firebase_types import FirebaseLastPottyData
from .firebase_types import FirebaseLastPumpData
from .firebase_types import FirebaseLastSideData
from .firebase_types import FirebaseLastSleepData
from .firebase_types import FirebaseLastSolidData
from .firebase_types import FirebaseLastTemperatureData
from .firebase_types import FirebaseMedicationData
from .firebase_types import FirebaseMedicationTypeLastTake
from .firebase_types import FirebasePumpIntervalData
from .firebase_types import FirebaseSleepIntervalData
from .firebase_types import FirebaseSolidsFeedIntervalData
from .firebase_types import FirebaseTemperatureData
from .firebase_types import to_firebase_dict


# Row model -> (root collection, history subcollection)
_LOCATIONS: dict[type[FirebaseHistoryRow], tuple[str, str]] = {
    FirebaseSleepIntervalData: ("sleep", "intervals"),
    FirebaseBreastFeedIntervalData: ("feed", "intervals"),
    FirebaseBottleFeedIntervalData: ("feed", "intervals"),
    FirebaseSolidsFeedIntervalData: ("feed", "intervals"),
    FirebaseDiaperData: ("diaper", "intervals"),
    FirebasePumpIntervalData: ("pump", "intervals"),
    FirebaseActivityIntervalData: ("activities", "intervals"),
    FirebaseGrowthData: ("health", "data"),
    FirebaseMedicationData: ("health", "data"),
    FirebaseTemperatureData: ("health", "data"),
}

# Float round-off allowed when matching a row to its prefs.last* summary by start time
_SAME_START = 0.001


def _diff(old: dict, new: dict, prefix: tuple[str, ...] = ()) -> dict[tuple[str, ...], object]:
    """Return {field path: new value} turning ``old`` into ``new``, leaf by leaf."""
    changes: dict[tuple[str, ...], object] = {}
    for key in old.keys() | new.keys():
        path = (*prefix, key)
        if key not in new:
            changes[path] = DELETE_FIELD
        elif isinstance(old.get(key), dict) and isinstance(new[key], dict):
            changes.update(_diff(old[key], new[key], path))
        elif key not in old or old[key] != new[key]:
            changes[path] = new[key]
    return changes


def _check_numbers(payload: dict[str, object]) -> None:
    """Reject values the log methods would also refuse."""
    for name, value in payload.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value) or (value < 0 and name not in ("offset", "end_offset")):
                raise ValueError(f"{name} must be a non-negative finite number")


def _summaries(row: FirebaseHistoryRow, now: float) -> dict[str, dict[str, object]]:
    """Return the ``prefs.last*`` values ``row`` has when it is the latest of its kind."""
    data = to_firebase_dict(row)
    if isinstance(row, FirebaseSleepIntervalData):
        return {"lastSleep": to_firebase_dict(FirebaseLastSleepData.model_validate(data))}
    if isinstance(row, FirebaseBreastFeedIntervalData):
        data["duration"] = (row.leftDuration or 0) + (row.rightDuration or 0)
        return {
            "lastNursing": to_firebase_dict(FirebaseLastNursingData.model_validate(data)),
            "lastSide": to_firebase_dict(FirebaseLastSideData.model_validate(data)),
        }
    if isinstance(row, FirebaseBottleFeedIntervalData):
        data.update(bottleAmount=row.amount, bottleUnits=row.units)
        return {"lastBottle": to_firebase_dict(FirebaseLastBottleData.model_validate(data))}
    if isinstance(row, FirebaseSolidsFeedIntervalData):
        return {"lastSolid": to_firebase_dict(FirebaseLastSolidData.model_validate(data))}
    if isinstance(row, FirebaseDiaperData):
        if row.isPotty:
            return {"lastPotty": to_firebase_dict(FirebaseLastPottyData.model_validate(data))}
        return {"lastDiaper": to_firebase_dict(FirebaseLastDiaperData.model_validate(data))}
    if isinstance(row, FirebasePumpIntervalData):
        return {"lastPump": to_firebase_dict(FirebaseLastPumpData.model_validate(data))}
    if isinstance(row, FirebaseActivityIntervalData):
        summary = FirebaseLastActivityData.model_validate(data)
        return {_ACTIVITY_LAST_FIELD_BY_MODE[row.mode]: to_firebase_dict(summary)}

    # Health summaries also name the row they describe
    document_id, _, key = (row.entry_id or "").partition("/")
    data.update(_id=key or document_id, type="health", multientry_key=document_id if key else None)
    data.setdefault("lastUpdated", now)
    if isinstance(row, FirebaseGrowthData):
        field, last = "lastGrowthEntry", FirebaseLastGrowthData.model_validate({**data, "isNight": False})
    elif isinstance(row, FirebaseMedicationData):
        field, last = "lastMedication", FirebaseLastMedicationData.model_validate({**data, "isNight": False})
    else:
        field, last = "lastTemperature", FirebaseLastTemperatureData.model_validate(data)
    return {field: {**to_firebase_dict(last), "multientry_key": last.multientry_key}}


class EditMixin(HuckleberryBase):
    """Changes to existing history rows."""

    async def update_entry[Row: FirebaseHistoryRow](self, child_uid: str, entry: Row) -> Row:
        """Save changes made to a history row.

        Fetch the row with one of the ``list_*`` history methods, change its fields, then
        pass it here. Fields set to ``None`` are removed. Only fields that differ from the
        stored row are written, so stored fields the models do not declare are kept.

        When the row is, was, or becomes the latest of its kind, the matching
        ``prefs.last*`` summary is updated in the same atomic write.

        Args:
            child_uid: Child unique identifier.
            entry: A row from a ``list_*`` method, with ``entry_id`` set.

        Returns:
            The saved row.

        Raises:
            ValueError: If the row has no ``entry_id``, no longer exists, or is invalid.
        """
        row_type = type(entry)
        if row_type not in _LOCATIONS:
            raise ValueError(f"{row_type.__name__} is not an editable history row")
        if not entry.entry_id:
            raise ValueError("entry has no entry_id; pass a row returned by a list_* history method")
        collection, subcollection = _LOCATIONS[row_type]
        document_id, _, key = entry.entry_id.partition("/")

        # Assignments are not validated by the models, so validate the edited row as a whole
        payload = to_firebase_dict(row_type.model_validate(to_firebase_dict(entry)))
        _check_numbers(payload)

        client = await self._get_firestore_client()
        root_ref = client.collection(collection).document(child_uid)
        rows_ref = root_ref.collection(subcollection)
        row_ref = rows_ref.document(document_id)
        stored = (await row_ref.get()).to_dict() or {}
        if key:
            stored = (stored.get("data") or {}).get(key)
        if not stored or stored.get("multi"):
            raise ValueError(f"History row {entry.entry_id} no longer exists")
        before = row_type.model_validate(stored)
        before.entry_id = entry.entry_id

        now = time.time()
        old_payload = to_firebase_dict(before)
        # lastUpdated always reflects this write, never the caller's copy
        changes = _diff({**old_payload, "lastUpdated": None}, {**payload, "lastUpdated": None})
        if not changes:
            return before
        changes[("lastUpdated",)] = now
        after = row_type.model_validate({**payload, "lastUpdated": now})
        after.entry_id = entry.entry_id

        prefix = ("data", key) if key else ()
        row_update = {FieldPath(*prefix, *path).to_api_repr(): value for path, value in changes.items()}
        if key:
            row_update["lastUpdated"] = now

        root = (await root_ref.get()).to_dict()
        summaries: dict[str, object] = {}
        if root is not None:
            summaries = await self._changed_summaries(rows_ref, root.get("prefs") or {}, before, after, now)

        batch = client.batch()
        batch.update(row_ref, row_update)
        if summaries:
            batch.update(
                root_ref,
                {
                    **{f"prefs.{field}": value for field, value in summaries.items()},
                    "prefs.timestamp": {"seconds": now},
                    "prefs.local_timestamp": now,
                },
            )
        if isinstance(after, FirebaseMedicationData) and summaries == _summaries(after, now):
            await self._add_last_take_update(batch, root_ref, after)
        await batch.commit()

        _LOGGER.info("Updated %s entry %s (updated_last=%s)", collection, entry.entry_id, bool(summaries))
        return after

    async def _changed_summaries(
        self,
        rows_ref: AsyncCollectionReference,
        prefs: dict,
        before: FirebaseHistoryRow,
        after: FirebaseHistoryRow,
        now: float,
    ) -> dict[str, object]:
        """Return the ``prefs.last*`` fields that must change when ``before`` becomes ``after``."""
        old, new = _summaries(before, now), _summaries(after, now)
        document_id, _, key = (before.entry_id or "").partition("/")
        changes: dict[str, object] = {}
        for field in {**old, **new}:
            stored = prefs.get(field) or {}
            stored_start = stored.get("start")
            was_latest = (
                field in old
                and stored_start is not None
                and abs(stored_start - before.start) < _SAME_START
                and stored.get("_id") in (None, key or document_id)
            )
            if field not in new:
                # The row changed kind (activity mode, diaper/potty), so an older row takes over
                if was_latest:
                    replacement = await self._latest_summary(rows_ref, field, before, 0, before.start, now)
                    changes[field] = replacement or DELETE_FIELD
            elif was_latest and after.start < before.start:
                # Moved back in time, possibly behind another row
                replacement = await self._latest_summary(rows_ref, field, before, after.start, before.start, now)
                changes[field] = replacement or new[field]
            elif was_latest or (stored_start is not None and after.start > stored_start):
                changes[field] = new[field]
            elif stored_start is None and field not in old:
                # First row of this kind. A summary missing for the row's own kind is left
                # alone: this row is not necessarily the latest.
                changes[field] = new[field]
        return changes

    @staticmethod
    async def _latest_summary(
        rows_ref: AsyncCollectionReference,
        field: str,
        edited: FirebaseHistoryRow,
        after: float,
        until: float,
        now: float,
    ) -> dict[str, object] | None:
        """Return ``field`` built from the latest other row with ``after < start <= until``."""
        until += _SAME_START
        candidates: list[tuple[str, dict]] = []
        in_range = rows_ref.where(filter=FieldFilter("start", ">", after)).where(
            filter=FieldFilter("start", "<=", until)
        )
        async for doc in in_range.stream():
            candidates.append((doc.id, doc.to_dict() or {}))
        async for doc in rows_ref.where(filter=FieldFilter("multi", "==", True)).stream():
            rows = (doc.to_dict() or {}).get("data")
            if isinstance(rows, dict):
                candidates.extend((f"{doc.id}/{key}", row) for key, row in rows.items())

        siblings = [model for model, location in _LOCATIONS.items() if location == _LOCATIONS[type(edited)]]
        latest: dict[str, object] | None = None
        latest_start = after
        for entry_id, data in candidates:
            if entry_id == edited.entry_id:
                continue
            for model in siblings:
                try:
                    row = model.model_validate(data)
                except ValidationError:
                    continue  # another kind of row, or one these models cannot read
                row.entry_id = entry_id
                if latest_start < row.start <= until:
                    summary = _summaries(row, now).get(field)
                    if summary is not None:
                        latest, latest_start = summary, row.start
                break
        return latest

    @staticmethod
    async def _add_last_take_update(batch, root_ref: AsyncDocumentReference, dose: FirebaseMedicationData) -> None:
        """Keep the medicine type's ``lastTake`` in step with the latest dose, as log_medicine does."""
        type_ref = root_ref.collection("types").document(dose.medication_id)
        if not (await type_ref.get()).exists:
            return
        last_take = FirebaseMedicationTypeLastTake(amount=dose.amount or None, reminderType="at", units=dose.units)
        batch.update(type_ref, {"lastTake": to_firebase_dict(last_take)})
