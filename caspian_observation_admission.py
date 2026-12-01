"""Conservative intake checks for an independent, same-gauge annual test.

Passing these checks establishes data-format/provenance eligibility, NOT
measurement accuracy, hydrological transferability, or successful validation.
Metadata must be checked by a researcher against the original source.
"""
from __future__ import annotations

import calendar
import hashlib
import math
from pathlib import Path

import pandas as pd

from caspian_budget_integrity import period_frame, strict_sum


class IneligibleObservations(ValueError):
    """The source cannot enter the strict original-gauge validation."""


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def admit_annual_observations(rows, metadata, root, expected_station="6977100",
                              first_year=2011, last_year=2025):
    """Normalize eligible annual records, retaining missing-year information.

    Required metadata are intentionally strict. Unverified, digitized, different-
    gauge and provisional records remain useful separately labeled diagnostics,
    but must not masquerade as final observations at the original station.
    No downloading, fitting, gap filling, or file writing occurs here.
    """
    if first_year <= 2010 or last_year < first_year:
        raise IneligibleObservations("Independent test window must start after 2010")
    required = {
        "station_id": str(expected_station),
        "quantity": "river_discharge",
        "flow_definition": "actual_regulated",
        "year_definition": "calendar",
        "revision_status": "final",
        "identity_checked": True,
    }
    for key, value in required.items():
        found = metadata.get(key)
        if (isinstance(value, bool) and type(found) is not bool) or found != value:
            raise IneligibleObservations(f"Ineligible or unverified {key}: {found!r}")
    extraction = metadata.get("extraction")
    if extraction not in ("provider_numeric", "published_numeric_table"):
        raise IneligibleObservations("Original numeric data/table required, not digitization")
    if extraction == "published_numeric_table" and metadata.get("table_visually_checked") is not True:
        raise IneligibleObservations("A published table requires visual source verification")
    units = metadata.get("units")
    if units not in ("km3/year", "m3/s"):
        raise IneligibleObservations("Unsupported or unspecified units")
    aggregation = "time_weighted_annual_mean" if units == "m3/s" else "calendar_annual_volume"
    if metadata.get("aggregation") != aggregation:
        raise IneligibleObservations(f"Units require verified aggregation: {aggregation}")
    if not isinstance(metadata.get("source_url"), str) or not metadata["source_url"].startswith(("https://", "http://")):
        raise IneligibleObservations("Original source URL required")
    # Both numeric source and station/year-definition evidence must be archived.
    for key in ("data_evidence", "metadata_evidence"):
        evidence = metadata.get(key, {})
        name, expected = evidence.get("path"), evidence.get("sha256")
        if not name or not expected:
            raise IneligibleObservations(f"Missing archived {key} and checksum")
        base = Path(root).resolve()
        path = (base / name).resolve()
        if not path.is_relative_to(base) or not path.is_file() or file_sha256(path) != expected:
            raise IneligibleObservations(f"Missing or changed {key}")
    values = {}
    for row in rows:
        year_text = str(row.get("year", ""))
        if len(year_text) != 4 or not year_text.isascii() or not year_text.isdigit():
            raise IneligibleObservations("Year must be an explicit four-digit calendar year")
        year = int(year_text)
        if not first_year <= year <= last_year:
            raise IneligibleObservations("Record outside the declared post-2010 test window")
        if year in values:
            raise IneligibleObservations("Duplicate annual observations")
        if row.get("quality") != "observed":
            raise IneligibleObservations("Estimated/interpolated/unspecified-quality observation")
        try:
            value = float(row["value"])
        except (TypeError, ValueError, KeyError) as exc:
            raise IneligibleObservations("Missing/nonnumeric annual discharge") from exc
        if not math.isfinite(value) or value < 0:
            raise IneligibleObservations("Discharge must be finite and nonnegative")
        if units == "m3/s":
            value *= (366 if calendar.isleap(year) else 365) * 86400 / 1e9
        values[year] = value
    if not values:
        raise IneligibleObservations("No observations supplied")
    missing = sorted(set(range(first_year, last_year + 1)) - values.keys())
    return {
        "status": "eligible_for_same_gauge_test_not_a_validation_result",
        "annual_km3": dict(sorted(values.items())),
        "missing_years": missing,
        "declared_period_complete": not missing,
    }


def complete_epoch_annual_volumes(series, first_year, last_year):
    """Reject shortened epochs instead of silently dropping incomplete years."""
    if last_year < first_year:
        raise ValueError("Reversed epoch")
    monthly = period_frame(series.to_frame("volume"), f"{first_year}-01-01",
                           f"{last_year}-12-01")["volume"]
    annual = pd.Series({year: strict_sum(monthly.loc[f"{year}-01-01":f"{year}-12-01"])
                        for year in range(first_year, last_year + 1)}, dtype=float)
    missing = annual.index[annual.isna()].tolist()
    if missing:
        raise ValueError(f"Incomplete declared epoch; unavailable years: {missing}")
    return annual
