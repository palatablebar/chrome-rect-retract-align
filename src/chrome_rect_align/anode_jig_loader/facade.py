"""Ingestion, causal watermark fencing, masking, and canonical ordering."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from .schemas import (
    SENTINEL_MISSING_CD,
    SENTINEL_MISSING_TEMP,
    JigCurrentSample,
    LoadedJigPartition,
    LoaderPolicy,
    SanitizedJigSample,
)


def is_finite_measurement(value: float | None, sentinel: float) -> bool:
    """Return True when value is present, finite, and not equal to sentinel."""
    if value is None:
        return False
    if not math.isfinite(value):
        return False
    if math.isclose(value, sentinel, rel_tol=0.0, abs_tol=1e-9):
        return False
    return True


def evaluate_sample_mask(
    sample: JigCurrentSample,
    min_area_dm2: float = 1e-6,
    allow_missing_temp: bool = False,
) -> tuple[bool, str]:
    """Determine whether a sample must be zero-contribution masked."""
    if not sample.active_mask:
        return True, "inactive_mask"
    if sample.is_dummy_cathode:
        return True, "dummy_cathode"
    if not math.isfinite(sample.cathode_area_dm2) or sample.cathode_area_dm2 <= min_area_dm2:
        return True, "empty_cathode_area"
    if not is_finite_measurement(sample.current_density_ma, SENTINEL_MISSING_CD):
        return True, "invalid_current_density"
    if not allow_missing_temp and not is_finite_measurement(
        sample.bath_temp_c, SENTINEL_MISSING_TEMP
    ):
        return True, "invalid_bath_temp"
    return False, "active"


def compute_canonical_digest(samples: Iterable[SanitizedJigSample]) -> str:
    """Compute order-independent SHA-256 digest over active in-window samples."""
    ordered = sorted(
        (item for item in samples if not item.is_masked),
        key=lambda item: item.canonical_key(),
    )
    hasher = hashlib.sha256()
    for item in ordered:
        line = (
            f"{item.tank_id}|{item.shard_id}|{item.jig_id}|{item.sample_seq}|"
            f"{item.sample_ts_ms}|{item.current_density_ma:.12g}|"
            f"{item.bath_temp_c:.12g}|{item.cathode_area_dm2:.12g}\n"
        )
        hasher.update(line.encode("utf-8"))
    return hasher.hexdigest()


def ingest_jig_samples(
    samples: Iterable[JigCurrentSample],
    policy: LoaderPolicy,
) -> LoadedJigPartition:
    """Apply causal watermark fence, zero-contribution masking, and sorting."""
    active_list: list[SanitizedJigSample] = []
    masked_list: list[SanitizedJigSample] = []
    future_list: list[JigCurrentSample] = []
    tank_set: set[str] = set()
    shard_counter: dict[str, int] = defaultdict(int)

    for raw in samples:
        if raw.sample_ts_ms > policy.watermark_ms:
            future_list.append(raw)
            continue

        is_masked, reason = evaluate_sample_mask(
            raw,
            min_area_dm2=policy.min_area_dm2,
            allow_missing_temp=policy.allow_missing_temp,
        )
        safe_cd = (
            float(raw.current_density_ma)
            if is_finite_measurement(raw.current_density_ma, SENTINEL_MISSING_CD)
            and raw.current_density_ma is not None
            else 0.0
        )
        safe_temp = (
            float(raw.bath_temp_c)
            if is_finite_measurement(raw.bath_temp_c, SENTINEL_MISSING_TEMP)
            and raw.bath_temp_c is not None
            else 0.0
        )
        safe_area = (
            float(raw.cathode_area_dm2)
            if math.isfinite(raw.cathode_area_dm2) and raw.cathode_area_dm2 > 0.0
            else 0.0
        )
        sanitized = SanitizedJigSample(
            tank_id=raw.tank_id,
            shard_id=raw.shard_id,
            jig_id=raw.jig_id,
            sample_seq=raw.sample_seq,
            sample_ts_ms=raw.sample_ts_ms,
            current_density_ma=0.0 if is_masked else safe_cd,
            bath_temp_c=0.0 if is_masked else safe_temp,
            cathode_area_dm2=0.0 if is_masked else safe_area,
            is_masked=is_masked,
            mask_reason=reason,
        )
        tank_set.add(raw.tank_id)
        if is_masked:
            masked_list.append(sanitized)
        else:
            active_list.append(sanitized)
            shard_counter[f"{raw.tank_id}:{raw.shard_id}"] += 1

    active_list.sort(key=lambda item: item.canonical_key())
    masked_list.sort(key=lambda item: item.canonical_key())
    future_list.sort(key=lambda item: item.canonical_key())
    digest = compute_canonical_digest(active_list)

    return LoadedJigPartition(
        watermark_ms=policy.watermark_ms,
        active_samples=tuple(active_list),
        masked_samples=tuple(masked_list),
        future_quarantined=tuple(future_list),
        payload_digest=digest,
        tank_ids=tuple(sorted(tank_set)),
        shard_counts=dict(sorted(shard_counter.items())),
    )


def iter_bounded_chunks(
    samples: Sequence[SanitizedJigSample],
    chunk_size: int,
) -> Iterator[tuple[SanitizedJigSample, ...]]:
    """Yield fixed-width streaming chunks to preserve O(N) peak memory."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    total = len(samples)
    for start in range(0, total, chunk_size):
        yield tuple(samples[start : start + chunk_size])


def partition_by_tank_and_shard(
    partition: LoadedJigPartition,
) -> dict[str, dict[str, tuple[SanitizedJigSample, ...]]]:
    """Group in-window samples by tank_id and shard_id in canonical order."""
    grouped: dict[str, dict[str, list[SanitizedJigSample]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for sample in partition.all_in_window:
        grouped[sample.tank_id][sample.shard_id].append(sample)

    result: dict[str, dict[str, tuple[SanitizedJigSample, ...]]] = {}
    for tank_id in sorted(grouped):
        shards = grouped[tank_id]
        result[tank_id] = {
            shard_id: tuple(shards[shard_id]) for shard_id in sorted(shards)
        }
    return result


class AnodeJigLoader:
    """High-level loader facade enforcing causal watermarks and masking."""

    def __init__(self, policy: LoaderPolicy) -> None:
        self._policy = policy

    @property
    def policy(self) -> LoaderPolicy:
        """Current loader policy."""
        return self._policy

    def update_watermark(self, watermark_ms: int) -> None:
        """Advance or set causal watermark timestamp."""
        self._policy = LoaderPolicy(
            watermark_ms=watermark_ms,
            min_area_dm2=self._policy.min_area_dm2,
            max_batch_chunk=self._policy.max_batch_chunk,
            allow_missing_temp=self._policy.allow_missing_temp,
        )

    def load(self, samples: Iterable[JigCurrentSample]) -> LoadedJigPartition:
        """Load typed jig samples into a fenced and masked partition."""
        return ingest_jig_samples(samples, self._policy)

    def load_from_dicts(self, records: Iterable[dict[str, Any]]) -> LoadedJigPartition:
        """Parse raw dictionaries and execute deterministic loader pipeline."""
        typed = [JigCurrentSample.from_dict(record) for record in records]
        return ingest_jig_samples(typed, self._policy)
