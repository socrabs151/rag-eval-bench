from __future__ import annotations

import frontedge
from fastapi import Request
from frontedge.models import ExamplesPage, ExamplesQuery, RunsPage, RunsQuery

from ..evaluation.metrics import direction_for
from ..schemas import RunRecord
from ..storage import Store


def _to_frontedge(record: RunRecord) -> frontedge.Run:
    return frontedge.Run(
        id=record.id,
        name=record.name,
        status=frontedge.RunStatus(record.status),
        dataset=record.dataset,
        git_sha=record.git_sha,
        started_at=record.started_at,
        finished_at=record.finished_at,
        duration_ms=record.duration_ms,
        owner=record.owner,
        tags=record.tags,
        seed=record.seed,
        params=record.config.model_dump(exclude_none=True),
        error=record.error,
        metrics=record.metrics,
        series={
            metric: [frontedge.MetricPoint(step=point.step, value=point.value) for point in points]
            for metric, points in record.series.items()
        },
        metric_direction={
            metric: frontedge.MetricDirection(direction_for(metric)) for metric in record.metrics
        },
        stages=[
            frontedge.Stage(
                name=stage.name,
                status=frontedge.RunStatus(stage.status),
                started_at=stage.started_at,
                ended_at=stage.ended_at,
            )
            for stage in record.stages
        ],
    )
