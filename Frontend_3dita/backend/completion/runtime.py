from __future__ import annotations

from typing import Any, Dict

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - runtime dependency
    o3d = None

from .merge import merge_observed_and_completed
from .pointr_adapter import PoinTrAdapter

_POINTR_ADAPTER: PoinTrAdapter | None = None


def _copy_cloud(point_cloud):
    copied = o3d.geometry.PointCloud()
    copied.points = o3d.utility.Vector3dVector(point_cloud.points)
    if point_cloud.has_colors():
        copied.colors = o3d.utility.Vector3dVector(point_cloud.colors)
    if point_cloud.has_normals():
        copied.normals = o3d.utility.Vector3dVector(point_cloud.normals)
    return copied


def _get_pointr_adapter() -> PoinTrAdapter:
    global _POINTR_ADAPTER
    if _POINTR_ADAPTER is None:
        _POINTR_ADAPTER = PoinTrAdapter()
    return _POINTR_ADAPTER


def complete_point_cloud(point_cloud, reconstruction_mode: str, profile: str, params: Dict[str, Any]):
    if o3d is None:
        raise RuntimeError("Open3D is required for completion runtime.")

    if reconstruction_mode != "dl_completion":
        return _copy_cloud(point_cloud), {
            "completion_mode": "geometry_only",
            "completion_used": False,
            "completion_status": "skipped",
            "generated_points": 0,
        }

    adapter = _get_pointr_adapter()
    try:
        result = adapter.infer(point_cloud, profile, params)
    except Exception as exc:
        return _copy_cloud(point_cloud), {
            "completion_mode": "dl_completion",
            "completion_model": "pointr",
            "completion_used": False,
            "completion_status": f"failed:{type(exc).__name__}",
            "completion_error": str(exc),
            "generated_points": 0,
            "merged_points": len(point_cloud.points),
        }

    generated_cloud = result.point_cloud
    metadata = dict(result.metadata)
    metadata["completion_mode"] = "dl_completion"

    if generated_cloud is None or len(generated_cloud.points) == 0:
        metadata.update(
            {
                "completion_used": False,
                "generated_points": 0,
                "merged_points": len(point_cloud.points),
            }
        )
        return _copy_cloud(point_cloud), metadata

    merged_cloud, generated_points = merge_observed_and_completed(
        point_cloud,
        generated_cloud,
        neighbor_radius=max(float(params.get("merge_radius", 0.0)) or 0.0, 0.0035),
        max_added_ratio=0.65 if profile == "hq" else 0.5 if profile == "balanced" else 0.35,
    )
    metadata.update(
        {
            "generated_points": generated_points,
            "merged_points": len(merged_cloud.points),
            "completion_used": generated_points > 0,
        }
    )
    return merged_cloud, metadata
