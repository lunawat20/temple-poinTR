import asyncio
import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from completion import complete_point_cloud

try:
    import open3d as o3d
except ImportError:  # pragma: no cover - optional runtime dependency
    o3d = None

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static" / "mock"
PUBLIC_BASE_URL = os.environ.get("PUBLIC_BASE_URL", "http://localhost:8010")
STATIC_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_BEFORE = STATIC_DIR / "sample_before.ply"
SAMPLE_AFTER = STATIC_DIR / "sample_after.ply"
FRONTEND_MOCK_DIR = BASE_DIR.parent / "frontend" / "public" / "mock"

for sample_name in ("sample_before.ply", "sample_after.ply"):
    source = FRONTEND_MOCK_DIR / sample_name
    target = STATIC_DIR / sample_name

    if source.exists():
        shutil.copyfile(source, target)

app = FastAPI(title="3DITA Reconstruction Backend Stub")
app.mount("/mock", StaticFiles(directory=str(STATIC_DIR)), name="mock")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: Dict[str, Dict[str, Any]] = {}
job_websockets: Dict[str, Set[WebSocket]] = {}


def make_absolute_url(path: str) -> str:
    return f"{PUBLIC_BASE_URL.rstrip('/')}{path}"


def default_metadata() -> Dict[str, Any]:
    return {
        "component_class": "Shikhara",
        "before_points": 12400,
        "after_points": 18750,
        "confidence": 0.87,
    }


def parse_ascii_ply_vertices(content: bytes) -> Tuple[List[str], List[str], int]:
    text = content.decode("utf-8", errors="ignore")
    lines = text.splitlines()
    header_end = next(
        (index for index, line in enumerate(lines) if line.strip() == "end_header"),
        -1,
    )

    if header_end < 0:
        return [], [], 0

    vertex_count = 0
    property_lines: List[str] = []
    in_vertex_element = False

    for line in lines[: header_end + 1]:
        stripped = line.strip()
        if stripped.startswith("element vertex "):
            try:
                vertex_count = int(stripped.split()[-1])
            except ValueError:
                vertex_count = 0
            in_vertex_element = True
        elif stripped.startswith("element "):
            in_vertex_element = False
        elif stripped.startswith("property ") and in_vertex_element:
            property_lines.append(line)

    vertices = lines[header_end + 1 : header_end + 1 + vertex_count]
    return vertices, property_lines, vertex_count


def infer_txt_ply_properties(column_count: int) -> List[str]:
    properties = [
        "property float x",
        "property float y",
        "property float z",
    ]

    if column_count >= 6:
        properties.extend(
            [
                "property uchar red",
                "property uchar green",
                "property uchar blue",
            ]
        )

    # Preserve normals when the TXT layout provides them directly after RGB.
    if column_count >= 9:
        properties.extend(
            [
                "property float nx",
                "property float ny",
                "property float nz",
            ]
        )

    # Some temple exports include one scalar before normals.
    if column_count >= 10:
        properties.insert(6, "property float scale")

    for index in range(len(properties), column_count):
        properties.append(f"property float attr_{index - 2}")

    return properties


def clamp_color(value: float) -> int:
    return max(0, min(255, int(round(value))))


def normalize_txt_parts(parts: List[str]) -> Optional[List[str]]:
    if len(parts) < 3:
        return None

    try:
        numeric_parts = [float(part) for part in parts]
    except ValueError:
        return None

    normalized_values = [
        f"{numeric_parts[0]}",
        f"{numeric_parts[1]}",
        f"{numeric_parts[2]}",
    ]

    if len(numeric_parts) >= 6:
        normalized_values.extend(
            [
                str(clamp_color(numeric_parts[3])),
                str(clamp_color(numeric_parts[4])),
                str(clamp_color(numeric_parts[5])),
            ]
        )

    # Support both XYZ RGB NX NY NZ and XYZ RGB SCALE NX NY NZ layouts.
    if len(numeric_parts) == 9:
        normalized_values.extend(
            [
                f"{numeric_parts[6]}",
                f"{numeric_parts[7]}",
                f"{numeric_parts[8]}",
            ]
        )

    if len(numeric_parts) >= 10:
        normalized_values.extend(
            [
                f"{numeric_parts[6]}",
                f"{numeric_parts[7]}",
                f"{numeric_parts[8]}",
                f"{numeric_parts[9]}",
            ]
        )

    if len(numeric_parts) > 10:
        normalized_values.extend(f"{value}" for value in numeric_parts[10:])

    return normalized_values


def txt_points_to_ply(content: bytes) -> bytes:
    text = content.decode("utf-8", errors="ignore")
    point_lines: List[str] = []
    column_count = 0

    for line in text.splitlines():
        stripped = line.strip()

        if not stripped or stripped.startswith("#"):
            continue

        parts = stripped.replace(",", " ").split()
        normalized_values = normalize_txt_parts(parts)
        if not normalized_values:
            continue

        column_count = max(column_count, len(normalized_values))
        point_lines.append(" ".join(normalized_values))

    if not point_lines:
        return content

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(point_lines)}",
    ]
    header.extend(infer_txt_ply_properties(column_count))
    header.append("end_header")

    return ("\n".join(header + point_lines) + "\n").encode("utf-8")


def normalize_point_cloud_content(content: bytes, filename: str = "") -> bytes:
    extension = Path(filename).suffix.lower()
    stripped = content.lstrip()

    if extension == ".txt" or not stripped.startswith(b"ply"):
        converted = txt_points_to_ply(content)
        if converted != content:
            return converted

    return content


def txt_file_to_ply_file(txt_path: Path, ply_path: Path) -> Tuple[int, int]:
    point_count = 0
    column_count = 0

    with txt_path.open("r", encoding="utf-8", errors="ignore") as source_file:
        for line in source_file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            normalized_values = normalize_txt_parts(stripped.replace(",", " ").split())
            if not normalized_values:
                continue

            point_count += 1
            column_count = max(column_count, len(normalized_values))

    if point_count == 0:
        raise RuntimeError("TXT file did not contain any valid point rows.")

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {point_count}",
    ]
    header.extend(infer_txt_ply_properties(column_count))
    header.append("end_header")

    with ply_path.open("w", encoding="utf-8", newline="\n") as target_file:
        target_file.write("\n".join(header))
        target_file.write("\n")

        with txt_path.open("r", encoding="utf-8", errors="ignore") as source_file:
            for line in source_file:
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue

                normalized_values = normalize_txt_parts(stripped.replace(",", " ").split())
                if not normalized_values:
                    continue

                target_file.write(" ".join(normalized_values))
                target_file.write("\n")

    return point_count, column_count


async def save_upload_file(upload_file: UploadFile, destination: Path, chunk_size: int = 4 * 1024 * 1024) -> int:
    total_bytes = 0

    with destination.open("wb") as target_file:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break

            target_file.write(chunk)
            total_bytes += len(chunk)

    await upload_file.close()
    return total_bytes


def get_property_names(property_lines: List[str]) -> List[str]:
    names: List[str] = []

    for line in property_lines:
        parts = line.strip().split()
        if len(parts) >= 3:
            names.append(parts[-1].lower())

    return names


def get_xyz_indices(property_lines: List[str]) -> Optional[Tuple[int, int, int]]:
    property_names = get_property_names(property_lines)

    try:
        return (
            property_names.index("x"),
            property_names.index("y"),
            property_names.index("z"),
        )
    except ValueError:
        return None


def count_geometry_points(content: bytes) -> int:
    _, _, vertex_count = parse_ascii_ply_vertices(content)
    return vertex_count


def load_point_cloud(path: Path):
    if o3d is None:
        raise RuntimeError(
            "Open3D is not installed. Install it with `python -m pip install open3d` "
            "to enable high-fidelity reconstruction."
        )

    suffix = path.suffix.lower()
    if suffix == ".obj":
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.is_empty():
            raise RuntimeError("Uploaded OBJ mesh could not be read.")

        sample_count = max(250_000, min(len(mesh.vertices) * 8, 900_000))
        point_cloud = mesh.sample_points_poisson_disk(number_of_points=sample_count)
        return point_cloud

    point_cloud = o3d.io.read_point_cloud(str(path))
    if point_cloud.is_empty():
        raise RuntimeError("Uploaded point cloud could not be read.")

    return point_cloud


def point_cloud_extent(point_cloud) -> float:
    bounds = point_cloud.get_axis_aligned_bounding_box()
    extent = bounds.get_extent()
    return max(float(np.linalg.norm(extent)), 1e-6)


def preprocess_point_cloud(point_cloud, profile: str):
    point_cloud = point_cloud.remove_non_finite_points()
    point_count = len(point_cloud.points)

    if point_count == 0:
        raise RuntimeError("Point cloud contains no finite points after cleanup.")

    diagonal = point_cloud_extent(point_cloud)
    voxel_size = max(diagonal / 700.0, 0.0012)

    if profile == "hq":
        voxel_scale = 0.58
    elif profile == "preview":
        voxel_scale = 0.92
    else:
        voxel_scale = 0.72

    voxel_size *= voxel_scale

    if point_count > 3_000_000:
        voxel_size *= 1.25
    elif point_count > 1_500_000:
        voxel_size *= 1.12
    elif point_count > 750_000:
        voxel_size *= 1.04

    if point_count <= 220_000:
        downsampled = point_cloud
    else:
        downsampled = point_cloud.voxel_down_sample(voxel_size)
        if len(downsampled.points) < 160_000:
            downsampled = point_cloud.voxel_down_sample(max(voxel_size * 0.72, 0.001))
        if len(downsampled.points) < 90_000:
            downsampled = point_cloud.voxel_down_sample(max(voxel_size * 0.55, 0.0008))

    outlier_neighbors = 28 if point_count <= 220_000 else 32
    cleaned, _ = downsampled.remove_statistical_outlier(
        nb_neighbors=outlier_neighbors,
        std_ratio=2.4,
    )
    if len(cleaned.points) < max(20_000, int(len(downsampled.points) * 0.82)):
        cleaned = downsampled

    diagonal = point_cloud_extent(cleaned)
    normal_radius = max(diagonal / 110.0, voxel_size * 3.2)
    if not cleaned.has_normals() or len(cleaned.normals) != len(cleaned.points):
        cleaned.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=normal_radius,
                max_nn=64,
            )
        )

    # Poisson reconstruction needs coherent normals on all sides, otherwise
    # the back of the temple tends to look hollow or get trimmed away.
    cleaned.normalize_normals()

    if len(cleaned.points) >= 1000:
        tangent_k = max(20, min(120, len(cleaned.points) // 1200))
        try:
            cleaned.orient_normals_consistent_tangent_plane(tangent_k)
        except RuntimeError:
            center = cleaned.get_center()
            cleaned.orient_normals_towards_camera_location(
                center + np.array([0.0, 0.0, diagonal * 2.5])
            )

    cleaned.normalize_normals()

    return cleaned, voxel_size


def transfer_vertex_colors(mesh, reference_cloud):
    if not reference_cloud.has_colors() or len(reference_cloud.colors) == 0:
        return mesh

    reference_points = np.asarray(reference_cloud.points)
    reference_colors = np.asarray(reference_cloud.colors)
    vertices = np.asarray(mesh.vertices)

    if len(reference_points) == 0 or len(vertices) == 0:
        return mesh

    kdtree = o3d.geometry.KDTreeFlann(reference_cloud)
    mesh_colors = np.zeros((len(vertices), 3))

    for index, vertex in enumerate(vertices):
        _, indices, _ = kdtree.search_knn_vector_3d(vertex, 1)
        mesh_colors[index] = reference_colors[indices[0]]

    mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_colors)
    return mesh


def finalize_mesh(mesh, processed_cloud, color_reference_cloud, profile: str, voxel_size: float):
    if mesh.is_empty():
        return mesh

    bbox = processed_cloud.get_axis_aligned_bounding_box()
    mesh = mesh.crop(bbox.scale(1.08, bbox.get_center()))
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()

    if len(mesh.triangles) > 0:
        mesh = mesh.filter_smooth_taubin(number_of_iterations=1)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()

    max_triangles = 1_200_000 if profile == "hq" else 850_000 if profile == "balanced" else 520_000
    if len(mesh.triangles) > max_triangles:
        mesh = mesh.simplify_quadric_decimation(max_triangles)
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_unreferenced_vertices()

    mesh.compute_vertex_normals()
    mesh = transfer_vertex_colors(mesh, color_reference_cloud)
    return mesh


def reconstruct_with_poisson(processed_cloud, profile: str, params: Dict[str, Any]):
    requested_detail = int(params.get("detail", 10 if profile == "hq" else 9 if profile == "balanced" else 8))
    requested_detail = max(6, min(11, requested_detail))
    if len(processed_cloud.points) < 250_000:
        depth = min(12, requested_detail + 1)
    elif len(processed_cloud.points) < 650_000:
        depth = requested_detail
    else:
        depth = max(9, requested_detail - 1)

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        processed_cloud,
        depth=depth,
        width=0,
        scale=1.24,
        linear_fit=True,
    )

    densities_array = np.asarray(densities)
    if densities_array.size:
        density_quantile = 0.006 if profile == "hq" else 0.01 if profile == "balanced" else 0.014
        density_threshold = float(np.quantile(densities_array, density_quantile))
        low_density_vertices = densities_array < density_threshold
        mesh.remove_vertices_by_mask(low_density_vertices)

    return mesh


def reconstruct_with_ball_pivoting(processed_cloud, voxel_size: float):
    radii = o3d.utility.DoubleVector(
        [
            max(voxel_size * 1.6, 0.0015),
            max(voxel_size * 2.6, 0.0025),
            max(voxel_size * 4.2, 0.0045),
        ]
    )
    return o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        processed_cloud,
        radii,
    )


def reconstruct_with_alpha_shape(processed_cloud, voxel_size: float, profile: str):
    alpha_multiplier = 9.0 if profile == "hq" else 11.0 if profile == "balanced" else 13.0
    alpha = max(voxel_size * alpha_multiplier, 0.004)
    tetra_mesh, pt_map = o3d.geometry.TetraMesh.create_from_point_cloud(processed_cloud)
    return o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
        processed_cloud,
        alpha,
        tetra_mesh,
        pt_map,
    )


def reconstruct_surface_mesh(processed_cloud, color_reference_cloud, reconstruction_method: str, profile: str, params: Dict[str, Any]):
    voxel_size = max(point_cloud_extent(processed_cloud) / 700.0, 0.0012)
    resolved_method = reconstruction_method

    try:
        if reconstruction_method == "ball_pivoting":
            mesh = reconstruct_with_ball_pivoting(processed_cloud, voxel_size)
        elif reconstruction_method == "alpha_shape":
            mesh = reconstruct_with_alpha_shape(processed_cloud, voxel_size, profile)
        else:
            mesh = reconstruct_with_poisson(processed_cloud, profile, params)
    except Exception:
        mesh = reconstruct_with_poisson(processed_cloud, profile, params)
        resolved_method = "poisson"

    if mesh.is_empty() or len(mesh.vertices) < 1000 or len(mesh.triangles) < 1000:
        mesh = reconstruct_with_poisson(processed_cloud, profile, params)
        resolved_method = "poisson"

    mesh = finalize_mesh(mesh, processed_cloud, color_reference_cloud, profile, voxel_size)
    return mesh, processed_cloud, voxel_size, resolved_method


def make_damaged_point_cloud(content: bytes) -> Tuple[bytes, int]:
    vertices, coordinate_properties, vertex_count = parse_ascii_ply_vertices(content)

    if not vertices:
        return content, 0

    xyz_indices = get_xyz_indices(coordinate_properties)
    if xyz_indices is None:
        return content, vertex_count

    points = []
    for line in vertices:
        parts = line.split()
        if len(parts) <= max(xyz_indices):
            continue

        try:
            x, y, z = (
                float(parts[xyz_indices[0]]),
                float(parts[xyz_indices[1]]),
                float(parts[xyz_indices[2]]),
            )
        except ValueError:
            continue

        points.append((x, y, z, line))

    if not points:
        return content, vertex_count

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    zs = [point[2] for point in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)
    range_x = max(max_x - min_x, 0.000001)
    range_y = max(max_y - min_y, 0.000001)
    range_z = max(max_z - min_z, 0.000001)

    damaged_lines = []
    for index, (x, y, z, line) in enumerate(points):
        nx = (x - min_x) / range_x
        ny = (y - min_y) / range_y
        nz = (z - min_z) / range_z

        upper_chip = ny > 0.66 and 0.22 < nx < 0.62 and 0.22 < nz < 0.82
        side_chip = nx > 0.70 and 0.34 < ny < 0.70 and 0.28 < nz < 0.72
        light_erosion = index % 47 == 0 and ny > 0.25

        if upper_chip or side_chip or light_erosion:
            continue

        damaged_lines.append(line)

    if len(damaged_lines) < max(10, int(len(points) * 0.75)):
        damaged_lines = [line for index, (*_, line) in enumerate(points) if index % 23 != 0]

    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(damaged_lines)}",
    ]
    header.extend(coordinate_properties or [
        "property float x",
        "property float y",
        "property float z",
    ])
    header.append("end_header")

    return ("\n".join(header + damaged_lines) + "\n").encode("utf-8"), len(damaged_lines)


async def broadcast_job_update(job_id: str) -> None:
    sockets = list(job_websockets.get(job_id, []))
    if not sockets:
        return

    payload = {
        "type": "progress",
        "status": jobs[job_id]["status"],
        "progress": jobs[job_id]["progress"],
    }

    if jobs[job_id]["status"] in {"done", "complete", "completed"} and jobs[job_id].get("after_url"):
        payload.update({
            "type": "complete",
            "before_url": jobs[job_id]["before_url"],
            "after_url": jobs[job_id]["after_url"],
            "metadata": jobs[job_id]["metadata"],
        })
    elif jobs[job_id]["status"] in {"error", "failed"}:
        payload.update({
            "type": "error",
            "message": jobs[job_id].get("message", "Reconstruction failed."),
        })

    for websocket in sockets.copy():
        try:
            await websocket.send_json(payload)
        except RuntimeError:
            sockets.discard(websocket)


async def run_reconstruction(job_id: str, model: str, params: Dict[str, Any]) -> None:
    print(f"[backend] starting reconstruction for job_id={job_id}, model={model}", flush=True)
    jobs[job_id].update(
        {
            "status": "processing",
            "progress": 0,
        }
    )
    await broadcast_job_update(job_id)

    def update_status(progress: int, message: str) -> None:
        jobs[job_id].update(
            {
                "status": "processing",
                "progress": progress,
                "status_message": message,
            }
        )

    original_suffix = Path(jobs[job_id].get("filename") or "").suffix.lower()
    upload_path_value = jobs[job_id].get("upload_path")
    upload_path = Path(upload_path_value) if upload_path_value else SAMPLE_AFTER
    normalized_input_suffix = ".ply" if original_suffix == ".txt" else (original_suffix or ".ply")
    source_path = (
        STATIC_DIR / f"{job_id}_source{normalized_input_suffix}"
        if original_suffix == ".txt"
        else upload_path
    )
    before_path = source_path
    after_path = STATIC_DIR / f"{job_id}_after.ply"

    try:
        update_status(8, "Preparing uploaded geometry")
        await broadcast_job_update(job_id)

        if original_suffix == ".txt":
            await asyncio.to_thread(txt_file_to_ply_file, upload_path, source_path)
            try:
                upload_path.unlink()
            except OSError:
                pass

        update_status(18, "Loading high fidelity geometry")
        await broadcast_job_update(job_id)
        point_cloud = await asyncio.to_thread(load_point_cloud, source_path)

        update_status(36, "Denoising and orienting point cloud")
        await broadcast_job_update(job_id)
        reconstruction_mode = model if model in {"geometry_only", "dl_completion"} else "geometry_only"
        reconstruction_method = params.get("mesh_method") if isinstance(params, dict) else None
        if reconstruction_method not in {"poisson", "ball_pivoting", "alpha_shape"}:
            reconstruction_method = "poisson"
        profile = params.get("profile") if isinstance(params, dict) else None
        if profile not in {"hq", "balanced", "preview"}:
            profile = model if model in {"hq", "balanced", "preview"} else "balanced"

        processed_cloud, preprocess_voxel_size = await asyncio.to_thread(
            preprocess_point_cloud,
            point_cloud,
            profile,
        )

        update_status(54, "Completing missing geometry")
        await broadcast_job_update(job_id)
        reconstruction_cloud, completion_metadata = await asyncio.to_thread(
            complete_point_cloud,
            processed_cloud,
            reconstruction_mode,
            profile,
            params,
        )

        update_status(70, "Reconstructing surface mesh")
        await broadcast_job_update(job_id)
        mesh, meshing_cloud, voxel_size, resolved_method = await asyncio.to_thread(
            reconstruct_surface_mesh,
            reconstruction_cloud,
            point_cloud,
            reconstruction_method,
            profile,
            params,
        )

        update_status(78, "Writing reconstructed surface")
        await broadcast_job_update(job_id)
        if mesh.is_empty():
            raise RuntimeError("Surface reconstruction produced an empty mesh.")

        if not o3d.io.write_triangle_mesh(str(after_path), mesh, write_ascii=False):
            raise RuntimeError("Failed to write reconstructed mesh output.")

        before_points = len(point_cloud.points)
        after_points = len(mesh.vertices)
        triangle_count = len(mesh.triangles)

        jobs[job_id].update(
            {
                "status": "done",
                "progress": 100,
                "before_url": make_absolute_url(f"/mock/{before_path.name}"),
                "after_url": make_absolute_url(f"/mock/{after_path.name}"),
                "metadata": {
                    **default_metadata(),
                    "before_points": before_points,
                    "processed_points": len(processed_cloud.points),
                    "reconstruction_points": len(reconstruction_cloud.points),
                    "after_points": after_points,
                    "triangle_count": triangle_count,
                    "before_format": normalized_input_suffix.lstrip("."),
                    "after_format": "ply",
                    "profile": profile,
                    "reconstruction_mode": reconstruction_mode,
                    "reconstruction_method": resolved_method,
                    "completion": completion_metadata,
                    "pipeline": (
                        "Hybrid reconstruction with preprocessing, optional PoinTr completion, "
                        "conservative merge, Poisson meshing, color transfer, and lightweight cleanup"
                    ),
                    "preprocess_voxel_size": round(preprocess_voxel_size, 5),
                    "voxel_size": round(voxel_size, 5),
                    "confidence": 0.95 if triangle_count > 50_000 else 0.88,
                },
            }
        )
        await broadcast_job_update(job_id)
    except Exception as exc:
        print(f"[backend] reconstruction failed for job_id={job_id}: {exc}", flush=True)
        jobs[job_id].update(
            {
                "status": "failed",
                "progress": 100,
                "message": str(exc),
            }
        )
        await broadcast_job_update(job_id)


@app.get("/health")
async def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "reconstruction_backend": "open3d" if o3d is not None else "stub-fallback-missing-open3d",
    }


@app.post("/api/reconstruct")
async def reconstruct(
    file: UploadFile,
    model: str = Form("ae"),
    params: str = Form("{}"),
) -> JSONResponse:
    try:
        request_params = json.loads(params or "{}")
    except json.JSONDecodeError:
        request_params = {}

    job_id = str(uuid4())
    file_suffix = Path(file.filename or "").suffix.lower() or ".bin"
    upload_path = STATIC_DIR / f"{job_id}_upload{file_suffix}"
    upload_bytes = await save_upload_file(file, upload_path)

    jobs[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "model": model,
        "params": request_params,
        "filename": file.filename,
        "upload_path": str(upload_path),
        "upload_bytes": upload_bytes,
    }

    print(f"[backend] /api/reconstruct called: job_id={job_id}, file={file.filename}, model={model}", flush=True)
    asyncio.create_task(run_reconstruction(job_id, model, request_params))
    return JSONResponse({"job_id": job_id, "status": "queued", "progress": 0})


@app.get("/api/job/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    job = jobs.get(job_id)
    print(f"[backend] /api/job/{job_id} called, job_exists={job is not None}", flush=True)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return JSONResponse(
        {
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "message": job.get("message"),
            "before_url": job.get("before_url"),
            "after_url": job.get("after_url"),
            "metadata": job.get("metadata"),
        }
    )


@app.websocket("/ws/job/{job_id}")
async def job_progress_socket(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    print(f"[backend] websocket connect request for job_id={job_id}", flush=True)
    if job_id not in jobs:
        await websocket.close(code=1008)
        return

    job_websockets.setdefault(job_id, set()).add(websocket)

    try:
        await broadcast_job_update(job_id)
        while True:
            await asyncio.sleep(30)
    except WebSocketDisconnect:
        job_websockets[job_id].discard(websocket)
