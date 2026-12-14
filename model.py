"""
model.py - Pure-Local SAM 3 Inference Engine & CLI

Cloud-agnostic SAM 3 inference module built on the Ultralytics framework.
Contains zero GCS/HTTP dependencies so it executes identically across:
  1. Local CLI runs (`python model.py ...`)
  2. Cloud Batch direct execution (`inference_runner.py`)
  3. Vertex AI-compatible HTTP serving (`app.py /predict`)

Core Contract:
    run_inference(instances, output_path, config) -> dict
"""

from __future__ import annotations

import argparse
import ast
import json
import logging
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import kwcoco
import kwimage
import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - optional for JSON-only environments
    yaml = None  # type: ignore[assignment]

try:
    import jsonschema
except ImportError:  # pragma: no cover - optional for minimal local environments
    jsonschema = None  # type: ignore[assignment]


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MODEL_PATH = "/workspace/weights/sam3.pt"
MODEL_ENV_VAR = "SAM3_MODEL_PATH"

SCHEMA_DIR = Path(__file__).resolve().parent
INSTANCES_SCHEMA_FILENAME = "model_instances_schema.json"
CONFIG_SCHEMA_FILENAME = "model_config_schema.json"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}


# ---------------------------------------------------------------------------
# Pre-Flight Schema Validation & Config Partitioning
# ---------------------------------------------------------------------------

def resolve_model_path(config_model: Optional[str]) -> str:
    """
    Resolve SAM 3 weights path using strict precedence:
      1. Explicit config['model']
      2. Environment variable SAM3_MODEL_PATH (e.g., Read-Only Multi-Attach PD)
      3. Container baked-in default (/workspace/weights/sam3.pt)
    """
    if config_model:
        return str(config_model)
    env_path = os.environ.get(MODEL_ENV_VAR)
    if env_path:
        return env_path
    return DEFAULT_MODEL_PATH


def normalize_text_prompts(raw_text: Any) -> Optional[List[str]]:
    """
    Normalize text prompts into a list of strings.
    Accepts a single/comma-separated string ("fish,coral") or list of strings.
    """
    if raw_text is None:
        return None
    if isinstance(raw_text, str):
        return [t.strip() for t in raw_text.split(",") if t.strip()]
    return [t.strip() for t in raw_text if t.strip()]


def _load_optional_schema(filename: str) -> Optional[Dict[str, Any]]:
    """
    Load an optional JSON Schema file located alongside `model.py`.
    Returns None (NOP) if the file does not exist so downstream model teams
    can omit or delete schema files without modifying `app.py`.
    """
    schema_path = SCHEMA_DIR / filename
    try:
        raw_text = schema_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        logger.debug("Optional schema file '%s' not found; skipping schema validation.", schema_path)
        return None

    return json.loads(raw_text)


def _validate_against_optional_schema(data: Any, filename: str, label: str) -> None:
    """Validate `data` against an optional Draft-07 schema file if present."""
    schema = _load_optional_schema(filename)
    if schema is None:
        return
    if jsonschema is None:
        logger.warning(
            "jsonschema is not installed; skipping '%s' schema validation for %s.",
            filename,
            label,
        )
        return

    try:
        jsonschema.validate(instance=data, schema=schema)
    except jsonschema.ValidationError as exc:
        path = ".".join(str(p) for p in exc.absolute_path) or "<root>"
        raise ValueError(f"{label} validation failed at '{path}': {exc.message}") from exc


def validate_inputs(
    instances: Any,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Public pre-flight validation hook called by `app.py` BEFORE GCS staging
    or PyTorch imports.

    Validates `instances` and `config` strictly against optional sibling JSON
    schemas (`model_instances_schema.json`, `model_config_schema.json`).
    If a schema file is absent, that check cleanly NOPs.
    """
    schema_instances = list(instances) if isinstance(instances, tuple) else instances
    _validate_against_optional_schema(schema_instances, INSTANCES_SCHEMA_FILENAME, "Model instances")
    _validate_against_optional_schema(
        {} if config is None else config,
        CONFIG_SCHEMA_FILENAME,
        "Model config",
    )


def _partition_config(
    resolved_paths: Sequence[Path],
    raw_config: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """
    Partition flat `raw_config` into the three buckets expected by Ultralytics:
      - wrapper_cfg: wrapper-level settings (mode, mask_format, output_filename, etc.)
      - prompt_cfg: call-time prompt arguments (text, bboxes, points, labels)
      - engine_overrides: Ultralytics predictor overrides dict
    """
    config = dict(raw_config or {})

    mode = config.get("mode")
    if mode is None:
        mode = "track" if resolved_paths[0].suffix.lower() in VIDEO_EXTENSIONS else "predict"

    prompt_cfg: Dict[str, Any] = {}
    text_prompts = normalize_text_prompts(config.get("text"))
    if text_prompts:
        prompt_cfg["text"] = text_prompts
    for key in ("bboxes", "points", "labels", "multimask_output"):
        if config.get(key) is not None:
            prompt_cfg[key] = config[key]

    default_conf = 0.05 if mode == "track" else 0.15
    conf = float(config.get("conf", default_conf))
    vid_stride = int(config.get("vid_stride", 1))
    score_threshold_detection = config.get("score_threshold_detection", conf)

    engine_overrides: Dict[str, Any] = {
        "task": "segment",
        "mode": "predict",
        "model": resolve_model_path(config.get("model")),
        "conf": conf,
        "iou": float(config.get("iou", 0.70)),
        "imgsz": int(config.get("imgsz", 1024)),
        "retina_masks": bool(config.get("retina_masks", False)),
        "save": bool(config.get("save", False)),
        "verbose": bool(config.get("verbose", False)),
    }

    # Include quantization default (FP16) unless explicitly disabled with None
    quantize = config.get("quantize", 16)
    if quantize is not None:
        engine_overrides["quantize"] = int(quantize)

    if mode == "track":
        engine_overrides["vid_stride"] = vid_stride

    for opt_key in ("half", "device", "project", "name", "compile", "batch", "max_det"):
        if config.get(opt_key) is not None:
            engine_overrides[opt_key] = config[opt_key]

    wrapper_cfg: Dict[str, Any] = {
        "mode": mode,
        "mask_format": config.get("mask_format", "rle"),
        "output_filename": str(config.get("output_filename", "results.kwcoco.json")),
        "score_threshold_detection": (
            float(score_threshold_detection) if score_threshold_detection is not None else None
        ),
        "vid_stride": vid_stride,
        "schema_version": config.get("schema_version", "1.0"),
    }

    return wrapper_cfg, prompt_cfg, engine_overrides


# ---------------------------------------------------------------------------
# KWCOCO Serialization Helpers
# ---------------------------------------------------------------------------

def _encode_mask(mask_arr: np.ndarray, mask_format: str) -> Optional[Any]:
    """
    Encode a binary uint8 mask array into strict MSCOCO-style RLE or polygon format.

    For `rle`, produces standard MSCOCO compressed RLE in Fortran (column-major) order:
        {"size": [height, width], "counts": "<utf-8 LEB128 string>"}
    conforming strictly to both MS-COCO and KWCOCO JSON schemas.
    """
    if mask_format == "none":
        return None
    kw_mask = kwimage.Mask(mask_arr, "c_mask")
    if mask_format == "polygon":
        return kw_mask.to_multi_polygon().to_coco(style="orig")
    rle = kw_mask.to_bytes_rle().data
    counts = rle["counts"]
    if isinstance(counts, bytes):
        counts = counts.decode("utf-8")
    return {
        "size": [int(rle["size"][0]), int(rle["size"][1])],
        "counts": counts,
    }


def _build_unique_image_names(paths: Sequence[Path]) -> Dict[Path, str]:
    """
    Map each image path to a unique KWCOCO file_name.
    Uses bare basename when unique; disambiguates with parent folder names
    if duplicate basenames exist across nested directories.
    """
    counts = Counter(p.name for p in paths)
    name_map: Dict[Path, str] = {}
    duplicates_found = False

    for idx, p in enumerate(paths):
        if counts[p.name] == 1:
            name_map[p] = p.name
        else:
            duplicates_found = True
            candidate = f"{p.parent.name}/{p.name}" if p.parent.name else f"{idx}_{p.name}"
            if candidate in name_map.values():
                candidate = f"{idx}_{candidate}"
            name_map[p] = candidate

    if duplicates_found:
        logger.warning(
            "Duplicate bare filenames detected across input paths; "
            "disambiguated KWCOCO 'file_name' entries with parent directory prefixes."
        )
    return name_map


def _append_result_annotations(
    dset: kwcoco.CocoDataset,
    result: Any,
    img_id: int,
    category_ids: List[int],
    mask_format: str,
    include_tracks: bool = False,
) -> int:
    """
    Extract bounding boxes, optional masks, scores, and optional track IDs
    from a single Ultralytics Results object and append them to `dset`.
    Returns the number of annotations added.
    """
    if result.boxes is None or len(result.boxes) == 0:
        return 0

    boxes_np = result.boxes.xyxy.cpu().numpy()

    confs = (
        [float(c) for c in result.boxes.conf.cpu().tolist()]
        if result.boxes.conf is not None
        else None
    )

    cls_indices = (
        [int(c) for c in result.boxes.cls.cpu().tolist()]
        if result.boxes.cls is not None
        else None
    )

    track_ids = None
    if include_tracks:
        if result.boxes.id is not None:
            track_ids = result.boxes.id.int().cpu().tolist()
        else:
            track_ids = list(range(len(boxes_np)))

    has_masks = mask_format != "none" and result.masks is not None
    masks_np = result.masks.data.cpu().numpy().astype(np.uint8) if has_masks else None

    added = 0
    for i in range(len(boxes_np)):
        x1, y1, x2, y2 = map(float, boxes_np[i])
        coco_bbox = [x1, y1, x2 - x1, y2 - y1]

        # Map predicted class index back to the corresponding prompt category
        cat_id = category_ids[0]
        if cls_indices is not None and 0 <= cls_indices[i] < len(category_ids):
            cat_id = category_ids[cls_indices[i]]

        ann_kwargs: Dict[str, Any] = {
            "image_id": img_id,
            "category_id": cat_id,
            "bbox": coco_bbox,
        }

        if has_masks and masks_np is not None:
            encoded = _encode_mask(masks_np[i], mask_format)
            if encoded is not None:
                ann_kwargs["segmentation"] = encoded

        if confs is not None:
            ann_kwargs["score"] = confs[i]

        if track_ids is not None:
            ann_kwargs["track_id"] = track_ids[i]

        dset.add_annotation(**ann_kwargs)
        added += 1

    return added


# ---------------------------------------------------------------------------
# Predictor Execution Paths (Lazy-Imported Ultralytics)
# ---------------------------------------------------------------------------

def _run_static_images(
    image_paths: Sequence[Path],
    dset: kwcoco.CocoDataset,
    category_ids: List[int],
    wrapper_cfg: Dict[str, Any],
    prompt_cfg: Dict[str, Any],
    engine_overrides: Dict[str, Any],
) -> None:
    """
    Dispatch static image inference to either:
      - SAM3SemanticPredictor (when `text` prompts are provided)
      - SAM interactive predictor (when only geometric or no prompts are provided)
    """
    has_text = bool(prompt_cfg.get("text"))
    mask_format = wrapper_cfg["mask_format"]
    name_map = _build_unique_image_names(image_paths)
    total = len(image_paths)

    if has_text:
        from ultralytics.models.sam import SAM3SemanticPredictor

        logger.info("Loading SAM3SemanticPredictor (model=%s)...", engine_overrides["model"])
        predictor = SAM3SemanticPredictor(overrides=engine_overrides)
        sam_model = None
        predict_kwargs: Dict[str, Any] = {}
    else:
        from ultralytics import SAM

        logger.info("Loading interactive SAM predictor (model=%s)...", engine_overrides["model"])
        predictor = None
        sam_model = SAM(engine_overrides["model"])
        predict_kwargs = {
            k: v for k, v in engine_overrides.items() if k not in {"model", "task", "mode"}
        }

    for idx, img_path in enumerate(image_paths, start=1):
        if idx == 1 or idx % 50 == 0 or idx == total:
            logger.info("[%d/%d] Running SAM 3 predict on %s", idx, total, img_path.name)

        if has_text and predictor is not None:
            try:
                predictor.set_image(str(img_path))
                results = predictor(**prompt_cfg)
            finally:
                # Always clear cached image embeddings to prevent VRAM growth
                predictor.reset_image()
        else:
            assert sam_model is not None
            results = sam_model.predict(source=str(img_path), **predict_kwargs, **prompt_cfg)

        if not results:
            raise RuntimeError(f"Predictor returned empty results for image: {img_path}")

        result = results[0]
        h, w = result.orig_shape
        img_id = dset.add_image(
            file_name=name_map[img_path],
            width=int(w),
            height=int(h),
        )
        _append_result_annotations(
            dset=dset,
            result=result,
            img_id=img_id,
            category_ids=category_ids,
            mask_format=mask_format,
            include_tracks=False,
        )


def _run_video_tracking(
    video_paths: Sequence[Path],
    dset: kwcoco.CocoDataset,
    category_ids: List[int],
    wrapper_cfg: Dict[str, Any],
    prompt_cfg: Dict[str, Any],
    engine_overrides: Dict[str, Any],
) -> None:
    """
    Dispatch video tracking to either:
      - SAM3VideoSemanticPredictor (when `text` prompts are provided)
      - SAM3VideoPredictor (when only geometric prompts are provided)

    Always uses `stream=True` so frames are processed and discarded incrementally.
    """
    from ultralytics.models.sam import SAM3VideoPredictor, SAM3VideoSemanticPredictor

    has_text = bool(prompt_cfg.get("text"))
    mask_format = wrapper_cfg["mask_format"]
    vid_stride = wrapper_cfg["vid_stride"]

    if has_text:
        logger.info("Loading SAM3VideoSemanticPredictor (model=%s)...", engine_overrides["model"])
        # Align upstream detection gating with conf so scores < 0.5 are not dropped
        predictor = SAM3VideoSemanticPredictor(
            overrides=engine_overrides,
            score_threshold_detection=wrapper_cfg["score_threshold_detection"],
        )
    else:
        logger.info("Loading SAM3VideoPredictor (model=%s)...", engine_overrides["model"])
        predictor = SAM3VideoPredictor(overrides=engine_overrides)

    total_videos = len(video_paths)
    for vid_idx, vid_path in enumerate(video_paths, start=1):
        logger.info("[%d/%d] Streaming SAM 3 track on %s", vid_idx, total_videos, vid_path.name)
        vid_id = dset.add_video(name=vid_path.name)

        results_stream = predictor(source=str(vid_path), stream=True, **prompt_cfg)

        for step_idx, result in enumerate(results_stream):
            frame_idx = step_idx * vid_stride
            h, w = result.orig_shape

            # Prefix frame name with video stem to keep names unique in multi-video batches
            img_id = dset.add_image(
                name=f"{vid_path.stem}_frame_{frame_idx:05d}",
                video_id=vid_id,
                frame_index=frame_idx,
                width=int(w),
                height=int(h),
            )
            _append_result_annotations(
                dset=dset,
                result=result,
                img_id=img_id,
                category_ids=category_ids,
                mask_format=mask_format,
                include_tracks=True,
            )


# ---------------------------------------------------------------------------
# Public Model Entrypoint
# ---------------------------------------------------------------------------

def run_inference(
    instances: Sequence[str],
    output_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Core pure-local inference entrypoint matching the Optics sparse contract:
      - instances: list of local image or video paths
      - output_path: writable local directory path
      - config: SAM 3 configuration dictionary

    Returns a lightweight JSON-serializable summary dict (suitable for HTTP
    responses or batch logs) and writes the KWCOCO artifact into `output_path`
    only after the entire batch succeeds.
    """
    resolved_paths = [Path(p).expanduser().resolve() for p in instances]
    out_dir = Path(output_path).expanduser().resolve()
    wrapper_cfg, prompt_cfg, engine_overrides = _partition_config(resolved_paths, config)

    out_dir.mkdir(parents=True, exist_ok=True)
    output_file = out_dir / wrapper_cfg["output_filename"]

    # 2. Initialize KWCOCO dataset and record effective config for provenance
    dset = kwcoco.CocoDataset()
    effective_config = {
        **wrapper_cfg,
        **prompt_cfg,
        **engine_overrides,
    }
    run_metadata: Dict[str, Any] = {
        "description": f"SAM 3 Ultralytics {wrapper_cfg['mode']} run",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "instance_count": len(resolved_paths),
        "effective_config": effective_config,
    }
    dset.dataset.setdefault("info", []).append(run_metadata)

    # Register categories from text prompts (or a generic fallback for promptless/geometric runs)
    category_names = prompt_cfg.get("text") or ["object"]
    category_ids = [dset.ensure_category(name=name) for name in category_names]

    # 3. Execute prediction or tracking
    if wrapper_cfg["mode"] == "track":
        _run_video_tracking(
            video_paths=resolved_paths,
            dset=dset,
            category_ids=category_ids,
            wrapper_cfg=wrapper_cfg,
            prompt_cfg=prompt_cfg,
            engine_overrides=engine_overrides,
        )
    else:
        _run_static_images(
            image_paths=resolved_paths,
            dset=dset,
            category_ids=category_ids,
            wrapper_cfg=wrapper_cfg,
            prompt_cfg=prompt_cfg,
            engine_overrides=engine_overrides,
        )

    # 4. Write final KWCOCO output once after the entire batch succeeds
    logger.info(
        "Writing final KWCOCO output (%d images, %d annotations) to %s",
        dset.n_images,
        dset.n_annots,
        output_file,
    )
    dset.dump(str(output_file), newlines=True)

    return {
        "status": "success",
        "mode": wrapper_cfg["mode"],
        "output_file": str(output_file),
        "num_instances": len(resolved_paths),
        "num_images": dset.n_images,
        "num_annotations": dset.n_annots,
        "categories": category_names,
    }


# ---------------------------------------------------------------------------
# Mirrored CLI Entrypoint
# ---------------------------------------------------------------------------

def _load_structured_file(path_str: str) -> Dict[str, Any]:
    """Load a JSON or YAML file into a dictionary."""
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    raw_text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in {".yaml", ".yml"}:
        if yaml is None:
            raise RuntimeError("PyYAML is required to load .yaml/.yml config files.")
        data = yaml.safe_load(raw_text) or {}
    else:
        data = json.loads(raw_text)

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON/YAML object in {path}, got {type(data).__name__}.")
    return data


def _expand_cli_instances(raw_instances: Sequence[str]) -> List[str]:
    """
    Expand CLI instance paths. If a directory is provided, recursively discover
    supported media files sorted deterministically.
    """
    supported = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
    expanded: List[str] = []
    for item in raw_instances:
        p = Path(item).expanduser().resolve()
        if p.is_dir():
            found = sorted(
                (f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in supported),
                key=lambda f: f.relative_to(p).as_posix(),
            )
            expanded.extend(str(f) for f in found)
        else:
            expanded.append(str(p))
    return expanded


def _parse_kv_overrides(unknown_args: Sequence[str]) -> Dict[str, Any]:
    """
    Parse Ultralytics-style `key=value` CLI arguments (e.g., conf=0.25 text=fish,coral).
    Uses ast.literal_eval to parse numbers, booleans, None, and lists safely.
    """
    overrides: Dict[str, Any] = {}
    for token in unknown_args:
        if "=" not in token:
            raise ValueError(
                f"Unrecognized positional argument '{token}'. "
                "Pass SAM 3 config overrides as key=value (e.g., conf=0.25 mode=predict)."
            )
        key, raw_val = token.split("=", 1)
        key = key.strip()
        try:
            val: Any = ast.literal_eval(raw_val)
        except (ValueError, SyntaxError):
            # Support lowercase JSON-style booleans/null on the CLI
            lower = raw_val.strip().lower()
            if lower == "true":
                val = True
            elif lower == "false":
                val = False
            elif lower == "null":
                val = None
            else:
                val = raw_val
        overrides[key] = val
    return overrides


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entrypoint mirroring the `{instances, parameters}` contract."""
    parser = argparse.ArgumentParser(
        description=(
            "Run SAM 3 locally using either a Vertex AI-style payload JSON or "
            "CLI flags + Ultralytics-style key=value config overrides."
        )
    )
    parser.add_argument(
        "--payload",
        type=str,
        default=None,
        help="Path to a JSON payload matching {instances, parameters: {output_path, config}}.",
    )
    parser.add_argument(
        "--instances",
        nargs="+",
        default=None,
        help="One or more local media files or directories to process.",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default=None,
        help="Local output directory where results will be written.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to a JSON or YAML file containing SAM 3 config parameters.",
    )

    args, unknown = parser.parse_known_args(argv)

    try:
        kv_overrides = _parse_kv_overrides(unknown)

        if args.payload:
            payload = _load_structured_file(args.payload)
            instances = payload.get("instances", [])
            params = payload.get("parameters", {})
            output_path = args.output_path or params.get("output_path")
            config = dict(params.get("config") or {})
        else:
            if not args.instances or not args.output_path:
                parser.error(
                    "Provide either --payload OR both --instances and --output-path."
                )
            instances = _expand_cli_instances(args.instances)
            output_path = args.output_path
            config = _load_structured_file(args.config) if args.config else {}

        # CLI key=value overrides take highest precedence
        config.update(kv_overrides)

        summary = run_inference(
            instances=instances,
            output_path=output_path,
            config=config,
        )
        print(json.dumps(summary, indent=2))
        return 0

    except Exception as exc:
        logger.error("SAM 3 inference failed: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sys.exit(main())
