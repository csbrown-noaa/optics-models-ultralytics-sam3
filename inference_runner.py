"""
inference_runner.py - Thin Airflow / Cloud Batch Bridge

Bridges Airflow / Google Cloud Batch jobs directly into `app.execute_payload()`
without spawning a background HTTP server.

Dependency hierarchy:
    inference_runner.py (Airflow / Cloud Batch bridge)
        └── app.py (Vertex AI serving + contract validation + GCS staging)
                └── model.py (Pure-local scientific inference engine)

Responsibilities:
  1. Resolve the single-batch `{instances, parameters}` payload path from
     `--payload` or the `INPUT_FILE` environment variable.
  2. Load the payload JSON from GCS (`gs://...`) or local/FUSE disk.
  3. Invoke `app.execute_payload(payload)` directly in-process.
  4. Write the execution summary to `run_summary.json` inside `output_path`.
  5. Print the summary to stdout and exit 0 on success or 1 on failure.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import app


logger = logging.getLogger(__name__)

INPUT_FILE_ENV_VAR = "INPUT_FILE"
SUMMARY_FILENAME = "run_summary.json"


def load_json_from_path(uri_or_path: str) -> Dict[str, Any]:
    """Load a JSON object from either a GCS URI or a local/FUSE file path."""
    if app.is_gcs_uri(uri_or_path):
        logger.info("[RUNNER] Fetching JSON payload from GCS: %s", uri_or_path)
        client = app.get_gcs_client()
        bucket_name, blob_path = app.parse_gcs_uri(uri_or_path)
        blob = client.bucket(bucket_name).blob(blob_path)
        if not blob.exists():
            raise FileNotFoundError(f"Payload not found in GCS: {uri_or_path}")
        raw_text = blob.download_as_text(encoding="utf-8")
    else:
        local_path = Path(uri_or_path).expanduser().resolve()
        logger.info("[RUNNER] Reading local JSON payload: %s", local_path)
        if not local_path.exists():
            raise FileNotFoundError(f"Payload file not found: {local_path}")
        raw_text = local_path.read_text(encoding="utf-8")

    data = json.loads(raw_text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {uri_or_path}, got {type(data).__name__}.")
    return data


def write_summary_to_output_path(summary: Dict[str, Any], output_path: str) -> str:
    """Write `run_summary.json` into `output_path` (GCS prefix or local/FUSE directory)."""
    serialized = json.dumps(summary, indent=2)
    if app.is_gcs_uri(output_path):
        bucket_name, base_prefix = app.parse_gcs_uri(output_path)
        base_prefix = base_prefix.rstrip("/")
        blob_path = f"{base_prefix}/{SUMMARY_FILENAME}" if base_prefix else SUMMARY_FILENAME
        client = app.get_gcs_client()
        blob = client.bucket(bucket_name).blob(blob_path)
        blob.upload_from_string(serialized, content_type="application/json")
        dest_uri = f"gs://{bucket_name}/{blob_path}"
        logger.info("[RUNNER] Uploaded run summary to %s", dest_uri)
        return dest_uri

    dest = Path(output_path).expanduser().resolve() / SUMMARY_FILENAME
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(serialized, encoding="utf-8")
    logger.info("[RUNNER] Wrote run summary to %s", dest)
    return str(dest)


def _resolve_payload_location(cli_payload: Optional[str]) -> str:
    """Resolve payload path from `--payload` CLI flag or `INPUT_FILE` env var."""
    if cli_payload:
        return cli_payload
    env_val = os.environ.get(INPUT_FILE_ENV_VAR)
    if env_val:
        logger.info("[RUNNER] Using payload path from env var %s=%s", INPUT_FILE_ENV_VAR, env_val)
        return env_val
    raise ValueError(
        f"No payload path provided. Pass --payload or set {INPUT_FILE_ENV_VAR}."
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cloud Batch direct inference runner for the Optics sparse model contract."
    )
    parser.add_argument(
        "--payload",
        type=str,
        default=None,
        help="GCS URI or local path to the {instances, parameters} JSON payload.",
    )
    args = parser.parse_args(argv)

    logger.info("==================================================")
    logger.info("  Starting Optics Cloud Batch Inference Runner    ")
    logger.info("==================================================")

    try:
        payload_location = _resolve_payload_location(args.payload)
        payload = load_json_from_path(payload_location)
        summary = app.execute_payload(payload)

        write_summary_to_output_path(summary, summary["output_path"])

        print(json.dumps(summary, indent=2), flush=True)
        logger.info("[RUNNER] Job complete. Exiting 0.")
        return 0

    except Exception as exc:
        logger.exception("[RUNNER] Inference job failed: %s", exc)
        return 1


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    sys.exit(main())
