#!/usr/bin/env python3
"""Extract GGUF metadata (tensor info, chat template, etc.) from HuggingFace files."""

import argparse
import json
import os
import random
import re
import struct
import sys
import time
from pathlib import Path

import requests

GGUF_MAGIC = 0x46554747  # "GGUF" in little-endian (G=0x47, G=0x47, U=0x55, F=0x46)
HF_API_URL = "https://huggingface.co/api/models/{repo_id}"
HF_RESOLVE_URL = "https://huggingface.co/{repo_id}/resolve/main/{filename}"

KNOWN_QUANT_ORDER = [
    "MXFP4_MOE",
    "MXFP4",
    "Q8_0",
    "Q8_K_XL",
    "Q8_K",
    "Q6_K_XL",
    "Q6_K",
    "Q5_K_XL",
    "Q5_K_M",
    "Q5_K_S",
    "Q4_K_XL",
    "Q4_K_M",
    "Q4_K_S",
    "Q3_K_XL",
    "Q3_K_M",
    "Q3_K_S",
    "Q2_K_XL",
    "Q2_K",
    "IQ4_XL",
    "IQ4_XS",
    "IQ4_NL",
    "IQ3_XXS",
    "IQ3_S",
    "IQ2_M",
    "IQ2_XXS",
    "BF16",
    "F32",
    "F16",
]

GGUF_TYPE_MAP = {
    0: "UINT8",
    1: "INT8",
    2: "UINT16",
    3: "INT16",
    4: "UINT32",
    5: "INT32",
    6: "FLOAT32",
    7: "BOOL",
    8: "STRING",
    9: "ARRAY",
    10: "UINT64",
    11: "INT64",
    12: "FLOAT64",
}

GGML_TYPE_MAP = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "IQ1_M",
    30: "BF16",
    32: "Q4_0_4_4",
    33: "Q4_0_4_8",
    34: "Q4_0_8_8",
}


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def _auth_headers() -> dict:
    token = _hf_token()
    return {"Authorization": f"Bearer {token}"} if token else {}


def normalize_repo_id(repo_arg: str) -> str:
    repo = repo_arg.strip()
    if repo.startswith("https://huggingface.co/"):
        repo = repo[len("https://huggingface.co/") :]
        for suffix in ("/tree/main", "/blob/main", "/resolve/main"):
            if suffix in repo:
                repo = repo.split(suffix, 1)[0]
        repo = repo.strip("/")
    return repo.rstrip("/")


def quant_sort_key(filename: str):
    stem = Path(filename).name
    for index, token in enumerate(KNOWN_QUANT_ORDER):
        if token in stem:
            return (index, stem)
    return (len(KNOWN_QUANT_ORDER), stem)


def list_repo_gguf_files(repo_id: str):
    api_url = HF_API_URL.format(repo_id=repo_id)
    resp = requests.get(api_url, headers=_auth_headers(), timeout=60)
    resp.raise_for_status()
    data = resp.json()
    files = []
    for sibling in data.get("siblings", []):
        filename = sibling.get("rfilename")
        if isinstance(filename, str) and filename.lower().endswith(".gguf"):
            files.append(filename)
    return sorted(set(files), key=quant_sort_key)


class GGUFReader:
    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def read_uint8(self):
        val = struct.unpack_from("<B", self.data, self.offset)[0]
        self.offset += 1
        return val

    def read_int8(self):
        val = struct.unpack_from("<b", self.data, self.offset)[0]
        self.offset += 1
        return val

    def read_uint16(self):
        val = struct.unpack_from("<H", self.data, self.offset)[0]
        self.offset += 2
        return val

    def read_int16(self):
        val = struct.unpack_from("<h", self.data, self.offset)[0]
        self.offset += 2
        return val

    def read_uint32(self):
        val = struct.unpack_from("<I", self.data, self.offset)[0]
        self.offset += 4
        return val

    def read_int32(self):
        val = struct.unpack_from("<i", self.data, self.offset)[0]
        self.offset += 4
        return val

    def read_uint64(self):
        val = struct.unpack_from("<Q", self.data, self.offset)[0]
        self.offset += 8
        return val

    def read_int64(self):
        val = struct.unpack_from("<q", self.data, self.offset)[0]
        self.offset += 8
        return val

    def read_float32(self):
        val = struct.unpack_from("<f", self.data, self.offset)[0]
        self.offset += 4
        return val

    def read_float64(self):
        val = struct.unpack_from("<d", self.data, self.offset)[0]
        self.offset += 8
        return val

    def read_string(self):
        length = self.read_uint64()
        val = self.data[self.offset : self.offset + length].decode(
            "utf-8", errors="replace"
        )
        self.offset += length
        return val

    def read_value(self, gguf_type):
        if gguf_type == 0:  # UINT8
            return self.read_uint8()
        elif gguf_type == 1:  # INT8
            return self.read_int8()
        elif gguf_type == 2:  # UINT16
            return self.read_uint16()
        elif gguf_type == 3:  # INT16
            return self.read_int16()
        elif gguf_type == 4:  # UINT32
            return self.read_uint32()
        elif gguf_type == 5:  # INT32
            return self.read_int32()
        elif gguf_type == 6:  # FLOAT32
            return self.read_float32()
        elif gguf_type == 7:  # BOOL
            return self.read_uint8() != 0
        elif gguf_type == 8:  # STRING
            return self.read_string()
        elif gguf_type == 9:  # ARRAY
            elem_type = self.read_uint32()
            count = self.read_uint64()
            if elem_type == 8:  # array of strings
                return [self.read_string() for _ in range(count)]
            elif elem_type == 0:  # array of uint8
                return [self.read_uint8() for _ in range(count)]
            elif elem_type == 1:  # array of int8
                return [self.read_int8() for _ in range(count)]
            elif elem_type == 2:  # array of uint16
                return [self.read_uint16() for _ in range(count)]
            elif elem_type == 3:  # array of int16
                return [self.read_int16() for _ in range(count)]
            elif elem_type == 4:  # array of uint32
                return [self.read_uint32() for _ in range(count)]
            elif elem_type == 5:  # array of int32
                return [self.read_int32() for _ in range(count)]
            elif elem_type == 6:  # array of float32
                return [self.read_float32() for _ in range(count)]
            elif elem_type == 7:  # array of bool
                return [self.read_uint8() != 0 for _ in range(count)]
            elif elem_type == 10:  # array of uint64
                return [self.read_uint64() for _ in range(count)]
            elif elem_type == 11:  # array of int64
                return [self.read_int64() for _ in range(count)]
            elif elem_type == 12:  # array of float64
                return [self.read_float64() for _ in range(count)]
            else:
                return [f"unsupported_elem_type_{elem_type}" for _ in range(count)]
        elif gguf_type == 10:  # UINT64
            return self.read_uint64()
        elif gguf_type == 11:  # INT64
            return self.read_int64()
        elif gguf_type == 12:  # FLOAT64
            return self.read_float64()
        else:
            return f"UNKNOWN_TYPE_{gguf_type}"


def parse_gguf_header(
    data: bytes, filename: str, repo_id: str | None = None, source_url: str | None = None
):
    reader = GGUFReader(data)

    magic = reader.read_uint32()
    if magic != GGUF_MAGIC:
        return {"error": f"Invalid GGUF magic: {hex(magic)}", "filename": filename}

    version = reader.read_uint32()
    tensor_count = reader.read_uint64()
    metadata_kv_count = reader.read_uint64()

    result = {
        "repo_id": repo_id,
        "filename": filename,
        "source_url": source_url,
        "gguf_version": version,
        "tensor_count": tensor_count,
        "metadata_kv_count": metadata_kv_count,
        "metadata_count": metadata_kv_count,
        "metadata": {},
        "tensors": [],
    }

    # Read metadata key-value pairs
    for _ in range(metadata_kv_count):
        key = reader.read_string()
        value_type = reader.read_uint32()
        value = reader.read_value(value_type)
        result["metadata"][key] = value

    # Read tensor info
    for _ in range(tensor_count):
        name = reader.read_string()
        n_dims = reader.read_uint32()
        dims = [reader.read_uint64() for _ in range(n_dims)]
        dtype = reader.read_uint32()
        offset = reader.read_uint64()

        dtype_name = GGML_TYPE_MAP.get(dtype, f"UNKNOWN({dtype})")

        result["tensors"].append(
            {
                "name": name,
                "shape": dims,
                "precision": dtype_name,
                "dtype_id": dtype,
            }
        )

    return result


def download_gguf_header(repo_id: str, filename: str, max_bytes=16 * 1024 * 1024):
    url = HF_RESOLVE_URL.format(repo_id=repo_id, filename=filename)

    # Attempt 1: direct HTTP range request — fast for standard CDN-backed repos.
    try:
        headers = {**_auth_headers(), "Range": f"bytes=0-{max_bytes - 1}"}
        resp = requests.get(url, headers=headers, timeout=60, stream=True, allow_redirects=True)
        resp.raise_for_status()
        data = b""
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            data += chunk
            if len(data) >= max_bytes:
                break
        return data, url
    except Exception as e:
        print(f"  Direct range request failed for {filename}: {e}", file=sys.stderr)
        print("  Retrying via HfFileSystem (handles Xet-backed repos)…", file=sys.stderr)

    # Attempt 2: HfFileSystem — transparently handles Xet storage, LFS, and
    # gated repos when HF_TOKEN is set.  Reads only the first max_bytes via
    # fsspec's buffered range-read, so the full file is never fetched.
    try:
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=_hf_token())
        with fs.open(f"{repo_id}/{filename}", "rb") as fh:
            data = fh.read(max_bytes)
        return data, url
    except Exception as e:
        print(f"Error downloading {filename}: {e}", file=sys.stderr)
        return None, url


def truncate_value(val, max_len=200):
    s = str(val)
    if len(s) > max_len:
        return s[:max_len] + "...[truncated]"
    return s


def resolve_requested_files(all_files, requested_files):
    basename_map = {}
    for filename in all_files:
        basename_map.setdefault(Path(filename).name, filename)

    resolved = []
    missing = []
    for request in requested_files:
        candidate = basename_map.get(request) or basename_map.get(Path(request).name)
        if candidate is None and request in all_files:
            candidate = request
        if candidate is None:
            missing.append(request)
            continue
        if candidate not in resolved:
            resolved.append(candidate)

    if missing:
        raise SystemExit(f"Unknown GGUF files requested: {', '.join(missing)}")
    return resolved


def interactive_select(all_files):
    print("Available GGUF files:")
    for index, filename in enumerate(all_files, start=1):
        print(f"{index:3d}. {filename}")

    while True:
        choice = input(
            "Select files (number, range, comma list, A=all, Q=quit): "
        ).strip()
        if not choice:
            continue
        upper = choice.upper()
        if upper in {"Q", "QUIT"}:
            return []
        if upper in {"A", "ALL"}:
            return list(all_files)

        selected = []
        try:
            for token in choice.split(","):
                token = token.strip()
                if not token:
                    continue
                if "-" in token:
                    start_text, end_text = token.split("-", 1)
                    start = int(start_text)
                    end = int(end_text)
                    if start < 1 or end < start:
                        raise ValueError
                    selected.extend(all_files[start - 1 : end])
                else:
                    index = int(token)
                    if index < 1:
                        raise ValueError
                    selected.append(all_files[index - 1])
        except (ValueError, IndexError):
            print("Invalid selection, try again.", file=sys.stderr)
            continue

        deduped = []
        for filename in selected:
            if filename not in deduped:
                deduped.append(filename)
        return deduped


def write_result(output_dir: Path, filename: str, payload: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{Path(filename).name}.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description="Extract GGUF header metadata and tensor maps from a Hugging Face repo"
    )
    parser.add_argument("repo", help="Hugging Face repo ID or URL")
    parser.add_argument(
        "-a",
        "--all",
        action="store_true",
        help="Fetch all GGUF files without prompting",
    )
    parser.add_argument(
        "-f",
        "--file",
        action="append",
        dest="files",
        help="Target a specific .gguf file (can be repeated)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Save each result as a separate JSON in DIR",
    )
    parser.add_argument(
        "--min-delay",
        type=float,
        default=2.0,
        help="Minimum delay between files in seconds",
    )
    parser.add_argument(
        "--max-delay",
        type=float,
        default=6.0,
        help="Maximum delay between files in seconds",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="HuggingFace API token (overrides HF_TOKEN env var; needed for gated / Xet repos)",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=16 * 1024 * 1024,
        help="Maximum header bytes to request per GGUF file",
    )
    args = parser.parse_args()

    if args.token:
        os.environ["HF_TOKEN"] = args.token

    repo_id = normalize_repo_id(args.repo)
    all_files = list_repo_gguf_files(repo_id)
    if not all_files:
        raise SystemExit(f"No GGUF files found in {repo_id}")

    if args.files:
        target_files = resolve_requested_files(all_files, args.files)
    elif args.all:
        target_files = all_files
    else:
        target_files = interactive_select(all_files)

    if not target_files:
        return 0

    delay_min = min(args.min_delay, args.max_delay)
    delay_max = max(args.min_delay, args.max_delay)
    results = {}

    for index, filename in enumerate(target_files, start=1):
        print(f"Processing {index}/{len(target_files)} {filename}...", file=sys.stderr)
        data, source_url = download_gguf_header(repo_id, filename, args.max_bytes)
        if data is None:
            results[filename] = {
                "repo_id": repo_id,
                "filename": filename,
                "source_url": source_url,
                "error": "download_failed",
            }
            continue

        parsed = parse_gguf_header(data, filename, repo_id=repo_id, source_url=source_url)
        results[filename] = parsed

        if args.output:
            out_path = write_result(args.output, filename, parsed)
            print(f"wrote {out_path}", file=sys.stderr)

        if index < len(target_files):
            time.sleep(random.uniform(delay_min, delay_max))

    if args.output:
        aggregate_path = args.output / f"{repo_id.replace('/', '__')}_results.json"
        aggregate_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"wrote {aggregate_path}", file=sys.stderr)
    else:
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
