# gguf-extract

Extract GGUF metadata, tensor tables, and quantization recipes from HuggingFace GGUF repos.

## What it does

- **API extractor** (`extract_gguf.py`) — Downloads only the GGUF header bytes via HTTP Range requests (or HfFileSystem fallback for Xet-backed repos) and returns full metadata + tensor maps as JSON. No full-file download needed.
- **Browser extractor** (`extract.js` + `sink_server.py`) — For repos where the API path isn't sufficient, extracts data directly from the HuggingFace blob page via Chrome MCP and a local sink server.

## Quick start

```bash
# Install dependency
pip install requests huggingface_hub

# Extract from a public repo
python3 extract_gguf.py https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF \
  -f "Llama-3.2-1B-Instruct-Q4_K_M.gguf"

# Extract from a gated/Xet-backed repo
python3 extract_gguf.py https://huggingface.co/<org>/<repo> \
  --token hf_xxxxxxxxxxxxx \
  -a

# Save results to files
python3 extract_gguf.py <repo> -a -o ./output
```

## API extractor options

```
usage: extract_gguf.py [-h] [-a] [-f FILES] [-o OUTPUT]
                       [--min-delay MIN_DELAY] [--max-delay MAX_DELAY]
                       [--token TOKEN] [--max-bytes MAX_BYTES]
                       repo

positional arguments:
  repo                  HuggingFace repo ID or URL

options:
  -a, --all             Fetch all GGUF files without prompting
  -f, --file FILES      Target a specific .gguf file (repeatable)
  -o, --output OUTPUT   Save each result as a separate JSON in DIR
  --token TOKEN         HF token (for gated / Xet repos)
  --max-bytes MAX_BYTES Maximum header bytes to request per file (default 16MB)
```

## Output format

```json
{
  "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF",
  "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
  "gguf_version": 3,
  "tensor_count": 147,
  "metadata_kv_count": 35,
  "metadata": {
    "general.architecture": "llama",
    "tokenizer.chat_template": "...",
    ...
  },
  "tensors": [
    { "name": "token_embd.weight", "shape": [2048, 128256], "precision": "Q4_K", "dtype_id": 12 },
    ...
  ]
}
```

## Browser extractor

For repos where the API path doesn't capture everything (dynamic pages, custom layouts):

1. Start the sink server:
   ```bash
   python3 sink_server.py
   ```

2. Navigate to the HF blob page in Chrome and run `extract.js` via `chrome_javascript` or DevTools console.

3. The script extracts metadata and tensors from the rendered page and POSTs results to the local sink.

## Recipe generation

Convert extracted JSON to llama.cpp tensor-type override files:

```bash
python3 build_tensor_type_files.py --recipes-dir ./output --output-dir ./tensor-types
```

## Requirements

| Dependency | Purpose |
|---|---|
| Python 3.8+ | Runtime |
| requests | HTTP Range requests |
| huggingface_hub | Xet/LFS fallback (optional) |
| Chrome MCP | Browser extractor path (optional) |

## License

MIT
