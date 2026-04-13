/**
 * GGUF HuggingFace Browser Extractor
 * ====================================
 * Run this inside chrome_javascript (or DevTools console) when you are on a
 * HuggingFace GGUF blob page, e.g.:
 *   https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/blob/main/model.gguf
 *
 * What it does
 * ------------
 * 1. Waits for the Metadata and Tensors tables to finish rendering.
 * 2. Clicks the "Ungroup by layer name" button if the tensors are still
 *    collapsed (fewer rows than TARGET_TENSORS).
 * 3. Extracts all metadata key/value pairs.
 * 4. Extracts every tensor row (name, shape, precision), deduplicating on
 *    name+shape to guard against any browser rendering glitches.
 * 5. POSTs the result as JSON to a local sink server (default port 8123).
 *    Chrome allows HTTPS pages to reach http://127.0.0.1 without mixed-content
 *    errors because localhost is treated as a secure origin.
 * 6. Returns a summary object so the caller can verify counts.
 *
 * Config
 * ------
 * Edit SINK_URL and TARGET_TENSORS to match your model repo if needed.
 *
 * Anti-detection notes
 * --------------------
 * - Call this function once per file. Do NOT loop across files in one call.
 * - Add 5-9 s of random sleep between files at the orchestrator level.
 * - Reuse the same browser tab (navigate, don't open new tabs).
 */

"use strict";

return await (async () => {

  // ── config ────────────────────────────────────────────────────────────────
  const SINK_URL      = "http://127.0.0.1:8123/save";
  const TARGET_TENSORS = 658;   // expected tensor count; adjust per model
  const POLL_MS       = 400;    // polling interval while waiting for DOM
  const TABLE_TIMEOUT = 45_000; // ms to wait for tables to appear
  const EXPAND_TIMEOUT = 30_000; // ms to wait for ungroup to complete

  // ── utilities ─────────────────────────────────────────────────────────────
  const sleep = ms => new Promise(r => setTimeout(r, ms));

  const waitFor = async (fn, label, timeout) => {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
      const v = fn();
      if (v) return v;
      await sleep(POLL_MS);
    }
    throw new Error(`Timeout (${timeout}ms) waiting for: ${label}`);
  };

  const getRows = () =>
    document.querySelectorAll("table")[1]?.querySelectorAll("tr") ?? [];

  // ── step 1: wait for both tables ──────────────────────────────────────────
  await waitFor(
    () => document.querySelectorAll("table").length >= 2,
    "metadata + tensors tables",
    TABLE_TIMEOUT
  );

  // ── step 2: ungroup tensors if still collapsed ────────────────────────────
  if (getRows().length < TARGET_TENSORS) {
    const btn = document.querySelector('button[title="Ungroup by layer name"]');
    if (btn) {
      btn.click();
      await waitFor(
        () => getRows().length >= TARGET_TENSORS,
        `tensor row count >= ${TARGET_TENSORS}`,
        EXPAND_TIMEOUT
      );
    }
  }

  // ── step 3: extract tensors ───────────────────────────────────────────────
  const tensors = [];
  const seen   = new Set();

  for (const row of getRows()) {
    const cells = [...row.querySelectorAll("th, td")];
    if (cells.length < 3) continue;

    const name      = cells[0].textContent.trim();
    // Normalise non-breaking / narrow spaces that HF inserts into numbers
    const shape     = cells[1].textContent
      .trim()
      .replace(/[\u00a0\u2009\u202f\u2007]/g, " ")
      .replace(/\s+/g, " ");
    const precision = cells[2].textContent.trim();

    if (!name || !shape || !precision) continue;
    if (name === "Tensors") continue; // header row

    const key = `${name}|${shape}`;
    if (seen.has(key)) continue;
    seen.add(key);

    tensors.push({ name, shape, precision });
  }

  // ── step 4: extract metadata ──────────────────────────────────────────────
  const metadata   = {};
  const metaTable  = document.querySelectorAll("table")[0];

  if (metaTable) {
    for (const row of metaTable.querySelectorAll("tr")) {
      const cells = [...row.querySelectorAll("th, td")];
      if (cells.length < 2) continue;
      const k = cells[0].textContent.trim();
      const v = cells[1].textContent.trim();
      if (!k || k === "Metadata" || k === "Value") continue;
      metadata[k] = v;
    }
  }

  // ── step 5: build payload ─────────────────────────────────────────────────
  const filename = location.pathname.split("/").pop(); // e.g. model.gguf

  const payload = {
    filename,
    source_url:     location.href,
    extracted_at:   new Date().toISOString(),
    tensor_count:   tensors.length,
    metadata_count: Object.keys(metadata).length,
    metadata,
    tensors,
  };

  // ── step 6: POST to local sink ────────────────────────────────────────────
  const resp = await fetch(SINK_URL, {
    method:  "POST",
    headers: { "Content-Type": "application/json" },
    body:    JSON.stringify({ filename, payload: JSON.stringify(payload) }),
  });

  if (!resp.ok) {
    const text = await resp.text().catch(() => "");
    throw new Error(`Sink returned HTTP ${resp.status}: ${text}`);
  }

  const sinkResult = await resp.json();

  return {
    status:         "done",
    filename,
    tensor_count:   tensors.length,
    metadata_count: Object.keys(metadata).length,
    sink:           sinkResult,
  };

})();
