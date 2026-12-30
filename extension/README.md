# Complaint Extractor — browser extension (Chrome / Edge, Manifest V3)

A small popup that sends a complaint narrative to **your own** Complaint Extractor service
and renders the six validated fields plus the raw JSON. It has no backend of its own, no
analytics, and no remote code: all assets are bundled here.

## Install (unpacked, developer mode)

1. Start the service locally first (from the repo root):

   ```bash
   # No model? Try the rule-based demo extractor:
   DEMO_MODE=1 uv run --group ml uvicorn serve.app:app --host 127.0.0.1 --port 8000
   ```

2. Open `chrome://extensions` (or `edge://extensions`).
3. Enable **Developer mode**.
4. Click **Load unpacked** and select this `extension/` directory.
5. Click the puzzle-piece icon and pin **Complaint Extractor** to the toolbar.

## Configure

Click the ⚙ button in the popup:

- **Service URL** — defaults to `http://localhost:8000`. For a remote server use its HTTPS
  base URL (no path). Thinking of the permission prompt: the extension asks for access to
  that single host only when you save a custom URL.
- **API key** — the value of `API_KEY` (or one of `API_KEYS`) configured on the server.
  Leave empty only when the server runs without a key (local use).

Press **Save**. The key and URL are stored in `chrome.storage.local` (this browser profile
only) and the key is sent as the `X-API-Key` header. **Forget key** removes it.

## Permissions and privacy

| Permission | Why |
|---|---|
| `storage` | Save the service URL, API key and last result locally. |
| `host_permissions: http://localhost/*, http://127.0.0.1/*` | Talk to a service running on your machine without a prompt. |
| `optional_host_permissions: http://*/*, https://*/*` | Only requested per-host when you save a custom Service URL. |

- No `content_scripts`, no `tabs` permission, no background service worker, no remote scripts.
- The narrative is sent only to the configured service URL. It is not stored by the extension.
- Popup scripts follow the Manifest V3 CSP: external `popup.js` / `popup.css`, no inline code,
  no `eval`, and DOM output is rendered with `textContent` only.
- If you expose the service on the public internet, put it behind HTTPS (reverse proxy), keep
  `API_KEY` set, and optionally restrict `CORS_ORIGINS` to your extension ID (see
  [`docs/PRODUCTION.md`](../docs/PRODUCTION.md)).

## Files

- `manifest.json` — MV3 manifest (permissions, popup, icons)
- `popup.html` / `popup.css` / `popup.js` — popup UI and client
- `icons/icon{16,32,48,128}.png` — toolbar/store icons
