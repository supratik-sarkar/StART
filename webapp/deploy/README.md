# Hosting

These files run the [hosted copy](https://start-mrt-gateway.sapman.workers.dev). You do not need them to use StART.

| Part | What it does |
|---|---|
| `cloudflare/` | Serves the page and passes API calls on, signed with a shared secret |
| `origin/deploy.py` | Copies this repository to a Linux ARM64 server and starts the Python service behind nginx |
| `origin/provision_webllm_model.py` | Downloads the files of a small browser model to that server and checks each against `webllm_model_manifest.json`. The page does not use this model at the moment |
| `build_frontend.py` | Builds the page with the public settings in `cloudflare/public_frontend_config.json` |

`origin.example.com` stands for the server's own name in all of these files. The secret is set as `START_ORIGIN_SECRET` and is never stored here.

```bash
python webapp/deploy/origin/deploy.py --ip SERVER_IP
VITE_START_MODEL_BASE=https://SERVER/webllm-models/SmolLM2-1.7B-Instruct-q4f16_1-MLC python webapp/deploy/build_frontend.py
cd webapp/deploy/cloudflare && npx wrangler deploy --var ORACLE_ORIGIN_URL:https://SERVER
```
