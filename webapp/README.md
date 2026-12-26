# Browser workbench

A React page for planning a check, running it and reading the stored results.

From the main folder, `make web` starts it on <http://127.0.0.1:4173> with made-up demo data. No server and no key are needed. By hand:

```bash
npm ci
npm run dev
npm test
npm run typecheck
```

The hosted copy talks to the Python service in `src/start/web`. A local page can plan a run against that service but not start one, because starting needs a Cloudflare Turnstile key. To run checks on your own machine, use the command line.

| Folder | What is in it |
|---|---|
| `src/features` | The screens |
| `src/contracts` | The types every screen uses |
| `src/adapters` | Demo data, and the connection to the Python service |
| `public/certification` | Stored benchmark results that one screen shows |
| `deploy` | How the [hosted copy](https://start-mrt-gateway.sapman.workers.dev) is run |

[How it is built](docs/architecture.md)
