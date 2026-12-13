# Lab config: flashnext-lab.json

Copy of the production config `/root/strata-ab/configs/flashnext-0212-prod11-park.json` (image
`strata-gfx906:0.1.58-0212-k14park-vis`, used by `strata-flashnext` on :8000) for the lab bench runs of
`lab/STRATA-LAB.md` Part 2. Only the changes below; everything else (model, pack, layer split, kv, spec/MTP,
arena, env tuning, vision) is byte-for-byte the production value.

| key | production | lab | why |
|---|---|---|---|
| `env.STRATA_PARK_DIR` | `/park` | removed | Disk parking off: lab jobs have no `/park` mount and never write to the production park directory. Without this variable `park_store.hpp` keeps parked conversations in ordinary RAM. |
| `env.STRATA_PARK_DIR_MIN_FREE_GIB` | `16` | removed | Only read when `STRATA_PARK_DIR` is set; no parking, no filesystem space check. |
| `env.STRATA_PARK_SWAP` | `2` | removed | Only read when `STRATA_PARK_DIR` is set (pages a parked image's checkpoints to swap). |
| `log` | `/logs/strata-engine.log` | `/scratch/logs/strata-engine.log` | `/logs` is a production host mount; `/scratch` is the only rw path a lab `strata` job has. The directory is created before the run. |
| `expert_profile_save` | `/data/expert-profile-learned.bin` | `/scratch/data/expert-profile-learned.bin` | `/data` is mounted **read-only** in lab jobs, so the engine's learned expert profile must go to `/scratch/data/`. |

Kept on purpose: `--conversation-cache-mib 98304` and the conversation-cache limits (that is the in-RAM
conversation cache between requests, not disk parking; benches send fresh requests), `--pack`, `--native`,
`--ple-gguf`, `--mtp`, `--expert-profile`, `--mtp-draft-vocab` (all read-only under `/models`, `/data` or the
image's `/src/data`), `--vision` and the vision reader (`/src/build-906/strata-vision{-hip}`, read-only image
files; started only for image requests). No `/park` mount and no `nofile` ulimit are needed.

Run it with `lab/strata/bench.py` (`--build image` for build A, `--build /scratch/build/<id>` for build B).
