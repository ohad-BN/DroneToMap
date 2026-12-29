# Contributing

## Branches

| Branch | Purpose |
|---|---|
| `main` | The shared, working version. It changes only through pull requests. |
| `devenav` | Einav: C++/CUDA engine, reconstruction quality (`native/`, `src/d2m/{gs,pose,osv}`) |
| `devohad` | Ohad: server, website and simulator (`src/d2m/{api,collision}`, `frontend/`) |

## Making a change

1. Start from the current `main`:

   ```
   git switch devenav
   git fetch origin
   git merge origin/main
   ```

2. Commit small steps. Begin the message with the kind of change: `feat:`, `fix:`, `docs:`, `test:` or `refactor:`.
3. Run the [tests](docs/TESTING.md). If you changed the C++ engine, run `native/tests` too: GitHub cannot, as it has no GPU.
4. Push, open a pull request into `main`, and ask the other author for a review.
5. Merge with **Create a merge commit** once it is approved and the checks are green. Then both branches merge `main` again.

## Conventions

- Metres, right-handed east-north-up axes, quaternions as `w, x, y, z`.
- Files between stages have a Pydantic model that validates them. When a format changes, change its model and tests too.
- After changing the API, run `d2m-api openapi`; a test checks that `docs/api/openapi.json` is current.
- A claim about quality or speed comes with a measurement: PSNR, SSIM, training time, peak memory and splat count, on the
  same clip and GPU as what it is compared with.
- Do not copy or translate code from Spirula Studio (GPL-3.0). List the source of any published method you implement.
- Recordings, models and caches stay out of Git.
