# EvoMA: Evolving Entity Memory Agent for Consistent Long Video Generation

[Project page](https://yfbacc.github.io/EvoMA/)

This repository currently contains the EvoMA project page and presentation assets, including the complete demo and four comparison videos.

## Repository layout

- `docs/`: project page, images, complete HLS video streams, and bundled playback dependencies.
- The repository root is reserved for project documentation and the research implementation.

## Project page deployment

In Settings > Pages, select **Deploy from a branch**, **main**, and **/docs**. The `docs/.nojekyll` file disables Jekyll processing. The page is published at https://yfbacc.github.io/EvoMA/ (without `/docs` in the URL).

The website has no build step. Keep all files and subdirectories inside `docs/` together. Website updates are published after committing them to `main`. Original full-size source MP4s are not required for deployment.

## Local preview

From the repository root, run:

```sh
python3 -m http.server 8765 --bind 127.0.0.1 --directory docs
```

Open http://127.0.0.1:8765/. HLS playback requires an HTTP server; opening `index.html` directly as a local file is not a reliable preview.
