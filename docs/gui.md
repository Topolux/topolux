# Desktop interface

```
pip install "topolux[gui]"
topolux gui survey          # or the topolux-gui launcher
```

The window has the project settings on the left and four tabs on the right.

- **Settings (left):** the most used options are on the first page, every other
  option is in its section. Each field shows the help text of its option.
  A value is checked when you leave its field, and changes are saved to `topolux.toml` before a run.
- **Run:** overall progress, a table with the state, progress and time of each
  stage, and the log. **Run** (F5) continues from the cache, **Run all
  again** reruns every stage and **Stop** ends the run at the next safe point.
- **Outputs:** the files of finished stages; double-click opens one.
- **Preview:** the DSM, DTM and orthomosaic previews.
- **Project file:** the TOML text of the project, editable; **Apply** checks
  and loads it.

The toolbar has New, Open, Save, Run, Run all again, Stop, Report (opens the
HTML report), Output folder and COLMAP. COLMAP shows which COLMAP is in use
and, on Windows, downloads the official build. On the first start on Windows
with an NVIDIA GPU and no COLMAP, the window offers that download with a
progress bar; see [Install](install.md#colmap).

The window uses the same pipeline as the command line, so a project can be
started in one and continued in the other.
