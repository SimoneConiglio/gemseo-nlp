# Feedback for Uno's GEMSEO plugin (`unopy.gemseo`)

Uno ships its own GEMSEO plugin, `unopy.gemseo`, added to Uno's main branch in
[cvanaret/Uno#705](https://github.com/cvanaret/Uno/pull/705) and not yet in a PyPI
release. gemseo-nlp does not wrap Uno. This folder keeps the feedback prepared from our
benchmark for that plugin.

| File | Content | Status |
|---|---|---|
| `follow-up-issue.md` | Follow-up issue for the Uno repository: sparse Jacobians, equality tolerance, linear constraints, and a question on stopping | draft, not posted |
| `pr705-review-comments.md` | The same points as line-by-line review comments on #705 | draft, not posted |

Both drafts review Uno `main` at commit `5f89e40`. Their measurements come from the
exploratory Uno wrapper on the `spike-2026-12` branch of this repository, not from
`unopy.gemseo` itself.
