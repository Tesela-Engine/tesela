# Security policy

Tesela loads models, images and caches that you do not control, so it treats every one of them as hostile input: limits on elements,
memory and time per run, fallible allocations in the image decoders, no `unwrap` or `panic` on data from outside. A report that breaks
one of those guarantees is welcome.

## Supported versions

| Version | Supported |
|---|---|
| 0.0.x (pre-release) | Yes, the latest only |

## Reporting a vulnerability

Please do **not** open a public issue for a security problem. Use GitHub private reporting: on the repository, **Security → Report a
vulnerability**. If that is not available to you, write to cristiancamilorobledo@gmail.com.

Include the version or commit, the platform, the model or input (a synthetic file or a generator script is enough; no real personal
documents) and the impact you observed: crash, abort, unbounded memory or time, or wrong output.

## What to expect

- Acknowledgement within 7 days.
- A first assessment (accepted, needs more information, or not a vulnerability) within 14 days.
- A fix in the next release for confirmed issues, with credit in the changelog if you want it. Please give us a reasonable window
  before publishing details (coordinated disclosure).
