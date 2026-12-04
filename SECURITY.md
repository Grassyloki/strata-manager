# Security policy

Report a vulnerability privately through GitHub: **Security → Report a
vulnerability** on this repository. Please do not open a public issue for it.

Supported: the latest release (tag) and `main`.

In scope: anything that lets a client without a valid API key use or control
the router, read or change another client's data, start swaps, or make the
service account (or root, through `strata_manager.py`) run code it should not.
The model engines themselves (Strata, Project Maya) are separate projects.

See [README.md#security-model](README.md#security-model) for how the router
is meant to be deployed (keys on, no TLS of its own: use a TLS proxy or a VPN
across untrusted networks).
