# src/myoform

Packages are created by the track that owns them (see ARCHITECTURE.md and the workspace CLAUDE.md).
Track 0 writes `contracts/` first (interfaces plus stubs that raise NotImplementedError with the task ID),
so every track can build against the others from day one. Replace stubs, never fake them.
