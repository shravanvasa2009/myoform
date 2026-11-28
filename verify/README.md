# verify

Verification harnesses (V01-V16 in the workspace docs/methodology/validation). Each subfolder has a
`reference/` directory (protected: published benchmark values with their source) and a runner that writes
`results/v<NN>_*.json`. `uv run python -m myoform.verify --suite core|mech|coupling|imaging|all`.
