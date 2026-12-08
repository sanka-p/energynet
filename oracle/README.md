# JS Reference Oracle Harness (`oracle/`)

Headless Node.js drivers that execute the original JavaScript digital-twin engines to generate golden JSON fixtures under `tests/data/oracle/`. Pytest never invokes Node; regenerating goldens is a manual developer step.

## Rules

- **Never modify `archive/Energy-Net-sivasthigan`.** Never run `git checkout`, `stash`, `reset`, or `worktree` in that repository.
- Always copy the link-level sources (`sanka` working tree, which includes uncommitted ATmega328P changes) into a temporary scratch directory, and extract the network-level sources from `feature/deployment_nrf` via `git archive`.

## Regenerating Link-Level Goldens (Phases 1 and 2)

Requires Node v24 (`~/.nvm/versions/node/v24.19.0/bin/node`). Zero DOM stubs are required for `etxPolicySim.js`; only a `{"type":"module"}` `package.json` is needed in the scratch directory.

```bash
SCRATCH=/tmp/energynet-oracle-linklevel
rm -rf "$SCRATCH" && mkdir -p "$SCRATCH"
cp -r ../archive/Energy-Net-sivasthigan/digital-twin/src "$SCRATCH/src"
printf '{"type":"module"}\n' > "$SCRATCH/package.json"

NODE=~/.nvm/versions/node/v24.19.0/bin/node
"$NODE" oracle/linklevel.mjs \
  --src "$SCRATCH/src" \
  --spec oracle/specs_single_hop.json \
  --out tests/data/oracle/linklevel_single_hop.json

"$NODE" oracle/linklevel.mjs \
  --src "$SCRATCH/src" \
  --spec oracle/specs_two_hop.json \
  --out tests/data/oracle/linklevel_two_hop.json
```

## Regenerating Network-Level Goldens (Phase 3)

```bash
SCRATCH=/tmp/energynet-oracle-network
rm -rf "$SCRATCH" && mkdir -p "$SCRATCH"
git -C ../archive/Energy-Net-sivasthigan archive feature/deployment_nrf digital-twin | tar -x -C "$SCRATCH"
NODE=~/.nvm/versions/node/v24.19.0/bin/node
"$NODE" oracle/network.mjs \
  --root "$SCRATCH/digital-twin" \
  --spec oracle/specs_network.json \
  --out tests/data/oracle/network_traces.json \
  --rng-out tests/data/oracle/network_rng_vectors.json
```
