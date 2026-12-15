# Training on the team's trainer

SFT of Granite 4.1 3B base on the plan's SFT data (`process_traces sft build` output: `train/*.parquet`,
`heldout/*.parquet`, `stats.json`). The trainer is torchtitan's native Granite model (trainstation PR 36), driven by
PR 42's `scripts/granite_sft_tt` and pinned to torchtitan @ `cddbec48`. That checkout is never changed: `tmax_tt` is
symlinked next to PR 42's `granite_tt` and selected as `tmax_tt:granite_3b_tmax_sft`.

| file | what |
|---|---|
| `tmax_tt/config_registry.py` | `granite_3b_tmax_sft`: 128K rows, PR 36's balanced packing, 1M tokens/step on 8 GPUs, PR 42 mix hyperparameters, held-out loss, checkpoints |
| `tmax_tt/data.py` | PR 36's packing loader made resumable: the checkpoint stores how many rows each rank has taken |
| `k8s/alex-sft.yaml` | one 8×MI355X node through the cluster's Kueue `market` queue; scaling to 0 releases it |
| `node_setup.sh` | once per node: torchtitan checkout, the pinned venv, the model dir (checked against the team's SHA256SUMS), data checksums |
| `smoke.sh` | 20 steps in two segments (10, then resume to 20) |
| `export_check.sh` | export a checkpoint to HF, serve it with vLLM 0.33 (PR 32 flags), check that the template renders the training prompt token for token, generate one turn |

## Steps

```bash
kubectl apply -f k8s/alex-sft.yaml
S=/mnt/shared/alex/sft-tmax
kubectl cp <sft data dir> alex-sft-0:$S/data/r13_granite42     # plus its .sha256 list next to it
for f in tmax_tt node_setup.sh smoke.sh export_check.sh; do kubectl cp $f alex-sft-0:$S/$f; done
kubectl exec alex-sft-0 -- bash $S/node_setup.sh
kubectl exec alex-sft-0 -- bash $S/smoke.sh smoke              # log: $S/logs/smoke.log
kubectl exec alex-sft-0 -- bash $S/export_check.sh smoke 20
kubectl scale statefulset alex-sft --replicas=0
```

## Smoke test (r13 data, one node, 2026-12-15)

- Training loss 1.70 → 1.24 over 20 steps, grad norm 24 → 3.1 (clipped at 1.0), held-out loss 1.69 → 1.45 → 1.20.
- 93 GiB of 288 per GPU; about 10.5 s per step, so about 5 h for 3 epochs (1,704 steps).
- A run resumed at step 10 matches an uninterrupted run at every step (loss and grad norm to 5 decimals). With PR
  36's loader, a resumed run replays the stream from its start.
- The exported model's served prompt is token-identical to the training rows; it stops on `<|im_end|>` (id 100257).

## Known limits

- **No HipKittens yet.** `FAST=1` needs a Primus-Turbo build against the venv's torch, which PR 42 notes is not
  reproducible from public sources. `FAST=0 SFT_FAST=0` uses stock attention. With stock attention every layer must
  recompute: 20 or 40 layers without recompute ran out of memory (PR 36's 20 assume torch.compile).
- **Logged MFU is too high.** torchtitan counts full causal attention over each 128K row, but a row holds several
  documents. Use tokens/s or step time.
