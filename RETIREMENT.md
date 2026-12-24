# LoRAFactory 0.5.1 · Production methods

This amendment takes precedence over [specification v1.2](LoRAFactory.md) wherever it requires Cross-LoRA, Trans-LoRA or transfer kit production. This includes §§1.3, 4.4–4.7, 6.4, 12 and 13, including the worker and approval rules in §§13.9–13.10. The original specification and prior test reports remain historical records. All unrelated requirements continue to apply.

## Operator contract

Direct SFT is the only way to produce a new adapter in LoRAFactory. Operators can still import compatible adapters. Released adapters from either retired method remain available for benchmarking with the same identity, base, lineage and access rules. The change preserves private candidates, approval history, observations and matched comparisons. Administrators retain inspection and export of existing kits under the existing access controls. A kit cannot be prepared, imported or used for training.

The web UI, MCP catalogue, workers and bulk jobs no longer offer either retired method. Removed HTTP commands return 410. A retired method supplied to a retained factory command gives a validation error (400). Existing plans cannot be retried, cloned for execution or resumed with a retired method. This includes a Direct SFT plan that also requests kit preparation. Review a fresh Direct SFT plan if appropriate. Substituting training for a projection or silently dropping a requested step would change the approved inputs and cost.

## Upgrade from 0.5.0

1. Stop submitting work. Let running jobs finish or cancel them and wait for confirmation. Stop workers, then stop the centre.
2. With the old installation, back up the stopped centre to a new path outside its data directory. For example, run `lorafactory --data-dir ./centre --backup ./centre-before-051`. Copy stopped worker data directories separately. Protect backups as private data, including credentials. Preserve linked originals separately.
3. Install matching 0.5.1 [server and worker packages](RELEASES.md) in separate environments. Upgrade offline workers before reconnecting. Restart the centre with its existing data directory and listener settings, then restart workers with their original directories.
4. Review the job history. On startup the centre cancels queued, blocked and paused jobs for retired operations, including assignments to offline workers. Each cancellation records its reason once. Unrelated Direct SFT and benchmark jobs retain their plans. Review affected bulk job branches individually.

For rollback, stop all processes and move the upgraded directories aside. Restore the matching old installation and worker snapshots. With the old centre command, restore the trusted backup to its original, now absent path using `lorafactory --data-dir ./centre --restore ./centre-before-051`. Review the old queue before reconnecting workers. The snapshot predates any work completed after upgrade.

## Verification

The [retirement tests](tests/test_retirement.py) cover stale requests, queue reconciliation and persistence. A separate upgrade rehearsal on a copy of a populated 0.5.0 fixture cancelled one paused Trans-LoRA job exactly once across two starts. After backup and restore, the three adapter manifests, 12 observations, nine matched pairs, 18 approvals and two kits were intact.

To exercise current production and comparison from a checkout, use a fresh fixture directory.

```sh
uv run --locked --extra ml python scripts/check_sft_import.py .local/sft-import
uv run --locked --extra ml python scripts/check_isolation.py .local/sft-import/evidence.json
```

The CPU fixture trains one Direct SFT adapter and imports a modified copy as a distinct synthetic comparison input. The local run produced nine approved trials and six matched pairs. This checks comparison mechanics and supplies no evidence of accelerator performance or model quality.
