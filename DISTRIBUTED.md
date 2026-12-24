# Operating a LoRAFactory centre

One owner process holds the job queue, configuration, catalogue, workload versions, users, approval history, measurements and campaign state. A lightweight server can coordinate worker execution without ML packages. Install the ML extra on the server to run local training, local model evaluation and bulk campaigns that require it. Use the same release of the [server and worker packages](RELEASES.md) in separate environments. Keep each data directory private and unique.

## Start the service

The following source checkout command enables the owner console, an authenticated user portal and a worker-only interface on separate loopback ports.

```sh
uv run --locked --extra ml lorafactory --data-dir .local/centre --port 8790 --user-port 8791 --worker-port 8792
```

| Interface | Example | Who may use it |
|---|---|---|
| [Owner console](http://127.0.0.1:8790) | 8790 | Administrators with trusted local access. Opening this port establishes an owner session. |
| [Account portal](http://127.0.0.1:8791) | 8791 | Signed-in users and administrators. The same address serves authenticated HTTP and MCP. |
| Worker listener | 8792 | Worker enrolment, heartbeat, assignment, transfers and completion only. No owner cookie, UI, API or MCP. |

**Protect the owner console.** Anyone able to reach that loopback port has administrator privileges. Run it under a trusted OS account on a private host. Never expose, proxy or forward the owner port to regular users. The user and worker listeners are opt-in. Without them the original local owner service, including its local worker endpoints, remains available.

For separate machines, tunnel only the appropriate listener or configure TLS. The example assumes an existing certificate and key valid for the actual DNS name. Restrict network access to the intended clients. Replace the example hostname and paths.

```sh
lorafactory --data-dir ./centre --port 8790 --user-host 0.0.0.0 --user-port 8791 --user-cert ./chain.pem --user-key ./key.pem --user-origin-host factory.example.org --worker-host 0.0.0.0 --worker-port 8792 --worker-cert ./chain.pem --worker-key ./key.pem
```

The browser and user MCP endpoint in this example are `https://factory.example.org:8791/` and `https://factory.example.org:8791/mcp`. Use `--user-origin-host` for the exact DNS hostname accepted by the user MCP transport. A non-loopback listener requires its certificate and key. Use `--ca-file` on workers for a private issuing CA.

The TLS example advertises `https://factory.example.org:8791/#users` to workers. If the administrator reaches the portal through a different address, set `--verification-origin https://factory.example.org:9443` to the reachable origin. Supply only a scheme, host and optional port. HTTP is limited to loopback. This flag changes the displayed address only. It does not bind a listener or configure routing.

## Accounts and device enrolment

1. In **Users**, create a contributor. The default role is User. Grant Administrator only to someone trusted with every workspace input, review decision and server operation. The picture is optional and limited to a 256 KiB PNG, JPEG or WebP.
2. Issue an account token and deliver it privately. The plaintext is shown once. A user signs in at the account portal with the token or supplies it as a bearer token to the portal API or MCP. Rotation replaces the old credential. Disabling the user revokes account and worker credentials. Re-enabling the profile preserves history and requires fresh credentials.
3. Install the worker on the contributor's machine. Use its own Python environment and data directory. With both processes on one machine the following command requests enrolment.

```sh
lorafactory-worker workstation-a --url http://127.0.0.1:8792 --data-dir ./worker-a --enroll
```

From a source checkout, use the equivalent module entry point. On another machine replace the URL with the actual TLS or tunnel address.

```sh
uv run --locked --extra ml python -m lorafactory.workers workstation-a --url https://factory.example.org:8792 --data-dir .local/worker-a
```

4. Give the displayed code to the administrator. In **Users**, review that code, confirm the exact worker name and identity, choose the contributor, then approve or deny. Use the authenticated portal link when advertised. If the displayed link starts with `http://127.0.0.1`, an administrator opens it on the centre or uses their own authorised tunnel. The worker receives its own credential once, after approval. The short code expires in ten minutes.
5. Restart with the same identity, server origin and directory, omitting `--enroll`. A worker without credentials requests enrolment automatically. It keeps `worker-credential.json` locally. Restrict the directory's OS permissions, including Windows ACLs. Revoke a lost device in **Users**. Enrol a replacement in a fresh directory or privately retire the revoked credential first. An account token and a worker token serve different purposes.
6. In **Workers**, verify the machine, software, memory, accelerator, reservations and last check-in. An administrator can probe the host, install a trainer in **Runtimes** and configure inference in **Engines**. Use an installation validated for the actual device. Hardware discovery alone does not verify training.

Pre-provisioned installations may set `LORAFACTORY_WORKERS` on the owner to a JSON map of identities to unique random secrets and set only that machine's `LORAFACTORY_WORKER_TOKEN` on each worker. Legacy machines are administrator-only and unattributed. Device-managed credentials take precedence, including after revocation. The `--once` worker option accepts at most one assignment. Keep a continuous worker running for managed engines.

## Assign work

Select **Run on** before configuring **Factory** or **Experiments**. Regular users see their registered workers. They cannot run on Local, assign another user's worker, provision software, approve submissions, publish or submit a server campaign. The owner supplies the shared models, prepared training mixes, specialists, releases and [workloads](WORKLOADS.md). Treat registered workers as trusted recipients of the material they execute. A job may need training examples for overlap detection or benchmark answers for scoring.

Review the file manifests, record counts, target and parameters before approving an outbound transfer. The worker computes its own preview after staging the inputs. Then review the actual production plan or benchmark manifest before submitting. Launching a frozen experiment reuses the inputs on that worker and sends the experiment ID. The exact execution host stays attached to the frozen plan. If the worker goes offline, the application never substitutes the main server. Use **Jobs** for progress, failure details, attempts, retained checkpoints and cancellation. Select the producing worker for recovery. Recovery modes depend on the trainer. An interrupted assignment needs an explicit retry or recovery.

An administrator can stage an individual verified Library asset. A worker caches verified copies by identity. Inputs stream from managed or linked replicas and outputs return to centre-controlled paths. A worker reads its assigned data, so revocation cannot erase data it already received. A lease authorises an individual attempt. The centre rejects late completions, and a disconnected worker stops supervised work after renewal failure. Multi-host storage is independent. Retain the worker directory for managed services, frozen experiments and same-worker recovery.

With **Prepare a Trans-LoRA kit** enabled, Direct SFT queues a follow-up on the same machine. Keep the worker directory and authorised training inputs available. Preparation waits for approval of that exact adapter. Rejecting it cancels preparation. Direct SFT and kit preparation do not require the benchmark holdout. A later Trans-LoRA transfer includes the holdout for overlap detection.

## Review and release

Open **Approvals**. A regular user sees their own submissions and private evidence. Administrators see the complete queue. Inspect the producing job, worker, contributor, manifest or trial, score and lineage. Select one or several pending submissions and explicitly approve or reject. Rejection requires a reason. The review transaction rejects a stale selection in full. The decision history retains the reviewer and time. A rejected output remains private.

An approved adapter becomes available in the Library and eligible as an input. Approve each measured benchmark trial, including controls. Only released observations enter shared result views, comparisons, exports and scoring. A paired comparison requires both released sides. Existing catalogue and measurement history are preserved on upgrade. Operator-approved release inside LoRAFactory does not publish externally.

If a worker completes only part of a batch, review the successful outputs as usual. A retry does not invalidate candidates from the earlier attempt.

The profile counts successful Direct SFT and Trans-LoRA jobs, plus completed benchmark trials including controls. A projection, probe, warm-up, scoring pass, failed attempt or duplicate delivery earns no separate credit. Attribution follows the machine contributor recorded at submission, independently of the review decision. Configure a local contributor explicitly in **Users** if desired.

## Bulk server campaigns

**Bulk jobs** always uses the main server. Selecting a remote worker in the header has no effect on this screen. An administrator can create a training-only campaign, benchmark existing approved adapters, or train new adapters and benchmark each approved output. For a new base model, select the base, several specialists, training variations and the benchmark workloads. Choose the local installation, engine and repetitions. A model server bound to a fixed adapter can evaluate that existing binding. For newly trained outputs choose an engine that can load the new adapter during evaluation.

Review the expanded rows, blocked combinations, pins and budget before submission. A branch with one training run and one workload at one repetition costs four jobs, comprising training, a probe and two trials. Training and control inputs are frozen. The scheduler checks the produced adapter identity after approval, probes activation, freezes the benchmark and submits the pair. It waits for the result decisions. A rejected dependency or changed input blocks the affected branch. Other branches can continue. Stop remaining work from the campaign detail. Completed outputs retain their review state. Reopening the same submitted review returns the existing campaign. Give an intentional repeat a distinct campaign name.

Resending an identical submission with the same review digest returns the existing campaign even if a source later changed. Changed requests need a new review. The centre checks the original administrator's access before advancing each campaign and starting queued work. If that account is disabled or demoted, unfinished branches are blocked. Jobs already running may finish. Their outputs still require review.

## Automation

The [service index](CONTRACT.md) lists the typed commands. The owner MCP token uses configured scopes. The account portal derives permissions from the authenticated profile. Use `remote_inventory` for cached installations and `remote_preview` for a proposed operation, then `remote_execute` with the same fields plus the review digest. A planning call returns its actual worker response in `job.result.response`. Use that plan digest or manifest hash for the separate launch review. Each operation still requires its own reviewed dispatch. For example, the following body requests an administrator's preview of the offline scorer recipe.

```json
{"worker_id":"workstation-a","operation":"runtime_preview","params":{"id":"scorer-v1"},"requirements":{"cpu":1}}
```

For automated matching use `worker_id` equal to `auto`. Review the named machine in `outbound.worker_id` and pin it in subsequent requests. Requirement keys include `platform`, `device`, `backend`, `accelerator_ids`, `cpu`, `gpu`, `ram`, `disk` and `gpu_memory`. Memory and disk use bytes. Requirements filter host eligibility. Configure the actual compute device in the reviewed trainer recipe and host device visibility.

A combined campaign preview takes a body of this form, using IDs present in the server workspace. The CPU reference trainer here is for a compatible tiny test model. For Unsloth, select the verified installation and device from the host.

```json
{
  "name": "New base evaluation",
  "job_budget": 4,
  "entries": [{
    "base_id": "BASE_ID",
    "specialist_id": "SPECIALIST_ID",
    "preset": {"trainer":"cpu_reference","steps":2,"save_steps":1},
    "workload_ids": ["WORKLOAD_ID"],
    "engine_id": "transformers-local",
    "repetitions": 1
  }]
}
```

Use `campaign_preview`, inspect its eligibility and call `campaign_submit` with the added digest. For benchmark-only rows substitute `adapter_id` for `specialist_id` and omit the trainer preset. To review, call `approval_list`, inspect each `approval_get`, then supply the exact reviewed `items` of kind and output ID to `approval_decide` with decision `approved` or `rejected` and a reason for rejection.
