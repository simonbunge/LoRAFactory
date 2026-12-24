# Curating benchmark workloads

As an administrator, open **Workloads** to create a reusable set of cases. Choose custom prompts, read-only agent tasks or performance measurements. Add each case with a stable ID and prompt. For deterministic scoring, supply an expected answer. Add tags to the workload or individual cases to make their purpose clear. Optional execution limits control output tokens, timeout and agent turns.

A warm-up case runs before measured cases. Use the move controls to arrange warm-ups first. Preview shows case counts and the validated contents. Save the reviewed version to make it available in **Experiments** and **Bulk jobs**. Users can select an active workload for their registered workers. Measured trials require administrator release in **Approvals**.

The library shows current workload versions. Search by name, mode, tag or ID, and filter by workload tag. Edit a current workload to create the next version. Earlier versions remain available in history and frozen experiments keep their original case sets. Clone any saved version to create a separate workload. Archive hides the series from new selections. Show archived workloads and choose **Restore** to use it again. Existing frozen experiments remain unchanged.

**Export** downloads one version as JSON. **Import JSON** loads an exported workload into a new editable draft. It also accepts a JSON object with a name, mode, cases and optional tags. Review and save the draft before using it. Importing does not execute code or start a download. Additional fields on imported cases are retained when editing. Exported files contain the full cases, expected answers and available source provenance.

For a local multiple-choice release, enter its pinned release, split and cases in the separate import form. Each case supplies an ID, question, array of choices and a zero-based answer index. The importer creates a workload with labelled prompts and records the local release provenance.

The same operations are available through HTTP and MCP. `workload_list` returns active and archived series and their current versions. `workload_history` accepts a workload or series ID, while `workload_export` takes a version ID. `workload_preview` accepts the draft, validates it and returns counts and a digest. `workload_save` accepts the same draft and digest. Include the current version ID to save a new version. `workload_archive` and `workload_restore` operate on the series. A changed or archived head invalidates an earlier preview.
