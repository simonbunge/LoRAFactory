/* Versioned workload curation shares the application's service actions. */
window.WorkloadView = {
  data() {
    return {
      curatedWorkloads: [],
      workloadSearch: '',
      workloadTagFilter: '',
      workloadShowArchived: false,
      workloadEditingId: '',
      workloadHistory: null,
      workloadReview: null,
      workloadReviewSignature: '',
      workloadDraft: {name: '', mode: 'custom_prompt', tags: '', cases: [], provenance: null},
      workloadImportName: '',
      workloadImportError: ''
    };
  },
  computed: {
    currentWorkloadVersions() {
      return this.curatedWorkloads.filter(row => !row.archived).map(row => row.current);
    },
    workloadTags() {
      return [...new Set(this.curatedWorkloads.flatMap(row => row.current.tags || []))]
        .sort((a, b) => a.localeCompare(b));
    },
    visibleWorkloadSeries() {
      const query = this.workloadSearch.trim().toLowerCase();
      return this.curatedWorkloads.filter(row => {
        const item = row.current;
        return (this.workloadShowArchived || !row.archived)
          && (!this.workloadTagFilter || (item.tags || []).includes(this.workloadTagFilter))
          && (!query || [item.name, item.mode, item.id, ...(item.tags || [])].join(' ').toLowerCase().includes(query));
      });
    }
  },
  watch: {
    workloadDraft: {deep: true, handler() { this.workloadReview = null; }},
    workloadEditingId() { this.workloadReview = null; }
  },
  methods: {
    async refreshWorkloadList() {
      const response = await this.action('workload_list', {});
      this.curatedWorkloads = response.items || [];
    },
    workloadTagList(value) {
      return value.split(',').map(tag => tag.trim()).filter(Boolean);
    },
    workloadNew() {
      this.workloadEditingId = '';
      this.workloadDraft = {name: '', mode: 'custom_prompt', tags: '', cases: [], provenance: null};
      this.workloadImportName = '';
      this.workloadImportError = '';
      this.workloadReview = null;
      this.workloadAddCase();
    },
    workloadCaseDraft(input = {}) {
      const value = JSON.parse(JSON.stringify(input));
      const expected = Object.hasOwn(value, 'expected') ? value.expected : '';
      return {
        original: value,
        id: value.id || '',
        prompt: typeof value.prompt === 'string' ? value.prompt : '',
        expected: typeof expected === 'string' ? expected : JSON.stringify(expected),
        expectedJson: typeof expected !== 'string',
        phase: value.phase || 'measured',
        tags: Array.isArray(value.tags) ? value.tags.join(', ') : '',
        maxNewTokens: value.max_new_tokens ?? '',
        timeout: value.timeout ?? '',
        maxTurns: value.max_turns ?? ''
      };
    },
    workloadAddCase() {
      const used = new Set(this.workloadDraft.cases.map(item => item.id));
      let number = this.workloadDraft.cases.length + 1;
      while (used.has('case-' + number)) number++;
      this.workloadDraft.cases.push(this.workloadCaseDraft({id: 'case-' + number, prompt: '', expected: ''}));
    },
    workloadMoveCase(index, delta) {
      const next = index + delta;
      if (next < 0 || next >= this.workloadDraft.cases.length) return;
      const items = this.workloadDraft.cases;
      [items[index], items[next]] = [items[next], items[index]];
    },
    workloadRemoveCase(index) { this.workloadDraft.cases.splice(index, 1); },
    workloadUse(item, edit) {
      this.workloadEditingId = edit ? item.id : '';
      this.workloadDraft = {
        name: edit ? item.name : item.name + ' copy',
        mode: item.mode || 'custom_prompt',
        tags: (item.tags || []).join(', '),
        cases: (item.cases || []).map(row => this.workloadCaseDraft(row)),
        provenance: edit ? (item.provenance || (
          item.origin ? {origin: item.origin, release: item.release, split: item.split, source_digest: item.source_digest} : null
        )) : {id: item.id, series_id: item.series_id || ('series:' + item.id), version: item.version || 1,
          ...(item.origin ? {origin: item.origin, release: item.release, split: item.split, source_digest: item.source_digest} : {}),
          ...(item.provenance ? {provenance: item.provenance} : {})}
      };
      this.workloadReview = null;
      this.workloadHistory = null;
      this.$nextTick(() => document.getElementById('workload-editor')?.scrollIntoView({behavior: 'smooth'}));
    },
    workloadPayload() {
      const draft = this.workloadDraft;
      return {
        ...(this.workloadEditingId ? {id: this.workloadEditingId} : {}),
        ...(draft.provenance ? {provenance: draft.provenance} : {}),
        name: draft.name.trim(), mode: draft.mode, tags: this.workloadTagList(draft.tags),
        cases: draft.cases.map(item => {
          let expected = item.expected;
          if (item.expectedJson) {
            try { expected = JSON.parse(item.expected); }
            catch (_) { throw new Error('Case ' + (item.id || '(unnamed)') + ' has invalid expected-value JSON.'); }
          }
          const result = {...item.original, id: item.id.trim(), prompt: item.prompt,
            expected, phase: item.phase, tags: this.workloadTagList(item.tags)};
          for (const [key, value] of [['max_new_tokens', item.maxNewTokens], ['timeout', item.timeout], ['max_turns', item.maxTurns]]) {
            if (value === '' || value === null) delete result[key];
            else result[key] = value;
          }
          return result;
        })
      };
    },
    async workloadPreviewDraft() {
      this.busy = true; this.error = ''; this.workloadReview = null;
      try {
        const params = this.workloadPayload();
        const response = await this.action('workload_preview', params);
        if (JSON.stringify(params) === JSON.stringify(this.workloadPayload())) {
          this.workloadReview = response;
          this.workloadReviewSignature = JSON.stringify(params);
        }
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async workloadSaveDraft() {
      this.busy = true; this.error = '';
      try {
        const params = this.workloadPayload();
        if (!this.workloadReview || JSON.stringify(params) !== this.workloadReviewSignature) {
          throw new Error('Review the current workload before saving.');
        }
        const created = await this.action('workload_save', {...params, digest: this.workloadReview.digest});
        this.message = 'Saved ' + created.name + ' · version ' + created.version + '.';
        this.workloadNew();
        await Promise.all([this.refresh(), this.refreshWorkloadList()]);
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async workloadSetArchived(row, archived) {
      this.busy = true; this.error = '';
      try {
        await this.action(archived ? 'workload_archive' : 'workload_restore', {id: row.series_id});
        this.message = archived ? 'Workload archived.' : 'Workload restored.';
        if (this.workloadEditingId === row.head_id && archived) this.workloadNew();
        await Promise.all([this.refresh(), this.refreshWorkloadList()]);
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async workloadOpenHistory(row) {
      this.error = '';
      try { this.workloadHistory = await this.action('workload_history', {id: row.series_id}); }
      catch (error) { this.error = error.message; }
    },
    async workloadExport(item) {
      this.error = '';
      try {
        const result = await this.action('workload_export', {id: item.id});
        const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'}));
        const link = document.createElement('a');
        link.href = url;
        link.download = (item.name.replace(/[^a-z0-9_-]+/gi, '-').slice(0, 80) || 'workload') + '.json';
        link.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      } catch (error) { this.error = error.message; }
    },
    async workloadImport(event) {
      const file = event.target.files?.[0];
      event.target.value = '';
      this.workloadImportError = '';
      if (!file) return;
      try {
        if (file.size > 10 * 1024 * 1024) throw new Error('Choose a JSON file no larger than 10 MiB.');
        const item = JSON.parse(await file.text());
        if (!item || typeof item !== 'object' || Array.isArray(item) || !Array.isArray(item.cases)) {
          throw new Error('Choose an exported workload or JSON object with a cases array.');
        }
        if (item.format && (item.format !== 'lorafactory.workload' || item.format_version !== 1)) {
          throw new Error('Unsupported workload export format.');
        }
        this.workloadEditingId = '';
        this.workloadDraft = {name: item.name || file.name.replace(/\.json$/i, ''),
          mode: item.mode || 'custom_prompt', tags: Array.isArray(item.tags) ? item.tags.join(', ') : '',
          cases: item.cases.map(row => this.workloadCaseDraft(row)),
          provenance: item.source && typeof item.source === 'object' && !Array.isArray(item.source) ? item.source : null};
        this.workloadImportName = file.name;
        this.workloadReview = null;
      } catch (error) { this.workloadImportError = error.message; }
    }
  },
  mounted() {
    if (!this.workloadDraft.cases.length) this.workloadAddCase();
  }
};
