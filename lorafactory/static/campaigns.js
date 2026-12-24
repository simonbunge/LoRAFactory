/* Bulk campaigns always target the application server's local worker. */
window.CampaignView = {
  data() {
    return {
      campaigns: [], campaignSelected: null, campaignInventory: {
        models: [], adapters: [], specialists: [], workloads: [], installations: [], engines: []
      },
      campaignForm: {
        name: '', bases: [], specialists: [], adapters: [], workloads: [],
        train: true, benchmark: false, engine_id: 'transformers-local', repetitions: 1,
        job_budget: 100, trainer: 'unsloth', device: '', installation_id: '',
        dtype: 'float16', quantization: 'none', selection: 'final', max_length: 512,
        micro_batch: 1, accumulation: 1, target_modules: 'q_proj, v_proj',
        variations: [{rank: 4, alpha: 8, steps: 10, learning_rate: 0.0002, seed: 42}]
      },
      campaignReview: null, campaignReviewSignature: '', campaignLoading: false
    };
  },
  computed: {
    campaignLocalInstallations() {
      return this.campaignInventory.installations.filter(item =>
        item.role === 'trainer' && item.status === 'verified' && item.recipe?.device === this.campaignForm.device);
    },
    campaignCanPreview() {
      const f = this.campaignForm;
      return !!f.name.trim() && f.bases.length > 0 && Number.isInteger(f.job_budget) && f.job_budget > 0 && f.job_budget <= 10000 &&
        ((f.train && f.specialists.length > 0) || (f.benchmark && f.adapters.length > 0)) &&
        (!f.benchmark || f.workloads.length > 0);
    },
    campaignEntryCount() {
      const f = this.campaignForm;
      return f.bases.length * ((f.train ? f.specialists.length * f.variations.length : 0) +
        (f.benchmark ? f.adapters.length : 0));
    }
  },
  watch: {
    campaignForm: {deep: true, handler() { this.campaignReview = null; }}
  },
  methods: {
    async refreshCampaigns() {
      if (this.campaignLoading) return;
      this.campaignLoading = true;
      try {
        // These explicitly query the server, even when another worker is selected.
        const [state, assets, workloads, engines, saved] = await Promise.all([
          this.request('/api/state'), this.request('/api/catalog_list', {}),
          this.request('/api/workload_list', {}), this.request('/api/engine_list', {}),
          this.request('/api/campaign_list', {})
        ]);
        this.campaignInventory = {
          models: (assets.assets || []).filter(item => item.kind === 'model'),
          adapters: (assets.assets || []).filter(item => item.kind === 'adapter'),
          specialists: (state.records || []).filter(item => item.kind === 'specialist'),
          installations: (state.records || []).filter(item => item.kind === 'installation'),
          workloads: (workloads.items || []).filter(item => !item.archived).map(item => item.current),
          engines: (engines.servers || []).filter(item => item.status === 'running')
        };
        this.jobs = state.jobs || [];
        this.campaigns = saved.campaigns || [];
        if (this.campaignSelected?.id) {
          this.campaignSelected = await this.request('/api/campaign_get', {id: this.campaignSelected.id});
        }
      } catch (error) { this.error = error.message; }
      finally { this.campaignLoading = false; }
    },
    campaignTrainerChanged() {
      const f = this.campaignForm;
      f.installation_id = '';
      if (f.trainer === 'cpu_reference') {
        f.device = 'cpu'; f.dtype = 'float32'; f.quantization = 'none';
        f.target_modules = 'c_attn'; f.max_length = 64;
        for (const variation of f.variations) variation.learning_rate = 0.01;
      } else {
        f.device = ''; f.dtype = 'float16'; f.quantization = 'none';
        f.target_modules = 'q_proj, v_proj'; f.max_length = 512;
        for (const variation of f.variations) variation.learning_rate = 0.0002;
      }
    },
    campaignDeviceChanged() { this.campaignForm.installation_id = ''; },
    campaignAddVariation() {
      const previous = this.campaignForm.variations.at(-1);
      this.campaignForm.variations.push({...previous, seed: Number(previous.seed) + 1});
    },
    campaignRemoveVariation(index) {
      if (this.campaignForm.variations.length > 1) this.campaignForm.variations.splice(index, 1);
    },
    campaignPayload() {
      const f = this.campaignForm;
      const entries = [];
      for (const base of f.bases) {
        if (f.train) {
          const target_modules = f.target_modules.split(',').map(item => item.trim()).filter(Boolean);
          for (const specialist of f.specialists) for (const variation of f.variations) {
            const preset = {
              trainer: f.trainer, device: f.device, dtype: f.dtype, quantization: f.quantization,
              selection: f.selection, max_length: f.max_length, micro_batch: f.micro_batch,
              accumulation: f.accumulation, target_modules, ...variation
            };
            if (f.trainer === 'unsloth' && f.installation_id) preset.installation_id = f.installation_id;
            entries.push({base_id: base, specialist_id: specialist, preset,
              ...(f.benchmark ? {workload_ids: [...f.workloads], engine_id: f.engine_id, repetitions: f.repetitions} : {})});
          }
        }
        if (f.benchmark) for (const adapter of f.adapters) {
          entries.push({base_id: base, adapter_id: adapter, workload_ids: [...f.workloads],
            engine_id: f.engine_id, repetitions: f.repetitions});
        }
      }
      return {name: f.name.trim(), entries, job_budget: f.job_budget};
    },
    async campaignPreview() {
      this.busy = true; this.error = ''; this.campaignReview = null;
      try {
        const payload = this.campaignPayload();
        const result = await this.request('/api/campaign_preview', payload);
        if (JSON.stringify(payload) === JSON.stringify(this.campaignPayload())) {
          this.campaignReview = result;
          this.campaignReviewSignature = JSON.stringify(payload);
        }
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async campaignSubmit() {
      this.busy = true; this.error = '';
      try {
        const payload = this.campaignPayload();
        if (!this.campaignReview || JSON.stringify(payload) !== this.campaignReviewSignature) {
          throw new Error('Review the current campaign before submitting.');
        }
        const digest = this.campaignReview.digest;
        const response = await fetch('/api/campaign_submit', {
          method: 'POST', headers: {'Content-Type': 'application/json', 'Idempotency-Key': 'campaign-' + digest},
          body: JSON.stringify({...payload, digest})
        });
        const item = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(typeof item.detail === 'string' ? item.detail : JSON.stringify(item.detail || item));
        this.campaignReview = null;
        this.campaignSelected = item;
        this.message = 'Campaign submitted. Follow its progress below.';
        await this.refreshCampaigns();
        this.$nextTick(() => document.getElementById('campaign-progress')?.scrollIntoView({behavior: 'smooth'}));
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async campaignOpen(id) {
      try { this.campaignSelected = await this.request('/api/campaign_get', {id}); }
      catch (error) { this.error = error.message; }
    },
    async campaignCancel(item) {
      if (!window.confirm('Stop remaining work in this campaign? Already completed outputs remain available for review.')) return;
      this.busy = true; this.error = '';
      try {
        this.campaignSelected = await this.request('/api/campaign_cancel', {id: item.id});
        this.message = 'Stop requested for remaining campaign work.';
        await this.refreshCampaigns();
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    campaignName(id) {
      const inventory = this.campaignInventory;
      const item = [...inventory.models, ...inventory.adapters, ...inventory.specialists, ...inventory.workloads].find(row => row.id === id);
      return item?.name || this.short(id);
    },
    campaignEntryLabel(entry) {
      const item = entry.input || entry;
      const subject = item.specialist_id || item.adapter_id;
      return this.campaignName(item.base_id) + ' · ' + this.campaignName(subject);
    },
    campaignEntryJobs(entry) {
      const ids = [entry.job_id, entry.training_job_id, entry.probe_job_id, ...(entry.job_ids || []), ...(entry.trial_job_ids || [])].filter(Boolean);
      return [...new Set(ids)];
    },
    campaignPhase(entry) {
      return ({
        training: 'Training queued',
        training_result: 'Training',
        adapter_approval: 'Awaiting adapter approval',
        probe: 'Activation probe queued',
        probe_result: 'Activation probe',
        freeze: 'Freezing benchmark',
        benchmark: 'Benchmark queued',
        benchmark_result: 'Benchmark trials',
        benchmark_approval: 'Awaiting benchmark approvals',
        done: 'Complete',
        blocked: 'Blocked',
        cancelled: 'Cancelled'
      })[entry.phase] || entry.phase || entry.kind;
    },
    campaignJobStatus(id) {
      const job = this.jobs.find(item => item.id === id);
      if (!job) return '';
      return ' · ' + job.status + (job.status === 'running' && typeof job.progress === 'number'
        ? ' · ' + Math.round(job.progress * 100) + '%' : '');
    },
    async campaignInspectJob(id) {
      try {
        const detail = await this.request('/api/job', {id});
        if (detail.job) await this.selectJob(detail.job);
      } catch (error) { this.error = error.message; }
    }
  }
};
