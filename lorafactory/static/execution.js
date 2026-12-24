/* Keep configuration and approvals central. Only named execution actions travel. */
const workerOperations = new Set((
  'runtime_preview runtime_install runtime_probe runtime_retire runtime_score ' +
  'engine_releases engine_pin_release engine_install_preview engine_install engine_preview engine_start engine_save engine_stop ' +
  'engine_restart engine_delete engine_uninstall_preview engine_uninstall factory_preview factory_launch trans_kit_preview ' +
  'trans_kit_prepare trans_preview trans_launch benchmark_probe benchmark_isolation_probe benchmark_preview benchmark_freeze ' +
  'benchmark_launch conversion_preview conversion_launch data_tokens recover_training stage_assets'
).split(' '));
const submittedOperations = new Set((
  'runtime_install runtime_probe runtime_score engine_install engine_pin_release factory_launch trans_launch trans_kit_prepare ' +
  'benchmark_probe benchmark_isolation_probe benchmark_launch recover_training conversion_launch stage_assets'
).split(' '));
window.ExecutionView = {
  data() {
    return {executorId:'local', remoteInventory:{}, remoteReview:null, remoteDecision:null, awaitingWorker:0};
  },
  computed: {
    executionHost() { return this.workers.find(w => w.id === this.executorId); }
  },
  methods: {
    async selectExecutor(id) {
      if (id === this.executorId || this.busy) return;
      const target = this.workers.find(w => w.id === id);
      if (!target || target.status !== 'online') {this.error = 'Choose an online worker.'; return;}
      this.executorId = id;
      this.remoteInventory = {};
      this.error = this.message = '';
      this.runtimePreview = this.engineInstallPreview = this.enginePinJob = this.engineUninstallReview = null;
      this.factoryPlan = this.kitPlan = this.experimentPreview = this.conversionPlan = null;
      this.selectedEngineServer = this.engineServerLog = this.engineReleaseError = '';
      this.engineForm.tag = this.engineForm.target = '';
      this.engineTargets = [];
      this.engineReleases = [];
      this.engineData = {installations:[], servers:[], defaults:{}, root:''};
      this.resetServer();
      this.trainerDeviceInitialized = false;
      this.unslothDevice = this.trainingPreset.installation_id = '';
      if (this.trainingPreset.trainer === 'unsloth') this.trainingPreset.device = '';
      this.probeEngine = this.experimentForm.engine = 'transformers-local';
      this.recipes = [];
      await this.refresh();
      if (this.page === 'Engines') await this.loadEngineReleases();
    },
    async refreshInventory() {
      const id = this.executorId;
      if (!id || id === 'local') return;
      const inventory = await this.request('/api/remote_inventory', {worker_id:id});
      if (this.executorId === id) this.remoteInventory = inventory;
    },
    decideTransfer(allow) {
      const decide = this.remoteDecision;
      this.remoteReview = this.remoteDecision = null;
      decide(allow);
    },
    async stageAsset(id) {
      this.busy = true;
      try {
        await this.action('stage_assets',{asset_ids:[id]});
        this.message = 'Transfer queued. Follow progress in Jobs.';
        this.selectedAsset = null;
      } catch(e) { this.error = e.message; }
      finally { this.busy = false; }
    },
    async remoteAction(operation, params, worker_id) {
      if (operation === 'runtime_recipes') return this.remoteInventory.recipes || {items:[]};
      if (operation === 'engine_list') return this.remoteInventory.engines || {root:'', installations:[], servers:[], defaults:{}};
      if (operation === 'engine_logs') return this.remoteInventory.logs?.[params.id] || {text:''};
      if (!workerOperations.has(operation)) return this.request('/api/'+operation,params);
      const body = {worker_id, operation, params:JSON.parse(JSON.stringify(params))};
      const review = await this.request('/api/remote_preview',body);
      if (!review.eligible) throw new Error(review.reasons.join('. '));
      if (review.outbound.assets.length || review.outbound.records.length) {
        if (this.remoteDecision) throw new Error('Finish the current transfer review first.');
        this.remoteReview = review;
        const allow = await new Promise(resolve => {this.remoteDecision = resolve;});
        if (!allow) throw new Error('Transfer cancelled. No data sent.');
      }
      if (worker_id !== this.executorId) throw new Error('Worker changed. Request another preview.');
      const job = await this.request('/api/remote_execute',{...body,digest:review.digest});
      if (submittedOperations.has(operation)) {
        if (operation === 'benchmark_launch') return {count:this.experiments.find(e => e.id === params.id)?.plan.counts.trials, jobs:[job.id]};
        if (operation === 'factory_launch' || operation === 'trans_launch') return {jobs:[job]};
        return job;
      }
      this.awaitingWorker++;
      try {
        const deadline = Date.now() + 180000;
        while (Date.now() < deadline) {
          await new Promise(resolve => setTimeout(resolve,600));
          const {job:current} = await this.request('/api/job',{id:job.id});
          if (worker_id !== this.executorId) throw new Error('Worker changed. Inspect the previous request in Jobs.');
          if (current.status === 'succeeded') {
            await this.refreshInventory();
            return current.result.response;
          }
          if (['failed','cancelled','paused','blocked'].includes(current.status)) throw new Error(current.error || current.message);
        }
        throw new Error('Worker request still pending. Follow it in Jobs.');
      } finally { this.awaitingWorker--; }
    }
  }
};
