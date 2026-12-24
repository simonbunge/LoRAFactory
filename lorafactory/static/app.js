/* LoRAFactory uses one service for browser and MCP actions. */
const { createApp } = Vue;
const app = createApp({
  mixins: [window.UserView, window.FleetView, window.WorkloadView, window.ExecutionView, window.ApprovalView, window.CampaignView],
  data() {
    return {
      account: {role:'user'}, portal: false, signedIn: false, page: 'Overview', loading: false, busy: false, error: '', message: '', assets: [], jobs: [], settings: {}, records: [], workers: [], storage: {}, cleanupBefore: '', cleanupReview: null,
      multipleChoice: {name: '', release: '', split: '', cases: '[]'},
      experimentForm: {base: '', adapter: '', workload: '', extraBases: [], extraAdapters: [], extraWorkloads: [], combination: 'cartesian', include: '[]', exclude: '[]', harness: 'direct', engine: 'transformers-local', repetitions: 3}, experimentPreview: null, resultExperiment: '', resultData: null, analysisResult: null, resultBaseline: '', resultMetric: 'task_success', viewName: '', selectedView: '', savedViews: [], scoreForm: {trial_id: '', kind: 'exact', tolerance: 0, profile_id: '', rubric: ''}, remoteScore: {trial_id: '', worker_id: ''}, remoteScorePreview: null,
      profileForm: {name: '', role: 'reviewer', endpoint: '', model: '', token_env: '', limit: 10, timeout: 30, allow: false}, watches: [], findings: [], watchForm: {name: '', query: '', cron: '0 9 * * *', timezone: 'UTC', kind: 'model', limit: 100, reviewer: ''}, hubForm: {repo_id: '', repo_type: 'model', kind: 'model', revision: 'main', token_env: '', high_performance: false}, hubPreview: null, publishForm: {asset_id: '', repo_id: '', branch: 'main', token_env: ''}, publicationPreview: null,
      dataForm: {dataset_id: '', messages: '', input: '', prompt: 'prompt', completion: 'completion', validation_fraction: 0, drop_invalid: false}, dataInspection: null, mixForm: {data_id: '', weight: 1, extra: [], draws: 100}, specialistForm: {name: '', objective: '', mix_id: ''}, factoryForm: {method: 'direct_sft', target_ids: [], mix_id: '', specialist_id: '', seeds: '', variations: '', prepare_kit: false, authorised_retention: false, source_adapter_id: '', source_base_id: '', cross_mapping: '[]', decomposition_rank: 4, export_rank: 4, kit_id: ''}, factoryPlan: null, transSettings: {desired: 10, budget: 100, threshold: 0.5, allow_truncated_teacher: false}, trainingPreset: {trainer: 'unsloth', device: '', installation_id: '', selection: 'final', quantization: 'none', steps: 10, save_steps: 10, learning_rate: .0002, seed: 42, target_modules: 'q_proj, v_proj', rank: 4, alpha: 8, max_length: 512, micro_batch: 1, accumulation: 1}, kitForm: {data_id: '', source_base_id: '', source_adapter_id: '', authorised_retention: false}, kitPlan: null, tokenForm: {data_id: '', base_id: '', index: 0, max_length: 64}, tokenResult: null, kitImport: {path: '', source_base_id: '', source_adapter_id: '', authorised_retention: false, validation_cases: '[]'}, kitImportPlan: null, recipes: [], runtimePreview: null,
      unslothDevice: '', trainerDeviceInitialized: false,
      engineForm: {engine: 'llama.cpp', tag: '', target: ''}, engineReleases: [], engineTargets: [], engineReleasePage: 0, engineHasMore: false, engineReleaseLoading: false, engineReleaseError: '', engineInstallPreview: null,
      engineData: {root: '', installations: [], servers: [], defaults: {}}, engineUninstallReview: null, enginePinJob: null,
      serverForm: {id: '', name: '', installation_id: '', model_id: '', adapter_id: '', host: '127.0.0.1', port: null, template: ''}, serverPreview: null,
      selectedEngineServer: '', engineServerLog: '', engineLogError: '', previousEngineAdapter: '',
      trialDetail: null, isolationForm: {base_id: '', adapter_a: '', adapter_b: '', prompt: 'hello', tolerance: 0.00001}, conversionForm: {method: 'adapter_dtype', base_id: '', adapter_id: '', dtype: 'float32'}, conversionPlan: null, assetKind: 'all', assetSearch: '', jobSearch: '', selectedAsset: null, selectedJob: null,
      jobDetail: null, jobEvents: [], checkpoints: [], probeBase: '', probeEngine: 'transformers-local', isolationEvidence: '', showImport: false, importForm: {name: '', kind: 'model', path: '', linked: false}, importPreview: null,
      navigation: [
        {name: 'Overview', icon: '◫'}, {name: 'Discover', icon: '⌕'}, {name: 'Library', icon: '▤'},
        {name: 'Workers', icon: '▤'}, {name: 'Users', icon: '◎'}, {name: 'Runtimes', icon: '▣'}, {name: 'Engines', icon: '⚙'}, {name: 'Factory', icon: '◇'}, {name: 'Workloads', icon: '☷'},
        {name: 'Experiments', icon: '⚗'}, {name: 'Results', icon: '▥'}, {name: 'Jobs', icon: '◷'}, {name: 'Approvals', icon: '✓'}, {name: 'Bulk jobs', icon: '▥'},
        {name: 'Publish', icon: '↗'}, {name: 'Settings', icon: '⚙'}
      ],
      descriptions: {Discover: 'Find and review new models and datasets.', Runtimes: 'Manage workers and verified software.', Engines: 'Install and run inference servers.', Factory: 'Create and transfer specialist adapters.', Workloads: 'Prepare cases and scoring rules.', Experiments: 'Plan and run comparisons.', Results: 'Explore saved benchmark comparisons.', Publish: 'Review and publish selected artifacts.'}
    };
  },
  computed: {
    isAdmin() { return this.account.role === 'admin'; },
    visibleNavigation() {
      const accessible = ['Overview','Workers','Library','Factory','Experiments','Results','Jobs','Approvals'];
      return this.navigation.filter(row => this.isAdmin || accessible.includes(row.name));
    },
    profiles() { return this.records.filter(r => r.kind === 'profile'); },
    transferKits() { return this.records.filter(r => r.kind === 'transfer_kit'); },
    specialists() { return this.records.filter(r => r.kind === 'specialist'); },
    preparedData() { return this.records.filter(r => r.kind === 'prepared_data'); },
    mixes() { return this.records.filter(r => r.kind === 'training_mix'); },
    installations() { if (this.executorId !== 'local') return this.remoteInventory.installations || []; return this.records.filter(r => r.kind === 'installation'); },
    engineInstallations() { return this.engineData.installations || []; },
    verifiedEngineInstallations() { return this.engineInstallations.filter(r => r.status === 'verified'); },
    engineServers() { return this.engineData.servers || []; },
    availableEngineServers() { return this.engineServers.filter(r => r.status === 'running'); },
    selectedServer() { return this.engineServers.find(r => r.id === this.selectedEngineServer); },
    selectedEngineInstallation() { return this.engineInstallations.find(r => r.id === this.serverForm.installation_id); },
    trainerInstallations() { return this.installations.filter(i => i.role === 'trainer' && i.recipe?.device === this.trainingPreset.device); },
    trainerDevices() { const devices = new Map(); for (const recipe of this.recipes) if (recipe.role === 'trainer' && recipe.device && !devices.has(recipe.device)) devices.set(recipe.device, {value: recipe.device, label: recipe.device_label || recipe.name || recipe.device}); return [...devices.values()]; },
    workloads() { return this.currentWorkloadVersions; },
    experiments() { return this.records.filter(r => r.kind === 'benchmark_experiment'); },
    assetTabs() { return [{label: 'All assets', value: 'all', count: () => this.assets.length}, ...['model', 'adapter', 'dataset'].map(k => ({label: k === 'model' ? 'Models' : k === 'adapter' ? 'Adapters' : 'Datasets', value: k, count: () => this.assets.filter(a => a.kind === k).length}))]; },
    filteredAssets() { const q = this.assetSearch.toLowerCase(); return this.assets.filter(a => (this.assetKind === 'all' || a.kind === this.assetKind) && JSON.stringify(a).toLowerCase().includes(q)); },
    filteredJobs() { const q = this.jobSearch.toLowerCase(); return this.jobs.filter(j => JSON.stringify(j).toLowerCase().includes(q)); },
    activeJobs() { return this.jobs.filter(j => ['queued', 'running', 'paused', 'blocked'].includes(j.status || j.state)); },
    failedJobs() { return this.jobs.filter(j => (j.status || j.state) === 'failed'); },
    availableAssets() { return this.assets.filter(a => ['verified', 'available', 'complete'].includes(a.replica?.status)).length; },
    planVariations() { return !this.factoryPlan ? [] : this.factoryPlan.variations || [this.factoryPlan]; }
  },
  watch: {
    'scoreForm.trial_id': function() {this.readTrial();},
    engineForm: {deep: true, handler() { this.engineInstallPreview = null; }},
    serverForm: {deep: true, handler() { this.serverPreview = null; }},
    conversionForm: {deep: true, handler() { this.conversionPlan = null; }},
    importForm: {deep: true, handler() { this.importPreview = null; }},
    experimentForm: {deep: true, handler() { this.experimentPreview = null; }},
    'dataForm.dataset_id'() { this.dataInspection = null; },
    'dataForm.messages'() { this.dataInspection = null; },
    'dataForm.input'() { this.dataInspection = null; },
    'dataForm.prompt'() { this.dataInspection = null; },
    'dataForm.completion'() { this.dataInspection = null; },
    factoryForm: {deep: true, handler() { this.factoryPlan = null; }},
    trainingPreset: {deep: true, handler() { this.factoryPlan = null; }},
    transSettings: {deep: true, handler() { this.factoryPlan = null; }},
    kitForm: {deep: true, handler() { this.kitPlan = null; }},
    kitImport: {deep: true, handler() { this.kitImportPlan = null; }},
    cleanupBefore() { this.cleanupReview = null; },
    remoteScore: {deep: true, handler() { this.remoteScorePreview = null; }},
    publishForm: {deep: true, handler() { this.publicationPreview = null; }},
    'hubForm.token_env'() { this.hubPreview = null; },
    'hubForm.repo_id'() { this.hubPreview = null; }, 'hubForm.repo_type'() { this.hubPreview = null; }, 'hubForm.kind'() { this.hubPreview = null; }, 'hubForm.revision'() { this.hubPreview = null; }
  },
  methods: {
    async signOut() {
      await this.request('/account/logout', {});
      location.replace('/');
      location.reload();
    },
    async readTrial() {
      const id = this.scoreForm.trial_id;
      this.trialDetail = null;
      if (!id) return;
      try {
        const detail = await this.action('trial_detail', {id});
        if (id === this.scoreForm.trial_id) this.trialDetail = detail;
      } catch (e) {this.error = e.message;}
    },
    async request(url, data) {
      const response = await fetch(url, data === undefined ? {} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)});
      const body = await response.json().catch(() => ({}));
      if (response.status === 401 && this.portal) location.reload();
      if (!response.ok) throw new Error(typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail || body));
      return body;
    },
    async action(name, params) { if (!this.isAdmin && !this.executorId && workerOperations.has(name)) throw new Error('Choose your registered worker first.'); if (this.executorId !== 'local') return this.remoteAction(name, params, this.executorId); return this.request('/api/' + name, params); },
    showEngineServers() {
      document.getElementById('engine-servers')?.scrollIntoView({behavior: 'smooth', block: 'start'});
    },
    async loadEngineReleases(append = false) {
      if (this.engineReleaseLoading) return;
      const engine = this.engineForm.engine;
      const page = append ? this.engineReleasePage + 1 : 1;
      this.engineReleaseLoading = true;
      this.engineReleaseError = '';
      if (!append) {
        this.engineReleases = [];
        this.engineTargets = [];
        this.engineReleasePage = 0;
        this.engineHasMore = false;
        this.engineForm.tag = '';
        this.engineForm.target = '';
      }
      try {
        const result = await this.action('engine_releases', {engine, page});
        if (engine !== this.engineForm.engine) return;
        this.engineReleases = append
          ? [...this.engineReleases, ...result.items.filter(item => !this.engineReleases.some(old => old.tag === item.tag))]
          : result.items;
        this.engineTargets = result.targets || [];
        this.engineReleasePage = result.page;
        this.engineHasMore = !!result.has_more;
        if (!this.engineForm.target) this.engineForm.target = result.default_target || '';
      } catch(e) {
        this.engineReleaseError = e.message;
      } finally {
        this.engineReleaseLoading = false;
      }
    },
    async reviewEngineInstall() {
      this.busy = true;
      this.error = '';
      const params = {...this.engineForm};
      try {
        const result = await this.action('engine_install_preview', params);
        if (JSON.stringify(params) === JSON.stringify(this.engineForm)) this.engineInstallPreview = result;
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async installEngine(checksumOnly = false) {
      this.busy = true;
      this.error = '';
      const params = {...this.engineForm};
      try {
        const job = await this.action(checksumOnly ? 'engine_pin_release' : 'engine_install', {...params, digest: this.engineInstallPreview.digest});
        this.engineInstallPreview = null;
        if (checksumOnly) this.enginePinJob = {id: job.id, params};
        this.message = checksumOnly ? 'Calculating checksums. Follow progress in Jobs.' : 'Engine installation queued. Follow its progress in Jobs.';
        await this.refresh();
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async refreshEngineData() {
      this.engineData = await this.action('engine_list', {});
      if (this.selectedEngineServer && this.engineServers.some(s => s.id === this.selectedEngineServer)) {
        if (this.message === 'Server saved and starting.' && this.selectedServer?.status !== 'starting') {
          this.message = this.selectedServer?.status === 'running' ? 'Server running at ' + this.selectedServer.endpoint : '';
        }
        await this.readEngineLogs(this.selectedEngineServer);
      }
    },
    engineTemplateChanged() {
      const installation = this.selectedEngineInstallation;
      const defaults = installation && this.engineData.defaults?.[installation.engine];
      if (!defaults) return;
      const field = this.serverForm.adapter_id ? 'adapter_template' : 'base_template';
      this.serverForm.template = defaults[field] || '';
      const oldDefault = Object.values(this.engineData.defaults).some(item => item.port === this.serverForm.port);
      if (!this.serverForm.port || oldDefault) this.serverForm.port = defaults.port;
    },
    updateAdapterTemplate(previous) {
      const defaults = this.engineData.defaults?.[this.selectedEngineInstallation?.engine];
      const previousField = previous ? 'adapter_template' : 'base_template';
      const nextField = this.serverForm.adapter_id ? 'adapter_template' : 'base_template';
      const template = this.serverForm.template;
      if (defaults && (!template || template === defaults[previousField] || template.startsWith(defaults[previousField] + ' '))) {
        this.serverForm.template = defaults[nextField] + template.slice(defaults[previousField].length);
      }
    },
    serverPayload() {
      const s = this.serverForm;
      return {
        ...(s.id ? {id: s.id} : {}),
        name: s.name,
        installation_id: s.installation_id,
        model_id: s.model_id,
        adapter_id: s.adapter_id || null,
        host: s.host,
        port: Number(s.port),
        template: s.template
      };
    },
    resetServer() {
      this.serverForm = {
        id: '', name: '', installation_id: '', model_id: '', adapter_id: '',
        host: '127.0.0.1', port: null, template: ''
      };
      this.previousEngineAdapter = '';
      this.serverPreview = null;
    },
    editServer(server) {
      this.serverForm = {
        id: server.id,
        name: server.name,
        installation_id: server.installation_id,
        model_id: server.model_id,
        adapter_id: server.adapter_id || '',
        host: server.host,
        port: server.port,
        template: server.template
      };
      this.previousEngineAdapter = this.serverForm.adapter_id;
      this.serverPreview = null;
      window.scrollTo({top: 0, behavior: 'smooth'});
    },
    async reviewServer() {
      this.busy = true;
      this.error = '';
      const params = this.serverPayload();
      try {
        const result = await this.action('engine_preview', params);
        if (JSON.stringify(params) === JSON.stringify(this.serverPayload())) this.serverPreview = result;
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async saveServer(start = false) {
      this.busy = true;
      this.error = '';
      try {
        const server = await this.action('engine_save', {...this.serverPayload(), digest: this.serverPreview.digest});
        this.serverPreview = null;
        this.message = 'Server configuration saved.';
        if (start) {
          try {
            await this.action('engine_start', {id: server.id, digest: server.plan_digest});
            this.message = 'Server saved and starting.';
          } catch(e) {
            this.error = 'Server saved, but it could not start. ' + e.message;
          }
        }
        this.selectedEngineServer = server.id;
        this.resetServer();
        await this.refresh();
        this.$nextTick(this.showEngineServers);
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async serverAction(action, server) {
      if (action === 'delete' && !window.confirm('Remove this server configuration? Its engine installation and assets will remain.')) return;
      this.busy = true;
      this.error = '';
      try {
        const digest = ['start', 'restart'].includes(action) ? {digest: server.plan_digest} : {};
        await this.action('engine_' + action, {id: server.id, ...digest});
        this.message = action === 'delete' ? 'Server configuration removed.' : 'Server ' + action + ' requested.';
        if (action === 'delete' && this.selectedEngineServer === server.id) {
          this.selectedEngineServer = '';
          this.engineServerLog = '';
        }
        await this.refresh();
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async readEngineLogs(id) {
      try {
        const result = await this.action('engine_logs', {id});
        if (this.selectedEngineServer === id) {
          const output = document.getElementById('engine-log-output');
          const follow = !output || output.scrollHeight - output.scrollTop - output.clientHeight < 12;
          this.engineServerLog = result.text || '';
          this.engineLogError = '';
          if (follow) this.$nextTick(() => {
            const log = document.getElementById('engine-log-output');
            if (log) log.scrollTop = log.scrollHeight;
          });
        }
      } catch(e) {
        if (this.selectedEngineServer === id) this.engineLogError = e.message;
      }
    },
    async selectEngineLogs(id) {
      this.selectedEngineServer = id;
      this.engineServerLog = '';
      this.engineLogError = '';
      await this.readEngineLogs(id);
    },
    async previewEngineUninstall(id) {
      this.busy = true;
      this.error = '';
      try {
        this.engineUninstallReview = {id, ...(await this.action('engine_uninstall_preview', {id}))};
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async uninstallEngine() {
      this.busy = true;
      this.error = '';
      try {
        await this.action('engine_uninstall', {id: this.engineUninstallReview.id, digest: this.engineUninstallReview.digest});
        this.engineUninstallReview = null;
        this.message = 'Installation removed.';
        await this.refresh();
      } catch(e) {
        this.error = e.message;
      } finally {
        this.busy = false;
      }
    },
    async refresh() {
      this.loading = true;
      try {
        const [state, catalog] = await Promise.all([this.request('/api/state'), this.action('catalog_list', {})]);
        this.portal = !!state.portal;
        this.account = state.account || {name:'Owner',role:'admin'};
        if (!this.isAdmin && this.executorId === 'local') this.executorId = '';
        if (!this.visibleNavigation.some(n => n.name === this.page)) this.page = 'Overview';
        this.signedIn = true;
        this.settings = {imports: state.imports, data_dir: state.data_dir || state.root};
        this.jobs = state.jobs || [];
        if (this.enginePinJob && this.page === 'Engines') {
          const pending = this.enginePinJob;
          const job = this.jobs.find(j => j.id === pending.id);
          if (job && ['succeeded', 'failed', 'cancelled'].includes(job.status)) {
            this.enginePinJob = null;
            if (JSON.stringify(pending.params) === JSON.stringify(this.engineForm)) {
              if (job.status === 'succeeded') {
                this.message = 'Checksums calculated. Review the files before installing.';
                await this.reviewEngineInstall();
              } else {
                this.error = job.error || 'Checksum download cancelled.';
                this.message = '';
              }
            }
          }
        }
        this.workers = state.workers || [];
        if (!this.eventSource && window.EventSource) {
          this.eventSource = new EventSource('/api/events?after=' + state.cursor);
          this.eventSource.onmessage = ({data}) => {
            const event = JSON.parse(data);
            if (this.selectedJob?.id === event.job_id && !this.jobEvents.some(row => row.id === event.id)) this.jobEvents.push(event);
            clearTimeout(this.eventRefresh);
            this.eventRefresh = setTimeout(() => {this.refresh(); if (this.scoreForm.trial_id) this.readTrial();}, 500);
          };
        }
        if (this.page === 'Settings') this.storage = (await this.action('storage', {})).bytes || {};
        this.records = state.records || [];
        this.assets = catalog.assets || [];
        await this.refreshInventory();
        if (this.page === 'Approvals') await this.refreshApprovals();
        if (this.page === 'Bulk jobs' && this.isAdmin) await this.refreshCampaigns();
        if (this.page === 'Users') await this.userRefresh();
        if (['Workloads', 'Experiments'].includes(this.page)) await this.refreshWorkloadList();
        if (this.page === 'Discover') { const [w, f] = await Promise.all([this.action('watch_list', {}), this.action('finding_list', {})]); this.watches = w.watches || []; this.findings = f.findings || []; }
        if (this.page === 'Results') this.savedViews = (await this.action('benchmark_views', {})).items || [];
        if (['Engines', 'Experiments', 'Library'].includes(this.page)) await this.refreshEngineData();
        if (this.page === 'Runtimes' || (this.page === 'Factory' && !this.trainerDeviceInitialized)) {
          const recipes = await this.action('runtime_recipes', {});
          this.recipes = recipes.items || [];
          if (!this.trainerDeviceInitialized) {
            const devices = [...new Set(this.recipes.filter(r => r.role === 'trainer' && r.supported === true && r.device).map(r => r.device))];
            if (!this.unslothDevice && devices.length === 1) this.unslothDevice = devices[0];
            if (this.trainingPreset.trainer === 'unsloth' && !this.trainingPreset.device) this.trainingPreset.device = this.unslothDevice;
            this.trainerDeviceInitialized = true;
          }
        }
        if (this.selectedAsset) this.selectedAsset = this.assets.find(a => a.id === this.selectedAsset.id) || this.selectedAsset;
        if (this.selectedJob) this.selectedJob = this.jobs.find(j => j.id === this.selectedJob.id) || this.selectedJob;
      } catch (e) { this.error = e.message; }
      finally { this.loading = false; }
    },
    async navigate(page) { if (!this.visibleNavigation.some(n => n.name === page)) return; if (this.page === 'Results' && page !== 'Results') await this.clearDashboard(); this.page = page; this.error = ''; this.message = ''; history.replaceState(null, '', '#' + encodeURIComponent(page.toLowerCase())); this.refresh(); if (page === 'Engines' && !this.engineReleases.length && !this.engineReleaseError) this.loadEngineReleases(); },
    async probeWorker(id) { this.busy = true; this.error = ''; try { await this.action('worker_probe', {worker_id: id}); this.message = 'Worker probe submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewCleanup() { this.error = ''; try { this.cleanupReview = await this.action('cleanup_preview', {before: new Date(this.cleanupBefore).getTime()/1000}); } catch(e) { this.error = e.message; } },
    async cleanup() { this.busy = true; this.error = ''; try { await this.action('cleanup', {before: this.cleanupReview.before, review: this.cleanupReview}); this.cleanupReview = null; this.message = 'Reviewed event history removed.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async disableProfile(id) { this.error = ''; try { await this.action('profile_disable', {id}); this.message = 'Profile disabled.'; await this.refresh(); } catch(e) { this.error = e.message; } },
    async saveProfile() { this.busy = true; this.error = ''; try { await this.action('profile_save', this.profileForm); this.message = 'Profile saved.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async testProfile(id) { this.busy = true; this.error = ''; try { const result = await this.action('profile_test', {id}); this.message = result.available ? 'Profile connection is available.' : 'Profile connection is unavailable.'; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async saveWatch() { this.busy = true; this.error = ''; try { await this.action('watch_save', {...this.watchForm, kinds: [this.watchForm.kind], enabled: true}); this.message = 'Watch saved.'; this.watchForm.name = ''; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async toggleWatch(watch) { this.busy = true; this.error = ''; try { await this.action('watch_toggle', {id: watch.id, enabled: !watch.enabled}); this.message = watch.enabled ? 'Watch paused.' : 'Watch resumed.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async scanWatch(id) { this.busy = true; this.error = ''; try { await this.action('watch_scan', {id}); this.message = 'Scan submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async markFinding(id, disposition) { this.busy = true; this.error = ''; try { await this.action('finding_disposition', {id, disposition}); await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewHub() { this.busy = true; this.error = ''; try { this.hubPreview = (await this.action('hub_preview', {repo_id: this.hubForm.repo_id, repo_type: this.hubForm.repo_type, kind: this.hubForm.kind, revision: this.hubForm.revision, token_env: this.hubForm.token_env || undefined})).preview; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async downloadHub() { this.busy = true; this.error = ''; try { await this.action('hub_download', {preview: this.hubPreview, high_performance: this.hubForm.high_performance}); this.hubPreview = null; this.message = 'Download submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewPublication() { this.busy = true; this.error = ''; try { this.publicationPreview = (await this.action('publication_preview', this.publishForm)).preview; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async submitPublication() { this.busy = true; this.error = ''; try { await this.action('publication_submit', {preview: this.publicationPreview}); this.publicationPreview = null; this.message = 'Publication job submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async bindAdapter() { if (!window.confirm('Bind this adapter to the selected base? The existing declared base is retained and compatibility remains unverified.')) return; this.busy = true; this.error = ''; try { await this.action('catalog_bind_base', {id: this.selectedAsset.id, base_id: this.probeBase}); this.message = 'Base binding saved. Run the activation probe to verify compatibility.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewRuntime(id) { this.error = ''; try { this.runtimePreview = await this.action('runtime_preview', {id}); } catch(e) { this.error = e.message; } },
    async installRuntime() { this.error = ''; this.busy = true; try { await this.action('runtime_install', {id: this.runtimePreview.recipe.id, digest: this.runtimePreview.digest}); this.runtimePreview = null; this.message = 'Installation job submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async runtimeAction(action, id) { this.error = ''; this.busy = true; try { await this.action(action, {id}); this.message = 'Runtime action submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    dataPayload() { const mapping = this.dataForm.messages ? {messages: this.dataForm.messages} : {prompt: this.dataForm.prompt, completion: this.dataForm.completion, ...(this.dataForm.input ? {input: this.dataForm.input} : {})}; return {dataset_id: this.dataForm.dataset_id, mapping}; },
    async inspectData() { this.busy = true; this.error = ''; try { this.dataInspection = await this.action('data_inspect', this.dataPayload()); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async prepareData() { this.busy = true; this.error = ''; try { await this.action('data_prepare', {...this.dataPayload(), expected_digest: this.dataInspection.digest, drop_invalid: this.dataForm.drop_invalid, validation_fraction: this.dataForm.validation_fraction}); this.dataInspection = null; this.message = 'Prepared data saved.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async createMix() { this.busy = true; this.error = ''; try { await this.action('mix_create', {items: [{data_id: this.mixForm.data_id, weight: this.mixForm.weight}, ...this.mixForm.extra], draws: this.mixForm.draws}); this.message = 'Training mix saved.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async createSpecialist() { this.busy = true; this.error = ''; try { await this.action('specialist_create', {...this.specialistForm, mix_id: this.specialistForm.mix_id || undefined}); this.message = 'Specialist saved.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    presetPayload() { const preset = {...this.trainingPreset, target_modules: this.trainingPreset.target_modules.split(',').map(s => s.trim()).filter(Boolean)}; if (preset.trainer === 'cpu_reference') delete preset.installation_id; return preset; },
    chooseMethod() { if (this.factoryForm.method === 'trans_lora') this.trainingPreset.selection = 'final'; },
    chooseTrainer() { this.trainingPreset.installation_id = ''; if (this.trainingPreset.trainer === 'cpu_reference') { this.unslothDevice = this.trainingPreset.device; this.trainingPreset.device = 'cpu'; this.trainingPreset.quantization = 'none'; this.trainingPreset.target_modules = 'c_attn'; this.trainingPreset.learning_rate = .01; this.trainingPreset.max_length = 64; } else { this.trainingPreset.device = this.unslothDevice; this.trainingPreset.quantization = 'none'; this.trainingPreset.target_modules = 'q_proj, v_proj'; this.trainingPreset.learning_rate = .0002; this.trainingPreset.max_length = 512; } },
    chooseTrainerDevice() { this.unslothDevice = this.trainingPreset.device; this.trainingPreset.installation_id = ''; },
    factoryPayload() { const p = {method: this.factoryForm.method, target_ids: this.factoryForm.target_ids, preset: this.presetPayload()}; if (p.method === 'direct_sft') { if (this.factoryForm.mix_id) p.mix_id = this.factoryForm.mix_id; if (this.factoryForm.specialist_id) p.specialist_id = this.factoryForm.specialist_id; if (this.factoryForm.seeds.trim()) p.seeds = this.factoryForm.seeds.split(',').map(s => Number(s.trim())); if (this.factoryForm.variations.trim()) p.variations = JSON.parse(this.factoryForm.variations); if (this.factoryForm.prepare_kit) { p.prepare_kit = true; p.authorised_retention = this.factoryForm.authorised_retention; } } else if (p.method === 'cross_lora') { p.source_adapter_id = this.factoryForm.source_adapter_id; p.source_base_id = this.factoryForm.source_base_id; p.cross_mapping = JSON.parse(this.factoryForm.cross_mapping); p.preset = {decomposition_rank: this.factoryForm.decomposition_rank, export_rank: this.factoryForm.export_rank}; } else { p.kit_id = this.factoryForm.kit_id; p.settings = {...this.transSettings}; } return p; },
    async previewFactory() { this.busy = true; this.error = ''; try { const action = this.factoryForm.method === 'trans_lora' ? 'trans_preview' : 'factory_preview'; this.factoryPlan = (await this.action(action, this.factoryPayload())).plan; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async launchFactory() { this.busy = true; this.error = ''; try { const action = this.factoryForm.method === 'trans_lora' ? 'trans_launch' : 'factory_launch'; const result = await this.action(action, {...this.factoryPayload(), expected_digest: this.factoryPlan.digest}); this.message = result.jobs.length + ' jobs submitted.'; this.factoryPlan = null; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    planRows(plan) { return plan.rows || (plan.targets || []).map(item => ({target_id: item.target.id, generator_id: item.generator?.id, estimates: item.estimates, eligible: true, reasons: []})); },
    planEstimates(estimates) { const e = estimates || {}; const values = []; if (e.effective_batch != null) values.push('Effective batch ' + e.effective_batch); if (e.steps != null) values.push(e.steps + ' steps'); if (e.trainable_parameters != null) values.push(Number(e.trainable_parameters).toLocaleString() + ' trainable parameters'); else values.push('Trainable parameters unavailable'); if (e.backend) values.push(e.backend); if (typeof e.quantization === 'string' && e.quantization !== 'none') values.push(e.quantization); return values.join(' · '); },
    planRuntime(plan) { const p = plan.preset || {}; if (p.trainer === 'cpu_reference') return 'CPU reference trainer · CPU'; if (p.trainer !== 'unsloth') return 'Trainer unavailable'; const version = plan.trainer_runtime?.versions?.unsloth; const device = this.trainerDevices.find(d => d.value === p.device)?.label || p.device || 'device unavailable'; return ['Unsloth' + (version ? ' ' + version : ''), device, p.dtype || 'precision unavailable', p.quantization === '4bit' ? '4-bit base' : p.quantization === 'none' ? 'unquantized base' : p.quantization || 'quantization unavailable'].join(' · '); },
    planInstallation(plan) { const p = plan.preset || {}; if (p.trainer === 'cpu_reference') return 'Built-in CPU reference trainer'; if (plan.trainer_runtime?.id) return 'Verified installation ' + plan.trainer_runtime.id; if (p.installation_id) return 'Installation ' + p.installation_id + ' unavailable or unverified'; return 'No verified trainer installation selected'; },
    planValidation(plan) { if (this.factoryForm.method === 'trans_lora') return 'No validation split. The final checkpoint is selected.'; return (plan.preset || {}).selection === 'best_validation' ? 'Lowest validation loss. A validation slice is required.' : 'Final checkpoint. Validation uses the selected mix when a validation slice is available.'; },
    async inspectTokens() { this.busy = true; this.error = ''; try { this.tokenResult = await this.action('data_tokens', this.tokenForm); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    kitImportPayload() { return {...this.kitImport, validation_cases: JSON.parse(this.kitImport.validation_cases)}; },
    async previewKitImport() { this.busy = true; this.error = ''; try { this.kitImportPlan = (await this.action('trans_kit_import_preview', this.kitImportPayload())).plan; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async importKit() { this.busy = true; this.error = ''; try { await this.action('trans_kit_import', {...this.kitImportPayload(), expected_digest: this.kitImportPlan.digest}); this.kitImportPlan = null; this.message = 'Transfer kit imported.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async exportKit(id) { this.busy = true; this.error = ''; try { const result = await this.action('trans_kit_export', {kit_id: id}); const url = URL.createObjectURL(new Blob([JSON.stringify(result, null, 2)], {type: 'application/json'})); const link = document.createElement('a'); link.href = url; link.download = 'transfer-kit.json'; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewKit() { this.busy = true; this.error = ''; try { this.kitPlan = (await this.action('trans_kit_preview', this.kitForm)).plan; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async prepareKit() { this.busy = true; this.error = ''; try { await this.action('trans_kit_prepare', {...this.kitForm, expected_digest: this.kitPlan.digest}); this.message = 'Transfer kit preparation submitted.'; this.kitPlan = null; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    assetName(id) { return this.assets.find(a => a.id === id)?.name || this.short(id); },
    experimentPayload() { return {bases: [...new Set([this.experimentForm.base, ...this.experimentForm.extraBases])].map(id => ({id})), engines: [{id: this.experimentForm.engine}], workloads: [...new Set([this.experimentForm.workload, ...this.experimentForm.extraWorkloads])].map(id => ({id})), adapters: [...new Set([this.experimentForm.adapter, ...this.experimentForm.extraAdapters].filter(Boolean))].map(id => ({id})), harnesses: [{id: this.experimentForm.harness}], combination: this.experimentForm.combination, include: JSON.parse(this.experimentForm.include), exclude: JSON.parse(this.experimentForm.exclude), repetitions: this.experimentForm.repetitions}; },
    async importMultipleChoice() { this.busy = true; this.error = ''; try { await this.action('benchmark_multiple_choice_import', {...this.multipleChoice, cases: JSON.parse(this.multipleChoice.cases)}); this.message = 'Benchmark workload imported.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewExperiment() {
      this.busy = true; this.error = '';
      try { this.experimentPreview = await this.action('benchmark_preview', this.experimentPayload()); }
      catch (e) { this.error = e.message; } finally { this.busy = false; }
    },
    async freezeExperiment() {
      this.busy = true; this.error = '';
      try { await this.action('benchmark_freeze', {...this.experimentPayload(), expected_manifest_hash: this.experimentPreview.manifest_hash}); this.message = 'Experiment plan frozen.'; this.experimentPreview = null; await this.refresh(); }
      catch (e) { this.error = e.message; } finally { this.busy = false; }
    },
    async controlExperiment(exp, action) { this.busy = true; this.error = ''; try { await this.action('experiment_control', {id: exp.id, action}); this.message = 'Experiment ' + action + ' requested.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async launchExperiment(exp) {
      this.busy = true; this.error = '';
      try { if ((exp.remote_worker || 'local') !== this.executorId) throw new Error('Choose ' + (exp.remote_worker || 'local') + ' to launch this frozen plan.'); const result = await this.action('benchmark_launch', {id: exp.id}); this.message = result.count + ' trials submitted.'; await this.refresh(); }
      catch (e) { this.error = e.message; } finally { this.busy = false; }
    },
    async openResults(id) { this.page = 'Results'; this.resultExperiment = id; await this.loadResults(); },
    async clearDashboard() { const element = document.getElementById('dashboard'); if (element) { const dashboard = await import('/static/dashboard.js'); await dashboard.clearDashboard(element); } },
    async loadResults(layout = null) {
      await this.clearDashboard(); this.analysisResult = null; this.resultData = null; this.error = '';
      if (!this.resultExperiment) return;
      try { this.resultData = await this.action('benchmark_comparison', {id: this.resultExperiment, baseline: this.resultBaseline || null}); await this.$nextTick(); if (this.resultData.facts.length) { const dashboard = await import('/static/dashboard.js'); await dashboard.renderDashboard(document.getElementById('dashboard'), this.resultData.facts, layout); } }
      catch (e) { this.error = e.message; }
    },
    async analyzeResults() { this.busy = true; this.error = ''; try { const dashboard = await import('/static/dashboard.js'); const layout = await dashboard.saveDashboard(document.getElementById('dashboard')); const filters = {}; for (const [field, operator, value] of layout.filter || []) { if (operator !== '==' && operator !== 'in') throw new Error('Server analysis supports equality and in filters. Adjust the Perspective filters before analysis.'); const values = operator === 'in' ? value : [value]; if (filters[field]) throw new Error('Combine repeated filters on the same field before analysis.'); filters[field] = values; } this.analysisResult = await this.action('analysis_comparison', {experiment_id: this.resultExperiment, baseline: this.resultBaseline || null, filters, group_by: layout.group_by || []}); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async rescoreTrial() { this.busy = true; this.error = ''; try { await this.action('benchmark_score', {trial_id: this.scoreForm.trial_id, rule: {kind: this.scoreForm.kind, tolerance: this.scoreForm.tolerance, profile_id: this.scoreForm.profile_id, rubric: this.scoreForm.rubric}}); await this.readTrial(); this.message = this.scoreForm.kind === 'judge' ? 'Judge scoring job submitted.' : 'A new score pass was saved with the retained output.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewRemoteScore() { this.busy = true; this.error = ''; try { this.remoteScorePreview = await this.action('worker_score_preview', this.remoteScore); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async submitRemoteScore() { this.busy = true; this.error = ''; try { await this.action('worker_score', {...this.remoteScore, digest: this.remoteScorePreview.digest}); this.message = 'Remote scoring requested.'; this.remoteScorePreview = null; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async exportResults(format) { this.busy = true; this.error = ''; try { const result = await this.action('benchmark_export', {id: this.resultExperiment, format, baseline: this.resultBaseline || null, include_raw: false}); const url = URL.createObjectURL(new Blob([result.content], {type: result.media_type})); const link = document.createElement('a'); link.href = url; link.download = result.filename; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async openView() { const view = this.savedViews.find(v => v.id === this.selectedView); if (!view) return; this.resultExperiment = view.experiment_id; this.resultBaseline = view.baseline || ''; this.resultMetric = view.metric || 'task_success'; this.viewName = view.name || ''; await this.loadResults(view.layout || null); },
    async saveView() {
      this.busy = true; this.error = '';
      try { const dashboard = await import('/static/dashboard.js'); const layout = await dashboard.saveDashboard(document.getElementById('dashboard')); await this.action('benchmark_view_save', {name: this.viewName || 'Comparison ' + this.short(this.resultExperiment), experiment_id: this.resultExperiment, baseline: this.resultBaseline || null, metric: this.resultMetric, filters: layout.filter || [], grouping: layout.group_by || [], visualisation: layout.plugin, layout}); this.message = 'Comparison view saved.'; this.savedViews = (await this.action('benchmark_views', {})).items || []; }
      catch (e) { this.error = e.message; } finally { this.busy = false; }
    },
    async probeIsolation() { this.busy = true; this.error = ''; try { await this.action('benchmark_isolation_probe', this.isolationForm); this.message = 'Isolation probe submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewConversion() { this.busy = true; this.error = ''; try { this.conversionPlan = (await this.action('conversion_preview', this.conversionForm)).plan; } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async launchConversion() { this.busy = true; this.error = ''; try { await this.action('conversion_launch', {...this.conversionForm, expected_digest: this.conversionPlan.digest}); this.conversionPlan = null; this.message = 'Conversion job submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async previewImport() {
      this.error = ''; this.message = ''; this.busy = true;
      try { const result = await this.action('catalog_preview', {...this.importForm}); this.importPreview = result.preview || result; }
      catch (e) { this.error = e.message; }
      finally { this.busy = false; }
    },
    async importAsset() {
      if (!this.importPreview) return;
      this.error = ''; this.busy = true;
      try {
        const digest = this.importPreview.manifest?.digest || this.importPreview.manifest_digest || this.importPreview.digest;
        await this.action('catalog_import', {...this.importForm, expected_digest: digest});
        this.showImport = false; this.importPreview = null; this.importForm = {name: '', kind: 'model', path: '', linked: false};
        this.message = 'Import submitted.'; await this.refresh();
      } catch (e) { this.error = e.message; }
      finally { this.busy = false; }
    },
    async recordIsolationFailure() { this.busy = true; this.error = ''; try { await this.action('benchmark_isolation_failure', {base_id: this.probeBase, adapter_id: this.selectedAsset.id, evidence: this.isolationEvidence}); this.message = 'Isolation failure recorded.'; this.isolationEvidence = ''; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async probeAdapter() { this.busy = true; this.error = ''; try { await this.action('benchmark_probe', {base_id: this.probeBase, adapter_id: this.selectedAsset.id, engine_id: this.probeEngine}); this.message = 'Adapter activation probe submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async assetAction(action) {
      if (action === 'evict' && !window.confirm('Evict this local copy? The catalogue record will be retained.')) return;
      this.error = ''; this.busy = true;
      try { const result = await this.action('catalog_' + action, {id: this.selectedAsset.id}); this.message = result.message || (action === 'verify' ? 'Verification submitted.' : 'Copy eviction submitted.'); await this.refresh(); }
      catch (e) { this.error = e.message; }
      finally { this.busy = false; }
    },
    async selectJob(job) { this.selectedJob = job; this.jobDetail = null; this.jobEvents = []; this.checkpoints = []; try { const [detail, events] = await Promise.all([this.action('job', {id: job.id}), this.action('events', {job_id: job.id, after: 0})]); this.jobDetail = detail; this.jobEvents = events.items || []; if (job.action === 'remote_execute') this.checkpoints = job.result?.checkpoints || []; if ((job.action === 'factory_train' && job.payload?.plan?.method === 'direct_sft') || job.action === 'trans_run') this.checkpoints = (await this.action('checkpoints', {id: job.id})).items || []; } catch (e) { this.error = e.message; } },
    async recoverTraining(checkpoint, mode) { this.busy = true; this.error = ''; try { if (this.executorId !== this.selectedJob.worker) throw new Error('Choose '+this.selectedJob.worker+' to recover this checkpoint.'); await this.action('recover_training', {id: checkpoint.child_id || this.selectedJob.id, step: checkpoint.step, digest: checkpoint.digest, mode}); this.message = 'Recovery job submitted.'; await this.refresh(); } catch(e) { this.error = e.message; } finally { this.busy = false; } },
    async jobAction(action) {
      this.error = ''; this.busy = true;
      try { await this.action('control', {id: this.selectedJob.id, action}); this.message = 'Job ' + action + ' requested.'; await this.refresh(); }
      catch (e) { this.error = e.message; }
      finally { this.busy = false; }
    },
    short(v) { return v ? String(v).slice(0, 14) : 'Unknown'; },
    date(v) { if (!v) return '—'; const d = new Date(typeof v === 'number' ? v * 1000 : v); return isNaN(d) ? String(v) : d.toLocaleString(); },
    statusClass(v) { return ['verified', 'available', 'complete', 'succeeded'].includes(v) ? 'good' : ['failed', 'missing', 'error', 'cancelled'].includes(v) ? 'bad' : 'neutral'; }
  },
  mounted() {
    const page = this.navigation.find(n => n.name.toLowerCase() === location.hash.slice(1).toLowerCase().replaceAll('%20',' '));
    if (page) this.page = page.name;
    this.refresh().then(() => { if (this.page === 'Engines' && this.isAdmin) this.loadEngineReleases(); });
    this.timer = setInterval(() => this.refresh(), 10000);
  },
  unmounted() { clearInterval(this.timer); clearTimeout(this.eventRefresh); this.eventSource?.close(); }
});
window.primevueReady.then(() => {
  app.use(primevue.config.default);
  for (const [name, component] of Object.entries({PButton: primevue.button, PInputText: primevue.inputtext, PDropdown: primevue.dropdown, PCheckbox: primevue.checkbox, PDataTable: primevue.datatable, PColumn: primevue.column, PTag: primevue.tag})) app.component(name, component);
  app.mount('#app');
}).catch(error => { document.getElementById('app').removeAttribute('v-cloak'); document.getElementById('app').textContent = 'Interface assets failed to load: ' + error.message; });
