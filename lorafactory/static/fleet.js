/* The worker inventory uses the same state as the rest of the application. */
window.FleetView = {
  data() {
    return {fleetSearch: '', fleetStatus: 'all'};
  },
  computed: {
    fleetOnline() {
      return this.workers.filter(worker => worker.status === 'online').length;
    },
    fleetAccelerators() {
      return this.workers.reduce((count, worker) => count + (worker.accelerators || []).length, 0);
    },
    fleetActiveJobs() {
      return this.jobs.filter(job => ['running', 'queued', 'blocked', 'paused'].includes(job.status)).length;
    },
    fleetFilteredWorkers() {
      const term = this.fleetSearch.trim().toLocaleLowerCase();
      return this.workers.filter(worker => {
        if (this.fleetStatus !== 'all' && worker.status !== this.fleetStatus) return false;
        if (!term) return true;
        const searchable = [worker.name, worker.id, worker.platform, worker.arch,
          worker.cpu?.model, ...(worker.accelerators || []).flatMap(item => [item.name, item.backend])];
        return searchable.some(value => String(value || '').toLocaleLowerCase().includes(term));
      });
    }
  },
  methods: {
    fleetBytes(value) {
      if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return 'Not reported';
      if (value === 0) return '0 B';
      const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB', 'PiB'];
      const exponent = Math.min(Math.floor(Math.log(value) / Math.log(1024)), units.length - 1);
      const amount = value / (1024 ** exponent);
      return (exponent ? amount.toFixed(amount < 10 ? 1 : 0) : String(amount)) + ' ' + units[exponent];
    },
    fleetCount(value, unit) {
      return typeof value === 'number' && Number.isFinite(value) ? `${value} ${unit}` : 'Not reported';
    },
    fleetTime(value) {
      if (typeof value !== 'number' || !Number.isFinite(value)) return 'Not reported';
      const date = new Date(value * 1000);
      return Number.isNaN(date.valueOf()) ? 'Not reported' : date.toLocaleString();
    },
    fleetMemory(worker, accelerator) {
      const live = (worker.telemetry?.gpu || []).find(item => item.id === accelerator.id);
      return live?.memory_free ?? accelerator.memory_free;
    },
    fleetJobs(worker) {
      return this.jobs.filter(job => job.worker === worker.id && ['running', 'queued', 'blocked', 'paused'].includes(job.status));
    },
    fleetRuntimes(worker) {
      return Object.entries(worker.runtimes || {}).filter(([, value]) => value !== null && value !== undefined && value !== '');
    },
    fleetCapabilities(worker) {
      const capabilities = worker.capabilities;
      if (Array.isArray(capabilities)) {
        return capabilities.map(item => typeof item === 'string' ? item : item?.name || item?.id).filter(Boolean);
      }
      if (capabilities && typeof capabilities === 'object') {
        return Object.entries(capabilities).filter(([, enabled]) => enabled === true).map(([name]) => name);
      }
      return [];
    },
    fleetReservationName(item) {
      if (typeof item === 'string') return item;
      if (!item || typeof item !== 'object') return 'Reservation';
      const resource = item.resource || item.kind || item.name || 'Reservation';
      const amount = item.amount ?? item.count;
      return amount === undefined || amount === null ? resource : `${resource} · ${amount}`;
    },
    fleetReservationResources(item) {
      if (!item || typeof item !== 'object' || !item.resources || typeof item.resources !== 'object') return '';
      return Object.entries(item.resources).map(([name, value]) => {
        const quantity = ['ram', 'disk'].includes(name) && typeof value === 'number' ? this.fleetBytes(value) : value;
        return `${name}: ${quantity}`;
      }).join(' · ');
    },
    fleetInstallName(item) {
      return [item.name || item.engine || item.kind || 'Installation', item.tag || item.version, item.target]
        .filter(Boolean).join(' · ');
    }
  }
};
