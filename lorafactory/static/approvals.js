/* Review controls call the same authenticated services as HTTP and MCP. */
window.ApprovalView = {
  data() {
    return {
      approvalStatus: 'pending', approvalKind: '', approvalSearch: '',
      approvalItems: [], approvalCounts: {}, approvalTotal: 0,
      approvalOffset: 0, approvalLimit: 25, approvalLoading: false, approvalListSeq: 0,
      approvalSelected: [], approvalDetail: null, approvalDetailLoading: false, approvalDetailSeq: 0,
      approvalDecision: '', approvalDecisionItems: [], approvalReason: ''
    };
  },
  computed: {
    approvalFilteredItems() {
      const search = this.approvalSearch.trim().toLocaleLowerCase();
      if (!search) return this.approvalItems;
      return this.approvalItems.filter(item =>
        [item.kind, item.output_id, item.job_id, item.submitter, item.worker, item.contributor]
          .some(value => String(value || '').toLocaleLowerCase().includes(search))
      );
    },
    approvalVisiblePending() {
      return this.approvalFilteredItems.filter(item => item.status === 'pending');
    },
    approvalAllVisibleSelected() {
      return this.approvalVisiblePending.length > 0 &&
        this.approvalVisiblePending.every(item => this.approvalIsSelected(item));
    }
  },
  methods: {
    approvalKey(item) {
      return item.kind + ':' + item.output_id;
    },
    approvalKindName(kind) {
      if (kind === 'adapter') return 'Adapter';
      if (kind === 'benchmark' || kind === 'benchmark_result' || kind === 'trial') return 'Benchmark trial';
      return String(kind || 'Output').replaceAll('_', ' ');
    },
    approvalShort(value) {
      const text = String(value || '');
      return text.length > 18 ? text.slice(0, 14) + '…' : text || 'Not recorded';
    },
    approvalPerson(identity, reportedName) {
      if (!identity) return 'Not recorded';
      const userId = String(identity).replace(/^(?:user|admin):/, '');
      const localName = (this.userItems || []).find(user => user.id === userId)?.name;
      const accountName = this.account?.id === userId ? this.account.name : null;
      return reportedName || localName || accountName || identity;
    },
    approvalIsSelected(item) {
      return this.approvalSelected.includes(this.approvalKey(item));
    },
    approvalToggle(item, checked) {
      const key = this.approvalKey(item);
      this.approvalSelected = checked
        ? [...new Set([...this.approvalSelected, key])]
        : this.approvalSelected.filter(value => value !== key);
    },
    approvalSelectVisible(checked) {
      const keys = this.approvalVisiblePending.map(item => this.approvalKey(item));
      this.approvalSelected = checked
        ? [...new Set([...this.approvalSelected, ...keys])]
        : this.approvalSelected.filter(value => !keys.includes(value));
    },
    async refreshApprovals() {
      const sequence = ++this.approvalListSeq;
      this.approvalLoading = true;
      try {
        const params = {offset: this.approvalOffset, limit: this.approvalLimit};
        if (this.approvalStatus !== 'all') params.status = this.approvalStatus;
        if (this.approvalKind) params.kind = this.approvalKind;
        const result = await this.action('approval_list', params);
        if (sequence !== this.approvalListSeq) return;
        this.approvalItems = result.items || [];
        this.approvalCounts = result.counts || {};
        this.approvalTotal = result.total || 0;
        const allowed = new Set(this.approvalItems.filter(item => item.status === 'pending').map(this.approvalKey));
        this.approvalSelected = this.approvalSelected.filter(key => allowed.has(key));
      } catch (error) { if (sequence === this.approvalListSeq) this.error = error.message; }
      finally { if (sequence === this.approvalListSeq) this.approvalLoading = false; }
    },
    async approvalSetStatus(status) {
      this.approvalStatus = status; this.approvalOffset = 0; this.approvalSelected = [];
      this.approvalClose(); this.approvalDecision = '';
      await this.refreshApprovals();
    },
    async approvalApplyKind() {
      this.approvalOffset = 0; this.approvalSelected = []; this.approvalClose();
      this.approvalDecision = ''; await this.refreshApprovals();
    },
    async approvalPage(change) {
      this.approvalOffset = Math.max(0, this.approvalOffset + change * this.approvalLimit);
      this.approvalSelected = []; this.approvalClose(); this.approvalDecision = '';
      await this.refreshApprovals();
    },
    async approvalOpen(item) {
      const sequence = ++this.approvalDetailSeq;
      this.approvalDetailLoading = true; this.approvalDetail = null;
      try {
        const result = await this.action('approval_get', {kind: item.kind, output_id: item.output_id});
        if (sequence !== this.approvalDetailSeq) return;
        this.approvalDetail = result;
        this.$nextTick(() => document.getElementById('approval-detail')?.scrollIntoView({behavior: 'smooth', block: 'nearest'}));
      } catch (error) { if (sequence === this.approvalDetailSeq) this.error = error.message; }
      finally { if (sequence === this.approvalDetailSeq) this.approvalDetailLoading = false; }
    },
    approvalClose() {
      this.approvalDetailSeq++; this.approvalDetailLoading = false; this.approvalDetail = null;
    },
    approvalBegin(decision, items) {
      if (!this.isAdmin) return;
      const candidates = items.filter(item => item.status === 'pending');
      if (!candidates.length) return;
      this.approvalDecision = decision;
      this.approvalDecisionItems = candidates.map(item => ({kind: item.kind, output_id: item.output_id}));
      this.approvalReason = '';
      this.$nextTick(() => document.getElementById('approval-confirm')?.scrollIntoView({behavior: 'smooth', block: 'nearest'}));
    },
    approvalBeginSelected(decision) {
      this.approvalBegin(decision, this.approvalItems.filter(item => this.approvalIsSelected(item)));
    },
    approvalCancelDecision() {
      this.approvalDecision = ''; this.approvalDecisionItems = []; this.approvalReason = '';
    },
    async approvalSubmit() {
      if (!this.isAdmin || !this.approvalDecisionItems.length) return;
      if (this.approvalDecision === 'rejected' && !this.approvalReason.trim()) {
        this.error = 'Enter a reason for rejection.';
        return;
      }
      this.busy = true; this.error = '';
      try {
        const detail = this.approvalDetail?.candidate;
        const result = await this.action('approval_decide', {
          items: this.approvalDecisionItems,
          decision: this.approvalDecision,
          ...(this.approvalReason.trim() ? {reason: this.approvalReason.trim()} : {})
        });
        const count = (result.items || this.approvalDecisionItems).length;
        const decision = this.approvalDecision;
        this.approvalCancelDecision(); this.approvalSelected = [];
        this.message = count + (count === 1 ? ' submission ' : ' submissions ') + (decision === 'approved' ? 'approved.' : 'rejected.');
        await this.refreshApprovals();
        if (detail) await this.approvalOpen(detail);
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    }
  }
};
