/* User and worker enrollment controls share the application service API. */
window.UserView = {
  data() {
    return {
      userItems: [], userLocal: null, userDevices: [], userAccounts: [], userAccessToken: null,
      userForm: {id: '', name: '', picture: null, role: 'user'},
      userPictureChanged: false, userCode: '', userReview: null, userApproveId: ''
    };
  },
  methods: {
    async userRefresh() {
      try {
        const [users, devices, accounts] = await Promise.all([this.action('user_list', {}), this.action('device_list', {}), this.action('account_list', {})]);
        this.userItems = users.users || [];
        this.userLocal = users.local_user_id || null;
        this.userDevices = devices.workers || [];
        this.userAccounts = accounts.accounts || [];
      } catch (error) { this.error = error.message; }
    },
    userReset() {
      this.userForm = {id: '', name: '', picture: null, role: 'user'};
      this.userPictureChanged = false;
      const input = document.getElementById('user-picture-input');
      if (input) input.value = '';
    },
    userEdit(user) {
      this.userForm = {id: user.id, name: user.name, picture: user.picture || null, role: user.role || 'user'};
      this.userPictureChanged = false;
      document.getElementById('user-editor')?.scrollIntoView({behavior: 'smooth'});
    },
    userImage(event) {
      const file = event.target.files?.[0];
      if (!file) return;
      if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || file.size > 256 * 1024) {
        this.error = 'Choose a PNG, JPEG or WebP image of 256 KiB or less.';
        event.target.value = '';
        return;
      }
      const reader = new FileReader();
      reader.onload = () => {this.userForm.picture = reader.result; this.userPictureChanged = true;};
      reader.onerror = () => {this.error = 'The profile picture could not be read.';};
      reader.readAsDataURL(file);
    },
    async userSave() {
      this.busy = true; this.error = '';
      try {
        const payload = {name: this.userForm.name, role: this.userForm.role, ...(this.userForm.id ? {id: this.userForm.id} : {})};
        if (this.userPictureChanged) payload.picture = this.userForm.picture;
        await this.action('user_save', payload);
        this.userReset(); await this.userRefresh(); this.message = 'User saved.';
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async userDisable(user) {
      if (!window.confirm('Disable this user? Their worker credentials will no longer be accepted.')) return;
      this.busy = true; this.error = '';
      try { await this.action('user_disable', {id: user.id}); await this.userRefresh(); this.message = 'User disabled.'; }
      catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async userEnable(user) {
      this.busy = true; this.error = '';
      try { await this.action('user_enable', {id: user.id}); await this.userRefresh(); this.message = 'User enabled.'; }
      catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async userSetLocal(id) {
      this.busy = true; this.error = '';
      try { await this.action('user_local_set', {id: id || null}); await this.userRefresh(); this.message = 'Local contributor updated.'; }
      catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async accountIssue(user) {
      if (this.userAccounts.some(a => a.user_id === user.id && !a.revoked) && !window.confirm('Issue a new access token? The existing token will stop working.')) return;
      this.busy = true; this.error = ''; this.userAccessToken = null;
      try {
        this.userAccessToken = await this.action('account_issue', {id: user.id});
        await this.userRefresh();
        this.message = 'Access token issued. Copy it now for secure sharing.';
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async accountRevoke(user) {
      if (!window.confirm('Revoke this user’s access token?')) return;
      this.busy = true; this.error = '';
      try { await this.action('account_revoke', {id: user.id}); this.userAccessToken = null; await this.userRefresh(); this.message = 'User access revoked.'; }
      catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async accountCopy() {
      try { await navigator.clipboard.writeText(this.userAccessToken.token); this.message = 'Access token copied.'; }
      catch (error) { this.error = 'Copy the token from the field below.'; }
    },
    async deviceReview() {
      this.busy = true; this.error = ''; this.userReview = null;
      try { this.userReview = await this.action('device_review', {code: this.userCode}); }
      catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async deviceDecision(approve) {
      this.busy = true; this.error = '';
      try {
        await this.action(approve ? 'device_approve' : 'device_deny', {
          code: this.userCode, ...(approve ? {user_id: this.userApproveId} : {})
        });
        this.userReview = null; this.userCode = ''; this.userApproveId = '';
        await this.userRefresh();
        this.message = approve ? 'Worker approved. It can finish connecting.' : 'Worker request denied.';
      } catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    async deviceRevoke(device) {
      if (!window.confirm('Revoke this worker’s access?')) return;
      this.busy = true; this.error = '';
      try { await this.action('device_revoke', {identity: device.identity}); await this.userRefresh(); this.message = 'Worker access revoked.'; }
      catch (error) { this.error = error.message; }
      finally { this.busy = false; }
    },
    contributorName(id) { return this.userItems.find(user => user.id === id)?.name || id; }
  }
};
