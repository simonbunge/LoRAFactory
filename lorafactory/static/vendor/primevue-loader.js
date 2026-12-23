// PrimeVue 3.53.1 UMD modules in dependency order. Load Vue first.
window.primevueReady = (async () => {
  for (const src of [
  "/static/vendor/primevue/utils/utils.min.js",
  "/static/vendor/primevue/api/api.min.js",
  "/static/vendor/primevue/config/config.min.js",
  "/static/vendor/primevue/usestyle/usestyle.min.js",
  "/static/vendor/primevue/base/style/basestyle.min.js",
  "/static/vendor/primevue/badge/style/badgestyle.min.js",
  "/static/vendor/primevue/basecomponent/basecomponent.min.js",
  "/static/vendor/primevue/badge/badge.min.js",
  "/static/vendor/primevue/baseicon/style/baseiconstyle.min.js",
  "/static/vendor/primevue/baseicon/baseicon.min.js",
  "/static/vendor/primevue/icons/spinner/index.min.js",
  "/static/vendor/primevue/basedirective/basedirective.min.js",
  "/static/vendor/primevue/ripple/style/ripplestyle.min.js",
  "/static/vendor/primevue/ripple/ripple.min.js",
  "/static/vendor/primevue/button/style/buttonstyle.min.js",
  "/static/vendor/primevue/button/button.min.js",
  "/static/vendor/primevue/inputtext/style/inputtextstyle.min.js",
  "/static/vendor/primevue/inputtext/inputtext.min.js",
  "/static/vendor/primevue/icons/blank/index.min.js",
  "/static/vendor/primevue/icons/check/index.min.js",
  "/static/vendor/primevue/icons/chevrondown/index.min.js",
  "/static/vendor/primevue/icons/search/index.min.js",
  "/static/vendor/primevue/icons/times/index.min.js",
  "/static/vendor/primevue/overlayeventbus/overlayeventbus.min.js",
  "/static/vendor/primevue/portal/portal.min.js",
  "/static/vendor/primevue/virtualscroller/style/virtualscrollerstyle.min.js",
  "/static/vendor/primevue/virtualscroller/virtualscroller.min.js",
  "/static/vendor/primevue/dropdown/style/dropdownstyle.min.js",
  "/static/vendor/primevue/dropdown/dropdown.min.js",
  "/static/vendor/primevue/checkbox/style/checkboxstyle.min.js",
  "/static/vendor/primevue/checkbox/checkbox.min.js",
  "/static/vendor/primevue/icons/arrowdown/index.min.js",
  "/static/vendor/primevue/icons/arrowup/index.min.js",
  "/static/vendor/primevue/paginator/style/paginatorstyle.min.js",
  "/static/vendor/primevue/icons/angledoubleleft/index.min.js",
  "/static/vendor/primevue/icons/angledown/index.min.js",
  "/static/vendor/primevue/icons/angleup/index.min.js",
  "/static/vendor/primevue/inputnumber/style/inputnumberstyle.min.js",
  "/static/vendor/primevue/inputnumber/inputnumber.min.js",
  "/static/vendor/primevue/icons/angledoubleright/index.min.js",
  "/static/vendor/primevue/icons/angleright/index.min.js",
  "/static/vendor/primevue/icons/angleleft/index.min.js",
  "/static/vendor/primevue/paginator/paginator.min.js",
  "/static/vendor/primevue/datatable/style/datatablestyle.min.js",
  "/static/vendor/primevue/icons/chevronright/index.min.js",
  "/static/vendor/primevue/icons/bars/index.min.js",
  "/static/vendor/primevue/icons/pencil/index.min.js",
  "/static/vendor/primevue/radiobutton/style/radiobuttonstyle.min.js",
  "/static/vendor/primevue/radiobutton/radiobutton.min.js",
  "/static/vendor/primevue/focustrap/style/focustrapstyle.min.js",
  "/static/vendor/primevue/focustrap/focustrap.min.js",
  "/static/vendor/primevue/icons/filter/index.min.js",
  "/static/vendor/primevue/icons/filterslash/index.min.js",
  "/static/vendor/primevue/icons/plus/index.min.js",
  "/static/vendor/primevue/icons/trash/index.min.js",
  "/static/vendor/primevue/icons/sortalt/index.min.js",
  "/static/vendor/primevue/icons/sortamountdown/index.min.js",
  "/static/vendor/primevue/icons/sortamountupalt/index.min.js",
  "/static/vendor/primevue/datatable/datatable.min.js",
  "/static/vendor/primevue/column/style/columnstyle.min.js",
  "/static/vendor/primevue/column/column.min.js",
  "/static/vendor/primevue/tag/style/tagstyle.min.js",
  "/static/vendor/primevue/tag/tag.min.js"
]) {
    await new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = src;
      script.onload = resolve;
      script.onerror = () => reject(new Error(`Failed to load ${src}`));
      document.head.appendChild(script);
    });
  }
  return window.primevue;
})();
