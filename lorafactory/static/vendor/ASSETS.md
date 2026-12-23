# Offline browser assets

The files in this directory are unmodified browser distributions from the following pinned npm release tarballs. These tarballs are unpacked here at development time. Running or installing LoRAFactory requires no npm, Node.js, CDN or frontend build.

- Vue 3.5.13, MIT, `vue/LICENSE`
- PrimeVue 3.53.1, MIT, `primevue/LICENSE.md`
- PrimeIcons 7.0.0, MIT, `primeicons/LICENSE`
- FINOS Perspective, Perspective Viewer, Datagrid and D3FC 2.10.1, Apache-2.0, each package has a `LICENSE` file

`primevue-loader.js` is LoRAFactory application code. It loads the selected prebuilt PrimeVue UMD files and their dependencies in dependency order. Perspective's local CDN distributions resolve their own worker and WebAssembly files relative to their module URLs.
