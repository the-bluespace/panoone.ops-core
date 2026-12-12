# panoone.ops-core

Metadata processing operations used by the PanoOne data engine. The engine loads this version internally; installing the package does not replace the engine.

For [PanoOne](https://github.com/fanrj3/PanoOne) 0.7.0. 

Install from the Plugins page: `github:the-bluespace/panoone.ops-core@v0.1.0`.
The release contains a portable `.panoplugin` and its SHA-256 checksum. These packages are not publisher-signed.

## Build

With Node.js 24+ and the PanoOne 0.7.0 checkout at `../PanoOne` (install its service dependencies first):

```sh
node ../PanoOne/scripts/plugins/update-files.mjs plugin
node ../PanoOne/scripts/plugins/pack-release.mjs .
```

The source in `plugin/` is also used for application builds. Packaging stages a separate copy under a temporary directory and writes release assets to `dist/`.
