# Release checks

## Application

- The production Next.js build completed with the gallery fallback enabled.
- 31 backend tests passed in the API environment. The two tests needing image-processing dependencies were run separately in the GPU environment. Both passed.
- Chrome loaded the four standalone models from a local HTTP server. The Loader was also checked in Geometry and Point cloud modes.
- A separate 37-camera recovery check reused a saved 7,000-step model, then ran foreground isolation and packaging. Recovery time excludes alignment and training.
- The downloaded standalone owl ZIP passed an integrity check and ran from a static server. User photos and this test model are excluded from the repository.

## Quality evidence

[Per-view synthetic results](object-benchmark.json) report comparisons against ten held-out views per model. [The automatic 34-photo Buddha run](fresh-upload-result.json) is separate from the manually refined 67-photo demo. The [gallery manifest](gallery-verification.json) records the four compact files.

Unseen areas, weak texture, moving subjects and reflective materials can still cause gaps or floaters. The browser viewer omits higher-order view-dependent color terms. A clean build of the external Windows CUDA extensions on an independent system and multi-user GPU deployment remain unverified.
