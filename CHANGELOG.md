# Changelog

## 0.1.0a1 — Open Alpha

- Name the project and desktop viewer **Aschammeli**; add a shared version to saved forecasts and CLI output.
- Fix the precipitation legend shrinking on repeated redraws by replacing the colorbar and its layout locator cleanly. Cover dimensions as well as axes count in regression tests.
- Add optional small D20-dependent evaporation and pressure-acceleration modifiers. Defaults are ±5% and ±2.5%; the influence is configurable and can be disabled. Wave speed and nest boundary impedance use the modified acceleration consistently.
- Preserve old archive behavior by treating a missing D20 influence as zero; record effective multipliers for new forecasts.
- Include regional climates, Tuomela cooling, day/night and cloud feedback, ongoing disturbances, convection proxies, hourly point queries and GIF/MP4 export.
- Add Linux setup and launch scripts, a compact sharing layout, validation instructions and known limitations. Preserve old forecasts and experiments locally.
