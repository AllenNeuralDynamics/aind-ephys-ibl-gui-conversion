# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## v0.10.0 (2026-12-19)

### Feat

- support native Open Ephys recordings

## v0.9.4 (2026-12-03)

### Fix

- report unmatched declared probe streams as coverage warnings

## v0.9.3 (2026-12-02)

### Fix

- omit unavailable surface QC for main-only recordings

## v0.9.2 (2026-12-02)

### Fix

- restore presumed surface roles for non-main recordings

## v0.9.1 (2026-12-02)

### Fix

- attribute converter logs and reduce routine noise

## v0.9.0 (2026-12-01)

### Feat

- preserve validation expectations and evidence (#52)

## v0.8.4 (2026-12-01)

### Fix

- extract matching segments from unsplit analyzers

## v0.8.3 (2026-11-25)

### Fix

- validate NP1 pairs using recorded timing

## v0.8.2 (2026-11-24)

### Fix

- prefer retained preprocessing source provenance
- distinguish acquisition names from sorting segment labels

## v0.8.1 (2026-11-21)

### Fix

- preserve local spike shank indices for split collections

## v0.8.0 (2026-11-20)

### Feat

- drive ephys extraction from discovery inventory and plans

### Fix

- require validated ANTs version for clean wheel installs
- preserve the legacy longest-segment conversion case
- constrain extraction to the supported Zarr 2 stack

## v0.7.2 (2026-11-13)

### Fix

- skip short blocks

## v0.7.1 (2026-11-12)

### Fix

- drop the unused iblatlas dependency

## v0.7.0 (2026-10-23)

### Feat

- run raw activity by default
- merge the raw activity metric

### Fix

- use physical neighborhoods and enforce activity peak spacing

### Refactor

- resolve default extra metrics outside extract_continuous
- run raw activity through sampled metric extensions

## v0.6.2 (2026-10-23)

### Fix

- opt in to numcodecs Pickle decoding only while loading analyzers

## v0.6.1 (2026-10-21)

### Fix

- recover legacy curated QC and decoder labels (#45)

## v0.6.0 (2026-10-17)

### Feat

- **metrics**: add function-based sampled metric extensions

## v0.5.1 (2026-10-16)

### Fix

- load experiment zarrs by their on-disk numbers

## v0.5.0 (2026-09-15)

### Feat

- **metrics**: select blocks for coherency

### Refactor

- remove unused frequency utilities

## v0.4.0 (2026-08-18)

### Feat

- add optional session_folder to extract_spikes
- add optional session_folder to extract_continuous
- match stream_to_use against probe/collection token
- **ephys**: add contact IDs to channel geometry
- **ephys**: emit explicit geometry contract

### Fix

- **io**: save block RMS on canonical channel-table rows
- **metrics**: order contacts by depth, then lateral position
- **channel-metadata**: use integer-micrometre geometry as deduplication key
- **ephys**: use the surface recording's own experiment count
- try to make detection of analyzer folder more flexible
- **channel-metadata**: derive shank from contact id, not flat group

### Refactor

- remove export to phy and use analyzer directly

## v0.3.3 (2026-07-22)

### Fix

- preserve block ordering to align LFP/RMS data with channel coordinates (#41)

## v0.3.2 (2026-07-03)

### Fix

- use largest segment for multi segment recording (#42)

## v0.3.1 (2026-04-29)

### Perf

- remove unnecessary allocs

## v0.3.0 (2026-04-25)

### BREAKING CHANGE

- extract_continuous's metrics implementation switched
from a SpikeInterface filter chain to FFT-based computation in commit
ba9a482. Consumer-visible changes:

### Feat

- document FFT metrics rewrite as breaking change

## v0.2.2 (2026-03-24)

### Fix

- constrain parallelism in save_rms_and_lfp_spectrum

## v0.2.1 (2026-03-24)

### Fix

- breaking changes in spike interface 0.104 (#29)

## v0.2.0 (2026-02-26)

### Feat

- 25 adapt lfp correlation for multi-shank probes (#26)

### Fix

- extract probe names from streams (#15)

## v0.0.0 (2024-12-12)
