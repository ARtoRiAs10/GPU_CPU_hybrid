# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Repository kickoff: README, architecture notes, production plan, ADR template.
- Pure-Python reference tiered block manager (`hybrid_kv`) with LRU eviction,
  pinning, promotion/demotion, and per-tier statistics.
- CPU-only CI (lint + tests), issue/PR templates, CODEOWNERS, dependabot.
