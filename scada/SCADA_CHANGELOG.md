# SCADA-cugraph-gnn Changelog

## 0.0.2 (2026-03-31)

### Bug Fixes

### Improvements

- Modified the code to enable multi-GPU exploitation
- Added the heterogenerous node classifier example from scada_wholegraph

### Documentation

## 0.0.1 (2026-03-19)

### Bug Fixes

### Improvements

- Migrated all SCADA-related code changes from the Wholegraph/DGL implementation to cugraph-gnn 26.04 codebase
- Modified the CMakeList.txt to address the CCCL incompatibility issues between SCADA and cugraph-gnn 26.04
- Modified the node_classifier.py code to (1) use Torch instead of apex, (2) Use "pyg" as the framework, and (2) use "spawn" as the launch-agent 

### Documentation

- Added comprehensive `Scada-cugraph-gnn-v0.0.1_build.md` 
