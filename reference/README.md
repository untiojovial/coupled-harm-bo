# reference

Byte-identical snapshot of the implementations imported by the studies, from the author's `axisforge-bo`
package (version 0.2.0):

- `axisforge_bo/`: exact Gaussian process, kernels, acquisition functions and the benchmark functions used by the
  pilot (only the modules the studies import);
- `research_grasping/contextual_transfer/`: the prequential mixture (`AdaptiveTransfer`), the multi-task Gaussian
  process with fixed task correlation (`FixedICM`) and RGPE.

The files are unchanged; `SHA256SUMS` lists their checksums (`sha256sum -c SHA256SUMS` from this directory).
Licence: Apache License 2.0 (`LICENSE`). The studies add this directory to the Python path themselves, so it
does not need to be installed.
