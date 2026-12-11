# Origin and License Notice

This program (`cmix-milo-1.0`) is distributed under the GNU General Public License, version 3 (see `LICENSE`).

## Derivative Lineage

`cmix-milo-1.0` is a C++17 derivative work of the Hutter Prize entry **cmix-neif-2.0** (GPL-3.0) and of the works `cmix-neif-2.0` derives from, and carries their license.

### Components Derived from or Adopted from `cmix-neif-2.0`

| Item | Location | Status |
|---|---|---|
| Overall compressor architecture (page transforms, WRT, models, mixers, transformer driver, end stages, self-extracting packaging) | `src/` | Re-implemented C++17 code after `cmix-neif-2.0` design, with subsequent algorithmic extensions |
| Article-order base residual table (`src/readalike_prepr/data/new_article_order`, 40,694 B) | `src/pages/orig_order_data.h` | Adopted verbatim as byte array |
| Order codec, comment-index page encoder, `hd_cm` reader, and unit numbering (`order_codec.h`, `cmtidx_transform.h`, `page_stream.h`, `hd_cm.h`, `article_reorder.h`, lpaq1 / STARLIT lineage) | `src/pages/orig_order.cpp` | Adopted / adapted source |
| Dictionary derivation & hint codec (`dict_derive.cpp`, `hd_cm.h`, lpaq1 lineage, Matt Mahoney) | `src/dict/hint_codec.cpp` | Adopted / adapted source |
| Standard-library throw stubs & section attributes (`throw_stubs.h`, `cold_size.h`, `enc_only.h`) | `src/throw_stubs.h`, `src/code_size.h` | Adapted source |
| PPMd var.H suffix-state rule (`src/models/ppmd.cpp`, Dmitry Shkarin; `mod_ppmd`, Eugene Shelwien) | `src/ppmd/ppmd.cpp` | Re-expressed rule |
| Transformer prior set 14 (`src/tf1/tf1_prior0_set_v14.h`) | `src/tfdriver/prior0.cpp` | Adopted values |
| FXCM word/class histories, contexts, mixer selectors, and computed-value delimiters (`src/models/fxcmv1.cpp`, `src/computed_values.h`, Kaido Orav and Ibrahim Marcouch) | `src/fxcm/fxcm.cpp`, `src/fxcm/fxcm_model.h`, `src/fxcm/fxcm_parse.cpp`, `src/tfdriver/computed.cpp` | Adopted / re-implemented behavior |
| BITLSTM starting weights (`src/bit_head_weights.h`, `cmix-obias` lineage) | `src/integ/bitlstm_weights.h` | Fine-tuned derivative weights |
| Shipped transformer weights (`frozen/weights-poc8m_w2048_tf2t3_pruned_v5k_w6.c5`) | `frozen/` | Mixed-precision `Z31`/`Z7` QAT fine-tuned derivative of `cmix-neif-2.0`'s weights and public `b3_e0400` bf16 training checkpoint (GPL-3.0), encoded in the learned `w6` (`RFTFWV6Z`) container format (`src/tf/tf_w6.cpp`) |
| Dictionary hint block (`frozen/enwik9.hints`) | `frozen/` | Derived from `enwik9` and `cmix-neif-2.0`'s `english.dic` |

### Upstream Lineage of `cmix-neif-2.0`

`cmix-neif-2.0` is itself a GPL-3.0 derivative work drawing from `cmix` and `cmix-hp` (Byron Knoll), `fast-cmix` (Saurabh Kumar), `fxcm` / `fx-cmix` (Kaido Orav), `fx2-cmix` (Kaido Orav, Byron Knoll), `cmix-lex` (Ibrahim Marcouch, Kaido Orav), `cmix-neif-1.0` and `cmix-neif-2.0`, along with components from STARLIT, phda9 (Alexander Rhatushnyak), paq8 (Matt Mahoney and others), paq8px (Márcio Pais and others), PPMd (Dmitry Shkarin), `mod_ppmd` (Eugene Shelwien), `fx2-cmix-transformer` (Vladimir Ivanov), `cmix-neif-beehive`, `ex-girlfriend`, `cmix-obias` (BITLSTM), `zmix`, and `fx-deepmix`.
