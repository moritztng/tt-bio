# Changelog

All notable changes to TT-Bio are recorded here. Versioning is [SemVer](https://semver.org);
releases are cut from a commit that has passed the on-hardware test suite (see `RELEASING.md`).

## [Unreleased]

## [0.63.5] - 2027-01-01

### Fixed
- **A run's last results could be missed by the client following it.** The controller could report a run as
  finished without the final job's `done` event, when that job ended while the answer was being read or when more
  than 500 events were still unread. It now reads each answer from one snapshot and reports a run as finished
  only with its last events.

## [0.63.4] - 2026-12-31

### Fixed
- **Boltz-2 complexes with `--use_msa_server` no longer hang before folding.** The complex's MSA search held the
  paired-MSA lock and then waited for it again, so any input with two or more distinct protein chains and no
  cached MSA never finished. Present since the shared search landed on 2026-11-13, including 0.63.0. Local
  databases (`--msa_db_path`) and single-chain inputs were not affected.

## [0.63.3] - 2026-12-31

### Fixed
- **A `cond_spec` reached no loader and was billed anyway.** `conditioning` sat outside
  `run_config_hash`, so a design job carrying a spec hashed like the plain job before it and the warm
  worker kept the engine it already held: the spec never reached the checkpoint loader. On top of that,
  a PL `.ckpt` carries its channels as custom feature names and had no channel check, so a declared
  name matching no feature was ignored instead of refused. Live, a spec naming `__no_such_channel__`
  ran to success, billed, and returned the design of the unconditioned run. `conditioning` is now part
  of `run_config_hash` (hashed only when set, so a config naming none keeps its old hash), and
  `_apply_pl_checkpoint` refuses an unregistered channel, naming the ones the checkpoint registers
  (`tests/test_cond_spec_reloads_a_warm_worker.py`).

## [0.63.2] - 2026-12-30

### Fixed
- **`cond_spec` on RFD4.** `--cond-spec` named a parser that did not exist: `tt_bio/rfd4/network.py`
  imported `ConditioningSpec` from `tt_bio.conditioning`, so every run that passed one died at import
  with `ImportError`, and JapanFold handed the engine a path to a written `cond_spec.yaml` while the
  CLI documents `MOD:FN`. `ConditioningSpec` now exists, in a new stdlib-only `tt_bio/cond_spec.py`
  (`from_yaml`, `from_json`, `from_dict`, `from_any`), and reads both forms: a spec file (YAML, JSON or
  a mapping of channel name to kind and input width) and a `MOD:FN` factory. The same parser validates a
  submitted `cond_spec` before a job is billed, because it imports nothing outside the standard library
  (`tests/test_rfd4_cond_spec.py`).

## [0.63.1] - 2026-12-30

### Fixed
- **RFD4 classifier-free guidance on hardware.** With `rfd4_pair_init` on the card, every guided RFD4 run
  (`guidance_w`, per-channel CFG weights, `ablate_channels`, `cond_spec`) died in its first guided step on
  `None.repeat` in `_pack_cfg_group`, because the CFG packer repeated `bins`/`scale` unconditionally and
  dropped `coords`/`mask`. It now repeats whichever pair fields the step holds. Unguided runs are unchanged
  (`tests/test_rfd4_cfg.py`).

## [0.63.0] - 2026-12-23

### Added
- **Opt-in Blackhole `trimul_t2pk` v3 lever `t2_bh_v3`** (`rfn-bh-t2-v3`; in `LEVERS`, `UNGRADED_LEVERS`,
  and `TRAIN_DROPS` only, zero changes to `BH_*`, `WH_*`, `NORMAL_LEVERS`, or `FAST_LEVERS`): bundles
  `rt_alias`, `drop_var`, `mr_alias`, `xc_p_alias`, `pk_in=(4, 2, 1)`, and `xpace=4` (`1,228,800 B` L1,
  scoped to Blackhole, `retile is not None`, and `bfloat8_b` residual `z`, bit-exact), and fixes the
  dead `T2_PK_PREFETCH` placement in `tt_bio/kernels/trimul_tail_res/reader_ln.cpp` under `T2_RETILE`.
  Stacked with existing opt-in `t2_retile_batch`, 3-pair alternating whole-design ABBA on `qb2:0`
  (`p300c-dev`, `BH 69`, `AICLK 1225..1293 MHz`, bit-exact across all 3 shapes, `2,069` CIFs /
  `2,801,367` atoms / `0` nonfinite / `0` zero-atom): `512 b4` `+1.38%` raw / `+2.17% @1350`, `256 b32`
  `+0.29%` raw / `+1.46% @1350`, `128 b128` `+0.64%` raw / `+1.26% @1350` (`B` clocked `-8..-15 MHz`
  lower at `+0.7..+3.7 W` higher power). Non-bit-exact `t2_lofi` probe on top regressed `@1350` (`512 b4`
  `-1.47%` vs `cand_be`, `256 b32` `-0.91%` vs `cand_be`) despite lower power boosting `AICLK`
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in Blackhole `trimul_t2pk` v2 levers** (`t2_pk_all`, `t2_pk_in2`, `t2_z8_fpu`; all in `LEVERS`,
  `UNGRADED_LEVERS`, and `TRAIN_DROPS`, zero changes to any default lever set). On `qb2:0` (`p300c-dev`,
  `AICLK 1218..1287 MHz`, alternating ABBA `design_s`): `256 b32` (`t2_pk_all`, `n=3v3`) `+2.39%` raw /
  `+2.72% @1350`, `512 b4` (`t2_pk_in2 + t2_z8_fpu`, `n=3v2`) `+1.40%` raw / `+2.63% @1350`, and `128 b128`
  (`t2_pk_all`, `n=2v2`) `+1.11%` raw / `+3.05% @1350`, with `1,727/1,727` CIFs finite and official
  `grade128` `n=64`/arm binder grade PASS (`whole` Rg `p=0.945053`, `chainB` Rg `p=0.989501`).
- **Opt-in Blackhole RFD4 lever `trimul_t1_lut2z_c4`** (`rfn-bh-t1-sweep`, D-rfn-345; in `LEVERS`,
  `UNGRADED_LEVERS`, and `TRAIN_DROPS`, off all default lever sets): zero-leakage LUT2 sigmoid
  (`sigpoly=4`), stall-free packer sigmoid, `T1WFL=1`, and `T1_WPAIR_TRID=1` on both T1 legs, plus
  `pair4=0` (`T1_GATH_WR=2`), `T1ZPRE=3`, `T1_FGD=4`, `T1_GOUT_FL=4`, `T1_Q_ORDER=2` on non-OR `tri_in`
  (`pair4=1`, `T1ZPRE=2` kept on `T1OR` `tri_out`). `grade128` (`n=64`/arm, `1293-1312 MHz`) PASS binder
  grade (`whole` Rg `p=0.943153`, `chainB` Rg `p=0.9909`, `+2.45% @1350`); shared-box `< 1200 MHz` ABBA:
  `512 b4 +1.00% @1350` (`3/3` pairs positive), `256 b32 +0.94% @1350` (`3/3` pairs positive); CIF parity
  `all_ok=true`, zero non-finite. Kept opt-in pending a clean `>= 1200 MHz` re-time
  ([details](docs/tuning-flags.md#tt_bio_levers)).

### Changed
- **Promote Blackhole `trimul_t1_v3` into RFD4 Blackhole defaults** (`BH_T1_V3_LEVERS`: `trimul_t1_v3` in
  `BH_NORMAL_LEVERS` / `BH_FAST_LEVERS`, `69 -> 70`; stays in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off
  `WH_*` `66/66`, `NORMAL_LEVERS`, and `FAST_LEVERS`; disable with `TT_BIO_LEVERS=-trimul_t1_v3`). Enables
  `r4q2c2` (`ln_rfid=4, ln_qfid=2, ln_cfid=2`) plus `or_wr_mode=2, or_zo_op=1` on top of
  `trimul_t1_lut2z_c4`. Clean confirm on `qb2:0` (`p300c-dev`, `AICLK 1218..1268 MHz`): `512 b4` ABBA
  (`n=3/3`) `46.314 -> 45.554 s` raw (`+1.64%`), `41.935 -> 41.325 s @1350` (`+1.45%`, digests
  `37b84e9ee049` / `ef44736ffd59`); `128 b128` (`2e01a8c10943`), `256 b32` (`daed23b9b29f`), and `352 b4`
  normal vs `--fast` bit-identical (`e7e83767f218`) pass with `394/394` generated CIFs finite.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote shape-scoped Blackhole `trimul_t2pk` v2 levers into RFD4 Blackhole defaults**
  (`BH_T2_V2_LEVERS`: `t2_pk_all`, `t2_pk_in2`, `t2_z8_fpu` in `BH_NORMAL_LEVERS` / `BH_FAST_LEVERS`,
  `66 -> 69`; stays in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `WH_*` `66/66`, `NORMAL_LEVERS`, and
  `FAST_LEVERS`; disable with `TT_BIO_LEVERS=-t2_pk_all,-t2_pk_in2,-t2_z8_fpu`). `t2_pk_all` applies on
  `retile <= 8` (`256 b32`, `128 b128`); `t2_pk_in2 + t2_z8_fpu` are shape-gated on Blackhole to
  `retile > 8` (`352 b4`, `512 b4`) via `_t2_bh_v2_hi_ok`. Default-mode verification on `qb2:2`
  (`p300c-dev`, `TT_BIO_LEVERS` unset): `128 b128` `104.085 s` (`@1350=93.445 s`, `AICLK 1212 MHz`),
  `256 b32` `97.497 s` (`@1350=87.097 s`, `AICLK 1206 MHz`), `352 b4` normal (`22.972 s @1225`) vs
  `--fast` (`22.935 s @1350`) bit-identical (`748a62d13720`), `512 b4` default ON (`46.966 s @1175`,
  `@1350=40.878 s`) vs `-t2_pk_in2,-t2_z8_fpu` OFF (`48.153 s @1187`, `@1350=42.339 s`, `+3.45% @1350`).
  All 8 verification dirs (`624` CIFs) finite with zero bond outliers; re-run `grade128` `n=64`/arm
  binder grade PASS `5/5` whole (`Rg 13.797574` vs `13.804885 A`, `p=0.303485`, `64/64` unique/arm) and
  chain `B` (`Rg 6.095432` vs `6.091916 A`, `p=0.9901`). ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Wormhole `t2_wh_h3_m4` into RFD4 Wormhole defaults** (`WH_T2_LEVERS` in `WH_NORMAL_LEVERS` /
  `WH_FAST_LEVERS`, `64 -> 65`; stays in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `BH_*` `66/66`,
  `NORMAL_LEVERS`, and `FAST_LEVERS`; disable with `TT_BIO_LEVERS=-t2_wh_h3_m4`). Enables `Mb=4` with
  `rt_alias`/`drop_var`/`mr_alias`/`xc_p_alias`, `HiFi3` on `p` GEMM, and `gpace=4, wpace=4` for Wormhole
  `trimul_t2pk` with `bfloat8_b` residual `z`. Pre-promotion 3-pair alternating ABBA on `.103` chip 19
  (`AICLK 1000 MHz`): `336 b4` `11.4757 -> 11.1532 s/d` (`-0.3225 s/d`, `1.0289x`, wall `-0.3477 s/d`),
  `n=32`/arm binder grade PASS `5/5` whole and chain `B` (`204/204` CIFs finite). Default-mode verification
  on `.103` chip 21 (node 13, `AICLK 1000 MHz` median every run): `336 b4` default ON `11.0847 s/d`
  (`HiFi3 x5040`, `0f408cfd298b2399`) vs `TT_BIO_LEVERS=-t2_wh_h3_m4` OFF `11.3925 s/d` (`HiFi3 x0`,
  `c928eb92bfad59cd`, saving `-0.3078 s/d`, `1.0278x`); `128 b8` (`1.9479 s/d`), `256 b4` (`7.1742 s/d`),
  `336 b1` (`16.1550 s/d`), `512 b1` (`30.6210 s/d`), and `352 b4` normal (`10.9388 s/d`) vs `--fast`
  (`10.9437 s/d`) bit-identical (`57b234f6e6d2f668`); `66/66` generated CIFs finite (`147,376` atoms, zero bad).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Wormhole `tri_in` `t1_lut2z_ns` into RFD4 Wormhole defaults** (`WH_T1_LUT2Z_LEVERS`:
  `t1_lut2z_ns` in `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`, `65 -> 66` combined with `t2_wh_h3_m4`; stays in
  `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `BH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`). On `.103` chip 2
  (`AICLK 1000 MHz`): `336 b4` default ON `11.3880 s/d` vs `-t1_lut2z_ns` OFF `11.4938 s/d` (`-0.1058 s/d`,
  matching pre-promotion ABBA `-0.1177 s/d` / `n=32` binder grade PASS), `512 b1` keeps `t1_or=True` at
  `sp_sig=2 fgd=2 nostall=False` and `tri_in` at `sp_sig=4 fgd=3 nostall=True`, `352 b4` normal vs
  `--fast` bit-identical (`af8fbeb330eb2a2a`), `66/66` CIFs finite (`147,041` atoms, zero bad).
- **Promote Blackhole token-track W8/bfp8/LoFi levers into RFD4 Blackhole defaults** (`BH_TOK_W8_LEVERS`:
  `tok_mmgate_lofi_b8`, `tok_mmgres_bh_opt`, `tok_qkvg_bh_opt`, `tok_adaln_b8` in `BH_NORMAL_LEVERS` /
  `BH_FAST_LEVERS`, `62 -> 66`; includes Stage 3 `M=8192` block specs; stays in `UNGRADED_LEVERS` and
  `TRAIN_DROPS`, off `WH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`). Verified on `qb2:2` (`897f9569ed`):
  `256 b32` matches `a12ca2307a16` (`89.229 s @1350`), `352 b4` normal vs `--fast` bit-identical
  (`e3c685419507`), `512 b4` default vs `-tok_*` `+0.66% @1350`, all CIFs finite (`0` bond outliers),
  and Stage 3 `grade128` `n=64` binder grade PASS (whole and chain B; paired chain B CA RMSD median
  `0.0398 A`, max `0.5361 A` vs `0.3291 A` floor).
- **ESMFold2 (6B) Blackhole `--fast` 3.0x stack** (`2ebdaa3007`, `1d31d0f72e`, zero env vars, 160 W Blackhole
  Galaxy, `cfcb_512`): promotes `T2PK_ROT` / `t2pk` / `pair_trans_pb h2` / `lnf3` / `10x12` / `edm_step` / `aqr`
  on top of the 2.5x promotion (`38bc44f755`, `2.7363 s/fold/chip` at `B=6`, `2.54x` vs 8x A100 ColabFold-CUDA;
  `3.3003 s` at `B=1`), reaching `2.26 s/fold/chip` at `B=6` (`3.08x` vs 8x A100). Both `s512-fast` and
  `full-fast` 55-fold accuracy grades pass on Blackhole; `10/10` size sweep (`256` to `1536`, normal and
  `--fast`) passes.
- **OpenDDE v2 Blackhole `--fast` 2.5x stack** (`05c162718d`, zero env vars): enables `dit_fc12g_b2a_96`,
  restores fp32 accumulation on `dit_gres_96`, fuses DiT block pair-bias projection, and caches EDM schedule
  tensors. Warm `cfcb_512 --fast` (160 W Galaxy, `1340 MHz` median AICLK) reaches `14.270 s` (`2.579x` vs
  8x A100 ColabFold-CUDA). Four 44-fold S11/S512 `--fast` accuracy grades pass.
- **OpenFold3 Blackhole `--fast` 2.5x stack** (`14bf7cbe9a`, zero env vars): enables the 22-lever `ptpblofi`
  stack via `OpenFold3.bh_fast_scope()`, keeping normal mode, Wormhole, and other models unchanged. Warm
  `cfcb_512 --fast` (160 W Galaxy, `1337 MHz` median AICLK) reaches `2.3857 s/fold/chip` at `B=6` (`2.512x`
  vs 8x A100 ColabFold-CUDA; `3.3858 s` at `B=1`). S512 and S11 44-fold `--fast` accuracy grades pass.
- **Mol-1 Blackhole `--fast` 2.5x stack** (`1d9b2db590`, hotfix `f0c826652a`, zero env vars): enables
  `dit_gres_96`, `dit_fc12g_b2a_96`, `dit_act_l1`, `dit_act_l1_tok`, `dit_qkvf_h2`, and `dit_sdpa_rd` on
  `MOL1_BH_FAST` while restoring `adaln_at` in `FAST_LEVERS`. Warm `cfcb_512 --fast` (160 W Galaxy,
  `1337-1350 MHz` AICLK) reaches `8.751 s` at `B=1` (`2.528x` vs 8x A100 ColabFold-CUDA) and `7.878 s/fold`
  at `B=4` (`2.808x`). S512 and S11 44-fold `--fast` accuracy grades pass.
- **Wormhole default promotions**: promotes `boltz2` lean stacks, `diffusion_trace` default-on, and
  `dit_fc123g` (`7957e72fcf`, `4c158a66c2`); `openfold3` `pair_trans_pb` on Wormhole `--fast` (`3294267f48`);
  and `esmfold2` graded atom/cond/disto stacks on Wormhole normal and `--fast` (`05450dba1a`, `3ba487e1a3`,
  `8cf876a3eb`).
- **Promote Wormhole `trimul_t1_or` v2 into RFD4 Wormhole defaults** (`WH_T1_OR_LEVERS` in
  `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`, `63 -> 64` stacked on `t2_sig_lut2`; stays in `UNGRADED_LEVERS`
  and `TRAIN_DROPS`, off `NORMAL_LEVERS` and `FAST_LEVERS`; `BH_*` untouched at `62`). Stacked
  default-mode verification on `.103` chip 23 (node 15, `AICLK 1000 MHz` median every run): `336 b4`
  default ON `11.5060 s/d` (wall `11.8100 s/d`, `or_counts=0`, `t1_or_stats=[3780, 0]`,
  `sigpoly={2: 2520, 3: 5040}`, `c928eb92bfad59cd`) vs `TT_BIO_LEVERS=-trimul_t1_or` OFF `11.8055 s/d`
  (wall `12.1555 s/d`, `or_counts=3780`, `t1_or_stats=[0, 0]`, `4e6f3aad35e6af8e`, saving `-0.2995 s/d`);
  `512 b1` stays `sigpoly=2` (`5040/5040`, `31.057 s/d`, `3dda865e615ec1be`); `128 b8` (`2.0242 s/d`,
  `d9bd11701777ceec`), `256 b4` (`7.3557 s/d`, `fa2e43d6ff69ec1a`), and `336 b1` (`16.134 s/d`,
  `f5adb8780435dbdf`) pass; `352 b4` normal (`11.3360 s/d`) vs `--fast` (`11.3270 s/d`) bit-identical
  (`20d880740fec8928`); `66/66` generated CIFs finite (`147,164` atoms, zero bad).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Wormhole `t2_sig_lut2` into RFD4 Wormhole defaults** (`WH_T2_LEVERS` in `WH_NORMAL_LEVERS` /
  `WH_FAST_LEVERS`, `62 -> 63`; stays in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `BH_NORMAL_LEVERS`,
  `BH_FAST_LEVERS`, `NORMAL_LEVERS`, and `FAST_LEVERS`). Scoped to `bfloat8_b` residual `z` and `retile is not
  None` (`t2pk` only) on Wormhole. Default-mode verification on `.103` chip 11 (node 27, `AICLK 1000 MHz` median
  every run): `512 b1` stays strictly `sigpoly=2` (`5040/5040`, `31.741 s/d`, `265862db820f918c`, no regression);
  `128 b8` (`2.0511 s/d`, `ac35e86a6208b637`), `256 b4` (`7.5608 s/d`, `82a40de0177a2b3e`), and `336 b1`
  (`16.551 s/d`, `4b0938bd836fcf07`) pass; `352 b4` normal (`11.5983 s/d`) vs `--fast` (`11.5958 s/d`)
  bit-identical (`40fd76868e263ddc`). Same-chip `336 b4` default ON (`11.7435 s/d`, `sigpoly=3 x5040`,
  `4e6f3aad35e6af8e`) vs `TT_BIO_LEVERS=-t2_sig_lut2` OFF (`12.0118 s/d`, `sigpoly=2 x7560`, `0c204de4f173a8ad`)
  matches `WH-T2-V2.md` bit-for-bit (`-0.2683 s/d`, `1.0228x`); `66/66` generated CIFs finite (`146,924` atoms).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Wormhole `trimul_t1_or` v2 overlapped reader pipeline (`T1_OR_WH_V2`)** (opt-in only via
  `TT_BIO_LEVERS=+trimul_t1_or`; `WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`, `BH_*`, and `t2pk` untouched).
  Adds `T1_OR_LN_MB`, `T1_OR_DROP_EPS`, `T1_OR_FAST_COPY`, `T1_OR_OVLP`, and `T1_OR_PRE_DEFER` knobs so
  Wormhole fits `r1_pj1_ov1_pd0_zo1` (`1,168,128 B` inside `1,186,110 B` L1 cap, overlapping `pj` row
  copies with `z` NoC reads). On `.103` (`AICLK 1000 MHz` median every leg), `336 b4` alternating ABBA
  (chip 25) cuts `design_s/d` from `12.0239` to `11.7613 s/d` (`-0.2626 s/d`, `1.0223x`; wall
  `12.2375 -> 11.9786 s/d`), official `n=32`/arm binder grade (chip 14, `12.0228 -> 11.7781 s/d`) passes
  whole complex (Rg `p=0.6347`, CA RMSD `2.373` vs `27.992 A` floor) and chain B (Rg `p=0.9992`,
  `2.550` vs `22.524 A` floor, `32/32` unique/arm, `152/152` CIFs finite, `375,671` atoms), and `352 b4`
  normal vs `--fast` are bit-identical (`4e19a05cb135b1f1`).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Blackhole `trimul_bres_bh_dram` into RFD4 Blackhole defaults** (`BH_BRES_DRAM_LEVERS` in
  `BH_NORMAL_LEVERS` / `BH_FAST_LEVERS`, `61 -> 62`; remains in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off
  `WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`, `NORMAL_LEVERS`, and `FAST_LEVERS`). Verified default-mode multi-shape
  smokes on `qb2:2` (`p300c-dev`): `352 b4` normal (`25.661 s`, `AICLK 1231 MHz`) vs `--fast` (`25.873 s`,
  `AICLK 1237 MHz`) bit-identical (`62c24ae45bb4`); `128 b128` (`111.44 s`, `AICLK 1212 MHz`, `9b8879a91960`)
  and `256 b32` (`103.056 s`, `AICLK 1212 MHz`, `1aaba27114fb`) clean; `512 b4` default ON (`50.397 s`,
  `AICLK 1206 MHz`) vs `TT_BIO_LEVERS=-trimul_bres_bh_dram` OFF (`50.836 s`, `AICLK 1218 MHz`, `-0.439 s`,
  `1.0087x`) bit-identical across compile `b1` (`e3c1474a3c1f`), compile `b4` (`899085c41e82`), and warm
  (`4209babfff4c`); `358/358` generated CIFs finite (`520,011` atoms, `0` non-finite, `0` empty).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Blackhole `trimul_t1_or` into RFD4 Blackhole defaults** (`BH_NORMAL_LEVERS` / `BH_FAST_LEVERS`
  `60 -> 61`; `TRAIN_DROPS`, `WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`, `NORMAL_LEVERS`, and `FAST_LEVERS`
  untouched). Verified default-mode multi-shape smokes on `qb2` card 1 (`p300c-dev`): `352 b4` normal vs
  `--fast` bit-identical (`5bf97c82279f`, `AICLK 1206/1200 MHz`), and `512 b4` (`a47719172eec`), `256 b32`
  (`84e448eadff1`), and `128 b128` (`0e89559eab26`) match the Stage 4 graded digests in `BH-T1-OR.md`.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Blackhole `trimul_t2pk` levers into RFD4 Blackhole defaults, gated to `retile > 8` (`S > 256`)**
  (`BH_NORMAL_LEVERS` / `BH_FAST_LEVERS` `56 -> 60`: `t2_ln_nogb`, `t2_pk_mb4`, `t2_rt_alias`, `t2_pk_in1`;
  `t2_retile_batch`, `t2_sbw4`, and `t2_lofi` remain off BH defaults; `WH_*`, `NORMAL_LEVERS`, `FAST_LEVERS`,
  and `TRAIN_DROPS` untouched). `trimul_tail._t2_bh_retile_ok` gates all four levers on Blackhole to
  `retile > 8` (`352 b4` and `512 b4`, explicit bench knobs bypass, Wormhole unaffected) after clean `qb2:0`
  alternating ABBA (`AICLK 1231..1275 MHz` median) failed `>= 1.0%` on `256 b32` (`98.794 -> 98.525 s`,
  `+0.27%` raw / `-0.22% @1350`) and `128 b128` (`107.849 -> 106.744 s`, `+1.02%` raw / `-0.45% @1350`).
  On `512 b4` (`m4_pk1_lnb1_alias`), `design_s` drops `48.900 -> 48.001 s` raw (`+1.84%`, `@1350`
  `45.150 -> 44.552 s`, `+1.32%`; `v4` on `qb2:2` `+2.37%` raw / `+2.56% @1350`, digests
  `dd62fed92c0e`/`cf2e8d0d3803`). On `352 b4` (`1275 MHz`), `design_s` drops `23.863 -> 23.721 s` normal
  (`+0.60%`) / `23.420 s` `--fast` (`+1.86%`, bit-exact digest `7e7008613334`). `1,615/1,615` generated CIFs
  finite (`2,079,689` atoms); `retile <= 8` (`128 b16`, `128 b128`, `256 b32`) stays bit-exact on `OLD_56`.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Wormhole `trimul_bres_wh_dram` into RFD4 Wormhole defaults** (`WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`
  `61 -> 62`; remains in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `BH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`).
  On `.103` (`11f809c586`, AICLK 1000 MHz median every leg), non-`352 b4` shapes (`128 b8`, `256 b4`, `512 b1`,
  `336 b1`) pass unchanged with `bs_called=0`, `352 b4` normal (`11.9145 s/d`) and `--fast` (`11.9588 s/d`) are
  bit-identical (`4b3dd7120eaaf51b`), and `336 b4` default ON (`12.0173 s/d`) vs `-trimul_bres_wh_dram` OFF
  (`12.3475 s/d`, `-0.3302 s/d`, `1.0275x`) share identical warm (`0c204de4f173a8ad`), compile b1
  (`4dff6c0d0eb06309`), and compile b4 (`acc8bb6f81be031d`) digests; 57/57 smoke CIFs finite. Prior 3-pair ABBA on
  `.103` chip 20 (`t28163f167d`): `12.2942 -> 11.9522 s/design` mean (`-0.3419 s/design`, `1.0286x`, bit-exact
  `c9b83ba6ed1df859`). ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Promote Wormhole `trimul_t2pk` levers into RFD4 Wormhole defaults** (`WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`
  `58 -> 61`: `t2_ln_nogb`, `t2_retile_batch`, `t2_sbw4`; `t2_lofi` remains opt-in because it loses to `HiFi4`).
  All three stay in `TRAIN_DROPS` and off `NORMAL_LEVERS`, `FAST_LEVERS`, and `BH_*`, and are guarded to
  `bfloat8_b` residual `z` on Wormhole `(kt, nt) == (8, 12)` (`trimul_tail._t2_wh_z8_lever`) so `bf16 z` does not
  regress. Stacked on `pair_block_lofi_h2` on `.108` chip 5 (`336 b4`, `AICLK 1000 MHz` median), 3-pair alternating
  ABBA drops `design_s` from `12.6653` to `12.1982 s/design` (`-0.4672 s/design`, `1.0383x`; wall `12.8887 ->
  12.3939 s/design`, `1.0399x`; projected G3 vs Modal B200 `0.3.0` `b32`: `2.0336x` design / `2.0015x` wall).
  Multi-shape smokes fire with `bf16_z_calls=0` (`128 b8` `2.0485`, `256 b4` `7.5987`, `512 b1` `31.7570`, `352 b4`
  normal/`--fast` `12.1045`/`12.0990 s/design`, bit-exact digest); `204/204` CIFs finite. Official `n=32` binder
  grade passes for whole complex (Rg KS `p=0.9669`, `-0.2154 A`, CA RMSD `1.919 A` vs `19.429 A` floor, `32/32`
  under) and chain B (Rg KS `p=0.9994`, `-0.1153 A`, CA RMSD `2.201 A` vs `17.629 A` floor, `32/32` under; `32/32`
  unique/arm; grade-arm `12.6550 -> 12.2143 s/design`). ([details](docs/tuning-flags.md#tt_bio_levers)).

### Added
- **Opt-in Blackhole token-track W8/bfp8/LoFi levers for RFD4** (`TT_BIO_LEVERS=+tok_mmgate_lofi_b8,+tok_mmgres_bh_opt,+tok_qkvg_bh_opt,+tok_adaln_b8`,
  off by default, in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`; all `BH_*`, `WH_*`, `NORMAL_LEVERS`, and
  `FAST_LEVERS` sets untouched). Targets `mm_gate` (`LoFi`, `fp32_dest_acc_en=True`, `rfd4_sfpu` with
  `MM_GATE_RFD4_NORNE=1` for `bfloat8_b` output), `mm_gres` (`nb=3`, `LoFi`/`f16`, `bfloat8_b` input, `mt >= 256`,
  with an optional `HiFi2`/`fp32_dest` keep-acc probe), `qkvg` `experimental.minimal_matmul` (`LoFi`, `bfloat8_b`
  output, `mt >= 256`, with an optional `bfloat16` output probe, plus forward-only `bfloat8_b` input in
  `qkv_heads_fwd_raw` packed/no-cos, `pair_bias_attn_fwd` q/k/v, and `merge_heads_gate_fwd_raw` g), and
  `rms_adaln_bcast_sep` (`out_dtype=bfloat8_b` when feeding `tok_mmgate_lofi_b8` or `tok_qkvg_bh_opt`). On `qb2`
  card 2 (`p300c-dev`), 3-pair alternating single-chip ABBA at `128 b128 l64` (`M=8192` per lane, `AICLK 1206-1231 MHz`
  median all 6 legs) cuts warm `design_s` from 108.211 to 105.994 s/batch (-2.217 s, +2.05% raw, 1.0209x; @1350:
  97.653 to 95.997 s, -1.655 s, +1.70%, 1.0172x), with deterministic digests (`8847d45d9f0d` base, `ebcfa61584c7`
  cand) and `257/257` finite CIFs (`rg_delta` -0.0089 A, 0 bond outliers). At `256 b32 l16` (1 pair, `AICLK 1206/1212 MHz`),
  warm `design_s` moves 101.361 to 100.170 s/batch (-1.191 s, +1.18% raw; @1350: 90.549 to 89.930 s, +0.68%;
  `65/65` finite CIFs, `rg_delta` +0.0096 A, 0 cand vs 1 base bond outlier). Official `grade128` `n=64`/arm binder
  grade (`measure-s1010`, `129/129` finite CIFs, `64/64` unique per arm) passes whole complex (Rg KS d=0.125
  p=0.7078, delta -0.0050 A inside 0.6172 A floor) and chain B (Rg KS d=0.125 p=0.7070, delta -0.0155 A;
  paired chain B CA RMSD median 0.0299 A vs 0.3291 A floor, 58/64 under). The `n=128`/arm grade on `abba128_b1`
  vs `abba128_a1` also passes whole complex (Rg KS d=0.1094 p=0.4329, delta -0.0059 A, 128/128 vs 127/128
  unique) and chain B (Rg KS d=0.1172 p=0.3440, delta -0.0136 A; bond/clash p=1.0; paired designed chain B CA
  RMSD median 0.065 A vs 11.673 A floor, 124/128 under).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in Wormhole DRAM split-B `bmm_res` lever for RFD4 `336 b4`** (`TT_BIO_LEVERS=+trimul_bres_wh_dram`, off by
  default, in `UNGRADED_LEVERS` and `TRAIN_DROPS`). Reuses the balanced-NOC split-B kernels (`reader_bs.cpp`,
  `compute_bs.cpp`, `writer_bs.cpp`) for `[4, 256, 352, 352]` `bfloat8_b` with `b_pace` pacing, `b_ovlp`, `b0_ovlp`,
  and `tail_split=4` (`tri_out`: `b_split_cols=9, a_depth=11, a_bulk, b_pace=10, a_pace=16`, 418,880 B L1; `tri_in`:
  `b_split_cols=7, a_depth=2, b_pace=4`, 333,696 B L1), plus odd-`mt=11`/`nt=11` CB alignment guards in `writer_bs.cpp`
  and `compute_bs.cpp` and an `NB1==0` divide-by-zero guard. On `.103` chip 25, standalone `352 b4` calls drop from
  2.4714 to 1.9489 ms (`tri_out`, 207.51 GB/s, 89.0% of roof, AICLK 1000 MHz) and 2.5644 to 1.9661 ms (`tri_in`,
  205.70 GB/s, 88.2% of roof, AICLK 992 MHz), both bit-equal (`max_abs=0.0`). On 3-pair alternating single-chip ABBA
  at `336 b4` (`.103` chip 20, AICLK 1000 MHz median all 6 legs, min 982-990 MHz), warm `design_s` drops from
  12.2942 to 11.9522 s/design mean (-0.3419 s/design, +2.78%, 1.0286x; median 12.2963 to 11.9512, -0.3450 s/design,
  +2.81%, 1.0289x; wall mean 12.5565 to 12.2153, -0.3412 s/design, +2.72%, 1.0279x) with identical digests across all
  6 warm legs (`c9b83ba6ed1df859`). Zero default lever-set diffs; Blackhole, `WHOLE_CH=False`, and R4T training are
  unchanged ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in `trimul_t1_or` lever fusing `outer_residual` into `tri_out` T1 prologue**
  (`TT_BIO_LEVERS=+trimul_t1_or`, off by default, listed in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`;
  zero default lever-set diffs). Moves `z + pi * pj` into `tt_bio/kernels/trimul_in_t1/{reader,compute,writer}.cpp`
  (`#if T1OR`) via `trimul_tail.fused_in_ln_or` and `PairUpdate.run`, skipping the standalone `z` DRAM
  round-trip and `stats` handoff on unmasked `bfloat8_b`/`bfloat16` pair streams. On Blackhole,
  `_t1_or_select_cfg` picks `rb=2, pj_dbl=0, xc_bfp8=0` (`1,205,760 B` inside the `1,242,496 B` L1 gate).
  On `qb2` card 0 (`p300c-dev`, Stage 4, merged `origin/main@4708b1f426`), alternating single-chip ABBA
  at `1225-1268 MHz` median AICLK cuts `512 b4` `48.959 -> 47.933 s` raw (`+2.10%`, `@1350` `+2.81%`,
  `1.0289x`), `256 b32` `98.066 -> 94.986 s` raw (`+3.14%`, `@1350` `+3.14%`, `1.0324x`), and `128 b128`
  `106.511 -> 103.610 s` raw (`+2.72%`, `@1350` `+2.72%`, `1.0280x`), with identical digests across repeated
  legs per arm. Official `grade128` `n=64`/arm binder grade passes whole complex (Rg KS `d=0.1875`,
  `p=0.2134`, `-0.0042 A`, paired CA RMSD `1.011 A` vs `15.057 A` floor, `64/64` under) and chain B
  (Rg KS `d=0.1875`, `p=0.2091`, `+0.0165 A`, paired CA RMSD `0.561 A` vs `4.558 A` floor, `64/64` under;
  `63/64` base vs `64/64` cand unique; `1,588/1,588` CIFs finite, `2,002,293` atoms, zero non-finite).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in Blackhole DRAM split-B `bmm_res` lever for RFD4 `512 b4`** (`TT_BIO_LEVERS=+trimul_bres_bh_dram`, off by
  default, in `UNGRADED_LEVERS` and `TRAIN_DROPS`). Adds balanced-NOC split-B kernels (`reader_bs.cpp`,
  `compute_bs.cpp`, `writer_bs.cpp`) for `[4, 256, 512, 512]` `bfloat8_b` with 2x2 output subblocks, read/write
  overlap, `b0_ovlp` (`tri_out`), batched output drain (`out_depth=4, out_batch=True`), and even-row `tail_split=3`
  (`6+6+4`, `tri_in`). On `qb2` card 0 (`p300c-dev`), standalone calls improve from 2.5514 to 2.2407 ms (`tri_out`,
  335.36 to 381.86 GB/s, AICLK 1168 MHz) and 2.8283 to 2.4361 ms (`tri_in`, 302.53 to 351.23 GB/s, AICLK 1218 MHz),
  both bit-equal (`max_abs=0.0`). On 3-pair alternating single-chip ABBA at `512 b4` (`qb2:0`, AICLK 1225-1250 MHz
  median), warm `design_s` drops from 12.3474 to 12.0932 s/design mean (+2.06% raw, +3.04% median; @1350: 11.3745 to
  11.0447 mean, +2.90%, 1.0299x; 11.3336 to 11.0196 median, +2.77%) with one identical digest across all 6 warm legs
  (`dd62fed92c0e`). Zero default lever-set diffs; Wormhole and R4T training are unchanged
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in Blackhole `trimul_t2pk` levers for RFD4 (`t2_pk_mb4`, `t2_rt_alias`, `t2_pk_in1`) and default CB-order fix**
  (off by default, listed in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`; zero default lever-set diffs).
  `t2_pk_mb4` allows `Mb=4` when the default block has `Mb < 4`, `t2_rt_alias` aliases T2PK retile scratch `c_28`
  onto `c_16` and drops unused `c_13` (`cb_var`) when `ln_batch && (ln_fused & 1) && !stats`, and `t2_pk_in1`
  forces `pk_in=1`, shrinking `512 b4` `Mb=4, pk_in=1, ln_batch=True` to `1,271,808 B` inside the `0.91` BH L1
  gate (`1,330,201 B`). `tt_bio/trimul_tail.py` also restores the pre-`95bda69c9c` circular-buffer ordering
  (`c_8, c_9, c_13` in place) when `not no_gb`, `not drop_var`, and `not rt_alias`, fixing a deterministic
  `128 b1/b16` collapse seen in `v4` on `qb2:2` when `no_gb=False` (restoring `grade128_base_1000` digest
  `5fb23f439b96` bit-exact with `BH-PAIR-WS`). On `qb2:2` (`512 b4`), `t2pk` drops from `5.2688` to `4.9689 ms`
  (`-5.69%`, `m4_pk1_lnb1_alias`), 3-pair ABBA drops `design_s` from `50.216` to `49.027 s` (`+2.37%` raw,
  `+2.56% @1350`, clean pairs `p2+p3` `+1.65%`), and official `grade128` `n=64`/arm binder grade passes whole
  complex (Rg KS `p=0.9409`, `-0.0031 A`, CA RMSD `0.019 A` vs `1.695 A` floor, `64/64` under) and chain B
  (Rg KS `p=0.9440`, `+0.0006 A`, CA RMSD `0.026 A` vs `0.339 A` floor, `64/64` under; `516/516` CIFs finite).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in Wormhole `trimul_t2pk` levers for RFD4** (`TT_BIO_LEVERS=+t2_ln_nogb,+t2_retile_batch,+t2_sbw4`, plus
  `+t2_lofi`; all four off by default and listed in `TRAIN_DROPS`). `t2_ln_nogb` folds zero-bias `norm_out.weight`
  into `p_out.weight` in float64 on the host and drops `cb_gamma`/`cb_beta` (`32,768 B/core`) and Phase 4
  multiply/add while preserving `c_17` size when `T2STATS=1`. `t2_retile_batch` batches `retile_unit()` CB
  handshakes per 32-tile `ct` with 4-tile DST tilize acquires and preserves packer SiLU init for
  `trimul_t2_psig`. `t2_sbw4` enables `SBW=4` for `(kt, nt) == (8, 12)` when `ln_fused != 0`. `t2_lofi` switches
  the T2 projection GEMM to `LoFi` but is kept opt-in only because it loses to `HiFi4` once `t2_ln_nogb` is on
  (`4.8395` vs `4.8266 ms`, `rel_rms_fp64 0.017206` vs `0.011961`). On `.108` (`352 b4 bfp8`, `AICLK 1000 MHz`),
  `trimul_t2pk` drops from `5.5628` to `4.8266 ms` (`-0.7362 ms`, `rel_rms_fp64 0.011961` vs `0.012036`); on
  `bf16 z`, `t2_ln_nogb` regressed `+0.5688 ms` (`5.9099 -> 6.4787 ms`), so keep it off non-`mask_at_mix_z8` shapes
  until investigated. On `.108` chip 9 (`336 b4`, `AICLK 1000 MHz` median), 3-pair alternating ABBA drops
  `design_s` from `12.9693` to `12.5312 s/design` (`-0.4380 s/design`, `1.0350x`; digests identical per arm across
  all 3 pairs). Official `n=32` binder grade passes for whole complex (Rg KS `p=0.9696`, `+0.3644 A`, CA RMSD
  `2.184 A` vs `19.572 A` floor, `32/32` under) and chain B (Rg KS `p=0.8381`, `+0.0288 A`, CA RMSD `2.520 A` vs
  `17.651 A` floor, `32/32` under; `158/158` CIFs finite, `32/32` unique/arm; grade-arm `13.0006 -> 12.5548 s/d`).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Opt-in fused token-track block levers for RFD4** (`TT_BIO_LEVERS=+tok_out_mm_gres,+tok_adaln_node_norm,+tok_fc_mm_gate`,
  off by default). Merges gated-residual epilogues into the attention and transition output matmuls, folds the
  attention `node_norm` into the preceding adaLN program, and runs the transition's first matmul and SwiGLU gate
  in one pairwise `mm_gate` program (10,080 fewer launches per 180-pass call). On `qb1` at 128 tokens batch 128
  (`l64`, same-card ABBA against `TT_BIO_TOK_MIN_MM_BH=1`), wall throughput rises from 1.07309 to 1.10229
  designs/s (+2.72%, clock-scaled `design_s` at 1350 MHz 115.246 to 111.892 s, 1.0300x, AICLK 1325-1337 MHz
  median). On `qb2` card 2 against `ship` (same-card ABBA, AICLK 1243-1250 MHz median), `design_s` drops from
  119.850 to 117.499 s (-2.351 s, 1.0200x raw; at 1350 MHz 110.957 to 108.374 s, 1.0238x; unspiked wall
  throughput +2.06%). All three official binder grades pass (BH 128 n=64 vs `ship`: Rg KS p=0.5518, +0.0050 A;
  BH 128 n=64 vs `keepacc`: p=0.5462, +0.0095 A; WH 336 n=32 vs `tok_mm_wide`: p=0.9679, -0.1599 A; zero
  non-finite coords). On Wormhole at 336 tokens batch 4 (1000 MHz, two-pair ABBA on top of `tok_mm_wide`),
  designs drop from 14.7955 to 14.6456 s/design (-0.1499 s/design, 1.0102x).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
### Changed
- **RFD4-Proteina on Wormhole promotes `pair_block_lofi_h2` into default normal and `--fast` modes**
  (`rfd4.trunk.WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`, 57 -> 58 levers). Runs the pair transition's fused LayerNorm and
  pair-bias path at HiFi2 with bf16 temporaries (fp32 `mean`), fused `var+rstd`, in-place `cb_out` aliasing, and
  minimal srcA/srcB reconfigs by default on Wormhole, while leaving `NORMAL_LEVERS` and `FAST_LEVERS` untouched and
  keeping `pair_block_lofi_h2` in `TRAIN_DROPS` (Blackhole promotion landed separately in `rfn-bh-pair-ws`). On
  `.108` at 336 tokens batch 4 (1000 MHz median, min 964-981 MHz, three alternating single-chip ABBA pairs on chip
  20), `design_s` drops from 51.9457 to 50.9110 s/batch (12.9864 to 12.7278 s/design, -0.2587 s/design, 1.0203x; wall
  1.0193x; base digest matches `rfn-wh-pair-init` across chips 12 and 20). Multi-shape smokes fire with
  `lofi_h2 == called` and `other=0` (128 b8, 256 b4, 512 b1, 352 b4 normal and `--fast` bit-exact across compile
  b1/b4 and measure b4); 204/204 generated CIFs are finite (515,095 atoms). Official `n=32` binder grade passes for
  whole complex (Rg KS d=0.1250 p=0.9693, paired CA RMSD 1.912 A vs 19.572 A floor, 32/32 under) and binder chain B
  (Rg KS d=0.1250 p=0.9686, paired CA RMSD 2.127 A vs 17.651 A floor, 32/32 under).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4-Proteina on Blackhole promotes `pair_block_lofi_h2` (`BH_PAIR_WS_LEVERS`) into default normal and `--fast`
  modes** (`rfd4.trunk.BH_NORMAL_LEVERS`, `BH_FAST_LEVERS`, 56 levers total). Runs LayerNorm and pair-bias inside
  `pair_swiglu_ws` in HiFi2 with bf16 temporaries (mean kept in fp32), fused `var+rstd`, baked `1/C`, in-place
  `cb_out` aliasing, and minimal srcA/srcB reconfigs. On `qb2` card 2 (`p300c-dev`), alternating ABBA runs vs the
  55-lever Blackhole base cut `design_s` by +2.61% raw (+2.82% @1350) at 512 b4 (50.931 to 49.638 s, 1.0296x dps,
  AICLK 1202.5/1200.0 MHz, G2 2.464x @1350 vs B200 `0.3.0` b4 and 2.433x vs b8 est), +1.13% raw (+1.64% @1350) at
  256 b32 (101.792 to 100.650 s, 1.0431x dps, AICLK 1215.0/1209.0 MHz, G2 2.347x @1350), and +2.17% raw (+1.38%
  @1350) at 128 b128 (108.912 to 106.601 s, AICLK 1227.5/1237.0 MHz, G2 2.249x @1350; raw `dps` 1.08960 to 1.03839
  hit host `featurize_s`/`write_s` spikes on `a1`/`b1`/`b2`). At 352 b4 normal and `--fast` match digests
  (`0588c71ed565`), 512 b16 l2 runs at 0.07639 designs/s (207.896 s, AICLK 1231/1206 MHz), and the 128 b16 binder
  grade passes (n=64 per arm, Rg KS d=0.0938 p=0.9450, delta +0.0004 A inside 0.6172 A seed floor, 0 non-finite,
  63/64 vs 64/64 unique). `pair_block_lofi_h2` lives in `TRAIN_DROPS`; Wormhole defaults and R4T training are
  unchanged.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4-Proteina on Blackhole promotes `BH_T1_LEVERS` (`t1_ln_nogb`, `trimul_t1_xn8`, `trimul_t1_wpair`,
  `trimul_t1_gwrp4`) into default normal and `--fast` modes** (`rfd4.trunk.BH_NORMAL_LEVERS`, `BH_FAST_LEVERS`,
  55 levers total). `t1_ln_nogb` and `trimul_t1_xn8` free 141,312 B of L1 on Blackhole, unlocking bit-exact
  `trimul_t1_wpair` and `trimul_t1_gwrp4` inside the 0.85 L1 gate (masked 352 falls back cleanly to `pair4=0`).
  On `qb2` card 2 (`p300c-dev`), alternating ABBA runs vs the 51-lever Blackhole base cut `design_s` by +9.16% raw
  (+10.58% @1350) at 512 b4 (55.579 to 50.914 s, AICLK 1209/1194 MHz, G2 2.416x @1350 vs B200 `0.3.0` b4;
  `nx == nxw == nxwg` bit-exact), +8.67% raw (+9.26% @1350) at 256 b32 (111.672 to 102.760 s, 1.0712x dps,
  AICLK 1209/1202 MHz, G2 2.312x @1350), and +6.54% raw (+8.79% @1350) at 128 b128 (120.256 to 112.873 s,
  1.0675x dps, AICLK 1212/1187 MHz, G2 2.214x @1350). At 352 b4 normal and `--fast` match digests
  (`59dfe289aff4`), 512 b16 l2 runs at 0.07281 designs/s (211.847 s, AICLK 1231/1193 MHz), and the 128 b16 binder
  grade passes (n=64 per arm, Rg KS d=0.25 p=0.0392, delta -0.0178 A inside 0.6172 A seed floor, 0 non-finite,
  64/64 unique; 1.0636x dps at AICLK 1273/1281 MHz). All four levers live in `TRAIN_DROPS`; Wormhole defaults and
  R4T training are unchanged.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4-Proteina on Wormhole promotes `rfd4_pair_init` into default normal and `--fast` modes**
  (`rfd4.trunk.WH_NORMAL_LEVERS`, `WH_FAST_LEVERS`). Uses the single-pass on-card initial pair kernel and static
  `PairPalette` table by default on Wormhole, while leaving Blackhole defaults (`BH_NORMAL_LEVERS`,
  `BH_FAST_LEVERS`, `NORMAL_LEVERS`, `FAST_LEVERS`) untouched and isolating R4T training via `TRAIN_DROPS` and
  `not ops.taping()`. On `.108` at 336 tokens batch 4 (1000 MHz median, three alternating single-chip ABBA pairs on
  chip 12), `design_s` drops from 53.7227 to 52.0260 s/batch (13.4307 to 13.0065 s/design, -0.4242 s/design,
  1.0326x; wall 1.0310x; base digest matches `rfn-wh-promote` across chips 25/8/12). Multi-shape smokes fire with
  `declined=0` and `palette_fallback_to_proj=0` (128 b8, 256 b4, 512 b1, 352 b4); 204/204 generated CIFs are finite
  (514,952 atoms). Official `n=32` binder grade passes for whole complex (Rg KS d=0.0938 p=0.9995, paired CA RMSD
  2.016 A vs 19.537 A floor, 32/32 under) and binder chain B (Rg KS d=0.1250 p=0.9680, paired CA RMSD 2.231 A vs
  18.012 A floor, 32/32 under).
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4-Proteina on Wormhole promotes `trimul_t1_gwrp4`, S3 token-block levers, and `OR_STATS=1` `outer_residual`
  defaults** (`rfd4.trunk.WH_T1_LEVERS`, `WH_TOKBLOCK_LEVERS`, `outer_residual._OR_STATS_DEFAULTS`). Enables
  `trimul_t1_gwrp4`, `tok_out_mm_gres`, `tok_adaln_node_norm`, and `tok_fc_mm_gate` in Wormhole normal and `--fast`
  modes, and sets `gran=12, wfl=True, acc4=True, fast_pj=True, stats_fast=4` strictly for `OR_STATS=1` calls
  (`trimul_t1_stats`). `OR_STATS=0` calls (Blackhole and Wormhole `--fast`) stay unchanged, and explicit
  outer-residual env overrides still take precedence. On `.108` at 336 tokens batch 4 (1000 MHz median, three alternating
  single-chip ABBA pairs across chips 25 and 8), `design_s` drops from 57.560 to 53.686 s/batch (14.3900 to
  13.4214 s/design, -0.9686 s/design, 1.0722x; wall 1.0715x; cross-chip digests bit-exact). Combined binder grade
  passes (`n=32` per arm): whole complex Rg KS d=0.0938 p=0.9994 (21.0567 vs 21.0622 A), binder chain B Rg KS
  d=0.1563 p=0.8351 (17.1412 vs 17.1693 A), zero clash/bond outliers, zero non-finite coords across 204 generated
  CIFs, and 32/32 unique sequences per arm. Paired CA RMSD median is 2.203 A whole complex (vs 18.796 A floor,
  32/32 under) and 2.291 A binder chain B (vs 17.637 A floor, 32/32 under). All four levers live in `TRAIN_DROPS`
  and `trimul_t1_stats` is Wormhole-only, so R4T training is unchanged.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4-Proteina on Blackhole promotes 16 graded levers to default normal and `--fast` modes**
  (`rfd4.trunk.BH_NORMAL_LEVERS`, `BH_FAST_LEVERS`): `pair_block_lofi`, `trimul_t2pk`, `trimul_t2_psig`,
  `trimul_ln_fused`, `trimul_t1b8_near`, `trimul_t1_lofi`, `tok_exact_clean`, `tok_cond_bcast`,
  `tok_qkvg_packed`, `tok_attn_mask_fused`, `tok_rms_adaln_packed`, `tok_min_mm_f16`, `tok_mm2d`,
  `tok_out_mm_gres`, `tok_adaln_node_norm`, and `tok_fc_mm_gate`. `tok_min_mm` stays off on Blackhole, and
  `trimul_t1_stats`, `trimul_t1_fgmask`, and `mask_at_mix_z8` stay Wormhole-only. On `qb2` (`p300c-dev`),
  counterbalanced ABBA runs gain 1.3513x at 128 b128 (0.77563 to 1.04809 designs/s, AICLK 1206-1225 MHz,
  G2 1.799x raw / 2.013x @1350 vs B200 `bionemo-ir==0.3.0`), 1.3055x at 256 b32 (0.22207 to 0.28990 designs/s,
  AICLK 1231-1256 MHz, G2 1.917x raw / 2.084x @1350), and 1.2843x at 512 b4 (0.05633 to 0.07234 designs/s,
  AICLK 1212-1243 MHz, G2 1.966x raw / 2.166x @1350 vs b4). Combined binder grade at 128 b16 (n=64) passes
  (Rg KS d=0.2344 p=0.0600, +0.0162 A vs 0.6172 A floor, 0 non-finite), 352 normal matches `--fast` digest,
  and 512 b4 CIFs pass (`rg_delta` -0.1609 A, 0 outliers/non-finite). Training numerics are unchanged
  (`TRAIN_DROPS` and `not ops.taping()`). Wormhole defaults are unchanged.
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Boltz-2 TriMul fuses `norm_in` and the T1 output gate on Blackhole** (`trimul_t1_fgate`, `trimul_t1_fgmask`,
  `trimul_ln_fused`, normal and `--fast`). Cuts 0.098 s per 512-token fold (4/4 quads, 8/8 pairs negative,
  balanced -0.0975 +- 0.0220 s at AICLK 1265/1271.5 MHz; module -157 ms/fold). Accuracy passes both 44-fold
  normal grades: cropped-512 (DockQ +0.0003, CA-lDDT -0.0003, TM -0.0021, docking 24/44 both ways) and uncropped
  11-set (TM +0.0020 [+0.0000, +0.0038], CA-lDDT +0.0002, DockQ -0.0014, docking 24/44 both ways, reproducible
  subset 0.368 A); `trimul_t1_lut2z` stays off. `TT_BIO_LEVERS=-trimul_t1_fgate,-trimul_t1_fgmask,-trimul_ln_fused`
  turns them off ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Boltz-2 token-DiT fuses `qkv` and `gate_proj` on Blackhole** (`dit_qkvg_104`, normal and `--fast`).
  Replaces two separate matmuls with one zero-RTA 104-core kernel (`cb_ones @ cb_bias_b8` bias inside fp32 DST,
  24 fewer programs/step, -6.35 us/call at 1350 MHz). Accuracy passes the 44-fold cropped-512 normal grade
  (DockQ +0.0053, lrmsd -0.7205, CA-lDDT +0.0002, TM -0.0046 [-0.0112, +0.0014], pose 0.738 A median vs
  2.132 A floor, reproducible subset 0.203 A, docking 24/44 both ways); `dit_cond_b8_lofi` stays off.
  `TT_BIO_LEVERS=-dit_qkvg_104` turns it off ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Boltz-2 token-DiT FFN transition uses FPU multiply on Blackhole at 481-512 tokens** (`dit_fc12g_fpu`,
  normal and `--fast`). Replaces exact-partials emulation in `fc12g_b2a_8x12` (24x/step), cutting 0.10-0.11 s
  per 512-token fold (8/8 quads negative, AICLK 1296.5-1309 MHz; 0.265 s warm median across the 512-crop grade).
  Accuracy passes on the 44-fold cropped-512 normal grade (pose 0.509 A median vs 0.60 A bar and 2.144 A floor,
  CA-lDDT -0.0007, DockQ +0.0000, docking 24/44 both ways); non-512 shapes are unchanged.
  `TT_BIO_LEVERS=-dit_fc12g_fpu` turns it off ([details](docs/tuning-flags.md#tt_bio_levers)).
- **Wormhole T1 pair-combined writer (`trimul_t1_wpair`) on by default for RFD4.** Promoted into `WH_T1_LEVERS`
  (Wormhole normal and `--fast`; `TRAIN_DROPS` keeps R4T training unchanged).
  Stages each face pair's mantissas in DRAM layout and issues 512 B mantissa + 32 B exponent writes once per pair
  with a deferred flush, gated by the L1 budget (`bfp8` enabled, `bf16` falls back). At 336 tokens batch 4 on `.108`
  (1000 MHz, same-chip ABBA) it saves 0.440 s a design (1.030x) with bit-identical digests across all 28 completed
  designs; smoke-verified across `128 b8`, `256 b4`, `512 b1` normal and `336 b4 --fast` (`T1SPLIT=0`).
  Blackhole and other models are unchanged ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4 Blackhole landing (`trimul_tail` fused LN, `bmm_res` whole-channel, host-lane/device-heads, batched CIF
  writer).** Restores the Blackhole fused tail LayerNorm arm (`(8, 12)`, `kt = 8`) alongside the `bmm_res`
  whole-channel kernel and host-side batching helpers. On `qb1` (`p150a`, 1325-1343 MHz median, 1312-1331 min),
  256-token `b32 l16` measures 0.29153 / 0.29102 designs/s (mean 0.29128, 2.950x packed B200) and 128-token `b64`
  measures 1.03341 designs/s (2.708x, max 1.05099). The Blackhole token-track block table (`TT_BIO_TOK_MIN_MM_BH`)
  stays opt-in (default off) after losing to the Wormhole table on both `qb1` and `qb2` at 256 `b32 l16`
  ([details](docs/tuning-flags.md#tt_bio_tok_min_mm_bh)).

## [0.62.0] - 2026-12-21

### Added
- **An opt-in wider matmul block for RFD4's token track on Wormhole** (`TT_BIO_LEVERS=+tok_mm_wide`, off by
  default). The combined q/k/v/gate projection and the first feed-forward matmul read their rows and columns
  from DRAM per block, so a wider block moves 55 MB a call instead of 93 MB even though it leaves cores idle.
  Four 336-token designs in the 352 bucket take 16.22 s each instead of 16.31 on one chip at 1000 MHz
  (1.0055x). A single trunk call returns the same bits, a whole design does not: over 32 designs the designed
  chain moves 1.59 A median against a 28.04 A seed-to-seed spread and the binder grade passes
  ([details](docs/tuning-flags.md#tt_bio_levers)). Only a batch of four on Wormhole takes the block; Blackhole,
  every other model and RFD4 training are unchanged.

### Changed
- **Boltz-2 is faster on Blackhole.** The MSA module's outer product mean no longer writes its full pair-sized
  intermediate to DRAM, and the atom transformer runs each layer as 3 programs instead of 19 (`opm_fused`,
  `atom_dit_fuse`, normal and `--fast`). A 512-token fold on a p150a takes 4.63 s instead of 4.79 at 1350 MHz.
  Accuracy holds on the normal grade (CA-lDDT -0.0006, docking 24 of 44 both ways); results are not bit-identical
  to the previous release. `TT_BIO_LEVERS=-opm_fused,-atom_dit_fuse` turns them off
  ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4 designs are faster on Wormhole whenever the token count is padded to its bucket.** A padded call now
  carries the same block-fp8 pair stream an unpadded one already had (`mask_at_mix_z8`, which `--fast` already
  carried and normal now takes too). Four 336-token designs in the 352 bucket take 15.68 s each instead of 16.47
  on one Wormhole Galaxy chip at 1000 MHz (-4.8 %, 1.050x, counterbalanced ABBA, 32 designs a side). On those
  32 binder designs the designed chain moves 5.50 A median against a 28.04 A seed-to-seed spread (32/32 under),
  radius of gyration KS p is 0.967, and clashes, bond outliers and diversity are unchanged.
  `TT_BIO_LEVERS=-mask_at_mix_z8` puts a padded call back on the bf16 pair stream. Blackhole and RFD4 training are
  unchanged.
- **RFD4 designs are faster on Wormhole.** The triangle multiplication's input projections run at lower matmul
  fidelity with the LayerNorm held at the highest, its LayerNorm scale is folded into those projection weights in
  float64 on the host (so the kernel drops two buffers, their reads and a per-row multiply and add), and the
  gathered input it reads is block-fp8 (`trimul_t1_lofi`, `t1_ln_nogb`, `trimul_t1_xn8`). Four 336-token designs
  take 16.12 s each instead of 16.48 at 1000 MHz (1.022x, counterbalanced over four parts and eight chips), and
  16.90 s instead of 17.49 under `--fast`. On 32
  binder designs the designed chain moves 5.03 A median against a 27.19 A seed-to-seed spread (32/32 under),
  radius of gyration KS p is 0.999, clashes and bond outliers stay at zero, and the binder grade passes. The scale
  fold applies only to a checkpoint whose triangle LayerNorm bias is zero, as `nvidia/RFD4-Proteina`'s is.
  Blackhole and RFD4 training are unchanged ([details](docs/tuning-flags.md#tt_bio_levers)).

## [0.61.0] - 2026-12-19

### Changed
- **RFD4 designs are faster on Wormhole.** The triangle multiplication's output kernel now restores channel-last
  order itself instead of running a separate move program when several designs share a batch, and its LayerNorms
  run in the math unit's accumulator (`trimul_t2pk`, `trimul_ln_fused`). On their own, against the release before
  the fused pair transition below, four 336-token designs take 18.65 s each instead of 19.64 (1.053x at 1000 MHz)
  and a single 336-token design 23.65 s instead of 24.16 (23.57 vs 24.06 s over the 32-design ABBA grade). The
  binder grade passes at batch 4 and batch 1; `TT_BIO_LEVERS=-trimul_ln_fused` gives structures bit-identical to the
  previous release ([details](docs/tuning-flags.md#tt_bio_levers)).
- **RFD4-Proteina is faster on Wormhole in both normal and `--fast` modes.** The fused pair transition
  (`pair_block_lofi`) folds its LayerNorm affine into the first projection in float64, reuses the input buffer for
  the residual add at 4-tile output groups, runs hardware packer ReLU and 4-tile FPU LayerNorm reductions, and runs
  its two transition matmuls at LoFi with block-fp8 internal activations while keeping HiFi4 on LayerNorm and the
  fused pair bias. On one Wormhole Galaxy chip at 1000 MHz, 336-token designs in the 352 bucket drop from 19.57 to
  17.98 s each at batch 4 (-8.1 %, 1.089x, counterbalanced), from 24.03 to 22.36 s at batch 1 (-6.9 %, 1.075x), and
  from 19.47 to 17.94 s under `--fast` at 352 batch 4 (-7.8 %, 1.085x). On 32 binder designs the designed chain
  moves 5.13 A median against a 28.38 A seed-to-seed spread (32/32 under), radius of gyration KS p is 0.967,
  clashes and bond outliers are unchanged, cross-chip digests match 4/4, and 128/256/512 shapes pass finiteness
  checks. `TT_BIO_LEVERS=-pair_block_lofi` restores the previous kernel (`pair_block_fast` offers the HiFi2 bf16
  variant at 18.45 s/design). Blackhole and RFD4 training are unchanged.
- **RFD4 designs are faster on Wormhole.** The token track now serves a call that needs no pair output without
  making one, packs q, k, v and the gate into one projection, applies the attention mask inside the attention
  kernel, turns the 252 per-block adaLN and scale linears into 3 multicast linears, and gives every token-track
  linear a per-shape matmul program. Four 336-token designs take 19.39 s each instead of 19.92 on one chip at
  1000 MHz (-2.7 %), and 128-token designs at batch 8 save 0.13 s each. Same 60 steps and 180 trunk passes; the
  binder grade passes.

## [0.60.0] - 2026-12-19

### Changed
- **Boltz-2 folds 16 or more structures at a time faster on Blackhole.** A batch of 16 or more now runs its
  diffusion as two half-batches in lockstep, so one half computes on the chip while the other half's sampler
  runs on the host: 0.064 s a fold, with bit-identical structures. Smaller batches are unchanged.
- **Boltz-2 normal mode no longer runs triangle attention at LoFi on Blackhole.** An 88-fold grade of the
  512-token set traced a TM drift of -0.0076 to that one lever; without it the set passes. `--fast` keeps it,
  where it passed its own grade. Normal-mode folds of 512-token inputs are about 0.04 s a fold slower and
  measurably closer to the reference.
- **Blackhole chips clock-gate idle Tensix units** (`TT_BIO_BH_CLOCK_GATING`, on). An idle open p300c
  chip draws about 40 W instead of 58 W, and a power-limited fold turns the saving into clock:
  batched 512-token Boltz-2 on p300c is 2.4 % faster (3.70 s against 3.79 s per fold).
  Results are bit-identical.
- **Boltz-2 `--fast` is faster on Blackhole.** `--fast` now carries the diffusion transformer's token-block
  weights in block-fp8 and runs its linears, attention mask and fused qkv attention at lower precision, which is
  about 40 GB less weight traffic over the 200 diffusion steps of a 512-residue fold. Structures move well inside
  seed-to-seed variation: on 11 complexes the same-seed top pose moves 1.63 A against a 1.56 A spread between two
  seeds, CA-lDDT is -0.0053 against a 0.03 bar, and docking success is unchanged
  ([grade](docs/tuning-flags.md#tt_bio_levers)). Normal mode is unchanged: the same block-fp8 set was measured on
  the stricter normal bar on 44 paired folds and costs more there than the bar allows. `TT_BIO_LEVERS` still
  switches the levers off by name.

## [0.59.0] - 2026-12-16

### Changed
- **Boltz-2 normal mode is faster on Blackhole.** Four graded kernels are now on by default: the
  triangle multiplication's input projection as one fused kernel, the pair transitions whose residual
  update fits L1 served by the fused SwiGLU program, and the diffusion transformer's conditioning as
  three wide linears a step with each block's adaLN reading its columns in place. A 512-residue fold
  with 3 recycles and 200 steps takes 8.4 s instead of 10.7 s on one Blackhole p300c chip at 1337 MHz.
  Structures move inside seed-to-seed variation: on 11 complexes the same-seed top pose moves 0.854 A
  CA against a 1.479 A spread between two seeds, CA-lDDT +0.0012 and docking success unchanged
  ([grade](docs/tuning-flags.md#tt_bio_levers)). `TT_BIO_LEVERS` still switches them off by name.

## [0.58.2] - 2026-12-13

### Fixed
- **OpenFold3 / OpenBind folded a second, differently sized input on the first one's programs.**
  ttnn 0.68.0's program cache hash can collide on nearby shapes (tt-metal #45821), so in a process
  that folds several inputs the second fold could reuse a program compiled for the first, and came
  out with wrong geometry while the same input folded alone was correct. `openfold3_device_fold` now calls
  `program_cache_for` as Protenix-v2 and OpenDDE already do, so the cache is cleared when the input
  shape signature (or the sample or step count) changes and warm repeats of one input stay warm.

## [0.58.1] - 2026-12-12

### Fixed
- **RFD4 checkpoint and CFG forwarding in controller/worker mode.** `tt-bio serve` controller and
  worker paths now forward `--checkpoint`, `--cond-spec`, `--guidance-w`, `--cfg-weights`, and
  `--ablate-channels` end to end for conditioned RFD4 design jobs.
- **BioEmu-2 live progress and confidence display.** Fixed `progress_fn` and `NO_CONFIDENCE`
  handling in `tt-bio predict --model bioemu2`.
- **Blackhole grid neutrality and Boltz-2 normal-mode tuning.** Capped Protenix-v2 `dit_shoist_mm`
  `minimal_matmul` `gx` at 8 for p150a/p300c grid neutrality, and enabled graded Blackhole
  normal-mode `triatt_k1` + `triatt_ln` on Boltz-2 (-3 to -5% on p150a).

## [0.58.0] - 2026-12-11

### Added
- **BioEmu-2 conformational ensemble sampling.** `tt-bio predict --model bioemu2` runs BioEmu-2
  for protein, RNA, DNA, and SMILES ligand equilibrium conformational sampling on Wormhole and
  Blackhole with full-step `ttnn` trace capture and 32-token bucketing.
- **RFD4 classifier-free guidance (CFG) and channel ablation.** `tt-bio design --model rfd4` now
  supports `--guidance-w` (global CFG scale; `1.0` off, `0.0` unconditional), `--cfg-weights`
  (per-channel CFG weights as inline JSON or a `.json` file), and `--ablate-channels`
  (comma-separated conditioning channels to disable during inference) for conditioned checkpoints
  (`--checkpoint` + `--cond-spec`).

### Fixed
- **Multi-card `tt-bio affinity` reruns into the same `--out_dir` (#41).** `_affinity_across_cards`
  now removes existing `processed/card*` directories before replacing them (avoiding
  `OSError: [Errno 39] Directory not empty`), clears stale `.card*` scratch directories before
  spawning shards, and verifies every card produced `affinity.csv` before merging outputs into
  `--out_dir`.

### Changed
- **ESMFold2 avoids per-length MSA encoder recompiles.** `MSAEncoder` now buckets to the token
  bucket length with `pair_mask` and `-1e9` attention masking, matching unbucketed outputs within
  1 bf16 ULP (0.15-0.16 % relative error) with no mode or accuracy-bar change. On one Wormhole
  Galaxy chip at 1000 MHz (depth-128 MSA), previously unseen sequence lengths drop from 29.05 to
  22.37 s (-23.0 %) at 505 residues and from 31.00 to 22.49 s (-27.5 %) at 507 residues; seen
  `msa_s` drops from 0.463 to 0.326 s.
- **Mol-1 is faster on Wormhole in both normal and `--fast` modes.** Wormhole-tuned triangle-multiplication,
  triangle-attention, attention-pair-bias, and fp32 diffusion-transformer/EDM levers (`MOL1_WH`, with
  `trimul_t2` and `atom_mm16` scoped to `MOL1_WH_FAST`) are enabled by default on Wormhole. On one Wormhole
  Galaxy chip at 1000 MHz, a 512-token 5-sample fold drops from 177.66 to 164.56 s (-7.4 %) in normal mode
  and from 167.20 to 128.04 s (-23.4 %) in `--fast` mode, and a 1024-token 1-sample `--fast` fold drops from
  584.32 to 545.98 s (-6.6 %). Both modes pass the Wormhole 11-set accuracy grade (44 paired folds, 5 samples
  per fold): normal DockQ +0.0036, CA-lDDT +0.0012, docking 32/44 to 32/44; `--fast` DockQ +0.0005, CA-lDDT
  +0.0009, docking 32/44 to 32/44, top-pose median 0.600 A (1.279 A between seeds), plus exact match on 7PZB
  constraints and flat 1024-token DRAM behavior. Wormhole folds can differ from previous releases for the same
  seed; Blackhole is unchanged.
- **OpenDDE v2 and OpenDDE-AbAg v2 are faster on Wormhole in both normal and `--fast` modes.**
  `triatt_sdpa_tail` (72 Wormhole cores for `H=12`, capped at 512 tokens), `triatt_ln` `HEAD_PITCH`, and
  `(12, 24, 12)` `trimul_tail` `T1_MCAST`/`T1_G8` paths are enabled on Wormhole (`WH_PVD_N` normal and
  `WH_PVD_F` `--fast`). On one Wormhole Galaxy chip at 1000 MHz, OpenDDE v2 drops from 75.59 to 72.13 s
  (-4.6 %) at 512 tokens and from 197.39 to 184.18 s (-6.7 %) at 768 tokens in normal mode, and from 69.13 to
  66.47 s (-3.9 %) at 512 tokens and from 182.12 to 175.58 s (-3.6 %) at 768 tokens in `--fast` mode; 5-sample
  OpenDDE-AbAg v2 folds drop 2.0 % to 2.7 % in normal mode and 1.0 % to 2.3 % in `--fast` mode. Both modes
  pass the Wormhole 11-set accuracy grade (44 paired folds): normal top-pose median 0.185 A (1.670 A between
  seeds, DockQ -0.0043, CA-lDDT -0.0004) and `--fast` top-pose median 0.386 A (1.659 A between seeds, DockQ
  -0.0005, CA-lDDT +0.0001, docking 26/44 to 26/44). Wormhole folds can differ from previous releases for the
  same seed; Blackhole is unchanged.
- **RFdiffusion3 is faster on Wormhole in both normal and `--fast` modes.** DiT dense SDPA via
  `sdpa_generic` (`merged_out`, `kv_resident`, `mask_preload`) and packed SwiGLU (`swiglu_fwd_packed`)
  are enabled by default on Wormhole (opt-in on Blackhole). On one Wormhole Galaxy chip at 1000 MHz
  (`rfd3_R4`, 4 interleaved reps), design time drops from 35.96 to 34.96 s (-2.8 %) in normal mode and
  from 35.45 to 34.50 s (-2.7 %) in `--fast` mode. Eight paired Wormhole seeds (62 to 69) clear the seed
  floor in both modes. Wormhole designs can differ from previous releases for the same seed; Blackhole is
  unchanged.
- **ESMFold2 and ESMFold2-Fast are faster on Wormhole with `--fast`.** The T1/T2 triangle-multiplication
  stack with bfp8 weights and `g_out` (`trimul_t1`, `trimul_t1_c256`, `trimul_t1w8`, `trimul_t1_psig`,
  `trimul_t1g8`, `trimul_t2`, `trimul_t2cm`) is enabled by default on Wormhole in `--fast` mode. On one
  Wormhole Galaxy chip at 1000 MHz, a 512-residue `--fast` fold drops from 21.62 to 20.40 s (-5.5 %) for
  ESMFold2 and from 12.90 to 12.24 s (-5.1 %) for ESMFold2-Fast, and a 1280-residue ESMFold2-Fast
  `--fast` fold drops from 89.17 to 75.51 s (-15.3 %). Both pass the Wormhole 11-set fast-mode accuracy
  grade (44 paired folds per model): ESMFold2 top-pose median 0.52 A (1.51 A between seeds, DockQ +0.0106,
  CA-lDDT +0.0021, docking 31/44 to 32/44) and ESMFold2-Fast top-pose median 1.07 A (1.53 A between seeds,
  DockQ +0.0020, CA-lDDT -0.0009, docking 24/44 to 24/44). Wormhole `--fast` folds can differ from previous
  releases for the same seed; Wormhole normal mode and Blackhole are unchanged.

## [0.57.0] - 2026-12-10

### Changed
- **Protenix-v2 is faster on Wormhole in normal mode.** Five diffusion-transformer and EDM levers
  (`dit_mmgate`, `dit_adaln_m5`, `dit_rec_k`, `dit_kc`, `edm_device`) are enabled by default on Wormhole
  in normal mode (`WH_V2_NORMAL`). On one Wormhole Galaxy chip at 1000 MHz, a 512-residue fold drops from
  46.55 to 44.96 s (-3.4 %), a deep 5-sample complex fold drops from 151.39 to 141.61 s (-6.5 %), and an
  11-complex 5-sample suite improves by a median -8.8 % (11/11 faster). It passes the 11-set accuracy grade
  (44 paired folds): top-pose median 0.085 A against the 0.60 A bar (1.189 A between seeds, DockQ +0.0017,
  CA-lDDT +0.0001, docking 36/44 to 36/44). Wormhole normal folds can differ from previous releases for the
  same seed; `--fast` mode and Blackhole are unchanged.
- **OpenFold3 and OpenBind-0 are 9.7 % and 9.0 % faster on Blackhole with `--fast`.** Pair-stack,
  triangle-multiplication, triangle-attention, and diffusion-transformer precision/fusion levers are enabled
  by default on Blackhole in fast mode (`whf` stack). On one Blackhole p150a chip at 1350 MHz, a 512-residue
  `--fast` fold drops from 8.05 to 7.26 s (-9.7 %) for OpenFold3 and from 8.08 to 7.35 s (-9.0 %) for
  OpenBind-0. Both pass the 11-set accuracy grade (44 paired folds per model): OpenFold3 top-pose median
  1.350 A (0.970 A between seeds, DockQ -0.0064, CA-lDDT -0.0030, docking 23/44 to 23/44) and OpenBind-0
  top-pose median 0.906 A (0.773 A between seeds, DockQ -0.0003, CA-lDDT -0.0042, docking 25/44 to 24/44).
  Blackhole `--fast` folds can differ from previous releases for the same seed; Blackhole normal mode and
  Wormhole are unchanged.

## [0.56.0] - 2026-12-09

### Changed
- **OpenFold3 and OpenBind-0 are 3.0 % and 3.5 % faster on Wormhole with `--fast`.** Pair-stack,
  triangle-attention, and diffusion-transformer precision/fusion levers are enabled by default on Wormhole
  in fast mode (`kl1` stack). On one Wormhole chip at 1000 MHz, a 512-residue `--fast` fold drops from
  14.04 to 13.63 s (-3.0 %) for OpenFold3 and from 14.16 to 13.66 s (-3.5 %) for OpenBind-0. Both pass the
  11-set accuracy grade (44 paired folds per model): OpenFold3 top-pose median 0.871 A (1.716 A between
  seeds, DockQ +0.0216, CA-lDDT +0.0009, docking 21/44 to 23/44) and OpenBind-0 top-pose median 0.438 A
  (1.275 A between seeds, DockQ +0.0018, CA-lDDT +0.0005, docking 25/44 to 25/44). Wormhole `--fast` folds
  can differ from 0.55.0's for the same seed; Wormhole normal mode and Blackhole are unchanged.

## [0.55.0] - 2026-12-09

### Changed
- **OpenDDE is about 6.0 % faster on Blackhole with `--fast`.** Pair-stack and triangle-multiplication
  precision/fusion levers are enabled by default on Blackhole in fast mode (`BH_X8_F`). On one Blackhole
  p150a chip at 1350 MHz, a 512-residue `--fast` fold drops from 34.31 to 32.22 s (-6.0 %). It passes the
  11-set accuracy grade (44 paired folds, seeds 101 to 104): top-pose median 0.522 A against the 0.60 A bar
  (1.279 A between seeds, DockQ +0.0132, CA-lDDT +0.0007, docking 25/44 to 26/44). Blackhole `--fast` folds
  can differ from 0.54.0's for the same seed; Wormhole and Blackhole normal mode are unchanged.

## [0.54.0] - 2026-12-08

### Changed
- **OpenDDE is about 4.0 % faster on Blackhole in normal mode.** Pair-stack and triangle-multiplication
  precision/fusion levers are enabled by default on Blackhole (`BH_X8_N` in normal mode). On one Blackhole
  p150a chip at 1350 MHz, a 512-residue fold drops from 36.57 to 35.06 s (-4.0 %). It passes the 11-set
  accuracy grade (44 paired folds, seeds 101 to 104): top-pose median 0.175 A against the 0.60 A bar
  (1.305 A between seeds, DockQ +0.0012, CA-lDDT +0.0003, docking 25/44 to 25/44). Blackhole normal folds
  can differ from 0.53.0's for the same seed.
- **OpenDDE is about 3.0 % faster on Wormhole in normal mode.** Pair-stack and triangle-multiplication
  precision/fusion levers are enabled by default on Wormhole (`WH_X8_N` in normal mode). On one Wormhole
  chip at 1000 MHz, a 512-residue fold drops from 76.46 to 74.18 s (-3.0 %). It passes the 11-set accuracy
  grade (44 paired folds, seeds 101 to 104): top-pose median 0.193 A against the 0.60 A bar (1.154 A
  between seeds, DockQ +0.0057, CA-lDDT +0.0004, docking 25/44 to 26/44). Wormhole normal folds can differ
  from 0.53.0's for the same seed; `--fast` modes are unchanged.

### Fixed
- **Triangle-multiplication scratch DRAM OOM fallback.** `_t1_launches` now catches DRAM allocation refusals
  on its `xn` scratch buffer and falls back cleanly instead of failing on fragmented DRAM (such as cold
  Wormhole folds around 678 to 679 tokens).

## [0.53.0] - 2026-12-08

### Changed
- **OpenDDE is about 3.1 % faster on Wormhole in both normal and `--fast` modes.** Diffusion transformer
  and pair-stack precision/fusion levers are enabled by default on Wormhole (`WH_DIT_N` in normal mode and
  `WH_FAST_S2` in `--fast` mode). On one Wormhole chip at 1000 MHz, a 512-residue fold drops from 79.85 to
  77.38 s (-3.1 %) in normal mode and from 70.32 to 68.16 s (-3.1 %) with `--fast`. Both modes pass the
  11-set accuracy grade (44 paired folds, seeds 101 to 104): normal top-pose median 0.146 A against the
  0.60 A bar (1.384 A between seeds, DockQ -0.0003, CA-lDDT +0.0016, docking 25/44 to 25/44); `--fast`
  top-pose median 0.311 A (1.164 A between seeds, DockQ +0.0061, CA-lDDT 0.0000, docking 25/44 to 26/44).
  Wormhole folds can differ from 0.52.0's for the same seed; Blackhole is unchanged.

## [0.52.0] - 2026-12-06

### Added
- **RFD4-Proteina SPMD training scaling and fast resume.** `tt-bio train` adds `--micro-bs`, `--serial-accum`,
  `--grad-checkpoint` (per-group and pair-only activation checkpointing), `--prefetch-depth`,
  `--resume-no-skip-data`, and `--additional-steps` for higher-throughput multi-chip training and fast
  high-step checkpoint resumption.

### Changed
- **Faster RFD4-Proteina training on Blackhole Galaxies.** Trunk, pair stack, non-trunk heads, optimizer, and
  multi-Galaxy cross-host gradient sync are significantly faster via fused Blackhole kernels, on-device frozen
  autoencoder encoding, and process-isolated background data prefetching.

### Fixed
- **RFD4-Proteina training and Wormhole kernel edge cases.** Detached trunk state for `sequence_readout` and
  `insertion` heads, refreshed the frozen Muon schedule on `--additional-steps` resume, and fixed Wormhole
  LayerNorm reduction, width-guard, and triangle-multiplication synchronization edge cases.

## [0.51.0] - 2026-12-06

### Added
- **RFD4-Proteina trained and conditioned checkpoint inference (`--checkpoint`, `--cond-spec`, `--cond-values`,
  `--no-ema`).** `tt-bio design --model rfd4` now loads `.safetensors` files or `Checkpointer` directories written
  by `tt-bio train`, overlaying the trained trunk and custom conditioning weights onto the base model while keeping
  the frozen autoencoder. EMA weights load by default when present (`--no-ema` selects raw master weights),
  `--cond-spec` names the `ConditioningRegistry` factory, and `--cond-values` passes channel values from a `.npz`,
  `.json`, or inline JSON object. See [`docs/rfd4-design.md`](docs/rfd4-design.md#trained-and-conditioned-checkpoints).

## [0.50.0] - 2026-12-04

### Added
- **CellGemma (`tt-bio perturb`).** Self-contained `google/cellgemma-e4b` ttnn port and `tt-bio perturb` CLI for
  single-cell transcriptional perturbation prediction, supporting small molecules (`--drug-name`, `--smiles`,
  `--concentration`), CRISPR knockdowns (`--gene-knockdown`), cytokines (`--cytokine`), clinical treatments
  (`--treatment`), bundled or file control cells (`--control-dataset`, `--cell-idx`, `--cell-input`), pretrained
  expression decoders (`--decoder`, `--no-decoder`), batch screening (`--batch`, `--batch-size`), generation and
  I/O options (`--temperature`, `--max-new-tokens`, `--output-dir`, `--model-dir`, `--seed`, `--backend`). See
  [`docs/cellgemma.md`](docs/cellgemma.md). On a 32-chip Blackhole Galaxy (1281-1350 MHz), CellGemma reaches
  12.58 simulations/s, 5.18x simulations per dollar vs a DGX B200 with prefix caching (6.42x vs cold-prompt BF16).
- **OpenDDE v2 (`--model opendde-v2`).** The new OpenDDE from Aureka runs on Tenstorrent from its release day, on Wormhole and Blackhole, with every input upstream ships, including the new `distance_constraint`. See [`docs/opendde-v2.md`](docs/opendde-v2.md). Per dollar of hardware, a Wormhole Galaxy predicts 3.4x to 4.5x as many structures as a DGX B200 at 256/512/1024 tokens, on the same recipe (see [benchmarks](https://tt-bio.com/benchmarks/)).

### Changed
- **BoltzGen `--fast` is about 3 % faster on Blackhole.** Token-DiT AdaLN now runs as one fused `ln_split` program
  (`adaln_at`, already on by default on Wormhole). On one Blackhole chip at 1343 MHz median, 514-token designs drop
  from 18.38 to 17.83 s each and pass the 40-design fast accuracy grade (`design_iptm` -0.021 [-0.055, +0.013],
  `design_ptm` +0.022, filter 40/40). Normal mode is unchanged.
- **Large folds keep the fused triangle-multiplication kernel up to 1536 tokens.** Its outputs may now use a third of the
  chip's memory on every model, replacing three per-model levers (`trimul_t1_2g`, `trimul_t1_3g`, `trimul_t1_part`).
  On a Wormhole chip at 1536 tokens a Protenix-v2 fold goes 293 -> 215 s and Boltz-2 233 -> 144 s.
- **Wormhole folds of 1120 to 1536 tokens are faster.** The pair stack now runs unchunked up to 1536 tokens on a
  12 GiB chip, as it already did on Blackhole. Warm folds at 1000 MHz, 3 recycles, 1 sample: Protenix-v2 211.7 s to
  136.1 s at 1280 tokens and 283.9 s to 186.7 s at 1408, Boltz-2 286.1 s to 231.3 s at 1536, OpenDDE 511.7 s to
  456.6 s at 1280 residues. Results at these sizes are not bit-identical to the previous release; smaller folds are
  unchanged except OpenDDE from 576 residues, which stays within 0.2 A (median) of its previous pose on the same seed.
- **RFD4-Proteina fuses pair bias into the pair transition on Blackhole, about 1 % faster at 512 tokens.**
  The pair transition now writes the next attention group's pair biases directly in 64 B rows (`pair_bias_fuse`,
  already on by default on Wormhole, now also on Blackhole normal and `--fast`). On one p300c chip at 1212 to
  1225 MHz (base 1231 to 1237 MHz), 512-token designs drop from 20.05 to 19.86 s each (1.010x) and pass the
  binder accuracy grade (32 designs a side, Rg KS p 0.999). Designs can differ from 0.49.0's for the same seed.
- **BoltzGen normal mode is about 2 % faster on Blackhole, with identical designs.** The trunk's outer-product
  mean and triangle-multiplication products take the layouts Wormhole already uses. One Blackhole chip at about
  1340 MHz: 18.56 to 18.23 s a design (414-residue target, 100-residue binder); the output files are byte-identical.
- **RFD4-Proteina runs more designs per call from 224 to 512 tokens, 1.04x to 1.12x faster a design on
  Blackhole.** The default batch is now the widest the triangle multiplication takes on its fused kernel (9 at
  256 tokens, was 4; 4 at 384, was 1; 2 at 512, was 1). Paired on one p300c chip at about 1240 MHz: 256 tokens
  1.042x, 320 1.071x, 384 1.120x, 512 1.048x; one Wormhole chip at 1000 MHz 1.016x at 256. A design can differ
  from the same seed run at another width by about a seed change and passes the binder accuracy grade.
- **DiffDock-L docking is now part of the release gate.** Leg `diffdock-pb2` docks two PoseBusters complexes
  on a Blackhole card at four seeds with the default recipe and compares each ten-pose set with upstream
  DiffDock-L's poses for the same complexes. It passes while the card's poses are no further from upstream's
  than upstream's own seeds are from each other. See `docs/implementation-parity.md`.
- **An RFD4-Proteina design keeps its speed on a busy host.** The host work between trunk calls now runs on
  the card's share of the CPUs (cores divided by cards on the machine) instead of a thread for every core.
  With other jobs on a 16-core, four-card Blackhole box a 512-token design took 22.8 to 31.3 s before and
  21.0 to 21.6 s on four threads or fewer (AICLK 1256 to 1306 MHz median). Designs are identical; a served
  worker already ran this way.
- **RFD4-Proteina builds its initial pair about four times faster on the card.** The gather of the distance-bin
  rows now runs as memory reads instead of a copy loop, about 0.42 s less per design at 352 tokens on one Wormhole
  chip at 1000 MHz (24.46 s to 24.05 s). Designs are bit-identical on Wormhole and Blackhole.
- **OpenDDE folds of 704 to 1088 tokens are 1.10x to 1.19x faster on Wormhole.** From 704 tokens up the
  triangle multiplication had fallen off its fused kernel onto a slower per-channel path; it now stays on the
  kernel up to 1088 tokens (lever `trimul_t1_3g`, normal mode, Wormhole only). One chip at 1000 MHz, three
  recycles: 704 tokens 101.6 to 87.2 s, 1024 tokens 240.9 to 218.1 s. Folds in that range differ from 0.49.0's
  for the same seed by a median 0.41 A, against 1.37 A between two seeds, and pass the accuracy grade (5
  complexes, 16 seeds). `--fast` gets the same lever (768 tokens 107.6 to 90.9 s, 1088 tokens 273.4 to 234.0 s) and
  passes the fast grade. Blackhole is unchanged.
- **A fleet design run batches its designs instead of queueing them, and `tt-bio design` takes `--chips N`.**
  An RFD4-Proteina or PXDesign run on a controller is cut by the cards it was given (`--chips`, else the workers
  online), and a card batches the designs the run has no card for. RFD4 designs of up to 181 tokens share a card
  even when others are free, four to a card at 128 tokens: four take 14.7 s on a Wormhole chip against 10.8 s for
  one. No RFD4 job is longer than four batches, so a long run hands its cards back between jobs. A batched design
  is not bit-identical to the same design run alone. See `docs/rfd4-design.md`.
- **A chip that stops answering now ends the run with an error instead of hanging it.** tt-bio sets tt-metal's
  device timeout to 120 s by default: when the chip completes nothing for that long, the call raises a
  `RuntimeError` naming the timeout and the process exits non-zero about two minutes later, where it used to
  wait for ever. The timeout watches progress, not duration, so long folds are unaffected: no healthy run of any
  served model went even 2 s without progress at its largest Wormhole size on a cold kernel cache. A
  `tt-bio worker` whose chip timed out exits with code 76 instead of taking the next job onto a dead chip; reset
  the chip before restarting it. Set `TT_METAL_OPERATION_TIMEOUT_SECONDS` yourself to change the limit, `0` for
  the old behaviour. On Blackhole, RFD4-Proteina at 512 and Boltz-2, Protenix-v2 and ESMFold-2 at 1024 each ran
  clean on a cold kernel cache with the limit at 2 s (one chip, 1350 MHz median during every run).
- **Batched RFD4-Proteina designs are 1.29x faster on Wormhole.** At batch sizes above one the triangle
  contraction fell back to `ttnn.matmul`; it now runs on the same L1-resident kernel a single design uses. Four
  336-token designs on one Wormhole chip at 1000 MHz take 23.3 s each instead of 30.1 s, so a batch of four is
  now cheaper per design than one alone (28.0 s). Batched designs can differ from 0.49.0's for the same seed.
- **A batched RFD4-Proteina call on Wormhole no longer hangs.** Two of RFD4's triangle kernels ran at a math
  fidelity that can stall a Wormhole chip, the same stall the fold models were taken off earlier. A batched call
  hit it often (13 of 22 test processes hung) and a single design rarely. On Wormhole both kernels now run at
  the fidelity the fold models use: 73 batched calls from 128 to 352 tokens returned with none hung, and a
  336-token design costs 0.3 % more (26.92 to 26.99 s at 1000 MHz). RFD4 designs on Wormhole, single and
  batched, differ from 0.49.0's for the same seed and pass the design quality gate against it (32 designs a
  side). Blackhole is unchanged.
- **RFD4-Proteina designs whose length is not a multiple of 32 are about 1.5 % faster on Wormhole.** A padded
  design now runs the same fused triangle gate an unpadded one does (lever `trimul_t1_fgmask`, on by default for
  RFD4-Proteina on Wormhole). A 336-token design on one Wormhole chip at 1000 MHz drops from 27.75 to 27.32 s.
  Such designs can differ from 0.49.0's for the same seed; the design quality grade passes.
- **RFD4-Proteina's triangle update is about 3 % faster a design on Wormhole.** The gate sigmoid of the triangle
  tail runs beside the projection instead of after it (lever `trimul_t2_psig`, on by default for RFD4-Proteina on
  Wormhole). Four 336-token designs on one Wormhole chip at 1000 MHz drop from 23.25 to 22.52 s each. Designs can
  differ from 0.49.0's for the same seed; with the entry above it passes the design quality grade as one set, 32
  designs a side at batch 1 and batch 4. Boltz-2 and Protenix-v2 folds are bit-identical.
- **Batched and large RFD4-Proteina designs are 3 to 8 % faster on Wormhole.** The triangle contraction reads its
  two inputs at half the bytes at more sizes (lever `trimul_t1b8_near`, on by default for RFD4-Proteina on
  Wormhole): single designs in the 352-token bucket and from 448 tokens up, and most batched designs from 224.
  On one Wormhole chip at 1000 MHz four 336-token designs drop from 22.22 to 21.01 s each and a 512-token design
  from 48.2 to 44.8 s; a single 336-token design gains under 1 %. Designs at those sizes can differ from
  0.49.0's for the same seed and pass the design quality grade, 32 designs a side at batch 1 and batch 4. No
  other model changes.
- **An RFD4-Proteina recycle starts on one program.** The recycled pair input (the norm of the last
  pair, its projection and the add) is one kernel instead of three (lever `pair_recycle`, on by default for
  RFD4-Proteina on Wormhole and Blackhole, normal and `--fast`). With the entry above, four 336-token designs on one Wormhole
  chip at 1000 MHz drop from 21.5 to 20.0 s each and a single one from 25.3 to 24.9 s; under `--fast` a design
  gains 0.3 s. Designs can differ from 0.49.0's for the same seed. The two entries pass the design quality grade
  as one set, 32 designs a side at batch 1 and batch 4, and `--fast` passes with the lever on its own. On one
  Blackhole card a 512-token design drops from 20.8 to 20.5 s at 1200 MHz and passes the grade, 32 designs a side.
  No other model changes.
- **Boltz-2 deep-MSA folds are 7 to 8 % faster on Wormhole.** The MSA module's pair-weighted averaging runs its
  value projection, gate and output projection as two fused kernels (lever `pwa_heads`, on by default for Boltz-2
  on Wormhole in both modes). At 506 tokens and 8,192 MSA rows on a Galaxy chip at 1000 MHz a fold drops from
  24.68 to 22.90 s in normal mode and from 23.21 to 21.29 s with `--fast`. Accuracy grades pass in both modes and
  the 1920-token ceiling still folds. Protenix-v2 on Wormhole takes it in both modes too: about 1 % on a deep-MSA
  fold (730 tokens, 9,947 rows: 186.80 to 184.12 s normal, 157.84 to 156.24 s with `--fast`), grades pass and the
  2048-token ceiling still folds. See `docs/tuning-flags.md`.
- **A host that serves several accounts from one worker can have the engine drop what it kept of the last
  input.** Some models keep state from one run for the next (RFD4-Proteina keeps a design's pair constant, on
  the host and on the card, for the next design of the same input). `tt_bio.account_state.drop_all()` frees
  all of it, device tensors included; the next run of the same input rebuilds it and gives the same result.
- **A fleet keeps RFD4-Proteina designs on the cards that already hold the engine.** A worker holding the
  engine now reports it to the controller, so a design shard no longer lands on a card that has to rebuild the
  engine first (2.9 to 7.9 s on a Wormhole chip). `metrics.json` rows split that build (`load_s`) from the design
  (`runtime_s`) and name the card (`chip`) and controller job (`job`).
- **RFD4-Proteina designs after the first against the same target skip rebuilding the pair constant.** Its host
  projection and card copy are kept for the next design while the features it is built from are bit-identical,
  on any seed, about 0.5 s less per design at 352 tokens on one Wormhole chip at 1000 MHz (25.00 s to 24.45 s,
  read on a repeated seed). Designs are unchanged.
- **`tt-bio dock` keeps a ligand's whole reverse diffusion on the card, and the confidence network joins the fused kernel on Blackhole.**
  A ligand in a 64-ligand screen against one receptor takes about 19 s on one Blackhole chip (1350 MHz, 10 poses),
  where it took about 25 s. Top pose within 2 A of the crystal ligand on the 85-complex PoseBusters subset: 24.7 %,
  the same as the card's fp32 form (paired 95 % interval -3.5 to +3.5 points). `--max_parallel_samples` below the
  pose count and `--save_trajectory` step the diffusion from the host as before. Poses can differ from the
  previous default on Blackhole for the same seed.

### Fixed
- **Bond lengths far from the centre of large complexes.** OpenDDE, Protenix-v2, Mol-1 and the rest of the
  Protenix family placed residues far from the centroid slightly off against their neighbours: inter-residue bonds
  were up to 0.4 A long or short at 80-120 A out, against 0.02 A on a GPU. Two places carried absolute positions in
  too narrow a format. The diffusion transformer's attention now adds back each token's own value for the weight its
  rounding lost, and OpenDDE runs its diffusion in fp32 like Protenix-v2. `OPENDDE_DIFFUSION_FP32` is gone.
- **RFD4-Proteina tears down its CIF writer pool on every exit.** A crashed or timed-out `rfd4.design()` run
  could leave the CIF writer pool and its forkserver alive behind it. `rfd4.design()` now shuts both down on
  normal return, exception and SIGTERM. Design outputs are unchanged.
- **`tt-bio design --model rfd4` into a directory that already holds the design stops before designing.** The
  writer never overwrites a design, so a re-run on one card spent the whole design and then died at the write
  with `FileExistsError`. The run is now refused first, with the file named; `rfd4.design()` raises the same
  error. JapanFold was not affected: every job attempt there writes into a fresh directory.
- **A relative `file:` in a predict input works.** `tt-bio predict --model af2ig` with a relative `target.file`,
  and a fold whose ligand names a relative `file:`, failed with "does not exist": the worker reads a copy of the
  input in a directory of its own and looked for the file there. The path is now resolved against the input
  file's directory before the input leaves for a worker. An input without a relative `file:` is sent unchanged.
- **A fleet RFD4-Proteina run lists its designs in run order.** The returned rows and `metrics.json` followed
  the order the cards finished, so the same run could list its designs differently from one time to the next.
- **A concatenation below rank 4 no longer picks up another call's cached program.** ttnn 0.68 could hand a
  rank-2 concatenation the program of a rank-4 one at the same `dim` (or the reverse), and whichever ran second
  in a process returned wrong values. TT-Bio now lifts such parts to rank 4 itself, at the real axis. No served
  predict model hit the pair at the release smoke size and outputs are unchanged (ESMFold2 and Protenix-v2
  digests identical on Wormhole).

## [0.49.0] - 2026-11-29

### Added
- **Device-resident RFD4-Proteina training (`--resident`, `--mesh`, `--dry-run`) beats NVIDIA DGX B200 on throughput per dollar on both one Blackhole chip and a full 32-chip Blackhole Galaxy.** On Blackhole, `--resident` is on by default with `--optimizer muon` (1.69 s/step mean and 1.58x throughput per dollar vs DGX B200 under upstream's Poisson(3) recycle schedule, 1.45 s/step at depth 2, 15.83 GB peak DRAM at crop 256, 1350 MHz; opt out with `--no-resident` or fall back to host AdamW with `--optimizer adamw`). On a 32-chip Blackhole Galaxy, `--mesh` (`1x4`, `2x4`, `4x4`, `8x4`, auto-selected when `--chips` matches a Galaxy mesh, with `--dp-cards` fallback on non-Galaxy boxes) runs 2D Ring CCL SPMD data parallelism at 1.75 s/step (18.30 examples/s, 1.53x throughput per dollar vs DGX B200, 69.1 ms sync, 0 B DRAM drift, 558/558 bit-identical consensus; 83.7 % scaling efficiency at depth 2). `--dry-run` reports measured Blackhole memory and timing tables without opening a device, invalid flag/mesh combinations refuse before launch, training tracks upstream's 2,000-step loss curve within 3.2 % running mean in float32 attention (exact loss parity at `8.2e-6` relative error), and inference/design outputs stay bit-identical (`0.000 A`) when gradients are off. See [`docs/training.md`](docs/training.md#rfd4-proteina-a-model-whose-step-is-its-own).

### Changed
- **`tt-bio dock` uses the fused edge kernel on Blackhole by default, and its accuracy is graded on PoseBusters.**
  The score network's convolutions run about 3.6x faster per diffusion step (0.91 s to about 0.25 s, 10 poses, one
  Blackhole chip at 1350 MHz); the torsion head and the confidence network keep the fp32 form, and Wormhole is
  unchanged. Top pose within 2 A of the crystal ligand: 24.1 % against upstream's 24.5 % on 424 complexes on host
  (paired 95 % interval -4.0 to +3.1 points); on an 85-complex subset the card's fp32 form matches host at 24.7 %
  and the new default reads 23.5 % (one complex differs). Poses can differ from 0.48.0's on Blackhole for the same
  seed.
- **Boltz-2 deep-MSA folds are 5 to 7 % faster on Wormhole.** `process_msa_features` computes the MSA profile with `torch.bincount`, `TrunkModule` uploads compact MSA indices and scalars for an on-chip embedding gather instead of a 1.1 GB one-hot tensor, and `MSALayer` reuses pair-weighted averaging head weights across row chunks. On a Wormhole Galaxy chip at 1000 MHz (normal mode, 8,192 MSA rows), plain folds drop from 26.6 to 25.3 s at 506 tokens (-1.3 s) and from 43.2 to 41.0 s at 690 tokens (-2.2 s). Graded on 506 and 690 tokens within the seed floor (tensor parity within 1 bf16 ULP, `pcc=1.0`; bincount bit-exact).
- **ESMFold2 avoids kernel recompilation on new sequence lengths.** The atom axis pads to 256-atom buckets and the
  trunk, structure head and confidence head run at the token bucket with padded keys masked out, reusing compiled
  programs across lengths. On a served Wormhole Galaxy chip at 1000 MHz (`--fast`), folding an unseen ~680-residue
  sequence drops from 85.9 s to 50.8 s (1.69x). Graded on Wormhole and Blackhole (`--fast` CA RMSD 0.069 A on WH
  and 0.086 A on BH for T4L, 0.000 A on BH for 681 aa and custom MSA).
- **BindCraft 2 MSA row attention uses the fused triangle-attention SDPA on Blackhole.** Folding the two MSA rows into the head axis removes 1,158 programs and 918 calls per gradient iteration (-0.066 s/it synced, -0.032 s/it derived device at the row-attention sites on Blackhole at 1350 MHz). Graded PASS on 27 PD-L1 trajectories (13/27 accepted vs 8/30 TT-REF and 10/34 GPU, 17/27 completed vs 16/30). See [`docs/tuning-flags.md`](docs/tuning-flags.md#bindcraft-2-round-kernels).

### Fixed
- **`tt-bio dock` no longer fails when the card has no room left to rank a large ligand's poses.** The graphs a
  rollout keeps on the card for the next ligand could leave too little memory for the ranking pass, which then
  raised. The cached graphs are now freed and the ranking runs again; poses and scores are unchanged.

## [0.48.0] - 2026-11-28

### Changed
- **`tt-bio dock` runs on the card.** On a host with a Tenstorrent card the convolutions of both the score and the
  confidence network run on the card, otherwise on CPU. The card's confidence network ranks poses exactly as
  upstream's does. See [`docs/docking.md`](docs/docking.md).
- **Ranking docked poses on the card no longer recompiles for every ligand.** The confidence network pads its
  pose-dependent edge sets to a small set of sizes, so a new ligand or pose set reuses the programs the first one
  compiled: an unseen pose set took 7.5 to 130 s on three test ligands and now takes 0.9 to 1.4 s (one Galaxy
  chip at 1350 MHz). The receptor's all-atom graph is also built once per structure file instead of once per
  ligand. Ranking is unchanged on those ligands.
- **Ranking docked poses on the card is about 14 % faster per pose.** The receptor-only convolutions of the
  confidence network's first layer run once per receptor instead of once per pose: 0.047 / 0.090 / 0.086 s ->
  0.040 / 0.078 / 0.074 s of card time per pose on three test ligands (one Galaxy chip at 1350 MHz). Scores are
  bit-identical.
- **Protenix-v2 `--fast` is about 1 s faster on Blackhole.** It takes the attention read Wormhole got in 0.46.0. A warm
  512-token fold is a median 1.0 s faster at 1312-1343 MHz, faster on 11 of 11 complexes. Graded on 11 complexes x 4
  seeds inside the fast-mode accuracy bar (CA-lDDT -0.002, docking success 37 -> 36 of 44).

### Fixed
- **`tt-bio dock` no longer writes a pose far outside the receptor.** On a few inputs the score network returns a
  huge finite number for one sample at one step, and that sample could end up 1e8 A or more away and still be
  ranked first. Such a sample is now stopped and left out, so a complex can return fewer than
  `--samples_per_complex` poses. The count is printed on stderr and reported as `failed_samples` in the JSON.
  The other samples are unchanged. See [`docs/docking.md`](docs/docking.md).
- **Writing a result no longer stalls on a host that has been serving for a day.** numpy asks the kernel for huge
  pages behind every large array, and once the host has no free 2 MB block each such write waits on memory
  compaction: filling four 127 MB arrays took 4.5 to 5.8 s on a Galaxy up 26 hours and 0.24 s without the request.
  tt-bio now turns the request off at import. Set `NUMPY_MADVISE_HUGEPAGE=1` to keep it. Results are unchanged.

## [0.47.0] - 2026-11-28

### Added
- **`tt-bio train batches/ --model rfd4` trains RFD4-Proteina's release trunk weights on Tenstorrent cards.** Each
  step runs `k` noise candidates through the production trunk with gradients off, picks the winner on upstream's
  flow-matching objective, and tapes the winner's last recycle using upstream's Muon + Adam update rule. Supports
  single-chip and multi-chip data parallel (`--chips`), checkpoint and bit-identical resume from the same `--out`,
  `status.json` / `progress.jsonl`, and refuses unhonoured flags by name. Inference and design outputs are
  byte-identical when gradients are off. See [`docs/training.md`](docs/training.md#rfd4-proteina-a-model-whose-step-is-its-own).
- **`tt-bio dock --model diffdock` places a ligand in a receptor and ranks the poses.** DiffDock-L, end to end:
  upstream's four-column CSV or a tt-bio job YAML in, upstream's `rank1.sdf` / `rank1_confidence-0.42.sdf` layout
  out, plus a `confidence.json` with the ranking. Defaults are the published inference recipe, so a plain command
  reproduces the paper's settings, and `tt-bio weights --download diffdock` fetches the v1.1 release. The score
  network is graded against upstream's own at PCC 0.9999999999984 or better across three complexes at five points
  of the schedule. On a host with a Tenstorrent card the convolutions of both the score and the confidence network
  run on the card, otherwise on CPU; the card's confidence network ranks poses exactly as upstream's does. Every
  upstream inference option has a flag: `--ligand`, `--name`, `--weights`, `--confidence_checkpoint`, `--no_confidence`, `--actual_steps`,
  `--initial_noise_std`, `--init_at_residue`, `--sampler`, `--deterministic`, `--no_model`, `--pocket`,
  `--pocket_radius`, `--minimize`, `--gnina_path` and `--limit_failures`. See
  [`docs/docking.md`](docs/docking.md).

### Changed
- **ESMFold2 and ESMFold2-Fast fold about 4 % faster on Wormhole**, in both normal and `--fast` mode. A 512-residue
  fold on a Galaxy chip at 1000 MHz: ESMFold2 22.9 -> 21.8 s (normal) and 22.2 -> 21.3 s (`--fast`), ESMFold2-Fast
  13.5 -> 13.0 s and 13.4 -> 12.9 s. The triangle update keeps one pair tensor in 8-bit block floating point across
  two kernels; structures change slightly and pass each mode's accuracy bar on 11 complexes x 4 seeds.

## [0.46.0] - 2026-11-27

### Added
- **`tt-bio dock --model diffdock` places a ligand in a receptor and ranks the poses.** DiffDock-L, end to end:
  upstream's four-column CSV or a tt-bio job YAML in, upstream's `rank1.sdf` / `rank1_confidence-0.42.sdf` layout
  out, plus a `confidence.json` with the ranking. Defaults are the published inference recipe, so a plain command
  reproduces the paper's settings, and `tt-bio weights --download diffdock` fetches the v1.1 release. The score
  network is graded against upstream's own at PCC 0.9999999999984 or better across three complexes at five points
  of the schedule. It runs on CPU for now; the card path comes next. Every upstream inference option has a
  flag: `--ligand`, `--name`, `--weights`, `--confidence_checkpoint`, `--no_confidence`, `--actual_steps`,
  `--initial_noise_std`, `--init_at_residue`, `--sampler`, `--deterministic`, `--no_model`, `--pocket`,
  `--pocket_radius`, `--minimize`, `--gnina_path` and `--limit_failures`. See
  [`docs/docking.md`](docs/docking.md).

### Changed
- Docking's receptor embedding reuses the ESM-2 650M encoder Nesso-1 already loads on the card, so both models
  share one copy per process. Nesso-1's output is unchanged.
- **Protenix-v2 is about 2 % faster on Wormhole.** The pair-biased token attention now runs as one fp32 program read
  straight out of the fused projection, in both modes: 512 tokens at 1000 MHz go 40.2 -> 39.4 s (`--fast`) and
  46.2 -> 45.6 s. Graded on 11 complexes x 4 seeds with no accuracy loss; Blackhole is unchanged.

## [0.45.2] - 2026-11-25

### Fixed
- **Designing on several cards is faster than on one again.** `tt-bio design --model rfd4` and `--model pxdesign` gave
  each card one design at a time, which threw away the batching that makes a design cheap: 32 designs took 108 s
  (rfd4) and 125 s (pxdesign) across four cards against 57 s and 45 s on one. A card now gets a slice of the run and
  makes it in one trajectory. Four p150a cards, 32 designs: rfd4 64 s, pxdesign 38 s. `--model rfd3` uses its own
  fan-out, which already batched, and now spreads over every card by default like the others.
- **Embedding on several cards no longer rebuilds the ESMC-6B weight cache every run.** The fan-out wrote a fresh
  copy of the tiled 24 GB checkpoint per invocation instead of using the persistent cache a single-card run uses.
- **`tt-bio affinity` runs a screen on every card.** It used to refuse more than one `--devices` id and tell you to
  start one process per card yourself. A screen now spreads over the machine's cards, one process each, and writes
  one `affinity.csv` in input order.
- **Two jobs on one machine take two cards instead of queueing.** A job that opened a card without naming one held
  every card on the host, so a second job waited for the first. It now leases a single free card, inside the grant
  it was given if there is one. On a host whose cards are not cabled as the mesh ttnn derives from them, that also
  turns a TT_FATAL at device open into a normal single-card run.
- **A contig that names no residue says which numbering it looked in.** RFdiffusion3 resolves `contig` and `unindex`
  against the author numbering in the mmCIF while PXDesign resolves hotspots against `label_seq`, so a selection can
  be right for one model and name nothing in the other. Both now name the numbering they matched and the range the
  chain actually holds, instead of reporting the residue as absent.
- **`tt-bio embed --help` and `tt-bio saprot --help` describe the real default.** They said the default was "this
  machine's single card", and `tt-bio predict --help` claimed its `--devices` matched `tt-bio embed` while in fact
  predict uses every card and embed uses one. Both now say so, with the measured reason to override it: a card costs
  about 9 s of start-up, so on four p150a cards ESMC-6B takes 1024 sequences from 139 s to 78 s but 64 sequences from
  37 s to 39 s.

## [0.45.1] - 2026-11-24

### Fixed
- **`tt-bio weights` no longer crashes on a fresh install.** It died with an IndexError before printing a row; it now
  lists every artifact, including Mol-1's auxiliary files that belong to no single model.
- **`tt-bio preflight` now checks the chips, not just the weights.** It prints how many chips the machine has and which
  are quarantined or missing their device node, so a host without a working driver no longer reads READY. Nothing is
  opened, so it works while the chips are busy; the exit status is unchanged.

## [0.45.0] - 2026-11-23

### Changed
- **RoseTTAFold3 folds about 2 % faster on Wormhole in normal mode.** It now runs the bfp8 pair-stack trimul kernels
  and the two pair-stack levers its `--fast` mode already took. A 512-residue fold 34.9 -> 33.5 s at 1000 MHz; every
  complex of the 11-complex test set folds 1.5-3.1 % faster, accuracy unchanged on 44 paired folds (same-seed structure
  0.22 A apart against a 0.60 A bar, docking success 28/44 on both). `--fast` and Blackhole are unchanged.

## [0.44.0] - 2026-11-22

### Changed
- **OpenDDE writes upstream's per-sample output files.** Each run now also writes `seed_<s>/predictions/` with
  `summary_confidence_sample_<k>.json`, plus `full_data_sample_<k>.json` (token-pair PAE) with `--write_pae`, the same
  layout as upstream OpenDDE and as Mol-1 already writes, so a pipeline built on upstream reads the files unchanged.
  Structures are bit-identical. At 791 tokens x5 samples a fold takes 2-6 % longer and 0.8 GB more host memory.

## [0.43.0] - 2026-11-21

### Changed
- **RFD4 designs about 3 % faster on Wormhole in normal mode.** Triangle multiplication takes its LayerNorm row
  statistics from the kernel that wrote the pair instead of recomputing them, and the pair transition also produces the
  next blocks' attention pair biases. A 336-token design 28.5 -> 27.7 s at 1000 MHz. On 12 paired seeds the designed
  chain moves 2.3 A (median CA RMSD), against 28.5 A between two seeds. Blackhole and `--fast` are unchanged.

## [0.42.0] - 2026-11-21

### Changed
- **OpenDDE and Protenix-v2 start faster on a protein the server has not folded before.** Shapes that used to follow
  the exact protein length now snap to a small set of widths, so fewer kernels compile per new protein. On Wormhole an
  OpenDDE fold of a new protein spends 25 s on first-time setup instead of 33 s, and a new Protenix-v2 protein takes
  101 s instead of 114 s. Results are bit-identical; repeat folds are unchanged.
- **Boltz-2 is about 2-4 % faster on Wormhole and Blackhole, both modes.** Atom attention reads its key windows in
  place instead of copying them, and triangle multiplication hands its intermediate to the next kernel in 8-bit block
  floating point; `--fast` also runs the diffusion transformer's adaptive LayerNorm as one fused kernel. A 512-token
  fold is about 0.5 s faster in normal mode and 0.6 s in `--fast` on Wormhole, 0.24 s and 0.38 s on Blackhole.
  Structure accuracy unchanged on 44 paired normal folds and 44 paired fast folds per architecture.

## [0.41.0] - 2026-11-21

### Changed
- **ESMFold2 and ESMFold2-Fast `--fast` are about 5-6 % faster on Blackhole.** Triangle multiplication hands its
  gated output to the next kernel in 8-bit block floating point. A 512-residue ESMFold2 fold 10.42 -> 9.76 s,
  ESMFold2-Fast 6.63 -> 6.30 s. Accuracy holds the `--fast` bar for both models. Normal mode and Wormhole are unchanged.
- **Boltz-2 is about 3 % faster on Wormhole, both modes.** Atom attention reads its key windows in place instead of
  copying them, and triangle multiplication hands its intermediate to the next kernel in 8-bit block floating point;
  `--fast` also runs the diffusion transformer's adaptive LayerNorm as one fused kernel. A 512-token fold is about
  0.5 s faster in normal mode and 0.6 s in `--fast`. Structure accuracy unchanged on 44 paired normal folds and 44
  paired fast folds. Blackhole is unchanged.

## [0.40.0] - 2026-11-20

### Changed
- **Protenix-v2 is slightly faster on Blackhole, both modes.** The diffusion trajectory stays on the card, as Mol-1 and
  OpenFold3 already do there. The diffusion stage of a 512-token complex 3.49 -> 3.05 s in `--fast` and 5.65 -> 5.15 s
  in normal mode; a whole fold is 0.23 s (fast) and 0.39 s (normal) faster at the median. Structure accuracy unchanged
  on 44 paired fast folds and 44 paired normal folds. Wormhole is unchanged.
- **Protenix-v2, OpenDDE and Mol-1 skip duplicate template work.** Without real templates the template features are
  one gap slot and three identical slots, so the trunk now runs the template stack once per distinct template. Output
  is bit-identical. A 512-token Protenix-v2 fold on Blackhole is about 2 % faster in both modes (24.95 -> 24.45 s
  normal, 20.23 -> 19.86 s `--fast`).

## [0.39.0] - 2026-11-20

### Changed
- **OpenDDE `--fast` is about 2 % faster on Wormhole.** Two more shared pair-stack kernels run in fast mode. A
  512-token complex 71.7 -> 70.4 s; structure accuracy unchanged on 44 paired folds.
- **BoltzGen is about 3 % faster on Wormhole in both modes.** The atom attention reads its key windows in place, and
  the pair stack runs six more of the shared kernel levers. A 514-token design 28.95 -> 27.98 s in `--fast`,
  30.03 -> 29.37 s in normal mode; design quality unchanged on 64 paired designs per mode.
- **BoltzGen `--fast` is about 5 % faster on Blackhole.** The atom attention reads its key windows in place, as on
  Wormhole. A 514-token design 18.32 -> 17.45 s; design quality unchanged on 40 paired designs. Blackhole normal mode
  is unchanged.

## [0.38.0] - 2026-11-19

### Changed
- **BoltzGen is about 3 % faster on Wormhole in both modes.** The atom attention reads its key windows in place, and
  the pair stack runs six more of the shared kernel levers. A 514-token design 28.95 -> 27.98 s in `--fast`,
  30.03 -> 29.37 s in normal mode; design quality unchanged on 64 paired designs per mode. Blackhole is unchanged.
- **RoseTTAFold3 `--fast` is about 3 % faster on Wormhole.** It now runs the five pair-stack kernel levers Boltz-2's
  Wormhole fast mode already uses. A 512-residue fold 34.3 -> 33.0 s; every complex of the 11-complex test set folds
  2.5-4.1 % faster, accuracy unchanged on 44 paired folds (same-seed structure 0.29 A apart against a 0.60 A bar,
  docking success 28/44 on both). Normal mode and Blackhole are unchanged.

## [0.37.0] - 2026-11-18

### Changed
- **Protenix-v2 normal mode is about 2 % faster on Blackhole.** Triangle multiplication writes its gated output and
  moves the pair stream in bfp8 where a fused tail reads it, as Wormhole normal already does. Paired cold folds read
  1.7 s faster at a median of 79 s; accuracy unchanged on 44 paired folds of the 11-complex test set (same-seed
  structure 0.07 A apart against a 0.60 A bar, docking success 35/44 on both). `--fast` and Wormhole are unchanged.
- **RFdiffusion3 is about 2.5 % faster on Wormhole.** The diffusion transformer computes q, k and v in one projection
  and normalises and splits them into heads in one kernel. Page design 35.98 -> 35.09 s in `--fast`; designs are
  byte-identical. Blackhole is unchanged.

## [0.36.0] - 2026-11-17

### Changed
- **OpenFold3 normal mode is about 3 % faster on Wormhole.** The diffusion transformer's attention runs its key
  dimension in one chunk and carries the pair-bias mask in bf16. 512 residues 15.4 -> 15.0 s per fold; accuracy
  unchanged on 12 paired folds of the three complexes most sensitive to diffusion precision. OpenBind-0, `--fast` and
  Blackhole are unchanged.
- **RFD4 `--fast` is about 5 % faster on Wormhole.** A padded design now carries the pair stream in bfp8, as an
  unpadded one already did. A 336-token design reads 1.3 to 1.5 s faster (28.6 s before); designed-chain structure
  stays well inside the fast-mode bar on 12 paired seeds at that size and 35 at 620 tokens. Normal mode and Blackhole
  are unchanged.

## [0.35.0] - 2026-11-17

### Changed
- **Boltz-2 is faster on Blackhole: `--fast` about 5 %, normal mode about 2 %.** In fast mode the pair LayerNorm runs
  inside triangle attention's projections; in normal mode triangle multiplication's tail runs as one fused kernel, as
  both already do on Wormhole. 512 residues: fast 0.57 s, normal 0.30 s faster per fold; accuracy unchanged on 44
  paired folds of the 11-complex test set.
- **Protenix-v2 `--fast` is about 3 % faster on Blackhole.** Triangle multiplication writes its gated output in bfp8
  for the memory-bound tail. On a 512-residue complex the chip time drops 18.3 -> 17.6 s; accuracy stays inside the
  fast-mode bar on 44 paired folds of the 11-complex test set.
- **Boltz-2 `--fast` is about 1 % faster on Wormhole.** The pair transition's SiLU now overlaps its matmuls. Output is
  byte-identical; 512 residues read 0.16 s faster per fold (median of 3 warm pairs), normal mode about 0.1 s.
- **Protenix-v2 normal mode is about 3 % faster on Wormhole.** Triangle multiplication hands its tail a bfp8 input and
  keeps its gate output in bfp8, and the diffusion transformer uses the attention set OpenDDE already runs. 512 residues
  49.4 -> 48.1 s per warm fold; accuracy unchanged on 44 paired folds of the 11-complex test set.
- **Boltz-2 normal mode is about 1 s faster on Blackhole.** The atom transformer keeps its intermediates in L1 as it
  already does on Wormhole. Output is byte-identical; 512 residues read 1.0 s faster per fold (median of 4 pairs).
- **Boltz-2 normal mode is about 18 % faster on Wormhole.** Triangle multiplication's input projection runs as one fused
  kernel and triangle attention writes its LayerNorm outputs in bfp8, both as `--fast` already does. 512 residues
  21.5 -> 17.7 s per fold (median of 4 pairs); accuracy unchanged on 44 paired folds of the 11-complex test set.
- **Boltz-2 normal mode is about 6 % faster on Wormhole.** Triangle multiplication's output tail runs as one fused
  kernel, as it already does in `--fast`. 512 residues read 1.3 s faster per fold (median of 4 pairs); accuracy
  unchanged on 44 paired folds of the 11-complex test set.

### Fixed
- **Boltz-2 on Blackhole places atoms far from the origin more precisely.** The diffusion model's attention ran at a
  lower matmul fidelity that dropped low bits of atom positions, so bond-length error grew with distance from the
  origin. It now runs at full fidelity in both modes: CA-lDDT rises slightly on the 11-complex test set, docking is
  unchanged and 512 residues fold at the same speed.

## [0.34.0] - 2026-11-16

### Changed
- **ESMFold2 is about 2 % faster on Wormhole when the MSA is no deeper than the encoder's limit.** The MSA encoder's pair
  now stays on the chip instead of a round trip through the host. Output is unchanged: 512 residues 23.3 -> 22.8 s,
  748 residues 54.9 -> 53.7 s.
- **Protenix-v2 `--fast` is about 2 % faster on Wormhole.** The pair transition's LayerNorm and residual now run inside
  its fused kernel, and triangle multiplication keeps one more intermediate in bfp8. 512 residues 42.3 -> 41.4 s;
  accuracy unchanged on 44 paired folds of the 11-complex test set.

### Fixed
- **A killed `tt-bio` command no longer leaves a stuck worker holding its card.** When `timeout` or a
  `kill` ended the CLI while a worker was stuck opening its chip, the worker kept the card until someone killed it
  by hand. It now gets SIGTERM as before and, if still alive 90 s later, SIGKILL. Embedding shards and BoltzGen
  per-chip workers are covered too.
- **One dead chip no longer stalls device opens on every other chip of the host.** Opens are serialized host-wide, so
  an open that never returned held every other chip's open behind it. A chip whose ARC firmware has stopped is now
  refused in about 2 s with an error naming the chip and its reset command, before anything is opened. A process still
  inside an open or close after 10 minutes exits and frees the host for the next open, and the check that a fresh chip
  can run a program, which once hung 57 minutes on its own card, ends after 4. A waiting open prints which process
  holds the host lock and since when.

## [0.33.0] - 2026-11-15

### Changed
- **OpenDDE reads the same reference conformers as upstream OpenDDE 1.2.0.** It used the CCD ideal coordinates,
  up to 2.8 A off in intra-residue distances for amino acids and 4.1 A for nucleotides; it now downloads OpenDDE's own
  conformer table (143 MB, once). Glycans, modified residues and cyclic peptides are also linked the way upstream
  links them. Accuracy is unchanged within seed noise on 11 complexes and 7 ligand complexes.
- **OpenDDE on Wormhole folds about 2 % faster in the default mode** (384 tokens 77.5 -> 75.9 s on a Galaxy chip at
  1000 MHz). Structures agree with the previous release to 0.11 A median on 11 complexes, well inside seed noise.
- **Jobs that share an MSA cache search each sequence once.** When several jobs in a burst need the same chain, the
  first one searches and the others wait and read its result, for every MSA model, paired and unpaired. Before, only
  Boltz-2 did this; the rest repeated the search in every job. Same search, same output.

### Fixed
- **OpenFold3 returns its coordinates in full precision.** The sampler rounded every final atom position to bfloat16,
  0.125 A at 16-32 A from the origin and 0.5 A at 64-128 A, which distorted backbone bond lengths in large complexes.

## [0.32.0] - 2026-11-12

### Added
- **Mol-1 can be guided by what you already know about the binding.** A job that carries a `constraints` object folds
  on Molence's Mol-1-constraint weights: `site` names the residues in the binding site, `contact` the pairs that
  should touch, `exclusion` the regions to keep clear, in any combination
  ([docs/mol1.md](docs/mol1.md#guiding-a-prediction-mol-1-constraint)). The weights download on first use, and only
  for a job that names a condition; a job without one folds on the base weights exactly as before. Thanks to
  [Molence Bio](https://github.com/molence/Mol-1) for releasing the model and the weights under Apache-2.0.

## [0.31.0] - 2026-11-12

### Changed
- **Mol-1 `--fast` is faster than the default mode.** It used to drop Mol-1's tuned kernels and ran about 1.5x slower.
  It now keeps them and adds bfp8 pair-stack weights (Wormhole) or the shared fast precision set (Blackhole): 9DBP
  (791 tokens) folds in 502 s instead of 596 s on Wormhole and 195 s instead of 210 s on Blackhole, same recycles,
  steps and samples, and the same docking results on 11 post-cutoff complexes.

## [0.30.1] - 2026-11-11

### Fixed
- **An RFD3 contig that starts with a designed segment now builds one chain.** In a contig such as
  `12-20,C33-59,18-28` the leading designed run came back as a separate chain, 11-13 A from the motif with no
  peptide bond. It now joins the motif's chain, as a comma means; contigs that start with the motif are unchanged.
- **Release wheels are built with a hash-locked toolchain**, so the wheel on PyPI no longer depends on whichever
  `build`, `twine` and `setuptools` PyPI served on release day. The package contents are unchanged.

## [0.30.0] - 2026-11-09

### Changed
- **tt-bio no longer opens a network listener during a fold.** tt-metal's bundled OpenMPI listened on every interface
  for the whole run; tt-bio now defaults `OMPI_MCA_btl=^tcp`, since one host needs only `self` and `sm`.
  A value you set yourself wins; set it if you run tt-metal across hosts. Outputs are unchanged.
- **BoltzGen designs start each stage faster.** The featurizer process is spawned without waiting on its imports and
  one imported spare is kept ahead, removing ~3 s of serial wait per stage, and the refold's confidence heads run
  on the device with the per-sample pair terms built once. Same results.

## [0.29.0] - 2026-11-08

### Added
- **BindCraft 2 on the benchmarks page.** 352 s per 140-iteration design trajectory against PD-L1 on one Blackhole
  p150a, against 44.4 s on a B200, 52.0 s on an H200 and 119 s on an A100, each NVIDIA card on BindCraft 2's fastest
  shipped option. A Galaxy Blackhole delivers 1.8x a DGX B200's designs per dollar of purchase price.

## [0.28.0] - 2026-11-07

### Added
- **A PPI grade says when it could not score the binder's pose.** The two binder-pose RMSDs under
  `ppi_refolding` align on the target's absolute conditioned coordinates, so a design whose target was pinned with
  `C_CRDGRP` (an internal coordinate group, RFD4's recommended binder recipe) has nothing to align on and the `ppi`
  criterion comes back `pass = 0` with `all_metrics_present = 0`. That is upstream's behaviour and it reads exactly
  like a design that was scored and failed. `tt-bio evaluate` now names those designs and the columns it could not
  compute, and `docs/rfd4-design.md` says which conditioning to use if you intend to grade a binder's pose.
### Fixed
- **An RFD4 grade scores the designed chain again.** Every metric defined on the chain of interest
  (`refolded_target_aligned_binder_rmsd`, `refolded_target_backbone_aligned_binder_rmsd`) was computed over an
  empty atom subset, because the evaluate path matched the oracle's chain label against a chain instance id it
  synthesised itself: `B_1` against the `B` the oracle wrote. The subset is no longer empty, and a confidence JSON
  written with either spelling now resolves to the same chain. A refold also inherits its design's `C_CRD` and
  `SA_CRDSRC` masks, which an oracle's plain output structure does not carry, so metrics aligned on them are
  scored rather than dropped.

## [0.27.1] - 2026-11-07

### Fixed
- **OpenDDE and ESMFold2 no longer hang Wormhole chips.** On Wormhole, OpenDDE (normal and `--fast`) and ESMFold2
  `--fast` ran the trunk's matmuls at HiFi2. Under sustained load one core of such a matmul could stall and the chip
  stopped answering: on two JapanFold Galaxies this hit about 8-11 % of OpenDDE antibody-antigen targets. The
  Wormhole trunk runs at HiFi3 again, the fidelity it used before 0.21.0; Blackhole is unchanged. HiFi3 is the more
  precise setting and costs OpenDDE about 2 % at 608 tokens on Wormhole.

## [0.27.0] - 2026-11-06

### Added
- **Mol-1 on the benchmarks page.** 49.6 s per 512-residue fold (20 recycles, 200 sampling steps) on one Blackhole
  p150a, against 18.0 s on a B200, 24.0 s on an H200 and 50.1 s on an A100, each NVIDIA card on Mol-1's fastest shipped
  option. A Galaxy Blackhole delivers 5.1x a DGX B200's folds per dollar of purchase price.
- **RFD4-Proteina on the benchmarks page.** 3.74 s per design on one Blackhole p150a at batch 40, against 1.12 s on
  a B200, 1.48 s on an H200 and 3.50 s on an A100, each NVIDIA card at its own best batch. A Galaxy Blackhole
  delivers 4.2x a DGX B200's designs per dollar of purchase price.
- **Mol-1 (`--model mol1`).** Molence Bio's Protenix-derived structure model folds protein, DNA, RNA, ligand and ion
  complexes on the Protenix engine. It reads upstream's job-list JSON unchanged, writes upstream's per-seed output
  layout with its summary and full-data confidence files, and defaults to upstream's 20 recycles, 200 steps and 5
  samples. For Protenix and Mol-1 job JSON, `--use_seeds_in_json` runs every seed in a job's
  `modelSeeds` instead of `--seed`, one result per seed. The weights download on first use; Molence has not stated a
  licence for them yet. On a Wormhole Galaxy chip it takes up to 1024 tokens and refuses larger inputs before
  opening a device. See `docs/mol1.md`.
- Mol-1's mmCIF now carries upstream's `_entry`, `_chem_comp`, `_entity`, `_entity_poly`, `_entity_poly_seq` and
  `_struct_conn` and groups the copies of one input entry into one entity, as Mol-1's does. DockQ v2 read no
  interface of the old atom_site-only file.
- **`tt-bio json`** turns PDB and mmCIF structures into Protenix / Mol-1 job JSON with Mol-1's own converter
  (`mol json`), so the output is identical to upstream's. `--altloc` picks the alternate location, `--assembly_id`
  expands to a biological assembly and `--include_discont_poly_poly_bonds` keeps bonds between non-consecutive polymer
  residues (disulfides, cyclic peptides), as upstream's options of the same names do. The first run downloads the
  Chemical Component Dictionary.
- **`tt-bio prep`** searches the MSAs of a Protenix / Mol-1 job JSON or a FASTA ahead of the fold and writes them
  where upstream's `mol msa` does, so a prepared job folds without searching. With `--use_template` and
  `--use_rna_msa` it also runs upstream's template and RNA MSA searches, which is `mol prep`. Needs no device.
- **Failed inputs get a report.** Every input `predict` could not fold or refused now leaves `ERR/<name>.txt` beside
  `results.json` with the reason, as Protenix and Mol-1 do. The exit status is unchanged.
- **`--checkpoint` works for Protenix-v1, Protenix-v2 and Mol-1**, and the shipped checkpoint it replaces is no longer
  downloaded (OpenFold3 and OpenBind-0 too).

### Fixed
- `tt-bio predict --use_template` on Protenix/Mol-1 job JSON refuses up front when `.a3m`/`.hhr` template hits
  need `kalign` and none is on PATH, instead of failing each job once a worker reaches it.
- Mol-1 accepts every ligand and modification CCD code in its own Chemical Component Dictionary. A code newer than
  the shared CCD library (A1A5U, YKX, A1EKL and about 6,100 others) used to be refused as unknown; upstream folds it.
  Mol-1's CCD table is rebuilt once on the next run (its pickle downloads again, 150 MB). Other models are unchanged.
- `tt-bio preflight mol1` no longer reports Mol-1 ready on a machine without the CCD molecule library it folds with.

### Changed
- **RoseTTAFold3 featurizes faster, with identical features.** Reference conformers come from
  worker processes that stay up between inputs, and each residue type is converted once instead of once per residue.
  A 512-residue RF3 input featurizes in 1.32 s instead of 1.96 s on a Wormhole Galaxy host, which comes straight off
  every fold on Wormhole and Blackhole.
- **ESMFold2 on Blackhole runs the MSA outer product's output projection on the shared pair-projection path.** A
  748-residue fold with a deep MSA on a p150a drops about 0.7 s in both modes (36.04 -> 35.36 s normal, 34.09 -> 33.36 s
  --fast), and the 512-residue page fold about 0.3 s. Graded over 44 paired folds per mode: normal CA-lDDT -0.0005
  [-0.0042, +0.0037], --fast +0.0024 [+0.0001, +0.0057]. Wormhole is unchanged.
- **ESMFold2 and ESMFold2-Fast send a smaller language-model dropout mask for lengths off the 16-residue grid.** The
  mask now crosses to the device bit-packed at every length (at 748 residues 18 MB a loop instead of 286 MB). A
  748-residue fold on a Blackhole p150a drops about 0.5 s (ESMFold2 normal 0.47 s, ESMFold2-Fast normal 0.57 s).
  Off-grid lengths draw a different dropout mask, so their structures change at the seed level: graded over 44 paired
  folds in normal mode, accuracy and docking success unchanged. Lengths on the grid are unchanged.
- **ESMFold2 folds with deep MSAs run faster.** When the MSA is deeper than 1024 rows, ESMFold2 re-encodes it every
  recycle, and those encoder transitions now run on the same fused kernel as the trunk's. A 748-residue complex with a
  4096-row MSA drops about 7 s on Blackhole `--fast` (40.9 -> 33.9 s); a 512-residue fold with the same MSA drops about
  3.5 s on a Wormhole chip, normal mode (36.9 -> 33.3 s), and 2.9 s with `--fast`. Blackhole normal mode is unchanged.
- **ESMFold2 and ESMFold2-Fast normal mode on Wormhole build the pair representation on the device.** A 512-residue
  fold drops about 1 s (ESMFold2 24.6 -> 23.5 s, ESMFold2-Fast 14.7 -> 13.7 s); `--fast` already did this.
  Structures stay within the accuracy bar for both changes.

### Added
- **`tt-bio predict jobs.json --use_template` and `--use_rna_msa` search what the JSON leaves out, as Mol-1 does.** A
  protein chain with an MSA directory but no `templatesPath` gets hmmsearch hits against the PDB seqres database, an RNA
  chain without `unpairedMsaPath` an nhmmer MSA. The binaries and databases take upstream's option names.
- **`--model mol1` writes the C-terminal O/OXT the way Mol-1 does**: the oxygen nearer C stays, OXT becomes its mirror
  across the C-CA axis. Other models keep the gated OpenDDE rebuild.

## [0.26.1] - 2026-10-29

### Fixed
- **ESMFold2 no longer runs out of device memory on a worker that has folded many different inputs.** A worker keeps
  its chip open across jobs, and the compiled programs for every input shape it has folded stay in device memory.
  After about ten hours of mixed lengths a Wormhole chip had too little room left for a 722-residue fold, and JapanFold
  failed up to 65 % of such tasks with "Ran out of device memory". A fold that is refused memory while programs are
  cached now drops them and runs again; folds that fit are unchanged. Seen on JapanFold with 0.25.0 and 0.26.0.

## [0.26.0] - 2026-10-29

### Changed
- **ESMFold2 and ESMFold2-Fast normal mode on Wormhole run the token attention as one fused program.** A 512-residue
  fold on a Wormhole Galaxy chip drops about 0.85 s (ESMFold2 25.9 -> 25.0 s, ESMFold2-Fast 16.0 -> 15.1 s). Structures
  change at the precision level: graded over 44 paired folds per model in normal mode, accuracy and docking success
  unchanged. Blackhole and `--fast` already ran it.
- **BoltzGen normal mode on Wormhole conditions its diffusion steps ahead of time.** A 514-token design on a
  Galaxy chip at 1000 MHz drops from 43.3 to 40.9 s. Designs change at the precision level: graded over 64 paired
  designs, design pTM, ipTM and complex pLDDT unchanged within the seed-to-seed spread.

## [0.25.0] - 2026-10-28

### Changed
- **BoltzGen's token diffusion transformer does less attention work.** In normal mode its pair bias was padded to
  768 tokens for a 544-token design; it now pads to 576, and on Blackhole the attention runs as one fused program
  in both modes. A 514-token design drops about 1.2 s on a Wormhole Galaxy chip (46 -> 45 s) and on a Blackhole
  chip about 2 s in normal mode (22.9 -> 21 s) and 1.5 s with `--fast`. Designs change at the precision level:
  graded over 64 paired designs per arch in normal mode and 32 with `--fast`, confidence metrics and filter pass
  counts unchanged. Other models keep their padding.
- **BoltzGen normal mode on Blackhole replays the diffusion step from a device trace by default.** Output is
  identical, the 1831-residue size ceiling holds, and with the triangle-multiplication change above a 514-token
  design on a p300 chip drops from 25.2 to 23.0 s. `--no_diffusion_trace` restores the eager step. `--fast` replays it too, and
  computes each step's conditioning inside the trace instead of several steps ahead: a 514-token fast design on a
  p300 chip drops from 32.4 to 23.3 s on a host-bound machine.

## [0.24.0] - 2026-10-27

### Changed
- **RoseTTAFold3 on Wormhole runs the fast triangle and transition kernels in normal mode.** A 512-residue fold
  on a Galaxy chip drops from 55.2 to 38.1 s. Structures change at the precision level: over 66 paired folds the
  top pose moves 0.23 A median, against 3.0 A between two seeds, with docking success unchanged. `--fast` on
  Wormhole takes the same kernels: 48.1 to 36.1 s, top pose 0.23 A median over 44 paired folds.
- **RoseTTAFold3 on Blackhole runs the same trunk kernels, normal and `--fast`.** A 512-residue fold on a p150a
  drops from 27.5 to 22.2 s in normal mode. The top pose moves 0.21 A median in normal mode and 0.25 A in `--fast`,
  against 2.5 A between two seeds, with docking success unchanged.
- **A paired MSA search against a local database reuses chains it has searched before.** Folding one
  target against many binders used to search the target again for every complex; now only the new
  chains are searched, so a repeat target's paired search drops from ~40 s to 2-12 s. A complex with
  no cached chain is also about 2x faster. The alignments are byte-identical to `colabfold_search`'s
  (graded with `scripts/paired_msa_by_chain_check.py`); this applies to colabfold 1.6.3, and any
  other release runs the search as before.
- **ESMFold2 and ESMFold2-Fast replay the diffusion step from a device trace by default.** Short
  chains fold up to 1.6x faster (64 residues on Blackhole, ESMFold2-Fast `--fast`: 2.03 -> 1.25 s)
  with identical output; at 512 residues the gain is 0 to 0.5 s. `TT_BIO_ESMFOLD2_DIFFUSION_TRACE=0`
  restores the eager step.
- **BoltzGen `--fast` on Wormhole runs the faster triangle-multiplication and transition kernels.** A 514-token
  design on a Galaxy chip drops from about 50 to 42 s. Designs change at the precision level; graded over 32
  designs against normal mode, every confidence metric stays within 0.03 and the filter passes the same number.
- **BoltzGen `--fast` on Blackhole runs the same faster triangle-multiplication kernels.** A 514-token design on
  a p300 chip drops from 23.9 to 20.7 s. Graded the same way as Wormhole `--fast`: over 32 designs against normal
  mode, every confidence metric stays within 0.01 and the filter passes the same number.
- **BoltzGen normal mode on Wormhole runs the weight-stationary transition and fused triangle-attention LayerNorm.**
  A 514-token design on a Galaxy chip drops from 55.8 to 53.3 s. Over 32 designs graded against the previous normal
  mode, every confidence metric stays within 0.01 and the filter passes the same number.
- **BoltzGen normal mode runs the faster triangle-multiplication kernels on both Wormhole and Blackhole.** A
  514-token design on a Galaxy chip drops from 51.6 to 45.6 s. Designs change at the precision level; over 64
  designs graded against the previous normal mode, every confidence metric stays within 0.03 and the filter passes
  the same number on both archs.
- **BoltzGen normal mode on Blackhole replays the diffusion step from a device trace by default.** Output is
  identical, the 1831-residue size ceiling holds, and with the triangle-multiplication change above a 514-token
  design on a p300 chip drops from 25.2 to 23.0 s. `--no_diffusion_trace` restores the eager step. Fast mode keeps
  the eager step: its per-step conditioning is computed ahead, which the captured step cannot replay.

## [0.23.0] - 2026-10-26

### Added
- **RFD4 evidence proves what it used to assume.** A fair cell now counts the trunk passes and
  trunk-block forwards that actually ran (`DesignEngine.counted`) and fails if the count is not the
  recipe's, instead of deriving the number from the schedule; every evidence line carries a sha256 of
  each design's decoded output, so a cell can be rerun and checked. The quality grade gained a second,
  paired leg (exact sign test on a frozen holdout, equivalence returning INCONCLUSIVE by design) beside
  the existing KS leg, and re-derives every headline number from the CIF it claims to come from,
  rejecting an arm whose numbers disagree with its artifacts, that counts a design twice, or whose
  source commit is not on main. Method credit: Magnus Bauer (see NOTICE #13).
- **`tt-bio evaluate --model rfd4` writes `aggregated_metrics.csv`** beside the per-example CSV:
  per-dataset medians or means as upstream configures them, `frac_under_1/1.5/2` on `min_ipae_coi`
  and per-target solve rates. Credit: Magnus Bauer (see NOTICE #13).
### Fixed
- **An RFD4 beam no longer keeps survivors by arrival order when a metric is NaN or infinite.** Such
  a candidate is now invalid, ranks last and says which metric and value made it so; a non-numeric
  metric no longer crashes the search. Rewards rank as float32, as upstream does, so values equal at
  float32 tie and the earlier candidate wins. Credit: Magnus Bauer (see NOTICE #14).
- **RFD4 refuses a checkpoint with a missing or unused weight.** The host-side heads loaded without
  a key check, so a renamed or absent weight kept its initial value and designs came out plausible
  but wrong. Credit: Magnus Bauer (see NOTICE #14).

## [0.22.0] - 2026-10-25

### Added
- **RFD4-Proteina (`tt-bio design --model rfd4`).** Binders, motif scaffolds, enzymes around a
  ligand, antibody and nanobody CDRs and unconditional monomers, designed through a latent flow at
  the shipped `thinking_medium` budget (60 steps, 180 trunk passes). Input is a design YAML with
  contig strings and conditioning blocks, the grammar `rfd3` uses; each design is a CIF in the
  input's frame. `--nsteps` changes the integration steps (a different model, not a faster one),
  `--annotated_cif` designs from an annotated CIF instead of a spec, and `--no_validate` skips the
  per-structure checks when building a large spec. A 128-token binder design takes 13.2 s on one
  Blackhole p300 chip at 1350 MHz. See [rfd4-design](docs/rfd4-design.md).
- **RFD4-Proteina designs from Python in one call.** `tt_bio.rfd4.design(spec, out_dir, ...)` takes a
  design spec to annotated-CIF designs with the same arguments and defaults as `tt-bio design --model
  rfd4`, which now runs that same call. `rfd4.DesignEngine.from_pretrained()` keeps the weights on the
  card across a sweep. See [rfd4-design](docs/rfd4-design.md).
- **RFD4 designs fan across the fleet.** `tt-bio design --model rfd4 --controller URL` makes one job
  per design, each carrying the input the submitting host prepared, and writes a `metrics.json`
  with every design that landed. See [rfd4-design](docs/rfd4-design.md).
- **RFD4 loads a LoRA fine-tune.** `rfd4.DesignEngine(adapter=...)` merges a PEFT adapter directory
  into the weights at load, so it costs nothing per design. Merging the released bundle's own
  adapter onto its own base reproduces NVIDIA's merged checkpoint to 3e-08. `--lora DIR` on the
  CLI; local runs only, and asking for it with `--controller` says so.
- **`--backend` on `--model rfd4`.** `native` runs the model; `bioir` is declined with the reason
  (it is NVIDIA BioNeMo-IR, CUDA-only) instead of being ignored.
- **`--recipe` picks RFD4's thinking budget.** Upstream runs each design family at its own recycle
  schedule, and only the released `thinking_medium` was reachable from the CLI; all twelve are now.
  An unknown name is refused before a spec is built or a device is opened.
- **An RFD4 design can be watched, steered and scored against off-targets.** `tt-bio design
  --model rfd4 --save_trajectory_every N` writes every Nth step as `<design>_trajectory.cif`,
  CA only, one model per saved step. At the API level `engine.design` takes per-replicate
  sampling transforms (`tt_bio.rfd4.replicates`, so a batch covers a target's surface rather
  than repeating one patch of it) and metric gradient guidance (`tt_bio.rfd4.guidance`), and
  `tt_bio.rfd4.pre_oracle` folds one design against listed off-targets with the variants' scores
  namespaced apart. Upstream's classifier-free guidance weight and its dependency-bound
  evaluate metrics (tmol, PyRosetta, Foldseek) are refused by name with the reason, instead of
  being silently ignored. See [rfd4-steering](docs/rfd4-steering.md).
- **An RFD4 run can start from a structure instead of noise.** `tt-bio design --model rfd4`
  takes `--partial` (re-noise the input part-way and run that fraction of the schedule, upstream's
  antibody refinement is 0.42), `--partial_t_backbone` and `--partial_t_latent` for explicit
  corruption times, `--couple_partial_t` to derive the time you did not give, and
  `--inverse_folding` to hold the backbone and design only the sequence. `--tsr_k` sets the
  sequence temperature, which is what inverse folding is tuned with. Upstream's mutual exclusions
  are enforced and these are local runs, refused with `--controller`. See
  [rfd4-steering](docs/rfd4-steering.md).
- **`tt-bio evaluate --model rfd4` scores designs you already have, with no device.** It writes
  upstream's `per_example_metrics.csv`, same column names and rounding. `--metrics_tags` picks the
  metrics, `--task_csv` maps each structure to a task, and `--job_id` with `--gen_njobs` splits the
  inputs into shards. See [rfd4-evaluate](docs/rfd4-evaluate.md).

## [0.21.1] - 2026-10-23

### Fixed
- **A job that hangs its worker no longer walks the whole fleet.** If two workers in turn stop heartbeating
  on the same job, the controller fails it with an error saying so instead of handing it to a third
  chip, which the same input would hang too. One dead chip is still retried. `tt-bio controller
  --max-leases` changes the limit (default 2). See [multi-host](docs/multi-host.md).

## [0.21.0] - 2026-10-21

### Fixed
- **Chain ids.** A repeated chain id is refused on every model instead of folding two chains as one.
  OpenFold3 and OpenBind-0 accept ids longer than four characters (they crashed in MSA
  featurization). ESMFold-2 keeps ids longer than 16 characters in mmCIF instead of truncating them.
  RF3, OpenFold3 and OpenBind-0 write `--output_format pdb` with a multi-character id, relabelled with
  a `REMARK 999` like the other models, instead of failing after the fold. RF3 refuses whitespace in
  an id before it starts, and AF2-IG refuses the same chain as target and binder.

### Changed
- **A local-database MSA search for a complex runs its unpaired and paired searches at the same time.**
  On a 64-core host a new two-chain OpenDDE input reaches its first fold about 10 s sooner (22.4 s to
  12.8 s of search), with byte-identical alignments. Applies to OpenDDE, Protenix, ESMFold-2 and OpenBind-0.

## [0.20.1] - 2026-10-20

### Fixed
- **Boltz-2 on Wormhole no longer hangs on some protein lengths.** Every fold of exactly 584 or 644
  residues stalled while reading the confidence heads back from the chip and never finished; 583, 585,
  642 and 645 folded. The confidence result is now read whole and cut on the host, as on Blackhole,
  which costs about 15 ms at 512 tokens. Blackhole is unchanged.

## [0.20.0] - 2026-10-18

### Changed
- **OpenFold3 and OpenBind-0 `--fast` run the diffusion transformer's linears at a lower math fidelity on
  Wormhole.** A 512-residue fast fold on a Galaxy chip at 1000 MHz takes 0.16 s (OpenFold3) and 0.28 s
  (OpenBind-0) less; CA-lDDT and docking success are unchanged on 11 complexes. Blackhole is unchanged.

## [0.19.0] - 2026-10-17

### Changed
- **Nesso-1's normal mode runs the fused triangle kernels** (triangle multiplication, including the
  256-token crops, the triangle attention tail and the fused pair transition). A 532-token forward on a
  Wormhole chip at 1000 MHz takes 7.1-7.2 s instead of 9.8-10.3 s. Graded on four DAVIS targets (30
  ligands each): the 90th-percentile prediction change stays under the reseeded floor on every target.
  `TT_BIO_LEVERS=none` restores the previous path.
- **`--fast` runs the pair transition as one weight-stationary kernel on Boltz-2,
  RFdiffusion3, OpenDDE and Protenix.** The kernel keeps its weights on chip and never writes the hidden
  activations out; the c_z 128 transition takes 2.2 ms instead of 4.1 ms on Blackhole. A 685-residue
  RFdiffusion3 fast design drops from 61.3 to 56.3 s on a p150a at 1350 MHz and from 114.7 to 100.1 s on
  a Wormhole chip at 1000 MHz. Boltz-2, OpenDDE and Protenix-v2 pass the fast accuracy bar on both architectures; a
  512-token Protenix-v2 fast fold on a Wormhole chip saves 2.8 s. OpenFold3 and ESMFold2 keep their
  previous fast path until their own grades read.

## [0.16.1] - 2026-10-14

Fixes wrong ESMC-300M/600M embeddings, again. Upgrade if you embed with ESMC.

### Fixed
- **ESMC embeddings could be wrong after the model had traced two sequence lengths.** 0.16.0 was cut from a
  tree that predates the 0.15.2 fix and shipped the defect again. ESMC-300M and ESMC-600M capture a device
  trace the second time they see a padded sequence length and replay it after that. With more than one trace
  alive, replaying one could overwrite the buffers of another, and the next replay of that length returned
  wrong embeddings without an error. It needs a process that embeds sequences of at least two padded
  lengths, each at least twice: a `tt-bio embed` batch with repeated lengths, or a long-running
  `tt-bio serve` worker. The model now keeps one trace at a time. Affected: 0.6.1 through 0.15.1 and 0.16.0;
  0.15.2 is not. ESMC-6B, SaProt and the ESMFold2 language model are not traced this way.

## [0.16.0] - 2026-10-13

### Changed
- **BoltzGen's normal mode runs the shared normal lever set** (HiFi3 trunk matmuls, fused triangle
  multiplication and attention tails, fused diffusion attention). A 512-aa design on a Wormhole chip at
  1000 MHz takes 58.0 s instead of 61.2 s. Graded on 64 designs over 8 seeds against the exact path: filter
  pass 64 of 64 and every confidence change inside its 95 % interval. `TT_BIO_LEVERS=none` restores it.
- **BoltzGen builds its diffusion conditioning on the chip.** The pair track's conditioning and bias stacks
  run on the card as in Boltz-2 (`TT_BIO_DEVICE_CONDITIONING`, `TT_BIO_FUSE_BIAS_STACKS`), and the token
  distance features are computed once per target instead of once per design. On a Wormhole chip at 1000 MHz
  the fused stacks save about 5 % of a 512-aa design and the device conditioning about 8 % (measured one at a
  time); on a Blackhole p150a both are inside the run-to-run spread. Designs change at a fixed seed; over 64 designs on 8 seeds the
  filter pass rate and every confidence metric are unchanged within their 95 % intervals.
- **BoltzGen `--fast` swaps one attention kernel and lowers the precision of two conditioning matmuls.** At 544
  tokens the stock attention on the padded sequence beats the per-head kernel, and the hoisted conditioning
  matmuls run at HiFi2. A Wormhole design in `--fast` takes 60.4 s instead of 66.3 s at 1000 MHz. Graded on
  56 designs over 7 seeds: filter pass 56 of 56 and every confidence change inside its 95 % interval.
- **OpenFold3 and OpenBind-0 `--fast` are faster on Wormhole.** The triangle multiplication's input and output
  each run as one kernel, as they already do on Blackhole. On a Galaxy chip at 1000 MHz the median fold of the
  11-complex benchmark set drops from 77 to 72 s (OpenFold3) and from 104 to 90 s (OpenBind-0); the fast-mode
  accuracy grade passes.
- **OpenFold3 and OpenBind-0 compute PAE and PDE on the chip.** The confidence heads reduce each 64-bin
  distribution to its expected value on the card, so the full logits no longer travel to the host. About 0.3 s
  less per sample on a Blackhole p150a at 1350 MHz. Structures are unchanged; ipTM moves by about 0.002 on
  average, inside the confidence tolerance.
- **Protenix-v2 spends less time waiting on the host between recycling cycles.** The alignment goes to the
  chip once per fold and each cycle picks its rows there, so the host no longer cuts and uploads them every cycle.
  On the 730-token fold this saves about 6 s in normal mode and 5 s in `--fast` on Wormhole (1000 MHz), and
  4 s and 3 s on Blackhole p150a (1350 MHz). The rows and every value computed from them are unchanged. On
  Wormhole the extra 0.5 GB of device memory can make a long-running process switch a deep alignment to its
  streamed path a fold sooner than before, which changes that fold's output within seed-to-seed variation.
- **AF2-IG is up to 2.5x faster.** Three changes. With an MSA of 8 rows or fewer the outer product mean no longer
  builds the full outer product (`TT_BIO_OPM_SMALL_DEPTH=0` restores it; any single-sequence fold takes this path).
  Triangle attention runs on the fused attention kernel from 128 tokens up. Residual adds run as one kernel, with
  identical output. Per complex at 195 tokens on a Wormhole Galaxy chip at 1000 MHz: 6.41 s instead of 16.16 s.
  On a p150a at 1350 MHz the outer product change alone takes it from 5.63 s to 4.54 s. Against the previous
  release, structures move by 0.05 to 0.20 A and ipTM by at most 0.0007.
- **RFdiffusion3 designs take about 30 % less time, and `--fast` now exists for it.** On a Blackhole p150a at
  1350 MHz a 685-residue design (200 steps) takes 76.1 s instead of 106.8 s before the DiT attention change
  below; the attention-index overlap, fused atom attention, sigmoid fold and a step that stays on the card did
  that. The token transformer's attention is now one fused kernel too (72.7 to 61.4 s on a p300c). `--fast`
  adds 8-bit pair-transition activations and a collapsed pair projection, about 13 % more. Every change was
  graded on Blackhole and Wormhole over four seeds at 685 and 418 residues: designs move within seed-to-seed
  variation and design quality matches the exact chain.
- **Protenix-v1 and Protenix-v2 replay the diffusion step from a device trace on Blackhole by default**,
  with identical output. On a p150a at 1350 MHz the 512-token single-sample fold takes 1.0 s less in normal
  mode and 1.0-1.4 s less in `--fast` (Protenix-v2 35.1-35.4 s instead of 36.2-36.3 s fast). `--no_trace`
  turns it off; Wormhole keeps it opt-in with `--trace`.
- **Boltz-2 replays its diffusion DiT step from a device trace on Blackhole by default**, with identical output.
  On a p150a at 1350 MHz the 512-token single-sample `--fast` fold takes about 0.3 s less (14.5 s instead of
  14.85 s). `--no_diffusion_trace` turns it off; Wormhole keeps it opt-in with `--diffusion_trace`.
- **OpenFold3 and OpenBind-0 replay the diffusion step from a device trace**, with identical output. On a
  Blackhole p150a at 1350 MHz the 512-aa fold takes 15.1 to 15.8 s instead of 17.8 to 18.9 s. If the trace
  cannot be captured the fold runs the old step-by-step path; `OF3_DIFFUSION_TRACE=0` forces it.
- **BindCraft 2 runs its fused gradient kernels on Wormhole too**: 7.20 s per design iteration instead of
  9.33 s at 1000 MHz, graded on 12 seeds (11 accepted designs against 6).
- **RoseTTAFold3 and BoltzGen `--fast` are no longer slower than normal mode.** The old block-fp8 path is gone
  for both. BoltzGen `--fast` runs the shared lower-precision set (39.3 s per design at 512 aa on a Blackhole p150a,
  against 43.9 s in normal mode and 44.5 s on the old path; no confidence metric drops by more than 0.01 over 8
  same-seed designs). RoseTTAFold3 `--fast` runs a graded lower-precision set (0.30 A median top-pose change over 40 paired
  folds) and takes 35.8 s instead of 46.8 s, against 37.6 s in normal mode.
- **BoltzGen's diffusion attention no longer pays ttnn's internal padding** when the sequence does not split into
  256-token chunks (a 512-aa page design runs at 544 tokens). The attention bias is padded once per design and the
  op runs 4.5x faster per call, with identical designs at a fixed seed; on a Wormhole chip a design takes 66 s
  instead of 73 s. Normal mode only, where Boltz-2 takes the same path at such lengths; `--fast` keeps its own
  attention kernel unchanged.
- **RoseTTAFold3 replays its denoising step from a captured device trace**, with identical output. The 49 steps of a
  512-aa fold take 1.6 s instead of 3.6 s and the fold 28.0 s instead of 30.1 s on a Blackhole p150a at 1350 MHz.
  `TT_BIO_RF3_DIFFUSION_TRACE=0` runs the steps eagerly.
- **RoseTTAFold3 featurizes a 512-aa input in 6 s instead of 21 s**, with identical output. Reference conformers
  are generated concurrently in a small helper process instead of one fork of the serving process per residue
  type. The normal-mode fold takes 29.6 s instead of 45.8 s on a Blackhole p150a at 1350 MHz; `--fast` uses the
  same featurizer.
### Fixed
- **Protenix-v2 on Wormhole returns the same structure for an input however many folds the process has run.**
  From about the fourth fold in one process the outer product mean could fall back to a narrowed path and
  return structures up to 20 A away from a fresh run. It now splits its work by size up front, which gives
  identical values. OpenFold3 and Boltz-2 output is unchanged.
- **A device open that never returns no longer blocks the host.** A chip left dirty by a killed process used to
  hang every later open on the machine; the process now exits after 10 minutes with a stack dump. Reset that chip.

## [0.15.2] - 2026-10-13

Fixes wrong ESMC-300M/600M embeddings. Upgrade if you embed with ESMC.

### Fixed
- **ESMC embeddings could be wrong after the model had traced two sequence lengths.** ESMC-300M and
  ESMC-600M capture a device trace the second time they see a padded sequence length and replay it after
  that. With more than one trace alive, replaying one could overwrite the buffers of another, and the next
  replay of that length returned wrong embeddings without an error (relative L2 error 1.6 against the
  untraced forward on a 300-residue sequence after a 544-residue one). It needs a process that embeds
  sequences of at least two padded lengths, each at least twice: a `tt-bio embed` batch with repeated
  lengths, or a long-running `tt-bio serve` worker. The model now keeps one trace at a time, so a length
  change costs a new capture. Releases 0.6.1 through 0.15.1 carry the defect. ESMC-6B, SaProt and the
  ESMFold2 language model are not traced this way and are not affected.

## [0.15.1] - 2026-10-12

Protenix-v2 is 2.2x faster on Wormhole than 0.13.1, OpenFold3 2.7x and Boltz-2 1.3x faster than 0.14.0, and
OpenDDE gains constraint guidance. There is no 0.15.0; it was superseded before it was cut.

### Changed
- **Protenix-v2 is 2.2x faster on Wormhole** than 0.13.1, up from 1.6x in 0.14.0. A warm 730-token fold
  (deep MSA, 5 samples, 10 recycles) takes 233 s on a Galaxy chip at 1000 MHz, against 307 s in 0.14.0 and
  501 s in 0.13.1, and 121 s on a Blackhole p150a at 1350 MHz. Structures stay inside seed-to-seed variation
  (11 complexes, median same-seed top-pose deviation 0.58 A on Wormhole and 0.55 A on Blackhole, against 0.75 A
  between two seeds of the reference path). `--fast`: 178 s on Wormhole, 99 s on Blackhole.
  [`docs/tuning-flags.md`](docs/tuning-flags.md#tt_bio_levers).
- **OpenFold3 is 2.7x faster on Wormhole.** The 730-token fold takes 117 s on a Galaxy chip at 1000 MHz,
  against 317 s in 0.14.0, with structures inside seed-to-seed variation (11 complexes x 4 seeds).
  `--fast` now runs the same configuration as normal mode; the old fast set was slower (431 s).
- **Boltz-2 is 1.3x faster on Wormhole and 1.4x on Blackhole.** The 730-token fold takes 132 s on a Galaxy
  chip at 1000 MHz (172 s before) and 69 s on a Blackhole p150a at 1350 MHz (98 s before). `--fast` takes
  123 s and 64 s. Normal-mode coordinates for a given seed change: on 11 complexes the median top-pose
  deviation is 0.90 A, against 1.78 A between two seeds, and docking success is unchanged.
  `TT_BIO_LEVERS=none` restores the previous path. (This entry first read "structures are unchanged";
  that was wrong, see [#23](https://github.com/moritztng/tt-bio/issues/23).)
- **Triangle multiplication's gate sigmoid is a polynomial inside the fused kernels**, max error 3e-4. On
  Wormhole at 1000 MHz the 730-token Protenix-v2 fold spends 1.3 s less on the device in normal mode and 4.0 s
  less in `--fast`. Protenix-v2 passes the accuracy grade on Wormhole and Blackhole in both modes. This change
  leaves Boltz-2 normal output unchanged; Boltz-2 `--fast` moves within seed-to-seed variation. OpenFold3 and OpenDDE are unchanged.
- **Protenix-v2 `--fast` keeps the sharded Transition and the fused SwiGLU kernel**, about 8 s on the 730-token
  fold on Wormhole. They had been taken out because fast folds at 1536 tokens collapsed; the cause was a
  program-cache collision between two ttnn slices, which the Transition now avoids. Fast folds at 1536 tokens
  score like reference ones again.
- **Protenix-v2 `--fast` diffusion attention reads its pair bias once per head instead of once per sample.**
  The 730-token fold is about 1.3 s faster on Wormhole and 0.9 s on Blackhole. Fast outputs for a given
  seed change and stay inside seed-to-seed variation; normal mode is unchanged.
- **OpenDDE seeds now give different trunks, as upstream's do.** Each recycling cycle reads its own 1280
  random alignment rows and every reference conformer is centred and turned by a seeded rotation, both
  drawn from the seed. Before, every seed of a target shared one trunk, so five seeds were one trunk with
  five noise draws. Outputs for a given seed change; candidate diversity across seeds now matches upstream.
- **Protenix-v2 draws its alignment rows per recycling cycle, as upstream v2.0.0 does**, in normal and
  `--fast` mode: each cycle reads a random number of random rows, seeded from the fold seed. Before, every
  cycle read the whole alignment. Outputs for a given seed change and stay inside seed-to-seed variation;
  deep alignments fold up to 25 % faster on Wormhole (a 9,947-row target: 556 to 419 s).
  Confidence on homo-oligomers can read 0.01 to 0.05 pLDDT lower, as upstream's does; structures are unchanged
  within the accuracy bar.

### Added
- **OpenDDE constraint guidance** (upstream 1.2.0 Test-Time Structure-Space Search). A `constraint:`
  block with contact pairs or an epitope, plus `--use_tfg_guidance`, moves the antibody as a rigid body
  during sampling (refine, search, refine) and applies OpenDDE's physics restraints. Output matches
  upstream's dense functions exactly on the tested complexes. `--trunk_cache DIR` reuses the trunk
  across inputs that differ only in their constraint. Without the flag folds are bit-identical to
  before. On 32 held-out antibody-antigen complexes the unguided model gets wrong, top-1 success
  goes from 0.16 to 0.81 with five true contact pairs and to 0.31 with five epitope residues (upstream reports
  0.78 and 0.33). Guided folds run the diffusion module in fp32, also under `--fast`, as upstream does: in
  bf16 guidance compressed the movable chains in 9 of 90 samples against upstream's 1 of 90, in fp32 2 of 90.
  A guided fold therefore takes longer than an unguided one.
  `examples/tfg/` carries upstream's four cases (Fv, VHH, two Fabs) in contact, pocket and unconstrained form.
  [`docs/constraint-guidance.md`](docs/constraint-guidance.md).
- protenix-v2 and opendde rebuild a C-terminal OXT that the diffusion left on C or O, or detached,
  from the CCD ideal geometry before writing (upstream OpenDDE 6685cef).

### Fixed
- A cold fold whose outer-product-mean call ran short of device memory retried from an operand it had
  already freed and could collapse the structure (Protenix-v2 9DBP pLDDT 0.94 to 0.67). Warm folds were
  not affected. Present in 0.14.0.
- **ESMFold2 and ESMFold2-Fast are back near their earlier speed.** Since the per-loop LM dropout fix, each of
  the 11 trunk loops re-ran the MSA encoder on the same input and did the injection projection on the host. The
  encoder now runs once per fold and the projection on the device: 30.2 s at 512 residues on a Blackhole p300c
  (was 48.0 s), 182 s on Wormhole (was 221 s); Fast 19.5 s and 57 s. The dropout masks come from a different
  random stream, so a given seed's structure moves slightly (0.11 A CA-RMSD at 512 residues).
- **Ethernet dispatch on Blackhole is on by default only on p150a.** On a p300c board repeated folds under it
  were not identical; set `TT_BIO_BH_ETH_DISPATCH=1` to use it there anyway.
- **OpenDDE at 1536 tokens is back to its old trunk speed** on Wormhole (3:44 per recycle, from about 10 to
  12 minutes). Each recycle's 1280 alignment rows were padded to 2048 before the MSA module; they no longer are.
  Outputs are unchanged.
- **BindCraft 2 applies dropout on the card** (#17), the known issue since 0.13.1. A design stage with
  `design_dropout` on now drops the same updates in the on-card Evoformer, extra-MSA and template stacks
  that BindCraft 2 drops on host JAX, drawn from the same key, so a trajectory takes the same dropout
  path on either. `design_dropout: false` and the `harden` stage are unchanged.

### Known issues
- On Blackhole, `--fast` Protenix-v2 can return non-finite coordinates for one complex in the graded set
  (9W89) when it folds after other large complexes in the same process; normal mode is unaffected.
  0.14.0 has the same issue.
## [0.14.0] - 2026-10-09

Protenix-v2 is 1.6x faster on Wormhole and OpenDDE 1.3x, with structures inside seed-to-seed variation.

### Changed
- **Protenix-v2 is 1.6x faster on Wormhole.** A warm 730-token fold (deep MSA, 5 samples, 10 recycles)
  takes 307 s on a Galaxy chip at 1000 MHz, against 501 s before. A graded set of cheaper numerics is on by
  default; structures stay inside seed-to-seed variation on Wormhole and Blackhole (11 complexes x 4
  seeds, median top-pose deviation 0.38 / 0.32 A against a 0.8 A re-seed). `TT_BIO_LEVERS=none` restores
  the reference numerics. `--fast` now runs a larger graded set: 246 s on the same fold on Wormhole.
  [`docs/tuning-flags.md`](docs/tuning-flags.md#tt_bio_levers).
- **OpenDDE is 1.3x faster on Wormhole**, because it runs Protenix-v2's trunk and inherits those levers.
  A warm 730-token fold (5 samples) takes 594 s on a Galaxy chip at 1000 MHz, against 763 s before; 256 tokens
  103 s against 134 s, 1024 tokens 1161 s against 1286 s. OpenFold3 and Boltz-2 do not run these levers.
- **The MSA module sums pair-weighted averaging's heads in one fp32 accumulator** instead of adding eight
  bf16 head outputs (`TT_BIO_PWA_FUSED_HEADS`). This applies to every model that uses the shared MSA module,
  Boltz-2 included, in both modes. It is closer to a float64 reference (relative error 3.8e-3 against 6.0e-3 at
  Boltz-2's head shape) but not byte-identical, so Boltz-2 coordinates for a given seed change. `TT_BIO_PWA_FUSED_HEADS=0`
  turns it off. (This entry was missing when 0.14.0 shipped, see
  [#23](https://github.com/moritztng/tt-bio/issues/23).)
- Blackhole kernels split DRAM reads larger than 2 KiB, the tt-metal#59622 workaround for a NoC hang
  (`TT_BIO_BH_DRAM_READ_SPLIT`, same bytes).
- Protenix-v2 runs its confidence head on the card by default (`TT_PROTENIX_CONF_DEVICE`, `0` turns it
  off). A warm 730-token fold on Wormhole drops from 384 to 368 s; coordinates are unchanged and
  pLDDT, pTM and ipTM match the host heads to 2e-4. OpenDDE keeps the host heads unless asked.
- **`--diffusion_precision bf16` documentation corrected.** Graded on eleven complexes, bf16 matches
  fp32 on nine, but on two where fp32 misses the interface it picks a different binding mode, once
  right and once a confidently wrong fold that ranks first. The default stays fp32.
  [`docs/protenix-diffusion-precision.md`](docs/protenix-diffusion-precision.md).

### Added
- **OpenDDE constraint guidance** (upstream 1.2.0 Test-Time Structure-Space Search). A `constraint:`
  block with contact pairs or an epitope, plus `--use_tfg_guidance`, moves the antibody as a rigid body
  during sampling (refine, search, refine) and applies OpenDDE's physics restraints. Output matches
  upstream's dense functions exactly on the tested complexes. `--trunk_cache DIR` reuses the trunk
  across inputs that differ only in their constraint. Without the flag folds are bit-identical to
  before. On 32 held-out antibody-antigen complexes the unguided model gets wrong, top-1 success
  goes from 0.16 to 0.81 with five true contact pairs and to 0.31 with five epitope residues (upstream reports
  0.78 and 0.33). Guidance adds 1 to 3 % to a fold on Wormhole and 2 to 3 % on Blackhole, on top of
  the fp32 diffusion guided folds use.
  `examples/tfg/` carries upstream's four cases (Fv, VHH, two Fabs) in contact, pocket and unconstrained form.
  [`docs/constraint-guidance.md`](docs/constraint-guidance.md).
- protenix-v2 and opendde rebuild a C-terminal OXT that the diffusion left on C or O, or detached,
  from the CCD ideal geometry before writing (upstream OpenDDE 6685cef).

### Fixed
- The device confidence path read pair distances from a bf16 expansion that put a 3.8 A neighbour
  anywhere from 0 to 5 A, started every sample's pairformer from the previous sample's output, and
  left the fold's resident tensors on the card for the next fold.

### Known issues
- On Wormhole, a bf16 matmul at HiFi3 with fp32 accumulation whose K block is wider than one tile puts about
  one output element in 10^9 off by exactly 1, 2 or 4. This is in ttnn's default matmul plan, not in TT-Bio's
  levers, and it is far below what a structure grade can see. Reproducer: a [23552, 9984] x [23552, 9984]^T
  product with `torch.manual_seed(2000)` gets elements (6828, 8513) and (23180, 5313) wrong by 2.0 on every
  run and chip.
- On Blackhole, Protenix-v2 `--fast` can return non-finite coordinates for most samples of one complex
  (9W89) when it folds after other large complexes in the same process; the same complex folded alone is
  finite. Normal mode is not affected. A fix is in progress.

## [0.13.1] - 2026-10-08

Fixes for the BindCraft 2 issues reported against 0.12.0. A campaign on a Tenstorrent card scores its
designs correctly again, keeps its device memory flat from one trajectory to the next, says what
filled the card when it does refuse, and exits when it is done.

### Added

- **`--diffusion_precision bf16` for Protenix.** Runs the diffusion module in bf16, about 9 %
  faster per fold on Wormhole with structures inside seed-to-seed variation. The default stays
  `fp32`. [`docs/protenix-diffusion-precision.md`](docs/protenix-diffusion-precision.md).

### Fixed

- **BindCraft 2 validation scores the complex it designed, so it no longer rejects every design
  (#21).** Validation is meant to refold each design on BindCraft 2's own JAX model, but only
  the Evoformer was kept off the card: the extra-MSA stack and the template embedder still ran on
  the card with the design model's weights. Every design came back with `Target_pLDDT` near 0.3
  and `Interface_Residues` equal to the binder length, and nothing passed the filters. Validation
  now runs every stack on the host and returns the same `Target_pLDDT`, `pLDDT`,
  `Interface_Residues`, `Binder_RMSD` and i_pTM as BindCraft 2 alone, so a design passes or fails
  the filters on its own merits. The design loop is unchanged. This was also why on-card
  campaigns accepted fewer designs than host JAX (#17): their redesigns carried the same signature,
  and with this fix an on-card campaign accepted 1 of 3 trajectories where host JAX accepted 0 of 3
  on the same seeds. Three trajectories cannot rank the two, so read that as no measurable gap
  left, not as a lead.
- **Device memory no longer grows across BindCraft 2 trajectories (#18).** With `resident=1`,
  each time the campaign switched design model it left the previous model's pair weights on the
  card, about 60 MB per switch and over a hundred switches per trajectory, so a 352-token campaign
  on a p300c was refused after about four trajectories. Those weights are now released when the
  model is evicted, and held memory stays flat across trajectories: about 1.2 to 1.7 GiB at each
  boundary over an eight-trajectory campaign, depending on which model is resident.
- **A BindCraft 2 out-of-memory refusal says how much of the card the failing trajectory
  allocated.** It used to call everything allocated on the card "held by this fold", and in one
  reported campaign three quarters of that had been held before the trajectory started. A
  campaign now reads the card at each trajectory boundary and the refusal prints both parts; when
  most of it was inherited it points at `resume=true` instead of at the fold's size (#19).
- **A process that used a Tenstorrent card exits on its own, with its own status.** A BindCraft 2
  campaign could finish its work and then exit 139, or hang with SIGTERM ignored after an
  out-of-memory refusal, in teardown after Python was done. tt-bio now ends the process once it
  has closed the card, with the status the program chose, before the C++ destructors of tt-metal
  and XLA run. The stderr filter that tt-bio forked at import is gone; the nanobind leak report it
  dropped is still dropped, and `--debug` (or `TT_BIO_DEBUG_STDERR=1`) shows it (#20).

### Known issues

- **The on-card Evoformer applies no dropout.** BindCraft 2 designs with dropout on
  (`design_dropout`, default true, off for the `harden` stage); when the Evoformer runs on the card
  it runs without dropout in every stage. Host JAX trajectories keep it.

### The release gate itself

Run on qb1 (`tt-quietbox`), a four-card Blackhole p150a box, from a venv holding the built release
wheel with `[tenstorrent,test]`, which resolves the `pyproject.toml` ttnn pin (0.68.0). Every arm
scores the release code: `tt_bio/`, `scripts/` and `pyproject.toml` at 3d3f923ff, identical in the
tagged commit. The arms were split over cards 0, 2 and 3 to
fit in a day, so the host was never idle: load 7 to 28 on 32 cores. Timed folds ran at AICLK
1350 MHz except where noted.

**Implementation parity: PASS.** 44 legs, 39 PASS, 4 GAP, 1 PASS-caveated. The four GAP legs
reproduce the deviation already committed for them.

**Accuracy against ground truth: PASS.** All 21 per-model release-gate arms cleared their floors,
including the L1-budget, batch-position, NESSO-1 and RF3 1024-residue arms.

**UX: PASS.** Every surface cleared progress, parse and results shape.

**BindCraft 2 on a card: PASS.** A campaign on the release code held 1.16 to 1.45 GiB at each of
six trajectory boundaries and exited on its own with status 0. After publishing, the same campaign
run from `pip install tt-bio[tenstorrent]==0.13.1` in a clean environment held 1.41 and 1.21 GiB
after its two trajectories and exited 0.

**On-device test suite: 9281 passed, 3 failed.** Two are abb3 timing records taken before 0.13.0,
re-recorded in this release. The third is the opt-in Protenix device confidence path
(`TT_PROTENIX_CONF_DEVICE`), whose PAE correlation reads 0.9807 against its floor with the same
digits since 0.6.7; the default path computes confidence on the host.

**Capacity: matches the baseline.** 13 pass, 6 skip, and the two refusals are OpenDDE and
OpenDDE-abag at 1536 tokens, above the recorded p150a ceiling of 1024.

**Performance: no change against 0.13.0.** The arm failed 8 of 21 models against the recorded
baselines at load 22.7, so it was settled by pairing 0.13.1 with 0.13.0 on card 0 in interleaved
rounds. Per-round delta against the baseline, 0.13.1 / 0.13.0: OpenFold3 +0.5, +5.3, +16.5 /
-14.9, +3.1, +14.6 %; OpenDDE-abag -20.2, -4.8, +9.1 / -16.5, -3.5, +12.3 %; RF3 -13.2, -1.5,
+0.2 / -7.9, -2.8, +0.2 %; ESMC-300M -2.8, -3.5 / -3.3, +0.2 %; BoltzGen -9.8, +18.0 / +8.1,
+17.3 %; Boltz-2 affinity -54.1, -35.7 / -61.0, -41.5 %. 0.13.1 is inside 0.13.0's round spread on
every model. NESSO-1 ran with the card at 800 MHz in both arms, so its numbers compare the two
releases and nothing else.

**Supported sizes: no change against 0.13.0.** Boltz-2, ESMFold-2, Protenix-v2, OpenFold3 and
RF3 passed the full ladder, 256 to 1536 tokens. OpenBind-0 failed on its first rung only (256
tokens, 37.0 s against 11.4 s recorded) and NESSO-1 read 1.08 to 2.46x slower on every rung,
smallest rungs most, which is what host load does to a dispatch-bound fold; the release changes
no code either model runs. Protenix-v1 at 896 tokens and OpenDDE at 768 timed out in warm-up once
each. Rerun three times per release, interleaved, both folded every time on both: Protenix-v1 in
76, 104, 99 s on 0.13.1 against 71, 97, 65 s on 0.13.0, OpenDDE in 319, 220, 255 s against 233,
216, 234 s. The rungs above those two were not re-measured for either model. No baseline was
re-recorded.

## [0.13.0] - 2026-10-08

Your own objective and your own outputs, on the models tt-bio already ships. BindCraft 2's design
loss takes terms you write, every structure model writes its full confidence matrices, and a fold
can carry an output head of your own.

### Added

- **A BindCraft 2 loss you can change.** `bindcraft2.loss_terms` adds a term of your own,
  reweights or switches off any of BindCraft 2's 37, or replaces what one computes, from ordinary
  Python with the settings file untouched. A term reaches the gradient, the mutation and
  acceptance scoring and `losses.csv` alike, on the card and on BindCraft 2's own JAX trunk.
  `bindcraft2.check_gradient` grades a term against float64 central differences, and a term whose
  gradient is silently zero is refused by name before a campaign spends on it. With no custom term
  the design loop is unchanged. Worked example: `examples/bindcraft2_custom_loss.py`; reference:
  [`docs/bindcraft2.md`](docs/bindcraft2.md#custom-loss).
- **Confidence exports for every structure model.** `--write_pae` now writes `<name>_pae.npz` with
  the full PAE matrix, the PDE matrix and contact probabilities from the model's own distogram,
  plus a JSON sidecar naming each array's shape and units, for Boltz-2, OpenDDE, OpenFold3,
  OpenBind-0, ESMFold-2, RF3, Protenix and AF2-IG. ESMFold-2 and AF2-IG compute a full PAE matrix
  for the first time, and OpenFold3, OpenBind-0, RF3 and AF2-IG report the chain-pair ipTM matrix
  in `results.json`. `--contact_cutoff` sets the contact distance. Protenix has no contact
  probabilities and AF2-IG no PDE, and the sidecar says so.
  [`docs/confidence-outputs.md`](docs/confidence-outputs.md).
- **An extension surface.** `tt-bio predict --head FILE.py:NAME` runs your own output head on a
  Boltz-2 fold (Tenstorrent, CPU or GPU) or an ESMFold-2 fold (Tenstorrent) and writes what it
  returns beside the structure; the structure itself is unchanged. Boltz-2 and ESMFold-2 also expose an optional
  per-step trajectory hook, off by default. [`docs/extending.md`](docs/extending.md) says which
  change to a model takes which route, [`docs/porting-a-model.md`](docs/porting-a-model.md) covers
  a full port, and `examples/custom_head` trains a contact head with its own loss and folds a
  protein it never saw.

### Changed

- **tt-bio no longer downloads the Protenix-v2 weights.** The Protenix code is Apache-2.0, and
  the [Protenix README](https://github.com/bytedance/Protenix)'s general licence section says the
  project, "including both code and model parameters", is Apache-2.0. Its 2026-04-08 Protenix-v2
  release entry says something narrower about v2: "The model weights of Protenix-v2 are
  proprietary and confidential information of the rights holder, are not released under any
  open-source license, and may not be reproduced, distributed, sublicensed, disclosed, or
  otherwise transferred to any third party in any form without the express prior written consent
  of the rights holder." Until that is resolved we do not fetch them. The Hugging Face repository
  0.12.0 downloaded them from, `TMF001/protenix-v2-weights`, also answers HTTP 401 as of
  2026-10-02, so a fresh install could not have fetched them anyway. `--model protenix-v2` now
  stops before any work with that reason and points at `protenix-v1`, upstream's own v0.5.0
  checkpoint, which is Apache-2.0 and still downloads. The model code is unchanged, and a copy you
  already have in the cache, or name with `PROTENIX_CKPT`, still loads.
- **OpenFold3 and OpenBind-0 weights now download on first use**, from the consortium's public
  bucket, like every other model. Both parameter sets are Apache-2.0; tt-bio labelled them "no
  parameter licence published", which was wrong and was the only reason they had to be fetched by
  hand. A copy already at `~/.boltz/of3-p2-155k.pt`, `~/.boltz/of3-ob-2025-06-30-174k.pt`,
  `OF3_CKPT` or `TT_BIO_OPENBIND` is used as before and nothing is re-downloaded.
- **Licence labels in `tt-bio weights` corrected** for ESM (MIT), OpenDDE (Apache-2.0), RF3 and
  RFdiffusion3 (BSD-3-Clause), to match what upstream publishes today.

### Fixed

- **Boltz-2 folds on a CPU-only install again.** Since 0.10.0 every Boltz-2 fold on a host without
  ttnn failed after its confidence step with `No module named 'ttnn'`.
- **An offline paired MSA search now pairs.** `compute_msa_offline(pair=True)` searched each chain
  on its own, so every "paired" alignment was that chain's unpaired hits: OpenBind-0 refused every
  protein heteromer on its depth check, and ESMFold-2 and OpenDDE read rows of two unrelated
  alignments as one organism. Paired results are cached under a new directory, so no old file is
  served.
- **A BindCraft 2 out-of-memory refusal no longer tells a one-trajectory run to pass
  `trajectories_per_card=1`.** Under a board's measured ceiling the message blamed interleaved
  trajectories even when the campaign already ran one, so following it changed nothing. It now
  gives that advice only when trajectories are interleaved; otherwise it names the slower memory
  mode and the smaller size that fit.

### The release gate itself

Run on qb2 (`tt-quietbox2`), a four-chip Blackhole p300c box, on chip 3 alone, from a venv holding
the built release wheel with `[tenstorrent,test]`, which resolves the `pyproject.toml` ttnn pin
(0.68.0). Every arm scores the release code tree (`tt_bio/`, `scripts/` and `pyproject.toml` at
3e1b569b6, identical in the tagged commit). Chips 0 and 1 served a live demo throughout, so the
host was never idle: load 6 to 49 on 16 cores. Every timed fold reached AICLK 1350 MHz.

**Implementation parity: PASS.** 44 legs, 39 PASS, 4 GAP, 1 PASS-caveated. The four GAP legs
reproduce the deviation already committed for them.

**Accuracy against ground truth: PASS.** All 21 per-model release-gate arms cleared their floors,
including the L1-budget, batch-position, NESSO-1 and RF3 1024-residue arms. Boltz-2 reads 1.52 A,
TM 0.941.

**UX: PASS.** Every surface cleared progress, parse and results shape.

**Capacity: matches the baseline.** 13 pass, 6 skip, and the two refusals are OpenDDE and
OpenDDE-abag at 1536 tokens, above the recorded p300c ceiling of 1024.

**Performance: no change against 0.12.0.** The arm failed 10 of 21 models against the recorded
p300c baselines, but 0.12.0 fails the same baselines on the same box, so it was settled by pairing
0.13.0 with 0.12.0 on chip 3 in four interleaved rounds. Mean delta against the baseline, 0.13.0 /
0.12.0: ESMFold-2 fast -24.1 / -31.7 %, OpenDDE -24.8 / -20.6 %, OpenDDE-abag -20.4 / -21.6 %,
Protenix-v1 -13.7 / -15.5 %, Protenix-v2 -20.4 / -16.6 %, RF3 -24.4 / -25.9 %. Rounds spread by
+-5 points, so the two releases are equal within noise. The absolute numbers are not clean
measurements of either release, only the comparison is.

**Supported sizes: no change against 0.12.0.** The size ladder passed 7 of 9 models. Protenix-v2 at
768 tokens timed out in warm-up at load 40-49; on a quieter host it then folded in 156.4 s cold and
103.2 s warm (0.12.0: 111.5 s). RF3 read 1.23-2.70x slower than its recorded ladder at every rung,
and 0.12.0 reads the same on this box: 256, 512 and 768 tokens took 48.5, 68.8 and 101.8 s warm,
against 48.3, 67.4 and 100.9 s for 0.12.0, run in ABBA order. No baseline was re-recorded.

## [0.12.0] - 2026-10-02

BindCraft 2 reaches 864 tokens on one Wormhole Galaxy chip, where 0.11.0 stopped at 512, so the
EGFR ectodomain plus a 150 aa binder (800 tokens) folds uncropped. The 768-token axis that crashes 0.11.0 on
Blackhole now runs at the default, and a p150a serves every axis from 192 to 864 tokens with no
flag. A gradient round is faster on Blackhole. At 288 tokens and
three trajectories, with the release and 0.11.0 alternating on the same card at AICLK median 1350
and no sample under 1200: on a p150a the round is 3.603 s against 0.11.0's 5.836 s, 1.62x, which
takes it from 8.39x an H200's 0.696 s round to 5.18x; on a p300c chip it is 3.653 s against
5.883 s, 1.61x, 8.45x to 5.25x. 0.11.0's own headline, 6.00 s and 8.6x an H200, was a p150a figure.

### Added

- **BindCraft 2 keeps going past a card's fast ceiling instead of refusing: `memory=`.** A
  Wormhole Galaxy chip's 512 tokens was the ceiling of the mode that runs fastest, not of the
  card. Two levers buy room by spending time -- `lean` checkpoints each residual step inside a
  block as well as each block, so a block's backward holds one step's tape instead of nine, and
  `offload` additionally keeps the pinned block inputs in host memory between the forward and the
  backward. Both run the same ops on the same values: an `offload` gradient is bit-identical to a
  `lean` one, and both sit 0.0035 rel L2 from `fast` on top of the 0.0817 that separates `fast`
  from a float64 reference, inside the 0.0668 that bf16 alone costs. The default is
  `memory='auto'`, which picks the cheapest mode the fold fits in, per token axis, and prints
  which: every fold that runs today stays in `fast` and is unchanged. A refusal now names the
  next roomier mode, what it costs and how to ask for it. Measured on one dev Wormhole Galaxy
  chip at AICLK 1000 MHz: 544 tokens refuse in `fast` holding 12.70 GB, and complete in `lean` at
  a 7.527 GB peak and 84.3 s a round, against 60.2 s for the 512 tokens `fast` does carry at the
  release tree. At the same token axis `lean` costs +10.6 % a round, measured as a pair on the
  tree before the release (512: 61.3 s in `fast`, 67.8 s in `lean`). The largest axis supported
  on one Wormhole Galaxy chip is now **864 tokens**: `offload`, 10.324 GB peak, 262.5 s median a
  round over five rounds at AICLK 1000, 1.69x the axis the fast mode carries. 800 tokens, a whole
  EGFR ectodomain plus a 150 aa binder with nothing cropped, runs at 222.9 s a round and an
  8.934 GB peak. 896 is not offered, and the default refuses it before the first round with a
  message that quotes 864: it completes two gradient rounds at 295.3 and 282.7 s and is refused on
  the third, twice out of two, with 4.386 GB free, because the largest contiguous block in a bank
  is 67.8 MB against the 68.5 MB needed, so what ends the mode is fragmentation and a fold can
  reach it on a later round. On a Blackhole p150a `auto` follows a measured ladder too: `fast`
  up to 672 tokens and `lean` from 704 to 864, every axis in that range rc=0 at AICLK 1350, the
  steady round 42.4 s at 768, 51.1 s at 832 and 58.7 s at 864. 768 needs an L1
  escape the other axes do not, because `in0_block_w` is the largest
  divisor of the axis in tiles that is at most 8 and 768 alone in this range takes the widest
  block, so `tt_bio.autograd.bmm` retries such a refusal in narrower passes over K. The price on
  Wormhole: the `offload` round is 3.70x the 512-token `fast` round at 800 tokens and 4.36x at
  864.
  `memory='fast'` turns the slower modes off, and a fold too large for `fast` then refuses as in
  0.11.0. See [docs/bindcraft2.md](docs/bindcraft2.md#large-complexes-the-memory-modes).

### Changed

- **A BindCraft 2 gradient round is 1.27x faster again on Blackhole.** Eleven kernels delete DRAM
  round trips from the Evoformer's gradient: the triangle multiplication's gated move and its
  backward, every sigmoid-gate gradient, triangle attention's bias and q/k/v gradient joins, the
  pair transpose, multi-consumer gradient casts and the pair-track matmuls. With three trajectories
  at 288 tokens on a p300c chip the round went from 5.70 to 4.50 s, arms alternated in
  one sitting at AICLK 1350 on a shared host. Each kernel was graded alone against a float64
  Evoformer VJP and moves no block gradient by more than 6e-4 rel L2, against a bf16 floor of 0.034
  to 0.074. They serve only a BindCraft 2 round on Blackhole, each has an off switch, and a p300c
  chip still completes every size from 192 to 864 tokens with them on. See
  [docs/tuning-flags.md](docs/tuning-flags.md#bindcraft-2-round-kernels).

- **A BindCraft 2 gradient round is 1.028x faster again on a p300c.** The ReLU backward gates its
  multiply in place (bit-exact, no flag) and the outer product mean sums its MSA rows inside one
  contraction, a forward closer to float64 (rel L2 3.52e-3 to 2.93e-3).
  At 288 tokens, three trajectories, the round went from 4.055 to 3.946 s, six arms alternated at
  AICLK 1350 with disjoint ranges. A PD-L1 campaign with both on accepted 1 of 6 at i_pTM 0.85.
  The row contraction has an off switch like every other BindCraft 2 round kernel. See
  [docs/tuning-flags.md](docs/tuning-flags.md#bindcraft-2-round-kernels).

- **Large BindCraft 2 rounds on Blackhole are 1.17-1.67x faster.** The fused triangle-attention
  backward held the whole `[N, N]` float32 bias gradient in one core's L1, which fits only at 288
  tokens, so every larger round fell back to the chunked recompute. It now walks the query axis in
  chunks and serves every call from 288 to 864 tokens on Blackhole, bit-identical at 288. On a
  p300c at AICLK 1350: 1.17-1.32x a round at 544, 1.62-1.67x at 768, 1.44x at 800, 1.00x at 288,
  measured on the `bcw-dbias` branch. No ceiling moves. Wormhole keeps the chunked recompute above
  288 until the chunked kernel is graded there. `TT_BIO_TRIATT_BW_FUSED=0` turns the fused backward
  off. See [docs/tuning-flags.md](docs/tuning-flags.md#tt_bio_triatt_bw_fused).

- **A BindCraft 2 gradient round is 1.15x faster on Blackhole.** The layer-norm backward ran as
  about 22 ttnn calls, 14 of them full passes over the activation, 384 times a round at 288 tokens;
  it is now one kernel (`tt_bio/lnbw.py`) that reads the activation and the cotangent once. At the
  shipped default (three interleaved trajectories, 288 tokens) the round went from 5.969 to 5.186 s
  on a p300c chip and from 6.216 to 5.463 s on a p150a, arms alternated in one sitting, AICLK 1350
  MHz sampled during every arm. On the p300c, against an H200's 0.6958 s, that is 7.45x rather
  than 8.58x. The
  gradient is closer to float64 than before (dx rel L2 1.81e-3 against 3.84e-3 on the same bf16
  operands). It serves only a BindCraft 2 round on Blackhole: other models' tapes and Wormhole keep
  the composed path, and `TT_BIO_LNBW_FUSED=0` turns it off. See
  [docs/tuning-flags.md](docs/tuning-flags.md#tt_bio_lnbw_fused).

### Fixed

- **BindCraft 2 crashed at 768 tokens on Blackhole.** The batched matmul planner behind every
  taped gradient picked its contraction block from the shape alone and never checked it against
  a core's L1, so at 768 one product of the backward asked for 1,864,192 B of circular buffers
  on a 1,572,864 B core and the device refused it. 736 and 800 fit only because their tile counts
  have smaller divisors. The planner now prices each plan against the L1 the device reports and
  narrows the block until it fits, falling back to ttnn's own plan if nothing does. 768 is the only
  axis whose plan changed, and 288 gives gradients bit-identical to before. On the release tree a
  p150a runs 768 at the default, in `lean`, at 42.4 s a round where 0.11.0 crashes. See
  [docs/bindcraft2.md](docs/bindcraft2.md#large-complexes-the-memory-modes).

- **A BindCraft 2 refusal on a card held to its last percent called itself fragmentation.**
  Above a Wormhole Galaxy chip's 512 tokens the fold holds 98 to 99 % of the board, and whether
  the 100 to 250 MB left happened to cover the next request decided between "the card is full"
  and "this is fragmentation, not a full card" for the same state: seven of the ten boundary
  refusals on record read as fragmentation and sent the user after a fix that does not exist.
  Fragmentation is now the diagnosis only with at least 5 % of the card free, and the full-card
  message says how the remainder is split. The size a refusal sends the user to is swept across
  every axis from 224 to 1536 tokens on both measured boards, pad-up on and off, so it can never
  name a size that board also refuses.

- **BindCraft 2 campaigns started together on one box each read the whole host as free.**
  `trajectories_per_card=auto` sized its trajectory count from host memory read once at start,
  before any sibling campaign had grown, so 32 campaigns launched together on a Wormhole Galaxy
  would each have taken two trajectories at 288 tokens, 464 GB of plan against 278.6 GB free. Each
  campaign now records the host memory it planned for, and a campaign starting while others have
  not yet grown into their plans counts that memory as taken. See
  [docs/bindcraft2.md](docs/bindcraft2.md).

- **The 0.11.0 BindCraft 2 install advice broke BindCraft 2.** [docs/bindcraft2.md](docs/bindcraft2.md)
  said to pin `numpy<2` after installing BindCraft 2, or to install BindCraft 2 first. Either way
  numpy ends at 1.26, and the jax 0.11 that BindCraft 2 pins does not import on it. The page now
  says to keep the numpy 2 that the install gives you: ttnn runs on it even though `pip check`
  reports ttnn's `numpy<2` declaration.

### Not in this release

Nothing was dropped while assembling the release: every branch that graded GO merged and the
card-free suite passed on the merged tree. These are absent on purpose, so their absence is not a
regression:

- **The fused gated input projection (`inproj_gated`, bcp-evo stage 14).** Off by default and not
  yet measured on a round, so it stays on its branch for 0.12.1.
- **bfloat8 cotangents in the BindCraft 2 backward.** Accurate to the bar but 0.953x a round on a
  p300c at AICLK 1350, a loss, so it is not shipped.
- **The chunked triangle-attention backward on Wormhole.** Not yet graded on a Wormhole chip, so
  above 288 tokens Wormhole keeps the chunked recompute.

## [0.11.0] - 2026-10-01

### Added

- **BindCraft 2 runs complexes up to 864 tokens on a Blackhole p150a, against 576 before, and the
  544-token axis is no longer slow.** The fused triangle-attention forward had no legal chunk
  configuration at a padded length of 32 x p for a prime p, so it declined every call at 544, 608
  and 736, and the fallback held the whole `[N, 4, N, N]` fp32 score tensor: 544 cost 25.75 GB and
  67.27 s where 512 cost 11.42 GB and 34.19 s, and 608 was refused with 4.1 GB free. It now pads
  the axis up to the next length that serves, masks the added keys with the bias the ragged tail
  already uses and slices the rows back, which is the same attention over the same keys. 1296 of
  1296 calls serve at 544, 608, 736, 832 and 864 on a p150a, graded against a float64 reference
  forward and VJP. 544 is now 13.00 GB and 45.33 s; 832 tokens is 29.18 GB and 112.83 s, AICLK
  1343-1350 MHz sampled during every fold. What stops the next rung is the card: 864 holds 31.39 GB
  of 34.226 with its largest free block down to 291 MB. `TT_BIO_TRIATT_HIFI_PAD_UP=0` turns it off;
  it fires only where the native ladder declines, only where the axis is already a tile multiple and
  only with a real bias to mask with. See
  [docs/tuning-flags.md](docs/tuning-flags.md#tt_bio_triatt_hifi_pad_up).

  **It reaches OpenFold3 too, and does not move what OpenFold3 returns.** The pad-up sits in the
  triangle attention every model in the repo shares, and OpenFold3's trunk takes the fused HiFi
  route by default, so all 384 of its trunk calls serve through the pad-up at 544 and at 608
  residues where all 384 declined before, counted in the process that folds. On human serum albumin
  at 585 residues, a 608 axis and an MSA 1000 sequences deep, where OpenFold3 is confident (pLDDT
  0.909), the arm swap moves the structure **0.0298 A** superposed over 585 CA at seed 1 and
  0.0312 A at seed 2, against a 0.60 A bar and a 0.8326 to 1.1591 A spread between three seeds of
  the same arm. pLDDT moves 0.909254 to 0.909316 where three seeds span 0.909254 to 0.913107. It is
  also 1.30x faster there, 66.5 and 68.4 s against 86.6 and 88.7 s warm, AICLK 1350 MHz sampled
  during every fold. Boltz-2 does not take the fused arm by default, and counts served 0 and
  declined 0 at both lengths, so it is untouched.

  **One chip of a Wormhole Galaxy stays at 512 tokens.** The same forward serves 544 and 608 there
  (0/239 to 542/0 and 0/226 to 220/0), and 544 then refuses in the Evoformer backward at 12.338 GB
  resident of 12.885, where the L1 gate is a size gate rather than a divisor gate so padding asks
  for more L1 rather than less. A smaller score budget does not move it either: 12.711 GB at 256 MB
  against 12.715 at 32 MB.

- **[docs/bindcraft2.md](docs/bindcraft2.md) carries the supported input range for both boards as
  one table**, with the token axis explained, every boundary, what a refusal at each looks like and
  what the auto-trajectory default does with size.

### Fixed

- **A BindCraft 2 design gradient moved 1.2 % between chunkings that are documented to give the
  same answer.** The recompute backward summed its `dbias` partials in bf16, where the increment
  from a later chunk is below unit roundoff against the accumulated total, so a gradient invariant
  to the chunk size was not. It accumulates in fp32 and is graded against a float64 reference.

- **`triatt_bw`'s `q_chunk_tiles` would have returned a silent wrong answer.** The knob is priced
  by the backward's circular-buffer table and never implemented in its kernel, so setting it
  changed the budget and not the work. Setting it now raises, and a test holds that.

- **The auto-trajectory default opened one trajectory where two fit.** It charged the composed
  triangle-attention path at every token axis, which prices a path that no longer runs with the
  pad-up on, so a 544-token design was priced at 25.8 GB against a served peak of 13.00 GB and got
  one trajectory on a card with room for two. The surcharge now applies only with the pad-up off,
  and the per-trajectory charge covers the 4.119 GB measured on a Wormhole Galaxy chip, which the
  surcharge had been quietly providing the margin for. On a Blackhole chip the default is three
  trajectories up to 448 tokens, two at 480 through 544 and one from 576; on a Wormhole chip, two
  up to 288 and one from 352, and two at 288 is the count that ran a campaign to its stop condition
  there.

- **`max_trajectories=0` ran a BindCraft 2 campaign without end.** `0` and `None` both grant
  trajectories with no limit, so a campaign written with `0` by someone who meant "design nothing"
  ran until the filters accepted enough designs, which on a hard target is never, and held its chip
  the whole time. A negative budget did the opposite and left an empty folder that read like a
  crash. `run_campaign` now prints, before a card is opened, which condition will end the campaign
  and with what numbers, and names both traps when a setting hits one. The line also says the
  design count is a floor: arms already in flight finish, so three arms against a request of two
  deliver three.

- **A BindCraft 2 campaign whose chip hung mid-run held its card in silence.** A wedge after
  bring-up blocks inside a device call with no timeout, so nothing raised and the log simply
  stopped. The campaign now prints a warning, once per silent stretch, when no gradient round has
  started and nothing in the project folder has changed for 45 minutes, naming the pid and the way
  out: stop it, reset the chip if it stays unresponsive, and rerun on the same folder with
  `resume=true`. It only warns, because a campaign folder is resumable and a false alarm should
  cost nothing. `TT_BIO_CAMPAIGN_STALL_WARN_S` sets the window and `0` turns it off.

- **A BindCraft 2 campaign announced one filters line, and trajectories died on gates it never
  named.** Every design stage also checks `min_plddt_<stage>` and `min_iptm_<stage>`, and the
  rejection said only "due to [pLDDT]". The campaign now prints every per-stage gate with its
  stage, metric, threshold and setting before it opens a card.

- **A resumed BindCraft 2 campaign delivers one trajectory fewer than asked after a mid-trajectory
  kill, and now says so.** The budget is charged when a trajectory is claimed, so the interrupted
  one is not retried. On resume the campaign prints what it inherited (charged, in the table,
  accepted), the consequence, and the `max_trajectories` that restores it.

- **Three ways of pinning a bad chip now get a sentence instead of a C++ backtrace.** A
  `TT_VISIBLE_DEVICES` index the host does not have, and a chip that enumerates with no device node,
  both died inside UMD with "Invalid device ID ... between 0 and 18446744073709551615", and on the
  predict path an absent index left a 32-chip box reporting zero devices. Both are now refused
  before the lease is taken, so a mistyped pin leaves no claim behind. A chip listed in the host's
  `~/japanfold/QUARANTINE` file is refused with the operators' reason;
  `TT_BIO_ALLOW_QUARANTINED=1` opens it on purpose.

### Corrections

- **The 0.9.0 release notes gave a false reason for the missing p150a baseline.** They said the
  p150a box was powered down by directive and called the p150a a Wormhole board. The p150a is
  Blackhole, and the box was up, carrying other device work through that release window, which is
  why a baseline taken there would have been contended. The CHANGELOG entry was corrected before
  0.10.0; the 0.9.0 GitHub release text still carries the old sentence.

## [0.10.0] - 2026-09-30

### Added

- **`tt-bio train` trains OpenFold3 on Tenstorrent chips.** `tt-bio train --model openfold3`
  with no other argument fetches upstream's 8-structure training sample (73 MB, each file checked
  against a shipped sha256 list), trains the model's own weights at a 384-token crop for one pass
  over it, and writes to `runs/openfold3`. Give it a directory in OpenFold3's training-set layout
  to train on your own data, featurised on the fly by upstream's pipeline. A step takes about 42 s
  on one Blackhole p300c chip at 1350 MHz, and one chip trains crops up to 512 tokens. Install the
  featuriser with `pip install 'tt-bio[tenstorrent,train]'`.

  A run ends by writing `<out>/weights.pt`, the trained weights in the shipped checkpoint's format,
  and `tt-bio predict --model openfold3 --checkpoint <out>/weights.pt` folds with them. Without
  `--checkpoint`, `predict` folds with the shipped weights and returns the same bytes as before.

  `--chips` trains data-parallel across the chips of one box, as a count (`--chips 2`) or as tt-smi
  ids (`--chips 0,2`), and writes one `weights.pt` either way. Two p300c chips take 46.5 s per
  two-sample step against 77.4 s on one, 1.66x at 1350 MHz. `--dry-run` says whether a
  configuration fits and how long a step takes without opening a device. Running the same command
  again resumes from the last checkpoint, and different settings on the same `--out` are refused.
  `status.json` and `progress.jsonl` in the run directory carry the state, one row per step.

  The command is the first of four tiers, each cut where the thing you write changes:
  `tt-bio train` takes a config; `train.finetune()` takes your objective and runs the loop;
  `plan`, `batches`, `objectives`, `AdamW`, `Checkpointer` and `Mesh` let you write the loop;
  `tt_bio.autograd` with `train.gradcheck` is where you add an op and its backward. Each cut has a
  test that fails if it drifts. Training is opt-in: no inference path imports it. OpenFold3 trains
  its own weights only, and `--train adapters` (LoRA) is refused for it. See
  [docs/training.md](docs/training.md).

- **BindCraft 2 designs on a card through `tt_bio.bindcraft2`.** BindCraft 2 is a third-party
  design loop you install yourself; tt-bio runs its AlphaFold 2 Evoformer, extra-MSA stack and
  template embedder on the chip, gradient loop included, and interleaves as many design trajectories on one chip as the box and
  card hold. On the shipped PD-L1 example it accepts 7 binders per 31 trajectories against the
  reference JAX's 1 per 5, which Fisher exact does not separate (p = 1.00). One p150a carries a
  complex up to 576 tokens and one Wormhole Galaxy chip up to 512; a larger one is refused with the
  axis and the memory named. See [docs/bindcraft2.md](docs/bindcraft2.md).

- **Interface scores for multi-chain Boltz-2 folds, and `tt-bio score` for folds you already
  have.** With `--write_pae`, a multi-chain Boltz-2 entry carries `interface_scores` for every chain
  pair: ipSAE in both directions with their max and min, ipTM, interface pAE, pDockQ, pDockQ2 and
  LIS, defined as in the script Adaptyv scored its Nipah binder competition with.
  `interface_score_distribution` gives the same scores per diffusion sample. `tt-bio score
  model.cif pae.npz --plddt plddt.npz` scores an existing tt-bio or upstream Boltz fold without a
  device. See [docs/interface-scores.md](docs/interface-scores.md).

- **[docs/multi-host.md](docs/multi-host.md): the contract for running tt-bio on many machines.**
  The endpoints a scheduler answers and a platform polls, what a host advertises, the lease and
  how a result settles exactly once. [`examples/many_hosts.py`](examples/many_hosts.py) is a
  fifty-line driver built on it; it folded twelve inputs across four Galaxies. `GET /cluster` now
  names each worker's loaded model and the jobs it holds.

- **A structure template given as an mmCIF works on every model that takes templates.** The
  top-level `templates:` block (`cif`, optional `chain_id` and `template_id`) was read only by
  Boltz-2 and refused elsewhere. Protenix-v2, OpenDDE, OpenDDE-abag, OpenFold3, OpenBind and RF3
  now align each chain to the template's sequence and take it the way they take a precomputed
  alignment `.npz`, which RF3 also accepts now. On the 1a8q fixture the cif and the npz give
  bit-identical structures on all six, CA-RMSD to the crystal 0.13-0.25 A against 15.8-18.9 A
  without a template. `force`, pdb templates and more than one template per chain on RF3 are
  refused with the reason. Boltz-2 now refuses a per-chain `.npz`, which its parser never read
  (it folded as if no template had been given); it takes the same template as a cif.
  Protenix-v1 and ESMFold2 still refuse templates: v1's checkpoint ships
  an empty template stack and ESMFold2 has no template input.

- **Protenix-v2 and OpenDDE now report per-chain-pair ipTM in `results.json`.** A multi-chain
  entry carries `pair_chains_iptm` and `chains_ptm`, the same two fields Boltz-2 already writes
  and in the same shape, for every sample rather than only the best one. Read
  `pair_chains_iptm[binder][target]` to score one named interface of a complex; the global `iptm`
  averages the whole interface, and on a two-chain target the two agree. The matrix was already
  computed to derive the per-chain averages and then dropped, so nothing about the fold changed:
  the same input gives the same coordinates, pLDDT, pTM and ipTM as before. Opened as #15 by
  @ssiddhantsharma; the diagonal (each chain's own pTM) and the device confidence path
  (`TT_PROTENIX_CONF_DEVICE=1`) were added on top of it.

### Removed

- **`tt-bio predict --listen`, and a controller bound to anything but 127.0.0.1.** tt-bio no
  longer takes workers from other machines. Each machine runs its own `tt-bio controller`, and
  the layer that spreads work across machines talks to each one. `tt-bio controller --listen
  HOST:PORT` is now `--port PORT`.

### Changed

- **`tt_bio.distributed` is `tt_bio.host_controller`**, named for what it is: the controller of one
  host's chips. Code that imported `ControllerClient` or `ControllerServer` from the old path
  imports them from the new one, and `ControllerServer` takes no host argument.

- **A job whose worker goes silent returns to the queue after 120 s, not 30 minutes.** The worker
  heartbeats from its own thread every twelfth of the lease, 10 s by default, and takes the
  interval from the lease the controller names in each answer, so `tt-bio controller --lease-s`
  is the only setting. On four Wormhole Galaxies, across 540 renewals of jobs held for up to 20
  minutes, the longest a busy worker went unheard was 14.2 s. A dead worker used to strand its job
  for half an hour.

- **OpenFold3 trunk triangle attention runs on the fused SDPA at HiFi4, and a 512-residue fold is
  1.5123x faster.** 34.138 s to 22.574 s on a Blackhole p300c with the AICLK at 1350 MHz, and
  57.946 s to 33.501 s at 640 residues, arms interleaved in one process on A/A floors of 0.888 and
  0.950 s, with the firing counted on every leg: 384 calls served, none declined, none below the
  length floor. Only the OpenFold3 trunk takes the route. Boltz-2 and RoseTTAFold3 build the same
  block and keep the materialised one, and the OpenFold3 msa, template and confidence sites stay off
  because all four together land 0.676 A further from the experimental structure than the trunk
  alone.

  **This is not bit-exact.** The fused route spans the whole key length in one chunk, which reduces
  each row in the order the torch reference uses rather than through a running-max rescale, so a
  fold will not match a 0.9.0 run of the same input. At 298 residues over three matched seeds it
  moves the structure 2.5805 / 7.7510 / 8.0075 A CA against a 5.2283 / 7.7276 / 9.7768 A spread
  between seeds of that same input, a median of exactly 1.00x the seed floor median and a worst case
  of 0.82x its maximum, and pLDDT moves 0.50319 to 0.56667. Scored against the deposited structure
  the trunk route is 0.396 A closer to native than the route it replaces. At 1088 residues the
  kernel declines every call on L1 grounds and the fold is byte-identical to the old route.
  `TT_BIO_TRIATT_SDPA_HIFI_AB=-openfold3.trunk` restores it. See
  [docs/tuning-flags.md](docs/tuning-flags.md).

- **Triangle attention now picks a wider SDPA key chunk, and at twenty padded lengths that changes
  the bytes you get back.** `TT_BIO_SDPA_WIDE_K` is on by default. The fused kernel refuses any key
  chunk that does not divide the padded sequence, so at those lengths it used to decline every call
  and fall back to the stock op; it now takes the widest dividing chunk instead. The op is
  1.27x-4.39x wherever it fires, measured on a Blackhole p150a with the arms interleaved. The
  affected padded lengths are 288, 352, 416, 544, 608, 704, 736, 832, 864, 928, 992, 1056, 1088,
  1184, 1216, 1248, 1312, 1376, 1472 and 1504. Every model buckets to a multiple of 32, so any model
  that reaches this kernel can present all twenty; OpenFold3, ESMFold2 and RFD3 reach it at no
  length and are untouched. It does nothing at a length the 256 cap already divides, so 512, 768 and
  1024 folds are unchanged, byte for byte. There is no fold-level speedup figure here on purpose:
  the one stage arm that exists recorded no clock and no board class, and the parts differ by 1.19x
  on the same fold.

  **This is not bit-exact.** The wider chunk changes the online-softmax reduction order, and this
  path used to reproduce byte for byte at a fixed seed, so a run at one of those lengths will not
  match a 0.9.0 run of the same input. The structure moves 0.060-0.146 A on a 686-residue chain,
  against 3.69-7.28 A between seeds of that same input, and pLDDT by 0.0001 against a seed-to-seed
  0.0041. Set `TT_BIO_SDPA_WIDE_K=0` to restore the old pick exactly. See
  [docs/tuning-flags.md](docs/tuning-flags.md) and
  [docs/sdpa-wide-k-parity.md](docs/sdpa-wide-k-parity.md).

### Fixed

- **A BindCraft 2 campaign exits 0.** Every campaign used to finish its work and then abort with
  exit 134 (`pthread_mutex_unlock failed for mutex CHIP_IN_USE_<n>_PCIe`), because the card was
  opened on one of JAX's worker threads and closed on the main thread. `bindcraft2.predictor()`
  now opens the card on the thread that enters it. The abort never harmed the next job on the card:
  across six abort-then-fold trials and six controls on two cards, the next fold matched to three
  decimals (`perf/bc2_teardown`).

- **`tt-bio design --model boltzgen --seed` did nothing.** The flag was dropped, and the design
  and refold loaders featurized from OS entropy. It now reaches every draw, so the same spec and seed
  give byte-identical designs; without `--seed` each run still draws fresh. Metrics CSV columns no
  longer change order between runs.

- **A completion lost on the wire no longer strands its job forever.** `/complete` was never
  retried, and the job stayed leased to a worker whose heartbeats kept renewing it, so the run
  never ended. A result settles only from the lease holder and a replay matches nothing, so the
  client now retries `/complete` like a read, and a worker that asks for work gives back any job
  still leased to it.

- **Nesso-1 scores large targets with large ligands on Wormhole.** The trunk built a cross-chain
  attention bias it had no use for (its pair mask is separable), 10.9 GB at 1632 tokens, so a
  1536-residue target with sirolimus or cobalamin and any target from 1664 residues up ran out of
  DRAM. The trunk now takes the plain masked path, and with the triangle product's K block sized
  to fit L1, a 3072-residue target scores on one chip with a small drug, sirolimus or cobalamin
  (up to 3163 tokens). 3584 residues completes in about two hours with part of the work
  assembled on the host; 4096 residues still runs out of L1. Predictions are byte-identical to before at every size that fitted,
  and the 1536-residue forward is 40% faster.

- **Salt-form SMILES work again in Boltz-2 affinity.** Under RDKit 2026.03 every multi-fragment
  affinity ligand failed at parse time (`getNumImplicitHs() called without preceding call to
  calcImplicitValence()`), so a screen lost its salts; 4 of 68 DAVIS LCK compounds are salts. They
  now reduce to the parent compound, and the other fixture SMILES standardize exactly as before.

- **An RF3 fold no longer depends on what the same process folded before it.** The atom
  transformer cached its output gate keyed by the length of the input, so a second input of the
  same length in one `predict` batch, or in a server that keeps the model loaded, reused the gate
  computed for the first. The first fold of a length was always right; later ones were not. On the
  1a8q fixture the no-template fold moved 1.08 A after a templated fold of the same protein and
  1.27 A after a no-MSA fold, on every card. The cache is now keyed by the conditioning it was
  built from, and each fold of a five-input batch comes back bit-identical to the same input folded
  alone. A fold that ran first, or alone, gives the same bytes as before. Boltz-2 shares the module
  and already reset it between folds, so it is unaffected.

- **The softmax backward leaked a row sum, and every gradient below it carried the term.**
  `ttnn.softmax` does not return rows that sum to one: mean 0.9934 over the OpenFold3 trunk's own
  shapes, worst row 0.9506, and fp32 storage does not fix it. So the card computes `c * softmax(x)`
  for a per-row `c`, and the vjp of that is `y * (g - sum(g*y)/sum(y))`. The shipped rule dropped
  the divisor, which makes it the vjp of a function the card never evaluated. It barely moves `dx`
  itself, rel_l2 2.0156e-02 against 2.0154e-02, which is why an op-level audit never saw it. What it
  does is leave `dx` with a nonzero row sum, 4.62e-03 rms against a float64 reference's 1.29e-16,
  and the attention backward below it consumes exactly that term: `dq_i = sum_j dx_ij k_j` equals
  `sum_j dx_ij (k_j - kbar)` only when the row sums vanish. Over 523 matched tensors the leaf error
  mass falls 878.85 to 2.636, and block 8's gradient norm ratio goes 87.643 to 1.732 with cosine
  -0.169 to +0.694. Three sites computed the expression inline and all three now share one helper,
  including `tt_bio.autograd.softmax`, which `__all__` exports.

  **Inference is untouched, and not only by argument.** Every read of the flag is inside a backward
  closure, and a fold never imports the module it lives in, so no forward can branch on it. A
  512-residue OpenFold3 fold returns the same CIF digest with the repair on, off and on again.
  `TT_BIO_SOFTMAX_BW_RENORM=0` restores the old backward.

- **The size-ladder gate takes its rep count from the rung that is noisy.** One sigma, measured
  at 512 aa only, set both the exponent tolerance and how many folds every rung is measured
  over. runtime_s carries a size-independent host term, so the smallest rung is mostly made of
  it and is the rung that moves: boltz2 on p300c recorded `reps: 1` off a 0.41 % sigma at 512
  and then failed its own 256->512 exponent at four commits. The arm now measures the lowest
  gated rung at the sigma rep count too and takes the rep count from the worst of them; the
  tolerance still comes from the middle rung. Measured on qb1 p150a, benchlocked, AICLK pinned
  at 1350 MHz: two single draws of k(256->512) disagree by more than the +-0.50 band 0.9 % of
  the time, three reps takes that to 0.1 %. Existing baselines are unaffected until re-recorded.

- **A tt-bio verb no longer turns off its caller's autograd.** `predict`, `warmup`, `embed`,
  `affinity`, `saprot` and `design` called `torch.set_grad_enabled(False)` in their bodies, which
  is process-wide and nothing restored it, so reaching any of them from a script, a notebook or a
  test left the rest of that program without gradients. The verbs still run inference with grad
  off; the setting now stops at the verb's edge. Same inputs give the same outputs.

### The release gate itself

Run on qb2 (`tt-quietbox2`), a four-chip Blackhole p300c box, from a fresh venv holding the
built release wheel with `[tenstorrent,test,train]`, which resolves the `pyproject.toml` ttnn pin
(0.68.0), with `PYTHONPATH` on the release tree. Every arm below scores the release code tree
(`tt_bio/` and `scripts/` at 7fca0b1b2).

**Implementation parity: PASS.** 44 legs, 39 PASS, 4 GAP, 1 PASS-caveated, 2 h 22 min wall. All
four GAP legs (`boltz2-prot-nomsa`, `boltz2-9ncy-nomsa`, `boltz2-affinity-fkbp12-nomsa`,
`af2ig-trunk-device`) reproduce the deviation already committed for them, so none is new drift.
Eight legs came in better than their committed gap: all three MSA Protenix-v2 legs,
`openfold3-7xi5-notmpl`, two Boltz-2 affinity legs and both OpenDDE legs.

**Accuracy against ground truth: PASS.** Every per-model release-gate arm cleared its RMSD/TM floor
and the geometry bands. Two of them, Protenix-v1 and OpenDDE, failed at 6.07 and 7.85 A on the
first run of this gate, and the cause was a real regression that would have shipped: a Boltz-2
MSA cached as `.csv` counted as a finished search for Protenix, OpenDDE and RF3, which then read
no alignment and folded single-sequence without saying so. It came in after 0.9.0 and was fixed
before the cut; the same arms now read 1.78 and 1.40 A.

**Performance: PASS.** All 20 recorded p300c cells inside the +-15 % band, on one chip with nothing
else on the board, AICLK 1350 MHz during the timed folds (1293-1343 on a few samples, 800 only in
the idle gaps between models). Best: BoltzGen +28.0 %, Boltz-2 +13.2 %. Worst: RF3 and NESSO-1,
both -10.5 %. The first run of this arm caught OpenDDE and OpenDDE-abag 21 % slow against 0.9.0, a
regression from reading free DRAM once per pair bias; fixed before the cut, and both are now
-6 %. AF2-IG had no p300c cell; its first is 3.26 structures/s, and a check against it passes.

**UX: PASS.** Every CLI surface cleared progress output, parse and results/manifest shape,
including AF2-IG and OpenDDE-abag on inputs they accept.

**Packaging: PASS.** The first wheel built for this release left out
`tt_bio/kernels/genq/genq_split.h`, which two default kernels include; the kernel globs now carry
it, and the smoke test finds no dropped data file or dependency.

**Test suite: 8658 passed, 239 skipped** with a device attached. The 15 failures in
`tests/test_bcinputs.py` need BindCraft 2 installed, which tt-bio does not ship; with it they
pass, 68 of 68. The first device run also found a library bug, fixed before the cut: a taped
backward left its checkpoint hook installed, which broke later inference in the same process.
Two tests with stale fixtures were fixed alongside it.

**Capacity: PASS at 1536 tokens** for the 13 models the gate drives, peak DRAM 0.08 to 18.28 GiB
of 31.9 (ESMFold2 highest). OpenDDE and OpenDDE-abag decline 1536 by design, as below. The six
design, affinity and re-prediction models the gate cannot hand a plain sequence are reported as
skipped. One Protenix-v2 run stalled mid-trunk when qb2 hung and reset; the rerun on the same
code passed in 688 s at the same 4.95 GiB peak as the first chain.

**Size ladder: PASS.** All nine ladder models walk every rung from 256 tokens to 1024, RF3 to
1088. One RF3 warm-up fold at 768 tokens stalled on the first run; the rerun walked every rung,
22.5 s at 256 to 164.4 s at 1088.

**Out of the box: PASS.** In a new venv with an empty home directory, `pip install` of the built
wheel with `[tenstorrent,train]`, the one `curl` for the OpenFold3 weights the README gives, and
`tt-bio train --model openfold3` with no other flag: the 73 MB sample downloaded and all 435 files
matched their sha256, and the first steps ran with finite losses (1.371, 1.592, 1.360).

- **The AF2-IG device-trunk floor is re-recorded at the OuterProductMean output-stage layout.**
  That layout (638187138) is on for every model and makes a 512-residue fold 1.0111x faster. On
  AF2-IG it moves the final structure 0.150 -> 0.210 A CA RMSD from JAX, inside the 0.60 A bar,
  and the gate had read that move as a FAIL since the layout landed. The new record names the
  layout as its cause. It was measured on qb1 at the p150a's 11x10 grid and reproduced in a second
  process. The `--template-host` arm and both `--mutate` controls still FAIL against it, and the
  template-host arm is now a test.

### What this release does not cover

- **Only the p300c board was gated.** Every arm ran on Blackhole p300c chips. The Blackhole p150a
  perf, capacity and size-ladder cells were not re-measured at this release and still carry earlier
  numbers. Wormhole is not part of the gate either; the Wormhole numbers in these notes come from
  the work that produced them.

- **tt-bio does not download the OpenFold3 weights.** No licence for the parameters is published,
  so `tt-bio train` and `tt-bio predict --model openfold3` need the one `curl` the README gives
  (2.3 GB). The training sample is downloaded and checked automatically.

- **opendde and opendde-abag report FAIL at the capacity gate's 1536-token bar**, as in 0.9.0. The
  engine caps OpenDDE at 1024 tokens on Blackhole because 1536 was measured to freeze the trunk, so
  it declines the bar before any block runs. That is a shipped limit, not a regression.

- **The capacity gate reduces coverage in the four ways its report names:** one diffusion sample,
  a committed MSA rather than a fresh search, the 1536 bar tried first, and a polymer-only fixture,
  so the ligand-token path is untested at that size.

- **BindCraft 2 is not part of the gate.** It is a third-party package; its input checks are
  tested with it installed, outside the release venv.

- **Outside the gate entirely:** the hosted JapanFold service, tt-metal/ttnn itself, and model
  weights fetched from a third-party hub at run time.

## [0.9.0] - 2026-09-18

### Added

- **A preflight warning when a host OpenMPI is set up to break the bundled one.** tt-metal ships
  the OpenMPI it wants and single-host prediction needs no MPI setup; `OMPI_MCA_*`, `OPAL_PREFIX`
  or a foreign `libmpi` on `LD_LIBRARY_PATH` aborts it in `MPI_Init` before any Python runs. Every
  local-worker path now names what it saw and points at the `unset` line, and changes nothing for
  you. README gained the matching troubleshooting note. Reported in #12 by @ssiddhantsharma.

- **`tt-bio --version`.** `-V` works too. Both print `tt-bio, version X.Y.Z` from the
  installed package metadata and exit, without importing ttnn or opening a card.

### Fixed

- **A BoltzGen design spread over a full box now gets the same idle-thread parking a full box of
  folds does.** The design fan-out built its per-card worker environment itself, with its own copy
  of the cores-over-workers split, so it capped threads but never parked them: 32 single-chip design
  workers on a 64-thread host sat at a two-thread share spinning their OpenMP pools through every
  device sync, which is the one regime parking is for. It now takes that environment from
  `runtime.host_thread_cap_env`, the same builder `predict` and ESMC use. The thread cap itself is
  unchanged at every width, and an operator's own `OMP_NUM_THREADS` still wins.

- **A host where the device bring-up lock file is not writable no longer brings chips up
  unserialized in silence.** `/tmp/tt-bio-device-open.lock` belongs to whichever account created
  it, so a second account on a shared box got a `PermissionError`, and tt-bio answered it by
  skipping serialization entirely with nothing printed. That is the exact race the lock exists to
  prevent: concurrent opens deadlock in the driver's `LockManager`, or bring a chip up remote-only
  so it throws on the first program dispatch. tt-bio now falls back to a per-uid lock file beside
  the shared one and says on stderr that it did, and if no path at all is writable it warns loudly
  and proceeds rather than failing a box where bring-up works today. The fallback serializes one
  account's processes; two accounts on one box still need a lock file both can write, and the
  warning says so. Nothing changes where the shared lock already works.

- **A worker's native crash is no longer thrown away.** A spawned worker sent fd 2 to
  `/dev/null`, so the fatals that never reach Python -- an `MPI_Init` abort, a tt-metal L1
  circular-buffer throw -- left a 0-byte log and an opaque `SpawnProcess-1 exit 14`. fd 2 now
  goes to a per-worker capture file and the launcher prints the tail when a worker dies, both
  when the pool is empty and when the supervisor respawns one. From #13 by @ssiddhantsharma,
  who also reported #12.

- **A fold no longer dies on an L1 refusal its own ladder was built to absorb.** The
  tri-attention SDPA ladder retries a narrower q_chunk when the device declines the wide one,
  but the last rung was issued bare, so the identical refusal was survivable one rung up and
  fatal on the final one. A padded length whose divisor set is sparse has nothing but the final
  one: 736 tokens is 23 tiles, prime. That is the crash in #14.

- **An absorbed L1 refusal says it was absorbed.** tt-metal writes its `TT_THROW` to fd 2 from
  inside the failing op, so a by-design retry reads as a crash report. Every site that absorbs
  one now labels it on the same stream and records its census, so it is attributable from inside
  a fold instead of only from a private set.

- **Matmul program configs are priced by one function against one budget.** Three sites carried
  their own copy of the same circular-buffer arithmetic, and one was 201,760 B per core more
  permissive than its neighbours on the same part. A plan one site admits and the allocator then
  refuses is the shape of #14. Measured neutral first: 350 decisions in a protenix-v2 fold at
  704 tokens, 8 distinct shapes, none moved, on a p300c 11x10 and a Wormhole 8x9.

- **A weights download can no longer wait forever, and no checkpoint has a single door.** The
  stall watchdog now fires on a download that stops making progress instead of hanging the run,
  aria2c no longer preallocates the file the watchdog is watching (which made a live download look
  finished), and a checkpoint that is available from several sources falls back instead of failing
  on the first one. Landed after v0.8.0 was tagged, so it ships in the next release; the same hang
  is present in 0.7.x, so this is a fix arriving late, not a regression.
- **The Protenix capstone test reports why it failed.** `scripts/protenix_fold_e2e.py` declared its
  progress callback as `prog(stage, step, total)` while the repo-wide contract is
  `fn(stage, step=0, total=0)`, so the confidence stage's one-argument call raised `TypeError`
  after the fold had paid for all 10 trunk cycles and 200 diffusion steps. The test also discarded
  the subprocess's stderr, which is why the reason sat unread through three release passes. No
  shipped code path was affected: both production callbacks take the one-argument call.

- **Boltz-2 reports `plddt`, and RF3 reports it on the same 0..1 scale as every other model.**
  Boltz-2 was the only model whose result metrics carried no `plddt` key, so a reader asking for
  it fell through to whatever fallback it had: `confidence_score`, which is
  `0.8*plDDT + 0.2*pTM` and therefore sat above the fold's own plDDT column at 298 aa and below
  it at 512 aa. Boltz-2 now emits `plddt` as the complex mean. Separately, RF3 reported plDDT on
  a 0-100 scale under a comment claiming that was the repo convention; it was not, and
  `--early_stop_plddt` already compared against 0..1. **An RF3 `plddt` that read `81.7155` now
  reads `0.817155`**, so rescale if you parse RF3 metrics. The engine's reported plDDT always
  matched the B-factor column the same fold writes (0.0 gap at 298 and 512 aa, checked over 83
  folds on disk); what was wrong was one missing key and one scale.

### Changed

- **Triangle attention runs on the fused kernel above 1024 tokens, and a 1536-residue fold is
  1.1856x faster.** The chunk ladder that picks a query and key chunk walked query chunks widest
  first and took the first pair that ran at all, so above 1024 tokens it settled on a wide query the
  fused kernel cannot take and handed the call to the stock attention. Every length from 1024 to
  2592 tokens fell off the fast path that way. The ladder now offers the fused pair first above the
  cap (`TT_BIO_SDPA_FUSED_LARGE_S`, on by default, was off in 0.8.0) and serves 36 of the 50 lengths
  in that range on an 11x10 grid at 4 heads; the other 14 have no 32-aligned divisor and the kernel
  declines them by construction. 4.23x on the attention op at 1536 tokens, 136.143 to 32.184 ms, and
  174.178 s to 146.915 s on the fold at the shipped 200 sampling steps, off/on/off interleaved
  against a 1.21 % same-session A/A floor. **Nothing at or below 1024 tokens changes**: there the
  ladder already lands on a fused pair, 560 of 560 calls at both 512 and 1024 residues, and those
  digests are bit-exact and shipped. Above 1024 it is not bit-exact and there is no shipped digest
  to break, because no length above 1024 served this kernel before: the key chunk sets the
  online-softmax reduction order, a 1536-residue structure moves 1.007 A all-atom where a different
  seed moves it 36.6 A, and pLDDT goes from 0.786016 to 0.789493. An L1 refusal costs speed and not
  correctness, falling back to the same stock attention bit-identically.
  `TT_BIO_SDPA_FUSED_LARGE_S=0` restores the stock ladder everywhere.

- **Each transition block sizes its row block from the card's own L1 budget, and Boltz-2 folds
  512 residues 1.023-1.035x faster on Blackhole.** The block height was 16 rows everywhere, a number
  fitted on Wormhole, so a 512-residue pair tensor was cut into 32 blocks where its own budget allows
  11. It is now the tallest block whose live bytes fit the card's measured per-core L1, floored at
  today's height so nothing gets shorter (`TT_BIO_TRANSITION_L1_ROWS`, on by default, Blackhole
  only): 48 rows at 512 residues, 32 at 768, 24 at 1024, and 16 at 1536 where the old constant
  already sat at the budget. One expression rather than a table, so the MSA track gets its own taller
  block from the same budget and a wider channel gets a shorter one. 1.030x at 768 residues and
  1.013x at 1024, four paired reps per measurement with the off arm run on both sides of the on arm.
  Byte-identical CIF at 298, 512, 768 and 1024 residues on an 11x10 p300c, and byte-identical with
  the MSA depth axis at its full 1024 rows. Bit-exactness is not a property of every shape: on the
  no-MSA prot leg the arms differ by 0.165 A on a target whose arms both already sit 7 A from the
  fp32 reference, and that leg is a documented bf16 floor whose verdict does not change. Reaches
  Boltz-2, BoltzGen and OpenFold3; Protenix-v2 and OpenDDE have wider pair tracks and keep today's
  height, because the budget was fitted at 128 channels and unbounded it kills every OpenDDE seed
  with an L1 circular-buffer clash.

- **Blackhole picks the confidence readback shape from its own part instead of the part the shape
  was fitted on, and saves 9.58 ms a fold.** The pTM/pAE/pDE head untilized and sliced on the card
  so only three channels crossed the bus, which wins on Wormhole: 2.097 MB in 17.500 ms against
  32.644 ms for the whole 16.777 MB tile. On Blackhole a row-major readback is layout-bound at about
  13 ms whatever its size, while the tiled readback of the full tile costs 4.419 ms, so the narrow
  shape lost by more than it won by elsewhere. Blackhole now moves the tile whole and slices on the
  host: 4.75 ms against 14.33 ms on the download stage at 512 residues, measured with both arms
  interleaved in one process against one device open. The head output is asserted identical on every
  fold, not just the first. No number the head reports changes, only which side of the bus slices.

- **Three eltwise chains our pinned TT-NN already fuses now run as one op each.** `x * scale + bias`
  becomes `ttnn.addalpha`, the gated-residual write-back becomes `ttnn.addcmul`, and an add whose
  only consumer is a layer norm is passed to the norm as its residual input
  (`TT_BIO_FUSE_SCALE_ADD`, `TT_BIO_FUSE_MASK_ADD`, `TT_BIO_FUSE_NORM_RESIDUAL`, all on by default).
  Eleven call sites across six models go through three helpers, so there is no per-model fusion code.
  The fused ops are closer to a float64 reference than the chains they replace, because a chain packs
  the intermediate to the tensor dtype and reloads it while the fused op keeps the product in an fp32
  register. `addalpha` is fused for fp32 operands only, and that restriction is the whole design: at
  fp32 both arms round identically, measured bit-identical at every call shape, and 1500 of the 1503
  calls a 298-residue fold makes are fp32. Fusing the other three, which are bf16, moved an OpenFold3
  structure 1.475 A, so they keep the chain and both affected models come back byte-identical,
  OpenFold3 `46fec3e5b027b36c` and Protenix-v2 `753f43c4f269e303` across every arm. Predicted saving
  67.0 ms of a 6.92 s Protenix-v2 fold and 73.9 ms of a 9.93 s OpenFold3 fold, summed from measured
  per-call times at the census shapes; that is under 1 %, below the 2.7-5.3 % A/A floor the
  298-residue fold instrument reaches, so no wall-clock fold ratio is claimed for it.

- **Six Wormhole size ceilings that read "unmeasured" now carry a measured number.** Walked on a
  Wormhole Galaxy chip: ESMC-300M and ESMC-600M take 69,632 residues and first fail at 73,728;
  SaProt-35M 73,728, SaProt-650M 65,537, SaProt-1.3B 57,344; ESMC-6B does 8,192 under `--fast`.
  BoltzGen reaches 14,786 target atoms with no failure found, so that number is the top of the ladder
  walked rather than a wall. OpenDDE and OpenDDE-abag still take 1,024 residues and their first
  failure is now measured at 1,088, DRAM fragmentation rather than one oversized tensor. ESMFold2's
  first failure moves from 1,057 to 1,056 and ESMFold2-fast's from 1,280 to 1,248, both refinements
  of the same wall. `tt_bio/size_limits.py` also gained an atoms denominator with its own dimension
  guard, so a 1,200-residue refusal can no longer offer BoltzGen as having room because its cap reads
  14,786 atoms.

- **Boltz-2 folds 1.0474x faster at 512 residues on Blackhole, with every atom unmoved.** The
  confidence head's pair input was assembled on the host and uploaded — 134 MB of fp32 at 512
  residues — and its pae/pde bin logits were downloaded whole. Both now happen on the card, where
  the trunk already left the pair tensor (`TT_BIO_DEVICE_CONFIDENCE` and
  `TT_BIO_DEVICE_CONF_HEADS`, both on by default), and the readback drops from 67.1 MB to 2.097 MB.
  The head runs after the sampler and its outputs are scores, so the parity claim is an equality
  rather than an Ångström bar: coordinates are bit-identical at 298 and 512 residues, max
  0.000000 Å. The confidence itself moves, in bf16 where the host used fp32 — per-atom pLDDT by at
  most 0.362 of 100 at 512 residues, 0.185 at 298. 16.537 s against 17.285 s, 8 paired folds an arm
  interleaved ABBA on one card under benchlock, all 8 pairs positive against a 1.00104x A/A floor.

- **Boltz-2 folds 1.0543x faster at 512 residues on Blackhole, byte for byte the same structure.**
  A triangle multiplication's channel move was followed by three eltwise passes over its result: a
  chunk and two sigmoid gates. Those now happen inside the move
  (`TT_BIO_REBLOCK_PERMUTE_GATED`, on by default), which reads the wide fused projection once
  instead of writing a full-width intermediate for three consumers to re-read. The fused pair was
  a measured LOSS when it first landed, +0.373 s a fold, and the reason was coverage rather than
  the kernel: the eligibility test required no pair mask, and Boltz-2 always passes one, so only
  64 of its 560 moves a fold could ever reach it and none of those were in the Pairformer.
  Applying the mask after the channel move instead of before
  (`TT_BIO_TRIMUL_MASK_AFTER_MOVE`, on by default) opens the path to a masked trimul, and the
  same kernel then reads 1.2981x and 1.3329x per triangle multiplication at 512 residues.
  Measured as a stack and not by summing: four arms of five folds each at 512 aa, 200 sampling
  steps, 3 recycles on one Blackhole card, baseline 24.083 s against 22.843 s with both on, and a
  baseline-repeat arm reading 0.9988x for an A/A floor of 0.125 %. It permutes and masks, it does
  no new arithmetic, so the bar is equality and it clears it: all twenty folds across all four
  arms wrote one CIF digest, `4f3995a69be5d610`, at one pLDDT, 0.849627, and the kernel itself is
  hash-equal against a negative control at both slice widths on ones and on random input
  (`perf/b2x_trimul/`, `perf/odde512/screen3.json`). Each triangle multiplication opts in
  separately, so a model whose shapes the fused reader cannot address keeps the separate ops.

- **Boltz-2 folds 1.0229x faster at 512 residues on Blackhole, byte for byte the same structure.**
  A triangle multiplication projects its gates and values in one matmul, and the channel move that
  consumes it reads a value slice and its gate slice back to back. Ordered by role those two reads
  were 8 tiles apart, which on Blackhole's 8 DRAM banks is one bank twice, so every pair serialised.
  Interleaving the four column quarters (`TT_BIO_TRIMUL_GP_BANK_SPLIT`, on by default) puts them 4
  banks apart: 1.5146x on the move, 17.7365 s to 17.3400 s at the fold, eight folds an arm
  interleaved ABBA with all eight pairs positive. It permutes a layout and no arithmetic, so the bar
  is equality: `torch.equal` at 8 shapes from 298 to 640 residues against a negative control, and
  one CIF digest across all sixteen folds of both arms at 512 residues and all sixteen at 298.
  Wormhole has 12 DRAM banks and never had the collision; the reorder is free there.

- **Boltz-2's Pairformer trunk runs 1.01492x faster at 512 residues, byte for byte the same
  structure.** Three tensors that were crossing DRAM for no reason now stay in L1. A triangle
  multiplication's pair mask is a broadcast operand, so the channel-blocked multiply re-reads it
  once per channel block rather than once, and at 0.52 MB it buys back a whole pair tensor's worth
  of DRAM reads (`TT_BIO_TRIMUL_MASK_L1`, on by default). The starting triangle attention's output
  projection and the pair transition's assembled result were both written to DRAM and read
  straight back by the residual add that follows them, so both producers now write to L1
  (`TT_BIO_RESIDUAL_L1`, on by default). Measured as one arm rather than summed: eight folds a
  side at 512 aa interleaved ABBA in one process, Pairformer block wall 9.5479 s to 9.4087 s, all
  eight paired ratios positive against a same-arm floor of 1.0042x. On the whole fold that is
  17.736 s to 17.6325 s, 1.00748x, which is inside the fold wall's own 1.01483x floor at this
  size — the trunk is where these act and where the number is worth reading. All sixteen timed
  folds wrote one CIF digest and one plDDT in both arms, and 298, 768 and 1024 aa each wrote a
  single digest across both arms with peak DRAM moving at most 0.003 %. Both are gates: each site
  asks whether the tensor fits at the live grid and leaves it in DRAM when it does not, so the
  residual placement simply stops engaging above 512 residues instead of failing there.

- **Boltz-2 folds 1.0178x faster at 512 residues, byte for byte the same structure.** Three layout
  changes inside the triangle multiplication, measured as one arm rather than summed. It no longer
  materialises a 16.8 MB channel-axis copy of a mask that the default route never reads, and it
  hands its operand transpose to the matmul through `transpose_a` / `transpose_b` instead of running
  a separate transpose op first (`TT_BIO_TRIMUL_MM_TRANSPOSE`, on by default), which deletes 134.7
  MB of allocation per pairformer block at 512 residues and reaches every trimul matmul at 512 and
  298 residues alike. Four rounds with the lead reversed each round, base slower in all four,
  per-round ratio mean 1.01780x; all 32 timed folds across both arms write one CIF digest,
  `a91aa44441f0d9c5` at pLDDT 0.842856, so the fold is byte-identical to the tree before any of the
  three. `TT_BIO_TRIMUL_MM_TRANSPOSE=0` restores the separate transpose; `--fast` keeps it anyway,
  because transposing inside the matmul re-quantises a block-float tile.

- **Boltz-2 folds 1.0048x faster at 512 residues on Blackhole, and its coordinates do not move.**
  The diffusion step's token attention now sizes its query chunk to the card's compute grid instead
  of a fixed cap (`TT_BIO_SDPA_GRID_Q_CHUNK`, on by default, every model on the fused SDPA path).
  At 512 aa that attention goes from 256 query rows to 128, so it fills 64 work units on 110 cores
  where the fixed cap filled 32, and runs 1.13x faster on all 4800 of its calls a fold. Two
  independent 28-fold sessions read 1.00496x and 1.00479x, each clearing its own A/A floor.
  Bit-exact: `torch.equal` and max abs 0.0 at every call site, one CIF digest across all 84 timed
  folds. The atom attention's 32 query rows are a single tile with nothing to split, so its 1200
  calls a fold keep the shipped chunk. The ratio is a Blackhole number and does not transport,
  because the win is occupancy and occupancy depends on the grid. `TT_BIO_SDPA_GRID_Q_CHUNK=0`
  restores the fixed cap.

- **Boltz-2 folds 18.773 s to 17.989 s at 512 residues, and its coordinates move.** The diffusion
  conditioning's pair track now runs on the card, where the trunk has just left the pair tensor,
  instead of pulling that tensor back to the host three times (`TT_BIO_DEVICE_CONDITIONING`, on by
  default, Boltz-2 only; BoltzGen never asks the trunk to keep the tensor and does not get it).
  Median ratio 1.04358x against a 0.99824x A/A floor, both arms interleaved in one process on one
  card under benchlock, every device fold in the run faster than every host fold in it. Not
  bit-exact: the device does in bf16 what the host did in fp32. Scored against the experimental
  structure 1HCL over four seeds an arm, native CA-lDDT goes up on both pseudo-domains at 512
  residues, 0.93732 to 0.94036 and 0.91573 to 0.91860, and is flat at 298, 0.96742 against 0.96741.
  Three of the four seeds move 0.15-0.29 Å per pseudo-domain against a 0.97-1.87 Å seed floor; the
  fourth moves 1.26-1.51 Å and is a basin the device arm puts back with the rest, not a loss.
  `TT_BIO_DEVICE_CONDITIONING=0` restores the host path and the previous coordinates.

- **A full box of concurrent folds gets 1.4 % more throughput, and a single predict is unchanged.**
  When the thread split leaves each per-card worker two host threads or fewer, tt-bio now tells the
  worker's OpenMP pools to park instead of spinning through the ~200 per-step device syncs a fold
  blocks on (`OMP_WAIT_POLICY=PASSIVE`, `GOMP_SPINCOUNT=0`, `KMP_BLOCKTIME=0`). On a 32-chip Wormhole
  Galaxy with 32 concurrent 512 aa folds that is 1789.4 to 1813.9 folds/hour against a 0.35 %
  same-configuration floor, bit-exact, both arms writing one CIF digest. Above two threads a worker
  still has a spare core to absorb the spinning and parking costs more wake latency than it saves,
  so it stays off there. Set any of the three yourself and tt-bio leaves all three alone.

- **Boltz-2 folds 1.0157x faster at 512 residues, byte for byte the same structure.** Three trunk
  levers go on by default, all of them reading the normed pair tensor fewer times. A triangle
  attention projects its query, key, value and gate in one pass instead of two
  (`TT_BIO_TRIATT_FUSED_QKVG`) and takes the pair-bias projection into that same pass
  (`TT_BIO_TRIATT_FUSED_QKVGB`), so 67.1 MB at 512 residues is read once instead of three times; a
  triangle multiplication computes its output gate as a second output of its input projection
  (`TT_BIO_TRIMUL_FUSED_GOUT`). 19.336 s to 19.0375 s, eight folds an arm interleaved ABBA, all
  eight pairs positive against a 1.00805x worst-case A/A floor, and 1.05106x on the pairformer block
  where the reads are. A fused pass holds a wider weight and a wider result, so peak device memory
  rises 11.7 % at 512 residues and 27.5 % at 1536; no size refused an allocation on a 31.87 GiB part.
  Two shapes decline by design and stay on the path they were on: chains of 32 residues or fewer keep
  the separate bias projection, which is what makes `TT_BIO_TRIATT_FUSED_QKVGB` bit-exact at every
  length, and above roughly 1024 residues the trimul gate declines because the input projection runs
  a multi-iteration channel loop that would recompute it.

- **The MSA track runs 1.01606x faster, and every model on it folds byte-identically.** It computes
  all of a layer's attention-head row weights from one projection of the pair tensor instead of one
  projection per head (`TT_BIO_PWA_BATCH_HEAD_WEIGHTS`, on by default). 1.8678 s to 1.8371 s on one
  Blackhole processor, median of twelve folds, all six paired reps positive and the arms fully
  rank-separated against a 1.00859 A/A floor; 1.03672x on a single MSA layer on Wormhole, where the
  track costs twice as much. That is about 0.03 s of a Boltz-2 fold, too small for the fold wall to
  resolve, so no fold ratio is claimed for it. Boltz-2, Protenix-v2 and OpenFold3 each write one
  structure in both arms at 512 residues, with the number of batched projections recorded beside the
  digest so a match cannot pass vacuously. Head counts above 32 keep the per-head loop.

- **Boltz-2 folds 1.0199x faster at 512 residues, byte for byte the same structure.** The atom
  transformer builds each attention key window by slicing the atom sequence instead of selecting it
  with a matrix multiply (`TT_BIO_ATOM_SHIFT_GATHER`, on by default). 19.8545 s to 19.4680 s, 20
  folds an arm, all 10 paired reps positive; the whole gain is in the sampling stage, 1.07562x.
  tt-bio decides on the selection matrix and not on the shape of it, reconstructing the matrix a
  centred sliding window would produce and comparing it entry by entry once per fold, 2.6 ms of host
  time at 512 residues, so a model whose atom attention selects a different key set keeps the matrix
  multiply.

- **Boltz-2 folds 1.008x faster at 512 residues, and its coordinates move again.** Its diffusion
  conditioning now builds its per-layer bias stack in one pass instead of one call per layer
  (`TT_BIO_FUSE_BIAS_STACKS`, on by default, Boltz-2 only — BoltzGen inlines its own conditioning
  loop and never calls this path). Not bit-exact: a 298-residue control moves 0.218 Å all-atom
  against a 0.35 Å bar, pLDDT by 0.0026. Two bit-exact kernel levers land alongside it and apply to
  every model on the affected paths: the fused SDPA's mask and running-sum/max adds now batch
  several tiles per pass instead of one (`TT_BIO_SDPA_ADD_GRANULARITY`, 1.03x on Blackhole, 1.03x on
  Wormhole), and the Blackhole channel-gating kernel now acquires its destination register several
  tiles at a time (`TT_BIO_GATE_GRANULARITY`, default 2). Banked end to end: 1.00814x on the fold.

- **Boltz-2 folds 1.105x faster at 512 residues, and its coordinates move.** Two diffusion levers
  that shipped off are on by default. The token-level DiT attention runs as one fused SDPA instead
  of materialising a 16x512x512 score matrix and reading it back, and the atom axis is sized on the
  real atom count, 4480 at 512 aa, instead of assuming every token is a tryptophan, 7168 -- which
  takes the atom transformer from 224 attention windows to 140, of which 95 never held an atom.
  22.195 s to 20.079 s on the fold and 1.400x on the diffusion sampler, n=3 per arm interleaved in
  one process on an idle card against an A/A floor of 0.19 %. The two are independent: worth
  1.100 s and 0.997 s alone, 2.116 s together.

  **A Boltz-2 prediction returns slightly different coordinates after this release.** The fused
  SDPA holds its exponentiated scores in a bf16 buffer, so it is not bit-exact. On the monomeric
  298-residue control it is 0.1775 A CA and 0.3837 A all-atom, inside the 0.35 A CA bar that was
  fixed before the measurement, and plDDT goes up rather than down, 0.909487 to 0.913597. The atom
  bucket is byte-identical at 298 aa and reassociates one matmul's contraction at 512 aa. Nothing
  else moves: OpenFold3 and Protenix-v2 both fold byte-identically with the two flags forced on,
  which is what the levers being Boltz-2-only predicts. `BOLTZ2_TOKEN_DIT_SDPA=0` and
  `TT_BIO_ATOM_AXIS_BUCKET=0` restore the previous paths.

- **`TT_BIO_TOKEN_BUCKET=0` no longer crashes Boltz-2 at an off-lattice token count.** With the
  token bucket off the diffusion path asked for `tokens * 14` atoms, and 298 tokens give 4172,
  which the 32-atom attention window cannot partition: the fold died on `Invalid arguments to
  reshape` before the first sampling step. The atom bucket above is a multiple of 32 for any
  composition and closes it by construction, so the two things `docs/size-generality.md`
  recommends -- an off-lattice rung and the fleet-wide bucket off switch -- can now be used
  together.

### The release gate itself

Run on qb2 (`tt-quietbox2`), a four-chip Blackhole p300c box, from a venv built out of this tree
and resolving the `pyproject.toml` ttnn pin (0.68.0). The gate scores the checkout, not an install.

**Implementation parity: PASS.** 43 legs, 38 PASS, 4 GAP, 1 PASS-caveated, 1 blocked on a missing
fixture, 4 h 7 min wall. Every one of the four GAP legs (`boltz2-prot-nomsa`, `boltz2-9ncy-nomsa`,
`openfold3-7xi5-notmpl`, `af2ig-trunk-device`) reproduces the deviation already committed for it, so
none is new drift. Eight legs came in better than their committed gap: all three MSA Protenix-v2
legs, three Boltz-2 affinity legs, and both OpenDDE legs.

The three ESMFold2 legs are worth naming because they were red four hours earlier in the same
release. `scripts/esmfold2_e2e_parity.py` called `from_pretrained` without a `revision=`, so it
fetched whatever `biohub/ESMFold2` served that minute and crashed on a config key the checkpoint
does not have. The 09-14 fix that pinned every other ESMFold2 call site had missed this one and two
siblings. Pinned, and the legs now score plddt PCC 0.9979 / 0.9981 / 0.9988 against reference.

**Performance: PASS.** All 20 recorded p300c models inside the +-15 % band, on one chip with no
co-tenant on it. The card ran at a median AICLK of 1350 MHz through the arm (2 s telemetry,
n=534, p10 800 MHz, those being the idle gaps between models), so these are full-clock numbers and
not a low-clock artifact. Best: BoltzGen +10.0 %, Boltz-2 +9.5 %. Worst: RF3 -14.5 % and RFD3
-9.0 %. RF3 is a single-shot leg one noise draw from the threshold; it is inside the band and is
reported as a screen, not re-run, and not treated as a regression.

**UX: PASS.** Every CLI surface cleared progress output, parse and results/manifest shape across
the fold, design and affinity entry points.

**Packaging: PASS.** The recursive kernel globs still resolve and no data file is dropped from the
wheel.

**Test suite: 3682 passed, 3 failed, 133 skipped** with a device attached. All three failures are
the p150a baseline-coverage gap described below, and one of the three is derivative of the other
two by its own message. Nothing red points at a Blackhole cell or at model code.

**Capacity.** The two p300c OpenDDE cells that existed nowhere are now measured and recorded. The
arm still exits non-zero on the 15 stale p150a cells, which is the structurally unavailable column
below and not this run s work.

**Size ladder: re-recorded.** The previous p300c baseline predated two of this release's own
default flips, so every model drifted against it in the lever census while completing every rung.
Per the release checklist a perf lever may not ship default-ON on the strength of one sequence
length, so the baseline was re-measured on this tree rather than compared against a stale one.
Re-recorded 2026-09-17 20:22Z-23:31Z on one Blackhole card at a sampled 1350 MHz with nothing else
on the board, rc=0: all nine ladder models walk 256 through 1024 tokens (RF3 to 1088) and no rung
lost the ability to complete. The 182 dark levers that re-record surfaced each carry a written
exemption naming the code line that declines them and a control from the same baseline showing the
lever alive somewhere it should be. The baseline was then verified by a fresh CHECK against it,
and the CHECK is clean: nine of nine models pass with no lever finding at all, so the 450 findings
against the old baseline were the stale baseline and not drift. It ran in two pieces, eight models
at 02:14Z-02:44Z on 2026-09-18 and OpenBind at 03:37Z-03:56Z, because one OpenBind fold hit a
known Blackhole host-spin wedge and the chip it ran on then stopped reporting telemetry. OpenBind
was re-run whole on a second chip of the same part and walked every rung, 6.6 s at 256 tokens to
160.4 s at 1024, matching the baseline at each. Both pieces ran at a median 1350 MHz with nothing
else on their board.

### What this release does not cover

- **No Blackhole p150a capacity or size-ladder baseline was re-recorded.** The one reachable p150a
  box was carrying other device work through the release window, so a baseline taken on it would
  have been contended, and the only other p150a is the card root-caused on 2026-08-17 as
  silently miscomputing matmuls at a low, location-keyed rate. Recording a release baseline on it
  would put a known-bad card into the file every future release is scored against, so the p150a
  cells still carry v0.8.0 numbers and 15 of them are stale. Blackhole (p300c) coverage is complete,
  and every default that flipped in this range was measured on Blackhole.

  This is the whole of the host suite's remaining red. Three tests fail and all three have that one
  cause: `test_a_moved_ceiling_re_runs_the_capacity_gate` (the 15 stale p150a cells),
  `test_every_recorded_card_covers_every_rung_the_ladder_walks` (5 p150a models with no cell at 896
  or 1024), and `test_this_file_does_not_break_the_files_that_run_after_it`, which is derivative and
  says so in its own message. Nothing red points at a Blackhole cell or at model code. The fourth
  failure this release started with, `test_every_runnable_model_has_a_recorded_cell`, is fixed: the
  two p300c opendde cells it wanted were measured and recorded.

- **The `protenix-9ncy-msa` parity leg has no reference structures** in the `parity-fixtures-latest`
  asset at this commit, so it reports BLOCKED-REF-REGEN-NEEDED instead of a verdict. A reference has
  since landed on main (994ae7b14) and will be scored in the next release.

- **Eleven of the twenty p300c perf-baseline cells resolve at the card fallback**, whose own note
  records them as stale low by 25-397 %: boltz2, boltz2-affinity, boltzgen, esmc-300m,
  esmc-300m-single, esmc-600m, esmc-6b, esmfold2, esmfold2-fast, nesso1, rf3. At the +-15 % gate
  threshold a regression smaller than that existing gap is not detectable for those models. The
  other nine resolve at the machine layer and are 6 to 16 days old.

- **The capacity gate reduces coverage in four named ways**, by its own report: diffusion_samples=1,
  a committed MSA rather than a fresh search, target-first (1536 runs first and a pass ends the
  cell), and a polymer-only fixture, so the ligand-token path is untested at any size.

- **opendde and opendde-abag report FAIL at the capacity gate's fixed 1536-token bar.** The engine
  caps opendde at 1024 on Blackhole because 1536 was measured to freeze the trunk, so it declines
  the bar before any block runs. That is a shipped limit reported at a bar above it, not a
  regression.

- **Seven commits that are on main are not in this tag** (eab845ad1 and its ancestors): the C10
  lever corpus under perf/, the protenix-9ncy reference fixture, and three reference-harvest
  scripts. None of them changes anything under tt_bio/. They were left out because the parity
  record is bound to a sha256 over tt_bio/ + scripts/, and pulling them in would have discarded a
  4.5 h parity run for no user-facing change.

- **Outside the gate entirely:** the hosted JapanFold service, tt-metal/ttnn itself, and any model
  weights fetched from a third-party hub at run time.

- **RF3 came in at -14.5 % against a +-15 % perf threshold.** It passes, and the arm ran at a
  median 1350 MHz with no co-tenant on the chip, so it is not a low-clock artifact. It is still a
  single-shot leg one noise draw from the band, and it was not re-run. Treat it as a screen rather
  than a clean bill of health for RF3 throughput.

- **Only the p300c size-ladder baseline was re-recorded, not p150a.** Same reason as the capacity
  column: no trustworthy p150a card is reachable. The p150a ladder rows still carry v0.8.0
  numbers.

- **The published 512 aa perf page is a 2026-09-13 cell, not a measurement of this tag.**
  `TT_BIO_TRANSITION_L1_ROWS` landed on 2026-09-15 and is worth 1.023-1.035x at 512 aa on
  Blackhole, so the page understates current speed rather than overstating it. Refreshing the
  p150a column needs a p150a this fleet cannot currently reach. Nothing on the page moves from
  the fused-attention default flip: that route is offered only above 1024 tokens, and the
  re-recorded baseline confirms it at 0 served across every 512 aa cell.

## [0.8.0] - 2026-09-10

### Added

- **`modifications:`, `templates:` and `--max_msa_seqs` reach the models that were dropping
  them.** The capability pass below refused these rather than let them be dropped silently;
  three of them are now honoured instead. A `modifications:` block folds as the modified
  chemistry on protenix-v1/v2, opendde, opendde-abag, openfold3 and openbind: Protenix and
  OpenDDE tokenize the modified residue per atom from its CCD component (AF3 SI 2.6), the OF3
  family passes it as upstream's own `non_canonical_residues`. Folding a 53 aa chain with
  `{position: 13, ccd: SEP}` writes a real phosphoserine, 10 atoms and one phosphorus, against
  a plain fold with no phosphorus at all. `templates:` now builds real template features for
  protenix-v2, opendde and opendde-abag, whose trained 2-block template pairformer stack had
  only ever been handed all-gap dummy features; it takes the same precomputed alignment `.npz`
  OpenFold3 already reads, so one template file works on all five. On upstream's own 1y57 case
  a templated fold lands 5.52 A from the template against 21.69 A templateless (opendde) and
  11.11 A against 19.26 A (protenix-v2). It stays refused on protenix-v1, whose v0.5.0
  checkpoint ships an empty template stack and can only drop one. `--max_msa_seqs` caps the
  alignment on protenix-v1/v2, opendde, opendde-abag and rf3, and on openfold3/openbind, which
  read an env var and never the flag. Every MSA fold now writes the depth it actually used
  (`msa_depth`) into `results.json`, where `msa: true` used to say only that an alignment
  existed.

### Fixed

- **`--output_format pdb` no longer fails on a chain id longer than one character.** A FASTA
  with bare `>sample_03` headers folded to completion on device and then died in the writer with
  "Some chain IDs exceed 1 character", after the whole fold had been paid for. The PDB chain
  column is one character wide, and the three writers disagreed about that: the esmfold2 path
  raised, while the boltz2 and BoltzGen writers dropped a long name into a one-wide field, which
  pads but never truncates, and shifted every column after it without an error. Chain ids are now
  rewritten `A`, `B`, `C`... in first-appearance order, a residue name longer than three
  characters (a five-character CCD code, 1512 of them exist) is cut to three, and everything
  renamed is listed in a `REMARK 999` block at the top of the file. A structure whose names
  already fit is written exactly as before and carries no remark, and `cif` output does not
  change at all: it has no width limit and keeps the names you submitted. Past 62 chains a PDB
  cannot hold the ids at all, and the writer now says so and names `cif` instead of failing
  inside biotite.

- **A fold stopped by a signal now says so, instead of ending the run with `exit 0` and no
  reason.** rf3 at 1536 tokens went from `trunk 3/10` to gone in 30 seconds after eight minutes
  of folding, returned 0, wrote no results row and left `structures/` empty, and the CLI answered
  "The worker's own traceback above says why" with nothing above it. The worker turned SIGTERM and
  SIGINT into a `KeyboardInterrupt` and then swallowed it wherever it landed. That arm has to
  exist, because sending SIGINT is how the CLI ends a run whose jobs are all done, but it could
  not tell an idle worker being asked to stop from one being killed halfway through a fold. It
  now tracks the job it is computing: between leases nothing changes, and mid-job it completes
  that job as failed so the run reaches a terminal state instead of leaving the CLI polling a run
  no worker will ever finish, names the signal on the launcher's real stderr, and exits
  `128 + signum` (143 for SIGTERM, 130 for SIGINT) so a caller reading return codes can tell a
  killed fold from a clean stop. Those two join the codes already in use: 75 for a card held by
  another process, 70 for an orphaned worker. The dispatcher's message no longer promises a
  traceback either, since a signalled worker prints one line and no trace; it names what each
  exit code means instead. Who sent the signal in the rf3 case is not yet established, and the
  next occurrence now reports it.

- **An input a model cannot honour is now refused by name instead of dropped.** The one
  YAML/FASTA reader accepts more than any single model can use, and what each model did with a
  key it cannot honour was decided in five separate validators wired per model. Everything
  outside that wiring was accepted, discarded, and reported as success. `modifications:` was
  dropped by protenix-v1/v2, opendde, opendde-abag, openfold3 and openbind, so the fold
  returned the unmodified residue: `build_complex_features` has no argument for it and the
  OpenFold3 query hardcodes `non_canonical_residues=None` against an upstream field that
  exists. `templates:` was dropped by protenix-v1/v2, opendde, opendde-abag, rf3 and esmfold2,
  including on two checkpoints that ship a real template pairformer stack. A `constraints:`
  block was dropped by esmfold2, which never read it. `properties: affinity` produced nothing
  and said nothing on protenix, opendde, rf3 and esmfold2, and a top-level `constraints:`
  block did the same on nesso1. An unrecognized key was dropped anywhere it appeared, so
  `protien:` folded the complex one chain short and `constrains:` folded without the covalent
  bond. `--single_sequence` was a silent no-op on esmfold2, which resolves its own MSAs, so a
  pinned or cached alignment still reached the fold. `--write_pae` wrote nothing on esmfold2
  and rf3, `--write_pde` nothing on protenix, and `--max_msa_seqs` nothing on protenix,
  opendde or rf3. What each model honours is one table now (`tt_bio/capabilities.py`), with
  three verdicts: honoured, refused when dropping it would change the structure, and a warning
  when it would only omit an output. Refusals name the models that do honour the key, derived
  from the table, and land before the weights download and the first device open. The published
  matrix is `docs/model-capabilities.md`, generated from the same table.

- **`tt-bio saprot` takes `--foldseek`, and no longer prefers one machine's conda prefix.**
  `_FOLDSEEK_BIN_CANDIDATES` listed `/home/ttuser/miniforge3/envs/foldseek/bin/foldseek` ahead of
  PATH, so on any host where that path exists the shipped package silently ran that binary instead
  of the one the user installed. Discovery is now `--foldseek`, then `FOLDSEEK_BIN`, then PATH, and
  a path given explicitly has to be there: falling back to PATH after a bad `--foldseek` would run
  a different binary than the one asked for. Same 3Di tokens either way, verified on a 118-residue
  structure.

- **RFD3's ligand, enzyme and symmetric-oligomer modes do run from a real PDB, and the docs said
  they did not.** `docs/rfd3-design.md` marked all three "Not yet (`NotImplementedError`)" for real
  `--from_pdb` input. Run from the port's own reference structures they all complete and write a
  structure: `IAI.pdb` with `ligand: IAI` (873 atoms), `M0255_1mg5.pdb` with `ligand: "NAI,ACT"` and
  four catalytic residues in `unindex` (898 atoms, the 48 ligand atoms placed at their input
  geometry, one rigid shift, per-axis spread 0.0), `6t8h_C3.pdb` at `C3` (three 100-atom subunits
  plus one copy each of the two `is_unsym_motif` DNA chains), `1j79_C2.pdb` at `C2` with
  `ligand: "ORO,ZN"` (two subunits, each with its own 13-atom ligand chain). Two of those four
  specs could not run at all: `allow_ligand_on_existing_chain`, an upstream passthrough field every
  real enzyme and symmetric-with-ligand example sets, was refused as an unknown key. It is accepted
  at `true`, which is what this port does anyway, and refused at `false`. A refusal that stays real
  says so with the condition: a heteromeric symmetric input now reads "symmetry needs exactly one
  protein entity with 2 identical-sequence chains in the input ...; this structure has entities of
  [2, 2] chain(s)" instead of an internal function name and a pass number, and RFD3 refusals reach
  the CLI as one `Error:` line rather than a traceback.

- **A mistyped `--config` key for a BoltzGen step is refused instead of ignored.** `--config
  design not_a_real_key=5` deep-merged the key into the step's YAML and ran the whole pipeline at
  the default, because `Predict.__init__` keeps a `**kwargs` catch-all so old configs still load.
  A correct key visibly lands (`sampling_steps=40` changed the written config from 500 to 40), so
  from the outside a typo and a real override looked the same. The schema was already there: a
  step config is a `_target_` tree and `instantiate` hands each node's keys to that class as
  kwargs, so `check_overrides` validates every override against the constructor signature at its
  node, names the key it thinks you meant, and lists what that level accepts. There is no key list
  to maintain, and the pipeline's own internal overrides (a dozen per step, `data.cfg.multiplicity`
  through the filter's `outdir`) go through the same check. Refusal lands at configure time, so a
  typo in the `analysis` step costs nothing instead of the design and folding steps ahead of it.
  Two dead knobs fell out of it: the `trainer` node, which nothing on Tenstorrent reads (upstream
  drove Lightning DDP, tt-bio splits designs per card in the distributed path), and the two keys
  the `--config` help text used as its example, `num_workers=4` and `trainer.devices=4`, neither of
  which ever landed. BoltzGen CLI input errors also print `Error: <what>` and exit 1 now instead of
  a traceback.

- **A design spec key the model will not read is now an error, not a default.** An RFD3 spec with
  and without `select_hotspots` produced a byte-identical CIF at the same seed, and a PXDesign run
  with `hotspots: [9001, 9002]` produced coordinates byte-identical to a run with no hotspots
  block: a full-cost design that answers a different question than the one asked, with nothing
  said. Fifteen RFD3 InputSpecification fields were in that state, because the features they feed
  (`is_atom_level_hotspot`, `active_donor`, `active_acceptor`, and `ref_atomwise_rasa` outside a
  ligand) are hardcoded zero. Both readers now refuse by name, with the reason, before a device
  opens, through one helper beside the YAML loader that already existed for the same reason;
  BoltzGen's spec parser already did this and is the model they follow. PXDesign also refuses a
  hotspot number that names no residue, showing the `label_seq` range it matched against, since the
  usual cause is author numbering. A spec that only spells out defaults still runs, and designs
  that were already valid are unchanged byte for byte. `select_fixed_atoms: {"A5": "BKBN"}` now
  resolves to N/CA/C/O instead of raising "BKBN shorthand for ligand atoms" on a protein residue.

- **SaProt puts each 3Di token on the residue it was computed for.** Foldseek reports 3Di only for
  the residues a structure resolves and returns the structure's sequence alongside; the reader
  discarded that sequence and reconciled the two by length, so an unresolved loop shifted every
  token after it. On a 117-residue structure missing three residues, 82 residues carried another
  residue's structural token and the run reported success. The 3Di string is now placed by matching
  the structure's own sequence, unresolved positions get `#`, and a structure that is not of the
  sequence passed is refused. A fully resolved structure is bit-identical to before. A `tt-bio
  saprot` run without `--logits` also no longer writes a manifest advertising a `[length, 446]`
  array it did not produce.

- **`--batch_size` says what it does.** `tt-bio embed` and `tt-bio saprot` claimed per-sequence
  embeddings are unchanged across batch size. Padding is masked and a sequence batched alone is
  bit-identical to `--batch_size 1`, but the batch's bucketed length sets the bf16 reduction order:
  a 37-residue sequence batched with a 200-residue one moves 3.1e-2, PCC 0.9987. Both help texts
  now quote that. `docs/boltzgen-design.md` showed `--steps analysis filtering`, which the CLI
  rejects; the option is comma-separated.

- **Every fold model shows its confidence stage, and the step-count help matches what the models
  run.** Only esmfold2 announced the confidence head; on the other five it displayed as the last
  diffusion step (13 s of a 233 s cold openfold3 fold). `--sampling_steps` said "every other model
  200" while rf3 has shipped 50 (49 executed) since its port, and `--recycling_steps` named
  openfold3 as the only model running recycles+1 when esmfold2 and boltz2 do it too — esmfold2
  shows "Trunk 0/11" for a documented default of 10. Both help strings are now generated from the
  tables that decide the values. huggingface_hub's "Fetching 6 files:" progress bar no longer
  writes carriage returns into a redirected log.

- **`--msa_endpoint` is refused where it does nothing, and its help lists rf3.** The help string
  was hand-written and omitted rf3, which reads the flag. Passing it with `--model boltz2`, which
  has no endpoint client, was accepted, suppressed the auto-detected local ColabFold DB, and the
  run then died after a full model load with "Missing MSAs" — telling the user they gave no source
  when they had given one. One list now drives both the help and an up-front refusal, so boltz2
  fails in 3 s at argument parsing instead of 24 s mid-run. The missing-MSA message also names
  `--msa_db_path` and `--single_sequence`, the two ways out it used to leave off.

- **The predict progress view no longer overstates what it knows.** Four things it got wrong,
  all found by watching real folds against their own event stream. Its table was five fixed
  columns totalling 88 cells, so in an 80-column terminal Rich clipped the bar and a finished
  fold rendered identically to a 92% one; the columns are now sized from the terminal. Its stage
  bands were a compiled-in table that fits no model: on a warm 20 aa esmfold2 fold prep is 43% of
  the work and the table budgeted it 6%, so the bar sat at 15% for the first half of every fold.
  It now charges each stage the seconds it takes and re-divides the bar from the first finished
  target on. The header counted finished structures only, so a single fold read `0/1 (0%)` from
  start to finish while its own bar was at 80%, and the ETA priced the one-off model load into
  every remaining target: on a two-target run with one target a second from done it said 55 s
  left. And every job announced an MSA stage, including single-sequence folds whose own
  `results.json` recorded `"msa": false`, while OpenFold3 ran its real MSA search under a
  `Featurize` label; the stage is now emitted where the search starts. Progress lines from a
  redirected run also go to stderr rather than mixing into the result stream on stdout.

- **Wormhole folds above 640 residues instead of hanging the chip.** Every target from 640 aa up
  split the Transition SwiGLU along the pair tensor's width, and that path wedged the card:
  protenix-v2 at 768 aa hung mid-fold on two different chips, at trunk recycle 6 and recycle 4, and
  the only recovery is a board reset. Neither arm hung on first touch and the two stopped in
  different ttnn calls (`ttnn.layer_norm` inside the W loop, and the fused triangle-multiplication
  tail), which points at allocator state rather than at one bad shape. Splitting bought nothing:
  both row-height budgets already scale the height as `1/width`, so the live L1 per chunk is the
  same number either way, and it added an extra slice and an extra full-width concat per row
  block, 288 device ops against 154 at that shape, on every Transition call of every recycle. The
  decision now comes from the L1 budget rather than a token count, and asks the one thing the
  row-height cap cannot absorb: does a single row at the full width already overflow the budget.
  No shipped shape reaches that, so on Wormhole the split is gone. Below the old 608-token
  threshold nothing changes: identical row blocking on all four pair channels, and identical
  structure digests at 256 and 512 aa against a pre-fix build. protenix-v2 now folds
  768 / 896 / 1024 aa (290.6 / 402.1 / 476.8 s) and openfold3 768 aa (227.0 s) where the shipped
  engine hung. Blackhole keeps the token-count threshold, which the budget this derivation rests
  on was never measured on, and the whole 1536-token Blackhole capacity baseline was re-recorded on
  the fixed engine to check that: all 15 cells came back with the same verdict and the same DRAM
  peak to the byte. Accuracy was checked above the old threshold as well as below it, where the
  identical digests only cover 256 and 512 aa: the `rf3-1024aa` gate leg folds a 997 aa crystal
  target on the fixed engine and lands 1.964 A from the crystal against a 4.0 A floor, where the
  shipped engine read 1.9687 A and the CPU reference itself reads 2.009 A.

- **Closing a device now actually frees the card.** `ttnn.close_device()` releases the device but
  not the process's claim on the chip -- tt-metal's own docs say so, and direct you to
  `ReleaseOwnership()`, which ttnn does not bind. Without it the UMD cluster, its two
  `/dev/tenstorrent/N` fds and the per-chip `CHIP_IN_USE` mutex all lived until the process exited,
  so `cleanup()` advertised the card as free while still holding it and the next process to open
  that card hung in `futex_wait` forever. A tt-bio process that folds and then keeps running held
  its card the whole time; running the test suite on a card could not finish, because any
  collection order that put an in-process device test before a device-spawning one stalled the run.
  Fixed in the one shared close path, so every model and tool inherits it.

- **Triangle attention on the fused kernel now pre-bakes the pair bias.** The fused kernel adds the
  bias before applying its scale, so it wants a bias already multiplied by `sqrt(head_dim)`. The
  fp32-softmax route did that; the fused route did not. Every model that ships
  `scale_pair_bias=True` had the multiply folded into its weights at load, so nothing shipped was
  affected -- the bug only bites a caller that passes `False`, and until RoseTTAFold3's template
  embedder and MSA module moved to the fused route in this release, no such caller existed. There
  it was worth 13.3x: 7ROA L117 scored 0.10683 A against its torch reference on the old route and
  1.41825 A on the fused one, back to 0.15238 A with the bias corrected.

- **`--debug` now reaches the spawned worker.** The stderr filter is skipped when `--debug` is in
  `sys.argv`, but a multiprocessing spawn re-execs python and the child's argv does not carry the
  flag, so the filter reinstalled itself in exactly the process whose stderr you asked to see. A
  worker traceback was swallowed and the CLI printed "the worker's own traceback above says why"
  with nothing above it. The decision is made once at import and passed down as
  `TT_BIO_DEBUG_STDERR`, which a spawn does inherit; set it directly to get the same effect
  without the flag.

### Changed

- **A PXDesign design at a given seed no longer depends on how many designs you asked for.**
  `--num_designs 1 --seed 5` and design 0 of `--num_designs 3 --seed 5` were 42.2 A RMSD apart,
  against 53.1 A for two genuinely independent seeds: a different design, not a drifted one. One
  design went through a `seed + k` per-sample loop, several went through a single `edm_sample`
  call that draws the whole batch from one stream. Design k now comes from `seed + k` either way.
  **A run that pinned `--seed N` with `--num_designs > 1` returns different designs after this
  release.** Design 0 is byte-identical between `--num_designs 2` and `3`, and 2.69 A from the
  single-design run, which is 20 diffusion steps of a differently-shaped device forward on the
  same trajectory; closing that last gap needs a batched forward bit-identical across the
  multiplicity dimension, which is a kernel property.

- **Protenix-v2's Wormhole ceiling is 1024 residues, up from 980.** Measured with the alignment
  depth the service actually serves, 8832 rows: 1024 tokens fold in 730.5 s and peak at 5.79 GiB,
  48% of a 12 GiB card. 1095 still runs the card out of DRAM. The row itself had said 1024 sat in
  an untested gap between the two, and the reason it stayed untested for a month is the Transition
  hang above: in that band the engine did not refuse the size, it wedged the chip.

- **OpenFold3 folds 1024 residues on a 12 GiB Wormhole card, up from 576, and OpenBind 960, up
  from 576.** Both walls were in the shared MSA track, and both were a whole-tensor shape rather
  than memory the model needs. `OuterProductMean` now blocks its `z` matmul on measured bytes
  instead of a token count and stops materialising the joined `a`/`b` form when DRAM refuses it;
  `PairWeightedAveraging` blocks its MSA-depth axis, gates in place, and accumulates heads in
  place instead of holding two whole copies of `m`; above 896 residues the MSA representation is
  never held contiguously; and the trimul in-projection narrows its group when DRAM refuses the
  allocation rather than throwing. Each site lets the device have the last word: the block shrinks
  on the allocator's actual refusal, so nothing is tuned to one sequence length.

  OpenFold3's ladder found no failure at all, so 1024 publishes as a LADDER TOP and the real
  ceiling may be higher. OpenBind's does fail, at 1024, so its cap is 960. OpenBind's number
  counts residues but the hardware counts tokens, and a bound ligand adds them: 960 holds for a
  ligand of roughly 64 atoms or fewer, and a much larger ligand can fail below it.

- **OpenDDE's 544 is a ceiling at one alignment depth, not an absolute one.** The cap did not
  move, but what it means is now written down. The L1 clash it comes from is about what else is
  resident, so a deeper alignment leaves more live and the same site clashes at a smaller residue
  count. One fixture walked at four depths folds past 1056 residues at 35 alignment rows and 832
  at 512 rows, and fails at 576 with the 8192 rows the serving platform sends. `size_limits.py`
  now records the depth each ceiling was measured at, and `TT_BIO_SIZE_LIMIT=0` still turns any
  refusal into a warning when you know your run is lighter than the ladder that set it.

- **A 1536-token capacity baseline on Blackhole, for the models that fit a 30 GB host.** This
  is capacity and not accuracy: it says the engine still allocates and completes at a size above
  every published Wormhole ceiling, at the alignment depth each model is served with. Eleven cells
  PASS on a p150a, boltz2 / rf3 / openfold3 / openbind / protenix-v1 / protenix-v2 / esmc-300m /
  esmc-600m / esmc-6b / saprot-35m / saprot-650m, with device DRAM peaks from 0.08 to 15.9 GiB.
  Four record `HOST_OOM` rather than PASS, esmfold2, esmfold2-fast, opendde and opendde-abag: they
  exhausted the recording host's 30 GB of system RAM before the card was the limit, so the card
  question is still open for them. `docs/capacity_gate_baseline.json` holds the numbers, and
  raising a ceiling now fails `tests/test_capacity_gate.py` until the gate has been re-run and
  re-recorded at the new size. That check was missing when the ceilings went to 1024 and three
  models broke in traffic.

- **RFdiffusion3 designs up to 704 residues on a 12 GiB Wormhole card, up from 490.** 704 is
  604 target residues plus a 100-residue binder, 6261 atoms, and it folds three times out of
  three in 148-170 s. The number holds only at the 100 diffusion steps a real run uses: a
  2-step run never passes `D_II_self`, so it never enters self-conditioning, and the same
  SwiGLU in the pair transition then asks for 33 554 432 B instead of 65 011 712 B. A ladder
  walked at 2 steps reported 992 and that is withdrawn -- 992 fails at 100.

  The first failure is 768, and it is a coin flip rather than a wall: the site wants two
  700 416 B per-bank buffers live at once against a 1 395 424 B bank, so it misses by 5408 B
  and whether the last one fits depends on what the preceding diffusion steps left behind.
  It folded twice in three attempts and still cannot be published, because a limit has to be
  a size below which everything works. The ceiling is therefore 704, the largest size below
  the *first* failure, the same rule OpenDDE's 544 follows.

  Getting there also needed the token initializer's atom-pair section row-blocked against
  the part's own DRAM: unblocked it dies at 640 residues on a 2 114 887 680 B request, and it
  is faster and lighter blocked (71.2 s against 124.5 s and 8.2 GB host RSS against 16.1 GB
  at 512 residues, same card, budget the only difference). Designs up to about 310 residues
  stay in a single block and so run the old path byte for byte; the five tensors the
  initializer hands the sampler are md5-identical at 128, 256, 480 and 512.
  `TT_BIO_ATOM_PAIR_BUDGET_BYTES=0` restores the unblocked path and its 640 wall.

- **RoseTTAFold3 folds 1095 residues on a 12 GiB Wormhole card, up from 627.** Neither wall was
  memory the model needs; both were shape choices, and the allocator's own byte counts name them.
  The template embedder and the MSA module were the last two triangle-attention sites still
  materialising the whole score tensor over the raw token axis, so 656 residues asked for a single
  2 369 912 832 B buffer at the first trunk step -- exactly `656 x 4 x 672 x 672 x 2`. Both now take
  the same fused attention the trunk's 48 blocks and the confidence head already use. Separately,
  the confidence head's global layer norm flattened the pair tensor to a single row, and a tile
  layout pads one row up to 32, so normalising a 0.10 GB tensor at 640 residues asked for
  3 355 443 200 B = `32 x (640 x 640 x 128 x 2)`. Folding that flatten into rows pads nothing.

  Measured with real alignments on one Galaxy card: 630 (22 936 rows), 656, 716, 796, 891, 980 and
  1095 (25 815 rows) all fold, at 76-82 pLDDT with zero backbone breaks, and 640 aa carries the
  deepest alignment walked at 27 317 rows. The same 640 aa target on the old route refuses
  3 355 443 200 B after 179 s, and 627 aa -- the old cap itself -- refuses 51 363 840 B at 99% full
  on a dedicated card while folding in 206 s on the new route, so the old ceiling was a
  fragmentation-adjacent pass rather than headroom. `tt_bio/size_limits.py` publishes 1095 as a
  LADDER TOP, not a wall: nothing above it has been run.

  Structures below the old ceiling barely move. The confidence-head change cannot move them at all
  -- it runs after the structure exists, and the coordinates come back bit-identical at 128 and
  256 residues -- and the attention change shifts CA positions by 0.057 A at 128 and 0.134 A at
  256, inside rf3's own run-to-run reference noise. Reported confidence does change above 128
  residues, and there the new reduction is the more accurate one. Speed below the ceiling is
  unchanged as far as this can be measured: two runs of one arm with byte-identical output differed
  by 31% at 128 residues, so nothing smaller than that is resolvable without a benchlocked
  protocol. Each change keeps a switch back -- `TT_BIO_RF3_TEMPLATE_FUSED_SDPA=0`,
  `TT_BIO_RF3_MSA_FUSED_SDPA=0`, `TT_BIO_RF3_GLN_ROW_FOLD=0` -- and those restore the old routes
  and the old ceiling with them.

- **A `cyclic: true` chain is now refused by `esmfold2` and `esmfold2-fast` too.** Every other
  model that cannot cyclise already refused it. ESMFold2 was the one path left that took the flag,
  dropped it and folded the chain straight, returning `status=ok`: `examples/cyclic_prot.yaml` came
  back with 21.8 A between the two ends it was asked to join. Such a job now fails with an error
  instead. For a cyclic peptide use `--model boltz2` or `--model rf3`, which honour the flag.

### The release gate itself

- **The AF2-IG device-trunk accuracy floor is re-recorded, and every record now names the Tensix
  grid it was measured on.** The committed floor was taken on 2026-08-21 with the template pair
  stack running in host torch bf16, six hours before that stack moved onto the card (24.302 s ->
  1.412 s, 17.2x). Card firmware then moved 19.8.1.0 -> 19.15.0.0, which takes the p150a Tensix
  grid from 13x10 to 11x10, and the leg is grid-sensitive exactly because the pair stack is now on
  the card: the same board scores 8 failing taps at 13x10 and 13 at 11x10. So the gate had been
  scoring an on-card 11x10 run against a host-arm 13x10 record and reporting the difference as an
  accuracy regression of the port. The new record is the configuration tt-bio actually ships,
  measured at 11x10, reproduced in two separate processes and on a second card. Running the leg
  with `--template-host` reproduces the old host arm and FAILs against the new record, which is
  what shows the floor still discriminates rather than having been widened until it accepts
  everything. A report whose grid has no record is a FAIL and not a pass: an unmeasured grid is not
  a blessed grid.

- **The size ladder is short, and this is what it covers.** Rungs are 256, 512, 640, 768, 896 and
  1024 residues. On p300c, esmfold2, opendde and protenix-v2 have all six; boltz2, nesso1,
  openbind, openfold3, protenix-v1 and rf3 have 256 through 768 and no 896 or 1024. On p150a, rf3
  has 256 through 1088 and esmfold2 and protenix-v2 have all six, while boltz2, nesso1, openbind,
  opendde and openfold3 are recorded only at a 13x10 grid, which the cards in this fleet no longer
  present after the firmware move above, so those cells are unmeasured at the grid that ships.
  protenix-v1 has no p150a record at all, and esmfold2-fast has none on either card. A missing rung
  is a cell nobody measured, not one that failed, so it is published here rather than held against
  the release; closing them is tracked as `tt-bio-size-ladder-regrid-11x10`.

### What this release does not cover

- **The protenix-v2 capstone on-device test does not run.** `scripts/protenix_fold_e2e.py` folds
  ten trunk cycles and 200 diffusion steps and then dies on the progress callback: the confidence
  stage added this cycle calls `progress_fn("confidence")`, while that script's own callback
  declares `step` and `total` as required arguments. The contract everywhere else in the tree is
  `fn(stage, step=0, total=0)` and both production callbacks honour it, so no fold a user runs is
  affected; what broke is the fixture. It is fixed on `main` for 0.8.1, together with making the
  test keep the subprocess's stderr, which is why a plain `TypeError` went unread across three
  release passes. Tracked as `tt-bio-protenix-capstone-progress-arity`.

- **`test_confidence_device_resident_parity` still fails**, at PCC 0.9807 against a >0.99 bar on
  `pae`, deterministic and digit-identical on two different cards. It covers the opt-in
  device-resident confidence path (`TT_PROTENIX_CONF_DEVICE=1`), which ships off, and it has
  failed at this value since v0.5.0.

- **The weights-download fixes are not in this tag.** Three commits landed on `main` after the
  gate of record finished: no download waits forever, one checkpoint can have several sources, and
  an aria2c preallocation no longer defeats the stall watchdog. Taking them in would mean tagging
  900 lines the gate never scored, and the hang they fix is equally present in 0.7.x. They ship in
  0.8.1.

## [0.7.3] - 2026-09-04

### Added

- **ESMFold2 folds protein-ligand cocrystals, and protein-DNA/RNA complexes.** The capability was
  in the upstream model the whole time and its featurizer is vendored intact; what was missing was
  entirely ours. ESMFold2 kept a second, protein-only input reader, so a `ligand:` / `dna:` / `rna:`
  entry was dropped without a word and the job reported success on a bare-protein structure. That
  reader is gone: `_read_bio_chains`, already shared by Protenix, OpenFold3, OpenDDE and OpenBind,
  now also carries `modifications` and is the only input parser, and `esmfold2_runtime.build_spi`
  is the only place a chain list becomes the model's input. A ligand is a CCD code (a list of them
  for a glycan chain) or a SMILES string, and the device path needed no change at all: a ligand is
  one more token per heavy atom on the same axis, which the bucket already reads off the featurized
  length. Measured on PDB 1FKG, FKBP12 (107 aa) + SB3, 140 tokens, on a Wormhole card: pLDDT PCC
  0.9992 and distogram relative L2 0.050 against the vendored torch reference, coordinates inside
  the reference's own seed spread, and the ligand 0.89 A from where the reference puts it. Against
  the crystal the device pose is 1.37-1.47 A with the reference's own at 1.43-1.62 A, and it
  recovers the crystal's binding-site residues. The protein alone, as a control, scores slightly
  *worse* on every parity metric, so the ligand costs no parity, and mean pLDDT rises 0.889 -> 0.931
  when SB3 is present, as it should for a real binder. Also closed a blind spot the work turned up:
  every row of the token-axis bucketing census fed a protein FASTA, so no model's ligand axis had
  ever been censused. See `docs/esmfold2-e2e-parity.md`.

- **tt-bio refuses a target it is measured not to fold, instead of crashing on it.** The per-model
  ceilings only ever existed in the serving platform, as a record of where a worker had been seen to
  die, so a CLI user who asked OpenDDE for 1024 residues got the crash itself: an L1 throw, an OOM,
  or a chip left wedged for the next job. They live in `tt_bio/size_limits.py` now and refuse before
  any device opens, naming the model, the limit, and any model that does take the input.

  Nothing here was measured by this change; every row is copied from the ladder that walked it. The
  table is Wormhole-only because nobody has walked a Blackhole ladder, and **on Blackhole this
  refuses nothing.** On Wormhole: `opendde` and `opendde-abag` 544, `openfold3` and `openbind` 576,
  `rf3` 627, `pxdesign` 768 target residues, `protenix-v2` 980, `rfd3` 490 motif plus designed,
  `esmc-6b` 1968. `boltz2`, `esmfold2`, `boltzgen` and `nesso1` carry no measured ceiling and are
  never refused, because absence of a limit is not a limit.

  A size that folds licenses nothing below it. OpenDDE folds 544, throws at 576, and folds 608
  again: the failure is an L1 static-CB clash that follows the padded tile shape and the core-grid
  split, and neither is monotonic in residue count. So each limit is the largest size below that
  model's **first** measured failure, and every row carries the size above it that was witnessed to
  fail. A ladder top with nothing above it says so rather than passing itself off as a wall.

  The limits were walked with an MSA, which is the default for the models that take one, and
  single-sequence is measurably roomier: OpenFold3 caps at 576 with an alignment and folds 768
  without one. So **`TT_BIO_SIZE_LIMIT=0` turns any refusal into a warning**, and the refusal message
  names it. The guard costs 202-323 microseconds at 128-512 residues, paid once per invocation.

- **`tt-bio design --model pxdesign --controller <url>` fans a design run across a fleet**, one shard
  per design. The flag used to be accepted and then dropped, so a fleet invocation cold-opened a
  device of its own and collided with the workers already holding every chip. Each shard gets
  `seed+k`, the same per-design seeding the local path already used. Measured on the Galaxy at 592
  tokens: 0.1186 s per diffusion step and 10.8 s of fixed per-process cost, so four designs at
  `n_step 200` batched into one shard take 96.2 s against about 35 s fanned out one per card. The CLI
  and each worker shard now run one `run_design` code path instead of two copies of it.

- **`designs.json` beside the design CIFs**, carrying each design's target fit RMSD, binder residue
  and atom counts and conditioned-token count, merged across fleet shards as each arrives. A binder
  backbone CIF has no sequence, no B-factor and no confidence score, so everything worth reading
  about a design used to reach stdout and nothing else.

### Fixed

- **`tt-bio embed` refused 50 sequences of 100 residues because it added them up.** Embed and SaProt
  run the trunk over each sequence separately, so what has to fit on the chip is the longest one, not
  the sum. A 50-record FASTA of 100 aa scored 5000 against esmc-6b's 1968 and was turned away though
  every sequence in it embeds in seconds. Those commands size on the longest sequence now, and the
  flat `{id: sequence}` YAML they document is read as well: the residue scanner looked for a
  `sequences:` key, found none, returned 0, and never refused a genuinely oversized 2500 aa sequence
  in that form. `predict` keeps summing, because one predict file is one complex whose chains fold
  together.

- **An empty or comment-only input YAML is a user error now, not an `AttributeError` from inside a
  parser.** `yaml.safe_load` returns `None` for such a file and five readers then reached straight
  for a key, so `tt-bio predict` on a commented-out YAML died naming nothing the user had typed. One
  of the five was the shared input path for boltz2, protenix-v1, protenix-v2, openfold3, openbind and
  opendde. There is one loader now, so a reader cannot forget the check by reaching for
  `yaml.safe_load` directly.

- **RF3 accepted `constraints:`, `modifications:` and `cyclic:` blocks in a YAML input and silently
  dropped them.** The YAML door builds an RF3 spec from chains alone, so none of the three ever
  reached the featurizer: they were accepted, dropped, and never mentioned. A dropped covalent bond
  changes the answer rather than omitting an output, so they are refused now. The model carries all
  three through its own JSON/CIF spec, which `featurize` reads directly; the README claimed the
  model's capability as the CLI's and now draws that line.

- **A pasted coordinates-only PDB no longer kills a PXDesign run in featurization.** A PDB with no
  SEQRES leaves every `label_seq` unset, so `int(res.label_seq)` died on `None` in three seconds. The
  featurizer falls back to the author numbering, which on such a file is the only residue number the
  user can see. Forcing 1..N was rejected because it would silently move every hotspot and crop on
  any PDB not numbered from 1. mmCIF inputs featurise bit-identically.

- **A transient controller read no longer kills a fleet design run.** A co-tenant's disk-full burst
  once killed 58 folds through transient sqlite `CANTOPEN`, and the fix wrapped `predict`'s poll in a
  private backoff. BoltzGen, RFdiffusion3 and PXDesign poll the same endpoint in the same shape and
  never got it, so the same burst still killed a fleet design run. The retry moved onto the client
  every reader goes through. GET only, where a replay is free; `/lease`, `/complete` and `/events`
  are POST and would double-serve a job. A 4xx is the controller's settled answer and fails
  immediately. The four fleet entrypoints also had four copies of the same "refuse zero workers"
  preflight in two wordings and two exception types; they are one function now.

### Changed

- **`ihm` is now a declared dependency.** `tt_bio/data/write.py` imports it directly and has only
  ever reached it through `modelcif`. Nothing to do on an existing install; a clean one no longer
  depends on luck.

### The release gate itself

`scripts/packaging_smoke.py` and `scripts/ux_regression.py` each got their first test suite, and
writing them turned up six real defects in the gates. The sdist membership test matched any tarball
member whose path merely ended with the file, so a copy anywhere in the tree satisfied it. The
`--fold` leg passed its YAMLs by path and read any failure that was not missing data as a pass, so
renaming an example would have printed three PASSes having run no model. That same leg paired
`FileNotFoundError` anywhere in the output with `/data/` anywhere in it, and every traceback frame of
a packaged run sits under `site-packages/tt_bio/`, so a user's own missing input file read as a
dropped package data file. The dependency check compared `pyproject.toml` against the wheel's own
metadata, which by construction cannot see a dependency nobody declared; it reads module-level
imports out of the source now, and that is how the missing `ihm` was found. The model-coverage check
built its covered set from a second expression over the same leg lists, so a model added to a leg
list and nowhere else counted as covered and never ran. And `_check_cif`'s warnings-as-errors wrapper
had never once fired, because `MMCIFParser(QUIET=True)` installs an ignore filter for that category
inside its own `catch_warnings` and the inner filter wins. `LEGS_EXEMPT` reasons are linted now as
well, so a dated or circumstantial exemption stops the gate instead of quietly excusing a leg. CI
runs the packaging gate on every PR, so an undeclared import fails on the PR that adds it instead of
at the next tag.

**Every `predict` leg is scored on backbone geometry and heavy-atom clashes**, not only on RMSD and
TM. A sample now fails on a backbone gap over 5 Å, on a chain keeping under 90 % of its CA-CA steps
inside the 3.60-4.10 Å band (85 % for a nucleic chain), or on more heavy-atom contacts under 2 Å than
the larger of two atoms and 2 % of its heavy atoms. OpenDDE shipped folds with 19 chain breaks and
9.5 % of heavy atoms clashing for nine days in August behind a green gate, because a global fit reads
none of that.

**P300c baseline coverage is closed.** `rf3`, `esmc-300m-single` and `nesso1` gained P300c throughput
baselines and two dead shadowed card-layer cells were removed. A bare
`perf_regression.py` on a P300c QuietBox now covers all 19 models with nothing missing a baseline:
19 of 19 resolved and 19 of 19 passed on the tagged tree, the three new cells reading -4.2 %,
+1.4 % and +1.4 %, and the two largest movers, OpenDDE and Protenix-v2, running 26.1 % and 17.5 %
faster than their recorded cells.

**ESMFold2-Fast has its own reference-parity leg**, four targets and five seeds through the same
harness ESMFold2 uses. Its structure agrees with the reference; its confidence does not, and the
cause is measured rather than guessed. The trunk's pair state differs from the reference by 12.1 %
relative L2, which is 3.4 % per trunk pass of ordinary bf16 arithmetic compounded over the four
passes of the recurrence. Substituting the reference's pair state into the device's confidence head,
everything else left as the device produced it, moves mean plDDT from 0.8977 to 0.9147, which is
71 % of the 0.0241 gap and lands inside the 0.9148-0.9171 three reference folds of this target
report. The head itself is exact, device and reference agreeing to 8e-6 on identical inputs, so there
is no formula to fix. Closing the rest means running the pair state above bf16, which is a
performance change and release-gated. The benchmarks page keeps flagging that row's confidence as
pending.

**PXDesign batching is confirmed on healthy hardware.** The batch-of-8 lever reads 1.2435x on a P300c
board, against 1.2463x from the first reading on a p150a whose matmuls are occasionally wrong.
Batches of 16, 32 and 64 all run and all read slower per design than 8.

### What this release does not cover

**Two parity legs were deliberately not run.** `protenix-hsa-msa` (585 residues) and the `capacity`
leg (1095 residues) both took the gate host hard-down during this cut, the first with no intervention
at all, and both are Protenix-v2 above roughly 500 tokens. The gate of record for this release is
therefore 41 of the 43 default legs. Protenix-v2 reference parity is covered here at 76 and 117
residues, which both passed; it is not covered above that. The Protenix-v2 code is untouched in this
window, so this is a gap in what was re-verified, not a change in what ships. Tracked separately.

**`af2ig-trunk-device` fails** against a floor recorded on a 13x10 board with the template on host,
from a gate host that is 11x10 with it on card: 13 of 94 taps, `pcc_min` 0.9960, envelope ratio
13.79. The numbers reproduce digit for digit on replacement hardware, which is what the standing
diagnosis predicts, and AF2-IG has no CLI path, so the floor stays as recorded rather than being
rewritten to turn the gate green.

**Two parity legs ship BLOCKED-REF-REGEN-NEEDED**, `protenix-9ncy-msa` and `protenix-v1-prot-msa`:
their reference CIFs were externalized, never published to the fixture release asset, and are gone
with the authoring worktrees. Protenix-v1's coverage this release is its accuracy floor, nine
size-ladder rungs, a UX leg and a perf cell, not its multi-seed reference parity.

**The three AF2-IG parity legs only run if you point `AF2IG_PARAMS` at the checkpoint by hand.** The
gate resolves that path itself instead of asking the weight registry, so the file
`tt-bio weights --download af2ig` fetches is not where the gate looks, and without the export those
legs report a missing checkpoint, which reads the same as not covered. The same defect was fixed for
RF3 and never generalised.

**The size-limit refusals are not exercised on hardware by this gate.** The table is Wormhole-only
and the gate host is Blackhole, where nothing is enforced, so the 54 tests that ship with the module
are the whole of its coverage here. The release gate's size ladder runs OpenDDE and OpenFold3 at 640
and 768, above both Wormhole caps, and is untouched for the same reason.

**The new `--controller` path and the `designs.json` write have no gate leg of their own.**
`ux_regression.py` scores `tt-bio design --model pxdesign` locally and that is the only coverage.

**The size ladder is red on nesso1's lever census, and only there.** Run three times alone on a quiet
host, nesso1's runtimes land on `docs/size_ladder_baseline.json` (4.6 / 8.0 / 10.2 / 13.6 s against a
recorded 4.64 / 8.07 / 10.22 / 13.64) and its 256-to-512 scaling exponent reads 0.79 to 0.80 against
a recorded 0.80. What does not match is the reject-clause census: two levers each pick up a second
decline reason. Both serve zero calls in the baseline and in all three runs, so no lever changed
state, and `tt_bio/tenstorrent.py`, the only file that defines either of them, has not changed since
the baseline was recorded. That baseline is a single fold whose own call counts jitter run to run, so
it holds whichever clause set that one fold happened to hit. Re-anchoring it on the replacement
QuietBox is a follow-up; a baseline does not get re-recorded inside a release cut to turn its own
gate green.

**The host suite passes 1741, fails 3 and skips 118.** All three failures are in the token-axis
bucketing file and none of them is a code defect. The OpenFold3 and OpenBind folds could not open the
card because the test ahead of them holds it inside the pytest process; run one at a time, both pass.
The third asserts that esmc-300m's logits are bit-identical between `Model.forward` and `_dispatch` at
a length already a multiple of 32, where the bucketing helper returns its arguments untouched and
`forward` is a passthrough into that same call. That control cannot hold on this path: six consecutive
`_dispatch` calls on identical input, `forward` out of the picture entirely, differ from one another
by up to 25 in logits and 1.1 in the embedding, on two different cards. The eager ESMC path is not
bit-reproducible run to run on Blackhole, so the test reads hardware jitter as a code change.
`tt_bio/esmc.py`, `tt_bio/token_axis.py` and the test itself have no commits in this release window,
and the ESMC parity leg, which compares against the reference within a tolerance, passes at 0.9996
per-residue PCC. Every skip prints its reason.
Twenty-five are upstream files this repo does not vendor and always skip. The rest are golden pickles
and port checkpoints for Protenix, OpenFold3, OpenBind and PXDesign that live in scratch paths
outside the weight cache and did not survive the 2026-09-01 QuietBox replacement, so those
component-level comparisons did not run here. Reference parity for the same models is covered by the
parity gate, which uses fixtures that are versioned.

**RFD3 block-sparse atom attention (`RFD3_BLOCK_SPARSE=1`) still ships ungated** and stays opt-in.

## [0.7.2] - 2026-09-01

### Added

- **Protenix-v1** — `tt-bio predict --model protenix-v1` folds proteins, DNA, RNA and ligands with
  ByteDance's own Protenix v0.5.0 base checkpoint. It is the same implementation Protenix-v2 runs,
  reading its own hyperparameters off the weights: half the pair width (128 against 256) and 4
  trunk recycles against 10, with no template stack. So it is the cheaper of the two by a wide
  margin at the same input, and MSAs are on by default as with the rest of the family. Apache-2.0,
  weights included. `--single_sequence`, `--diffusion_samples`, `--seed`, `--write_pae`, covalent
  `bond` constraints, `--fast`, `--trace` and multi-card fan-out all work as they do for
  Protenix-v2.

### Changed

- **RFdiffusion3's two fused attention levers now ship on.** `RFD3_SOFTMAX_PV_FUSED` multiplies the
  atom attention's softmax into the value tiles inside the kernel instead of writing a 294.3 MB
  score tensor out to DRAM and reading it back; `RFD3_FC1_SPLIT_SILU` lifts the pair Transition's
  silu out of the fc1 matmul so the result stays in L1. Together they are worth **1.0671x**, or
  **6.206 s off a 685-token design**, on a median of three warm designs against the four off-arm
  reps of the same interleaved run. Bit-exact: all seven reps of both arms write the same CIF
  digest, so this is throughput at no numerical cost. Measured on a Blackhole AI Processor of a
  p300c board under a run lock, and reproduced across two cards whose off arms agree to 0.16 %.
  Set either flag to `0` for an A/B.

- The benchmarks page's RFdiffusion3 cell now reads **92.472 s per design**, where it previously
  read 91.443. That is not a regression. The 91.443 was taken in a different window on a different
  card, and this run's own off arm reads 98.677 s, 7.9 % above it, so the old number is not
  comparable with either arm here and is no longer quoted as a baseline. Against the arm the levers
  actually replace they are worth 1.0671x.

- **`--single_sequence` now actually folds a single sequence for Protenix and OpenDDE.** If an MSA
  was available it was quietly used anyway, so the flag changed nothing and you got the MSA answer.
  It is honoured now, which means an invocation that passed `--single_sequence` with an MSA present
  will return a different structure than before. That is the flag doing what it says; if you wanted
  the MSA answer, drop the flag.

- **A `cyclic: true` chain is now refused instead of folded as a linear chain.** Protenix and
  OpenDDE have no cyclic-peptide support: the constraint was accepted, the chain was folded straight,
  and the job returned `status=ok`, so the output looked like a successful cyclic prediction and was
  not one. Such a job now fails loudly. A previously "successful" run of this shape was returning an
  answer to a different question.

- The fused attention's ragged-tail mask (`TT_BIO_SDPA_RAGGED_PAD`) now defaults **on**. An unmasked
  ragged tail makes the softmax denominator sum padded columns, which is wrong arithmetic rather
  than a tuning choice, and a guard you have to know to ask for only protects people who already
  knew. With every model bucketing (below) it fires on nothing on any shipped path, so it changes no
  published number; it protects whatever still reaches the op ragged. `TT_BIO_SDPA_RAGGED_PAD=0`
  restores the old behaviour for bisecting.

### Fixed

- **Protenix-v1 folds of 512 residues and up hung intermittently, roughly one fold in three.** The
  diffusion pair-conditioning pinned its projections to a fixed core grid, which selects ttnn's
  multicast matmul; at a 128-wide output that program's multicast sender and its receivers can
  deadlock, and the tt-metal watcher caught every core stopped with one waiting on a NOC semaphore
  and the next on circular-buffer space. The grid is now pinned only where the output is wider than
  four 32-wide tiles, so the affected projections let ttnn choose. Eight consecutive 512-residue
  folds pass where the old path managed seven of twenty-four, and a 512-residue fold costs 19.535 s
  against 19.555 s before, so the fix is free.

  The gate is on the width and not on the model, because OpenDDE reaches the same 128-wide shape by
  a different route and was equally exposed. OpenDDE never actually hung in testing, so for it
  this removes an exposure rather than a reported failure.
  Protenix-v2 is 256 wide throughout and keeps the old path byte for byte. OpenDDE's accuracy is
  unchanged to the digit on both gate arms, and Protenix-v1's structure parity still reproduces its
  recorded reference. `PROTENIX_PAIRCOND_MM_FORCE_GRID=1` restores the old behaviour for bisecting.

- Models were padding the atom axis and not the token axis. At any token count that is not a
  multiple of the bucket, the ragged tail reached the triangle attention as real key columns rather
  than masked ones, and both the stock and the fused attention read them: on a probe, relative error
  against the aligned answer is 0.914 ragged against 0.038 padded. A 98-residue fold presented 1208
  ragged calls out of 1208 on Protenix-v2 and 1216 on OpenDDE, which carries a third axis in its
  structural-token refiner at roughly twice the residue count and so is essentially never aligned.

  **Every shipped model now buckets its token axis to a multiple of 32**, masked, sliced back on
  exit, through one shared helper (`token_axis.bucketed_pairformer`) with the per-model facts held
  as data in the `TOKEN_AXIS` table rather than as copies of the code. RF3 was the last holdout and
  its two Pairformer sites now route through the same helper, taking 104 ragged fused-attention
  calls per fold to 0 with a bit-identical answer. `TT_BIO_TOKEN_BUCKET=0` restores the old ragged
  path fleet-wide for an A/B and `TT_BIO_TOKEN_BUCKET_MULTIPLE` re-runs every model at another
  width in one variable; `TT_BIO_PROTENIX_TOKEN_BUCKET` and `TT_BIO_PROTENIX_TOKEN_PAD_MULTIPLE`
  still work for that family and are ANDed with the global.

  Where the pad is 0 the fold is byte-identical, so a token count already on the bucket costs
  nothing and changes no number: at 512 residues both arms return CIF `5e404779d791fa8f` on
  Protenix-v2 and agree to -0.101 s over eight interleaved pairs on OpenDDE. Where the pad is not 0
  you pay for the columns you added: 298 residues round to 320 and **cost** 4.8 % on Protenix-v2 and
  about 6 % on OpenDDE, on warm medians. (A previous draft of this entry reported those two as a
  speed-up. That was a sign error: the committed paired runs read 26.578 s bucketed against 25.357 s
  ragged on Protenix-v2, and 37.199 s against 35.040 s on OpenDDE, so the bucket is the slower arm
  at that length. It buys correctness, not throughput.)

  The multiple is 32 rather than 64 on measurement, taken on Boltz-2 with the arm order alternated:
  64 is 20.1 % slower at 76 aa, where it pads to 128 against 32's 96 and pays 2.37x the triangle
  work, and 4.18 % faster at the 20 aa smoke fixture, where both are one tile of real work and the
  fold is dispatch-bound. Nothing runs 20 aa in production, so the 76 aa reading decides it. The
  narrower pad is not automatically the faster one, because the two widths do not select the same
  kernel. `docs/size-generality.md` has the size-by-size reading.

- **The benchmarks page.** RoseTTAFold3 is back on it with all four processor columns measured
  (46.903 s/fold on Blackhole). PXDesign is published for the first time, at 23.24 s a design against
  24.22 on an H200, 24.41 on a B200 and 38.16 on an A100. The six embedding benchmarks come off every
  surface, and the run-conditions text is back to two sentences. RFdiffusion3 stays hidden: it was
  hidden because there was no batch number worth standing behind while the fusion work was in flight,
  and that work has now landed, so the row can come back as soon as a batch-8 number is measured.
  Separately, and not a page change: boltz-2 exception to the GPU-fleet multiple is retracted, the
  -32 % it rested on turned out to be run order.

- **The release-gate size-ladder leg runs again**, for the first time since 0.6.8, now that
  `docs/size_ladder_baseline.json` carries a p300c block. It covers nine models at four sequence
  lengths each (256, 512, 640 and 768 aa): Boltz-2, ESMFold2, Nesso-1, OpenBind, OpenDDE, OpenFold3,
  Protenix-v1, Protenix-v2 and RoseTTAFold3. The leg checks the per-model lever census and the
  runtime scaling exponent at every rung, so a perf lever that starts firing outside the shapes it
  was proven on is caught rather than inferred. Protenix-v1 is in the baseline from the start, which
  is what closed its arm. It passes at every rung on this tag's tree.

### Gates

Scored on `cd096429`, this tag's tree apart from the version bump, on a Blackhole p300c QuietBox
with ttnn 0.68.0 and Python 3.12.3.

- Packaging: 62 of 62 expected data files ship in the wheel and the sdist and land on disk after a
  clean install; 43 of 43 declared runtime dependencies are in the wheel metadata.
- Full implementation parity: 42 legs in 142.9 min: 35 pass, 3 gaps that reproduce the committed
  envelope, 2 blocked on reference fixtures that were never published, 1 pass with a caveat, and 1
  fail (af2ig-trunk-device, off a floor recorded on a differently shaped board; AF2-IG has no CLI
  path in this release).
- Accuracy floors and lever arms: 20 arms across 13 gate blocks, all pass. Every fold sits inside
  its accuracy floor, the two RFdiffusion3 fusion levers serve at the 685-token design and decline
  every one of their 163 calls at the 40-token scaffold the throughput gate folds, and pxdesign
  designs to the same coordinate digest as the previous run of the same fixture.
- Size ladder: nine models at 256, 512, 640 and 768 aa: every rung matches the recorded p300c lever
  census and runtime scaling exponent, 69 min of folds, no drift to report.
- Throughput: 14 models timed warm under a run lock on an otherwise idle box: every one clears its
  p300c floor and none regressed. RFdiffusion3 reads -0.0% against a cell recorded before the fusion
  levers shipped on, which is the evidence that the 40-token scaffold the throughput gate folds is a
  shape where both levers decline every call.
- CLI and UX: every shipped surface clears progress, parse and result shape, with every shipped
  model in the coverage assert.
- Host suite: 1544 passed, 75 skipped, 1 xfailed, 0 failed in 9 min 53 s, plus the two device-heavy
  files run pinned and alone: the Protenix sequence-fold test passes, and the token-axis hardware
  guard is 25 of 25 across its subprocess and in-process arms.
- Benchmarks page: publish guard, render check and page tests all green, no row pending publication.

Not covered by any of the above, stated so nobody reads the gate as wider than it is:

- **Three shipped models have no throughput floor on this board.** `rf3`, `nesso1` and
  `esmc-300m-single` have no p300c cell on either the card or the machine layer, so
  `perf_regression.py` has nothing to compare them against. Their accuracy is gated: all three clear
  the release floor in the parity and ground-truth legs. Seeding their cells inside the release they
  are meant to gate would make them green by construction, so it is filed as its own task instead.
- **`esmc-6b` has a p300c cell but was not timed.** One fold costs more than the rest of the perf
  leg put together. Its accuracy is gated.
- **Protenix-v1 has no throughput floor on any board.** It is new this release. Accuracy, its nine
  size-ladder rungs and the UX surfaces are gated; throughput is not. A first cell was going to be
  seeded here, and was not: two back-to-back draws on a quiet box under the run lock read 3.207 and
  3.292 structures/s, 2.7 % apart, and a cell that noisy would sit under a 15 % gate with too little
  headroom over its own protocol to mean anything. Seeding it is filed as its own task.
- **Protenix-v1 and Protenix 9ncy have no multi-seed reference parity.** Both fixtures are missing
  their reference structures, which live outside git and were never published, so the full parity
  gate reports them as blocked rather than passing them falsely. Re-earning the coverage means
  re-running the upstream model on CPU.
- **AF2-IG is not reachable from the CLI** (`tt-bio design` offers BoltzGen, RFdiffusion3 and
  PXDesign), so its parity legs gate a library path only.
- **RFdiffusion3 block-sparse atom attention (`RFD3_BLOCK_SPARSE=1`) stays opt-in and ungated.** It
  declines on the gate fixture, so the gate cannot score it.
- **RFdiffusion3 stays hidden on the benchmarks page.** It was hidden because there was no batch
  number worth standing behind while the fusion work was in flight. That work has now landed, so
  the row can come back whenever a b=8 number is measured.
- **The Protenix-v1 checkpoint is fetched from ByteDance's own release host**, not from a mirror we
  control. If that host is down, `tt-bio weights fetch protenix-v1` fails and we cannot fix it.

## [0.7.1] - 2026-08-25

### Fixed

- Protenix-v2, OpenDDE and OpenDDE-abag were padding the atom axis and not the token axis. At any
  token count that is not a multiple of 64, the ragged tail reached the triangle attention as real
  key columns rather than masked ones, and both the stock and the fused attention read them: on a
  probe, relative error against the aligned answer is 0.914 ragged against 0.038 padded. A
  98-residue fold presented 1208 ragged calls out of 1208 on Protenix-v2 and 1216 on OpenDDE, which
  carries a third axis in its structural-token refiner at roughly twice the residue count and so is
  essentially never aligned. All three axes now pad to a multiple of 64, mask, and slice back;
  `TT_BIO_PROTENIX_TOKEN_BUCKET=0` restores the old path for an A/B and
  `TT_BIO_PROTENIX_TOKEN_PAD_MULTIPLE` overrides the multiple.

  Where the pad is 0 the fold is byte-identical, so a token count that is already a multiple of 64
  costs nothing and changes no number: at 512 residues both arms return CIF `5e404779d791fa8f` on
  Protenix-v2 and agree to -0.101 s over eight interleaved pairs on OpenDDE. Where the pad is not 0
  you pay for the columns you added: 298 residues round to 320 and **cost** 4.8 % on Protenix-v2 and
  about 6 % on OpenDDE, on warm medians. (This entry originally read "faster". That was a sign
  error; the committed paired runs are 26.578 s bucketed against 25.357 s ragged on Protenix-v2 and
  37.199 s against 35.040 s on OpenDDE. The bucket buys correctness, not throughput.) Short folds
  are worse again, because the fold is dispatch-bound before the pad arrives: 20 residues round to
  64 and lose about 17 % of throughput. That is the smoke input `perf_regression.py` times, so its
  baseline rows were re-recorded deliberately rather than waived. `docs/size-generality.md` has the
  size-by-size reading.

- A job that never got the card now says so instead of looking like a bad result. A co-tenant
  holding a device used to surface as `RuntimeError: every local worker exited`, and inside a gate
  as an accuracy verdict against a fold that never ran. Contention now has its own reserved exit
  code, 75, carried from the worker through the predict fan-out to the CLI.

- `opendde-trpcage-nomsa` reports a real verdict in `full_parity_gate.py` again instead of
  BLOCKED-REGEN. The harvest step wrote the regenerated fixture under the source id rather than the
  destination id, so the leg never found what it had just produced.

- The benchmarks page. Rows that are hidden no longer reach the charts and tables, a stray script
  fragment no longer prints as page text, and design rows state the batch size they were measured
  at. A row is only published once every processor column in it has been measured: partial rows
  wait in `perf/page_rows_pending.json` and `scripts/site_publish_guard.py` enforces it.

- An explicit `$RF3_CKPT` is no longer outranked by a stale checkpoint in the legacy cache
  directory. The RF3 accuracy cell fell back to `~/.cache/tt-bio/rf3/` whenever the path it was
  given did not exist, so on a host that still had an old copy there it silently folded that copy
  instead of failing on the path the caller named.

### Added

- RFD3 block-sparse atom attention, opt-in with `RFD3_BLOCK_SPARSE=1`. The atom site's
  128-neighbour index is block-sparse rather than row-sparse, so a block of neighbouring query rows
  shares a key window narrow enough to run as a batched dense matmul. Worth 2.982 s/design on a
  target it fits (6051 atoms, median of 7 rounds, range 2.218-3.988). It stays off by default
  because it is target-specific, not because it is unproven: the query block has to divide the
  tile-padded atom axis, which at the default block size holds for 288 of the 11745 atom counts
  between 256 and 12000. Every other target takes the dense fallback, which is always available and
  caps the downside at the dense chain. Not bit-exact against the dense path, and the only
  difference is the softmax reduction order.

- RF3 has an accuracy floor at 997 aa, not just at 117. `release_gate.py --model rf3-1024aa` folds
  7EIP on the device and gates CA-RMSD against the deposited crystal at 4.0 A; `full_parity_gate.py`
  scores the same leg. Measured 1.9687 A, against a reference of 2.0092 A.

### Gates

Cut from a tree that passed, on one Blackhole p300c host (tt-quietbox2, Python 3.12.3, ttnn 0.68.0):

- Packaging: all 61 expected data files and all 43 declared runtime dependencies ship in both the
  wheel and the sdist and land on disk after a clean install.
- Parity (`full_parity_gate.py`, 41 legs, 201 min): 34 PASS, 4 GAP that reproduce their committed
  values, 1 PASS-caveated, 1 fixture awaiting regeneration, 1 FAIL. No leg drifted, errored or was
  skipped. The FAIL is `af2ig-trunk-device`, whose floor was recorded on a 13x10 board with the
  template on host and is read here on an 11x10 board with it on card; AF2-IG has no CLI path in
  this release.
- Accuracy floors (`release_gate.py`): every arm passed, including Boltz-2, ESMFold2, Protenix-v2,
  OpenDDE, OpenFold3, RF3, OpenBind, BoltzGen, RFD3, Nesso-1, ESMC and the OpenDDE antibody-antigen
  DockQ floor. PXDesign fit-RMSD 4.909 A against a 15.0 A floor.
- Throughput (`perf_regression.py`, +-15%): 14 of 14 models within tolerance on their recorded
  p300c baselines. The three models whose numerics this release changed clear their re-recorded
  post-fix baselines: Protenix-v2 +13.9%, OpenDDE -0.3%, OpenDDE-abag +0.6%.
- CLI (`ux_regression.py`): every surface cleared progress, parse and results/manifest shape.

Not covered, and worth naming rather than dropping: the size ladder has no baseline for this card
type, so it did not run; RF3, Nesso-1 and single-sequence ESMC-300M have no throughput baseline on
this card type; RFD3 block-sparse is dark on the gate's own fixture, so its coverage is its own
tests rather than a gate leg; and `tt-bio design --model pxdesign` is gated through the library
rather than end to end through the CLI.

## [0.7.0] - 2026-08-24

### Added

- `tt-bio predict --model openbind` folds with OpenBind-0, the same OpenFold3 stack on upstream's
  v0.5.0 checkpoint, tuned for protein-ligand co-folding. It takes ligands by SMILES or CCD code
  alongside protein, RNA and DNA chains, with an MSA on by default and optional per-chain
  templates. Accuracy is measured against the upstream v0.5.0 CPU reference, five seeds a side:
  ubiquitin (L76, MSA) all-atom RMSD 0.969 A inside a 1.033 A reference noise floor, and
  FKBP12 + SB3 (1FKG, L107 protein + 33 ligand atoms by CCD) 0.602 A inside a 0.551 A floor, where
  the residual is the ligand pose and not the fold. Binding affinity is not predicted, and covalent
  bonds and cyclic chains raise rather than fold something else. The weights are a separate
  checkpoint from `--model openfold3` and are not downloaded: set `TT_BIO_OPENBIND` or put
  `of3-ob-2025-06-30-174k.pt` in `~/.boltz`. See `docs/openfold3-port.md` and `docs/weights.md`.

  `--model openfold3` is unchanged. It keeps the preview2 checkpoint and the featurizer preview2
  was trained on: the four MSA fixes v0.5.0 shipped are keyed on the checkpoint, not applied to
  both, and a preview2 fold is byte-identical before and after.

- **PXDesign** binder design: `tt-bio design --model pxdesign target.yaml`. Give it a target
  structure, the chains to condition on and a binder length, and it writes one CIF per design,
  each placed in the target structure's own frame so it opens alongside your input. The binder
  is written as GLY because PXDesign generates a backbone with no sequence. The generator
  checkpoint (556 MB, Apache-2.0) downloads on first use. Selecting designs, which upstream
  does with a Protenix and an AF2-IG filter, is not on the CLI yet.

- `pxdesign-featurizer` joins `full_parity_gate.py`: 25 bit-exact arms against a committed
  capture of the upstream featurizer, card-free. The two `af2ig-trunk` legs now read
  `AF2IG_PARAMS` instead of a hard-coded home directory, so a release host that keeps the
  AlphaFold parameters elsewhere reports where it looked instead of a silent GAP.

- `rf3-1024aa` joins `full_parity_gate.py`, the gate of record. RF3 had no leg there at all: its
  accuracy coverage lived only in `release_gate.py`, so the command that must pass before a tag
  folded ten models and not this one. The leg folds the 997 aa 7EIP anchor and gates its CA-RMSD
  to the deposited crystal at 4.0 A, calling `release_gate`'s `run_rf3_1024aa` in-process the way
  the BoltzGen and OpenDDE-abag legs call theirs, so there is one implementation of the leg and
  one reference cache. Measured 1.958 A over 966 residues in 5.4 minutes.

### Fixed

- RF3's accuracy cell looked for its checkpoint at `~/.cache/tt-bio/rf3/`, a second hard-coded
  path that `tt_bio.weights` does not use. On a host where `tt-bio weights fetch rf3` had already
  put the checkpoint, both release-gate legs that shell to the cell failed with
  `FileNotFoundError` after paying for featurization. It now asks `tt_bio.weights` where the
  weights are (`$RF3_CKPT`, `$TT_BIO_CACHE`, `$BOLTZ_CACHE`, `~/.boltz`), and
  `full_parity_gate.py --check` reports a missing RF3 checkpoint card-free instead of erroring
  mid-run.

- OpenFold3 and OpenBind: a CCD ligand kept its chirality. The reference-molecule builder never
  told RDKit to read stereochemistry off the 3D coordinates before discarding them, so the
  molecule handed to the conformer generator had no chiral tags and ETKDG drew a random handedness
  per stereocentre, which then reached the model as an input feature. SB3, SAH and ATP were all
  fully unassigned. Run-to-run ligand-pose spread on the FKBP12 leg fell from 0.630 A to 0.183 A.
  Polymer folds are untouched: the guard fires only on an all-ligand atom array.

- `full_parity_gate.py`: a port leg whose scorer runs on a card reported ERROR instead of a
  verdict. tt-metal writes its log lines to stdout, the scorers print their JSON report to the
  same stream, and the gate ran `json.loads` over the whole thing. `af2ig-trunk-device` hit this
  on every run on an 11x10 Tensix grid, where the triangle-multiply L1 retry always fires at 208
  tokens: the parse failed and the error the gate printed was tt-bio's own notice saying the clash
  was handled and the result unchanged. The leg was unaffected on the 13x10 grid it was registered
  on, so the blind spot was one board class wide and invisible from the other. The gate now takes
  the report out of stdout and lets device log lines around it be log lines. A report truncated by
  a scorer that died mid-print is still an ERROR.

- `full_parity_gate.py --workers qb2:2` run on qb2 itself now dispatches locally. It compared
  the host token against the machine's own hostname (`tt-quietbox2`), classified the box it was
  running on as remote, and ran every device fold through `ssh qb2` — an alias that exists only
  in a workstation's `~/.ssh/config`. All 21 device legs of a full gate died in under a second
  each on `Could not resolve hostname qb2`, leaving a GATE FAIL that was pure plumbing. The
  fleet short names `qb1` and `qb2` now resolve to their own boxes; genuinely cross-host
  `--workers` entries still dispatch over ssh.

### Gates

Gated on a Tenstorrent Blackhole p300c (tt-quietbox2, Python 3.10.12, TT-NN 0.68.0), in a venv
built from a wheel of this tree, with every gate run against the checkout it is tagging.

- Accuracy floors (`release_gate.py`): all eight structure models clear their RMSD and TM floor.
  OpenBind-0 folds 1.693 A at TM 0.894 against a 3.5 A / 0.70 floor. PXDesign's fit RMSD is
  4.909 A against a 15.0 A floor, with its coordinate digest matching. Every model carried over
  from 0.6.8 reproduces its 0.6.8 number to the digit: Boltz-2 1.700, ESMFold2 1.772,
  ESMFold2-Fast 1.804, Protenix-v2 1.374, OpenDDE 1.418, OpenFold3 1.662, RoseTTAFold3 1.239 A.
  BoltzGen 0.830 A scRMSD at a 100% pass rate, OpenDDE-AbAg DockQ 0.873, Nesso-1 worst scalar
  3.771xR, ESM-C 300M/600M per-residue PCC 0.99961 / 0.99964.
- Parity gate (`full_parity_gate.py`, 40 legs): 32 PASS, 1 PASS-caveated, 4 GAP, 2
  BLOCKED-REGEN, 1 FAIL, 0 DRIFT elsewhere. All four GAPs and both BLOCKED-REGEN legs are the
  same ones 0.6.8 shipped, with the same verdicts; a GAP that reproduces its committed record is
  a reproduced verdict, not a failure. The FAIL is `af2ig-trunk-device`, described under Known
  gaps. New this release and green for the first time: OpenBind's two structure legs
  (ubiquitin all-atom 0.969 A, FKBP12+SB3 0.603 A) and the 25 bit-exact `pxdesign-featurizer`
  arms.
- Packaging (`packaging_smoke.py`): 61/61 data files and 43/43 declared runtime dependencies ship
  in both the wheel and the sdist, and land on disk after a clean install.
- Host test suite: 1120 passed, 52 skipped, 1 xfailed.
- UX regression (`ux_regression.py`): every surface cleared progress, argument parsing and the
  results manifest.
- Performance regression (`perf_regression.py`, 15 legs): 14 PASS, 1 FAIL. Run on qb2 card 2
  after the tag, against `71d83a94` (this tagged tree plus a perf-page merge whose whole diff is
  a new contention exit code, no timed path touched). Every model that has a p300c baseline.
  Boltz-2 reads 1.742 structures/s against a 1.498 baseline, OpenFold3 2.465 against 2.142,
  Protenix-v2 3.214 against 3.195, OpenDDE 2.640 against 2.683, BoltzGen 0.01871 designs/s
  against 0.01706, RFdiffusion3 0.2313 against 0.2653, PXDesign 0.06846 against 0.06694. The one
  FAIL is `boltz2-affinity` at -35.3%, and the pre-0.7.0 merge base fails the same baseline by
  the same margin, so that line is a stale baseline rather than this release's code. See Known
  gaps.
- The `biotite<1.7` pin was checked on the interpreter its break appears on. A clean Python 3.12
  install of this wheel resolves biotite 1.6.0, where both symbols the vendored AtomWorks tree
  reaches are present; biotite 1.7.1 on the same interpreter has dropped `BondList._bonds` and no
  longer exports `connect_via_residue_names` from `biotite.structure.bonds`. So the pin is what
  keeps a clean 3.12 install able to featurize RoseTTAFold3.

### Known gaps

Named rather than dropped, because a release that does not say what it did not check is not
gated.

- `af2ig-trunk-device` FAILs against its committed floor, and the cause is the committed floor
  rather than the port. The leg read 13 of 94 taps missing at minimum PCC 0.9960112623 and
  envelope 13.794076; the record it is scored against holds 9 taps. Both numbers are already
  root-caused: the AF2-IG port established that an 11x10 Tensix grid gives 13 taps at PCC
  0.9960112623 where a 13x10 grid gives 8, and pinned it by forcing a 13x10 board down to 11x10,
  which returned the 11x10 figures to all ten printed digits. This run reproduces that same
  11x10 value digit for digit. The committed record is a 13x10 measurement taken when the
  template stack still ran on the host, and the leg now runs it on the card, which the port
  measured as amplifying the gap from 2.6e-10 to 1.5e-3. So the record is stale in two respects,
  board grid and template placement, and needs re-recording per grid and per arm — the port's
  call, not a release action. AF2-IG has no CLI path in 0.7.0: it is the filter half of PXDesign's
  design selection, which has not shipped, so no user path is affected.
- Size-generality ladder: not run. Its baseline exists only for the p150a, and the p150a in the
  fleet was unavailable for the whole release window. A ladder baseline recorded on the p300c
  from this release's own runs could not detect drift in the code that recorded it.
- The `boltz2-affinity` perf baseline is not satisfiable on this host, so its FAIL scores the
  baseline rather than the code. It was seeded 2026-07-19 on 0.3.1 as a single untimed draw, was
  never reseeded when the affinity trunk moved from fp32-on-host to fp32-on-device, and the two
  p300c cards in tt-quietbox2 disagree by roughly 2x on it. It is also the only p300c leg with no
  machine-specific entry, so it falls back to that July card-level figure. Two same-card A/B
  rounds against the pre-release merge base `6fc864c9` put the two trees within 4.0% and 1.2% of
  each other, in opposite directions, while each tree moved 31 to 38% between rounds on its own
  unchanged code as the box filled up. Both arms fail the 69.8 s baseline, by 33 to 51%. So the
  leg needs a per-card reseed, and a protocol that can outvote a 38% swing before it can carry a
  15% threshold on this host at all.
- Three perf baselines are too stale to fail, so their PASS carries no information. `esmc-300m`,
  `esmc-600m` and `esmc-6b` read +266%, +322% and +100% against p300c baselines seeded between
  0.2.5 and 0.3.1, which predate fused RoPE, ESM-C trace capture and the fused TriMul and
  TriAtt kernels. esmc-600m could lose three quarters of its throughput and still report PASS.
  Boltz-2, ESMFold2 and OpenFold3 are the mild version of the same drift: all three now read at
  or past +15%, so under 15% of today's speed is left as regression headroom. Reseeding needs a
  quiet card of this type.
- `rf3`, `esmc-300m-single` and `nesso1` have no p300c baseline at all, so the perf gate returns
  NO BASELINE for them on this card type and cannot score them.
- OpenBind-0 and PXDesign still have no cell on the benchmark page. Measuring them was in flight
  when this was cut. The page names both as unmeasured rather than projecting a number.
- `tt-bio design --model pxdesign` is not exercised end to end by any gate leg. Its accuracy is
  covered by a fit-RMSD floor, a coordinate digest and 25 bit-exact featurizer arms; the CLI path
  around it, from argument parsing through weight resolution to the results manifest, is not.

## [0.6.8] - 2026-08-24

### Added

- Nesso-1 protein-ligand binding affinity, via `tt-bio affinity`. It has no structure module,
  so it returns an affinity value and a binder probability instead of coordinates, and it is
  much cheaper than folding for that question: 33 s end to end for one 512 aa complex on a
  single Blackhole card against 386 s for the Boltz-2 affinity path on the same input. Point it
  at a directory to screen a ligand series with the model resident across inputs. On DAVIS it
  reaches 0.662 mean within-target Pearson against measured Kd, close to the 0.636 the upstream
  implementation gets on an H200. The trunk runs bf16 by default; `--trunk fp32` is the more
  faithful arm below ~150 tokens and runs out of DRAM around 1000. Proteins and ligands only,
  one ligand per input. See `docs/nesso1.md`.

### Performance

- RoseTTAFold3 folds 1.63x faster at 512 aa (80.28 -> 49.29 s) and 2.05x at 768 aa
  (207.28 -> 100.95 s), with no flag to set. Triangle attention now runs on the fused
  attention kernel instead of the materialised fp32-softmax chain. That route used to be the
  less accurate one, which is why it was off; masking the ragged key tail fixed its accuracy,
  so it is now both the faster and the more accurate route and there is nothing left to trade.
  Predictions move slightly and they move toward the reference: CA-RMSD 0.2030 -> 0.1780 A on
  7ROA (117 aa) and 0.0955 -> 0.0920 A on ubiquitin (76 aa), same seeds, both further inside
  their reference noise floors than before. Sequence lengths that are already a multiple of 32
  are bit-identical to 0.6.7. See `docs/implementation-parity.md`.

### Gates and documentation

- RoseTTAFold3 is now covered by the release gate's fold leg and by the size ladder. It shipped
  as a `predict --model rf3` choice in 0.6.6 with no correctness coverage in either gate, while
  carrying RF3-scoped performance levers. That combination is how a lever gets tuned at one
  sequence length and left dark at every other one.

- RFD3 now has a correctness leg in `scripts/release_gate.py` (`--model rfd3`, and in the default arm set).
  It had three legs already and none of them could see a broken design: the featurizer leg in
  `full_parity_gate.py` scores an input (43/43 feature keys bit-exact), the perf leg scores a
  wall-clock, and the UX leg scores the CLI. All three stay green when the structure leaving the
  far end is garbage, which is where both of RFD3's escaped defects lived. The new arm scores the
  delivered mmCIF: strict parse, backbone geometry, heavy-atom clashes, a real sequence at the
  designed positions, and byte-identical coordinates from a repeated seed in a fresh process.
  Geometry is gated as a clean rate over four designs rather than per design, because an
  occasional broken backbone is real RFdiffusion-family behaviour and the field's answer is to
  generate several and filter.

  Every number is computed over the designed residues only, recovered by re-featurizing the spec
  on the host. For a binder RFD3 merges the designed residues into the target's own chain and
  nothing in the output marks which is which, so a chain-level number averages the generated
  residues against the copied target and passes by dilution. New fixture
  `examples/rfd3_binder.json`, the target `examples/binder.yaml` already uses.

  Not designability: upstream RFdiffusion3 evaluates with ProteinMPNN/LigandMPNN sequences plus
  AF3 rather than its own sequence head, tt-bio ships no MPNN, and `docs/rfd3-design.md` already
  tells users to redesign the built-in sequence before ordering.


## [0.6.7] - 2026-08-23

### Fixed

- OpenFold3: a YAML `msa:` pointing at your own alignment file crashed the fold with
  `IndexError: list index out of range`. The vendored parser keeps only files whose stem is
  one of its known MSA sources and dropped everything else, so there was nothing left to
  index. Your file is now exposed to the parser under the canonical name, bytes untouched.
  Present in every release that shipped the OpenFold3 `msa:` key, 0.6.6 included; the
  committed `examples/prot_custom_msa.yaml` was one of the inputs that crashed.

- OpenFold3: `cyclic: true` on a chain now raises instead of folding it as a linear chain and
  reporting success. The vendored tree carries neither `Chain.cyclic` nor the `cyclic_mask`
  feature it derives, so the flag reached nothing. Use `--model rf3` or `boltz2` for cyclic
  chains.

- OpenFold3: a CCD ligand's reference conformer was built without stereochemistry, so the
  generator picked a handedness per centre at random and that arbitrary choice became a model
  input. Chiral centres are now assigned from the CCD entry first, so the conformer keeps the
  handedness the code names. `--model openfold3` is polymer-only today and refuses ligand
  chains, so no fold in this release reached it; the other models build their ligands on their
  own paths and were never affected.

- OpenFold3: an MSA deeper than its per-source cap is now truncated, the way the reference
  truncates it. The vendored parser dropped the truncated copy and returned the full
  alignment, so a deep alignment reached the featurizer whole and the model saw a different
  set of rows than the reference did. Nothing changes below the caps: all seven OpenFold3
  parity legs sit under them and reproduce their committed numbers.

- Protenix-v2 and OpenDDE fold more accurately. Two bugs in the pair trunk both models share
  are fixed: the mask marking which residue pairs are real reached only one of the two triangle
  multiplications, and `OuterProductMean` added its output bias without the scale the reference
  applies. Every Protenix-v2 and OpenDDE structure leg in the accuracy gate now lands inside the
  reference's own seed-to-seed spread; some fell outside it before. The other models on that
  trunk reproduce their published numbers unchanged. See `docs/implementation-parity.md`.

- RF3 folds are back to full speed. 0.6.6 turned on the accurate softmax for Protenix-v2 and
  OpenDDE, and it reached two extra sites inside RF3's pairformer that were never meant to get
  it: 512 aa went from 82.5 s to 111.8 s. The setting is scoped now and the structure is
  bit-identical to what 0.6.5 produced.

- RoseTTAFold3 folds crashed on a clean `pip install`. `biotite` was declared without an upper
  bound, so a fresh install resolved 1.7.1, which removed two internals the vendored AtomWorks
  featurizer uses; every `--model rf3` fold died at import before reaching a card. The
  requirement is now `biotite<1.7`. If you already have biotite 1.7 in an environment, `pip
  install -U tt-bio` will downgrade it. Affects every release that shipped RoseTTAFold3.

- `full_parity_gate.py --workers` no longer ssh-es a host to itself. The fleet short names
  `qb1` and `qb2` are recognised as their own boxes, and any host that is genuinely remote is
  probed once before the first fold: reachable, not this same machine, and the card node
  present. A bad worker name fails preflight in seconds instead of turning every device leg
  into an instant error.

- The release gates refuse to run on a Python environment that does not satisfy tt-bio's own
  declared dependencies, naming what is missing or out of bounds. Before, a gate host missing
  one package reported the model that needed it as a failure instead.

### Performance

- OpenFold3 folds 704 aa 1.34x faster (43.193 -> 32.230 s) and RoseTTAFold3 1.14x
  (45.332 -> 39.808 s). Both are bit-exact, so no prediction moves. The gain is at the sizes
  where the accurate softmax used to give up on splitting its work and run one unblocked pass;
  512, 576, 640, 768, 896 and 1024 aa already split and are unchanged. See
  `docs/openfold3-port.md`.

## [0.6.6] - 2026-08-22

### Added

- `tt-bio weights` lists every weight artifact with its status, on-disk size and resolved
  path; `--download [MODEL...]` prefetches, `--prune` reclaims superseded Hugging Face
  revisions and staging leftovers after printing the bytes and asking. `TT_BIO_CACHE` moves
  both halves of the cache (`~/.boltz` and the Hugging Face hub cache) in one setting, and
  every artifact takes a `TT_BIO_<ARTIFACT>` override; the older `PROTENIX_CKPT`, `OF3_CKPT`,
  `RF3_CKPT` and `OPENDDE_CKPT` still work. See `docs/weights.md`.

- `tt-bio predict --model rf3` folds with RoseTTAFold3 (AlphaFold3-family: MSA module,
  template embedder, 48-block Pairformer, atom diffusion, confidence head), on device.
  Proteins, RNA, DNA and ligands, plus non-canonical residues, covalent modifications and
  cyclic chains; MSA on by default through the same stage every other model uses. Writes
  an mmCIF/PDB with pLDDT in the B-factor column and an AlphaFold3-style
  `<name>_summary_confidences.json` (pTM, ipTM, chain-pair PAE/PDE, ranking score), and
  `--diffusion_samples N` ranks N samples by that score. Weights download from the
  Institute for Protein Design on first use, or set `RF3_CKPT`.
- `--partial_t N --partial_structure FILE` (rf3): start the diffusion rollout part-way down
  the noise schedule so it refines an existing structure instead of building from scratch.
  N is a schedule index, 0 for a normal fold and higher to stay closer to the input.
- `--early_stop_plddt X` (rf3): after the first trunk recycle, score mean pLDDT with the
  confidence head and abandon the target if it is below X. No structure is written and the
  entry in `results.json` carries `early_stopped: true` with the measured pLDDT, so a
  screening run can tell an abandoned target from a failed one.
- `tests/test_rf3_featurizer.py`: RF3 host-featurizer parity over ten capability classes
  from committed captures, with no device and no `rc-foundry` install.
- Both release gates honour a card grant. `TT_VISIBLE_DEVICES` is the set of cards a run may
  open: ask `--workers` for a card outside it and `full_parity_gate.py` refuses in preflight
  instead of taking a card another job on the box holds, and a leg needing more cards than the
  grant is skipped as `SKIPPED-CARD-GRANT` and listed under `COVERAGE REDUCED` so a narrowed
  gate cannot read as a green full one. Leaving the variable unset means the whole box and is
  the unchanged path a release run takes. Both gates also refuse to start when the 1-min
  loadavg is above 1.5x nproc (`--load-ceiling`, 0 disables).
- `tt-bio affinity DATA` predicts protein-ligand binding affinity without folding anything.
  Nesso-1 has no structure module, so it returns scalars rather than coordinates: an affinity
  value (mean of a two-member ensemble, and each member), a binary binder probability, and six
  distogram entropies. It takes the same YAML Boltz-2 affinity takes (`sequences` plus
  `properties: affinity`), and a directory is a screen that keeps the model resident across
  inputs, so a ligand series against one target pays the weight load and the kernel compile
  once. Output is one `<id>_affinity.json` per input plus an `affinity.csv` for the run.
  On DAVIS it reaches 0.662 mean within-target Pearson against measured Kd (0.175 for a
  molecular-weight-only control), matching the 0.636 the upstream implementation gets on an
  H200. One 512 aa prediction costs 8.3 s of model time on one Blackhole card and 33 s for
  the whole command, against 386 s for the same command through Boltz-2 affinity, which is
  what tt-bio shipped for this question before; against a GPU it is 7.9x off an H200 at that
  size, so choose it for what the answer costs on this hardware rather than expecting it to
  beat a GPU. The trunk runs bf16 by default (`--trunk fp32` switches
  back, and is the more faithful arm under ~150 tokens). Weights and the 413 MB `ccd.pkl`
  download on first use. See `docs/nesso1.md`.
- Nesso-1 joins every release gate leg: a correctness arm (`release_gate.py --model nesso1`,
  scoring its eleven output scalars against the torch reference and normalising by upstream's
  own featurization-draw spread), a perf cell in `affinities/s` on the same FKBP12+SB3 fixture
  the Boltz-2 affinity cell uses, a `full_parity_gate.py` leg, and the size-generality arm.

### Fixed

- A weight download killed mid-flight no longer poisons the cache. Re-downloads were gated on
  the destination merely existing, so a truncated multi-GB file was treated as present and
  reused forever, failing later with `PytorchStreamReader ... failed finding central
  directory`. Downloads now stage next to their destination, verify against the source's byte
  count and archive structure, and only then rename into place; archives are unpacked into a
  staging directory and a source archive that gets discarded after extraction is deleted only
  once the output verifies. Affected Boltz-2, Protenix-v2, the RF3 and RFD3 checkpoints, the
  CCD molecule library and the RFD3 weight split, where a partial extraction next to a deleted
  checkpoint was unrecoverable. Existing caches are adopted, not re-fetched.

- A device open now leases every card it holds, not just the one it computes on. ttnn brings up
  every card `TT_VISIBLE_DEVICES` makes visible, so an unpinned run on a four-card box held all
  four chips while leasing one, and the next job on that host was told three of them were free.
  It then either blocked on a lock or collided at the fd level. All of them are leased now, so
  such a run fails immediately, naming the card and the process holding it, instead of quietly
  sharing a chip. Pin `TT_VISIBLE_DEVICES` to the card you want and nothing changes, which is
  what the worker pool, the multi-card fan-out and every gate leg already do.
- `TT_BIO_LOGICAL_DEVICE_ID` past the end of `TT_VISIBLE_DEVICES` fails now, naming both values,
  instead of silently using the first visible card and leasing one the run never opens.
- Boltz-2 folds inputs that pad to 704 tokens again. 640 aa plus a 20-heavy-atom ligand, and
  641 to 704 aa on its own, both died about 6 s in on an on-device memory clash. Every size that
  folded before folds bit-identically, and the protein-plus-ligand ladder now passes at every
  64-aa rung from 256 to 1024 aa. See `docs/part-l1-budgets.md`.
- The parity gate's delegated legs (`boltzgen`, `opendde-abag`, `capacity`) run in the gate's own
  process and shell out from there, so they inherited an environment with no device restriction:
  boltzgen designed on card 0 whatever `--workers` said, and any fan-out from a delegated leg
  would have taken every card on the box. They are pinned now, and the pin is restored afterwards
  so one leg cannot leak it into the next.
- The `l1-budget` release-gate arm crashed before folding anything (`L1_BUDGET_PARTS` rows
  unpacked as 4-tuples after a DRAM field made them 5), and that arm's own tests were dead for
  the identical reason, so the arm had neither a working leg nor working tests. Also fixed three
  gate tests whose verdict depended on the host's loadavg instead of the logic under test.

- A partial `~/of3_ref_out.pkl` skips the OpenFold3 device tests that need the keys it
  lacks instead of failing them. The tests guarded on the golden's existence while
  depending on its contents, so on a host with a partial capture 11 of them died on
  `KeyError` and read as a regression in whatever branch was checked out.
- Histidine's ND1 carried no formal charge in the Protenix-v2 and OpenDDE featurizer. The
  PDB chemical component dictionary's ideal histidine is the protonated imidazolium, so ND1
  is +1, and the reference implementations read the CCD straight through. tt-bio did not, so
  any protein with a histidine in it, which is nearly every real target, folded from
  slightly the wrong input. Numbers move: on ubiquitin (76 residues, one histidine) the top
  structure shifts 0.07-0.38 A depending on seed and plDDT by about 0.0003, and the parity
  leg's all-atom RMSD against the official ByteDance Protenix reference improves from
  1.790 A to 1.774 A. Larger targets carry proportionally more histidines. Re-run any
  Protenix-v2 or OpenDDE prediction you need to compare against a new one. Boltz-2,
  ESMFold2, OpenFold3, BoltzGen and RFD3 use different featurizers and are unaffected.

  The charge table is now taken from the CCD over all 20 standard residues rather than from
  a golden feature dump: ARG NH2, LYS NZ and HIS ND1 are the only charged atoms, and nothing
  else was missing.

- The live progress view reports real progress for `--model rf3`. It announced the trunk phase
  once with no iteration count and never announced diffusion at all, so the bar sat empty and a
  normal rollout looked like a stall. rf3 now ticks per trunk recycle and per diffusion step like
  every other model. Reporting only: no prediction moves.

### Changed

- Protenix-v2, OpenDDE and OpenDDE-abag fold more accurately, and slightly faster (+8.6%, +3.6%,
  +4.3%). Their Pairformer softmax was losing about 2% of each row's normalisation; it is exact
  now. Four parity legs improved on their committed envelopes and none regressed, so predictions
  move a little: re-run anything you need to compare against a new result. ESMFold2 and OpenFold3
  are unchanged, their sites not having been measured yet. Each site is separately switchable
  with `TT_BIO_ACCURATE_SOFTMAX_AB`, a comma-separated list of `<model>.<site>` tokens where a
  bare token forces the exact chain on and a `-` prefix forces it off; `all` and `-all` cover
  every site that has no token of its own, so `TT_BIO_ACCURATE_SOFTMAX_AB=-all` puts all five
  sites that ship on (`protenix.trunk`, `protenix.confidence`, `opendde.trunk`,
  `opendde.confidence`, `opendde.refiner`) back on the old softmax. RoseTTAFold3 is not on this
  switch; its site is exact unconditionally.
  See [docs/implementation-parity.md](docs/implementation-parity.md).

### Performance

- RoseTTAFold3 folds 1024 aa 1.264x faster (52.468 -> 41.508 s per trunk recycle), and the
  768 -> 1024 aa scaling exponent drops from 3.63 to 2.82. Bit-exact, so no prediction moves.
  Boltz-2, Protenix-v2 and OpenDDE reach the same code only behind `BOLTZ2_FP32_SOFTMAX`, which
  is off by default, so they are unchanged. See `docs/size-generality.md`.

### Gates and documentation

- The performance page publishes two readings per row, whole fold and device only, and says what
  the NVIDIA cells actually time. Four H200 cells (Boltz-2, OpenFold3, Protenix-v2, OpenDDE)
  leave 0.24 to 6.31 s of featurisation and structure writing outside their timer, which made
  those ratios larger than a like-for-like comparison. The two readings agree within 0.2x on five
  of six rows; RoseTTAFold3 reads 3.556x whole fold and 9.388x device only, because half of that
  fold is host featurisation that runs on both sides. No published cell moved. See
  `site/data/perf-512aa.json`.
- `tt-bio predict --model rf3` runs from a plain `pip install tt-bio`. Four packages it imports
  at module load were undeclared, so it exited on `ModuleNotFoundError` before opening a card.
  RoseTTAFold3 now has a UX-gate leg and a perf-gate entry, which is what found it.
- A parity-gate workdir records the code it scored, and the gate refuses to resume one built from
  a different tree. The per-leg resume cache is keyed on the leg id alone, so a second release
  gate on the same machine used to replay the previous release's verdicts as its own.
- `packaging_smoke.py --fold` installs the wheel with `--force-reinstall`, so the guard cannot
  inherit a same-version `tt_bio` from the parent interpreter and silently test nothing.

### Known issues

- `TT_PROTENIX_CONF_DEVICE=1`, which keeps Protenix-v2's confidence head on the card, returns
  PAE and PDE that track the default path to 0.981 and 0.990 correlation, below the 0.99 a
  device path here has to clear; pLDDT is clean at 0.994. The flag ships off and the predicted
  structure never depends on it, so leave it off if you read PAE or PDE. 0.6.5 returns the same
  numbers: a pre-existing gap now measured, not a new one.
- `perf_regression.py`'s full-coverage assertion no longer misses a whole CLI verb. It exists
  so a model cannot ship with zero perf coverage, but it was keyed on the three model tuples
  that existed when it was written, so a new verb bringing its own tuple reopened exactly the
  hole it closed — `tt-bio affinity` would have shipped uncovered and the check would have
  stayed green. It now discovers every `*_MODELS` tuple in `tt_bio.main`.
- `full_parity_gate.py` pins every leg to its card. It pinned only the subprocess harnesses,
  so the legs that run in-process and shell out from there (boltzgen, opendde-abag, capacity,
  nesso1) inherited an environment with no device restriction and opened the whole mesh — the
  failure the function's own docstring describes, while asserting these legs were pinned.
- A partial `perf_regression.py --update-baseline` no longer restamps the machine-level date,
  version and note in `docs/perf_baselines.json`. Seeding one model's cell rewrote the note
  describing the whole block, so one reseed erased the only record of why another model's
  number had moved.

## [0.6.5] - 2026-08-20

### Fixed

- Predictions no longer depend on a target's position in a multi-target job. Two
  byte-identical inputs folded by one worker returned different affinity values
  (0.648724 / 0.722511 / 0.687149 for three copies of one CDK2 + ligand YAML); they now
  return the same value, bit-identical to folding either one on its own. Two causes.
  Ligand conformer generation left ETKDG's seed unset, so RDKit drew from a stream that
  advances on every embedding and the same SMILES got a different reference conformer
  each time it was parsed — that moved the structure prediction too, not just the
  affinity scalar, and it applies to BoltzGen as well. And the affinity checkpoint loads
  lazily inside the first affinity target of a run, which advanced the RNG the diffusion
  samples from, so target 1 sampled differently from every target after it.
  Ligand numbers move once with this fix: a pinned conformer is not the one the old
  stream happened to hand the first target, and the spread across conformers of one
  ligand is about 0.074 log10(IC50). Set `TT_BIO_ETKDG_SEED` to draw a different
  conformer. `scripts/boltz2_affinity_batch_position_repro.py` folds N targets in one
  process and fails if identical ones disagree, and `tt-bio` gates it as
  `scripts/release_gate.py --model batch-position`. CCD-bound ligands are unaffected.
  If you ran a multi-target SMILES-ligand job on 0.6.4 or earlier, re-run it: every
  target after the first one in that job got the wrong number.

- An affinity run's `results.json` reported only the structure leg's time, so the
  number was short by however long the affinity trunk ran. It now reports both.

### Changed

- RFD3 designs in 91.4 s on a p150a, down from 105.1 s, which is 3.33x an H200's
  27.5 s and inside the 4x bar the performance page holds every model to. The row is
  no longer hidden there. (`dff668d9`)

### Known issues

- Boltz-2 affinity on the trypsin parity leg differs about 2% from the CPU reference
  (2.552 against 2.606 log10(IC50)); the predicted pose is unaffected. The reference
  bound tightened this release because the conformer-seeding fix above removed noise
  that had been inflating it, so this is a pre-existing gap now visible, not a new one.
  See `docs/implementation-parity.md`.

## [0.6.4] - 2026-08-19

P300 Blackhole cards fold again. On a 110-core grid (every P300), a mid-size
protein+ligand target died in the triangle multiplication with "statically allocated
circular buffers clash with L1 buffers": the chunk-width budget behind that op was
measured on a 130-core card and admits widths that do not fit on a tighter one. The
trimul now catches the clash, which throws before anything runs, and retries one chunk
width narrower. Narrowing is bit-exact (the width only partitions an independent-channel
sum), and the failing width is remembered per shape, so a process pays one failed
compile and every later call starts narrow. Reported by Taylor Singletary in #11; his
grid sweep is what pinpointed the threshold.

### Added

- `scripts/release_gate.py --model l1-budget`, in the default arm set: a release leg for
  the class of defect #11 belonged to. It runs the trimul chunk-width budget for every
  part class in `L1_BUDGET_PARTS` and folds #11's own target across the grid ladder the
  running card can express, so a budget fitted on one card cannot ship unchecked on a
  card with fewer cores. `docs/part-l1-budgets.md` carries the measured per-part figures.
- OpenFold3 `--single_sequence` folds upstream's no-MSA mode through a one-row
  alignment, and upstream's own OpenFold3 inference suite now runs against this port
  with committed verdicts (`docs/openfold3-upstream-suite.md`).
- The release gate checks `RELEASE_GATE_MSA_DIR` before it opens a device and names the
  a3m files to seed. A dir that covered one target used to fail an unrelated-looking
  accuracy arm an hour into the run.

### Fixed

- Mid-size targets no longer die with an L1 circular-buffer clash on 110-core
  Blackhole grids (P300/P300C). The triangle multiplication's channel chunk narrows to
  the widest width that fits, falling back to DRAM residency at the floor, and outputs
  are bit-identical to grids that never clashed. (#11)
- A caught trimul clash now says so on stderr. tt-metal logs the clash at `critical`
  before raising, which reads like a fatal error even though the retry succeeds. (#11)
- `TT_VISIBLE_DEVICES` accepts PCI bus addresses (`0000:01:00.0`), the form ttnn's
  device open takes, resolving them to device indices; an unknown entry fails with a
  message naming the index form. (#11)
- Opening a whole P300 board pair no longer fails with "Physical chip id 0 not found
  in control plane chip mapping". The 1x1 mesh-graph descriptor a lone P300 chip needs
  is now applied only when exactly one chip is visible. (#11)
- ttnn-only models refuse `--accelerator cpu/gpu` on every path, and the CPU/GPU path
  no longer requires the ttnn wheel. (#10)
- `tt-bio predict` exits nonzero when a run loses targets instead of reporting success
  on an empty result set.

## [0.6.3] - 2026-08-17

Binding affinity runs on the card. Boltz-2's affinity model kept its 64-block trunk in
fp32 on the host CPU, which is why a single ligand took minutes and looked CPU-bound; it
now runs in fp32 on device, and FKBP12+SB3 at the default affinity protocol goes from
294 s to 206 s per ligand on one Blackhole p150a.

Large targets fit a 12 GiB card. Every structure model folds targets up to at least 1095
residues on a single Wormhole chip, OpenDDE included, by switching the pair track to
row-blocked execution above a size threshold smaller targets never reach. Their speed and
numerics are unchanged.

`--trace` no longer returns wrong structures. One process folding several same-size
Protenix-v2 or OpenDDE targets replayed the first target's conditioning for all of them.

### Added

- Targets up to at least 1095 residues fold on a single 12 GiB Wormhole card, on every
  structure model. The pair track row-blocks above a size threshold; below it nothing
  changes. See [`docs/large-targets.md`](docs/large-targets.md).

### Changed

- Boltz-2 binding affinity runs entirely on the card. The affinity model's 64-block
  trunk used to run in fp32 on the host CPU by default, which made a single ligand
  take minutes and look like a CPU bottleneck; it now runs in fp32 on device.
  A whole `tt-bio predict` on FKBP12+SB3 at the default affinity protocol drops from
  294 s to 206 s per ligand, 1.43x, on one Blackhole p150a. Three timed reps per arm,
  0.6.2 installed from its released PyPI wheel and 0.6.3 from this release's wheel, same
  card and same input; the arms do not overlap. All six committed affinity parity legs
  keep their committed verdicts. `BOLTZ2_AFFINITY_TRUNK_FP32_HOST` and
  `BOLTZ2_AFFINITY_TRUNK_FP32_DEVICE` are removed; the fp32 affinity trunk is no
  longer configurable, because a lower precision there shifts the predicted
  log10(IC50).
- RFdiffusion3 ships both fused bias kernels on by default (`881704d2`). The sparse
  attention bias is built in one pass instead of a poke walk (5.83x at the op,
  `703d12a1`) and the whole score+bias chain is one kernel (4.42x at the op,
  `923a9396`); both learned multiplicity batching, worth 6.26x at batch 2
  (`fa7246da`). Every step is bit-exact: the fold A/B legs land byte-identical
  designs at +12.36 %, +5.10 %, +6.83 % and +4.65 % on ms/step (`583961c4`,
  `ee4a8980`, `64a14e68`, `599d81ff`). The published throughput table in
  `docs/rfd3-design.md` was regenerated with them on (`5123065e`).
- Triangle attention runs the q-split at or below 1024 padded tokens and gates it
  off above (`063f89db`).
- Three paths ship off on purpose, each behind one environment variable.
  `BOLTZ2_TOKEN_DIT_SDPA=1` runs Boltz-2's token-DiT attention as a fused SDPA; it is
  faster and it is not bit-exact, because the exponentiated scores go through a bf16
  buffer. `TT_PROTENIX_CONF_DEVICE=1` keeps Protenix-v2's confidence head on the card;
  it correlates 0.98071 against a 0.99 floor, which is why it is not the default.
  `OPENDDE_DIFFUSION_FP32=1` lifts the bf16 pin on OpenDDE's diffusion for an A/B. Every
  other lever in this release is on by default.

### Fixed

- OpenDDE folded with a corrupt pair track, and no host-side check could see it. The
  pair-init bias was uploaded flat and reshaped at the end, which splits a tiled
  tensor's row axis whenever the token count is not a multiple of 32. The tensor reads
  back through `ttnn.to_torch` bit-exact and is wrong only as an operand of the next op,
  so the reference comparisons all passed while the fold's pair track was wrong.
  Introduced by `6c3f5eca` on 2026-08-08, the day after 0.6.2 was cut, and fixed by
  `1ea1e6f3` before this release: no released version ever shipped it.
- `--trace` with Protenix-v2 or OpenDDE silently returned wrong structures for every
  target after the first when one process folded several targets of the same size: the
  captured trace was keyed on shape alone and replayed the first target's conditioning.
  The trace is now re-captured when the conditioning changes. Regression gate:
  `scripts/trace_multitarget_parity.py` (two same-size targets, one process, trace on
  vs off, byte-identical CIFs required). Boltz-2 and BoltzGen were not affected: their
  predict path resets the trace cache between targets.
- Protenix-v2 crashed on targets between 385 and 506 residues: the h=1.5 normed pair
  tensor was held past its last use (`142e0109`). ESMFold2 hit the same class at large
  targets and now frees the pair-conditioning intermediates rather than row-tiling them
  (`08565983`). OpenDDE uploads `z_struct` as one allocation into an intact hole
  (`28a91107`) and frees the expander's row chunks after the loop (`d2ad024b`).
- A clean `pip install` was missing kernel sources: the wheel and sdist now ship every
  file under `tt_bio/kernels/` through recursive globs, so a new kernel directory cannot
  drop out again (`cb3ef828`, `baa6ad0a`).
- On a tt-metal built from source, tt-bio could not find the fabric mesh-graph
  descriptor (`ee73d9a4`) or the `generic_op` kernel sources (`e2fb610a`), so a lone
  Blackhole P300 chip would not open and the fused kernels would not build.
- A worker that died of an uncaught exception reported silence (`a5921d2d`), and a
  process holding a card could outlive whoever spawned it (`3bd84f04`, `26a8c085`).
- Protenix-v2 falls back to ttnn's own matmul planner when a tuned config clashes
  instead of failing the fold (`5a207fee`).

### Performance

- OpenFold3 at 512 residues: 51.19 -> 44.535 s on one Blackhole p150a, from running
  TriangleAttention's fp32-softmax tail height-sharded in L1 rather than
  DRAM-interleaved. Bit-exact — the same CIF digest (da9b4ed68f8c0405) and plDDT as the
  control arm, and it holds at 768 and 1024 aa (`abbf42ba`, `d0589dca`; four warm folds
  on main in `perf/of3x3/ab_512_postmerge_qb2c3.json`, spread 0.126 s).
- The trimul output tail's two projections and its gate are one kernel: -679.47 ms on
  the trimul body wall at 512 aa, byte-identical (`747e1b75`, re-verified on main
  `0febf057`).
- BoltzGen skips the template round trip when the input carries no template, worth 8.8 %
  (`4d07b39e`).
- ESMFold2's pair-FFN row blocking extends to 1024 residues: -3.858 s (1.0242x) at
  1024 aa, bit-exact (`ca9b6703`).
- End to end, from the release wheel against 0.6.2's released wheel on the same card and
  the same input: ESMFold2 at 512 residues single-sequence goes 233.5 -> 197.5 s
  (1.18x), and Boltz-2 affinity on FKBP12+SB3 goes 294 -> 206 s (1.43x). Both are three
  timed reps per arm on one Blackhole p150a with the arms interleaved.
- Boltz-2's diffusion hoists the per-step attention bias slices out of the step loop and
  memoises the AdaLN `s` terms, both on by default and both bit-exact: 24.822 -> 23.504 s
  at 512 residues (`bae4d627`, `6c07446f`, `6ce62967`).

## [0.6.2] - 2026-08-07

OpenFold3 lands: `tt-bio predict --model openfold3` folds proteins, RNA and DNA with the
OpenFold Consortium's AlphaFold3 reproduction, with per-chain MSAs and optional per-chain
templates, on the same scheduler, multi-card fan-out and MSA cache as Protenix-v2. Polymer
chains only — ligands, covalent bonds and `--write_pae` raise or are declined rather than
silently degrading. OpenFold3 is the one model whose weights tt-bio does not download: the
consortium's checkpoint is a public release you fetch yourself — point `OF3_CKPT` at it or
drop it at `~/.boltz/of3-p2-155k.pt`.

### Added

- **OpenFold3** — `tt-bio predict --model openfold3` folds proteins, RNA and DNA with the
  OpenFold Consortium's AlphaFold3 reproduction, with per-chain MSAs and optional per-chain
  templates. It rides the same scheduler, worker, multi-card fan-out and MSA cache as
  Protenix-v2. Parity-gated against the official CPU reference on seven legs (see
  `docs/implementation-parity.md`); the on-device diffusion sampler runs in fp32 by default
  to match the reference's own boundary. Polymer chains only — ligands, covalent bonds and
  `--write_pae` raise or are declined rather than silently degrading. This is the one model
  whose weights tt-bio does not download: set `OF3_CKPT`. (`9c10f08f9`)

### Fixed

- OpenFold3's vendored data pipeline imports `pydantic`, `pdbeccdutils`, `func_timeout`,
  `networkx` and `packaging` at module load, and none were declared, so `--model openfold3`
  failed on a clean `pip install tt-bio`. The vendored Apache-2.0 license text now ships in
  the wheel too.
- `tt-bio predict --model openfold3` showed no trunk or diffusion phase on the live
  progress view: the worker's progress adapter was never passed to the model. Wired
  through the trunk and sampler loops, mirroring Protenix-v2 (`df0ed79f`).

### Performance

- Protenix-v2 and OpenDDE at ~300 residues: the 298-aa GPU scaling gap is closed, 1.18x on
  the landed code (`ec28f3d2`; measured `62934f2f`). At that size the Pairformer trunk is
  74.5% of step time and scales as N² (`46c4fe29`); the SDPA chunk gate, the trimul
  `in0_block_w` and the transition chunk were re-tuned for it (`7349f407`, `ec50003d`).

### Gates and documentation

- The README, `predict --help`, the parity docs and the OpenFold3 port doc now match what the
  shipped model actually does, including template support (`a6403435`, `a35f7a3b`,
  `1327a080`, `2b0671ee`, `92d5b58a`, `50bc0bee`).
- `kabsch_rmsd` was labelled a CA RMSD but is computed over every atom name; the label is
  corrected at the source and on the OpenFold3 rows. The other models' rows follow in a
  deliberate pass — the affinity pocket legs use a different, genuinely CA-based scorer.
- OpenFold3 is enrolled in the accuracy, perf and UX release gates (`86932b20`, `1f236666`,
  `2a20f028`).
- `scripts/fetch_parity_fixtures.sh` verifies the fetched tarball by its hash field instead
  of the sidecar's recorded absolute path, which exists only on the machine that generated
  it (`f9d0afc1`).

### Release gate (Blackhole P150a on `tt-quietbox`)

Host suite: 225 passed / 23 skipped / 1 xfailed with 25 failures triaged one file per
process — 24 are environment or harness artefacts, not code regressions (qb1's boltzgen
transformers env gap, the parent-holds-device false-failure class, a stale July OF3 dev golden
that the P8+ tests skip without, and a 4e-6 PCC wobble on the confidence leg). The 25th was
real: `ec50003d`'s transition big-chunk gate admitted the Protenix-v2 N=512 pair shape
(W=512), which overflowed in-block L1 (`test_fold_512_no_oom`). Fixed as `e6678e21` (gate
tightened to W<=384, keeping the 298-aa fast path); the test passes on the fixed tree.
Packaging guard: 16/16 data files and 36/36 declared dependencies in the wheel and sdist.

**Accuracy gate** — every shipped fold architecture folded end-to-end with production sampling
(200 steps, 5 samples) and checked against a per-model ground-truth floor, not
self-consistency:

| model | RMSD (A) | TM | floor | result |
|---|---|---|---|---|
| boltz2 | 1.373 | 0.945 | <=3.0 / >=0.75 | PASS |
| esmfold2 | 4.462 | 0.563 | <=8.0 / >=0.40 | PASS |
| esmfold2-fast | 1.769 | 0.910 | <=4.5 / >=0.60 | PASS |
| protenix-v2 | 2.459 | 0.799 | <=6.0 / >=0.50 | PASS |
| opendde | 1.352 | 0.955 | <=6.0 / >=0.50 | PASS |
| openfold3 | 2.042 | 0.845 | <=3.5 / >=0.70 | PASS |

**Parity gate** (`scripts/full_parity_gate.py`, 30 legs): **24 PASS, 6 GAP, 0 DRIFT, 0 ERROR**,
every GAP reproducing a committed `GAP-evidenced` record. All seven OpenFold3 legs pass on the
release tree (ubq X=1.34 A within R=1.64/D=0.80; 8hel-msa and 9bk6 included). Four records are
newly evidenced this release: protenix-prot-msa, opendde-prot-prod and opendde-trpcage-nomsa
(`c97076c0`, root-caused to `ba6ede96`'s intended AttentionPairBias unfusing, device samples
inside each reference's own inter-seed spread and every numerator inside the committed noise
floor), and openfold3-7xi5-notmpl (`af8f886d`, fold accuracy verified against RCSB 7XI5
directly: all five device seeds at 0.589-0.609 A aligned CA-RMSD, the CPU reference's own
spread being 0.422-0.895 A).

**Performance gate**: every model within +/-15% of its committed baseline on both cards.
OpenFold3 vs its committed p300c baseline on `tt-quietbox2`: 2.191 structures/s vs 2.142
(+2.3%) — the 298-aa shared kernel-gate work does not regress it. Full p150a leg on
`tt-quietbox`: 15/15 PASS, worst |delta| 9.3% (boltzgen), everything else within +/-4%.
OpenFold3's p150a entry (0.990 structures/s) is a first seeded baseline, disclosed as such
(`cdebd298`) — it is compared against itself this release; the p300c comparison above is
this release's regression evidence for the model.

**UX gate**: PASS on the tag tree — every model's live progress advances through trunk
and diffusion, outputs parse, the CLI surface behaves. It earned its keep: OpenFold3's
first hardware UX leg caught the missing progress wiring (`df0ed79f`), re-run green after
the fix.

## [0.6.1] - 2026-08-07

Design gets one verb: `tt-bio design INPUT --model boltzgen|rfd3`, mirroring `tt-bio predict
--model ...`. `tt-bio gen` still works unchanged and is now a hidden deprecated alias for
`tt-bio design --model boltzgen`. ESMC-300M/600M single-sequence embedding is trace-captured,
and RFD3 multi-card design no longer strangles itself on host threads: four cards aggregated
0.68x of a single card before, 3.48x after. `--devices N` is honoured on the single-card embed
and RFD3 design paths, where it had been ignored, and `predict` now says so out loud when a run
finishes on fewer cards than you asked for instead of quietly returning a slower result.

This release also merges back the v0.6.0 release commits, which were tagged but never landed on
`main`. For five days `main` reported version 0.5.0, shipped no 0.6.0 changelog entry, and
carried a `tests/` file that aborted pytest collection so the host suite never ran.

### Changed

- **Unified design CLI** — `tt-bio design INPUT --model boltzgen|rfd3` is now the single design
  command, mirroring `tt-bio predict --model ...`. BoltzGen pipeline options (`--steps`,
  `--config STEP key=val`, `--num_designs`, `--budget`, `--devices`, `--out_dir`) moved onto the
  shared command as boltzgen-scoped flags (`boltzgen` is the default model, so existing
  single-model invocations need only swap the verb). The RFD3 checkpoint flag is renamed
  `--golden_dir` to `--checkpoint`, with the old spelling kept as a hidden deprecated alias for
  one release. The RFD3 engine modules moved from flat `tt_bio/rfd3*.py` files into a
  self-contained `tt_bio/rfd3/` package mirroring `tt_bio/boltzgen/`; `import tt_bio.rfd3`
  resolves to the package. Numerics are bit-identical: this is a CLI, layout and docs change
  only. BoltzGen user documentation moved from the README to `docs/boltzgen-design.md`, and the
  README now has one Design section covering both models. (`26cf293a`)
- `fa77e884` predict: warn loudly when a run completes on fewer cards than requested, rather
  than silently returning the slower result.
- `7bee7292` embed and `ef0265ef` rfd3: honour `--devices N` on the single-card path.

### Deprecated

- **`tt-bio gen`** — hidden from `--help` and prints a deprecation warning on stderr, then
  forwards every argument to BoltzGen unchanged. It still works; it will be removed in a future
  release. Use `tt-bio design INPUT --model boltzgen` instead (`gen run X --output out` becomes
  `design X --model boltzgen --out_dir out`).

### Fixed

- `280de387` tenstorrent: restore the bf16 construction defaults in fast mode. This was the root
  cause of ESMFold2 returning NaN confidence.
- `a657a636` boltz2: use one sample-chunk width for the whole diffusion trajectory and pad the
  short tail. Chunk width is not bit-inert, so a trajectory that changed width partway changed
  its own numbers.
- `46b641e3` protenix: `--trace` was a silent no-op for `--model protenix-v2`; the predict
  worker now forwards it.
- `c7313862` worker: self-terminate when the spawning dispatcher dies, instead of outliving it
  and holding a card.
- `69649a0e` stderr filter: kill the nanobind-filter grandchild together with its parent.
- `13107362` find_mmseqs: pair mmseqs with the `colabfold_search` actually in use.
- `176fc85b` embed: clean up the co-location nonce on failure, and stop accepting a missing
  shared file.

### Performance

- `3bb206e7`, `11cbb13a` ESMC-300M/600M: the single-sequence embed forward is captured as a ttnn
  trace, and the trace region is guaranteed at fleet load time. Measured 1.47x host-relative and
  bit-exact (`2584548d`).
- `75fe28b3` rfd3: cap host thread pools in the design fan-out. Four co-resident single-card
  designs aggregated 0.68x before the fix and 3.48x after, the same thread-oversubscription
  class that `--host_threads` addressed for folds in 0.6.0.
- `67786544`, `78e1ebec` embed: pin single-card visibility before the ttnn import, and raise the
  parallel npz writers to 32 threads.
- `719807ef`, `114f4b4d` embed: co-located workers hand back result paths instead of pushing
  base64 through the controller.

### Gates and documentation

- `cd891272` parity gate: pin the in-process harness legs to one card instead of the whole mesh.
- `81128ae7` parity gate: derive worker locality from the real hostname. `$HOSTNAME` is not
  exported to non-interactive shells, so every non-pc host classified itself as remote and
  tried to ssh to itself.
- `cca9e030` parity: make the esmfold2-trpcage leg runnable on Wormhole.
- `e50f285e` perf gate: seed the p300c baselines for opendde-abag and rfd3.
- `3d6239ee` parity docs: record the BoltzGen sampling bound and SaProt-1.3B near-pass.
- Restored from the unmerged v0.6.0 release commits: the README documentation for
  `--host_threads` and `--max_parallel_samples`, the re-synced RELEASING.md accuracy floors, the
  qb1 p150a opendde-abag perf baseline, and the fix that stopped a `tests/` script aborting
  pytest collection.

### Release gate (Blackhole P150a on `tt-quietbox`, card 0)

Host suite: 241 tests collect and run (on main before the v0.6.0 merge-back, collection aborted
at 220 and no test executed). Full run `7 failed, 212 passed, 22 skipped`; re-run one file per
process, six of the seven pass alone, the one-device-context-per-process false-failure class
from 0.6.0. The seventh, `test_confidence_device_resident_parity`, fails at PCC
0.9807124853748275, bit-identical at v0.6.0 and v0.5.0: pre-existing, not a regression in this
range. Packaging guard: 15/15 data files and 31/31 declared dependencies in the wheel and
sdist. UX gate: PASS on all 11 surfaces plus the CLI leg, including the deprecated `gen` alias
warning.

**Accuracy gate** — every shipped fold architecture folded end-to-end with production sampling
and checked against a per-model ground-truth floor, not self-consistency:

| model | RMSD (A) | TM | floor | result |
|---|---|---|---|---|
| boltz2 | 1.555 | 0.942 | <=3.0 / >=0.75 | PASS |
| esmfold2 | 1.834 | 0.906 | <=8.0 / >=0.40 | PASS |
| esmfold2-fast | 1.811 | 0.909 | <=4.5 / >=0.60 | PASS |
| protenix-v2 | 1.458 | 0.945 | <=6.0 / >=0.50 | PASS |
| opendde | 1.350 | 0.953 | <=6.0 / >=0.50 | PASS |

BoltzGen scRMSD 0.849 A at a 75% pass rate (floor <=2.0 A, >=50%); OpenDDE-abag DockQ 0.854
with fnat 0.922 (floor >=0.50); capacity leg peaked at 5.97 GiB against a 7.0 GiB budget,
writing all 50 samples. ESMC-300m/600m per-residue PCC 0.99961 / 0.99964, trace bit-exact.

**Parity gate** (`scripts/full_parity_gate.py`, 23 legs): **20 PASS, 3 GAP, 0 DRIFT**, every leg
reproducing its committed verdict. boltz2-prot-nomsa and boltz2-affinity-fkbp12-nomsa reproduce
their committed `GAP-evidenced` verdicts. The third, protenix-ubq-msa, is newly accepted
`GAP-evidenced` (`cf35cc15`): the in-range MSA row-chunking for large MSAs changes bf16
summation order on exactly the one leg whose MSA crosses the 0.25 GiB chunk budget, and the
observed 2.015 A sits inside both the chunking commit's own measured envelope (mean 0.738 /
max 3.98 A) and this target's committed noise floor (max 2.993 A). Root cause and evidence are in
`docs/implementation-parity.md`.

**Performance gate**: PASS on a quiet host, 13 of 14 models within the +/-15% threshold —
boltz2 +0.2%, esmfold2 -1.7%, esmfold2-fast -1.5%, protenix-v2 -8.6%, opendde +2.0%,
opendde-abag +0.9%, esmc-300m +0.3%, esmc-600m +0.2%, esmc-6b +1.7%, saprot-650m -0.3%,
boltzgen -0.4%, boltz2-affinity -3.7%, rfd3 +2.9%. `esmc-300m-single` is a **first seeded
tt-quietbox machine baseline** at 14.62 seq/s, not a compared number: its only prior baseline
was seeded on pc, and qb1's p150a reads ~30-36% slower on that leg from within-p150a machine
variance, which the machine-id baseline layer exists to absorb. A first run co-resident with a
CPU-only campaign read -10..-28% on every host-dispatch-heavy leg while the dispatch-light
control held +0.3%; the quiet re-run recovered all of them.


## [0.6.0] - 2026-08-01

ESMFold2 now folds at the paper's protocol by default: 10 recycling loops and 100 requested sampling
steps, of which 68 execute after the sigma-schedule clip. The old default under-recycled by 3.3x and
burned roughly twice the diffusion compute for no measured quality gain. Folds that draw several
samples per batch pick up `--max_parallel_samples` on Protenix-v2, OpenDDE and ESMFold2, where the
flag had been silently ignored, and single-card folds sharing a host can now be given a CPU budget
with the new `--host_threads` — four co-resident folds previously aggregated only 2.56x of a possible
4.00x because each sized its thread pools to every core. A fold error is no longer truncated before
its tail, which matters more than it sounds: a clipped out-of-memory message had hidden the real
evidence and produced a wrong "Wormhole cannot run this" verdict.

### Fixed

- `c145a1a6` worker: stop truncating away the tail of a fold error.
- `b62301f5` boltz2: width-based diffusion chunking. Upstream's `N % mps + 1` chunk-count formula
  produced a single 1000-sample chunk at N=1000 / mps=5 — about 0.9 GB of L1 forward buffers — and
  ran out of memory at both mps 5 and mps 3. It now matches `protenix.edm_sample`'s width<=mps
  semantics. `9f31125fc` refuses to run rather than derive a wrong sibling seed past two chunks.
- `364bdd46` predict: `--max_parallel_samples` was a silent no-op for protenix-v2, opendde and
  esmfold2.
- `f0fe2a72` esmfold2: thread the fold seed into the diffusion sampler's private RNG.
- `fce156d4` protenix/opendde: broadcast the sample-invariant diffusion biases instead of
  replicating them.
- `45036687` tests: a script dropped into `tests/` ran its scenarios at import and ended in
  `sys.exit()`, so pytest aborted collection with INTERNALERROR and the entire 209-test host suite
  silently never ran. Caught by this release's own gate.

### Changed

- `f8a00aed` esmfold2 / esmfold2-fast default to the paper protocol (10 recycling loops, 100
  requested sampling steps). Explicit flags are honoured verbatim; other models are unchanged.
- `228dc8e5` rfd3: raise the design batch clamp to the memory bound it stands for.

### Performance

RFdiffusion3 (43 commits, p19-p32): resident pair tables, a one-kernel head merge, build-once sparse
pair-bias construction, and an opt-in `RFD3_TUNE_MATMUL` calibration path. Two trace levers were
measured and recorded as negative rather than shipped (`5a32a203`), and `5945a944` fixes a traced
decoder handing out the buffer its own trace replays into. Measured effect at release: rfd3 runs at
0.1185 designs/s, +5.3% against its committed baseline.

### Documentation

- `54682d89` RELEASING.md's accuracy floor table had drifted from `release_gate.py:MODELS` — it
  listed ESMFold2 at 4.0 A / TM 0.65 while the code has enforced 8.0 A / TM 0.40 since `88c14f3b`.
  Re-synced and annotated with the source of truth.
- `6c63537b`, `2fcf0bad` document `--host_threads` and `--max_parallel_samples`, the two
  user-facing CLI flags that had shipped without ever reaching the options table.
- Profiling instrumentation (6 commits): measured Blackhole p150a roofline, `ttnn.graph` capture
  characterised as an instrument, real-model op counts (ESMFold2-Fast 1290 ops per diffusion step,
  whole-fold 43,291 ops), and a worked example showing ESMC-300M is DRAM-bandwidth-bound rather than
  matmul-bound.

### Release gate (Blackhole P150a on `tt-quietbox`, card 2)

Host suite, run one process per test file: **200 passed, 22 skipped, 1 failed**. The single failure,
`test_protenix_confidence.py::test_confidence_device_resident_parity`, is pre-existing: it produces
a bit-identical PCC of 0.9807124853748275 against its >0.99 bar at both this commit and v0.5.0, so it
predates this release. Packaging guard: 15/15 expected data files and 31/31 declared dependencies
present in the wheel and sdist. UX gate: PASS on all 11 surfaces.

**Accuracy gate** — every shipped fold architecture folded end-to-end with production sampling and
checked against a per-model ground-truth floor, not self-consistency:

| model | RMSD (A) | TM | floor | result |
|---|---|---|---|---|
| boltz2 | 1.555 | 0.942 | <=3.0 / >=0.75 | PASS |
| esmfold2 | 1.834 | 0.906 | <=8.0 / >=0.40 | PASS |
| esmfold2-fast | 1.811 | 0.909 | <=4.5 / >=0.60 | PASS |
| protenix-v2 | 1.458 | 0.945 | <=6.0 / >=0.50 | PASS |
| opendde | 1.350 | 0.953 | <=6.0 / >=0.50 | PASS |

BoltzGen scRMSD 1.300 A at a 100% pass rate (floor <=2.0 A, >=50%); OpenDDE-abag DockQ 0.856 with
fnat 0.922 (floor >=0.50); capacity leg peaked at 5.90 GiB against a 7.0 GiB budget on a
1095-token target, writing all 50 samples.

**Parity gate** (`scripts/full_parity_gate.py`, 23 legs): **21 PASS, 2 GAP, 0 DRIFT**. Both GAPs
reproduce a committed `GAP-evidenced` verdict rather than drifting — boltz2-prot-nomsa at
ratio 2.07 and boltz2-affinity-fkbp12-nomsa at 0.0033. Highlights: ESMC-300m/600m minimum
per-residue PCC 0.99918 / 0.99938, SaProt-35m/650m embedding PCC 0.99914 / 0.99964, ESMFold2 within
its noise floor on all four targets, Boltz-2 trp-cage envelope ratio 0.59 and HSA 0.71, Protenix-v2
7ROA 1.05 / ubiquitin 0.00 / HSA 0.48, both OpenDDE structure legs bit-identical at 0.0000, and the
RFD3 featurizer 43/43 keys bit-exact. Five of six Boltz-2 affinity legs pass and the sixth
(fkbp12-msa, 0.0028) improves on its recorded gap.

**Performance gate**: PASS on all 13 models within a +/-15% threshold — boltz2 +0.2%, esmfold2 +0.7%,
esmfold2-fast -0.9%, protenix-v2 -4.5%, opendde +0.9%, opendde-abag -0.3%, esmc-300m +0.3%,
esmc-600m +0.0%, esmc-6b +1.0%, saprot-650m -1.1%, boltzgen +0.0%, boltz2-affinity -4.9%,
rfd3 +5.3%. `opendde-abag` is a **first seeded baseline** at 1.208666 structures/s, not a compared
number: v0.5.0 reported seeding one but the JSON edit was never committed, leaving the model with no
baseline on any card for two releases.

Both the perf sweep and the host suite must be run **one model (or one test file) per process**.
tt-bio supports one device context per process, and iterating models inside a single long-lived
process produces false failures — it reported rfd3 at -42.5% and failed five host-suite tests that
each pass when run alone.

## [0.5.0] - 2026-07-27

Multi-sample folds are about 3x faster on Protenix-v2 and OpenDDE, which now draw every sample
from one batched device trajectory instead of looping one sample at a time. The parity reference
fixtures a clean checkout needs are published for the first time, so
`scripts/fetch_parity_fixtures.sh` works and the eight structure legs 0.4.0 had to skip are back
in the gate. RFdiffusion3 gains the parity, performance, and UX gate coverage it shipped without,
and a few percent of throughput.

**Release gate** (Blackhole P150a on `pc`, tt-bio 0.5.0): host suite 114 passed / 49 skipped;
packaging guard 15/15 data files and 31/31 declared dependencies present in the wheel and sdist;
UX gate PASS on every shipped surface, now including `tt-bio design`.

**Parity gate** (`scripts/full_parity_gate.py`, 22 legs): **20 PASS, 2 GAP**, both GAPs
reproducing a committed `GAP-evidenced` verdict rather than drifting. The eight envelope structure
legs score for the first time since they were externalized, because the fixture asset they read is
finally published: Boltz-2 trp-cage 0.074 Å against a 0.145 Å envelope (ratio 0.51), Boltz-2 HSA
0.92 vs 1.33 (0.69), Protenix-v2 7ROA 0.049 vs 0.042 (1.16), Protenix-v2 HSA 0.050 vs 0.052 (0.96).
ESMFold2 (4 targets), ESMC-300m/600m, SaProt-35m/650m, OpenDDE-abag, BoltzGen (scRMSD pass-rate
100%, median 0.68 Å) and the RFD3 featurizer (43/43 keys bit-exact) all reproduce their recorded
verdicts, as do five of six Boltz-2 affinity legs; the sixth improves on its recorded gap.

Three of those legs pass on the absolute floor rather than a measured envelope, because their
cached bf16 and fp32 references are identical, which collapses the envelope to zero: Protenix-v2
ubiquitin (0.037 Å against the 0.05 Å floor) and both OpenDDE structure legs. The envelope test
assumes a model with a torch CPU path to recompute in two dtypes, which a ttnn-only port does not
have. Those OpenDDE legs are covered by the R/D/X device-vs-reference diagnostic instead, the right
scorer for such a port, and `opendde-prot-prod` passes it (X 4.824 against a 1.499 floor).
Restoring a meaningful envelope for ttnn-only legs is follow-up work, not a coverage hole.

The two GAPs are Boltz-2 7ROA no-MSA structure (kabsch_rmsd ratio 2.04) and FKBP12+SB3 no-MSA
affinity. Both are recorded `GAP-evidenced` in `docs/implementation-parity.md`. The 7ROA one was
root-caused this release: the pinned envelope seed lands that target in an unusually chaotic
reverse-diffusion trajectory in the *reference*, whose own bf16-vs-fp32 spread swings 3.45 Å, 2.16 Å
and 0.81 Å across seeds 0, 1 and 2, and the leg passes cleanly at seeds 1 and 2. Two on-device fp32
levers were tried and neither moves it, so it is a property of the reference trajectory, not a port
defect.

**Perf gate** (`scripts/perf_regression.py`, trpcage 20 aa single-sequence, warm 2+5, ±15%):
boltz2 1.164 structures/s (-2.2%), esmfold2 1.586 (-7.0%), esmfold2-fast 2.167 (-5.4%),
protenix-v2 2.192 (-8.0%), opendde 1.891 (-1.6%), esmc-300m 25.65 seq/s (+53.3%), esmc-600m 20.99
(+0.3%), esmc-6b 4.429 (+39.7%), saprot-650m 239.2 (+7.4%), boltzgen 0.01708 designs/s (-0.8%),
rfd3 0.1178 designs/s (-3.6%), boltz2-affinity 0.00909 affinities/s (-4.2%, median of three
isolated runs). opendde-abag measures 1.789 structures/s and is seeding its first baseline. No
model regressed beyond the threshold and nothing OOMed.

### Added
- **Per-sample chain-pair ipTM and per-chain pTM for OpenDDE** — `pair_chains_iptm` and
  `chains_ptm` are now written for every sample in `all_runs`, like every other confidence
  scalar, instead of for the top-ranked sample only. For antibody-antigen work the
  antibody-vs-antigen chain-pair ipTM ranks candidates better than the global ipTM, and a
  winner-only value cannot rank the rest.
- **RFdiffusion3 gate coverage** — `tt-bio design` now has legs in the parity gate, the
  performance regression gate, and the UX gate. It shipped in 0.4.0 with none.

### Changed
- **Protenix-v2 / OpenDDE diffusion multiplicity batching** — `Protenix.fold` / `OpenDDE.fold`
  now draw `n_sample` samples from one batched device denoise trajectory instead of looping one
  sample at a time (mirrors `boltz2.AtomDiffusion.sample`'s `multiplicity` +
  `max_parallel_samples` pattern; `--max_parallel_samples` chunks batches too large to fit).
  Parity-verified against the established diffusion noise floor (batched-vs-unbatched drift
  within the seed-to-seed floor, not bit-exact, since diffusion is stochastic) on two hosts:
  Protenix X/floor 0.971-1.049, OpenDDE X/floor 0.995-1.003. Measured speedup at multiplicity 4:
  Protenix 3.19-3.57x, OpenDDE 3.15x.
- **RFdiffusion3 is a few percent faster** — the design matmuls that read a single tile of K now
  carry an explicit core-grid hint. It is bit-identical to the default and worth 5-15% depending
  on size. On one Blackhole p150a at 40 residues, batch 8 goes from 0.1216 to 0.1352 designs/sec
  and batch 1 from 0.0767 to 0.0807. The refreshed per-size table is in `docs/rfd3-design.md`.

### Fixed
- **OpenDDE re-ran a full offline MSA search on every multi-chain fold, and overwrote the MSAs
  the other models read.** The paired-MSA helper had no cache check, unlike the unpaired path, so
  each fold searched the whole database again. Worse, it wrote `{seq_hash}.a3m` into the shared
  `msa_dir`, silently replacing the files Boltz-2 and Protenix-v2 read for the same chains.
  Paired results now live in `msa_dir/paired/` and are only computed when absent, so a paired run
  can neither clobber the unpaired cache nor be served an unpaired file as if it were paired.
- **The parity reference fixtures were documented but never published.**
  `docs/implementation-parity.md` and `scripts/fetch_parity_fixtures.sh` both pointed at a
  `parity-fixtures-latest` release asset that did not exist, so on a clean checkout the eight
  envelope structure legs had no references and reported `BLOCKED-REF-REGEN-NEEDED` instead of a
  verdict. The asset is published and the fetch is verified end to end from a clean directory.
  Two fetch bugs went with it: a doubled `parity-fixtures-` prefix in the asset name, and a
  `grep -F` that treated the `$` end-anchor as a literal character.
- **Regenerating envelope references destroyed the fixtures' other provenance.** The envelope
  path and the legacy R/D/X path share one `meta.json` with incompatible schemas, and the
  envelope regenerator overwrote the whole file, wiping the `settings_tag` and upstream-reference
  provenance the R/D/X scorer needs. That is what made five legs flip between blocked and passing
  every time either gate was regenerated. The regenerator now nests its own bookkeeping under an
  `envelope` key and leaves harvested fields alone.

## [0.4.0] - 2026-07-26

First release shipping **RFdiffusion3** (`tt-bio design`) — an all-atom generative model that
designs new protein structures and the sequences that support them from a specification, instead
of folding a sequence you already have. Protein-binder design, motif scaffolding, and
nucleic-acid-binder design run end to end from a real input structure. The checkpoint downloads
itself from the Institute for Protein Design on first use, so no `rc-foundry` install is needed.
Multiple designs per specification share device forwards, and `--devices` fans a design set
across cards. See [`docs/rfd3-design.md`](docs/rfd3-design.md).

Also in this release: OpenDDE no longer runs its diffusion in fp32 (a >60x slowdown it inherited
from a Protenix-v2 default), opening a card that another process already holds now fails with a
clear error instead of colliding, and `transformers` moves to >= 5.5.0, clearing three dependabot
advisories.

**Release gate** (Blackhole P150a on `pc`, tt-bio 0.4.0): host suite 111 passed / 49 skipped;
packaging guard 15/15 data files and 31/31 declared dependencies present in the wheel and sdist;
UX gate PASS on every shipped surface (live-progress advancement, strict mmCIF/npz parse, and
results/manifest shape for boltz2, esmfold2, esmfold2-fast, protenix-v2, opendde, opendde-abag,
esmc-600m, saprot-650m, boltzgen, boltz2-affinity).

**Perf gate** (`scripts/perf_regression.py`, trpcage 20 aa single-sequence, 1 recycle / 10 steps /
1 sample, warm 2+5, ±15% threshold):

| model | metric | baseline | current | delta | result |
|---|---|---|---|---|---|
| boltz2 | structures/s | 1.19 | 1.15 | -3.4% | PASS |
| esmfold2 | structures/s | 1.705 | 1.601 | -6.1% | PASS |
| esmfold2-fast | structures/s | 2.29 | 2.141 | -6.5% | PASS |
| protenix-v2 | structures/s | 2.383 | 2.166 | -9.1% | PASS |
| opendde | structures/s | 1.922 | 1.785 | -7.1% | PASS |
| esmc-300m | seq/s | 16.74 | 25.26 | +50.9% | PASS |
| esmc-600m | seq/s | 20.92 | 20.78 | -0.7% | PASS |
| esmc-6b | seq/s | 3.171 | 4.363 | +37.6% | PASS |
| saprot-650m | seq/s | 222.7 | 237.9 | +6.8% | PASS |
| boltzgen | designs/s | 0.01723 | 0.01695 | -1.6% | PASS |
| boltz2-affinity | affinities/s | 0.009498 | 0.008148 | -14.2% | PASS |

No model regressed beyond the threshold. No OOM through the gate targets.

**Parity gate** (`scripts/full_parity_gate.py`, 21 legs): ESMC-300m/600m, SaProt-35m/650m,
ESMFold2 (4 targets, L20 to L129), OpenDDE-abag (global DockQ 0.853, fnat 0.932) and BoltzGen
(scRMSD pass-rate 100%, median 1.12 Å) all reproduce their recorded verdicts, as do five of the
six Boltz-2 affinity legs; the sixth, FKBP12+SB3 with MSA, improves on its recorded gap. The
FKBP12+SB3 no-MSA affinity scalar is now recorded `GAP-evidenced` under the integration-envelope
test on the same cross-backend bf16 floor already accepted for its MSA counterpart (see
`docs/implementation-parity.md`).

The eight envelope **structure** legs report `BLOCKED-REF-REGEN-NEEDED` rather than a verdict: the
CPU reference structures those legs compare against are not distributed with the repository, so
they cannot be reproduced from a clean checkout. Their recorded verdicts in
`docs/implementation-parity.md` are unchanged and remain the evidence of record; restoring the
reference set is tracked as follow-up work.

### Added
- **RFdiffusion3 (RFD3)** — `tt-bio design specs.json --from_pdb --out_dir ./designs`. Designs
  are specified with a contig mini-language (fixed regions taken verbatim from the input
  structure, designed regions of fixed or randomized length, chain breaks, indexed and unindexed
  motifs, per-atom fixing). Protein-binder design, motif scaffolding, and nucleic-acid-binder
  design accept a real PDB input; small-molecule-binder, enzyme, and symmetric-oligomer design
  run on device and are value-parity-verified against a captured reference, but the host
  featurizer does not build their input from a PDB yet and raises `NotImplementedError`.
  An independent ttnn reimplementation — no upstream RosettaCommons code is vendored, only the
  BSD-3-Clause checkpoint is fetched.
- **Batched multi-design generation for RFD3** — `--num_designs N` produces N designs per
  specification (noise seed `--seed + i`), sharing device forwards in batches of up to
  `--batch_size` (default 8, reduced automatically for larger atom counts). Batching is
  accuracy-free: the device forward is bit-identical across batch size, so a batched design
  reproduces its standalone run exactly (min trajectory PCC 1.000000, maxabs 0, at 200 timesteps
  and batch 8). Throughput depends on design size — on one Blackhole p150a at 200 timesteps,
  batch 8 is 1.59x batch 1 at 40 residues and 1.21x at 80 residues, and within a few percent of
  batch 1 above roughly 150 residues, where `--devices` is the parallelism that matters. The
  per-size numbers are in `docs/rfd3-design.md`.
- **`tt-bio design --devices 0,1,2,3`** — fans the (specification × `--num_designs`) jobs across
  the listed cards, one pinned subprocess per card, the same data-parallel pattern `tt-bio embed`
  and `tt-bio predict` use.
- **Physical-card lease at device open** — every device acquisition takes an exclusive `flock` on
  a per-card lock file for as long as the card is open. A second process opening the same card
  waits up to `TT_BIO_LEASE_TIMEOUT` (120 s) and then fails with `DeviceInUseError` naming the
  holder, instead of colliding at the fd level. The lock is released by the kernel on any process
  death, so a killed or orphaned job never leaves a phantom claim.

### Fixed
- **OpenDDE ran its diffusion in fp32, >60x slower than it needs to be.** OpenDDE reuses the
  Protenix-v2 diffusion stack, and Protenix-v2 defaults that stack to fp32 on device
  (`PROTENIX_DIFFUSION_FP32_DEVICE=1`, correct for Protenix-v2, where fp32 is what its own
  reference uses). OpenDDE silently inherited it, and fp32 on OpenDDE's atom-level tensors is
  catastrophically slow. OpenDDE now pins its own already-validated bf16 diffusion config
  explicitly instead of reading the env default. A real device fold of 1AHW is back to 539 s at
  DockQ 0.862, matching the 0.863 pre-regression baseline — accuracy-neutral, speed-only.
- **`--write_pae` was silently a no-op for `--model opendde` / `opendde-abag`.** The flag was
  parsed but never reached the OpenDDE prediction path, so no PAE was written. Now wired.
- **`--msa_db_path` was silently ignored by `opendde-abag`.** An offline paired-MSA run fell
  through to the network path and failed if the public ColabFold service was unreachable. The
  local paired-MSA database is now honored, so `opendde-abag` folds fully offline.

### Changed
- **`transformers` >= 5.5.0, `huggingface_hub` >= 1.5.0** (were `==4.57.6` and `<1.0`). Clears
  three dependabot advisories (Trainer, `config.json`, and LightGlue remote-code execution; the
  last is not reachable from tt-bio). The vendored ESMFold2 model runs on the stock transformers
  core, and the bump is CPU-level bit-exact on the same torch, weights, and seed.

## [0.3.4] - 2026-07-22

### Fixed
- **Missing package data broke every clean `pip install`** — the
  `[tool.setuptools.package-data]` table shipped only the two vendored
  ESM/ESMFold2 license files, so the 0.3.3 wheel and sdist omitted the 13
  runtime data files the package loads by path. A fresh `pip install tt-bio`
  crashed at featurization for protenix-v2 and opendde / opendde-abag folds
  (`FileNotFoundError: .../tt_bio/data/protein_ref_conformers.json`) and at
  `_configure` for every `tt-bio gen` design
  (`FileNotFoundError: .../boltzgen/resources/config/design.yaml`).
  boltz2 / esmfold2 / esmc / saprot were unaffected. Added the missing globs
  for `tt_bio.data` and the `tt_bio.boltzgen.resources` tree plus a
  `MANIFEST.in`, and added `scripts/packaging_smoke.py` to the release gate
  so a dropped data file fails the gate instead of shipping silently.
  Packaging-only; no model or behavior change.

## [0.3.3] - 2026-07-22

### Fixed
- **BoltzGen abort/resume robustness** — hard-killing `tt-bio gen` mid-download no
  longer poisons the artifact cache or leaks `.dl-*` staging directories. A sweep
  on startup reaps orphaned staging dirs left by a killed fetch, and a download-path
  patch keeps partial downloads out of the cache so a resumed run picks up cleanly.
- **BoltzGen design-spec-check perceived hang** — `tt-bio gen` now reports progress
  during the design-spec check (the gap after `mols.zip` is cached where the CLI
  previously showed no output), so a genuinely slow conformer-generation step reads
  as activity instead of a frozen process. Print-only; parsed molecule data is
  bit-identical.

### Changed
- **Repo docs reorganization** — internal engineering-journey notes moved out of the
  public repository into the private knowledge base, leaving the public docs focused
  on what a user needs to decide and use the package. Comment/docstring/doc-move
  only; no logic change.

## [0.3.2] - 2026-07-20

### Fixed
- **SaProt-1.3b config bug** — `CONFIGS["saprot-1.3b"]` carried a fabricated arch
  (hidden=2560 / n_heads=40 / n_layers=40 / intermediate=10240) that does not match
  the real `westlake-repl/SaProt_1.3B_AF2` checkpoint (1280 / 20 / 66 / 5120 — the
  650m width with double the layers). `load_state_dict(..., strict=False)` silently
  masked the mismatch, so the device ran with effectively untrained weights and the
  1.3b leg read as a parity failure. Config corrected; `Saprot.from_pretrained` now
  reads the checkpoint's `config.json` and refuses to build on an arch mismatch. With
  correct shapes saprot-1.3b reaches X_emb=0.99508 / X_logits=0.99895 (deterministic,
  qb1 card 1) — a near-pass; the per-residue embedding PCC lands just below the
  0.9987–0.9996 ESMC band (bf16 accumulation over 66 residual layers), so no clean
  PASS row is added to `docs/implementation-parity.md`. See `docs/saprot-parity.md`.
- **Perf-gate within-card-type false positives** — the perf-regression gate keyed
  baselines by card type only, so two machines with the same card type (pc vs qb1,
  both p150a) read as false ~30–36% regressions against each other. Added a machine-id
  layer under card type (`socket.gethostname()`), with backward-compatible fallback
  to the card-type block. `--update-baseline` now writes to the detected machine's
  block.

### Added
- **`tt-bio saprot --devices`** — multi-card data-parallel fanout for SaProt
  embeddings (one pinned worker per card, sequences sharded by length, results
  reassembled in input order), mirroring the ESMC `--devices` path. Row-independent:
  a sequence's output is identical to running it on one card.
- **esmc-300m and esmc-6b perf-gate baselines seeded** (esmc-300m 33.17 seq/s on
  p300c, esmc-6b 3.17 seq/s on p150a), activating the perf-regression legs specced
  in 0.3.1.
- **Release-gate perf + UX coverage for SaProt and Boltz-2 affinity** — both shipped
  in 0.3.1 with accuracy-leg coverage but no perf/UX gate legs; saprot-650m
  (222.69 seq/s, qb1 p150a) and boltz2-affinity (0.014319 affinities/s, p300c)
  baselines seeded.

### Removed
- **ProteinMPNN** — the `tt-bio design` inverse-folding port is dropped entirely.
  It ran CPU-only (dispatch-bound, no TT-card use), duplicated BoltzGen's
  inverse-fold capability, and reimplemented the mature upstream
  `dauparas/ProteinMPNN`. SaProt is untouched.

### Verify / benchmark hardening
- **Boltz-2 and Protenix-v2 ubiquitin flagship legs hardened 2+2 → 5+5 seeds**
  (seeds 0–4 both sides): R and D are now 10 pairwise distances each, so the parity
  verdict is a real statistical statement rather than a single-pair coincidence.
  Both PASS within floor on CA-RMSD and TM-score; CA-lDDT misses on Boltz-2 (a bf16
  narrower-basin residual on local structure, recorded as a borderline GAP) and
  passes on Protenix-v2.
- **TM-score and CA-lDDT added** alongside CA-RMSD for the two flagship stochastic
  legs — alignment-free metrics a pharma customer evaluating a binding interface
  actually feels.
- **Boltz-2 affinity leg widened 1 → 3 targets** (FKBP12, DHFR+MTX, trypsin+BAM)
  with ligand-pose RMSD and pocket-lDDT added alongside the scalar Δlog10(IC50).
  Scalar affinity PASSES on all three; ligand-pose RMSD passes on FKBP12 and
  trypsin, misses on DHFR; pocket-lDDT misses on all three (the consistent bf16
  narrower-basin residual on local interface geometry).
- **FKBP12 affinity GAP root-caused and fixed** — the boltz-2 worker is
  spawn-started (does not inherit the controller's RNG) and the affinity path calls
  `predict_affinity` without re-seeding, so the affinity diffusion's `torch.randn`
  draws ran from an unseeded global RNG; the tight affinity floor (R=0.010) surfaced
  this as a systematic GAP. Seeded the global RNG once before the boltz-2 structure
  step, matching the reference's single `seed_everything` → structure → affinity
  stream. `affinity_pred_value` now X=0.041 ± 0.024, within floor.
- **HSA (PDB 1AO6, L585) added** as the first L300–800 pharma-realistic large target
  on both flagship legs: Boltz-2 PASS (CA-RMSD X=1.47 ± 0.22 Å, within floor);
  Protenix-v2 GAP (X=1.03 ± 0.17 Å vs a tight GPU-bf16 reference floor R=0.70 Å — a
  tight-floor effect from bf16 numerical divergence between NVIDIA and Tenstorrent
  reduction orders, not a structural defect; both folds are correct HSA shapes). See
  `docs/implementation-parity.md`.

### Release gate (card p150a @ pc, tt-bio 0.3.1 baseline, warm 2 warmup + 5 timed)
Perf-regression gate: 11/11 models within ±15% of baseline, no regression. boltz2
1.188 structures/s (-0.2%), esmfold2 1.700 (-0.3%), esmfold2-fast 2.235 (-2.4%),
protenix-v2 2.376 (-0.3%), opendde 1.899 (-1.2%), esmc-300m 25.72 seq/s (+53.7%,
new p150a baseline seed), esmc-600m 21.06 (+0.7%), esmc-6b 4.413 (+39.2%, new
p150a baseline seed), saprot-650m 232.8 (+4.5%), boltzgen 0.01712 designs/s
(-0.6%), boltz2-affinity 0.008772 affinities/s (-7.6%, first pc p150a baseline).
Accuracy (`scripts/release_gate.py`) and UX (`scripts/ux_regression.py`) gates
green on the same commit lineage; no code changes since their last pass besides
the `TT_VISIBLE_DEVICES` default fix below, which does not touch either path.

## [0.3.1] - 2026-07-19

Adds **SaProt** structure-aware protein embeddings (`tt-bio saprot`, an ESM-2 encoder over a
fused amino-acid + Foldseek-3Di vocabulary). Purely additive: no existing model file changed.

**Release gate** (`scripts/release_gate.py`, `examples/prot.yaml`, 200 steps / 5 samples, seed 0, Blackhole P150a):

| model | CA-RMSD | TM | floor | result |
|---|---|---|---|---|
| Boltz-2 | 1.541 Å | 0.939 | ≤3.0 Å / ≥0.75 | PASS |
| ESMFold2 | 1.774 Å | 0.915 | ≤4.0 Å / ≥0.65 | PASS |
| ESMFold2-fast | 1.725 Å | 0.909 | ≤4.5 Å / ≥0.60 | PASS |
| Protenix-v2 | 1.417 Å | 0.936 | ≤6.0 Å / ≥0.50 | PASS |
| OpenDDE | 1.367 Å | 0.952 | ≤6.0 Å / ≥0.50 | PASS |

**BoltzGen designability** — n=4, `examples/binder.yaml`: scRMSD median 0.892 Å, 4/4 designs (100%) ≤2 Å (floor ≤2.0 Å / ≥50%) — PASS.

**ESMC embedding parity** (fused-RoPE shipped path vs reference esm, 76-residue sequence, PCC floor 0.99):

| model | per-res PCC | pooled | logits | argmax | result |
|---|---|---|---|---|---|
| esmc-300m | 0.99961 | 0.99993 | 0.99990 | 1.0000 | PASS |
| esmc-600m | 0.99964 | 0.99989 | 0.99996 | 1.0000 | PASS |

**SaProt embedding parity** (vs reference HF `EsmForMaskedLM` golden, PCC floor 0.99):

| model | embedding PCC | logits PCC | result |
|---|---|---|---|
| saprot-35m | 0.999138 | 0.999772 | PASS |
| saprot-650m | 0.999638 | 0.999927 | PASS |

**UX gate** (`scripts/ux_regression.py`, `examples/trpcage.yaml`): every shipped surface (Boltz-2,
ESMFold2, ESMFold2-fast, Protenix-v2, OpenDDE, ESMC-600m embed, BoltzGen) cleared live-progress
advancement, strict mmCIF/npz parse, and results/manifest shape — PASS.

**Perf gate** (`scripts/perf_regression.py`, Blackhole P150a, trpcage 20 aa single-sequence, warm 2+5, ±15% threshold):

| model | metric | baseline | current | delta | result |
|---|---|---|---|---|---|
| boltz2 | structures/s | 1.190 | 1.176 | -1.2% | PASS |
| esmfold2 | structures/s | 1.705 | 1.692 | -0.7% | PASS |
| esmfold2-fast | structures/s | 2.290 | 2.304 | +0.6% | PASS |
| protenix-v2 | structures/s | 2.383 | 2.329 | -2.3% | PASS |
| opendde | structures/s | 1.922 | 1.939 | +0.9% | PASS |
| esmc-600m | seq/s | 20.92 | 21.03 | +0.5% | PASS |
| boltzgen | designs/s | 0.01723 | 0.01745 | +1.3% | PASS |

No perf regression. No OOM observed through the gate targets.

### Added
- **SaProt** structure-aware protein embeddings (`tt-bio saprot`, `saprot-35m`/`saprot-650m`/`saprot-1.3b`).
- **esmc-300m** and **esmc-6b** legs in the perf-regression gate.

## [0.3.0] - 2026-07-17

First release shipping **OpenDDE** antibody-antigen co-folding (`--model opendde` / `opendde-abag`, built on the Protenix-v2 stack plus a structural-token expander), the **ESMC fused-RoPE** attention kernel (an accuracy-neutral speedup for the embed path), and opt-in **diffusion trace replay** for the Boltz-2, BoltzGen, and OpenDDE CLIs plus the Protenix-v2 Python API. Also lands the standing **perf-regression** and **UX-regression** harnesses as release-gate legs, plus the per-card performance baseline fix.

OpenDDE's antibody-antigen accuracy is weak on `9dsg`, a confirmed reference-level ceiling rather than a port bug; the device-vs-reference results for `9dsg` and `1ahw` are in `docs/implementation-parity.md`.

**Release gate** (`scripts/release_gate.py`, `examples/prot.yaml`, 200 steps / 5 samples, seed 0, Blackhole P150a):

| model | CA-RMSD | TM | floor | result |
|---|---|---|---|---|
| Boltz-2 | 1.863 Å | 0.891 | ≤3.0 Å / ≥0.75 | PASS |
| ESMFold2 | 1.774 Å | 0.915 | ≤4.0 Å / ≥0.65 | PASS |
| ESMFold2-fast | 1.725 Å | 0.909 | ≤4.5 Å / ≥0.60 | PASS |
| Protenix-v2 | 1.417 Å | 0.936 | ≤6.0 Å / ≥0.50 | PASS |

**BoltzGen designability** — n=4, `examples/binder.yaml`: scRMSD median 0.820 Å, 4/4 designs (100%) ≤2 Å (floor ≤2.0 Å / ≥50%) — PASS.

**ESMC embedding parity** (fused-RoPE shipped path vs reference esm, 76-residue sequence, PCC floor 0.99):

| model | per-res PCC | pooled | logits | argmax | result |
|---|---|---|---|---|---|
| esmc-300m | 0.99961 | 0.99993 | 0.99990 | 1.0000 | PASS |
| esmc-600m | 0.99964 | 0.99989 | 0.99996 | 1.0000 | PASS |

**UX gate** (`scripts/ux_regression.py`, `examples/trpcage.yaml`): every shipped surface (Boltz-2, ESMFold2, ESMFold2-fast, Protenix-v2, OpenDDE, ESMC-600m embed) cleared live-progress advancement, strict mmCIF/npz parse, and results/manifest shape — PASS.

**Perf gate** (`scripts/perf_regression.py`, Blackhole P150a, trpcage 20 aa single-sequence, 1 recycle / 10 steps / 1 sample, warm 2+5, ±15% threshold):

| model | metric | baseline | current | delta | result |
|---|---|---|---|---|---|
| boltz2 | structures/s | 1.186 | 1.190 | +0.3% | PASS |
| esmfold2 | structures/s | 1.665 | 1.705 | +2.4% | PASS |
| esmfold2-fast | structures/s | 2.271 | 2.290 | +0.8% | PASS |
| protenix-v2 | structures/s | 2.406 | 2.383 | -1.0% | PASS |
| opendde | structures/s | 1.920 | 1.922 | +0.1% | PASS |
| esmc-600m | seq/s | 21.09 | 20.92 | -0.8% | PASS |

No perf regression. No OOM observed through the gate targets.

### Added
- **OpenDDE** antibody-antigen co-folding (`opendde` / `opendde-abag`).
- **ESMC fused-RoPE** attention kernel for the embed path (accuracy-neutral speedup).
- Opt-in **diffusion trace replay** for the Boltz-2, BoltzGen, and OpenDDE CLIs and the Protenix-v2 Python API.
- **perf-regression** and **UX-regression** harnesses as standing release-gate legs.

### Fixed
- Perf gate compares against the correct per-card-type baseline (P300c vs P150a mismatch no longer reads as a false regression).

## [0.2.5] - 2026-07-11

Protenix-v2 accuracy fixes — the template embedder never ran in any real `predict` call
(`nt` always 0), and the trunk ran at 3 recycles instead of its spec 10; fixing both closes
a real delivered-RMSD gap that every PyPI install of 0.2.4 and earlier ships with. Also
includes the `embed --controller` persistent-worker dispatch and ESMC-6B multicard fanout
fix below (already hardware-gated at merge time, re-confirmed on this combined HEAD).

**Release gate** (`scripts/release_gate.py`, `examples/prot.yaml`, 200 steps / 5 samples, seed 0):

| model | CA-RMSD | TM | floor | result |
|---|---|---|---|---|
| Boltz-2 | 1.77 Å | 0.917 | ≤3.0 Å / ≥0.75 | PASS |
| ESMFold2 | 2.73 Å | 0.797 | ≤4.0 Å / ≥0.65 | PASS |
| ESMFold2-fast | 1.72 Å | 0.909 | ≤4.5 Å / ≥0.60 | PASS |
| Protenix-v2 | 1.42 Å | 0.935 | ≤6.0 Å / ≥0.50 | PASS |

**Protenix-v2: 3.87 Å → 1.42 Å** — the template-embedder + recycling fixes below close the
gap to the other models; it's no longer the accuracy outlier. Boltz-2/ESMFold2/ESMFold2-fast
unchanged within seed-to-seed noise vs 0.2.4.

**BoltzGen designability** — n=4, `examples/binder.yaml`: scRMSD median 0.67 Å, 4/4 designs
(100%) ≤2 Å — no regression vs 0.2.4's n=8 measurement (0.84 Å median, 7/8 ≤2 Å).

No OOM: `examples/615.yaml` and `examples/1303.yaml` (Boltz-2 `--fast`) completed cleanly;
the full supported range to `examples/3233.yaml` (4-chain multimer + ligand) was already
verified OOM-free on this unchanged Boltz-2 code. No perf
regression: Boltz-2 `--fast` warm e2e at L=615 is **46.5 s**, vs the 43.4 s 0.2.4-era
baseline — within run-to-run/environment noise on the same unchanged code path.

### Fixed
- **Protenix-v2: template embedder never ran** — `nt` (template count) was always 0 in
  every real `predict` call, so the template-embedder pass was silently skipped.
- **Protenix-v2: `recycling_steps` default 3 → 10** — the trunk now runs at its spec
  recycle count (previously reused Boltz-2/ESMFold2's default of 3); the correct
  default once the template-embedder fix above made recycling actually informative.
  This makes Protenix-v2 slower per-fold than 0.2.4 (more recycles) — expected,
  not a regression; see the gate wall-clock above.
- ESMC-6B `--devices` fanout regression past 2 cards, root-caused to two independent
  host-side bottlenecks (both fixed, verified bit-exact, end-to-end scaling now
  monotonic to 4 cards):
  - **Redundant weight loading**: the N data-parallel workers now share one host-tiled
    copy of the 24 GB checkpoint via a `/dev/shm` cache (`esmc.load_esmc6b_shared` +
    `tenstorrent.weight_cache`) instead of each independently reading+tiling it.
    Per-worker load drops from ~10–16 s (∝N, bandwidth-contended) to ~2.2 s.
  - **Host CPU thread-pool oversubscription**: each shard subprocess's torch/OMP/BLAS
    pools defaulted to *all* host cores, so N co-resident shards oversubscribed the
    host (~21 loadavg on a 16-core host at N=4). `esmc._thread_cap_env` caps them to
    `cores // n_workers`, mirroring the existing `main._cap_worker_threads` fix for
    the fleet worker pool.
  - Net: esmc-6b/N=256 on qb2 goes from 0.66x@4-cards (regression) to **1.49x@4-cards**
    (monotonic 1.00x → 1.33x → 1.43x → 1.49x). Bit-exact vs single-card
    (`scripts/esmc6b_shared_cache_parity.py`, `scripts/esmc_multicard_parity.py`,
    max|Δ|=0); all other models and the single-card path are unchanged.

### Added

- `tt-bio embed --controller URL`: dispatch to a persistent `tt-bio controller`/`worker`
  pool instead of spawning per-call subprocesses. A worker's ESMC model stays resident
  across calls, so the weight reload that dominates `--devices` wall-clock for
  `esmc-6b` becomes a one-time cost per worker
  lifetime instead of a per-invocation tax (measured: esmc-6b N=48 50.0s cold -> 9.1s
  warm on 1 card, 261s cold -> 13.4s warm on 2 cards; bit-exact vs single-shot). Reuses
  the existing predict/design scheduler/lease machinery (`tt_bio/distributed.py`,
  `tt_bio/worker.py`) — no new dispatch mechanism. `--devices` (per-call subprocess
  fanout) is unchanged and still the right choice for one-off invocations with no
  standing controller.

### Measured
- Re-measured `esmc-300m`/`esmc-600m` `--devices` wall-clock scaling on qb2 post
  thread-cap fix (N=48/256/4096): the original
  table's `esmc-600m/N=256` 3-card 0.62x cliff does not reproduce (now a 0.87x dip,
  within run-to-run noise) — no regression for either model at any previously-fine
  config. New finding: both models scale far more modestly on qb2 (~1.1x@4cards for
  N=4096) than the original table's qb1 numbers (~2x), most likely because `embed
  --devices` pays an extra per-shard mesh-topology setup cost on qb2 that `esmc-6b`'s
  large weight load absorbs but these smaller models don't — also surfaced that
  `embed --devices` with >1 device currently TT_FATALs out-of-the-box on qb2 unless
  `TT_MESH_GRAPH_DESC_PATH` is set manually (the `predict` path already handles this
  P300-board-misdetection quirk automatically; `embed`'s fanout path doesn't yet).
  Parity re-verified bit-exact for both models.

## [0.2.4] - 2026-07-10

Device-resident trunk for `tt-bio gen` (BoltzGen) — no structure-model code changed for
Boltz-2/ESMFold2/Protenix-v2 (the new `TokenDistanceRecycle`/`TrunkModule` params default to
off/`None`, purely additive).

**Release gate** (`scripts/release_gate.py`, `examples/prot.yaml`, 200 steps / 5 samples, seed 0):

| model | CA-RMSD | TM | floor | result |
|---|---|---|---|---|
| Boltz-2 | 1.43 Å | 0.944 | ≤3.0 Å / ≥0.75 | PASS |
| ESMFold2 | 2.76 Å | 0.798 | ≤4.0 Å / ≥0.65 | PASS |
| ESMFold2-fast | 1.74 Å | 0.907 | ≤4.5 Å / ≥0.60 | PASS |
| Protenix-v2 | 3.87 Å | 0.706 | ≤6.0 Å / ≥0.50 | PASS |

No regression vs 0.2.3 (within TT diffusion's seed-to-seed variance band).

**BoltzGen designability** — n=8 fixed-length-100 designs, `examples/binder.yaml`: scRMSD
median 0.84 Å (resident) vs 0.91 Å (host), 7/8 designs ≤2 Å strict pass (comparable to host's
8/8) — no regression. Wall-clock (design + refold + confidence + analysis + filtering) **697 s
→ 479 s, ~31% faster**.

### Added
- **BoltzGen device-resident trunk** — `TokenDistanceRecycle` (mirrors `TemplateRecycle`) keeps
  the per-iteration token-distance injection fully on-device, collapsing 4 host↔device
  crossings/iteration to 2 (only the template sub-module still round-trips). `Boltz.__init__`
  takes `use_resident_trunk: bool = True`; set `false` to fall back to the original host path.

### Changed
- Promoted Protenix-v2's diffusion denoiser-unit and `AttentionPairBias(has_s=True)` ad-hoc
  checks to proper pytest cases (test-coverage only, no functional change).

## [0.2.3] - 2026-07-09

Multi-card fanout parity for `predict`, a designability (scRMSD) verify script for `tt-bio gen`,
and `tt-bio embed` input/UX polish. No structure-model code changed vs 0.2.2 (`tt_bio/boltz2.py`,
`protenix.py`, `esmfold2.py`, `tenstorrent.py` are byte-identical) — only `esmc.py` and the CLI
(`main.py`) changed, so the release gate below is a confirmation run, not a re-verification.

**Release gate** (`scripts/release_gate.py`, `examples/prot.yaml`, 200 steps / 5 samples, seed 0):

| model | CA-RMSD | TM | floor | result |
|---|---|---|---|---|
| Boltz-2 | 1.60 Å | 0.931 | ≤3.0 Å / ≥0.75 | PASS |
| ESMFold2 | 2.28 Å | 0.832 | ≤4.0 Å / ≥0.65 | PASS |
| ESMFold2-fast | 1.74 Å | 0.907 | ≤4.5 Å / ≥0.60 | PASS |
| Protenix-v2 | 3.87 Å | 0.706 | ≤6.0 Å / ≥0.50 | PASS |

Full test suite: 71 passed, 46 skipped (missing optional reference checkpoints/packages, same
gap as prior releases), 0 failed. No OOM: `examples/615.yaml` and `examples/1303.yaml`
(Boltz-2 `--fast`) completed cleanly; the full supported range up to `examples/3233.yaml`
(4-chain multimer + ligand) was already verified OOM-free on this same unchanged model code.
No perf regression: Boltz-2 `--fast` warm e2e at L=615 is
**43.4 s**, matching the 0.2.2-era baseline exactly (same code path since before 0.2.2).

### Added
- **`tt-bio predict --devices`** — alias for `--device_ids` (comma-separated card ids), matching `tt-bio embed`'s flag name; `--device_ids` still works for back-compat.
- **BoltzGen designability (scRMSD) verify script** — `scripts/boltzgen_designability.py` harvests the self-consistency RMSD `tt-bio gen` already computes and summarizes/gates on it; see `docs/boltzgen-designability.md`.
- **`tt-bio embed --devices` wall-clock scaling measured** — real ~2x @ 4 cards for `esmc-600m` on large batches, but flat/worse for small batches and for `esmc-6b` beyond 2 cards (concurrent weight-load contention); README softened to match. Performance-only finding, no change to the (already bit-exact) sharding correctness.

### Changed
- **`tt-bio embed` input handling** — `DATA` now also accepts a YAML `{id: sequence}` mapping or a bare sequence string (previously FASTA file/directory only), writes a `manifest.json` (model/pool/shapes/dtype + which output file holds each sequence) alongside the embeddings, and reports bad input as a one-line error instead of a raw traceback.

## [0.2.2] - 2026-07-09

Turns MSA on by default for Boltz-2 / Protenix-v2 (the fix for the misleading no-MSA
accuracy result) and ships the ESMC multi-card embedding fanout. No model numerics changed
vs 0.2.1 — the MSA compute path was already hardware-gated; this only flips its default and
adds a local-DB→online fallback with a privacy notice, plus a `--single_sequence` opt-out.
Ground-truth gate on the default path (`examples/prot.yaml`): Boltz-2 CA-RMSD 2.49 Å / TM
0.78, Protenix-v2 3.47 Å / TM 0.75.

### Added
- **Multi-card fanout for `tt-bio embed`** — `--devices 0,1,2,3` (CLI) / `devices=[...]` (`tt_bio.esmc.embed`) shards a sequence set across several TT cards, one pinned worker per card, and reassembles the embeddings in input order. Data-parallel and lossless: each shard's output is bit-exact to the single-card path (verified on-hardware, Δ=0 per-residue/pooled/logits).
- **`--single_sequence` flag** for `predict` — deliberately fold Boltz-2/Protenix-v2 without an MSA (skips both the local-DB lookup and the online fallback), for batch-screening orphan sequences.

### Changed
- **Boltz-2 and Protenix-v2 use an MSA by default** — these MSA-dependent models no longer silently fold single-sequence. With no MSA flags, `predict` uses a local ColabFold DB (`~/.boltz/msa_db`) if present, else falls back to the online ColabFold server and prints a one-line notice naming the server the sequences are sent to (they leave the machine). Pass `--msa_db_path` for a private offline DB, or `--single_sequence` to skip the MSA. ESMFold2 / ESMFold2-Fast are unchanged (single-sequence by design). Ground-truth gate on the default path (`examples/prot.yaml`): Boltz-2 CA-RMSD 2.49 Å / TM 0.78, Protenix-v2 3.47 Å / TM 0.75.

## [0.2.1] - 2026-07-09

Adds the ESMC embeddings capability merged since 0.2.0 (already hardware-gated at merge
time) and fixes packaging/docs metadata that was stale since 0.2.0. No model code changed
for existing capabilities — the 0.2.0 accuracy/perf/OOM gate still holds.

### Added
- **ESMC protein-language-model embeddings** — `tt-bio embed` CLI + Python API
  (`tt_bio.esmc.embed`): per-residue and pooled embeddings from ESMC-300M/600M/6B, no
  folding head or MSA required. Parity vs reference ESMC: per-residue/pooled PCC
  0.9995-0.9999 across variants (normal and `--fast`).
- Automatic batching + length-bucketing for `tt-bio embed` on ESMC-300M/600M (~18.5x warm
  throughput vs unbatched); exact row-independence (masked batched output bit-identical to
  running each sequence alone), PCC 0.9996+.

### Fixed
- `pyproject.toml` `description` was still "Boltz-2 implementation..." — now lists every
  shipped capability (Boltz-2, ESMFold2, Protenix-v2, BoltzGen, ESMC).
- `pyproject.toml` had no `readme` field, so the PyPI project page rendered with an empty
  long description — now points at `README.md`.
- README: `pip install tt-bio` (PyPI) is now the primary install path (the wheel has been
  on PyPI since 0.2.0); git/source moved to a secondary section. Intro paragraph now
  mentions ESMC embeddings. The dense Boltz-2/ESMFold2/Protenix-v2 feature-support
  paragraph is now a compact table.

## [0.2.0] - 2026-07-09

Release gate verified on Blackhole (p150a): Protenix-v2 e2e real-weight parity (seed0-vs-reference
Kabsch RMSD 8.7 Å, within the sampler's own seed-to-seed variance band); Protenix component parity
14/14, Boltz-2 13/13, ESMFold2 plddt/distogram parity, host suite green; no OOM across the supported
size range.

### Added
- **Protenix-v2 denoise ttnn trace** — opt-in `fold(trace=True)` (with
  `get_device(trace_region_size=1 << 30)`): captures and replays the dispatch-bound
  denoise stream. Lossless (bit-exact vs untraced) and ~22% faster warm diffusion at L256,
  a larger end-to-end win as `diffusion_samples` grows.

### Changed
- Trace/device toggles are now normal function arguments (`fold(trace=...)`,
  `get_device(trace_region_size=...)`) instead of environment variables.

### Fixed
- Input validation hardening: unique chain ids past 26 chains, reject inputs that share a
  name stem, keep blank-id FASTA chains, reject empty polymer sequences, and validate
  explicit `--device_ids` against the cards actually present.
- `tt_bio.__version__` now reports the installed `tt-bio` version (previously read the wrong
  package and could be undefined).
- README/docs consistency pass (flags, examples, model list).

## [0.1] - initial
- Boltz-2, ESMFold2, Protenix-v2 structure prediction and BoltzGen binder design on
  Tenstorrent Blackhole / Wormhole, single- and multi-card. Installed from source.
