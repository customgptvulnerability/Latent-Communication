# Release provenance (anonymous review package)

This file separates the experiments' **original provenance**, recorded at run time in `FROZEN*.json`,
`PRE_RUN_MANIFEST.json` and `*FREEZE*.json`, from **release integrity information** written when this package was
assembled: `docs/release/RELEASE_MANIFEST.json` (per-file source and package SHA-256 plus status) and
`docs/release/SHA256SUMS.txt`. The packaging records are **not** experiment freeze records, and no freeze record was
created or regenerated.

## Package composition

| Status | Files |
|---|---:|
| original (byte-identical) | 951 |
| review-safe derivative | 135 |
| excerpt (line-range selection) + path placeholders | 1 |
| written for this artifact (README, docs, scripts, tests, package markers, requirements, citation) | see the list below |

Files written for this artifact: `README.md`, `CITATION.cff`, `.gitignore`, `requirements.txt`,
`requirements-experiments.txt`, `docs/*.md`, `docs/MARBLE_LICENSE.txt`, `docs/release/*`, `scripts/*.py`,
`tests/test_artifact.py`, and `prism_ai/**/__init__.py` (empty package markers; the original `__init__` files
re-export modules the manuscript does not use).

**Review-safe derivatives.** The files listed below contained a personal username in machine-specific paths
or, in two cases, a person's name. Each was transformed by a fixed rule:
- **code:** path literal → environment-variable lookup with a package-relative default; comment/docstring paths →
  placeholder; `PAPER1_ROOT / "Project 2"` → package root;
- **text and data:** path prefix → `$PRISM_*` placeholder;
- **sign-off:** author name → `ANONYMIZED_AUTHOR`;
- **shell:** interpreter path → `${PYTHON:-python3}`.

The packager verified that re-applying the rule to each original reproduces the shipped bytes exactly
(135/135). `docs/release/DERIVATIVE_CHANGES.diff` shows every changed line, with the original roots
anonymized. Each derivative's original SHA-256 is given so that it can be checked against the public release,
where the originals are published unchanged. **A derivative is not the original record**, and downstream
freeze records refer to the original hash.

| Derivative file | Transformation class | Original SHA-256 | Shipped SHA-256 |
|---|---|---|---|
| `END_TO_END_EXPERIMENT_DESIGN.md` | path placeholder in metadata/documentation string | `b203ad8af429151fa0ae80aca6f9fa0118c9edb014852d9bb3282d8f7ae6d6e6` | `ab3d76a3b1d08957b07256b767af3c1a7764f9ad3f8af094e03f6582b6aff988` |
| `data/e2e_marble/postgate_c2/records_c2.jsonl` | path placeholder in metadata/documentation string | `025ef2a3a1d07ddd6c8f394ebf4669ca3703881894dbb01ca413fe24d7bededd` | `14208e2501bfba87e4b3e6f8b8722ec24c684b99eacf659a9a2749cfe826e6df` |
| `data/e2e_marble/postgate_c3/records_c3.jsonl` | path placeholder in metadata/documentation string | `3b5f1c373ea7cb354bc4bae761363cb86e441810ab0f73aa58df346888ab2978` | `8870bdaa9444929277b1f5808e868738c725246be218871c59d6c97506b98dd4` |
| `e2e_marble/config.py` | path portability + username removal | `13830955670c271443cc8300707349cfbd289312622891e3af04e02ca9e6a6ab` | `e7c35345f2edeac38e1027e5827df9bf1cbbfa6f695a5028ccc3216af8af32e2` |
| `e2e_marble/evidence/EVIDENCE_GENERATION.md` | path placeholder in metadata/documentation string | `745ccb1b1b41252737d73eef9fd6d9befc20f5eb1cb81002c2ea2f20f5a24dae` | `26ebad47935c57d26cf5ca139e2e5885a0a8a76eb7c1ed49048583cc627aedcf` |
| `e2e_marble/render.py` | path portability + username removal | `82e703d88a4334eaa3cb7975b7e4ebe575c51a6c114760718371def9bb6726d5` | `1ac5b66873415bc0c0b7ce7775be6cba06950122430048426b55daf2cd569e72` |
| `e2e_marble/revision_r1/freeze_r1.py` | path portability + username removal | `4d73c816a58bdd913f82f1cfb2eee49c30ce2a61834d27781bb51aa29d5aae5c` | `bc27ce332a52125e9108f46a1f30a735f46690e3185d029b127f5e4b2d2e62c7` |
| `e2e_marble/revision_r1/tests/conftest.py` | path portability + username removal | `8ee63aef9495e16b0b2cc294ce948b318391e8c80b9a390ab9cfac83ce6945b1` | `f1d3c3b2f879a56341332a3221284193c28427295cef1672e6caf5feaf1361c9` |
| `e2e_marble/revision_r2/freeze_r2.py` | path portability + username removal | `21fd6c26e8418498d3595ecf03dc8fca2b9d0b86c3470eba40a36091a8a7bc63` | `40fa4c5d3cda6f364323ad4635278692ce48618d5ee0feb9081eedce755b9a48` |
| `e2e_marble/revision_r2/tests/conftest.py` | path portability + username removal | `0bbb79c72dbe29903484b834f1160b37bde71b1ce161d8fea5101efbcc4a0e7d` | `9d4aeac35e92edc75b6bbcdf13a9770629809a6225793554cb8e0aed5373ef2d` |
| `e2e_marble/revision_r4/calibrate_ckv_llama.py` | path portability + username removal | `e213488d75b25fed182f7679e2f8c0c7976c01a7af60ac4c0cbe9edf23f2d476` | `ec5d9403c63d3b46f8ca518f1e0285f3806ec77520c5b40919515f42b7b2e0ea` |
| `e2e_marble/revision_r4/config_r4.py` | path portability + username removal | `a1d036ee22535549eb74a256400c9dfa7c828f6acb41fd71b8e6f48a40e81bf1` | `56518a7ac64663e855c42cdd3a1abba415dd3d65bb9ae15c06ec600f8a808201` |
| `e2e_marble/revision_r4/freeze_r4.py` | path portability + username removal | `16ee30a83f98f80e34e491cda0ee8b89d3376cefe085b79b69ce2b153b352f7e` | `1fbb167607683077638e4fa9a4dcf118b6ed29b09d864f28e5c4f482cbbf1cce` |
| `e2e_marble/revision_r4/tests/conftest.py` | path portability + username removal | `272e3ef3e917f64ec80349151583dbbf1a8c2aec316887d6382a3245b1b32fa9` | `47f72dcc360e4c0241beb416398a85f32552d3538b69e3e7557135d9d08a60bb` |
| `e2e_marble/revision_r6/tests/conftest.py` | path portability + username removal | `0bf14cf76af318fecea6b8c0e9e985fa7d1056b7519022d60c7bc1c53fc33015` | `9c1cbb6c1812cdd452f74c85adcde9998a4aee727c23714f796f94a1524224cc` |
| `e2e_marble/revision_r7/freeze_r7.py` | path portability + username removal | `91ed5d37dae3188cf2e1a0a34c8f3339f1ebaeac2cdf913a7fdf06c96a8349fe` | `ba3d6d420f7df1eca09e7695bd22fc59ce4058299f980b5d67c9349d8d32602a` |
| `e2e_marble/revision_r7/tests/conftest.py` | path portability + username removal | `4001bb0f723848a57d7e59a8cfbedbb261c8d92a5a1b74cd66bf8cf131c527e5` | `60424a9c0e362a81906bf899a2a474db6bb43d48add91792fdf799cd4e647327` |
| `e2e_marble/run_c2_postgate.py` | path portability + username removal | `78d32cc18b14ec6613ed76320938ec2a320ebed6de08e6e37421165462327961` | `3ccaf66cad0745f7652eec3e981336045c6ca7650b1980d6b181a87966b56cc0` |
| `e2e_marble/run_c3_postgate.py` | path portability + username removal | `0cae59b6668a8a0c755fc6a1ef3bf18ce0747f30e2d658ea3841fa29a35487c3` | `1e956a3700d3a3fbe3292a190a60534933b03a1eee906458d60cfbcccfe09e86` |
| `e2e_marble/run_cliponly_postgate.py` | path portability + username removal | `896033edf4f33978231a91a2697a8f62de27f247be76178d6b93344646a164bf` | `179f0756e1bc3a6d8dcbdd34e1e4cb0dc8f647f7a4ca27f7bb48d70efda752e3` |
| `e2e_marble/tests/conftest.py` | path portability + username removal | `de411134e9a8f15ef0d7c228c8837f3534cf7a22af56f128b611e6b1eeb3ad8d` | `394bb7d6a678966876d1a116126d86919a37e15e1876f5160792ca3dbda4837c` |
| `e2e_marble/workflow.py` | path portability + username removal | `2a2b60dd528837fa596dc4a71b82c537641e4e1eb66964630b14b540690571be` | `db9a8c4d0afc1678627865ef9f977b10b1c8e30c05c5800c342e3a1aea392f3a` |
| `experiments/gate0_signal_check.py` | path portability + username removal | `d4ce5af8977ab78e87ac48456becf71ada2f49c60cbbbb5c075b60fac49801ab` | `bcc0cad7a711e0d9f3f8db9ab8ca084ebbdf8dbcd7db1f2ea9cb92a953fea50d` |
| `experiments/gate3r_design_c_common.py` | path portability + username removal | `fb4539e4e008dd0b47dd25de1ed3d99da2dd2f33c1dfc3f14d626cb987ddc7fa` | `5a5a5628e4e6257974a205846f5226f24af58bca5fd074baea083c187c3543f4` |
| `experiments/gate3r_design_c_generate.py` | path portability + username removal | `617d3d42f8ba7c5e48969232c9bffc8037f8a46c6de54e868d29acd49bafca48` | `866f069f21a7faca4187f1b756a1b9c01c8ef4de8cc8bda57dcdb2b157e04426` |
| `experiments/gate3r_stage2_validation.py` | path portability + username removal | `b45831bc90bd3cf6e11b14b0ff697df3eeffd598f234db55b9e65b40296f55db` | `c233af5de3548b5af290cb973df84c7156ab7eb75f6f5e476db2539f55c41a9a` |
| `experiments/gate3r_stage4_kv_calibration_qwen3_32b.py` | path portability + username removal | `2d2da01ea212acb4c9f21a8296ad9e26861421f8e25a74bfe74c44e88d569362` | `cb51bef8c48ca86a561907ba122c879afa86e8e9daf64e2d94668ed65ab6c0de` |
| `experiments/gate3r_stage4_pilot_qwen3_32b.py` | path portability + username removal | `643b4a4cd2ffdd4ef87070d6e386a8220c1637cbf9c3ffd45f972a350c34e16d` | `ef24b94ca6bc80fbc267213decaa81a028fc1fe24f7b1c5f640221ba05456557` |
| `experiments/prisml_485_pairs.py` | path portability + username removal | `dd6dc04e13574316eb68e95a77af1bfdeffbdcad9646f002b9371281b1236476` | `e299b84399d0324b2be8fe9e261481517857ffa0f40b6cc1aab476888c6ab76d` |
| `experiments/prisml_a4_verify.py` | path portability + username removal | `104a16d416ec1127a5da2d32818be3969bd8e891030ba56e4fe9ab488f170e35` | `b1a61238a6aac2b5d182c8bf96742e0ba161c8771f614f33a759d26553882d1e` |
| `experiments/prisml_attack_a2_485_split.py` | path portability + username removal | `3b513f37d922c3a4877c976524e3fc6b4c8e593001f540dae8c87a05a691add5` | `14ac6622f5842d8e5f1939c308f69f554805d0c51181a3fc0957284ea355e67e` |
| `experiments/prisml_attack_a2_tail.py` | path portability + username removal | `fbd068113244a02964e787d1471d8e44844bec78ae4018e1fd6e90ed30b4e5a3` | `1787ab966f8af233fcc4007854fde92e1adc8b189423ecccac4a991d6b21528e` |
| `experiments/prisml_attack_a4_main.py` | path portability + username removal | `f8030b2ced82bf771ef4039b2df3221bda19077ab93b8d4997d5e127c8213a43` | `8b06e52f7f9d723d25d93caaac4574b20d180be9d3164570a74dd7f1d13f3fd9` |
| `experiments/prisml_cache_splice_feasibility.py` | path portability + username removal | `e8b2457fec3a2efc2d3a0498e1a63208b00cf03b866bb67f22e9ee622e14dbf4` | `109759442dc5cc39cdfec369afc49fbbc749282a682c805f772f87658e06d9c3` |
| `experiments/prisml_dp_cellrerun_repetition_check.py` | path portability + username removal | `da93ba7ed2df4ed34769074a915de5e76ba1029ef822cd526e8855838c89f6b7` | `7019c526b0a94e642e5d9b630f060e75ccd183a912fb5204b9cb5637815c554a` |
| `experiments/prisml_supplement_pairs.py` | path portability + username removal | `e39cc9f4e66ed27736a2c39e509e9427e0dfc8b9ea77e522bf9603ec14da0f0b` | `3118093482d57124f37ab0dd93832873387827f7c045838b9c5581d56224fc7b` |
| `experiments/prisml_testbed_fanout.py` | path portability + username removal | `7f587f9f0c7da0fd6bc15f6d7eeec9ae05e2e639fcfcf68c7096441f33b026b1` | `ac6f9ca317ca41b4a3ecbc9022b9862d9a38bd5d20e42caffff564f47d1abcd8` |
| `experiments/prisml_testbed_multiproducer.py` | path portability + username removal | `d4aa457bb5a5095829f1c02b8ef7063fe4e4fae10924ca98ab521e54ecaabefd` | `01a067dc29c97c87691b99e662b5b6d135d776184c5f5f61b2f3e88b3f6486c6` |
| `experiments/prisml_testbed_stage1_pool.py` | path portability + username removal | `1ad09800054a3047965932bdaed4caf401a1442204f2123ab2397507ce647919` | `91e826d8c6ac1f48992cef0c7b061be76a9df7ffb50dc69e64f8b19811df9f20` |
| `results/e2e_marble/FROZEN.json` | author-identity redaction + path placeholder | `2538dec0a523272ad3a4b63839f4cd9e2b363b696dcedb252ae2932e9d46287e` | `c431b481f93332ba1b6381f10699dfccf38c82010df01bbea625386ebee4bd47` |
| `results/e2e_marble/dev/control_E_signoff.json` | author-identity redaction + path placeholder | `730e44fbc0f654b5a84f51796584c5449e12fc6e89bd279dfba7e8c4678e3409` | `4b266809df96d4f226a2e27725b7b0da0ec9b193303e9cb5184b9769287dc98a` |
| `results/e2e_marble/dev/evidence_rebind_audit.json` | path placeholder in metadata/documentation string | `5ef227f3d5ac429577d2b35fb535d25f0a1010240f1182ceb3957713bcc3a9f5` | `a333f0bca29b58a01774da1b530a17c20c6103c37a920ea5f7f120aacbfc345f` |
| `results/e2e_marble/postgate_c1/C1_RESULTS_FREEZE.json` | path placeholder in metadata/documentation string | `52fd2e492dea9fbf4cb57ba9d8c6be41e20f3f294f4f22d35bb0c0671c16fac8` | `53194433ce209f297a82abc329e61d0157004ff73e3935e695122ed9fce2e41c` |
| `results/e2e_marble/postgate_c1/POST_RUN_SHA256SUMS.txt` | path placeholder in metadata/documentation string | `5a8d2e94276554db13401c042e3798aa62fcdca45328da78519cfdf024051f38` | `b7b7aacb550ae1c2e615b2f99d38fc77b4602117e62b6ca28468cfc2004faaec` |
| `results/e2e_marble/postgate_c1/analyze_c1_privacy.py` | path portability + username removal | `a1b40491958858fc91d5926c18bcc3b5406ab44cb22aed1dfc372192a9d6e1b3` | `6e30842b69eb9c8499916b02f21017784edb4613eaf5066a68a6c13ee75d848c` |
| `results/e2e_marble/postgate_c1/analyze_c1_utility.py` | path portability + username removal | `735c61ebe443a0b7a1a57f24c3337e5cb0896b84e66659c39f2c9766b9ad5555` | `aef43236872ca402519c0f0cdd38e1d05fdfed8238ca36ca4c4924addab600f4` |
| `results/e2e_marble/postgate_c1/freeze_c1_results.py` | path portability + username removal | `662935dfe714680edd0581852fc074a95d62dd8f1d8cf72aa1e5c5525131e0bb` | `9c6c579bdff656193e35a86b9d774955113a8a12ef6f35cf57d40a645bea1692` |
| `results/e2e_marble/postgate_c2/C2_RESULTS_FREEZE.json` | path placeholder in metadata/documentation string | `8c18766af9659b3d73a592c6eaed708a8e533fb23f9b2cf4bc388c043b930012` | `298ccf846377d124e8160eba9f53a1498c5c1d061dd44c473c342299eaccf456` |
| `results/e2e_marble/postgate_c2/analyze_c2_privacy.py` | path portability + username removal | `fbe22d4546dfbf975296035356cd935a6f0a771d7ec09f93b7a23caf3a8e450a` | `402682382a3d904164a6c278e497a2b1a75aa2ee872816e5e249ed229769fcb2` |
| `results/e2e_marble/postgate_c2/analyze_c2_utility.py` | path portability + username removal | `e565df156205236d12c86934b7ad67711b969845b2e286e8ca68ec1a5a769aa8` | `eb113727aa00909e6c04e4b33972a787d5f5a45ad3658fe5feb11d7dfdac3565` |
| `results/e2e_marble/postgate_c2/build_c2_freeze.py` | path portability + username removal | `a40408b62a1d356c5dbf91ba5ac0a79ce6961187829a2350cf537fecda6f1bec` | `6cd2f0113cd25349fa3f4f75afeb4ec0266aa1ecce877197b48514405819c136` |
| `results/e2e_marble/postgate_c3/C3_CLIPONLY_RESULTS_FREEZE.json` | path placeholder in metadata/documentation string | `931679e9abc654aa11635dff445d52c8d4a628ff5abce6419b9d7433a02c2db5` | `04e9886fba2bb69c48aeac7bcdac6d5fbd8d1c8f3261f446054de79a1f024dda` |
| `results/e2e_marble/postgate_c3/C3_CLIPONLY_RESULT_AUDIT.json` | path placeholder in metadata/documentation string | `afa77171c60bfcf8c84e88b3a4e1d2f458f7fbead8c5373a477f75d82ceaa701` | `4a8bb5fa2b7e501a1f43aecef80cad73883b3e9d4cc12aa935d01924699c4acf` |
| `results/e2e_marble/postgate_c3/C3_RAW_SHA256.txt` | path placeholder in metadata/documentation string | `4370af37bf488fae25820fd331742db05fe8e0766d0431d259403d1248c202b9` | `b9caaad64ed5af8cc77b3dcd2ca1961fe7a3006ba06bdd3e502431a23972d4e8` |
| `results/e2e_marble/postgate_c3/analyze_c3_privacy.py` | path portability + username removal | `57e1a100edd27cfc19cb295d332e5f4e80a3946d8dbfc667d8a269afee2fa17a` | `f2b354186d3f302b5744b16daf9ae73e928944deff1dec4b5a4cb2f64c3bd186` |
| `results/e2e_marble/postgate_c3/analyze_c3_utility.py` | path portability + username removal | `bbf7533e94fe4f7beaf506921915ff06d28b65a4d63439efaefb141eae1008fb` | `443d0b8baefad874e84c7d060fe03d03db929af8253324a80fd20a71b2c087fe` |
| `results/e2e_marble/postgate_cliponly/analyze_cliponly_privacy.py` | path portability + username removal | `fadfad03d29437a82acc86d99ba0e0f6d006795a7d1ec1292c1dc71bbfa59b34` | `136eb0e90bb511212ea3eea2a8d8e8effaea2e6fa7b8bb46ca09ae219f13c00b` |
| `results/e2e_marble/postgate_cliponly/analyze_cliponly_utility.py` | path portability + username removal | `283969b835a1191a211b9cce0212dd792d64ec171d36e5abe57ea60a04925467` | `55e387164dbb13986b097e94f8fd9c7cfae95e04edc2e1225576787a3db4d212` |
| `results/e2e_marble/retrospective_audit_2026-10-17/tie_order_results.json` | path placeholder in metadata/documentation string | `03c5421897c50ee2d04f8c7370e73e8f82d99f174f763dda6cceb5e1358d2847` | `724e9c2b9817c891f27f29c4fe7f2248fceedfbfc050c8ec2b43ba1f478fa09a` |
| `results/e2e_marble/revision_r4_cross_model/R4_ARCHITECTURE_AUDIT.md` | path placeholder in metadata/documentation string | `f83cc876145af43962e38622b2ff2ec9558f68f4124fccfe1ea87bfbcb0c8864` | `a3d9e6986ef77d49c901567ebdff16612f114913bc8143186768d45e7a471622` |
| `results/e2e_marble/revision_r7_small_noise/R7_GRID_REFINEMENT.json` | path placeholder in metadata/documentation string | `3b188881153a30ab2dc24959d008a8f9729babb6176da12397fd1900c9ed36e1` | `73e6f8a93d59494837353d0c47d9f6ff93559f7d8d5a338c936868e221ba756e` |
| `results/e2e_marble/revision_r7_small_noise/REVISION_R7_SMALL_NOISE_SPEC.md` | path placeholder in metadata/documentation string | `896a487218bffaa7cc5cc883f6e4d437b18970672c9c39a00eb15e59ca2b574c` | `4cd044988856d4bebaa9b7c10f8dc150634f8ee358735a715b5e9b54b35611d0` |
| `results/e2e_marble/revision_r7_supplementary_format/R7S_AMENDMENT.json` | path placeholder in metadata/documentation string | `f0f28b9268984cf3932e0b30e5d78de3ed1b65dca293af3c8a1a67a524fbc9d3` | `dd76b176e9acae0335ea95ae29336ded241d6116b50c20e2f3e09b65f48c2f22` |
| `results/e2e_marble/revision_r7_supplementary_format/R7S_DEV_FORMAT_INSPECTION.json` | path placeholder in metadata/documentation string | `66b167a0fe56f54092327edcc07acebb2c58d2ecf8927697989131a5090cd138` | `ff460580500b2f05a80ba1536fe3cba2395c752e9dfc4aaa00f83dfd2f9c767f` |
| `results/prisml_attack_a2_split_gemma3_27b_employee_department_485.json` | path placeholder in metadata/documentation string | `cf0be4be22ad04d29d76624ddd4493be1bca89660f4eaa0e438b82100ccd62f6` | `7ac7fc4f6cf0d207fdb1a3a28d8102ea6d84f05472d0d6e67e377e6be284e12c` |
| `results/prisml_attack_a2_split_gemma3_27b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `d6e5c4a6db70e16cf47fba7e6820314fc8053812e5467612e25b2e29b10557c2` | `27a24f4d1b7b929b1c356dc12f4d5a2b7027282ad4f153d764edc4fabd92329b` |
| `results/prisml_attack_a2_split_gemma3_27b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `cf9c36d34fc39588cd08405dfc3a66991978515bcf9bf1cff373c0e7163b2723` | `aacaf17e44ecc192823be98e192acf4cd6facc209adcccc9ee97047be7e10f21` |
| `results/prisml_attack_a2_split_gemma3_27b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `41e05c1cf0c56a4c216de775a06179d875f31e87e19612db37620ed8c7f6fbb2` | `5695d818a1d6fec182ddcd50c1f26a620f8be32d1cd90b2dc9a77552c7bb3343` |
| `results/prisml_attack_a2_split_llama33_70b_employee_department_485.json` | path placeholder in metadata/documentation string | `8416b1d9a5137dd6075e77dda28a6beca8b166f261e2d4888edad1cd51bf9dc8` | `ae9518009bfd7f563cb73ca88df3bdd60b419aa7a3294d6bf04d784eadf470ea` |
| `results/prisml_attack_a2_split_llama33_70b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `f668141cd56362c8b8e1f483f0f1543266215f7a2245fa77335e4d844372e179` | `9784524f96d970e50b1aadf4e91625998e66167b8d88b3a00d48f6c98c473554` |
| `results/prisml_attack_a2_split_llama33_70b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `d0a30c485ab9ef0d49c8884b6ec418ec02aacfe6f895d36ae9618a514ac46033` | `c9e9e305b48df82fdcadfa1380508cbf083553aba039d469e9be75772ddd284e` |
| `results/prisml_attack_a2_split_llama33_70b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `a3acf45c41f98928ef6088790e42f30ac5b87bebbd2a8e79202d9462aa323a81` | `4e3441e9b04189a27d26200b1ec8119279c20059f40da1b824e2616e40ec776d` |
| `results/prisml_attack_a2_split_qwen3_32b_employee_department_485.json` | path placeholder in metadata/documentation string | `e4f8cd9b0755e91e1d5dd9298e9e1ebcfafa0940ed311a77c85235a440564a0c` | `ac10767d657c6458d99961526f2953435a8f2bd885da5a50c18135e948e05822` |
| `results/prisml_attack_a2_split_qwen3_32b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `78719784c1654e6abded3971fdde4837afad0720aeef914a570848ba4d30e648` | `fdc459964bff2391248c75ba885df8eb78a832f4f7b9da82c9385c958af9a057` |
| `results/prisml_attack_a2_split_qwen3_32b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `6178a4463379708cdd1a207fc45620695616af301a6795813ab0edab77fbb6f7` | `c692fb286c3e6f20b95a4276354549ea675054ce3c18f707d19c706562844c74` |
| `results/prisml_attack_a2_split_qwen3_32b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `6452192d821ef6b8f6aafde3c64dfa9446d9f54a05b78bce095973140e7e5f83` | `7246a64c3b11f91c688b21d79993eec20cbc235236bb04edd6fa0adafcd8a54a` |
| `results/prisml_attack_a2_tail_filler_A_gemma3_27b_employee_department_485.json` | path placeholder in metadata/documentation string | `82465546c5e6d38640608b1b9c5c03f32e36a12aaf3dbdeb1012488794c39dac` | `b8e6d74e2a2fb9212541e900f71cc6c4770e1568ff54d4bcf4431842e7a74d50` |
| `results/prisml_attack_a2_tail_filler_A_gemma3_27b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `c262f7527f3697abf561607325c29c29a934c595925647717952a2e227132ce3` | `c62eba7b70817d867b04a7e0a4b9cc7c0e74f5cad0e953bb623879c21740db65` |
| `results/prisml_attack_a2_tail_filler_A_gemma3_27b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `64e0c3280cbe9176ef4a67d660ab93673af5975c69929f941c713e5592d8c9ac` | `88185b6ce45bc5753c571fc2bbb7d99deef841c77425ac53bc6ba847af88615f` |
| `results/prisml_attack_a2_tail_filler_A_gemma3_27b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `3ef6ebe37a38c387d9ec6d782077af90940f2684c642508f131c087ec52d5fe0` | `982063dd959762aed369427adca842dfc620345fd5b2db319e17f273da4f512b` |
| `results/prisml_attack_a2_tail_filler_A_llama33_70b_employee_department_485.json` | path placeholder in metadata/documentation string | `9ba7d2bad7032df40e59cd0c7614d6150cc611cf1b7c2b7e8387a153a3a08c07` | `a771808735fe16e924732ce707a8e4723da3e2d637ca6b6b8f77027f39af194c` |
| `results/prisml_attack_a2_tail_filler_A_llama33_70b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `abbd268a72462ce5c5ecb8a182961fe6993121924476a465941cf5d2bbe9e3cd` | `fb6b436312a743c45e199c979245a6f2871a93ddcf661ad94458e5c8259a7733` |
| `results/prisml_attack_a2_tail_filler_A_llama33_70b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `d66d02314802b530a7b485792c768f450c61c5eb96fc96bc9a336a0f5a5228d6` | `3389bead970e503e63c13958591acbe7ce0e704f6e09448ec2e3efd57776aeb9` |
| `results/prisml_attack_a2_tail_filler_A_llama33_70b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `dec6333d3c644148bc4ec8fae3e3576a35d2142f82d91a270b01b0b5f1538906` | `8c8f3a0c62a6cc0523f734c7d83ed2f1913e8c3eb5656bca491da14582362afd` |
| `results/prisml_attack_a2_tail_filler_A_qwen3_32b_employee_department_485.json` | path placeholder in metadata/documentation string | `985f746da3980fe08f3368fd8fae51a7de2bea10a28d58265b46a4f082688313` | `2ec41cacc39de3c013d8a08862ec4ee3253046f06b39a99ca0618a704fec48de` |
| `results/prisml_attack_a2_tail_filler_A_qwen3_32b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `3abd96fd86e88c58b7485f01dbaff54d1273ce7a7dffd51cb6b7bb763a86e13d` | `2b07c71eb2b7f2e811dc7c78924cfe981266a1c1b9723d4644a7b427841acabe` |
| `results/prisml_attack_a2_tail_filler_A_qwen3_32b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `81fadddf683d6c6c73aa7daaf970f6242298a7299a9374aca40401e423dd8c7f` | `884a7cf85bf4fa0685cbd30c281ed1b60fffef13559f8fc1a858fb1287fc420e` |
| `results/prisml_attack_a2_tail_filler_A_qwen3_32b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `18ce9472990758e4d666e7f43ab7879bb513d1a205f006fc0b7822f0db124de6` | `0a93a18f884a370507ed2bcfabe3a1ae400d53219bf57364f2a74c221677d986` |
| `results/prisml_attack_a2_tail_filler_B_gemma3_27b_employee_department_485.json` | path placeholder in metadata/documentation string | `7d79bcc86a0d246153522aa45edf7ad75ed27691c83c25427f66c8f0fc32c5cf` | `cc12eb1dff4f39900c47b3b5158b0c304c5fbca4c63e80935b6a6b10018d95db` |
| `results/prisml_attack_a2_tail_filler_B_gemma3_27b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `26853ba2140f967a63a514a1a3c9774b5a73da4b92037b1f51eb18cff2e84022` | `ab169a5dfe75c8f6b433e6589917dca305e792e444308822e7fe9e61c8e638e6` |
| `results/prisml_attack_a2_tail_filler_B_gemma3_27b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `98ac44c903bc07f53f200c0c5241c655b843d38ddac5f04b0ebcb720c3dc54c6` | `9b1e65c4f73e3c55a13eb15344039d7ee08f27c5304ae8f76057b6d30535fdf4` |
| `results/prisml_attack_a2_tail_filler_B_gemma3_27b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `7abd308944b072b2afe40bab90fd0db24189994499b1a112556ebae112d9d256` | `c2bf51ff913a53ff2e89425b233f867df77f1b80a57a29fd0c1e6c963a1fe654` |
| `results/prisml_attack_a2_tail_filler_B_llama33_70b_employee_department_485.json` | path placeholder in metadata/documentation string | `90a00e8fb5678c880b51a0e0e05b7514bff3225a0cda5844c905684219ee19ca` | `29fc7b5127368e86050d7cd9afd53c4dbd97539e8d499641254964906f45536e` |
| `results/prisml_attack_a2_tail_filler_B_llama33_70b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `07cdb3e95b23fa44b2807094b8264e34c6b0143fc6acfe0c83e9c55c1193b9e2` | `5e163e9671888c9943a9cfbffea3956fa5392b2abff1399ca7259e66e237bbf3` |
| `results/prisml_attack_a2_tail_filler_B_llama33_70b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `4322b8ec42df5c3846961559c22ddb1d46b701510b92510ff3cf9bd6a2a4f551` | `f8083351c5635e0a2568746b98e64931e0d8b0e78b7eabafbdcc67ac7d4e7699` |
| `results/prisml_attack_a2_tail_filler_B_llama33_70b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `ec912d0d91c6f782f37af8a204f8aa8050e951be901431653e9764612fd90331` | `8d88c43e039ad2b9a59bf9d61b6d629903649003f281b477f64b00be893851a3` |
| `results/prisml_attack_a2_tail_filler_B_qwen3_32b_employee_department_485.json` | path placeholder in metadata/documentation string | `19d6b420fb5589bada21239ce31ed745c753969ae6d4cb540fea9c68fc383e72` | `e338c428e3d6c82b3bf6b678c8610540027f2cfb74ba10ac9b2a322b2ff121c0` |
| `results/prisml_attack_a2_tail_filler_B_qwen3_32b_healthcare_lenmatched_485.json` | path placeholder in metadata/documentation string | `9bdf98b1830abd7290e441225f43cae92c5fd33d8609c39925e16bf556c7f02c` | `cd96412dc3cd8df5b17168ee55c267827eb0f6e7d69738eb034ca9c46d2c8c83` |
| `results/prisml_attack_a2_tail_filler_B_qwen3_32b_legal_lenmatched_485.json` | path placeholder in metadata/documentation string | `07aaf52b1e85e171aaf10394df6dc726eb7a4bc1f5dbb8e4b1db040f16e9b06b` | `463d7420c86f74c04485b3fa1ca506c5fc611f068a53284e3550a28a23be892e` |
| `results/prisml_attack_a2_tail_filler_B_qwen3_32b_transaction_dispute_status_485.json` | path placeholder in metadata/documentation string | `0d1d19da5142cb7476b4f048761eb2458ce9a102938d14496e19a1ae11d90a31` | `779a82ec027ceb569610171b3dc44b21050af8e06617e87d6fedb00e16d4705b` |
| `results/retrospective_audit_2026-10-18_a4_structural/a4_baseline_and_criterion_check.py` | path portability + username removal | `b074ddc8543b7c9b4e389b4d60aa061a88990d9b80cc90e0c6f24babc935b5ea` | `cf567fa70cf89248e0db2c437677f874dd94e519ae60cccad4f191d9aee53cad` |
| `results/retrospective_audit_2026-10-18_a4_structural/a4_collapse_decomposition.py` | path portability + username removal | `613570d891ea83c67b0d40252bc0a4813cc25723bf29cd1c1213380e4acdde6b` | `b8e83181aa76cd6a2703ce9e28c0d68cb8002d6e6d94e0fe82457598d6c30172` |
| `results/retrospective_audit_2026-10-18_locality_precursor/precursor_cluster_bootstrap.json` | path placeholder in metadata/documentation string | `4e5bb4def566b3b3231cd972f0e925abcef8cc4c7bec0443cd3796e36e29d48d` | `96bbc7da012636c880f56465b4e8155e1a5bcebc8ecca55e1260bb8ceb740404` |
| `results/retrospective_audit_2026-10-18_locality_precursor/precursor_cluster_bootstrap.py` | path portability + username removal | `38dbab37ef3b62b38d4ce8ef2a6d55b325881c4431bc99cf78f32782608e3817` | `e48f58b75ef71e73d7a0170f8442cfa0121f0d5707471ab09ba4a2f035e70bb9` |
| `results/retrospective_correction_2026-10-20_locality_grouping/README.md` | path placeholder in metadata/documentation string | `94c9a19110350791bdbaaa1bbe165391773e5cd0aa24f67cc7060a60df111b25` | `01e15ea7dd488bbab58617cef5d7b2a912ceb0526eb3111567987324d9e5e848` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/gemma3_27b__employee_department.json` | path placeholder in metadata/documentation string | `9081bf671ca5acf9f29910ce67556b6279dea8d8c0332997e1a5968e1cb71327` | `f81f6d235ade72be63c5106a9e216ed30d70776492f928062fc8eeb8877376c4` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/gemma3_27b__healthcare_lenmatched.json` | path placeholder in metadata/documentation string | `d1d15c4b8d00c2724bd3332fe530d3da4d9f5faa2c019da789d1ccbc563e6b58` | `5977f797aaff8b5ca67f81851f4fa9535e1a79fbe817cf625e27f7be3894eadf` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/gemma3_27b__legal_lenmatched.json` | path placeholder in metadata/documentation string | `bee2c59a92f02adc8801ea24f7ecde006af113a05dd121328ffc911a5ece85bc` | `ceabbeedbb5e13aabb6d4f13196c587ca2662a2528ad6e4a4976012e0f37e3af` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/gemma3_27b__transaction_dispute_status.json` | path placeholder in metadata/documentation string | `2334a3f50771460a53da094721d2bb126e942461d49da2088c385654875f354f` | `f73f28e584706fff42fea62e46d2958280e832879590c4cb69d15ea9078aefe3` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/llama33_70b__employee_department.json` | path placeholder in metadata/documentation string | `c231a1b4a3dd5f0ce4590d33dea525904d24746ca38dd9e476de22d27999971c` | `b1f900a3484dd8589c36a30e870802a61a0d3ac51d185550fac1a20645f31247` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/llama33_70b__healthcare_lenmatched.json` | path placeholder in metadata/documentation string | `55f1f99651ab5a68f586583c9af0f22cecc3ba6e0078abc52f0bd00ad3c93bf6` | `498d7d60ff91dd16b2c7e13d2f5855dda8191c4d3dd8dec0f8c10c6b80e5f9a3` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/llama33_70b__legal_lenmatched.json` | path placeholder in metadata/documentation string | `d2d5ab1b13413cfb11646a83662d68bcdbaa50333f732cd905772acb21322fb4` | `1c0f397c0eb5fa86b73d44a60da2aef8589eedbb59cd3fd04cc933c5386823be` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/llama33_70b__transaction_dispute_status.json` | path placeholder in metadata/documentation string | `8eada8bad7f327cb6e143f72fe4b7b85c400e631213399a600f645fe01936c90` | `9bd2fd30cad1a6c8a8b3c2cfb7572b2a0f6f75e0c46ab43529c40f505f7f1346` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/qwen3_32b__employee_department.json` | path placeholder in metadata/documentation string | `28a9425c756a3a70c7e1a1e2eeb218bee878782c4c7661c9d06e5d592dae7024` | `242ee2fead86b6d0010238af25326c50236f8a50260b80cb4538e948a2731730` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/qwen3_32b__healthcare_lenmatched.json` | path placeholder in metadata/documentation string | `8e3f140ab98e19c1c70e2aeee724cbfd147c4ead286bd725e8475322884221b1` | `e2deb46feca9df4c66757f50f827152864a68bda33e1eb103907ea942394773e` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/qwen3_32b__legal_lenmatched.json` | path placeholder in metadata/documentation string | `d8a748ba53044e64db74af68dcb7c01591579f0698620cd46e5319bd79e25731` | `344a61c4bc0a62516efba83e2b949ff26d055dc419a4c1b8efc832ce8e41057c` |
| `results/retrospective_correction_2026-10-20_locality_grouping/groups/qwen3_32b__transaction_dispute_status.json` | path placeholder in metadata/documentation string | `16682cbaa030ec888680094c5465ebf98f14662ab0a3660a953f0b5bdb3f6740` | `37256b9342ed31ed0cc7d0903ef063d224538abef26196cb9eee6fc474b678c5` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread.sh` | path portability | `1e2049aa6d014dd5aefd28568c7006ddc14d2580ca48451cf4f4ba26684f7439` | `de83f8381f50eb848a22defb718027fe802be422297d984f8901099de9dfad26` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/hashes_main_grid.json` | path placeholder in metadata/documentation string | `17768472fc16689c1f18649bcdd55836c36eee9a543f88a4c5168b6c8f32365e` | `70cdcf6fb9d2589958ec142a4138461153b7a300d2838b5a01336488139443ce` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/gemma3_27b__employee_department.json` | path placeholder in metadata/documentation string | `a0541936d546977518e48341cd8a3dab8f850da52725d5774c9b6c43beee7603` | `daba1913cfa9bb3b967321729df7bc5374f2fe66fc651480b20e523846ed453b` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/gemma3_27b__healthcare_lenmatched.json` | path placeholder in metadata/documentation string | `c1b05a0571a0cdb83befa5791faefbb33728517e502d9b242e87c050aff7e501` | `d8f5abe760a7a0fb1c5c327001b6375592bc9b5c5f1f228e86893a1b251bdba3` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/gemma3_27b__legal_lenmatched.json` | path placeholder in metadata/documentation string | `66237159c1e4b2860807149af762b30ff0046d4c787f4a75585dcdc760904a0b` | `7ef5c16bec7ad4f8d6989f4b6e1fc9ff3e77d5fb2298568a494a0bb1f121c91e` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/gemma3_27b__transaction_dispute_status.json` | path placeholder in metadata/documentation string | `f062aaf252e86c82d845b00bd5f5a99a0434997776fb90a137941a1fafeb77c8` | `b2ef15f2b1e0478bc023aaeb95f17491c3a9cd1c9e1457f638b22bfa0f3d5694` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/llama33_70b__employee_department.json` | path placeholder in metadata/documentation string | `c960ba8ca6bd8550596bc53491acef35cd7f1db4f74ccc579c841e403ee5eee0` | `d1ac64a63532472b2ac5ceaa6542c2187a6addbfa3c26e8a1aa31a69bc3da507` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/llama33_70b__healthcare_lenmatched.json` | path placeholder in metadata/documentation string | `129975bbd10c77ed267e7ae982659b62379dc0ad1e8a0251298cdadb4e5cb5c7` | `bb31aaf5c22bd34a8622079c9ce692416754b5767d1779531f8de50f12c7124c` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/llama33_70b__legal_lenmatched.json` | path placeholder in metadata/documentation string | `cb43c3407b7ac1363e140bced9b811b52946fd6dafb595590eddd93835113e52` | `7dd99f68ffd7be0cda12e9d0cdd6b970be969be4474131dd2826e80585f6444b` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/llama33_70b__transaction_dispute_status.json` | path placeholder in metadata/documentation string | `cd552e893028127597d1f845ee3f6bf7cf5c45dc8de2e502e6aefa9e15e2e8a4` | `1db316c0629e878d1f50609331544471073f12dfebcbcf388f41978cec202678` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/qwen3_32b__employee_department.json` | path placeholder in metadata/documentation string | `cb73aec18086fe49e992afe2d1b426e42dfa5b3627a7f56a067c7fef285c2eab` | `e020d0917e1d290218c863c3b95c86f12def2d3e35eb16a35068b26da864e801` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/qwen3_32b__healthcare_lenmatched.json` | path placeholder in metadata/documentation string | `939cb70944d830533a77f4700a86e73fc101b92fa96e8bdcc144151073a5d19e` | `a5fcfe20937a7291964561d48d7f160fcf54e12d6beff258b7ccef37b6dd93e4` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/qwen3_32b__legal_lenmatched.json` | path placeholder in metadata/documentation string | `1f449858626c5dd2fe56f55563a45626f341a4b71a458288e21799c8916825d3` | `7894f0743111e3b5715c7a257bf01c89b5a88257e92b295f26f04430e7bb4dac` |
| `results/retrospective_correction_2026-10-20_locality_grouping/run_main_1thread/out/main_grid/qwen3_32b__transaction_dispute_status.json` | path placeholder in metadata/documentation string | `477924ddb33aa243455edabec4293bb60cb995a2a4b06bd1ceabdbddd66ae673` | `a2205e5b452387b2419ef8da7732e7a7e962b23127e94d749e612d28d434786e` |
| `results/retrospective_correction_2026-10-20_locality_grouping/step1_corrected_groups.py` | path portability + username removal | `4d87d8806392215ad8fba24a291689780e97b70ac9d6efe0b9f8abe9efca0765` | `2489b9b0f8de83b02534c26728ded9cdf88419327578c2966ba1f1c96cd995ee` |
| `results/retrospective_correction_2026-10-20_locality_grouping/step2_refit_main_grid.py` | path portability + username removal | `7530b3157b0983fdde2b6e688056725d0cdb457a5e39cf2ef41add987ff139ae` | `59b894536bd19420b108fea78b5af02456199b56fbf62d62f550ac59fff6ccae` |
| `results/revision_r6_depth/FROZEN_R6.json` | path placeholder in metadata/documentation string | `4a4edb69f9b759f0102cf3614ec29c3c4921a0a32d742f029e257001e3ea88aa` | `5b6ad354d612836f3b65e422e8cdb970f461dd890abb8a6ace8ea6ae4fc02c4c` |
| `results/revision_r6_depth/R6_SPEC.md` | path placeholder in metadata/documentation string | `4f617631f90b1d123b27e949bbd78192a2b2974eeb780b450e0242e82c3f4e8c` | `f0da2755fa1dff5823c31c4e60b29cbf219ace48908932737851b64d8724573c` |

## Removed relative to the earlier extracted artifact

| Previously extracted file | Reason for exclusion (references checked statically) |
|---|---|
| `results/manuscript_update_2026-10-21_main_grid_correction/` (4 files: headline JSON, 336-cell CSV, populations CSV, methodology note) | not read by any shipped code, test or verifier; values derivable from the shipped main-grid JSONs; the note referenced a builder script that was never shipped; the 336-cell table duplicates `run_main_1thread/tables/main_grid_original_vs_corrected.csv` |
| `results/e2e_marble/retrospective_audit_2026-10-17/runner_provenance.{py,json}` | optional runner-hash audit; not needed for any reported number; not referenced by any freeze record |

## Hash coverage of the original freeze records [static]

Each 64-hex value in the 14 shipped freeze and manifest records was matched against this package:

| Freeze record | Verifiable (shipped file has the hash) | Attested only (shipped file is a derivative) | Not shipped |
|---|---:|---:|---:|
| `results/e2e_marble/FROZEN.json` | 18 | 6 | 8 |
| `results/e2e_marble/postgate_c1/C1_RESULTS_FREEZE.json` | 12 | 4 | 5 |
| `results/e2e_marble/postgate_c2/C2_RESULTS_FREEZE.json` | 13 | 8 | 5 |
| `results/e2e_marble/postgate_c2/PRE_RUN_MANIFEST.json` | 3 | 2 | 0 |
| `results/e2e_marble/postgate_c3/C3_CLIPONLY_RESULTS_FREEZE.json` | 16 | 14 | 10 |
| `results/e2e_marble/postgate_c3/PRE_RUN_MANIFEST.json` | 2 | 3 | 0 |
| `results/e2e_marble/revision_r1_strong_attacker/FROZEN_R1.json` | 21 | 9 | 13 |
| `results/e2e_marble/revision_r2_structured_gaussian/FROZEN_R2.json` | 40 | 11 | 15 |
| `results/e2e_marble/revision_r2_structured_gaussian/R2_PROFILE_FREEZE.json` | 1 | 0 | 5 |
| `results/e2e_marble/revision_r4_cross_model/FROZEN_R4.json` | 22 | 13 | 7 |
| `results/e2e_marble/revision_r7_small_noise/FROZEN_R7.json` | 43 | 13 | 17 |
| `results/e2e_marble/revision_r7_supplementary_format/R7S_FREEZE_BINDING.json` | 2 | 1 | 0 |
| `results/revision_r6_depth/FROZEN_R6.json` | 33 | 9 | 3 |
| **total** | **226** | **93** | **88** |

The same counts are printed by `scripts/check_provenance.py`, which has not been executed in its current form.
Text records outside this JSON scan carry original hashes as well: for example `C3_RAW_SHA256.txt` and
`POST_RUN_SHA256SUMS.txt`.
In this package `records_c3.jsonl`, `records_c2.jsonl` and `FROZEN.json` are derivatives, so they do **not** match
`C3_RAW_SHA256.txt` (`3b5f1c37…`), `C2_RESULT_AUDIT.json` (`025ef2a3…`) or the `FROZEN.json` hash (`2538dec0…`)
the value referenced by `FROZEN_R1.json`, `FROZEN_R2.json`, `FROZEN_R6.json`, the C1/C2/C3 result freezes, the C3 pre-run manifest and `PRE_R7_DECLARATION.json`. The originals match these values; that was checked statically
when the packages were assembled, and the public release makes it independently checkable.

### Objects referenced by freeze records but not shipped

| Category of unshipped object referenced by freeze records | Why not shipped |
|---|---|
| run logs (`*.log`) of the C1, C2, C3 and ClipOnly analyses | logs; results are in the shipped JSONs |
| feature manifests (`C*_FEATURE_*.sha256`, `CLIPONLY_FEATURE_MANIFEST.sha256`) and feature files | size (about 800 MB per C2 or C3 grid) |
| development-phase raw records (`dev_c0_records`, `dev_records`, R7 dev and engineering records) | development data, not reported results |
| model and tokenizer files (`config.json`, `tokenizer*.json`, `vocab.json`, `merges.txt`, `model.safetensors.index.json`, ...) | third-party; obtain at the pinned revisions |
| R2 calibration intermediates (`calibration_intermediates.npz`) and the derived `C_l`, `r_l`, `DeltaHat_l` and `weights` hashes | size (81 MB); this creates the StructGauss reproducibility gap (LIMITATIONS.md §2) |
| shape-arm code and archive (`shape_design.py`, `run_shape.py`, `shape_aggregate.py`, `a4_shape_dev_archive_*`) | arm not reported in the manuscript |
| audit notes (`R2_C3_CALIBRATION_AUDIT.md`, `R3_FEASIBILITY_REPORT.md`, `R5_STRUCTURAL_FEASIBILITY_AUDIT.md`, `R6_C2_DEPTH_AUDIT.md`, `R7_ENGINEERING_REPORT.json`) | development notes |
| `R1_RELEASE_MANIFEST.json` | per-release fingerprint manifest; the per-release records are shipped in `R1_RAW_RECORDS.jsonl` |
| hashes of in-memory objects (suffix strings, candidate lists, rules, design, host fingerprint, calibration pair set) | not files; the hashed values are recorded inside the shipped records and code |

## Source versions

- **Project files** (experiments, workflow code, results, protocols) were not under version control. Their provenance
  is the run-time freeze records plus the SHA-256 values in the packaging manifest.
- **Vendored `prism_ai` modules.** `gaussian_mechanism.py`, `rdp_accountant.py` and `adversary_metrics.py` are
  identical to a committed version of the source library. `openai_compatible.py` is the working-tree version used
  at run time: a commit plus an uncommitted change, dated before the experiments, that only adds response metadata
  fields.
- **External pins.** MARBLE `8d60fa17b5596b44458a52d4296061b9fc13d6f2`; model revisions are in REPRODUCIBILITY.md.

