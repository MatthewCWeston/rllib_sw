# `carbon_sw` Autonomous Heartbeat Check-In Log

| UTC Time | Elapsed (h) | Rem (h) | TPU PID / HBM | RAM (GiB) | Active Run | Steps / SPS | Alerts / Notes |
|---|---:|---:|---|---:|---|---|---|
| `2026-12-01T20:38:56Z` | 0.15 | 23.85 | pid=None hbm=NoneG duty=None% | 2.2/47.0 | `idle (-)` | - | INFO: TPU currently idle (no active run). | Phase 0: Monitoring & Heartbeat initialized |
| `2026-12-01T20:59:39Z` | 0.50 | 23.50 | pid=None hbm=NoneG duty=None% | 2.2/47.0 | `idle (-)` | - | INFO: TPU currently idle (no active run). | HB1: Core carbon_sw engine & monitoring complete; running Phase 0 parity verification |
| `2026-12-01T21:17:44Z` | 0.80 | 23.20 | pid=None hbm=0.333G duty=None% | 11.0/47.0 | `P1_A1_hsfix_dualcrit (running)` | 3.3M @ 45815.0 | WARN: High self-play draw rate (0.600) — potential truce drift! | HB2: Inspect Phase 1A ablation progress |
| `2026-12-01T21:37:41Z` | 1.13 | 22.87 | pid=None hbm=0.431G duty=None% | 12.4/47.0 | `P1_A2_cross_swiglu (running)` | 13.1M @ 77368.0 | GREEN | HB3: Check Phase 1A ablation progress |
| `2026-12-01T21:57:42Z` | 1.46 | 22.54 | pid=None hbm=0.479G duty=None% | 12.8/47.0 | `P1_A3_deep_3L (running)` | 24.6M @ 54842.0 | GREEN | HB4: Check Phase 1A ablation progress (A2/A3/A4) |
| `2026-12-01T22:17:40Z` | 1.80 | 22.20 | pid=None hbm=0.397G duty=None% | 12.8/47.0 | `P1_A4_compact_L10 (running)` | 32.8M @ 76285.0 | GREEN | HB5: Check P1_A3 / P1_A4 & Phase 1A tournament progress |
| `2026-12-01T22:40:34Z` | 2.18 | 21.82 | pid=None hbm=0.397G duty=None% | 23.5/47.0 | `P1_A4_compact_L10 (completed)` | 80.0M @ - | GREEN | HB6: Inspect Phase 1A tournament winner & Phase 1B lineages |
| `2026-12-01T22:57:42Z` | 2.46 | 21.54 | pid=None hbm=0.432G duty=None% | 12.3/47.0 | `P1B_S1_orbital (running)` | 72.1M @ 84277.0 | GREEN | HB7: Check Phase 1A cross-branch results, safe-harbor export, and Phase 1B progress |
| `2026-12-01T23:17:45Z` | 2.80 | 21.20 | pid=None hbm=0.432G duty=None% | 11.9/47.0 | `P1B_S2_classic_duel (running)` | 83.6M @ 85493.0 | GREEN | HB8: Check Phase 1B seed lineage progress |
| `2026-12-01T23:38:18Z` | 3.14 | 20.86 | pid=None hbm=0.432G duty=None% | 2.3/47.0 | `P1B_S3_botcurr_sharp (completed)` | 90.0M @ - | GREEN | HB9: Phase 1 complete; launching Grand League Wave 1 (carbon_league_w1, 400r = 1.89B steps) |
| `2026-12-01T23:57:47Z` | 3.47 | 20.53 | pid=None hbm=1.112G duty=None% | 14.3/47.0 | `carbon_league_w1 (running)` | 113.2M @ 100658.0 | GREEN | HB10: Inspect carbon_league_w1 initial rounds & throughput |
| `2026-12-02T00:17:40Z` | 3.80 | 20.20 | pid=None hbm=1.119G duty=None% | 14.3/47.0 | `carbon_league_w1 (running)` | 250.1M @ 108717.0 | GREEN | HB11: Check carbon_league_w1 r=40..55 progress |
| `2026-12-02T00:37:53Z` | 4.13 | 19.87 | pid=None hbm=1.123G duty=None% | 14.3/47.0 | `carbon_league_w1 (running)` | 386.9M @ 110387.0 | GREEN | HB12: Check carbon_league_w1 r=60..80 progress |
| `2026-12-02T01:37:41Z` | 5.13 | 18.87 | pid=None hbm=1.112G duty=None% | 14.3/47.0 | `carbon_league_w1 (running)` | 802.2M @ 113072.0 | GREEN | HB15: Check carbon_league_w1 mid-run progress |
| `2026-12-02T01:57:37Z` | 5.46 | 18.54 | pid=None hbm=1.121G duty=None% | 14.3/47.0 | `carbon_league_w1 (running)` | 939.0M @ 113590.0 | GREEN | HB16: Check carbon_league_w1 r=180..200 halfway milestone |
| `2026-12-02T02:17:37Z` | 5.80 | 18.20 | pid=None hbm=1.119G duty=None% | 14.4/47.0 | `carbon_league_w1 (running)` | 1080.6M @ 113580.0 | GREEN | HB17: Check carbon_league_w1 r=200..230 progress |
| `2026-12-02T02:19:39Z` | 5.83 | 18.17 | pid=None hbm=1.112G duty=None% | 14.4/47.0 | `carbon_league_w1 (running)` | 1094.7M @ 113657.0 | GREEN |
| `2026-12-02T02:38:16Z` | 6.14 | 17.86 | pid=None hbm=1.117G duty=None% | 14.4/47.0 | `carbon_league_w1 (running)` | 1222.1M @ 113913.0 | GREEN |
| `2026-12-02T02:57:37Z` | 6.46 | 17.54 | pid=None hbm=1.117G duty=None% | 14.5/47.0 | `carbon_league_w1 (running)` | 1354.2M @ 113829.0 | GREEN |
| `2026-12-02T03:17:35Z` | 6.80 | 17.20 | pid=None hbm=1.12G duty=None% | 14.5/47.0 | `carbon_league_w1 (running)` | 1495.8M @ 114085.0 | GREEN |
| `2026-12-02T03:37:35Z` | 7.13 | 16.87 | pid=None hbm=1.116G duty=None% | 14.6/47.0 | `carbon_league_w1 (running)` | 1632.6M @ 114036.0 | GREEN |
| `2026-12-02T03:57:35Z` | 7.46 | 16.54 | pid=None hbm=1.119G duty=None% | 14.7/47.0 | `carbon_league_w1 (running)` | 1769.5M @ 114245.0 | GREEN |
| `2026-12-02T04:15:17Z` | 7.76 | 16.24 | pid=None hbm=1.098G duty=None% | 2.6/47.0 | `carbon_league_w1 (completed)` | 1887.4M @ - | GREEN |
| `2026-12-02T04:17:36Z` | 7.80 | 16.20 | pid=None hbm=1.098G duty=None% | 8.5/47.0 | `carbon_league_w1 (completed)` | 1887.4M @ - | GREEN |
| `2026-12-02T04:37:35Z` | 8.13 | 15.87 | pid=None hbm=0.139G duty=None% | 9.7/47.0 | `rt_w1_01_scratch_5050_c0 (completed)` | 64.9M @ - | GREEN |
| `2026-12-02T04:57:36Z` | 8.46 | 15.54 | pid=None hbm=0.142G duty=None% | 10.1/47.0 | `rt_w1_04_warm_rand_c0 (running)` | 45.9M @ 154405.0 | GREEN |
| `2026-12-02T05:14:37Z` | 8.75 | 15.25 | pid=None hbm=0.142G duty=None% | 2.6/47.0 | `rt_w1_06_warm_brawler_c1 (completed)` | 64.9M @ - | GREEN |
| `2026-12-02T05:57:38Z` | 9.46 | 14.54 | pid=None hbm=1.172G duty=None% | 14.1/47.0 | `carbon_league_w2_apex (running)` | 254.8M @ 109713.0 | GREEN |
| `2026-12-02T06:17:40Z` | 9.80 | 14.20 | pid=None hbm=1.178G duty=None% | 14.1/47.0 | `carbon_league_w2_apex (running)` | 386.9M @ 110939.0 | GREEN |
| `2026-12-02T06:37:47Z` | 10.13 | 13.87 | pid=None hbm=1.172G duty=None% | 14.2/47.0 | `carbon_league_w2_apex (running)` | 528.5M @ 112481.0 | GREEN |
| `2026-12-02T06:56:05Z` | 10.44 | 13.56 | pid=None hbm=1.182G duty=None% | 14.2/47.0 | `carbon_league_w2_apex (running)` | 655.9M @ 113257.0 | GREEN |
| `2026-12-02T06:57:59Z` | 10.47 | 13.53 | pid=None hbm=1.173G duty=None% | 14.2/47.0 | `carbon_league_w2_apex (running)` | 670.0M @ 112765.0 | GREEN |
| `2026-12-02T07:24:56Z` | 10.92 | 13.08 | pid=None hbm=1.178G duty=None% | 14.2/47.0 | `carbon_league_w2_apex (running)` | 854.1M @ 113282.0 | GREEN |
| `2026-12-02T07:38:32Z` | 11.14 | 12.86 | pid=None hbm=1.18G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 948.4M @ 113487.0 | GREEN |
| `2026-12-02T07:57:49Z` | 11.47 | 12.53 | pid=None hbm=1.184G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 1085.3M @ 113897.0 | GREEN |
| `2026-12-02T08:17:55Z` | 11.80 | 12.20 | pid=None hbm=1.18G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 1222.1M @ 114206.0 | GREEN |
| `2026-12-02T08:37:48Z` | 12.13 | 11.87 | pid=None hbm=1.172G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 1359.0M @ 114136.0 | GREEN |
| `2026-12-02T08:57:49Z` | 12.47 | 11.53 | pid=None hbm=1.177G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 1500.5M @ 114398.0 | GREEN |
| `2026-12-02T09:17:49Z` | 12.80 | 11.20 | pid=None hbm=1.181G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 1637.4M @ 114332.0 | WARN: High self-play draw rate (0.690) — potential truce drift! |
| `2026-12-02T09:37:40Z` | 13.13 | 10.87 | pid=None hbm=1.172G duty=None% | 14.3/47.0 | `carbon_league_w2_apex (running)` | 1774.2M @ 114520.0 | GREEN |
| `2026-12-02T09:54:47Z` | 13.42 | 10.58 | pid=None hbm=1.158G duty=None% | 2.8/47.0 | `carbon_league_w2_apex (completed)` | 1887.4M @ - | GREEN |
| `2026-12-02T09:57:36Z` | 13.46 | 10.54 | pid=None hbm=1.158G duty=None% | 8.9/47.0 | `carbon_league_w2_apex (completed)` | 1887.4M @ - | GREEN |
| `2026-12-02T10:17:54Z` | 13.80 | 10.20 | pid=None hbm=0.139G duty=None% | 10.5/47.0 | `rt_w2_01_scratch_5050_c0 (running)` | 26.2M @ 144246.0 | GREEN |
| `2026-12-02T10:18:26Z` | 13.81 | 10.19 | pid=None hbm=0.139G duty=None% | 10.5/47.0 | `rt_w2_01_scratch_5050_c0 (running)` | 32.8M @ 148809.0 | GREEN |
| `2026-12-02T10:37:51Z` | 14.13 | 9.87 | pid=None hbm=0.142G duty=None% | 8.0/47.0 | `rt_w2_03_warm_classic_c0 (completed)` | 70.0M @ - | GREEN |
| `2026-12-02T10:57:38Z` | 14.46 | 9.54 | pid=None hbm=0.146G duty=None% | 10.6/47.0 | `rt_w2_06_warm_brawler_c1 (running)` | 36.0M @ 149946.0 | GREEN |
| `2026-12-02T11:37:45Z` | 15.13 | 8.87 | pid=None hbm=1.318G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 151.0M @ 72069.0 | GREEN |
| `2026-12-02T11:57:39Z` | 15.46 | 8.54 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 240.6M @ 74001.0 | GREEN |
| `2026-12-02T12:17:39Z` | 15.80 | 8.20 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 335.0M @ 74968.0 | GREEN |
| `2026-12-02T12:37:42Z` | 16.13 | 7.87 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 429.4M @ 75521.0 | GREEN |
| `2026-12-02T12:59:20Z` | 16.49 | 7.51 | pid=None hbm=1.98G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 528.5M @ 75917.0 | GREEN |
| `2026-12-02T13:17:41Z` | 16.80 | 7.20 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 613.4M @ 76114.0 | GREEN |
| `2026-12-02T13:37:35Z` | 17.13 | 6.87 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 707.8M @ 76304.0 | GREEN |
| `2026-12-02T13:57:39Z` | 17.46 | 6.54 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 802.2M @ 76456.0 | GREEN |
| `2026-12-02T14:17:38Z` | 17.80 | 6.20 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 891.8M @ 76559.0 | GREEN |
| `2026-12-02T14:37:42Z` | 18.13 | 5.87 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 986.2M @ 76658.0 | GREEN |
| `2026-12-02T14:57:38Z` | 18.46 | 5.54 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 1080.6M @ 76738.0 | GREEN |
| `2026-12-02T15:10:05Z` | 18.67 | 5.33 | pid=None hbm=1.332G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 1137.2M @ 76710.0 | GREEN |
| `2026-12-02T15:17:49Z` | 18.80 | 5.20 | pid=None hbm=1.332G duty=None% | 16.7/47.0 | `carbon_league_w3_gm (running)` | 1174.9M @ 76805.0 | GREEN |
| `2026-12-02T15:37:38Z` | 19.13 | 4.87 | pid=None hbm=1.98G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 1264.6M @ 76852.0 | GREEN |
| `2026-12-02T15:57:37Z` | 19.46 | 4.54 | pid=None hbm=1.98G duty=None% | 16.7/47.0 | `carbon_league_w3_gm (running)` | 1359.0M @ 76899.0 | GREEN |
| `2026-12-02T16:18:42Z` | 19.81 | 4.19 | pid=None hbm=1.332G duty=None% | 16.7/47.0 | `carbon_league_w3_gm (running)` | 1458.0M @ 76958.0 | GREEN |
| `2026-12-02T16:37:38Z` | 20.13 | 3.87 | pid=None hbm=1.98G duty=None% | 16.6/47.0 | `carbon_league_w3_gm (running)` | 1547.7M @ 76989.0 | GREEN |
| `2026-12-02T16:57:37Z` | 20.46 | 3.54 | pid=None hbm=1.317G duty=None% | 9.0/47.0 | `carbon_league_w3_gm (completed)` | 1604.3M @ - | GREEN |
| `2026-12-02T17:17:42Z` | 20.80 | 3.20 | pid=None hbm=1.317G duty=None% | 9.9/47.0 | `carbon_league_w3_gm (completed)` | 1604.3M @ - | GREEN |
| `2026-12-02T17:37:42Z` | 21.13 | 2.87 | pid=None hbm=0.138G duty=None% | 10.8/47.0 | `rt_final_audit_02_scratch_classic_c0 (completed)` | 70.0M @ - | GREEN |
| `2026-12-02T17:57:37Z` | 21.46 | 2.54 | pid=None hbm=0.142G duty=None% | 10.5/47.0 | `rt_final_audit_05_scratch_5050_c1 (running)` | 42.6M @ 153163.0 | GREEN |
| `2026-12-02T18:17:41Z` | 21.80 | 2.20 | pid=None hbm=0.149G duty=None% | 11.4/47.0 | `rt70m_vs_unified_boss (running)` | 6.6M @ 107977.0 | GREEN |
| `2026-12-02T18:37:36Z` | 22.13 | 1.87 | pid=None hbm=0.153G duty=None% | 11.4/47.0 | `rt70m_vs_claude_final (running)` | 42.6M @ 135338.0 | GREEN |
| `2026-12-02T18:57:41Z` | 22.46 | 1.54 | pid=None hbm=0.15G duty=None% | 14.7/47.0 | `rt70m_vs_master_pfsp (completed)` | 70.0M @ - | GREEN |
| `2026-12-02T19:17:45Z` | 22.80 | 1.20 | pid=None hbm=0.15G duty=None% | 3.6/47.0 | `rt70m_vs_master_pfsp (completed)` | 70.0M @ - | GREEN |
| `2026-12-02T19:39:52Z` | 23.17 | 0.83 | pid=None hbm=0.139G duty=None% | 2.9/47.0 | `rt70m_vs_carbon_w3_m1_r340 (completed)` | 70.0M @ - | GREEN |
