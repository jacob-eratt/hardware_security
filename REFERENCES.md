# References

Every source this project uses or has cited, with what we use it for. Add new ones here as they come up.

## Measuring caches and inferring replacement policies

- **A. Abel, J. Reineke.** *nanoBench: A Low-Overhead Tool for Running Microbenchmarks on x86 Systems.* ISPASS 2020. [arXiv:1911.03282](https://arxiv.org/pdf/1911.03282) · [ar5iv](https://ar5iv.labs.arxiv.org/html/1911.03282)
  - Measurement practice (§III-I): keep bookkeeping out of the measured sets, and discard warm-up runs.
  - Policy definitions: MRU (our "bit-PLRU") and the QLRU family.
  - Confirming a policy: random sequences (about 250, length about 50) compared against simulated candidates.
  - Finding: recent Intel L3s are adaptive.
  - The H/M/R/U parts of the QLRU names (§V-B2) are the definitions scripts/fit_exact_victims.py and scripts/qlru_reference.py implement.
  - The Celeron L2 is **QLRU_H00_M0_R1_U3**: R1 = the leftmost age-3 way, way 0 if none.
    - On 2026-11-28 we first wrote it as "R0". nanoBench leaves R0 undefined when no way is age 3, and its candidate list excludes R0/R2 with U2/U3.
    - Empty ways keep their ages and count in the aging rule. nanoBench's simulator does the same, but it starts every run from ages [3]*W.
  - **nanoBench's own tools on the Celeron** (2026-11-29; `tools/CacheAnalyzer/replPolicy.py -level 2 -sets 300 -allQLRUVariants -best`, 100 random sequences of 50; score = sum of squared hit-count differences; logs `~/nanoBench/tools/CacheAnalyzer/repl_{plain,sync}_20261129.log` on the Celeron):
    - Plain run: no policy matches. The best are MRU_N and QLRU_H00_M0_R0_U0 at 24, and the true rule scores 29. The simulator assumes WBINVD resets the ages, but on Goldmont they survive it.
    - With our sync reset as `-initSeq`: QLRU_H00_M0_R1_U3 scores 0, and it is the only one of 300+ variants at 0; the next best is 4.
    - This independently confirms the rule with nanoBench's measurements (performance counters, not timing) and its simulator.
    - Earlier run, 2026-11-19 (compare_log.txt): the best candidates matched 54/67 sequences exactly, and every candidate predicted fewer hits than the hardware on some sequences.
- **uops.info cache results** (Abel & Reineke): per-CPU replacement policies, including per-set ranges for adaptive L3s. https://uops.info/cache.html
  - Checked 2026-11-28: there are no Atom/Goldmont/Tiger Lake entries. Nearest: Skylake and Coffee Lake L2 "QLRU_H00_M1_R2_U1"; Cannon Lake and Ice Lake L2 "QLRU_H00_M1_R0_U1"; L1 tree-PLRU (Ice Lake "LRU3PLRU4").
  - Re-checked 2026-11-29: 13 CPUs (Conroe to Ice Lake i5-1035G1); still no Tiger Lake, Rocket Lake or Alder Lake, and no i7-1185G7.
    - Ice Lake L2: 8-way, 512 kB, QLRU_H00_M1_R0_U1. The Tiger Lake L2 is 20-way and 1.25 MB, so this entry does not cover it.
    - Ice Lake L3, "Adaptive": 12-way, 8 slices × 1024 sets. Sets 0, 33, 132, 165, 264, 297, 396, 429, 528, 561, 660, 693, 792, 825, 924 and 957 in every CBox are fixed at QLRU_H00_M1_R0_U1. The remaining sets "can switch between the QLRU_H00_M1_R0_U1 policy and a variant of this policy that occasionally inserts new blocks with age 3 instead of age 1".
    - The page gives no switching mechanism (no counter / PSEL description) and no exact model of "occasionally". No L3 entry is said to be unmatched.
    - Detail pages: https://uops.info/cache/setDueling_ICL.html (only a heading readable) · https://uops.info/cache/replPolicy_ICL_L3_0.html (numeric match tables).
  - The Skylake L2 note, "The initial ages of blocks inserted into an empty cache can depend on the previous state", agrees with our finding that empty ways keep their ages across a flush.
- **nanoBench source, CacheAnalyzer tools.** The policy definitions we copied: [README](https://raw.githubusercontent.com/andreas-abel/nanoBench/master/tools/CacheAnalyzer/README.md) · [replPolicy.py](https://raw.githubusercontent.com/andreas-abel/nanoBench/master/tools/CacheAnalyzer/replPolicy.py) · [permPolicy.py](https://raw.githubusercontent.com/andreas-abel/nanoBench/master/tools/CacheAnalyzer/permPolicy.py) · [cacheLib.py](https://raw.githubusercontent.com/andreas-abel/nanoBench/master/tools/CacheAnalyzer/cacheLib.py) · [nanoBench README](https://raw.githubusercontent.com/andreas-abel/nanoBench/master/README.md)
- **P. Vila, P. Ganty, M. Guarnieri, B. Köpf.** *CacheQuery: Learning Replacement Policies from Hardware Caches.* PLDI 2020. [arXiv:1912.09770](https://arxiv.org/pdf/1912.09770) · [MSR page](https://www.microsoft.com/en-us/research/publication/cachequery-learning-replacement-policies-from-hardware-caches/)
  - Generated-code queries (§4.3), which our JIT engine follows.
  - A reset by a fixed prefix.
  - Leader sets on Skylake/Kaby Lake.
  - Checked 2026-11-29 through search summaries; confirm against the full paper ([MSR PDF](https://microsoft.com/en-us/research/uploads/prod/2020/04/pldi20.pdf)) before citing:
    - it learns deterministic policies by automata learning, reported up to associativity 8 on modern Intel CPUs;
    - its synthesis templates exclude global control state such as PLRU;
    - hardware runtimes range from tens of seconds to days;
    - on adaptive L3s it learns the leader-set policies.
  - This is the main prior work our learned-model approach has to be positioned against.
- **D. A. Osvik, A. Shamir, E. Tromer.** *Cache Attacks and Countermeasures: the Case of AES.* CT-RSA 2006. The origin of Prime+Probe; our replay-and-probe victim measurement is the same kind of cache-content query.
- **Polca** (the CacheQuery learning layer). It uses prefixes to put the set into the same control state. https://github.com/cgvwzq/polca/
- **H. Wong.** *Intel Ivy Bridge Cache Replacement Policy* (blog, 2013). The first evidence of an adaptive Intel L3 and of heuristics for finding leader sets. Cited by nanoBench and CacheQuery. http://blog.stuffedcow.net/2013/01/ivb-cache-replacement/

## Replacement-policy designs (adaptive policies, set dueling)

- **M. Qureshi, A. Jaleel, Y. Patt, S. Steely, J. Emer.** *Adaptive Insertion Policies for High Performance Caching.* ISCA 2007.
  - The basis of the adaptive-policy and global-state tests: DIP/BIP, set dueling, leader sets, the PSEL counter.
  - [PDF](https://safari.ethz.ch/architecture/fall2018/lib/exe/fetch.php?media=p381-qureshi.pdf)
- **M. Qureshi et al.** *Set-Dueling-Controlled Adaptive Insertion for High-Performance Caching.* IEEE Micro 2008. [ResearchGate](https://www.researchgate.net/publication/3216481_Set-Dueling-Controlled_Adaptive_Insertion_for_High-Performance_Caching)
- **A. Jaleel, K. Theobald, S. Steely Jr., J. Emer.** *High Performance Cache Replacement Using Re-Reference Interval Prediction (RRIP).* ISCA 2010.
  - SRRIP and DRRIP.
  - Our simulators: `src/cpl/policies/srrip.py`, `drrip.py`, `multiset.py`.
- Patents on adaptive replacement:
  - [US10360160](https://patents.google.com/patent/US10360160): adaptive replacement with dynamic scaling of leader sets.
  - [US11868221](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11868221): multi-adaptive cache replacement policy.
  - [US6098152](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/6098152): miss-sequence block replacement using an MRU state.

## Learning a machine without a reset (reset sequences, homing sequences)

- **R. Rivest, R. Schapire.** *Inference of Finite Automata Using Homing Sequences.* Information and Computation 103(2), 1993 (STOC '89).
  - Learning without a reset.
  - The basis of the automatic reset-search idea.
  - [MIT bib](https://people.csail.mit.edu/rivest/pubs/RS93a.bib.txt) · [Princeton](https://collaborate.princeton.edu/en/publications/inference-of-finite-automata-using-homing-sequences/) · [Springer](https://link.springer.com/doi/10.1007/3-540-56483-7_22)
- **R. Groz, A. Simão, A. Petrenko, C. Oriat.** Inferring FSMs of systems without a reset (IFIP 2015) and the hW-inference line of work.
  - [IFIP 2015](https://dl.ifip.org/IFIP-LNCS-9447/hal-01470168) · [PMLR v217 (2023)](https://proceedings.mlr.press/v217/groz23a/groz23a.pdf) · [PMLR v93 (2019)](https://proceedings.mlr.press/v93/groz19a.html) · [h-forests thesis](https://vasco.imag.fr/halm_thesis)
- **D. Eppstein.** *Reset Sequences for Monotonic Automata.* SIAM J. Computing, 1990.
  - The greedy reset-word algorithm.
  - [Synchronizing word (Wikipedia)](https://en.wikipedia.org/wiki/Synchronizing_word) · [Fast shortest reset words (arXiv:1203.2822)](https://arxiv.org/pdf/1203.2822) · [Sabancı greedy-synchronizing paper](https://research.sabanciuniv.edu/30405/1/llncs.pdf) · [Approximation (JOCO)](https://link.springer.com/article/10.1007/s10878-013-9682-0)

## Eviction sets, address mapping, slice hashing (Tiger Lake L3)

- **P. Vila, B. Köpf, J. Morales.** *Theory and Practice of Finding Eviction Sets.* IEEE S&P 2019.
  - Our eviction-set finder: group-elimination reduction in `cacheprobe.c` and `l3probe.c`.
  - [arXiv:1810.01497](https://arxiv.org/pdf/1810.01497)
- **C. Maurice et al.** *Reverse Engineering Intel Last-Level Cache Complex Addressing Using Performance Counters.* RAID 2015. [PDF](https://www.s3.eurecom.fr/docs/raid15_maurice.pdf)
- **L. Gerlach, S. Schwarz, N. Faroß, M. Schwarz.** *Efficient and Generic Microarchitectural Hash-Function Recovery.* IEEE S&P 2024. [PDF](https://misc0110.net/web/files/hash_recovery_sp24.pdf)
  - Read 2026-11-29. **Tiger Lake 4-slice function** (s. 6.2.1): slice bit 0 is the old Maurice et al. function h0; bit 1 is a newer function, h3 of their i9-9980HK Fig. 8. Both are linear (XOR):
    - bit 0 = b6^b10^b12^b14^b16^b17^b18^b20^b22^b24^b25^b26^b27^b28^b30^b32^b33^b35^b36
    - bit 1 = b9^b12^b16^b17^b19^b21^b22^b23^b25^b26^b27^b29^b31^b32^b33^b34^b35
  - Table 4: from Ice Lake on, the uncore CBo counters moved (counter MSR 0x702, control 0x700, spacing 0x8, control value 0x408834 = event 0x34 umask 0x88, global 0xe01).
  - This replaces an earlier entry that wrongly put this PDF under the next paper's title.
- *Rapid Reversing of Non-Linear CPU Cache Slice Functions: Unlocking Physical Address Leakage* (CISPA; not yet read). [CISPA page](https://cispa.de/en/research/publications/84683-rapid-reversing-of-non-linear-cpu-cache-slice-functions-unlocking-physical-address-leakage)
- **B. Morgan et al.** *Slice+Slice Baby: Generating Last-Level Cache Eviction Sets in the Blink of an Eye.* arXiv:2504.11208, 2025. [arXiv](https://arxiv.org/abs/2504.11208)
  - Finds slices by timing races, without physical addresses. Its CPUs include the i7-11700K and i7-13700H, but not Tiger Lake.
- **S. Briongos et al.** *RELOAD+REFRESH: Abusing Cache Replacement Policies to Perform Stealthy Cache Attacks.* USENIX Security 2020. [arXiv:1904.06278](https://arxiv.org/pdf/1904.06278)

## Hardware documentation (Celeron N3450 / Goldmont, Tiger Lake)

- Intel SDM vol. 3 (MSRs; MSR 0x1A4 prefetcher control): [mirror](https://xem.github.io/minix86/manual/intel-x86-and-64-manual-vol3/o_fe12b1e2a880e0ce-1369.html)
- Tiger Lake cache organisation:
  - [AnandTech deep dive p.4](https://www.anandtech.com/show/16084/intel-tiger-lake-review-deep-dive-core-11th-gen/4) and [p.2](https://at-web1.www.anandtech.com/show/16084/intel-tiger-lake-review-deep-dive-core-11th-gen/2)
  - [AnandTech SoC detail](https://at-web1.www.anandtech.com/show/15971/intels-11th-gen-core-tiger-lake-soc-detailed-superfin-willow-cove-and-xelp/3)
  - [Hot Chips 32 slides](https://hc32.hotchips.org/assets/program/conference/day1/HotChips2020_Mobile_Processors_Intel_TigerLake_v3.pdf)
  - [Tom's Hardware](https://www.tomshardware.com/uk/news/intel-tiger-lake-l3-cache-avx-512)
  - [TechPowerUp](https://www.techpowerup.com/270979/intel-willow-cove-core-xe-lp-igpu-and-tiger-lake-soc-detailed)
  - [Intel tech blog](https://medium.com/intel-tech/11th-gen-intel-core-processors-new-architectural-breakthroughs-b552fc77dce0)
  - [linuxreviews](https://linuxreviews.org/Tiger_Lake)
- [Chips and Cheese: Golden Cove caches](https://old.chipsandcheese.com/2022/02/11/going-armchair-quarterback-on-golden-coves-caches/) (background on recent Intel cache design)
- *Understanding HPC Benchmark Performance on Intel Broadwell and Cascade Lake Processors.* [arXiv:2002.03344](https://arxiv.org/pdf/2002.03344)

## Active learning (choosing what to measure next)

- **D. Angluin.** *Learning Regular Sets from Queries and Counterexamples.* Information and Computation 75(2), 1987.
  - The propose / find a counterexample / refine loop that CacheQuery's policy learning builds on.
  - The basis of the "measure where the model fails, then retrain" idea.
- **B. Settles.** *Active Learning Literature Survey.* Computer Sciences Technical Report 1648, University of Wisconsin–Madison, 2009. Picking the inputs a model is least sure about for labelling.
- **A. Shrivastava, A. Gupta, R. Girshick.** *Training Region-based Object Detectors with Online Hard Example Mining.* CVPR 2016. [arXiv:1604.03540](https://arxiv.org/abs/1604.03540)
  - Re-weighting training toward the examples the model currently gets wrong.
  - This is the "error bins" idea applied to data we already have; active learning does the same with new measurements.
- **H. S. Seung, M. Opper, H. Sompolinsky.** *Query by Committee.* COLT 1992. Picking the inputs on which several models disagree. Here, that means candidate policies, or GRUs trained from different seeds.

## Compute: GPU options for training (checked 2026-11-29)

- **PyTorch on Intel GPUs (XPU backend).** The officially listed devices are Data Center GPU Max, Arc A/B-series, and Core Ultra with Arc graphics (Meteor Lake and later). Tiger Lake's Iris Xe is not listed. [Getting Started on Intel GPU](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.md) · [PyTorch 2.5 blog](https://pytorch.org/blog/intel-gpu-support-pytorch-2-5/)
- **torch-directml (Microsoft):** PyTorch on any DirectX 12 GPU on Windows, including integrated GPUs; supports PyTorch only up to 2.3.1. [Microsoft docs](https://learn.microsoft.com/en-us/windows/ai/directml/pytorch-windows) · [PyPI](https://pypi.org/project/torch-directml)
- **Intel:** DirectML support for PyTorch on integrated GPUs from 11th-gen Core (Windows drivers). [Intel community blog](https://community.intel.com/t5/Blogs/Tech-Innovation/Artificial-Intelligence-AI/Accelerating-PyTorch-on-Intel-with-DirectML-support/post/1597989)
- **AMD PyTorch on Windows (ROCm-based preview, 2025):** select Radeon and Ryzen AI products only. [Release notes](https://www.amd.com/en/resources/support-articles/release-notes/RN-AMDGPU-WINDOWS-PYTORCH-PREVIEW.html)

## Learning models of caches and policies (ML background)

- **C. Mendis, A. Renda, S. Amarasinghe, M. Carbin.** *Ithemal: Accurate, Portable and Fast Basic Block Throughput Estimation using Deep Neural Networks.* ICML 2019. [arXiv:1808.07412](https://arxiv.org/abs/1808.07412)
  - A neural model of hardware behaviour learned from measurements, replacing hand-built microarchitecture models.
  - The closest analogy for positioning a learned cache model against hand-fitted rules.
- **G. Delétang et al.** *Neural Networks and the Chomsky Hierarchy.* ICLR 2023. Why recurrent models generalize poorly to longer sequences than they were trained on (relevant to the long-stream result).
- **W. Merrill, J. Petty, A. Sabharwal.** *The Illusion of State in State-Space Models.* ICML 2024 (PMLR 235). [arXiv:2404.08819](https://arxiv.org/abs/2404.08819) · [PMLR](https://proceedings.mlr.press/v235/merrill24a.html)
  - Transformers and state-space models (constant depth) cannot express state-tracking problems such as permutation composition; recurrent models can.
  - Cited 2026-11-29 for why a transformer is a poor fit here: tracking an LRU-style order is permutation tracking.
- Discrete state per way (proposed 2026-11-29). Ways to make a learned state take one of a few values and still train it:
  - **A. van den Oord, O. Vinyals, K. Kavukcuoglu.** *Neural Discrete Representation Learning (VQ-VAE).* NeurIPS 2017. [arXiv:1711.00937](https://arxiv.org/abs/1711.00937). Snap to the nearest of K learned codes.
  - **E. Jang, S. Gu, B. Poole.** *Categorical Reparameterization with Gumbel-Softmax.* ICLR 2017. [arXiv:1611.01144](https://arxiv.org/abs/1611.01144). Soft-to-hard discrete choices; our trainer's exploration noise is Gumbel noise.
  - **Y. Bengio, N. Léonard, A. Courville.** *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* 2013. [arXiv:1308.3432](https://arxiv.org/abs/1308.3432). The straight-through estimator.
- **Z. Shi, X. Huang, A. Jain, C. Lin.** *Applying Deep Learning to the Cache Replacement Problem.* MICRO 2019. [ResearchGate](https://www.researchgate.net/publication/336454130_Applying_Deep_Learning_to_the_Cache_Replacement_Problem)
- *RL-based Cache Replacement: A Modern Interpretation of Belady.* [ResearchGate](https://www.researchgate.net/publication/376822366_RL-based_Cache_Replacement_A_Modern_Interpretation_of_Belady)
- *Machine Learning-Based Cache Replacement Policies: A Survey.* [ResearchGate](https://www.researchgate.net/publication/354220466_Machine_Learning-Based_Cache_Replacement_Policies_A_Survey)

## Co-running workloads and cache interference (fingerprinting, anomaly detection; searched 2026-12-06)

Related to the idea of grading how different co-running workloads change the model's accuracy. Found by web search; papers not yet read in full.

- Shusterman et al., "Robust Website Fingerprinting Through the Cache Occupancy Channel", USENIX Security 2019 ([USENIX](https://www.usenix.org/conference/usenixsecurity19/presentation/shusterman), [arXiv:1811.07153](https://arxiv.org/abs/1811.07153v2)): whole-LLC occupancy traces classified with CNN/LSTM to identify the website a victim loads.
- Shusterman et al., "Prime+Probe 1, JavaScript 0: Overcoming Browser-based Side-Channel Defenses" ([arXiv:2103.04952](https://arxiv.org/pdf/2103.04952)): website fingerprinting with Prime+Probe in browsers.
- Gulmezoglu, Eisenbarth, Sunar, "Cache-Based Application Detection in the Cloud Using Machine Learning" ([IACR ePrint 2017/245](https://eprint.iacr.org/2017/245)): identifies which of 40 Phoronix benchmarks a co-located process runs from cache measurements (reported up to 98% L1, 78% LLC).
- "Undermining User Privacy on Mobile Devices Using AI" ([arXiv:1811.11218](https://arxiv.org/pdf/1811.11218v2.pdf)): Prime+Probe cache-set traces plus SVM/autoencoder/CNN to infer running apps.
- Zhang, Juels, Oprea, Reiter, "HomeAlone" ([IEEE S&P 2011](https://www.ieee-security.org/TC/SP2011/PAPERS/2011/paper020.pdf)): uses L2 usage patterns to detect a co-resident VM (defensive).
- CloudShield, "Real-time Anomaly Detection in the Cloud" ([arXiv:2108.08977](https://ar5iv.labs.arxiv.org/html/2108.08977)): a pretrained model's prediction/reconstruction error distributions separate benign workloads from attacks.
- US patent 11188643 / application 2019/0130101 ([patent](https://patents.google.com/patent/US11188643)): LSTM/GRU predicts performance-counter values; the prediction-error vector flags side-channel attacks.

## Seen during research, title or use not yet confirmed

These were opened during earlier searches; they should be checked before anyone cites them.

- [arXiv:2504.11208](https://www.arxiv.org/pdf/2504.11208v2)
- [arXiv:1508.03767](https://arxiv.org/pdf/1508.03767)
- [IACR ePrint 2015/905](https://eprint.iacr.org/2015/905)
- [TUM dissertation 1765651](https://mediatum.ub.tum.de/doc/1765651/1765651.pdf)
- [UT Austin TR-2021-03, Intel address hashing](https://repositories.lib.utexas.edu/bitstream/handle/2152/87595/TR-2021-03_IntelAddressHashing.pdf)
- [CacheBox](https://jbalkind.github.io/docs/cachebox.pdf)
- [Intel support article 000055770](https://intel.com/content/www/us/en/support/articles/000055770/processors/intel-xeon-processors.html)
- [Intel document 357930-001](https://kib.kiev.ua/x86docs/Intel/misc/357930-001.pdf)
- [US patent 10216646](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10216646)
- [LKML 2018/6/23/74](https://lkml.org/lkml/2018/6/23/74)
- [LWN 895659](https://lwn.net/Articles/895659/)
