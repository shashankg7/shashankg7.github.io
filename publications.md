---
layout: page
permalink: /publications/
title: Research
kicker: Publications & papers
---

<p class="page-deck">Papers on ranking, policy evaluation, recommendation, and generative models.</p>

<h3 id="publications">Publication archive</h3>

<div data-publication-controls>
  <label class="research-search-label" for="publication-search">SEARCH THE ARCHIVE</label>
  <input class="research-search" id="publication-search" type="search" placeholder="Title, author, venue or year">
  <div class="research-filters" aria-label="Filter publications by topic">
    <button type="button" data-topic="all" aria-pressed="true">All work</button>
    <button type="button" data-topic="ranking" aria-pressed="false">Ranking</button>
    <button type="button" data-topic="evaluation" aria-pressed="false">Policy evaluation</button>
    <button type="button" data-topic="generative" aria-pressed="false">Generative models</button>
    <button type="button" data-topic="language" aria-pressed="false">Language & recommendation</button>
  </div>
  <p class="research-result-count" role="status" aria-live="polite"></p>
</div>

{% include selected-research.html compact=true %}

<nav class="publication-years" aria-label="Publication years">
  <a href="#year-2026">2026</a><a href="#year-2025">2025</a><a href="#year-2024">2024</a><a href="#year-2023">2023</a><a href="#year-2021">2021</a><a href="#year-2020">2020</a><a href="#year-2018">2018</a><a href="#year-2017">2017</a>
</nav>

<h4 id="year-2026">2026</h4>

<span class="pub-title" data-topics="evaluation">Variance-Optimal Counterfactual Policy Design for Sample-Efficient Online A/B Testing</span> <br>
<b>Shashank Gupta</b>, Subhadeep Maji <br>
Preprint, 2026 ([paper](https://drive.google.com/file/d/1eJ2ryVAgUjBu9RtdL2onQlON2V4DEZfM/view?usp=sharing), [explainer video]({{ '/videos/var-opt-ab-explainer.mp4' | relative_url }}), [1 min reel, voice by elevenlabs.io]({{ '/videos/var-opt-ab-reel.mp4' | relative_url }})).

<span class="pub-title" data-topics="evaluation">Additive Control Variates Dominate Self-Normalisation in Off-Policy Evaluation</span> <br>
Olivier Jeunen, <b>Shashank Gupta</b> <br>
SIGIR 2026 ([preprint](https://drive.google.com/file/d/1lIduaeJ728N0VVrTSuFu_T2rMuZ-F0F-/view?usp=sharing), [video]({{ '/videos/acv-explainer.mp4' | relative_url }}), [1 min reel, voice by elevenlabs.io]({{ '/videos/acv-reel.mp4' | relative_url }})).

<span class="pub-title" data-topics="generative">A Simple and Effective Reinforcement Learning Method for Text-to-Image Diffusion Fine-tuning</span> <span class="pub-tag">Meta AI internship</span> <br>
<b>Shashank Gupta</b>, Chaitanya Ahuja, Tsung-Yu Lin, Sreya Dutta Roy, Harrie Oosterhuis, Maarten de Rijke, and Satya Narayan Shukla <br>
Transactions on Machine Learning Research (TMLR), 2026 ([paper](https://openreview.net/forum?id=i8WJhKn455), [video]({{ '/videos/loop-explainer.mp4' | relative_url }}), [1 min reel, voice by elevenlabs.io]({{ '/videos/loop-reel.mp4' | relative_url }})).

<h4 id="year-2025">2025</h4>

<span class="pub-title" data-topics="ranking generative">Safe, Efficient, and Robust Reinforcement Learning for Ranking and Diffusion Models</span> <br>
<b>Shashank Gupta</b> <br>
ACM SIGIR Forum, Volume 59, No. 2, December 2025 — Dissertation abstract ([abstract](https://sigir.org/wp-content/uploads/2026/02/p22.pdf)).

<span class="pub-title" data-topics="ranking">Towards Two-Stage Counterfactual Learning-to-Rank</span> <span class="pub-tag">Meta AI internship</span> <br>
<b>Shashank Gupta</b>, Yiming Liao, and Maarten de Rijke <br>
ICTIR 2025 — Short paper ([preprint](https://arxiv.org/pdf/2506.20854), [video]({{ '/videos/two-stage-explainer.mp4' | relative_url }}), [1 min reel, voice by elevenlabs.io]({{ '/videos/two-stage-reel.mp4' | relative_url }})).

<h4 id="year-2024">2024</h4>

<span class="pub-title" data-topics="ranking">Practical and Robust Safety Guarantees for Advanced Counterfactual Learning to Rank</span> <br>
<b>Shashank Gupta</b>, Harrie Oosterhuis, and Maarten de Rijke <br>
CIKM 2024 — Full paper ([paper](https://drive.google.com/file/d/1WPGxFq07Qkj6sNEXpCOt_pAD6Hih6sBI/view?usp=sharing), [slides](https://docs.google.com/presentation/d/e/2PACX-1vSibjqPOHFqyWdjAPt6hMzc0pPbIRz30THGlQVewkg3XCX2vGKuoQCzfgeHigleIm4BWYEjqmQo88IW/pub?start=false&loop=false&delayms=10000), [video](/videos/safe-cltr-explainer.mp4), [1 min reel, voice by elevenlabs.io](/videos/safe-cltr-reel.mp4)).

<span class="pub-title" data-topics="evaluation">Optimal Baseline Corrections for Off-Policy Contextual Bandits</span> <br>
<b>Shashank Gupta\*</b>, Olivier Jeunen\*, Harrie Oosterhuis, and Maarten de Rijke (<b>\*Equal contribution</b>) <br>
RecSys 2024 — Full paper, oral presentation ([paper](https://drive.google.com/file/d/16hyfO1Fw9i5HWGlUpLgO3rhh1j3lN8xV/view?usp=sharing), [slides](https://docs.google.com/presentation/d/e/2PACX-1vQXCo6vgbHan3j2k81-JPLc2XY-FyOLgk77IHvKiPDUrFZUymrLp1MmG9Jhy9nHHq-Nb9v1J6y0G_Rn/pub?start=false&loop=false&delayms=10000), [video]({{ '/videos/baseline-corr-explainer.mp4' | relative_url }}), [1 min reel, voice by elevenlabs.io]({{ '/videos/baseline-corr-reel.mp4' | relative_url }})).

<span class="pub-title" data-topics="ranking">Proximal Ranking Policy Optimization for Practical Safety in Counterfactual Learning to Rank</span> <br>
<b>Shashank Gupta</b>, Harrie Oosterhuis, and Maarten de Rijke <br>
CONSEQUENCES at RecSys 2024 — Oral presentation ([preprint](https://arxiv.org/abs/2409.09881)).

<span class="pub-title" data-topics="evaluation">A Simpler Alternative to Variational Regularized Counterfactual Risk Minimization</span> <br>
Hua Chang Bakker, <b>Shashank Gupta</b>, and Harrie Oosterhuis <br>
CONSEQUENCES at RecSys 2024 — Poster presentation ([preprint](https://arxiv.org/abs/2409.09819), [poster](https://drive.google.com/file/d/1VG_o4LBYLgq9nKJVcJoUaPRe54UPhDOr/view?usp=drive_link)).

<h4 id="year-2023">2023</h4>

<span class="pub-title" data-topics="ranking">Safe Deployment for Counterfactual Learning to Rank with Exposure-Based Risk Minimization</span> <br>
<b>Shashank Gupta</b>, Harrie Oosterhuis, and Maarten de Rijke <br>
SIGIR 2023 — Full paper ([paper](https://drive.google.com/file/d/1GL285QRF44r-G4la0OaIl6IZs73w5aop/view), [poster](https://drive.google.com/file/d/1xhzLB68AzyG-PZcTdxOkyRnIhiVAQhyw/view?usp=sharing), [slides](https://docs.google.com/presentation/d/e/2PACX-1vRWezrXibGt6KpP7DvOazUIHsBs4N904Q7QLC86ynCuOYru_qmNctgwwvAcjnv7wFNDKV3nv10s6JOk/pub?start=false&loop=false&delayms=60000), [talk](https://www.youtube.com/watch?v=xlsmhOtwFUc), [explainer video]({{ '/videos/safe-deploy-explainer.mp4' | relative_url }}), [1 min reel, voice by elevenlabs.io]({{ '/videos/safe-deploy-reel.mp4' | relative_url }})), CONSEQUENCES at RecSys 2023, DIR 2023.

<span class="pub-title" data-topics="generative language">A Deep Generative Recommendation Method for Unbiased Learning From Implicit Feedback</span> <br>
<b>Shashank Gupta</b>, Harrie Oosterhuis, and Maarten de Rijke <br>
ICTIR 2023 — Short paper ([paper](https://drive.google.com/file/d/1NM1xewIrnrvmILLBX1vYo2vY3bRQmWL5/view?usp=drive_link)).

<span class="pub-title" data-topics="language">A First Look at Selection Bias in Preference Elicitation for Recommendation</span> <br>
<b>Shashank Gupta</b>, Harrie Oosterhuis, and Maarten de Rijke <br>
CONSEQUENCES at RecSys 2023 ([paper](https://drive.google.com/file/d/1hRzuTyhjgG7567RuICK9lC2A4apAZJ-j/view?usp=drive_link), [code](https://github.com/shashankg7/Bias-Preference-Elicitation)).

<span class="pub-title" data-topics="language">Neural Bag-of-Words Point Process Model for User Return Time Prediction in E-commerce</span> <br>
<b>Shashank Gupta</b>, Manish Bansal <br>
CRUM workshop at UMAP 2023 ([paper](https://drive.google.com/file/d/1PQ7JptTuBdtjhtBCrONt2YV-jkxz1z-5/view?usp=sharing), [slides](https://drive.google.com/file/d/1QtzDoKkHgpB-vxhgbfxTThtOXu0jrypY/view?usp=drive_link)).

<h4 id="year-2021">2021</h4>

<span class="pub-title" data-topics="ranking">The University of Amsterdam at the TREC 2021 Fair Ranking Track</span> <br>
Ali Vardasbi, Gabriel Bénédict, <b>Shashank Gupta</b>, Maria Heuss, Pooya Khandel, Ming Li, and Fatemeh Sarvi <br>
TREC 2021 Fair Ranking Track ([paper](https://trec.nist.gov/pubs/trec30/papers/IRLab-Amsterdam-F.pdf)).

<h4 id="year-2020">2020</h4>

<span class="pub-title" data-topics="ranking">On Application of Bayesian Parametric and Non-parametric Models for User Cohorting in Product Search</span> <br>
<b>Shashank Gupta</b> <br>
ECNLP at ACL 2020 — Position paper.

<span class="pub-title" data-topics="ranking">Session Length Prediction for Product Search on E-commerce Platform</span> <br>
<b>Shashank Gupta</b>, Subhadeep Maji <br>
SIGIR 2020 — Short paper ([paper](https://iiitaphyd-my.sharepoint.com/:b:/g/personal/shashank_gupta_alumni_iiit_ac_in/EXNmsfIV9MlGjSLdfpYrnmABpcHAhHjvwWC08WPLEmwnqQ?e=E0CLGF)).

<h4 id="year-2018">2018</h4>

<span class="pub-title" data-topics="language">RARE : A Recurrent Attentive Recommendation Engine for News Aggregators</span> <br>
Dhruv Khattar, Vaibhav Kumar, <b>Shashank Gupta</b>, Manish Gupta, and Vasudeva Varma <br>
CIKM 2018, 6th International Workshop on News Recommendation and Analytics (INRA 2018) ([paper](https://vaibhav4595.github.io/files/RARE.pdf)).

<span class="pub-title" data-topics="language">A Comparative Study of Embeddings Methods for Hate Speech Detection from Tweets</span> <br>
<b>Shashank Gupta</b>, Zeerak Waseem <br>
EMNLP 2018 Workshop on Noisy User Generated Text (accepted as a poster).

<span class="pub-title" data-topics="language">CIMTDetect: A Community Infused Matrix-Tensor Coupled Factorization Based Method for Fake News Detection</span> <br>
<b>Shashank Gupta</b>, Raghuveer Thirukovalluru, Manjira Sinha, and Sandya Mannarswamy <br>
ASONAM 2018 — Short paper ([extended version](https://drive.google.com/file/d/1IKXa38n4JC47gtnJ2W3IfiAq1rY8VCpR/view?usp=sharing), [slides](https://docs.google.com/presentation/d/1ZTLZg4HgUkd_ic0wVu_OAhM6QMXJU7Nm0hdawp4gBu0/edit?usp=sharing)).

<span class="pub-title" data-topics="language">Semi-Supervised Recurrent Neural Network for Adverse Drug Mention Extraction.</span> <br>
<b>Shashank Gupta</b>, Sachin Pawar, Nitin Ramrakhiyani, Girish K Palshikar, Vasudeva Varma <br>
BMC Bioinformatics journal special edition (extended version of the DTMBIO at CIKM presentation).

<span class="pub-title" data-topics="language">Multi-task Learning for Extraction of Adverse Drug Reaction Mentions from Social Media.</span> <br>
<b>Shashank Gupta</b>, Manish Gupta, Vasudeva Varma, Sachin Pawar, Nitin Ramrakhiyani, and Girish K Palshikar <br>
ECIR 2018 ([paper](https://drive.google.com/file/d/120_y21rCPzQ6epV9YmAflmEuFw91Db5s/view?usp=sharing), [slides](https://drive.google.com/file/d/1562E7GBNonbjn8PB3Dc3cmoo0ScrFS5m/view?usp=sharing)).

<span class="pub-title" data-topics="language">Co-training for Extraction of Adverse Drug Reaction Mentions from Social Media.</span> <br>
<b>Shashank Gupta</b>, Manish Gupta, Vasudeva Varma, Sachin Pawar, Nitin Ramrakhiyani, and Girish K Palshikar <br>
ECIR 2018 ([paper](https://drive.google.com/file/d/1h2uzjKL2_QKin6hRDoAVgDEBrLMgEt8v/view?usp=sharing), [slides](https://drive.google.com/file/d/1ysPD9aBsY-KMSOudSTOF8dHRwJGdC1AB/view?usp=sharing)).

<h4 id="year-2017">2017</h4>

<span class="pub-title" data-topics="language">Multi-task Learning for Extraction of Adverse Drug Reaction Mentions from Social Media.</span> <br>
<b>Shashank Gupta</b>, Manish Gupta, Vasudeva Varma, Sachin Pawar, Nitin Ramrakhiyani, and Girish K Palshikar <br>
NIPS 2017 Machine Learning for Health (ML4H) ([poster](https://drive.google.com/file/d/1IXywppgZUpr0rEzbUWVXZovQ1sod8jux/view?usp=sharing)).

<span class="pub-title" data-topics="language">Co-training for Extraction of Adverse Drug Reaction Mentions from Social Media.</span> <br>
<b>Shashank Gupta</b>, Manish Gupta, Vasudeva Varma, Sachin Pawar, Nitin Ramrakhiyani, and Girish K Palshikar <br>
NIPS 2017 Machine Learning for Health (ML4H) ([poster](https://drive.google.com/file/d/1RoKX_BW1H6QO89Jo9DIKZMoxGIP_BmJv/view?usp=sharing)).

<span class="pub-title" data-topics="language">Semi-Supervised Recurrent Neural Network for Adverse Drug Mention Extraction.</span> <br>
<b>Shashank Gupta</b>, Sachin Pawar, Nitin Ramrakhiyani, Girish K Palshikar, Vasudeva Varma <br>
ACM 11th International Workshop on Data and Text Mining in Biomedical Informatics at CIKM 2017.

<span class="pub-title" data-topics="language">TCS Research at TAC 2017: Joint Extraction of Entities and Relations from Drug Labels using an Ensemble of Neural Networks.</span> <br>
Sachin Pawar, Nitin Ramrakhiyani, Girish K Palshikar, <b>Shashank Gupta</b> and Vasudeva Varma <br>
TAC 2017 ADR Track ([paper](https://drive.google.com/file/d/1XdZ3m9FI4MWVPrS5vhEi0kjvtyN7TgfB/view?usp=sharing)).

<span class="pub-title" data-topics="language">Enhancing Categorization of Computer Science Research Papers using Knowledge Bases.</span> <br>
<b>Shashank Gupta</b>, Priya Radhakrishnan, Manish Gupta, Vasudeva Varma <br>
KG4IR: Workshop on Knowledge-Graphs for Text Analysis and Retrieval at SIGIR 2017 ([poster](https://drive.google.com/file/d/0B-7peEFiNjnUd0ltZU0tajFVOGc/view?usp=sharing), [slides](https://drive.google.com/open?id=0B-7peEFiNjnUM1hDOXhlbks1Ulk), [paper](https://drive.google.com/open?id=0B-7peEFiNjnUcFZzWjdWMXp6YkE)).

<span class="pub-title" data-topics="language">Simultaneous Inference of User Representations and Trust.</span> <br>
<b>Shashank Gupta</b>, Pulkit Parikh, Manish Gupta, Vasudeva Varma <br>
IEEE/ACM International Conference on Advances in Social Networks Analysis and Mining
(ASONAM), 2017 ([slides](https://drive.google.com/file/d/0B-7peEFiNjnUc0RlMkp2VmJUNjA/view?usp=sharing)).

<span class="pub-title" data-topics="language">Deep Learning for Hate Speech Detection in Tweets.</span> <br>
Pinkesh Badjatiya\*, <b>Shashank Gupta\*</b>, Manish Gupta, Vasudeva Varma (<b>\*Equal contribution</b>) <br>
International World Wide Web Conference (WWW) 2017 (<b>Best Poster Award</b>) ([poster](https://docs.google.com/presentation/d/1oW6WQKkpj6rAAcQKkN7JaYWZbZZfH2RGnReQxy0_RPw/edit?usp=sharing), [code](https://github.com/pinkeshbadjatiya/twitter-hatespeech)).

<span class="pub-title" data-topics="language">Scientific Article Recommendation by using Distributed Representations of Text and Graph.</span> <br>
<b>Shashank Gupta</b>, Vasudeva Varma <br>
WWW 2017 (poster track) ([slides](https://drive.google.com/open?id=0B-7peEFiNjnUOUVKREgtY3ZWekE)).

<span class="pub-title" data-topics="language">Deep Neural Architectures for News Recommendation.</span> <br>
Vaibhav Kumar, Dhruv Khattar, <b>Shashank Gupta</b>, Manish Gupta, Vasudeva Varma <br>
Conference and Labs of the Evaluation Forum (CLEF) 2017 ([paper](https://drive.google.com/file/d/0B-7peEFiNjnUT1UzZDVNM0ZWRnc/view?usp=sharing)).

<span class="pub-title" data-topics="language">Word Semantics based 3D Convolutional Neural Networks for News Recommendation.</span> <br>
Vaibhav Kumar, Dhruv Khattar, <b>Shashank Gupta</b>, Vasudeva Varma <br>
SERecSys at ICDM 2017 ([paper](https://drive.google.com/open?id=0B-7peEFiNjnUdk44YVpkdk5YSjg)).

<span class="pub-title" data-topics="language">User Profiling based Deep Neural Network for Temporal News Recommendation.</span> <br>
Vaibhav Kumar, Dhruv Khattar, <b>Shashank Gupta</b>, Manish Gupta, Vasudeva Varma <br>
SERecSys at ICDM 2017 ([paper](https://drive.google.com/open?id=0B-7peEFiNjnUNVpieUtVRzBJWUk)).

### Theses

<span class="pub-title">Safe, Efficient, and Robust Reinforcement Learning for Ranking and Diffusion Models</span> <br>
PhD thesis, University of Amsterdam ([PDF](https://dare.uva.nl/search?identifier=669b7ddf-8c57-44c1-917d-9160ae14c04e)).

<span class="pub-title">Pharmacovigilance from Social Media using Limited Labelled Data</span> <br>
Shashank Gupta <br>
MS by Research thesis presentation ([slides](https://docs.google.com/presentation/d/e/2PACX-1vTN0FDiDJsy5cdVeAoZVj2ai2x-8zvDPbkR4JygE7XdCxBoDeIgr73vSHuhXRVeKh9jjiIvzwTXgBo4/pub?start=false&loop=false&delayms=60000)).

### Tutorials

<span class="pub-title">Unbiased Learning to Rank: On Recent Advances and Practical Applications</span> <br>
<b>Shashank Gupta</b>, Philipp Hager, Jin Huang, Ali Vardasbi, and Harrie Oosterhuis <br>
WSDM 2024 — Tutorial ([website](https://sites.google.com/view/wsdm-2024-tutorial-ultr/), [proposal](https://drive.google.com/file/d/1v8TAAM2mSA2-Zf3Mp-8-9O8gg1o6Nrji/view?usp=sharing), [slides](https://drive.google.com/file/d/1-sRsFkG4juBHqqQ-ces3HRvtYHpR0l7U/view?usp=sharing), [video](https://www.youtube.com/watch?v=fcqCkjgOnJ8)).

<span class="pub-title">Recent Advances in the Foundations and Applications of Unbiased Learning to Rank</span> <br>
<b>Shashank Gupta</b>, Philipp Hager, Jin Huang, Ali Vardasbi, and Harrie Oosterhuis <br>
SIGIR 2023 — Tutorial ([website](https://sites.google.com/view/sigir-2023-tutorial-ultr), [proposal](https://drive.google.com/file/d/1HZP5X_5czqKWoAjXDAnC1PxvTHIqOjzj/view?usp=sharing), [slides](https://docs.google.com/presentation/d/1NdhDEn8xKPQO-J0YiF6KPKP20CiNLctF7krrGldEywY/present?slide=id.g1e4da214d8b_0_0), [video](https://www.youtube.com/watch?v=fcqCkjgOnJ8)).

<span class="pub-title">Recent Advancements in Unbiased Learning to Rank</span> <br>
<b>Shashank Gupta</b>, Philipp Hager, and Harrie Oosterhuis <br>
FIRE 2023 — Tutorial ([website & slides](https://sites.google.com/view/fire-2023-ultr-tutorial/home), [video](https://www.youtube.com/watch?v=fcqCkjgOnJ8)).
