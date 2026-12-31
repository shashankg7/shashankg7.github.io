---
layout: page
permalink: /
---

<section class="hero" aria-labelledby="hero-title">
  <div class="hero-identity">
    <h1 id="hero-title">Hello, I’m <span>Shashank.</span></h1>
    <p class="hero-lead">I’m a Senior Applied Scientist at <strong>Microsoft AI</strong> in Bengaluru. I study how ranking and recommendation systems can learn safely from the choices we make.</p>
    <div class="hero-actions">
      <a href="/publications/">View research <span aria-hidden="true">↗</span></a>
      <a href="/resume-final.pdf">Read my CV <span aria-hidden="true">↗</span></a>
    </div>
  </div>
  {% include rank-feed.html %}
</section>

{% include selected-research.html %}

<section class="intro-section reveal-section" aria-labelledby="about-title">
  <div>
    <h2 id="about-title">A little about me.</h2>
    <svg class="bio-sketch" viewBox="0 0 250 146" fill="none" stroke="currentColor" stroke-width="3" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
      <g transform="rotate(-6 120 90)">
        <path fill="var(--violet-soft)" d="M40 96h142v32H40q-19-16 0-32Z"/>
        <path fill="var(--paper-bright)" d="M182 101H48q-11 10 0 22h134q-6-12 0-22Z"/>
        <path d="M63 110h101m-88 6h39" stroke-width="1.4"/>
        <path fill="var(--acid)" d="M61 65h132q21 14 1 30H61Z"/>
        <path fill="var(--paper-bright)" d="M61 70h126q12 9 0 20H61q6-10 0-20Z"/>
        <path fill="var(--coral)" d="M95 76v28l10-9 11 9V76Z"/>
        <path fill="var(--violet)" d="M42 42h120v22H42q-15-10 0-22Z"/>
        <path d="M56 53h56m28-4v8m8-8v8" stroke="white"/>
        <path d="M137 20q-12 19-30 20h36q18-7 19-20ZM138 20h29" fill="var(--paper-bright)"/>
      </g>
      <path d="M212 14q0 22 18 22-18 0-18 22 0-22-18-22 18 0 18-22Z" fill="var(--acid)"/>
      <path d="M30 28 17 17m25 7-3-14M20 39 6 37m205 62 14-9m-15 21 24 1"/>
    </svg>
  </div>
  <div class="intro-copy" markdown="1">
At Microsoft AI, I work on machine learning for ads. One question behind my research: did you click a result because it was the best match, or because it came first?

I completed my PhD at the University of Amsterdam’s [Information Retrieval Lab](http://irlab.science.uva.nl), where [Prof. Maarten de Rijke](https://staff.fnwi.uva.nl/m.derijke/) and [Prof. Harrie Oosterhuis](https://harrieo.github.io/) supervised my thesis, [Safe, Efficient, and Robust Reinforcement Learning for Ranking and Diffusion Models](https://dare.uva.nl/search?identifier=669b7ddf-8c57-44c1-917d-9160ae14c04e).

During my PhD, I worked with Meta AI’s Modern Recommender Systems teams in London and New York on [two-stage recommendation](https://arxiv.org/abs/2506.20854) and [reinforcement learning for text-to-image diffusion models](https://arxiv.org/abs/2503.00897). Before that, I built search-ranking and query-understanding systems at Flipkart.
  </div>
</section>

<section class="trajectory-section reveal-section" aria-labelledby="trajectory-title">
  <div class="trajectory-heading">
    <h2 id="trajectory-title">Experience</h2>
  </div>
  <div class="trajectory-map">
    <div class="trajectory-label trajectory-label-work">Industry & research</div>
    <div class="trajectory-label trajectory-label-study">Education</div>

    <article class="trajectory-card trajectory-work" style="--row: 1" data-milestone="msft" tabindex="0">
      <time>Apr 2026—Now</time><h3>Microsoft AI</h3><p>Senior Applied Scientist<br>Ads · Bengaluru</p>
    </article>
    <article class="trajectory-card trajectory-work" style="--row: 2" data-milestone="meta-ny" tabindex="0">
      <time>Aug—Dec 2024</time><h3>Meta AI · New York</h3><p>Research Scientist Intern<br>RL for diffusion models</p>
    </article>
    <article class="trajectory-card trajectory-work" style="--row: 3" data-milestone="meta-lon" tabindex="0">
      <time>Aug—Dec 2023</time><h3>Meta AI · London</h3><p>Research Scientist Intern<br>Two-stage recommendation</p>
    </article>
    <article class="trajectory-card trajectory-study" style="--row: 2 / span 2" data-milestone="uva" tabindex="0">
      <time>Apr 2021—Oct 2025</time><h3>University of Amsterdam</h3><p>PhD · Information Retrieval<br>Ranking & reinforcement learning</p>
      <a href="https://dare.uva.nl/search?identifier=669b7ddf-8c57-44c1-917d-9160ae14c04e">PhD thesis ↗</a>
    </article>
    <article class="trajectory-card trajectory-work" style="--row: 4" data-milestone="flipkart" tabindex="0">
      <time>Jul 2018—Jan 2021</time><h3>Flipkart</h3><p>Data Scientist<br>Search ranking & query understanding</p>
    </article>
    <article class="trajectory-card trajectory-work" style="--row: 5" data-milestone="xerox" tabindex="0">
      <time>Jan—May 2018</time><h3>Conduent Labs <small>(erstwhile Xerox Research)</small></h3><p>Research Intern<br>Fake-news detection</p>
    </article>
    <article class="trajectory-card trajectory-work" style="--row: 6" data-milestone="trddc" tabindex="0">
      <time>May—Jul 2017</time><h3>Tata Research Design and Development Center <small>(TRDDC)</small></h3><p>Research Intern<br>Adverse-drug reaction extraction</p>
    </article>
    <article class="trajectory-card trajectory-study" style="--row: 6" data-milestone="iiit" tabindex="0">
      <time>Jun 2015—Dec 2017</time><h3>IIIT Hyderabad</h3><p>MS by Research<br>Search & information extraction</p>
      <a href="https://docs.google.com/presentation/d/e/2PACX-1vTN0FDiDJsy5cdVeAoZVj2ai2x-8zvDPbkR4JygE7XdCxBoDeIgr73vSHuhXRVeKh9jjiIvzwTXgBo4/pub?start=false&amp;loop=false&amp;delayms=60000">Thesis slides ↗</a>
    </article>

    <canvas class="trajectory-canvas" aria-hidden="true"></canvas>
  </div>
</section>

<section class="updates-section reveal-section" aria-labelledby="updates-title" markdown="1">
<div class="updates-heading">
  <h2 id="updates-title">Latest updates</h2>
</div>

## 2026

* <span class="upd-month">Nov</span> New preprint: Sample-efficient online A/B testing. <span class="news-links">[Paper](https://drive.google.com/file/d/1eJ2ryVAgUjBu9RtdL2onQlON2V4DEZfM/view?usp=sharing) [Slides]({{ '/slides/var-opt-ab/' | relative_url }}) [Video]({{ '/videos/var-opt-ab-explainer.mp4' | relative_url }}) [1 min reel]({{ '/videos/var-opt-ab-reel.mp4' | relative_url }}) <small>Voice by elevenlabs.io</small></span>
* <span class="upd-month">Jul</span> Invited talk at Nykaa on personalization and diffusion post-training. [Slides](https://docs.google.com/presentation/d/1_kA6kpCPpwe9Egr5Ai0CpCijx4SlQCKc9lu9BxkIwow/edit?usp=sharing).
* <span class="upd-month">Jun</span> Our SIGIR 2026 paper on off-policy evaluation was featured in [Microsoft Research’s newsletter](https://www.linkedin.com/pulse/microsoft-build-plus-agentic-evaluation-repositories-gam7e/).
* <span class="upd-month">Apr</span> Joined Microsoft AI’s Ads team in Bengaluru as a Senior Applied Scientist.
* <span class="upd-month">Apr</span> Our short paper analyzing [β-IPS](https://arxiv.org/abs/2405.05736) was accepted at SIGIR 2026.

<details class="updates-archive">
<summary>
  <span class="archive-label">View all updates</span>
  <span class="archive-years">2017—2026</span>
  <span class="archive-toggle" aria-hidden="true"></span>
</summary>
<div class="archive-content" markdown="1">

## 2026 (continued)

* <span class="upd-month">Mar</span> Our [RL paper on diffusion fine-tuning](https://arxiv.org/abs/2503.00897) from my Meta AI internship was accepted at TMLR.
* <span class="upd-month">Feb</span> My dissertation abstract appeared in the [December 2025 issue of SIGIR Forum](https://sigir.org/forum/issues/december-2025/).
* <span class="upd-month">Jan</span> New analysis: [β-IPS](https://arxiv.org/abs/2405.05736) beats SNIPS in asymptotic mean squared error. [Preprint](https://drive.google.com/file/d/1frnnclT0VoX7xAC0OLlwfkpWeh-5KW52/view).
* <span class="upd-month">Jan</span> Gave a virtual talk at eBay, San Jose, on RL for recommendation and diffusion post-training. [Slides](https://docs.google.com/presentation/d/1XY3wixdaH-Wk8K7kXllVxdqXgaNwlw-mgXwMbGdv0Y0/edit?usp=sharing).

## 2025

* <span class="upd-month">Oct</span> Defended my [PhD thesis](https://hdl.handle.net/11245.1/669b7ddf-8c57-44c1-917d-9160ae14c04e) on RL for ranking and generative models! [Watch the defense](https://hva-uva.cloud.panopto.eu/Panopto/Pages/Embed.aspx?id=b8af9e41-66b3-44fd-8b9a-b35c008863d7).
* <span class="upd-month">Aug</span> Invited to speak at LossFunk, Bengaluru, on RL for recommendation and diffusion models. [Slides](https://docs.google.com/presentation/d/e/2PACX-1vS1s3vKbbAEamG1eUWtAURsjA0uOEF5MlcGgJzooUihP8hRb_ynr5FdFYgBY-SIwVFvp1KwXMCiEKQ8/pub?start=false&loop=false&delayms=30000&slide=id.g31e97ef7f1d_0_0).
* <span class="upd-month">Jun</span> Our [two-stage counterfactual learning-to-rank paper](https://arxiv.org/pdf/2506.20854) from my Meta internship was accepted at ICTIR 2025.
* <span class="upd-month">Mar</span> New [preprint on RL for diffusion fine-tuning](https://drive.google.com/file/d/1FGZnhcmSdoEDJrR8X6hU7iS-zJXS5sdK/view?usp=sharing), from my Meta AI internship in New York.

## 2024

* <span class="upd-month">Oct</span> Gave a virtual talk at Expedia, London, on [safe counterfactual learning to rank](https://docs.google.com/presentation/d/e/2PACX-1vRoeOfU0PGrJnwztnij09wyOv2eMLZg356crTkkrEHzaWokc9uO9eZv1Jduku2FBTtRO-T2Msul7Q_v/pub?start=false&loop=false&delayms=5000).
* <span class="upd-month">Sep</span> Our papers on [variational regularization](https://arxiv.org/pdf/2409.09819) and [ranking policy optimization](https://arxiv.org/pdf/2409.09881) were accepted at [CONSEQUENCES@RecSys 2024](https://sites.google.com/view/consequences2024/home).
* <span class="upd-month">Sep</span> The [unbiased learning-to-rank tutorial recording](https://www.youtube.com/watch?v=fcqCkjgOnJ8) is available, covering our WSDM, SIGIR, and FIRE tutorials.
* <span class="upd-month">Aug</span> Joined Meta AI in New York as a Research Scientist Intern, working on RL for diffusion fine-tuning.
* <span class="upd-month">Jul</span> Our [baseline corrections paper](https://drive.google.com/file/d/16hyfO1Fw9i5HWGlUpLgO3rhh1j3lN8xV/view) was accepted at RecSys 2024 for an oral presentation.
* <span class="upd-month">Jul</span> Our [safety guarantees paper](https://drive.google.com/file/d/1WPGxFq07Qkj6sNEXpCOt_pAD6Hih6sBI/view) was accepted at CIKM 2024.
* <span class="upd-month">May</span> Serving on the program committees for ICML, ICLR, SIGIR, RecSys, and ICTIR 2024.
* <span class="upd-month">May</span> New [preprint on optimal baseline corrections for off-policy contextual bandits](https://arxiv.org/abs/2405.05736).
* <span class="upd-month">Mar</span> Slides from our WSDM tutorial on unbiased learning to rank are [available here](https://sites.google.com/view/wsdm-2024-tutorial-ultr/).
* <span class="upd-month">Mar</span> Co-presenting our tutorial on unbiased learning to rank at [WSDM 2024](https://sites.google.com/view/wsdm-2024-tutorial-ultr/).

## 2023

* <span class="upd-month">Oct</span> Our unbiased learning-to-rank tutorial was accepted at [WSDM 2024](https://www.wsdm-conference.org/2024/tutorials/) and [FIRE 2023](https://sites.google.com/view/fire-2023-ultr-tutorial/home).
* <span class="upd-month">Sep</span> Gave an invited talk at ShareChat on safe unbiased learning to rank. [Slides](https://docs.google.com/presentation/d/e/2PACX-1vQ-IJ3hAGjFYJN2qy6HIw5nTOjBlCwfAd-NfR68oqjIl62BRoAsPcb2bVL7U4LvJhISR7fhxp2Squwx/pub?start=false&loop=false&delayms=60000) · [Video](https://www.youtube.com/watch?v=xlsmhOtwFUc).
* <span class="upd-month">Aug</span> Gave an invited talk at Meta AI, New York, on safe unbiased learning to rank.
* <span class="upd-month">Jul</span> Joined Meta AI in London as a Research Scientist Intern, working on off-policy learning for two-stage recommendation.
* <span class="upd-month">Jul</span> Two extended abstracts on safe ranking and preference-elicitation bias were accepted at CONSEQUENCES@RecSys 2023.
* <span class="upd-month">Jun</span> Our paper on unbiased recommendation with deep generative models was accepted at ICTIR 2023.
* <span class="upd-month">May</span> Our Flipkart work on user return-time prediction was accepted at CRUM@UMAP 2023.
* <span class="upd-month">Apr</span> Our unbiased learning-to-rank tutorial was accepted at SIGIR 2023. I’ll lead the discussion.
* <span class="upd-month">Apr</span> Our full paper on safe unbiased learning to rank was accepted at SIGIR 2023.
* <span class="upd-month">Feb</span> Serving on the program committees for SIGIR and NeurIPS 2023.

## 2021–2022
  
* <span class="upd-month">Aug 2022</span> Our VAE-IPS work was accepted for an oral presentation at CONSEQUENCES+REVEAL@RecSys 2022.
* <span class="upd-month">Jun 2021—Jun 2022</span> Reviewed for ACL, EMNLP, ICLR, ICML, and NeurIPS.
* <span class="upd-month">Sep—Nov 2021</span> Teaching assistant for Advanced Information Retrieval.
* <span class="upd-month">May 2021</span> Reviewing for NeurIPS, EMNLP, and ICLR 2021.
* <span class="upd-month">Apr 2021</span> Joined IRLab at the University of Amsterdam as a [PhD student](https://irlab.science.uva.nl/2021/04/15/shashank-gupta-joins-irlab/).


## Pre-PhD

* <span class="upd-month">Jul 2020</span> Serving on the program committee for EACL 2020.
* <span class="upd-month">Apr 2020</span> Our position paper was accepted at ECNLP@ACL 2020.
* <span class="upd-month">Apr 2020</span> Our paper was accepted at SIGIR 2020.
* <span class="upd-month">Apr 2020</span> Serving on the EMNLP and AACL-IJCNLP 2020 program committees.
* <span class="upd-month">Dec 2019</span> Serving on the program committee for WSDM 2020’s State-based User Modelling workshop.
* <span class="upd-month">Nov 2019</span> Unable to review for ICML 2020 due to ill health (March 2020 update).
* <span class="upd-month">Jul 2019</span> Serving on the program committee for ECIR 2020.
* <span class="upd-month">Jun 2019</span> Reviewing for IRJ’s special issue on learning from user interaction.
* <span class="upd-month">Mar 2019</span> Gave an invited talk on information retrieval from social media at BITS Pilani’s Alumni Research Talks. [Slides](https://docs.google.com/presentation/d/1waACjQVOiorrI6wtdGX1ataYaQVMKCqQGT2We69y19w/edit#slide=id.g5459ed153a_0_29).
* <span class="upd-month">Oct 2018</span> Serving on the program committees for ECIR 2019 and ML4H@NeurIPS 2018.
* <span class="upd-month">Jul 2018</span> Joined Flipkart’s Search team as a Data Scientist.
* <span class="upd-month">Jun 2018</span> Our Conduent Labs internship paper on fake-news detection was accepted at ASONAM 2018.
* <span class="upd-month">Jun 2018</span> Our TRDDC internship work was published in [BMC Bioinformatics](https://bmcbioinformatics.biomedcentral.com/articles/10.1186/s12859-018-2192-4).
* <span class="upd-month">Jun 2018</span> Serving on the program committees for ICON 2018 and DTMBio@CIKM 2018.
* <span class="upd-month">Jan 2018</span> Joined Conduent Labs (formerly Xerox Research) in Bengaluru as a Research Intern with Manjira Sinha and Sandya Mannarswamy.
* <span class="upd-month">Dec 2017</span> Two papers accepted at ECIR 2018.
* <span class="upd-month">Nov 2017</span> Two papers accepted at NeurIPS 2017’s Machine Learning for Health workshop.
* <span class="upd-month">Nov 2017</span> Gave invited talks on recommender systems at TCE and adverse drug reaction extraction at Duke-NUS, Singapore.
* <span class="upd-month">Sep 2017</span> Two papers on news recommendation accepted at SeRECSys@ICDM 2017.
* <span class="upd-month">Aug 2017</span> Our paper on semi-supervised adverse drug mention extraction was accepted at DTMBio@CIKM 2017.
* <span class="upd-month">Jul 2017</span> Our paper on knowledge bases for text classification was accepted at KG4IR@SIGIR 2017.
* <span class="upd-month">Jun 2017</span> Our neural-network paper on trust prediction was accepted at ASONAM 2017.
* <span class="upd-month">May 2017</span> Our hate-speech detection work received media coverage in India. [Read more](https://www.iiit.ac.in/news/IRELspaperonHateSpeechDetectionvotedBestPosterPresentationatWWW2017Perth/).
* <span class="upd-month">Apr 2017</span> Won the Best Poster Award at WWW 2017 for our work on hate-speech detection.
* <span class="upd-month">Feb 2017</span> Poster paper accepted at WWW 2017.
* <span class="upd-month">Feb 2017</span> Workshop paper accepted at WWW 2017.

</div>
</details>

</section>
