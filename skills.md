---
layout: page
permalink: /skills/
title: Claude skills
kicker: Tools
summary: Free Claude Code skills that turn a research paper into a narrated video, a vertical reel, or an interactive 3D deck.
---

<p class="page-deck">The tools behind the videos and slides on this site. Each one is a skill for Claude Code: point it at a paper and ask for a video, a reel, or an interactive deck.</p>

<h3>paper-video</h3>

A narrated explainer in the style of 3Blue1Brown (landscape, up to five minutes, keeps the key math), or a paper-collage reel (vertical, about a minute). Narration, captions, music and sound are all made on your own computer.

<div class="skill-demos">
  <figure>
    <video controls preload="metadata" playsinline poster="{{ '/videos/skill-demo-explainer.jpg' | relative_url }}" src="{{ '/videos/skill-demo-explainer.mp4' | relative_url }}"></video>
    <figcaption>Explainer: Safe Counterfactual Learning to Rank, CIKM 2024</figcaption>
  </figure>
  <figure class="tall">
    <video controls preload="metadata" playsinline poster="{{ '/videos/skill-demo-reel.jpg' | relative_url }}" src="{{ '/videos/skill-demo-reel.mp4' | relative_url }}"></video>
    <figcaption>Reel: the same paper in 73 seconds</figcaption>
  </figure>
</div>

[Download paper-video.zip]({{ '/skills/paper-video.zip' | relative_url }}). Needs a Mac, [uv](https://docs.astral.sh/uv/), and BasicTeX. The setup script lists anything missing, including the 350 MB speech model.

<h3>paper-slides-3d</h3>

An interactive talk as a single web page: one physical 3D scene, a camera that moves between slides, live simulations you can play with, and an original score.

[Open the example deck]({{ '/slides/var-opt-ab/' | relative_url }}) · [Download paper-slides-3d.zip]({{ '/skills/paper-slides-3d.zip' | relative_url }}). Runs in any modern browser; nothing to install.

<h3>Install</h3>

Unzip into your Claude Code skills folder, then ask in plain words, for example "make a one-minute reel of this paper".

```
unzip ~/Downloads/paper-video.zip -d ~/.claude/skills/
unzip ~/Downloads/paper-slides-3d.zip -d ~/.claude/skills/
```

<h3>Good to know</h3>

* The narrator is a stock synthetic voice. The skills never imitate a real person's voice.
* They are told to state only what the paper reports, and to label toy numbers and sketches as illustrations. Check the result before you publish it.
