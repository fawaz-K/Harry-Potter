# Product

<!-- impeccable:product-schema 1 -->

`hp-rag` answers questions about the seven Harry Potter novels with verified book and chapter citations.

## Platform

web

## Users

A training project demo. The people who judge it are the author's supervisor and reviewers, who want to see how the system works and whether its answers can be trusted.

## Product Purpose

Answer questions about the novels from the book text, show where each answer comes from, and show how the system reached it. Success is a demo where a reviewer can follow the steps and check the evidence.

## Positioning

- Proven answers: an answer cites book and chapter, or the app says it does not know.
- Visible workflow: each search and checking step can be watched live.
- Voice: questions can be spoken and answers heard.
- Can run on the user's own computer with local models.

## Operating Context

One local dashboard (`web/`) on the user's computer, with chat, sources and a live RAG workflow diagram, often used at night (assumption).

## Capabilities and Constraints

- Questions about the seven novels only.
- Cloud model providers have free-tier quotas; local models are the fallback.
- Voice uses ElevenLabs, a cloud service. `OFFLINE=true` blocks it.
- Book text is private and stays out of commits, tests and reports.
- Open: "Who is Sirius Black?" can repeat a rumour from the books, and the answer check sometimes rejects a correct answer.

## Brand Commitments

- Look: a night library of parchment, ink, candle gold and star charts.
- Mascot: an original pixel apprentice archivist.

## Evidence on Hand

- Screenshots in `docs/`. They predate the parchment workflow diagram.
- Question sets and gold spans in `evaluation/`; live question check in `scripts/check_answers.py`.
- No testimonials or user research. Do not invent them.

## Product Principles

- Answers stay calm. Spectacle stays in the welcome screen, mascot and diagram.
- Original art only: no film or book characters, crests, logos or film lettering.
- Every feature stays usable on a small screen.
- Never present an answer as proven when it is not.

## Accessibility & Inclusion

Keyboard use, readable contrast and reduced motion.
