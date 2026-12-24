# Design

Mode: Operate. A plain table that a reader trusts at once. Tokens live in the `:root` block of `constella/trace/template.html`; use their names, never raw values.

- **Type:** the system sans for text, the system monospace for ids, times and amounts. Sizes 13, 14, 16 and 20 px. Two weights, 400 and 600.
- **Space:** 4, 8, 12, 16 and 24 px.
- **Colour:** neutral surfaces. `--accent` is for focus and text selection. `--danger` is for failures only, and always beside the word "Failed". Light and dark follow the system.
- **Rows:** a step is one full-width button with a chevron; it opens in place. Hairlines separate rows. No cards, shadows or badges.
- **State:** only an exception gets colour or a notice. "Finished" and "Running" are plain text.
- **Narrow screens:** below 760 px a step takes two lines, tool and spend, then the reason. Targets are 44 px.
- **Motion:** the chevron turns in 150 ms, and not at all with reduced motion. Nothing moves when a step arrives.
- **Words:** say what happened and what to do next ("Can't reach the local server. Showing steps up to 14:02.").
