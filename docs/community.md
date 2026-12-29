# Research questions for the football analytics community

## Sports analytics

**How would you score a forecast that gets the winner right but misses both goal counts?**

I built a Liverpool forecast viewer and a local research kit with 16 targets across three families. The example archive keeps primary and alternative scores separate. I would score the primary prediction on exact score, result direction and each team's absolute goal error. I'd also report the fraction of fixtures where a forecast was available. Which baseline would make that comparison useful to you?

[Try the match centre](https://liv-ynwa.github.io/redadv/). The archive contains predictions only. Bring your own permitted outcomes to evaluate them.

## Building a forecast viewer

**A football forecast can change winners with one array reversal**

Our saved pair [2, 1] always puts Liverpool first. In an away game a home-first card needs to display 1–2. We keep that conversion at the UI boundary and test an away fixture. Try the match card offline, run `python3 forecast.py scores --player Isak`, then ask the bundled MCP server for the same edition. Run `python predict.py` with PyTorch installed to use the seven pretrained models on fictional inputs. Raw training records and the player identity mapping stay private.
