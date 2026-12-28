# MEMEMEKE FECK: a WoRB moderation bot

Final project for the Building AI course

## Summary

A Discord bot that keeps chosen channels about the World of Rohan Baldua Cartoon Universe (WoRB-CU). It checks captions for WoRB keywords and uses an AI vision model to spot WoRB logos and characters in images.

## Background

Fan communities can drift off topic, and moderators cannot watch every channel all the time. This project aims to help with:

* unrelated memes and posts burying WoRB content
* the time volunteer moderators spend cleaning up
* newcomers finding it hard to see what the community is about

WoRB is a growing independent universe, so a focused Discord server helps new readers discover its characters and stories.

## How is it used?

Server staff add the bot, choose the channels it watches and set a private log channel. Members post as usual.

1. A post with a WoRB keyword is allowed.
2. Otherwise, any attached image is compared with WoRB reference art.
3. Off-topic posts are reported to moderators in dry-run mode, or removed once dry run is turned off.
4. Unclear, unsupported or failed checks always go to a moderator.

Setup (needs `worb_bot.py` and a `worb_logo.png` file):

```
pip install discord.py anthropic pillow
# set DISCORD_TOKEN, ANTHROPIC_API_KEY, WORB_CHANNELS, MOD_LOG_CHANNEL
python worb_bot.py
```

## Data sources and AI methods

Keywords come from the Project WoRB website data file (`worbData.ts`). Reference art is downloaded from [projectworb.com](https://projectworb.com/).

| Method | Used for |
| ------ | -------- |
| Keyword matching (rule-based, not AI) | Captions and text posts |
| Claude vision model via the [Claude API](https://docs.claude.com/en/api/overview) | Recognising the logo and characters in images |

The bot uses a pre-trained model. It does not train on members' posts.

## Challenges

* The AI can wrongly remove fan art or allow unrelated images, so start in dry-run mode and offer members a way to appeal.
* Anyone can add a keyword to an off-topic post to get through.
* Videos are not analysed, and threads are not covered.
* Images in watched channels are sent to an outside AI service, so members should be told.
* Each image check costs money.

## What next?

* Measure accuracy on a labelled set of WoRB and non-WoRB images.
* Add an appeal button and slash commands for moderators.
* Cache results for repeated images to reduce cost.
* Get help from moderators and artists with testing.

## Acknowledgments

* WoRB, its characters and artwork are by Rohan Baldua / Project WoRB. They are not covered by any open licence stated here.
* README structure from the Building AI course template by Reaktor Innovations and University of Helsinki.
* Built with [discord.py](https://github.com/Rapptz/discord.py), [Pillow](https://python-pillow.org/) and the Anthropic Python SDK.
* Code drafted with help from Claude.
