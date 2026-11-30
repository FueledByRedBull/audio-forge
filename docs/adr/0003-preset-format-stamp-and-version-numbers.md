# Presets carry a format version, and the app version has a written rule

Date: 2026-11-30

**Decision:** the `version` in a preset is `PRESET_FORMAT_VERSION`, the release
whose preset format it uses, and it changes only with the format. A preset opens
when its stamp is 1.12.0 or newer and its EQ is in the current layout. Nothing is
converted: older EQ layouts, older stamps and unstamped files are refused with
the instruction to save them again in 1.23.0. `RELEASING.md` defines major, minor
and patch versions.

**Why:** 1.24.0 went by the stamp alone and refused every preset saved before
1.23.0, including ones that needed no conversion. The stamp was also the app
version, so a preset from each release was refused by the release before it, even
after a patch that left the format alone. The limit is 1.12.0 and not 1.13.0,
the first release with the current layout, because development builds between
the two wrote that layout under a 1.12 stamp.

**Alternatives:** restore the converters removed in 1.24.0 (they were retired on
purpose, and 1.23.0 still has them); a separate format number beside the stamp
(1.24.0 and older reject a preset with a field they do not know); remember a
dismissed launch notice in `config.json` (a schema bump for a list the Presets
menu can show when asked).
