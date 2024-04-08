"""Label sets per language and the (small) common mapping used for transfer.

Hindi (BBC Hindi section tags) and Tamil (iNLTK headlines) were labelled by
different sources with different schemes. Only two topics line up:

    common          hi (bbca.hi)     ta (inltkh.ta)
    entertainment   entertainment    tamil-cinema
    business        business         business

Tamil 'spirituality' and the other 12 Hindi tags have no counterpart, so they
are left out of any cross-language experiment. 'tamil-cinema' is narrower than
BBC's 'entertainment' (which also has Bollywood, music, TV...), so this
mapping is approximate.
"""

COMMON = {
    "hi": {"entertainment": "entertainment", "business": "business"},
    "ta": {"tamil-cinema": "entertainment", "business": "business"},
}


def to_common(lang, label):
    """native label -> common label, or None if it has no counterpart"""
    return COMMON[lang].get(label)


def common_subset(df, lang):
    """rows whose label maps to the common set, with a 'common' column added"""
    out = df[df["label"].isin(COMMON[lang])].copy()
    out["common"] = out["label"].map(COMMON[lang])
    return out
