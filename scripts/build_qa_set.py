"""Build eval/qa.jsonl.

* patch_change and complaint_topic references are computed from the data (Steam window summaries
  and the keyword topic tagger), so they are exact.
* patch_list references come from the official announcements.
* qualitative references were written by hand after reading the cited reviews.
"""

import json
import time
from collections import Counter
from pathlib import Path

from steam_insights import analytics, corpus
from steam_insights.config import GAMES

ROOT = Path(__file__).resolve().parents[1]

SHORT = {
    "1836506165579820": "Version 20260710 balance patch",
    "1849192144182225": "Version 20261113 balance patch",
    "1841579228664376": "Update 1.4.0",
    "1849458702692273": "Update 1.4.9",
    "1836506165582666": "Version 3.0.1",
    "1844115010488654": "Version 3.0.6",
    "1827626365770595": "Season 10 launch",
    "1836506165583340": "Update 11.0.0",
    "1840944183773413": "patch 7.0.0",
    "1846651706694344": "patch 7.2.0",
    "1819386365085520": "v0.7 Home Sweet Home",
    "1837955055355658": "v1.0 release",
    "1828894815563326": "Version 80",
    "1823191198610897": "patch 0.221.10",
    "1843481262688942": "1.0 release",
}

QUALITATIVE = [
    (
        "Why did HELLDIVERS 2 reviews turn so negative in the week after patch 7.2.0?",
        "Players objected to the new kernel-level Easy Anti-Cheat: they call it unnecessary for a co-op game, "
        "say it broke mods and some report the game no longer launches, including on Steam Deck "
        "[r:238637548] [r:238594025] [r:238570882].",
        ["kernel-level anti-cheat (Easy Anti-Cheat) added", "game fails to launch or mods break"],
    ),
    (
        "What do HELLDIVERS 2 players say about Super Credits and Warbond prices?",
        "Several reviews call Super Credits tedious to farm and say the economy holds the game back; one "
        "complains about warbond price inflation, a warbond costing 1500 [r:237716962] [r:238570079].",
        ["Super Credits are slow or annoying to farm", "warbonds getting more expensive"],
    ),
    (
        "Why were The First Descendant players banned around Update 1.4.0, and how did players react?",
        "Nexon banned players for about 15 days for farming a long-standing in-game exploit, a loot-cave style "
        "Onslaught bug. Players found the bans unfair because no third-party tools were used and saw them as "
        "protecting paid sales [r:233792194] [r:233775894] [r:233733364].",
        ["bans for using an in-game exploit or bug", "players call it unfair and money-driven"],
    ),
    (
        "What complaints do The First Descendant players have about Transcendent weapons?",
        "Very low drop rates, reroll materials capped per week and a cash shop selling the shortcut, so players "
        "see it as pay to win [r:233766655] [r:233770782] [r:233515312].",
        ["very low drop rate", "pushed to pay real money"],
    ),
    (
        "How did Marvel Rivals players react to the team-up changes in the July update?",
        "Negatively: team-up abilities now apply to everyone without an actual team-up, feel overpowered, clutter "
        "fights and hurt frame rate; some ask for the old version back [r:230303624] [r:230471498] [r:230335366].",
        ["team-ups given to everyone", "players dislike the change"],
    ),
    (
        "What do Marvel Rivals reviews say about penalties for leaving or disconnecting from matches?",
        "Players complain about timeouts after leaving or crashing out of a match, even in quick play, and about "
        "bans without a clear reason [r:240155665] [r:240123632] [r:239585207].",
        ["penalties for leaving or disconnecting", "penalised even after crashes"],
    ),
    (
        "What do negative Valheim reviews after the 1.0 release complain about?",
        "Crashes and very low FPS after 1.0, and frustration with balance and difficulty; some say 1.0 feels "
        "underbaked [r:235276723] [r:235374096] [r:235255711] [r:235359809].",
        ["crashes or performance drop after 1.0", "balance or difficulty frustration"],
    ),
    (
        "What technical problems did Palworld players report after v1.0?",
        "Frequent crashes, long-standing bugs that destroy progress, and servers that fill up or cannot be "
        "rejoined [r:230592612] [r:230644604] [r:230633674].",
        ["crashes", "server problems"],
    ),
    (
        "What do Lethal Company players say about the update frequency?",
        "Many say updates are too rare, around two a year, and call the game abandoned despite huge sales; a few "
        "still praise new updates [r:222590995] [r:222600472] [r:222850029].",
        ["updates are too rare", "game feels abandoned"],
    ),
    (
        "What did THE FINALS players dislike about Update 11.0.0?",
        "The melee rework and nerfs to melee and the Light class; players say the update ruined melee "
        "[r:230584222] [r:230121290] [r:230148037].",
        ["melee rework or nerfs", "Light class nerf"],
    ),
    (
        "What problems do Once Human players report with servers and playing with friends?",
        "Servers show as full, joining friends needs codes or the same server, and some cannot join friends "
        "after the tutorial [r:234892653] [r:235357367] [r:235067184].",
        ["servers full or hard to join", "hard to play with friends"],
    ),
    (
        "How do Once Human players describe the game's monetization?",
        "Mostly cosmetic and not pay to win, so many find it fair, but some say purchases are pushed all over the "
        "interface and paid recoloring of bought cosmetics feels exploitative [r:235021113] [r:235649953] "
        "[r:230355367].",
        ["mostly cosmetic purchases", "some see it as too money hungry"],
    ),
    (
        "What do Valheim players say about combat and difficulty?",
        "Most like the progression and the custom difficulty settings; some find enemies annoying rather than "
        "hard and combat shallow [r:235383506] [r:235354633] [r:217880721].",
        ["difficulty settings are praised", "some call combat shallow or enemies annoying"],
    ),
    (
        "How did Palworld players react to the v0.7 Home Sweet Home update?",
        "Mostly positive about constant improvements and new features, though some reported the update crashed "
        "the game or broke multiplayer [r:213543102] [r:213501781] [r:213875626].",
        ["positive about updates", "some crashes or multiplayer issues"],
    ),
    (
        "What do The First Descendant players say about performance?",
        "Some positive reviews say it runs well despite Unreal Engine 5 [r:233492217].",
        ["runs well on Unreal Engine 5"],
    ),
    (
        "Do Lethal Company players recommend playing solo or in public lobbies?",
        "They recommend playing with friends; public lobbies are unreliable because people join and leave "
        "[r:222299470].",
        ["better with friends", "public lobby players leave"],
    ),
    (
        "What do THE FINALS players praise most?",
        "Destruction that changes the map, movement and unique gunplay, and that it is free to play "
        "[r:230523034] [r:230020519] [r:221765634].",
        ["destruction", "movement"],
    ),
    (
        "What do players say about THE FINALS ranked matchmaking?",
        "Ranked often mixes players of very different skill and puts solo players against stacked, sweaty "
        "teams [r:230020519] [r:222109542].",
        ["unbalanced skill matching in ranked"],
    ),
    (
        "Is Palworld compared to Pokemon in reviews, and how?",
        "Often: players call it a Pokemon-like mix of survival and automation and many say they prefer it to "
        "Pokemon [r:230647641] [r:213598318] [r:213023249].",
        ["compared to Pokemon", "survival or automation mix"],
    ),
    (
        "What do HELLDIVERS 2 players say about modding after patch 7.2.0?",
        "They are angry that the new anti-cheat breaks mods and that modding is effectively banned; one suggests "
        "an approval process instead [r:238549547] [r:238146496].",
        ["mods broken or banned", "players unhappy"],
    ),
]


def date(ts: int) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def pct(x: float) -> str:
    return f"{round(100 * x)}%"


def main() -> None:
    qs = []
    for p in corpus.patches():
        r = analytics.compare_patch(p["patch_id"])
        b, a = r["before"], r["after"]
        name = SHORT[p["patch_id"]]
        delta = a["steam_positive_share"] - b["steam_positive_share"]
        trend = "rose" if delta > 0.01 else "fell" if delta < -0.01 else "stayed about the same"
        qs.append(
            {
                "type": "patch_change",
                "question": f"How did the share of positive English Steam reviews of {p['game']} change in the week "
                f"after {name} ({date(p['date'])}) compared with the week before?",
                "reference": f"Week before: {pct(b['steam_positive_share'])} positive of {b['steam_total_reviews']} "
                f"reviews. Week after: {pct(a['steam_positive_share'])} positive of "
                f"{a['steam_total_reviews']} reviews. The share {trend}.",
                "key_facts": [
                    f"before about {pct(b['steam_positive_share'])}",
                    f"after about {pct(a['steam_positive_share'])}",
                    f"share {trend}",
                ],
                "expected": {
                    "before_pct": round(100 * b["steam_positive_share"]),
                    "after_pct": round(100 * a["steam_positive_share"]),
                },
            }
        )
        s = a["sample"]["complaint_topic_share"]
        top = max(s, key=lambda k: s[k] or 0)
        qs.append(
            {
                "type": "complaint_topic",
                "question": f"Among negative {p['game']} reviews in the week after {name}, which complaint topic was "
                f"mentioned most often and in what share of them?",
                "reference": f"{top} was the most common topic, in {pct(s[top])} of "
                f"{a['sample']['negative_reviews']} negative reviews in the sample.",
                "key_facts": [f"topic: {top}", f"share about {pct(s[top])}"],
                "expected": {"topic": top, "share_pct": round(100 * s[top])},
            }
        )
    for appid, meta in GAMES.items():
        ps = analytics.list_patches(appid)
        qs.append(
            {
                "type": "patch_list",
                "question": f"Which major {meta['name']} patches does the dataset cover and when were they released?",
                "reference": "; ".join(f"{x['title']} on {date(x['date'])}" for x in ps),
                "key_facts": [f"{SHORT[x['patch_id']]} on {date(x['date'])}" for x in ps],
                "expected": {"dates": [date(x["date"]) for x in ps]},
            }
        )
    for q, ref, facts in QUALITATIVE:
        qs.append({"type": "qualitative", "question": q, "reference": ref, "key_facts": facts})
    with (ROOT / "eval" / "qa.jsonl").open("w", encoding="utf-8") as f:
        for i, q in enumerate(qs, 1):
            f.write(json.dumps({"id": f"q{i:02d}", **q}, ensure_ascii=False) + "\n")
    print(len(qs), Counter(q["type"] for q in qs))


if __name__ == "__main__":
    main()
