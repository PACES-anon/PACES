"""One place to select the colors used in the article and its supplements."""
import os
_BASE = dict(ink="#272E3B", text2="#525D6C", guide="#A9B2BF", grid="#E1E5EB",
             plane="#F7F8FA", plane_edge="#DBE0E7", plane_side="#E0E4EA",
             metal_light="#D5DAE2", metal_mid="#939DAA", metal_dark="#586373",
             rotor="#D7DDE6", rotor_edge="#A5AFBB", white="#FFFFFF",
             muted_fill="#E0E4EB", matched="#38414F")
# Flight and full are tints of the same original mesh. Primary is the darker
# line/lettering counterpart of flight; accent is used for the stopping mark
# and threshold exceptions in the quantitative charts.
PALETTES = {
    "mist": dict(_BASE, flight="#8DA9CA", full="#39376B", primary="#506C93",
                 accent="#403A73", trace="#9AAAC1", pale="#F0F3F8",
                 pass_line="#A9BCD1", fail_line="#8581A8",
                 ramp=("#F4F6F8","#D9E2EC","#B0C2D8","#7C95B7","#414974")),
    "silver": dict(_BASE, flight="#ACB6C1", full="#233B56", primary="#5D6C7D",
                   accent="#263D56", trace="#9CA9B8", pale="#F1F3F5",
                   pass_line="#B8C2CE", fail_line="#708498",
                   ramp=("#F4F5F6","#DDE1E5","#B8C2CA","#8393A1","#344D62")),
    "celadon": dict(_BASE, flight="#91BDB1", full="#214F49", primary="#47766E",
                    accent="#24534E", trace="#8CA6A0", pale="#F0F6F3",
                    pass_line="#A6C6BD", fail_line="#6D948B",
                    ramp=("#F3F6F4","#D8E6E0","#AACCBF","#78A899","#315D55")),
}
ACTIVE_NAME = os.environ.get("RAL_FIG_PALETTE", "mist")
if ACTIVE_NAME not in PALETTES:
    raise ValueError("RAL_FIG_PALETTE must be one of: " + ", ".join(PALETTES))
COLORS = PALETTES[ACTIVE_NAME]

THEME_WORDS = {
    "mist": ("mist blue", "deep indigo", "雾蓝", "深靛"),
    "silver": ("silver gray", "ink blue", "银灰", "墨蓝"),
    "celadon": ("celadon", "deep green", "青瓷", "墨绿"),
}

def write_tex(path, name):
    """Keep visible caption colors and graphic colors together when switching themes."""
    colors = PALETTES[name]
    styles = {"ink":"ink", "muted":"text2", "plateAccent":"primary", "hair":"grid"}
    text = "".join("\\definecolor{" + tag + "}{HTML}{" + colors[key][1:] + "}\n"
                   for tag, key in styles.items())
    text += "".join("\\providecommand{\\" + tag + "}{" + value + "}\n"
                    for tag,value in zip(("FlightTint","FullTint","FlightTintCN","FullTintCN"),THEME_WORDS[name]))
    path.write_text(text,encoding="utf8")
