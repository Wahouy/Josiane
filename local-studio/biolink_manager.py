"""Préparation de la seule branche publique. Aucun appel à une plateforme."""
import re
from urllib.parse import unquote
import unicodedata

from stock_and_dedup import PUBLIC, Stock

DIRECT = re.compile(r"(?i)(?<![\w.-])(?:(?:https?:)?//)?(?:[a-z0-9-]+\.)*fanvue\.com(?![\w.-])(?::\d+)?(?:[/?#][^\s<>\"']*)?")


def beacons(pseudo):
    if not isinstance(pseudo, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,62}", pseudo):
        raise ValueError("Identifiant Beacons invalide")
    return "https://beacons.ai/" + pseudo


def public_copy(text, pseudo):
    """Le texte de publication est indépendant du prompt de création."""
    url = beacons(pseudo)
    caption = DIRECT.sub(url, text)
    decoded = unicodedata.normalize("NFKC", caption)
    for _ in range(3):
        decoded = unquote(decoded)
    if "fanvue.com" in "".join(c for c in decoded.casefold() if unicodedata.category(c) != "Cf"):
        raise ValueError("URL directe ambiguë. Utilisez le lien Beacons du personnage.")
    return caption


def public_campaign(root, digest, who, pseudo, caption):
    text = public_copy(caption, pseudo)
    ticket, file, meta = Stock(root).reserve(digest, PUBLIC, who)
    return dict(ticket=ticket, file=file, sha256=digest, character_id=who,
                caption=text, biolink=beacons(pseudo), media=meta["media"])
