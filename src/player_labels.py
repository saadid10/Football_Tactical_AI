"""Readable labels, preserving familiar compound football names."""
import math


ALIASES = {
    'Kylian Mbappé Lottin': 'Mbappé',
    'Lionel Andrés Messi Cuccittini': 'Messi',
    'Cristiano Ronaldo dos Santos Aveiro': 'Cristiano Ronaldo',
    'Neymar da Silva Santos Júnior': 'Neymar',
}


def player_label(name):
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return 'Joueur sans nom'
    name = str(name).strip()
    if not name:
        return 'Joueur sans nom'
    if name in ALIASES:
        return ALIASES[name]
    words = name.split()
    if len(words) <= 2:
        return words[-1]
    return f'{words[0][0]}. ' + ' '.join(words[-2:])
