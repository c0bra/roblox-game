def fragment(part):
    joint, stone = part.split("__")
    if joint == "Foundation":
        fields = stone.split("_")
        if fields[0] in ("L", "R"):
            section = {"patella": "thigh", "toe": "foot"}.get(fields[1], fields[1])
            return fields[0] + "_" + section
        return "pelvis"
    if joint == "Spine":
        if "architrave" in stone:
            side, _, layer, *edge = stone.split("_")
            return side + "_lintel_" + (edge[0] if edge else "base" if layer == "0" else "cap")
        if "pectoral" in stone:
            return "chest"
        return stone
    if joint == "Reliquary":
        if "basalt" in stone:
            return "crown_" + stone.split("_")[-1]
        return stone if "buttress" in stone else "jaw"
    return joint
