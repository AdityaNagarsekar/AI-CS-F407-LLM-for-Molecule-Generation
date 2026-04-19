def pretokenize_smiles(smiles: str) -> list[str]:
    tokens = []
    i = 0
    while i < len(smiles):
        if smiles[i] == "[":
            j = smiles.find("]", i + 1)
            if j < 0:
                raise ValueError("unclosed bracket expression in SMILES")
            tokens.append(smiles[i : j + 1])
            i = j + 1
        elif smiles.startswith(("Cl", "Br"), i):
            tokens.append(smiles[i : i + 2])
            i += 2
        elif smiles[i] == "%" and i + 2 < len(smiles) and smiles[i + 1 : i + 3].isdigit():
            tokens.append(smiles[i : i + 3])
            i += 3
        else:
            tokens.append(smiles[i])
            i += 1
    return tokens
